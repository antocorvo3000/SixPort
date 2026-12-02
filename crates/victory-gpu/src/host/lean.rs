//! Cadenced card compares (`VICTORY_CARD_COMPARE_EVERY=<D>`; off by default).
//!
//! After each submission, the card normally compares every 64 KiB piece of
//! every range its shaders were declared to write. With this switch, a
//! declared range is compared whole at most once in `D` submissions; the
//! submissions in between compare only its pieces found changed within the
//! last [`hot_span`] submissions.
//!
//! Correctness invariants:
//! - Hot pieces (changed within [`hot_span`] submissions) are compared on
//!   every submission that declares them, with zero delay.
//! - Cold pieces can be delayed up to `D` submissions before the next whole
//!   compare merges their GPU writes into title memory.
//!   - GPU passes and card-side copies see those writes immediately in VRAM.
//!   - Write-combining ranges skipped by `crate::wcskip` (`left == true`) are
//!     never read back into title memory anyway.
//!   - Any CPU upload or rehash (`dirty`, `stale_upload`, `mirror_before`)
//!     that would overwrite stored hashes in mode 0 first runs [`Lean::ahead`]
//!     so cold writes in those pieces are compared, fetched, and merged
//!     rather than clobbered.
//!   - Any CPU readback (`Step::Copy`, `Step::Fill`, `Step::Texture`,
//!     `Step::Host`, `Step::Run`, cross-copy `Step::Refresh`, fence wait,
//!     `late_met`, present settle, or resource unregister) flushes any
//!     overlapping non-`left` cold pieces before reading title memory so no
//!     GPU write is ever lost or read back late.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use crate::shadow::{CardSpan, Shadow};

/// `VICTORY_CARD_COMPARE_HOT_SPAN` (90, about three frames): for how many
/// submissions after a compare found a piece changed the piece is compared
/// after every submission that declares it.
pub(super) fn hot_span() -> u64 {
    static SPAN: OnceLock<u64> = OnceLock::new();
    *SPAN.get_or_init(|| {
        std::env::var("VICTORY_CARD_COMPARE_HOT_SPAN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(90)
    })
}

/// `VICTORY_CARD_COMPARE_EVERY=<D>` (off by default; needs the relay): a
/// declared range of a copy is compared whole at most once in `D`
/// submissions; the compares between compare only its pieces found changed in
/// the last [`hot_span`] submissions ([`Lean`]).
pub(super) fn every() -> Option<u64> {
    static EVERY: OnceLock<Option<u64>> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_CARD_COMPARE_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&d| d > 0)
    })
}

/// With [`every`]: whether the pieces left cold by a compare that a send or
/// mirror baseline is about to hash again are compared first ([`Lean::ahead`];
/// on by default, `VICTORY_CARD_COMPARE_EVERY_AHEAD=0` disables it).
pub(super) fn ahead_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_COMPARE_EVERY_AHEAD").is_none_or(|v| v != "0"))
}

/// Per-copy cold ranges left uncompared since their last whole read.
struct ColdCopy {
    shadow: Weak<Shadow>,
    title_start: u64,
    ranges: HashMap<(u32, u32), Cold>,
}

/// A declared range a compare left cold pieces in ([`Lean`]).
struct Cold {
    from: u32,
    to: u32,
    left: bool,
    read: HashSet<u32>,
}

/// Bookkeeping for [`every`]: last whole-compare submission per declared range,
/// last changed submission per `(copy, piece)`, and uncompared cold ranges.
#[derive(Default)]
pub(super) struct Lean {
    whole: HashMap<(u64, u32, u32), u64>,
    changed: HashMap<u64, HashMap<u32, u64>>,
    cold: HashMap<u64, ColdCopy>,
    plans: u64,
}

/// Frame-rate telemetry counters for [`Lean`]:
/// 0: declared ranges read whole
/// 1: declared ranges read in hot pieces only
/// 2: hot pieces compared
/// 3: cold pieces skipped
/// 4: pieces compared ahead of sends ([`Lean::ahead`])
/// 5: ahead pieces found changed
/// 6: ahead pieces fetched whole due to `differs` capacity
/// 7: cold pieces flushed before CPU readback/settle
pub(crate) static LEAN_STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

pub(crate) mod lean_stat {
    pub(crate) const AHEAD: usize = 4;
    pub(crate) const AHEAD_FOUND: usize = 5;
    pub(crate) const AHEAD_UNCOMPARED: usize = 6;
    pub(crate) const FLUSHED: usize = 7;
}

impl Lean {
    /// Returns `None` if the full range `[first, first + pieces)` should be
    /// compared on submission `number`, or `Some(chosen)` with a per-piece
    /// boolean mask of hot pieces to compare.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan(
        &mut self,
        number: u64,
        every: u64,
        span: u64,
        copy: u64,
        shadow: Weak<Shadow>,
        title_start: u64,
        first: u32,
        pieces: u32,
        bytes: (u32, u32),
        left: bool,
    ) -> Option<Vec<bool>> {
        self.plans += 1;
        if self.plans.is_multiple_of(1024) {
            self.prune(number, every);
        }
        let whole = self.whole.entry((copy, first, pieces)).or_insert(0);
        if *whole == 0 || *whole + every <= number {
            *whole = number;
            if let Some(changed) = self.changed.get_mut(&copy) {
                changed.retain(|_, n| *n + 4 * span >= number);
            }
            self.settled(copy, first, pieces);
            LEAN_STATS[0].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let mut chosen = vec![false; pieces as usize];
        let mut hot = 0u64;
        if let Some(changed) = self.changed.get(&copy) {
            for (&p, &n) in changed {
                if n + span >= number && p >= first && p - first < pieces {
                    chosen[(p - first) as usize] = true;
                    hot += 1;
                }
            }
        }
        if hot < u64::from(pieces) {
            let cold_copy = self.cold.entry(copy).or_insert_with(|| ColdCopy {
                shadow,
                title_start,
                ranges: HashMap::new(),
            });
            cold_copy.title_start = title_start;
            let c = cold_copy.ranges.entry((first, pieces)).or_insert_with(|| Cold {
                from: bytes.0,
                to: bytes.1,
                left,
                read: HashSet::new(),
            });
            c.from = bytes.0;
            c.to = bytes.1;
            c.left = left;
            c.read.clear();
        } else {
            self.settled(copy, first, pieces);
        }
        LEAN_STATS[1].fetch_add(1, Ordering::Relaxed);
        LEAN_STATS[2].fetch_add(hot, Ordering::Relaxed);
        LEAN_STATS[3].fetch_add(u64::from(pieces) - hot, Ordering::Relaxed);
        Some(chosen)
    }

    fn settled(&mut self, copy: u64, first: u32, pieces: u32) {
        if let Some(cold_copy) = self.cold.get_mut(&copy) {
            cold_copy.ranges.remove(&(first, pieces));
            if cold_copy.ranges.is_empty() {
                self.cold.remove(&copy);
            }
        }
    }

    /// Pieces of `copy` intersecting `runs` (`[a, b)` piece indices; `None`
    /// means all) that were left cold since their last whole compare and have
    /// not yet been checked ahead of a send or flush. Marks them as read and
    /// returns `(piece, from_offset, to_offset)`.
    pub(super) fn ahead(&mut self, copy: u64, runs: Option<&[(u32, u32)]>) -> Vec<(u32, u32, u32)> {
        let Some(cold_copy) = self.cold.get_mut(&copy) else {
            return Vec::new();
        };
        let mut out: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
        for (&(first, pieces), c) in cold_copy.ranges.iter_mut() {
            let (lo, hi) = (first, first + pieces);
            let mut take = |p: u32| {
                if c.read.insert(p) {
                    let at = out.entry(p).or_insert((c.from, c.to));
                    *at = (at.0.min(c.from), at.1.max(c.to));
                }
            };
            match runs {
                None => (lo..hi).for_each(&mut take),
                Some(runs) => {
                    for &(a, b) in runs {
                        (a.max(lo)..b.min(hi)).for_each(&mut take);
                    }
                }
            }
        }
        let out: Vec<(u32, u32, u32)> = out.into_iter().map(|(p, (from, to))| (p, from, to)).collect();
        LEAN_STATS[lean_stat::AHEAD].fetch_add(out.len() as u64, Ordering::Relaxed);
        out
    }

    fn prune(&mut self, number: u64, every: u64) {
        let cold = &self.cold;
        self.whole.retain(|&(copy, first, pieces), n| {
            *n + 64 * every >= number || cold.get(&copy).is_some_and(|c| c.ranges.contains_key(&(first, pieces)))
        });
        self.changed.retain(|_, c| !c.is_empty());
    }

    /// Records that submission `number`'s compare found `piece` of `copy`
    /// changed.
    pub(super) fn found(&mut self, copy: u64, piece: u32, number: u64) {
        let at = self.changed.entry(copy).or_default().entry(piece).or_insert(number);
        *at = (*at).max(number);
    }

    /// Whether any non-`left` cold range currently has unread pieces.
    pub(super) fn has_non_left_cold(&self) -> bool {
        self.cold.values().any(|cc| {
            cc.ranges
                .iter()
                .any(|(&(_, pieces), c)| !c.left && c.read.len() < pieces as usize)
        })
    }

    /// Whether `copy` has any non-`left` cold range with unread pieces.
    pub(super) fn has_cold_for(&self, copy: u64) -> bool {
        self.cold.get(&copy).is_some_and(|cc| {
            cc.ranges
                .iter()
                .any(|(&(_, pieces), c)| !c.left && c.read.len() < pieces as usize)
        })
    }

    /// Whether any non-`left` cold range overlaps title addresses `[from, to)`.
    pub(super) fn cold_overlaps(&self, from: usize, to: usize) -> bool {
        self.cold_overlaps_except(None, from, to)
    }

    /// Whether any non-`left` cold range of a copy other than `except_copy`
    /// overlaps title addresses `[from, to)`.
    pub(super) fn cold_overlaps_other(&self, except_copy: u64, from: usize, to: usize) -> bool {
        self.cold_overlaps_except(Some(except_copy), from, to)
    }

    fn cold_overlaps_except(&self, except_copy: Option<u64>, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        self.cold.iter().any(|(&copy, cc)| {
            if except_copy == Some(copy) {
                return false;
            }
            let start = cc.title_start as usize;
            cc.ranges.iter().any(|(&(_, pieces), c)| {
                !c.left
                    && c.read.len() < pieces as usize
                    && start.saturating_add(c.from as usize) < to
                    && from < start.saturating_add(c.to as usize)
            })
        })
    }

    /// Extracts unread non-`left` cold piece spans to flush before a CPU
    /// readback, settle, or unregister. Marks extracted pieces as read and
    /// removes fully drained ranges.
    pub(super) fn take_cold(
        &mut self,
        filter: Option<&[(usize, usize)]>,
        shadow_id: Option<u64>,
    ) -> Vec<(Arc<Shadow>, Vec<CardSpan>)> {
        let mut out = Vec::new();
        let mut dead_copies = Vec::new();
        let mut flushed_pieces = 0u64;

        let keys: Vec<u64> = match shadow_id {
            Some(id) => self.cold.contains_key(&id).then_some(id).into_iter().collect(),
            None => self.cold.keys().copied().collect(),
        };

        for copy in keys {
            let Some(cc) = self.cold.get_mut(&copy) else {
                continue;
            };
            let start = cc.title_start as usize;
            if let Some(ranges) = filter {
                let any_overlap = cc.ranges.iter().any(|(&(_, pieces), c)| {
                    !c.left
                        && c.read.len() < pieces as usize
                        && ranges.iter().any(|&(fa, fb)| {
                            fa < start.saturating_add(c.to as usize) && start.saturating_add(c.from as usize) < fb
                        })
                });
                if !any_overlap {
                    continue;
                }
            }
            let Some(shadow) = cc.shadow.upgrade() else {
                dead_copies.push(copy);
                continue;
            };
            let mut per_piece: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
            let mut fully_drained = Vec::new();
            for (&(first, pieces), c) in cc.ranges.iter_mut() {
                if c.left {
                    continue;
                }
                let c_lo = start.saturating_add(c.from as usize);
                let c_hi = start.saturating_add(c.to as usize);
                if let Some(ranges) = filter
                    && !ranges.iter().any(|&(fa, fb)| fa < c_hi && c_lo < fb)
                {
                    continue;
                }
                let range = shadow.card_run(c.from as usize, c.to as usize);
                for p in first..first + pieces {
                    if c.read.contains(&p) {
                        continue;
                    }
                    if p < range.first || p - range.first >= range.pieces {
                        c.read.insert(p);
                        continue;
                    }
                    let (lo, hi) = shadow.card_piece(&range, p - range.first);
                    if lo >= hi {
                        c.read.insert(p);
                        continue;
                    }
                    let wanted = match filter {
                        None => true,
                        Some(ranges) => {
                            let abs_lo = start.saturating_add(lo);
                            let abs_hi = start.saturating_add(hi);
                            ranges.iter().any(|&(fa, fb)| fa < abs_hi && abs_lo < fb)
                        }
                    };
                    if wanted {
                        c.read.insert(p);
                        let entry = per_piece.entry(p).or_insert((lo, hi));
                        *entry = (entry.0.min(lo), entry.1.max(hi));
                    }
                }
                if c.read.len() >= pieces as usize && (first..first + pieces).all(|p| c.read.contains(&p)) {
                    fully_drained.push((first, pieces));
                }
            }
            for key in fully_drained {
                cc.ranges.remove(&key);
            }
            if cc.ranges.is_empty() {
                dead_copies.push(copy);
            }
            if !per_piece.is_empty() {
                flushed_pieces += per_piece.len() as u64;
                let mut spans: Vec<CardSpan> = Vec::new();
                for (piece, (lo, hi)) in per_piece {
                    match spans.last_mut() {
                        Some(last) if last.first + last.pieces == piece && last.to as usize == lo => {
                            last.pieces += 1;
                            last.to = hi as u32;
                        }
                        _ => spans.push(shadow.card_run(lo, hi)),
                    }
                }
                out.push((shadow, spans));
            }
        }
        for copy in dead_copies {
            self.cold.remove(&copy);
        }
        if flushed_pieces > 0 {
            LEAN_STATS[lean_stat::FLUSHED].fetch_add(flushed_pieces, Ordering::Relaxed);
        }
        out
    }
}

/// Logs per-frame [`Lean`] statistics when `VICTORY_CARD_COMPARE_EVERY` is set.
pub(super) fn lean_line(frames: f64) {
    let Some(every) = every() else {
        return;
    };
    let s: Vec<f64> = LEAN_STATS.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "declared ranges read whole once in {every} submissions (VICTORY_CARD_COMPARE_EVERY, hot for {} submissions) per frame: {:.1} read whole, \
         {:.1} read in their hot pieces only, {:.0} pieces read of those, {:.0} left; {:.1} pieces left so compared ahead of \
         sends that hash them again, {:.1} of them found changed, {:.1} fetched whole for want of room, {:.1} cold pieces flushed on readback",
        hot_span(),
        s[0],
        s[1],
        s[2],
        s[3],
        s[lean_stat::AHEAD],
        s[lean_stat::AHEAD_FOUND],
        s[lean_stat::AHEAD_UNCOMPARED],
        s[lean_stat::FLUSHED],
    );
}

#[cfg(test)]
mod tests {
    use std::sync::Weak;

    use super::Lean;

    #[test]
    fn a_range_is_read_whole_once_in_so_many_submissions_and_in_its_hot_pieces_between() {
        let mut lean = Lean::default();
        const B: (u32, u32) = (0, 0);
        assert_eq!(lean.plan(10, 30, 90, 7, Weak::new(), 0, 100, 8, B, false), None);
        assert_eq!(
            lean.plan(11, 30, 90, 7, Weak::new(), 0, 100, 8, B, false),
            Some(vec![false; 8]),
            "nothing found changed yet"
        );
        // Another range of the same copy has its own count.
        assert_eq!(lean.plan(11, 30, 90, 7, Weak::new(), 0, 0, 4, B, false), None);
        // A piece found changed stays hot for the span.
        lean.found(7, 103, 11);
        lean.found(7, 2, 11);
        let mut hot = vec![false; 8];
        hot[3] = true;
        assert_eq!(lean.plan(12, 30, 90, 7, Weak::new(), 0, 100, 8, B, false), Some(hot.clone()));
        assert_eq!(lean.plan(39, 30, 90, 7, Weak::new(), 0, 100, 8, B, false), Some(hot.clone()));
        assert_eq!(
            lean.plan(40, 30, 90, 7, Weak::new(), 0, 100, 8, B, false),
            None,
            "thirty submissions after the last whole one"
        );
        assert_eq!(lean.plan(41, 30, 90, 7, Weak::new(), 0, 100, 8, B, false), Some(hot));
        // Past the span it becomes cold again.
        assert_eq!(lean.plan(41 + 61, 30, 90, 7, Weak::new(), 0, 100, 8, B, false), None);
        assert_eq!(
            lean.plan(41 + 62, 30, 90, 7, Weak::new(), 0, 100, 8, B, false),
            Some(vec![false; 8])
        );
        // Another copy is tracked independently.
        assert_eq!(lean.plan(12, 30, 90, 8, Weak::new(), 0, 100, 8, B, false), None);
    }

    #[test]
    fn pieces_left_by_a_compare_are_compared_ahead_of_a_send_once() {
        let mut lean = Lean::default();
        assert_eq!(lean.plan(1, 30, 90, 7, Weak::new(), 0, 10, 8, (100, 900), false), None);
        assert!(lean.ahead(7, Some(&[(0, 100)])).is_empty(), "read whole after its lists");
        assert_eq!(
            lean.plan(2, 30, 90, 7, Weak::new(), 0, 10, 8, (100, 900), false),
            Some(vec![false; 8])
        );
        assert!(lean.ahead(8, None).is_empty(), "another copy");
        assert_eq!(
            lean.ahead(7, Some(&[(0, 11), (12, 14), (17, 40)])),
            vec![(10, 100, 900), (12, 100, 900), (13, 100, 900), (17, 100, 900)]
        );
        assert!(lean.ahead(7, Some(&[(10, 11)])).is_empty(), "compared already");
        // Declared again: its pieces may be written again.
        assert_eq!(
            lean.plan(3, 30, 90, 7, Weak::new(), 0, 10, 8, (100, 900), false),
            Some(vec![false; 8])
        );
        assert_eq!(lean.ahead(7, Some(&[(10, 11)])), vec![(10, 100, 900)]);
        // Two ranges hold a piece: returns union of offsets.
        assert_eq!(lean.plan(3, 30, 90, 7, Weak::new(), 0, 12, 2, (2000, 3000), false), None);
        assert_eq!(
            lean.plan(4, 30, 90, 7, Weak::new(), 0, 12, 2, (2000, 3000), false),
            Some(vec![false; 2])
        );
        assert_eq!(lean.ahead(7, Some(&[(12, 13)])), vec![(12, 100, 3000)]);
        // All hot: read after its lists, nothing left.
        lean.found(7, 12, 4);
        lean.found(7, 13, 4);
        assert_eq!(
            lean.plan(5, 30, 90, 7, Weak::new(), 0, 12, 2, (2000, 3000), false),
            Some(vec![true; 2])
        );
        assert_eq!(lean.ahead(7, Some(&[(13, 14)])), vec![(13, 100, 900)]);
        // Read whole: nothing left of it.
        assert_eq!(lean.plan(32, 30, 90, 7, Weak::new(), 0, 10, 8, (100, 900), false), None);
        assert!(lean.ahead(7, None).is_empty());
    }

    /// One 4 KiB page in the randomized model: shader-written bytes and CPU-sent bytes.
    type PageCells = (u64, u64);

    /// Models `Lean` + 4 KiB page compare masks (`CARD_FETCH_PAGES`) + `ahead` +
    /// `flush_cold` on CPU readbacks/settles over randomized GPU writes, CPU sends,
    /// and landings.
    fn lean_page_model(seed: u64, every: u64, fix_ahead: bool, fix_readback: bool) -> Result<u32, String> {
        const PIECES: usize = 10;
        const PAGES_PER_PIECE: usize = 16;
        const TOTAL_PAGES: usize = PIECES * PAGES_PER_PIECE;
        const RANGES: [(u32, u32); 4] = [(0, 10), (2, 3), (5, 4), (8, 2)];
        const TITLE_START: u64 = 0x1000_0000;
        type Line = std::collections::VecDeque<(u64, Vec<(u32, u32)>, Vec<(u32, u32)>)>;

        let mut seed = seed | 1;
        let mut rand = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut lean = Lean::default();
        let mut card = [(0u64, 0u64); TOTAL_PAGES];
        let mut stored = [(0u64, 0u64); TOTAL_PAGES];
        let mut held = [(0u64, 0u64); TOTAL_PAGES];
        let mut title = [(0u64, 0u64); TOTAL_PAGES];

        let compare_pages = |pieces: &[u32], card: &[PageCells; TOTAL_PAGES], stored: &mut [PageCells; TOTAL_PAGES]| -> Vec<(u32, u32)> {
            let mut out = Vec::new();
            for &p in pieces {
                let mut mask = 0u32;
                for j in 0..PAGES_PER_PIECE {
                    let idx = p as usize * PAGES_PER_PIECE + j;
                    if card[idx] != stored[idx] {
                        mask |= 1u32 << j;
                    }
                    stored[idx] = card[idx];
                }
                if mask != 0 {
                    out.push((p, mask));
                }
            }
            out
        };

        let mut version = 0u64;
        let mut dirty_pages: Vec<usize> = Vec::new();
        // Every shader write: (page, version, flight).
        let mut writes: Vec<(usize, u64, u64)> = Vec::new();
        let mut line: Line = Default::default();
        let mut landings = 0u32;

        let mut land = |line: &mut Line,
                        card: &[PageCells; TOTAL_PAGES],
                        held: &mut [PageCells; TOTAL_PAGES],
                        title: &mut [PageCells; TOTAL_PAGES],
                        lean: &mut Lean,
                        writes: &[(usize, u64, u64)]|
         -> Result<(), String> {
            while let Some((flight, flagged, wholes)) = line.pop_front() {
                for &(p, mask) in &flagged {
                    for j in 0..PAGES_PER_PIECE {
                        if (mask >> j) & 1 != 0 {
                            let idx = p as usize * PAGES_PER_PIECE + j;
                            if card[idx].0 != held[idx].0 {
                                title[idx].0 = card[idx].0;
                                held[idx].0 = card[idx].0;
                            }
                        }
                    }
                    lean.found(1, p, flight);
                }
                for &(first, pieces) in &wholes {
                    let lo_page = first as usize * PAGES_PER_PIECE;
                    let hi_page = (first + pieces) as usize * PAGES_PER_PIECE;
                    if let Some(&(pg, v, by)) = writes
                        .iter()
                        .find(|&&(pg, v, by)| by <= flight && lo_page <= pg && pg < hi_page && title[pg].0 < v)
                    {
                        return Err(format!(
                            "flight {flight} read range {first}+{pieces} whole, flight {by}'s write {v} on page {pg} missing from title memory"
                        ));
                    }
                }
                landings += 1;
            }
            Ok(())
        };

        let mut number = 0u64;
        for _ in 0..600 {
            number += 1;
            // Random CPU writes to 4 KiB pages.
            if rand(3) != 0 {
                let pg = rand(TOTAL_PAGES as u64) as usize;
                version += 1;
                title[pg].1 = version;
                held[pg].1 = version;
                if !dirty_pages.contains(&pg) {
                    dirty_pages.push(pg);
                }
            }

            let mut flagged: Vec<(u32, u32)> = Vec::new();
            // Ahead compares before sends overwrite stored hashes in mode 0.
            if fix_ahead && !dirty_pages.is_empty() {
                let mut runs: Vec<(u32, u32)> = dirty_pages
                    .iter()
                    .map(|&pg| {
                        let p = (pg / PAGES_PER_PIECE) as u32;
                        (p, p + 1)
                    })
                    .collect();
                runs.sort_unstable();
                runs.dedup();
                let ahead_pieces: Vec<u32> = lean.ahead(1, Some(&runs)).into_iter().map(|a| a.0).collect();
                flagged.extend(compare_pages(&ahead_pieces, &card, &mut stored));
            }
            // CPU sends update card & stored hashes in mode 0.
            for pg in dirty_pages.drain(..) {
                card[pg].1 = held[pg].1;
                stored[pg] = card[pg];
            }

            // Optional CPU readback of a random page or full fence settle.
            if fix_readback && rand(12) == 0 {
                land(&mut line, &card, &mut held, &mut title, &mut lean, &writes)?;
                let target_pg = rand(TOTAL_PAGES as u64) as usize;
                let addr = TITLE_START as usize + target_pg * 4096;
                if lean.cold_overlaps(addr, addr + 4096) {
                    let p = (target_pg / PAGES_PER_PIECE) as u32;
                    let flushed: Vec<u32> = lean.ahead(1, Some(&[(p, p + 1)])).into_iter().map(|a| a.0).collect();
                    let fl_flagged = compare_pages(&flushed, &card, &mut stored);
                    for (fp, mask) in fl_flagged {
                        for j in 0..PAGES_PER_PIECE {
                            if (mask >> j) & 1 != 0 {
                                let idx = fp as usize * PAGES_PER_PIECE + j;
                                if card[idx].0 != held[idx].0 {
                                    title[idx].0 = card[idx].0;
                                    held[idx].0 = card[idx].0;
                                }
                            }
                        }
                        lean.found(1, fp, number);
                    }
                }
                if title[target_pg].0 != card[target_pg].0 {
                    return Err(format!(
                        "late readback at step {number}: page {target_pg} holds {} on card and {} in title",
                        card[target_pg].0, title[target_pg].0
                    ));
                }
            }

            let mut ranges: Vec<(u32, u32)> = (0..1 + rand(2))
                .map(|_| RANGES[rand(RANGES.len() as u64) as usize])
                .collect();
            ranges.dedup();
            let mut read: Vec<u32> = Vec::new();
            let mut wholes = Vec::new();
            for &(first, pieces) in &ranges {
                let bytes = (first * 65536, (first + pieces) * 65536);
                match lean.plan(number, every, 6, 1, Weak::new(), TITLE_START, first, pieces, bytes, false) {
                    None => {
                        read.extend(first..first + pieces);
                        wholes.push((first, pieces));
                    }
                    Some(chosen) => {
                        read.extend((first..first + pieces).zip(chosen).filter(|(_, c)| *c).map(|(p, _)| p));
                    }
                }
            }
            read.sort_unstable();
            read.dedup();

            // Randomized GPU writes across 4 KiB pages within declared ranges.
            for &(first, pieces) in &ranges {
                for p in first..first + pieces {
                    if rand(4) == 0 {
                        let pg = p as usize * PAGES_PER_PIECE + rand(PAGES_PER_PIECE as u64) as usize;
                        version += 1;
                        card[pg].0 = version;
                        writes.push((pg, version, number));
                    }
                }
            }
            flagged.extend(compare_pages(&read, &card, &mut stored));
            line.push_back((number, flagged, wholes));
            if rand(3) == 0 {
                land(&mut line, &card, &mut held, &mut title, &mut lean, &writes)?;
            }
        }

        // Final whole pass on all ranges with no new CPU sends.
        for _ in 0..2 {
            number += every;
            let mut read = Vec::new();
            let mut wholes = Vec::new();
            for &(first, pieces) in &RANGES {
                if lean
                    .plan(
                        number,
                        every,
                        6,
                        1,
                        Weak::new(),
                        TITLE_START,
                        first,
                        pieces,
                        (first * 65536, (first + pieces) * 65536),
                        false,
                    )
                    .is_none()
                {
                    read.extend(first..first + pieces);
                    wholes.push((first, pieces));
                }
            }
            read.sort_unstable();
            read.dedup();
            let flagged = compare_pages(&read, &card, &mut stored);
            line.push_back((number, flagged, wholes));
            land(&mut line, &card, &mut held, &mut title, &mut lean, &writes)?;
        }
        if let Some(pg) = (0..TOTAL_PAGES).find(|&pg| title[pg].0 != card[pg].0) {
            return Err(format!(
                "at end page {pg} holds shader write {} on card and {} in title",
                card[pg].0, title[pg].0
            ));
        }
        Ok(landings)
    }

    #[test]
    fn no_write_is_lost_or_read_late_over_randomized_sequences_with_cadence_8_and_30() {
        let seeds = [
            0x9e37_79b9_7f4a_7c15u64,
            0x2545_f491_4f6c_dd1d,
            0xd1b5_4a32_d192_ed03,
            7,
            12345,
            99,
            31337,
        ];
        for every in [1u64, 2, 3, 5, 8, 30] {
            for &seed in &seeds {
                let landed = lean_page_model(seed, every, true, true);
                assert!(
                    landed.as_ref().is_ok_and(|&n| n > 100),
                    "every {every}, seed {seed}: {landed:?}"
                );
            }
        }
        let caught = seeds
            .iter()
            .any(|&seed| [8u64, 30].iter().any(|&every| lean_page_model(seed, every, false, false).is_err()));
        assert!(caught, "without AHEAD, randomized sequences detect lost GPU writes");
    }

    #[test]
    fn warp_cadence_8_and_30_with_page_hashes_lose_no_gpu_writes() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;
        use crate::host::{CARD_COMPARE_PAGES, INFLIGHT_NONE, INFLIGHT_SLOT, card_fetch_pages_source};
        const PIECE: usize = 64 << 10;

        let Ok(adapter) = crate::host::warp_adapter() else {
            return;
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: WARP adapter from `warp_adapter()`.
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return;
        }
        let device = device.unwrap();

        let compile = |src: &str| -> (ID3D12RootSignature, ID3D12PipelineState) {
            let mut code: Option<ID3DBlob> = None;
            unsafe {
                D3DCompile(
                    src.as_ptr().cast(),
                    src.len(),
                    windows::core::s!("lean warp test"),
                    None,
                    None,
                    windows::core::s!("main"),
                    windows::core::s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    None,
                )
                .unwrap();
                let code = code.unwrap();
                let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
                let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).unwrap();
                let pso: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: bytes.as_ptr().cast(),
                            BytecodeLength: bytes.len(),
                        },
                        ..Default::default()
                    })
                    .unwrap();
                (root, pso)
            }
        };

        let compare = compile(CARD_COMPARE_PAGES);
        let fetch = compile(&card_fetch_pages_source(64));

        // SAFETY: standard D3D12 queue/allocator/list/fence creation on WARP.
        let (queue, allocator, list, fence, event) = unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap();
            (queue, allocator, list, fence, event)
        };

        let make_shared = |bytes: u64| -> (ID3D12Resource, *mut u8, u64) {
            let props = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes.max(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            let mut ptr = std::ptr::null_mut();
            unsafe {
                device
                    .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res)
                    .unwrap();
                let res = res.unwrap();
                res.Map(0, None, Some(&mut ptr)).unwrap();
                let gpu = res.GetGPUVirtualAddress();
                (res, ptr.cast(), gpu)
            }
        };

        const PIECES: usize = 6;
        const SIZE: usize = PIECES * PIECE;
        const SLOTS: u32 = 32;
        let (_now, now_ptr, now_gpu) = make_shared(SIZE as u64);
        let (_hashes, hashes_ptr, hashes_gpu) = make_shared(crate::shadow::card_hash_bytes_of(SIZE as u64, true));
        let (_differs, differs_ptr, differs_gpu) = make_shared(64 * 4);
        let (_table, table_ptr, table_gpu) = make_shared(4 + 64 * 4);
        let (_fetched, fetched_ptr, fetched_gpu) = make_shared(INFLIGHT_SLOT * u64::from(SLOTS));
        let mut fence_val = 0u64;

        for every in [8u64, 30] {
            let mut lean = Lean::default();
            let mut held = vec![0u8; SIZE];
            let mut title = vec![0u8; SIZE];
            let mut seed = 0x5eed_1234_u64 ^ every;
            let mut rand = |n: u64| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed % n
            };
            unsafe {
                std::ptr::write_bytes(now_ptr, 0, SIZE);
                std::ptr::write_bytes(hashes_ptr, 0, crate::shadow::card_hash_bytes_of(SIZE as u64, true) as usize);
                table_ptr.cast::<u32>().write_volatile(0);
            }

            let run_pass = |fence_val: &mut u64,
                            compare_ops: &[(u32, u32, u32, u32)],
                            fetch_ops: &[(u32, u32, u32)]| {
                if compare_ops.is_empty() && fetch_ops.is_empty() {
                    return;
                }
                unsafe {
                    allocator.Reset().unwrap();
                    list.Reset(&allocator, None).unwrap();
                    if !compare_ops.is_empty() {
                        list.SetComputeRootSignature(&compare.0);
                        list.SetPipelineState(&compare.1);
                        list.SetComputeRootShaderResourceView(1, now_gpu);
                        list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                        list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                        for &(first, pieces, out_at, mode) in compare_ops {
                            let c = [first, 0u32, SIZE as u32, pieces, out_at * 4, mode];
                            list.SetComputeRoot32BitConstants(0, 6, c.as_ptr().cast(), 0);
                            list.Dispatch(pieces, 1, 1);
                        }
                    }
                    if !fetch_ops.is_empty() {
                        let uav = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                    pResource: std::mem::ManuallyDrop::new(None),
                                }),
                            },
                        };
                        list.ResourceBarrier(&[uav]);
                        list.SetComputeRootSignature(&fetch.0);
                        list.SetPipelineState(&fetch.1);
                        list.SetComputeRootUnorderedAccessView(2, differs_gpu);
                        list.SetComputeRootUnorderedAccessView(3, table_gpu);
                        list.SetComputeRootUnorderedAccessView(4, fetched_gpu);
                        for &(first, pieces, out_at) in fetch_ops {
                            let landed = table_ptr.cast::<u32>().read_volatile();
                            let c = [first, 0u32, SIZE as u32, pieces, out_at * 4, landed, SLOTS, pieces];
                            list.SetComputeRoot32BitConstants(0, 8, c.as_ptr().cast(), 0);
                            list.SetComputeRootShaderResourceView(1, now_gpu);
                            list.Dispatch(pieces, 1, 1);
                        }
                    }
                    list.Close().unwrap();
                    let cmd: ID3D12CommandList = list.cast().unwrap();
                    queue.ExecuteCommandLists(&[Some(cmd)]);
                    *fence_val += 1;
                    queue.Signal(&fence, *fence_val).unwrap();
                    fence.SetEventOnCompletion(*fence_val, event).unwrap();
                    windows::Win32::System::Threading::WaitForSingleObject(event, windows::Win32::System::Threading::INFINITE);
                }
            };

            // Initial mode-0 hash of whole buffer.
            run_pass(&mut fence_val, &[(0, PIECES as u32, 0, 0)], &[]);

            let ranges = [(0u32, PIECES as u32), (1, 3), (3, 3)];
            let mut val = 1u8;
            for step in 1..=96u64 {
                // CPU dirty write to a random 4 KiB page.
                let mut ops = Vec::new();
                let mut ahead_ranges = Vec::new();
                if rand(3) != 0 {
                    let p = rand(PIECES as u64) as u32;
                    let pg = rand(16) as usize;
                    let off = p as usize * PIECE + pg * 4096 + (rand(64) as usize * 4);
                    val = val.wrapping_add(1).max(1);
                    let ahead = lean.ahead(1, Some(&[(p, p + 1)]));
                    if !ahead.is_empty() {
                        ahead_ranges.push((p, 1u32, 0u32));
                        run_pass(&mut fence_val, &[(p, 1, 0, 2)], &[]);
                    }
                    // Apply CPU write to card/title/held and rehash mode 0.
                    held[off] = val;
                    title[off] = val;
                    unsafe { now_ptr.add(off).write_volatile(val) };
                    run_pass(&mut fence_val, &[(p, 1, 63, 0)], &[]);
                }

                let (first, pieces) = ranges[rand(ranges.len() as u64) as usize];
                let mut at = ahead_ranges.iter().map(|r| r.1).sum::<u32>();
                let chosen = lean.plan(
                    step,
                    every,
                    12,
                    1,
                    Weak::new(),
                    0,
                    first,
                    pieces,
                    (first * PIECE as u32, (first + pieces) * PIECE as u32),
                    false,
                );
                let mut planned = ahead_ranges;
                match chosen {
                    None => {
                        planned.push((first, pieces, at));
                        ops.push((first, pieces, at, 2));
                    }
                    Some(mask) => {
                        for (i, &c) in mask.iter().enumerate() {
                            if c {
                                let p = first + i as u32;
                                planned.push((p, 1, at));
                                ops.push((p, 1, at, 2));
                                at += 1;
                            }
                        }
                    }
                }

                // Simulated GPU writes in declared range.
                for _ in 0..2 {
                    if rand(3) == 0 {
                        let p = first + rand(u64::from(pieces)) as u32;
                        let pg = rand(16) as usize;
                        let off = p as usize * PIECE + pg * 4096 + (rand(64) as usize * 4);
                        val = val.wrapping_add(1).max(1);
                        unsafe { now_ptr.add(off).write_volatile(val) };
                    }
                }

                // Run compare (for `ops`) + CARD_FETCH (for both `ahead` and `ops`) on WARP.
                if !planned.is_empty() {
                    run_pass(&mut fence_val, &ops, &planned);
                    for &(p0, cnt, base_at) in &planned {
                        for i in 0..cnt {
                            let idx = (base_at + i) as usize;
                            let mask = unsafe { differs_ptr.cast::<u32>().add(idx).read_volatile() };
                            let ticket = unsafe { table_ptr.cast::<u32>().add(1 + idx).read_volatile() };
                            if mask != 0 {
                                assert_ne!(ticket, INFLIGHT_NONE);
                                let piece = p0 + i;
                                let slot_ptr = unsafe { fetched_ptr.add((ticket % SLOTS) as usize * INFLIGHT_SLOT as usize) };
                                for j in 0..16 {
                                    if (mask >> j) & 1 != 0 {
                                        let pg_off = j * 4096;
                                        let abs_off = piece as usize * PIECE + pg_off;
                                        let slot_slice = unsafe { std::slice::from_raw_parts(slot_ptr.add(pg_off), 4096) };
                                        for k in 0..4096 {
                                            if slot_slice[k] != held[abs_off + k] {
                                                title[abs_off + k] = slot_slice[k];
                                                held[abs_off + k] = slot_slice[k];
                                            }
                                        }
                                    }
                                }
                                lean.found(1, piece, step);
                            }
                        }
                    }
                }
            }

            // Final whole compare of entire buffer so every cold piece settles.
            let step = 96 + every;
            assert!(lean.plan(step, every, 12, 1, Weak::new(), 0, 0, PIECES as u32, (0, SIZE as u32), false).is_none());
            run_pass(&mut fence_val, &[(0, PIECES as u32, 0, 2)], &[(0, PIECES as u32, 0)]);
            for p in 0..PIECES {
                let mask = unsafe { differs_ptr.cast::<u32>().add(p).read_volatile() };
                let ticket = unsafe { table_ptr.cast::<u32>().add(1 + p).read_volatile() };
                if mask != 0 {
                    assert_ne!(ticket, INFLIGHT_NONE);
                    let slot_ptr = unsafe { fetched_ptr.add((ticket % SLOTS) as usize * INFLIGHT_SLOT as usize) };
                    for j in 0..16 {
                        if (mask >> j) & 1 != 0 {
                            let pg_off = j * 4096;
                            let abs_off = p * PIECE + pg_off;
                            let slot_slice = unsafe { std::slice::from_raw_parts(slot_ptr.add(pg_off), 4096) };
                            for k in 0..4096 {
                                if slot_slice[k] != held[abs_off + k] {
                                    title[abs_off + k] = slot_slice[k];
                                    held[abs_off + k] = slot_slice[k];
                                }
                            }
                        }
                    }
                }
            }
            let gpu_final = unsafe { std::slice::from_raw_parts(now_ptr, SIZE) };
            if let Some(i) = (0..SIZE).find(|&i| title[i] != gpu_final[i]) {
                panic!(
                    "cadence {every}: mismatch at byte {i} (piece {}, page {}): title={}, held={}, gpu={}",
                    i / PIECE,
                    (i % PIECE) / 4096,
                    title[i],
                    held[i],
                    gpu_final[i]
                );
            }
        }

        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(event);
        }
    }
}
