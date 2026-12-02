//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! Writes into physical pages through another view are seen too: the
//! runtime tells us the views of the pages it wrote itself ([`writing`],
//! xmem's `write_physical` and DirectStorage's page destinations), and a
//! write by the title through any view of a guarded page faults like one
//! at the guarded address (the guard makes every view of the page
//! read-only, [`open`] gives them all back; not a page of more than
//! [`MANY_VIEWS`] views). A
//! system call writing into a guarded block fails (none is known to).
//!
//! With `VICTORY_LIGHT_REFRESH` a block that is read-only by our hand,
//! unwritten since, and whose earlier writes are all in the journal has a
//! bit ([`PUBLISHED`]): a range whose blocks all have theirs is answered
//! from the journal alone, with no lock of the guards and no kernel call
//! ([`light`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

/// Pages per journal shard: `1 << SHARD_SHIFT` 64 KiB pages (64 MiB), striped
/// across [`SHARDS`] shards.
const SHARD_SHIFT: u32 = 10;
const SHARDS: usize = 64;
const NOTE_GROUP: usize = 64;
const NOTE_GROUPS: usize = (1 << SHARD_SHIFT) / NOTE_GROUP;

fn shard_of(page: usize) -> usize {
    (page >> SHARD_SHIFT) % SHARDS
}

/// Bitmask of shards covering pages `[first, last)`.
fn shards_of(first: usize, last: usize) -> u64 {
    if first >= last {
        return 0;
    }
    let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
    if b - a + 1 >= SHARDS {
        return u64::MAX;
    }
    (a..=b).fold(0, |m, piece| m | 1 << (piece % SHARDS))
}

/// Bitmask of shards containing `pages`.
fn shards_of_pages(pages: impl IntoIterator<Item = usize>) -> u64 {
    pages.into_iter().fold(0, |m, page| m | 1 << shard_of(page))
}

/// Per-page write-asking numbers split into [`SHARDS`] independently locked
/// shards. Held through [`JOURNAL`]: under an exclusive [`JOURNAL`] write lock,
/// callers mutate shards directly via `&mut self`; under a shared [`JOURNAL`]
/// read lock, readers inspect one shard at a time and writers lock the exact
/// shard mask via [`Notes::hold`].
struct Notes([RwLock<Shard>; SHARDS]);

struct Shard {
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Highest asking number noted in this shard.
    max_note: u64,
    /// Upper bounds for groups of 64 pages. Addresses in different stripes
    /// can share a bound, so only a negative check may use it directly.
    group_notes: [u64; NOTE_GROUPS],
}

impl Shard {
    const fn new() -> Shard {
        Shard {
            written: BTreeMap::new(),
            max_note: 0,
            group_notes: [0; NOTE_GROUPS],
        }
    }

    /// Notes `page` written at asking `now`. Notes only advance monotonically so
    /// concurrent shared-journal askings finishing out of order never regress a
    /// newer note. Returns the previous note (0 if none).
    fn note(&mut self, page: usize, now: u64) -> u64 {
        let before = if guard_answer_lean() {
            match self.written.entry(page) {
                std::collections::btree_map::Entry::Occupied(mut e) => {
                    let prev = *e.get();
                    if now > prev {
                        *e.get_mut() = now;
                    }
                    prev
                }
                std::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(now);
                    0
                }
            }
        } else {
            let before = self.written.get(&page).copied().unwrap_or(0);
            self.written.insert(page, before.max(now));
            before
        };
        self.max_note = self.max_note.max(now);
        if cfg!(test) || watch_lean() || answer_lean() || guard_answer_lean() {
            let group = &mut self.group_notes[page / NOTE_GROUP % NOTE_GROUPS];
            *group = (*group).max(now);
        }
        before
    }
}

fn collect_shard_for_copy(
    shard: &Shard,
    from_p: usize,
    to_p: usize,
    first: usize,
    taken: Option<(&[u64], u64)>,
    out: &mut Vec<(usize, u64)>,
) {
    let Some((taken, ranged)) = taken else {
        out.extend(shard.written.range(from_p..to_p).map(|(&p, &w)| (p, w)));
        return;
    };
    if shard.max_note <= ranged {
        let skipped_groups =
            ((to_p - 1) / NOTE_GROUP).saturating_sub(from_p / NOTE_GROUP) as u64 + 1;
        add_answer_lean_counts(0, skipped_groups, 0, 0);
        return;
    }
    let mut g = from_p;
    let mut groups_skipped = 0u64;
    let mut groups_scanned = 0u64;
    let mut pages_skipped = 0u64;
    while g < to_p {
        let ge = to_p.min((g / NOTE_GROUP + 1) * NOTE_GROUP);
        let upper = shard.group_notes[g / NOTE_GROUP % NOTE_GROUPS];
        if upper > ranged && taken[g - first..ge - first].iter().any(|&t| t < upper) {
            groups_scanned += 1;
            for (&p, &w) in shard.written.range(g..ge) {
                if w > taken[p - first].max(ranged) {
                    out.push((p, w));
                } else {
                    pages_skipped += 1;
                }
            }
        } else {
            groups_skipped += 1;
        }
        g = ge;
    }
    add_answer_lean_counts(0, groups_skipped, groups_scanned, pages_skipped);
}

impl Notes {
    const fn new() -> Notes {
        Notes([const { RwLock::new(Shard::new()) }; SHARDS])
    }

    fn shard_mut(&mut self, page: usize) -> &mut Shard {
        self.0[shard_of(page)]
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn read(&self, shard: usize) -> std::sync::RwLockReadGuard<'_, Shard> {
        if let Ok(s) = self.0[shard].try_read() {
            return s;
        }
        let began = std::time::Instant::now();
        let s = self.0[shard].read().unwrap_or_else(|e| e.into_inner());
        port7_waited(P7_PART_WAITS, began);
        s
    }

    fn note(&mut self, page: usize, now: u64) -> u64 {
        self.shard_mut(page).note(page, now)
    }

    fn copied_is_current(&self, first: usize, last: usize, taken: &[u64], ranged: u64) -> bool {
        let mut from = first;
        while from < last {
            let shard_end = ((from >> SHARD_SHIFT) + 1) << SHARD_SHIFT;
            let to = last.min(shard_end);
            let shard = self.read(shard_of(from));
            while from < to {
                let end = to.min((from / NOTE_GROUP + 1) * NOTE_GROUP);
                let upper = shard.group_notes[from / NOTE_GROUP % NOTE_GROUPS];
                if upper > ranged
                    && taken[from - first..end - first].iter().any(|&tick| tick < upper)
                    && shard.written.range(from..end).any(|(&page, &write)| write > taken[page - first].max(ranged))
                {
                    return false;
                }
                from = end;
            }
        }
        true
    }

    /// Visits notes of `[first, last)` in ascending page order until `each`
    /// returns `false`, reading one shard at a time.
    fn each(&self, first: usize, last: usize, mut each: impl FnMut(usize, u64) -> bool) -> bool {
        if answer_lean() {
            if let Some(done) = try_for_each_piece(first, last, |from, to| {
                let s = self.read(shard_of(from));
                s.written.range(from..to).all(|(&p, &w)| each(p, w))
            }) {
                return done;
            }
            let mut all: Vec<(usize, u64)> = Vec::new();
            for shard in 0..SHARDS {
                all.extend(
                    self.read(shard)
                        .written
                        .range(first..last)
                        .map(|(&p, &w)| (p, w)),
                );
            }
            all.sort_unstable();
            return all.into_iter().all(|(p, w)| each(p, w));
        }
        match pieces(first, last) {
            Some(pieces) => pieces.into_iter().all(|(from, to)| {
                let s = self.read(shard_of(from));
                s.written.range(from..to).all(|(&p, &w)| each(p, w))
            }),
            None => {
                let mut all: Vec<(usize, u64)> = Vec::new();
                for shard in 0..SHARDS {
                    all.extend(
                        self.read(shard)
                            .written
                            .range(first..last)
                            .map(|(&p, &w)| (p, w)),
                    );
                }
                all.sort_unstable();
                all.into_iter().all(|(p, w)| each(p, w))
            }
        }
    }

    /// Whether every note in `[first, last)` is at most `since`, without allocating.
    fn all_at_most(&self, first: usize, last: usize, since: u64) -> bool {
        if first >= last {
            return true;
        }
        if first >> SHARD_SHIFT == (last - 1) >> SHARD_SHIFT {
            let s = self.read(shard_of(first));
            return s.max_note <= since || s.written.range(first..last).all(|(_, &w)| w <= since);
        }
        if answer_lean() {
            if let Some(ok) = try_for_each_piece(first, last, |from, to| {
                let s = self.read(shard_of(from));
                s.max_note <= since || s.written.range(from..to).all(|(_, &w)| w <= since)
            }) {
                return ok;
            }
            let mask = shards_of(first, last);
            return (0..SHARDS).filter(|shard| (mask & (1u64 << shard)) != 0).all(|shard| {
                let s = self.read(shard);
                s.max_note <= since || s.written.range(first..last).all(|(_, &w)| w <= since)
            });
        }
        match pieces(first, last) {
            Some(pieces) => pieces.into_iter().all(|(from, to)| {
                let s = self.read(shard_of(from));
                s.max_note <= since || s.written.range(from..to).all(|(_, &w)| w <= since)
            }),
            None => {
                let mask = shards_of(first, last);
                (0..SHARDS).filter(|shard| (mask & (1u64 << shard)) != 0).all(|shard| {
                    let s = self.read(shard);
                    s.max_note <= since || s.written.range(first..last).all(|(_, &w)| w <= since)
                })
            }
        }
    }

    fn collect_for_copy(
        &self,
        first: usize,
        last: usize,
        taken: Option<(&[u64], u64)>,
        out: &mut Vec<(usize, u64)>,
    ) {
        out.clear();
        if first >= last {
            return;
        }
        if try_for_each_piece(first, last, |from, to| {
            let s = self.read(shard_of(from));
            collect_shard_for_copy(&s, from, to, first, taken, out);
            true
        })
        .is_some()
        {
            return;
        }
        for shard in 0..SHARDS {
            let s = self.read(shard);
            if let Some((taken, ranged)) = taken {
                if s.max_note <= ranged {
                    continue;
                }
                for (&p, &w) in s.written.range(first..last) {
                    if w > taken[p - first].max(ranged) {
                        out.push((p, w));
                    }
                }
            } else {
                out.extend(s.written.range(first..last).map(|(&p, &w)| (p, w)));
            }
        }
        out.sort_unstable();
    }

    fn collect_mut_for_copy(
        &mut self,
        first: usize,
        last: usize,
        taken: Option<(&[u64], u64)>,
        out: &mut Vec<(usize, u64)>,
    ) {
        out.clear();
        if first >= last {
            return;
        }
        if try_for_each_piece(first, last, |from, to| {
            let s = self.shard_mut(from);
            collect_shard_for_copy(s, from, to, first, taken, out);
            true
        })
        .is_some()
        {
            return;
        }
        for shard in 0..SHARDS {
            let s = self.0[shard].get_mut().unwrap_or_else(|e| e.into_inner());
            if let Some((taken, ranged)) = taken {
                if s.max_note <= ranged {
                    continue;
                }
                for (&p, &w) in s.written.range(first..last) {
                    if w > taken[p - first].max(ranged) {
                        out.push((p, w));
                    }
                }
            } else {
                out.extend(s.written.range(first..last).map(|(&p, &w)| (p, w)));
            }
        }
        out.sort_unstable();
    }

    /// Notes of `[first, last)` in ascending page order, reading one shard at a time.
    fn range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        if answer_lean() {
            self.collect_for_copy(first, last, None, &mut out);
        } else {
            self.each(first, last, |p, w| {
                out.push((p, w));
                true
            });
        }
        out
    }

    /// Notes of `[first, last)` in ascending page order while holding `&mut self`
    /// (exclusive [`JOURNAL`] write lock), without taking shard locks.
    fn range_mut(&mut self, first: usize, last: usize) -> Vec<(usize, u64)> {
        if answer_lean() {
            let mut out = Vec::new();
            self.collect_mut_for_copy(first, last, None, &mut out);
            return out;
        }
        match pieces(first, last) {
            Some(pieces) => pieces
                .into_iter()
                .flat_map(|(from, to)| {
                    self.shard_mut(from)
                        .written
                        .range(from..to)
                        .map(|(&p, &w)| (p, w))
                        .collect::<Vec<_>>()
                })
                .collect(),
            None => {
                let mut all: Vec<(usize, u64)> = Vec::new();
                for shard in 0..SHARDS {
                    let s = self.0[shard].get_mut().unwrap_or_else(|e| e.into_inner());
                    all.extend(s.written.range(first..last).map(|(&p, &w)| (p, w)));
                }
                all.sort_unstable();
                all
            }
        }
    }

    /// Locks the shards in `shards` in ascending shard index order to prevent
    /// AB/BA deadlocks.
    fn hold(&self, shards: u64, write: bool) -> HeldShards<'_> {
        let mut held = HeldShards {
            shards,
            one_read: None,
            one_write: None,
            read: Vec::new(),
            write: Vec::new(),
        };
        let single = shards.is_power_of_two();
        let mut m = shards;
        while m != 0 {
            let shard = m.trailing_zeros() as usize;
            m &= m - 1;
            let lock = &self.0[shard];
            if write {
                let guard = match lock.try_write() {
                    Ok(g) => g,
                    Err(_) => {
                        let began = std::time::Instant::now();
                        let g = lock.write().unwrap_or_else(|e| e.into_inner());
                        port7_waited(P7_PART_WAITS, began);
                        g
                    }
                };
                if single {
                    held.one_write = Some(guard);
                } else {
                    held.write.push(guard);
                }
            } else {
                let guard = self.read(shard);
                if single {
                    held.one_read = Some(guard);
                } else {
                    held.read.push(guard);
                }
            }
        }
        held
    }
}

/// Visits per-shard contiguous page pieces of `[first, last)` in ascending
/// order without allocating, or returns `None` when the range spans enough
/// pieces that scanning each of the [`SHARDS`] shards once and sorting is cheaper.
fn try_for_each_piece(first: usize, last: usize, mut f: impl FnMut(usize, usize) -> bool) -> Option<bool> {
    if first >= last {
        return Some(true);
    }
    let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
    if b - a >= 4 * SHARDS {
        return None;
    }
    for piece in a..=b {
        let from = first.max(piece << SHARD_SHIFT);
        let to = last.min((piece + 1) << SHARD_SHIFT);
        if !f(from, to) {
            return Some(false);
        }
    }
    Some(true)
}

/// Splits `[first, last)` into per-shard contiguous page pieces in ascending
/// order, or returns `None` when the range spans enough pieces that scanning
/// each of the [`SHARDS`] shards once and sorting is cheaper.
fn pieces(first: usize, last: usize) -> Option<Vec<(usize, usize)>> {
    if first >= last {
        return Some(Vec::new());
    }
    let (a, b) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
    if b - a >= 4 * SHARDS {
        return None;
    }
    Some(
        (a..=b)
            .map(|piece| (first.max(piece << SHARD_SHIFT), last.min((piece + 1) << SHARD_SHIFT)))
            .collect(),
    )
}

/// Held shard guards from [`Notes::hold`].
struct HeldShards<'a> {
    shards: u64,
    one_read: Option<std::sync::RwLockReadGuard<'a, Shard>>,
    one_write: Option<std::sync::RwLockWriteGuard<'a, Shard>>,
    read: Vec<std::sync::RwLockReadGuard<'a, Shard>>,
    write: Vec<std::sync::RwLockWriteGuard<'a, Shard>>,
}

impl HeldShards<'_> {
    fn place(&self, page: usize) -> usize {
        let shard = shard_of(page);
        assert!(self.shards >> shard & 1 != 0, "page {page:#x}: its part is not held");
        (self.shards & ((1u64 << shard) - 1)).count_ones() as usize
    }

    fn shard(&self, page: usize) -> &Shard {
        if let Some(s) = self.one_read.as_deref() {
            debug_assert_eq!(self.place(page), 0);
            return s;
        }
        if let Some(s) = self.one_write.as_deref() {
            debug_assert_eq!(self.place(page), 0);
            return s;
        }
        let at = self.place(page);
        if self.write.is_empty() {
            &self.read[at]
        } else {
            &self.write[at]
        }
    }

    fn note(&mut self, page: usize, now: u64) -> u64 {
        if let Some(s) = self.one_write.as_deref_mut() {
            debug_assert!(self.shards >> shard_of(page) & 1 != 0);
            return s.note(page, now);
        }
        let at = self.place(page);
        self.write[at].note(page, now)
    }

    fn collect_for_copy(
        &self,
        first: usize,
        last: usize,
        taken: Option<(&[u64], u64)>,
        out: &mut Vec<(usize, u64)>,
    ) {
        out.clear();
        if first >= last {
            return;
        }
        if try_for_each_piece(first, last, |from, to| {
            collect_shard_for_copy(self.shard(from), from, to, first, taken, out);
            true
        })
        .is_some()
        {
            return;
        }
        let push_shard = |s: &Shard, out: &mut Vec<(usize, u64)>| {
            if let Some((taken, ranged)) = taken {
                if s.max_note <= ranged {
                    return;
                }
                for (&p, &w) in s.written.range(first..last) {
                    if w > taken[p - first].max(ranged) {
                        out.push((p, w));
                    }
                }
            } else {
                out.extend(s.written.range(first..last).map(|(&p, &w)| (p, w)));
            }
        };
        if let Some(s) = self.one_read.as_deref() {
            push_shard(s, out);
        } else if let Some(s) = self.one_write.as_deref() {
            push_shard(s, out);
        } else if self.write.is_empty() {
            for s in &self.read {
                push_shard(s, out);
            }
        } else {
            for s in &self.write {
                push_shard(s, out);
            }
        }
        out.sort_unstable();
    }

    fn range(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        if answer_lean() {
            let mut out = Vec::new();
            self.collect_for_copy(first, last, None, &mut out);
            return out;
        }
        match pieces(first, last) {
            Some(pieces) => pieces
                .into_iter()
                .flat_map(|(from, to)| {
                    self.shard(from)
                        .written
                        .range(from..to)
                        .map(|(&p, &w)| (p, w))
                })
                .collect(),
            None => {
                let mut all: Vec<(usize, u64)> = if let Some(s) = self.one_read.as_deref() {
                    s.written.range(first..last).map(|(&p, &w)| (p, w)).collect()
                } else if let Some(s) = self.one_write.as_deref() {
                    s.written.range(first..last).map(|(&p, &w)| (p, w)).collect()
                } else if self.write.is_empty() {
                    self.read
                        .iter()
                        .flat_map(|s| s.written.range(first..last))
                        .map(|(&p, &w)| (p, w))
                        .collect()
                } else {
                    self.write
                        .iter()
                        .flat_map(|s| s.written.range(first..last))
                        .map(|(&p, &w)| (p, w))
                        .collect()
                };
                all.sort_unstable();
                all
            }
        }
    }
}

struct Journal {
    /// Numbers the askings; 0 is "never". Atomic so read-lock fast paths
    /// can issue a fresh asking number concurrently without taking the
    /// writer's lock.
    asked: std::sync::atomic::AtomicU64,
    /// Per-page last-written asking number, sharded into [`SHARDS`] parts.
    notes: Notes,
    /// Room for the kernel's answer when holding [`JOURNAL`] exclusively.
    found: Vec<usize>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    /// When set, `ahead` is sorted with no overlapping intervals. Optional
    /// page-use bits are written by parallel refreshes holding a read lock.
    ahead_sorted: bool,
    ahead_used: Vec<Vec<std::sync::atomic::AtomicU64>>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

impl Journal {
    fn covers(&self, first: usize, last: usize) -> bool {
        if !self.ahead_sorted {
            return self.ahead.iter().any(|&(a, b)| a <= first && last <= b);
        }
        let idx = self.ahead.partition_point(|&(_, b)| b <= first);
        self.ahead.get(idx).is_some_and(|&(a, b)| a <= first && last <= b)
    }

    fn used(&self, first: usize, last: usize) {
        if !self.kept || !tracking_ask_once() || first >= last {
            return;
        }
        if !self.ahead_sorted {
            track_queried(first, last);
            return;
        }
        let idx = self.ahead.partition_point(|&(_, b)| b <= first);
        if let Some(words) = self.ahead_used.get(idx) {
            let base = self.ahead[idx].0;
            let (first, last) = (first - base, last - base);
            for word in first / 64..last.div_ceil(64) {
                let bits = in_word(word * 64, first, last);
                use std::sync::atomic::Ordering::Relaxed;
                if words[word].load(Relaxed) & bits != bits {
                    words[word].fetch_or(bits, Relaxed);
                }
            }
        }
    }
}

/// Behind a reader-writer lock: a submission's refreshes, spread over
/// threads (`VICTORY_WIDE_REFRESH`), mostly read the journal for ranges its
/// one asking holds; with a plain lock they waited for one another (26 ms
/// a frame of answers on one thread became 191 ms summed over the threads).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    asked: std::sync::atomic::AtomicU64::new(0),
    notes: Notes::new(),
    found: Vec::new(),
    ahead: Vec::new(),
    ahead_sorted: false,
    ahead_used: Vec::new(),
    ahead_asked: 0,
    kept: false,
});

fn next_asking(j: &Journal) -> u64 {
    j.asked.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1
}

/// The journal's current asking, without starting another.
pub(crate) fn asking_stamp() -> u64 {
    journal().asked.load(std::sync::atomic::Ordering::Acquire)
}

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_read() {
        return j;
    }
    let began = std::time::Instant::now();
    let j = JOURNAL.read().unwrap_or_else(|e| e.into_inner());
    port7_waited(P7_READ_WAITS, began);
    crate::refresh_split::waited(crate::refresh_split::Wait::JournalShared, began);
    j
}

fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    port7_count(P7_ALONE, 1);
    if let Ok(j) = JOURNAL.try_write() {
        return j;
    }
    let began = std::time::Instant::now();
    let j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    port7_waited(P7_ALONE_WAITS, began);
    crate::refresh_split::waited(crate::refresh_split::Wait::JournalAlone, began);
    j
}

/// Renderer port #7 (`VICTORY_PORT_JOURNAL=1`, off by default): shards the
/// write-watch journal's page notes into 64 independently locked parts and
/// runs placed-heap descriptor sync on a background thread with submit-time
/// round requests (`crate::port_journal`).
pub(crate) fn port_journal() -> bool {
    #[cfg(test)]
    if PORT_JOURNAL_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_JOURNAL").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    pub(crate) static PORT_JOURNAL_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    static ON_LANE: bool = std::thread::current().name() == Some("victory-submit");
}

static PORT7: [std::sync::atomic::AtomicU64; 12] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 12];
const P7_ALONE: usize = 0;
const P7_ALONE_WAITS: usize = 1;
const P7_READ_WAITS: usize = 3;
const P7_LANE_WAITS: usize = 5;
const P7_SKIPPED: usize = 7;
const P7_SHARED_NOTES: usize = 8;
const P7_PART_WAITS: usize = 9;

fn port7_count(what: usize, n: u64) {
    PORT7[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

fn port7_waited(what: usize, began: std::time::Instant) {
    let ns = began.elapsed().as_nanos() as u64;
    port7_count(what, 1);
    port7_count(what + 1, ns);
    if what != P7_PART_WAITS && ON_LANE.with(|l| *l) {
        port7_count(P7_LANE_WAITS, 1);
        port7_count(P7_LANE_WAITS + 1, ns);
    }
}

/// Renderer port #7's journal counters, reset and returned for frame logging.
pub(crate) struct Port7Counts([u64; 12]);

pub(crate) fn port_journal_counts() -> Port7Counts {
    Port7Counts(std::array::from_fn(|i| {
        PORT7[i].swap(0, std::sync::atomic::Ordering::Relaxed)
    }))
}

impl Port7Counts {
    pub(crate) fn per_frame(&self, frames: f64) -> String {
        let n = |i: usize| self.0[i] as f64 / frames;
        let ms = |i: usize| self.0[i] as f64 / 1e6 / frames;
        format!(
            "the lane waited for its lock {:.1} times, {:.2} ms; all threads waited to take it alone {:.1} times ({:.2} ms) of {:.1} \
             takings alone, shared {:.1} times ({:.2} ms); {:.1} takings alone found needless, {:.1} notings done shared, {:.1} waits \
             for a part ({:.2} ms)",
            n(P7_LANE_WAITS),
            ms(P7_LANE_WAITS + 1),
            n(P7_ALONE_WAITS),
            ms(P7_ALONE_WAITS + 1),
            n(P7_ALONE),
            n(P7_READ_WAITS),
            ms(P7_READ_WAITS + 1),
            n(P7_SKIPPED),
            n(P7_SHARED_NOTES),
            n(P7_PART_WAITS),
            ms(P7_PART_WAITS + 1),
        )
    }
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    ask_ahead_held(ranges, false);
}

fn ask_ahead_held(ranges: &[(usize, usize)], held: bool) {
    let parallel = prep_watch_parallel();
    if parallel && ask_once_kept() {
        return;
    }
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1 && !refused_as_view(r.0 / BLOCK, r.1.div_ceil(BLOCK)))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    if port_journal() && journal().kept {
        return;
    }
    // `held`: the caller already holds these spans (and the publish lock).
    let _publish = if held { None } else { ask_publish() };
    let _all = if held { None } else { Some(hold_kernel_spans(&pieces, AHEAD_GAP, false)) };
    if parallel {
        if journal().kept {
            return;
        }
        let (asked, written) = ask_disjoint_groups(pieces, AHEAD_GAP, false, false, false);
        if port_journal() {
            let now = note_shared(&written);
            let mut j = journal_mut();
            if !j.kept {
                j.ahead_asked = now;
                j.ahead = asked;
            }
            return;
        }
        let mut j = journal_mut();
        if !j.kept {
            let now = next_asking(&j);
            j.ahead_asked = now;
            j.ahead = asked;
            for page in written {
                j.notes.note(page, now);
            }
        }
        return;
    }
    if port_journal() {
        if journal().kept {
            return;
        }
        let (mut asked, mut written) = (Vec::new(), Vec::new());
        let mut i = 0;
        while i < pieces.len() {
            let first = pieces[i].0;
            let mut last = pieces[i].1;
            let mut k = i + 1;
            while k < pieces.len()
                && pieces[k].0 <= last + AHEAD_GAP
                && last.max(pieces[k].1) - first <= AHEAD_MAX
            {
                last = last.max(pieces[k].1);
                k += 1;
            }
            ask_run_shared(&pieces[i..k], &mut asked, &mut written);
            i = k;
        }
        let now = note_shared(&written);
        let mut j = journal_mut();
        if !j.kept {
            j.ahead_asked = now;
            j.ahead = asked;
        }
        return;
    }
    let mut j = journal_mut();
    let j = &mut *j;
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if j.kept {
        return;
    }
    j.ahead_asked = next_asking(j);
    j.ahead.clear();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(j, &pieces[i..k]);
        i = k;
    }
}

/// Notes `written` under the shared [`JOURNAL`] lock while holding the shards
/// of `written` for writing, and returns the asking number taken under them.
fn note_shared(written: &[usize]) -> u64 {
    let j = journal();
    let mut held = j.notes.hold(shards_of_pages(written.iter().copied()), true);
    let now = next_asking(&j);
    for &page in written {
        held.note(page, now);
    }
    port7_count(P7_SHARED_NOTES, 1);
    now
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    if prep_watch_parallel() && ask_once_kept() {
        return;
    }
    if port_journal() {
        let j = journal();
        if j.kept || j.ahead.is_empty() {
            port7_count(P7_SKIPPED, 1);
            return;
        }
    }
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether `ask_once` currently holds a submission-wide write-watch asking.
static ASK_ONCE_KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
pub(crate) fn ask_once_kept() -> bool {
    ASK_ONCE_KEPT.load(std::sync::atomic::Ordering::Acquire)
}

#[inline]
fn set_ask_once_kept(kept: bool) {
    ASK_ONCE_KEPT.store(kept, std::sync::atomic::Ordering::Release);
}

/// Parallelizes submission write-watch askings across disjoint address-range
/// groups, skips per-flush `ask_ahead` while `ask_once` stands, gathers
/// non-conflicting refresh flushes, and parallelizes flushes of 2 or more
/// copies (`VICTORY_PREP_WATCH_PARALLEL=1`; off by default).
pub(crate) fn prep_watch_parallel() -> bool {
    #[cfg(test)]
    if let Some(on) = PREP_WATCH_PARALLEL_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| prep_watch_parallel_from(std::env::var("VICTORY_PREP_WATCH_PARALLEL").ok().as_deref()))
}

fn prep_watch_parallel_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

static ASK_ONCE_PARALLEL_GROUPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn ask_once_parallel_groups() -> u64 {
    ASK_ONCE_PARALLEL_GROUPS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn with_prep_watch_parallel_for_test<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = PREP_WATCH_PARALLEL_IN_TEST.replace(Some(on));
    let result = f();
    PREP_WATCH_PARALLEL_IN_TEST.set(prev);
    result
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// Whether [`ask_once`] skips ranges the guards already answer for, merges
/// adjacent ranges into one call, and omits unrefreshed gaps and spans
/// (`VICTORY_ASK_ONCE_LEAN=1`; off by default).
pub(crate) fn ask_once_lean() -> bool {
    #[cfg(test)]
    if let Some(on) = ASK_ONCE_LEAN_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| ask_once_lean_from(std::env::var("VICTORY_ASK_ONCE_LEAN").ok().as_deref()))
}

/// Use the submission's refresh spans and fast negative journal checks.
pub(crate) fn watch_lean() -> bool {
    #[cfg(test)]
    if let Some(on) = WATCH_LEAN_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WATCH_LEAN").is_ok_and(|v| v.trim() == "1"))
}

/// Use reusable answer buffers, allocation-free shard walks, and `group_notes`
/// filtering in `writes` / `Shadow::copy_stale` (`VICTORY_ANSWER_LEAN=1`, off by default).
pub(crate) fn answer_lean() -> bool {
    #[cfg(test)]
    if let Some(on) = ANSWER_LEAN_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| answer_lean_from(std::env::var("VICTORY_ANSWER_LEAN").ok().as_deref()))
}

fn answer_lean_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
pub(crate) fn with_answer_lean_for_test<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = ANSWER_LEAN_IN_TEST.replace(Some(on));
    let result = f();
    ANSWER_LEAN_IN_TEST.set(prev);
    result
}

/// Lean view-guard answers (`VICTORY_GUARD_ANSWER_LEAN=1`, off by default):
/// per-submission view-range reuse, word-at-a-time block bitmap scans without
/// per-page allocations, shared-lock clean/empty paths with no `journal_mut()`,
/// and shard-locked batched noting under `JOURNAL.read()`.
pub(crate) fn guard_answer_lean() -> bool {
    #[cfg(test)]
    if let Some(on) = GUARD_ANSWER_LEAN_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| guard_answer_lean_from(std::env::var("VICTORY_GUARD_ANSWER_LEAN").ok().as_deref()))
}

fn guard_answer_lean_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
pub(crate) fn with_guard_answer_lean_for_test<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = GUARD_ANSWER_LEAN_IN_TEST.replace(Some(on));
    let result = f();
    GUARD_ANSWER_LEAN_IN_TEST.set(prev);
    result
}

struct ViewAhead {
    active: bool,
    epoch: u64,
    ranges: Vec<(usize, usize, u64)>,
}

static VIEW_AHEAD: RwLock<ViewAhead> = RwLock::new(ViewAhead {
    active: false,
    epoch: 0,
    ranges: Vec::new(),
});
static VIEW_AHEAD_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn view_ahead_begin() {
    if !guard_answer_lean() {
        return;
    }
    let mut va = VIEW_AHEAD.write().unwrap_or_else(|e| e.into_inner());
    va.active = true;
    va.epoch = va.epoch.wrapping_add(1);
    va.ranges.clear();
    VIEW_AHEAD_ACTIVE.store(true, std::sync::atomic::Ordering::Release);
}

fn view_ahead_end() {
    if !VIEW_AHEAD_ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut va = VIEW_AHEAD.write().unwrap_or_else(|e| e.into_inner());
    va.active = false;
    va.epoch = va.epoch.wrapping_add(1);
    va.ranges.clear();
    VIEW_AHEAD_ACTIVE.store(false, std::sync::atomic::Ordering::Release);
}

fn view_ahead_epoch() -> Option<u64> {
    if !guard_answer_lean() || !VIEW_AHEAD_ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    let va = VIEW_AHEAD.read().unwrap_or_else(|e| e.into_inner());
    va.active.then_some(va.epoch)
}

fn view_ahead_covers(first: usize, last: usize) -> Option<u64> {
    if first >= last
        || !guard_answer_lean()
        || !VIEW_AHEAD_ACTIVE.load(std::sync::atomic::Ordering::Acquire)
    {
        return None;
    }
    let va = VIEW_AHEAD.read().unwrap_or_else(|e| e.into_inner());
    if !va.active || va.ranges.is_empty() {
        return None;
    }
    let mut idx = va.ranges.partition_point(|&(_, b, _)| b <= first);
    let mut cur = first;
    let mut min_tick = u64::MAX;
    while cur < last {
        let &(a, b, tick) = va.ranges.get(idx)?;
        if a > cur {
            return None;
        }
        min_tick = min_tick.min(tick);
        cur = b;
        idx += 1;
    }
    Some(min_tick)
}

fn view_ahead_record(first: usize, last: usize, now: u64, epoch: u64) {
    if first >= last
        || !guard_answer_lean()
        || !VIEW_AHEAD_ACTIVE.load(std::sync::atomic::Ordering::Acquire)
    {
        return;
    }
    let mut va = VIEW_AHEAD.write().unwrap_or_else(|e| e.into_inner());
    if !va.active || va.epoch != epoch {
        return;
    }
    let mut next = Vec::with_capacity(va.ranges.len() + 2);
    let mut inserted = false;
    let push_merged = |out: &mut Vec<(usize, usize, u64)>, item: (usize, usize, u64)| {
        if item.0 >= item.1 {
            return;
        }
        if let Some(prev) = out.last_mut()
            && prev.1 == item.0
            && prev.2 == item.2
        {
            prev.1 = item.1;
            return;
        }
        out.push(item);
    };
    for &(a, b, tick) in &va.ranges {
        if b <= first {
            push_merged(&mut next, (a, b, tick));
        } else if a >= last {
            if !inserted {
                push_merged(&mut next, (first, last, now));
                inserted = true;
            }
            push_merged(&mut next, (a, b, tick));
        } else {
            if a < first {
                push_merged(&mut next, (a, first, tick));
            }
            if !inserted {
                push_merged(&mut next, (first, last, now));
                inserted = true;
            }
            if b > last {
                push_merged(&mut next, (last, b, tick));
            }
        }
    }
    if !inserted {
        push_merged(&mut next, (first, last, now));
    }
    va.ranges = next;
    crate::refresh_split::guard_lean_add(crate::refresh_split::GuardLeanStat::ViewAheadRecorded, 1);
}

fn view_ahead_invalidate_pages(first: usize, last: usize) {
    if first >= last || !VIEW_AHEAD_ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut va = VIEW_AHEAD.write().unwrap_or_else(|e| e.into_inner());
    va.epoch = va.epoch.wrapping_add(1);
    if va.ranges.is_empty() {
        return;
    }
    let mut i = va.ranges.partition_point(|&(_, b, _)| b <= first);
    while i < va.ranges.len() && va.ranges[i].0 < last {
        let (a, b, tick) = va.ranges[i];
        if a < first && b > last {
            va.ranges[i] = (a, first, tick);
            va.ranges.insert(i + 1, (last, b, tick));
            break;
        } else if a < first {
            va.ranges[i].1 = first;
            i += 1;
        } else if b > last {
            va.ranges[i].0 = last;
            break;
        } else {
            va.ranges.remove(i);
        }
    }
}

fn view_ahead_invalidate_with_aliases(at: usize, len: usize) {
    if len == 0 || !VIEW_AHEAD_ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let end = at.saturating_add(len);
    let (first, last) = (at / PAGE, end.div_ceil(PAGE));
    let has_views = !crate::inplace::views_between(at, end).is_empty();
    let mut extra = Vec::new();
    if has_views {
        let (bf, bl) = (at / BLOCK, end.div_ceil(BLOCK));
        for block in bf..bl {
            for alias in crate::inplace::pages_of(block * BLOCK) {
                let p = alias / PAGE;
                if p < first || p >= last {
                    extra.push(p);
                }
            }
        }
    }
    view_ahead_invalidate_pages(first, last);
    if !extra.is_empty() {
        extra.sort_unstable();
        extra.dedup();
        for p in extra {
            view_ahead_invalidate_pages(p, p + 1);
        }
    }
}

static ANSWER_LEAN_COUNTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

struct LocalAnswerLeanCounts([u64; 4]);

impl Drop for LocalAnswerLeanCounts {
    fn drop(&mut self) {
        flush_local_answer_lean(&mut self.0);
    }
}

thread_local! {
    static TLS_ANSWER_LEAN_COUNTS: std::cell::RefCell<LocalAnswerLeanCounts> =
        const { std::cell::RefCell::new(LocalAnswerLeanCounts([0; 4])) };
}

fn flush_local_answer_lean(counts: &mut [u64; 4]) {
    for (dst, src) in ANSWER_LEAN_COUNTS.iter().zip(counts.iter_mut()) {
        if *src != 0 {
            dst.fetch_add(*src, std::sync::atomic::Ordering::Relaxed);
            *src = 0;
        }
    }
}

fn add_answer_lean_counts(calls: u64, groups_skipped: u64, groups_scanned: u64, pages_skipped: u64) {
    TLS_ANSWER_LEAN_COUNTS.with(|c| {
        if let Ok(mut local) = c.try_borrow_mut() {
            local.0[0] += calls;
            local.0[1] += groups_skipped;
            local.0[2] += groups_scanned;
            local.0[3] += pages_skipped;
            if local.0[0] >= 64 || local.0[1] + local.0[2] >= 256 {
                flush_local_answer_lean(&mut local.0);
            }
        }
    });
}

/// `[calls, groups_skipped, groups_scanned, pages_skipped]` for `VICTORY_ANSWER_LEAN=1`.
pub(crate) fn answer_lean_counts() -> [u64; 4] {
    TLS_ANSWER_LEAN_COUNTS.with(|c| {
        if let Ok(mut local) = c.try_borrow_mut() {
            flush_local_answer_lean(&mut local.0);
        }
    });
    std::array::from_fn(|i| ANSWER_LEAN_COUNTS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

// Sample only with recording timings enabled. Each thread advances its
// own counter without synchronizing with the other refresh workers.
fn sample_watch_cost() -> Option<std::time::Instant> {
    thread_local! {
        static CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    if !crate::record_timing::enabled() {
        return None;
    }
    let n = CALLS.get().wrapping_add(1);
    CALLS.set(n);
    (n.is_multiple_of(64)).then(std::time::Instant::now)
}

fn ask_once_lean_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
thread_local! {
    static ANSWER_LEAN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static GUARD_ANSWER_LEAN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static ASK_ONCE_LEAN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static PREP_WATCH_PARALLEL_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TRACK_ASK_ONCE_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ASK_HOLD_RANGES_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn tracking_ask_once() -> bool {
    #[cfg(test)]
    if TRACK_ASK_ONCE_IN_TEST.get() {
        return true;
    }
    crate::record_timing::enabled()
}

/// Counters for `ask_once` reported on the `submit preparing split` line:
/// `[calls, pages, already_clean, unused_ranges, unused_pages]`.
static ASK_ONCE_COUNTERS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];
const AO_CALLS: usize = 0;
const AO_PAGES: usize = 1;
const AO_ALREADY_CLEAN: usize = 2;
const AO_UNUSED_RANGES: usize = 3;
const AO_UNUSED_PAGES: usize = 4;

pub(crate) fn ask_once_counters() -> [u64; 5] {
    std::array::from_fn(|i| ASK_ONCE_COUNTERS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

static ASK_ONCE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub(crate) fn ask_once_write_counts() -> [u64; 4] {
    ASK_ONCE_WRITES.each_ref().map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed))
}

fn record_ask_once_writes(ahead: &[(usize, usize)], written: &[usize]) {
    let mut written = written.iter().copied().peekable();
    let mut counts = [0u64; 4];
    for &(first, last) in ahead {
        let before = written.len();
        while written.next_if(|&page| page < last).is_some() {}
        let dirty = before - written.len();
        counts[usize::from(dirty != 0)] += 1;
        counts[2] += (last - first) as u64;
        counts[3] += dirty as u64;
        tracing::trace!(start = first * PAGE, end = last * PAGE, dirty, "submission write-watch coverage");
    }
    for (counter, n) in ASK_ONCE_WRITES.iter().zip(counts) {
        counter.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

thread_local! {
    static IN_ASK_ONCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct InAskOnce(bool);

impl InAskOnce {
    fn enter() -> Self {
        let prev = IN_ASK_ONCE.replace(true);
        Self(prev)
    }
}

impl Drop for InAskOnce {
    fn drop(&mut self) {
        IN_ASK_ONCE.set(self.0);
    }
}

struct AskOnceTrack {
    asked_ranges: Vec<(usize, usize)>,
    ahead: Vec<(usize, usize)>,
    queried: Vec<(usize, usize)>,
}

static ASK_ONCE_TRACK: Mutex<AskOnceTrack> = Mutex::new(AskOnceTrack {
    asked_ranges: Vec::new(),
    ahead: Vec::new(),
    queried: Vec::new(),
});

fn merge_sorted_intervals(intervals: &mut Vec<(usize, usize)>) {
    intervals.retain(|&(a, b)| a < b);
    if intervals.len() < 2 {
        return;
    }
    intervals.sort_unstable();
    let mut write = 0;
    for read in 1..intervals.len() {
        let (a, b) = intervals[read];
        if a <= intervals[write].1 {
            intervals[write].1 = intervals[write].1.max(b);
        } else {
            write += 1;
            intervals[write] = (a, b);
        }
    }
    intervals.truncate(write + 1);
}

fn count_already_clean(ranges: &[(usize, usize)]) -> u64 {
    let use_light = light();
    let mut need_guards = Vec::new();
    let mut clean = 0u64;
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if use_light && PUBLISHED.all(first, last) {
            clean += 1;
        } else {
            need_guards.push((first, last));
        }
    }
    if !need_guards.is_empty() {
        let g = guards_looking();
        for (first, last) in need_guards {
            let all_clean = (first / 64..last.div_ceil(64)).all(|word| {
                let want = in_word(word * 64, first, last);
                (g.clean.word(word) | g.absent.word(word)) & want == want
            });
            if all_clean {
                clean += 1;
            }
        }
    }
    clean
}

fn begin_ask_once_track(asked_input: Vec<(usize, usize)>, ahead: Vec<(usize, usize)>) {
    let mut t = ASK_ONCE_TRACK.lock().unwrap_or_else(|e| e.into_inner());
    t.asked_ranges = asked_input;
    t.ahead = ahead;
    t.queried.clear();
}

fn track_queried(first: usize, last: usize) {
    if first < last {
        ASK_ONCE_TRACK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .queried
            .push((first, last));
    }
}

fn finish_ask_once_track() {
    let (asked_ranges, mut ahead, mut queried) = {
        let mut t = ASK_ONCE_TRACK.lock().unwrap_or_else(|e| e.into_inner());
        (
            std::mem::take(&mut t.asked_ranges),
            std::mem::take(&mut t.ahead),
            std::mem::take(&mut t.queried),
        )
    };
    if ahead.is_empty() {
        return;
    }
    merge_sorted_intervals(&mut ahead);
    merge_sorted_intervals(&mut queried);
    let mut unused_ranges = 0u64;
    for (f, l) in asked_ranges {
        let covered_by_ahead = ahead.iter().any(|&(a, b)| a <= f && l <= b);
        if !covered_by_ahead {
            continue;
        }
        let idx = queried.partition_point(|&(_, qb)| qb <= f);
        let used = queried.get(idx).is_some_and(|&(qa, _)| qa < l);
        if !used {
            unused_ranges += 1;
            if watch_lean() {
                tracing::trace!(start = f * PAGE, end = l * PAGE, "unused submission write-watch range");
            }
        }
    }
    let mut covered_pages = 0usize;
    let (mut ia, mut iq) = (0, 0);
    while ia < ahead.len() && iq < queried.len() {
        let (af, al) = ahead[ia];
        let (qf, ql) = queried[iq];
        let lo = af.max(qf);
        let hi = al.min(ql);
        if lo < hi {
            covered_pages += hi - lo;
        }
        if al <= ql {
            ia += 1;
        } else {
            iq += 1;
        }
    }
    let total_ahead_pages: usize = ahead.iter().map(|&(f, l)| l - f).sum();
    let unused_pages = total_ahead_pages.saturating_sub(covered_pages) as u64;
    ASK_ONCE_COUNTERS[AO_UNUSED_RANGES].fetch_add(unused_ranges, std::sync::atomic::Ordering::Relaxed);
    ASK_ONCE_COUNTERS[AO_UNUSED_PAGES].fetch_add(unused_pages, std::sync::atomic::Ordering::Relaxed);
}

fn filter_lean_pieces(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let skip_views = !ask_view();
    let use_light = light();
    let use_port_guard = port_guard();
    let mut candidates = Vec::with_capacity(ranges.len());
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if skip_views {
            if use_light && PUBLISHED.all(first, last) {
                continue;
            }
            if use_port_guard && VIEWS.all(first, last) {
                port6_count(P6_NOT_ASKED, 1);
                continue;
            }
            if PROTECTED.all(first..last) {
                continue;
            }
        }
        candidates.push((first, last));
    }
    if candidates.is_empty() || !skip_views {
        return candidates;
    }
    let g = guards_looking();
    let mut pieces = Vec::with_capacity(candidates.len());
    for (first, last) in candidates {
        let all_unguarded = (first / 64..last.div_ceil(64)).all(|word| {
            let want = in_word(word * 64, first, last);
            let mut skip = g.protected.word(word) | g.absent.word(word);
            if use_light {
                skip |= PUBLISHED.word(word);
            }
            if use_port_guard {
                skip |= VIEWS.word(word);
            }
            skip & want == 0
        });
        if all_unguarded {
            pieces.push((first, last));
            continue;
        }
        let mut run_start: Option<usize> = None;
        for block in first..last {
            let guarded = (use_light && PUBLISHED.all(block, block + 1))
                || (use_port_guard && VIEWS.any(block, block + 1))
                || g.protected.contains(&block)
                || g.absent.contains(&block);
            if guarded {
                if let Some(s) = run_start.take() {
                    pieces.push((s, block));
                }
            } else {
                run_start.get_or_insert(block);
            }
        }
        if let Some(s) = run_start {
            pieces.push((s, last));
        }
    }
    pieces
}

fn ask_run_lean_with(pieces: &[(usize, usize)], ask: &mut impl FnMut(usize, usize) -> bool) {
    if pieces.is_empty() {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask(first, last) || pieces.len() == 1 {
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run_lean_with(a, ask);
    ask_run_lean_with(b, ask);
}

fn ask_run_with_min(
    pieces: &[(usize, usize)],
    min_len: usize,
    ask: &mut impl FnMut(usize, usize) -> bool,
) {
    if pieces.len() < min_len {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask(first, last) || pieces.len() == 1 {
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run_with_min(a, min_len, ask);
    ask_run_with_min(b, min_len, ask);
}

/// Splits sorted `pieces` into disjoint page-range worker groups separated by
/// more than `gap` pages so concurrent `GetWriteWatch` calls never overlap.
fn partition_disjoint_groups(pieces: &[(usize, usize)], gap: usize) -> Vec<std::ops::Range<usize>> {
    let mut groups = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len() && pieces[k].0 <= last.saturating_add(gap) {
            last = last.max(pieces[k].1);
            k += 1;
        }
        groups.push(i..k);
        i = k;
    }
    groups
}

/// Page spans [`ask_group_chunks`] passes to `GetWriteWatch` for sorted
/// `pieces`. Each span is one merged run, the gap between pieces closer
/// than `gap` included, and no run wider than [`AHEAD_MAX`]. A run of one
/// piece is included only when `include_singletons` is set, because that is
/// when the caller asks the kernel about it. A call that fails splits into
/// pieces that stay inside the run.
fn kernel_query_spans(pieces: &[(usize, usize)], gap: usize, include_singletons: bool) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last.saturating_add(gap)
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        if (k - i >= 2 || include_singletons) && first < last {
            spans.push((first, last));
        }
        i = k;
    }
    spans
}

fn ask_group_chunks(
    sub: &[(usize, usize)],
    gap: usize,
    include_singletons: bool,
    track_ask_once: bool,
    ahead: &mut Vec<(usize, usize)>,
    written: &mut Vec<usize>,
) {
    let min_len = if include_singletons { 1 } else { 2 };
    let mut i = 0;
    while i < sub.len() {
        let first = sub[i].0;
        let mut last = sub[i].1;
        let mut k = i + 1;
        while k < sub.len()
            && sub[k].0 <= last.saturating_add(gap)
            && last.max(sub[k].1) - first <= AHEAD_MAX
        {
            last = last.max(sub[k].1);
            k += 1;
        }
        ask_run_with_min(&sub[i..k], min_len, &mut |f, l| {
            let Some(pages) = kernel_written_for_ask(f, l, track_ask_once) else {
                return false;
            };
            written.extend(pages);
            ahead.push((f, l));
            true
        });
        i = k;
    }
}

/// Queries disjoint page-range groups in parallel on the existing worker pool
/// (`crate::shadow::wide_run`) without holding `JOURNAL`.
fn ask_disjoint_groups(
    pieces: Vec<(usize, usize)>,
    gap: usize,
    include_singletons: bool,
    track_ask_once: bool,
    count_parallel_groups: bool,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut groups = partition_disjoint_groups(&pieces, gap);
    if !include_singletons {
        groups.retain(|r| r.len() >= 2);
    }
    if groups.is_empty() {
        return (Vec::new(), Vec::new());
    }
    if groups.len() == 1 {
        let mut ahead = Vec::new();
        let mut written = Vec::new();
        ask_group_chunks(
            &pieces[groups[0].clone()],
            gap,
            include_singletons,
            track_ask_once,
            &mut ahead,
            &mut written,
        );
        return (ahead, written);
    }
    if count_parallel_groups {
        ASK_ONCE_PARALLEL_GROUPS.fetch_add(groups.len() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    let workers = groups.len().min(6);
    let pieces = std::sync::Arc::new(pieces);
    let groups = std::sync::Arc::new(groups);
    let next = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let slots: std::sync::Arc<Vec<Mutex<(Vec<(usize, usize)>, Vec<usize>)>>> =
        std::sync::Arc::new((0..workers).map(|_| Mutex::new((Vec::new(), Vec::new()))).collect());
    let jobs: Vec<Box<dyn FnOnce() + Send>> = (0..workers)
        .map(|w| {
            let pieces = pieces.clone();
            let groups = groups.clone();
            let next = next.clone();
            let slots = slots.clone();
            Box::new(move || {
                let mut local_ahead = Vec::new();
                let mut local_written = Vec::new();
                loop {
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= groups.len() {
                        break;
                    }
                    ask_group_chunks(
                        &pieces[groups[idx].clone()],
                        gap,
                        include_singletons,
                        track_ask_once,
                        &mut local_ahead,
                        &mut local_written,
                    );
                }
                *slots[w].lock().unwrap_or_else(|e| e.into_inner()) = (local_ahead, local_written);
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    crate::shadow::wide_run(jobs);
    let mut ahead = Vec::new();
    let mut written = Vec::new();
    for slot in slots.iter() {
        let (a, w) = std::mem::take(&mut *slot.lock().unwrap_or_else(|e| e.into_inner()));
        ahead.extend(a);
        written.extend(w);
    }
    ahead.sort_unstable();
    (ahead, written)
}

fn publish_ask_once(
    mut ahead: Vec<(usize, usize)>,
    written: Vec<usize>,
    asked_input: Vec<(usize, usize)>,
    track: bool,
) {
    merge_sorted_intervals(&mut ahead);
    if ahead.is_empty() {
        return;
    }
    if port_journal() {
        let now = note_shared(&written);
        if track {
            begin_ask_once_track(asked_input, ahead.clone());
        }
        let mut j = journal_mut();
        j.ahead_asked = now;
        j.kept = true;
        j.ahead = ahead;
        set_ask_once_kept(true);
        return;
    }
    let mut j = journal_mut();
    let now = next_asking(&j);
    j.ahead_asked = now;
    j.kept = true;
    for page in written {
        j.notes.note(page, now);
    }
    j.ahead = ahead;
    set_ask_once_kept(true);
    let ahead_for_track = track.then(|| j.ahead.clone());
    drop(j);
    if let Some(ahead) = ahead_for_track {
        begin_ask_once_track(asked_input, ahead);
    }
}

/// The lane's asking. The legacy entry point also serves callers testing the
/// individual asking modes independently of submission preparation.
pub(crate) fn ask_once_for_submit(ranges: &[(usize, usize)]) {
    if !watch_lean() {
        ask_once(ranges);
        return;
    }
    if !once() {
        return;
    }
    if light_kept() {
        look_at_holes(HOLES_A_LOOK);
    }
    ask_once_end();
    view_ahead_begin();
    let track = tracking_ask_once();
    if track {
        ASK_ONCE_COUNTERS[AO_ALREADY_CLEAN].fetch_add(count_already_clean(ranges), std::sync::atomic::Ordering::Relaxed);
    }
    let mut pieces = filter_lean_pieces(ranges);
    pieces.sort_unstable();
    // Preserve the boundaries for the fallback when adjacent spans turn
    // out to be in different write-watch reservations.
    let mut last = 0;
    pieces.retain(|&(_, end)| {
        if end <= last {
            return false;
        }
        last = end;
        true
    });
    if pieces.is_empty() {
        return;
    }
    let asked_input = if track { pieces.clone() } else { Vec::new() };
    let _publish = ask_publish();
    let _all = hold_kernel_spans(&pieces, 0, true);
    let _in_ask = InAskOnce::enter();
    let (mut ahead, mut written) = if prep_watch_parallel() {
        ask_disjoint_groups(pieces, 0, true, track, true)
    } else {
        let (mut ahead, mut written) = (Vec::new(), Vec::new());
        ask_group_chunks(&pieces, 0, true, track, &mut ahead, &mut written);
        (ahead, written)
    };
    if ahead.is_empty() {
        return;
    }
    merge_sorted_intervals(&mut ahead);
    written.sort_unstable();
    written.dedup();
    if track {
        record_ask_once_writes(&ahead, &written);
        begin_ask_once_track(asked_input, ahead.clone());
    }
    // Reset bits become visible to every journal reader together with the
    // coverage. No reader can mistake a reset for an unwritten page.
    let mut j = journal_mut();
    let now = next_asking(&j);
    for page in written {
        j.notes.note(page, now);
    }
    if track {
        j.ahead_used = ahead.iter().map(|&(first, last)| {
            (0..(last - first).div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect()
        }).collect();
    }
    j.ahead = ahead;
    j.ahead_sorted = true;
    j.ahead_asked = now;
    j.kept = true;
    set_ask_once_kept(true);
}

fn ask_once_lean_inner(ranges: &[(usize, usize)], track: bool) {
    let mut pieces = filter_lean_pieces(ranges);
    if pieces.is_empty() {
        return;
    }
    pieces.sort_unstable();
    // Drop duplicate or fully contained pieces so splitting never separates identical spans.
    let mut unique: Vec<(usize, usize)> = Vec::with_capacity(pieces.len());
    for (f, l) in pieces {
        if unique.last().is_some_and(|&(pf, pl)| pf <= f && l <= pl) {
            continue;
        }
        unique.push((f, l));
    }
    let asked_input = if track { unique.clone() } else { Vec::new() };
    let _publish = ask_publish();
    let _all = hold_kernel_spans(&unique, 0, true);
    let _in_ask = InAskOnce::enter();
    if prep_watch_parallel() {
        let (ahead, written) = ask_disjoint_groups(unique, 0, true, track, true);
        publish_ask_once(ahead, written, asked_input, track);
        return;
    }
    if port_journal() {
        let mut ahead = Vec::new();
        let mut written = Vec::new();
        let mut i = 0;
        while i < unique.len() {
            let first = unique[i].0;
            let mut last = unique[i].1;
            let mut k = i + 1;
            while k < unique.len()
                && unique[k].0 <= last
                && last.max(unique[k].1) - first <= AHEAD_MAX
            {
                last = last.max(unique[k].1);
                k += 1;
            }
            ask_run_lean_with(&unique[i..k], &mut |f, l| {
                let Some(pages) = kernel_written(f, l) else {
                    return false;
                };
                written.extend(pages);
                ahead.push((f, l));
                true
            });
            i = k;
        }
        if ahead.is_empty() {
            return;
        }
        let now = note_shared(&written);
        if track {
            begin_ask_once_track(asked_input, ahead.clone());
        }
        let mut j = journal_mut();
        j.ahead_asked = now;
        j.kept = true;
        j.ahead = ahead;
        set_ask_once_kept(true);
        return;
    }
    let mut j = journal_mut();
    let j = &mut *j;
    j.ahead_asked = next_asking(j);
    j.ahead.clear();
    let mut i = 0;
    while i < unique.len() {
        let first = unique[i].0;
        let mut last = unique[i].1;
        let mut k = i + 1;
        while k < unique.len()
            && unique[k].0 <= last
            && last.max(unique[k].1) - first <= AHEAD_MAX
        {
            last = last.max(unique[k].1);
            k += 1;
        }
        ask_run_lean_with(&unique[i..k], &mut |f, l| {
            if ask_kernel(j, f, l) {
                j.ahead.push((f, l));
                true
            } else {
                false
            }
        });
        i = k;
    }
    j.kept = !j.ahead.is_empty();
    set_ask_once_kept(j.kept);
    if track && j.kept {
        begin_ask_once_track(asked_input, j.ahead.clone());
    }
}

#[cfg(test)]
pub(crate) fn ask_once_turn() -> std::sync::MutexGuard<'static, ()> {
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    // The light refresh: a few of the holes known by their bits are asked
    // of Windows again, a submission at a time ([`look_at_holes`]).
    if light_kept() {
        look_at_holes(HOLES_A_LOOK);
    }
    ask_once_end();
    view_ahead_begin();
    let track = tracking_ask_once();
    if track {
        let clean = count_already_clean(ranges);
        ASK_ONCE_COUNTERS[AO_ALREADY_CLEAN].fetch_add(clean, std::sync::atomic::Ordering::Relaxed);
    }
    if ask_once_lean() {
        ask_once_lean_inner(ranges, track);
        return;
    }
    if prep_watch_parallel() {
        let mut pieces: Vec<(usize, usize)> = ranges
            .iter()
            .filter(|r| r.0 < r.1 && !refused_as_view(r.0 / BLOCK, r.1.div_ceil(BLOCK)))
            .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
            .collect();
        if pieces.is_empty() {
            return;
        }
        pieces.sort_unstable();
        let mut unique: Vec<(usize, usize)> = Vec::with_capacity(pieces.len());
        for (f, l) in pieces {
            if unique.last().is_some_and(|&(pf, pl)| pf <= f && l <= pl) {
                continue;
            }
            unique.push((f, l));
        }
        let asked_input = if track {
            ranges
                .iter()
                .filter(|r| r.0 < r.1)
                .map(|&(s, e)| (s / PAGE, e.div_ceil(PAGE)))
                .collect()
        } else {
            Vec::new()
        };
        let _in_ask = InAskOnce::enter();
        let _publish = ask_publish();
        let _all = hold_kernel_spans(&unique, AHEAD_GAP, true);
        let (ahead, written) = ask_disjoint_groups(unique, AHEAD_GAP, true, track, true);
        publish_ask_once(ahead, written, asked_input, track);
        return;
    }
    let _in_ask = InAskOnce::enter();
    let _publish = ask_publish();
    let _all = hold_ask_once_ranges(ranges);
    ask_ahead_held(ranges, true);
    if port_journal() {
        ask_rest(ranges);
        if track {
            let ahead = journal().ahead.clone();
            if !ahead.is_empty() {
                let asked_input = ranges
                    .iter()
                    .filter(|r| r.0 < r.1)
                    .map(|&(s, e)| (s / PAGE, e.div_ceil(PAGE)))
                    .collect();
                begin_ask_once_track(asked_input, ahead);
            }
        }
        return;
    }
    let mut j = journal_mut();
    let j = &mut *j;
    if j.ahead.is_empty() {
        // `ask_ahead` asked nothing (fewer than two ranges).
        j.ahead_asked = next_asking(j);
    }
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if refused_as_view(first, last) {
            continue;
        }
        if !j.covers(first, last) && ask_kernel(j, first, last) {
            j.ahead.push((first, last));
        }
    }
    merge_sorted_intervals(&mut j.ahead);
    j.kept = !j.ahead.is_empty();
    set_ask_once_kept(j.kept);
    if track && j.kept {
        let asked_input = ranges
            .iter()
            .filter(|r| r.0 < r.1)
            .map(|&(s, e)| (s / PAGE, e.div_ceil(PAGE)))
            .collect();
        begin_ask_once_track(asked_input, j.ahead.clone());
    }
}

/// [`ask_once`] second phase under [`port_journal`]: queries single ranges not
/// covered by [`ask_ahead_held`] without holding [`JOURNAL`] exclusively, notes
/// their written pages under the shared lock, and publishes the combined `ahead`.
fn ask_rest(ranges: &[(usize, usize)]) {
    let mut ahead = {
        let mut j = journal_mut();
        std::mem::take(&mut j.ahead)
    };
    let mut alone_ranges: Vec<(usize, usize)> = Vec::new();
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if refused_as_view(first, last) {
            continue;
        }
        if !ahead.iter().any(|&(a, b)| a <= first && last <= b)
            && !alone_ranges.iter().any(|&(a, b)| a <= first && last <= b)
        {
            alone_ranges.push((first, last));
        }
    }
    let mut written = Vec::new();
    for (first, last) in alone_ranges {
        if let Some(pages) = kernel_written(first, last) {
            written.extend(pages);
            ahead.push((first, last));
        }
    }
    merge_sorted_intervals(&mut ahead);
    let now = note_shared(&written);
    let mut j = journal_mut();
    j.ahead_asked = now;
    j.kept = !ahead.is_empty();
    j.ahead = ahead;
    set_ask_once_kept(j.kept);
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    view_ahead_end();
    if (prep_watch_parallel() || watch_lean()) && !ask_once_kept() {
        return;
    }
    if port_journal() && !journal().kept {
        port7_count(P7_SKIPPED, 1);
        return;
    }
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        let used = std::mem::take(&mut j.ahead_used);
        let used_spans = (!used.is_empty()).then(|| j.ahead.clone());
        j.ahead_sorted = false;
        j.ahead.clear();
        set_ask_once_kept(false);
        drop(j);
        if tracking_ask_once() {
            if let Some(spans) = used_spans {
                let mut t = ASK_ONCE_TRACK.lock().unwrap_or_else(|e| e.into_inner());
                for ((base, _), words) in spans.into_iter().zip(used) {
                    for (word, bits) in words.into_iter().enumerate() {
                        let base = base + word * 64;
                        let mut bits = bits.into_inner();
                        while bits != 0 {
                            let from = bits.trailing_zeros() as usize;
                            let len = (bits >> from).trailing_ones() as usize;
                            t.queried.push((base + from, base + from + len));
                            bits &= !in_word(0, from, from + len);
                        }
                    }
                }
            }
            finish_ask_once_track();
        }
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    if len != 0 {
        view_ahead_invalidate_with_aliases(at, len);
    }
    if prep_watch_parallel() && (len == 0 || !ask_once_kept()) {
        return;
    }
    if port_journal() && (len == 0 || !journal().kept) {
        port7_count(P7_SKIPPED, 1);
        return;
    }
    let mut j = journal_mut();
    if !j.kept || len == 0 {
        return;
    }
    let now = next_asking(&j);
    // The asking that stands moves with it: `asked` and `writes` give it as
    // "now", and a page noted written after "now" stays stale for every
    // copy that takes it (copied at `now`, written at `now + 1`): copied
    // again at every refresh, and a reason to settle flights.
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.notes.note(page, now);
    }
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

fn ask_run_shared(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<usize>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run_shared(a, asked, written);
    ask_run_shared(b, asked, written);
}

/// Asks the write watch for the addresses written in pages `[first, last)`.
fn kernel_query_into(found: &mut Vec<usize>, first: usize, last: usize, reset: bool) -> Option<&[usize]> {
    kernel_query_into_tracked(found, first, last, reset, false)
}

fn kernel_query_into_tracked(
    found: &mut Vec<usize>,
    first: usize,
    last: usize,
    reset: bool,
    track_ask_once: bool,
) -> Option<&[usize]> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    if first >= last {
        return Some(&[]);
    }
    if reset && (track_ask_once || (IN_ASK_ONCE.get() && tracking_ask_once())) {
        ASK_ONCE_COUNTERS[AO_CALLS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ASK_ONCE_COUNTERS[AO_PAGES].fetch_add((last - first) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    if found.len() < count {
        found.resize(count, 0);
    }
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: `found` holds at least `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            if reset { WRITE_WATCH_FLAG_RESET } else { 0 },
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    if failed {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    Some(&found[..count])
}

fn kernel_written_into(found: &mut Vec<usize>, first: usize, last: usize) -> Option<Vec<usize>> {
    Some(kernel_query_into(found, first, last, true)?.iter().map(|&at| at / PAGE).collect())
}

fn kernel_written_pages_into(
    first: usize,
    last: usize,
    out: &mut Vec<usize>,
    record_split: bool,
) -> bool {
    out.clear();
    with_kernel_buffer(|found| {
        let calling = record_split.then(crate::record_timing::start).flatten();
        let res = kernel_query_into(found, first, last, true);
        if record_split {
            crate::refresh_split::kernel(calling, (last - first) * PAGE);
        }
        let Some(addrs) = res else {
            return false;
        };
        let mut prev = usize::MAX;
        for &at in addrs {
            let page = at / PAGE;
            if page != prev {
                out.push(page);
                prev = page;
            }
        }
        true
    })
}

thread_local! {
    static TLS_FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    static TLS_GUARD_WRITTEN: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    static TLS_GUARD_EXPIRED: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn with_guard_written_buffer<T>(f: impl FnOnce(&mut Vec<usize>) -> T) -> T {
    TLS_GUARD_WRITTEN.with(|buf| {
        if let Ok(mut written) = buf.try_borrow_mut() {
            written.clear();
            f(&mut written)
        } else {
            f(&mut Vec::new())
        }
    })
}

fn with_guard_expired_buffer<T>(f: impl FnOnce(&mut Vec<usize>) -> T) -> T {
    TLS_GUARD_EXPIRED.with(|buf| {
        if let Ok(mut expired) = buf.try_borrow_mut() {
            expired.clear();
            f(&mut expired)
        } else {
            f(&mut Vec::new())
        }
    })
}

fn with_kernel_buffer<T>(query: impl FnOnce(&mut Vec<usize>) -> T) -> T {
    TLS_FOUND.with(|buf| {
        if let Ok(mut found) = buf.try_borrow_mut() {
            query(&mut found)
        } else {
            query(&mut Vec::new())
        }
    })
}

fn kernel_written(first: usize, last: usize) -> Option<Vec<usize>> {
    with_kernel_buffer(|found| kernel_written_into(found, first, last))
}

fn kernel_written_for_ask(first: usize, last: usize, track_ask_once: bool) -> Option<Vec<usize>> {
    with_kernel_buffer(|found| {
        Some(
            kernel_query_into_tracked(found, first, last, true, track_ask_once)?
                .iter()
                .map(|&at| at / PAGE)
                .collect(),
        )
    })
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    let Some(pages) = kernel_written_into(&mut j.found, first, last) else {
        return false;
    };
    let now = j.ahead_asked;
    for page in pages {
        j.notes.note(page, now);
    }
    true
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    if j.covers(first, last) {
        j.used(first, last);
        Some((j.ahead_asked, j.notes.range(first, last)))
    } else {
        None
    }
}

/// Checks non-destructively (without resetting `MEM_WRITE_WATCH` bits or
/// modifying `Guards`) whether any CPU write may have touched `[start, end)`
/// since `copied_ticks` (one entry per 64 KiB `PAGE` starting at `start / PAGE`).
pub(crate) fn has_dirty_since(start: usize, end: usize, copied_ticks: &[u64]) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    if start >= end {
        return false;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if copied_ticks.len() < last - first || copied_ticks[..last - first].contains(&0) {
        return true;
    }
    let peek = |found: &mut Vec<usize>| -> Option<bool> {
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < count {
            found.resize(count, 0);
        }
        let mut granularity = 0;
        // SAFETY: `found` holds `count` entries; flags=0 peeks without resetting.
        let ok = unsafe {
            GetWriteWatch(
                0,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } == 0;
        ok.then_some(count != 0)
    };
    if port_journal() {
        let j = journal();
        if !j
            .notes
            .each(first, last, |p, w| w <= copied_ticks[p - first])
        {
            return true;
        }
        let res = TLS_FOUND.with(|buf| {
            if let Ok(mut found) = buf.try_borrow_mut() {
                peek(&mut found)
            } else {
                peek(&mut Vec::new())
            }
        });
        if let Some(dirty) = res {
            return dirty;
        }
    } else {
        let mut j = journal_mut();
        let j = &mut *j;
        if !j
            .notes
            .each(first, last, |p, w| w <= copied_ticks[p - first])
        {
            return true;
        }
        if let Some(dirty) = peek(&mut j.found) {
            return dirty;
        }
    }
    if !is_view(first * PAGE, last * PAGE) {
        return true;
    }
    let g = guards_looking();
    !(first..last).all(|b| g.protected.contains(&b) || g.absent.contains(&b))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_with_source(start, end, guarded).map(|answer| answer.pages)
}

pub(crate) struct WriteAnswer {
    pub(crate) pages: (u64, Vec<(usize, u64)>),
    /// Whether guards supplied the answer. Aliased writes may still need hashing.
    pub(crate) guarded: bool,
}

/// A texture needs a live answer at each check, including checks in the
/// same frame. Check the live guard state or peek at the kernel's write
/// watch. Hold the journal's writer lock when resetting kernel bits so
/// other readers see the writes in the kernel or the journal.
pub(crate) fn texture_writes(start: usize, end: usize, guarded: bool, prefer_views: bool, since: u64) -> Option<WriteAnswer> {
    use crate::texture::turns;

    if start >= end {
        return None;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let _asking = AskingHold::hold(first, last);
    let light = if guarded && light_kept() { 1 + u8::from(light()) } else { 0 };
    let view_first = guarded && prefer_views && !ask_view();
    if view_first && light == 2 && published_unchanged_since(start, end, since) {
        turns::add(turns::T_LEAN_BITS, 1);
        return Some(WriteAnswer { pages: (since, Vec::new()), guarded: true });
    }
    let answer = |pages: &[usize], guarded| {
        Some(WriteAnswer { pages: note_answer(first, last, pages, guarded, light, since), guarded })
    };
    let (start, end) = (first * PAGE, last * PAGE);
    if view_first {
        let began = std::time::Instant::now();
        if let Some(pages) = guard_with_lookup(start, end, true) {
            turns::asked_since(turns::T_GUARD, began);
            turns::add(turns::T_VIEW_GUARDS, 1);
            return answer(&pages, true);
        }
    }
    let began = std::time::Instant::now();
    let dirty = with_kernel_buffer(|found| kernel_query_into(found, first, last, false).map(|pages| !pages.is_empty()));
    turns::asked_since(turns::T_WATCH, began);
    let watched = match dirty {
        Some(false) => Some(fresh_answer(first, last, since)),
        Some(true) => {
            let began = std::time::Instant::now();
            let mut j = journal_mut();
            let pages = kernel_written_into(&mut j.found, first, last);
            turns::asked_since(turns::T_WATCH, began);
            pages.map(|pages| {
                let now = next_asking(&j);
                for page in pages {
                    j.notes.note(page, now);
                }
                (now, j.notes.range_mut(first, last))
            })
        }
        None => None,
    };
    if let Some(pages) = watched {
        return Some(WriteAnswer { pages, guarded: false });
    }
    if !guarded {
        return None;
    }
    let began = std::time::Instant::now();
    let pages = guard(start, end);
    turns::asked_since(turns::T_GUARD, began);
    answer(&pages?, true)
}

pub(crate) fn writes_with_source(start: usize, end: usize, guarded: bool) -> Option<WriteAnswer> {
    // The light refresh: its bits kept, and asked or not, as the switch
    // says now.
    let light = if light_kept() { 1 + u8::from(light()) } else { 0 };
    // Always on: the counts every 65,536 askings that allow for view
    // memory (in turn they are said at each change).
    if guarded && light_mode() == 1 {
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if (CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1).is_multiple_of(65_536) {
            let [bits, locked, filled] = light_asks();
            tracing::info!(
                "refreshes of host copies go the light way (VICTORY_LIGHT_REFRESH=1): of the last 65536 askings that allowed for view memory {bits} were answered by the bits of their blocks and {locked} took the guards' lock (the others were of memory the kernel watches); {filled} holes found filled with nobody telling"
            );
        }
    }
    writes_by_source(start, end, guarded, light)
}

/// Fast negative check for a texture that has already seen the writes to
/// this guarded range. A miss goes through the normal watch and reports pages.
pub(crate) fn texture_unchanged_since(start: usize, end: usize, since: u64) -> bool {
    light() && published_unchanged_since(start, end, since)
}

fn published_unchanged_since(start: usize, end: usize, since: u64) -> bool {
    if since == 0 || start >= end {
        return false;
    }
    let first = start / PAGE;
    let last = end.div_ceil(PAGE);
    if !PUBLISHED.all(first, last) {
        return false;
    }
    let j = journal();
    published(&j, first * PAGE, last * PAGE)
        && j.notes.all_at_most(first, last, since)
        && published(&j, first * PAGE, last * PAGE)
}

/// Whether `[start, end)` is known to have no new title writes since journal
/// asking `since`: either `ask_once` just queried `[start, end)` at a newer
/// asking and no page there has a note newer than `since`, or
/// (`VICTORY_LIGHT_REFRESH=1`) every 64 KiB block is published clean and no
/// page has a note newer than `since`. Returns the asking tick up to which
/// the range is clean.
pub(crate) fn range_unchanged_since(start: usize, end: usize, since: u64) -> Option<u64> {
    if since == 0 || start >= end {
        return None;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    if j.ahead_asked > since && j.covers(first, last) {
        if j.notes.all_at_most(first, last, since) {
            j.used(first, last);
            return Some(j.ahead_asked);
        }
        return None;
    }
    if light()
        && published(&j, first * PAGE, last * PAGE)
        && j.notes.all_at_most(first, last, since)
        && published(&j, first * PAGE, last * PAGE)
    {
        return Some(since);
    }
    None
}

/// In-flight view `guard()` + `JOURNAL` updates, keyed by `(first, last)`
/// page ranges so overlapping `writes()` calls wait until the journal holds
/// what a concurrent `guard()` just marked clean.
struct Asking {
    active: Vec<(u64, usize, usize)>,
    next: u64,
}

static ASKING: Mutex<Asking> = Mutex::new(Asking {
    active: Vec::new(),
    next: 0,
});
static ASKING_DONE: std::sync::Condvar = std::sync::Condvar::new();

struct AskingHold(u64);

/// One asking publishes its coverage. Another asking waits for that publish.
/// A `writes` of different pages does not: it never replaces `ahead`.
static ASK_PUBLISH: Mutex<()> = Mutex::new(());

/// Asks that found other ranges held and did not overlap them, asks that
/// waited because a range overlapped, and page ranges a span hold registered.
static ASK_HOLD_BESIDE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ASK_HOLD_WAIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ASK_HOLD_SPANS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ASK_HOLD_WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a submission's asking holds only the page ranges it is about to
/// pass to `GetWriteWatch`, instead of every address
/// (`VICTORY_ASK_HOLD_RANGES=1`; off by default).
///
/// The call resets the pages it is given. Another call on those same pages
/// has to wait until the reset pages are in the journal, or it can reset
/// them first and neither side keeps the write. A call on other pages does
/// not share that reset. The journal's coverage is still published by one
/// asking at a time. Off, the asking holds every address, as before.
fn ask_hold_ranges() -> bool {
    #[cfg(test)]
    if let Some(on) = ASK_HOLD_RANGES_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On unless `0`: runs 278 and 281, the textures' write-watch asks 6.4 ms
    // to 2 ms a frame, no texture late.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_HOLD_RANGES").is_none_or(|v| v != "0"))
}

fn ask_publish() -> Option<std::sync::MutexGuard<'static, ()>> {
    if !ask_hold_ranges() {
        return None;
    }
    Some(ASK_PUBLISH.lock().unwrap_or_else(|e| e.into_inner()))
}

fn hold_kernel_spans(pieces: &[(usize, usize)], gap: usize, include_singletons: bool) -> AskingHold {
    if !ask_hold_ranges() {
        return AskingHold::hold_all();
    }
    AskingHold::hold_spans(&kernel_query_spans(pieces, gap, include_singletons))
}

/// Holds every page [`ask_once`]'s legacy path can reset: the merged runs of
/// the submission's ranges, gaps included, with no view filter. The filter
/// runs again inside [`ask_ahead_held`] and can keep a range it rejected a
/// moment earlier. Merging the whole input covers that query and the
/// single-range calls that follow it.
fn hold_ask_once_ranges(ranges: &[(usize, usize)]) -> AskingHold {
    if !ask_hold_ranges() {
        return AskingHold::hold_all();
    }
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| first < last)
        .collect();
    pieces.sort_unstable();
    AskingHold::hold_spans(&kernel_query_spans(&pieces, AHEAD_GAP, true))
}

fn note_ask_hold(waited: bool, beside: bool) {
    if !ask_hold_ranges() {
        return;
    }
    if waited {
        ASK_HOLD_WAIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else if beside {
        ASK_HOLD_BESIDE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Set while a thread sits in [`AskingHold`]'s wait, so a test can see the
/// wait without sleeping. Off, the counter does not move.
struct AskHoldWaiting(bool);

impl AskHoldWaiting {
    fn enter() -> Self {
        let on = ask_hold_ranges();
        if on {
            ASK_HOLD_WAITING.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        Self(on)
    }
}

impl Drop for AskHoldWaiting {
    fn drop(&mut self) {
        if self.0 {
            ASK_HOLD_WAITING.fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
    }
}

/// The write-watch frame line's extra words. Empty with the switch off, so
/// that line stays as it was.
pub(crate) fn ask_hold_ranges_suffix(frames: f64) -> String {
    if !ask_hold_ranges() {
        return String::new();
    }
    let frames = frames.max(1.0);
    let beside = ASK_HOLD_BESIDE.swap(0, std::sync::atomic::Ordering::Relaxed);
    let waited = ASK_HOLD_WAIT.swap(0, std::sync::atomic::Ordering::Relaxed);
    let spans = ASK_HOLD_SPANS.swap(0, std::sync::atomic::Ordering::Relaxed);
    format!(
        " VICTORY_ASK_HOLD_RANGES=1: {:.0} asks ran beside other ranges, {:.0} waited on an overlapping range, {:.0} ranges held",
        beside as f64 / frames,
        waited as f64 / frames,
        spans as f64 / frames,
    )
}

impl AskingHold {
    fn hold(first: usize, last: usize) -> Self {
        let mut a = ASKING.lock().unwrap_or_else(|e| e.into_inner());
        let overlaps = |a: &Asking| a.active.iter().any(|&(_, f, l)| f < last && first < l);
        let waited = overlaps(&a);
        if waited {
            let began = std::time::Instant::now();
            let _waiting = AskHoldWaiting::enter();
            while overlaps(&a) {
                a = ASKING_DONE.wait(a).unwrap_or_else(|e| e.into_inner());
            }
            crate::refresh_split::waited(crate::refresh_split::Wait::Asking, began);
        }
        note_ask_hold(waited, !a.active.is_empty());
        a.next += 1;
        let id = a.next;
        a.active.push((id, first, last));
        Self(id)
    }

    fn hold_spans(spans: &[(usize, usize)]) -> Self {
        let mut a = ASKING.lock().unwrap_or_else(|e| e.into_inner());
        let overlaps = |a: &Asking| {
            a.active.iter().any(|&(_, f, l)| spans.iter().any(|&(first, last)| first < l && f < last))
        };
        let waited = overlaps(&a);
        if waited {
            let began = std::time::Instant::now();
            let _waiting = AskHoldWaiting::enter();
            while overlaps(&a) {
                a = ASKING_DONE.wait(a).unwrap_or_else(|e| e.into_inner());
            }
            crate::refresh_split::waited(crate::refresh_split::Wait::Asking, began);
        }
        note_ask_hold(waited, !spans.is_empty() && !a.active.is_empty());
        a.next += 1;
        let id = a.next;
        let mut n = 0u64;
        for &(first, last) in spans {
            if first < last {
                a.active.push((id, first, last));
                n += 1;
            }
        }
        if n != 0 {
            ASK_HOLD_SPANS.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        }
        Self(id)
    }

    fn hold_all() -> Self {
        Self::hold(0, usize::MAX)
    }
}

impl Drop for AskingHold {
    fn drop(&mut self) {
        let mut a = ASKING.lock().unwrap_or_else(|e| e.into_inner());
        a.active.retain(|&(id, _, _)| id != self.0);
        ASKING_DONE.notify_all();
    }
}

#[cfg(test)]
fn asking_overlaps(first: usize, last: usize) -> bool {
    let a = ASKING.lock().unwrap_or_else(|e| e.into_inner());
    a.active.iter().any(|&(_, f, l)| f < last && first < l)
}

thread_local! {
    static TLS_ANSWER: std::cell::RefCell<Vec<(usize, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn with_answer_buffer<T>(f: impl FnOnce(&mut Vec<(usize, u64)>) -> T) -> T {
    TLS_ANSWER.with(|buf| {
        if let Ok(mut answer) = buf.try_borrow_mut() {
            answer.clear();
            f(&mut answer)
        } else {
            f(&mut Vec::new())
        }
    })
}

pub(crate) enum CopyAnswer<'a> {
    Clean,
    Dirty {
        now: u64,
        written: &'a [(usize, u64)],
        path: crate::refresh_split::Path,
    },
    Uncovered,
}

/// Checks the journal once (with `copied` already locked by the caller) for
/// `[start, end)`, collecting only pages where `write > copied[p - base].max(ranged)`.
pub(crate) fn try_journal_for_copy<R>(
    start: usize,
    end: usize,
    base: usize,
    copied: &mut [u64],
    ranged: u64,
    f: impl FnOnce(CopyAnswer<'_>, &mut [u64]) -> R,
) -> R {
    use crate::record_timing::{Stage, add_since};
    use crate::refresh_split::Path;

    if start >= end {
        return f(CopyAnswer::Uncovered, copied);
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let sample = sample_watch_cost();
    let j = journal();
    add_since(Stage::WatchReadLock, sample);
    let looking = sample.map(|_| std::time::Instant::now());
    let by_ahead = j.covers(first, last);
    let by_bits = !by_ahead && light() && published(&j, first * PAGE, last * PAGE);
    let view_tick = if !by_ahead && !by_bits {
        view_ahead_covers(first, last)
    } else {
        None
    };
    let by_view_ahead = view_tick.is_some();
    add_since(Stage::WatchCoverage, looking);
    if !by_ahead && !by_bits && !by_view_ahead {
        return f(CopyAnswer::Uncovered, copied);
    }
    if by_ahead {
        j.used(first, last);
    }
    if by_view_ahead {
        crate::refresh_split::guard_lean_add(crate::refresh_split::GuardLeanStat::ViewAheadHit, 1);
    }
    add_answer_lean_counts(1, 0, 0, 0);
    let allow_light = watch_lean() || light();
    let notes_t = sample.map(|_| std::time::Instant::now());
    with_answer_buffer(|buf| {
        let has_zero = {
            let taken = &copied[first - base..last - base];
            let has_zero = ranged == 0 && taken.contains(&0);
            let all_zero = has_zero && !taken.iter().any(|&t| t != 0);
            if all_zero {
                buf.clear();
            } else {
                j.notes.collect_for_copy(first, last, Some((taken, ranged)), buf);
            }
            has_zero
        };
        if allow_light && !has_zero && buf.is_empty() {
            add_since(Stage::WatchCleanNotes, notes_t);
            if by_bits {
                LIGHT_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            drop(j);
            return f(CopyAnswer::Clean, copied);
        }
        add_since(Stage::WatchAnswerNotes, notes_t);
        let (now, path) = if by_ahead {
            (j.ahead_asked, Path::Ahead)
        } else if let Some(tick) = view_tick {
            (tick, Path::Guards)
        } else {
            LIGHT_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (next_asking(&j), Path::Bits)
        };
        drop(j);
        f(CopyAnswer::Dirty { now, written: buf, path }, copied)
    })
}

/// Runs `writes` into a reusable thread-local answer buffer, skipping groups
/// and clean notes when `taken` is supplied.
pub(crate) fn with_writes_for_copy<R>(
    start: usize,
    end: usize,
    guarded: bool,
    taken: Option<(&[u64], u64)>,
    f: impl FnOnce(Option<(u64, &[(usize, u64)])>) -> R,
) -> R {
    let light = if light_kept() { 1 + u8::from(light()) } else { 0 };
    if guarded && light_mode() == 1 {
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if (CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1).is_multiple_of(65_536) {
            let [bits, locked, filled] = light_asks();
            tracing::info!(
                "refreshes of host copies go the light way (VICTORY_LIGHT_REFRESH=1): of the last 65536 askings that allowed for view memory {bits} were answered by the bits of their blocks and {locked} took the guards' lock (the others were of memory the kernel watches); {filled} holes found filled with nobody telling"
            );
        }
    }
    add_answer_lean_counts(1, 0, 0, 0);
    with_answer_buffer(|buf| {
        let res = writes_by_source_into(start, end, guarded, light, taken, buf);
        f(res.map(|(now, _)| (now, buf.as_slice())))
    })
}

/// Returns a fresh asking number and the notes of `[first, last)` while holding
/// the range's shards for reading (used when nothing new needs to be noted).
fn fresh_answer(first: usize, last: usize, since: u64) -> (u64, Vec<(usize, u64)>) {
    let mut out = Vec::new();
    let now = fresh_answer_into(first, last, since, None, &mut out);
    (now, out)
}

fn fresh_answer_into(
    first: usize,
    last: usize,
    since: u64,
    taken: Option<(&[u64], u64)>,
    out: &mut Vec<(usize, u64)>,
) -> u64 {
    let j = journal();
    if since != 0 && j.notes.all_at_most(first, last, since) {
        out.clear();
        return since;
    }
    let held = j.notes.hold(shards_of(first, last), false);
    if answer_lean() {
        held.collect_for_copy(first, last, taken, out);
    } else {
        *out = held.range(first, last);
    }
    next_asking(&j)
}

/// Notes `pages` written and returns `(now, notes of [first, last))`, running
/// `publish` when `light != 0` (`guards_asked` is true).
fn note_answer(
    first: usize,
    last: usize,
    pages: &[usize],
    guards_asked: bool,
    light: u8,
    since: u64,
) -> (u64, Vec<(usize, u64)>) {
    let mut out = Vec::new();
    let now = note_answer_into(first, last, pages, guards_asked, light, since, None, &mut out);
    (now, out)
}

#[allow(clippy::too_many_arguments)]
fn note_answer_into(
    first: usize,
    last: usize,
    pages: &[usize],
    guards_asked: bool,
    light: u8,
    since: u64,
    taken: Option<(&[u64], u64)>,
    out: &mut Vec<(usize, u64)>,
) -> u64 {
    let guard_lean = guard_answer_lean();
    // The caller holds the asking for this range. A clean answer can keep
    // the texture's tick, so it never steps over a write in flight.
    if since != 0 && pages.is_empty() && !(guards_asked && light != 0 && told()) {
        if guard_lean {
            crate::refresh_split::guard_lean_add(crate::refresh_split::GuardLeanStat::NoNoteShared, 1);
        }
        return fresh_answer_into(first, last, since, taken, out);
    }
    let lean = answer_lean();
    if guard_lean && pages.is_empty() && (!(guards_asked && light != 0 && told()) || !has_fresh_holes(first * PAGE, last * PAGE)) {
        crate::refresh_split::guard_lean_add(crate::refresh_split::GuardLeanStat::NoNoteShared, 1);
        if guards_asked && light != 0 {
            LIGHT_ASKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return fresh_answer_into(first, last, since, taken, out);
    }
    let port7 = port_journal();
    if port7 || guard_lean {
        let j = journal();
        let now = if pages.is_empty() {
            if guard_lean {
                crate::refresh_split::guard_lean_add(crate::refresh_split::GuardLeanStat::NoNoteShared, 1);
            }
            if since != 0 && j.notes.all_at_most(first, last, since) {
                out.clear();
                since
            } else {
                let held = j.notes.hold(shards_of(first, last), false);
                if lean {
                    held.collect_for_copy(first, last, taken, out);
                } else {
                    *out = held.range(first, last);
                }
                next_asking(&j)
            }
        } else {
            let mut held =
                j.notes
                    .hold(shards_of(first, last) | shards_of_pages(pages.iter().copied()), true);
            let now = next_asking(&j);
            for &page in pages {
                held.note(page, now);
            }
            if port7 {
                port7_count(P7_SHARED_NOTES, 1);
            }
            if guard_lean {
                crate::refresh_split::guard_lean_add(crate::refresh_split::GuardLeanStat::ShardNoted, 1);
            }
            if lean {
                held.collect_for_copy(first, last, taken, out);
            } else {
                *out = held.range(first, last);
            }
            now
        };
        if guards_asked && light != 0 {
            LIGHT_ASKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            publish(&j, pages, first * PAGE, last * PAGE, told());
        }
        return now;
    }
    if pages.is_empty() && (!(guards_asked && light != 0) || (publish_shared() && !told())) {
        return fresh_answer_into(first, last, 0, taken, out);
    }
    let mut j = journal_mut();
    let now = next_asking(&j);
    for &page in pages {
        j.notes.note(page, now);
    }
    if guards_asked && light != 0 {
        LIGHT_ASKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        publish(&j, pages, first * PAGE, last * PAGE, told());
    }
    if lean {
        j.notes.collect_mut_for_copy(first, last, taken, out);
    } else {
        *out = j.notes.range_mut(first, last);
    }
    now
}

/// [`writes`] with the light refresh as `light` says ([`light`]): 0, as
/// without the switch, no bit is set or asked; 1, the blocks the asking
/// leaves clean get their bits and none is asked (the phase of `alt`
/// without); 2, a range whose blocks all have their bit is answered from
/// the journal.
#[cfg(test)]
fn writes_as(start: usize, end: usize, guarded: bool, light: u8) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_by_source(start, end, guarded, light).map(|answer| answer.pages)
}

fn writes_by_source(start: usize, end: usize, guarded: bool, light: u8) -> Option<WriteAnswer> {
    let mut pages = Vec::new();
    let (now, guarded) = writes_by_source_into(start, end, guarded, light, None, &mut pages)?;
    Some(WriteAnswer { pages: (now, pages), guarded })
}

fn writes_by_source_into(
    start: usize,
    end: usize,
    guarded: bool,
    light: u8,
    taken: Option<(&[u64], u64)>,
    out: &mut Vec<(usize, u64)>,
) -> Option<(u64, bool)> {
    use crate::record_timing::{Stage, add_since};
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let lean = answer_lean();
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    use crate::refresh_split::Path;
    let answer = |now, guarded, path: Path| {
        crate::refresh_split::answered(path);
        Some((now, guarded))
    };
    let sample = sample_watch_cost();
    let begin = || sample.map(|_| std::time::Instant::now());
    // Asked ahead with the submission's other ranges: the journal has it,
    // and readers need not wait for one another.
    {
        let j = journal();
        add_since(Stage::WatchReadLock, sample);
        if j.covers(first, last) {
            j.used(first, last);
            let notes = begin();
            if lean {
                j.notes.collect_for_copy(first, last, taken, out);
            } else {
                *out = j.notes.range(first, last);
            }
            add_since(Stage::WatchAnswerNotes, notes);
            return answer(j.ahead_asked, false, Path::Ahead);
        }
        // The light refresh: every block of the range is read-only by our
        // hand and unwritten since an asking noted it, or a hole noted for
        // good ([`PUBLISHED`]). The guards would find nothing written and
        // this asking would note nothing: its number and the journal as it
        // is are the answer, with the guards' lock not taken, no writer's
        // lock on the journal, and no kernel call.
        if guarded && light == 2 && published(&j, first * PAGE, last * PAGE) {
            LIGHT_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let held = j.notes.hold(shards_of(first, last), false);
            if lean {
                held.collect_for_copy(first, last, taken, out);
            } else {
                *out = held.range(first, last);
            }
            return answer(next_asking(&j), true, Path::Bits);
        }
        if let Some(tick) = view_ahead_covers(first, last) {
            crate::refresh_split::guard_lean_add(crate::refresh_split::GuardLeanStat::ViewAheadHit, 1);
            let notes = begin();
            if lean {
                j.notes.collect_for_copy(first, last, taken, out);
            } else {
                *out = j.notes.range(first, last);
            }
            add_since(Stage::WatchAnswerNotes, notes);
            return answer(tick, true, Path::Guards);
        }
    }
    let guard_lean = guard_answer_lean();
    // View memory the guards hold: they answer, and the journal's lock is
    // not held over their look (refreshes on several threads queued behind
    // it, most of a frame's answers being such views).
    let lookup = begin();
    let is_known = guarded && known_view(first * PAGE);
    add_since(Stage::WatchGuardLookup, lookup);
    if is_known {
        let holding = begin();
        let _asking = AskingHold::hold(first, last);
        add_since(Stage::WatchAskingHold, holding);
        if guard_lean {
            let va_epoch = view_ahead_epoch();
            let looking = crate::record_timing::start();
            let res = with_guard_written_buffer(|written| {
                let ok = guard_into(first * PAGE, last * PAGE, false, written);
                crate::record_timing::add_since(crate::record_timing::Stage::WatchView, looking);
                if ok {
                    let notes = begin();
                    let now = note_answer_into(first, last, written, true, light, 0, taken, out);
                    add_since(Stage::WatchAnswerNotes, notes);
                    Some(now)
                } else {
                    None
                }
            });
            if let Some(now) = res {
                if let Some(epoch) = va_epoch {
                    view_ahead_record(first, last, now, epoch);
                }
                return answer(now, true, Path::Guards);
            }
        } else {
            let looking = crate::record_timing::start();
            let written = guard(first * PAGE, last * PAGE);
            crate::record_timing::add_since(crate::record_timing::Stage::WatchView, looking);
            if let Some(written) = written {
                let notes = begin();
                let now = note_answer_into(first, last, &written, true, light, 0, taken, out);
                add_since(Stage::WatchAnswerNotes, notes);
                return answer(now, true, Path::Guards);
            }
        }
        drop(_asking);
        // Not a view after all (stale `VIEWS` bit): forget and ask the kernel.
        forget_views(first, last);
    }
    // View memory the kernel would refuse when the caller does not ask the
    // guards (e.g. textures, which follow up with `guarded = true`).
    if !guarded && refused_as_view(first, last) {
        return None;
    }
    let holding = begin();
    let _asking = AskingHold::hold(first, last);
    add_since(Stage::WatchAskingHold, holding);
    if port_journal() || guard_lean {
        {
            let j = journal();
            if j.covers(first, last) {
                j.used(first, last);
                if lean {
                    j.notes.collect_for_copy(first, last, taken, out);
                } else {
                    *out = j.notes.range(first, last);
                }
                return answer(j.ahead_asked, false, Path::Ahead);
            }
            if guarded && light == 2 && published(&j, first * PAGE, last * PAGE) {
                LIGHT_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let held = j.notes.hold(shards_of(first, last), false);
                if lean {
                    held.collect_for_copy(first, last, taken, out);
                } else {
                    *out = held.range(first, last);
                }
                return answer(next_asking(&j), true, Path::Bits);
            }
            if let Some(tick) = view_ahead_covers(first, last) {
                crate::refresh_split::guard_lean_add(crate::refresh_split::GuardLeanStat::ViewAheadHit, 1);
                if lean {
                    j.notes.collect_for_copy(first, last, taken, out);
                } else {
                    *out = j.notes.range(first, last);
                }
                return answer(tick, true, Path::Guards);
            }
        }
        let known_view = guarded && known_view(first * PAGE);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let va_epoch = view_ahead_epoch();
        if guard_lean {
            return with_guard_written_buffer(|pages| {
                let mut guards_asked = false;
                let got_kernel = !known_view && kernel_written_pages_into(first, last, pages, true);
                if !got_kernel {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(
                        if known_view {
                            crate::copystat::C::WatchKnownView
                        } else {
                            crate::copystat::C::WatchFailed
                        },
                        1,
                    );
                    if !guarded {
                        return None;
                    }
                    guards_asked = true;
                    #[cfg(feature = "diagnostics")]
                    let guarding = std::time::Instant::now();
                    let mut got_guard = guard_into(first * PAGE, last * PAGE, false, pages);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(
                        crate::copystat::C::GuardUs,
                        guarding.elapsed().as_micros() as u64,
                    );
                    if !got_guard && known_view {
                        forget_views(first, last);
                        if kernel_written_pages_into(first, last, pages, true) {
                            guards_asked = false;
                            got_guard = true;
                        }
                    }
                    if !got_guard {
                        return None;
                    }
                    #[cfg(feature = "diagnostics")]
                    if guards_asked {
                        use crate::copystat::{C, add};
                        add(C::Watches, 1);
                        add(C::WatchUs, started.elapsed().as_micros() as u64);
                        slow(started.elapsed().as_micros() as u64);
                    }
                }
                let path = if !guards_asked {
                    Path::Kernel
                } else if known_view {
                    Path::Guards
                } else {
                    Path::KernelThenGuards
                };
                let notes = begin();
                let now = note_answer_into(first, last, pages, guards_asked, light, 0, taken, out);
                add_since(Stage::WatchAnswerNotes, notes);
                if guards_asked && let Some(epoch) = va_epoch {
                    view_ahead_record(first, last, now, epoch);
                }
                answer(now, guards_asked, path)
            });
        }
        let mut guards_asked = false;
        let pages = match if known_view { None } else { kernel_written(first, last) } {
            Some(pages) => pages,
            None => {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(
                    if known_view {
                        crate::copystat::C::WatchKnownView
                    } else {
                        crate::copystat::C::WatchFailed
                    },
                    1,
                );
                if !guarded {
                    return None;
                }
                guards_asked = true;
                #[cfg(feature = "diagnostics")]
                let guarding = std::time::Instant::now();
                let mut written = guard(first * PAGE, last * PAGE);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(
                    crate::copystat::C::GuardUs,
                    guarding.elapsed().as_micros() as u64,
                );
                if written.is_none() && known_view {
                    forget_views(first, last);
                    if let Some(pages) = kernel_written(first, last) {
                        guards_asked = false;
                        written = Some(pages);
                    }
                }
                #[cfg(feature = "diagnostics")]
                if written.is_some() && guards_asked {
                    use crate::copystat::{C, add};
                    add(C::Watches, 1);
                    add(C::WatchUs, started.elapsed().as_micros() as u64);
                    slow(started.elapsed().as_micros() as u64);
                }
                written?
            }
        };
        let path = if !guards_asked {
            Path::Kernel
        } else if known_view {
            Path::Guards
        } else {
            Path::KernelThenGuards
        };
        let notes = begin();
        let now = note_answer_into(first, last, &pages, guards_asked, light, 0, taken, out);
        add_since(Stage::WatchAnswerNotes, notes);
        return answer(now, guards_asked, path);
    }
    let kernel = crate::record_timing::start();
    let mut j_guard = journal_mut();
    crate::record_timing::add_since(crate::record_timing::Stage::WatchKernel, kernel);
    // The same under the writer's lock: an asking may have come between.
    if j_guard.covers(first, last) {
        j_guard.used(first, last);
        if lean {
            j_guard.notes.collect_mut_for_copy(first, last, taken, out);
        } else {
            *out = j_guard.notes.range_mut(first, last);
        }
        return answer(j_guard.ahead_asked, false, Path::Ahead);
    }
    if guarded && light == 2 && published(&j_guard, first * PAGE, last * PAGE) {
        LIGHT_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let now = next_asking(&j_guard);
        if lean {
            j_guard.notes.collect_mut_for_copy(first, last, taken, out);
        } else {
            *out = j_guard.notes.range_mut(first, last);
        }
        return answer(now, true, Path::Bits);
    }
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    let len = count.max(j_guard.found.len());
    j_guard.found.resize(len, 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // View memory the guards already hold cannot be write-watched: the
    // kernel asking would only fail. Copies of it are flushed many times a
    // frame, each time paying that failed call before the guards answer.
    let known_view = guarded && known_view(first * PAGE);
    let failed = known_view || {
        let calling = crate::record_timing::start();
        let failed = unsafe {
            // SAFETY: the answer buffer holds `count` entries.
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                j_guard.found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            ) != 0
        };
        crate::refresh_split::kernel(calling, (last - first) * PAGE);
        failed
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        if known_view {
            crate::copystat::C::WatchKnownView
        } else {
            crate::copystat::C::WatchFailed
        },
        failed as u64,
    );
    if !failed {
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
        }
        let now = next_asking(&j_guard);
        let j_ref = &mut *j_guard;
        let mut prev = usize::MAX;
        for &at in &j_ref.found[..count] {
            let page = at / PAGE;
            if !lean || page != prev {
                j_ref.notes.note(page, now);
                prev = page;
            }
        }
        if lean {
            j_ref.notes.collect_mut_for_copy(first, last, taken, out);
        } else {
            *out = j_ref.notes.range_mut(first, last);
        }
        return answer(now, false, Path::Kernel);
    }
    if !guarded {
        return None;
    }
    drop(j_guard);
    #[cfg(feature = "diagnostics")]
    let guarding = std::time::Instant::now();
    let written = guard(first * PAGE, last * PAGE);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
    let Some(pages) = written else {
        if known_view {
            forget_views(first, last);
            let mut j_guard = journal_mut();
            count = (last - first) * PAGE / KERNEL_PAGE;
            let len = count.max(j_guard.found.len());
            j_guard.found.resize(len, 0);
            // SAFETY: the answer buffer holds `count` entries.
            let retry_failed = unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    (first * PAGE) as *const _,
                    (last - first) * PAGE,
                    j_guard.found.as_mut_ptr().cast(),
                    &mut count,
                    &mut granularity,
                ) != 0
            };
            if !retry_failed {
                let now = next_asking(&j_guard);
                let j_ref = &mut *j_guard;
                let mut prev = usize::MAX;
                for &at in &j_ref.found[..count] {
                    let page = at / PAGE;
                    if !lean || page != prev {
                        j_ref.notes.note(page, now);
                        prev = page;
                    }
                }
                if lean {
                    j_ref.notes.collect_mut_for_copy(first, last, taken, out);
                } else {
                    *out = j_ref.notes.range_mut(first, last);
                }
                return answer(now, false, Path::Kernel);
            }
        }
        return None;
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let mut j_guard = journal_mut();
    let now = next_asking(&j_guard);
    for &page in &pages {
        j_guard.notes.note(page, now);
    }
    if light != 0 {
        LIGHT_ASKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        publish(&j_guard, &pages, first * PAGE, last * PAGE, told());
    }
    if lean {
        j_guard.notes.collect_mut_for_copy(first, last, taken, out);
    } else {
        *out = j_guard.notes.range_mut(first, last);
    }
    answer(now, true, if known_view { Path::Guards } else { Path::KernelThenGuards })
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (page, write) in pages {
            if seen.get(&page).is_some_and(|&last| last >= write) {
                continue;
            }
            let (start, end) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
            if start >= end {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            match ranges.last_mut() {
                Some((_, last)) if *last == start => *last = end,
                _ => ranges.push((start, end)),
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether `VICTORY_VIEW_ASK=1` or `VICTORY_GUARD_ASK=1` forces kernel asks.
fn ask_view() -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASK.get_or_init(|| {
        ["VICTORY_VIEW_ASK", "VICTORY_GUARD_ASK"]
            .iter()
            .any(|n| std::env::var_os(n).is_some_and(|v| v == "1"))
    })
}

/// Whether the block holding `start` is view memory the guards already
/// hold (read-only by our hand, or noted absent): asking the kernel's write
/// watch about it can only fail. `VICTORY_VIEW_ASK=1` (or
/// `VICTORY_GUARD_ASK=1`) asks the kernel anyway, as before.
fn known_view(start: usize) -> bool {
    if ask_view() {
        return false;
    }
    let first = start / BLOCK;
    // The light refresh: a block known by its bit is read-only by our hand
    // or a hole the guards noted, which is what they are asked below.
    if light() && PUBLISHED.all(first, first + 1) {
        return true;
    }
    if port_guard() && VIEWS.any(first, first + 1) {
        port6_count(P6_NOT_ASKED, 1);
        return true;
    }
    let g = guards_looking();
    g.protected.contains(&first) || g.absent.contains(&first)
}

/// Whether the block at `at` is known view memory (the guards hold it, or
/// its light-refresh bit says so): the write watch cannot answer for a
/// range starting there, and [`writes`] with `guarded` asks the guards
/// first (forgetting a stale view and asking the kernel). Textures' checks
/// with `VICTORY_TEXTURE_VIEW_GUARDS=1`.
pub(crate) fn known_view_at(at: usize) -> bool {
    known_view(at)
}

/// Whether `[first, last)` is known view memory that the kernel would refuse
/// (`VICTORY_PORT_GUARD=1`).
fn refused_as_view(first: usize, last: usize) -> bool {
    if !port_guard() || ask_view() {
        return false;
    }
    let refused = VIEWS.any(first, last) || (light() && PUBLISHED.any(first, last));
    if refused {
        port6_count(P6_NOT_ASKED, 1);
    }
    refused
}

/// Shared guards' lock and per-block claims (`VICTORY_PORT_GUARD=1`, off by
/// default): write faults and refreshes take [`GUARDS`] shared and claim only
/// the blocks whose state they change ([`BUSY`]), waiting only on the same
/// block.
pub(crate) fn port_guard() -> bool {
    #[cfg(test)]
    if PORT_GUARD_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Not together with `VICTORY_FAULT_ASIDE=1`: with aliased views the two
    // lost a write in about one stress run in twenty, so the fault path's
    // own claims win and the shared guards stay off.
    *ON.get_or_init(|| {
        let asked = std::env::var("VICTORY_PORT_GUARD").is_ok_and(|v| v.trim() == "1");
        let aside = std::env::var("VICTORY_FAULT_ASIDE").is_ok_and(|v| v.trim() == "1");
        if asked && aside {
            tracing::warn!("VICTORY_PORT_GUARD=1 is left off while VICTORY_FAULT_ASIDE=1 is on");
        }
        asked && !aside
    })
}

/// Write faults open their block without taking [`GUARDS`]
/// (`VICTORY_FAULT_ASIDE=1`, off by default).
///
/// The fault claims only the blocks it changes ([`BUSY`]), clears their
/// guarded and clean bits, and gives write access back. A refresh, a
/// protect, or a publish marks a block clean only while it holds that
/// block's claim and the block is still guarded, so a write that cleared
/// the clean bit cannot be forgotten. Faults on different blocks do not
/// queue behind one another or behind whoever holds [`GUARDS`] alone.
///
/// Off, the fault takes [`GUARDS`] alone as before.
pub(crate) fn fault_aside() -> bool {
    #[cfg(test)]
    if let Some(on) = FAULT_ASIDE_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_FAULT_ASIDE").is_ok_and(|v| v.trim() == "1"))
}

/// With [`port_guard`]: whether a submission's front refresh planning folds
/// per-list touches on worker threads (`VICTORY_PORT_GUARD_PLAN=0`: on the
/// submitting thread, as before).
pub(crate) fn port_guard_plan() -> bool {
    if !port_guard() {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_GUARD_PLAN").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    pub(crate) static PORT_GUARD_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAULT_ASIDE_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static WATCH_LEAN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Blocks whose state a thread holding [`GUARDS`] shared is currently changing.
static BUSY: Bits = Bits::new();

/// Claims of blocks ([`BUSY`]), released on drop.
struct Claims(Vec<usize>);

impl Claims {
    /// Acquires claims for `blocks` in ascending block order so no two callers
    /// wait on each other in opposite order.
    fn wait_for(blocks: &[usize]) -> Claims {
        debug_assert!(blocks.windows(2).all(|w| w[0] < w[1]));
        let mut spun = 0u64;
        for &block in blocks {
            let mut tries = 0u32;
            while !BUSY.try_set(block) {
                tries += 1;
                spun += 1;
                if tries < 64 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
        if spun != 0 {
            port6_count(P6_CLAIM_SPINS, spun);
        }
        let claims = Claims(blocks.to_vec());
        // So a nested [`claim_blocks`] on the same block does not wait for
        // itself when [`fault_aside`] is also on. Off, nothing is recorded.
        if fault_aside() {
            note_held(&claims.0);
        }
        claims
    }

    /// Attempts to claim `block` without waiting.
    fn try_one(&mut self, block: usize) -> bool {
        if fault_aside() && thread_holds(block) {
            return true;
        }
        let got = BUSY.try_set(block);
        if got {
            self.0.push(block);
            if fault_aside() {
                note_held(&[block]);
            }
        } else {
            port6_count(P6_CLAIMS_MISSED, 1);
        }
        got
    }

    fn none() -> Claims {
        Claims(Vec::new())
    }

    fn holds(&self, block: usize) -> bool {
        self.0.contains(&block)
    }
}

impl Drop for Claims {
    fn drop(&mut self) {
        // Forget before clearing, so a thread that takes the block in
        // between cannot have its own note removed.
        forget_held(&self.0);
        for &block in &self.0 {
            BUSY.clear(block);
        }
    }
}

// Blocks this thread has claimed (`claim_blocks`, `Claims::wait_for`).
thread_local! {
    static HELD_BLOCKS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn thread_holds(block: usize) -> bool {
    HELD_BLOCKS.with(|h| h.borrow().contains(&block))
}

fn note_held(blocks: &[usize]) {
    if blocks.is_empty() {
        return;
    }
    HELD_BLOCKS.with(|h| h.borrow_mut().extend_from_slice(blocks));
}

fn forget_held(blocks: &[usize]) {
    if blocks.is_empty() {
        return;
    }
    HELD_BLOCKS.with(|h| {
        let mut held = h.borrow_mut();
        if held.is_empty() {
            return;
        }
        for &block in blocks {
            if let Some(i) = held.iter().rposition(|&b| b == block) {
                held.swap_remove(i);
            }
        }
    });
}

fn holds_higher_than(block: usize) -> bool {
    HELD_BLOCKS.with(|h| h.borrow().iter().any(|&b| b > block))
}

/// Claims `blocks` (sorted, unique) that this thread does not already hold.
/// `None` when waiting would invert claim order: this thread already holds
/// a higher block, and the other side claims in ascending order
/// ([`Claims::wait_for`]). The caller then leaves the block for the next
/// asking instead of deadlocking.
fn claim_blocks(blocks: &[usize]) -> Option<Claims> {
    debug_assert!(blocks.windows(2).all(|w| w[0] < w[1]));
    let needed: Vec<usize> = blocks.iter().copied().filter(|&b| !thread_holds(b)).collect();
    if needed.is_empty() {
        return Some(Claims::none());
    }
    if holds_higher_than(needed[0]) {
        return None;
    }
    // The clock starts only once a claim is busy, so an uncontended fault
    // does not read the timer.
    let mut began: Option<std::time::Instant> = None;
    let mut spun = 0u64;
    for &block in &needed {
        let mut tries = 0u32;
        while !BUSY.try_set(block) {
            if began.is_none() {
                began = Some(std::time::Instant::now());
            }
            tries += 1;
            spun += 1;
            if tries < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
    if let Some(began) = began {
        port6_count(P6_CLAIM_SPINS, spun);
        let ns = began.elapsed().as_nanos() as u64;
        ASIDE_CLAIM_WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ASIDE_CLAIM_WAIT_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        bump_max(&ASIDE_CLAIM_WAIT_MAX, ns);
    }
    note_held(&needed);
    Some(Claims(needed))
}

fn bump_max(cell: &std::sync::atomic::AtomicU64, value: u64) {
    let mut cur = cell.load(std::sync::atomic::Ordering::Relaxed);
    while value > cur {
        match cell.compare_exchange_weak(
            cur,
            value,
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(seen) => cur = seen,
        }
    }
}

/// [`fault_aside`]: blocks opened without [`GUARDS`], faults that were not
/// ours, claim waits, nanoseconds waited, and the longest single wait.
static ASIDE_OPENED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ASIDE_FAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ASIDE_CLAIM_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ASIDE_CLAIM_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ASIDE_CLAIM_WAIT_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bumped when a block is opened or told written under [`fault_aside`].
/// [`settle_clean`] sets the clean bit only if this is unchanged across the
/// set, so an open that could not wait for the claim is not marked clean.
const OPEN_EPOCH_SLOTS: usize = 4096;
static OPEN_EPOCH: [std::sync::atomic::AtomicU64; OPEN_EPOCH_SLOTS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; OPEN_EPOCH_SLOTS];

fn bump_open_epoch(block: usize) {
    OPEN_EPOCH[block % OPEN_EPOCH_SLOTS].fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn open_epoch(block: usize) -> u64 {
    OPEN_EPOCH[block % OPEN_EPOCH_SLOTS].load(std::sync::atomic::Ordering::Acquire)
}

static PORT6: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
const P6_FAULTS: usize = 0;
const P6_FAULT_WAIT_NS: usize = 1;
const P6_GUARDS: usize = 2;
const P6_CLAIMS_MISSED: usize = 3;
const P6_CLAIM_SPINS: usize = 4;
const P6_NOT_ASKED: usize = 5;

fn port6_count(what: usize, n: u64) {
    PORT6[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// Logs per-frame `VICTORY_PORT_GUARD` counters in the periodic frame lines.
pub(crate) fn port_guard_line(frames: f64) {
    let n: Vec<f64> = PORT6
        .iter()
        .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames)
        .collect();
    if !port_guard() && n.iter().all(|&v| v == 0.0) {
        return;
    }
    tracing::info!(
        "renderer port 6 (VICTORY_PORT_GUARD=1) per frame: faults opened under the shared lock {:.1} ({:.2} ms waiting for it), \
         refreshes' guards done shared {:.1}, blocks left written for want of their claim {:.1}, spins for claims {:.0}; \
         kernel askings left out for view memory {:.1}",
        n[P6_FAULTS],
        n[P6_FAULT_WAIT_NS] / 1e6,
        n[P6_GUARDS],
        n[P6_CLAIMS_MISSED],
        n[P6_CLAIM_SPINS],
        n[P6_NOT_ASKED],
    );
}

/// Per-frame counters for [`fault_aside`]. `None` when the switch is off and
/// nothing was counted, so a run without it prints the same lines as before.
pub(crate) fn fault_aside_line(frames: f64) -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let opened = ASIDE_OPENED.swap(0, Relaxed);
    let fast = ASIDE_FAST.swap(0, Relaxed);
    let waits = ASIDE_CLAIM_WAITS.swap(0, Relaxed);
    let ns = ASIDE_CLAIM_WAIT_NS.swap(0, Relaxed);
    let max = ASIDE_CLAIM_WAIT_MAX.swap(0, Relaxed);
    if !fault_aside() && opened == 0 && fast == 0 && waits == 0 {
        return None;
    }
    let f = frames.max(1.0);
    Some(format!(
        "write faults aside from the guards' lock (VICTORY_FAULT_ASIDE=1) per frame: {:.0} opened, {:.0} not ours, \
         {:.0} waited on a block claim ({:.2} ms, longest {:.3} ms)",
        opened as f64 / f,
        fast as f64 / f,
        waits as f64 / f,
        ns as f64 / 1e6 / f,
        max as f64 / 1e6,
    ))
}

/// Blocks known to be view memory (`VICTORY_PORT_GUARD=1`), skipped in kernel
/// write-watch queries and cleared on remap or if `is_view` rejects them.
static VIEWS: Bits = Bits::new();

/// Clears `VIEWS` bits in `[first, last)`.
fn forget_views(first: usize, last: usize) {
    if !VIEWS.any(first, last) {
        return;
    }
    let set: Vec<usize> = VIEWS.set_in(first, last).collect();
    for block in set {
        VIEWS.clear(block);
    }
}

/// Atomic block bitset supporting concurrent per-block updates under a shared
/// lock by callers holding each modified block's [`Claims`].
struct Blocks(Bits);

impl Blocks {
    const fn new() -> Blocks {
        Blocks(Bits::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0.word(word)
    }

    fn contains(&self, block: &usize) -> bool {
        self.0.all(*block, *block + 1)
    }

    fn insert(&self, block: usize) -> bool {
        self.0.set_was(block) == Some(false)
    }

    fn remove(&self, block: &usize) -> bool {
        self.0.clear_was(*block)
    }

    fn extend(&self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    fn range(&self, r: std::ops::Range<usize>) -> impl Iterator<Item = usize> + '_ {
        self.0.set_in(r.start, r.end)
    }

    fn any(&self, r: std::ops::Range<usize>) -> bool {
        self.0.any(r.start, r.end)
    }

    fn all(&self, r: std::ops::Range<usize>) -> bool {
        self.0.all(r.start, r.end)
    }
}

struct AbsentNotes {
    /// With [`absent_once`]: for blocks of `absent`, when ([`guard_ms`])
    /// Windows last said they are uncommitted.
    verified: BTreeMap<usize, u64>,
    /// With the light refresh and notes kept for good ([`told`]): the
    /// blocks of `verified` that [`publish`] has looked at. Those of them
    /// that lie in a placeholder reservation ([`placeholder`]) are known by
    /// their bits ([`PUBLISHED`]) until the runtime tells of them; the
    /// others are answered from their notes, which then grow old
    /// ([`note_life`]).
    holes: BTreeSet<usize>,
}

struct Guards {
    /// Blocks we made read-only ([`PROTECTED`], changed under this lock as
    /// before, and looked at without it by the title's writes beside the
    /// guards: `crate::titlewrite`).
    protected: &'static Blocks,
    /// Of those, the ones not written since a copy took them.
    /// A static, like [`PROTECTED`]: the bits are atomic, and with
    /// [`fault_aside`] a write fault changes them under the block's claim
    /// without [`GUARDS`]. Every other change still happens while [`GUARDS`]
    /// is held, as before, unless that path says it claims the block.
    clean: &'static Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: &'static Blocks,
    /// Blocks whose physical page was guarded together with its other views
    /// (those views' blocks are in it too): a write to one opens them all.
    /// A write range can be huge (`fread`), so only these are looked up.
    aliased: &'static Blocks,
    /// Notes for uncommitted blocks under [`absent_once`] and [`light`].
    notes: Mutex<AbsentNotes>,
}

/// [`Guards::protected`].
static PROTECTED: Blocks = Blocks::new();
/// [`Guards::clean`].
static CLEAN: Blocks = Blocks::new();
/// [`Guards::absent`].
static ABSENT: Blocks = Blocks::new();
/// [`Guards::aliased`].
static ALIASED: Blocks = Blocks::new();

static GUARDS: RwLock<Guards> = RwLock::new(Guards {
    protected: &PROTECTED,
    clean: &CLEAN,
    absent: &ABSENT,
    aliased: &ALIASED,
    notes: Mutex::new(AbsentNotes {
        verified: BTreeMap::new(),
        holes: BTreeSet::new(),
    }),
});

/// Exclusive lock on [`GUARDS`], taken for a reason not named apart.
fn guards() -> Alone {
    guards_by(By::Other)
}

/// Exclusive lock on [`GUARDS`] taken by `by`: counted with its waits and
/// the time it is held ([`crate::refresh_split::alone_by`]).
fn guards_by(by: By) -> Alone {
    #[cfg(test)]
    ALONE_IN_TEST.set(ALONE_IN_TEST.get() + 1);
    let g = match GUARDS.try_write() {
        Ok(g) => g,
        Err(_) => {
            let began = std::time::Instant::now();
            let g = GUARDS.write().unwrap_or_else(|e| e.into_inner());
            crate::refresh_split::waited(crate::refresh_split::Wait::GuardsAlone, began);
            crate::refresh_split::alone_waited(by as usize, began);
            g
        }
    };
    Alone { g, by, at: std::time::Instant::now() }
}

/// Who takes the guards' lock alone ([`guards_by`]; the names are
/// [`crate::refresh_split::ALONE_NAMES`]).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum By {
    /// A refresh's asking of view memory ([`guard_at`]).
    Asking = 0,
    /// A write fault of the title's (or a store about to write: [`opened_for_writing`]).
    Fault = 1,
    /// Before our own or the kernel's write ([`writing`]).
    Writing = 2,
    /// A write noticed after it was made ([`title_memory_written`]).
    Written = 3,
    /// A write put beside the guard ([`put_beside`]).
    Beside = 4,
    /// The runtime committed, mapped or unmapped memory, or mapped a view.
    Runtime = 5,
    /// A hole found filled ([`look_at_holes`]).
    Holes = 6,
    /// The rest (looks without `VICTORY_GUARDS_SHARED_LOOKS`, protects).
    Other = 7,
}

/// The guards' lock held alone ([`guards_by`]): counted when let go.
struct Alone {
    g: std::sync::RwLockWriteGuard<'static, Guards>,
    by: By,
    at: std::time::Instant,
}

impl std::ops::Deref for Alone {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        &self.g
    }
}

impl Drop for Alone {
    fn drop(&mut self) {
        crate::refresh_split::alone_held(self.by as usize, self.at);
    }
}

#[cfg(test)]
thread_local! {
    /// How often this thread took [`GUARDS`] alone ([`guards`]).
    static ALONE_IN_TEST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// How often this thread took [`GUARDS`] shared ([`guards_shared`]).
    static SHARED_IN_TEST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Shared lock on [`GUARDS`] (`VICTORY_PORT_GUARD=1`); state changes require
/// holding each affected block's [`Claims`].
fn guards_shared() -> std::sync::RwLockReadGuard<'static, Guards> {
    #[cfg(test)]
    SHARED_IN_TEST.set(SHARED_IN_TEST.get() + 1);
    GUARDS.read().unwrap_or_else(|e| e.into_inner())
}

enum GuardsLock {
    Write(#[allow(dead_code)] Alone),
    Read(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, Guards>),
}

impl std::ops::Deref for GuardsLock {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        match self {
            Self::Write(g) => g,
            Self::Read(g) => g,
        }
    }
}

fn guards_for_read() -> GuardsLock {
    if port_guard() {
        GuardsLock::Read(guards_shared())
    } else {
        GuardsLock::Write(guards())
    }
}

/// Whether the looks that only read the guards' bits (is a block a view
/// they hold or one noted absent: [`known_view`], [`guard_at`]'s first
/// look, [`has_dirty_since`]) take [`GUARDS`] shared
/// (`VICTORY_GUARDS_SHARED_LOOKS=1`; off by default). The bits are atomic
/// and every change of them is made under the exclusive lock (without
/// `VICTORY_PORT_GUARD`), so a look under the shared one sees them as one
/// under the exclusive would, a moment before or after. Without it every
/// look took the lock alone: a view's refresh or a texture's check took it
/// two or three times, queued behind one another on the refreshing
/// threads, the recording threads and the title's write faults.
fn shared_looks() -> bool {
    #[cfg(test)]
    if SHARED_LOOKS_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARDS_SHARED_LOOKS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static SHARED_LOOKS_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the runtime's notices (a write about to be made or made behind
/// the guards, memory committed, mapped or unmapped) and the title's write
/// faults look at the guards' bits under the shared lock first and take the
/// lock alone only when there is something to change: a guarded or aliased
/// block under them, a note or a hole (`VICTORY_NOTICES_SHARED=1`; off by
/// default; never with `VICTORY_PORT_GUARD=1`, whose refreshes change the
/// bits under the shared lock).
///
/// kl154: the refreshes' askings held the guards alone only 146 times a
/// frame (3.4 ms), yet takers of the lock alone waited 287 times (26-34
/// ms): every DirectStorage page write noticed (~68 a frame, 92% of them
/// over no guarded block), every plain read before and after (~46 a frame
/// each) took it alone to find nothing to do. Without `VICTORY_PORT_GUARD`
/// every change of the bits is made under the lock alone, so a look under
/// the shared one that finds nothing to change gives the answer the lock
/// alone would have given at that moment.
pub(crate) fn notices_shared() -> bool {
    #[cfg(test)]
    if NOTICES_SHARED_IN_TEST.get() {
        return !port_guard();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| notices_shared_from(std::env::var("VICTORY_NOTICES_SHARED").ok().as_deref())) && !port_guard()
}

fn notices_shared_from(v: Option<&str>) -> bool {
    v.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
thread_local! {
    static NOTICES_SHARED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`notices_shared`]: whether [`open`] of `[start, end)` would change
/// nothing (no block guarded or aliased there), looked at under the shared
/// lock; counted as spared for `by` if so.
fn nothing_to_open(start: usize, end: usize, by: By) -> bool {
    if !notices_shared() {
        return false;
    }
    let r = start / BLOCK..end.div_ceil(BLOCK);
    let g = guards_shared();
    let nothing = start >= end || (!g.protected.any(r.clone()) && !g.aliased.any(r));
    if nothing {
        crate::refresh_split::alone_spared(by as usize);
    }
    nothing
}

/// The lock for a look that only reads the guards' bits ([`shared_looks`]).
fn guards_looking() -> GuardsLock {
    if port_guard() || shared_looks() || guard_answer_lean() {
        GuardsLock::Read(guards_shared())
    } else {
        GuardsLock::Write(guards())
    }
}

/// `VICTORY_LIGHT_REFRESH`: 0 off, 1 on (the default), 2 in turn ([`light`]).
/// On by default: in run 282 the guards answered 186 askings of view memory
/// in 50.7 ms a frame that the bits of their blocks answer alike.
fn light_mode() -> u8 {
    #[cfg(test)]
    if let Some(mode) = LIGHT_MODE_IN_TEST.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_LIGHT_REFRESH").as_deref() {
        Ok("0") => 0,
        Ok("alt") => 2,
        _ => 1,
    })
}

#[cfg(test)]
thread_local! {
    /// [`light_mode`] for the test on this thread (tests that count which
    /// way an asking went, written for the light refresh off).
    static LIGHT_MODE_IN_TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Whether the bits of the light refresh are kept ([`PUBLISHED`]): with
/// the switch on, and in both phases of `alt`, so that the phase that asks
/// them finds them true whatever was written in the phase before.
fn light_kept() -> bool {
    light_mode() != 0
}

/// Whether an asking about view memory is answered from the bits of its
/// blocks where they can answer (on unless `VICTORY_LIGHT_REFRESH=0`).
///
/// With the switch a range whose blocks all have their bit ([`PUBLISHED`])
/// is answered from the journal alone ([`writes`], [`nothing_new`]), and
/// its first block is known for view memory without the lock
/// ([`known_view`]).
///
/// What changes in the answers: nothing. A range is known by its bits
/// exactly while the guards would find it all clean, or clean but for
/// holes noted for good ([`told`]); only who is asked changes.
///
/// `VICTORY_LIGHT_REFRESH=alt`: twenty seconds with, twenty without, in
/// turn, each change said in the log with the counts of the phase before.
/// The bits are kept in both phases ([`light_kept`]) and asked in one.
pub(crate) fn light() -> bool {
    match light_mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                let [bits, locked, filled] = light_asks();
                tracing::info!(
                    "refreshes of host copies go the light way from now (VICTORY_LIGHT_REFRESH=alt): {}; since the change before: {bits} askings of view memory answered by the bits of their blocks, {locked} that took the guards' lock, {filled} holes found filled with nobody telling",
                    if on { "ON" } else { "off, as usual (the bits are kept)" }
                );
            }
            on
        }
    }
}

/// Since they were last taken ([`light_asks`]), with the light refresh
/// kept: askings of view memory answered by the bits of their blocks,
/// askings that went to the guards, and holes known by their bits that
/// Windows said were filled with nobody telling ([`look_at_holes`]).
static LIGHT_ASKS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`LIGHT_ASKS`], taken.
fn light_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| LIGHT_ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The words of a piece of [`Bits`]: the bits of 4 GiB.
const BITS_WORDS: usize = 1 << 10;
/// The pieces of [`Bits`]: 128 TiB, what a process has.
const BITS_PIECES: usize = 1 << 15;

/// A bit per 64 KiB block of the address space, read and cleared with no
/// lock; in pieces made when first needed and never let go.
pub(crate) struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; BITS_PIECES]);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; BITS_WORDS];

impl Bits {
    pub(crate) const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; BITS_PIECES])
    }

    /// The piece that holds word `word`, if it was ever made.
    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / BITS_WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    /// Sets `block`'s bit; returns whether it was already set (`None` if out
    /// of the address space).
    fn set_was(&self, block: usize) -> Option<bool> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let place = self.0.get(word / BITS_WORDS)?;
        if place.load(Acquire).is_null() {
            let made: *mut BitsPiece = Box::into_raw(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; BITS_WORDS]));
            if place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire).is_err() {
                // SAFETY: made above and shown to nobody: another thread's
                // piece is in the place.
                drop(unsafe { Box::from_raw(made) });
            }
        }
        let bit = 1u64 << (block % 64);
        self.piece(word).map(|piece| piece[word % BITS_WORDS].fetch_or(bit, SeqCst) & bit != 0)
    }

    /// Sets `block`'s bit if it was not already set; returns whether it won.
    fn try_set(&self, block: usize) -> bool {
        self.set_was(block) == Some(false)
    }

    /// Sets `block`'s bit (nothing past the address space).
    pub(crate) fn set(&self, block: usize) {
        let _ = self.set_was(block);
    }

    fn set_word_bits(&self, word: usize, mask: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        if mask == 0 {
            return;
        }
        let Some(place) = self.0.get(word / BITS_WORDS) else {
            return;
        };
        if place.load(Acquire).is_null() {
            let made: *mut BitsPiece =
                Box::into_raw(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; BITS_WORDS]));
            if place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire).is_err() {
                // SAFETY: made above and shown to nobody: another thread's piece is in the place.
                drop(unsafe { Box::from_raw(made) });
            }
        }
        if let Some(piece) = self.piece(word) {
            piece[word % BITS_WORDS].fetch_or(mask, SeqCst);
        }
    }

    fn clear_word_bits(&self, word: usize, mask: u64) {
        if mask == 0 {
            return;
        }
        if let Some(piece) = self.piece(word) {
            piece[word % BITS_WORDS].fetch_and(!mask, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Sets every bit in `[first, last)`. Returns false if `last` exceeds the
    /// tracked 128 TiB address range.
    pub(crate) fn set_range(&self, first: usize, last: usize) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let limit = BITS_PIECES * BITS_WORDS * 64;
        let overflow = last > limit;
        let mut block = first.min(limit);
        let end = last.min(limit);
        while block < end {
            let word = block / 64;
            let until = ((word + 1) * 64).min(end);
            let Some(place) = self.0.get(word / BITS_WORDS) else {
                return false;
            };
            if place.load(Acquire).is_null() {
                let made: *mut BitsPiece =
                    Box::into_raw(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; BITS_WORDS]));
                if place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire).is_err() {
                    // SAFETY: made above and shown to nobody: another thread's piece is in the place.
                    drop(unsafe { Box::from_raw(made) });
                }
            }
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            if let Some(piece) = self.piece(word) {
                piece[word % BITS_WORDS].fetch_or(mask, SeqCst);
            }
            block = until;
        }
        !overflow
    }

    /// Clears `block`'s bit and returns whether it was set.
    fn clear_was(&self, block: usize) -> bool {
        let word = block / 64;
        let bit = 1u64 << (block % 64);
        self.piece(word)
            .is_some_and(|piece| piece[word % BITS_WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
    }

    /// Clears `block`'s bit: ahead of what makes the block writable, and
    /// seen by whoever looks after it.
    fn clear(&self, block: usize) {
        let _ = self.clear_was(block);
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % BITS_WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }

    /// Whether any bit of `[first, last)` is set.
    pub(crate) fn any(&self, first: usize, last: usize) -> bool {
        let last = last.min(BITS_PIECES * BITS_WORDS * 64);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let Some(piece) = self.piece(word) else {
                block = ((word / BITS_WORDS + 1) * BITS_WORDS * 64).min(last);
                continue;
            };
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            if piece[word % BITS_WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != 0 {
                return true;
            }
            block = until;
        }
        false
    }

    /// Set bits of `[first, last)` in ascending order.
    fn set_in(&self, first: usize, last: usize) -> impl Iterator<Item = usize> + '_ {
        let last = last.min(BITS_PIECES * BITS_WORDS * 64).max(first);
        let mut word = first / 64;
        let end = if first < last { last.div_ceil(64) } else { word };
        let mut bits = 0u64;
        std::iter::from_fn(move || {
            loop {
                if bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    return Some((word - 1) * 64 + bit);
                }
                if word >= end {
                    return None;
                }
                match self.piece(word) {
                    Some(piece) => {
                        bits = piece[word % BITS_WORDS].load(std::sync::atomic::Ordering::SeqCst)
                            & in_word(word * 64, first, last);
                        word += 1;
                    }
                    None => word = (word / BITS_WORDS + 1) * BITS_WORDS,
                }
            }
        })
    }

    /// Sixty-four bits of word `word`.
    fn word(&self, word: usize) -> u64 {
        self.piece(word).map_or(0, |piece| {
            piece[word % BITS_WORDS].load(std::sync::atomic::Ordering::SeqCst)
        })
    }
}

/// Mask of bits inside `[first, last)` for the 64-bit word starting at `at`.
fn in_word(at: usize, first: usize, last: usize) -> u64 {
    let from = first.max(at) - at;
    let to = last.min(at + 64).saturating_sub(at);
    if from >= to {
        0
    } else {
        (u64::MAX >> (64 - (to - from))) << from
    }
}

/// Iterates over the set bit indices of a `u64` word.
struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let bit = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// The blocks an asking can answer for from the journal alone. A block has
/// its bit only while both of these hold: it is read-only by our hand and
/// noted clean (`Guards::clean`), or it is a hole noted for good that lies
/// in a placeholder reservation (`Guards::holes`); and the journal holds
/// every write to it that an asking found.
///
/// Why that is so. A bit is set in one place, [`publish`]: by the asking
/// that found the block written and had it made clean, after it noted that
/// in the journal and with the journal's write lock still held, under the
/// guards' lock, and only if the block is clean at that moment. It is
/// cleared under the guards' lock before the block's write access is given
/// back (`open_here`, which the write fault's handler, [`writing`],
/// [`title_memory_written`] and [`views_mapped`] all go through), and when
/// the runtime tells that what the block shows is new
/// ([`title_memory_remapped`], [`title_memory_committed`]). Clearing does
/// nothing where no bit was ever set, so it is not behind the switch.
///
/// Who asks the bits holds the journal's lock (shared or exclusive) from
/// before the look until it has read the journal ([`published`]), and
/// nobody sets a bit without the journal's write lock: a block opened and
/// guarded again between the look and the reading cannot have its bit back
/// in time to be taken for unwritten. A write that comes while the bits
/// are looked at is no different from one that comes just after an asking:
/// its block's bit is gone, and the next asking goes to the guards and
/// finds the block open.
static PUBLISHED: Bits = Bits::new();

/// An asking of view memory `[start, end)` found the pages `written` (page
/// numbers) written, had the guards make their blocks read-only and clean
/// ([`guard`]) and has noted them in the journal, whose write lock it holds
/// still (`_noted`): the blocks of them that are clean now are known by
/// their bits from here on ([`PUBLISHED`]). With `holes` ([`told`]), so
/// are the blocks of the range noted uncommitted for good that lie in a
/// placeholder reservation; Windows is asked that once for each
/// ([`placeholder`]).
///
/// The blocks an asking leaves clean that have no bit yet are the ones it
/// reports written: every other clean block was left clean by an asking
/// before it, which did this.
fn has_fresh_holes(start: usize, end: usize) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let g = guards_shared();
    if !g.absent.any(first..last) {
        return false;
    }
    let notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
    let mut looked = notes.holes.range(first..last).copied().peekable();
    notes.verified.range(first..last).any(|(&block, _)| {
        while looked.next_if(|&hole| hole < block).is_some() {}
        looked.next_if_eq(&block).is_none()
    })
}

fn publish(_noted: &Journal, written: &[usize], start: usize, end: usize, holes: bool) {
    let shared_guards = (publish_shared() || guard_answer_lean()) && !port_guard();
    if (publish_shared() || guard_answer_lean()) && written.is_empty() && !holes {
        // Nothing to set: no lock.
        return;
    }
    let g = if shared_guards {
        GuardsLock::Read(guards_shared())
    } else {
        guards_for_read()
    };
    for &page in written {
        let block = page * PAGE / BLOCK;
        // (Not one that a write has opened since the guards were asked,
        // nor one that could not be made read-only.)
        // No claim means this thread already holds a higher block. Leave the
        // bit unset: setting it without the claim can publish a block a fault
        // has just opened.
        let claim = if fault_aside() {
            claim_blocks(&[block])
        } else {
            Some(if port_guard() { Claims::wait_for(&[block]) } else { Claims::none() })
        };
        if claim.is_some() && g.clean.contains(&block) {
            PUBLISHED.set(block);
        }
    }
    if !holes {
        return;
    }
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // The notes of the range not looked at yet. Both sets are read in
    // block order, and every block of `holes` has a note.
    let fresh: Vec<usize> = {
        let notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
        let mut looked = notes.holes.range(first..last).copied().peekable();
        notes
            .verified
            .range(first..last)
            .map(|(&block, _)| block)
            .filter(|&block| {
                while looked.next_if(|&hole| hole < block).is_some() {}
                looked.next_if_eq(&block).is_none()
            })
            .collect()
    };
    for block in fresh {
        let is_placeholder = placeholder(block);
        let claim = if fault_aside() {
            claim_blocks(&[block])
        } else {
            Some(if port_guard() { Claims::wait_for(&[block]) } else { Claims::none() })
        };
        if claim.is_none() {
            continue;
        }
        let mut notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
        notes.holes.insert(block);
        // (Asked now, not when the note was made: a view the runtime is
        // mapping there, and has not told of yet, is no placeholder.)
        if g.absent.contains(&block) && is_placeholder {
            PUBLISHED.set(block);
        }
    }
}

/// Whether every block of `[start, end)` has its bit ([`PUBLISHED`]): what
/// [`writes`] would answer of the range is in the journal. `_held`: the
/// journal's lock, which the caller holds from before this look until it
/// has read the journal (no bit is set meanwhile: [`publish`]).
fn published(_held: &Journal, start: usize, end: usize) -> bool {
    PUBLISHED.all(start / BLOCK, end.div_ceil(BLOCK))
}

/// Whether a block noted uncommitted stays noted until the runtime tells
/// of it (`VICTORY_ABSENT_ONCE=1` with `VICTORY_ABSENT_MS=told`): then, and
/// only then, can such a block be known by its bit ([`publish`]). With
/// notes that grow old, or none, every asking of a range that holds a hole
/// goes to the guards, which put the question to Windows as they do.
fn told() -> bool {
    absent_mode() == 1 && absent_keep_ms() == u64::MAX
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's question about a process's memory, `(process, address,
    /// class of the answer, answer out, its room, bytes answered out)`: an
    /// NTSTATUS, negative when it cannot answer. It changes nothing.
    fn NtQueryVirtualMemory(
        process: *mut std::ffi::c_void,
        at: *const std::ffi::c_void,
        class: u32,
        out: *mut std::ffi::c_void,
        len: usize,
        returned: *mut usize,
    ) -> i32;
}

/// Whether `block` lies in a placeholder reservation: memory in which pages
/// come to be only by mapping a view, or making an allocation, in its
/// place, which the runtime does and tells of ([`title_memory_remapped`],
/// [`title_memory_committed`]). An ordinary reservation can be committed
/// by anybody, and free memory taken by anybody, with no word to us:
/// `VirtualQuery` does not tell the three apart, this question does.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk); only the kinds are read.
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    // (`MemoryRegionInformationEx`; class 3 answers with the kind of memory
    // in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let mut region = Region::default();
    // SAFETY: the answer's room and its size; the kernel checks the address.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// The note that `block` is uncommitted is gone, or is true no longer: the
/// block is not known by its bit any more ([`publish`]).
fn forget_hole(notes: &mut AbsentNotes, block: usize) {
    if notes.holes.remove(&block) {
        PUBLISHED.clear(block);
    }
}

/// How long a note kept for good lives for a hole that lies in no
/// placeholder reservation ([`note_life`]), in milliseconds.
const UNSURE_MS: u64 = 100;

/// How long the note that `block` is uncommitted lives, of `keep`
/// ([`absent_once`]). With the light refresh a note kept for good is kept
/// so only where pages cannot come to be without the runtime's word: in a
/// placeholder reservation, whose holes are known by their bits. A hole
/// that [`publish`] looked at and found in an ordinary reservation or in
/// free memory, which anybody can commit or take with no word to us, is
/// asked of Windows again when its note is [`UNSURE_MS`] old. (Without the
/// light refresh no hole is looked at, and `keep` stands.)
fn note_life(notes: &AbsentNotes, block: usize, keep: u64) -> u64 {
    if keep == u64::MAX && notes.holes.contains(&block) && !PUBLISHED.all(block, block + 1) {
        UNSURE_MS
    } else {
        keep
    }
}

/// Holes asked of Windows again at each submission ([`look_at_holes`]): a
/// question is a microsecond or so, and the submitting thread is the
/// frame's limit.
const HOLES_A_LOOK: usize = 16;

/// With the light refresh: `most` of the holes known by their bits are
/// asked of Windows again, the next ones each time and round again, in
/// case one was filled with nobody telling ([`title_memory_remapped`],
/// [`title_memory_committed`]), which this title is not known to do. One
/// that was loses its bit and its note, so that the next asking of it goes
/// to the guards, which find it; counted, and said once. One whose
/// reservation is a placeholder no longer (let go, or made anew) loses its
/// bit and keeps its note.
///
/// Not while the runtime changes a mapping: a view it has mapped and not
/// told of yet is no hole filled behind our back, and forgotten here it
/// could be made read-only before the runtime's word, which forgets the
/// guard and leaves the protection.
fn look_at_holes(most: usize) {
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let part: Vec<usize> = {
        let g = guards_for_read();
        let notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
        if notes.holes.is_empty() {
            return;
        }
        let from = FROM.load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = notes.holes.range(from..).take(most).copied().collect();
        FROM.store(part.last().map_or(0, |last| last + 1), std::sync::atomic::Ordering::Relaxed);
        part
    };
    for block in part {
        // (Not the ones looked at that lie in no placeholder: they have no
        // bit, and their notes are the guards' to keep.)
        if !PUBLISHED.all(block, block + 1) {
            continue;
        }
        let Some(_still) = title_memory_reading_now(block * BLOCK, BLOCK) else {
            continue;
        };
        let filled = block >= uncommitted_end(block);
        if !filled && placeholder(block) {
            continue;
        }
        let g = guards_by(By::Holes);
        let mut notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
        // (Told of since the part was taken: forgotten already.)
        if !notes.holes.contains(&block) {
            continue;
        }
        PUBLISHED.clear(block);
        if filled {
            notes.holes.remove(&block);
            notes.verified.remove(&block);
            LIGHT_ASKS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    address = format_args!("{:#x}", block * BLOCK),
                    "a hole of view memory was filled with nobody telling: host copies of it held old bytes until now (VICTORY_LIGHT_REFRESH; said once, counted with the light refresh's askings)"
                );
            });
        }
    }
}

/// Whether nothing of `[start, end)` was written that a copy does not
/// hold, known with nothing asked of the guards or the kernel: `copied` is
/// the copy's note, for each page from page `base` on, of the asking after
/// which it last took the page (0: never), as `crate::shadow` keeps it.
/// True only if [`writes`] would answer from the journal (the range was
/// asked ahead, or its blocks are known by their bits) and the answer would
/// have the copy take no page. `false` if something would have to be
/// asked, and always without the light refresh ([`light`]).
pub(crate) fn nothing_new(start: usize, end: usize, base: usize, copied: &[u64]) -> bool {
    nothing_new_ranged(start, end, base, copied, 0)
}

/// [`nothing_new`] for a copy that also took a range holding
/// `[start, end)` whole after asking `ranged` (0: none; see
/// `crate::shadow`'s `refresh_ranged`): a page counts as taken after the
/// later of its own note and that one.
///
/// With `VICTORY_WATCH_LEAN=1` and the light refresh off, only the
/// submission's own asking answers (the blocks' bits are kept for the light
/// refresh alone).
pub(crate) fn nothing_new_ranged(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
    if light() {
        nothing_noted_by(start, end, base, copied, ranged, true)
    } else if watch_lean() {
        nothing_noted_by(start, end, base, copied, ranged, false)
    } else {
        false
    }
}

/// [`nothing_new`], whatever the switch says.
#[cfg(test)]
fn nothing_noted(start: usize, end: usize, base: usize, copied: &[u64]) -> bool {
    nothing_noted_ranged(start, end, base, copied, 0)
}

/// [`nothing_new_ranged`], whatever the switch says.
#[cfg(test)]
fn nothing_noted_ranged(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
    nothing_noted_by(start, end, base, copied, ranged, true)
}

/// [`nothing_noted_ranged`]; `bits`: blocks known by their bits answer too.
fn nothing_noted_by(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64, bits: bool) -> bool {
    if start >= end {
        return false;
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    // A page never taken is taken at the next refresh (so is, at every
    // refresh, a page the copy's refreshes only ever hold in part), unless
    // a range that holds this one was taken whole.
    if ranged == 0 && taken.contains(&0) {
        return false;
    }
    use crate::record_timing::{Stage, add_since};
    let sample = sample_watch_cost();
    let j = journal();
    add_since(Stage::WatchReadLock, sample);
    let looking = sample.map(|_| std::time::Instant::now());
    // The bits first, then the journal, both under its lock ([`published`]).
    let by_bits = !j.covers(first, last);
    let known = !by_bits || (bits && published(&j, first * PAGE, last * PAGE));
    add_since(Stage::WatchCoverage, looking);
    if !known {
        return false;
    }
    if !by_bits {
        j.used(first, last);
    }
    let notes = sample.map(|_| std::time::Instant::now());
    let same = if watch_lean() {
        j.notes.copied_is_current(first, last, taken, ranged)
    } else {
        j.notes.each(first, last, |page, write| write <= taken[page - first].max(ranged))
    };
    add_since(Stage::WatchCleanNotes, notes);
    if same && by_bits {
        LIGHT_ASKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    same
}

/// `VICTORY_ABSENT_ONCE`: 0 off, 1 on, 2 in turn ([`absent_once`]).
fn absent_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_ABSENT_ONCE").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    })
}

/// Whether a block of view memory that Windows said is uncommitted is not
/// asked about again for [`absent_keep_ms`] (`VICTORY_ABSENT_ONCE=1`; off
/// by default).
///
/// A block noted absent is never "clean", so a range that holds one is
/// walked block by block at every asking, and every such block is a
/// question to Windows (`uncommitted_end`): the title's unmapped pages are
/// placeholders of 64 KiB each, so one question answers for one block.
///
/// What the runtime maps there it tells ([`title_memory_remapped`]), and
/// that forgets the block and its note at once, with or without the
/// switch. What changes: memory that appears at such an address without
/// the runtime's word (a commit that is not a page mapping) is seen up to
/// [`absent_keep_ms`] later than before; until then its copy holds zeros,
/// as it did while nothing was there.
///
/// `VICTORY_ABSENT_ONCE=alt`: twenty seconds with, twenty without, in
/// turn, each change said in the log with the counts of the phase before.
fn absent_once() -> bool {
    match absent_mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                let [asked, kept] = absent_looks();
                tracing::info!(
                    "blocks of view memory found uncommitted are asked of Windows again only after {} ms from now (VICTORY_ABSENT_ONCE=alt): {}; since the change before: {asked} questions to Windows about such blocks, {kept} blocks answered from their note",
                    absent_keep_ms(),
                    if on { "ON" } else { "off, at every asking as usual" }
                );
            }
            on
        }
    }
}

/// How long a block found uncommitted is not asked about again
/// ([`absent_once`]): `VICTORY_ABSENT_MS`, 100 by default (about a frame),
/// 1 to 1000, or `told` to keep until the runtime tells of the block.
fn absent_keep_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| match std::env::var("VICTORY_ABSENT_MS").as_deref().map(str::trim) {
        // Until the runtime tells of the block ([`title_memory_remapped`],
        // [`title_memory_committed`]): no question to Windows at all for a
        // block noted uncommitted.
        Ok("told") => u64::MAX,
        Ok(v) => v.parse::<u64>().map_or(100, |n| n.clamp(1, 1000)),
        Err(_) => 100,
    })
}

/// Since they were last taken ([`absent_looks`]): questions to Windows
/// about blocks noted absent, and such blocks answered from their note
/// ([`absent_once`]). Counted with the switch off too.
static ABSENT_LOOKS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`ABSENT_LOOKS`], taken.
fn absent_looks() -> [u64; 2] {
    [0, 1].map(|i| ABSENT_LOOKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Milliseconds since the guards' first asking: the clock of
/// [`absent_once`]'s notes.
fn guard_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    guard_with_lookup(start, end, false)
}

fn guard_with_lookup(start: usize, end: usize, known_only: bool) -> Option<Vec<usize>> {
    if guard_answer_lean() {
        let mut out = Vec::new();
        return guard_into(start, end, known_only, &mut out).then_some(out);
    }
    let keep = if absent_once() { absent_keep_ms() } else { 0 };
    let written = if keep == 0 && absent_mode() == 0 && absent_frame() {
        // The frame is the clock, and a note lives for the frame it was made in.
        guard_at_with_lookup(start, end, crate::frame::current(), 1, known_only)
    } else {
        guard_at_with_lookup(start, end, if keep != 0 { guard_ms() } else { 0 }, keep, known_only)
    };
    // Always on: the counts every 65,536 askings (in turn they are said
    // at each change).
    if absent_mode() == 1 && (!known_only || written.is_some()) {
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if (CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1).is_multiple_of(65_536) {
            let [asked, kept] = absent_looks();
            tracing::info!(
                "blocks of view memory found uncommitted are asked of Windows again only after {} ms (VICTORY_ABSENT_ONCE=1): in the last 65536 askings of the guards {asked} questions to Windows about such blocks, {kept} blocks answered from their note",
                absent_keep_ms()
            );
        }
    }
    written
}

fn guard_into(start: usize, end: usize, known_only: bool, written: &mut Vec<usize>) -> bool {
    written.clear();
    let keep = if absent_once() { absent_keep_ms() } else { 0 };
    let ok = if keep == 0 && absent_mode() == 0 && absent_frame() {
        guard_at_into(start, end, crate::frame::current(), 1, known_only, written)
    } else {
        guard_at_into(
            start,
            end,
            if keep != 0 { guard_ms() } else { 0 },
            keep,
            known_only,
            written,
        )
    };
    if absent_mode() == 1 && (!known_only || ok) {
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if (CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1).is_multiple_of(65_536) {
            let [asked, kept] = absent_looks();
            tracing::info!(
                "blocks of view memory found uncommitted are asked of Windows again only after {} ms (VICTORY_ABSENT_ONCE=1): in the last 65536 askings of the guards {asked} questions to Windows about such blocks, {kept} blocks answered from their note",
                absent_keep_ms()
            );
        }
    }
    ok
}

/// Whether [`guard_at`] looks whether the asked blocks are all clean under
/// the guards' shared lock first, and answers "nothing written" there
/// (`VICTORY_GUARD_CLEAN_SHARED=1`; off by default).
///
/// kl149: "views the guards answer 1217: 35 ms" a frame, summed over the
/// refreshing threads, 29 us an asking: without `VICTORY_PORT_GUARD` every
/// asking of view memory took the guards' lock alone, even one that finds
/// every block clean and changes nothing, and the refreshes spread over the
/// threads queued behind one another and behind the title's write faults.
/// Every change of the `clean` bits is made under the lock alone (without
/// `VICTORY_PORT_GUARD`, which takes its own path above), so a look under
/// the shared lock finds what one under the lock alone would, a moment
/// before or after; what is not all clean goes the way it went.
/// Meant with `VICTORY_GUARDS_SHARED_LOOKS=1` (the launcher sets it), which
/// takes the look before this one, whether the range is a view, shared too.
fn guard_clean_shared() -> bool {
    #[cfg(test)]
    if CLEAN_SHARED_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| guard_clean_shared_from(std::env::var("VICTORY_GUARD_CLEAN_SHARED").ok().as_deref()))
}

fn guard_clean_shared_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
thread_local! {
    static CLEAN_SHARED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a block of view memory that Windows said is uncommitted is not
/// asked about again in the same frame, and a view whose blocks are all
/// clean or such holes is answered under the guards' shared lock
/// (`VICTORY_ABSENT_FRAME=1`; off by default; only while
/// `VICTORY_ABSENT_ONCE` is off, which keeps its own clock).
///
/// kl151: the guards answered 1215 askings a frame of view memory in
/// 84 ms summed over the refreshing threads, 4.8 GB of 4 MB windows with
/// 9 MB written, and none of them was all clean: the windows hold the
/// title's unmapped 64 KiB placeholders, never "clean", and each asking
/// put a question to Windows for each of them (one placeholder a
/// question) holding the guards' lock alone, behind which the other
/// refreshing threads, the title's write faults and the journal's writer
/// (`publish` under it) waited, 46 ms a frame.
///
/// What changes: memory that appears in such a hole without the runtime's
/// word (a mapping or commit it does not tell of; what it maps or commits
/// it tells, and that forgets the note at once, as before) is seen at the
/// first asking of the next frame instead of the next asking: the copy
/// holds zeros there for the rest of the frame, as it did while nothing
/// was there. Holes are kept for one frame only, never for good (unlike
/// `VICTORY_ABSENT_MS=told`), so no bits of the light refresh are set for
/// them.
fn absent_frame() -> bool {
    #[cfg(test)]
    if ABSENT_FRAME_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| absent_frame_from(std::env::var("VICTORY_ABSENT_FRAME").ok().as_deref()))
}

fn absent_frame_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
thread_local! {
    static ABSENT_FRAME_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether every block of `[first, last)` is clean, or a hole whose note
/// says it was uncommitted at `now` (`keep` as [`guard_at`]'s): what the
/// guards would find written there is nothing, and they would change
/// nothing. Read under the shared lock (`g`): every change of `clean` and
/// `absent` is made under the lock alone (without `VICTORY_PORT_GUARD`).
fn clean_or_noted(g: &Guards, first: usize, last: usize, now: u64, keep: u64) -> bool {
    let mut holes = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let want = in_word(word * 64, first, last);
        let clean = g.clean.word(word);
        let absent = g.absent.word(word);
        if (clean | absent) & want != want {
            return false;
        }
        holes.extend(BitsOf(absent & !clean & want).map(|bit| word * 64 + bit));
    }
    if holes.is_empty() {
        return true;
    }
    let notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
    holes.iter().all(|block| {
        let life = note_life(&notes, *block, keep);
        life != 0 && notes.verified.get(block).is_some_and(|&at| now < at.saturating_add(life))
    })
}

/// Whether [`publish`] takes the guards' lock shared, and the journal's
/// writer lock and the guards' are not taken at all for an asking of view
/// memory that found nothing written and has no holes to note for good
/// (`VICTORY_PUBLISH_SHARED=1`; off by default).
///
/// kl151: each of the 1215 askings of view memory a frame took, after the
/// guards' look, the journal's writer lock and under it the guards' lock
/// alone, only to set no bit (nothing written, holes not kept for good
/// without `VICTORY_ABSENT_MS=told`); the readers of the journal queued
/// behind (44 ms a frame summed). `publish` only reads `clean` and sets
/// bits of the light refresh; every change of `clean` (and the clearing
/// of a block's bit before it becomes writable) is made under the lock
/// alone, so the shared lock keeps them apart as well.
fn publish_shared() -> bool {
    #[cfg(test)]
    if PUBLISH_SHARED_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| absent_frame_from(std::env::var("VICTORY_PUBLISH_SHARED").ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    static PUBLISH_SHARED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether an asking of view memory whose holes' notes are from an earlier
/// frame puts its questions about them to Windows holding no lock, notes
/// the holes still uncommitted under the guards' shared lock, and is
/// answered there when every block is then clean or noted
/// (`VICTORY_HOLES_UNLOCKED=1`; off by default; only with
/// `VICTORY_ABSENT_FRAME=1`).
///
/// kl152: 1284 askings a frame of view memory, 4.7 GB of 4 MB windows,
/// about 500 answered under the shared lock (clean, or holes noted this
/// frame), the other ~800 under the lock alone, most of them only to put
/// their ~10 questions to Windows about holes noted the frame before
/// (8400 questions a frame) and find them still holes; the other threads,
/// the title's write faults among them, waited for the lock alone 545
/// times, 41-52 ms a frame.
///
/// The same answer as before: a hole asked of Windows and found
/// uncommitted is noted for this frame as the lock alone would note it
/// (only while it is still a hole in the guards' books: the runtime's word
/// of a mapping, under the lock alone, comes first or after, never
/// between), and the asking is answered shared only if the look that the
/// shared path makes ([`clean_or_noted`]) then holds. A hole found filled,
/// or a block open, goes on to the lock alone as before, its question
/// asked again there.
fn holes_unlocked() -> bool {
    #[cfg(test)]
    if HOLES_UNLOCKED_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| absent_frame_from(std::env::var("VICTORY_HOLES_UNLOCKED").ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    static HOLES_UNLOCKED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`holes_unlocked`]: the holes of `[first, last)` whose notes do not
/// hold at `now` are asked of Windows with no lock held, those still
/// uncommitted noted at `now`; true if every block is then clean or a hole
/// noted (looked at under the shared lock), the asking answered.
fn ask_holes_unlocked(first: usize, last: usize, now: u64, keep: u64) -> bool {
    let (expired, open) = {
        let g = guards_shared();
        let notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
        let mut expired = Vec::new();
        let mut open = false;
        for word in first / 64..last.div_ceil(64) {
            let want = in_word(word * 64, first, last);
            let clean = g.clean.word(word);
            let absent = g.absent.word(word);
            open |= !(clean | absent) & want != 0;
            for block in BitsOf(absent & !clean & want).map(|bit| word * 64 + bit) {
                let life = note_life(&notes, block, keep);
                if !(life != 0 && notes.verified.get(&block).is_some_and(|&at| now < at.saturating_add(life))) {
                    expired.push(block);
                }
            }
        }
        (expired, open)
    };
    if open || expired.is_empty() {
        // Written blocks (or nothing to ask): the lock alone, as before.
        return false;
    }
    verify_holes_unlocked(first, last, now, keep, expired, false)
}

fn inspect_guard_range_lean(
    g: &Guards,
    first: usize,
    last: usize,
    now: u64,
    keep: u64,
    collect_expired: bool,
    expired: &mut Vec<usize>,
) -> Option<bool> {
    let mut any_unclean = false;
    for word in first / 64..last.div_ceil(64) {
        let want = in_word(word * 64, first, last);
        let unclean = want & !g.clean.word(word);
        if unclean == 0 {
            continue;
        }
        if keep == 0 || unclean & !g.absent.word(word) != 0 {
            return None;
        }
        any_unclean = true;
    }
    if !any_unclean {
        return Some(false);
    }
    let notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
    let mut verified = notes.verified.range(first..last).peekable();
    for word in first / 64..last.div_ceil(64) {
        let base = word * 64;
        let unclean = in_word(base, first, last) & !g.clean.word(word);
        if unclean == 0 {
            continue;
        }
        if unclean & !g.absent.word(word) != 0 {
            return None;
        }
        let pub_word = PUBLISHED.word(word);
        for bit in BitsOf(unclean) {
            let block = base + bit;
            while verified.next_if(|&(&noted, _)| noted < block).is_some() {}
            let life = if keep == u64::MAX && notes.holes.contains(&block) && (pub_word & (1u64 << bit)) == 0 {
                UNSURE_MS
            } else {
                keep
            };
            if verified
                .next_if(|&(&noted, _)| noted == block)
                .is_some_and(|(_, &at)| now < at.saturating_add(life))
            {
                continue;
            }
            if !collect_expired {
                return None;
            }
            expired.push(block);
        }
    }
    Some(!expired.is_empty())
}

fn verify_holes_unlocked_slice(
    first: usize,
    last: usize,
    now: u64,
    keep: u64,
    expired: &[usize],
    fast: bool,
) -> bool {
    let began = fast.then(crate::record_timing::start).flatten();
    let mut questions = 0u64;
    let mut uncommitted_until = first;
    let mut filled = false;
    for &block in expired {
        if block >= uncommitted_until {
            questions += 1;
            uncommitted_until = uncommitted_end(block);
        }
        if block >= uncommitted_until {
            filled = true;
            break;
        }
    }
    if fast {
        crate::refresh_split::guard_answer_queries(questions, began);
    }
    ABSENT_LOOKS[0].fetch_add(questions, std::sync::atomic::Ordering::Relaxed);
    crate::refresh_split::holes(questions, true);
    if filled {
        crate::refresh_split::holes_unlocked(questions, false);
        return false;
    }
    let g = guards_shared();
    {
        let mut notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
        for &block in expired {
            if g.absent.contains(&block) {
                notes.verified.insert(block, now);
            }
        }
    }
    let answered = if fast {
        let mut dummy = Vec::new();
        inspect_guard_range_lean(&g, first, last, now, keep, false, &mut dummy).is_some()
    } else {
        clean_or_noted(&g, first, last, now, keep)
    };
    crate::refresh_split::holes_unlocked(questions, answered);
    answered
}

/// A single shared inspection of the clean bits and their exceptions. Use
/// the notes in address order, and only allocate for holes we need to ask
/// Windows about. An open block requires the exclusive path.
fn inspect_guard_range(
    g: &Guards,
    first: usize,
    last: usize,
    now: u64,
    keep: u64,
    collect_expired: bool,
) -> Option<Vec<usize>> {
    let words = (first / 64..last.div_ceil(64)).filter_map(|word| {
        let unclean = in_word(word * 64, first, last) & !g.clean.word(word);
        (unclean != 0).then_some((word, unclean))
    });
    let mut expired = Vec::new();
    let mut words = words.peekable();
    let Some(&(word, unclean)) = words.peek() else { return Some(expired) };
    if keep == 0 || unclean & !g.absent.word(word) != 0 {
        return None;
    }
    let notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
    let mut verified = notes.verified.range(first..last).peekable();
    for (word, unclean) in words {
        if unclean & !g.absent.word(word) != 0 {
            return None;
        }
        let base = word * 64;
        for block in BitsOf(unclean).map(|bit| base + bit) {
            while verified.next_if(|&(&noted, _)| noted < block).is_some() {}
            if verified.next_if(|&(&noted, _)| noted == block)
                .is_some_and(|(_, &at)| now < at.saturating_add(note_life(&notes, block, keep)))
            {
                continue;
            }
            if !collect_expired {
                return None;
            }
            expired.push(block);
        }
    }
    Some(expired)
}

/// Check expired holes without holding the guards or notes. A filled hole
/// takes the exclusive path. Revalidate the whole range after reacquiring
/// the shared lock, since faults and mapping notices can run meanwhile.
fn verify_holes_unlocked(
    first: usize,
    last: usize,
    now: u64,
    keep: u64,
    expired: Vec<usize>,
    fast: bool,
) -> bool {
    let began = fast.then(crate::record_timing::start).flatten();
    let mut questions = 0u64;
    let mut uncommitted_until = first;
    let mut filled = false;
    for &block in &expired {
        if block >= uncommitted_until {
            questions += 1;
            uncommitted_until = uncommitted_end(block);
        }
        if block >= uncommitted_until {
            filled = true;
            break;
        }
    }
    if fast {
        crate::refresh_split::guard_answer_queries(questions, began);
    }
    ABSENT_LOOKS[0].fetch_add(questions, std::sync::atomic::Ordering::Relaxed);
    crate::refresh_split::holes(questions, true);
    if filled {
        crate::refresh_split::holes_unlocked(questions, false);
        return false;
    }
    let g = guards_shared();
    {
        let mut notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
        for block in expired {
            if g.absent.contains(&block) {
                notes.verified.insert(block, now);
            }
        }
    }
    let answered = if fast {
        inspect_guard_range(&g, first, last, now, keep, false).is_some()
    } else {
        clean_or_noted(&g, first, last, now, keep)
    };
    crate::refresh_split::holes_unlocked(questions, answered);
    answered
}

/// `VICTORY_GUARD_ANSWER_FAST=1` (off by default): fuse the shared
/// inspections and use the clean words to skip work in exclusive answers.
fn guard_answer_fast() -> bool {
    #[cfg(test)]
    if let Some(on) = GUARD_ANSWER_FAST_IN_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| absent_frame_from(std::env::var("VICTORY_GUARD_ANSWER_FAST").ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    static GUARD_ANSWER_FAST_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn guard_answer_shared(first: usize, last: usize, now: u64, keep: u64) -> bool {
    let use_notes = keep != 0 && absent_frame();
    let may_query = use_notes && holes_unlocked();
    let inspection = {
        let g = guards_shared();
        inspect_guard_range(&g, first, last, now, if use_notes { keep } else { 0 }, may_query)
    };
    finish_guard_answer_shared(first, last, now, keep, use_notes, inspection)
}

fn finish_guard_answer_shared(
    first: usize,
    last: usize,
    now: u64,
    keep: u64,
    use_notes: bool,
    inspection: Option<Vec<usize>>,
) -> bool {
    let Some(expired) = inspection else { return false };
    let queried = !expired.is_empty();
    if queried && !verify_holes_unlocked(first, last, now, keep, expired, true) {
        return false;
    }
    if use_notes && !queried {
        crate::refresh_split::holes_shared();
    }
    crate::refresh_split::guard_look(true, true);
    crate::refresh_split::guard_answer_path(queried, false);
    true
}

/// Only the non-clean blocks of a range. Protection changes on the
/// exclusive path make only previously visited blocks clean. Alias guards
/// can protect later blocks but leave their clean bits alone.
fn unclean_blocks(g: &Guards, first: usize, last: usize) -> impl Iterator<Item = usize> + '_ {
    (first / 64..last.div_ceil(64)).flat_map(move |word| {
        let base = word * 64;
        BitsOf(in_word(base, first, last) & !g.clean.word(word)).map(move |bit| base + bit)
    })
}

/// Counts the time an asking of view memory holds the guards alone.
struct HeldAlone(std::time::Instant);

impl Drop for HeldAlone {
    fn drop(&mut self) {
        crate::refresh_split::held_alone(self.0);
    }
}

/// [`guard`] at the moment `now` ([`guard_ms`]). `keep`: for how many
/// milliseconds a block Windows said is uncommitted is not asked about
/// again ([`absent_once`]); 0: it is asked about at every asking.
#[cfg(test)]
fn guard_at(start: usize, end: usize, now: u64, keep: u64) -> Option<Vec<usize>> {
    guard_at_with_lookup(start, end, now, keep, false)
}

fn guard_at_into(
    start: usize,
    end: usize,
    now: u64,
    keep: u64,
    known_only: bool,
    written: &mut Vec<usize>,
) -> bool {
    written.clear();
    let first = start / BLOCK;
    let last = end.div_ceil(BLOCK);
    let texture_shared = known_only && !port_guard();
    let use_notes = keep != 0 && absent_frame();
    let note_keep = if use_notes { keep } else { 0 };
    let may_query = use_notes && holes_unlocked();
    if port_guard() {
        let known = if !ask_view() {
            let g = guards_shared();
            g.protected.contains(&first) || g.absent.contains(&first)
        } else {
            false
        };
        if !known && (known_only || !is_view(start, end)) {
            return false;
        }
        install();
        if !VIEWS.all(first, last) {
            VIEWS.set_range(first, last);
        }
        guard_shared_into(first, last, now, keep, written);
        return true;
    }
    let known = if texture_shared || !ask_view() {
        let (known, shared_res) = with_guard_expired_buffer(|expired| {
            let g = guards_shared();
            let known = g.protected.contains(&first) || g.absent.contains(&first);
            if !known {
                return (false, None);
            }
            let res = inspect_guard_range_lean(&g, first, last, now, note_keep, may_query, expired);
            drop(g);
            match res {
                None => (true, Some((false, false))),
                Some(false) => (true, Some((true, false))),
                Some(true) => (
                    true,
                    Some((verify_holes_unlocked_slice(first, last, now, keep, expired, true), true)),
                ),
            }
        });
        if !known {
            false
        } else {
            if let Some((true, queried)) = shared_res {
                if use_notes && !queried {
                    crate::refresh_split::holes_shared();
                }
                crate::refresh_split::guard_look(true, true);
                crate::refresh_split::guard_answer_path(queried, false);
                crate::refresh_split::guard_lean_add(crate::refresh_split::GuardLeanStat::SharedAnswered, 1);
                return true;
            }
            if !texture_shared {
                crate::refresh_split::guard_answer_path(false, true);
            }
            true
        }
    } else {
        false
    };
    if !known && (known_only || !is_view(start, end)) {
        return false;
    }
    if known && ask_view() {
        // unreachable, `known` is false when `ask_view()` is true and `!texture_shared`.
    } else if !known && ask_view() {
        let shared_res = with_guard_expired_buffer(|expired| {
            let res = {
                let g = guards_shared();
                inspect_guard_range_lean(&g, first, last, now, note_keep, may_query, expired)
            };
            match res {
                None => (false, false),
                Some(false) => (true, false),
                Some(true) => (
                    verify_holes_unlocked_slice(first, last, now, keep, expired, true),
                    true,
                ),
            }
        });
        if shared_res.0 {
            if use_notes && !shared_res.1 {
                crate::refresh_split::holes_shared();
            }
            crate::refresh_split::guard_look(true, true);
            crate::refresh_split::guard_answer_path(shared_res.1, false);
            crate::refresh_split::guard_lean_add(crate::refresh_split::GuardLeanStat::SharedAnswered, 1);
            return true;
        }
        crate::refresh_split::guard_answer_path(false, true);
    }
    install();
    let g = guards_by(By::Asking);
    let _held = HeldAlone(std::time::Instant::now());
    if g.clean.all(first..last) {
        crate::refresh_split::guard_look(true, false);
        return true;
    }
    crate::refresh_split::guard_look(false, false);
    guard_written_lean(&g, first, last, now, keep, written);
    true
}

fn guard_written_lean(
    g: &Guards,
    first: usize,
    last: usize,
    now: u64,
    keep: u64,
    written: &mut Vec<usize>,
) {
    const _: () = assert!(BLOCK == PAGE);
    use std::sync::atomic::Ordering::Relaxed;
    let mut run: Option<(usize, usize)> = None;
    let mut uncommitted_until = first;
    let mut clean_words = 0u64;
    let mut absent_asked = 0u64;
    let mut absent_kept = 0u64;
    for word in first / 64..last.div_ceil(64) {
        let base = word * 64;
        let want = in_word(base, first, last);
        let clean = g.clean.word(word);
        let unclean = want & !clean;
        if unclean == 0 {
            clean_words += 1;
            if let Some((from, to)) = run.take() {
                protect(g, from, to);
            }
            continue;
        }
        let absent = g.absent.word(word);
        let protected = g.protected.word(word);
        let absent_unclean = unclean & absent;
        let mut open_absent_mask = 0u64;
        if absent_unclean != 0 {
            let pub_word = PUBLISHED.word(word);
            let mut clear_absent_mask = 0u64;
            {
                let mut notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
                for bit in BitsOf(absent_unclean) {
                    let block = base + bit;
                    let bit_mask = 1u64 << bit;
                    let life = if keep == u64::MAX && notes.holes.contains(&block) && (pub_word & bit_mask) == 0 {
                        UNSURE_MS
                    } else {
                        keep
                    };
                    let noted = life != 0 && notes.verified.get(&block).is_some_and(|&at| now < at.saturating_add(life));
                    if noted {
                        absent_kept += 1;
                    } else {
                        if block >= uncommitted_until {
                            absent_asked += 1;
                            uncommitted_until = uncommitted_end(block);
                        }
                        if block >= uncommitted_until {
                            open_absent_mask |= bit_mask;
                            clear_absent_mask |= bit_mask;
                            notes.verified.remove(&block);
                            forget_hole(&mut notes, block);
                        } else if keep != 0 {
                            notes.verified.insert(block, now);
                        }
                    }
                }
            }
            if clear_absent_mask != 0 {
                g.absent.0.clear_word_bits(word, clear_absent_mask);
            }
        }
        let open = (unclean & !absent) | open_absent_mask;
        if open == 0 {
            if let Some((from, to)) = run.take() {
                protect(g, from, to);
            }
            continue;
        }
        for bit in BitsOf(open) {
            written.push(base + bit);
        }
        let already_prot = open & protected;
        if already_prot != 0 {
            if fault_aside() {
                for bit in BitsOf(already_prot) {
                    mark_clean_or_protect(g, base + bit);
                }
            } else {
                g.clean.0.set_word_bits(word, already_prot);
                for bit in BitsOf(already_prot) {
                    put_count(base + bit).store(0, Relaxed);
                }
            }
        }
        let need_prot = open & !protected;
        if need_prot == 0 {
            if let Some((from, to)) = run.take() {
                protect(g, from, to);
            }
            continue;
        }
        if need_prot == want {
            let w_from = first.max(base);
            let w_to = last.min(base + 64);
            if let Some((from, to)) = run {
                if to == w_from {
                    run = Some((from, w_to));
                } else {
                    protect(g, from, to);
                    run = Some((w_from, w_to));
                }
            } else {
                run = Some((w_from, w_to));
            }
        } else {
            for bit in BitsOf(need_prot) {
                let block = base + bit;
                if let Some((from, to)) = run {
                    if to == block {
                        run = Some((from, block + 1));
                    } else {
                        protect(g, from, to);
                        run = Some((block, block + 1));
                    }
                } else {
                    run = Some((block, block + 1));
                }
            }
        }
    }
    if let Some((from, to)) = run.take() {
        protect(g, from, to);
    }
    if absent_asked != 0 {
        ABSENT_LOOKS[0].fetch_add(absent_asked, Relaxed);
        crate::refresh_split::holes(absent_asked, true);
    }
    if absent_kept != 0 {
        ABSENT_LOOKS[1].fetch_add(absent_kept, Relaxed);
        crate::refresh_split::holes(absent_kept, false);
    }
    crate::refresh_split::guard_lean_add(crate::refresh_split::GuardLeanStat::CleanWordsSkipped, clean_words);
}

fn guard_at_with_lookup(start: usize, end: usize, now: u64, keep: u64, known_only: bool) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    let first = start / BLOCK;
    let last = end.div_ceil(BLOCK);
    let texture_shared = known_only && !port_guard();
    let known = if texture_shared {
        let use_notes = keep != 0 && absent_frame();
        let inspection = {
            let g = guards_shared();
            if !g.protected.contains(&first) && !g.absent.contains(&first) {
                return None;
            }
            inspect_guard_range(&g, first, last, now, if use_notes { keep } else { 0 }, use_notes && holes_unlocked())
        };
        if finish_guard_answer_shared(first, last, now, keep, use_notes, inspection) {
            return Some(Vec::new());
        }
        true
    } else if !ask_view() {
        let g = guards_looking();
        g.protected.contains(&first) || g.absent.contains(&first)
    } else {
        false
    };
    if !known && (known_only || !is_view(start, end)) {
        return None;
    }
    install();
    if port_guard() {
        if !VIEWS.all(first, last) {
            (first..last).for_each(|b| VIEWS.set(b));
        }
        return Some(guard_shared(first, last, now, keep));
    }
    let fast = texture_shared || guard_answer_fast();
    if fast {
        if !texture_shared && guard_answer_shared(first, last, now, keep) {
            return Some(Vec::new());
        }
        crate::refresh_split::guard_answer_path(false, true);
    } else if keep != 0 && absent_frame() && clean_or_noted(&guards_shared(), first, last, now, keep) {
        crate::refresh_split::guard_look(true, true);
        crate::refresh_split::holes_shared();
        return Some(Vec::new());
    } else if (keep != 0 && absent_frame() && holes_unlocked() && ask_holes_unlocked(first, last, now, keep))
        || (guard_clean_shared() && guards_shared().clean.all(first..last))
    {
        crate::refresh_split::guard_look(true, true);
        return Some(Vec::new());
    }
    let g = guards_by(By::Asking);
    let _held = HeldAlone(std::time::Instant::now());
    if g.clean.all(first..last) {
        // Nothing written, mapped or new since the range was last taken.
        crate::refresh_split::guard_look(true, false);
        return Some(Vec::new());
    }
    crate::refresh_split::guard_look(false, false);
    if fast {
        Some(guard_written(&g, unclean_blocks(&g, first, last), first, last, now, keep))
    } else {
        Some(guard_written(&g, first..last, first, last, now, keep))
    }
}

fn guard_written(
    g: &Guards,
    blocks: impl Iterator<Item = usize>,
    first: usize,
    last: usize,
    now: u64,
    keep: u64,
) -> Vec<usize> {
    let mut written = Vec::new();
    let mut run: Option<(usize, usize)> = None;
    let mut uncommitted_until = first;
    for block in blocks.chain(std::iter::once(last)) {
        if let Some((from, to)) = run && to != block {
            protect(g, from, to);
            run = None;
        }
        let is_clean = block < last && g.clean.contains(&block);
        let mut open = block < last && !is_clean;
        if open && g.absent.contains(&block) {
            // Found uncommitted a moment ago ([`absent_once`]): Windows is
            // not asked again yet. What the runtime maps there it tells,
            // and that takes the block out of `absent` and its note away.
            // (With the light refresh, kept for good only in a placeholder
            // reservation: [`note_life`].)
            let mut notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
            let life = note_life(&notes, block, keep);
            let noted = life != 0 && notes.verified.get(&block).is_some_and(|&at| now < at.saturating_add(life));
            if noted {
                ABSENT_LOOKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::refresh_split::hole(false);
                open = false;
            } else {
                // Ordinary commits need no runtime mapping notification. Reuse
                // this asking's query for the following blocks in the same region.
                if block >= uncommitted_until {
                    ABSENT_LOOKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    crate::refresh_split::hole(true);
                    uncommitted_until = uncommitted_end(block);
                }
                open = block >= uncommitted_until;
                if open {
                    g.absent.remove(&block);
                    notes.verified.remove(&block);
                    forget_hole(&mut notes, block);
                } else if keep != 0 {
                    notes.verified.insert(block, now);
                }
            }
        }
        if open {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            if g.protected.contains(&block) {
                // Written through the runtime (or beside the guard:
                // [`put_beside`]), still read-only.
                if fault_aside() {
                    mark_clean_or_protect(g, block);
                } else {
                    g.clean.insert(block);
                    put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
                }
            } else {
                run = Some((run.map_or(block, |(from, _)| from), block + 1));
                continue;
            }
        }
        if let Some((from, to)) = run.take() {
            protect(g, from, to);
        }
    }
    written
}

/// [`guard_at`] under `VICTORY_PORT_GUARD=1`: holds [`GUARDS`] shared and
/// claims each block whose state it changes ([`Claims`]); blocks whose claim is
/// held by another thread stay open and written for the next asking.
fn guard_shared(first: usize, last: usize, now: u64, keep: u64) -> Vec<usize> {
    let mut written = Vec::new();
    guard_shared_into(first, last, now, keep, &mut written);
    written
}

fn guard_shared_into(first: usize, last: usize, now: u64, keep: u64, written: &mut Vec<usize>) {
    written.clear();
    let lean = guard_answer_lean();
    thread_local! {
        static TLS_PG_SCRATCH: std::cell::RefCell<(Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
    }
    let mut run_body = |unsure: &mut Vec<usize>,
                        still_absent: &mut Vec<usize>,
                        became_committed: &mut Vec<usize>,
                        extra_written: &mut Vec<usize>,
                        blocks: &mut Vec<usize>| {
        unsure.clear();
        still_absent.clear();
        became_committed.clear();
        extra_written.clear();
        blocks.clear();
        {
            let g = guards_shared();
            if g.clean.all(first..last) {
                return;
            }
            if keep == 0 {
                unsure.extend(g.absent.range(first..last));
            } else {
                let notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
                for block in g.absent.range(first..last) {
                    let life = note_life(&notes, block, keep);
                    let noted = life != 0
                        && notes
                            .verified
                            .get(&block)
                            .is_some_and(|&at| now < at.saturating_add(life));
                    if noted {
                        ABSENT_LOOKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        crate::refresh_split::hole(false);
                    } else {
                        unsure.push(block);
                    }
                }
            }
        }
        let mut uncommitted_until = first;
        for &block in unsure.iter() {
            if block >= uncommitted_until {
                ABSENT_LOOKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::refresh_split::hole(true);
                uncommitted_until = uncommitted_end(block);
            }
            if block < uncommitted_until {
                still_absent.push(block);
            } else {
                became_committed.push(block);
            }
        }
        port6_count(P6_GUARDS, 1);
        let g = guards_shared();
        if keep != 0 && !still_absent.is_empty() {
            let mut notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
            for &block in still_absent.iter() {
                if g.absent.contains(&block) {
                    notes.verified.insert(block, now);
                }
            }
        }
        for &block in became_committed.iter() {
            if !g.absent.contains(&block) {
                continue;
            }
            let mut claim = Claims::none();
            if claim.try_one(block) {
                if g.absent.remove(&block) {
                    let mut notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
                    notes.verified.remove(&block);
                    forget_hole(&mut notes, block);
                }
            } else {
                extra_written.push(block);
            }
        }
        for word in first / 64..last.div_ceil(64) {
            let known = g.clean.word(word) | g.absent.word(word);
            blocks.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
        }
        if !extra_written.is_empty() {
            extra_written.sort_unstable();
            extra_written.dedup();
            blocks.extend_from_slice(extra_written);
            blocks.sort_unstable();
            blocks.dedup();
        }
        written.reserve(blocks.len() * (BLOCK / PAGE));
        let mut run: Option<(usize, usize)> = None;
        for &block in blocks.iter() {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            if extra_written.binary_search(&block).is_ok() {
                if let Some((from, to)) = run.take() {
                    protect_claimed(&g, from, to);
                }
                continue;
            }
            if let Some((from, to)) = run
                && to != block
            {
                protect_claimed(&g, from, to);
                run = None;
            }
            if g.protected.contains(&block) {
                if let Some((from, to)) = run.take() {
                    protect_claimed(&g, from, to);
                }
                if g.clean.contains(&block) {
                    continue;
                }
                let mut claims = Claims::wait_for(&[block]);
                if g.protected.contains(&block)
                    && !g.clean.contains(&block)
                    && protect_aliases(&g, block, block + 1, Some(&mut claims))
                {
                    if fault_aside() {
                        if settle_clean(&g, block) {
                            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
                        }
                    } else {
                        g.clean.insert(block);
                        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            } else {
                run = Some((run.map_or(block, |r| r.0), block + 1));
            }
        }
        if let Some((from, to)) = run {
            protect_claimed(&g, from, to);
        }
    };
    if lean {
        TLS_PG_SCRATCH.with(|s| {
            if let Ok(mut b) = s.try_borrow_mut() {
                let (ref mut a, ref mut b1, ref mut c, ref mut d, ref mut e) = *b;
                run_body(a, b1, c, d, e);
            } else {
                let (mut a, mut b1, mut c, mut d, mut e) = Default::default();
                run_body(&mut a, &mut b1, &mut c, &mut d, &mut e);
            }
        });
    } else {
        let (mut a, mut b1, mut c, mut d, mut e) = Default::default();
        run_body(&mut a, &mut b1, &mut c, &mut d, &mut e);
    }
}

/// Protects `[from, to)` under the shared lock by claiming free blocks in
/// runs and leaving busy blocks writable for the next asking.
fn protect_claimed(g: &Guards, from: usize, to: usize) {
    let mut claims = Claims::none();
    let mut start = None;
    for block in from..to {
        if claims.holds(block) || claims.try_one(block) {
            start.get_or_insert(block);
        } else if let Some(s) = start.take() {
            protect_run(g, s, block, &mut claims);
        }
    }
    if let Some(s) = start {
        protect_run(g, s, to, &mut claims);
    }
}

/// Protects `[from, to)` and its physical aliases while holding `claims`,
/// marking a block clean only after all of its aliases are guarded too.
fn protect_run(g: &Guards, from: usize, to: usize, claims: &mut Claims) {
    let defer_clean = view_guard();
    protect_here(g, from, to, defer_clean);
    if !defer_clean {
        return;
    }
    thread_local! {
        static TLS_COVERED: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = to - from;
    let mut run_covered = |covered: &mut [bool]| {
        for (base, bytes) in crate::inplace::views_between(from.saturating_mul(BLOCK), to.saturating_mul(BLOCK)) {
            let first = (base / BLOCK).max(from);
            let last = base.saturating_add(bytes).div_ceil(BLOCK).min(to);
            for block in first..last {
                if !g.protected.contains(&block) {
                    continue;
                }
                let shown = crate::inplace::pages_of(block * BLOCK);
                if shown.len() < 2 || shown.len() > MANY_VIEWS {
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                for alias in shown {
                    let alias = alias / BLOCK;
                    if alias == block {
                        g.aliased.insert(alias);
                    } else if !protect_alias(g, alias, Some(claims)) {
                        covered[block - from] = false;
                    }
                }
                if covered[block - from] {
                    g.aliased.insert(block);
                }
            }
        }
        for (i, &ok) in covered.iter().enumerate() {
            let block = from + i;
            if ok && g.protected.contains(&block) {
                if fault_aside() {
                    let _ = settle_clean(g, block);
                } else {
                    g.clean.insert(block);
                }
            }
        }
    };
    if guard_answer_lean() {
        TLS_COVERED.with(|buf| {
            if let Ok(mut covered) = buf.try_borrow_mut() {
                covered.clear();
                covered.resize(len, true);
                run_covered(&mut covered);
            } else {
                let mut covered = vec![true; len];
                run_covered(&mut covered);
            }
        });
    } else {
        let mut covered = vec![true; len];
        run_covered(&mut covered);
    }
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &Guards, from: usize, to: usize) {
    protect_here(g, from, to, false);
    if !view_guard() {
        return;
    }
    let _ = protect_aliases(g, from, to, None);
}

/// Guards all other views of pages in `[from, to)`; returns true if every
/// alias of every multi-view block was claimed and protected.
fn protect_aliases(g: &Guards, from: usize, to: usize, mut claims: Option<&mut Claims>) -> bool {
    if !view_guard() {
        return true;
    }
    let mut all = true;
    for (base, bytes) in crate::inplace::views_between(from.saturating_mul(BLOCK), to.saturating_mul(BLOCK)) {
        let first = (base / BLOCK).max(from);
        let last = (base.saturating_add(bytes).div_ceil(BLOCK)).min(to);
        for block in first..last {
            let shown = crate::inplace::pages_of(block * BLOCK);
            // One view (nothing else to guard), or the page the title shows
            // wherever it has nothing (thousands of views): each view of
            // that one is guarded by itself.
            if shown.len() < 2 || shown.len() > MANY_VIEWS {
                continue;
            }
            #[cfg(feature = "diagnostics")]
            ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for alias in shown {
                let alias = alias / BLOCK;
                g.aliased.insert(alias);
                if alias != block && !protect_alias(g, alias, claims.as_deref_mut()) {
                    all = false;
                }
            }
        }
    }
    all
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Makes `block` read-only: another view of pages a copy has just taken
/// through its own view, so that a write through this one faults too. It is
/// not noted clean. The copies of title memory at this view have not taken
/// the pages: noted clean, the block would not be reported written at their
/// next check and they would keep the bytes from before the write (`guard`
/// reports a block that is read-only and not clean as written, then notes it
/// clean). A block that is clean stays so: had the pages been written since
/// its copies took them, `open` would have opened it. Returns whether `block`
/// is guarded now.
fn protect_alias(g: &Guards, block: usize, claims: Option<&mut Claims>) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    // With [`fault_aside`], wait for this block only when that cannot invert
    // claim order. Otherwise the caller leaves it unclean and the next
    // asking takes it.
    let _aside = if fault_aside() && !thread_holds(block) && !holds_higher_than(block) {
        claim_blocks(&[block])
    } else {
        None
    };
    if let Some(claims) = claims
        && !claims.holds(block)
        && !thread_holds(block)
        && !claims.try_one(block)
    {
        return false;
    }
    realize(block * BLOCK, BLOCK);
    g.aliased.insert(block);
    if g.protected.contains(&block) {
        return true;
    }
    if crate::copyback::block_has_guarded_pages(block) {
        let first = block * (BLOCK / KERNEL_PAGE);
        let mut any = false;
        let mut all_covered = true;
        for p in first..first + (BLOCK / KERNEL_PAGE) {
            if crate::copyback::is_page_guarded(p) {
                any = true;
                continue;
            }
            let mut old = 0;
            // SAFETY: title view memory; only its protection changes.
            if unsafe { VirtualProtect((p * KERNEL_PAGE) as *const _, KERNEL_PAGE, PAGE_READONLY, &mut old) } != 0 {
                if (old & 0xff) == PAGE_READONLY {
                    title_memory_redundant(MapRedundant::SameProtect, 1);
                }
                any = true;
            } else {
                all_covered = false;
            }
        }
        if any && all_covered {
            g.protected.insert(block);
            return true;
        }
        return false;
    }
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0 {
        if (old & 0xff) == PAGE_READONLY {
            title_memory_redundant(MapRedundant::SameProtect, 1);
        }
        g.protected.insert(block);
        return true;
    }
    false
}

/// [`protect`] for one range, without the other views of its pages. When
/// `defer_clean` is true, blocks are marked `protected` without being marked
/// `clean` yet so the caller can guard aliases first.
fn protect_here(g: &Guards, from: usize, to: usize, defer_clean: bool) {
    // One block at a time under its claim, so a fault on another block does
    // not wait for this whole range. The body below is unchanged.
    if fault_aside() && !FAULT_ASIDE_INNER.get() {
        for block in from..to {
            let Some(_claims) = claim_blocks(&[block]) else {
                continue;
            };
            let _inner = AsideInner::enter();
            protect_here(g, block, block + 1, defer_clean);
        }
        return;
    }
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let set = |from: usize, to: usize| {
        if crate::copyback::has_active_guards() && (from..to).any(crate::copyback::block_has_guarded_pages) {
            return false;
        }
        realize(from * BLOCK, (to - from) * BLOCK);
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        let ok = unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        if ok && to - from == 1 && (old & 0xff) == PAGE_READONLY {
            title_memory_redundant(MapRedundant::SameProtect, 1);
        }
        ok
    };
    let note = |g: &Guards, from: usize, to: usize| {
        if fault_aside() {
            for block in from..to {
                g.protected.insert(block);
                if !defer_clean {
                    let _ = settle_clean(g, block);
                }
            }
            return;
        }
        if guard_answer_lean() {
            g.protected.0.set_range(from, to);
            if !defer_clean {
                g.clean.0.set_range(from, to);
            }
        } else {
            g.protected.extend(from..to);
            if !defer_clean {
                g.clean.extend(from..to);
            }
        }
    };
    if set(from, to) {
        note(g, from, to);
        return;
    }
    let mut block = from;
    while block < to {
        if crate::copyback::block_has_guarded_pages(block) {
            let first = block * (BLOCK / KERNEL_PAGE);
            let mut all_ok = true;
            for p in first..first + (BLOCK / KERNEL_PAGE) {
                if crate::copyback::is_page_guarded(p) {
                    continue;
                }
                let mut old = 0;
                // SAFETY: title view memory; only its protection changes.
                if unsafe {
                    VirtualProtect(
                        (p * KERNEL_PAGE) as *const _,
                        KERNEL_PAGE,
                        PAGE_READONLY,
                        &mut old,
                    )
                } == 0
                {
                    all_ok = false;
                } else if (old & 0xff) == PAGE_READONLY {
                    title_memory_redundant(MapRedundant::SameProtect, 1);
                }
            }
            if all_ok {
                note(g, block, block + 1);
            }
            block += 1;
            continue;
        }
        if set(block, block + 1) {
            note(g, block, block + 1);
            block += 1;
        } else {
            let end_uncommitted = uncommitted_end(block);
            if block < end_uncommitted {
                if guard_answer_lean() {
                    let skip_to = end_uncommitted.min(to);
                    g.absent.0.set_range(block, skip_to);
                    block = skip_to;
                    continue;
                }
                g.absent.insert(block);
            }
            block += 1;
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; true if any was guarded. The same physical pages at
/// every other view of them are opened too: the write that faulted (or is
/// ours, `crate::host::copy_mapped`) goes through one view, and every
/// guard over the pages must copy them again.
fn open(g: &Guards, start: usize, end: usize) -> bool {
    open_given(g, start, end, None) != 0
}

thread_local! {
    /// [`open_here`] / [`protect_here`] are inside the [`fault_aside`] path
    /// and must run their old bodies, which do not take [`GUARDS`].
    static FAULT_ASIDE_INNER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct AsideInner;

impl AsideInner {
    fn enter() -> Self {
        FAULT_ASIDE_INNER.set(true);
        AsideInner
    }
}

impl Drop for AsideInner {
    fn drop(&mut self) {
        FAULT_ASIDE_INNER.set(false);
    }
}

/// Opens one guarded block. The caller holds its claim ([`claim_blocks`]).
fn open_block_bits(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !PROTECTED.contains(&block) {
        return false;
    }
    PROTECTED.remove(&block);
    CLEAN.remove(&block);
    bump_open_epoch(block);
    put_count(block).store(0, Relaxed);
    PUBLISHED.clear(block);
    view_ahead_invalidate_pages(block, block + 1);
    if crate::copyback::block_has_guarded_pages(block) {
        let first = block * (BLOCK / KERNEL_PAGE);
        for p in first..first + (BLOCK / KERNEL_PAGE) {
            if crate::copyback::is_page_guarded(p) {
                continue;
            }
            let mut old = 0;
            // SAFETY: a 4 KiB page of a block we made read-only.
            if unsafe {
                VirtualProtect(
                    (p * KERNEL_PAGE) as *const _,
                    KERNEL_PAGE,
                    PAGE_READWRITE,
                    &mut old,
                )
            } != 0
                && (old & 0xff) == PAGE_READWRITE
            {
                title_memory_redundant(MapRedundant::SameProtect, 1);
            }
        }
        return true;
    }
    let mut old = 0;
    // SAFETY: a block we made read-only.
    if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) } != 0
        && (old & 0xff) == PAGE_READWRITE
    {
        title_memory_redundant(MapRedundant::SameProtect, 1);
    }
    true
}

/// [`open_given`] with [`fault_aside`]: claims each guarded block together
/// with the other views of its page, then opens them. A fault on any other
/// block does not wait.
fn open_range_aside(start: usize, end: usize, given: Option<&[usize]>) -> usize {
    if start >= end {
        return 0;
    }
    let first = start / BLOCK;
    let last = end.div_ceil(BLOCK);
    let mut opened = 0;
    for block in first..last {
        if !PROTECTED.contains(&block) && !ALIASED.contains(&block) {
            continue;
        }
        let mut views = vec![block];
        if ALIASED.contains(&block) {
            if let Some(given) = given {
                views.extend_from_slice(given);
            } else {
                views.extend(crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK));
            }
            views.sort_unstable();
            views.dedup();
        }
        let Some(_claims) = claim_blocks(&views) else {
            // Holding a higher block: leave this one open for the next asking.
            continue;
        };
        if light_kept() {
            for &alias in &views {
                PUBLISHED.clear(alias);
            }
        }
        if open_block_bits(block) {
            opened += 1;
        }
        ALIASED.remove(&block);
        for &other in &views {
            if other == block {
                continue;
            }
            ALIASED.remove(&other);
            let _ = open_block_bits(other);
        }
    }
    opened
}

/// [`open`] with an optional pre-collected slice of aliased block indices
/// whose claims are already held by the caller.
fn open_given(g: &Guards, start: usize, end: usize, given: Option<&[usize]>) -> usize {
    if fault_aside() && !FAULT_ASIDE_INNER.get() {
        return open_range_aside(start, end, given);
    }
    // The light refresh: no view of these pages is known by its bit once
    // one of them can be written (who asks the bits takes no lock of ours).
    if light_kept() && start < end {
        if let Some(given) = given {
            for &alias in given {
                PUBLISHED.clear(alias);
            }
        } else if g.aliased.any(start / BLOCK..end.div_ceil(BLOCK)) {
            for block in g.aliased.range(start / BLOCK..end.div_ceil(BLOCK)) {
                for alias in crate::inplace::pages_of(block * BLOCK) {
                    PUBLISHED.clear(alias / BLOCK);
                }
            }
        }
    }
    let opened = open_here(g, start, end);
    if start >= end || !g.aliased.any(start / BLOCK..end.div_ceil(BLOCK)) {
        return opened;
    }
    let aliased: Vec<usize> = g.aliased.range(start / BLOCK..end.div_ceil(BLOCK)).collect();
    for block in aliased {
        g.aliased.remove(&block);
        let others: Vec<usize> = match given {
            Some(given) => given.to_vec(),
            None => crate::inplace::pages_of(block * BLOCK)
                .into_iter()
                .map(|p| p / BLOCK)
                .collect(),
        };
        for other in others {
            if other != block && open_here(g, other * BLOCK, (other + 1) * BLOCK) != 0 {
                #[cfg(feature = "diagnostics")]
                ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            g.aliased.remove(&other);
        }
    }
    opened
}

/// [`open`] for one range, without the other views of its pages.
fn open_here(g: &Guards, start: usize, end: usize) -> usize {
    if fault_aside() && !FAULT_ASIDE_INNER.get() {
        return open_range_aside(start, end, None);
    }
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut opened = 0;
    // GUARDS alone or the caller's claims keep these blocks stable. The
    // iterator reads one word at a time, so clearing its own bits is safe.
    for block in g.protected.range(start / BLOCK..end.div_ceil(BLOCK)) {
        opened += 1;
        g.protected.remove(&block);
        g.clean.remove(&block);
        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        // Before the block can be written ([`PUBLISHED`]; nothing to do
        // where no bit was ever set).
        PUBLISHED.clear(block);
        view_ahead_invalidate_pages(block, block + 1);
        if crate::copyback::block_has_guarded_pages(block) {
            let first = block * (BLOCK / KERNEL_PAGE);
            for p in first..first + (BLOCK / KERNEL_PAGE) {
                if crate::copyback::is_page_guarded(p) {
                    continue;
                }
                let mut old = 0;
                // SAFETY: a 4 KiB page of a block we made read-only.
                if unsafe {
                    VirtualProtect(
                        (p * KERNEL_PAGE) as *const _,
                        KERNEL_PAGE,
                        PAGE_READWRITE,
                        &mut old,
                    )
                } != 0
                    && (old & 0xff) == PAGE_READWRITE
                {
                    title_memory_redundant(MapRedundant::SameProtect, 1);
                }
            }
            continue;
        }
        let mut old = 0;
        // SAFETY: a block we made read-only.
        if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) } != 0
            && (old & 0xff) == PAGE_READWRITE
        {
            title_memory_redundant(MapRedundant::SameProtect, 1);
        }
    }
    opened
}

enum FaultResult {
    Opened,
    AlreadyWritable,
    NotOurs,
}

/// Sets the clean bit while `block` is still guarded. If an open bumps
/// [`OPEN_EPOCH`] across the set, or clears the guarded bit, the clean bit
/// is taken off again: the copy that follows must not be the last one.
fn settle_clean(g: &Guards, block: usize) -> bool {
    let epoch = open_epoch(block);
    if !g.protected.contains(&block) {
        return false;
    }
    g.clean.insert(block);
    // Writable means an open landed during the set (it could not wait for
    // this claim). The clean bit would hide that write.
    if open_epoch(block) != epoch || !g.protected.contains(&block) || writable(block * BLOCK) {
        g.clean.remove(&block);
        return false;
    }
    true
}

/// Opens `block` and the other views of its page without waiting for a
/// claim. Used when this thread already holds a higher claim, so waiting
/// would invert [`Claims::wait_for`]'s ascending order.
fn force_open_unclaimed(block: usize) {
    let mut views = vec![block];
    if ALIASED.contains(&block) {
        views.extend(crate::inplace::pages_of(block * BLOCK).into_iter().map(|p| p / BLOCK));
        views.sort_unstable();
        views.dedup();
    }
    for &view in &views {
        if PROTECTED.contains(&view) {
            let _ = open_block_bits(view);
        } else {
            CLEAN.remove(&view);
            PUBLISHED.clear(view);
            bump_open_epoch(view);
        }
        ALIASED.remove(&view);
    }
}

/// [`fault_aside`]: open `at` under the block's claim, never under [`GUARDS`].
fn fault_open_aside(at: usize) -> FaultResult {
    use std::sync::atomic::Ordering::Relaxed;
    let block = at / BLOCK;
    for _ in 0..8 {
        if !PROTECTED.contains(&block) && !ALIASED.contains(&block) {
            break;
        }
        if open_range_aside(at, at + 1, None) != 0
            || (!PROTECTED.contains(&block) && !ALIASED.contains(&block))
        {
            ASIDE_OPENED.fetch_add(1, Relaxed);
            return FaultResult::Opened;
        }
        std::thread::yield_now();
    }
    if PROTECTED.contains(&block) || ALIASED.contains(&block) {
        force_open_unclaimed(block);
        if !PROTECTED.contains(&block) || writable(at) {
            ASIDE_OPENED.fetch_add(1, Relaxed);
            return FaultResult::Opened;
        }
    }
    // A protect may have made the page read-only and not yet set the bit.
    // The claim closes that gap: the protect holds it from before the
    // protection change until the bit is set.
    let claims = claim_blocks(&[block]);
    if PROTECTED.contains(&block) || ALIASED.contains(&block) {
        drop(claims);
        if open_range_aside(at, at + 1, None) != 0
            || (!PROTECTED.contains(&block) && !ALIASED.contains(&block))
        {
            ASIDE_OPENED.fetch_add(1, Relaxed);
            return FaultResult::Opened;
        }
    }
    ASIDE_FAST.fetch_add(1, Relaxed);
    if writable(at) {
        FaultResult::AlreadyWritable
    } else {
        FaultResult::NotOurs
    }
}

/// Marks `block` clean while it is still guarded, or guards it again if a
/// fault opened it after it was listed. Holds the block's claim across the
/// clean bit so the fault's clear cannot be overwritten.
fn mark_clean_or_protect(g: &Guards, block: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let claimed = claim_blocks(&[block]);
    if claimed.is_some() && g.protected.contains(&block) && !g.clean.contains(&block) && settle_clean(g, block) {
        put_count(block).store(0, Relaxed);
        return;
    }
    drop(claimed);
    if !g.protected.contains(&block) {
        protect(g, block, block + 1);
    }
}

/// Opens a guarded block for a write fault at `at` (sharing [`GUARDS`] and
/// waiting on per-block [`Claims`] when `VICTORY_PORT_GUARD=1`), and checks
/// writability while still holding the lock and claims so a concurrent refresh
/// cannot re-protect the block between the two checks.
fn handle_write_fault(at: usize) -> FaultResult {
    if fault_aside() {
        return fault_open_aside(at);
    }
    let block = at / BLOCK;
    if !port_guard() {
        if notices_shared() {
            // Not guarded nor aliased: `open` would change nothing.
            let g = guards_shared();
            if !g.protected.contains(&block) && !g.aliased.contains(&block) {
                crate::refresh_split::alone_spared(By::Fault as usize);
                return if writable(at) {
                    FaultResult::AlreadyWritable
                } else {
                    FaultResult::NotOurs
                };
            }
        }
        let g = guards_by(By::Fault);
        if open(&g, at, at + 1) {
            return FaultResult::Opened;
        }
        return if writable(at) {
            FaultResult::AlreadyWritable
        } else {
            FaultResult::NotOurs
        };
    }
    let began = std::time::Instant::now();
    let g = guards_shared();
    port6_count(P6_FAULT_WAIT_NS, began.elapsed().as_nanos() as u64);
    let mut views = vec![block];
    loop {
        let _claims = Claims::wait_for(&views);
        if !g.protected.contains(&block) {
            return if writable(at) {
                FaultResult::AlreadyWritable
            } else {
                FaultResult::NotOurs
            };
        }
        let given = if g.aliased.contains(&block) {
            let mut now: Vec<usize> = crate::inplace::pages_of(block * BLOCK)
                .into_iter()
                .map(|p| p / BLOCK)
                .collect();
            now.push(block);
            now.sort_unstable();
            now.dedup();
            if now.iter().any(|b| views.binary_search(b).is_err()) {
                views = now;
                continue;
            }
            Some(now)
        } else {
            None
        };
        if open_given(&g, at, at + 1, given.as_deref()) != 0 {
            port6_count(P6_FAULTS, 1);
            return FaultResult::Opened;
        }
        return if writable(at) {
            FaultResult::AlreadyWritable
        } else {
            FaultResult::NotOurs
        };
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    crate::vram_pages::ensure_cpu(at, len);
    crate::pages::vram::cpu_wrote(at, len);
    realize(at, len);
    view_ahead_invalidate_with_aliases(at, len);
    crate::copyback::materialize_range(at, len, crate::copyback::AccessReason::KernelWrite);
    // The length is the title's (`fread`'s size times count, saturated).
    let end = at.saturating_add(len);
    let aliases = alias_ranges(at, len);
    if !nothing_to_open(at, end, By::Writing) {
        open(&guards_by(By::Writing), at, end);
    }
    // A placed texture there changes with no descriptor written, and so
    // does one wherever the same pages show.
    crate::descriptor::host::remapped(at, len);
    tell_ranges(&aliases, crate::descriptor::host::remapped);
}

pub(crate) fn landing_guarded(block: usize) -> bool {
    guards_shared().protected.contains(&block)
}

/// Publish a write through the alternate view after the bytes are visible.
/// Any refresh that took an older copy before this note will see a newer
/// write tick. The title views keep their original guards.
pub(crate) fn landed_beside(block: usize, aliases: &[usize]) -> (u64, u64) {
    let (previous, now) = {
        let mut j = journal_mut();
        let now = next_asking(&j);
        if j.kept {
            j.ahead_asked = now;
        }
        let previous = j.notes.note(block, now);
        for &alias in aliases.iter().filter(|&&alias| alias != block) {
            j.notes.note(alias, now);
        }
        (previous, now)
    };
    if VIEW_AHEAD_ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        view_ahead_invalidate_pages(block, block + 1);
        for &alias in aliases.iter().filter(|&&alias| alias != block) {
            view_ahead_invalidate_pages(alias, alias + 1);
        }
    }
    (previous, now)
}

/// How much was put into a block beside its guard since it was last told as
/// written (`crate::titlewrite::MOST`), by a few bits of its number.
static PUT: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

fn put_count(block: usize) -> &'static std::sync::atomic::AtomicU32 {
    &PUT[block % PUT.len()]
}

/// Whether [`put_beside`] put it there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Beside {
    Done,
    /// The block has had its share.
    Full,
    /// Not guarded, or there is no other way to its page, or the runtime is
    /// changing a mapping, or copy-back holds pages of it.
    Cannot,
}

/// Whether a block of `[at, at + len)` is read-only by our hand (looked at
/// without the guards' lock). `len` is not 0.
#[inline]
pub(crate) fn guards_any(at: usize, len: usize) -> bool {
    PROTECTED.any(at / BLOCK..(at.saturating_add(len) - 1) / BLOCK + 1)
}

/// The title's bytes for a guarded block, put in by `put` at our own view of
/// the same page (`crate::inplace::with_landing_view`): it is given what to
/// add to an address of the block (as by `wrapping_add`). `weight`: how much
/// of the block's share it is. Then the block and every other view of its
/// page are told as written: not clean, no bit ([`PUBLISHED`]), and a note
/// in the journal ([`landed_beside`]), all after the bytes are in. The block
/// stays read-only: no protection changes.
pub(crate) fn put_beside(block: usize, weight: u32, put: impl FnOnce(usize)) -> Beside {
    use std::sync::atomic::Ordering::Relaxed;
    if !PROTECTED.any(block..block + 1) || crate::copyback::block_has_guarded_pages(block) {
        return Beside::Cannot;
    }
    let count = put_count(block);
    if count.load(Relaxed) + weight > crate::titlewrite::MOST {
        return Beside::Full;
    }
    let Some(((), aliases)) = crate::inplace::with_landing_view(block * BLOCK, BLOCK, false, |view| {
        put(view.wrapping_sub(block * BLOCK));
        Some(())
    }) else {
        return Beside::Cannot;
    };
    count.fetch_add(weight, Relaxed);
    let mut views = aliases.clone();
    views.push(block);
    views.sort_unstable();
    views.dedup();
    let tell = |g: &Guards| {
        for &view in &views {
            g.clean.remove(&view);
            PUBLISHED.clear(view);
        }
    };
    if fault_aside() {
        let _claims = claim_blocks(&views);
        for &view in &views {
            CLEAN.remove(&view);
            PUBLISHED.clear(view);
            bump_open_epoch(view);
        }
    } else if port_guard() {
        let g = guards_shared();
        let _claims = Claims::wait_for(&views);
        tell(&g);
    } else {
        tell(&guards_by(By::Beside));
    }
    landed_beside(block, &aliases);
    Beside::Done
}

/// A faulting store of the title's leaves `block` as it is: whether it may be
/// left out (until that has been so often, since the block was taken, that
/// the faults cost more than opening it).
pub(crate) fn nothing_put(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let count = put_count(block);
    count.load(Relaxed) < crate::titlewrite::MOST && count.fetch_add(1, Relaxed) < crate::titlewrite::MOST
}

/// The title is about to write block by block around `at`: opened as by a
/// fault.
pub(crate) fn opened_for_writing(at: usize) {
    let _ = handle_write_fault(at);
}

pub(crate) fn landing_published(block: usize) -> bool {
    PUBLISHED.all(block, block + 1)
}

/// How [`title_memory_written`] acts on DirectStorage writes behind the
/// guards' back: bit 1 (`1`) opens guarded 64 KiB blocks so the next check
/// takes them again, bit 2 (`2`) makes placed texture slots uploaded
/// before the write due again (`descriptor::host::page_written`), bit
/// 4 (`4`), both also for reads to plain addresses when they have finished.
/// Unset or `all`: everything (`7`). `guards`: bit 1 alone. `0`: nothing,
/// counted only. `1`: bits 1 and 2. `slots`: bit 2 alone.
pub(crate) fn parse_page_writes(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("0") => 0,
        Some("guards") => 1,
        Some("1") => 3,
        Some("slots") => 2,
        Some("all") | None | Some("") => 7,
        _ => 7,
    }
}

/// Configured [`parse_page_writes`] mode from `VICTORY_PAGE_WRITES`
/// (default `7`: guarded blocks opened and uploaded placed texture slots
/// queued for refresh on both physical-page and plain-address writes).
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_page_writes(std::env::var("VICTORY_PAGE_WRITES").ok().as_deref()))
}

/// Whether completed DirectStorage reads to plain addresses (`pages = false`)
/// also notify placed textures when `page_writes()` has bit 2 set
/// (`VICTORY_TEXTURE_PLAIN_WRITES=0`: only with `VICTORY_PAGE_WRITES=all`).
fn plain_texture_writes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_TEXTURE_PLAIN_WRITES").is_none_or(|v| v != "0")
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    crate::vram_pages::cpu_wrote(at, len);
    crate::pages::vram::cpu_wrote(at, len);
    title_memory_written_with(at, len, pages, page_writes());
}

/// Batch the notices for each DirectStorage physical-page request
/// (`VICTORY_PAGE_NOTICES_LEAN=1`, off by default).
pub fn page_notices_lean() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_NOTICES_LEAN").is_some_and(|v| v == "1"))
}

/// A completed DirectStorage write to physical pages, at all the title
/// addresses where its bytes show. `ranges` holds merged (address, bytes)
/// pairs. Called after the page-table lock is released and before the
/// request can complete. The guard and texture locks are taken separately.
pub fn title_pages_written(ranges: &[(usize, usize)]) {
    for &(at, len) in ranges {
        crate::vram_pages::cpu_wrote(at, len);
        crate::pages::vram::cpu_wrote(at, len);
    }
    title_pages_written_with(ranges, page_writes());
}

/// A completed paged shader store must invalidate legacy copies even
/// when optional physical-write notifications are disabled.
pub(crate) fn paged_writes(ranges: &[(usize, usize)]) {
    for &(at, len) in ranges {
        crate::vram_pages::cpu_wrote(at, len);
    }
    title_pages_written_with(ranges, page_writes() | 1);
}

fn title_pages_written_with(ranges: &[(usize, usize)], mode: u8) {
    use std::sync::atomic::Ordering::Relaxed;
    if ranges.is_empty() {
        return;
    }
    if VIEW_AHEAD_ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        for &(at, len) in ranges {
            view_ahead_invalidate_with_aliases(at, len);
        }
    }
    let spans = || {
        ranges.iter().filter_map(|&(at, len)| {
            let end = at.saturating_add(len);
            (at < end).then_some((at, end))
        })
    };
    if mode & 1 != 0 {
        let blocks = |at: usize, end: usize| at / BLOCK..end.div_ceil(BLOCK);
        let port = port_guard();
        let needs_open = {
            let g = guards_shared();
            spans().any(|(at, end)| {
                // Port guards can be installed under the shared lock. A
                // claim already in progress may still publish a guard, so
                // wait for it even if the protected bit is still clear.
                let r = blocks(at, end);
                (port && BUSY.any(r.start, r.end)) || g.protected.any(r)
            })
        };
        if needs_open {
            let g = guards_by(By::Written);
            let mut opened = 0;
            for (at, end) in spans() {
                if g.protected.any(blocks(at, end)) {
                    opened += open_given(&g, at, end, None);
                }
            }
            WRITTEN[2].fetch_add(opened as u64, Relaxed);
        }
    }
    WRITTEN[0].fetch_add(ranges.len() as u64, Relaxed);
    WRITTEN[1].fetch_add(ranges.iter().map(|&(_, bytes)| bytes as u64).sum(), Relaxed);
    crate::descriptor::host::pages_written(ranges);
}

/// [`title_memory_written`] under an explicit `mode` bitmask (for tests).
pub(crate) fn title_memory_written_with(at: usize, len: usize, pages: bool, mode: u8) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    view_ahead_invalidate_with_aliases(at, len);
    let end = at.saturating_add(len);
    let skip = map_skip_same();
    let has_texture = crate::descriptor::host::covers(at, len);
    // Physical pages are told at every address showing them by the caller;
    // a plain address's other views are told here, taken before the guards
    // are opened.
    let aliases = if pages { Vec::new() } else { alias_ranges(at, len) };
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            if mode & 2 != 0 && plain_texture_writes() {
                if !has_texture {
                    title_memory_redundant(MapRedundant::UncoveredNotice, 1);
                }
                if !skip || has_texture {
                    crate::descriptor::host::page_written(at, len);
                }
                tell_ranges(&aliases, crate::descriptor::host::page_written);
            }
            return;
        }
    }
    // ([`notices_shared`]: counted and, with nothing to open, done under
    // the shared lock.)
    let shared_check = notices_shared() || (skip && !port_guard());
    let shared_done = shared_check && {
        let g = guards_shared();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        let nothing = mode & 1 == 0 || guarded == 0;
        if nothing {
            if pages {
                WRITTEN[2].fetch_add(guarded, Relaxed);
            }
            if guarded == 0 && !has_texture {
                title_memory_redundant(MapRedundant::UncoveredNotice, 1);
            }
            if notices_shared() {
                crate::refresh_split::alone_spared(By::Written as usize);
            }
        }
        nothing
    };
    if !shared_done {
        let g = guards_by(By::Written);
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if guarded == 0 && !has_texture {
            title_memory_redundant(MapRedundant::UncoveredNotice, 1);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    if !skip || has_texture {
        crate::descriptor::host::page_written(at, len);
    }
    tell_ranges(&aliases, crate::descriptor::host::page_written);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again — and are, the pages noted written, which also has the next check
/// guard the new view (`protect`).
pub(crate) fn views_mapped(at: usize, section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    if ranges.is_empty() {
        return;
    }
    if VIEW_AHEAD_ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
        for &(at, n) in &ranges {
            view_ahead_invalidate_pages(at / PAGE, at.saturating_add(n).div_ceil(PAGE));
        }
    }
    let blocks = |at: usize, n: usize| at / BLOCK..at.saturating_add(n).div_ceil(BLOCK);
    let new = blocks(at, len);
    let elsewhere = |g: &Guards| {
        ranges
            .iter()
            .filter(|&&(view, n)| blocks(view, n) != new)
            .any(|&(view, n)| g.protected.any(blocks(view, n)))
    };
    if map_skip_same() && !port_guard() && !elsewhere(&guards_shared()) {
        title_memory_redundant(MapRedundant::UncoveredNotice, 1);
        return;
    }
    let g = guards_by(By::Runtime);
    if !elsewhere(&g) {
        title_memory_redundant(MapRedundant::UncoveredNotice, 1);
        return;
    }
    // The new view shows bytes that did not change: the views guarded
    // elsewhere stay guarded, and the new one is guarded with them, so a
    // write through any of them faults and opens all (and tells the
    // textures there). Opening the old views instead, as before, left both
    // writable with nothing to tell: in run 285 most textures found changed
    // late lay in such memory (unguarded, or guarded and clean with its
    // pages written through the new address).
    for &(view, n) in &ranges {
        for block in blocks(view, n) {
            g.aliased.insert(block);
        }
    }
    for block in new {
        if protect_alias(&g, block, None) {
            #[cfg(feature = "diagnostics")]
            ALIASES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
///
/// Only with `VICTORY_MAPPING_RANGES=0` ([`by_range`]); otherwise reads and
/// changes hold the bytes they touch ([`SPANS`]).
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Whether a read in place and a change of mapping keep apart only when
/// their bytes meet ([`SPANS`]), not whatever memory each touches
/// ([`MAPPING`]); `VICTORY_MAPPING_RANGES=0` holds all of title memory for
/// each, as before. On by default.
///
/// With one lock over all of title memory each texture refresh waited for
/// every change of mapping anywhere, and each change for the refresh under
/// way. While the world streams in the title changes mappings 650-1,100
/// times a frame, many a page at a time (`XMemMapPhysicalPagesScatter`
/// maps each page on its own). With the one lock the refreshes waited 203
/// ms of an 801 ms frame for title memory to hold still; holding only the
/// bytes touched, 0 ms of a 486 ms frame (medians, a pair of runs).
pub(crate) fn by_range() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MAPPING_RANGES").is_none_or(|v| v != "0"))
}

/// Reads of title memory in place under way, and changes of its mapping,
/// by the bytes they touch ([`by_range`]).
struct Spans {
    /// To tell them apart.
    next: u64,
    /// Reads under way: number, start and end.
    reads: Vec<(u64, usize, usize)>,
    /// Changes: number, start, end, and whether under way (else waiting for
    /// the reads over its bytes to end; no read begins over them meanwhile,
    /// so that one read after another cannot keep a change waiting).
    changes: Vec<(u64, usize, usize, bool)>,
    /// Threads waiting on [`SPANS_LEFT`].
    waiting: usize,
}

static SPANS: Mutex<Spans> = Mutex::new(Spans {
    next: 0,
    reads: Vec::new(),
    changes: Vec::new(),
    waiting: 0,
});

/// Told when a read or a change ends while a thread waits.
static SPANS_LEFT: std::sync::Condvar = std::sync::Condvar::new();

fn spans() -> std::sync::MutexGuard<'static, Spans> {
    SPANS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits until a read or a change ends.
fn spans_wait(mut s: std::sync::MutexGuard<'static, Spans>) -> std::sync::MutexGuard<'static, Spans> {
    s.waiting += 1;
    let mut s = SPANS_LEFT.wait(s).unwrap_or_else(|e| e.into_inner());
    s.waiting -= 1;
    s
}

/// Whether `[a, b)` and `[c, d)` share a byte.
fn meet(a: usize, b: usize, c: usize, d: usize) -> bool {
    a < d && c < b
}

impl Spans {
    fn read(&mut self, at: usize, end: usize) -> Span {
        self.next += 1;
        self.reads.push((self.next, at, end));
        Span(self.next, false)
    }
}

/// A read's or a change's place in [`SPANS`] (its number, and whether a
/// change), given up when dropped.
struct Span(u64, bool);

impl Drop for Span {
    fn drop(&mut self) {
        let mut s = spans();
        if self.1 {
            s.changes.retain(|c| c.0 != self.0);
        } else if let Some(i) = s.reads.iter().position(|r| r.0 == self.0) {
            s.reads.swap_remove(i);
        }
        if s.waiting > 0 {
            SPANS_LEFT.notify_all();
        }
    }
}

/// What a read or a change of mapping holds: its bytes ([`by_range`]) or
/// the lock over all of title memory.
enum Held<G> {
    All(#[allow(dead_code)] G),
    Bytes(#[allow(dead_code)] Span),
}

/// Kinds of redundant mapping, commit, protection, or GPU-notice work counted
/// on the mapping line and optionally skipped when `VICTORY_MAP_SKIP_SAME=1`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum MapRedundant {
    SamePage = 0,
    UnmapThenMap = 1,
    AlreadyCommitted = 2,
    SameProtect = 3,
    UncoveredNotice = 4,
}

static MAP_REDUNDANT: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub fn title_memory_redundant(kind: MapRedundant, count: u64) {
    if count != 0 {
        MAP_REDUNDANT[kind as usize].fetch_add(count, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn redundant_counts() -> [u64; 5] {
    [0, 1, 2, 3, 4].map(|i| MAP_REDUNDANT[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

pub fn title_memory_redundant_snapshot() -> [u64; 5] {
    [0, 1, 2, 3, 4].map(|i| MAP_REDUNDANT[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// On unless `0`: run 281 with it entered the world at 56 s instead of 93,
/// DirectStorage 138 MB/s instead of 79 while loading, the same frame rate.
fn parse_map_skip_same(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

#[cfg(test)]
thread_local! {
    pub(crate) static MAP_SKIP_SAME_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether redundant mapping, commit, protection, and uncovered GPU-notice
/// work is skipped (`VICTORY_MAP_SKIP_SAME=1`, off by default).
pub fn map_skip_same() -> bool {
    #[cfg(test)]
    if let Some(v) = MAP_SKIP_SAME_IN_TEST.with(std::cell::Cell::get) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_map_skip_same(std::env::var("VICTORY_MAP_SKIP_SAME").ok().as_deref()))
}

static INPLACE_BLOCKS: Bits = Bits::new();
static INPLACE_OVERFLOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn note_inplace(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    if !INPLACE_BLOCKS.set_range(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK)) {
        INPLACE_OVERFLOW.store(true, std::sync::atomic::Ordering::Release);
    }
}

pub(crate) fn inplace_covers(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    INPLACE_OVERFLOW.load(std::sync::atomic::Ordering::Acquire)
        || INPLACE_BLOCKS.any(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK))
}

/// Since the last frame-rate line: changes of title memory's mapping, the
/// microseconds they waited for reads in place, and those they were under
/// way.
pub(crate) static REMAPS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping {
    _held: Held<std::sync::RwLockWriteGuard<'static, ()>>,
    since: std::time::Instant,
    range: std::ops::Range<usize>,
    previous: Vec<crate::inplace::PhysicalSpan>,
}

impl Drop for Remapping {
    fn drop(&mut self) {
        if !self.range.is_empty() && crate::memory::ray_memory() {
            let current = crate::inplace::physical_spans(&self.range);
            crate::inplace::physical_changes(&self.previous, &current, crate::writeback::remapped);
        }
        REMAPS[2].fetch_add(self.since.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory `[at, at + len)`: until what it returns is dropped, no read of
/// those bytes in place is under way and none begins
/// ([`title_memory_reading`]). Taken around the whole change, the unmapping
/// and the mapping again, over all the bytes whose mapping it changes.
pub fn title_memory_remapping(at: usize, len: usize) -> Remapping {
    use std::sync::atomic::Ordering::Relaxed;
    crate::copyback::materialize_range(at, len, crate::copyback::AccessReason::Remapping);
    let started = std::time::Instant::now();
    let end = at.saturating_add(len);
    let range = at..end;
    let held = lock_remapping(std::slice::from_ref(&range));
    let previous = if crate::memory::ray_memory() {
        crate::inplace::physical_spans(&range)
    } else {
        Vec::new()
    };
    REMAPS[0].fetch_add(1, Relaxed);
    REMAPS[1].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Remapping {
        _held: held,
        since: std::time::Instant::now(),
        range,
        previous,
    }
}

fn lock_remapping(ranges: &[std::ops::Range<usize>]) -> Held<std::sync::RwLockWriteGuard<'static, ()>> {
    if by_range() {
        let mut s = spans();
        s.next += 1;
        let id = s.next;
        s.changes.extend(ranges.iter().map(|r| (id, r.start, r.end, false)));
        let hits = |start, end| ranges.iter().any(|r| meet(start, end, r.start, r.end));
        while s.reads.iter().any(|r| hits(r.1, r.2))
            || s.changes.iter().any(|c| c.3 && hits(c.1, c.2))
        {
            s = spans_wait(s);
        }
        for c in s.changes.iter_mut().filter(|c| c.0 == id) {
            c.3 = true;
        }
        Held::Bytes(Span(id, true))
    } else {
        Held::All(MAPPING.write().unwrap_or_else(|e| e.into_inner()))
    }
}

/// Hold the remapping barrier for disjoint ranges together. Materialize and
/// report only the bytes in those ranges, even when they are far apart.
pub fn title_memory_remapping_ranges(ranges: &[(usize, usize)]) -> impl Drop + use<> {
    use std::sync::atomic::Ordering::Relaxed;

    struct Ranges {
        _held: Held<std::sync::RwLockWriteGuard<'static, ()>>,
        since: std::time::Instant,
        previous: Vec<(std::ops::Range<usize>, Vec<crate::inplace::PhysicalSpan>)>,
    }

    impl Drop for Ranges {
        fn drop(&mut self) {
            for (range, previous) in &self.previous {
                let current = crate::inplace::physical_spans(range);
                crate::inplace::physical_changes(previous, &current, crate::writeback::remapped);
            }
            REMAPS[2].fetch_add(self.since.elapsed().as_micros() as u64, Relaxed);
        }
    }

    for &(at, len) in ranges {
        crate::copyback::materialize_range(at, len, crate::copyback::AccessReason::Remapping);
    }
    let started = std::time::Instant::now();
    let ranges: Vec<_> = ranges.iter().map(|&(at, len)| at..at.saturating_add(len)).collect();
    let held = lock_remapping(&ranges);
    let previous = if crate::memory::ray_memory() {
        ranges.into_iter().map(|r| {
            let previous = crate::inplace::physical_spans(&r);
            (r, previous)
        }).collect()
    } else {
        Vec::new()
    };
    REMAPS[0].fetch_add(1, Relaxed);
    REMAPS[1].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Ranges {
        _held: held,
        since: std::time::Instant::now(),
        previous,
    }
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] Held<std::sync::RwLockReadGuard<'static, ()>>);

/// For reading title memory `[at, at + len)` in place: until what it
/// returns is dropped, the runtime changes no mapping of those bytes, so
/// memory found mapped stays mapped. Not to be taken twice by one thread,
/// nor held across anything that maps title memory.
pub fn title_memory_reading(at: usize, len: usize) -> Reading {
    crate::vram_pages::ensure_cpu(at, len);
    if !by_range() {
        return Reading(Held::All(MAPPING.read().unwrap_or_else(|e| e.into_inner())));
    }
    let end = at.saturating_add(len);
    let mut s = spans();
    while s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
        s = spans_wait(s);
    }
    Reading(Held::Bytes(s.read(at, end)))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping of those bytes (or waits to), for a caller
/// that has another way to read and would rather not wait.
pub fn title_memory_reading_now(at: usize, len: usize) -> Option<Reading> {
    if !by_range() {
        return match MAPPING.try_read() {
            Ok(guard) => Some(Reading(Held::All(guard))),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(Held::All(e.into_inner()))),
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
    }
    let end = at.saturating_add(len);
    let mut s = spans();
    if s.changes.iter().any(|c| meet(c.1, c.2, at, end)) {
        return None;
    }
    Some(Reading(Held::Bytes(s.read(at, end))))
}

/// The runtime committed title memory `[at, at + len)` for the title
/// (`XMemVirtualAlloc` with a commit): what [`absent_once`] noted about its
/// blocks is forgotten, so the next asking puts the question to Windows
/// again, as every asking did before the notes. With `VICTORY_ABSENT_MS=told`
/// this and [`title_memory_remapped`] are the only ways a block noted
/// uncommitted is asked about again.
pub fn title_memory_committed(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    view_ahead_invalidate_pages(at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    if absent_mode() == 0 {
        return;
    }
    let skip = map_skip_same();
    if notices_shared() || (skip && !port_guard()) {
        // No note there: nothing to forget ([`notices_shared`]).
        let g = guards_shared();
        let notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
        if notes.verified.range(first..last).next().is_none() {
            title_memory_redundant(MapRedundant::UncoveredNotice, 1);
            if notices_shared() {
                crate::refresh_split::alone_spared(By::Runtime as usize);
            }
            return;
        }
    }
    let g = guards_by(By::Runtime);
    let mut notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let noted: Vec<usize> = notes.verified.range(first..last).map(|(&block, _)| block).collect();
    if noted.is_empty() {
        title_memory_redundant(MapRedundant::UncoveredNotice, 1);
        return;
    }
    for block in noted {
        notes.verified.remove(&block);
        forget_hole(&mut notes, block);
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    title_memory_remapped_with(at, len, false);
}

/// The runtime installed the new view before reporting the mapping change.
pub fn title_memory_mapped(at: usize, len: usize) {
    title_memory_remapped_with(at, len, true);
}

/// Windows' calls the runtime makes to change what title memory shows.
#[derive(Clone, Copy)]
pub enum MapCall {
    /// A view taken away (`UnmapViewOfFile2`).
    Unmap = 0,
    /// A placeholder split to size (`VirtualFree`).
    Split = 1,
    /// Placeholders joined (`VirtualFree`).
    Join = 2,
    /// A placeholder looked up (`VirtualQueryEx`).
    Query = 3,
    /// A view mapped (`MapViewOfFile3`).
    View = 4,
    /// Section pages committed (`VirtualAlloc`).
    Commit = 5,
}

/// Since the last frame line, for each [`MapCall`]: the calls, their
/// microseconds, and the bytes they covered.
pub(crate) static MAP_CALLS: [[std::sync::atomic::AtomicU64; 3]; 6] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 6];

/// A Windows call of `kind` over `bytes`, begun at `began`, has returned.
pub fn title_memory_call(kind: MapCall, bytes: usize, began: std::time::Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    let calls = &MAP_CALLS[kind as usize];
    calls[0].fetch_add(1, Relaxed);
    calls[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    calls[2].fetch_add(bytes as u64, Relaxed);
}

/// Microseconds of our own notes about mapping changes since the last frame
/// line: the textures placed there, the in-place views, and the guards and
/// the rest. What the changes spend beyond them is Windows' calls.
pub(crate) static REMAP_NOTES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn title_memory_remapped_with(at: usize, len: usize, ready: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    crate::vram_pages::note_unmapped(at, len);
    let began = std::time::Instant::now();
    struct Rest(std::time::Instant, u64);
    impl Drop for Rest {
        fn drop(&mut self) {
            let all = self.0.elapsed().as_micros() as u64;
            REMAP_NOTES[2].fetch_add(all.saturating_sub(self.1), Relaxed);
        }
    }
    let mut rest = Rest(began, 0);
    view_ahead_invalidate_with_aliases(at, len);
    let skip = map_skip_same();
    let has_texture = crate::descriptor::host::covers(at, len);
    if !skip || has_texture {
        // A placed texture there arrives, goes or changes with no descriptor
        // written.
        let t = std::time::Instant::now();
        crate::descriptor::host::remapped_with(at, len, ready);
        let us = t.elapsed().as_micros() as u64;
        REMAP_NOTES[0].fetch_add(us, Relaxed);
        rest.1 += us;
    }
    // The views the runtime told us of there are no longer what it shows.
    let t = std::time::Instant::now();
    crate::inplace::views_gone(at, len);
    let has_copy = crate::inplace::has_copy(at, len);
    if !skip || has_copy {
        // And nothing stays in place over it.
        crate::inplace::title_memory_freeing(at, len);
    }
    let us = t.elapsed().as_micros() as u64;
    REMAP_NOTES[1].fetch_add(us, Relaxed);
    rest.1 += us;
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    let had_views = VIEWS.any(range.start, range.end);
    if had_views {
        forget_views(range.start, range.end);
    }
    let has_copyback = crate::copyback::range_has_guarded_pages(at, len);
    if notices_shared() || (skip && !port_guard()) {
        // Nothing guarded, aliased or noted absent there: nothing to change
        // ([`notices_shared`]).
        let g = guards_shared();
        if !g.absent.any(range.clone()) && !g.protected.any(range.clone()) && !g.aliased.any(range.clone()) {
            if !has_texture && !has_copy && !had_views && !has_copyback {
                title_memory_redundant(MapRedundant::UncoveredNotice, 1);
            }
            if notices_shared() {
                crate::refresh_split::alone_spared(By::Runtime as usize);
            }
            return;
        }
    }
    let g = guards_by(By::Runtime);
    let absent: Vec<usize> = g.absent.range(range.clone()).collect();
    let blocks: Vec<usize> = g.protected.range(range.clone()).collect();
    let aliased: Vec<usize> = g.aliased.range(range).collect();
    if absent.is_empty()
        && blocks.is_empty()
        && aliased.is_empty()
        && !has_texture
        && !has_copy
        && !had_views
        && !has_copyback
    {
        title_memory_redundant(MapRedundant::UncoveredNotice, 1);
    }
    if !absent.is_empty() {
        let mut notes = g.notes.lock().unwrap_or_else(|e| e.into_inner());
        for block in absent {
            g.absent.remove(&block);
            notes.verified.remove(&block);
            forget_hole(&mut notes, block);
        }
    }
    for block in blocks {
        let _claims = fault_aside().then(|| claim_blocks(&[block]));
        g.protected.remove(&block);
        g.clean.remove(&block);
        if fault_aside() {
            bump_open_epoch(block);
        }
        // What it shows is new ([`PUBLISHED`]).
        PUBLISHED.clear(block);
    }
    for block in aliased {
        let _claims = fault_aside().then(|| claim_blocks(&[block]));
        g.aliased.remove(&block);
    }
}

pub(crate) fn install_veh() {
    install();
}

/// For the line of a texture found changed with nothing to tell of it: what
/// title memory `[at, at + len)` is now, to say which writer went unseen.
/// Its 64 KiB blocks: how many, how many guarded, opened (written) since
/// they were guarded, shown at other addresses too, holding pages the GPU's
/// copies keep guarded; and whether it is view memory (physical pages) or
/// memory the kernel's write watch sees.
pub(crate) fn texture_change_note(at: usize, len: usize) -> String {
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let blocks = last - first;
    let count = |set: &Blocks| (first..last).filter(|b| set.contains(b)).count();
    let guarded = count(&PROTECTED);
    let clean = count(&CLEAN);
    let aliased = count(&ALIASED);
    let gpu_guarded = (first..last).filter(|&b| crate::copyback::block_has_guarded_pages(b)).count();
    let watched = with_kernel_buffer(|found| {
        kernel_query_into(found, at / PAGE, at.saturating_add(len).div_ceil(PAGE), false).map(<[usize]>::len)
    });
    format!(
        "{blocks} blocks: {guarded} guarded ({clean} clean), {aliased} shown elsewhere too, {gpu_guarded} with pages the GPU's copies guard; \
         view memory {}, kernel write watch {}",
        known_view_at(at),
        match watched {
            Some(n) => format!("sees it ({n} pages written now)"),
            None => "does not see it".to_string(),
        }
    )
}

/// The runtime's way to show Windows the title's views it recorded and has
/// not shown yet (`victory_hle` `xmem::realize_range`): asked before a
/// kernel call or a protection on title memory, which Windows refuses on an
/// address that holds nothing.
static REALIZER: std::sync::OnceLock<fn(usize, usize) -> bool> = std::sync::OnceLock::new();

/// Sets [`REALIZER`], once.
pub fn set_title_memory_realizer(realize: fn(usize, usize) -> bool) {
    let _ = REALIZER.set(realize);
}

/// Shows Windows whatever the title mapped in `[at, at + len)` and the
/// runtime has not shown yet.
pub(crate) fn realize(at: usize, len: usize) {
    if let Some(realize) = REALIZER.get() {
        realize(at, len);
    }
}

/// The runtime showed Windows a view it had recorded earlier at `[at, at +
/// len)`: a texture placed there and looked at before saw nothing.
pub fn title_memory_shown(at: usize, len: usize) {
    crate::descriptor::host::remapped_with(at, len, true);
}

/// Since the start: textures' memory told written at another address than
/// the one written, which shows the same physical pages.
pub(crate) static ALIAS_TEXTURE_NOTICES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The bytes of title memory `[at, at + len)` were written: where its 64 KiB
/// blocks show physical pages that other addresses show too, the same bytes
/// changed there, and a placed texture there changed with no descriptor
/// written. `tell` (the notice the write's own address got) is called for
/// each such range under a texture. Run 284: of 238 textures found changed
/// late, 125 lay in memory guarded and clean whose pages the title had
/// written through another address (54 of them found 60 frames late or
/// more: 176 and 576); a write by the kernel or by our copies back told
/// only the address written.
pub(crate) fn tell_aliases(at: usize, len: usize, tell: impl Fn(usize, usize)) {
    tell_ranges(&alias_ranges(at, len), tell);
}

/// For [`tell_aliases`]: the ranges at other addresses showing the bytes of
/// `[at, at + len)`, under a texture or not. To be taken before the write's
/// guards are opened, which forgets which blocks are shown elsewhere.
pub(crate) fn alias_ranges(at: usize, len: usize) -> Vec<(usize, usize)> {
    let end = at.saturating_add(len);
    let (first, last) = (at / BLOCK, end.div_ceil(BLOCK));
    if len == 0 || !ALIASED.any(first..last) {
        return Vec::new();
    }
    let mut others = Vec::new();
    for block in ALIASED.range(first..last) {
        let from = (block * BLOCK).max(at);
        let to = ((block + 1) * BLOCK).min(end);
        for alias in crate::inplace::pages_of(block * BLOCK) {
            let alias = alias / BLOCK * BLOCK;
            if alias != block * BLOCK {
                others.push((alias + (from - block * BLOCK), to - from));
            }
        }
    }
    others.sort_unstable();
    others.dedup();
    others
}

/// Calls `tell` for each of `ranges` ([`alias_ranges`]) under a texture.
pub(crate) fn tell_ranges(ranges: &[(usize, usize)], tell: impl Fn(usize, usize)) {
    use std::sync::atomic::Ordering::Relaxed;
    for &(alias, bytes) in ranges {
        if crate::descriptor::host::covers(alias, bytes) {
            tell(alias, bytes);
            ALIAS_TEXTURE_NOTICES.fetch_add(1, Relaxed);
        }
    }
}

/// Since the start: guarded 64 KiB blocks under placed textures that a
/// write fault of the title opened, each told to the texture pass.
pub(crate) static FAULT_TEXTURE_NOTICES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A write fault opened the guarded block at `at`. A placed texture whose
/// memory lies there (or at another address showing the same pages) changed
/// with no descriptor written and nothing mapped: the texture pass is told,
/// as for a DirectStorage write ([`crate::descriptor::host::page_written`]),
/// so the slot is uploaded again in a couple of frames instead of when a
/// look at its bytes happens to find the change (4 to 400 frames on).
/// The block stays open until the upload guards it again, so this is once
/// per block and upload. Locks one mutex and calls nothing.
fn fault_tells_textures(at: usize, aliases: &[(usize, usize)]) {
    use std::sync::atomic::Ordering::Relaxed;
    let start = at / BLOCK * BLOCK;
    if crate::descriptor::host::covers(start, BLOCK) {
        crate::descriptor::host::page_written(start, BLOCK);
        FAULT_TEXTURE_NOTICES.fetch_add(1, Relaxed);
    }
    tell_ranges(aliases, crate::descriptor::host::page_written);
}

/// For [`fault_tells_textures`]: the other addresses of the block at `at`,
/// taken before the fault opens it (opening forgets them).
fn fault_aliases(at: usize) -> Vec<(usize, usize)> {
    let start = at / BLOCK * BLOCK;
    if ALIASED.contains(&(at / BLOCK)) { alias_ranges(start, BLOCK) } else { Vec::new() }
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let is_write = r.ExceptionInformation[0] == WRITE;
        let at = r.ExceptionInformation[1];
        // One relaxed load when no video-memory page is guarded. Ahead of
        // copy-back so a layer page is not treated as one of those.
        if crate::vram_pages::faults_armed() && crate::vram_pages::on_fault(at, is_write) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if crate::copyback::on_page_fault(at, is_write) {
            if is_write {
                let aliases = fault_aliases(at);
                if matches!(handle_write_fault(at), FaultResult::Opened) {
                    fault_tells_textures(at, &aliases);
                }
            }
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if !is_write {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // With `VICTORY_TITLE_WRITE=1`: the store is done at our own view
        // of the page, the block stays guarded and is told as written.
        if PROTECTED.any(at / BLOCK..at / BLOCK + 1)
            // SAFETY: the context the system passes, to go on from.
            && crate::titlewrite::store(unsafe { &mut *(*info).ContextRecord }, at)
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Checked while holding the guards' lock and block claim so another
        // thread cannot re-protect between open returning false and `writable`.
        let aliases = fault_aliases(at);
        match handle_write_fault(at) {
            FaultResult::Opened => {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                fault_tells_textures(at, &aliases);
                EXCEPTION_CONTINUE_EXECUTION
            }
            FaultResult::AlreadyWritable => EXCEPTION_CONTINUE_EXECUTION,
            FaultResult::NotOurs => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // Switches are read here, not first in the handler (reading the
    // environment allocates).
    light_kept();
    port_guard();
    fault_aside();
    crate::titlewrite::read_switch();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        let (_, before) = writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(after, [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(again, [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        forget_written(p, 4 * PAGE);
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, 2 * BLOCK);
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_remapped(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// With a note kept ([`absent_once`]): a block Windows said is
    /// uncommitted is not asked about again until the note is old, so what
    /// appears there without a word is seen that much later; what the
    /// runtime tells of is seen at once; and with no note kept (`keep` 0)
    /// everything is seen at the next asking, as before.
    #[test]
    fn a_block_noted_uncommitted_is_asked_about_again_only_when_its_note_is_old() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of four blocks and a pagefile
        // section of four, as the runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                4 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (4 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let (from, to) = (p, p + 4 * BLOCK);
        const KEEP: u64 = 100;
        let first = map(0);
        let all: Vec<usize> = (0..4).flat_map(pages).collect();
        assert_eq!(guard_at(from, to, 1_000, KEEP), Some(all), "the first asking takes every block");
        assert_eq!(guard_at(from, to, 1_000, KEEP), Some(Vec::new()), "blocks 1 to 3 are noted uncommitted");
        // Mapped without a word to the guards.
        let second = map(1);
        assert_eq!(guard_at(from, to, 1_050, KEEP), Some(Vec::new()), "the note is 50 ms old: Windows is not asked");
        assert_eq!(guard_at(from, to, 1_100, KEEP), Some(pages(1).collect()), "the note is old: the block is found");
        assert_eq!(guard_at(from, to, 1_100, KEEP), Some(Vec::new()));
        // Mapped and told, as the runtime does: seen at once, note or not.
        let third = map(2);
        title_memory_remapped(p + 2 * BLOCK, BLOCK);
        assert_eq!(guard_at(from, to, 1_101, KEEP), Some(pages(2).collect()));
        // No note kept: a block mapped without a word is found at the next
        // asking, though its note is one millisecond old.
        let fourth = map(3);
        assert_eq!(guard_at(from, to, 1_101, 0), Some(pages(3).collect()));
        assert_eq!(guard_at(from, to, 1_101, KEEP), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            for view in [first, second, third, fourth] {
                UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
            }
            for block in 0..4 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 4 * BLOCK);
        forget_written(p, 4 * BLOCK);
    }

    /// `VICTORY_ABSENT_FRAME=1`: a hole is asked of Windows once a frame
    /// (the frame is the clock, a note lives for its frame); a view all
    /// clean or such holes is answered under the shared lock, even while
    /// another holds it; what appears without a word is seen in the next
    /// frame, what the runtime tells of at once, and a write is never
    /// missed.
    #[test]
    fn holes_are_asked_of_windows_once_a_frame() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        assert!(!absent_frame_from(None));
        assert!(!absent_frame_from(Some("0")));
        assert!(!absent_frame_from(Some("")));
        assert!(absent_frame_from(Some(" 1")));
        let _turn = light_turn();
        // SAFETY: a fresh placeholder of four blocks and a pagefile
        // section of four, as the runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                4 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (4 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let (from, to) = (p, p + 4 * BLOCK);
        let (b0, b4) = (p / BLOCK, p / BLOCK + 4);
        ABSENT_FRAME_IN_TEST.set(true);
        let first = map(0);
        let all: Vec<usize> = (0..4).flat_map(pages).collect();
        assert_eq!(guard_at(from, to, 5, 1), Some(all), "the first asking takes every block");
        assert!(!clean_or_noted(&guards_shared(), b0, b4, 5, 1), "holes found absent, not asked of Windows yet");
        assert_eq!(guard_at(from, to, 5, 1), Some(Vec::new()), "blocks 1 to 3 asked of Windows and noted");
        assert!(clean_or_noted(&guards_shared(), b0, b4, 5, 1), "block 0 clean, 1 to 3 noted this frame");
        assert!(!clean_or_noted(&guards_shared(), b0, b4, 6, 1), "the notes are of frame 5");
        assert!(!clean_or_noted(&guards_shared(), b0, b4, 5, 0), "no note kept without a clock");
        // Answered under the shared lock.
        SHARED_LOOKS_IN_TEST.set(true);
        let alone = ALONE_IN_TEST.get();
        assert_eq!(guard_at(from, to, 5, 1), Some(Vec::new()));
        assert_eq!(ALONE_IN_TEST.get(), alone, "a clean view with noted holes took the guards' lock alone");
        SHARED_LOOKS_IN_TEST.set(false);
        // Mapped without a word to the guards: seen in the next frame.
        let second = map(1);
        assert_eq!(guard_at(from, to, 5, 1), Some(Vec::new()), "noted this frame: Windows is not asked");
        assert_eq!(guard_at(from, to, 6, 1), Some(pages(1).collect()), "a new frame: the block is found");
        assert_eq!(guard_at(from, to, 6, 1), Some(Vec::new()));
        // Mapped and told, as the runtime does: seen at once.
        let third = map(2);
        title_memory_remapped(p + 2 * BLOCK, BLOCK);
        assert!(!clean_or_noted(&guards_shared(), b0, b4, 6, 1), "a block told of is neither clean nor noted");
        assert_eq!(guard_at(from, to, 6, 1), Some(pages(2).collect()));
        // A write through block 0 is seen in the same frame.
        // SAFETY: block 0 is mapped read-write by us (guarded: the fault opens it).
        unsafe { (p as *mut u8).write_volatile(7) };
        assert!(!clean_or_noted(&guards_shared(), b0, b4, 6, 1), "a written block is not clean");
        assert_eq!(guard_at(from, to, 6, 1), Some(pages(0).collect()));
        assert_eq!(guard_at(from, to, 6, 1), Some(Vec::new()));
        ABSENT_FRAME_IN_TEST.set(false);
        // SAFETY: our views and placeholder.
        unsafe {
            for view in [first, second, third] {
                UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
            }
            for block in 0..4 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 4 * BLOCK);
        forget_written(p, 4 * BLOCK);
    }

    /// `VICTORY_HOLES_UNLOCKED=1`: holes whose notes are of an earlier
    /// frame are asked of Windows with no lock and the asking answered
    /// under the shared lock while they are still holes; a hole filled
    /// without a word, a block told of and a write still go to the lock
    /// alone and are found as before.
    #[test]
    fn stale_holes_are_asked_with_no_lock() {
        check_unlocked_holes(false);
    }

    #[test]
    fn fast_guard_answers_keep_hole_rechecks_and_see_writes() {
        check_unlocked_holes(true);
    }

    fn check_unlocked_holes(fast: bool) {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let _turn = light_turn();
        // SAFETY: a fresh placeholder of four blocks and a pagefile
        // section of four, as the runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                4 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (4 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let (from, to) = (p, p + 4 * BLOCK);
        let (b0, b4) = (p / BLOCK, p / BLOCK + 4);
        ABSENT_FRAME_IN_TEST.set(true);
        HOLES_UNLOCKED_IN_TEST.set(true);
        SHARED_LOOKS_IN_TEST.set(true);
        GUARD_ANSWER_FAST_IN_TEST.set(Some(fast));
        let first = map(0);
        let all: Vec<usize> = (0..4).flat_map(pages).collect();
        assert_eq!(guard_at(from, to, 5, 1), Some(all), "the first asking takes every block");
        // Holes found absent and not asked yet: asked with no lock, noted.
        let alone = ALONE_IN_TEST.get();
        assert_eq!(guard_at(from, to, 5, 1), Some(Vec::new()));
        assert_eq!(ALONE_IN_TEST.get(), alone, "holes still holes took the guards' lock alone");
        assert!(clean_or_noted(&guards_shared(), b0, b4, 5, 1), "the holes are noted for frame 5");
        // A new frame: asked again, still with no lock, noted for it.
        assert_eq!(guard_at(from, to, 6, 1), Some(Vec::new()));
        assert_eq!(ALONE_IN_TEST.get(), alone, "a new frame's questions took the guards' lock alone");
        assert!(clean_or_noted(&guards_shared(), b0, b4, 6, 1));
        // Mapped without a word: the next frame's question finds it, the
        // lock alone takes it.
        let second = map(1);
        assert_eq!(guard_at(from, to, 6, 1), Some(Vec::new()), "noted this frame: Windows is not asked");
        assert_eq!(guard_at(from, to, 7, 1), Some(pages(1).collect()), "a new frame: the filled hole is found");
        assert!(ALONE_IN_TEST.get() > alone, "a filled hole goes to the lock alone");
        assert_eq!(guard_at(from, to, 7, 1), Some(Vec::new()));
        // Mapped and told: seen at once.
        let third = map(2);
        title_memory_remapped(p + 2 * BLOCK, BLOCK);
        assert_eq!(guard_at(from, to, 7, 1), Some(pages(2).collect()));
        // A write through block 0 in the same frame, and one in the next
        // frame while hole 3's note is stale: never missed.
        // SAFETY: block 0 is mapped read-write by us (guarded: the fault opens it).
        unsafe { (p as *mut u8).write_volatile(7) };
        assert_eq!(guard_at(from, to, 7, 1), Some(pages(0).collect()));
        // SAFETY: as above.
        unsafe { ((p + BLOCK) as *mut u8).write_volatile(9) };
        assert_eq!(guard_at(from, to, 8, 1), Some(pages(1).collect()));
        let alone = ALONE_IN_TEST.get();
        assert_eq!(guard_at(from, to, 9, 1), Some(Vec::new()));
        assert_eq!(ALONE_IN_TEST.get(), alone);
        SHARED_LOOKS_IN_TEST.set(false);
        HOLES_UNLOCKED_IN_TEST.set(false);
        ABSENT_FRAME_IN_TEST.set(false);
        GUARD_ANSWER_FAST_IN_TEST.set(None);
        // SAFETY: our views and placeholder.
        unsafe {
            for view in [first, second, third] {
                UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
            }
            for block in 0..4 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 4 * BLOCK);
        forget_written(p, 4 * BLOCK);
    }

    /// `VICTORY_PUBLISH_SHARED=1`: publishing takes the guards' lock
    /// shared (it goes on beside another holder) and still sets the bit of
    /// a clean block it was told is written; with nothing written and no
    /// holes it takes no lock at all.
    #[test]
    fn publishing_goes_on_under_the_shared_lock() {
        let _turn = light_turn();
        let (section, one, two) = two_views(BLOCK);
        guard(one, one + BLOCK).expect("a view");
        // SAFETY: this alias is valid and kept live by `section`.
        unsafe { (two as *mut u8).write_volatile(1) };
        let written = guard(one, one + BLOCK).expect("a view");
        assert!(!written.is_empty());
        PUBLISH_SHARED_IN_TEST.set(true);
        let alone = ALONE_IN_TEST.get();
        publish(&JOURNAL.read().unwrap_or_else(|e| e.into_inner()), &written, one, one + BLOCK, false);
        assert_eq!(ALONE_IN_TEST.get(), alone, "publishing took the guards' lock alone");
        assert!(known(one, one + BLOCK), "the clean block got its bit");
        let shared = SHARED_IN_TEST.get();
        publish(&JOURNAL.read().unwrap_or_else(|e| e.into_inner()), &[], one, one + BLOCK, false);
        assert_eq!((ALONE_IN_TEST.get(), SHARED_IN_TEST.get()), (alone, shared), "nothing to publish took the guards' lock");
        PUBLISH_SHARED_IN_TEST.set(false);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    pub(crate) fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    pub(crate) fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            forget_written(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// Removes freed test addresses from the global journal so Windows
    /// reusing the virtual address in a later test does not see stale writes.
    pub(crate) fn forget_written(at: usize, bytes: usize) {
        let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
        for page in at / PAGE..at.saturating_add(bytes).div_ceil(PAGE) {
            j.notes.shard_mut(page).written.remove(&page);
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn landing_beside_guarded_aliases_publishes_after_the_write() {
        let (section, first, second) = two_views(BLOCK);
        crate::inplace::title_memory_section(section, BLOCK as u64, true);
        assert!(guard(first, first + BLOCK).is_some());
        assert!(!writable(first));
        let changing = title_memory_remapping(first, BLOCK);
        assert!(crate::inplace::with_landing_view(first, 4, false, |_| Some(())).is_none());
        let ((), aliases) = crate::inplace::with_landing_view(first, 4, true, |view| {
            let bytes = [3, 5, 7, 9];
            crate::plaincopy::copy_landing(view as *mut u8, bytes.as_ptr(), bytes.len()).then_some(())
        })
        .expect("the recorded view is still mapped");
        drop(changing);
        assert!(aliases.contains(&(second / BLOCK)));
        let (_, tick) = landed_beside(first / BLOCK, &aliases);
        for address in [first, second] {
            let mut bytes = [0; 4];
            assert!(crate::host::read_raw(address as *const u8, &mut bytes));
            assert_eq!(bytes, [3, 5, 7, 9]);
            assert!(!writable(address));
            let j = journal();
            assert_eq!(j.notes.range(address / PAGE, address / PAGE + 1), [(address / PAGE, tick)]);
        }
        drop_views(section, &[first, second], BLOCK);
        assert!(crate::inplace::with_landing_view(first, 4, true, |_| Some(())).is_none());
    }

    /// What is put in beside a guard is told at every view, once, and the
    /// block stays read-only; until it has had its share.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn what_the_title_puts_in_beside_a_guard_is_told() {
        let (section, one, two) = two_views(BLOCK);
        crate::inplace::title_memory_section(section, BLOCK as u64, true);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert!(guard(view, view + BLOCK).is_some());
            assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
        }
        put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
        let put = |byte: u8| loop {
            // SAFETY: a byte of the section's only page.
            let done = put_beside(one / BLOCK, 1, |delta| unsafe { ((one + 100).wrapping_add(delta) as *mut u8).write(byte) });
            // (Other tests hold changes of mapping.)
            if done != Beside::Cannot {
                return done;
            }
            std::thread::yield_now();
        };
        for round in 1..4 {
            assert_eq!(put(round), Beside::Done);
            // SAFETY: the view the title reads it by.
            assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
            assert!(!writable(one) && !writable(two));
            for view in [two, one] {
                assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]), "round {round}");
                assert_eq!(guard(view, view + BLOCK), Some(Vec::new()), "round {round}");
            }
        }
        for _ in 0..crate::titlewrite::MOST {
            assert_eq!(put(9), Beside::Done);
        }
        assert_eq!(put(9), Beside::Full);
        // A refresh between gives it its share again.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(put(9), Beside::Done);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        // Opened by a fault, it is told by that, and nothing goes beside it.
        // SAFETY: a view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")), Beside::Cannot);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// Stores that fault, and copies, as the title makes them: what is there
    /// after, the block's guard and what the next asking says.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn stores_and_copies_of_the_title_leave_the_guard() {
        use std::sync::atomic::{AtomicU32, Ordering};
        unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: by the caller.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        crate::inplace::title_memory_section(section, SIZE as u64, true);
        let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
        for view in [one, two] {
            assert!(guard(view, view + SIZE).is_some());
            assert_eq!(guard(view, view + SIZE), Some(Vec::new()));
        }
        crate::titlewrite::ON_IN_TEST.set(true);
        let copy = crate::titlewrite::copy_for_test(real as *const () as usize);
        // SAFETY: of that signature.
        let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 = unsafe { std::mem::transmute(copy) };
        // No change of mapping meanwhile but the other tests' moments of it:
        // a store that meets one opens the block, as before.
        let mut kept = 0;
        let quiet = || {
            while title_memory_reading_now(one, SIZE).is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        for round in 1..200u32 {
            quiet();
            // SAFETY (all): words of the view.
            unsafe { ((one + 64) as *mut u32).write_volatile(round) };
            let was = unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
            assert_eq!((was, unsafe { ((one + 64) as *const u32).read_volatile() }), (round, round - 1));
            let bytes = vec![round as u8; 3000 + round as usize];
            // Over the end of the first block.
            assert_eq!(unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize, one + BLOCK - 1000);
            let there = unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
            assert!(there == bytes && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() } != round as u8);
            kept += usize::from(!writable(one) && !writable(two));
            for view in [one, two] {
                assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
                assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
            }
        }
        assert!(kept > 10, "the guard stayed {kept} times");
        // What is there already is not written: nothing to tell.
        for k in 0..10 {
            // SAFETY (all): as above.
            unsafe { ((one + 64) as *mut u32).write_volatile(198) };
            let same = unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
            unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
            assert!(!writable(one) && !writable(two), "{k}");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        // Many stores to a block: it is opened.
        quiet();
        for k in 0..20 {
            unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
        }
        assert!(writable(one));
        crate::titlewrite::ON_IN_TEST.set(false);
        drop_views(section, &[one, two], SIZE);
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_is_guarded_with_it() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        // The bytes did not change: the guarded view stays clean.
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "mapping wrote nothing");
        // A write through the new view faults and is reported at the old one.
        // SAFETY: our mapped view.
        unsafe { ((other + BLOCK + 8) as *mut u64).write_volatile(0x0bad_cafe) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(unsafe { ((guarded + BLOCK + 8) as *const u64).read_volatile() }, 0x0bad_cafe);
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    #[test]
    fn fast_guard_answers_find_sparse_runs_across_bitset_words() {
        let _turn = light_turn();
        const SIZE: usize = 134 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let first = one / PAGE;
        let boundary = (first + 2).next_multiple_of(64) - first;
        let dirty = [0, boundary - 1, boundary, boundary + 3, 133];
        // Cut through the end pages. Guarding must still account for them.
        let (from, to) = (one + 8, one + SIZE - 8);
        SHARED_LOOKS_IN_TEST.set(true);
        for fast in [false, true] {
            GUARD_ANSWER_FAST_IN_TEST.set(Some(fast));
            guard(from, to).expect("a view");
            for block in dirty {
                // SAFETY: the second view aliases the guarded pages and its
                // write faults open both views.
                unsafe { ((two + block * BLOCK + 8) as *mut u8).write_volatile(1) };
            }
            let expected = dirty.map(|block| first + block).to_vec();
            assert_eq!(guard(from, to), Some(expected));
            let alone = ALONE_IN_TEST.get();
            assert_eq!(guard(from, to), Some(Vec::new()));
            if fast {
                assert_eq!(ALONE_IN_TEST.get(), alone);
            }
        }
        GUARD_ANSWER_FAST_IN_TEST.set(None);
        SHARED_LOOKS_IN_TEST.set(false);
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    /// The tests of the light refresh take turns: they read its counts,
    /// which no other test moves (the switch is not set in tests, so
    /// [`writes`] itself keeps no bits and asks none).
    fn light_turn() -> std::sync::MutexGuard<'static, ()> {
        static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Askings answered by the bits, and askings that went to the guards.
    fn light_counts() -> [u64; 2] {
        [0, 1].map(|i| LIGHT_ASKS[i].load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Whether `[start, end)` is known by its bits.
    fn known(start: usize, end: usize) -> bool {
        published(&JOURNAL.read().unwrap_or_else(|e| e.into_inner()), start, end)
    }

    /// The pages of an answer of [`writes`] written after the asking `since`.
    fn since(since: u64, written: Vec<(usize, u64)>) -> Vec<usize> {
        written.into_iter().filter(|w| w.1 > since).map(|w| w.0).collect()
    }

    #[test]
    fn single_watch_keeps_the_source_of_guarded_views_and_kernel_pages() {
        let _turn = light_turn();
        let (section, one, two) = two_views(BLOCK);
        let first = writes_by_source(one, one + BLOCK, true, 2).expect("a view");
        assert!(first.guarded);
        let second = writes_by_source(one, one + BLOCK, true, 2).expect("published guard bits");
        assert!(second.guarded);
        assert!(since(first.pages.0, second.pages.1).is_empty());
        // SAFETY: this alias is valid and kept live by `section`.
        unsafe { (two as *mut u8).write_volatile(1) };
        let third = writes_by_source(one, one + BLOCK, true, 2).expect("the opened view");
        assert!(third.guarded);
        assert_eq!(since(second.pages.0, third.pages.1), [one / PAGE]);
        drop_views(section, &[one, two], BLOCK);

        // SAFETY: private write-watched allocation, released below.
        unsafe {
            let memory = VirtualAlloc(
                std::ptr::null_mut(), BLOCK, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE,
            );
            assert!(!memory.is_null());
            let at = memory as usize;
            let answer = writes_by_source(at, at + BLOCK, true, 2).expect("kernel write watch");
            VirtualFree(memory, 0, MEM_RELEASE);
            assert!(!answer.guarded);
        }
    }

    /// `VICTORY_TEXTURE_VIEW_GUARDS`: a view the guards hold is known as
    /// one (the write watch, which it then skips, would refuse it), the
    /// guards alone still report a write through another view, and
    /// write-watched memory is never taken for a view.
    #[test]
    fn a_view_the_guards_hold_is_known_and_the_guards_alone_answer_for_it() {
        let _turn = light_turn();
        let (section, one, two) = two_views(BLOCK);
        assert!(writes(one, one + BLOCK, false).is_none(), "the write watch cannot answer for a view");
        let (before, _) = writes(one, one + BLOCK, true).expect("the guards");
        assert!(known_view_at(one));
        // SAFETY: this alias is valid and kept live by `section`.
        unsafe { (two as *mut u8).write_volatile(1) };
        let (after, pages) = writes(one, one + BLOCK, true).expect("the guards");
        assert!(after > before);
        assert_eq!(since(before, pages), [one / PAGE]);
        drop_views(section, &[one, two], BLOCK);

        // SAFETY: private write-watched allocation, released below.
        unsafe {
            let memory = VirtualAlloc(
                std::ptr::null_mut(), BLOCK, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE,
            );
            assert!(!memory.is_null());
            let at = memory as usize;
            assert!(writes(at, at + BLOCK, false).is_some());
            let known = known_view_at(at);
            VirtualFree(memory, 0, MEM_RELEASE);
            forget_written(at, BLOCK);
            assert!(!known);
        }
    }

    /// `VICTORY_GUARDS_SHARED_LOOKS`: the looks at the guards' bits go on
    /// beside another holder of the shared lock, and what they and the
    /// guards answer is as before.
    #[test]
    fn looks_at_the_guards_share_their_lock_and_answer_as_before() {
        let _turn = light_turn();
        let (section, one, two) = two_views(BLOCK);
        SHARED_LOOKS_IN_TEST.set(true);
        let (before, _) = writes(one, one + BLOCK, true).expect("the guards");
        // (Counted, not tried beside a held lock: a writer of another test
        // queued between would hold the look back.)
        let looked = std::thread::spawn(move || {
            SHARED_LOOKS_IN_TEST.set(true);
            let alone = ALONE_IN_TEST.get();
            let known = known_view(one);
            (known, ALONE_IN_TEST.get() - alone)
        })
        .join()
        .unwrap();
        assert_eq!(looked, (true, 0), "a look took the guards' lock alone");
        // SAFETY: this alias is valid and kept live by `section`.
        unsafe { (two as *mut u8).write_volatile(1) };
        let (after, pages) = writes(one, one + BLOCK, true).expect("the guards");
        assert_eq!(since(before, pages), [one / PAGE]);
        let (_, again) = writes(one, one + BLOCK, true).expect("the guards");
        assert!(since(after, again).is_empty());
        SHARED_LOOKS_IN_TEST.set(false);
        drop_views(section, &[one, two], BLOCK);
    }

    /// `VICTORY_GUARD_CLEAN_SHARED`: a view whose blocks are all clean is
    /// answered beside another holder of the shared lock, with nothing
    /// written; a write through another view still opens it and is
    /// reported, and the block is guarded again after.
    #[test]
    fn clean_views_are_answered_under_the_shared_lock_and_writes_still_seen() {
        assert!(!guard_clean_shared_from(None));
        assert!(!guard_clean_shared_from(Some("0")));
        assert!(guard_clean_shared_from(Some(" 1")));
        let _turn = light_turn();
        let (section, one, two) = two_views(BLOCK);
        SHARED_LOOKS_IN_TEST.set(true);
        CLEAN_SHARED_IN_TEST.set(true);
        guard(one, one + BLOCK).expect("a view");
        let alone = ALONE_IN_TEST.get();
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "a clean view was found written");
        assert_eq!(ALONE_IN_TEST.get(), alone, "a clean view took the guards' lock alone");
        // SAFETY: this alias is valid and kept live by `section`.
        unsafe { (two as *mut u8).write_volatile(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        CLEAN_SHARED_IN_TEST.set(false);
        SHARED_LOOKS_IN_TEST.set(false);
        drop_views(section, &[one, two], BLOCK);
    }

    #[test]
    fn texture_clean_watch_requires_published_guards_and_no_new_journal_entry() {
        let _turn = light_turn();
        let (section, one, two) = two_views(2 * BLOCK);
        let end = one + 2 * BLOCK;
        assert!(!published_unchanged_since(one, end, 1));
        let first = writes_by_source(one, end, true, 2).unwrap().pages.0;
        assert!(!published_unchanged_since(one, end, 0));
        assert!(published_unchanged_since(one, end, first));
        // SAFETY: the overlapping alias is mapped while `section` is live.
        unsafe { ((two + BLOCK) as *mut u8).write_volatile(1) };
        assert!(!published_unchanged_since(one, end, first));
        let next = writes_by_source(one, end, true, 2).unwrap().pages.0;
        assert!(!published_unchanged_since(one, end, first));
        assert!(published_unchanged_since(one, end, next));
        drop_views(section, &[one, two], 2 * BLOCK);
    }

    /// The asking that makes blocks clean gives them their bits; the next
    /// one is answered by them, and the guards are not asked. A write takes
    /// the written block's bit, through the guarded view or through another
    /// view of the same pages, and the next asking reports it.
    #[test]
    fn a_range_is_known_by_its_bits_until_a_write() {
        let _turn = light_turn();
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |block: usize| (one + block * BLOCK) / PAGE;
        assert!(!known(one, one + SIZE), "nothing asked yet");
        // The first asking takes every block in, read-only and clean.
        let (first, all) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(all, [(pages(0), first), (pages(1), first), (pages(2), first)]);
        assert!(known(one, one + SIZE), "made clean and noted");
        // The second is answered by the bits.
        let before = light_counts();
        let (second, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(second > first);
        assert!(since(first, written).is_empty(), "nothing written");
        assert_eq!(light_counts(), [before[0] + 1, before[1]], "the guards were not asked");
        // A write to the guarded view faults: the handler takes the bit.
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert!(!known(one, one + SIZE));
        assert!(known(one, one + BLOCK) && known(one + 2 * BLOCK, one + SIZE), "the blocks beside it keep theirs");
        let before = light_counts();
        let (third, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(since(second, written), [pages(1)]);
        assert_eq!(light_counts(), [before[0], before[1] + 1], "the guards were asked");
        assert!(known(one, one + SIZE), "guarded again and noted");
        // A write through the other view of the same pages takes it too.
        // SAFETY: the second view, as above.
        unsafe { ((two + 2 * BLOCK + 8) as *mut u8).write_volatile(1) };
        assert!(!known(one + 2 * BLOCK, one + SIZE), "written through another view");
        assert!(known(one, one + 2 * BLOCK));
        let (fourth, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(since(third, written), [pages(2)]);
        // A write of ours that is told of (`writing`) does as well.
        writing(one + 8, 8);
        assert!(!known(one, one + BLOCK));
        let (_, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(since(fourth, written), [pages(0)]);
        assert!(known(one, one + SIZE));
        // What the runtime maps anew is not known.
        title_memory_remapped(one + BLOCK, BLOCK);
        assert!(!known(one + BLOCK, one + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// `VICTORY_LIGHT_REFRESH=alt`: in the phase without, the bits are not
    /// asked, and they are kept: what is written in that phase, asked about
    /// in it or not, is reported by the first asking of the phase with.
    /// With the switch off no bit is ever set.
    #[test]
    fn bits_kept_through_a_phase_that_does_not_ask_them_are_true_in_the_next() {
        let _turn = light_turn();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |block: usize| (one + block * BLOCK) / PAGE;
        // With: taken in, then known by its bits.
        let (first, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(known(one, one + SIZE));
        // Without: the bits are there and are not asked.
        let before = light_counts();
        let (second, written) = writes_as(one, one + SIZE, true, 1).expect("a view");
        assert!(since(first, written).is_empty());
        assert_eq!(light_counts(), [before[0], before[1] + 1], "without: the guards answer");
        // Written in the phase without: the fault takes the bit all the
        // same, and that phase's asking gives it back.
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + 8) as *mut u8).write_volatile(1) };
        assert!(!known(one, one + BLOCK));
        let (third, written) = writes_as(one, one + SIZE, true, 1).expect("a view");
        assert_eq!(since(second, written), [pages(0)]);
        assert!(known(one, one + SIZE));
        // Written again in the phase without, through the other view, and
        // not asked about until the phase with: its first asking goes to
        // the guards and reports it.
        // SAFETY: the second view, as above.
        unsafe { ((two + BLOCK + 8) as *mut u8).write_volatile(1) };
        let before = light_counts();
        let (fourth, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert_eq!(since(third, written), [pages(1)], "a bit from before the phase without was trusted");
        assert_eq!(light_counts(), [before[0], before[1] + 1]);
        let before = light_counts();
        let (fifth, written) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(since(fourth, written).is_empty());
        assert_eq!(light_counts(), [before[0] + 1, before[1]]);
        // The switch off: a write still takes the bit, the asking sets none
        // and counts nothing.
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write_volatile(2) };
        let before = light_counts();
        let (_, written) = writes_as(one, one + SIZE, true, 0).expect("a view");
        assert_eq!(since(fifth, written), [pages(0)]);
        assert_eq!(light_counts(), before);
        assert!(!known(one, one + BLOCK), "off: no bit is set");
        drop_views(section, &[one, two], SIZE);
    }

    /// A range with unmapped blocks is not known by its bits while its
    /// holes are asked about at every asking. Noted for good, a hole that
    /// lies in a placeholder is; then nothing is asked until the runtime
    /// tells of the block, or the look at the holes finds it filled. A
    /// hole in an ordinary reservation is never known by a bit, and its
    /// note grows old.
    #[test]
    fn holes_are_known_by_their_bits_only_when_noted_for_good() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let _turn = light_turn();
        // SAFETY: a fresh placeholder of four blocks and a pagefile
        // section of four, as the runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                4 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (4 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE;
        let (from, to) = (p, p + 4 * BLOCK);
        let first = map(0);
        assert!(placeholder(p / BLOCK + 1) && placeholder(p / BLOCK + 3), "what is left of the placeholder");
        assert!(!placeholder(p / BLOCK), "a view is none");
        // The first asking takes every block; blocks 1 to 3 are unmapped.
        let (one, all) = writes_as(from, to, true, 2).expect("a view");
        assert_eq!(since(one - 1, all), [pages(0), pages(1), pages(2), pages(3)]);
        assert!(known(p, p + BLOCK) && !known(from, to));
        // Their notes are not for good (no switch says so here): each
        // asking goes to the guards, which ask Windows.
        let before = light_counts();
        let (two, written) = writes_as(from, to, true, 2).expect("a view");
        assert!(since(one, written).is_empty());
        assert_eq!(light_counts(), [before[0], before[1] + 1]);
        assert!(!known(from, to), "a hole not noted for good has no bit");
        // Noted for good, as with `VICTORY_ABSENT_MS=told`, and looked at
        // as the asking after the notes does.
        assert_eq!(guard_at(from, to, 1, u64::MAX), Some(Vec::new()));
        publish(&JOURNAL.read().unwrap_or_else(|e| e.into_inner()), &[], from, to, true);
        assert!(known(from, to), "holes in a placeholder, noted for good");
        let before = light_counts();
        let (three, written) = writes_as(from, to, true, 2).expect("a view");
        assert!(since(two, written).is_empty());
        assert_eq!(light_counts(), [before[0] + 1, before[1]], "answered by the bits, holes and all");
        // Mapped without a word: not seen, as with the notes alone ...
        let second = map(1);
        let (four, written) = writes_as(from, to, true, 2).expect("a view");
        assert!(since(three, written).is_empty(), "nothing is asked about a hole known by its bit");
        // ... until the look at the holes comes by (it goes round, and
        // waits its turn while another test changes a mapping).
        for _ in 0..2000 {
            if !known(p + BLOCK, p + 2 * BLOCK) {
                break;
            }
            look_at_holes(usize::MAX);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(!known(p + BLOCK, p + 2 * BLOCK), "found filled");
        assert!(known(p + 2 * BLOCK, to), "the holes beside it are holes still");
        let (five, written) = writes_as(from, to, true, 2).expect("a view");
        assert_eq!(since(four, written), [pages(1)]);
        assert!(known(from, to));
        // Mapped and told, as the runtime does: the bit goes at once.
        let third = map(2);
        title_memory_remapped(p + 2 * BLOCK, BLOCK);
        assert!(!known(p + 2 * BLOCK, p + 3 * BLOCK));
        let (_, written) = writes_as(from, to, true, 2).expect("a view");
        assert_eq!(since(five, written), [pages(2)]);
        // A hole in an ordinary reservation, noted for good all the same:
        // anybody can commit it with no word to us, so it gets no bit.
        // SAFETY: a fresh reservation of one block, released below.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(plain, 0);
        assert!(!placeholder(plain / BLOCK));
        assert_eq!(guard_at(plain, plain + BLOCK, 1, u64::MAX), Some(vec![plain / PAGE]));
        assert_eq!(guard_at(plain, plain + BLOCK, 2, u64::MAX), Some(Vec::new()), "noted");
        publish(&JOURNAL.read().unwrap_or_else(|e| e.into_inner()), &[], plain, plain + BLOCK, true);
        assert!(!known(plain, plain + BLOCK));
        // Nor does its note live for good: committed with no word, it is
        // found when the note is old.
        // SAFETY: the reservation made above.
        let committed = unsafe { VirtualAlloc(plain as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(committed as usize, plain);
        assert_eq!(guard_at(plain, plain + BLOCK, 50, u64::MAX), Some(Vec::new()), "the note is 48 ms old");
        assert_eq!(guard_at(plain, plain + BLOCK, 2 + UNSURE_MS, u64::MAX), Some(vec![plain / PAGE]), "the note is old");
        title_memory_remapped(plain, BLOCK);
        // SAFETY: our views, placeholder and reservation.
        unsafe {
            VirtualFree(plain as *mut _, 0, MEM_RELEASE);
            for view in [first, second, third] {
                UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
            }
            for block in 0..4 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 4 * BLOCK);
        forget_written(p, 4 * BLOCK);
    }

    /// A copy has nothing new to take of a range known by its bits when it
    /// took every page of it after the page's last noted write, and that is
    /// known with nothing asked.
    #[test]
    fn a_copy_that_holds_every_noted_write_has_nothing_new() {
        let _turn = light_turn();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let base = one / PAGE;
        assert!(!nothing_noted(one, one + SIZE, base, &[1, 1]), "never asked about: something would have to be asked");
        let (first, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        let before = light_counts();
        assert!(nothing_noted(one, one + SIZE, base, &[first, first]), "both pages taken at the asking that found them");
        assert_eq!(light_counts(), [before[0] + 1, before[1]]);
        assert!(!nothing_noted(one, one + SIZE, base, &[first, first - 1]), "a page taken before its write was found");
        assert!(!nothing_noted(one, one + SIZE, base, &[first, 0]), "a page never taken");
        assert!(!nothing_noted(one, one + SIZE, base + 1, &[first, first]), "a range the copy's notes do not hold");
        assert!(!nothing_noted(one, one + SIZE, base, &[first]));
        assert!(!nothing_noted(one, one, base, &[first, first]), "no range");
        // Written: the block's bit is gone, and something must be asked.
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert!(!nothing_noted(one, one + SIZE, base, &[first, first]));
        assert!(nothing_noted(one, one + BLOCK, base, &[first, first]), "the block beside it is as it was");
        let (second, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(!nothing_noted(one, one + SIZE, base, &[first, first]), "the journal has the write");
        assert!(nothing_noted(one, one + SIZE, base, &[first, second]));
        drop_views(section, &[one, two], SIZE);
    }

    /// A copy whose refreshes hold its pages only in part never notes them
    /// taken; a range that holds the asked one, taken whole after the
    /// pages' last noted writes, answers for them instead.
    #[test]
    fn a_range_taken_whole_answers_for_pages_held_in_part() {
        let _turn = light_turn();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let base = one / PAGE;
        // Inside both pages, holding neither whole.
        let (from, to) = (one + 0x100, one + BLOCK + 0x200);
        let (first, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(!nothing_noted_ranged(from, to, base, &[0, 0], 0), "never noted taken: asked");
        assert!(nothing_noted_ranged(from, to, base, &[0, 0], first), "the range taken whole after the asking");
        assert_eq!(
            nothing_noted_ranged(from, to, base, &[first, first], 0),
            nothing_noted(from, to, base, &[first, first]),
            "with no range noted, as before"
        );
        // SAFETY: the first view, read-write once the handler has opened it.
        unsafe { ((one + BLOCK + 8) as *mut u8).write_volatile(1) };
        let (second, _) = writes_as(one, one + SIZE, true, 2).expect("a view");
        assert!(second > first);
        assert!(!nothing_noted_ranged(from, to, base, &[0, 0], first), "written after the range was taken");
        assert!(nothing_noted_ranged(from, to, base, &[0, 0], second));
        assert!(nothing_noted_ranged(from, to, base, &[0, second], first), "the later of the page's note and the range's");
        assert!(!nothing_noted_ranged(from, to, base, &[second, 0], first), "the written page's own note is older");
        drop_views(section, &[one, two], SIZE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        static BITS: Bits = Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        BITS.set(1 << 40);
        BITS.clear(1 << 40);
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
    }

    /// Plain-address and physical-page DirectStorage writes open guarded
    /// blocks under the default mode (7) so textures holding those bytes
    /// refresh, while `guards` (1) leaves plain-address writes closed.
    #[test]
    fn page_writes_default_opens_guarded_blocks_for_plain_and_page_writes() {
        assert_eq!(parse_page_writes(None), 7);
        assert_eq!(parse_page_writes(Some("all")), 7);
        assert_eq!(parse_page_writes(Some("guards")), 1);
        assert_eq!(parse_page_writes(Some("1")), 3);
        assert_eq!(parse_page_writes(Some("slots")), 2);
        assert_eq!(parse_page_writes(Some("0")), 0);

        // SAFETY: fresh read-write mapped view of one guard block (`guard` only guards views).
        let (section, p) = unsafe {
            let section = windows_sys::Win32::System::Memory::CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                BLOCK as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = windows_sys::Win32::System::Memory::MapViewOfFile(
                section,
                windows_sys::Win32::System::Memory::FILE_MAP_WRITE,
                0,
                0,
                BLOCK,
            )
            .Value as usize;
            (section, view)
        };
        assert_ne!(p, 0);
        assert_eq!(guard(p, p + BLOCK), Some((p / PAGE..(p + BLOCK) / PAGE).collect()));
        assert_eq!(guard(p, p + BLOCK), Some(Vec::new()));

        // Under `guards` (1), plain-address writes (pages=false) do not open guards.
        title_memory_written_with(p, 256, false, parse_page_writes(Some("guards")));
        assert_eq!(guard(p, p + BLOCK), Some(Vec::new()));

        // Under default / `all` (7), plain-address writes open the block so the next check sees it.
        title_memory_written_with(p, 256, false, parse_page_writes(None));
        assert_eq!(guard(p, p + BLOCK), Some((p / PAGE..(p + BLOCK) / PAGE).collect()));
        assert_eq!(guard(p, p + BLOCK), Some(Vec::new()));

        // Physical-page writes also open guarded blocks under the default mode.
        title_memory_written_with(p, 256, true, parse_page_writes(None));
        assert_eq!(guard(p, p + BLOCK), Some((p / PAGE..(p + BLOCK) / PAGE).collect()));

        title_memory_remapped(p, BLOCK);
        // SAFETY: our mapped view and section handle.
        unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: p as *mut _ },
            );
            windows_sys::Win32::Foundation::CloseHandle(section);
        };
    }

    const PAGE_NOTICE_WORKERS: usize = 20;
    type NoticeRequest = [(usize, usize); 4];

    #[derive(Clone, Copy)]
    enum PageNoticePath {
        Legacy,
        LegacyShared,
        Lean,
    }

    fn send_page_notices(
        queue: &'static crate::descriptor::host::PageWriteRanges,
        requests: &[NoticeRequest; PAGE_NOTICE_WORKERS],
        repeats: usize,
        path: PageNoticePath,
        expected_exclusive: Option<u64>,
    ) -> std::time::Duration {
        use crate::descriptor::host::with_page_write_ranges;
        let shared = matches!(path, PageNoticePath::LegacyShared);
        let lean = matches!(path, PageNoticePath::Lean);
        let ready = std::sync::Barrier::new(PAGE_NOTICE_WORKERS + 1);
        let start = std::sync::Barrier::new(PAGE_NOTICE_WORKERS + 1);
        std::thread::scope(|scope| {
            let (ready, start) = (&ready, &start);
            let workers: Vec<_> = requests.iter().map(|request| {
                scope.spawn(move || with_page_write_ranges(queue, || {
                    MAP_SKIP_SAME_IN_TEST.set(Some(shared));
                    NOTICES_SHARED_IN_TEST.set(shared);
                    ready.wait();
                    start.wait();
                    let alone = ALONE_IN_TEST.get();
                    let read = SHARED_IN_TEST.get();
                    for _ in 0..repeats {
                        if lean {
                            title_pages_written_with(request, parse_page_writes(None));
                        } else {
                            for &(at, len) in request {
                                title_memory_written_with(at, len, true, parse_page_writes(None));
                            }
                        }
                    }
                    if let Some(expected) = expected_exclusive {
                        assert_eq!(ALONE_IN_TEST.get() - alone, expected, "only the first request opens guards");
                        assert_eq!(SHARED_IN_TEST.get() - read, repeats as u64);
                    }
                }))
            }).collect();
            ready.wait();
            let began = std::time::Instant::now();
            start.wait();
            for worker in workers {
                worker.join().unwrap();
            }
            began.elapsed()
        })
    }

    #[test]
    fn lean_page_notices_match_legacy_guards_and_placed_textures() {
        use crate::descriptor::host::{PageWriteRanges, note_texture_span, page_write_texture_state};
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory as mem;
        static QUEUE: PageWriteRanges = PageWriteRanges::new();
        const STRIDE: usize = 6 * BLOCK;
        const SIZE: usize = PAGE_NOTICE_WORKERS * STRIDE;

        struct TestViews {
            section: windows_sys::Win32::Foundation::HANDLE,
            primary: mem::MEMORY_MAPPED_VIEW_ADDRESS,
            alias: mem::MEMORY_MAPPED_VIEW_ADDRESS,
        }
        impl Drop for TestViews {
            fn drop(&mut self) {
                for view in [self.primary, self.alias] {
                    title_memory_remapped(view.Value as usize, SIZE);
                    // SAFETY: this fixture owns the mapped view.
                    unsafe { mem::UnmapViewOfFile(view) };
                }
                // SAFETY: this fixture owns the handle.
                unsafe { CloseHandle(self.section) };
            }
        }

        // SAFETY: two owned views of a fresh committed pagefile section.
        let views = unsafe {
            let section = mem::CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
            assert!(!section.is_null());
            TestViews {
                section,
                primary: mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, SIZE),
                alias: mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, SIZE),
            }
        };
        let primary = views.primary.Value as usize;
        let alias = views.alias.Value as usize;
        assert_ne!(primary, 0);
        assert_ne!(alias, 0);
        crate::inplace::title_memory_view(primary, SIZE, views.section as usize, 0);
        crate::inplace::title_memory_view(alias, SIZE, views.section as usize, 0);

        let requests = std::array::from_fn(|i| {
            let p = primary + i * STRIDE;
            let a = alias + i * STRIDE;
            [(p + 0x2000, 256), (p + BLOCK + 0x1000, 256), (a + 3 * BLOCK - 64, 128), (p + 4 * BLOCK, 256)]
        });
        let mut placed = Vec::new();
        let mut due = Vec::new();
        let waiting = 4;
        let partial = 3;
        for i in 0..PAGE_NOTICE_WORKERS {
            let p = primary + i * STRIDE;
            let a = alias + i * STRIDE;
            let slot = i as u32 * 6;
            for (index, start, end) in [
                (slot, p, p + 0x6000),
                (slot + 1, p + 0x2000, p + 0x8000),
                (slot + 2, p + BLOCK, p + BLOCK + 0x4000),
                (slot + 3, a + 2 * BLOCK, a + 4 * BLOCK),
                (slot + 4, p + 4 * BLOCK, p + 4 * BLOCK + 0x4000),
                (slot + 5, p + 5 * BLOCK, p + 5 * BLOCK + 0x4000),
            ] {
                note_texture_span(start as u64, end as u64);
                placed.push((index, start, end));
            }
            due.extend(slot + 1..=slot + 4);
        }

        let run = |path, expected_exclusive| {
            for i in 0..PAGE_NOTICE_WORKERS {
                for block in [0, 2, 3, 5] {
                    let at = primary + i * STRIDE + block * BLOCK;
                    assert!(guard(at, at + BLOCK).is_some());
                    assert!(!writable(at));
                }
            }
            send_page_notices(&QUEUE, &requests, 8, path, expected_exclusive);
            let protections: Vec<_> = [primary, alias].into_iter().flat_map(|view| {
                (0..PAGE_NOTICE_WORKERS * 6).map(move |block| writable(view + block * BLOCK))
            }).collect();
            let textures = page_write_texture_state(&QUEUE.take(), &placed, waiting, partial);
            (protections, textures)
        };
        let legacy = run(PageNoticePath::Legacy, None);
        let lean = run(PageNoticePath::Lean, Some(1));
        assert_eq!(lean, legacy);
        assert!(lean.0.chunks_exact(6).all(|blocks| blocks == [true, true, true, true, true, false]));
        assert_eq!(lean.1[0], due.iter().map(|&slot| (slot, if slot == waiting { 100 } else { 12 }, 0)).collect::<Vec<_>>());
        assert_eq!(lean.1[1], due.iter().map(|&slot| (slot, 10, 0)).collect::<Vec<_>>());
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn page_notices_per_second() {
        use crate::descriptor::host::{PageWriteRanges, note_texture_span};
        static QUEUE: PageWriteRanges = PageWriteRanges::new();
        const REPEATS: usize = 400;
        const SAMPLES: usize = 7;
        // Four merged ranges belonging to one request, all under textures
        // and no guards. Keep each sample below the legacy queue's limit.
        let requests = std::array::from_fn(|worker| {
            std::array::from_fn(|piece| {
                let at = 0x7f00_0000_0000 + (4 * worker + piece) * BLOCK;
                note_texture_span(at as u64, (at + BLOCK) as u64);
                (at, 4096)
            })
        });
        for (name, path) in [
            ("legacy", PageNoticePath::Legacy),
            ("legacy shared", PageNoticePath::LegacyShared),
            ("lean", PageNoticePath::Lean),
        ] {
            let mut seconds = std::array::from_fn::<_, SAMPLES, _>(|_| {
                let elapsed = send_page_notices(&QUEUE, &requests, REPEATS, path, None);
                assert!(!QUEUE.take().is_empty());
                elapsed.as_secs_f64()
            });
            seconds.sort_unstable_by(f64::total_cmp);
            let requests_per_second = (PAGE_NOTICE_WORKERS * REPEATS) as f64 / seconds[SAMPLES / 2];
            eprintln!("{name}: {requests_per_second:.0} request notices/s ({:.0} merged ranges/s), {PAGE_NOTICE_WORKERS} workers", 4.0 * requests_per_second);
        }
    }

    #[test]
    fn notices_shared_switch_defaults_off_and_never_with_port_guard() {
        assert!(!notices_shared_from(None));
        assert!(!notices_shared_from(Some("0")));
        assert!(!notices_shared_from(Some("")));
        assert!(notices_shared_from(Some("1")));
        assert!(notices_shared_from(Some(" 1 ")));
        NOTICES_SHARED_IN_TEST.set(true);
        assert!(notices_shared());
        PORT_GUARD_IN_TEST.set(true);
        assert!(!notices_shared(), "port 6 changes the bits under the shared lock");
        PORT_GUARD_IN_TEST.set(false);
        NOTICES_SHARED_IN_TEST.set(false);
    }

    /// `VICTORY_NOTICES_SHARED=1`: notices and faults over memory with
    /// nothing guarded take the guards' lock shared only; over a guarded
    /// block they take it alone and open the block, as before.
    #[test]
    fn notices_over_nothing_guarded_spare_the_lock_alone() {
        // SAFETY: a fresh read-write mapped view of two blocks; only the first is guarded.
        let (section, p) = unsafe {
            let section = windows_sys::Win32::System::Memory::CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = windows_sys::Win32::System::Memory::MapViewOfFile(
                section,
                windows_sys::Win32::System::Memory::FILE_MAP_WRITE,
                0,
                0,
                2 * BLOCK,
            )
            .Value as usize;
            (section, view)
        };
        assert_ne!(p, 0);
        let first: Vec<usize> = (p / PAGE..(p + BLOCK) / PAGE).collect();
        assert_eq!(guard(p, p + BLOCK), Some(first.clone()));
        assert_eq!(guard(p, p + BLOCK), Some(Vec::new()));
        NOTICES_SHARED_IN_TEST.set(true);
        let open = p + BLOCK;

        // Nothing guarded under them: no lock alone.
        let alone = ALONE_IN_TEST.get();
        title_memory_written_with(open, 256, true, parse_page_writes(None));
        title_memory_written_with(open, 256, false, parse_page_writes(None));
        writing(open, 4096);
        title_memory_committed(open, BLOCK);
        assert!(matches!(handle_write_fault(open), FaultResult::AlreadyWritable));
        // SAFETY: the open block of our view.
        unsafe { std::ptr::write_volatile(open as *mut u32, 7) };
        assert_eq!(ALONE_IN_TEST.get(), alone, "a notice over nothing guarded took the guards' lock alone");
        // Under `guards` (1) a plain write is not acted on even over a guarded block.
        title_memory_written_with(p, 256, false, parse_page_writes(Some("guards")));
        assert_eq!(ALONE_IN_TEST.get(), alone, "a notice not acted on took the guards' lock alone");
        assert_eq!(guard(p, p + BLOCK), Some(Vec::new()), "the guarded block stays guarded");

        // A guarded block under them: the lock alone, the block opened.
        for notice in 0..3 {
            let alone = ALONE_IN_TEST.get();
            match notice {
                0 => title_memory_written_with(p + 64, 256, true, parse_page_writes(None)),
                1 => writing(p + 64, 256),
                // SAFETY: the guarded block of our view: the fault opens it.
                _ => unsafe { std::ptr::write_volatile((p + 64) as *mut u32, 9) },
            }
            assert!(ALONE_IN_TEST.get() > alone, "notice {notice}: a guarded block takes the lock alone");
            assert_eq!(guard(p, p + BLOCK), Some(first.clone()), "notice {notice}: the block is written");
            assert_eq!(guard(p, p + BLOCK), Some(Vec::new()));
        }
        // SAFETY: the guarded block, read back.
        assert_eq!(unsafe { std::ptr::read_volatile((p + 64) as *const u32) }, 9);
        NOTICES_SHARED_IN_TEST.set(false);

        title_memory_remapped(p, 2 * BLOCK);
        // SAFETY: our mapped view and section handle.
        unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: p as *mut _ },
            );
            windows_sys::Win32::Foundation::CloseHandle(section);
        };
    }

    /// `VICTORY_NOTICES_SHARED=1`: the runtime's word of memory mapped or
    /// unmapped over nothing guarded takes no lock alone; over a guarded
    /// block it forgets the guard as before.
    #[test]
    fn remapped_over_nothing_guarded_spares_the_lock_alone() {
        // SAFETY: a fresh read-write mapped view of two blocks.
        let (section, p) = unsafe {
            let section = windows_sys::Win32::System::Memory::CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = windows_sys::Win32::System::Memory::MapViewOfFile(
                section,
                windows_sys::Win32::System::Memory::FILE_MAP_WRITE,
                0,
                0,
                2 * BLOCK,
            )
            .Value as usize;
            (section, view)
        };
        assert_ne!(p, 0);
        let first: Vec<usize> = (p / PAGE..(p + BLOCK) / PAGE).collect();
        assert_eq!(guard(p, p + BLOCK), Some(first.clone()));
        NOTICES_SHARED_IN_TEST.set(true);
        let alone = ALONE_IN_TEST.get();
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(ALONE_IN_TEST.get(), alone, "nothing guarded there: no lock alone");
        assert!(guards_shared().protected.contains(&(p / BLOCK)), "the guarded block is still guarded");
        title_memory_remapped(p, BLOCK);
        assert!(ALONE_IN_TEST.get() > alone, "a guarded block takes the lock alone");
        assert!(!guards_shared().protected.contains(&(p / BLOCK)), "and its guard is forgotten");
        NOTICES_SHARED_IN_TEST.set(false);
        // SAFETY: our mapped view and section handle.
        unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: p as *mut _ },
            );
            windows_sys::Win32::Foundation::CloseHandle(section);
        };
    }

    #[test]
    fn blocks_bitmap_matches_btreeset() {
        let (set, mut model) = (Blocks::new(), BTreeSet::new());
        let base = 0x10_000usize;
        let mut seed = 0x517c_c1b7_2722_0a95_u64;
        let mut next = |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..2000 {
            let b = base + next(200);
            match next(3) {
                0 => assert_eq!(set.insert(b), model.insert(b)),
                1 => assert_eq!(set.remove(&b), model.remove(&b)),
                _ => assert_eq!(set.contains(&b), model.contains(&b)),
            }
            let lo = base + next(200);
            let hi = lo + next(40);
            let got: Vec<usize> = set.range(lo..hi).collect();
            let want: Vec<usize> = model.range(lo..hi).copied().collect();
            assert_eq!(got, want);
            assert_eq!(set.any(lo..hi), !want.is_empty());
            assert_eq!(set.all(lo..hi), lo < hi && want.len() == hi - lo);
        }
    }

    fn run_port_guard_stress(views_count: usize, mixed_mode: bool) {
        use std::sync::atomic::{AtomicU64, Ordering};
        const BLOCKS: usize = 8;
        const SIZE: usize = BLOCKS * BLOCK;
        const WRITERS: usize = 4;
        const READERS: usize = 4;
        const ROUNDS: u64 = 400;

        assert!((1..=3).contains(&views_count));
        let (section, v0, v1) = two_views(SIZE);
        let v2 = if views_count == 3 {
            // SAFETY: third view of the same fresh pagefile section.
            unsafe {
                let v = windows_sys::Win32::System::Memory::MapViewOfFile(
                    section as *mut _,
                    windows_sys::Win32::System::Memory::FILE_MAP_WRITE,
                    0,
                    0,
                    SIZE,
                )
                .Value as usize;
                assert_ne!(v, 0);
                crate::inplace::title_memory_view(v, SIZE, section, 0);
                v
            }
        } else {
            0
        };
        let mut views = vec![v0];
        if views_count >= 2 {
            views.push(v1);
        }
        if views_count >= 3 {
            views.push(v2);
        }

        let expected: Vec<Vec<AtomicU64>> = (0..BLOCKS)
            .map(|_| (0..WRITERS).map(|_| AtomicU64::new(0)).collect())
            .collect();
        let faults_before = PORT6[P6_FAULTS].load(Ordering::Relaxed);
        let guards_before = PORT6[P6_GUARDS].load(Ordering::Relaxed);
        // Guard the views once up front so the first writes trigger real VEH faults.
        PORT_GUARD_IN_TEST.set(true);
        for &view in &views {
            assert!(writes(view, view + SIZE, true).is_some());
        }
        PORT_GUARD_IN_TEST.set(false);

        std::thread::scope(|s| {
            for w in 0..WRITERS {
                let views = &views;
                let expected = &expected;
                s.spawn(move || {
                    PORT_GUARD_IN_TEST.set(!mixed_mode || w % 2 == 0);
                    let mut seed = (w as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let mut seq = [0u64; BLOCKS];
                    for round in 0..ROUNDS {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let b = ((seed >> 33) as usize) % BLOCKS;
                        let view = views[((seed >> 49) as usize) % views.len()];
                        seq[b] += 1;
                        let val = seq[b];
                        let ptr = (view + b * BLOCK + w * 8) as *mut u64;
                        // SAFETY: 8-byte aligned slot inside our mapped view.
                        unsafe { ptr.write_volatile(val) };
                        expected[b][w].store(val, Ordering::Release);
                        if round % 8 == 0 {
                            std::thread::yield_now();
                        }
                    }
                    PORT_GUARD_IN_TEST.set(false);
                });
            }
            for r in 0..READERS {
                let views = &views;
                let expected = &expected;
                s.spawn(move || {
                    PORT_GUARD_IN_TEST.set(!mixed_mode || r % 2 == 0);
                    let mut seen = vec![[0u64; WRITERS]; BLOCKS];
                    let mut last_asked = vec![[0u64; BLOCKS]; views.len()];
                    let mut seed = (r as u64 + 17).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    let check_all = |seen: &mut Vec<[u64; WRITERS]>, last_asked: &mut Vec<[u64; BLOCKS]>| {
                        for (vi, &view) in views.iter().enumerate() {
                            let want: Vec<[u64; WRITERS]> = (0..BLOCKS)
                                .map(|b| std::array::from_fn(|w| expected[b][w].load(Ordering::Acquire)))
                                .collect();
                            let (now, written) = writes(view, view + SIZE, true).expect("view");
                            let base_page = view / PAGE;
                            for (page, w_ask) in written {
                                let b = page - base_page;
                                if w_ask > last_asked[vi][b] {
                                    for w in 0..WRITERS {
                                        let ptr = (view + b * BLOCK + w * 8) as *const u64;
                                        // SAFETY: 8-byte aligned slot inside our mapped view.
                                        let got = unsafe { ptr.read_volatile() };
                                        seen[b][w] = seen[b][w].max(got);
                                    }
                                    last_asked[vi][b] = w_ask;
                                }
                            }
                            for b in 0..BLOCKS {
                                if last_asked[vi][b] == 0 {
                                    last_asked[vi][b] = now;
                                }
                                for w in 0..WRITERS {
                                    assert!(
                                        seen[b][w] >= want[b][w],
                                        "missed write: view {vi} block {b} writer {w}: seen {} < want {}",
                                        seen[b][w],
                                        want[b][w]
                                    );
                                }
                            }
                        }
                    };
                    for _ in 0..ROUNDS {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let vi = ((seed >> 33) as usize) % views.len();
                        let view = views[vi];
                        let b0 = ((seed >> 41) as usize) % BLOCKS;
                        let b1 = (b0 + 1 + (((seed >> 49) as usize) % (BLOCKS - b0))).min(BLOCKS);
                        let want: Vec<[u64; WRITERS]> = (b0..b1)
                            .map(|b| std::array::from_fn(|w| expected[b][w].load(Ordering::Acquire)))
                            .collect();
                        let (now, written) =
                            writes(view + b0 * BLOCK, view + b1 * BLOCK, true).expect("view");
                        let base_page = view / PAGE;
                        for (page, w_ask) in written {
                            let b = page - base_page;
                            if w_ask > last_asked[vi][b] {
                                for w in 0..WRITERS {
                                    let ptr = (view + b * BLOCK + w * 8) as *const u64;
                                    // SAFETY: 8-byte aligned slot inside our mapped view.
                                    let got = unsafe { ptr.read_volatile() };
                                    seen[b][w] = seen[b][w].max(got);
                                }
                                last_asked[vi][b] = w_ask;
                            }
                        }
                        for b in b0..b1 {
                            if last_asked[vi][b] == 0 {
                                last_asked[vi][b] = now;
                            }
                            for w in 0..WRITERS {
                                assert!(
                                    seen[b][w] >= want[b - b0][w],
                                    "missed write: view {vi} block {b} writer {w}: seen {} < want {}",
                                    seen[b][w],
                                    want[b - b0][w]
                                );
                            }
                        }
                    }
                    check_all(&mut seen, &mut last_asked);
                    PORT_GUARD_IN_TEST.set(false);
                });
            }
        });

        assert!(PORT6[P6_FAULTS].load(Ordering::Relaxed) > faults_before);
        assert!(PORT6[P6_GUARDS].load(Ordering::Relaxed) > guards_before);
        let to_drop = if views_count == 3 {
            vec![v0, v1, v2]
        } else {
            vec![v0, v1]
        };
        drop_views(section, &to_drop, SIZE);
    }

    #[test]
    fn port_guard_concurrent_writes_and_refreshes_never_lose_a_write() {
        run_port_guard_stress(1, false);
        run_port_guard_stress(1, true);
    }

    #[test]
    fn port_guard_concurrent_aliased_views_never_lose_a_write() {
        run_port_guard_stress(3, false);
        run_port_guard_stress(3, true);
    }

    struct ClearMix;

    impl Drop for ClearMix {
        fn drop(&mut self) {
            FAULT_ASIDE_IN_TEST.set(None);
            WATCH_LEAN_IN_TEST.set(None);
            PORT_GUARD_IN_TEST.set(false);
            NOTICES_SHARED_IN_TEST.set(false);
        }
    }

    #[derive(Clone, Copy)]
    struct Mix {
        fault_aside: bool,
        port: bool,
        mixed_port: bool,
        guard_lean: bool,
        answer_lean: bool,
        notices: bool,
        watch_lean: bool,
        steps: bool,
        plan: bool,
        rounds: u64,
        blocks: usize,
        views: usize,
        writers: usize,
        readers: usize,
    }

    impl Mix {
        fn from_mask(mask: u16) -> Mix {
            Mix {
                fault_aside: mask & 1 != 0,
                port: mask & 2 != 0,
                mixed_port: false,
                guard_lean: mask & 4 != 0,
                answer_lean: mask & 8 != 0,
                notices: mask & 16 != 0,
                watch_lean: mask & 32 != 0,
                steps: mask & 64 != 0,
                plan: mask & 128 != 0,
                rounds: 16,
                blocks: 4,
                views: 1,
                writers: 2,
                readers: 2,
            }
        }
    }

    fn with_mix<R>(mix: Mix, port_on: bool, f: impl FnOnce() -> R) -> R {
        let _clear = ClearMix;
        FAULT_ASIDE_IN_TEST.set(Some(mix.fault_aside));
        WATCH_LEAN_IN_TEST.set(Some(mix.watch_lean));
        NOTICES_SHARED_IN_TEST.set(mix.notices);
        PORT_GUARD_IN_TEST.set(port_on);
        crate::host::with_steps_lean(mix.steps, || {
            crate::host::with_plan_lean(mix.plan, || {
                with_answer_lean_for_test(mix.answer_lean, || {
                    with_guard_answer_lean_for_test(mix.guard_lean, f)
                })
            })
        })
    }

    /// Concurrent faults and refreshes. `label` is printed when a write is lost.
    fn run_fault_mix(mix: Mix, label: &str) {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        let blocks_n = mix.blocks;
        let size = blocks_n * BLOCK;
        let (section, v0, v1) = two_views(size);
        let mut views = vec![v0];
        if mix.views >= 2 {
            views.push(v1);
        }
        let expected: Vec<Vec<AtomicU64>> = (0..blocks_n)
            .map(|_| (0..mix.writers).map(|_| AtomicU64::new(0)).collect())
            .collect();
        let opened_before = ASIDE_OPENED.load(Ordering::Relaxed);
        let fast_before = ASIDE_FAST.load(Ordering::Relaxed);
        let start = std::sync::Barrier::new(mix.writers + mix.readers);
        let readers_left = AtomicUsize::new(mix.readers);
        with_mix(mix, mix.port || mix.mixed_port, || {
            for &view in &views {
                assert!(writes(view, view + size, true).is_some(), "{label}: not a view");
                assert!(
                    !writable(view),
                    "{label}: the asking left {view:#x} writable (protected {}, clean {}, published {})",
                    PROTECTED.contains(&(view / BLOCK)),
                    CLEAN.contains(&(view / BLOCK)),
                    PUBLISHED.all(view / BLOCK, view / BLOCK + 1),
                );
            }
        });
        std::thread::scope(|scope| {
            for w in 0..mix.writers {
                let views = &views;
                let expected = &expected;
                let start = &start;
                let readers_left = &readers_left;
                scope.spawn(move || {
                    with_mix(mix, mix.port || (mix.mixed_port && w % 2 == 0), || {
                        let alone = ALONE_IN_TEST.get();
                        start.wait();
                        let mut seed = (w as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                        let mut seq = vec![0u64; blocks_n];
                        // Keep writing until every reader has finished, so a
                        // refresh always overlaps stores.
                        while readers_left.load(Ordering::Acquire) != 0 {
                            seed = seed
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            let b = ((seed >> 33) as usize) % blocks_n;
                            let view = views[((seed >> 49) as usize) % views.len()];
                            seq[b] += 1;
                            let val = seq[b];
                            let ptr = (view + b * BLOCK + w * 8) as *mut u64;
                            // SAFETY: 8-byte aligned slot inside our mapped view.
                            unsafe { ptr.write_volatile(val) };
                            expected[b][w].store(val, Ordering::Release);
                            if seed.is_multiple_of(8) {
                                std::thread::yield_now();
                            }
                        }
                        if mix.fault_aside {
                            assert_eq!(
                                ALONE_IN_TEST.get(),
                                alone,
                                "{label}: a write fault took the guards' lock alone"
                            );
                        }
                    });
                });
            }
            for r in 0..mix.readers {
                let views = &views;
                let expected = &expected;
                let start = &start;
                let readers_left = &readers_left;
                scope.spawn(move || {
                    struct ReaderDone<'a>(&'a AtomicUsize);
                    impl Drop for ReaderDone<'_> {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::Release);
                        }
                    }
                    let _done = ReaderDone(readers_left);
                    with_mix(mix, mix.port || (mix.mixed_port && r % 2 == 0), || {
                        start.wait();
                        let mut seen = vec![vec![0u64; mix.writers]; blocks_n];
                        let mut last_asked = vec![vec![0u64; blocks_n]; views.len()];
                        let mut seed = (r as u64 + 17).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        for _ in 0..mix.rounds {
                            seed = seed
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            let vi = ((seed >> 33) as usize) % views.len();
                            let view = views[vi];
                            let b0 = ((seed >> 41) as usize) % blocks_n;
                            let b1 = (b0 + 1 + (((seed >> 49) as usize) % (blocks_n - b0))).min(blocks_n);
                            let want: Vec<Vec<u64>> = (b0..b1)
                                .map(|b| (0..mix.writers).map(|w| expected[b][w].load(Ordering::Acquire)).collect())
                                .collect();
                            let (now, written) =
                                writes(view + b0 * BLOCK, view + b1 * BLOCK, true).expect(label);
                            let base_page = view / PAGE;
                            for (page, w_ask) in written {
                                let b = page - base_page;
                                if b >= blocks_n || w_ask <= last_asked[vi][b] {
                                    continue;
                                }
                                for w in 0..mix.writers {
                                    let ptr = (view + b * BLOCK + w * 8) as *const u64;
                                    // SAFETY: 8-byte aligned slot inside our mapped view.
                                    let got = unsafe { ptr.read_volatile() };
                                    seen[b][w] = seen[b][w].max(got);
                                }
                                last_asked[vi][b] = w_ask;
                            }
                            for (i, b) in (b0..b1).enumerate() {
                                if last_asked[vi][b] == 0 {
                                    last_asked[vi][b] = now;
                                }
                                for w in 0..mix.writers {
                                    assert!(
                                        seen[b][w] >= want[i][w],
                                        "{label}: missed write view {vi} block {b} writer {w}: seen {} < want {}",
                                        seen[b][w],
                                        want[i][w]
                                    );
                                }
                            }
                        }
                        for (vi, &view) in views.iter().enumerate() {
                            let want: Vec<Vec<u64>> = (0..blocks_n)
                                .map(|b| (0..mix.writers).map(|w| expected[b][w].load(Ordering::Acquire)).collect())
                                .collect();
                            let (now, written) = writes(view, view + size, true).expect(label);
                            let base_page = view / PAGE;
                            for (page, w_ask) in written {
                                let b = page - base_page;
                                if b >= blocks_n || w_ask <= last_asked[vi][b] {
                                    continue;
                                }
                                for w in 0..mix.writers {
                                    let ptr = (view + b * BLOCK + w * 8) as *const u64;
                                    // SAFETY: 8-byte aligned slot inside our mapped view.
                                    let got = unsafe { ptr.read_volatile() };
                                    seen[b][w] = seen[b][w].max(got);
                                }
                                last_asked[vi][b] = w_ask;
                            }
                            for b in 0..blocks_n {
                                if last_asked[vi][b] == 0 {
                                    last_asked[vi][b] = now;
                                }
                                for w in 0..mix.writers {
                                    assert!(
                                        seen[b][w] >= want[b][w],
                                        "{label}: final missed write view {vi} block {b} writer {w}: seen {} < want {}",
                                        seen[b][w],
                                        want[b][w]
                                    );
                                }
                            }
                        }
                    });
                });
            }
        });
        if mix.fault_aside {
            let opened = ASIDE_OPENED.load(Ordering::Relaxed);
            let fast = ASIDE_FAST.load(Ordering::Relaxed);
            assert!(
                opened > opened_before,
                "{label}: no fault opened a block without the guards' lock (opened {opened_before} -> {opened}, not ours {fast_before} -> {fast}, view writable {})",
                writable(views[0])
            );
        }
        drop_views(section, &[v0, v1], size);
    }

    #[test]
    fn fault_aside_write_does_not_take_guards_alone() {
        let _clear = ClearMix;
        let (section, one, two) = two_views(BLOCK);
        FAULT_ASIDE_IN_TEST.set(Some(false));
        PORT_GUARD_IN_TEST.set(false);
        assert!(writes(one, one + BLOCK, true).is_some());
        FAULT_ASIDE_IN_TEST.set(Some(true));
        let alone = ALONE_IN_TEST.get();
        let opened = ASIDE_OPENED.load(std::sync::atomic::Ordering::Relaxed);
        // SAFETY: our mapped view.
        unsafe { ((one + 32) as *mut u64).write_volatile(0x1111_2222_3333_4444) };
        assert_eq!(ALONE_IN_TEST.get(), alone, "the fault took the guards' lock alone");
        assert!(
            ASIDE_OPENED.load(std::sync::atomic::Ordering::Relaxed) > opened,
            "the fault did not open the block aside from the lock"
        );
        let (_now, written) = writes(one, one + BLOCK, true).expect("view");
        assert!(!written.is_empty(), "the write was not reported");
        // SAFETY: our mapped view, still the value just stored.
        let got = unsafe { ((one + 32) as *const u64).read_volatile() };
        assert_eq!(got, 0x1111_2222_3333_4444);
        // SAFETY: a second store after the refresh has guarded the page again.
        unsafe { ((one + 32) as *mut u64).write_volatile(0x5555_6666_7777_8888) };
        let (_now, written) = writes(one, one + BLOCK, true).expect("view");
        assert!(!written.is_empty(), "the second write was not reported");
        let got = unsafe { ((one + 32) as *const u64).read_volatile() };
        assert_eq!(got, 0x5555_6666_7777_8888);
        FAULT_ASIDE_IN_TEST.set(None);
        drop_views(section, &[one, two], BLOCK);
    }

    #[test]
    fn a_write_fault_under_a_placed_texture_tells_the_texture_pass() {
        use crate::descriptor::host::{PageWriteRanges, note_texture_span, with_page_write_ranges};
        use std::sync::atomic::Ordering::Relaxed;
        static QUEUE: PageWriteRanges = PageWriteRanges::new();
        let _clear = ClearMix;
        let (section, one, two) = two_views(BLOCK);
        PORT_GUARD_IN_TEST.set(false);
        note_texture_span(one as u64, (one + BLOCK) as u64);
        let before = FAULT_TEXTURE_NOTICES.load(Relaxed);
        with_page_write_ranges(&QUEUE, || {
            // The upload's check guards the texture's memory.
            assert!(writes(one, one + BLOCK, true).is_some());
            let _ = QUEUE.take();
            // SAFETY: our mapped view.
            unsafe { ((one + 64) as *mut u64).write_volatile(0x0123_4567_89ab_cdef) };
        });
        assert!(FAULT_TEXTURE_NOTICES.load(Relaxed) > before, "the fault was not told");
        let told = QUEUE.take();
        assert!(
            told.iter().any(|&(start, end)| start <= one as u64 && end >= (one + BLOCK) as u64),
            "the texture pass did not get the written block: {told:x?}"
        );
        // SAFETY: our mapped view, still the value just stored.
        assert_eq!(unsafe { ((one + 64) as *const u64).read_volatile() }, 0x0123_4567_89ab_cdef);
        drop_views(section, &[one, two], BLOCK);
    }

    #[test]
    fn a_write_through_another_view_tells_the_texture_at_this_one() {
        use crate::descriptor::host::{PageWriteRanges, note_texture_span, with_page_write_ranges};
        static QUEUE: PageWriteRanges = PageWriteRanges::new();
        for aside in [false, true] {
            let _clear = ClearMix;
            let (section, one, two) = two_views(BLOCK);
            PORT_GUARD_IN_TEST.set(false);
            FAULT_ASIDE_IN_TEST.set(Some(aside));
            // The texture is placed at `two`; the title writes through `one`.
            note_texture_span(two as u64, (two + BLOCK) as u64);
            with_page_write_ranges(&QUEUE, || {
                assert!(writes(two, two + BLOCK, true).is_some());
                let _ = QUEUE.take();
                // SAFETY: our mapped view.
                unsafe { ((one + 128) as *mut u64).write_volatile(0x7777_6666_5555_4444) };
            });
            let told = QUEUE.take();
            assert!(
                told.iter().any(|&(start, end)| start <= two as u64 && end >= (two + BLOCK) as u64),
                "aside {aside}: the texture at the other view was not told: {told:x?}"
            );
            // SAFETY: our mapped view: the bytes are the same pages.
            assert_eq!(unsafe { ((two + 128) as *const u64).read_volatile() }, 0x7777_6666_5555_4444);
            FAULT_ASIDE_IN_TEST.set(None);
            drop_views(section, &[one, two], BLOCK);
        }
    }

    #[test]
    fn fault_aside_concurrent_writes_and_refreshes_never_lose_a_write() {
        // Every combination of the switches this path reads. `VICTORY_STEPS_LEAN`
        // and `VICTORY_PLAN_LEAN` do not run inside `writes` or the fault
        // handler; the cells are still set, which is what a game thread would
        // see. Heap-ahead and overlap switches are not read here either.
        for mask in 0u16..256 {
            let mix = Mix::from_mask(mask);
            run_fault_mix(mix, &format!("mask {mask}"));
        }
        let mut aliased = Mix::from_mask(1 | 4 | 8 | 16 | 32 | 64 | 128);
        aliased.views = 2;
        aliased.rounds = 40;
        run_fault_mix(aliased, "aliased fault-aside leans");
        let mut both = aliased;
        both.port = true;
        run_fault_mix(both, "aliased fault-aside and port-guard");
        let mut mixed = aliased;
        mixed.port = false;
        mixed.mixed_port = true;
        mixed.rounds = 30;
        run_fault_mix(mixed, "mixed port-guard with fault-aside");
    }

    #[test]
    fn port_guard_steps_lean_repeated_never_loses_a_write() {
        // `STEPS_LEAN_IN_TEST` only overrides `steps_lean` for `HostList`.
        // It does not change `writes` or the fault handler. Repeat the
        // port-guard stress with that cell set the way a test thread would.
        for rep in 0..8 {
            let mut mix = Mix::from_mask(2 | 64);
            mix.rounds = 80;
            mix.blocks = 8;
            mix.writers = 4;
            mix.readers = 4;
            run_fault_mix(mix, &format!("steps-lean port-guard rep {rep}"));
        }
    }

    #[test]
    fn port_guard_skips_kernel_ask_and_clears_stale_views() {
        super::LIGHT_MODE_IN_TEST.set(Some(0));
        use std::sync::atomic::Ordering;
        PORT_GUARD_IN_TEST.set(true);
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        assert!(writes(one, one + SIZE, true).is_some());
        let not_asked_before = PORT6[P6_NOT_ASKED].load(Ordering::Relaxed);
        assert!(writes(one, one + SIZE, false).is_none());
        assert!(PORT6[P6_NOT_ASKED].load(Ordering::Relaxed) > not_asked_before);
        let not_asked_mid = PORT6[P6_NOT_ASKED].load(Ordering::Relaxed);
        assert!(writes(one, one + SIZE, true).is_some());
        assert!(PORT6[P6_NOT_ASKED].load(Ordering::Relaxed) > not_asked_mid);
        drop_views(section, &[one, two], SIZE);
        assert!(!VIEWS.any(one / BLOCK, (one + SIZE).div_ceil(BLOCK)));

        // Stale VIEWS bit on write-watched memory must clear and fall back to GetWriteWatch.
        // SAFETY: fresh write-watched allocation freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        VIEWS.set(p / BLOCK);
        // SAFETY: committed page of ours.
        unsafe { ((p + 8) as *mut u8).write_volatile(42) };
        let (now, written) = writes(p, p + 2 * PAGE, true).expect("write-watched fallback");
        assert_eq!(written, [(p / PAGE, now)]);
        assert!(!VIEWS.any(p / BLOCK, p / BLOCK + 1));
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        forget_written(p, 2 * PAGE);
        PORT_GUARD_IN_TEST.set(false);
    }

    pub(super) fn ask_once_turn() -> std::sync::MutexGuard<'static, ()> {
        super::ask_once_turn()
    }

    #[test]
    fn ask_once_lean_switch_defaults_off() {
        assert!(!ask_once_lean_from(None));
        assert!(!ask_once_lean_from(Some("0")));
        assert!(!ask_once_lean_from(Some("")));
        assert!(ask_once_lean_from(Some("1")));
        assert!(ask_once_lean_from(Some(" 1 ")));
    }

    #[test]
    fn watch_lean_submission_sees_kernel_copy_and_alias_writes() {
        let _turn = ask_once_turn();
        let _light = light_turn();
        let (section, view, alias) = two_views(2 * BLOCK);
        let (_, _) = writes(view, view + 2 * BLOCK, true).expect("guard the view");
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(base, 0);
        forget_written(base, 8 * PAGE);
        let page = |i: usize| base + i * PAGE;
        let ranges = [(page(0), page(1)), (page(1), page(2)), (page(6), page(7)), (view, view + 2 * BLOCK)];
        // A write in the middle of this allocation belongs to a later query.
        unsafe {
            (page(0) as *mut u8).write_volatile(1);
            (page(3) as *mut u8).write_volatile(2);
        }
        TRACK_ASK_ONCE_IN_TEST.set(true);
        let _ = ask_once_counters();
        let _ = ask_once_write_counts();
        ask_once_for_submit(&ranges);
        let (initial, dirty) = asked(page(0), page(2)).expect("adjacent requested pages are covered");
        assert_eq!(dirty, [(page(0) / PAGE, initial)]);
        assert!(nothing_noted(page(0), page(2), base / PAGE, &[initial; 2]));
        assert!(!nothing_noted(page(0), page(2), base / PAGE, &[0, initial]));
        if watch_lean() {
            assert!(asked(page(3), page(4)).is_none());
            assert!(asked(view, view + BLOCK).is_none());
            let [calls, pages, _, _, _] = ask_once_counters();
            assert_eq!((calls, pages), (2, 3));
            assert_eq!(ask_once_write_counts(), [1, 1, 3, 1]);
        }

        // A deferred CPU copy reports its destination to the live asking.
        unsafe { (page(1) as *mut u8).write_volatile(3) };
        wrote(page(1), 1);
        assert!(!nothing_noted(page(0), page(2), base / PAGE, &[initial; 2]));
        let (after_copy, dirty) = asked(page(0), page(2)).unwrap();
        assert!(dirty.contains(&(page(1) / PAGE, after_copy)));

        unsafe { ((alias + BLOCK) as *mut u8).write_volatile(4) };
        let (view_tick, dirty) = writes(view, view + 2 * BLOCK, true).expect("guard answer");
        assert!(dirty.contains(&((view + BLOCK) / PAGE, view_tick)));
        ask_once_end();
        if watch_lean() {
            let [_, _, _, unused_ranges, unused_pages] = ask_once_counters();
            assert_eq!((unused_ranges, unused_pages), (1, 1));
        }
        TRACK_ASK_ONCE_IN_TEST.set(false);
        assert!(asked(page(0), page(2)).is_none());
        let (_, dirty) = writes(page(3), page(4), false).expect("later query");
        assert!(dirty.iter().any(|&(page, _)| page == base / PAGE + 3));
        drop_views(section, &[view, alias], 2 * BLOCK);
        assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
        forget_written(base, 8 * PAGE);
    }

    #[test]
    #[ignore = "headless clean-answer timing comparison"]
    fn watch_lean_clean_answer_cost() {
        let _turn = ask_once_turn();
        const PAGES: usize = 256;
        const TRIALS: u32 = 100_000;
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(base, 0);
        let end = base + PAGES * PAGE;
        for page in (base..end).step_by(PAGE) {
            unsafe { (page as *mut u8).write_volatile(1) };
        }
        ask_once_for_submit(&[(base, end)]);
        let (tick, written) = asked(base, end).unwrap();
        assert_eq!(written.len(), PAGES);
        let ticks = [tick; PAGES];
        let started = std::time::Instant::now();
        for _ in 0..TRIALS {
            assert!(nothing_noted_ranged(base, end, base / PAGE, std::hint::black_box(&ticks), tick));
        }
        eprintln!("clean answer over {PAGES} pages, VICTORY_WATCH_LEAN={}: {:.0} ns/answer", u8::from(watch_lean()),
            started.elapsed().as_nanos() as f64 / f64::from(TRIALS));
        ask_once_end();
        assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
        forget_written(base, PAGES * PAGE);
    }

    #[test]
    #[ignore = "headless multi-thread answer-cost benchmark"]
    fn answer_cost_multithread_bench() {
        fn build_notes(entries_per_shard: usize, dirty_stride: usize) -> Notes {
            let mut notes = Notes::new();
            for s in 0..SHARDS {
                let base_page = s << SHARD_SHIFT;
                // Populate `entries_per_shard` across higher stripes in shard `s`.
                for i in 0..entries_per_shard {
                    let stripe = i / (1 << SHARD_SHIFT);
                    let off = i % (1 << SHARD_SHIFT);
                    let page = base_page + ((stripe * SHARDS) << SHARD_SHIFT) + off;
                    let tick = if dirty_stride != 0 && i % dirty_stride == 0 { 20 } else { 10 };
                    let sh = notes.shard_mut(page);
                    sh.written.insert(page, tick);
                    sh.max_note = sh.max_note.max(tick);
                    let g = &mut sh.group_notes[page / NOTE_GROUP % NOTE_GROUPS];
                    *g = (*g).max(tick);
                }
            }
            notes
        }

        fn bench_threads(
            threads: usize,
            iters: usize,
            notes: &Notes,
            pages: usize,
            contend_one_shard: bool,
            run_one: &(impl Fn(&Notes, usize, usize, &mut Vec<(usize, u64)>) + Sync),
        ) -> f64 {
            let start = std::time::Instant::now();
            std::thread::scope(|scope| {
                for tid in 0..threads {
                    scope.spawn(move || {
                        let mut buf = Vec::with_capacity(pages);
                        let shard = if contend_one_shard { 0 } else { tid % SHARDS };
                        let first = (shard << SHARD_SHIFT) + 64;
                        let last = first + pages;
                        for _ in 0..iters {
                            run_one(notes, first, last, &mut buf);
                            std::hint::black_box(buf.len());
                        }
                    });
                }
            });
            start.elapsed().as_nanos() as f64 / (threads * iters) as f64
        }

        for &(entries, label) in &[(128, "small(128/shard)"), (16384, "large(16k/shard)")] {
            let notes = build_notes(entries, 32);
            for &pages in &[35usize, 225usize] {
                let taken_all_clean = vec![20u64; pages];
                let mut taken_one_dirty = vec![20u64; pages];
                taken_one_dirty[pages / 2] = 15;
                for &contend in &[false, true] {
                    for &threads in &[1usize, 8, 16] {
                        let iters = if threads == 1 { 100_000 } else { 50_000 };
                        let base_ns = bench_threads(threads, iters, &notes, pages, contend, &|n, f, l, _buf| {
                            with_answer_lean_for_test(false, || {
                                let v = n.range(f, l);
                                std::hint::black_box(v.len());
                            });
                        }) * threads as f64;
                        let lean_all_ns = bench_threads(threads, iters, &notes, pages, contend, &|n, f, l, buf| {
                            with_answer_lean_for_test(true, || {
                                n.collect_for_copy(f, l, None, buf);
                            });
                        }) * threads as f64;
                        let lean_clean_ns = bench_threads(threads, iters, &notes, pages, contend, &|n, f, l, buf| {
                            with_answer_lean_for_test(true, || {
                                n.collect_for_copy(f, l, Some((&taken_all_clean, 0)), buf);
                            });
                        }) * threads as f64;
                        let lean_1dirty_ns = bench_threads(threads, iters, &notes, pages, contend, &|n, f, l, buf| {
                            with_answer_lean_for_test(true, || {
                                n.collect_for_copy(f, l, Some((&taken_one_dirty, 0)), buf);
                            });
                        }) * threads as f64;
                        eprintln!(
                            "{label} pages={pages} contend={contend} threads={threads} (per-thread ns/call): range_off={base_ns:.0}ns lean_all={lean_all_ns:.0}ns lean_clean={lean_clean_ns:.0}ns lean_1dirty={lean_1dirty_ns:.0}ns"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn answer_lean_switch_defaults_off() {
        assert!(!answer_lean_from(None));
        assert!(!answer_lean_from(Some("")));
        assert!(!answer_lean_from(Some("0")));
        assert!(!answer_lean_from(Some("true")));
        assert!(answer_lean_from(Some("1")));
        assert!(answer_lean_from(Some(" 1 ")));
        if std::env::var_os("VICTORY_ANSWER_LEAN").is_none() {
            assert!(!answer_lean());
        }
    }

    #[test]
    fn answer_lean_matches_legacy_for_journal_guards_and_kernel() {
        let _turn = ask_once_turn();
        let _light = light_turn();

        // 1) Multi-shard Notes::range / range_mut / HeldShards::range / each / all_at_most
        let mut notes = Notes::new();
        let start_page = (1 << SHARD_SHIFT) - 10;
        let end_page = (1 << SHARD_SHIFT) + 80;
        for (idx, page) in (start_page..end_page).step_by(3).enumerate() {
            notes.note(page, 10 + (idx as u64 % 5));
        }
        let legacy_range = with_answer_lean_for_test(false, || notes.range(start_page, end_page));
        let lean_range = with_answer_lean_for_test(true, || notes.range(start_page, end_page));
        assert_eq!(lean_range, legacy_range);
        let legacy_mut = with_answer_lean_for_test(false, || notes.range_mut(start_page, end_page));
        let lean_mut = with_answer_lean_for_test(true, || notes.range_mut(start_page, end_page));
        assert_eq!(lean_mut, legacy_mut);
        let held = notes.hold(shards_of(start_page, end_page), false);
        let legacy_held = with_answer_lean_for_test(false, || held.range(start_page, end_page));
        let lean_held = with_answer_lean_for_test(true, || held.range(start_page, end_page));
        assert_eq!(lean_held, legacy_held);
        drop(held);
        assert_eq!(
            with_answer_lean_for_test(true, || notes.all_at_most(start_page, end_page, 14)),
            with_answer_lean_for_test(false, || notes.all_at_most(start_page, end_page, 14))
        );
        assert_eq!(
            with_answer_lean_for_test(true, || notes.all_at_most(start_page, end_page, 12)),
            with_answer_lean_for_test(false, || notes.all_at_most(start_page, end_page, 12))
        );

        // Filtered copy collection skips clean 64-page groups and returns all pages with write > taken.max(ranged).
        let mut taken = vec![14u64; end_page - start_page];
        taken[5] = 11; // page start_page + 5 (not written)
        let dirty_page = start_page + 69; // written at 10 + 23 % 5 = 13
        taken[dirty_page - start_page] = 12;
        let mut collected = Vec::new();
        with_answer_lean_for_test(true, || {
            notes.collect_for_copy(start_page, end_page, Some((&taken, 0)), &mut collected);
        });
        assert_eq!(collected, vec![(dirty_page, 13)]);
        with_answer_lean_for_test(true, || {
            notes.collect_for_copy(start_page, end_page, Some((&taken, 13)), &mut collected);
        });
        assert!(collected.is_empty());

        // 2) Live write-watched + view memory under ask_once, kernel fallback, and guards
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(base, 0);
        let (section, view, alias) = two_views(2 * BLOCK);
        let (_, _) = writes(view, view + 2 * BLOCK, true).expect("guard view");

        for port in [false, true] {
            PORT_JOURNAL_IN_TEST.set(port);
            let _ = answer_lean_counts();

            // Write pages 0 and 2 in write-watched memory, page 1 in view alias.
            unsafe {
                (base as *mut u8).write_volatile(1);
                ((base + 2 * PAGE) as *mut u8).write_volatile(2);
                ((alias + BLOCK) as *mut u8).write_volatile(3);
            }
            ask_once_for_submit(&[(base, base + 4 * PAGE)]);
            let (now_off, off_ahead) =
                with_answer_lean_for_test(false, || writes(base, base + 4 * PAGE, true).unwrap());
            let (now_on, on_ahead) =
                with_answer_lean_for_test(true, || writes(base, base + 4 * PAGE, true).unwrap());
            assert_eq!(now_on, now_off);
            assert_eq!(on_ahead, off_ahead);

            // With taken already at now_on for pages 0..2, try_journal_for_copy returns only page 2 if stale, or Clean if all taken.
            let mut taken_ww = [now_on; 4];
            taken_ww[2] = now_on - 1;
            with_answer_lean_for_test(true, || {
                try_journal_for_copy(base, base + 4 * PAGE, base / PAGE, &mut taken_ww, 0, |ans, _| match ans {
                    CopyAnswer::Dirty { now, written, .. } => {
                        assert_eq!(now, now_on);
                        assert_eq!(written, &[(base / PAGE + 2, now_on)]);
                    }
                    other => panic!("expected Dirty, got {:?}", matches!(other, CopyAnswer::Clean)),
                });
            });
            taken_ww[2] = now_on;
            with_answer_lean_for_test(true, || {
                try_journal_for_copy(base, base + 4 * PAGE, base / PAGE, &mut taken_ww, 0, |ans, _| {
                    if watch_lean() || light() {
                        assert!(matches!(ans, CopyAnswer::Clean));
                    } else {
                        match ans {
                            CopyAnswer::Dirty { written, .. } => assert!(written.is_empty()),
                            _ => panic!("expected empty Dirty when watch_lean and light are off"),
                        }
                    }
                });
            });

            // View memory path (Path::Guards): with_writes_for_copy matches writes()
            let (v_now, v_pages) = with_answer_lean_for_test(true, || writes(view, view + 2 * BLOCK, true).unwrap());
            assert!(v_pages.contains(&((view + BLOCK) / PAGE, v_now)));
            unsafe { (alias as *mut u8).write_volatile(4) };
            let view_taken = [0u64, v_now];
            with_answer_lean_for_test(true, || {
                with_writes_for_copy(view, view + 2 * BLOCK, true, Some((&view_taken, 0)), |ans| {
                    let (tick, pages) = ans.unwrap();
                    assert!(pages.contains(&(view / PAGE, tick)));
                    assert!(!pages.iter().any(|&(p, _)| p == (view + BLOCK) / PAGE));
                });
            });

            // Kernel fallback (outside ask_once)
            unsafe { ((base + 5 * PAGE) as *mut u8).write_volatile(5) };
            with_answer_lean_for_test(true, || {
                with_writes_for_copy(base + 4 * PAGE, base + 7 * PAGE, true, None, |ans| {
                    let (tick, pages) = ans.unwrap();
                    assert!(pages.contains(&(base / PAGE + 5, tick)));
                });
            });

            ask_once_end();
            let [calls, _, _, _] = answer_lean_counts();
            assert!(calls > 0);
        }
        PORT_JOURNAL_IN_TEST.set(false);
        drop_views(section, &[view, alias], 2 * BLOCK);
        assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
        forget_written(base, 8 * PAGE);
    }

    #[test]
    fn ask_once_lean_merges_adjacent_skips_guards_and_gaps_never_losing_a_write() {
        let _turn = ask_once_turn();
        let _light = light_turn();
        const PAGES: usize = 8;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGES * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(mem != 0 && mem.is_multiple_of(PAGE));

        let (section, one, two) = two_views(2 * BLOCK);
        // Guard the view so the guards already answer for it.
        let (v0, _) = writes(one, one + 2 * BLOCK, true).expect("view guarded");
        assert!(known_view_at(one));

        // Reset counters before measuring.
        TRACK_ASK_ONCE_IN_TEST.set(true);
        let _ = ask_once_counters();

        for port in [false, true] {
            PORT_JOURNAL_IN_TEST.set(port);
            // Baseline (lean = false): calls GetWriteWatch on view memory and bridges gap p2..p5.
            ASK_ONCE_LEAN_IN_TEST.set(Some(false));
            // Write to p0, p3 (in the gap), and p5 before ask_once.
            unsafe {
                ((mem + 8) as *mut u64).write_volatile(1);
                ((mem + 3 * PAGE + 8) as *mut u64).write_volatile(2);
                ((mem + 5 * PAGE + 8) as *mut u64).write_volatile(3);
            }
            let ranges = [
                (mem, mem + PAGE),
                (mem + PAGE, mem + 2 * PAGE),
                (mem + 5 * PAGE, mem + 6 * PAGE),
                (one, one + BLOCK),
                (one + BLOCK, one + 2 * BLOCK),
            ];
            ask_once(&ranges);
            let [legacy_calls, legacy_pages, legacy_clean, _, _] = ask_once_counters();
            assert!(legacy_calls >= 3, "legacy makes extra calls for view/gap: {legacy_calls}");
            assert!(legacy_pages >= 8, "legacy bridges gap and asks view: {legacy_pages}");
            assert_eq!(legacy_clean, 2, "both view ranges counted as already clean by guards");
            ask_once_end();
            let _ = ask_once_counters();

            // Lean (lean = true): skips the guarded view, merges p0..p1 + p1..p2, does not bridge gap p2..p5.
            ASK_ONCE_LEAN_IN_TEST.set(Some(true));
            unsafe {
                ((mem + 8) as *mut u64).write_volatile(11);
                ((mem + 3 * PAGE + 8) as *mut u64).write_volatile(22);
                ((mem + 5 * PAGE + 8) as *mut u64).write_volatile(33);
            }
            ask_once(&ranges);
            let [lean_calls, lean_pages, lean_clean, _, _] = ask_once_counters();
            assert_eq!(lean_calls, 2, "merged p0..p2 + separate p5..p6, skipped guarded view");
            assert_eq!(lean_pages, 3, "2 pages for p0..p2 + 1 page for p5..p6, no gap");
            assert_eq!(lean_clean, 2, "both guarded view ranges counted as already clean");

            // Write to the view through its alias after ask_once: the guard must still report it.
            unsafe { ((two + BLOCK + 8) as *mut u8).write_volatile(7) };

            // Check that every write is reported when refreshed.
            let (now0, w0) = writes(mem, mem + 2 * PAGE, true).expect("p0..p2");
            assert!(w0.iter().any(|&(p, n)| p == mem / PAGE && n == now0));
            let (now5, w5) = writes(mem + 5 * PAGE, mem + 6 * PAGE, true).expect("p5..p6");
            assert!(w5.iter().any(|&(p, n)| p == mem / PAGE + 5 && n == now5));
            let (nowv, wv) = writes(one, one + 2 * BLOCK, true).expect("view");
            assert_eq!(wv.iter().filter(|&&(p, n)| p == one / PAGE + 1 && n == nowv).count(), 1);
            assert!(nowv >= v0);

            ask_once_end();
            let [_, _, _, unused_ranges, unused_pages] = ask_once_counters();
            assert_eq!(unused_ranges, 0);
            assert_eq!(unused_pages, 0);

            // The gap page p3 was not asked or reset by ask_once_lean, so writes() still sees it!
            let (now3, w3) = writes(mem + 3 * PAGE, mem + 4 * PAGE, true).expect("gap p3");
            assert!(w3.iter().any(|&(p, n)| p == mem / PAGE + 3 && n == now3));

            // Subsequent ask_once with one opened view block counts only the clean one and still reports the open block.
            unsafe { ((two + BLOCK + 8) as *mut u8).write_volatile(9) };
            ask_once(&[(one, one + BLOCK), (one + BLOCK, one + 2 * BLOCK)]);
            let [open_calls, open_pages, open_clean, _, _] = ask_once_counters();
            assert_eq!(open_calls, 1, "only the opened block was asked, clean block skipped");
            assert_eq!(open_pages, 1);
            assert_eq!(open_clean, 1);
            let (nowv2, wv2) = writes(one, one + 2 * BLOCK, true).expect("re-guarded view");
            assert_eq!(wv2.iter().filter(|&&(p, n)| p == one / PAGE + 1 && n == nowv2).count(), 1);
            ask_once_end();
        }

        ASK_ONCE_LEAN_IN_TEST.set(None);
        PORT_JOURNAL_IN_TEST.set(false);
        TRACK_ASK_ONCE_IN_TEST.set(false);
        drop_views(section, &[one, two], 2 * BLOCK);
        unsafe { VirtualFree(mem as *mut _, 0, MEM_RELEASE) };
        forget_written(mem, PAGES * PAGE);
    }

    #[test]
    fn ask_hold_ranges_spans_include_the_gap_and_leave_a_far_piece() {
        let near = [(10, 11), (12, 13)];
        // Gap 0 keeps the hole at page 11. The submission gap bridges it.
        assert_eq!(kernel_query_spans(&near, 0, true), vec![(10, 11), (12, 13)]);
        assert_eq!(kernel_query_spans(&near, AHEAD_GAP, true), vec![(10, 13)]);
        assert_eq!(kernel_query_spans(&near, AHEAD_GAP, false), vec![(10, 13)]);
        let far = [(10, 11), (10 + AHEAD_GAP + 5, 10 + AHEAD_GAP + 6)];
        assert_eq!(kernel_query_spans(&far, AHEAD_GAP, false), vec![]);
        assert_eq!(
            kernel_query_spans(&far, AHEAD_GAP, true),
            vec![(10, 11), (10 + AHEAD_GAP + 5, 10 + AHEAD_GAP + 6)]
        );
        // A run wider than one asking splits even when the gap would allow it.
        let wide = [(0, 1), (AHEAD_MAX, AHEAD_MAX + 1)];
        assert_eq!(kernel_query_spans(&wide, AHEAD_MAX, true), vec![(0, 1), (AHEAD_MAX, AHEAD_MAX + 1)]);
    }

    #[test]
    fn ask_hold_ranges_blocks_an_overlap_and_not_a_disjoint_range() {
        let _turn = ask_once_turn();
        let prev = ASK_HOLD_RANGES_IN_TEST.replace(Some(true));
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                ASK_HOLD_RANGES_IN_TEST.set(self.0);
            }
        }
        let _restore = Restore(prev);
        let _ = ask_hold_ranges_suffix(1.0);

        // Above any real address divided by a 64 KiB page.
        let base = 1usize << 40;
        let pieces = [(base, base + 1), (base + 5, base + 6)];
        let spans = kernel_query_spans(&pieces, AHEAD_GAP, true);
        assert_eq!(spans, vec![(base, base + 6)]);
        let hold = AskingHold::hold_spans(&spans);
        assert!(asking_overlaps(base + 2, base + 3), "the gap inside the kernel call is held");
        assert!(!asking_overlaps(base + 6, base + 7));
        assert!(!asking_overlaps(base + AHEAD_GAP + 10, base + AHEAD_GAP + 11));
        drop(hold);
        assert!(!asking_overlaps(base + 2, base + 3));

        ASK_HOLD_RANGES_IN_TEST.set(Some(false));
        let held_all = hold_kernel_spans(&pieces, AHEAD_GAP, true);
        assert!(
            asking_overlaps(base + AHEAD_GAP + 10, base + AHEAD_GAP + 11),
            "with the switch off the asking holds every address"
        );
        assert!(ask_hold_ranges_suffix(1.0).is_empty());
        drop(held_all);
        ASK_HOLD_RANGES_IN_TEST.set(Some(true));
    }

    #[test]
    fn ask_hold_ranges_disjoint_write_is_seen_and_an_overlap_waits() {
        let _turn = ask_once_turn();
        let prev = ASK_HOLD_RANGES_IN_TEST.replace(Some(true));
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                ASK_HOLD_RANGES_IN_TEST.set(self.0);
            }
        }
        let _restore = Restore(prev);
        let _ = ask_hold_ranges_suffix(1.0);

        const FAR: usize = AHEAD_GAP + 3;
        let bytes = (FAR + 1) * PAGE;
        let mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                bytes,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(mem != 0 && mem.is_multiple_of(PAGE));
        struct Free(usize, usize);
        impl Drop for Free {
            fn drop(&mut self) {
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
                forget_written(self.0, self.1);
            }
        }
        let _free = Free(mem, bytes);

        let far = mem + FAR * PAGE;
        unsafe { (far as *mut u64).write_volatile(1) };
        let near = AskingHold::hold_spans(&[(mem / PAGE, mem / PAGE + 1)]);
        let (now, written) = writes(far, far + PAGE, false).expect("the far page is write-watched");
        assert!(
            written.iter().any(|&(p, n)| p == far / PAGE && n == now),
            "a page outside the hold is asked while the hold stands"
        );
        drop(near);

        unsafe { ((mem + 8) as *mut u64).write_volatile(2) };
        let hold = AskingHold::hold_spans(&[(mem / PAGE, mem / PAGE + 1)]);
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let thread_done = done.clone();
        let joined = std::thread::spawn(move || {
            ASK_HOLD_RANGES_IN_TEST.set(Some(true));
            let seen = writes(mem, mem + PAGE, false).expect("the held page is write-watched");
            thread_done.store(true, std::sync::atomic::Ordering::Release);
            seen
        });
        let arrived = std::time::Instant::now();
        while ASK_HOLD_WAITING.load(std::sync::atomic::Ordering::Acquire) == 0
            && !done.load(std::sync::atomic::Ordering::Acquire)
        {
            if arrived.elapsed() > std::time::Duration::from_secs(5) {
                drop(hold);
                panic!("the overlapping ask did not arrive");
            }
            std::thread::yield_now();
        }
        assert!(
            !done.load(std::sync::atomic::Ordering::Acquire),
            "the overlapping ask finished while its pages were held"
        );
        assert!(ASK_HOLD_WAITING.load(std::sync::atomic::Ordering::Acquire) >= 1);
        drop(hold);
        let (now, written) = joined.join().unwrap();
        assert!(written.iter().any(|&(p, n)| p == mem / PAGE && n == now));
        let line = ask_hold_ranges_suffix(1.0);
        assert!(
            line.contains("1 asks ran beside other ranges") && line.contains("1 waited on an overlapping range"),
            "{line}"
        );
    }

    #[test]
    fn ask_hold_ranges_ask_once_reports_the_same_writes() {
        let _turn = ask_once_turn();
        assert!(once(), "ask_once is off, so this would not compare the two holds");
        let prev_hold = ASK_HOLD_RANGES_IN_TEST.replace(Some(false));
        let prev_lean = ASK_ONCE_LEAN_IN_TEST.replace(Some(false));
        let prev_parallel = PREP_WATCH_PARALLEL_IN_TEST.replace(Some(false));
        let prev_port = PORT_JOURNAL_IN_TEST.get();
        struct Restore {
            hold: Option<bool>,
            lean: Option<bool>,
            parallel: Option<bool>,
            port: bool,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                ask_once_end();
                ASK_HOLD_RANGES_IN_TEST.set(self.hold);
                ASK_ONCE_LEAN_IN_TEST.set(self.lean);
                PREP_WATCH_PARALLEL_IN_TEST.set(self.parallel);
                PORT_JOURNAL_IN_TEST.set(self.port);
            }
        }
        let _restore = Restore {
            hold: prev_hold,
            lean: prev_lean,
            parallel: prev_parallel,
            port: prev_port,
        };

        const FAR: usize = AHEAD_GAP + 3;
        let bytes = (FAR + 1) * PAGE;
        let mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                bytes,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(mem != 0 && mem.is_multiple_of(PAGE));
        struct Free(usize, usize);
        impl Drop for Free {
            fn drop(&mut self) {
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
                forget_written(self.0, self.1);
            }
        }
        let _free = Free(mem, bytes);
        let pages = [0, 1, 2, FAR];
        let ranges = [(mem, mem + PAGE), (mem + 2 * PAGE, mem + 3 * PAGE)];

        let plant = |pages: &[usize]| {
            forget_written(mem, bytes);
            for &page in pages {
                unsafe { ((mem + page * PAGE + 8) as *mut u64).write_volatile(page as u64 + 1) };
            }
        };
        // A noted page counts. The asking number on the note can be older
        // than the number `writes` returns when a later phase of `ask_once`
        // moves the asking forward. Forgetting first makes an old note
        // from the other switch setting not count as this write.
        let reported = |pages: &[usize]| -> Vec<usize> {
            let mut out = Vec::new();
            for &page in pages {
                let start = mem + page * PAGE;
                let Some((_, written)) = writes(start, start + PAGE, false) else {
                    continue;
                };
                if written.iter().any(|&(p, _)| p == start / PAGE) {
                    out.push(page);
                }
            }
            out
        };

        for port in [false, true] {
            for lean in [false, true] {
                for parallel in [false, true] {
                    PORT_JOURNAL_IN_TEST.set(port);
                    ASK_ONCE_LEAN_IN_TEST.set(Some(lean));
                    PREP_WATCH_PARALLEL_IN_TEST.set(Some(parallel));
                    let mut seen = Vec::new();
                    for on in [false, true] {
                        ASK_HOLD_RANGES_IN_TEST.set(Some(on));
                        ask_once_end();
                        plant(&pages);
                        ask_once(&ranges);
                        seen.push(reported(&pages));
                        ask_once_end();
                    }
                    assert_eq!(
                        seen[0], seen[1],
                        "port {port} lean {lean} parallel {parallel}: switch on and off differed"
                    );
                    assert_eq!(
                        seen[0], pages,
                        "port {port} lean {lean} parallel {parallel}: a write in the gap or beside the asking was lost"
                    );
                }
            }
        }
    }

    #[test]
    fn ask_once_counters_track_unused_ranges_and_pages() {
        let _turn = ask_once_turn();
        const PAGES: usize = 6;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGES * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(mem != 0 && mem.is_multiple_of(PAGE));

        TRACK_ASK_ONCE_IN_TEST.set(true);
        ASK_ONCE_LEAN_IN_TEST.set(Some(false));
        let _ = ask_once_counters();

        // Two ranges separated by a 3-page gap: legacy bridges them into 5 pages in `ahead`.
        let ranges = [(mem, mem + PAGE), (mem + 4 * PAGE, mem + 5 * PAGE)];
        ask_once(&ranges);
        // Only query the first range; the second range and the 3-page gap go unused.
        assert!(writes(mem, mem + PAGE, true).is_some());
        ask_once_end();

        let [calls, pages, clean, unused_ranges, unused_pages] = ask_once_counters();
        assert_eq!(calls, 1);
        assert_eq!(pages, 5);
        assert_eq!(clean, 0);
        assert_eq!(unused_ranges, 1);
        assert_eq!(unused_pages, 4);

        ASK_ONCE_LEAN_IN_TEST.set(None);
        TRACK_ASK_ONCE_IN_TEST.set(false);
        unsafe { VirtualFree(mem as *mut _, 0, MEM_RELEASE) };
        forget_written(mem, PAGES * PAGE);
    }

    #[test]
    fn guard_answer_lean_switch_defaults_off() {
        assert!(!guard_answer_lean_from(None));
        assert!(!guard_answer_lean_from(Some("")));
        assert!(!guard_answer_lean_from(Some("0")));
        assert!(!guard_answer_lean_from(Some("true")));
        assert!(guard_answer_lean_from(Some("1")));
        assert!(guard_answer_lean_from(Some(" 1 ")));
        if std::env::var_os("VICTORY_GUARD_ANSWER_LEAN").is_none() {
            assert!(!guard_answer_lean());
        }
    }

    #[test]
    fn guard_answer_lean_avoids_journal_mut_and_reuses_view_per_submission() {
        super::LIGHT_MODE_IN_TEST.set(Some(0));
        use std::sync::atomic::Ordering::Relaxed;
        let _turn = ask_once_turn();
        const BLOCKS: usize = 136; // > 2 u64 bitmap words (128 blocks)
        let size = BLOCKS * BLOCK;
        let (section, view, alias) = two_views(size);
        let _ = crate::refresh_split::take_guard_lean_counts();

        with_guard_answer_lean_for_test(true, || {
            let j_alone_0 = PORT7[P7_ALONE].load(Relaxed);
            // First ask: protects all 136 blocks, notes pages under shard locks (NO journal_mut!).
            let (t1, w1) = writes(view, view + size, true).expect("view");
            assert_eq!(w1.len(), BLOCKS);
            assert_eq!(PORT7[P7_ALONE].load(Relaxed), j_alone_0, "shard noting must avoid journal_mut");
            let counts1 = crate::refresh_split::take_guard_lean_counts();
            assert!(counts1[crate::refresh_split::GuardLeanStat::ShardNoted as usize] >= 1);

            // Second ask (all clean): takes only shared GUARDS lock and NO journal_mut!
            let alone_before = ALONE_IN_TEST.get();
            let (t2, w2) = writes(view, view + size, true).expect("clean view");
            assert!(t2 >= t1);
            assert_eq!(w2, w1);
            assert_eq!(ALONE_IN_TEST.get(), alone_before, "clean big range must use shared guard lock");
            assert_eq!(PORT7[P7_ALONE].load(Relaxed), j_alone_0, "empty answer must avoid journal_mut");
            let counts2 = crate::refresh_split::take_guard_lean_counts();
            assert!(counts2[crate::refresh_split::GuardLeanStat::SharedAnswered as usize] >= 1);
            assert!(counts2[crate::refresh_split::GuardLeanStat::NoNoteShared as usize] >= 1);

            // Within a submission (ask_once): first dirty ask records view_ahead; second ask of sub-range
            // reuses view_ahead without calling guard()!
            unsafe { ((alias + 68 * BLOCK + 16) as *mut u64).write_volatile(0x55AA) };
            ask_once_for_submit(&[(view, view + size)]);
            let j_alone_after_ao = PORT7[P7_ALONE].load(Relaxed);
            let alone_before_sub = ALONE_IN_TEST.get();
            let (t3, w3) = writes(view, view + size, true).expect("dirty view in submission");
            assert!(ALONE_IN_TEST.get() > alone_before_sub, "first dirty ask in submission guards");
            assert_eq!(PORT7[P7_ALONE].load(Relaxed), j_alone_after_ao, "first ask uses shard locks");
            assert!(w3.iter().any(|&(p, tick)| p == view / PAGE + 68 && tick == t3));

            let alone_before_reuse = ALONE_IN_TEST.get();
            let (t4, w4) = writes(view + 64 * BLOCK, view + 72 * BLOCK, true).expect("reused sub-range");
            assert_eq!(t4, t3);
            assert_eq!(ALONE_IN_TEST.get(), alone_before_reuse, "reused sub-range must not take guard lock");
            assert!(w4.iter().any(|&(p, tick)| p == view / PAGE + 68 && tick == t3));
            let counts3 = crate::refresh_split::take_guard_lean_counts();
            assert!(counts3[crate::refresh_split::GuardLeanStat::ViewAheadRecorded as usize] >= 1);
            assert!(counts3[crate::refresh_split::GuardLeanStat::ViewAheadHit as usize] >= 1);

            // Our own write (`wrote`) through alias invalidates view_ahead, so next ask sees it.
            unsafe { ((alias + 100 * BLOCK + 8) as *mut u64).write_volatile(0x77BB) };
            wrote(alias + 100 * BLOCK + 8, 8);
            let (t5, w5) = writes(view + 96 * BLOCK, view + 104 * BLOCK, true).expect("post-wrote view");
            assert!(t5 > t3);
            assert!(w5.iter().any(|&(p, tick)| p == view / PAGE + 100 && tick == t5));
            ask_once_end();
        });

        drop_views(section, &[view, alias], size);
    }

    #[test]
    fn guard_answer_lean_handles_holes_and_remapped_views() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let _turn = ask_once_turn();
        const BLOCKS: usize = 70; // > 1 u64 bitmap word
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (BLOCKS * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| unsafe {
            VirtualFree(
                (p + block * BLOCK) as *mut _,
                BLOCK,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            );
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                (p + block * BLOCK) as *const _,
                (block * BLOCK) as u64,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let v0 = map(0);
        let (from, to) = (p, p + BLOCKS * BLOCK);
        ABSENT_FRAME_IN_TEST.set(true);
        HOLES_UNLOCKED_IN_TEST.set(true);
        with_guard_answer_lean_for_test(true, || {
            let mut out = Vec::new();
            assert!(guard_at_into(from, to, 10, 1, false, &mut out));
            assert_eq!(out.len(), BLOCKS);
            // Frame 10 again: holes queried unlocked or noted -> answered shared, empty.
            let alone = ALONE_IN_TEST.get();
            assert!(guard_at_into(from, to, 10, 1, false, &mut out));
            assert!(out.is_empty());
            assert_eq!(ALONE_IN_TEST.get(), alone);
            // Same frame 10 again: holes noted -> answered shared without queries.
            assert!(guard_at_into(from, to, 10, 1, false, &mut out));
            assert!(out.is_empty());
            assert_eq!(ALONE_IN_TEST.get(), alone);
            // Map block 66 (in second bitmap word) without notification, advance to frame 11:
            let v66 = map(66);
            assert!(guard_at_into(from, to, 11, 1, false, &mut out));
            assert_eq!(out, [p / PAGE + 66]);
            unsafe { UnmapViewOfFile2(GetCurrentProcess(), v66, MEM_PRESERVE_PLACEHOLDER) };
        });
        HOLES_UNLOCKED_IN_TEST.set(false);
        ABSENT_FRAME_IN_TEST.set(false);
        title_memory_remapped(from, BLOCKS * BLOCK);
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), v0, MEM_PRESERVE_PLACEHOLDER);
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    #[test]
    fn guard_answer_lean_concurrent_writes_and_aliased_views_never_lose_a_write() {
        for views_count in [1usize, 3] {
            for port_guard_on in [false, true] {
                with_guard_answer_lean_for_test(true, || {
                    PORT_GUARD_IN_TEST.set(port_guard_on);
                    const BLOCKS: usize = 8;
                    const SIZE: usize = BLOCKS * BLOCK;
                    const WRITERS: usize = 4;
                    const READERS: usize = 4;
                    const ROUNDS: u64 = 300;

                    let (section, v0, v1) = two_views(SIZE);
                    let v2 = if views_count == 3 {
                        // SAFETY: third view of the same fresh pagefile section.
                        unsafe {
                            let v = windows_sys::Win32::System::Memory::MapViewOfFile(
                                section as *mut _,
                                windows_sys::Win32::System::Memory::FILE_MAP_WRITE,
                                0,
                                0,
                                SIZE,
                            )
                            .Value as usize;
                            assert_ne!(v, 0);
                            crate::inplace::title_memory_view(v, SIZE, section, 0);
                            v
                        }
                    } else {
                        0
                    };
                    let mut views = vec![v0];
                    if views_count >= 3 {
                        views.push(v1);
                        views.push(v2);
                    }
                    let expected: Vec<Vec<std::sync::atomic::AtomicU64>> = (0..BLOCKS)
                        .map(|_| (0..WRITERS).map(|_| std::sync::atomic::AtomicU64::new(0)).collect())
                        .collect();
                    for &view in &views {
                        assert!(writes(view, view + SIZE, true).is_some());
                    }

                    std::thread::scope(|s| {
                        for w in 0..WRITERS {
                            let views = &views;
                            let expected = &expected;
                            s.spawn(move || {
                                with_guard_answer_lean_for_test(true, || {
                                    PORT_GUARD_IN_TEST.set(port_guard_on);
                                    let mut seed = (w as u64).wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                                    let mut seq = [0u64; BLOCKS];
                                    for round in 0..ROUNDS {
                                        seed = seed
                                            .wrapping_mul(6364136223846793005)
                                            .wrapping_add(1442695040888963407);
                                        let b = ((seed >> 33) as usize) % BLOCKS;
                                        let view = views[((seed >> 49) as usize) % views.len()];
                                        seq[b] += 1;
                                        let val = seq[b];
                                        let ptr = (view + b * BLOCK + w * 8) as *mut u64;
                                        // SAFETY: 8-byte aligned slot inside our mapped view.
                                        unsafe { ptr.write_volatile(val) };
                                        expected[b][w].store(val, std::sync::atomic::Ordering::Release);
                                        if round % 8 == 0 {
                                            std::thread::yield_now();
                                        }
                                    }
                                    PORT_GUARD_IN_TEST.set(false);
                                });
                            });
                        }
                        for r in 0..READERS {
                            let views = &views;
                            let expected = &expected;
                            s.spawn(move || {
                                with_guard_answer_lean_for_test(true, || {
                                    PORT_GUARD_IN_TEST.set(port_guard_on);
                                    let mut seen = vec![[0u64; WRITERS]; BLOCKS];
                                    let mut last_asked = vec![[0u64; BLOCKS]; views.len()];
                                    let mut seed = (r as u64 + 17).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                                    for _ in 0..ROUNDS {
                                        seed = seed
                                            .wrapping_mul(6364136223846793005)
                                            .wrapping_add(1442695040888963407);
                                        let vi = ((seed >> 33) as usize) % views.len();
                                        let view = views[vi];
                                        let b0 = ((seed >> 41) as usize) % BLOCKS;
                                        let b1 = (b0 + 1 + (((seed >> 49) as usize) % (BLOCKS - b0))).min(BLOCKS);
                                        let want: Vec<[u64; WRITERS]> = (b0..b1)
                                            .map(|b| std::array::from_fn(|w| expected[b][w].load(std::sync::atomic::Ordering::Acquire)))
                                            .collect();
                                        let (now, written) = writes(view + b0 * BLOCK, view + b1 * BLOCK, true).expect("view");
                                        let base_page = view / PAGE;
                                        for (page, w_ask) in written {
                                            let b = page - base_page;
                                            if w_ask > last_asked[vi][b] {
                                                for w in 0..WRITERS {
                                                    let ptr = (view + b * BLOCK + w * 8) as *const u64;
                                                    // SAFETY: 8-byte aligned slot inside our mapped view.
                                                    let got = unsafe { ptr.read_volatile() };
                                                    seen[b][w] = seen[b][w].max(got);
                                                }
                                                last_asked[vi][b] = w_ask;
                                            }
                                        }
                                        for b in b0..b1 {
                                            if last_asked[vi][b] == 0 {
                                                last_asked[vi][b] = now;
                                            }
                                            for w in 0..WRITERS {
                                                assert!(
                                                    seen[b][w] >= want[b - b0][w],
                                                    "missed write (port_guard={port_guard_on}): view {vi} block {b} writer {w}: seen {} < want {}",
                                                    seen[b][w],
                                                    want[b - b0][w]
                                                );
                                            }
                                        }
                                    }
                                    PORT_GUARD_IN_TEST.set(false);
                                });
                            });
                        }
                    });
                    PORT_GUARD_IN_TEST.set(false);
                    let to_drop = if views_count == 3 { vec![v0, v1, v2] } else { vec![v0, v1] };
                    drop_views(section, &to_drop, SIZE);
                });
            }
        }
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{PAGE, by_range, title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// Addresses only these tests hold (nothing is read there).
    const HERE: usize = 0x7e00_0000_0000;

    #[test]
    fn batched_remaps_protect_each_range_and_leave_the_gap_readable() {
        let at = HERE + 32 * PAGE;
        let guard = super::title_memory_remapping_ranges(&[(at, PAGE), (at + 3 * PAGE, PAGE)]);
        assert!(super::title_memory_reading_now(at, PAGE).is_none());
        assert!(super::title_memory_reading_now(at + 3 * PAGE, PAGE).is_none());
        if by_range() {
            assert!(super::title_memory_reading_now(at + PAGE, PAGE).is_some());
        }
        drop(guard);
        assert!(super::title_memory_reading_now(at, PAGE).is_some());
        assert!(super::title_memory_reading_now(at + 3 * PAGE, PAGE).is_some());
    }

    /// A change of mapping waits for a read in place of its bytes that is
    /// under way, and such a read waits for the change.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading(HERE + PAGE / 2, PAGE);
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping(HERE + PAGE, PAGE);
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping(HERE, 2 * PAGE);
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading(HERE + PAGE + 16, 16);
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }

    /// Reads and changes whose bytes do not meet do not wait for each other,
    /// and a change waiting for a read keeps new reads of its bytes out (but
    /// not of others).
    #[test]
    fn reads_and_remappings_of_other_bytes_go_on() {
        if !by_range() {
            return; // VICTORY_MAPPING_RANGES=0: one lock over all of it
        }
        let at = HERE + 16 * PAGE;
        let reading = title_memory_reading(at, PAGE);
        // Another page changes while the read is under way, and another
        // read goes on while that change is.
        let (done, finished) = mpsc::channel();
        std::thread::spawn(move || {
            let changing = title_memory_remapping(at + PAGE, PAGE);
            let (read, was_read) = mpsc::channel();
            std::thread::spawn(move || {
                let _reading = title_memory_reading(at + 2 * PAGE, PAGE);
                read.send(()).unwrap();
            });
            let other = was_read.recv_timeout(Duration::from_secs(10)).is_ok();
            drop(changing);
            done.send(other).unwrap();
        });
        assert_eq!(finished.recv_timeout(Duration::from_secs(10)), Ok(true), "kept apart though their bytes do not meet");
        // A change of the read's page waits, and keeps a new read of its
        // bytes out meanwhile; a read elsewhere is not kept out.
        let changed = Arc::new(AtomicBool::new(false));
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                let _changing = title_memory_remapping(at, PAGE);
                changed.store(true, Ordering::SeqCst);
            })
        };
        while !super::spans().changes.iter().any(|c| c.1 == at) {
            std::thread::yield_now();
        }
        assert!(super::title_memory_reading_now(at + 8, 8).is_none(), "a read began over a change that waits");
        assert!(super::title_memory_reading_now(at + 3 * PAGE, 8).is_some());
        std::thread::sleep(Duration::from_millis(50));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
    }

    #[test]
    fn page_writes_default_enables_guards_and_texture_slots() {
        assert_eq!(super::page_writes() & 3, 3);
        assert!(super::plain_texture_writes());
    }

    #[test]
    fn map_skip_same_is_on_by_default_and_parses_env() {
        assert!(super::parse_map_skip_same(None));
        assert!(super::parse_map_skip_same(Some("")));
        assert!(!super::parse_map_skip_same(Some("0")));
        assert!(!super::parse_map_skip_same(Some(" 0 ")));
        assert!(super::parse_map_skip_same(Some("1")));
        assert!(super::parse_map_skip_same(Some(" 1 ")));
    }

    #[test]
    fn uncovered_notices_are_counted_and_spared_under_switch() {
        use super::*;
        let addr = 0x7fa0_0000_0000usize;
        let before = super::title_memory_redundant_snapshot();
        super::MAP_SKIP_SAME_IN_TEST.set(Some(false));
        let alone_before = ALONE_IN_TEST.get();
        title_memory_remapped(addr, BLOCK);
        assert!(ALONE_IN_TEST.get() > alone_before, "default takes exclusive lock");
        let after_off = super::title_memory_redundant_snapshot();
        assert!(after_off[MapRedundant::UncoveredNotice as usize] > before[MapRedundant::UncoveredNotice as usize]);

        super::MAP_SKIP_SAME_IN_TEST.set(Some(true));
        let alone_before = ALONE_IN_TEST.get();
        title_memory_remapped(addr, BLOCK);
        assert_eq!(ALONE_IN_TEST.get(), alone_before, "switch spares exclusive lock for uncovered range");
        let after_on = super::title_memory_redundant_snapshot();
        assert!(after_on[MapRedundant::UncoveredNotice as usize] > after_off[MapRedundant::UncoveredNotice as usize]);

        // Covered by a texture span: no longer counted as uncovered.
        crate::descriptor::host::note_texture_span(addr as u64, (addr + BLOCK) as u64);
        let before_cov = super::title_memory_redundant_snapshot();
        title_memory_remapped(addr, BLOCK);
        let after_cov = super::title_memory_redundant_snapshot();
        assert_eq!(
            after_cov[MapRedundant::UncoveredNotice as usize],
            before_cov[MapRedundant::UncoveredNotice as usize]
        );
        super::MAP_SKIP_SAME_IN_TEST.set(None);
    }

    #[test]
    fn same_protect_is_counted_when_protection_already_matches() {
        use super::*;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                BLOCK,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READONLY,
            )
        } as usize;
        assert_ne!(p, 0);
        let before = super::title_memory_redundant_snapshot();
        {
            let g = guards_by(By::Other);
            protect_here(&g, p / BLOCK, p / BLOCK + 1, false);
        }
        let after = super::title_memory_redundant_snapshot();
        assert!(after[MapRedundant::SameProtect as usize] > before[MapRedundant::SameProtect as usize]);

        // Restore to RW directly on the OS, then open_here sees old == PAGE_READWRITE.
        let mut old = 0;
        assert_ne!(unsafe { VirtualProtect(p as *const _, BLOCK, PAGE_READWRITE, &mut old) }, 0);
        let before_open = super::title_memory_redundant_snapshot();
        {
            let g = guards_by(By::Other);
            assert_ne!(open_here(&g, p, p + BLOCK), 0);
        }
        let after_open = super::title_memory_redundant_snapshot();
        assert!(
            after_open[MapRedundant::SameProtect as usize]
                > before_open[MapRedundant::SameProtect as usize]
        );
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }
}

/// Renderer port #7 ([`port_journal`]): the journal's notes in 64 parts.
#[cfg(test)]
mod port7_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use windows_sys::Win32::System::Memory::*;

    fn rng(seed: &mut u64, n: usize) -> usize {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as usize % n.max(1)
    }

    #[test]
    fn parts_pieces_and_ranges_agree() {
        const P: usize = 1 << SHARD_SHIFT;
        assert_eq!(shards_of(0, 0), 0);
        assert_eq!(shards_of(0, 1), 1);
        assert_eq!(shards_of(P - 1, P + 1), 0b11);
        assert_eq!(shards_of(63 * P, 65 * P), 1 << 63 | 1);
        assert_eq!(shards_of(5, 5 + SHARDS * P), u64::MAX);
        assert_eq!(
            pieces(P - 2, 2 * P + 3),
            Some(vec![(P - 2, P), (P, 2 * P), (2 * P, 2 * P + 3)])
        );
        assert_eq!(pieces(0, 1 << 40), None);
        let notes = Notes::new();
        let mut want: BTreeMap<usize, u64> = BTreeMap::new();
        let mut seed = 7;
        for n in 1..4000u64 {
            let page = rng(&mut seed, 70 * P);
            let mut held = notes.hold(shards_of_pages([page]), true);
            held.note(page, n);
            want.insert(page, n);
        }
        for _ in 0..500 {
            let first = rng(&mut seed, 70 * P);
            let last = first + rng(&mut seed, 3 * P);
            let expected: Vec<(usize, u64)> =
                want.range(first..last).map(|(&p, &w)| (p, w)).collect();
            assert_eq!(
                notes.range(first, last),
                expected,
                "{first}..{last} a part at a time"
            );
            assert_eq!(
                notes.hold(shards_of(first, last), false).range(first, last),
                expected,
                "{first}..{last} held"
            );
        }
        assert_eq!(
            notes.range(0, usize::MAX / 2),
            want.iter().map(|(&p, &w)| (p, w)).collect::<Vec<_>>()
        );
        assert_eq!(
            notes.hold(u64::MAX, false).range(0, usize::MAX / 2).len(),
            want.len()
        );
    }

    #[test]
    fn notes_only_go_up() {
        let mut s = Shard::new();
        assert_eq!(s.note(3, 9), 0);
        assert_eq!(s.note(3, 5), 9);
        assert_eq!(s.written[&3], 9);
        assert_eq!(s.note(3, 12), 9);
        assert_eq!(s.note(3, 10), 12);
        assert_eq!(s.written[&3], 12);
    }

    #[test]
    fn a_fresh_number_sees_every_lower_note_and_nobody_deadlocks() {
        const P: usize = 1 << SHARD_SHIFT;
        const THREADS: usize = 8;
        const ROUNDS: usize = 3000;
        static NOTES: Notes = Notes::new();
        static NUMBER: AtomicU64 = AtomicU64::new(0);
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            type Read = (usize, usize, u64, Vec<(usize, u64)>);
            let logs: Vec<(Vec<(usize, u64)>, Vec<Read>)> = std::thread::scope(|s| {
                let all: Vec<_> = (0..THREADS)
                    .map(|t| {
                        s.spawn(move || {
                            let mut seed = t as u64 * 104_729 + 3;
                            let (mut noted, mut read) = (Vec::new(), Vec::new());
                            for _ in 0..ROUNDS {
                                let first = rng(&mut seed, 200 * P);
                                if rng(&mut seed, 2) == 0 {
                                    let p0 = first + rng(&mut seed, P);
                                    let p1 = first + rng(&mut seed, 3 * P);
                                    let mut held = NOTES.hold(shards_of_pages([p0, p1]), true);
                                    let now = NUMBER.fetch_add(1, Relaxed) + 1;
                                    held.note(p0, now);
                                    held.note(p1, now);
                                    noted.push((p0, now));
                                    noted.push((p1, now));
                                } else {
                                    let last = first + 1 + rng(&mut seed, 3 * P);
                                    let held = NOTES.hold(shards_of(first, last), false);
                                    let now = NUMBER.fetch_add(1, Relaxed) + 1;
                                    let got = held.range(first, last);
                                    read.push((first, last, now, got));
                                }
                            }
                            (noted, read)
                        })
                    })
                    .collect();
                all.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let _ = done.send(logs);
        });
        let logs = wait
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("deadlock or stall");
        let mut by_page: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
        for (noted, _) in &logs {
            for &(page, now) in noted {
                by_page.entry(page).or_default().push(now);
            }
        }
        for v in by_page.values_mut() {
            v.sort_unstable();
        }
        for (_, reads) in &logs {
            for (first, last, now, got) in reads {
                let got: BTreeMap<usize, u64> = got.iter().copied().collect();
                for (&page, nums) in by_page.range(*first..*last) {
                    if let Some(&want) = nums.iter().rfind(|&&n| n < *now) {
                        let seen = got.get(&page).copied().unwrap_or(0);
                        assert!(
                            seen >= want,
                            "page {page}: read at {now} saw {seen}, missed note at {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn no_write_is_lost_with_the_switch_on_or_mixed() {
        let _turn = super::tests::ask_once_turn();
        const PAGES: usize = 48;
        const HALF: usize = PAGES / 2;
        const THREADS: usize = 6;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        for port in [1, 0] {
            // SAFETY: fresh write-watched reservation freed at end of iteration.
            let at = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    PAGES * PAGE,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            } as usize;
            assert!(at != 0 && at.is_multiple_of(PAGE));
            let shared_before = PORT7[P7_SHARED_NOTES].load(Relaxed);
            let skipped_before = PORT7[P7_SKIPPED].load(Relaxed);
            std::thread::scope(|s| {
                for t in 0..THREADS {
                    s.spawn(move || {
                        PORT_JOURNAL_IN_TEST.set(port == 1 || t % 2 == 0);
                        let mut last = [0u64; HALF];
                        let mut seed = t as u64 * 7919 + 1;
                        for _ in 0..2500 {
                            let page = rng(&mut seed, HALF);
                            let from = page - rng(&mut seed, page.min(8) + 1);
                            let to = page + 1 + rng(&mut seed, (HALF - page).min(8));
                            // SAFETY: committed memory of ours.
                            unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                            let (now, written) =
                                writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                            let number = written
                                .iter()
                                .find(|w| w.0 == at / PAGE + page)
                                .map_or(0, |w| w.1);
                            assert!(
                                number > last[page],
                                "page {page}: {number} is not after {}",
                                last[page]
                            );
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            if rng(&mut seed, 16) == 0 {
                                wrote(at + page * PAGE, 8);
                                ask_ahead_done();
                            }
                        }
                        PORT_JOURNAL_IN_TEST.set(false);
                    });
                }
                for t in 0..2 {
                    s.spawn(move || {
                        PORT_JOURNAL_IN_TEST.set(port == 1 || t == 0);
                        let mut seed = t as u64 * 31 + 5;
                        for _ in 0..3000 {
                            let page = HALF + rng(&mut seed, HALF);
                            let to = (page + 1 + rng(&mut seed, 4)).min(PAGES);
                            let _ = writes(at + page * PAGE, at + to * PAGE, false);
                        }
                        PORT_JOURNAL_IN_TEST.set(false);
                    });
                }
                s.spawn(move || {
                    let mut last = [0u64; HALF];
                    let mut seed = 99;
                    for round in 0..400 {
                        PORT_JOURNAL_IN_TEST.set(port == 1 || round % 2 == 0);
                        let before: Vec<usize> = (0..3).map(|_| rng(&mut seed, HALF)).collect();
                        for &p in &before {
                            // SAFETY: committed memory of ours.
                            unsafe {
                                ((at + (HALF + p) * PAGE) as *mut u64).write_volatile(round)
                            };
                        }
                        let ranges: Vec<(usize, usize)> = (0..4)
                            .map(|k| {
                                (
                                    at + (HALF + k * 6) * PAGE,
                                    at + (HALF + k * 6 + 6) * PAGE,
                                )
                            })
                            .collect();
                        ask_once(&ranges);
                        let told = rng(&mut seed, HALF);
                        // SAFETY: committed memory of ours.
                        unsafe {
                            ((at + (HALF + told) * PAGE + 64) as *mut u64).write_volatile(round)
                        };
                        wrote(at + (HALF + told) * PAGE + 64, 8);
                        let mut read: Vec<usize> = before.iter().copied().chain([told]).collect();
                        read.sort_unstable();
                        read.dedup();
                        for p in read {
                            let (now, written) =
                                writes(at + (HALF + p) * PAGE, at + (HALF + p + 1) * PAGE, false)
                                    .expect("write-watched");
                            let number = written
                                .iter()
                                .find(|w| w.0 == at / PAGE + HALF + p)
                                .map_or(0, |w| w.1);
                            assert!(
                                number > last[p],
                                "round {round}, page {p}: {number} is not after {}",
                                last[p]
                            );
                            last[p] = now;
                        }
                        ask_ahead_done();
                        ask_once_end();
                    }
                    PORT_JOURNAL_IN_TEST.set(false);
                });
            });
            assert!(
                PORT7[P7_SHARED_NOTES].load(Relaxed) > shared_before,
                "the shared notings ran"
            );
            assert!(
                PORT7[P7_SKIPPED].load(Relaxed) > skipped_before,
                "needless takings alone were left out"
            );
            // SAFETY: the reservation made above.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
            tests::forget_written(at, PAGES * PAGE);
        }
    }

    #[test]
    fn notes_all_at_most_and_range_unchanged_since_track_new_writes() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let _turn = super::ask_once_turn();
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        };
        assert!(!base.is_null());
        let at = base as usize;
        ask_once(&[(at, at + 2 * PAGE)]);
        let tick1 = journal().ahead_asked;
        assert!(range_unchanged_since(at, at + 2 * PAGE, tick1).is_none());
        ask_once_end();

        // Next ask_once with no writes: range_unchanged_since reports clean and advances tick.
        ask_once(&[(at, at + 2 * PAGE)]);
        let tick2 = range_unchanged_since(at, at + 2 * PAGE, tick1).expect("no writes since tick1");
        assert!(tick2 > tick1);
        ask_once_end();

        // Write to page 1: next ask_once detects it and range_unchanged_since returns None.
        unsafe { ((at + PAGE + 16) as *mut u8).write_volatile(0x42) };
        ask_once(&[(at, at + 2 * PAGE)]);
        assert!(range_unchanged_since(at, at + 2 * PAGE, tick2).is_none());
        // Page 0 alone is still unchanged.
        assert!(range_unchanged_since(at, at + PAGE, tick2).is_some());
        ask_once_end();

        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
        tests::forget_written(at, 2 * PAGE);
    }

    #[test]
    fn prep_watch_parallel_switch_defaults_off() {
        assert!(!prep_watch_parallel_from(None));
        assert!(!prep_watch_parallel_from(Some("")));
        assert!(!prep_watch_parallel_from(Some("0")));
        assert!(prep_watch_parallel_from(Some("1")));
        assert!(prep_watch_parallel_from(Some(" 1 ")));
    }

    #[test]
    fn prep_watch_parallel_ask_once_and_ask_ahead_match_sequential() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let _turn = super::ask_once_turn();

        // Reserve > AHEAD_GAP (8 MiB) + 4 pages so endpoints stay in distinct groups even with AHEAD_GAP.
        let total_pages = AHEAD_GAP + 6;
        let base_a = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                total_pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(base_a != 0 && base_a.is_multiple_of(PAGE));
        let base_b = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(base_b != 0 && base_b.is_multiple_of(PAGE));
        // Non-write-watched allocation mixed in to exercise fallback / bisecting.
        let plain = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(plain != 0 && plain.is_multiple_of(PAGE));

        let r1 = (base_a, base_a + PAGE);
        let r2 = (base_a + 2 * PAGE, base_a + 3 * PAGE);
        let r3 = (base_a + (AHEAD_GAP + 4) * PAGE, base_a + (AHEAD_GAP + 5) * PAGE);
        let r4 = (base_b, base_b + PAGE);
        let r_plain = (plain, plain + PAGE);
        let all_ranges = [r1, r2, r3, r4, r_plain];

        let query_dirty = |ranges: &[(usize, usize)], last_ticks: &mut [u64]| -> Vec<Vec<usize>> {
            ranges
                .iter()
                .enumerate()
                .map(|(i, &(s, e))| {
                    let Some((now, pages)) = writes(s, e, false) else {
                        return Vec::new();
                    };
                    let prev = last_ticks[i];
                    last_ticks[i] = now;
                    pages
                        .into_iter()
                        .filter_map(|(p, w)| (w > prev).then_some(p))
                        .collect()
                })
                .collect()
        };

        TRACK_ASK_ONCE_IN_TEST.set(true);
        let _ = ask_once_counters();
        let _ = ask_once_parallel_groups();

        for port in [false, true] {
            PORT_JOURNAL_IN_TEST.set(port);
            for lean in [false, true] {
                ASK_ONCE_LEAN_IN_TEST.set(Some(lean));

                let mut seq_result = Vec::new();
                let mut par_result = Vec::new();

                for parallel in [false, true] {
                    // Drain any residual dirty bits before the comparison round.
                    ask_once(&all_ranges);
                    ask_once_end();
                    let _ = ask_once_counters();
                    let _ = ask_once_parallel_groups();
                    let mut ticks = [0u64; 4];
                    let _ = query_dirty(&[r1, r2, r3, r4], &mut ticks);

                    // Touch specific pages across multiple disjoint groups: r1, r3, r4 (leave r2 clean).
                    unsafe {
                        ((r1.0 + 16) as *mut u64).write_volatile(0xA1);
                        ((r3.0 + 32) as *mut u64).write_volatile(0xA3);
                        ((r4.0 + 48) as *mut u64).write_volatile(0xA4);
                    }

                    with_prep_watch_parallel_for_test(parallel, || {
                        ask_once(&all_ranges);
                        assert!(ask_once_kept());
                        // Redundant ask_ahead / ask_ahead_done while ask_once stands must preserve ask_once.
                        ask_ahead(&[r1, r3, r4]);
                        let dirty_before_wrote = query_dirty(&[r1, r2, r3, r4], &mut ticks);

                        // Simulated CPU copy writes r2 while ask_once stands.
                        unsafe { ((r2.0 + 24) as *mut u64).write_volatile(0xB2) };
                        wrote(r2.0 + 24, 8);
                        let dirty_after_wrote = query_dirty(&[r2], &mut ticks[1..2]);
                        ask_ahead_done();
                        ask_once_end();
                        assert!(!ask_once_kept());

                        // After ask_once_end, ask_ahead works across disjoint groups when !kept.
                        unsafe {
                            ((r1.0 + 64) as *mut u64).write_volatile(0xC1);
                            ((r3.0 + 64) as *mut u64).write_volatile(0xC3);
                        }
                        ask_ahead(&[r1, r3]);
                        let dirty_post_ahead = query_dirty(&[r1, r2, r3], &mut ticks[..3]);
                        ask_ahead_done();

                        let got = (dirty_before_wrote, dirty_after_wrote, dirty_post_ahead);
                        if !parallel {
                            seq_result = vec![got];
                        } else {
                            par_result = vec![got];
                        }
                    });

                    let [calls, pages, _, _, _] = ask_once_counters();
                    assert!(calls >= 3, "expected kernel ask_once calls, got {calls}");
                    assert!(pages >= 4, "expected queried pages, got {pages}");
                    let par_groups = ask_once_parallel_groups();
                    if parallel {
                        assert!(par_groups >= 2, "expected parallel disjoint groups, got {par_groups}");
                    } else {
                        assert_eq!(par_groups, 0);
                    }
                }
                assert_eq!(par_result, seq_result, "port={port}, lean={lean}");
            }
        }

        ASK_ONCE_LEAN_IN_TEST.set(None);
        PORT_JOURNAL_IN_TEST.set(false);
        TRACK_ASK_ONCE_IN_TEST.set(false);
        unsafe {
            VirtualFree(base_a as *mut _, 0, MEM_RELEASE);
            VirtualFree(base_b as *mut _, 0, MEM_RELEASE);
            VirtualFree(plain as *mut _, 0, MEM_RELEASE);
        }
        tests::forget_written(base_a, total_pages * PAGE);
        tests::forget_written(base_b, 2 * PAGE);
        tests::forget_written(plain, PAGE);
    }
}
