//! What shaders write to write-combining title memory is left on the card
//! (`VICTORY_SKIP_WC_BACK=1`; off by default).
//!
//! Memory the title reserves write-combined (console protection bit 0x400)
//! is memory its CPU writes and does not read back: what shaders write there
//! need not come back from the card's copy into title memory. kl132: some
//! 1,340 pieces of card copies (47 MB) were fetched and landed a frame, the
//! card 13 ms a frame fetching them inside the flights and the thread that
//! lands them ~29 ms; nearly all of them in such memory. Buffers under
//! `VICTORY_SKIP_WC_MIN_KB` (1024 by default) are still fetched: leaving the
//! small ones on the card left rooms dark and frames black elsewhere.
//!
//! With the switch the card still compares those ranges after the lists (so
//! its hashes stay current), but their flagged pieces are neither fetched
//! nor landed: the CPU's side of such a copy keeps what it held.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Title reservations asked write-combined: base -> length.
static WC: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// Since the last frame line: pieces and bytes left on the card.
pub(crate) static SKIPPED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `VICTORY_SKIP_WC_BACK=1`: on; off by default.
pub(crate) fn skip_wc_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_SKIP_WC_BACK").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!(
                min_kb = min_bytes() >> 10,
                "what shaders write to write-combining title memory is left on the card, not fetched back (VICTORY_SKIP_WC_BACK=1)"
            );
        }
        on
    })
}

/// `VICTORY_SKIP_WC_MIN_KB` (1024 by default), in bytes.
fn min_bytes() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_SKIP_WC_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024)
            .saturating_mul(1024)
    })
}

/// The title reserved `[at, at + len)` with console protection `protect`.
/// A reservation that is not write-combining takes the place of any noted
/// before over the same addresses (memory given up and reserved again).
pub fn title_memory_reserved(at: usize, len: usize, protect: u32) {
    if at == 0 || len == 0 || !skip_wc_back() {
        return;
    }
    note(&mut WC.lock().unwrap_or_else(|e| e.into_inner()), at, len, protect & 0x400 != 0);
}

fn note(map: &mut BTreeMap<usize, usize>, at: usize, len: usize, wc: bool) {
    let end = at.saturating_add(len);
    // The entries are apart from one another (each note removes those it
    // overlaps), so their ends rise with their bases.
    let over: Vec<usize> = map
        .range(..end)
        .rev()
        .take_while(|&(&base, &l)| base.saturating_add(l) > at)
        .map(|(&base, _)| base)
        .collect();
    for base in over {
        map.remove(&base);
    }
    if wc {
        map.insert(at, len);
    }
}

fn in_wc(map: &BTreeMap<usize, usize>, (from, to): (usize, usize)) -> bool {
    from < to && map.range(..=from).next_back().is_some_and(|(&base, &len)| base.checked_add(len).is_some_and(|end| to <= end))
}

/// `VICTORY_SKIP_WC_PIECES=1` (off by default; acts only with
/// [`skip_wc_back`]): the pieces the title makes of a split placeholder
/// reservation (each given its own protection with
/// `MEM_REPLACE_PLACEHOLDER`) are noted as reservations of their own, and a
/// range over write-combining pieces that follow one another with no gap
/// counts as in one.
///
/// Why: the title's 32-bit graphics heap (185 MB, renderer port 1's) is one
/// placeholder reservation of no access split into five pieces of their own
/// protections; only the reservation was noted, so nothing in it was ever
/// taken as write-combining. With port 1 on it is read in place and nothing
/// there is fetched anyway; with `VICTORY_PORT_CONSTANTS=0` it is a copy in
/// the card's memory, and what the title's passes write into its 174 MB
/// buffer would be compared, fetched and landed every frame.
pub(crate) fn pieces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pieces_from(std::env::var("VICTORY_SKIP_WC_PIECES").ok().as_deref()) && skip_wc_back())
}

fn pieces_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// The title gave `[at, at + len)`, a piece of a split placeholder
/// reservation, console protection `protect` ([`pieces`]). The first pieces
/// are said with their protection.
pub fn title_memory_piece(at: usize, len: usize, protect: u32) {
    if at == 0 || len == 0 || !pieces() {
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
        tracing::info!(
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            protect = format_args!("{protect:#x}"),
            write_combining = protect & 0x400 != 0,
            "a piece of a split title reservation (VICTORY_SKIP_WC_PIECES=1)"
        );
    }
    note(&mut WC.lock().unwrap_or_else(|e| e.into_inner()), at, len, protect & 0x400 != 0);
}

/// [`in_wc`]; with `joined` also over noted ranges that follow one another
/// with no gap.
fn in_wc_joined(map: &BTreeMap<usize, usize>, (from, to): (usize, usize), joined: bool) -> bool {
    if !joined || from >= to {
        return in_wc(map, (from, to));
    }
    let Some((&base, &len)) = map.range(..=from).next_back() else {
        return false;
    };
    let Some(mut end) = base.checked_add(len) else {
        return false;
    };
    if end <= from {
        return false;
    }
    while end < to {
        let Some(&more) = map.get(&end) else {
            return false;
        };
        let Some(next) = end.checked_add(more) else {
            return false;
        };
        end = next;
    }
    true
}

/// Whether what shaders of a submission declared written at title
/// addresses `declared`, in a copy of a `buffer_len`-byte title buffer, is
/// left on the card: the switch is on, the buffer is big enough and all of
/// `declared` lies in one write-combining reservation (or, with [`pieces`],
/// in pieces of them next to one another).
pub(crate) fn skip_back(buffer_len: u64, declared: (usize, usize)) -> bool {
    skip_wc_back()
        && buffer_len >= min_bytes()
        && in_wc_joined(&WC.lock().unwrap_or_else(|e| e.into_inner()), declared, pieces())
}

/// A flagged piece of `bytes` was left on the card.
pub(crate) fn skipped(bytes: u64) {
    SKIPPED[0].fetch_add(1, Ordering::Relaxed);
    SKIPPED[1].fetch_add(bytes, Ordering::Relaxed);
}


/// `VICTORY_CARD_LEFT_UNCOMPARED=1` (off by default; acts only with
/// [`skip_wc_back`]): ranges left on the card are not compared after the
/// lists either.
///
/// The compare after a submission's lists hashes every 64 KiB piece of
/// every declared range (kl156: some 17,400 pieces, 1.1 GB read a frame,
/// 6.7 ms of the card's time, for about 425 pieces that changed), the left
/// ones too, only so that "their hashes stay current": what it flags there
/// is counted ([`skipped`]) and nothing else. The one reader of a piece's
/// stored hash is the next compare of that piece; uploads into the copy
/// hash what they sent up again whatever this says. A left range is so by
/// its title addresses (one write-combining reservation), so the same
/// range is left at every submission, and a piece it shares with a range
/// that is not left (only where a buffer crosses the reservation's end)
/// at worst compares with an older hash there: flagged, its page is
/// fetched and merged as it is on the card, cut to that other range.
pub(crate) fn left_uncompared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| left_uncompared_from(std::env::var("VICTORY_CARD_LEFT_UNCOMPARED").ok().as_deref()) && skip_wc_back())
}

fn left_uncompared_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Whether a declared range is compared after the lists: it has hashes on
/// the card (`twin`), its results fit (`fits`), and it is not `left` on the
/// card while `uncompared` ([`left_uncompared`]) is on.
#[allow(dead_code)]
pub(crate) fn compared(twin: bool, fits: bool, left: bool, uncompared: bool) -> bool {
    twin && fits && !(left && uncompared)
}

/// Since the last frame line: pieces of ranges left on the card that were
/// compared, and that were not ([`left_uncompared`]).
pub(crate) static LEFT_PIECES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A range left on the card of `pieces` pieces was planned, `compared` or not.
pub(crate) fn left_planned(pieces: u32, compared: bool) {
    LEFT_PIECES[usize::from(!compared)].fetch_add(u64::from(pieces), Ordering::Relaxed);
}

/// For the frame line, over `frames` frames (and the counts start again):
/// pieces of left ranges compared and not compared, flagged pieces and MB
/// left on the card, a frame.
pub(crate) fn take_left(frames: f64) -> Option<[f64; 4]> {
    if !skip_wc_back() {
        return None;
    }
    let f = frames.max(1.0);
    let n = |a: &AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / f;
    Some([n(&LEFT_PIECES[0]), n(&LEFT_PIECES[1]), n(&SKIPPED[0]), n(&SKIPPED[1]) / 1e6])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_is_write_combining_only_inside_one_reservation() {
        let map = BTreeMap::from([(0x1000, 0x1000), (0x4000, 0x2000)]);
        assert!(in_wc(&map, (0x1000, 0x2000)));
        assert!(in_wc(&map, (0x4800, 0x5000)));
        assert!(!in_wc(&map, (0x1800, 0x2800)), "past its end");
        assert!(!in_wc(&map, (0x800, 0x1800)), "before its start");
        assert!(!in_wc(&map, (0x3000, 0x3800)), "between two");
        assert!(!in_wc(&map, (0x4000, 0x6001)), "one byte past the second");
        assert!(!in_wc(&map, (0x4800, 0x4800)), "empty");
    }

    #[test]
    fn a_later_reservation_takes_the_place_of_the_ones_it_overlaps() {
        let mut map = BTreeMap::new();
        note(&mut map, 0x10000, 0x10000, true);
        note(&mut map, 0x30000, 0x10000, true);
        note(&mut map, 0x50000, 0x10000, true);
        assert!(in_wc(&map, (0x30000, 0x40000)));
        // Given up and reserved again, not write-combining: no longer left.
        note(&mut map, 0x38000, 0x1000, false);
        assert!(!in_wc(&map, (0x30000, 0x31000)));
        assert!(in_wc(&map, (0x10000, 0x20000)), "the one below is kept");
        assert!(in_wc(&map, (0x50000, 0x60000)), "the one above is kept");
        // Reserved again write-combining over two: one entry, the new one.
        note(&mut map, 0x18000, 0x40000, true);
        assert_eq!(map.len(), 1);
        assert!(in_wc(&map, (0x18000, 0x58000)));
        assert!(!in_wc(&map, (0x10000, 0x18001)));
    }

    #[test]
    fn pieces_next_to_one_another_count_as_one_only_when_joined() {
        let mut map = BTreeMap::new();
        // A reservation of no access split into pieces: two write-combining
        // ones next to each other, a plain one, another write-combining one.
        note(&mut map, 0x10_0000, 0x50_0000, false);
        note(&mut map, 0x10_0000, 0x10_0000, true);
        note(&mut map, 0x20_0000, 0x10_0000, true);
        note(&mut map, 0x30_0000, 0x10_0000, false);
        note(&mut map, 0x40_0000, 0x10_0000, true);
        let over = (0x18_0000, 0x28_0000);
        assert!(!in_wc_joined(&map, over, false), "as before: two entries");
        assert!(in_wc_joined(&map, over, true));
        assert!(in_wc_joined(&map, (0x10_0000, 0x30_0000), true), "both whole");
        assert!(!in_wc_joined(&map, (0x18_0000, 0x30_0001), true), "into the plain piece");
        assert!(!in_wc_joined(&map, (0x28_0000, 0x48_0000), true), "over the plain piece");
        assert!(in_wc_joined(&map, (0x40_0000, 0x48_0000), true));
        assert!(!in_wc_joined(&map, (0x08_0000, 0x18_0000), true), "before the first");
        assert!(!in_wc_joined(&map, (0x18_0000, 0x18_0000), true), "empty");
        assert!(!in_wc_joined(&map, (0x50_0000, 0x51_0000), true), "past the last");
    }

    #[test]
    fn left_ranges_are_compared_unless_the_switch_says_so() {
        assert!(left_uncompared_from(Some("1")));
        assert!(left_uncompared_from(Some(" 1 ")));
        assert!(!left_uncompared_from(Some("0")));
        assert!(!left_uncompared_from(None));
        // As before with the switch off: left or not, compared.
        assert!(compared(true, true, true, false));
        assert!(compared(true, true, false, false));
        // On: a left range is not; one that is not left still is.
        assert!(!compared(true, true, true, true));
        assert!(compared(true, true, false, true));
        // No hashes or no room for the results: never, as before.
        assert!(!compared(false, true, false, false));
        assert!(!compared(true, false, false, true));
        if std::env::var_os("VICTORY_CARD_LEFT_UNCOMPARED").is_none() {
            assert!(!left_uncompared());
        }
    }

    #[test]
    fn left_pieces_are_counted_by_whether_they_were_compared() {
        // Off with the switch off: no line, the counts left alone.
        if !skip_wc_back() {
            left_planned(3, true);
            left_planned(5, false);
            assert!(take_left(1.0).is_none());
            assert!(LEFT_PIECES[0].load(Ordering::Relaxed) >= 3);
            assert!(LEFT_PIECES[1].load(Ordering::Relaxed) >= 5);
        }
    }

    #[test]
    fn pieces_switch_reads_only_one() {
        assert!(pieces_from(Some("1")));
        assert!(pieces_from(Some(" 1 ")));
        assert!(!pieces_from(Some("0")));
        assert!(!pieces_from(None));
    }

    #[test]
    fn pieces_off_by_default() {
        if std::env::var_os("VICTORY_SKIP_WC_PIECES").is_none() {
            assert!(!pieces());
            title_memory_piece(0x7100_0000, 4 << 20, 0x404);
        }
    }

    #[test]
    fn off_by_default() {
        if std::env::var_os("VICTORY_SKIP_WC_BACK").is_none() {
            assert!(!skip_wc_back());
            title_memory_reserved(0x7000_0000, 4 << 20, 0x404);
            assert!(!skip_back(4 << 20, (0x7000_0000, 0x7010_0000)));
        }
    }
}
