//! Renderer port #7: submitting-lane waits (`VICTORY_PORT_JOURNAL=1`, off by default;
//! the switch is [`crate::watch::port_journal`]).
//!
//! Two parts under one switch:
//!
//! - **The heaps' records** (this module): when the switch is on, `sync_heaps`
//!   runs on a background thread (`victory-heap-sync`). A round is asked for
//!   when the title submits ([`round_after`]), so it runs while the submission
//!   waits in the `victory-submit` queue (`queue/behind.rs`), and the lane
//!   waits for that round, or for a later one if (a) a wait of its queue met in
//!   memory went past since (`queue/behind.rs` `State::floors`) or (b) a step
//!   of ours wrote, or may have written, a heap's title memory while preparing
//!   ([`prep_wrote`]).
//! - **The journal's lock** (`crate::watch`): the pages' notes are kept in 64
//!   parts (`Notes`), each with its own lock; noting an answer takes the
//!   journal's lock shared and only the parts it touches for writing.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the heaps' records run aside: with the switch on
/// (`crate::watch::port_journal`), or alone with `VICTORY_HEAP_SYNC_ASIDE=1`,
/// which leaves the journal's lock as it is (its 64 parts cost frames in
/// kl175 while the records' rounds alone take ~35 ms a frame off the lane).
pub(crate) fn on() -> bool {
    crate::watch::port_journal() || heap_sync_aside() || early()
}

/// Whether the heaps' records of a submission are synced early and whole
/// before the lane prepares it (`VICTORY_HEAP_SYNC_EARLY=1`, off by
/// default): the round asked at the title's submit runs on its thread while
/// the lane is still busy with earlier submissions, and the lane waits for
/// it before anything of the submission is prepared. With
/// `VICTORY_HEAP_SYNC_ASIDE=1` alone the lane waited only once the
/// submission was prepared, and preparing read the heaps' host slots while
/// the round was changing them (green streaks and outlines for a frame).
pub(crate) fn early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_HEAP_SYNC_EARLY").is_ok_and(|v| v.trim() == "1"))
}

fn heap_sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_HEAP_SYNC_ASIDE").is_ok_and(|v| v.trim() == "1"))
}

// ---------------------------------------------------------------------------
// The heaps' records: rounds asked for at the title's submit.

/// With rounds `asked` asked for and `done` done (one runs at a time, in
/// order; round `k` begins only once `k - 1` is done and `k` has been asked
/// for): the number of a round that begins after now, and whether it has to
/// be asked for (it is `asked + 1` then). A round asked for and not begun
/// yet (`asked >= done + 2`: the one before it is not done) begins after
/// now; with `asked == done + 1` round `asked` may be running already.
pub(crate) fn round_after(asked: u64, done: u64) -> (u64, bool) {
    if asked >= done + 2 { (asked, false) } else { (asked + 1, true) }
}

thread_local! {
    /// On the lane: the round of the heaps' records the submission being
    /// prepared needs (0: none known, a round is asked for at preparation).
    static MARK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The lane is about to do a submission that needs round `mark`.
pub(crate) fn set_mark(mark: u64) {
    MARK.set(mark);
}

/// The round the submission being prepared needs; 0 if none is known.
fn mark() -> u64 {
    MARK.get()
}

/// The round every submission prepared from now on needs at least: one that
/// began after a step of a submission being prepared wrote, or may have
/// written, title memory of a heap of descriptors ([`prep_wrote`]).
static PREP_FLOOR: AtomicU64 = AtomicU64::new(0);

/// A step of the submission being prepared wrote, or may have written, title
/// memory of a heap of descriptors: every submission prepared after it waits
/// for a round begun after now.
pub(crate) fn prep_wrote() {
    if !on() {
        return;
    }
    PREP_FLOOR.fetch_max(crate::descriptor::round_mark(), Relaxed);
    STATS[PREP_WRITES].fetch_add(1, Relaxed);
}

/// The round the submission about to be prepared needs ([`mark`], at least
/// [`PREP_FLOOR`]); 0 if none is known (or the switch is off).
pub(crate) fn needed() -> u64 {
    if !on() {
        return 0;
    }
    match mark() {
        0 => {
            STATS[NO_MARK].fetch_add(1, Relaxed);
            0
        }
        m => m.max(PREP_FLOOR.load(Relaxed)),
    }
}

// ---------------------------------------------------------------------------
// Counting.

/// Since the last frame line: rounds of the heaps' records asked for at a
/// submit; submissions that waited for a round asked earlier; preparings
/// that wrote a heap's memory (or may have); nanoseconds the lane waited for
/// the heaps' records, and how many times, with the switch and without;
/// preparings with no mark and those that asked at the preparing.
pub(crate) static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
pub(crate) const ROUNDS_ASKED: usize = 0;
pub(crate) const EARLY_ROUNDS: usize = 1;
const PREP_WRITES: usize = 2;
const HEAPS_NS_ON: usize = 3;
const HEAPS_NS_OFF: usize = 4;
const HEAPS_ON: usize = 5;
const HEAPS_OFF: usize = 6;
const NO_MARK: usize = 7;
pub(crate) const LATE_ROUNDS: usize = 8;

/// The lane waited `ns` for the heaps' records; `on`: with the switch.
pub(crate) fn heaps_waited(ns: u64, on: bool) {
    let (time, count) = if on { (HEAPS_NS_ON, HEAPS_ON) } else { (HEAPS_NS_OFF, HEAPS_OFF) };
    STATS[time].fetch_add(ns, Relaxed);
    STATS[count].fetch_add(1, Relaxed);
}

fn ahead_rounds() -> u64 {
    #[cfg(windows)]
    return crate::descriptor::AHEAD_ROUNDS.swap(0, Relaxed);
    #[cfg(not(windows))]
    0
}

fn ahead_skipped() -> u64 {
    #[cfg(windows)]
    return crate::descriptor::AHEAD_SKIPPED.swap(0, Relaxed);
    #[cfg(not(windows))]
    0
}

/// Renderer port #7's line of the frame lines, per frame.
pub(crate) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let journal = crate::watch::port_journal_counts();
    if !on() {
        return;
    }
    let f = frames.max(1.0);
    let (on_ms, off_ms) = (s[HEAPS_NS_ON] / 1e6 / f, s[HEAPS_NS_OFF] / 1e6 / f);
    tracing::info!(
        "renderer port 7 (VICTORY_PORT_JOURNAL=1) per frame: heaps' records: the lane waited {on_ms:.2} ms ({:.1} preparings) with \
         the switch, {off_ms:.2} ms ({:.1}) without; {:.1} rounds asked for at the title's submit, {:.1} preparings found theirs \
         asked earlier, {:.1} asked it at the preparing, {:.1} had no mark; {:.1} preparings wrote a heap's memory;          {:.1} rounds ahead ({:.1} skipped while the lane prepared, VICTORY_HEAP_SYNC_AHEAD); journal: {}",
        s[HEAPS_ON] / f,
        s[HEAPS_OFF] / f,
        s[ROUNDS_ASKED] / f,
        s[EARLY_ROUNDS] / f,
        s[LATE_ROUNDS] / f,
        s[NO_MARK] / f,
        s[PREP_WRITES] / f,
        ahead_rounds() as f64 / f,
        ahead_skipped() as f64 / f,
        journal.per_frame(f),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A round asked for and not begun is one that begins after now; one
    /// that may be running is not.
    #[test]
    fn a_round_is_one_that_begins_after_now() {
        assert_eq!(round_after(0, 0), (1, true));
        assert_eq!(round_after(3, 2), (4, true));
        assert_eq!(round_after(5, 2), (5, false));
        assert_eq!(round_after(4, 2), (4, false));
        assert_eq!(round_after(7, 7), (8, true));
    }

    /// Simulation of the rounds thread: whatever the times of asking,
    /// the round a caller is given begins after its call.
    #[test]
    fn the_round_given_begins_after_the_call() {
        let (mut asked, mut done) = (0u64, 0u64);
        let mut began: std::collections::HashMap<u64, u64> = Default::default();
        let mut given: Vec<(u64, u64)> = Vec::new();
        let mut running: Option<u64> = None;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for call in 1..5000u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            match seed % 3 {
                0 => {
                    let (round, ask) = round_after(asked, done);
                    if ask {
                        asked += 1;
                    }
                    given.push((call, round));
                }
                1 => {
                    if let Some(r) = running.take() {
                        done = r;
                    }
                }
                _ => {
                    if running.is_none() && asked > done {
                        running = Some(done + 1);
                        began.insert(done + 1, call);
                    }
                }
            }
        }
        for (call, round) in given {
            if let Some(&at) = began.get(&round) {
                assert!(at > call, "round {round} began at {at}, before the call at {call}");
            }
        }
    }
}
