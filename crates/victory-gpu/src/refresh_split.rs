//! Where the refreshes of host copies spend their askings (logging only).
//!
//! kl149: "copies 31 ms 17.5 MB" a frame, of it "write-watch answers 6464:
//! 117 ms" summed over the refreshing threads and only 10 ms copying. The
//! askings are answered in several ways (the light refresh's bits with
//! nothing asked, the submission's one asking, the guards for view memory,
//! the kernel's write watch, the guards after the kernel refused) and wait
//! on several locks; this says how many of each a frame, their time and
//! their bytes, so the cost can be put where it is.
//!
//! Counted always (atomics); times only with `VICTORY_RECORD_TIMING=1`.
//! With `VICTORY_REFRESH_TOP=1` (off by default) also the host copies whose
//! askings took longest, with their spans and how often they were refreshed
//! whole.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

/// How an asking of [`crate::watch::writes`] was answered.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Path {
    /// The light refresh: nothing new, known without asking.
    Light = 0,
    /// Inside the submission's one asking (the journal answered).
    Ahead = 1,
    /// Every block known clean by its bit (the journal answered).
    Bits = 2,
    /// View memory: the guards answered.
    Guards = 3,
    /// The kernel's write watch answered.
    Kernel = 4,
    /// The kernel refused, then the guards answered.
    KernelThenGuards = 5,
    /// Nobody could answer: the range was copied whole.
    Whole = 6,
}

const PATHS: usize = 7;
const NAMES: [&str; PATHS] = [
    "light (nothing new, nothing asked)",
    "the submission's one asking",
    "the blocks' bits",
    "the guards (view memory)",
    "the kernel",
    "the kernel refused, then the guards",
    "nobody (copied whole)",
];

/// Per path: askings, ns asking, bytes asked, bytes copied, ns copying.
static BY_PATH: [[AtomicU64; 5]; PATHS] = [const { [const { AtomicU64::new(0) }; 5] }; PATHS];

/// Waits for locks: count and ns of each (only the takings that waited).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Wait {
    /// The journal shared (behind a writer).
    JournalShared = 0,
    /// The journal alone.
    JournalAlone = 1,
    /// An overlapping asking ([`crate::watch`]'s `AskingHold`; the
    /// submission's one asking holds all memory).
    Asking = 2,
    /// The guards alone.
    GuardsAlone = 3,
}

static WAITS: [[AtomicU64; 2]; 4] = [const { [const { AtomicU64::new(0) }; 2] }; 4];

/// Kernel write-watch calls made by the refreshes' askings: count, ns, bytes.
static KERNEL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The guards' answers: askings, of them all clean (nothing written),
/// answered under the shared lock ([`crate::watch`]'s
/// `VICTORY_GUARD_CLEAN_SHARED`).
static GUARD_LOOKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Holes of view memory in the guards' askings: questions to Windows, and
/// blocks answered from a note (`VICTORY_ABSENT_ONCE` or
/// `VICTORY_ABSENT_FRAME`); askings answered under the shared lock with
/// holes noted this frame (`VICTORY_ABSENT_FRAME=1`).
static HOLES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The guards' lock held alone by the refreshes' askings of view memory:
/// times taken, ns held.
static HELD_ALONE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Fast guard answers: shared without queries, shared after queries,
/// exclusive, number of unlocked Windows queries, time in those queries.
static GUARD_FAST: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub(crate) fn guard_answer_path(queried: bool, exclusive: bool) {
    GUARD_FAST[usize::from(queried) + 2 * usize::from(exclusive)].fetch_add(1, Relaxed);
}

pub(crate) fn guard_answer_queries(questions: u64, since: Option<std::time::Instant>) {
    GUARD_FAST[3].fetch_add(questions, Relaxed);
    GUARD_FAST[4].fetch_add(ns(since), Relaxed);
}

/// Lean guard answer counters (`VICTORY_GUARD_ANSWER_LEAN=1`):
/// view-ahead hits, view-ahead recorded, clean/absent answered shared,
/// empty answers with no journal write, shard-noted answers without `journal_mut`,
/// and 64-block clean words skipped.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum GuardLeanStat {
    ViewAheadHit = 0,
    ViewAheadRecorded = 1,
    SharedAnswered = 2,
    NoNoteShared = 3,
    ShardNoted = 4,
    CleanWordsSkipped = 5,
}

static GUARD_LEAN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(crate) fn guard_lean_add(stat: GuardLeanStat, count: u64) {
    if count != 0 {
        GUARD_LEAN[stat as usize].fetch_add(count, Relaxed);
    }
}

pub(crate) fn take_guard_lean_counts() -> [u64; 6] {
    GUARD_LEAN.each_ref().map(|a| a.swap(0, Relaxed))
}

/// Who takes the guards' lock alone (`crate::watch::By`, in its order).
pub(crate) const ALONE_NAMES: [&str; 8] = [
    "refreshes' askings",
    "write faults",
    "before writes (kernel reads, our copies)",
    "writes noticed after (DirectStorage pages, finished reads)",
    "writes put beside",
    "the runtime's commits/maps/views",
    "holes found filled",
    "other",
];

/// The guards' lock alone by who: takes, ns held, waits, ns waited,
/// longest single hold (ns), longest single wait (ns).
static ALONE: [[AtomicU64; 6]; 8] = [const { [const { AtomicU64::new(0) }; 6] }; 8];

fn raise_max(cell: &AtomicU64, value: u64) {
    let mut cur = cell.load(Relaxed);
    while value > cur {
        match cell.compare_exchange_weak(cur, value, Relaxed, Relaxed) {
            Ok(_) => break,
            Err(seen) => cur = seen,
        }
    }
}

/// The guards' lock alone taken by `by` after waiting since `began`.
pub(crate) fn alone_waited(by: usize, began: std::time::Instant) {
    let ns = began.elapsed().as_nanos() as u64;
    ALONE[by][2].fetch_add(1, Relaxed);
    ALONE[by][3].fetch_add(ns, Relaxed);
    raise_max(&ALONE[by][5], ns);
}

/// The guards' lock alone let go by `by`, held since `since`.
pub(crate) fn alone_held(by: usize, since: std::time::Instant) {
    let ns = since.elapsed().as_nanos() as u64;
    ALONE[by][0].fetch_add(1, Relaxed);
    ALONE[by][1].fetch_add(ns, Relaxed);
    raise_max(&ALONE[by][4], ns);
}

/// Takings of the guards' lock alone that a shared look spared
/// (`VICTORY_NOTICES_SHARED=1`), by who.
static SPARED: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// A shared look of `by` found nothing to change: the lock alone not taken.
pub(crate) fn alone_spared(by: usize) {
    SPARED[by].fetch_add(1, Relaxed);
}

/// The guards' lock alone per frame by who, for [`line`].
fn alone_line(frames: f64) -> Option<String> {
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    // One take, over the whole report, not divided by the frame count.
    let one = |ns: u64| ns as f64 / 1e6;
    let mut parts = Vec::new();
    let mut best_hold = (0u64, 0usize);
    let mut best_wait = (0u64, 0usize);
    for (i, name) in ALONE_NAMES.iter().enumerate() {
        let [n, held, w, waited, hold_max, wait_max] =
            [0, 1, 2, 3, 4, 5].map(|k| ALONE[i][k].swap(0, Relaxed));
        let spared = SPARED[i].swap(0, Relaxed);
        if hold_max > best_hold.0 {
            best_hold = (hold_max, i);
        }
        if wait_max > best_wait.0 {
            best_wait = (wait_max, i);
        }
        if n == 0 && spared == 0 {
            continue;
        }
        parts.push(format!(
            "{name} {:.0} (held {:.2} ms, longest {:.3} ms; {:.0} waited {:.2} ms, longest {:.3} ms; {:.0} spared)",
            n as f64 / frames,
            ms(held),
            one(hold_max),
            w as f64 / frames,
            ms(waited),
            one(wait_max),
            spared as f64 / frames
        ));
    }
    if parts.is_empty() {
        return None;
    }
    let mut line = parts.join("; ");
    if best_hold.0 != 0 || best_wait.0 != 0 {
        line.push_str(&format!(
            "; longest single hold {:.3} ms ({}); longest single wait {:.3} ms ({})",
            one(best_hold.0),
            ALONE_NAMES[best_hold.1],
            one(best_wait.0),
            ALONE_NAMES[best_wait.1],
        ));
    }
    Some(line)
}

/// Questions to Windows about holes asked with no lock held, and askings
/// answered under the shared lock after them (`VICTORY_HOLES_UNLOCKED=1`).
pub(crate) fn holes_unlocked(questions: u64, shared: bool) {
    HOLES[3].fetch_add(questions, Relaxed);
    if shared {
        HOLES[4].fetch_add(1, Relaxed);
    }
}

/// An asking of view memory that held the guards' lock alone since `since`.
pub(crate) fn held_alone(since: std::time::Instant) {
    HELD_ALONE[0].fetch_add(1, Relaxed);
    HELD_ALONE[1].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
}

/// A question to Windows about a hole (`asked`), or a hole answered from its note.
pub(crate) fn hole(asked: bool) {
    holes(1, asked);
}

pub(crate) fn holes(count: u64, asked: bool) {
    HOLES[usize::from(!asked)].fetch_add(count, Relaxed);
}

/// An asking of view memory answered under the guards' shared lock: every
/// block clean or a hole noted this frame.
pub(crate) fn holes_shared() {
    HOLES[2].fetch_add(1, Relaxed);
}

thread_local! {
    static LAST: std::cell::Cell<u8> = const { std::cell::Cell::new(Path::Whole as u8) };
}

/// Notes how this thread's current asking was answered.
#[inline]
pub(crate) fn answered(path: Path) {
    LAST.with(|l| l.set(path as u8));
}

/// Before an asking: nothing answered yet.
#[inline]
pub(crate) fn begin() {
    answered(Path::Whole);
}

/// How this thread's last asking was answered.
#[inline]
pub(crate) fn last() -> Path {
    match LAST.with(std::cell::Cell::get) {
        0 => Path::Light,
        1 => Path::Ahead,
        2 => Path::Bits,
        3 => Path::Guards,
        4 => Path::Kernel,
        5 => Path::KernelThenGuards,
        _ => Path::Whole,
    }
}

fn ns(since: Option<std::time::Instant>) -> u64 {
    since.map_or(0, |s| s.elapsed().as_nanos() as u64)
}

/// A refresh's asking of `[from, to)` of a copy, answered by `path`.
pub(crate) fn asked(path: Path, since: Option<std::time::Instant>, from: usize, to: usize, copy: CopyInfo) {
    let p = &BY_PATH[path as usize];
    let t = ns(since);
    p[0].fetch_add(1, Relaxed);
    p[1].fetch_add(t, Relaxed);
    p[2].fetch_add((to - from) as u64, Relaxed);
    if top() {
        top_add(copy, from, to, t, 0);
    }
}

/// What the refresh answered by `path` copied: `bytes`, in the time since `since`.
pub(crate) fn copied(path: Path, since: Option<std::time::Instant>, bytes: usize, copy: CopyInfo) {
    let p = &BY_PATH[path as usize];
    p[3].fetch_add(bytes as u64, Relaxed);
    p[4].fetch_add(ns(since), Relaxed);
    if top() && bytes != 0 {
        top_add(copy, 0, 0, 0, bytes as u64);
    }
}

/// A taking of a lock that waited since `began`.
pub(crate) fn waited(what: Wait, began: std::time::Instant) {
    let w = &WAITS[what as usize];
    w[0].fetch_add(1, Relaxed);
    w[1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
}

/// A kernel write-watch call over `bytes`, made since `since`.
pub(crate) fn kernel(since: Option<std::time::Instant>, bytes: usize) {
    KERNEL[0].fetch_add(1, Relaxed);
    KERNEL[1].fetch_add(ns(since), Relaxed);
    KERNEL[2].fetch_add(bytes as u64, Relaxed);
}

/// A look of the guards: `clean`, nothing written in it; `shared`,
/// answered under the shared lock.
pub(crate) fn guard_look(clean: bool, shared: bool) {
    GUARD_LOOKS[0].fetch_add(1, Relaxed);
    if clean {
        GUARD_LOOKS[1].fetch_add(1, Relaxed);
    }
    if shared {
        GUARD_LOOKS[2].fetch_add(1, Relaxed);
    }
}

/// What the top list says of a host copy.
#[derive(Clone, Copy)]
pub(crate) struct CopyInfo {
    pub(crate) id: u64,
    pub(crate) start: u64,
    pub(crate) len: u64,
    pub(crate) card: bool,
    pub(crate) window: bool,
}

/// `VICTORY_REFRESH_TOP=1` (off by default): the copies whose askings took longest.
fn top() -> bool {
    static ON: AtomicU8 = AtomicU8::new(2);
    match ON.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = top_from(std::env::var("VICTORY_REFRESH_TOP").ok().as_deref());
            ON.store(u8::from(on), Relaxed);
            on
        }
    }
}

fn top_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[derive(Default, Clone, Copy)]
struct Seen {
    start: u64,
    len: u64,
    card: bool,
    window: bool,
    askings: u64,
    whole: u64,
    ns: u64,
    asked: u64,
    copied: u64,
}

static TOP: std::sync::Mutex<Option<std::collections::HashMap<u64, Seen>>> = std::sync::Mutex::new(None);

fn top_add(copy: CopyInfo, from: usize, to: usize, ns: u64, copied: u64) {
    let mut map = TOP.lock().unwrap_or_else(|e| e.into_inner());
    let s = map.get_or_insert_with(Default::default).entry(copy.id).or_default();
    (s.start, s.len, s.card, s.window) = (copy.start, copy.len, copy.card, copy.window);
    if to > from {
        s.askings += 1;
        s.ns += ns;
        s.asked += (to - from) as u64;
        if from as u64 <= copy.start && to as u64 >= copy.start + copy.len {
            s.whole += 1;
        }
    }
    s.copied += copied;
}

/// The longest `n` of `seen` by time, then bytes asked.
fn longest(seen: &std::collections::HashMap<u64, Seen>, n: usize) -> Vec<(u64, Seen)> {
    let mut all: Vec<(u64, Seen)> = seen.iter().map(|(&id, &s)| (id, s)).collect();
    all.sort_unstable_by(|a, b| b.1.ns.cmp(&a.1.ns).then(b.1.asked.cmp(&a.1.asked)).then(a.0.cmp(&b.0)));
    all.truncate(n);
    all
}

/// The lines of the frame lines, per frame.
pub(crate) fn line(frames: f64) {
    let f = frames.max(1.0);
    let ms = |ns: u64| ns as f64 / 1e6 / f;
    let mb = |b: u64| b as f64 / 1e6 / f;
    let mut parts = Vec::new();
    for (i, name) in NAMES.iter().enumerate() {
        let [n, t, asked, copied, copying] = [0, 1, 2, 3, 4].map(|k| BY_PATH[i][k].swap(0, Relaxed));
        if n == 0 && copied == 0 {
            continue;
        }
        parts.push(format!(
            "{name}: {:.0} askings {:.2} ms over {:.1} MB, {:.2} MB copied in {:.2} ms",
            n as f64 / f,
            ms(t),
            mb(asked),
            mb(copied),
            ms(copying)
        ));
    }
    let w: Vec<[u64; 2]> = WAITS.iter().map(|w| [w[0].swap(0, Relaxed), w[1].swap(0, Relaxed)]).collect();
    let k = KERNEL.each_ref().map(|a| a.swap(0, Relaxed));
    let g = GUARD_LOOKS.each_ref().map(|a| a.swap(0, Relaxed));
    let h = HOLES.each_ref().map(|a| a.swap(0, Relaxed));
    let held = HELD_ALONE.each_ref().map(|a| a.swap(0, Relaxed));
    let fast = GUARD_FAST.each_ref().map(|a| a.swap(0, Relaxed));
    let guard_lean = take_guard_lean_counts();
    if fast[..4].iter().any(|&count| count != 0) {
        tracing::info!(
            "fast guard answers per frame (VICTORY_GUARD_ANSWER_FAST=1): shared {:.0} without Windows, \
             {:.0} after Windows, exclusive {:.0}; unlocked holes checked by Windows {:.0} ({:.2} ms)",
            fast[0] as f64 / f,
            fast[1] as f64 / f,
            fast[2] as f64 / f,
            fast[3] as f64 / f,
            ms(fast[4]),
        );
    }
    if crate::watch::guard_answer_lean() || guard_lean.iter().any(|&count| count != 0) {
        tracing::info!(
            "guard answers lean per frame (VICTORY_GUARD_ANSWER_LEAN=1): view-ahead {:.1} hits ({:.1} recorded), \
             shared {:.1}, no-note {:.1}, shard-noted {:.1}, clean 64-block words skipped {:.0}",
            guard_lean[0] as f64 / f,
            guard_lean[1] as f64 / f,
            guard_lean[2] as f64 / f,
            guard_lean[3] as f64 / f,
            guard_lean[4] as f64 / f,
            guard_lean[5] as f64 / f,
        );
    }
    if let Some(alone) = alone_line(f) {
        tracing::info!(
            "the guards' lock taken alone per frame by who (spared: a shared look found nothing to change, \
             VICTORY_NOTICES_SHARED=1): {alone}"
        );
    }
    if let Some(aside) = crate::watch::fault_aside_line(f) {
        tracing::info!("{aside}");
    }
    if parts.is_empty() && k[0] == 0 && g[0] == 0 {
        return;
    }
    tracing::info!(
        "refreshes' askings per frame by who answered (ms only with VICTORY_RECORD_TIMING=1): {}; kernel calls of them {:.0} \
         ({:.2} ms, {:.1} MB walked); the guards looked {:.0} times, {:.0} found all clean, {:.0} answered under the shared \
         lock (VICTORY_GUARD_CLEAN_SHARED=1); waits: journal shared {:.0} ({:.2} ms), journal alone {:.0} ({:.2} ms), \
         behind an overlapping asking {:.0} ({:.2} ms), guards alone {:.0} ({:.2} ms); holes of view memory: {:.0} \
         questions to Windows, {:.0} answered from their note, {:.0} askings answered under the shared lock with holes \
         noted this frame (VICTORY_ABSENT_FRAME=1); {:.0} questions asked with no lock held, {:.0} askings answered under \
         the shared lock after them (VICTORY_HOLES_UNLOCKED=1); the askings held the guards alone {:.0} times ({:.2} ms)",
        if parts.is_empty() { "none".to_string() } else { parts.join("; ") },
        k[0] as f64 / f,
        ms(k[1]),
        mb(k[2]),
        g[0] as f64 / f,
        g[1] as f64 / f,
        g[2] as f64 / f,
        w[0][0] as f64 / f,
        ms(w[0][1]),
        w[1][0] as f64 / f,
        ms(w[1][1]),
        w[2][0] as f64 / f,
        ms(w[2][1]),
        w[3][0] as f64 / f,
        ms(w[3][1]),
        h[0] as f64 / f,
        h[1] as f64 / f,
        h[2] as f64 / f,
        h[3] as f64 / f,
        h[4] as f64 / f,
        held[0] as f64 / f,
        ms(held[1]),
    );
    if !top() {
        return;
    }
    let seen = TOP.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let copies = seen.len();
    let list: Vec<String> = longest(&seen, 12)
        .into_iter()
        .map(|(id, s)| {
            format!(
                "#{id} {:#x}+{:.2} MB{}{}: {:.1} askings ({:.1} whole) {:.2} ms over {:.1} MB, {:.2} MB copied",
                s.start,
                s.len as f64 / 1e6,
                if s.card { " on the card" } else { "" },
                if s.window { " window" } else { "" },
                s.askings as f64 / f,
                s.whole as f64 / f,
                ms(s.ns),
                mb(s.asked),
                mb(s.copied)
            )
        })
        .collect();
    tracing::info!(
        "host copies whose refreshes' askings took longest, per frame (VICTORY_REFRESH_TOP=1; {copies} copies refreshed): {}",
        list.join("; ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_switch_defaults_off() {
        assert!(!top_from(None));
        assert!(!top_from(Some("0")));
        assert!(!top_from(Some("")));
        assert!(top_from(Some("1")));
        assert!(top_from(Some(" 1 ")));
    }

    #[test]
    fn the_last_answer_is_this_threads() {
        begin();
        assert_eq!(last(), Path::Whole);
        answered(Path::Guards);
        std::thread::spawn(|| assert_eq!(last(), Path::Whole)).join().unwrap();
        assert_eq!(last(), Path::Guards);
        answered(Path::KernelThenGuards);
        assert_eq!(last(), Path::KernelThenGuards);
    }

    #[test]
    fn longest_are_by_time_then_bytes() {
        let mut seen = std::collections::HashMap::new();
        let s = |ns, asked| Seen { ns, asked, ..Seen::default() };
        seen.insert(1, s(10, 5));
        seen.insert(2, s(30, 1));
        seen.insert(3, s(10, 9));
        seen.insert(4, s(1, 1));
        let ids: Vec<u64> = longest(&seen, 3).into_iter().map(|(id, _)| id).collect();
        assert_eq!(ids, vec![2, 3, 1]);
    }
}
