//! The hash a texture's check takes every eighth frame when the guards saw
//! no write to its memory ("the turn", the safety net for writes the guards
//! cannot see, through another view of the same pages).
//!
//! A texture is checked at every list that samples it (when the list is
//! recorded) and again when that list is submitted, and a submission's
//! texture checks are made again after each of its steps that writes title
//! memory: on its turn a texture sampled by ten submissions was hashed
//! twenty times in that frame. kl138: "textures 30-34 ms 50-56 MB" a frame,
//! where some 2 MB a second of textures really changed; the megabytes are
//! these hashes.
//!
//! - `VICTORY_TEXTURE_HASH_ONCE=1` (off by default): on its turn a texture
//!   is hashed once a frame; the checks after one that found it unchanged
//!   in the same frame take the guards' word, as on the other frames.
//! - `VICTORY_TEXTURE_HASH_BEHIND=1` (off by default): the turn's hash of a
//!   texture that is only checked (uploaded, its staging buffer gone) is
//!   taken by a thread of its own, off the frame; what it finds changed is
//!   made due, and the next list that samples the texture uploads it. A
//!   change only the hash sees shows a frame or two later than with the
//!   hash in line (it was up to eight frames late before: the turn).
//! - `VICTORY_TEXTURE_VIEW_GUARDS=1` (off by default): a texture whose
//!   memory starts in a block known as view memory (the guards hold it)
//!   asks the guards alone. Before, it asked the write watch first: that
//!   asking waited behind any other over the same memory (a submission's
//!   one asking holds all of it), took the journal's writer lock and made
//!   a kernel call that cannot answer for a view, and then the guards were
//!   asked (kl142: 542 of the 576 askings a frame, 20.5 ms). A block whose
//!   view is gone is forgotten by the guards' asking, which asks the
//!   kernel then, as before.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) fn hash_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_HASH_ONCE").is_some_and(|v| v == "1"))
}

pub(crate) fn view_guards() -> bool {
    #[cfg(test)]
    if LEAN_VIEW_IN_TEST.get() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_VIEW_GUARDS").is_some_and(|v| v == "1"))
}

pub(crate) fn ask_lean() -> bool {
    #[cfg(test)]
    if LEAN_IN_TEST.get() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ASK_LEAN").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    pub(super) static LEAN_IN_TEST: Cell<bool> = const { Cell::new(false) };
    pub(super) static LEAN_VIEW_IN_TEST: Cell<bool> = const { Cell::new(false) };
}

/// Whether a texture's check asks the guards alone, the write watch left
/// out: with the switch, the guards asked at all, and the memory known as
/// a view (`known_view`, looked up only then).
pub(crate) fn guards_alone(switch: bool, guards: bool, known_view: impl FnOnce() -> bool) -> bool {
    switch && guards && known_view()
}

pub(crate) fn hash_behind() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_HASH_BEHIND").is_some_and(|v| v == "1"))
}

/// Per frame line: the turn's hashes taken in line, their bytes; the
/// checks the turn spared as hashed already this frame
/// (`VICTORY_TEXTURE_HASH_ONCE`); turns given to the thread, hashes it
/// took, their bytes, changes it found (`VICTORY_TEXTURE_HASH_BEHIND`);
/// askings of the write watch and of the guards (count and ns), plus the
/// combined lean query and its clean answers.
const TURN_COUNTERS: usize = 17;
static TURNS: [AtomicU64; TURN_COUNTERS] = [const { AtomicU64::new(0) }; TURN_COUNTERS];
pub(crate) const T_HASHED: usize = 0;
pub(crate) const T_HASHED_BYTES: usize = 1;
pub(crate) const T_SPARED: usize = 2;
pub(crate) const T_GIVEN: usize = 3;
pub(crate) const T_BEHIND: usize = 4;
pub(crate) const T_BEHIND_BYTES: usize = 5;
pub(crate) const T_BEHIND_CHANGED: usize = 6;
pub(crate) const T_WATCH: usize = 7;
const T_WATCH_NS: usize = 8;
pub(crate) const T_GUARD: usize = 9;
const T_GUARD_NS: usize = 10;
pub(crate) const T_BEHIND_BUSY: usize = 11;
pub(crate) const T_VIEW_GUARDS: usize = 12;
pub(crate) const T_LEAN: usize = 13;
const T_LEAN_NS: usize = 14;
pub(crate) const T_LEAN_CLEAN: usize = 15;
pub(crate) const T_LEAN_BITS: usize = 16;

pub(crate) fn add(at: usize, n: u64) {
    TURNS[at].fetch_add(n, Relaxed);
}

pub(crate) fn asked_since(count: usize, began: std::time::Instant) {
    let elapsed = began.elapsed().as_nanos() as u64;
    add(count, 1);
    add(count + 1, elapsed);
}

thread_local! {
    /// Set while the check of [`super::History::check`] runs with
    /// `VICTORY_TEXTURE_HASH_BEHIND`: its turn may go to the thread.
    static MAY_GIVE: Cell<bool> = const { Cell::new(false) };
    /// The check gave its turn to the thread.
    static GIVEN: Cell<bool> = const { Cell::new(false) };
    /// The check is hashing on its turn (the guards saw no write).
    static ON_TURN: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` (a check) letting its turn's hash go to the thread; whether it
/// went.
pub(crate) fn giving<R>(f: impl FnOnce() -> R) -> (R, bool) {
    MAY_GIVE.with(|c| c.set(true));
    GIVEN.with(|c| c.set(false));
    let out = f();
    MAY_GIVE.with(|c| c.set(false));
    (out, GIVEN.with(|c| c.replace(false)))
}

/// In a check on its turn: whether the hash goes to the thread (noted).
pub(crate) fn give() -> bool {
    let may = MAY_GIVE.with(Cell::get) && !NO_THREAD.load(Relaxed);
    if may {
        GIVEN.with(|c| c.set(true));
    }
    may
}

/// The check is about to hash on its turn.
pub(crate) fn on_turn() {
    ON_TURN.with(|c| c.set(true));
}

/// Whether the check that just ran hashed on its turn (cleared).
pub(crate) fn took_turn() -> bool {
    ON_TURN.with(|c| c.replace(false))
}

/// Clears the turn mark before a check.
pub(crate) fn begin() {
    ON_TURN.with(|c| c.set(false));
}

/// Whether a check on its turn may leave the hash out: one found the
/// memory unchanged on this frame's turn already. `hashed` is the frame of
/// that hash plus one (0: never).
pub(crate) fn spared(once: bool, hashed: u64, frame: u64) -> bool {
    once && hashed != 0 && hashed == frame.wrapping_add(1)
}

/// What [`spared`] compares with: the frame `frame` noted.
pub(crate) fn mark(frame: u64) -> u64 {
    frame.wrapping_add(1)
}

/// The thread could not be started: turns are hashed in line.
static NO_THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Hands a texture's turn to the thread (started at the first one). A
/// texture whose turn is queued already is not queued again.
pub(crate) fn hand(history: &std::sync::Arc<super::History>) {
    use std::sync::mpsc;
    type Sent = std::sync::Arc<super::History>;
    static QUEUE: OnceLock<std::sync::Mutex<mpsc::Sender<Sent>>> = OnceLock::new();
    if history.turn_queued.swap(true, Relaxed) {
        add(T_BEHIND_BUSY, 1);
        return;
    }
    let sender = QUEUE.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Sent>();
        let spawned = std::thread::Builder::new()
            .name("victory texture turns".into())
            .spawn(move || {
                while let Ok(history) = rx.recv() {
                    history.turn_queued.store(false, Relaxed);
                    super::hash_turn_behind(&history);
                }
            });
        if spawned.is_err() {
            NO_THREAD.store(true, Relaxed);
            tracing::warn!("the thread for textures' turns could not start: they are hashed in line again");
        }
        std::sync::Mutex::new(tx)
    });
    let sent = sender
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .send(history.clone())
        .is_ok();
    if sent {
        add(T_GIVEN, 1);
    } else {
        history.turn_queued.store(false, Relaxed);
    }
}

/// The frame line's words for [`TURNS`], taken.
pub(crate) fn line(frames: f64) -> Option<String> {
    let t: [u64; TURN_COUNTERS] = std::array::from_fn(|i| TURNS[i].swap(0, Relaxed));
    if t.iter().all(|&n| n == 0) {
        return None;
    }
    let f = |i: usize| t[i] as f64 / frames;
    let mut line = format!(
        "textures' checks per frame: write watch asked {:.0}x ({:.1} ms), guards asked {:.0}x ({:.1} ms), \
         {:.0} of them alone as view memory (VICTORY_TEXTURE_VIEW_GUARDS={}); hashes on the turn (the guards saw no write) {:.0} ({:.1} MB) in line, {:.0} spared as hashed already \
         this frame (VICTORY_TEXTURE_HASH_ONCE={}), {:.0} given to their thread (VICTORY_TEXTURE_HASH_BEHIND={}, \
         {:.0} queued already), which hashed {:.0} ({:.1} MB) and found {:.1} changed",
        f(T_WATCH),
        f(T_WATCH_NS) / 1e6,
        f(T_GUARD),
        f(T_GUARD_NS) / 1e6,
        f(T_VIEW_GUARDS),
        u8::from(view_guards()),
        f(T_HASHED),
        f(T_HASHED_BYTES) / 1e6,
        f(T_SPARED),
        u8::from(hash_once()),
        f(T_GIVEN),
        u8::from(hash_behind()),
        f(T_BEHIND_BUSY),
        f(T_BEHIND),
        f(T_BEHIND_BYTES) / 1e6,
        f(T_BEHIND_CHANGED),
    );
    if ask_lean() {
        use std::fmt::Write;
        let _ = write!(
            line,
            "; VICTORY_TEXTURE_ASK_LEAN=1 {:.0} queries ({:.2} ms including classification, waits and journal), \
             {:.0} clean without collecting pages, {:.0} answered by published bits",
            f(T_LEAN),
            f(T_LEAN_NS) / 1e6,
            f(T_LEAN_CLEAN),
            f(T_LEAN_BITS),
        );
    }
    Some(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_alone_only_with_the_switch_the_guards_and_a_view() {
        assert!(guards_alone(true, true, || true));
        assert!(!guards_alone(false, true, || true));
        assert!(!guards_alone(true, false, || true));
        assert!(!guards_alone(true, true, || false));
        // The view is not looked up with the switch or the guards off.
        assert!(!guards_alone(false, true, || unreachable!()));
        assert!(!guards_alone(true, false, || unreachable!()));
    }

    #[test]
    fn spared_only_in_the_frame_hashed_and_with_the_switch() {
        assert!(!spared(false, mark(10), 10));
        assert!(!spared(true, 0, 10));
        assert!(spared(true, mark(10), 10));
        assert!(!spared(true, mark(10), 11));
        assert!(!spared(true, mark(9), 10));
        // Frame 0 is told from "never".
        assert!(spared(true, mark(0), 0));
    }

    #[test]
    fn giving_reports_only_a_given_turn() {
        let ((), given) = giving(|| {});
        assert!(!given);
        let ((), given) = giving(|| assert!(give()));
        assert!(given);
        // Outside `giving` a turn is not given.
        assert!(!give());
        let ((), given) = giving(|| {});
        assert!(!given);
    }

    #[test]
    fn turn_mark_is_cleared_by_reading() {
        begin();
        assert!(!took_turn());
        on_turn();
        assert!(took_turn());
        assert!(!took_turn());
    }
}
