//! Texture upload budget counted in wall seconds
//! (`VICTORY_UPLOAD_SECONDS=1`, off by default).
//!
//! The heap pass otherwise allows a fixed number of bytes each frame
//! (`VICTORY_TEXTURE_STAGE_MB`). At a low frame rate that is fewer bytes a
//! second, so textures the title has already loaded wait behind the frame.
//! With the switch the same bytes are counted across frames for one second,
//! and the upload thread keeps passing until that second's budget is spent
//! or nothing is due. A pass still stops on its own time slice so a
//! submission can take the pass; the next slice continues.
//!
//! What the card shows does not change here. A slot is published only after
//! its copy has been recorded ahead of the draws, or after the copy queue's
//! fence has completed, as the upload path already does.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

static ON: OnceLock<bool> = OnceLock::new();
static LIMIT: OnceLock<u64> = OnceLock::new();
static START: AtomicU64 = AtomicU64::new(0);
static SPENT: AtomicU64 = AtomicU64::new(0);
static CHARGED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn on() -> bool {
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_UPLOAD_SECONDS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                mb_per_s = limit_mb(),
                pass_ms = pass_ms(),
                "texture uploads use a budget per second (VICTORY_UPLOAD_SECONDS=1)"
            );
        }
        on
    })
}

fn limit_mb() -> u64 {
    *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_UPLOAD_MB_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|n| *n > 0)
            .unwrap_or(1024)
    })
}

pub(crate) fn limit_bytes() -> u64 {
    limit_mb() << 20
}

/// How long one slice of the upload thread runs before it yields the pass.
/// `VICTORY_UPLOAD_PASS_MS`, 40 by default.
pub(crate) fn pass_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_UPLOAD_PASS_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|n| *n > 0)
            .unwrap_or(40)
    })
}

/// The per-frame counter is cleared when the frame changes only while the
/// per-second budget is off. A new frame must not grant another full budget
/// inside the same second.
pub(crate) fn clear_frame_spent(seconds: bool, frame_changed: bool) -> bool {
    frame_changed && !seconds
}

/// The per-second counter is cleared once a second has elapsed, and only
/// while the per-second budget is on.
pub(crate) fn clear_window(seconds: bool, elapsed_ms: u64) -> bool {
    seconds && elapsed_ms >= 1000
}

/// Whether this pass should stop before staging another texture.
///
/// `frame_spent` is what the caller has staged since the frame changed
/// (ignored when `seconds` is set). `window_spent` is what it has staged
/// since the second began (ignored otherwise). The time slice `span` still
/// ends one pass either way.
pub(crate) fn pass_should_stop(
    seconds: bool,
    frame_spent: u64,
    window_spent: u64,
    frame_limit: u64,
    second_limit: u64,
    elapsed: Duration,
    span: Duration,
) -> bool {
    let over = if seconds {
        window_spent >= second_limit
    } else {
        frame_spent >= frame_limit
    };
    over || elapsed > span
}

/// Whether the upload thread should run another pass. With the per-second
/// budget it continues while the second has bytes left and slots are due,
/// instead of stopping after a fixed number of passes per wake.
pub(crate) fn keep_passing(seconds: bool, window_full: bool, passes: usize, cap: usize) -> bool {
    if seconds { !window_full } else { passes < cap }
}

fn roll(now_ms: u64) {
    let start = START.load(Relaxed);
    let now = now_ms.max(1);
    if start == 0 {
        let _ = START.compare_exchange(0, now, Relaxed, Relaxed);
        return;
    }
    if clear_window(true, now.saturating_sub(start))
        && START.compare_exchange(start, now, Relaxed, Relaxed).is_ok()
    {
        SPENT.store(0, Relaxed);
    }
}

/// Bytes staged in the current second. Rolls the window first.
pub(crate) fn window_spent(now_ms: u64) -> u64 {
    if !on() {
        return 0;
    }
    roll(now_ms);
    SPENT.load(Relaxed)
}

pub(crate) fn charge(bytes: u64) {
    SPENT.fetch_add(bytes, Relaxed);
    CHARGED.fetch_add(bytes, Relaxed);
}

pub(crate) fn log() {
    if !on() {
        return;
    }
    let bytes = CHARGED.swap(0, Relaxed);
    tracing::info!(
        mb = bytes >> 20,
        "texture bytes staged under the per-second budget (VICTORY_UPLOAD_SECONDS=1)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_frame_does_not_reset_the_per_second_budget() {
        assert!(!clear_frame_spent(true, true));
        assert!(clear_frame_spent(false, true));
        assert!(!clear_frame_spent(false, false));
        assert!(clear_window(true, 1000));
        assert!(!clear_window(true, 999));
        assert!(!clear_window(false, 5000));
    }

    #[test]
    fn the_per_second_budget_stops_on_bytes_in_the_window_not_the_frame() {
        let slice = Duration::from_millis(40);
        let elapsed = Duration::from_millis(10);
        // A full frame budget would stop the old path. The second still has room.
        assert!(!pass_should_stop(
            true,
            1024 << 20,
            1000,
            1024 << 20,
            1024 << 20,
            elapsed,
            slice
        ));
        // The second is spent, even though this frame has staged nothing.
        assert!(pass_should_stop(
            true,
            0,
            1024 << 20,
            1024 << 20,
            1024 << 20,
            elapsed,
            slice
        ));
        // Off: a new frame's zero spend does not stop, and a full frame does.
        assert!(!pass_should_stop(
            false,
            0,
            1024 << 20,
            1024 << 20,
            1,
            elapsed,
            slice
        ));
        assert!(pass_should_stop(
            false,
            1024 << 20,
            0,
            1024 << 20,
            u64::MAX,
            elapsed,
            slice
        ));
        // The time slice ends a pass either way.
        assert!(pass_should_stop(
            true,
            0,
            0,
            1024 << 20,
            1024 << 20,
            Duration::from_millis(41),
            slice
        ));
    }

    #[test]
    fn the_upload_thread_keeps_passing_until_the_second_is_spent() {
        assert!(keep_passing(true, false, 8, 8));
        assert!(!keep_passing(true, true, 1, 8));
        assert!(!keep_passing(false, false, 8, 8));
        assert!(keep_passing(false, true, 3, 8));
    }
}
