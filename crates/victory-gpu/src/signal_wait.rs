//! Measures time spent in title calls waiting for GPU fence events.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::Instant;

use windows_sys::Win32::Foundation::{GetLastError, SetLastError, WAIT_OBJECT_0, WAIT_TIMEOUT};

static PENDING: LazyLock<Mutex<HashMap<usize, usize>>> = LazyLock::new(Default::default);
/// Registrations still outstanding. A title wait looks at the map only when
/// this is not zero, so a poll of some other event stays a plain wait.
static PENDING_N: AtomicU64 = AtomicU64::new(0);
static EVENT_US: AtomicU64 = AtomicU64::new(0);
static FENCE_US: AtomicU64 = AtomicU64::new(0);
static PACE_US: AtomicU64 = AtomicU64::new(0);
/// Polls (a zero time-out) of a fence event that was not signalled yet, from
/// the first such poll until the signal. The blocking-wait total does not
/// include this stretch.
static SPIN_US: AtomicU64 = AtomicU64::new(0);
static SPINNING: LazyLock<Mutex<HashMap<usize, Instant>>> = LazyLock::new(Default::default);

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OVERLAP_WAIT_TIMING").is_some_and(|v| v == "1"))
}

pub(crate) fn registered(event: usize) {
    if enabled() {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        *pending.entry(event).or_default() += 1;
        PENDING_N.fetch_add(1, Relaxed);
    }
}

pub(crate) fn signalled(event: usize) {
    if enabled() {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = pending.get_mut(&event) {
            *count -= 1;
            if *count == 0 {
                pending.remove(&event);
            }
            PENDING_N.fetch_sub(1, Relaxed);
        }
        drop(pending);
        close_spin(event);
    }
}

fn close_spin(event: usize) {
    if let Some(started) = SPINNING.lock().unwrap_or_else(|e| e.into_inner()).remove(&event) {
        add(&SPIN_US, started);
    }
}

/// Called by the title's Win32 import wrappers. Only handles with a pending
/// fence registration at entry count, including waits that time out.
pub fn single(event: usize, timeout_ms: u32, wait: impl FnOnce() -> u32) -> u32 {
    if !enabled() {
        return wait();
    }
    if timeout_ms == 0 {
        if PENDING_N.load(Relaxed) == 0 {
            return wait();
        }
        // SAFETY: both functions access this thread's Win32 last-error value.
        let saved = unsafe { GetLastError() };
        let tracked = PENDING.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&event);
        unsafe { SetLastError(saved) };
        let result = wait();
        if tracked && result == WAIT_TIMEOUT {
            let saved = unsafe { GetLastError() };
            SPINNING.lock().unwrap_or_else(|e| e.into_inner()).entry(event).or_insert_with(Instant::now);
            unsafe { SetLastError(saved) };
        }
        return result;
    }
    // SAFETY: both functions access this thread's Win32 last-error value.
    let saved = unsafe { GetLastError() };
    let tracked = PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&event);
    // A poll already started this wait. Count it up to here, then the
    // blocking call on its own, so the two totals do not overlap.
    if tracked {
        close_spin(event);
    }
    let started = tracked.then(Instant::now);
    unsafe { SetLastError(saved) };
    let result = wait();
    if let Some(started) = started {
        let saved = unsafe { GetLastError() };
        if matches!(result, WAIT_OBJECT_0 | WAIT_TIMEOUT) {
            add(&EVENT_US, started);
        }
        unsafe { SetLastError(saved) };
    }
    result
}

fn add(counter: &AtomicU64, started: Instant) {
    counter.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
}

pub(crate) fn blocking_fence(started: Option<Instant>) {
    if let Some(started) = started {
        add(&FENCE_US, started);
    }
}

pub(crate) fn pacing(started: Option<Instant>) {
    if let Some(started) = started {
        add(&PACE_US, started);
    }
}

pub(crate) fn per_frame(frames: f64) -> [f64; 4] {
    [&EVENT_US, &FENCE_US, &PACE_US, &SPIN_US]
        .map(|counter| counter.swap(0, Relaxed) as f64 / 1000.0 / frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{HRESULT, S_OK, This, slot};
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, SetLastError};
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    fn timing_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn title_fence_wait_timing_preserves_native_wait_results() {
        let _timing = timing_lock();
        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(fence, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence),
            S_OK
        );
        // SAFETY: a plain auto-reset event, closed after its fence is done.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let register = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(fence, 0x48);
        // SAFETY: `event` is live throughout the test.
        let wait = |ms| {
            single(event as usize, ms, || unsafe {
                WaitForSingleObject(event, ms)
            })
        };
        assert_eq!(register(fence, 1, event), S_OK);
        assert_eq!(register(fence, 2, event), S_OK);
        let before = EVENT_US.load(Relaxed);
        let spins = SPIN_US.load(Relaxed);
        assert_eq!(wait(0), WAIT_TIMEOUT);
        assert_eq!(EVENT_US.load(Relaxed), before);
        // The poll has not been closed yet: the signal (or a blocking wait) adds it.
        assert_eq!(SPIN_US.load(Relaxed), spins);
        assert_eq!(wait(10), WAIT_TIMEOUT);
        assert_eq!(EVENT_US.load(Relaxed) > before, enabled());
        assert_eq!(SPIN_US.load(Relaxed) >= spins, true);

        crate::fence::set(fence, 1);
        assert_eq!(wait(0), WAIT_OBJECT_0);
        assert_eq!(
            PENDING.lock().unwrap().contains_key(&(event as usize)),
            enabled()
        );
        crate::fence::set(fence, 2);
        assert_eq!(wait(0), WAIT_OBJECT_0);
        assert!(!PENDING.lock().unwrap().contains_key(&(event as usize)));

        assert_eq!(register(fence, 3, event), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence),
            0
        );
        assert!(!PENDING.lock().unwrap().contains_key(&(event as usize)));
        unsafe { CloseHandle(event) };
    }

    /// A zero time-out poll is counted from the miss until the signal, once.
    /// A later poll that finds the event set does not add that stretch again.
    /// The native result and the thread's last-error stay what the wait left.
    #[test]
    fn title_fence_poll_closes_on_the_signal_and_is_not_counted_twice() {
        let _timing = timing_lock();
        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(fence, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence),
            S_OK
        );
        // SAFETY: a plain auto-reset event, closed after its fence is done.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let register = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(fence, 0x48);
        let wait = |ms| {
            single(event as usize, ms, || unsafe { WaitForSingleObject(event, ms) })
        };
        assert_eq!(register(fence, 1, event), S_OK);
        // SAFETY: this thread's Win32 last-error value.
        unsafe { SetLastError(0x4C11) };
        assert_eq!(wait(0), WAIT_TIMEOUT);
        let left = unsafe { GetLastError() };
        unsafe { SetLastError(0x4C11) };
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert_eq!(left, unsafe { GetLastError() });

        let spins = SPIN_US.load(Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(20));
        crate::fence::set(fence, 1);
        let after = SPIN_US.load(Relaxed);
        if enabled() {
            assert!(after > spins, "the poll is counted when the signal closes it");
        } else {
            assert_eq!(after, spins);
        }
        assert_eq!(wait(0), WAIT_OBJECT_0);
        assert_eq!(SPIN_US.load(Relaxed), after, "a poll that finds the signal does not count again");
        assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
        unsafe { CloseHandle(event) };
    }
}
