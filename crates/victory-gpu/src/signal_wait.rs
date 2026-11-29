//! Measures time spent in title calls waiting for GPU fence events.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::Instant;

use windows_sys::Win32::Foundation::{GetLastError, SetLastError, WAIT_OBJECT_0, WAIT_TIMEOUT};

static PENDING: LazyLock<Mutex<HashMap<usize, usize>>> = LazyLock::new(Default::default);
static EVENT_US: AtomicU64 = AtomicU64::new(0);
static FENCE_US: AtomicU64 = AtomicU64::new(0);
static PACE_US: AtomicU64 = AtomicU64::new(0);

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OVERLAP_WAIT_TIMING").is_some_and(|v| v == "1"))
}

pub(crate) fn registered(event: usize) {
    if enabled() {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        *pending.entry(event).or_default() += 1;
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
        }
    }
}

/// Called by the title's Win32 import wrappers. Only handles with a pending
/// fence registration at entry count, including waits that time out.
pub fn single(event: usize, timeout_ms: u32, wait: impl FnOnce() -> u32) -> u32 {
    if timeout_ms == 0 {
        return wait();
    }
    // SAFETY: both functions access this thread's Win32 last-error value.
    let saved = unsafe { GetLastError() };
    let tracked = PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&event);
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

pub(crate) fn per_frame(frames: f64) -> [f64; 3] {
    [&EVENT_US, &FENCE_US, &PACE_US]
        .map(|counter| counter.swap(0, Relaxed) as f64 / 1000.0 / frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{HRESULT, S_OK, This, slot};
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    #[test]
    fn title_fence_wait_timing_preserves_native_wait_results() {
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
        assert_eq!(wait(0), WAIT_TIMEOUT);
        assert_eq!(EVENT_US.load(Relaxed), before);
        assert_eq!(wait(10), WAIT_TIMEOUT);
        assert_eq!(EVENT_US.load(Relaxed) > before, enabled());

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
}
