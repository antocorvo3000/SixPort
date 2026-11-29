//! Off-thread work for a host command list while recording continues on the
//! title thread: the pass over the heap's buffer views (`crate::draw`).
//!
//! Off by default (`VICTORY_HEAP_PASS_ASIDE=1` enables it). When off, the pass
//! runs inline where it is needed. When on, the worker finds host-copy refreshes
//! and builds host buffer descriptors while the recording thread continues, and
//! `HostList::close` waits for completion so both descriptors and refreshes are
//! ready at their original step position before submission.

use super::*;

/// A host copy and the byte range `(from, len)` to refresh.
pub(crate) type Refresh = (std::sync::Arc<crate::shadow::Shadow>, usize, usize);

/// Pending off-thread refresh discovery for a host command list.
pub(crate) struct Coming(Mutex<Option<Vec<Refresh>>>, std::sync::Condvar);

/// Microseconds spent waiting at `HostList::close` for off-thread heap passes.
pub(crate) static WAITED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Coming {
    /// Waits for the worker to finish and returns the discovered refreshes.
    pub(crate) fn wait(&self) -> Vec<Refresh> {
        let began = std::time::Instant::now();
        let mut found = self.0.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(found) = found.take() {
                WAITED.fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                return found;
            }
            found = self.1.wait(found).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn found(&self, what: Vec<Refresh>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(what);
        self.1.notify_all();
    }
}

/// Whether the heap buffer view pass runs off the recording thread
/// (`VICTORY_HEAP_PASS_ASIDE=1`; off by default).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_from(std::env::var("VICTORY_HEAP_PASS_ASIDE").ok().as_deref()))
}

fn on_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

type Job = Box<dyn FnOnce() + Send>;

/// Queues `work` onto the dedicated background worker (or runs inline if the
/// worker thread cannot be spawned/reached).
pub(crate) fn begin(work: impl FnOnce() -> Vec<Refresh> + Send + 'static) -> std::sync::Arc<Coming> {
    static THREAD: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = OnceLock::new();
    let coming = std::sync::Arc::new(Coming(Mutex::new(None), std::sync::Condvar::new()));
    let told = coming.clone();
    let job: Job = Box::new(move || {
        // Always signal `Coming` even if `work` unwinds so `close` never hangs.
        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_default();
        told.found(found);
    });
    let thread = THREAD.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-aside".into())
            .spawn(move || {
                for job in jobs {
                    job();
                }
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match thread {
        Some(send) => {
            if let Err(job) = send.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
                (job.0)();
            }
        }
        None => job(),
    }
    coming
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_defaults_off_and_parses_values() {
        assert!(!on_from(None));
        assert!(!on_from(Some("")));
        assert!(!on_from(Some("0")));
        assert!(on_from(Some("1")));
        assert!(on_from(Some(" 1 ")));
    }

    #[test]
    fn what_is_found_is_waited_for_and_a_panic_lets_the_list_go_on() {
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let coming = begin(move || {
            let _ = wait.recv();
            Vec::new()
        });
        assert!(coming.0.lock().unwrap().is_none());
        go.send(()).unwrap();
        assert!(coming.wait().is_empty());
        assert!(begin(|| panic!("worker panic")).wait().is_empty());
        assert!(begin(Vec::new).wait().is_empty());
    }
}
