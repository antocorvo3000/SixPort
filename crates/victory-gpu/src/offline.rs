//! Concurrency for offline cache preparation.

const MIB: u64 = 1 << 20;
const RESERVE: u64 = 2048 * MIB;
const BYTES_PER_THREAD: u64 = 512 * MIB;
/// What the AMD compiler takes for one large pipeline of paged shaders
/// (one thread peaked at 3.8 GB; five at once took 29.5 GB, 2 Dec).
const BYTES_PER_PIPELINE: u64 = 8192 * MIB;

/// Number of cache preparation threads, with two logical CPUs left free
/// and a RAM budget for the driver compiler and the cache worker.
pub fn warm_threads() -> usize {
    let override_threads = std::env::var("VICTORY_WARM_THREADS")
        .ok()
        .and_then(|value| value.trim().parse::<std::num::NonZeroUsize>().ok());
    if let Some(threads) = override_threads {
        return threads.get();
    }

    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let memory = crate::host::available_physical_ram();
    threads_for(cpus, memory, BYTES_PER_THREAD)
}

/// Number of pipeline compilation threads: as [`warm_threads`], with the
/// memory of one driver compilation per thread, counted against both free
/// RAM and free commit (Windows fails allocations once commit runs out).
pub fn pipeline_threads() -> usize {
    let override_threads = std::env::var("VICTORY_WARM_THREADS")
        .ok()
        .and_then(|value| value.trim().parse::<std::num::NonZeroUsize>().ok());
    if let Some(threads) = override_threads {
        return threads.get();
    }
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let memory = free_memory().map(|(ram, commit)| ram.min(commit));
    threads_for(cpus, memory, BYTES_PER_PIPELINE)
}

/// Free physical memory and free commit (what can still be allocated before
/// Windows runs out of virtual memory), in bytes.
fn free_memory() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some((m.ullAvailPhys, m.ullAvailPageFile))
}

const GATE_FREE_RAM: u64 = 4096 * MIB;
const GATE_FREE_COMMIT: u64 = 6144 * MIB;
const GATE_STAGGER: std::time::Duration = std::time::Duration::from_millis(1500);

/// Lets a new pipeline compilation start only while the machine has memory
/// for it. The driver's compiler can take gigabytes for one large pipeline:
/// 18 at once took 66 GB of commit on a 32 GB machine and Windows ran out of
/// virtual memory. Starts are spaced so the memory of the last one shows up
/// before the next is let in; one compilation always runs.
#[derive(Default)]
pub struct MemoryGate {
    running: std::sync::atomic::AtomicUsize,
    last: std::sync::Mutex<Option<std::time::Instant>>,
}

/// One compilation let in by [`MemoryGate::enter`]; leaving drops it.
pub struct GatePass<'a>(&'a MemoryGate);

impl Drop for GatePass<'_> {
    fn drop(&mut self) {
        self.0.running.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

impl MemoryGate {
    pub fn enter(&self) -> GatePass<'_> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        loop {
            {
                let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
                let running = self.running.load(Acquire);
                let room = free_memory().is_none_or(|(ram, commit)| {
                    ram >= GATE_FREE_RAM && commit >= GATE_FREE_COMMIT
                });
                let paced = last.is_none_or(|t| t.elapsed() >= GATE_STAGGER);
                if running == 0 || (room && paced) {
                    self.running.fetch_add(1, AcqRel);
                    *last = Some(std::time::Instant::now());
                    return GatePass(self);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }

    /// Compilations running now.
    pub fn running(&self) -> usize {
        self.running.load(std::sync::atomic::Ordering::Acquire)
    }
}

fn threads_for(cpus: usize, available: Option<u64>, per_thread: u64) -> usize {
    let cpu_limit = cpus.saturating_sub(2);
    let memory_limit = available.map_or(1, |bytes| {
        (bytes.saturating_sub(RESERVE) / per_thread) as usize
    });
    cpu_limit.min(memory_limit).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaves_cpu_and_memory_headroom() {
        assert_eq!(threads_for(16, Some(16 << 30), BYTES_PER_THREAD), 14);
        assert_eq!(threads_for(16, Some(4 << 30), BYTES_PER_THREAD), 4);
        assert_eq!(threads_for(16, Some(1 << 30), BYTES_PER_THREAD), 1);
        assert_eq!(threads_for(1, Some(16 << 30), BYTES_PER_THREAD), 1);
        assert_eq!(threads_for(16, None, BYTES_PER_THREAD), 1);
    }
}
