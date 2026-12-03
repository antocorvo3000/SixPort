//! Concurrency for offline cache preparation.

const MIB: u64 = 1 << 20;
const RESERVE: u64 = 2048 * MIB;
const BYTES_PER_THREAD: u64 = 512 * MIB;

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

/// Number of pipeline compilation threads: every logical CPU but two. How
/// many compile at once is [`compile_gate`]'s call, from the free memory.
pub fn pipeline_threads() -> usize {
    let override_threads = std::env::var("VICTORY_WARM_THREADS")
        .ok()
        .and_then(|value| value.trim().parse::<std::num::NonZeroUsize>().ok());
    if let Some(threads) = override_threads {
        return threads.get();
    }
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    cpus.saturating_sub(2).max(1)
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
/// What one compilation running for a while may still take of the commit:
/// the AMD compiler took up to 6 GB for one large pipeline of paged
/// shaders (five at once 29.5 GB). Running out of commit makes Windows
/// fail allocations, so this one is counted in full.
const GATE_HELD_LARGE_COMMIT: u64 = 2048 * MIB;
/// The same in RAM: most large pipelines take far less (two or three
/// running at once held 3.7 GB), and running short of RAM only pages; the
/// warm's parent stops its worker below `SHORT_RAM`.
const GATE_HELD_LARGE_RAM: u64 = 1024 * MIB;
/// What one compilation that began moments ago is counted at: most
/// pipelines finish in milliseconds and take little.
const GATE_HELD_YOUNG: u64 = 512 * MIB;
/// A compilation still running after this is counted as large.
const GATE_YOUNG: std::time::Duration = std::time::Duration::from_secs(1);
/// Below this free RAM or commit the warm's parent stops its worker (the
/// pipelines it had in flight are made again one at a time).
const SHORT_RAM: u64 = 1536 * MIB;
const SHORT_COMMIT: u64 = 2048 * MIB;

/// What a compilation running for a second or more is counted at, RAM and
/// commit: `VICTORY_GATE_HELD_RAM_MB` and `VICTORY_GATE_HELD_COMMIT_MB`
/// (defaults below). Most such pipelines take far less than the largest;
/// the warm's parent stops its worker if memory still runs short.
fn held_large() -> (u64, u64) {
    static HELD: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *HELD.get_or_init(|| {
        let mb = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(default, |v| v * MIB)
        };
        (mb("VICTORY_GATE_HELD_RAM_MB", GATE_HELD_LARGE_RAM), mb("VICTORY_GATE_HELD_COMMIT_MB", GATE_HELD_LARGE_COMMIT))
    })
}

/// Lets a new pipeline compilation start only while the machine has memory
/// for it. The driver's compiler can take gigabytes for one large pipeline:
/// 18 at once took 66 GB of commit on a 32 GB machine and Windows ran out of
/// virtual memory. A new one starts while the free memory, less what the
/// running ones may still take, keeps a reserve: a compilation that began
/// moments ago counts little (most finish in milliseconds), one running for
/// a second or more counts as large. One compilation always runs.
#[derive(Default)]
pub struct MemoryGate {
    running: std::sync::Mutex<Vec<(u64, std::time::Instant)>>,
    next: std::sync::atomic::AtomicU64,
}

/// One compilation let in by [`MemoryGate::enter`]; leaving drops it.
pub struct GatePass<'a>(&'a MemoryGate, u64);

impl Drop for GatePass<'_> {
    fn drop(&mut self) {
        let mut running = self.0.running.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = running.iter().position(|&(id, _)| id == self.1) {
            running.swap_remove(at);
        }
    }
}

/// The gate every driver pipeline compilation of this process passes:
/// the game's own (pipelines started early, made at a draw) and the warm's.
pub fn compile_gate() -> &'static MemoryGate {
    static GATE: std::sync::OnceLock<MemoryGate> = std::sync::OnceLock::new();
    GATE.get_or_init(MemoryGate::default)
}

/// Whether the machine is about to run out of RAM or commit.
pub fn memory_short() -> bool {
    free_memory().is_some_and(|(ram, commit)| ram < SHORT_RAM || commit < SHORT_COMMIT)
}

impl MemoryGate {
    pub fn enter(&self) -> GatePass<'_> {
        loop {
            {
                let mut running = self.running.lock().unwrap_or_else(|e| e.into_inner());
                let (large_ram, large_commit) = held_large();
                let (held_ram, held_commit) = running.iter().fold((0, 0), |(ram, commit), (_, began)| {
                    if began.elapsed() < GATE_YOUNG {
                        (ram + GATE_HELD_YOUNG, commit + GATE_HELD_YOUNG)
                    } else {
                        (ram + large_ram, commit + large_commit)
                    }
                });
                let room = free_memory().is_none_or(|(ram, commit)| {
                    ram >= GATE_FREE_RAM + held_ram && commit >= GATE_FREE_COMMIT + held_commit
                });
                if running.is_empty() || room {
                    let id = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    running.push((id, std::time::Instant::now()));
                    return GatePass(self, id);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// Compilations running now.
    pub fn running(&self) -> usize {
        self.running.lock().unwrap_or_else(|e| e.into_inner()).len()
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
