//! Pool of idle `(ID3D12CommandAllocator, ID3D12GraphicsCommandList)` pairs
//! for host list preludes and epilogues (`VICTORY_PRELUDE_POOL=1`, off by default).

use super::{Host, Prelude, host, lazy_prelude};
use std::sync::{Mutex, OnceLock};

const IDLE_LIMIT: usize = 128;

struct IdlePrelude(Prelude);

// SAFETY: D3D12 command allocators and lists are free-threaded, and an idle
// prelude is not referenced by any command list in flight.
unsafe impl Send for IdlePrelude {}

pub(super) struct Pool(Mutex<Vec<IdlePrelude>>);

pub(super) static IDLE: Pool = Pool(Mutex::new(Vec::new()));

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| enabled_from(std::env::var("VICTORY_PRELUDE_POOL").ok().as_deref()))
}

fn enabled_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

impl Pool {
    pub(super) fn take_with(&self, make: impl FnOnce() -> Option<Prelude>) -> Option<Prelude> {
        let idle = self.0.lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(IdlePrelude(prelude)) = idle {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::info!("reused a state prelude (VICTORY_PRELUDE_POOL)"));
            Some(prelude)
        } else {
            make()
        }
    }

    pub(super) fn give(&self, prelude: Prelude) {
        let mut idle = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if idle.len() < IDLE_LIMIT {
            idle.push(IdlePrelude(prelude));
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

pub(super) enum Slot {
    Owned(OnceLock<Option<Prelude>>),
    Pooled(Mutex<Option<Prelude>>),
}

impl Slot {
    pub(super) fn new(owner: &Host) -> Self {
        let lazy = lazy_prelude();
        if lazy && enabled() {
            return Self::Pooled(Mutex::new(None));
        }
        let owned = OnceLock::new();
        if !lazy {
            let _ = owned.set(owner.make_prelude());
        }
        Self::Owned(owned)
    }

    pub(super) fn new_lazy() -> Self {
        if enabled() {
            Self::Pooled(Mutex::new(None))
        } else {
            Self::Owned(OnceLock::new())
        }
    }

    pub(super) fn record<T>(&self, pool: &Pool, record: impl FnOnce(&Prelude) -> T) -> Option<T> {
        self.record_with(pool, || host().and_then(Host::make_prelude), record)
    }

    fn record_with<T>(
        &self,
        pool: &Pool,
        make: impl FnOnce() -> Option<Prelude>,
        record: impl FnOnce(&Prelude) -> T,
    ) -> Option<T> {
        match self {
            Self::Owned(owned) => owned.get_or_init(make).as_ref().map(record),
            Self::Pooled(held) => {
                let mut held = held.lock().unwrap_or_else(|e| e.into_inner());
                if held.is_none() {
                    *held = pool.take_with(make);
                }
                held.as_ref().map(record)
            }
        }
    }

    /// Returns a pooled prelude after its submission has completed and the
    /// owning `HostList` has reset.
    pub(super) fn recycle(&self, pool: &Pool) {
        if let Self::Pooled(held) = self {
            let prelude = held.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(prelude) = prelude {
                pool.give(prelude);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    fn make_warp_prelude(device: &ID3D12Device) -> Option<Prelude> {
        // SAFETY: plain allocator and list creation on the WARP test device.
        unsafe {
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .ok()?;
            list.Close().ok()?;
            Some((allocator, list))
        }
    }

    #[test]
    fn prelude_pool_switch_defaults_off() {
        assert!(!enabled_from(None));
        assert!(!enabled_from(Some("0")));
        assert!(enabled_from(Some("1")));
        assert!(enabled_from(Some(" 1 ")));
    }

    #[test]
    fn warp_held_prelude_reuses_after_recycle_and_executes() {
        let Some(device) = crate::inplace::tests::warp() else {
            return;
        };
        // SAFETY: plain WARP queue and fence.
        let (queue, fence, event) = unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event: HANDLE = CreateEventW(None, false, false, None).unwrap();
            (queue, fence, event)
        };

        let pool = Pool(Mutex::new(Vec::new()));
        let first = Slot::Pooled(Mutex::new(None));
        let second = Slot::Pooled(Mutex::new(None));
        let ptr = |(allocator, _): &Prelude| allocator.as_raw() as usize;

        let held = first
            .record_with(&pool, || make_warp_prelude(&device), ptr)
            .unwrap();
        assert_eq!(
            first.record_with(&pool, || make_warp_prelude(&device), ptr),
            Some(held)
        );
        let other = second
            .record_with(&pool, || make_warp_prelude(&device), ptr)
            .unwrap();
        assert_ne!(other, held);
        assert_eq!(pool.len(), 0);

        // Record, execute, and wait on the first prelude before recycling.
        first
            .record_with(&pool, || make_warp_prelude(&device), |(alloc, list)| unsafe {
                alloc.Reset().unwrap();
                list.Reset(alloc, None).unwrap();
                list.Close().unwrap();
                let cmd: ID3D12CommandList = list.cast().unwrap();
                queue.ExecuteCommandLists(&[Some(cmd)]);
                queue.Signal(&fence, 1).unwrap();
                fence.SetEventOnCompletion(1, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            })
            .unwrap();

        first.recycle(&pool);
        assert_eq!(pool.len(), 1);

        let third = Slot::Pooled(Mutex::new(None));
        let reused = third
            .record_with(&pool, || make_warp_prelude(&device), |(alloc, list)| {
                let p = alloc.as_raw() as usize;
                // SAFETY: recycled after fence completion; reset and execute again.
                unsafe {
                    alloc.Reset().unwrap();
                    list.Reset(alloc, None).unwrap();
                    list.Close().unwrap();
                    let cmd: ID3D12CommandList = list.cast().unwrap();
                    queue.ExecuteCommandLists(&[Some(cmd)]);
                    queue.Signal(&fence, 2).unwrap();
                    fence.SetEventOnCompletion(2, event).unwrap();
                    WaitForSingleObject(event, INFINITE);
                }
                p
            })
            .unwrap();
        assert_eq!(reused, held);
        assert_eq!(pool.len(), 0);

        // Verify pool capacity cap at IDLE_LIMIT.
        for _ in 0..(IDLE_LIMIT + 8) {
            pool.give(make_warp_prelude(&device).unwrap());
        }
        assert_eq!(pool.len(), IDLE_LIMIT);
    }
}
