//! A host command list wrapper that batches consecutive barrier calls
//! (`VICTORY_JOIN_BARRIERS=1`, off by default).
//!
//! State transitions and UAV barriers are held in order and emitted in a single
//! `ResourceBarrier` call when a non-barrier command touches the list via
//! `Deref`, or when the same resource transitions twice. Adjacent duplicate UAV
//! barriers within a held batch are dropped (and a global `NULL` UAV barrier
//! supersedes narrower UAV barriers in the same batch).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether barriers are batched (`VICTORY_JOIN_BARRIERS=1`, off by default).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| enabled_from(std::env::var("VICTORY_JOIN_BARRIERS").ok().as_deref()))
}

fn enabled_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Borrowed barrier descriptions held until the next command or flush.
struct Held(Vec<D3D12_RESOURCE_BARRIER>);

// SAFETY: barrier descriptors hold borrowed free-threaded D3D12 pointers.
unsafe impl Send for Held {}

/// Since the last frame-rate line: barrier calls asked for while batching was
/// active, and `ResourceBarrier` calls actually emitted.
pub(crate) static STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) struct Rec {
    list: ID3D12GraphicsCommandList,
    any: AtomicBool,
    held: Mutex<Held>,
    #[cfg(test)]
    join_override: Option<bool>,
}

impl Rec {
    pub(crate) fn new(list: ID3D12GraphicsCommandList) -> Self {
        Self {
            list,
            any: AtomicBool::new(false),
            held: Mutex::new(Held(Vec::new())),
            #[cfg(test)]
            join_override: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_join(list: ID3D12GraphicsCommandList, join: bool) -> Self {
        Self {
            list,
            any: AtomicBool::new(false),
            held: Mutex::new(Held(Vec::new())),
            join_override: Some(join),
        }
    }

    fn joining(&self) -> bool {
        #[cfg(test)]
        if let Some(join) = self.join_override {
            return join;
        }
        on()
    }

    /// Records `barriers` immediately or batches them until the next command.
    ///
    /// # Safety
    /// As `ResourceBarrier`: an open command list and live resources.
    pub(crate) unsafe fn barriers(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if barriers.is_empty() {
            return;
        }
        if !self.joining() {
            if self.any.load(Relaxed) {
                self.flush();
            }
            // SAFETY: caller guarantees an open list and live resources.
            unsafe { self.list.ResourceBarrier(barriers) };
            return;
        }
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        // Flush first if any resource in `barriers` already has a transition or
        // aliasing barrier queued so one `ResourceBarrier` call never names the
        // same resource transition twice.
        if barriers
            .iter()
            .filter_map(named)
            .any(|r| held.0.iter().filter_map(named).any(|h| h == r))
        {
            // SAFETY: held barriers belong to this open list with live resources.
            unsafe { self.list.ResourceBarrier(&held.0) };
            held.0.clear();
            STATS[1].fetch_add(1, Relaxed);
        }
        for b in barriers {
            if let Some(uav_ptr) = uav_resource(b) {
                if held.0.iter().any(|h| uav_resource(h) == Some(0)) {
                    continue;
                }
                if uav_ptr == 0 {
                    // A global UAV barrier orders all prior shader writes in this
                    // run, superseding narrower UAV barriers queued without work
                    // between them.
                    held.0.retain(|h| uav_resource(h).is_none());
                } else if held.0.iter().any(|h| uav_resource(h) == Some(uav_ptr)) {
                    continue;
                }
            }
            // SAFETY: bitwise copy of a descriptor whose interface pointers are
            // borrowed via `ManuallyDrop` and never dropped through `Held`.
            held.0.push(unsafe { std::ptr::read(b) });
        }
        STATS[0].fetch_add(1, Relaxed);
        self.any.store(!held.0.is_empty(), Relaxed);
    }

    /// Emits any held barriers in a single `ResourceBarrier` call.
    pub(crate) fn flush(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        self.any.store(false, Relaxed);
        if held.0.is_empty() {
            return;
        }
        // SAFETY: barriers were queued for this open list in order and their
        // resources remain live until list reset.
        unsafe { self.list.ResourceBarrier(&held.0) };
        held.0.clear();
        STATS[1].fetch_add(1, Relaxed);
    }

    /// Drops any held barriers without issuing commands (for command-list reset).
    pub(crate) fn clear_held(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        self.any.store(false, Relaxed);
        held.0.clear();
    }

    #[cfg(test)]
    fn held_len(&self) -> usize {
        self.held.lock().unwrap_or_else(|e| e.into_inner()).0.len()
    }
}

/// Interface pointer for a transition or aliasing barrier (`None` for UAV).
fn named(b: &D3D12_RESOURCE_BARRIER) -> Option<usize> {
    // SAFETY: `b.Type` selects the active union field; pointer read only.
    unsafe {
        let p: Option<&ID3D12Resource> = match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => b.Anonymous.Transition.pResource.as_ref(),
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => b.Anonymous.Aliasing.pResourceAfter.as_ref(),
            _ => None,
        };
        p.map(|r| windows::core::Interface::as_raw(r) as usize)
    }
}

/// Raw resource pointer for a UAV barrier (`Some(0)` for global `NULL`), or
/// `None` for non-UAV barriers.
fn uav_resource(b: &D3D12_RESOURCE_BARRIER) -> Option<usize> {
    if b.Type != D3D12_RESOURCE_BARRIER_TYPE_UAV {
        return None;
    }
    // SAFETY: `Type == UAV` selects the `UAV` union field; raw pointer read only.
    unsafe {
        Some(
            b.Anonymous
                .UAV
                .pResource
                .as_ref()
                .map_or(0, |r| windows::core::Interface::as_raw(r) as usize),
        )
    }
}

impl std::ops::Deref for Rec {
    type Target = ID3D12GraphicsCommandList;

    /// Returns the underlying list after flushing any held barriers.
    fn deref(&self) -> &ID3D12GraphicsCommandList {
        if self.any.load(Relaxed) {
            self.flush();
        }
        &self.list
    }
}

/// Logs barrier batching statistics for the frame-rate line when active.
pub(crate) fn line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    if asked > 0.0 {
        tracing::info!(
            "barrier calls per frame (VICTORY_JOIN_BARRIERS): {asked:.0} asked for, {made:.0} made of them"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{transition, uav_barrier_on};
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    fn uav(ptr: usize) -> D3D12_RESOURCE_BARRIER {
        let mut b = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            ..Default::default()
        };
        // SAFETY: test-only raw pointer initialization inside the UAV union.
        unsafe {
            let slot: *mut usize = (&raw mut (*b.Anonymous.UAV).pResource).cast();
            slot.write(ptr);
        }
        b
    }

    fn uav_global() -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        }
    }

    fn buffer(device: &ID3D12Device, heap_type: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed buffer creation for WARP tests.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap_type,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: if heap_type == D3D12_HEAP_TYPE_DEFAULT {
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                        } else {
                            D3D12_RESOURCE_FLAG_NONE
                        },
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut res,
                )
                .unwrap();
        }
        res.unwrap()
    }

    fn execute_and_wait(
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        list: &ID3D12GraphicsCommandList,
    ) {
        // SAFETY: valid queue, list, and fence on the WARP device.
        unsafe {
            list.Close().unwrap();
            let cmd: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event: HANDLE = CreateEventW(None, false, false, None).unwrap();
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, INFINITE);
        }
    }

    #[test]
    fn join_barriers_switch_defaults_off() {
        assert!(!enabled_from(None));
        assert!(!enabled_from(Some("0")));
        assert!(enabled_from(Some("1")));
        assert!(enabled_from(Some(" 1 ")));
    }

    #[test]
    fn uav_resource_distinguishes_global_scoped_and_transition() {
        let global = uav(0);
        let scoped = uav(0x1234_5678);
        let trans = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            ..Default::default()
        };
        assert_eq!(uav_resource(&global), Some(0));
        assert_eq!(uav_resource(&scoped), Some(0x1234_5678));
        assert_eq!(uav_resource(&trans), None);
    }

    #[test]
    fn warp_rec_batches_dedups_uavs_and_flushes_before_commands() {
        let Some(device) = crate::inplace::tests::warp() else {
            return;
        };
        // SAFETY: plain WARP queue, allocator, list, and buffers.
        let (queue, _alloc, list) = unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();
            (queue, alloc, list)
        };
        let buf_a = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        let buf_b = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let readback = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

        // Write a known pattern into upload.
        // SAFETY: mapped upload buffer of 256 bytes.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            ptr.cast::<u32>().write(0xCAFE_BABE);
            upload.Unmap(0, None);
        }

        let rec = Rec::with_join(list, true);
        let made_before = STATS[1].load(Relaxed);

        // SAFETY: open list and live buffers.
        unsafe {
            rec.barriers(&[transition(
                &buf_a,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            rec.barriers(&[uav_barrier_on(&buf_a)]);
            // Duplicate scoped UAV on `buf_a` in the same run must be dropped.
            rec.barriers(&[uav_barrier_on(&buf_a)]);
            rec.barriers(&[transition(
                &buf_b,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
        assert_eq!(rec.held_len(), 3);

        // A global UAV barrier supersedes the scoped UAV on `buf_a`.
        // SAFETY: open list and live buffers.
        unsafe {
            rec.barriers(&[uav_global()]);
            // Subsequent scoped UAV is redundant behind the global UAV.
            rec.barriers(&[uav_barrier_on(&buf_b)]);
        }
        assert_eq!(rec.held_len(), 3);

        // Accessing the list via `Deref` flushes the 3 held barriers in one call.
        // SAFETY: `buf_a` is in `COPY_DEST` after the flushed batch.
        unsafe {
            rec.CopyBufferRegion(&buf_a, 0, &upload, 0, 4);
        }
        assert_eq!(rec.held_len(), 0);
        assert!(STATS[1].load(Relaxed) > made_before);

        // Transitioning the same resource twice without commands flushes the first
        // transition before holding the second.
        // SAFETY: `buf_a` is currently in `COPY_DEST`.
        unsafe {
            rec.barriers(&[transition(
                &buf_a,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            assert_eq!(rec.held_len(), 1);
            rec.barriers(&[transition(
                &buf_a,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            assert_eq!(rec.held_len(), 1);
            // `Deref` flushes `COPY_SOURCE` before the copy to readback.
            rec.CopyBufferRegion(&readback, 0, &buf_a, 0, 4);
        }
        assert_eq!(rec.held_len(), 0);

        execute_and_wait(&device, &queue, &rec);

        // SAFETY: fence completed; readback has 256 bytes.
        let got = unsafe {
            let mut ptr = std::ptr::null_mut();
            readback
                .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 4 }), Some(&mut ptr))
                .unwrap();
            let v = ptr.cast::<u32>().read();
            readback.Unmap(0, Some(&D3D12_RANGE::default()));
            v
        };
        assert_eq!(got, 0xCAFE_BABE);
    }

    #[test]
    fn warp_rec_with_joining_disabled_emits_without_holding() {
        let Some(device) = crate::inplace::tests::warp() else {
            return;
        };
        // SAFETY: plain WARP queue, allocator, list, and buffer.
        let (queue, _alloc, list) = unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();
            (queue, alloc, list)
        };
        let buf = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        let rec = Rec::with_join(list, false);
        // SAFETY: open list and live buffer.
        unsafe {
            rec.barriers(&[transition(
                &buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
        assert_eq!(rec.held_len(), 0);
        execute_and_wait(&device, &queue, &rec);
    }
}
