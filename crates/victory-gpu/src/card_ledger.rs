//! Card-resident objects, counted until the runtime releases them.
//!
//! The accounting walk counts host copies it can still name. A copy the sweep
//! hard-drops leaves that walk while the card can still be charging for it,
//! and several allocations are not host copies (a pool heap, a tile heap, a
//! device buffer, a swap-chain buffer, a shader-visible view heap). Each one
//! counted here is watched until the last reference the runtime holds goes.
//! The bytes are the runtime's: `GetResourceAllocationInfo` for a committed
//! resource, the heap's own size for a heap, and descriptor count times the
//! handle increment for a shader-visible view heap. A placed or reserved
//! resource adds no bytes: the heap it sits in is the card's memory. Upload,
//! read-back and L0 memory are not the card's local memory and are not counted.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Kinds of card-resident memory. The index is the private data's kind.
pub(crate) const HOST_TEXTURE: u8 = 0;
pub(crate) const PLACED: u8 = 1;
pub(crate) const RESERVED: u8 = 2;
pub(crate) const UAV: u8 = 3;
pub(crate) const POOL_HEAP: u8 = 4;
pub(crate) const TILE_HEAP: u8 = 5;
pub(crate) const FRAME: u8 = 6;
pub(crate) const PANEL: u8 = 7;
pub(crate) const AMBIENT: u8 = 8;
pub(crate) const FFX: u8 = 9;
pub(crate) const AWAKE: u8 = 10;
pub(crate) const VIEWS: u8 = 11;
const KINDS: usize = 12;

const NAMES: [&str; KINDS] = [
    "host textures",
    "placed textures",
    "reserved textures",
    "device buffers",
    "pool heaps",
    "tile heaps",
    "frame buffers",
    "panel",
    "ambient",
    "ffx",
    "awake",
    "view heaps",
];

/// Private data on an object we watch. Not the texture pool's key.
const KEY: GUID = GUID::from_u128(0xb7c31d04_6e2a_4c58_9f10_2d8a6c4e51b3);

static COUNTS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static BYTES: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
/// Evicted host copies made resident again in the drop, before the release.
static RESIDED: AtomicU64 = AtomicU64::new(0);
/// Evicted host copies whose residency could not be restored. Still released.
static STILL_EVICTED: AtomicU64 = AtomicU64::new(0);

/// An object the runtime holds, and releases with the resource or heap.
/// It does not hold that resource: the resource holds this.
#[repr(C)]
struct Hold {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    kind: u8,
    bytes: u64,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static HOLD: Methods = Methods([
    query as *const (),
    add_ref as *const (),
    release as *const (),
]);

unsafe extern "system" fn query(
    this: *mut c_void,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe {
        (*this.cast::<Hold>())
            .references
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box and leaves the count.
    unsafe {
        let left = (*this.cast::<Hold>())
            .references
            .fetch_sub(1, Ordering::AcqRel)
            - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Hold>());
            let kind = usize::from(gone.kind);
            if kind < KINDS {
                COUNTS[kind].fetch_sub(1, Ordering::Relaxed);
                BYTES[kind].fetch_sub(gone.bytes, Ordering::Relaxed);
            }
        }
        left
    }
}

/// Whether `object` holds an interface under `key`. Reading one adds a
/// reference; this releases that one.
pub(crate) fn holds_interface(object: &impl Interface, key: &GUID) -> bool {
    let Ok(child) = object.cast::<ID3D12Object>() else {
        return false;
    };
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let mut size = std::mem::size_of::<*mut c_void>() as u32;
    // SAFETY: `ptr` is ours; a missing key leaves it null.
    let found = unsafe {
        child
            .GetPrivateData(key, &mut size, Some((&raw mut ptr).cast()))
            .is_ok()
    };
    if found && !ptr.is_null() {
        // SAFETY: GetPrivateData of an interface added a reference. This is that one.
        drop(unsafe { IUnknown::from_raw(ptr) });
    }
    found
}

fn finite(bytes: u64) -> u64 {
    if bytes == u64::MAX { 0 } else { bytes }
}

/// Counts `object` as `kind` until the runtime releases it. A second watch
/// of the same object does not count it again.
pub(crate) fn watch_object(object: &impl Interface, kind: u8, bytes: u64) {
    if usize::from(kind) >= KINDS || holds_interface(object, &KEY) {
        return;
    }
    let Ok(child) = object.cast::<ID3D12Object>() else {
        return;
    };
    let bytes = finite(bytes);
    let made = Box::into_raw(Box::new(Hold {
        methods: &HOLD.0,
        references: AtomicU32::new(1),
        kind,
        bytes,
    }));
    let index = usize::from(kind);
    COUNTS[index].fetch_add(1, Ordering::Relaxed);
    BYTES[index].fetch_add(bytes, Ordering::Relaxed);
    // SAFETY: one reference, which this drop releases. On success the
    // object holds the other. On failure the drop is the last and the
    // count comes back off.
    unsafe {
        let unknown = IUnknown::from_raw(made.cast());
        // On failure `unknown` drops at the end of this block: that release
        // is the last one and takes the count just added back off. On
        // success the object keeps the remaining reference.
        let _attached = child.SetPrivateDataInterface(&KEY, &unknown).is_ok();
    }
}

/// Counts a committed resource at the size the runtime allocates for it.
pub(crate) fn watch_committed(resource: &ID3D12Resource, kind: u8) {
    watch_object(resource, kind, allocation_bytes(resource));
}

/// Counts `resource` as `kind` with `bytes` (0 for a placed or reserved one).
pub(crate) fn watch_resource(resource: &ID3D12Resource, kind: u8, bytes: u64) {
    watch_object(resource, kind, bytes);
}

/// The bytes the runtime allocates for `resource` (0 if it will not say).
pub(crate) fn allocation_bytes(resource: &ID3D12Resource) -> u64 {
    // SAFETY: plain queries on a live resource. The out pointer is ours.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        if resource.GetDevice(&mut device).is_err() {
            return 0;
        }
        let Some(device) = device else {
            return 0;
        };
        let desc = resource.GetDesc();
        finite(device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes)
    }
}

/// Counts a default heap at its own size. A placed resource in it is counted
/// apart, with no bytes.
pub(crate) fn watch_heap(heap: &ID3D12Heap, kind: u8) {
    // SAFETY: a plain query of a live heap.
    let bytes = unsafe { heap.GetDesc().SizeInBytes };
    watch_object(heap, kind, bytes);
}

/// Counts a shader-visible descriptor heap at count times the handle increment.
/// A heap that is not shader-visible is not the card's view memory.
pub(crate) fn watch_views(heap: &ID3D12DescriptorHeap) {
    // SAFETY: plain queries of a live heap and its device.
    let bytes = unsafe {
        let desc = heap.GetDesc();
        if !desc
            .Flags
            .contains(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)
        {
            return;
        }
        let mut device: Option<ID3D12Device> = None;
        if heap.GetDevice(&mut device).is_err() {
            return;
        }
        let Some(device) = device else {
            return;
        };
        u64::from(desc.NumDescriptors)
            * u64::from(device.GetDescriptorHandleIncrementSize(desc.Type))
    };
    watch_object(heap, VIEWS, bytes);
}

/// The card's use minus what this ledger still holds.
pub(crate) fn difference(card: u64, accounted: u64) -> i64 {
    let card = i64::try_from(card).unwrap_or(i64::MAX);
    let accounted = i64::try_from(accounted).unwrap_or(i64::MAX);
    card.saturating_sub(accounted)
}

/// True when a host copy was evicted and must be made resident before the
/// last release. Releasing it while it is non-resident leaves the charge.
pub(crate) fn reside_before_release(evicted: bool) -> bool {
    evicted
}

/// Makes `resource` resident. False on failure: the caller still releases it,
/// and this does not remove the device.
pub(crate) fn make_resident(resource: &ID3D12Resource) -> bool {
    // SAFETY: a live resource. Failure leaves residency as it was. The out
    // pointer is ours.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        if resource.GetDevice(&mut device).is_err() {
            return false;
        }
        let Some(device) = device else {
            return false;
        };
        let Ok(pageable) = resource.cast::<ID3D12Pageable>() else {
            return false;
        };
        device.MakeResident(&[Some(pageable)]).is_ok()
    }
}

pub(crate) fn note_resided() {
    RESIDED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_still_evicted() {
    STILL_EVICTED.fetch_add(1, Ordering::Relaxed);
}

/// The ledger sentence for the accounting line. `think_alive` is the host
/// copies this process still holds a `HostTexture` for. Kinds with nothing
/// alive are left out. The total is these kinds only.
pub(crate) fn account_line(card_used: u64, think_alive: u64) -> String {
    let mut parts = String::new();
    let mut sum = 0u64;
    for kind in 0..KINDS {
        let n = COUNTS[kind].load(Ordering::Relaxed);
        let bytes = BYTES[kind].load(Ordering::Relaxed);
        sum = sum.saturating_add(bytes);
        if n == 0 && bytes == 0 {
            continue;
        }
        parts.push_str(&format!(", {} {n} ({} MB)", NAMES[kind], bytes >> 20));
    }
    if parts.is_empty() {
        parts.push_str(", none");
    }
    let copies = COUNTS[usize::from(HOST_TEXTURE)].load(Ordering::Relaxed)
        + COUNTS[usize::from(PLACED)].load(Ordering::Relaxed)
        + COUNTS[usize::from(RESERVED)].load(Ordering::Relaxed);
    format!(
        "; ledger:{parts}; accounted {} MB, the card {} MB, difference {} MB; ledger host copies {copies}, we think {think_alive} are alive; made resident before release {}, still evicted {}",
        sum >> 20,
        card_used >> 20,
        difference(card_used, sum) / (1i64 << 20),
        RESIDED.load(Ordering::Relaxed),
        STILL_EVICTED.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    struct Snap {
        counts: [u64; KINDS],
        bytes: [u64; KINDS],
    }

    fn snap() -> Snap {
        Snap {
            counts: std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed)),
            bytes: std::array::from_fn(|i| BYTES[i].load(Ordering::Relaxed)),
        }
    }

    fn gate() -> std::sync::MutexGuard<'static, ()> {
        static GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        GATE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The real card stays shut while a game run holds it, and while the
    /// software adapter cannot be told from hardware.
    fn warp() -> Option<ID3D12Device> {
        // A file a game run creates while it holds the card, if the test
        // environment names one.
        if std::env::var_os("VICTORY_TEST_CARD_BUSY_FILE").is_some_and(|flag| std::path::Path::new(&flag).exists()) {
            return None;
        }
        let listed = std::process::Command::new("tasklist")
            .args(["/FI", "IMAGENAME eq victory.exe", "/NH"])
            .output()
            .ok()?;
        if String::from_utf8_lossy(&listed.stdout)
            .to_ascii_lowercase()
            .contains("victory.exe")
        {
            return None;
        }
        let adapter = crate::host::warp_adapter().ok()?;
        // SAFETY: the adapter was checked to be the software one.
        unsafe {
            let mut device = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            device
        }
    }

    fn local_usage(device: &ID3D12Device) -> Option<(u64, u64)> {
        // SAFETY: plain queries. A software adapter may report no local segment.
        unsafe {
            let dxgi: IDXGIDevice = device.cast().ok()?;
            let adapter = dxgi.GetAdapter().ok()?;
            let adapter3: IDXGIAdapter3 = adapter.cast().ok()?;
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            adapter3
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
                .ok()?;
            (info.Budget > 0).then_some((info.Budget, info.CurrentUsage))
        }
    }

    fn buffer(device: &ID3D12Device, width: u64) -> ID3D12Resource {
        let mut made = None;
        // SAFETY: a private committed buffer on this device.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: width,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut made,
                )
                .unwrap();
        }
        made.unwrap()
    }

    fn tiny_texture(device: &ID3D12Device) -> ID3D12Resource {
        let mut made = None;
        // SAFETY: a private 1x1 texture on this device.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 1,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut made,
                )
                .unwrap();
        }
        made.unwrap()
    }

    #[test]
    fn resident_release_is_only_for_an_evicted_copy() {
        assert!(reside_before_release(true));
        assert!(!reside_before_release(false));
    }

    #[test]
    fn difference_is_the_card_minus_the_ledger() {
        assert_eq!(difference(10 << 20, 3 << 20), 7i64 << 20);
        assert_eq!(difference(3 << 20, 10 << 20), -(7i64 << 20));
        assert_eq!(difference(0, 0), 0);
    }

    #[test]
    fn account_line_names_the_card_the_total_and_the_difference() {
        let line = account_line(5 << 20, 7);
        assert!(line.contains("the card 5 MB"), "{line}");
        assert!(line.contains("accounted "), "{line}");
        assert!(line.contains("difference "), "{line}");
        assert!(line.contains("we think 7 are alive"), "{line}");
    }

    #[test]
    fn a_dropped_resource_leaves_the_ledger_at_the_allocation_size() {
        let _hold = gate();
        let Some(device) = warp() else {
            return;
        };
        let before = snap();
        let before_use = local_usage(&device);
        let resource = buffer(&device, 64);
        // SAFETY: a plain query of the buffer just made.
        let info = unsafe { device.GetResourceAllocationInfo(0, &[resource.GetDesc()]) };
        assert_ne!(info.SizeInBytes, u64::MAX);
        assert_eq!(allocation_bytes(&resource), info.SizeInBytes);
        assert!(
            info.SizeInBytes >= 64 << 10,
            "a 64-byte default buffer took {} bytes",
            info.SizeInBytes
        );
        watch_committed(&resource, UAV);
        watch_committed(&resource, UAV);
        let mid = snap();
        assert_eq!(
            mid.counts[usize::from(UAV)],
            before.counts[usize::from(UAV)] + 1
        );
        assert_eq!(
            mid.bytes[usize::from(UAV)],
            before.bytes[usize::from(UAV)] + info.SizeInBytes
        );
        let texture = tiny_texture(&device);
        // SAFETY: a plain query of the texture just made.
        let texture_info = unsafe { device.GetResourceAllocationInfo(0, &[texture.GetDesc()]) };
        assert_eq!(allocation_bytes(&texture), texture_info.SizeInBytes);
        assert!(
            texture_info.SizeInBytes >= 64 << 10,
            "a 1x1 texture took {} bytes",
            texture_info.SizeInBytes
        );
        watch_committed(&texture, HOST_TEXTURE);
        let held_use = local_usage(&device);
        drop(texture);
        drop(resource);
        let after = snap();
        assert_eq!(
            after.counts, before.counts,
            "a dropped resource stayed in the ledger"
        );
        assert_eq!(
            after.bytes, before.bytes,
            "a dropped resource's bytes stayed in the ledger"
        );
        if let (Some((budget, used_before)), Some((_, used_held)), Some((_, used_after))) =
            (before_use, held_use, local_usage(&device))
        {
            if budget > 0 && used_held >= used_before.saturating_add(info.SizeInBytes) {
                assert!(
                    used_after < used_held,
                    "local use stayed at {used_after} after release (held {used_held})"
                );
            }
        }
    }

    #[test]
    fn a_second_reference_keeps_the_resource_until_it_goes() {
        let _hold = gate();
        let Some(device) = warp() else {
            return;
        };
        let before = snap();
        let resource = buffer(&device, 256);
        watch_committed(&resource, UAV);
        let kept = resource.clone();
        drop(resource);
        let mid = snap();
        assert_eq!(
            mid.counts[usize::from(UAV)],
            before.counts[usize::from(UAV)] + 1
        );
        drop(kept);
        let after = snap();
        assert_eq!(after.counts, before.counts);
        assert_eq!(after.bytes, before.bytes);
    }

    #[test]
    fn an_evicted_resource_is_made_resident_before_it_is_released() {
        let _hold = gate();
        let Some(device) = warp() else {
            return;
        };
        let before = snap();
        let resided = RESIDED.load(Ordering::Relaxed);
        let still = STILL_EVICTED.load(Ordering::Relaxed);
        let resource = buffer(&device, 4096);
        watch_committed(&resource, UAV);
        let pageable = resource.cast::<ID3D12Pageable>().unwrap();
        // SAFETY: the buffer is private to this test and not on a queue.
        let evicted = unsafe { device.Evict(&[Some(pageable)]).is_ok() };
        if evicted && reside_before_release(true) {
            if make_resident(&resource) {
                note_resided();
            } else {
                note_still_evicted();
            }
            assert!(
                RESIDED.load(Ordering::Relaxed) > resided
                    || STILL_EVICTED.load(Ordering::Relaxed) > still
            );
        }
        drop(resource);
        let after = snap();
        assert_eq!(after.counts, before.counts);
        assert_eq!(after.bytes, before.bytes);
    }

    #[test]
    fn a_heap_is_counted_once_and_a_placed_resource_adds_no_bytes() {
        let _hold = gate();
        let Some(device) = warp() else {
            return;
        };
        let before = snap();
        let mut heap = None;
        // SAFETY: a private default heap and one buffer placed in it.
        unsafe {
            device
                .CreateHeap(
                    &D3D12_HEAP_DESC {
                        SizeInBytes: 64 << 10,
                        Properties: D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        Alignment: 0,
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                    },
                    &mut heap,
                )
                .unwrap();
        }
        let heap: ID3D12Heap = heap.unwrap();
        // SAFETY: the heap's own size.
        let heap_bytes = unsafe { heap.GetDesc().SizeInBytes };
        watch_heap(&heap, POOL_HEAP);
        let mut placed = None;
        // SAFETY: the heap covers the buffer.
        unsafe {
            device
                .CreatePlacedResource(
                    &heap,
                    0,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut placed,
                )
                .unwrap();
        }
        let placed = placed.unwrap();
        watch_resource(&placed, PLACED, 0);
        let mid = snap();
        assert_eq!(
            mid.counts[usize::from(POOL_HEAP)],
            before.counts[usize::from(POOL_HEAP)] + 1
        );
        assert_eq!(
            mid.counts[usize::from(PLACED)],
            before.counts[usize::from(PLACED)] + 1
        );
        assert_eq!(
            mid.bytes[usize::from(POOL_HEAP)],
            before.bytes[usize::from(POOL_HEAP)] + heap_bytes
        );
        assert_eq!(
            mid.bytes[usize::from(PLACED)],
            before.bytes[usize::from(PLACED)]
        );
        drop(placed);
        drop(heap);
        let after = snap();
        assert_eq!(after.counts, before.counts);
        assert_eq!(after.bytes, before.bytes);
    }

    #[test]
    fn a_view_heap_counts_its_descriptors_times_the_increment() {
        let _hold = gate();
        let Some(device) = warp() else {
            return;
        };
        let before = snap();
        // SAFETY: a private shader-visible heap.
        let heap: ID3D12DescriptorHeap = unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 8,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap()
        };
        let step = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        };
        watch_views(&heap);
        watch_views(&heap);
        let mid = snap();
        assert_eq!(
            mid.counts[usize::from(VIEWS)],
            before.counts[usize::from(VIEWS)] + 1
        );
        assert_eq!(
            mid.bytes[usize::from(VIEWS)],
            before.bytes[usize::from(VIEWS)] + 8 * u64::from(step)
        );
        drop(heap);
        let after = snap();
        assert_eq!(after.counts, before.counts);
        assert_eq!(after.bytes, before.bytes);
    }
}
