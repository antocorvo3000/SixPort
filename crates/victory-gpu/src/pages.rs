//! Shader address translation for the title's 64 KiB physical pages.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::time::Instant;
use windows::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, E_FAIL, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;
use windows::Win32::System::Threading::GetCurrentProcess;
use windows::core::{Error, Interface, Result};

const PAGE: usize = 1 << 16;
const BLOCK_WORDS: usize = PAGE / 4;
const DIR_WORDS: usize = 1 << 18;
// Raw views can address bytes through 0x7fff_fffc.
const MAX_BLOCKS: u32 = 1 << 15;
const SECTION_SLOTS: u32 = 31;
/// Pages per committed section with one raw view over the entire section.
pub const SECTION_PAGES: usize = 32_000;
pub(crate) const SLOTS: u32 = 2 + SECTION_SLOTS;
// A registered view whose section cannot be accessed as a page lot.
const UNSUPPORTED: u32 = 1;
const SCATTER_RUNS: usize = 64;
const SCATTER_GROUP_THREADS: u32 = 64;
const SCATTER_MAX_DISPATCH_PAIRS: usize = 65_535 * SCATTER_GROUP_THREADS as usize;

const SCATTER_HLSL: &str = "\
#define RS \"RootConstants(num32BitConstants=1, b0), SRV(t0), UAV(u0), UAV(u1)\"
cbuffer Params : register(b0) { uint count; };
ByteAddressBuffer updates : register(t0);
RWByteAddressBuffer dir_buf : register(u0);
RWByteAddressBuffer l2_buf : register(u1);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    uint2 pair = updates.Load2(tid.x << 3);
    if ((pair.x & 0x80000000u) != 0u) {
        dir_buf.Store((pair.x & 0x7FFFFFFFu) << 2, pair.y);
    } else {
        l2_buf.Store(pair.x << 2, pair.y);
    }
}
";

pub(crate) mod vram;

/// Slots title sections can take: with video memory pages
/// (`VICTORY_SHADER_PAGES_VRAM`) the last [`vram::VRAM_SLOTS`] are theirs.
fn section_slots() -> u32 {
    if vram::on() {
        vram::FIRST_SLOT
    } else {
        SECTION_SLOTS
    }
}

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_SHADER_PAGES").is_some_and(|v| v == "1");
        let on = asked && crate::inplace::page_lots() == 1;
        if asked && !on {
            tracing::warn!("VICTORY_SHADER_PAGES=1 requires VICTORY_PAGE_LOTS=1");
        }
        on
    })
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

struct Section {
    handle: OwnedHandle,
    bytes: u64,
}

#[derive(Default)]
struct Sections {
    slots: Vec<Section>,
    by_handle: BTreeMap<usize, u32>,
}

static SECTIONS: Mutex<Sections> = Mutex::new(Sections {
    slots: Vec::new(),
    by_handle: BTreeMap::new(),
});

pub(crate) fn register_section(section: usize, bytes: u64, committed: bool) {
    let mut sections = lock(&SECTIONS);
    sections.by_handle.remove(&section);
    if !committed
        || bytes > (SECTION_PAGES * PAGE) as u64
        || sections.slots.len() == section_slots() as usize
    {
        tracing::warn!(
            bytes,
            committed,
            "physical section cannot be used by shader page tables"
        );
        return;
    }
    let mut duplicate = HANDLE::default();
    // SAFETY: the title just made this section in our process. The duplicate
    // keeps it alive for queued snapshots, even if the title frees its handle.
    let result = unsafe {
        let process = GetCurrentProcess();
        DuplicateHandle(
            process,
            HANDLE(section as _),
            process,
            &mut duplicate,
            0,
            false,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if let Err(e) = result {
        tracing::warn!(error = %e, "could not retain physical section for shader page tables");
        return;
    }
    let slot = sections.slots.len() as u32;
    // SAFETY: DuplicateHandle returned a new owned handle.
    let handle = unsafe { OwnedHandle::from_raw_handle(duplicate.0) };
    sections.slots.push(Section { handle, bytes });
    sections.by_handle.insert(section, slot);
}

pub(crate) fn section_handle(section: usize) -> Option<usize> {
    let sections = lock(&SECTIONS);
    let &slot = sections.by_handle.get(&section)?;
    Some(sections.slots[slot as usize].handle.as_raw_handle() as usize)
}

static MAPPING: Mutex<()> = Mutex::new(());
thread_local! {
    static MAPPING_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Keep all changes of a title mapping call together. The queue's mapping
/// copies and serial scatter can contain several xmem operations.
pub fn mapping() -> impl Drop {
    struct Mapping {
        _lock: Option<MutexGuard<'static, ()>>,
        active: bool,
    }
    impl Drop for Mapping {
        fn drop(&mut self) {
            if self.active {
                MAPPING_DEPTH.with(|depth| depth.set(depth.get() - 1));
            }
        }
    }
    let active = enabled();
    let guard = if active {
        MAPPING_DEPTH.with(|depth| {
            let previous = depth.get();
            depth.set(previous + 1);
            (previous == 0).then(|| lock(&MAPPING))
        })
    } else {
        None
    };
    Mapping {
        _lock: guard,
        active,
    }
}

#[derive(Clone)]
struct Block {
    words: Box<[u32]>,
    populated: usize,
    accessible: OnceLock<Vec<(usize, usize)>>,
}

impl Block {
    fn accessible(&self) -> &[(usize, usize)] {
        self.accessible.get_or_init(|| {
            let mut ranges = Vec::new();
            let mut end = 0;
            while let Some(first) = self.words[end..].iter().position(|&entry| entry > UNSUPPORTED) {
                let first = end + first;
                end = self.words[first..].iter().position(|&entry| entry <= UNSUPPORTED)
                    .map_or(BLOCK_WORDS, |len| first + len);
                ranges.push((first * PAGE, (end - first) * PAGE));
            }
            ranges
        })
    }
}

type Directory = BTreeMap<u32, Arc<Block>>;
static VIEWS: OnceLock<Mutex<Arc<Directory>>> = OnceLock::new();

fn views() -> MutexGuard<'static, Arc<Directory>> {
    lock(VIEWS.get_or_init(Mutex::default))
}

/// Record the Slice that xmem installed, including an alias or remap.
pub fn mapped(at: usize, len: usize, section: usize, page: usize) {
    if enabled() {
        let began = Instant::now();
        let slot = lock(&SECTIONS).by_handle.get(&section).copied();
        let entry = |i: usize| slot.map_or(UNSUPPORTED, |s| ((s + 1) << 27) | (page + i) as u32);
        change(at, len, entry);
        if vram::on() {
            vram::remapped(at, len, |i| entry(i as usize));
        }
        MAPPING_NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// Record the pages of a view removed from xmem's mapping record.
pub fn unmapped(at: usize, len: usize) {
    if enabled() {
        let began = Instant::now();
        change(at, len, |_| 0);
        if vram::on() {
            vram::remapped(at, len, |_| 0);
        }
        MAPPING_NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    }
}

fn change(at: usize, len: usize, entry: impl Fn(usize) -> u32) {
    debug_assert_eq!(at % PAGE, 0);
    let mut v = views();
    change_views(Arc::make_mut(&mut v), at, len, entry);
}

fn change_views(dir: &mut Directory, at: usize, len: usize, entry: impl Fn(usize) -> u32) {
    let first = at / PAGE;
    let end = at
        .saturating_add(len)
        .div_ceil(PAGE)
        .min(DIR_WORDS * BLOCK_WORDS);
    let mut page = first;
    while page < end {
        let index = (page / BLOCK_WORDS) as u32;
        let offset = page % BLOCK_WORDS;
        let count = (end - page).min(BLOCK_WORDS - offset);
        if entry(page - first) != 0 || dir.contains_key(&index) {
            let block = Arc::make_mut(dir.entry(index).or_insert_with(|| {
                Arc::new(Block {
                    words: vec![0; BLOCK_WORDS].into_boxed_slice(),
                    populated: 0,
                    accessible: OnceLock::new(),
                })
            }));
            let mut changed_access = false;
            for (i, word) in block.words[offset..offset + count].iter_mut().enumerate() {
                let new = entry(page - first + i);
                changed_access |= (*word > UNSUPPORTED) != (new > UNSUPPORTED);
                block.populated += usize::from(new != 0);
                block.populated -= usize::from(*word != 0);
                *word = new;
            }
            if changed_access {
                block.accessible.take();
            }
            if block.populated == 0 {
                dir.remove(&index);
            }
        }
        page += count;
    }
}

#[derive(Clone, Default)]
pub(crate) struct Snapshot(Option<Arc<Directory>>);

impl Snapshot {
    pub(crate) fn same(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Direct GPU stores bypass the CPU's write-watch and do not fault on
    /// its read-only view guards. After the fence, invalidate the covered
    /// guards and texture uploads through the physical-write path. The
    /// shader can compute its addresses, so all accessible views can alias
    /// a store, including views installed while a submission was queued.
    pub(crate) fn publish_writes(&self) {
        let Some(used) = &self.0 else { return };
        let began = Instant::now();
        let current = Arc::clone(&views());
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for dir in [Some(used), (!Arc::ptr_eq(used, &current)).then_some(&current)].into_iter().flatten() {
            for (&index, block) in dir.iter() {
                let base = index as usize * BLOCK_WORDS * PAGE;
                for &(offset, len) in block.accessible() {
                    let at = base + offset;
                    match ranges.last_mut() {
                        Some((start, bytes)) if *start + *bytes == at => *bytes += len,
                        _ => ranges.push((at, len)),
                    }
                }
            }
        }
        crate::watch::paged_writes(&ranges);
        lock(&STATS).notify_ns += began.elapsed().as_nanos() as u64;
    }
}

/// Captured at the title's submit call so a delayed queue still sees the
/// mappings it was given, even if another queue executes a newer snapshot.
pub(crate) fn snapshot() -> Snapshot {
    if !enabled() {
        return Snapshot::default();
    }
    let _mapping = mapping();
    Snapshot(Some(Arc::clone(&views())))
}

pub(crate) struct Descriptors {
    _heap: ID3D12DescriptorHeap,
    first: usize,
    step: u32,
    pub(crate) base: u32,
}

// SAFETY: the descriptor heap is free-threaded. GPU table descriptors are
// published by the host submission thread while holding the table mutex.
unsafe impl Send for Descriptors {}
unsafe impl Sync for Descriptors {}

static HEAPS: Mutex<Vec<Weak<Descriptors>>> = Mutex::new(Vec::new());

pub(crate) fn reserve(
    heap: &ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    base: u32,
) -> Arc<Descriptors> {
    let descriptors = Arc::new(Descriptors {
        _heap: heap.clone(),
        first: cpu + (base * step) as usize,
        step,
        base,
    });
    lock(&HEAPS).push(Arc::downgrade(&descriptors));
    descriptors
}

/// Root constant for the shader-visible CBV/SRV/UAV heap being bound.
/// The title queue and host submission path prepare its descriptors and contents.
pub(crate) fn base(heap: &crate::descriptor::host::HostHeap) -> Option<u32> {
    heap.pages.as_ref().map(|pages| pages.base)
}

struct BoundHeap {
    descriptors: Weak<Descriptors>,
    sections: usize,
}

impl Descriptors {
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.first + (index * self.step) as usize,
        }
    }
}

#[derive(Default)]
struct Stats {
    entries_changed: u64,
    bytes_uploaded: u64,
    copy_batches: u64,
    scatter_batches: u64,
    submit_ns: u64,
    notify_ns: u64,
}

static STATS: Mutex<Stats> = Mutex::new(Stats {
    entries_changed: 0,
    bytes_uploaded: 0,
    copy_batches: 0,
    scatter_batches: 0,
    submit_ns: 0,
    notify_ns: 0,
});
static MAPPING_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_mapping_time() -> u64 {
    if enabled() {
        MAPPING_NS.swap(0, Relaxed)
    } else {
        0
    }
}

/// Draws and dispatches bound with a paged program, and with a legacy one,
/// since the last frame line.
static BINDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn note_paged_bind() {
    BINDS[0].fetch_add(1, Relaxed);
}

pub(crate) fn note_legacy_bind() {
    BINDS[1].fetch_add(1, Relaxed);
}

static BUFFER_FORMATS: [AtomicU64; 128] = [const { AtomicU64::new(0) }; 128];

fn buffer_format_census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_FORMAT_CENSUS").is_some_and(|v| v == "1"))
}

/// Count authored buffer V#s by unified GFX10 FORMAT, including code zero
/// for a typed view with no GFX10 equivalent. Other views have a zero word.
pub(crate) fn note_buffer_format(meta: u32) {
    if meta != 0 && buffer_format_census() {
        BUFFER_FORMATS[(meta >> 12 & 0x7f) as usize].fetch_add(1, Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
#[doc(hidden)]
pub fn bind_counts_for_test() -> [u64; 2] {
    BINDS.each_ref().map(|count| count.load(Relaxed))
}

#[derive(Clone, Copy)]
pub(crate) enum Work {
    Heap,
    Copy,
    Refresh,
    CopyBack,
}

struct WorkStats {
    ns: AtomicU64,
    done: AtomicU64,
    skipped: AtomicU64,
}

static WORK: [WorkStats; 4] = [const {
    WorkStats { ns: AtomicU64::new(0), done: AtomicU64::new(0), skipped: AtomicU64::new(0) }
}; 4];

pub(crate) struct WorkTime(Work, Instant, u64);

impl Drop for WorkTime {
    fn drop(&mut self) {
        let stats = &WORK[self.0 as usize];
        stats.ns.fetch_add(self.1.elapsed().as_nanos() as u64, Relaxed);
        stats.done.fetch_add(self.2, Relaxed);
    }
}

impl Work {
    pub(crate) fn measure(self) -> Option<WorkTime> {
        self.measure_units(1)
    }

    pub(crate) fn measure_units(self, units: u64) -> Option<WorkTime> {
        (units != 0 && enabled()).then(|| WorkTime(self, Instant::now(), units))
    }
}

pub(crate) fn skipped(work: Work, count: u64) {
    WORK[work as usize].skipped.fetch_add(count, Relaxed);
}

pub(crate) fn skip_buffer(writes: bool) {
    skipped(Work::Refresh, 1);
    skipped(Work::Copy, 1);
    if writes {
        skipped(Work::CopyBack, 1);
    }
}

pub(crate) fn frame(frame: u64, mapping_ns: u64) {
    if enabled() {
        if buffer_format_census() {
            let formats: Vec<_> = BUFFER_FORMATS.iter().enumerate()
                .filter_map(|(format, count)| {
                    let count = count.swap(0, Relaxed);
                    (count != 0).then_some((format, count))
                })
                .collect();
            if !formats.is_empty() {
                tracing::info!(frame, ?formats, "shader page buffer descriptor formats");
            }
        }
        let stats = std::mem::take(&mut *lock(&STATS));
        // The skipped operation has no elapsed time. Estimate its cost
        // from the mean cost per operation actually observed so far.
        static AVERAGES: Mutex<[(u64, u64); 4]> = Mutex::new([(0, 0); 4]);
        let mut averages = lock(&AVERAGES);
        let [heap, copy, refresh, back] = std::array::from_fn(|i| {
            let ns = WORK[i].ns.swap(0, Relaxed);
            let done = WORK[i].done.swap(0, Relaxed);
            let skipped = WORK[i].skipped.swap(0, Relaxed);
            let (total_ns, total_done) = &mut averages[i];
            *total_ns += ns;
            *total_done += done;
            let ms = ns as f64 / 1_000_000.0;
            let estimate = (*total_done != 0).then(|| *total_ns as f64 / *total_done as f64 * skipped as f64 / 1_000_000.0);
            (ms, estimate, skipped)
        });
        tracing::info!(
            frame,
            paged_binds = BINDS[0].swap(0, Relaxed),
            legacy_binds = BINDS[1].swap(0, Relaxed),
            entries_changed = stats.entries_changed,
            bytes_uploaded = stats.bytes_uploaded,
            copy_batches = stats.copy_batches,
            scatter_batches = stats.scatter_batches,
            cpu_ms = (stats.submit_ns + mapping_ns) as f64 / 1_000_000.0,
            mapping_ms = mapping_ns as f64 / 1_000_000.0,
            write_notify_ms = stats.notify_ns as f64 / 1_000_000.0,
            heap_done_ms = heap.0, heap_skipped_ms_est = ?heap.1, heap_skipped = heap.2,
            copy_done_ms = copy.0, copy_skipped_ms_est = ?copy.1, copy_skipped = copy.2,
            refresh_done_ms = refresh.0, refresh_skipped_ms_est = ?refresh.1, refresh_skipped = refresh.2,
            copy_back_done_ms = back.0, copy_back_skipped_ms_est = ?back.1, copy_back_skipped = back.2,
            "shader page table"
        );
        if vram::on() {
            let v = vram::take_frame();
            tracing::info!(
                frame,
                pages_cached = v.cached,
                pages_taken_in = v.admitted,
                pages_copied_again = v.recopied,
                bytes_copied_up = v.bytes_up,
                sent_back_cpu_writes = v.evicted_cpu,
                sent_back_card_writes = v.evicted_card,
                sent_back_remapped = v.evicted_remap,
                sent_back_for_room = v.evicted_idle,
                plan_ms = v.plan_ms,
                "shader pages in video memory"
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UploadKind {
    None,
    Copy,
    Scatter,
}

struct ScatterPipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn scatter_bytecode() -> Result<&'static [u8]> {
    static BYTES: OnceLock<std::result::Result<Vec<u8>, windows::core::HRESULT>> =
        OnceLock::new();
    match BYTES.get_or_init(|| {
        crate::host::compile(
            SCATTER_HLSL,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .map_err(|e| e.code())
    }) {
        Ok(bytes) => Ok(bytes.as_slice()),
        Err(code) => Err(Error::from(*code)),
    }
}

impl ScatterPipeline {
    fn new(device: &ID3D12Device) -> Result<Self> {
        let bytes = scatter_bytecode()?;
        // SAFETY: `bytes` holds valid compiled DXBC with an embedded root signature.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(Self { root, pso })
        }
    }
}

struct Gpu {
    dir: ID3D12Resource,
    blocks: ID3D12Resource,
    block_heaps: Vec<ID3D12Heap>,
    tiled_blocks: bool,
    max_blocks: u32,
    sections: Vec<ID3D12Resource>,
    /// Video memory slot buffers (`vram`), slot `vram::FIRST_SLOT` on.
    vram: Vec<ID3D12Resource>,
    heaps: Vec<BoundHeap>,
    uploaded: Option<Arc<Directory>>,
    slots: BlockSlots,
    uploads: Vec<Upload>,
    scatter: ScatterPipeline,
    fence: ID3D12Fence,
    last_upload: u64,
}

#[derive(Clone, Default)]
struct BlockSlots {
    indices: BTreeMap<u32, u32>,
    free: Vec<u32>,
    next: u32,
}

// SAFETY: D3D12 objects are free-threaded and Gpu is owned by the submission
// thread or protected by the table mutex.
unsafe impl Send for Gpu {}

static GPU: Mutex<Option<Gpu>> = Mutex::new(None);

/// Queue one batch of changes in front of the title lists, under the host
/// submission lock. The direct queue also orders it after earlier shader reads.
pub(crate) fn prepare_submission(host: &crate::host::Host, snapshot: &Snapshot) -> Result<()> {
    let Some(wanted) = &snapshot.0 else {
        return Ok(());
    };
    let began = Instant::now();
    let mut gpu = lock(&GPU);
    if gpu.is_none() {
        *gpu = Some(Gpu::new(&host.device)?);
    }
    let gpu = gpu.as_mut().unwrap();
    let new_sections: Vec<_> = lock(&SECTIONS).slots[gpu.sections.len()..]
        .iter()
        .map(|s| (s.handle.as_raw_handle() as usize, s.bytes))
        .collect();
    let new_heaps = std::mem::take(&mut *lock(&HEAPS));
    gpu.publish_descriptors(&host.device, &new_sections, new_heaps)?;
    let (entries_changed, bytes_uploaded, kind) = if gpu.vram.is_empty() {
        gpu.prepare_counted(&host.device, host.queue(), wanted, &[])?
    } else {
        let (wanted, copies) = vram::plan(wanted);
        gpu.prepare_counted(&host.device, host.queue(), &wanted, &copies)?
    };
    let mut stats = lock(&STATS);
    stats.entries_changed += entries_changed;
    stats.bytes_uploaded += bytes_uploaded;
    match kind {
        UploadKind::None => {}
        UploadKind::Copy => stats.copy_batches += 1,
        UploadKind::Scatter => stats.scatter_batches += 1,
    }
    stats.submit_ns += began.elapsed().as_nanos() as u64;
    Ok(())
}

const HEAP_BLOCKS: u32 = 16;

impl Gpu {
    fn new(device: &ID3D12Device) -> Result<Self> {
        Self::with_vram(device, if vram::on() { vram::budget_pages() } else { 0 })
    }

    /// With `vram_pages` pages of video memory for [`vram`] (0: none).
    fn with_vram(device: &ID3D12Device, vram_pages: u32) -> Result<Self> {
        let mut vram = Vec::new();
        let mut left = vram_pages.min(vram::VRAM_SLOTS * vram::SLOT_PAGES);
        while left != 0 {
            let pages = left.min(vram::SLOT_PAGES);
            let mut resource = None;
            // SAFETY: plain creation of a default-heap buffer the shaders
            // reach as a raw unordered access view, like a section's.
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &crate::inplace::buffer_desc(
                        u64::from(pages) * PAGE as u64,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut resource,
                )?;
            }
            vram.push(resource.ok_or_else(Error::empty)?);
            left -= pages;
        }
        if vram_pages != 0 {
            tracing::info!(
                pages = vram_pages,
                slots = vram.len(),
                "shader pages in video memory: buffers made"
            );
        }
        let dir = buffer(
            device,
            DIR_WORDS as u64 * 4,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )?;
        let (blocks, max_blocks, tiled_blocks) = block_buffer(device)?;
        let scatter = ScatterPipeline::new(device)?;
        // SAFETY: a new fence for retiring upload buffers and command lists.
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        Ok(Self {
            dir,
            blocks,
            max_blocks,
            tiled_blocks,
            block_heaps: Vec::new(),
            sections: Vec::new(),
            vram,
            heaps: Vec::new(),
            uploaded: None,
            slots: BlockSlots::default(),
            uploads: Vec::new(),
            scatter,
            fence,
            last_upload: 0,
        })
    }

    fn publish_descriptors(
        &mut self,
        device: &ID3D12Device,
        sections: &[(usize, u64)],
        heaps: Vec<Weak<Descriptors>>,
    ) -> Result<()> {
        for &(handle, bytes) in sections {
            let heap = crate::inplace::lot_heap_by_handle(device, handle)?;
            self.sections
                .push(crate::inplace::place(device, &heap, 0, bytes)?);
        }
        self.heaps.retain_mut(|bound| {
            let Some(descriptors) = bound.descriptors.upgrade() else {
                return false;
            };
            Self::write_sections(&self.sections, device, &descriptors, bound.sections);
            bound.sections = self.sections.len();
            true
        });
        for weak in heaps {
            let Some(descriptors) = weak.upgrade() else {
                continue;
            };
            raw_srv(device, &self.dir, descriptors.at(0));
            raw_srv(device, &self.blocks, descriptors.at(1));
            Self::write_sections(&self.sections, device, &descriptors, 0);
            for (k, resource) in self.vram.iter().enumerate() {
                raw_uav(device, resource, descriptors.at(2 + vram::FIRST_SLOT + k as u32));
            }
            self.heaps.push(BoundHeap {
                descriptors: weak,
                sections: self.sections.len(),
            });
        }
        Ok(())
    }

    fn write_sections(
        sections: &[ID3D12Resource],
        device: &ID3D12Device,
        descriptors: &Descriptors,
        first: usize,
    ) {
        for (i, resource) in sections.iter().enumerate().skip(first) {
            raw_uav(device, resource, descriptors.at(2 + i as u32));
        }
    }

    fn plan(&self, wanted: &Directory, slots: &mut BlockSlots) -> Result<Changes> {
        if wanted.len() > self.max_blocks as usize {
            return Err(Error::new(
                E_FAIL,
                format!(
                    "shader page table needs {} level-2 blocks, capacity is {}",
                    wanted.len(),
                    self.max_blocks
                ),
            ));
        }
        let mut changes = Changes::default();
        if self.uploaded.is_none() {
            changes.dir_words.resize(DIR_WORDS, 0);
        }
        let empty = Directory::new();
        let old = self.uploaded.as_deref().unwrap_or(&empty);
        for (&window, block) in old.iter() {
            if !wanted.contains_key(&window) {
                slots.free.push(slots.indices.remove(&window).unwrap());
                changes.set_dir(window, 0);
                changes.entries += block.populated as u64;
            }
        }
        for (&window, block) in wanted {
            match old.get(&window) {
                Some(before) if Arc::ptr_eq(before, block) => {}
                Some(before) => {
                    let index = slots.indices[&window] as usize;
                    changes.update_block(index, &before.words, &block.words)?;
                }
                None => {
                    if block.words.contains(&UNSUPPORTED) {
                        return Err(Error::new(
                            E_FAIL,
                            "a title page is backed by an unavailable section",
                        ));
                    }
                    let index = slots.free.pop().unwrap_or_else(|| {
                        let index = slots.next;
                        slots.next += 1;
                        index
                    });
                    slots.indices.insert(window, index);
                    changes.set_dir(window, index + 1);
                    // This block may have backed a different window. Write all
                    // its words before any shader sees the new directory entry.
                    changes
                        .blocks
                        .push(index as usize * BLOCK_WORDS, &block.words);
                    changes.entries += block.populated as u64;
                }
            }
        }
        changes.dir.push(0, &changes.dir_words);
        Ok(changes)
    }

    #[cfg(test)]
    fn prepare(
        &mut self,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        wanted: &Arc<Directory>,
    ) -> Result<(u64, u64)> {
        let (entries, bytes, _) = self.prepare_counted(device, queue, wanted, &[])?;
        Ok((entries, bytes))
    }

    /// As [`Gpu::prepare`], with page copies into video memory ([`vram`])
    /// made in the same list, before the table changes are seen.
    #[allow(dead_code)]
    fn prepare_with(
        &mut self,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        wanted: &Arc<Directory>,
        copies: &[vram::PageCopy],
    ) -> Result<(u64, u64)> {
        let (entries, bytes, _) = self.prepare_counted(device, queue, wanted, copies)?;
        Ok((entries, bytes))
    }

    /// The table changes as copies or a scatter ([`SCATTER_RUNS`]), and the
    /// page copies into video memory, in one list: entries, bytes, kind.
    fn prepare_counted(
        &mut self,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        wanted: &Arc<Directory>,
        copies: &[vram::PageCopy],
    ) -> Result<(u64, u64, UploadKind)> {
        let same = self
            .uploaded
            .as_ref()
            .is_some_and(|old| Arc::ptr_eq(old, wanted));
        if same && copies.is_empty() {
            return Ok((0, 0, UploadKind::None));
        }
        let mut slots = self.slots.clone();
        let changes = if same {
            Changes::default()
        } else {
            self.plan(wanted, &mut slots)?
        };
        let words = changes.dir.words.len() + changes.blocks.words.len();
        let runs = changes.dir.ranges.len() + changes.blocks.ranges.len();
        let scatter = runs > SCATTER_RUNS;
        let bytes = if scatter {
            words as u64 * 8
        } else {
            words as u64 * 4
        };
        let kind = if words == 0 && copies.is_empty() {
            UploadKind::None
        } else {
            if copies.iter().any(|c| {
                c.slot as usize >= self.sections.len()
                    || (c.vram / vram::SLOT_PAGES) as usize >= self.vram.len()
            }) {
                return Err(Error::new(E_FAIL, "a page copy names a slot that is not there"));
            }
            self.make_tiles(device, queue, slots.next)?;
            self.upload(device, queue, &changes, bytes, scatter, copies)?;
            if words == 0 {
                UploadKind::None
            } else if scatter {
                UploadKind::Scatter
            } else {
                UploadKind::Copy
            }
        };
        self.slots = slots;
        self.uploaded = Some(wanted.clone());
        Ok((changes.entries, bytes, kind))
    }

    /// The buffer a table entry names and the byte offset of its page.
    #[cfg(feature = "diagnostics")]
    fn slot_page(&self, entry: u32) -> (&ID3D12Resource, u64) {
        let slot = (entry >> 27) - 1;
        let page = u64::from(entry & 0x7ff_ffff);
        if slot >= vram::FIRST_SLOT && !self.vram.is_empty() {
            let k = (slot - vram::FIRST_SLOT) as usize;
            (&self.vram[k], page * PAGE as u64)
        } else {
            (&self.sections[slot as usize], page * PAGE as u64)
        }
    }

    fn make_tiles(
        &mut self,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        blocks: u32,
    ) -> Result<()> {
        if !self.tiled_blocks {
            return Ok(());
        }
        while blocks.div_ceil(HEAP_BLOCKS) as usize > self.block_heaps.len() {
            let mut heap: Option<ID3D12Heap> = None;
            let first = self.block_heaps.len() as u32 * HEAP_BLOCKS;
            let count = (self.max_blocks - first).min(HEAP_BLOCKS);
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: u64::from(count) * PAGE as u64,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                ..Default::default()
            };
            let coord = D3D12_TILED_RESOURCE_COORDINATE {
                X: first,
                ..Default::default()
            };
            let region = D3D12_TILE_REGION_SIZE {
                NumTiles: count,
                ..Default::default()
            };
            // SAFETY: the queue maps these previously unmapped buffer tiles
            // to a new default heap, before the upload that writes them.
            unsafe {
                device.CreateHeap(&desc, &mut heap)?;
                let heap = heap.ok_or_else(Error::empty)?;
                queue.UpdateTileMappings(
                    &self.blocks,
                    1,
                    Some(&coord),
                    Some(&region),
                    &heap,
                    1,
                    None,
                    Some(&0),
                    Some(&count),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
                self.block_heaps.push(heap);
            }
        }
        Ok(())
    }

    fn upload(
        &mut self,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        changes: &Changes,
        bytes: u64,
        scatter: bool,
        copies: &[vram::PageCopy],
    ) -> Result<()> {
        let bytes = bytes.max(4);
        // SAFETY: the fence is signaled below on the queue that consumes the uploads.
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX {
            // SAFETY: a plain query of this device's removal reason.
            unsafe { device.GetDeviceRemovedReason()? };
        }
        let upload = match self
            .uploads
            .iter()
            .position(|u| u.until <= done && u.capacity >= bytes)
        {
            Some(i) => &mut self.uploads[i],
            None => {
                self.uploads
                    .push(Upload::new(device, bytes.next_power_of_two())?);
                self.uploads.last_mut().unwrap()
            }
        };
        // SAFETY: the allocator and upload memory are no longer in use.
        // Both paths transition modified table buffers back to COMMON before
        // the separate ExecuteCommandLists for title shaders.
        unsafe {
            upload.allocator.Reset()?;
            upload.list.Reset(&upload.allocator, None)?;
            if scatter {
                Self::record_scatter(upload, &self.dir, &self.blocks, &self.scatter, changes);
            } else {
                Self::record_copies(upload, &self.dir, &self.blocks, changes);
            }
            // Sections are read as copy sources here (promoted from COMMON,
            // decayed before the title's lists); the copies land before the
            // title's lists, which the same queue runs after this list.
            for c in copies {
                upload.list.CopyBufferRegion(
                    &self.vram[(c.vram / vram::SLOT_PAGES) as usize],
                    u64::from(c.vram % vram::SLOT_PAGES) * PAGE as u64,
                    &self.sections[c.slot as usize],
                    u64::from(c.page) * PAGE as u64,
                    PAGE as u64,
                );
            }
            upload.list.Close()?;
            queue.ExecuteCommandLists(&[Some(upload.list.cast()?)]);
            self.last_upload += 1;
            upload.until = self.last_upload;
            queue.Signal(&self.fence, self.last_upload)?;
        }
        Ok(())
    }

    unsafe fn record_copies(
        upload: &Upload,
        dir: &ID3D12Resource,
        blocks: &ID3D12Resource,
        changes: &Changes,
    ) {
        let mut pre = Vec::with_capacity(2);
        let mut post = Vec::with_capacity(2);
        if !changes.dir.ranges.is_empty() {
            pre.push(crate::host::transition(
                dir,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ));
            post.push(crate::host::transition(
                dir,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            ));
        }
        if !changes.blocks.ranges.is_empty() {
            pre.push(crate::host::transition(
                blocks,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ));
            post.push(crate::host::transition(
                blocks,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            ));
        }
        // SAFETY: the caller holds the idle upload sized for all copied words,
        // and `dir`/`blocks` are in COMMON on entry and return to COMMON.
        unsafe {
            if !pre.is_empty() {
                upload.list.ResourceBarrier(&pre);
            }
            changes.dir.record(upload, dir, 0);
            changes
                .blocks
                .record(upload, blocks, changes.dir.words.len());
            if !post.is_empty() {
                upload.list.ResourceBarrier(&post);
            }
        }
    }

    unsafe fn record_scatter(
        upload: &Upload,
        dir: &ID3D12Resource,
        blocks: &ID3D12Resource,
        scatter: &ScatterPipeline,
        changes: &Changes,
    ) {
        // SAFETY: `upload` is idle and sized for 8 bytes per changed word.
        let total_pairs = unsafe { write_scatter_pairs(changes, upload.data.cast()) };
        if total_pairs == 0 {
            return;
        }
        let pre = [
            crate::host::transition(
                dir,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            crate::host::transition(
                blocks,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ];
        let post = [
            crate::host::transition(
                dir,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            crate::host::transition(
                blocks,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ];
        // SAFETY: `dir` and `blocks` are UAV-capable buffers in COMMON,
        // `upload.buffer` stays in GENERIC_READ, and all indices are in bounds.
        unsafe {
            upload.list.ResourceBarrier(&pre);
            upload.list.SetComputeRootSignature(&scatter.root);
            upload.list.SetPipelineState(&scatter.pso);
            upload
                .list
                .SetComputeRootUnorderedAccessView(2, dir.GetGPUVirtualAddress());
            upload
                .list
                .SetComputeRootUnorderedAccessView(3, blocks.GetGPUVirtualAddress());
            let up_base = upload.buffer.GetGPUVirtualAddress();
            let mut done = 0usize;
            while done < total_pairs {
                let chunk = (total_pairs - done).min(SCATTER_MAX_DISPATCH_PAIRS);
                let groups = (chunk as u32).div_ceil(SCATTER_GROUP_THREADS);
                upload
                    .list
                    .SetComputeRoot32BitConstant(0, chunk as u32, 0);
                upload
                    .list
                    .SetComputeRootShaderResourceView(1, up_base + (done as u64) * 8);
                upload.list.Dispatch(groups, 1, 1);
                done += chunk;
                if done < total_pairs {
                    upload.list.ResourceBarrier(&[
                        crate::host::uav_barrier_on(dir),
                        crate::host::uav_barrier_on(blocks),
                    ]);
                }
            }
            upload.list.ResourceBarrier(&post);
        }
    }
}

unsafe fn write_scatter_pairs(changes: &Changes, dst: *mut [u32; 2]) -> usize {
    let mut count = 0usize;
    for (dest, span) in &changes.dir.ranges {
        for (i, &word) in changes.dir.words[span.clone()].iter().enumerate() {
            let idx = *dest + i;
            debug_assert!(idx < DIR_WORDS);
            // SAFETY: caller ensures `dst` has capacity for all words in `changes`.
            unsafe {
                dst.add(count).write([0x8000_0000 | idx as u32, word]);
            }
            count += 1;
        }
    }
    for (dest, span) in &changes.blocks.ranges {
        for (i, &word) in changes.blocks.words[span.clone()].iter().enumerate() {
            let idx = *dest + i;
            debug_assert!(idx < MAX_BLOCKS as usize * BLOCK_WORDS);
            // SAFETY: caller ensures `dst` has capacity for all words in `changes`.
            unsafe {
                dst.add(count).write([idx as u32, word]);
            }
            count += 1;
        }
    }
    count
}

fn block_buffer(device: &ID3D12Device) -> Result<(ID3D12Resource, u32, bool)> {
    // Reserve virtual addresses for a stable SRV and supply DEFAULT tiles on
    // demand. Some devices limit the size of one resource or lack tiled buffers.
    const MIN_BLOCKS: u32 = 1024;
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: the feature query points to the sized structure for this feature.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )?;
    }
    if options.TiledResourcesTier != D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED {
        let mut count = MAX_BLOCKS;
        while count >= MIN_BLOCKS {
            let desc = crate::inplace::buffer_desc(
                u64::from(count) * PAGE as u64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            );
            let mut resource = None;
            // SAFETY: a buffer backed only when its default-heap tiles are mapped.
            if unsafe {
                device.CreateReservedResource(
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut resource,
                )
            }
            .is_ok()
                && let Some(resource) = resource
            {
                tracing::info!(blocks = count, "shader page table level 2 reserved");
                return Ok((resource, count, true));
            }
            count /= 2;
        }
    }
    let resource = buffer(
        device,
        u64::from(MIN_BLOCKS) * PAGE as u64,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )?;
    tracing::info!(blocks = MIN_BLOCKS, "shader page table level 2 committed");
    Ok((resource, MIN_BLOCKS, false))
}

#[derive(Default)]
struct Changes {
    dir_words: Vec<u32>,
    dir: Copies,
    blocks: Copies,
    entries: u64,
}

impl Changes {
    fn set_dir(&mut self, index: u32, word: u32) {
        if self.dir_words.is_empty() {
            self.dir.push(index as usize, &[word]);
        } else {
            self.dir_words[index as usize] = word;
        }
    }

    fn update_block(&mut self, index: usize, before: &[u32], after: &[u32]) -> Result<()> {
        let mut at = 0;
        while at < after.len() {
            if before[at] == after[at] {
                at += 1;
                continue;
            }
            let start = at;
            while at < after.len() && before[at] != after[at] {
                if after[at] == UNSUPPORTED {
                    return Err(Error::new(
                        E_FAIL,
                        "a title page is backed by an unavailable section",
                    ));
                }
                at += 1;
            }
            self.blocks
                .push(index * BLOCK_WORDS + start, &after[start..at]);
            self.entries += (at - start) as u64;
        }
        Ok(())
    }
}

#[derive(Default)]
struct Copies {
    words: Vec<u32>,
    // Destination word index, source span in words.
    ranges: Vec<(usize, std::ops::Range<usize>)>,
}

impl Copies {
    fn push(&mut self, dest: usize, words: &[u32]) {
        if words.is_empty() {
            return;
        }
        let start = self.words.len();
        self.words.extend_from_slice(words);
        let end = self.words.len();
        if let Some((last, span)) = self.ranges.last_mut()
            && *last + span.len() == dest
        {
            span.end = end;
        } else {
            self.ranges.push((dest, start..end));
        }
    }

    unsafe fn record(&self, upload: &Upload, dest: &ID3D12Resource, src: usize) {
        // SAFETY: the caller holds the entire idle upload for writing and
        // has sized it for all copies. Every range comes from push().
        unsafe {
            upload
                .data
                .add(src)
                .copy_from_nonoverlapping(self.words.as_ptr(), self.words.len());
            for (at, span) in &self.ranges {
                upload.list.CopyBufferRegion(
                    dest,
                    (*at * 4) as u64,
                    &upload.buffer,
                    ((src + span.start) * 4) as u64,
                    (span.len() * 4) as u64,
                );
            }
        }
    }
}

struct Upload {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    buffer: ID3D12Resource,
    data: *mut u32,
    capacity: u64,
    until: u64,
}

impl Upload {
    fn new(device: &ID3D12Device, capacity: u64) -> Result<Self> {
        let buffer = buffer(
            device,
            capacity,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let mut data = std::ptr::null_mut();
        // SAFETY: create a list and map its upload buffer for CPU writes.
        unsafe {
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            buffer.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut data))?;
            Ok(Self {
                allocator,
                list,
                buffer,
                data: data.cast(),
                capacity,
                until: 0,
            })
        }
    }
}

fn buffer(
    device: &ID3D12Device,
    bytes: u64,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Result<ID3D12Resource> {
    let mut resource = None;
    // SAFETY: plain creation of a buffer in the given heap and initial state.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: heap,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &crate::inplace::buffer_desc(bytes, flags),
            state,
            None,
            &mut resource,
        )?;
    }
    resource.ok_or_else(Error::empty)
}

fn raw_uav(device: &ID3D12Device, resource: &ID3D12Resource, handle: D3D12_CPU_DESCRIPTOR_HANDLE) {
    // SAFETY: a live buffer and a slot reserved for it.
    unsafe {
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: (resource.GetDesc().Width / 4) as u32,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        device.CreateUnorderedAccessView(resource, None, Some(&desc), handle);
    }
}

fn raw_srv(device: &ID3D12Device, resource: &ID3D12Resource, handle: D3D12_CPU_DESCRIPTOR_HANDLE) {
    // SAFETY: a live buffer and its reserved shader-visible descriptor slot.
    unsafe {
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    NumElements: (resource.GetDesc().Width / 4) as u32,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        device.CreateShaderResourceView(resource, Some(&desc), handle);
    }
}

#[cfg(feature = "diagnostics")]
#[doc(hidden)]
pub fn slot_for_test(section: usize) -> Option<u32> {
    lock(&SECTIONS).by_handle.get(&section).copied()
}

/// Read the directory, the page entry and the first dword of the backing
/// page. Used by xmem's WARP test to compare with its own view records.
#[cfg(feature = "diagnostics")]
#[doc(hidden)]
pub fn readback_for_test(addresses: &[usize]) -> Result<Vec<[u32; 3]>> {
    assert!(enabled() && std::env::var_os("VICTORY_D3D12_WARP").is_some());
    let host = crate::host::host().ok_or_else(Error::empty)?;
    let init = host.new_list()?;
    init.close();
    host.execute_ring_mapped(&[&init], None, &snapshot());
    let list = host.new_list()?;
    let read = host
        .read_back_buffer(addresses.len() as u64 * 12)
        .ok_or_else(Error::empty)?;
    {
        let gpu = lock(&GPU);
        let gpu = gpu.as_ref().unwrap();
        let before = gpu.uploaded.as_ref().unwrap();
        for (i, &address) in addresses.iter().enumerate() {
            let window = (address >> 30) as u32;
            let word = (address / PAGE) % BLOCK_WORDS;
            let dest = i as u64 * 12;
            // SAFETY: the initialized directory and any selected level-2
            // block and section stay live until the host waits for this list.
            unsafe {
                list.list
                    .CopyBufferRegion(&read, dest, &gpu.dir, u64::from(window) * 4, 4);
                if let Some(&block) = gpu.slots.indices.get(&window) {
                    let offset = u64::from(block) * PAGE as u64 + word as u64 * 4;
                    list.list
                        .CopyBufferRegion(&read, dest + 4, &gpu.blocks, offset, 4);
                    let entry = before[&window].words[word];
                    if entry != 0 {
                        let (resource, offset) = gpu.slot_page(entry);
                        list.list
                            .CopyBufferRegion(&read, dest + 8, resource, offset, 4);
                    }
                }
            }
        }
    }
    list.close();
    host.execute(&[&list]);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy is complete. Read only the dwords that the list wrote.
    unsafe { read.Map(0, None, Some(&mut data))? };
    let gpu = lock(&GPU);
    let gpu = gpu.as_ref().unwrap();
    let dir = gpu.uploaded.as_ref().unwrap();
    let mut output = Vec::with_capacity(addresses.len());
    for (i, &address) in addresses.iter().enumerate() {
        let row = unsafe { data.cast::<u32>().add(i * 3) };
        let window = (address >> 30) as u32;
        // SAFETY: these are exactly the dwords copied above.
        let values = unsafe {
            let d = row.read();
            assert_eq!(
                d,
                gpu.slots.indices.get(&window).map_or(0, |block| block + 1)
            );
            let e = if dir.contains_key(&window) {
                row.add(1).read()
            } else {
                0
            };
            let data = if dir
                .get(&window)
                .is_some_and(|b| b.words[(address / PAGE) % BLOCK_WORDS] != 0)
            {
                row.add(2).read()
            } else {
                0
            };
            [d, e, data]
        };
        output.push(values);
    }
    // SAFETY: the CPU only read this mapping.
    unsafe { read.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
    Ok(output)
}

#[cfg(test)]
mod tests;
