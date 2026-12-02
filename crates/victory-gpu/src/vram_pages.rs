//! Title pages in video memory, behind `VICTORY_VRAM_PAGES=1` (off by default).
//!
//! Physical pages named by the runtime's map and unmap calls get tiles in
//! buffer-only default heaps. Each adopted host copy is its own reserved
//! buffer. A reserved window on each heap, tiled one-to-one with that heap,
//! is where uploads and read-backs land. Bytes move only for pages the CPU
//! or the GPU has touched.
//!
//! Uploads go out on one ring, on the title's queue, ahead of the title's
//! lists. Before the first submission that may write a page, the same list
//! copies the page's tile into a snapshot slot, so a read-back can merge only
//! the bytes the card changed into the section, as the host copies' merge
//! does: a byte the CPU stored and the card did not keep its CPU value.
//! Read-backs run on a copy queue of our own, only for pages whose writing
//! submission has completed, and never wait behind the title's later work.
//! Notices to the rest of the runtime are sent after this module's lock is
//! released, from the start of a submission. The switch being off returns
//! before any of this is allocated.
//!
//! Locks, in the only order they are taken: the engine's, then
//! [`FAULT_LOCK`], then the section views' (`inplace`). Under the engine's
//! lock nothing touches a guarded title address (so a fault is never taken
//! holding it), the journal is never asked, and no notice is sent; the
//! texture spans and the host copies' map are only looked at (`try_read`).

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

const TILE: u64 = 64 << 10;
const HEAP_TILES: u32 = 1024;
const HEAP_BYTES: u64 = HEAP_TILES as u64 * TILE;
const MAX_RESOURCE: u64 = 1 << 30;
const RING_START: u64 = 64 << 20;
const RING_CAP: u64 = 256 << 20;
const PARKED_CAP: usize = 8;
const HEADROOM: u64 = 64 << 20;
const FAULT_WAIT_MS: u128 = 5_000;
/// The section id of title memory that is not a section: committed private
/// memory, named by its own address (it has no other view).
const PRIVATE: usize = usize::MAX;
/// Snapshot slots per snapshot buffer (4 MiB).
const SNAP_TILES: u16 = 64;
/// Pages per read-back list (8 MiB of read-back memory with snapshots).
const MERGE_BATCH: usize = 64;
/// Submissions a binding must go unused before it is evicted or dropped: a
/// list the title recorded with it may not have been submitted yet.
const EVICT_SLACK: u64 = 2;
/// Submissions a retired reserved resource is kept alive after its tiles
/// are NULL: a list recorded with it reads zeros, never a freed resource.
const GRAVE_EPOCHS: u64 = 8;

static ENABLED: OnceLock<bool> = OnceLock::new();
static CHECK: OnceLock<bool> = OnceLock::new();
static FAULTS_ARMED: AtomicBool = AtomicBool::new(false);
static ANY_GPU_DIRTY: AtomicBool = AtomicBool::new(false);
static BIND_GEN: AtomicU64 = AtomicU64::new(1);
static MAP_GEN: AtomicU64 = AtomicU64::new(1);
static BUDGET_GEN: AtomicU64 = AtomicU64::new(1);
static ENGINE: Mutex<Option<Engine>> = Mutex::new(None);
static FAULT_LOCK: Mutex<()> = Mutex::new(());
static LOGGED_FAIL: AtomicBool = AtomicBool::new(false);
/// A read-back that never finished: its list may still run, so the copy
/// path is not used again.
static COPY_BROKEN: AtomicBool = AtomicBool::new(false);
/// pages, bytes, map calls, map us, uploads, upload bytes, readbacks,
/// readback bytes, ranges served, ranges on the host path, budget bytes,
/// evictions, check mismatches, catch-up us, before-execute us, upload us,
/// map regions, read-back failures, mixed waits, merged pages, pages
/// published whole (no snapshot), heaps released, then refusals by reason
/// (22 + reason: 1 a hole, 2 the budget, 3 size or tier, 4 sent back, 5 a
/// shader write to private memory, 6 not watched).
/// Then: spans refused for a tile Windows shows as another view or as
/// committed in part, hole tiles seen, private tiles found at adoption.
static STATS: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];
/// Copy-queue fence values, handed out under [`FAULT_LOCK`] right before the
/// signal, so values only grow.
static COPY_TOKEN: AtomicU64 = AtomicU64::new(0);
/// Notices for the rest of the runtime, sent from [`catch_up`] after the
/// engine lock is released.
static NOTICES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static PENDING: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
static USED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

#[cfg(test)]
static FAIL_READBACK: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static FAIL_ARM: AtomicBool = AtomicBool::new(false);
/// Tests of the guarded path: other tests' host copies and texture spans,
/// left in the process-wide maps, do not make a page eager.
#[cfg(test)]
static FORCE_LAZY: AtomicBool = AtomicBool::new(false);

thread_local! {
    static PUBLISHING: Cell<bool> = const { Cell::new(false) };
    static REENTRY: Cell<bool> = const { Cell::new(false) };
    /// [`serve`] just sent a copy back to its host copy.
    static DEMOTED: Cell<bool> = const { Cell::new(false) };
}

fn note_refusal(why: u8) {
    STATS[9].fetch_add(1, Ordering::Relaxed);
    STATS[22 + usize::from(why.clamp(1, 6))].fetch_add(1, Ordering::Relaxed);
}

/// Whether the last [`serve`] on this thread sent the copy back to its host
/// copy (a shader write to private memory): the caller refreshes it whole.
pub(crate) fn take_demoted() -> bool {
    DEMOTED.with(|flag| flag.replace(false))
}

fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var("VICTORY_VRAM_PAGES").is_ok_and(|v| v == "1"))
}

fn check_on() -> bool {
    *CHECK.get_or_init(|| std::env::var("VICTORY_VRAM_PAGES_CHECK").is_ok_and(|v| v == "1"))
}

fn configured_budget() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let mb = std::env::var("VICTORY_VRAM_PAGES_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(2048);
        mb << 20
    })
}

pub(crate) fn active() -> bool {
    enabled()
}

/// Whether the layer is switched on. One cached read; false does no further work.
pub fn switched_on() -> bool {
    enabled()
}

pub(crate) fn faults_armed() -> bool {
    FAULTS_ARMED.load(Ordering::Relaxed)
}

fn publishing() -> bool {
    PUBLISHING.with(|flag| flag.get())
}

/// Generation of adopted bindings. `0` while the switch is off, so a cache
/// left at its default matches and does no work.
pub(crate) fn bind_generation() -> u64 {
    if !enabled() {
        0
    } else {
        BIND_GEN.load(Ordering::Relaxed)
    }
}

pub(crate) fn map_generation() -> u64 {
    MAP_GEN.load(Ordering::Relaxed)
}

pub(crate) fn budget_generation() -> u64 {
    BUDGET_GEN.load(Ordering::Relaxed)
}

/// One comparison for every cache of a binding's GPU address.
pub(crate) fn sync_binding(cached: &mut u64, refresh: impl FnOnce()) {
    apply_gen(cached, bind_generation(), refresh);
}

pub(crate) fn apply_gen(cached: &mut u64, generation: u64, refresh: impl FnOnce()) {
    if *cached != generation {
        refresh();
        *cached = generation;
    }
}

fn bump_bind() {
    BIND_GEN.fetch_add(1, Ordering::Relaxed);
}

fn bump_map() {
    MAP_GEN.fetch_add(1, Ordering::Relaxed);
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
struct Phys {
    section: usize,
    offset: u64,
}

#[derive(Clone, Copy)]
struct TileLoc {
    heap: u16,
    slot: u16,
}

struct CardHeap {
    heap: ID3D12Heap,
    window: ID3D12Resource,
    free: Vec<(u32, u32)>,
}

struct Bind {
    resource: ID3D12Resource,
    /// GPU address of `start` (`GetGPUVirtualAddress` plus `in_tile`).
    gpu: u64,
    in_tile: u64,
    tile0: u64,
    start: u64,
    len: u64,
    mapped: Vec<Option<Phys>>,
    /// Over committed private memory: served for reading only (a free of
    /// that memory is not seen, so no GPU write is kept on the card).
    private: bool,
    needs_map: bool,
    dirty: bool,
    used_fence: u64,
    epoch: u64,
}

struct Upload {
    phys: Phys,
    loc: TileLoc,
    va: u64,
    asking: Option<u64>,
    cpu_dirty: bool,
    bytes: Option<Vec<u8>>,
    stamp: u64,
    #[cfg(test)]
    lab: Option<Vec<u8>>,
}

struct UploadMem {
    resource: ID3D12Resource,
    ptr: *mut u8,
    cap: u64,
}

struct RingLive {
    start: u64,
    len: u64,
    fence: u64,
}

struct Spill {
    mem: UploadMem,
    fence: u64,
}

struct Parked {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: u64,
}

/// One page to read back: its tile through the heap's window, and the
/// snapshot of the tile from before the first unread GPU write, if taken.
struct ReadItem {
    phys: Phys,
    window: ID3D12Resource,
    slot: u32,
    snap: Option<(ID3D12Resource, u32)>,
}

/// Read-backs on the copy queue. Every page's writing submission has
/// completed; the queue still waits for that fence on the card.
struct ReadJob {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    writer: ID3D12Fence,
    writer_at: u64,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    back: ID3D12Resource,
    items: Vec<ReadItem>,
}

/// What a read-back brought: the tile, and the snapshot when there is one.
struct ReadOut {
    phys: Phys,
    now: Vec<u8>,
    before: Option<Vec<u8>>,
}

struct Engine {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    adapter: Option<IDXGIAdapter3>,
    tier_ok: bool,
    configured: u64,
    budget: u64,
    epoch: u64,
    bind_gen: u64,
    pages: BTreeMap<u64, Phys>,
    shown: BTreeMap<Phys, Vec<u64>>,
    tiles: BTreeMap<Phys, TileLoc>,
    /// A released heap leaves `None`, so tile locations keep their index.
    heaps: Vec<Option<CardHeap>>,
    /// Released heaps, kept until the queue has passed the given value of
    /// `upload_fence` (their NULL mappings and last copies are behind it).
    dying: Vec<(CardHeap, u64)>,
    snap_bufs: Vec<ID3D12Resource>,
    snap_free: Vec<(u16, u16)>,
    /// The tile as it was before the first GPU write not yet read back.
    snaps: BTreeMap<Phys, (u16, u16)>,
    /// Copies whose pages the CPU and the GPU both wrote between two
    /// submissions: they go back to host copies for good.
    never: BTreeSet<u64>,
    mixed: BTreeSet<u64>,
    binds: HashMap<u64, Bind>,
    uploaded: BTreeMap<Phys, u64>,
    cpu_dirty: BTreeSet<Phys>,
    gpu_dirty: BTreeMap<Phys, u64>,
    pending_write: BTreeSet<Phys>,
    guarded: BTreeMap<u64, u32>,
    handles: HashMap<usize, usize>,
    last_writer: HashMap<Phys, (usize, ID3D12Resource)>,
    retired: Vec<Bind>,
    /// Reserved resources whose tiles are NULL, kept for `GRAVE_EPOCHS`.
    graveyard: Vec<(ID3D12Resource, u64)>,
    ring: Option<UploadMem>,
    ring_free: Vec<(u64, u64)>,
    ring_live: Vec<RingLive>,
    spills: Vec<Spill>,
    parked: Vec<Parked>,
    upload_fence: Option<ID3D12Fence>,
    upload_value: u64,
    copy_queue: Option<ID3D12CommandQueue>,
    copy_fence: Option<ID3D12Fence>,
    copy_allocator: Option<ID3D12CommandAllocator>,
    copy_list: Option<ID3D12GraphicsCommandList>,
    /// Read-back buffer and its size in tiles.
    copy_back: Option<(ID3D12Resource, u64)>,
    #[cfg(test)]
    lab: BTreeMap<Phys, Vec<u8>>,
    #[cfg(test)]
    fake_budget: Option<(u64, u64)>,
    refused: u8,
}

unsafe impl Send for Engine {}

fn engine() -> std::sync::MutexGuard<'static, Option<Engine>> {
    ENGINE.lock().unwrap_or_else(|e| e.into_inner())
}

fn fault_lock() -> std::sync::MutexGuard<'static, ()> {
    FAULT_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// `held + (Budget - CurrentUsage - headroom)`, which may be below `held`
/// when video memory dips. A negative result is zero.
fn video_room(held: u64, budget: u64, usage: u64) -> u64 {
    let free = budget as i128 - usage as i128 - HEADROOM as i128;
    let room = held as i128 + free;
    if room <= 0 {
        0
    } else if room >= u64::MAX as i128 {
        u64::MAX
    } else {
        room as u64
    }
}

impl Engine {
    fn open(
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        fence: ID3D12Fence,
        adapter: Option<IDXGIAdapter3>,
        budget: u64,
    ) -> Self {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        let tier_ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                std::mem::size_of_val(&options) as u32,
            )
        }
        .is_ok()
            && options.TiledResourcesTier.0 >= 2;
        let upload_fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok();
        let copy_fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok();
        let copy_queue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })
        }
        .ok();
        Self {
            device,
            queue,
            fence,
            adapter,
            tier_ok,
            configured: budget,
            budget,
            epoch: 1,
            bind_gen: 1,
            pages: BTreeMap::new(),
            shown: BTreeMap::new(),
            tiles: BTreeMap::new(),
            heaps: Vec::new(),
            dying: Vec::new(),
            snap_bufs: Vec::new(),
            snap_free: Vec::new(),
            snaps: BTreeMap::new(),
            never: BTreeSet::new(),
            mixed: BTreeSet::new(),
            binds: HashMap::new(),
            uploaded: BTreeMap::new(),
            cpu_dirty: BTreeSet::new(),
            gpu_dirty: BTreeMap::new(),
            pending_write: BTreeSet::new(),
            guarded: BTreeMap::new(),
            handles: HashMap::new(),
            last_writer: HashMap::new(),
            retired: Vec::new(),
            graveyard: Vec::new(),
            ring: None,
            ring_free: Vec::new(),
            ring_live: Vec::new(),
            spills: Vec::new(),
            parked: Vec::new(),
            upload_fence,
            upload_value: 0,
            copy_queue,
            copy_fence,
            copy_allocator: None,
            copy_list: None,
            copy_back: None,
            #[cfg(test)]
            lab: BTreeMap::new(),
            #[cfg(test)]
            fake_budget: None,
            refused: 0,
        }
    }

    fn touch_used(&mut self, id: u64, write: Option<(u64, u64)>) -> bool {
        if self.never.contains(&id) {
            self.refused = 4;
            return false;
        }
        let Some(bind) = self.binds.get_mut(&id) else {
            return false;
        };
        bind.epoch = self.epoch;
        self.refused = 0;
        if let Some((from, bytes)) = write {
            self.mark_pending(from, bytes);
        }
        STATS[8].fetch_add(1, Ordering::Relaxed);
        true
    }

    fn remember_handle(&mut self, section: usize, handle: usize) {
        if handle != 0 {
            self.handles.insert(section, handle);
        }
    }

    fn note_map(&mut self, at: usize, len: usize, section: usize, offset: u64) {
        if len == 0 || !at.is_multiple_of(TILE as usize) {
            return;
        }
        self.touch_binds(at as u64, len as u64);
        let end = at.saturating_add(len);
        let mut va = at;
        let mut off = offset;
        while va < end {
            let key = va as u64;
            // A map over an address still on record replaces what it showed.
            // That view is gone, and the protection saved for it with it.
            self.guarded.remove(&key);
            self.forget_page(key);
            let phys = Phys { section, offset: off };
            self.pages.insert(key, phys);
            self.shown.entry(phys).or_default().push(key);
            let Some(next) = va.checked_add(TILE as usize) else {
                break;
            };
            va = next;
            off = off.saturating_add(TILE);
        }
        if self.guarded.is_empty() {
            FAULTS_ARMED.store(false, Ordering::Relaxed);
        }
        bump_map();
    }

    fn note_unmap(&mut self, at: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        let first = at & !(TILE as usize - 1);
        if first >= end {
            return;
        }
        self.touch_binds(first as u64, end.saturating_sub(first) as u64);
        let span = end.saturating_sub(first) / (TILE as usize);
        let known = self.pages.len().saturating_add(self.guarded.len());
        if span > known.saturating_mul(4).saturating_add(8) {
            let keys: Vec<u64> = self
                .pages
                .range(first as u64..end as u64)
                .map(|(va, _)| *va)
                .chain(self.guarded.range(first as u64..end as u64).map(|(va, _)| *va))
                .collect();
            for key in keys {
                self.forget_va(key);
            }
            bump_map();
            return;
        }
        let mut va = first;
        loop {
            self.forget_va(va as u64);
            match va.checked_add(TILE as usize) {
                Some(next) if next < end => va = next,
                _ => break,
            }
        }
        bump_map();
    }

    /// The title unmaps `key`. Its protection goes back while the view is
    /// still there. A GPU-dirty page whose last address this was keeps its
    /// tile: the next catch-up merges it into its section.
    fn forget_va(&mut self, key: u64) {
        self.restore_guard(key);
        self.forget_page(key);
    }

    fn forget_page(&mut self, key: u64) {
        let Some(phys) = self.pages.remove(&key) else {
            return;
        };
        if let Some(list) = self.shown.get_mut(&phys) {
            list.retain(|&v| v != key);
            if list.is_empty() {
                self.shown.remove(&phys);
            }
        }
    }

    fn touch_binds(&mut self, at: u64, len: u64) {
        let end = at.saturating_add(len);
        for bind in self.binds.values_mut() {
            let bind_end = bind.start.saturating_add(bind.len);
            if at < bind_end && bind.start < end {
                bind.dirty = true;
            }
        }
    }

    /// Whether `[start, start + len)` can be served. A tile not on record is
    /// asked of Windows: committed private memory filling the tile becomes a
    /// page of its own (memory committed by a path this layer does not see);
    /// a tile that is only reserved, or free, is a hole the card reads as
    /// zeros (as the console's would), mapped when the title maps it. A view
    /// this layer was not told of, or a tile committed only in part, refuses
    /// the span. At least one page must be there.
    fn span_mapped(&mut self, start: u64, len: u64) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery};
        if !self.tier_ok || len == 0 {
            return false;
        }
        let end = start.saturating_add(len);
        let mut va = start & !(TILE - 1);
        let mut any = false;
        let mut found = Vec::new();
        while va < end {
            if self.pages.contains_key(&va) {
                any = true;
                va = va.saturating_add(TILE);
                continue;
            }
            let mut info = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: a query of our own address space into our struct.
            let got = unsafe {
                VirtualQuery(va as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>())
            };
            if got == 0 {
                return false;
            }
            let region_end = (info.BaseAddress as u64).saturating_add(info.RegionSize as u64);
            if info.State == MEM_COMMIT {
                let whole = info.Type == MEM_PRIVATE && info.BaseAddress as u64 <= va && region_end >= va + TILE;
                if !whole {
                    STATS[29].fetch_add(1, Ordering::Relaxed);
                    return false;
                }
                found.push(va);
                any = true;
            } else {
                STATS[30].fetch_add(1, Ordering::Relaxed);
            }
            va = va.saturating_add(TILE);
        }
        for va in found {
            let phys = Phys { section: PRIVATE, offset: va };
            self.pages.insert(va, phys);
            self.shown.insert(phys, vec![va]);
            STATS[31].fetch_add(1, Ordering::Relaxed);
        }
        any
    }

    /// Committed private memory `[at, at + len)`: every 64 KiB tile wholly
    /// committed there is a page of its own, named by its address. A tile
    /// already on record was committed again: its bytes may be new, so it
    /// goes up again before its next use.
    fn note_private(&mut self, at: usize, len: usize) {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
        let first = (at as u64).div_ceil(TILE) * TILE;
        let end = ((at as u64).saturating_add(len as u64) / TILE) * TILE;
        let mut va = first;
        while va < end {
            let mut info = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: a query of our own address space into our struct.
            let got = unsafe {
                VirtualQuery(va as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>())
            };
            if got == 0 {
                break;
            }
            let region_end = (info.BaseAddress as u64).saturating_add(info.RegionSize as u64).min(end);
            if info.State == MEM_COMMIT {
                while va.saturating_add(TILE) <= region_end {
                    match self.pages.get(&va).copied() {
                        Some(phys) if phys.section == PRIVATE => {
                            self.cpu_dirty.insert(phys);
                        }
                        Some(_) => {}
                        None => {
                            let phys = Phys { section: PRIVATE, offset: va };
                            self.pages.insert(va, phys);
                            self.shown.insert(phys, vec![va]);
                        }
                    }
                    va += TILE;
                }
            }
            // The next region, from the tile that holds its start.
            va = va.max(region_end.div_ceil(TILE) * TILE).max(va + if info.State == MEM_COMMIT { 0 } else { TILE });
        }
        self.touch_binds(first, end.saturating_sub(first));
        bump_map();
    }

    /// Whether any page of `[start, start + len)` is private memory.
    fn span_private(&self, start: u64, len: u64) -> bool {
        let end = start.saturating_add(len);
        self.pages
            .range((start & !(TILE - 1))..end)
            .any(|(_, phys)| phys.section == PRIVATE)
    }

    /// A shader write to a binding over private memory: the copy goes back to
    /// its host copy for good, once the lists already recorded with it ran.
    fn demote(&mut self, id: u64) {
        self.never.insert(id);
        self.mixed.insert(id);
        self.bind_gen = self.bind_gen.wrapping_add(1);
        bump_bind();
    }

    /// Tiles and snapshot slots in use.
    fn bytes_used(&self) -> u64 {
        (self.tiles.len() as u64 + self.snaps.len() as u64) * TILE
    }

    fn heap(&self, index: u16) -> Option<&CardHeap> {
        self.heaps.get(index as usize).and_then(Option::as_ref)
    }

    /// Video memory the layer holds: its heaps and snapshot buffers.
    fn bytes_held(&self) -> u64 {
        self.heaps.iter().flatten().count() as u64 * HEAP_BYTES
            + self.snap_bufs.len() as u64 * u64::from(SNAP_TILES) * TILE
    }

    fn room(&self, tiles: u64) -> bool {
        self.bytes_used().saturating_add(tiles * TILE) <= self.budget
    }

    fn take_run(&mut self, n: u32) -> Option<TileLoc> {
        if n == 0 || n > HEAP_TILES || !self.room(u64::from(n)) {
            return None;
        }
        for (index, heap) in self.heaps.iter_mut().enumerate() {
            let Some(heap) = heap else {
                continue;
            };
            if let Some(slot) = take_span(&mut heap.free, n) {
                return Some(TileLoc {
                    heap: index as u16,
                    slot: slot as u16,
                });
            }
        }
        let mut heap = self.make_heap()?;
        let slot = take_span(&mut heap.free, n)?;
        let index = match self.heaps.iter().position(Option::is_none) {
            Some(index) => {
                self.heaps[index] = Some(heap);
                index
            }
            None if self.heaps.len() < usize::from(u16::MAX) => {
                self.heaps.push(Some(heap));
                self.heaps.len() - 1
            }
            None => return None,
        };
        Some(TileLoc {
            heap: index as u16,
            slot: slot as u16,
        })
    }

    fn make_heap(&self) -> Option<CardHeap> {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: HEAP_BYTES,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
        };
        let mut heap = None;
        if unsafe { self.device.CreateHeap(&raw const desc, &raw mut heap) }.is_err() {
            return None;
        }
        let heap = heap?;
        let resource = reserved_buffer(&self.device, HEAP_BYTES)?;
        let coord = D3D12_TILED_RESOURCE_COORDINATE {
            X: 0,
            Y: 0,
            Z: 0,
            Subresource: 0,
        };
        let size = D3D12_TILE_REGION_SIZE {
            NumTiles: HEAP_TILES,
            ..Default::default()
        };
        let flags = [D3D12_TILE_RANGE_FLAG_NONE];
        let starts = [0u32];
        let counts = [HEAP_TILES];
        let began = Instant::now();
        unsafe {
            self.queue.UpdateTileMappings(
                &resource,
                1,
                Some(&raw const coord),
                Some(&raw const size),
                &heap,
                1,
                Some(flags.as_ptr()),
                Some(starts.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        note_map_call(1, began);
        Some(CardHeap {
            heap,
            window: resource,
            free: vec![(0, HEAP_TILES)],
        })
    }

    fn give_slot(&mut self, loc: &TileLoc) {
        if let Some(Some(heap)) = self.heaps.get_mut(loc.heap as usize) {
            give_span(&mut heap.free, u32::from(loc.slot), 1);
        }
    }

    /// A snapshot slot. Not held to the budget: snapshots live only while a
    /// GPU write is unread, and without one a read-back cannot merge.
    fn take_snap(&mut self) -> Option<(u16, u16)> {
        if let Some(slot) = self.snap_free.pop() {
            return Some(slot);
        }
        if self.snap_bufs.len() >= usize::from(u16::MAX) {
            return None;
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = buffer_desc(u64::from(SNAP_TILES) * TILE, false);
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: a plain default-heap buffer of ours.
        unsafe {
            self.device.CreateCommittedResource(
                &raw const heap,
                D3D12_HEAP_FLAG_NONE,
                &raw const desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &raw mut resource,
            )
        }
        .ok()?;
        let resource = resource?;
        let index = self.snap_bufs.len() as u16;
        self.snap_bufs.push(resource);
        for slot in (1..SNAP_TILES).rev() {
            self.snap_free.push((index, slot));
        }
        Some((index, 0))
    }

    fn give_snap(&mut self, phys: Phys) {
        if let Some(slot) = self.snaps.remove(&phys) {
            self.snap_free.push(slot);
        }
    }

    fn bind_of(&self, id: u64) -> Option<&Bind> {
        self.binds.get(&id)
    }

    fn serve(
        &mut self,
        id: u64,
        start: u64,
        len: u64,
        host_width: u64,
        watched: bool,
        write: bool,
    ) -> bool {
        self.refused = 0;
        if !self.tier_ok || len == 0 {
            self.refused = 3;
            return false;
        }
        // A copy whose pages both sides wrote is not served again, even by a
        // binding that still exists (it is dropped once unused).
        if self.never.contains(&id) {
            self.refused = 4;
            return false;
        }
        if let Some(bind) = self.binds.get_mut(&id) {
            bind.epoch = self.epoch;
            if write {
                let (from, bytes) = (start, len);
                self.mark_pending(from, bytes);
            }
            STATS[8].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if !watched || !self.span_mapped(start, len) {
            self.refused = 1;
            return false;
        }
        let tile0 = start & !(TILE - 1);
        let in_tile = start % TILE;
        let cover = in_tile.saturating_add(host_width.max(len));
        let bytes = cover.div_ceil(TILE) * TILE;
        if bytes == 0 || bytes > MAX_RESOURCE {
            self.refused = 3;
            return false;
        }
        let end = start.saturating_add(len);
        let tiles_n = (bytes / TILE) as usize;
        let mut phys = Vec::with_capacity(tiles_n);
        for i in 0..tiles_n {
            let va = tile0 + i as u64 * TILE;
            let tile_end = va + TILE;
            if tile_end > start && va < end {
                // A tile left out by `span_mapped` is a hole: NULL until mapped.
                phys.push(self.pages.get(&va).copied());
            } else {
                phys.push(None);
            }
        }
        let fresh = phys.iter().flatten().filter(|p| !self.tiles.contains_key(p)).count() as u64;
        if !self.room(fresh) {
            self.refused = 2;
            return false;
        }
        let mut taken: Vec<(u16, u16, u32)> = Vec::new();
        let mut placed: Vec<(usize, TileLoc)> = Vec::new();
        let mut i = 0;
        while i < phys.len() {
            let Some(page) = phys[i] else {
                i += 1;
                continue;
            };
            if let Some(loc) = self.tiles.get(&page).copied() {
                placed.push((i, loc));
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < phys.len()
                && phys[j].is_some()
                && !self.tiles.contains_key(&phys[j].unwrap())
                && (j - i) < HEAP_TILES as usize
            {
                j += 1;
            }
            let n = (j - i) as u32;
            let Some(loc) = self.take_run(n) else {
                for (heap, slot, count) in taken.iter().rev() {
                    if let Some(Some(card)) = self.heaps.get_mut(*heap as usize) {
                        give_span(&mut card.free, u32::from(*slot), *count);
                    }
                }
                for (index, loc) in &placed {
                    if let Some(page) = phys[*index]
                        && self.tiles.get(&page).is_some_and(|had| had.slot == loc.slot && had.heap == loc.heap)
                        {
                            self.tiles.remove(&page);
                            self.give_slot(loc);
                        }
                }
                self.refused = 2;
                return false;
            };
            taken.push((loc.heap, loc.slot, n));
            for k in 0..n {
                let index = i + k as usize;
                let page = phys[index].unwrap();
                let at = TileLoc {
                    heap: loc.heap,
                    slot: loc.slot + k as u16,
                };
                self.tiles.insert(page, at);
                placed.push((index, at));
            }
            i = j;
        }
        let Some(resource) = reserved_buffer(&self.device, bytes) else {
            for (heap, slot, count) in taken {
                if let Some(Some(card)) = self.heaps.get_mut(heap as usize) {
                    give_span(&mut card.free, u32::from(slot), count);
                }
            }
            for (index, _) in &placed {
                if let Some(page) = phys[*index]
                    && let Some(loc) = self.tiles.remove(&page) {
                        self.give_slot(&loc);
                    }
            }
            self.refused = 3;
            return false;
        };
        let reserved = unsafe { resource.GetGPUVirtualAddress() };
        self.binds.insert(
            id,
            Bind {
                resource,
                gpu: reserved + in_tile,
                in_tile,
                tile0,
                start,
                len,
                private: phys.iter().flatten().any(|page| page.section == PRIVATE),
                mapped: phys,
                needs_map: true,
                dirty: false,
                used_fence: u64::MAX,
                epoch: self.epoch,
            },
        );
        self.bind_gen = self.bind_gen.wrapping_add(1);
        bump_bind();
        if write {
            self.mark_pending(start, len);
        }
        STATS[8].fetch_add(1, Ordering::Relaxed);
        publish_gauges(self.tiles.len() as u64, self.budget);
        let _ = placed;
        true
    }

    fn mark_pending(&mut self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = start.saturating_add(len);
        let mut va = start & !(TILE - 1);
        loop {
            if let Some(phys) = self.pages.get(&va).copied() {
                self.pending_write.insert(phys);
            }
            match va.checked_add(TILE) {
                Some(next) if next < end => va = next,
                _ => break,
            }
        }
    }

    /// The binding goes. Its GPU-dirty pages keep their tiles (and
    /// snapshots) until a catch-up has merged them into their sections:
    /// `release_unused` passes them over.
    fn drop_bind(&mut self, id: u64) {
        let Some(bind) = self.binds.remove(&id) else {
            return;
        };
        self.bind_gen = self.bind_gen.wrapping_add(1);
        bump_bind();
        self.retire(bind);
        publish_gauges(self.tiles.len() as u64, self.budget);
    }

    fn still_mapped(&self, phys: Phys) -> bool {
        self.binds
            .values()
            .any(|bind| bind.mapped.iter().flatten().any(|page| *page == phys))
            || self
                .retired
                .iter()
                .any(|bind| bind.mapped.iter().flatten().any(|page| *page == phys))
    }

    fn retire(&mut self, bind: Bind) {
        if bind.used_fence == u64::MAX || self.use_done(bind.used_fence) {
            self.finish_retire(bind);
        } else {
            self.retired.push(bind);
        }
    }

    fn retire_finished(&mut self) {
        let ready: Vec<usize> = self
            .retired
            .iter()
            .enumerate()
            .filter(|(_, bind)| self.use_done(bind.used_fence))
            .map(|(index, _)| index)
            .collect();
        for index in ready.into_iter().rev() {
            let bind = self.retired.remove(index);
            self.finish_retire(bind);
        }
    }

    fn finish_retire(&mut self, bind: Bind) {
        self.null_resource(&bind);
        self.release_unused(&bind.mapped);
        self.graveyard.push((bind.resource.clone(), self.epoch));
        STATS[11].fetch_add(1, Ordering::Relaxed);
    }

    fn use_done(&self, value: u64) -> bool {
        if value == u64::MAX {
            return false;
        }
        let done = unsafe { self.fence.GetCompletedValue() };
        done != u64::MAX && done >= value
    }

    fn null_resource(&self, bind: &Bind) {
        if bind.mapped.is_empty() {
            return;
        }
        let coord = D3D12_TILED_RESOURCE_COORDINATE {
            X: 0,
            Y: 0,
            Z: 0,
            Subresource: 0,
        };
        let size = D3D12_TILE_REGION_SIZE {
            NumTiles: bind.mapped.len() as u32,
            ..Default::default()
        };
        let flags = [D3D12_TILE_RANGE_FLAG_NULL];
        let starts = [0u32];
        let counts = [bind.mapped.len() as u32];
        let began = Instant::now();
        unsafe {
            self.queue.UpdateTileMappings(
                &bind.resource,
                1,
                Some(&raw const coord),
                Some(&raw const size),
                None::<&ID3D12Heap>,
                1,
                Some(flags.as_ptr()),
                Some(starts.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        note_map_call(1, began);
    }

    fn release_unused(&mut self, mapped: &[Option<Phys>]) {
        for phys in mapped.iter().flatten().copied() {
            if self.still_mapped(phys) || self.gpu_dirty.contains_key(&phys) {
                continue;
            }
            self.drop_tile(phys);
        }
    }

    fn drop_tile(&mut self, phys: Phys) {
        if let Some(loc) = self.tiles.remove(&phys) {
            self.give_slot(&loc);
        }
        self.give_snap(phys);
        self.uploaded.remove(&phys);
        self.cpu_dirty.remove(&phys);
        self.gpu_dirty.remove(&phys);
        self.pending_write.remove(&phys);
        self.last_writer.remove(&phys);
        self.sync_dirty_flag();
    }

    fn evict_one(&mut self) -> Option<u64> {
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX {
            return None;
        }
        let oldest = self
            .binds
            .iter()
            .filter(|(_, bind)| {
                bind.used_fence != u64::MAX && bind.used_fence <= done && bind.epoch.saturating_add(EVICT_SLACK) < self.epoch
            })
            .min_by_key(|(_, bind)| bind.epoch)
            .map(|(id, _)| *id)?;
        let start = self.binds.get(&oldest).map(|bind| bind.start)?;
        self.drop_bind(oldest);
        Some(start)
    }

    fn over_budget(&self) -> bool {
        let used = self.bytes_used();
        used > self.configured || used > self.budget.saturating_add(HEAP_BYTES - 1)
    }

    /// Empty heaps go while the layer holds more than its budget. A
    /// released heap is kept until the queue has passed everything already
    /// sent that names it.
    fn release_heaps(&mut self) {
        let keep = self.budget.min(self.configured).max(self.bytes_used());
        for index in 0..self.heaps.len() {
            if self.bytes_held() <= keep {
                break;
            }
            let empty = self.heaps[index]
                .as_ref()
                .is_some_and(|heap| heap.free.len() == 1 && heap.free[0] == (0, HEAP_TILES));
            if !empty {
                continue;
            }
            let Some(fence) = self.upload_fence.clone() else {
                return;
            };
            let Some(heap) = self.heaps[index].take() else {
                continue;
            };
            self.upload_value = self.upload_value.wrapping_add(1);
            // SAFETY: our fence on the title's queue.
            if unsafe { self.queue.Signal(&fence, self.upload_value) }.is_err() {
                self.heaps[index] = Some(heap);
                return;
            }
            self.dying.push((heap, self.upload_value));
            STATS[21].fetch_add(1, Ordering::Relaxed);
        }
    }

    fn retire_dying(&mut self) {
        let Some(fence) = self.upload_fence.clone() else {
            return;
        };
        self.dying.retain(|(_, value)| !fence_reached(&fence, *value));
    }

    fn catch_up(&mut self, cpu_newer: &BTreeSet<Phys>) -> Vec<u64> {
        let began = Instant::now();
        // What this recording named carries this epoch before anything is
        // evicted: a binding a list about to run uses must stay.
        self.drain_pending();
        self.refresh_budget();
        self.retire_finished();
        self.retire_ring(u64::MAX);
        self.retire_dying();
        let epoch = self.epoch;
        self.graveyard.retain(|(_, at)| at.saturating_add(GRAVE_EPOCHS) > epoch);
        // SAFETY: plain fence query.
        let done = unsafe { self.fence.GetCompletedValue() };
        let mut stale = Vec::new();
        if done != u64::MAX {
            // Copies whose pages both sides wrote go back to host copies once
            // their last submission is done.
            let mixed: Vec<u64> = self
                .mixed
                .iter()
                .copied()
                .filter(|id| {
                    self.binds.get(id).is_none_or(|bind| {
                        bind.used_fence != u64::MAX
                            && bind.used_fence <= done
                            && bind.epoch.saturating_add(EVICT_SLACK) < self.epoch
                    })
                })
                .collect();
            for id in mixed {
                self.mixed.remove(&id);
                if let Some(start) = self.binds.get(&id).map(|bind| bind.start) {
                    self.drop_bind(id);
                    stale.push(start);
                }
            }
            // Before the merges: an evicted binding's GPU-dirty pages are
            // merged below, before the host copy that takes over refreshes.
            while self.over_budget() {
                let Some(start) = self.evict_one() else {
                    break;
                };
                stale.push(start);
            }
            self.finish_gpu_writes(done, cpu_newer);
            self.release_heaps();
        }
        self.epoch = self.epoch.wrapping_add(1);
        publish_gauges(self.tiles.len() as u64, self.budget);
        STATS[13].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        stale
    }

    fn refresh_budget(&mut self) {
        let held = self.bytes_held();
        let next = if let Some((budget, usage)) = self.fake_budget() {
            self.configured.min(video_room(held, budget, usage))
        } else if let Some(adapter) = &self.adapter {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: a plain budget query into our struct.
            if unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.is_err() {
                return;
            }
            self.configured.min(video_room(held, info.Budget, info.CurrentUsage))
        } else {
            self.configured
        };
        if next != self.budget {
            self.budget = next;
            BUDGET_GEN.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn fake_budget(&self) -> Option<(u64, u64)> {
        #[cfg(test)]
        {
            self.fake_budget
        }
        #[cfg(not(test))]
        {
            None
        }
    }

    /// Pages whose writing submission has completed. One the CPU also wrote,
    /// one another copy shows, one with no address or binding left, and one
    /// that cannot be guarded are merged now; the rest are guarded and read
    /// back when the CPU touches them. A page already guarded stays so.
    fn finish_gpu_writes(&mut self, done: u64, cpu_newer: &BTreeSet<Phys>) {
        let ready: Vec<Phys> = self
            .gpu_dirty
            .iter()
            .filter(|(_, fence)| **fence <= done)
            .map(|(phys, _)| *phys)
            .collect();
        let mut eager = Vec::new();
        for phys in ready {
            let cpu_later = self.cpu_dirty.contains(&phys) || cpu_newer.contains(&phys);
            if cpu_later {
                self.cpu_dirty.insert(phys);
                eager.push(phys);
                continue;
            }
            if self.armed(phys) {
                continue;
            }
            if !self.still_mapped(phys) || self.page_eager(phys) || !self.arm_all(phys) {
                eager.push(phys);
            }
        }
        let stamp = crate::watch::asking_stamp();
        self.merge_pages(&eager, stamp);
        self.sync_dirty_flag();
    }

    /// Every address that shows `phys` is guarded by this layer.
    fn armed(&self, phys: Phys) -> bool {
        self.shown
            .get(&phys)
            .is_some_and(|vas| !vas.is_empty() && vas.iter().all(|va| self.guarded.contains_key(va)))
    }

    fn page_eager(&self, phys: Phys) -> bool {
        let Some(vas) = self.shown.get(&phys) else {
            return true;
        };
        if vas.is_empty() {
            return true;
        }
        #[cfg(test)]
        if FORCE_LAZY.load(Ordering::Relaxed) {
            return false;
        }
        let except: Vec<u64> = self
            .binds
            .iter()
            .filter(|(_, bind)| bind.mapped.iter().flatten().any(|page| *page == phys))
            .map(|(id, _)| *id)
            .collect();
        // Both only look (`try_read`, or a lock of their own that never
        // calls back here), so neither can wait on this engine's lock.
        vas.iter().any(|&va| crate::texture::covers(va, TILE) || crate::shadow::foreign_covers(va, TILE, &except))
    }

    fn arm_all(&mut self, phys: Phys) -> bool {
        let Some(vas) = self.shown.get(&phys).cloned() else {
            return false;
        };
        if vas.is_empty() {
            return false;
        }
        vas.iter().all(|&va| self.arm(va))
    }

    fn arm(&mut self, va: u64) -> bool {
        if self.guarded.contains_key(&va) {
            return true;
        }
        #[cfg(test)]
        if FAIL_ARM.load(Ordering::Relaxed) {
            return false;
        }
        let Some(old) = protect_page(va, windows_sys::Win32::System::Memory::PAGE_NOACCESS) else {
            return false;
        };
        self.guarded.insert(va, old);
        if !FAULTS_ARMED.swap(true, Ordering::Relaxed) {
            crate::watch::install_veh();
        }
        true
    }

    /// Guards the write-watch code may have replaced over `[start, end)`
    /// (it closes blocks it finds written). The protection it set is what
    /// goes back when this layer lets the page go.
    fn rearm_range(&mut self, start: u64, end: u64) {
        let vas: Vec<u64> = self.guarded.range(start & !(TILE - 1)..end).map(|(va, _)| *va).collect();
        for va in vas {
            if let Some(old) = protect_page(va, windows_sys::Win32::System::Memory::PAGE_NOACCESS)
                && old != windows_sys::Win32::System::Memory::PAGE_NOACCESS {
                    self.guarded.insert(va, old);
                }
        }
    }

    fn unguard_phys(&mut self, phys: Phys) {
        let Some(vas) = self.shown.get(&phys).cloned() else {
            return;
        };
        for va in vas {
            self.restore_guard(va);
        }
    }

    fn restore_guard(&mut self, va: u64) {
        if let Some(saved) = self.guarded.remove(&va) {
            let _ = protect_page(va, saved);
        }
        if self.guarded.is_empty() {
            FAULTS_ARMED.store(false, Ordering::Relaxed);
        }
    }

    fn upload_candidates(&self, used: &BTreeSet<u64>) -> Vec<Upload> {
        let mut plan = Vec::new();
        let mut seen = BTreeSet::new();
        for (id, bind) in &self.binds {
            let bind_used = used.contains(id);
            for (i, page) in bind.mapped.iter().enumerate() {
                let Some(phys) = page else {
                    continue;
                };
                if !seen.insert(*phys) || self.gpu_dirty.contains_key(phys) {
                    continue;
                }
                let cpu_dirty = self.cpu_dirty.contains(phys);
                let never = !self.uploaded.contains_key(phys);
                if !bind_used && !cpu_dirty && !never {
                    continue;
                }
                let Some(loc) = self.tiles.get(phys).copied() else {
                    continue;
                };
                plan.push(Upload {
                    phys: *phys,
                    loc,
                    va: bind.tile0 + i as u64 * TILE,
                    asking: self.uploaded.get(phys).copied(),
                    cpu_dirty,
                    bytes: None,
                    stamp: 0,
                    #[cfg(test)]
                    lab: self.lab_of(*phys),
                });
            }
        }
        plan
    }

    #[cfg(test)]
    fn lab_of(&self, phys: Phys) -> Option<Vec<u8>> {
        self.lab.get(&phys).cloned()
    }

    /// [`ensure_cpu`] on this engine.
    fn ensure_cpu_range(&mut self, at: usize, len: usize) {
        let end = (at as u64).saturating_add(len as u64);
        let first = (at as u64) & !(TILE - 1);
        // SAFETY: plain fence query.
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX {
            return;
        }
        let phys: BTreeSet<Phys> = self
            .pages
            .range(first..end)
            .filter_map(|(_, phys)| self.gpu_dirty.get(phys).is_some_and(|fence| *fence <= done).then_some(*phys))
            .collect();
        if phys.is_empty() {
            return;
        }
        let phys: Vec<Phys> = phys.into_iter().collect();
        let stamp = crate::watch::asking_stamp();
        self.merge_pages(&phys, stamp);
        self.sync_dirty_flag();
    }

    /// Address runs of the pages of the copies `used` names that this
    /// layer does not guard: what the journal is asked about before the
    /// submission. A guarded page is not asked (the write-watch code could
    /// close its own guard over this layer's while answering).
    fn query_ranges(&self, used: &BTreeSet<u64>) -> Vec<(u64, u64)> {
        let mut vas = BTreeSet::new();
        for id in used {
            let Some(bind) = self.binds.get(id) else {
                continue;
            };
            for (i, page) in bind.mapped.iter().enumerate() {
                let va = bind.tile0 + i as u64 * TILE;
                if page.is_some() && !self.guarded.contains_key(&va) {
                    vas.insert(va);
                }
            }
        }
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for va in vas {
            match runs.last_mut() {
                Some(last) if last.1 == va => last.1 = va + TILE,
                _ => runs.push((va, va + TILE)),
            }
        }
        runs
    }

    /// GPU-dirty pages of the copies `used` names that the CPU stored into
    /// since their last upload, and the latest fence value that wrote them.
    fn find_mixed(&self, used: &BTreeSet<u64>, seen: &HashMap<u64, (u64, Option<u64>)>) -> Option<(Vec<Phys>, u64)> {
        let mut pages = BTreeSet::new();
        let mut writer_at = 0;
        for id in used {
            let Some(bind) = self.binds.get(id) else {
                continue;
            };
            for (i, page) in bind.mapped.iter().enumerate() {
                let Some(phys) = page else {
                    continue;
                };
                let Some(&fence) = self.gpu_dirty.get(phys) else {
                    continue;
                };
                let cpu_dirty = self.cpu_dirty.contains(phys);
                // A CPU touch of a guarded page faults and merges it first.
                if self.armed(*phys) && !cpu_dirty {
                    continue;
                }
                let va = bind.tile0 + i as u64 * TILE;
                let asking = self.uploaded.get(phys).copied().unwrap_or(0);
                let stored = cpu_dirty || seen.get(&va).is_some_and(|(_, when)| when.is_some_and(|when| when > asking));
                if stored {
                    pages.insert(*phys);
                    writer_at = writer_at.max(fence);
                }
            }
        }
        (!pages.is_empty()).then(|| (pages.into_iter().collect(), writer_at))
    }

    /// After a mixed wait: the merged pages carry the CPU's stores and go up
    /// before this submission; the copies that use them leave the layer once
    /// this submission is done, and are not adopted again.
    fn settle_mixed(&mut self, pages: &[Phys], used: &BTreeSet<u64>) -> Vec<u64> {
        let set: BTreeSet<Phys> = pages.iter().copied().collect();
        for phys in &set {
            if !self.gpu_dirty.contains_key(phys) {
                self.cpu_dirty.insert(*phys);
            }
        }
        let ids: Vec<u64> = used
            .iter()
            .copied()
            .filter(|id| self.binds.get(id).is_some_and(|bind| bind.mapped.iter().flatten().any(|page| set.contains(page))))
            .collect();
        let mut starts = Vec::new();
        for id in ids {
            self.mixed.insert(id);
            self.never.insert(id);
            if let Some(bind) = self.binds.get(&id) {
                starts.push(bind.start);
            }
        }
        if !starts.is_empty() {
            // Caches drop the binding's address; the copy is served from its
            // host copy from the next recording on.
            self.bind_gen = self.bind_gen.wrapping_add(1);
            bump_bind();
        }
        starts
    }

    fn reconcile_tiles(&mut self) {
        let ids: Vec<u64> = self
            .binds
            .iter()
            .filter(|(_, bind)| bind.dirty || bind.needs_map)
            .map(|(id, _)| *id)
            .collect();
        for id in ids {
            let Some(bind) = self.binds.get(&id) else {
                continue;
            };
            let tile0 = bind.tile0;
            let start = bind.start;
            let len = bind.len;
            let had = bind.mapped.clone();
            let mut want = Vec::with_capacity(had.len());
            let end = start.saturating_add(len);
            for (i, previous) in had.iter().enumerate() {
                let va = tile0 + i as u64 * TILE;
                let tile_end = va + TILE;
                let page = if tile_end > start && va < end {
                    self.pages.get(&va).copied()
                } else {
                    None
                };
                if (page.is_some() && previous.is_none() || page != *previous)
                    && let Some(page) = page
                        && !self.tiles.contains_key(&page)
                            && let Some(loc) = self.take_run(1) {
                                self.tiles.insert(page, loc);
                            }
                let _ = previous;
                want.push(page);
            }
            if let Some(bind) = self.binds.get_mut(&id) {
                bind.mapped = want;
                bind.needs_map = false;
                bind.dirty = false;
            }
            self.map_bind(id);
        }
    }

    fn map_bind(&self, id: u64) {
        let Some(bind) = self.binds.get(&id) else {
            return;
        };
        let mut runs: Vec<(u16, u32, u32, u32, bool)> = Vec::new();
        for (i, page) in bind.mapped.iter().enumerate() {
            let (heap, slot, null) = match page.and_then(|p| self.tiles.get(&p).map(|loc| (loc.heap, u32::from(loc.slot)))) {
                Some((heap, slot)) => (heap, slot, false),
                None => (0, 0, true),
            };
            if let Some(last) = runs.last_mut() {
                let next_slot = last.3 + last.2;
                if last.0 == heap && last.4 == null && last.1 + last.2 == i as u32 && (null || next_slot == slot) {
                    last.2 += 1;
                    continue;
                }
            }
            runs.push((heap, i as u32, 1, slot, null));
        }
        let mut groups: Vec<(u16, bool, Vec<(u32, u32, u32)>)> = Vec::new();
        for (heap, tile, count, slot, null) in runs {
            if let Some(group) = groups.last_mut()
                && group.0 == heap && group.1 == null {
                    group.2.push((tile, count, slot));
                    continue;
                }
            groups.push((heap, null, vec![(tile, count, slot)]));
        }
        for (heap, null, ranges) in groups {
            let coords: Vec<_> = ranges
                .iter()
                .map(|(tile, _, _)| D3D12_TILED_RESOURCE_COORDINATE {
                    X: *tile,
                    Y: 0,
                    Z: 0,
                    Subresource: 0,
                })
                .collect();
            let sizes: Vec<_> = ranges
                .iter()
                .map(|(_, count, _)| D3D12_TILE_REGION_SIZE {
                    NumTiles: *count,
                    ..Default::default()
                })
                .collect();
            let flags: Vec<_> = ranges
                .iter()
                .map(|_| if null { D3D12_TILE_RANGE_FLAG_NULL } else { D3D12_TILE_RANGE_FLAG_NONE })
                .collect();
            let starts: Vec<_> = ranges.iter().map(|(_, _, slot)| *slot).collect();
            let counts: Vec<_> = ranges.iter().map(|(_, count, _)| *count).collect();
            let began = Instant::now();
            let regions = ranges.len() as u32;
            unsafe {
                if null {
                    self.queue.UpdateTileMappings(
                        &bind.resource,
                        coords.len() as u32,
                        Some(coords.as_ptr()),
                        Some(sizes.as_ptr()),
                        None::<&ID3D12Heap>,
                        flags.len() as u32,
                        Some(flags.as_ptr()),
                        Some(starts.as_ptr()),
                        Some(counts.as_ptr()),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                } else if let Some(card) = self.heap(heap) {
                    self.queue.UpdateTileMappings(
                        &bind.resource,
                        coords.len() as u32,
                        Some(coords.as_ptr()),
                        Some(sizes.as_ptr()),
                        &card.heap,
                        flags.len() as u32,
                        Some(flags.as_ptr()),
                        Some(starts.as_ptr()),
                        Some(counts.as_ptr()),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
            }
            note_map_call(regions, began);
        }
    }

    fn finish_uploads(&mut self, uploads: &[Upload], signal: u64) {
        let began = Instant::now();
        self.retire_ring(signal);
        let ready: Vec<&Upload> = uploads
            .iter()
            .filter(|up| up.bytes.is_some() && !self.gpu_dirty.contains_key(&up.phys))
            .collect();
        // The tile as it is before the first GPU write that has not been read
        // back: what a read-back compares with. A page already GPU-dirty keeps
        // the snapshot of its first unread write.
        let pending: Vec<Phys> = self.pending_write.iter().copied().collect();
        let mut snaps = Vec::new();
        for phys in &pending {
            if self.gpu_dirty.contains_key(phys) || self.snaps.contains_key(phys) {
                continue;
            }
            let Some(loc) = self.tiles.get(phys).copied() else {
                continue;
            };
            if let Some(slot) = self.take_snap() {
                self.snaps.insert(*phys, slot);
                snaps.push((loc, slot));
            }
        }
        if !ready.is_empty() || !snaps.is_empty() {
            self.write_uploads(&ready, &snaps, signal);
        }
        for up in &ready {
            if up.bytes.is_some() {
                self.uploaded.insert(up.phys, up.stamp);
                self.cpu_dirty.remove(&up.phys);
            }
        }
        for phys in pending {
            self.gpu_dirty.insert(phys, signal);
        }
        self.pending_write.clear();
        self.sync_dirty_flag();
        for bind in self.binds.values_mut() {
            bind.used_fence = signal;
        }
        STATS[15].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    fn write_uploads(&mut self, plan: &[&Upload], snaps: &[(TileLoc, (u16, u16))], signal: u64) {
        let bytes = plan.len() as u64 * TILE;
        self.ensure_ring_size(bytes);
        let mut batch: Vec<(TileLoc, ID3D12Resource, u64)> = Vec::new();
        for up in plan {
            let Some(src) = up.bytes.as_ref() else {
                continue;
            };
            if let Some(at) = self.alloc_ring(TILE, signal) {
                let Some(ring) = &self.ring else {
                    continue;
                };
                // SAFETY: the ring is mapped for `cap` bytes and `at` is a
                // free tile of it. `src` holds one tile.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ring.ptr.add(at as usize), TILE as usize);
                }
                batch.push((up.loc, ring.resource.clone(), at));
            } else if let Some(index) = self.spill_bytes(src, signal) {
                let spill = &self.spills[index];
                batch.push((up.loc, spill.mem.resource.clone(), 0));
            }
        }
        if batch.is_empty() && snaps.is_empty() {
            return;
        }
        let Some(parked) = self.acquire_list() else {
            return;
        };
        // SAFETY: the parked allocator's last list has completed.
        if unsafe { parked.allocator.Reset().and_then(|()| parked.list.Reset(&parked.allocator, None)) }.is_err() {
            return;
        }
        let list = &parked.list;
        // Every window and snapshot buffer starts this list in COMMON:
        // buffers decay to it when each `ExecuteCommandLists` finishes.
        let upload_heaps: BTreeSet<u16> = batch.iter().map(|(loc, _, _)| loc.heap).collect();
        let snap_heaps: BTreeSet<u16> = snaps.iter().map(|(loc, _)| loc.heap).collect();
        let snap_bufs: BTreeSet<u16> = snaps.iter().map(|(_, (buf, _))| *buf).collect();
        let window = |heap: u16| self.heap(heap).map(|card| card.window.clone());
        let mut first = vec![any_aliasing_barrier()];
        for &heap in &upload_heaps {
            if let Some(w) = window(heap) {
                first.push(crate::host::transition(&w, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST));
            }
        }
        let mut middle = Vec::new();
        let mut last = Vec::new();
        for &heap in upload_heaps.union(&snap_heaps) {
            let Some(w) = window(heap) else {
                continue;
            };
            let uploaded = upload_heaps.contains(&heap);
            if snap_heaps.contains(&heap) {
                let from = if uploaded {
                    D3D12_RESOURCE_STATE_COPY_DEST
                } else {
                    D3D12_RESOURCE_STATE_COMMON
                };
                middle.push(crate::host::transition(&w, from, D3D12_RESOURCE_STATE_COPY_SOURCE));
                last.push(crate::host::transition(&w, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON));
            } else {
                last.push(crate::host::transition(&w, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON));
            }
        }
        for &buf in &snap_bufs {
            if let Some(b) = self.snap_bufs.get(buf as usize) {
                middle.push(crate::host::transition(b, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST));
                last.push(crate::host::transition(b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON));
            }
        }
        last.push(any_aliasing_barrier());
        // SAFETY: our list, our ring and spills, our heaps' windows and
        // snapshot buffers, in the states the barriers above name.
        unsafe {
            list.ResourceBarrier(&first);
            for (loc, src, offset) in &batch {
                let Some(card) = self.heap(loc.heap) else {
                    continue;
                };
                list.CopyBufferRegion(&card.window, u64::from(loc.slot) * TILE, src, *offset, TILE);
            }
            if !middle.is_empty() {
                list.ResourceBarrier(&middle);
            }
            for (loc, (buf, slot)) in snaps {
                let (Some(card), Some(b)) = (self.heap(loc.heap), self.snap_bufs.get(*buf as usize)) else {
                    continue;
                };
                list.CopyBufferRegion(b, u64::from(*slot) * TILE, &card.window, u64::from(loc.slot) * TILE, TILE);
            }
            list.ResourceBarrier(&last);
            let _ = list.Close();
        }
        let Ok(cmd) = list.cast::<ID3D12CommandList>() else {
            return;
        };
        // SAFETY: a closed list of ours, ahead of the title's lists.
        unsafe { self.queue.ExecuteCommandLists(&[Some(cmd)]) };
        self.upload_value = self.upload_value.wrapping_add(1);
        if let Some(fence) = &self.upload_fence {
            // SAFETY: our fence on the title's queue.
            let _ = unsafe { self.queue.Signal(fence, self.upload_value) };
        }
        self.parked.push(Parked {
            allocator: parked.allocator,
            list: parked.list,
            fence: self.upload_value,
        });
        STATS[4].fetch_add(batch.len() as u64, Ordering::Relaxed);
        STATS[5].fetch_add(batch.len() as u64 * TILE, Ordering::Relaxed);
    }

    fn ensure_ring_size(&mut self, bytes: u64) {
        self.retire_ring(0);
        if !self.ring_live.is_empty() {
            return;
        }
        let have = self.ring.as_ref().map(|ring| ring.cap).unwrap_or(0);
        let need = bytes.clamp(RING_START, RING_CAP);
        if have >= need {
            return;
        }
        let mut want = if have == 0 { RING_START } else { have };
        while want < need && want < RING_CAP {
            want = want.saturating_mul(2).min(RING_CAP);
        }
        if have < want {
            self.make_ring(want);
        }
    }

    fn make_ring(&mut self, cap: u64) {
        if let Some(old) = self.ring.take() {
            unsafe { old.resource.Unmap(0, None) };
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = buffer_desc(cap, false);
        let mut resource: Option<ID3D12Resource> = None;
        if unsafe {
            self.device.CreateCommittedResource(
                &raw const heap,
                D3D12_HEAP_FLAG_NONE,
                &raw const desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &raw mut resource,
            )
        }
        .is_err()
        {
            return;
        }
        let Some(resource) = resource else {
            return;
        };
        let mut ptr = std::ptr::null_mut();
        if unsafe { resource.Map(0, None, Some(&mut ptr)) }.is_err() {
            return;
        }
        self.ring = Some(UploadMem {
            resource,
            ptr: ptr.cast(),
            cap,
        });
        self.ring_free.clear();
        self.ring_free.push((0, cap));
    }

    fn alloc_ring(&mut self, need: u64, signal: u64) -> Option<u64> {
        if self.ring.is_none() {
            self.make_ring(RING_START);
        }
        if let Some(at) = take_span_u64(&mut self.ring_free, need) {
            self.ring_live.push(RingLive {
                start: at,
                len: need,
                fence: signal,
            });
            return Some(at);
        }
        let oldest = self.ring_live.iter().map(|live| live.fence).min();
        if let Some(fence) = oldest
            && fence != signal && fence != u64::MAX && !self.use_done(fence) {
                let _ = spin_fence(&self.fence, fence);
                self.retire_ring(signal);
                if let Some(at) = take_span_u64(&mut self.ring_free, need) {
                    self.ring_live.push(RingLive {
                        start: at,
                        len: need,
                        fence: signal,
                    });
                    return Some(at);
                }
            }
        None
    }

    fn spill_bytes(&mut self, src: &[u8], signal: u64) -> Option<usize> {
        let mem = map_upload(&self.device, TILE)?;
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), mem.ptr, TILE as usize);
        }
        self.spills.push(Spill { mem, fence: signal });
        Some(self.spills.len() - 1)
    }

    fn retire_ring(&mut self, current: u64) {
        let live_now = std::mem::take(&mut self.ring_live);
        let mut left = Vec::new();
        for live in live_now {
            if ((live.fence != current && live.fence != u64::MAX) || current == u64::MAX) && self.use_done(live.fence) {
                give_span_u64(&mut self.ring_free, live.start, live.len);
            } else {
                left.push(live);
            }
        }
        self.ring_live = left;
        let spills_now = std::mem::take(&mut self.spills);
        let mut spills = Vec::new();
        for spill in spills_now {
            if spill.fence != current && self.use_done(spill.fence) {
                unsafe { spill.mem.resource.Unmap(0, None) };
            } else {
                spills.push(spill);
            }
        }
        self.spills = spills;
    }

    /// A list whose last run has finished, or a new one. With
    /// `PARKED_CAP` lists still running, waits for the oldest.
    fn acquire_list(&mut self) -> Option<Parked> {
        let fence = self.upload_fence.clone()?;
        if let Some(index) = self.parked.iter().position(|parked| fence_reached(&fence, parked.fence)) {
            return Some(self.parked.remove(index));
        }
        if self.parked.len() >= PARKED_CAP {
            let (index, oldest) = self
                .parked
                .iter()
                .enumerate()
                .min_by_key(|(_, parked)| parked.fence)
                .map(|(index, parked)| (index, parked.fence))?;
            if !spin_fence(&fence, oldest) {
                return None;
            }
            return Some(self.parked.remove(index));
        }
        // SAFETY: plain object creation.
        let allocator = unsafe {
            self.device
                .CreateCommandAllocator::<ID3D12CommandAllocator>(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }
        .ok()?;
        // SAFETY: plain object creation.
        let list: ID3D12GraphicsCommandList = unsafe {
            self.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .ok()?;
        // SAFETY: a fresh list, closed so the first use can reset it.
        if unsafe { list.Close() }.is_err() {
            return None;
        }
        Some(Parked {
            allocator,
            list,
            fence: 0,
        })
    }

    fn sync_dirty_flag(&self) {
        ANY_GPU_DIRTY.store(!self.gpu_dirty.is_empty(), Ordering::Relaxed);
    }

    /// A fault at `at`. A page this layer guards is merged from its tile and
    /// given back the protection it had; a store is then retried, and meets
    /// the write-watch guard if that was the protection. When the read-back
    /// fails the page keeps its bytes and its old protection, stays
    /// GPU-dirty, and is guarded again at the next catch-up.
    fn serve_fault(&mut self, at: usize, is_write: bool) -> bool {
        let va = (at as u64) & !(TILE - 1);
        let Some(&saved) = self.guarded.get(&va) else {
            return false;
        };
        let phys = self.pages.get(&va).copied();
        let Some(phys) = phys.filter(|phys| self.gpu_dirty.contains_key(phys) && self.tiles.contains_key(phys)) else {
            self.restore_guard(va);
            return true;
        };
        let stamp = crate::watch::asking_stamp();
        if self.merge_pages(&[phys], stamp) == 0 {
            self.guarded.remove(&va);
            let _ = protect_page(va, saved);
            if self.guarded.is_empty() {
                FAULTS_ARMED.store(false, Ordering::Relaxed);
            }
            return true;
        }
        if is_write {
            self.cpu_dirty.insert(phys);
        }
        true
    }

    /// A read-back of `pages` on the copy queue, or `None` without one.
    fn read_job(&mut self, pages: &[Phys]) -> Option<ReadJob> {
        #[cfg(test)]
        if FAIL_READBACK.load(Ordering::Relaxed) {
            return None;
        }
        if COPY_BROKEN.load(Ordering::Relaxed) {
            return None;
        }
        let queue = self.copy_queue.clone()?;
        let fence = self.copy_fence.clone()?;
        self.ensure_copy_list()?;
        let back = self.ensure_copy_back(pages.len() as u64 * 2)?;
        let mut items = Vec::with_capacity(pages.len());
        let mut writer_at = 0;
        for phys in pages {
            let Some(loc) = self.tiles.get(phys).copied() else {
                continue;
            };
            let Some(card) = self.heap(loc.heap) else {
                continue;
            };
            let snap = self
                .snaps
                .get(phys)
                .and_then(|&(buf, slot)| self.snap_bufs.get(buf as usize).map(|b| (b.clone(), u32::from(slot))));
            writer_at = writer_at.max(self.gpu_dirty.get(phys).copied().unwrap_or(0));
            items.push(ReadItem {
                phys: *phys,
                window: card.window.clone(),
                slot: u32::from(loc.slot),
                snap,
            });
        }
        if items.is_empty() {
            return None;
        }
        Some(ReadJob {
            queue,
            fence,
            writer: self.fence.clone(),
            writer_at,
            allocator: self.copy_allocator.clone()?,
            list: self.copy_list.clone()?,
            back,
            items,
        })
    }

    fn ensure_copy_list(&mut self) -> Option<()> {
        if self.copy_list.is_some() {
            return Some(());
        }
        let allocator = unsafe {
            self.device
                .CreateCommandAllocator::<ID3D12CommandAllocator>(D3D12_COMMAND_LIST_TYPE_COPY)
        }
        .ok()?;
        let list: ID3D12GraphicsCommandList = unsafe {
            self.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)
        }
        .ok()?;
        if unsafe { list.Close() }.is_err() {
            return None;
        }
        self.copy_allocator = Some(allocator);
        self.copy_list = Some(list);
        Some(())
    }

    fn ensure_copy_back(&mut self, tiles: u64) -> Option<ID3D12Resource> {
        if let Some((back, have)) = &self.copy_back
            && *have >= tiles {
                return Some(back.clone());
            }
        let have = tiles.max(2).next_power_of_two();
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = buffer_desc(have * TILE, false);
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: a read-back buffer of ours, which stays in COPY_DEST.
        unsafe {
            self.device.CreateCommittedResource(
                &raw const heap,
                D3D12_HEAP_FLAG_NONE,
                &raw const desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &raw mut resource,
            )
        }
        .ok()?;
        let back = resource?;
        self.copy_back = Some((back.clone(), have));
        Some(back)
    }

    /// Merges `pages` (their writing submissions have completed) from their
    /// tiles into their sections, in batches, and gives every address that
    /// shows them back its protection. `stamp` is a journal asking taken
    /// before the read: a CPU store after it is still seen as newer. The
    /// number of pages merged.
    fn merge_pages(&mut self, pages: &[Phys], stamp: u64) -> usize {
        let mut merged = 0;
        for chunk in pages.chunks(MERGE_BATCH) {
            let Some(job) = self.read_job(chunk) else {
                note_readback_fail();
                continue;
            };
            let got = {
                let _fault = fault_lock();
                run_read(&job)
            };
            let Some(got) = got else {
                note_readback_fail();
                continue;
            };
            for out in got {
                self.merge_publish(&out, stamp);
                self.unguard_phys(out.phys);
                if !self.still_mapped(out.phys) {
                    self.drop_tile(out.phys);
                }
                merged += 1;
            }
        }
        merged
    }

    /// Bytes the card changed since the snapshot go into the section; every
    /// other byte keeps what the CPU has there. Without a snapshot the whole
    /// tile goes. The other copies of the addresses are told at the next
    /// submission's start ([`deliver_notices`]).
    fn merge_publish(&mut self, out: &ReadOut, stamp: u64) {
        let runs = match &out.before {
            Some(before) => changed_runs(&out.now, before),
            None => {
                STATS[20].fetch_add(1, Ordering::Relaxed);
                vec![(0, out.now.len())]
            }
        };
        STATS[6].fetch_add(1, Ordering::Relaxed);
        STATS[7].fetch_add(out.now.len() as u64, Ordering::Relaxed);
        STATS[19].fetch_add(1, Ordering::Relaxed);
        let vas = self.shown.get(&out.phys).cloned().unwrap_or_default();
        if !runs.is_empty() {
            let handle = self.handles.get(&out.phys.section).copied();
            let wrote =
                handle.is_some_and(|handle| crate::inplace::merge_section(handle, out.phys.offset, &out.now, &runs));
            if !wrote {
                for va in &vas {
                    merge_va(*va, &out.now, &runs);
                }
            }
            let mut notices = NOTICES.lock().unwrap_or_else(|e| e.into_inner());
            for va in &vas {
                notices.push((*va as usize, TILE as usize));
            }
        }
        self.uploaded.insert(out.phys, stamp);
        self.gpu_dirty.remove(&out.phys);
        self.give_snap(out.phys);
        #[cfg(test)]
        self.lab.insert(out.phys, out.now.clone());
    }

    /// Reads `phys`'s tile into `lab` without merging it. Tests only.
    #[cfg(test)]
    fn readback_phys(&mut self, phys: Phys, _fault_path: bool, _wait: bool) -> bool {
        // A test reads pages that are not GPU-dirty too: the upload must have
        // landed. (A real read-back is of a GPU-dirty page, which no later
        // upload touches.)
        if let Some(fence) = &self.upload_fence
            && !spin_fence(fence, self.upload_value) {
                return false;
            }
        let Some(job) = self.read_job(&[phys]) else {
            return false;
        };
        let got = {
            let _fault = fault_lock();
            run_read(&job)
        };
        let Some(out) = got.and_then(|mut got| got.pop()) else {
            return false;
        };
        self.lab.insert(phys, out.now);
        true
    }

    fn alias_before(&mut self, id: u64, resource: &ID3D12Resource, write: bool) -> Option<ID3D12Resource> {
        let pages: Vec<Phys> = self.binds.get(&id)?.mapped.iter().flatten().copied().collect();
        let raw = resource.as_raw() as usize;
        let mut prior = None;
        for page in pages {
            if let Some((had, previous)) = self.last_writer.get(&page)
                && *had != raw && prior.is_none() {
                    prior = Some(previous.clone());
                }
            if write {
                self.last_writer.insert(page, (raw, resource.clone()));
            }
        }
        prior
    }

    /// A section goes. Its bytes go with it, so nothing is read back: every
    /// page of it leaves the book, its guards go back, its tiles are freed.
    /// A submission still in flight over those tiles was sent before any
    /// later use of the slots, on the same queue.
    fn note_section_freed(&mut self, id: usize) {
        let phys: BTreeSet<Phys> = self
            .tiles
            .keys()
            .copied()
            .chain(self.pages.values().copied())
            .chain(self.gpu_dirty.keys().copied())
            .filter(|phys| phys.section == id)
            .collect();
        for phys in &phys {
            self.unguard_phys(*phys);
        }
        let vas: Vec<u64> = self
            .pages
            .iter()
            .filter(|(_, phys)| phys.section == id)
            .map(|(va, _)| *va)
            .collect();
        for va in vas {
            self.pages.remove(&va);
        }
        for phys in &phys {
            self.shown.remove(phys);
            self.drop_tile(*phys);
        }
        self.handles.remove(&id);
        for bind in self.binds.values_mut() {
            bind.dirty = true;
        }
        bump_map();
    }

    /// Physical pages freed: their bytes are no one's, so nothing is read
    /// back. A page still shown somewhere keeps its tile until unmapped.
    fn note_pages_freed(&mut self, pages: &[(usize, u64)]) {
        for &(id, offset) in pages {
            let phys = Phys { section: id, offset };
            self.gpu_dirty.remove(&phys);
            self.cpu_dirty.remove(&phys);
            self.give_snap(phys);
            if self.shown.get(&phys).is_none_or(|list| list.is_empty()) {
                self.drop_tile(phys);
            }
        }
        for bind in self.binds.values_mut() {
            bind.dirty = true;
        }
        self.sync_dirty_flag();
        bump_map();
    }

    fn drain_pending(&mut self) {
        let pending = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
        let used = std::mem::take(&mut *USED.lock().unwrap_or_else(|e| e.into_inner()));
        for id in used {
            if let Some(bind) = self.binds.get_mut(&id) {
                bind.epoch = self.epoch;
            }
        }
        for (id, address, len) in pending {
            if self.binds.contains_key(&id) {
                self.mark_pending(address, len);
            }
        }
    }
}

/// Runs a read-back. Called with [`FAULT_LOCK`] held: the list, allocator
/// and read-back buffer are shared, and the fence value is taken here, right
/// before the signal, so values only grow. A wait that times out leaves the
/// list possibly still running; the copy path is then given up for good
/// rather than reset under it.
fn run_read(job: &ReadJob) -> Option<Vec<ReadOut>> {
    // SAFETY: our copy queue waits on the title's fence, already reached or
    // about to be; nothing else is sent to this queue.
    if job.writer_at > 0 && unsafe { job.queue.Wait(&job.writer, job.writer_at) }.is_err() {
        return None;
    }
    // SAFETY: the previous read-back on this allocator finished before its
    // caller released the lock (or the path was given up).
    if unsafe { job.allocator.Reset().and_then(|()| job.list.Reset(&job.allocator, None)) }.is_err() {
        return None;
    }
    // SAFETY: our list; buffers in COMMON are promoted on a copy queue, and
    // the read-back buffer stays in COPY_DEST.
    unsafe {
        // The card wrote these tiles through other resources (the bindings);
        // this list reads them through the windows.
        job.list.ResourceBarrier(&[any_aliasing_barrier()]);
        for (k, item) in job.items.iter().enumerate() {
            let at = k as u64 * 2 * TILE;
            job.list.CopyBufferRegion(&job.back, at, &item.window, u64::from(item.slot) * TILE, TILE);
            if let Some((snap, slot)) = &item.snap {
                job.list.CopyBufferRegion(&job.back, at + TILE, snap, u64::from(*slot) * TILE, TILE);
            }
        }
        if job.list.Close().is_err() {
            return None;
        }
    }
    let cmd = job.list.cast::<ID3D12CommandList>().ok()?;
    // SAFETY: a closed list of ours on our copy queue.
    unsafe { job.queue.ExecuteCommandLists(&[Some(cmd)]) };
    let token = COPY_TOKEN.fetch_add(1, Ordering::Relaxed) + 1;
    // SAFETY: our fence on our queue.
    if unsafe { job.queue.Signal(&job.fence, token) }.is_err() || !spin_fence(&job.fence, token) {
        COPY_BROKEN.store(true, Ordering::Relaxed);
        tracing::warn!("a video-memory read-back did not finish: read-backs stop");
        return None;
    }
    let mut ptr = std::ptr::null_mut();
    // SAFETY: the read-back buffer, finished.
    if unsafe { job.back.Map(0, None, Some(&mut ptr)) }.is_err() {
        return None;
    }
    let base = ptr.cast::<u8>();
    let mut out = Vec::with_capacity(job.items.len());
    for (k, item) in job.items.iter().enumerate() {
        let at = k * 2 * TILE as usize;
        let mut now = vec![0u8; TILE as usize];
        // SAFETY: the map covers both tiles of item `k`.
        unsafe { std::ptr::copy_nonoverlapping(base.add(at), now.as_mut_ptr(), TILE as usize) };
        let before = item.snap.as_ref().map(|_| {
            let mut before = vec![0u8; TILE as usize];
            // SAFETY: as above, the second tile.
            unsafe { std::ptr::copy_nonoverlapping(base.add(at + TILE as usize), before.as_mut_ptr(), TILE as usize) };
            before
        });
        out.push(ReadOut {
            phys: item.phys,
            now,
            before,
        });
    }
    // SAFETY: mapped above.
    unsafe { job.back.Unmap(0, None) };
    Some(out)
}

/// Byte runs (offset, length) where `now` differs from `before`.
fn changed_runs(now: &[u8], before: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(before.len());
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        if i.is_multiple_of(8) && i + 8 <= n && now[i..i + 8] == before[i..i + 8] {
            i += 8;
            continue;
        }
        if now[i] == before[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && now[i] != before[i] {
            i += 1;
        }
        match runs.last_mut() {
            Some(last) if last.0 + last.1 == start => last.1 += i - start,
            _ => runs.push((start, i - start)),
        }
    }
    runs
}

fn fence_reached(fence: &ID3D12Fence, value: u64) -> bool {
    if value == 0 {
        return true;
    }
    let done = unsafe { fence.GetCompletedValue() };
    done != u64::MAX && done >= value
}

fn note_readback_fail() {
    STATS[17].fetch_add(1, Ordering::Relaxed);
    if !LOGGED_FAIL.swap(true, Ordering::Relaxed) {
        tracing::warn!("a video-memory page could not be read back");
    }
}

/// The merge through a title address, when the section cannot be written
/// (tests use plain memory). The page's protection is put back as it was.
fn merge_va(va: u64, now: &[u8], runs: &[(usize, usize)]) {
    let Some(old) = protect_page(va, windows_sys::Win32::System::Memory::PAGE_READWRITE) else {
        return;
    };
    for &(at, len) in runs {
        if at.checked_add(len).is_some_and(|end| end <= now.len() && end <= TILE as usize) {
            // SAFETY: `va` is a tile we just made writable; the run is inside it.
            unsafe { std::ptr::copy_nonoverlapping(now.as_ptr().add(at), (va as *mut u8).add(at), len) };
        }
    }
    let _ = protect_page(va, old);
}

/// One aliasing barrier for every placed or reserved resource: the next
/// access to any tile may come through another resource than the last.
fn any_aliasing_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: std::mem::ManuallyDrop::new(None),
                pResourceAfter: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// Sends the notices merges left: other host copies of those addresses
/// refresh. Called at a submission's start with no lock of this module
/// held; the layer does not count these bytes as a CPU store of its own.
fn deliver_notices() {
    let notices = std::mem::take(&mut *NOTICES.lock().unwrap_or_else(|e| e.into_inner()));
    if notices.is_empty() {
        return;
    }
    PUBLISHING.with(|flag| flag.set(true));
    for (at, len) in notices {
        crate::watch::title_memory_written(at, len, false);
    }
    PUBLISHING.with(|flag| flag.set(false));
}

fn protect_page(va: u64, protect: u32) -> Option<u32> {
    let mut old = 0u32;
    let ok = unsafe {
        windows_sys::Win32::System::Memory::VirtualProtect(va as *const _, TILE as usize, protect, &mut old) != 0
    };
    ok.then_some(old)
}

fn take_span(free: &mut Vec<(u32, u32)>, n: u32) -> Option<u32> {
    let index = free.iter().position(|(_, len)| *len >= n)?;
    let (start, len) = free[index];
    if len == n {
        free.remove(index);
    } else {
        free[index] = (start + n, len - n);
    }
    Some(start)
}

fn give_span(free: &mut Vec<(u32, u32)>, start: u32, len: u32) {
    free.push((start, len));
    free.sort_by_key(|span| span.0);
    let mut merged: Vec<(u32, u32)> = Vec::new();
    for (start, len) in free.drain(..) {
        if let Some(last) = merged.last_mut()
            && last.0 + last.1 == start {
                last.1 += len;
                continue;
            }
        merged.push((start, len));
    }
    *free = merged;
}

fn take_span_u64(free: &mut Vec<(u64, u64)>, n: u64) -> Option<u64> {
    let index = free.iter().position(|(_, len)| *len >= n)?;
    let (start, len) = free[index];
    if len == n {
        free.remove(index);
    } else {
        free[index] = (start + n, len - n);
    }
    Some(start)
}

fn give_span_u64(free: &mut Vec<(u64, u64)>, start: u64, len: u64) {
    free.push((start, len));
    free.sort_by_key(|span| span.0);
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, len) in free.drain(..) {
        if let Some(last) = merged.last_mut()
            && last.0 + last.1 == start {
                last.1 += len;
                continue;
            }
        merged.push((start, len));
    }
    *free = merged;
}

fn map_upload(device: &ID3D12Device, bytes: u64) -> Option<UploadMem> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let desc = buffer_desc(bytes, false);
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &raw const heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &raw mut resource,
        )
    }
    .ok()?;
    let resource = resource?;
    let mut ptr = std::ptr::null_mut();
    unsafe { resource.Map(0, None, Some(&mut ptr)) }.ok()?;
    Some(UploadMem {
        resource,
        ptr: ptr.cast(),
        cap: bytes,
    })
}

fn page_cpu_newer(va: u64, asking: u64) -> bool {
    let Some((now, pages)) = crate::watch::writes(va as usize, (va + TILE) as usize, true) else {
        return false;
    };
    let _ = now;
    pages.iter().any(|&(page, when)| page as u64 * TILE == va && when > asking)
}

/// The bytes of one upload, when the page needs one. `journal` is the
/// journal's answer for the page's address: (its `now`, when the page was
/// last written, if it was). Without one the stamp is taken here, before the
/// bytes are read.
fn fill_one(eng: &Engine, up: &mut Upload, journal: Option<(u64, Option<u64>)>) {
    let (dirty, stamp) = match journal {
        Some((now, when)) => {
            let watched = when.is_some_and(|when| when > up.asking.unwrap_or(0));
            (up.cpu_dirty || up.asking.is_none() || watched, now)
        }
        None => (up.cpu_dirty || up.asking.is_none(), crate::watch::asking_stamp()),
    };
    up.stamp = stamp;
    if !dirty {
        return;
    }
    let mut bytes = vec![0u8; TILE as usize];
    if let Some(handle) = eng.handles.get(&up.phys.section).copied()
        && crate::inplace::copy_section(handle, up.phys.offset, bytes.as_mut_ptr(), TILE as usize) {
            up.bytes = Some(bytes);
            return;
        }
    if read_title_page(up.va, &mut bytes) {
        up.bytes = Some(bytes);
        // Tests: the lab's bytes below stand in only when the read fails.
        #[allow(clippy::needless_return)]
        return;
    }
    #[cfg(test)]
    if (up.asking.is_none() || up.cpu_dirty)
        && let Some(lab) = up.lab.clone() {
            up.bytes = Some(lab);
        }
}

fn read_title_page(va: u64, dst: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut got = 0usize;
    unsafe {
        ReadProcessMemory(GetCurrentProcess(), va as *const _, dst.as_mut_ptr().cast(), dst.len(), &mut got) != 0
            && got == dst.len()
    }
}

fn check_uploaded(eng: &Engine, uploads: &[Upload]) {
    if !check_on() {
        return;
    }
    for up in uploads.iter().filter(|up| (up.phys.offset / TILE).is_multiple_of(64)) {
        let Some(src) = up.bytes.as_ref() else {
            continue;
        };
        let mut got = vec![0u8; src.len()];
        let same = if let Some(handle) = eng.handles.get(&up.phys.section).copied() {
            crate::inplace::copy_section(handle, up.phys.offset, got.as_mut_ptr(), got.len()) && got == *src
        } else {
            read_title_page(up.va, &mut got) && got == *src
        };
        if !same {
            STATS[12].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(address = format_args!("{:#x}", up.va), "a card tile disagrees with the title address");
        }
    }
}

fn reserved_buffer(device: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let desc = buffer_desc(bytes, true);
    let mut resource = None;
    unsafe {
        device.CreateReservedResource(&raw const desc, D3D12_RESOURCE_STATE_COMMON, None, &raw mut resource)
    }
    .ok()?;
    resource
}

fn buffer_desc(bytes: u64, unordered: bool) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if unordered {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
    }
}

fn aliasing_barrier(before: &ID3D12Resource, after: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: unsafe { std::mem::transmute_copy(before) },
                pResourceAfter: unsafe { std::mem::transmute_copy(after) },
            }),
        },
    }
}

fn note_map_call(regions: u32, began: Instant) {
    STATS[2].fetch_add(1, Ordering::Relaxed);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    STATS[16].fetch_add(u64::from(regions), Ordering::Relaxed);
}

fn publish_gauges(pages: u64, budget: u64) {
    STATS[0].store(pages, Ordering::Relaxed);
    STATS[1].store(pages * TILE, Ordering::Relaxed);
    STATS[10].store(budget, Ordering::Relaxed);
}

fn spin_fence(fence: &ID3D12Fence, target: u64) -> bool {
    if target == 0 {
        return true;
    }
    let began = Instant::now();
    loop {
        let done = unsafe { fence.GetCompletedValue() };
        if done == u64::MAX {
            return false;
        }
        if done >= target {
            return true;
        }
        if began.elapsed().as_millis() > FAULT_WAIT_MS {
            return false;
        }
        std::thread::yield_now();
    }
}

fn open_global(host: &crate::host::Host) {
    let mut slot = engine();
    if slot.is_some() {
        return;
    }
    let fence = host.submission_fence().clone();
    let adapter = host.local_adapter().cloned();
    *slot = Some(Engine::open(host.device.clone(), host.queue().clone(), fence, adapter, configured_budget()));
}

enum Early {
    Map(usize, usize, usize, usize, u64),
    Private(usize, usize),
    FreeSection(usize),
    FreePages(Vec<(usize, u64)>),
}

static EARLY: Mutex<Vec<Early>> = Mutex::new(Vec::new());

fn remember_early(note: Early) {
    EARLY.lock().unwrap_or_else(|e| e.into_inner()).push(note);
}

fn take_early(eng: &mut Engine) {
    let notes = std::mem::take(&mut *EARLY.lock().unwrap_or_else(|e| e.into_inner()));
    for note in notes {
        match note {
            Early::Map(at, len, section, handle, offset) => {
                eng.remember_handle(section, handle);
                eng.note_map(at, len, section, offset);
            }
            Early::Private(at, len) => eng.note_private(at, len),
            Early::FreeSection(id) => eng.note_section_freed(id),
            Early::FreePages(pages) => eng.note_pages_freed(&pages),
        }
    }
}

pub fn note_mapped(at: usize, len: usize, section: usize, handle: usize, offset: u64) {
    if !enabled() {
        return;
    }
    let mut slot = engine();
    let Some(eng) = slot.as_mut() else {
        drop(slot);
        remember_early(Early::Map(at, len, section, handle, offset));
        return;
    };
    eng.remember_handle(section, handle);
    eng.note_map(at, len, section, offset);
}

pub fn note_unmapped(at: usize, len: usize) {
    if !enabled() {
        return;
    }
    let mut slot = engine();
    if let Some(eng) = slot.as_mut() {
        eng.note_unmap(at, len);
        return;
    }
    drop(slot);
    let end = at.saturating_add(len);
    EARLY.lock().unwrap_or_else(|e| e.into_inner()).retain(|note| match note {
        Early::Map(base, bytes, _, _, _) => {
            let note_end = base.saturating_add(*bytes);
            note_end <= at || *base >= end
        }
        _ => true,
    });
}

/// The title committed private memory `[at, at + len)` (not a view of a
/// section). Its whole 64 KiB tiles can be served for reading.
pub fn note_committed(at: usize, len: usize) {
    if !enabled() || len == 0 {
        return;
    }
    let mut slot = engine();
    let Some(eng) = slot.as_mut() else {
        drop(slot);
        remember_early(Early::Private(at, len));
        return;
    };
    eng.note_private(at, len);
}

pub fn note_section_freed(id: usize) {
    if !enabled() {
        return;
    }
    let mut slot = engine();
    if let Some(eng) = slot.as_mut() {
        eng.note_section_freed(id);
    } else {
        drop(slot);
        remember_early(Early::FreeSection(id));
    }
}

pub fn note_pages_freed(pages: &[(usize, u64)]) {
    if !enabled() || pages.is_empty() {
        return;
    }
    let mut slot = engine();
    if let Some(eng) = slot.as_mut() {
        eng.note_pages_freed(pages);
    } else {
        drop(slot);
        remember_early(Early::FreePages(pages.to_vec()));
    }
}

/// A DirectStorage write, or any other notice that the title stored bytes,
/// landed in the section. The pages are uploaded before the next submission
/// that reads them; a GPU-dirty one is merged first (the CPU's bytes and the
/// card's changed bytes both survive).
pub fn cpu_wrote(at: usize, len: usize) {
    if !enabled() || len == 0 || publishing() {
        return;
    }
    let mut slot = engine();
    let Some(eng) = slot.as_mut() else {
        return;
    };
    let end = at.saturating_add(len) as u64;
    let first = (at as u64) & !(TILE - 1);
    if first >= end || eng.pages.is_empty() {
        return;
    }
    let hits: Vec<Phys> = eng.pages.range(first..end).map(|(_, phys)| *phys).collect();
    for phys in hits {
        eng.cpu_dirty.insert(phys);
    }
}

/// Before a host path reads `[at, at + len)` without the title address (a
/// section view, the kernel, DirectStorage): GPU-dirty pages there whose
/// writing submission has completed are merged into their sections. A page
/// still being written is left as it is, as the host copies left it until
/// their copy-back. One relaxed load when nothing is GPU-dirty.
pub fn ensure_cpu(at: usize, len: usize) {
    if !ANY_GPU_DIRTY.load(Ordering::Relaxed) || len == 0 || publishing() || !enabled() {
        return;
    }
    let reentered = REENTRY.with(|flag| flag.replace(true));
    if reentered {
        return;
    }
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            REENTRY.with(|flag| flag.set(false));
        }
    }
    let _clear = Clear;
    let mut slot = engine();
    if let Some(eng) = slot.as_mut() {
        eng.ensure_cpu_range(at, len);
    }
}

pub(crate) fn serve(shadow: &crate::shadow::Shadow, address: u64, len: u64, write: bool) -> bool {
    // The raw-address directory of ray memory binds host copies by their own
    // offsets: with it on, every copy stays a host copy.
    if !enabled() || shadow.in_place() || shadow.carded() || shadow.mapped() || crate::memory::ray_memory() {
        return false;
    }
    let generation = bind_generation();
    let base = shadow.vram_base.load(Ordering::Relaxed);
    let fast = !(write && shadow.vram_private.load(Ordering::Relaxed));
    if fast && shadow.vram_gen.load(Ordering::Relaxed) == generation && base != 0 && base != u64::MAX {
        if write {
            PENDING.lock().unwrap_or_else(|e| e.into_inner()).push((shadow.id(), address, len));
        }
        USED.lock().unwrap_or_else(|e| e.into_inner()).push(shadow.id());
        return true;
    }
    if base == u64::MAX && shadow.vram_gen.load(Ordering::Relaxed) == generation && refusal_holds(shadow) {
        return false;
    }
    let Some(host) = crate::host::host_ready() else {
        return false;
    };
    let (start, span) = shadow.span();
    let ask = {
        open_global(host);
        let mut slot = engine();
        let Some(eng) = slot.as_mut() else {
            return false;
        };
        take_early(eng);
        if eng.binds.contains_key(&shadow.id()) {
            None
        } else if eng.span_mapped(start, span) {
            if write && eng.span_private(start, span) {
                note_refusal(5);
                cache_refusal(shadow, 4);
                return false;
            }
            Some((start, span))
        } else {
            note_refusal(1);
            cache_refusal(shadow, 1);
            return false;
        }
    };
    let watched = match ask {
        None => true,
        Some((from, bytes)) => crate::watch::writes(from as usize, (from + bytes) as usize, true).is_some(),
    };
    if !watched {
        note_refusal(6);
        cache_refusal(shadow, 1);
        return false;
    }
    let mut slot = engine();
    let Some(eng) = slot.as_mut() else {
        return false;
    };
    if let Some((from, bytes)) = ask {
        // The question may have closed write-watch guards over pages this
        // layer guards (another copy's pages at the same addresses).
        eng.rearm_range(from, from.saturating_add(bytes));
    }
    let existed = eng.binds.contains_key(&shadow.id());
    if existed && write && eng.binds.get(&shadow.id()).is_some_and(|bind| bind.private) {
        // Written by a shader: back to the host copy, refreshed whole by the
        // caller before the write.
        eng.demote(shadow.id());
        drop(slot);
        note_refusal(5);
        shadow.invalidate_copied();
        cache_refusal(shadow, 4);
        DEMOTED.with(|flag| flag.set(true));
        return false;
    }
    let ok = if existed {
        eng.touch_used(shadow.id(), write.then_some((address, len)))
    } else {
        let made = eng.serve(shadow.id(), start, span, shadow.host_width(), watched, false);
        if made && write {
            eng.mark_pending(address, len);
        }
        made
    };
    let stored = if ok {
        eng.bind_of(shadow.id())
            .map(|bind| (bind.gpu, bind.in_tile, bind.resource.clone(), bind.private))
    } else {
        None
    };
    let why = eng.refused;
    drop(slot);
    if let Some((gpu, in_tile, resource, private)) = stored {
        shadow.vram_private.store(private, Ordering::Relaxed);
        shadow.vram_gen.store(bind_generation(), Ordering::Relaxed);
        shadow.vram_base.store(gpu, Ordering::Relaxed);
        shadow.vram_in.store(in_tile, Ordering::Relaxed);
        shadow.refused_map.store(0, Ordering::Relaxed);
        shadow.refused_budget.store(0, Ordering::Relaxed);
        *shadow.vram_res.lock().unwrap_or_else(|e| e.into_inner()) = Some(resource);
    } else if !ok {
        note_refusal(why);
        cache_refusal(shadow, why);
    }
    ok
}

fn cache_refusal(shadow: &crate::shadow::Shadow, why: u8) {
    shadow.vram_gen.store(bind_generation(), Ordering::Relaxed);
    shadow.vram_base.store(u64::MAX, Ordering::Relaxed);
    if why == 2 {
        shadow.refused_budget.store(budget_generation(), Ordering::Relaxed);
        shadow.refused_map.store(0, Ordering::Relaxed);
    } else {
        shadow.refused_map.store(map_generation(), Ordering::Relaxed);
        shadow.refused_budget.store(0, Ordering::Relaxed);
    }
}

fn refusal_holds(shadow: &crate::shadow::Shadow) -> bool {
    let map = shadow.refused_map.load(Ordering::Relaxed);
    let budget = shadow.refused_budget.load(Ordering::Relaxed);
    if map == 0 && budget == 0 {
        return false;
    }
    (map == 0 || map == map_generation()) && (budget == 0 || budget == budget_generation())
}

pub(crate) fn refresh_shadow(shadow: &crate::shadow::Shadow) {
    if !enabled() {
        return;
    }
    let generation = bind_generation();
    if shadow.vram_gen.load(Ordering::Relaxed) == generation {
        let base = shadow.vram_base.load(Ordering::Relaxed);
        if base != 0 && base != u64::MAX {
            return;
        }
        if base == u64::MAX && refusal_holds(shadow) {
            return;
        }
    }
    let _ = serve(shadow, shadow.start, shadow.len, false);
}

pub(crate) fn shadow_dropped(id: u64) {
    if !enabled() {
        return;
    }
    if let Some(eng) = engine().as_mut() {
        eng.drop_bind(id);
    }
}

pub(crate) fn alias_barrier(id: u64, resource: &ID3D12Resource, write: bool) -> Option<D3D12_RESOURCE_BARRIER> {
    if !enabled() {
        return None;
    }
    let mut slot = engine();
    let eng = slot.as_mut()?;
    let prior = eng.alias_before(id, resource, write)?;
    Some(aliasing_barrier(&prior, resource))
}

pub(crate) fn catch_up(host: &crate::host::Host) {
    if !enabled() {
        return;
    }
    open_global(host);
    // Completed GPU-dirty pages not yet guarded: did the CPU store into them
    // meanwhile? Guarded ones are not asked (a CPU touch faults, and the
    // write-watch code could close its own guard over ours while asking).
    let watch = {
        let mut slot = engine();
        let Some(eng) = slot.as_mut() else {
            return;
        };
        take_early(eng);
        // SAFETY: plain fence query.
        let done = unsafe { eng.fence.GetCompletedValue() };
        if done == u64::MAX {
            return;
        }
        let mut out = Vec::new();
        for (phys, fence) in &eng.gpu_dirty {
            if *fence > done || eng.cpu_dirty.contains(phys) || eng.armed(*phys) {
                continue;
            }
            let Some(vas) = eng.shown.get(phys) else {
                continue;
            };
            let asking = eng.uploaded.get(phys).copied().unwrap_or(0);
            for &va in vas.iter().filter(|va| !eng.guarded.contains_key(va)) {
                out.push((*phys, va, asking));
            }
        }
        out
    };
    let mut cpu_newer = BTreeSet::new();
    for (phys, va, asking) in watch {
        if !cpu_newer.contains(&phys) && page_cpu_newer(va, asking) {
            cpu_newer.insert(phys);
        }
    }
    let stale = {
        let mut slot = engine();
        let Some(eng) = slot.as_mut() else {
            return;
        };
        eng.catch_up(&cpu_newer)
    };
    deliver_notices();
    for start in stale {
        if let Some(shadow) = crate::shadow::find_readonly(start, 1) {
            shadow.invalidate_copied();
        }
    }
}

pub(crate) fn before_execute(host: &crate::host::Host, signal: u64) {
    if !enabled() {
        return;
    }
    let began = Instant::now();
    open_global(host);
    let (used, queries) = {
        let mut slot = engine();
        let Some(eng) = slot.as_mut() else {
            return;
        };
        take_early(eng);
        eng.retire_finished();
        eng.retire_ring(signal);
        eng.retire_dying();
        eng.reconcile_tiles();
        eng.drain_pending();
        let used = std::mem::take(&mut *USED.lock().unwrap_or_else(|e| e.into_inner()));
        let used: BTreeSet<u64> = used.into_iter().collect();
        let queries = eng.query_ranges(&used);
        (used, queries)
    };
    // The journal, with no lock of this module held, over the unguarded
    // pages of the copies this submission uses.
    let mut seen: HashMap<u64, (u64, Option<u64>)> = HashMap::new();
    for (start, end) in queries {
        let Some((now, pages)) = crate::watch::writes(start as usize, end as usize, true) else {
            continue;
        };
        let mut va = start;
        while va < end {
            seen.insert(va, (now, None));
            va += TILE;
        }
        for (page, when) in pages {
            let va = page as u64 * TILE;
            if va >= start && va < end {
                seen.insert(va, (now, Some(when)));
            }
        }
    }
    // A page this submission reads that the GPU wrote and the CPU then
    // stored into: wait for the writer, merge, and upload the merged page.
    // Its copies go back to host copies for good after this submission.
    let mixed = {
        let mut slot = engine();
        let Some(eng) = slot.as_mut() else {
            return;
        };
        eng.find_mixed(&used, &seen)
    };
    if let Some((pages, writer_at)) = mixed {
        let fence = engine().as_ref().map(|eng| eng.fence.clone());
        let waited = fence.is_some_and(|fence| spin_fence(&fence, writer_at));
        let starts = {
            let mut slot = engine();
            let Some(eng) = slot.as_mut() else {
                return;
            };
            STATS[18].fetch_add(pages.len() as u64, Ordering::Relaxed);
            if waited {
                let stamp = crate::watch::asking_stamp();
                eng.merge_pages(&pages, stamp);
            } else {
                note_readback_fail();
            }
            eng.settle_mixed(&pages, &used)
        };
        // Their host copies were not kept while on the card: the next
        // refresh copies every page.
        for start in starts {
            if let Some(shadow) = crate::shadow::find_readonly(start, 1) {
                shadow.invalidate_copied();
            }
        }
    }
    let mut slot = engine();
    let Some(eng) = slot.as_mut() else {
        return;
    };
    let mut uploads = eng.upload_candidates(&used);
    for up in &mut uploads {
        let journal = seen.get(&up.va).copied();
        fill_one(eng, up, journal);
    }
    check_uploaded(eng, &uploads);
    eng.finish_uploads(&uploads, signal);
    eng.sync_dirty_flag();
    drop(slot);
    STATS[14].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// From the vectored handler, on any thread. The engine lock is held for
/// the read-back (a copy of a page whose writer has completed); no path that
/// holds that lock touches a guarded title address, so a fault cannot be
/// taken while holding it.
pub(crate) fn on_fault(at: usize, is_write: bool) -> bool {
    if !faults_armed() {
        return false;
    }
    let mut slot = engine();
    let Some(eng) = slot.as_mut() else {
        return false;
    };
    let handled = eng.serve_fault(at, is_write);
    eng.sync_dirty_flag();
    handled
}

pub(crate) fn frame_line(frames: f64) -> Option<String> {
    if !enabled() {
        return None;
    }
    let frames = frames.max(1.0);
    let pages = STATS[0].load(Ordering::Relaxed);
    let budget = STATS[10].load(Ordering::Relaxed) >> 20;
    let maps = STATS[2].swap(0, Ordering::Relaxed);
    let map_us = STATS[3].swap(0, Ordering::Relaxed);
    let up = STATS[4].swap(0, Ordering::Relaxed);
    let up_b = STATS[5].swap(0, Ordering::Relaxed);
    let rb = STATS[6].swap(0, Ordering::Relaxed);
    let rb_b = STATS[7].swap(0, Ordering::Relaxed);
    let served = STATS[8].swap(0, Ordering::Relaxed);
    let host = STATS[9].swap(0, Ordering::Relaxed);
    let evict = STATS[11].swap(0, Ordering::Relaxed);
    let miss = STATS[12].swap(0, Ordering::Relaxed);
    let catch_us = STATS[13].swap(0, Ordering::Relaxed);
    let submit_us = STATS[14].swap(0, Ordering::Relaxed);
    let upload_us = STATS[15].swap(0, Ordering::Relaxed);
    let regions = STATS[16].swap(0, Ordering::Relaxed);
    let fails = STATS[17].swap(0, Ordering::Relaxed);
    let mixed = STATS[18].swap(0, Ordering::Relaxed);
    let merged = STATS[19].swap(0, Ordering::Relaxed);
    let whole = STATS[20].swap(0, Ordering::Relaxed);
    let released = STATS[21].swap(0, Ordering::Relaxed);
    let held = STATS[1].load(Ordering::Relaxed) >> 20;
    let why: Vec<u64> = (23..29).map(|i| STATS[i].swap(0, Ordering::Relaxed)).collect();
    let foreign = STATS[29].swap(0, Ordering::Relaxed);
    let holes = STATS[30].swap(0, Ordering::Relaxed);
    let found = STATS[31].swap(0, Ordering::Relaxed);
    Some(format!(
        "title pages in video memory: {pages} pages, {held} MB, budget {budget} MB, {maps} tile mappings ({regions} regions) in {:.2} ms, uploaded {up} pages ({:.1} MB), read back {rb} pages ({:.1} MB), merged {merged} pages ({whole} whole, without a snapshot), {mixed} pages waited for (written by both sides), {served} ranges on the card, {host} ranges copied (refused: {} with a hole, {} over budget, {} size or tier, {} sent back, {} shader-written private, {} not watched; {foreign} for an unknown view, {holes} hole tiles, {found} private tiles found), {evict} evicted, {released} heaps released, {miss} mismatches, {fails} read-back failures, catch-up {:.2} ms, submit {:.2} ms, upload {:.2} ms (per frame)",
        map_us as f64 / frames / 1000.0,
        up_b as f64 / frames / (1024.0 * 1024.0),
        rb_b as f64 / frames / (1024.0 * 1024.0),
        why[0],
        why[1],
        why[2],
        why[3],
        why[4],
        why[5],
        catch_us as f64 / frames / 1000.0,
        submit_us as f64 / frames / 1000.0,
        upload_us as f64 / frames / 1000.0,
    ))
}

#[cfg(test)]
mod layer {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::core::s;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    struct Page {
        ptr: *mut u8,
    }

    impl Page {
        fn new() -> Self {
            let ptr = unsafe { VirtualAlloc(std::ptr::null(), TILE as usize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
            assert!(!ptr.is_null(), "a tile");
            Self { ptr: ptr.cast() }
        }

        fn addr(&self) -> u64 {
            self.ptr as u64
        }

        fn fill(&self, byte: u8) {
            unsafe { self.ptr.write_bytes(byte, TILE as usize) };
        }

        fn word(&self) -> u32 {
            unsafe { (self.ptr as *const u32).read_unaligned() }
        }
    }

    impl Drop for Page {
        fn drop(&mut self) {
            unsafe { VirtualFree(self.ptr.cast(), 0, MEM_RELEASE) };
        }
    }

    struct ClearEngine;
    impl Drop for ClearEngine {
        fn drop(&mut self) {
            let _ = ENGINE.lock().unwrap_or_else(|e| e.into_inner()).take();
            FAULTS_ARMED.store(false, Ordering::Relaxed);
            FAIL_READBACK.store(false, Ordering::Relaxed);
            FAIL_ARM.store(false, Ordering::Relaxed);
            ANY_GPU_DIRTY.store(false, Ordering::Relaxed);
            COPY_BROKEN.store(false, Ordering::Relaxed);
        }
    }

    /// A shader that stores `value` at byte `at` of the binding `id`.
    fn gpu_store(eng: &mut Engine, id: u64, at: u32, value: u32) {
        let resource = eng.binds.get(&id).unwrap().resource.clone();
        let _ = eng.alias_before(id, &resource, true);
        let source = format!(
            "#define RS \"UAV(u0)\"\nRWByteAddressBuffer d : register(u0);\n[RootSignature(RS)]\n[numthreads(1,1,1)]\nvoid main() {{ d.Store({at}, {value}); }}\n"
        );
        let (root, pso) = shader(&eng.device, &source);
        let (_alloc, list) = open_list(eng);
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(&resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, resource.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
        }
        execute(eng, &list);
        // The list, its allocator and its pipeline go when this returns:
        // the card must be done with them first.
        let done: ID3D12Fence = unsafe { eng.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("fence");
        unsafe { eng.queue.Signal(&done, 1) }.expect("signal");
        assert!(spin_fence(&done, 1));
    }

    struct Lazy;
    impl Lazy {
        fn on() -> Self {
            FORCE_LAZY.store(true, Ordering::Relaxed);
            Lazy
        }
    }
    impl Drop for Lazy {
        fn drop(&mut self) {
            FORCE_LAZY.store(false, Ordering::Relaxed);
        }
    }

    /// Catch-ups enough for an unused binding to pass the eviction slack.
    fn settle(eng: &mut Engine) -> Vec<u64> {
        let mut stale = Vec::new();
        for _ in 0..EVICT_SLACK + 2 {
            stale.extend(eng.catch_up(&BTreeSet::new()));
        }
        stale
    }

    fn word_at(page: &Page, at: usize) -> u32 {
        unsafe { (page.ptr.add(at) as *const u32).read_unaligned() }
    }

    fn warp() -> Engine {
        let (device, queue, fence) = unsafe {
            let adapter = crate::host::warp_adapter().expect("warp");
            let mut device: Option<ID3D12Device> = None;
            windows::Win32::Graphics::Direct3D12::D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                .expect("device");
            let device = device.expect("device");
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("queue");
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            (device, queue, fence)
        };
        Engine::open(device, queue, fence, None, configured_budget())
    }

    fn pump(eng: &mut Engine, signal: u64) {
        eng.reconcile_tiles();
        let mut ups = eng.upload_candidates(&BTreeSet::new());
        for up in &mut ups {
            fill_one(eng, up, None);
        }
        eng.finish_uploads(&ups, signal);
    }

    fn reached(eng: &Engine, value: u64) {
        unsafe { eng.queue.Signal(&eng.fence, value) }.expect("signal");
        assert!(spin_fence(&eng.fence, value), "fence");
    }

    fn open_list(eng: &Engine) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
        unsafe {
            let allocator = eng
                .device
                .CreateCommandAllocator::<ID3D12CommandAllocator>(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("allocator");
            let list: ID3D12GraphicsCommandList = eng
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .expect("list");
            (allocator, list)
        }
    }

    fn execute(eng: &Engine, list: &ID3D12GraphicsCommandList) {
        unsafe { list.Close() }.expect("close");
        let cmd = list.cast::<ID3D12CommandList>().expect("list");
        unsafe { eng.queue.ExecuteCommandLists(&[Some(cmd)]) };
    }

    fn shader(device: &ID3D12Device, source: &str) -> (ID3D12RootSignature, ID3D12PipelineState) {
        let mut code: Option<ID3DBlob> = None;
        unsafe {
            D3DCompile(source.as_ptr().cast(), source.len(), s!("vram"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None)
                .expect("compile");
            let code = code.expect("blob");
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root = device.CreateRootSignature(0, bytes).expect("root");
            let pso = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .expect("pso");
            (root, pso)
        }
    }

    fn readback_word(eng: &mut Engine, phys: Phys) -> u32 {
        assert!(eng.readback_phys(phys, false, true));
        let bytes = eng.lab.get(&phys).expect("lab");
        u32::from_le_bytes(bytes[0..4].try_into().unwrap())
    }

    #[test]
    fn alias_write_is_read_through_the_other_address() {
        let _lazy = Lazy::on();
        let mut eng = warp();
        let a = Page::new();
        let b = Page::new();
        a.fill(0x11);
        b.fill(0x11);
        eng.note_map(a.addr() as usize, TILE as usize, 7, 0);
        eng.note_map(b.addr() as usize, TILE as usize, 7, 0);
        assert!(eng.serve(1, a.addr(), TILE, TILE, true, true));
        assert!(eng.serve(2, b.addr(), TILE, TILE, true, false));
        pump(&mut eng, 1);
        let left = eng.binds.get(&1).unwrap().resource.clone();
        let right = eng.binds.get(&2).unwrap().resource.clone();
        let mut seen: Option<ID3D12Resource> = None;
        unsafe {
            eng.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(256, true),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut seen,
                )
                .expect("output");
        }
        let seen = seen.expect("output");
        let _ = eng.alias_before(1, &left, true);
        let store = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer d : register(u0);\n[RootSignature(RS)]\n[numthreads(1,1,1)]\nvoid main() { d.Store(0, 0x22222222); }\n";
        let load = "#define RS \"UAV(u0), UAV(u1)\"\nRWByteAddressBuffer d : register(u0);\nRWByteAddressBuffer o : register(u1);\n[RootSignature(RS)]\n[numthreads(1,1,1)]\nvoid main() { o.Store(0, d.Load(0)); }\n";
        let (root_s, pso_s) = shader(&eng.device, store);
        let (root_l, pso_l) = shader(&eng.device, load);
        let (_alloc, list) = open_list(&eng);
        unsafe {
            list.ResourceBarrier(&[
                crate::host::transition(&left, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                crate::host::transition(&seen, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            list.SetComputeRootSignature(&root_s);
            list.SetPipelineState(&pso_s);
            list.SetComputeRootUnorderedAccessView(0, left.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            let prior = eng.alias_before(2, &right, false);
            let mut bars = vec![crate::host::uav_barrier_on(&left)];
            if let Some(prior) = prior.as_ref() {
                bars.push(aliasing_barrier(prior, &right));
            }
            bars.push(crate::host::transition(&right, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            list.ResourceBarrier(&bars);
            list.SetComputeRootSignature(&root_l);
            list.SetPipelineState(&pso_l);
            list.SetComputeRootUnorderedAccessView(0, right.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, seen.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
        }
        execute(&eng, &list);
        let out = {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let mut resource: Option<ID3D12Resource> = None;
            unsafe {
                eng.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(TILE, false), D3D12_RESOURCE_STATE_COPY_DEST, None, &mut resource)
                    .expect("readback");
            }
            resource.expect("readback")
        };
        let (_alloc2, copy) = open_list(&eng);
        unsafe {
            copy.ResourceBarrier(&[
                crate::host::uav_barrier_on(&seen),
                crate::host::transition(&seen, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            copy.CopyBufferRegion(&out, 0, &seen, 0, 4);
            copy.Close().expect("close");
            let cmd = copy.cast::<ID3D12CommandList>().expect("list");
            eng.queue.ExecuteCommandLists(&[Some(cmd)]);
        }
        reached(&eng, 1);
        let mut ptr = std::ptr::null_mut();
        unsafe {
            out.Map(0, None, Some(&mut ptr)).expect("map");
            let word = (ptr as *const u32).read_unaligned();
            out.Unmap(0, None);
            assert_eq!(word, 0x22222222, "the other address sees the write");
        }
        let stale = eng.catch_up(&BTreeSet::new());
        assert!(stale.is_empty());
        assert!(eng.serve_fault(a.addr() as usize, false));
        assert_eq!(a.word(), 0x22222222);
        assert_eq!(b.word(), 0x22222222);
    }

    #[test]
    fn cpu_write_between_submissions_is_uploaded() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.note_map(page.addr() as usize, TILE as usize, 3, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, false));
        pump(&mut eng, 1);
        let phys = eng.pages.get(&page.addr()).copied().unwrap();
        assert_eq!(readback_word(&mut eng, phys), 0x11111111);
        page.fill(0x22);
        eng.cpu_dirty.insert(phys);
        pump(&mut eng, 2);
        assert_eq!(readback_word(&mut eng, phys), 0x22222222);
    }

    #[test]
    fn gpu_write_is_read_back_on_the_fault() {
        let _lazy = Lazy::on();
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.note_map(page.addr() as usize, TILE as usize, 4, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, true));
        pump(&mut eng, 1);
        let resource = eng.binds.get(&1).unwrap().resource.clone();
        let _ = eng.alias_before(1, &resource, true);
        let source = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer d : register(u0);\n[RootSignature(RS)]\n[numthreads(1,1,1)]\nvoid main() { d.Store(0, 0x33333333); }\n";
        let (root, pso) = shader(&eng.device, source);
        let (_alloc, list) = open_list(&eng);
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(&resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, resource.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
        }
        execute(&eng, &list);
        reached(&eng, 1);
        let stale = eng.catch_up(&BTreeSet::new());
        assert!(stale.is_empty());
        assert!(eng.guarded.contains_key(&page.addr()));
        let mut old = 0u32;
        let protected = unsafe { windows_sys::Win32::System::Memory::VirtualProtect(page.ptr.cast(), TILE as usize, PAGE_NOACCESS, &mut old) };
        assert_ne!(protected, 0);
        assert!(eng.serve_fault(page.addr() as usize, false));
        assert_eq!(page.word(), 0x33333333);
        assert!(!eng.guarded.contains_key(&page.addr()));
    }

    #[test]
    fn remap_while_a_list_is_in_flight_keeps_the_old_page() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.note_map(page.addr() as usize, TILE as usize, 5, 0);
        let other = Page::new();
        other.fill(0x22);
        eng.note_map(other.addr() as usize, TILE as usize, 5, TILE);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, false));
        assert!(eng.serve(2, other.addr(), TILE, TILE, true, false));
        pump(&mut eng, 1);
        let resource = eng.binds.get(&1).unwrap().resource.clone();
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut first: Option<ID3D12Resource> = None;
        let mut second: Option<ID3D12Resource> = None;
        unsafe {
            eng.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(256, false), D3D12_RESOURCE_STATE_COPY_DEST, None, &mut first).expect("out");
            eng.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(256, false), D3D12_RESOURCE_STATE_COPY_DEST, None, &mut second).expect("out");
        }
        let first = first.unwrap();
        let second = second.unwrap();
        let (_a, early) = open_list(&eng);
        unsafe {
            early.ResourceBarrier(&[crate::host::transition(&resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            early.CopyBufferRegion(&first, 0, &resource, 0, 4);
        }
        execute(&eng, &early);
        eng.note_unmap(page.addr() as usize, TILE as usize);
        eng.note_map(page.addr() as usize, TILE as usize, 5, TILE);
        eng.reconcile_tiles();
        let (_b, late) = open_list(&eng);
        unsafe { late.CopyBufferRegion(&second, 0, &resource, 0, 4); }
        execute(&eng, &late);
        reached(&eng, 2);
        let word = |buf: &ID3D12Resource| {
            let mut ptr = std::ptr::null_mut();
            unsafe {
                buf.Map(0, None, Some(&mut ptr)).expect("map");
                let w = (ptr as *const u32).read_unaligned();
                buf.Unmap(0, None);
                w
            }
        };
        assert_eq!(word(&first), 0x11111111, "the list already queued sees the old tile");
        assert_eq!(word(&second), 0x22222222, "the list after the mapping sees the new tile");
    }

    #[test]
    fn unmapped_tiles_read_as_zero() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0xAB);
        eng.note_map(page.addr() as usize, TILE as usize, 6, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, false));
        pump(&mut eng, 1);
        eng.note_unmap(page.addr() as usize, TILE as usize);
        eng.reconcile_tiles();
        let resource = eng.binds.get(&1).unwrap().resource.clone();
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut out: Option<ID3D12Resource> = None;
        unsafe {
            eng.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(256, false), D3D12_RESOURCE_STATE_COPY_DEST, None, &mut out).expect("out");
        }
        let out = out.unwrap();
        let (_a, list) = open_list(&eng);
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(&resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&out, 0, &resource, 0, 4);
        }
        execute(&eng, &list);
        reached(&eng, 2);
        let mut ptr = std::ptr::null_mut();
        unsafe {
            out.Map(0, None, Some(&mut ptr)).expect("map");
            let word = (ptr as *const u32).read_unaligned();
            out.Unmap(0, None);
            assert_eq!(word, 0);
        }
    }

    #[test]
    fn budget_evicts_a_finished_binding() {
        let mut eng = warp();
        eng.configured = TILE;
        eng.budget = TILE;
        let page = Page::new();
        page.fill(1);
        eng.note_map(page.addr() as usize, TILE as usize, 8, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, false));
        let other = Page::new();
        eng.note_map(other.addr() as usize, TILE as usize, 8, TILE);
        assert!(!eng.serve(2, other.addr(), TILE, TILE, true, false), "no room while recording");
        pump(&mut eng, 1);
        reached(&eng, 1);
        assert!(eng.catch_up(&BTreeSet::new()).is_empty());
        eng.configured = 0;
        eng.budget = 0;
        let stale = settle(&mut eng);
        assert_eq!(stale, vec![page.addr()]);
        assert!(eng.binds.is_empty());
        assert!(eng.tiles.is_empty());
    }

    #[test]
    fn later_in_queue_order_wins() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.note_map(page.addr() as usize, TILE as usize, 9, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, true));
        pump(&mut eng, 1);
        let resource = eng.binds.get(&1).unwrap().resource.clone();
        let _ = eng.alias_before(1, &resource, true);
        let source = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer d : register(u0);\n[RootSignature(RS)]\n[numthreads(1,1,1)]\nvoid main() { d.Store(0, 0x44444444); }\n";
        let (root, pso) = shader(&eng.device, source);
        let (_a, list) = open_list(&eng);
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(&resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, resource.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
        }
        execute(&eng, &list);
        reached(&eng, 1);
        let phys = eng.pages.get(&page.addr()).copied().unwrap();
        assert_eq!(readback_word(&mut eng, phys), 0x44444444, "the shader runs after the upload");
        page.fill(0x55);
        eng.cpu_dirty.insert(phys);
        eng.gpu_dirty.insert(phys, 1);
        pump(&mut eng, 2);
        assert_eq!(readback_word(&mut eng, phys), 0x44444444, "a gpu-dirty tile is not overwritten");
        eng.gpu_dirty.remove(&phys);
        eng.cpu_dirty.insert(phys);
        pump(&mut eng, 3);
        assert_eq!(readback_word(&mut eng, phys), 0x55555555, "the cpu store after the read-back wins");
    }

    #[test]
    fn readback_failure_leaves_the_page_writable() {
        let _clear = ClearEngine;
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x66);
        eng.note_map(page.addr() as usize, TILE as usize, 10, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, true));
        pump(&mut eng, 1);
        reached(&eng, 1);
        let phys = eng.pages.get(&page.addr()).copied().unwrap();
        assert!(eng.readback_phys(phys, true, true));
        page.fill(0x77);
        eng.guarded.insert(page.addr(), PAGE_READWRITE);
        eng.gpu_dirty.insert(phys, 1);
        FAULTS_ARMED.store(true, Ordering::Relaxed);
        FAIL_READBACK.store(true, Ordering::Relaxed);
        *ENGINE.lock().unwrap_or_else(|e| e.into_inner()) = Some(eng);
        assert!(on_fault(page.addr() as usize, false));
        assert_eq!(page.word(), 0x77777777, "a failed read-back does not publish the previous page");
        let held = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
        let eng = held.as_ref().unwrap();
        assert!(eng.gpu_dirty.contains_key(&phys));
        assert!(!eng.guarded.contains_key(&page.addr()));
    }

    #[test]
    fn unmap_at_the_top_of_the_address_space_returns() {
        let mut eng = warp();
        let page = Page::new();
        eng.note_map(page.addr() as usize, TILE as usize, 11, 0);
        eng.note_unmap(usize::MAX - 16, usize::MAX);
        assert!(eng.pages.contains_key(&page.addr()), "a remap at the top of the address space leaves other pages");
        eng.note_unmap(0, usize::MAX);
        assert!(eng.pages.is_empty());
    }

    #[test]
    fn two_faults_at_once_each_see_their_page() {
        let _clear = ClearEngine;
        let mut eng = warp();
        let a = Page::new();
        let b = Page::new();
        a.fill(0x11);
        b.fill(0x22);
        eng.note_map(a.addr() as usize, TILE as usize, 12, 0);
        eng.note_map(b.addr() as usize, TILE as usize, 12, TILE);
        assert!(eng.serve(1, a.addr(), TILE, TILE, true, true));
        assert!(eng.serve(2, b.addr(), TILE, TILE, true, true));
        pump(&mut eng, 1);
        reached(&eng, 1);
        let pa = eng.pages.get(&a.addr()).copied().unwrap();
        let pb = eng.pages.get(&b.addr()).copied().unwrap();
        eng.guarded.insert(a.addr(), PAGE_READWRITE);
        eng.guarded.insert(b.addr(), PAGE_READWRITE);
        eng.gpu_dirty.insert(pa, 1);
        eng.gpu_dirty.insert(pb, 1);
        FAULTS_ARMED.store(true, Ordering::Relaxed);
        *ENGINE.lock().unwrap_or_else(|e| e.into_inner()) = Some(eng);
        let aa = a.addr() as usize;
        let bb = b.addr() as usize;
        let left = std::thread::spawn(move || on_fault(aa, false));
        let right = std::thread::spawn(move || on_fault(bb, false));
        assert!(left.join().unwrap());
        assert!(right.join().unwrap());
        assert_eq!(a.word(), 0x11111111);
        assert_eq!(b.word(), 0x22222222);
    }

    #[test]
    fn pending_write_marks_only_the_written_page() {
        let ptr = unsafe { VirtualAlloc(std::ptr::null(), TILE as usize * 2, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!ptr.is_null());
        let mut eng = warp();
        eng.note_map(ptr as usize, TILE as usize * 2, 13, 0);
        unsafe { std::ptr::write_bytes(ptr, 0x11, TILE as usize * 2) };
        assert!(eng.serve(1, ptr as u64, TILE * 2, TILE * 2, true, false));
        eng.mark_pending(ptr as u64, TILE);
        pump(&mut eng, 1);
        let first = eng.pages.get(&(ptr as u64)).copied().unwrap();
        let second = eng.pages.get(&(ptr as u64 + TILE)).copied().unwrap();
        assert!(eng.gpu_dirty.contains_key(&first));
        assert!(!eng.gpu_dirty.contains_key(&second));
        unsafe { VirtualFree(ptr, 0, MEM_RELEASE) };
    }

    #[test]
    fn unaligned_serves_alias_one_page() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x44);
        eng.note_map(page.addr() as usize, TILE as usize, 14, 0);
        let start = page.addr() + 32;
        assert!(eng.serve(1, start, 64, 64, true, false));
        assert!(eng.serve(2, start + 16, 64, 64, true, false));
        let left = eng.binds.get(&1).unwrap().resource.clone();
        let right = eng.binds.get(&2).unwrap().resource.clone();
        assert_eq!(eng.binds.get(&1).unwrap().in_tile, 32);
        assert_eq!(eng.binds.get(&1).unwrap().gpu, unsafe { left.GetGPUVirtualAddress() } + 32);
        let _ = eng.alias_before(1, &left, true);
        let prior = eng.alias_before(2, &right, false);
        assert!(prior.is_some(), "two unaligned bindings of one page alias");
    }

    #[test]
    fn unaligned_shadow_is_read_by_a_shader() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0);
        unsafe { (page.ptr.add(32) as *mut u32).write(0xABCDEF01) };
        eng.note_map(page.addr() as usize, TILE as usize, 15, 0);
        assert!(eng.serve(1, page.addr() + 32, 64, 64, true, false));
        pump(&mut eng, 1);
        let resource = eng.binds.get(&1).unwrap().resource.clone();
        let source = "#define RS \"UAV(u0), UAV(u1)\"\nRWByteAddressBuffer d : register(u0);\nRWByteAddressBuffer o : register(u1);\n[RootSignature(RS)]\n[numthreads(1,1,1)]\nvoid main() { o.Store(0, d.Load(32)); }\n";
        let (root, pso) = shader(&eng.device, source);
        let mut seen: Option<ID3D12Resource> = None;
        unsafe {
            eng.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(256, true),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut seen,
                )
                .expect("out");
        }
        let seen = seen.unwrap();
        let (_a, list) = open_list(&eng);
        unsafe {
            list.ResourceBarrier(&[
                crate::host::transition(&resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                crate::host::transition(&seen, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, resource.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, seen.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
        }
        execute(&eng, &list);
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut out: Option<ID3D12Resource> = None;
        unsafe {
            eng.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(256, false), D3D12_RESOURCE_STATE_COPY_DEST, None, &mut out).expect("out");
        }
        let out = out.unwrap();
        let (_b, copy) = open_list(&eng);
        unsafe {
            copy.ResourceBarrier(&[
                crate::host::uav_barrier_on(&seen),
                crate::host::transition(&seen, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            copy.CopyBufferRegion(&out, 0, &seen, 0, 4);
        }
        execute(&eng, &copy);
        reached(&eng, 1);
        let mut ptr = std::ptr::null_mut();
        unsafe {
            out.Map(0, None, Some(&mut ptr)).expect("map");
            let word = (ptr as *const u32).read_unaligned();
            out.Unmap(0, None);
            assert_eq!(word, 0xABCDEF01);
        }
    }

    #[test]
    fn section_id_not_the_handle_keeps_a_reused_value() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.remember_handle(1, 42);
        eng.note_map(page.addr() as usize, TILE as usize, 1, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, false));
        pump(&mut eng, 1);
        eng.note_section_freed(1);
        let other = Page::new();
        other.fill(0x22);
        eng.remember_handle(2, 42);
        eng.note_map(other.addr() as usize, TILE as usize, 2, 0);
        assert!(eng.serve(2, other.addr(), TILE, TILE, true, false));
        pump(&mut eng, 2);
        let phys = eng.pages.get(&other.addr()).copied().unwrap();
        assert_eq!(phys.section, 2);
        assert_eq!(readback_word(&mut eng, phys), 0x22222222);
    }

    #[test]
    fn dropped_binding_reads_a_gpu_dirty_page_back() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.note_map(page.addr() as usize, TILE as usize, 16, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, true));
        pump(&mut eng, 1);
        let resource = eng.binds.get(&1).unwrap().resource.clone();
        let _ = eng.alias_before(1, &resource, true);
        let source = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer d : register(u0);\n[RootSignature(RS)]\n[numthreads(1,1,1)]\nvoid main() { d.Store(0, 0x99999999); }\n";
        let (root, pso) = shader(&eng.device, source);
        let (_a, list) = open_list(&eng);
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(&resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, resource.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
        }
        execute(&eng, &list);
        reached(&eng, 1);
        let before = eng.bind_gen;
        eng.drop_bind(1);
        assert!(eng.bind_gen > before);
        assert!(!eng.tiles.is_empty(), "a GPU-dirty page keeps its tile until it is merged");
        let _ = eng.catch_up(&BTreeSet::new());
        assert_eq!(page.word(), 0x99999999);
        assert!(eng.tiles.is_empty());
    }

    #[test]
    fn eviction_cache_stores_the_host_gpu() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(1);
        eng.note_map(page.addr() as usize, TILE as usize, 17, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, false));
        pump(&mut eng, 1);
        reached(&eng, 1);
        let reserved = eng.binds.get(&1).unwrap().gpu;
        let before = eng.bind_gen;
        assert!(eng.catch_up(&BTreeSet::new()).is_empty());
        eng.configured = 0;
        eng.budget = 0;
        let _ = settle(&mut eng);
        assert!(eng.binds.is_empty());
        assert!(eng.bind_gen > before);
        let mut cached = before;
        let mut gpu = reserved;
        let host_gpu = 0x1111_u64;
        apply_gen(&mut cached, eng.bind_gen, || gpu = host_gpu);
        assert_eq!(gpu, host_gpu);
        assert_eq!(cached, eng.bind_gen);
        let mut off = 0u64;
        if bind_generation() == 0 {
            sync_binding(&mut off, || panic!("the switch is off"));
            assert_eq!(off, 0);
        } else {
            sync_binding(&mut off, || {});
            assert_eq!(off, bind_generation());
        }
    }

    #[test]
    fn a_small_budget_dip_does_not_evict_and_a_heap_does() {
        let mut eng = warp();
        eng.configured = u64::MAX / 4;
        let bytes = 2048u64 * TILE;
        let ptr = unsafe { VirtualAlloc(std::ptr::null(), bytes as usize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!ptr.is_null());
        unsafe { std::ptr::write_bytes(ptr, 1, 64) };
        eng.note_map(ptr as usize, bytes as usize, 18, 0);
        assert!(eng.serve(1, ptr as u64, bytes, bytes, true, false));
        pump(&mut eng, 1);
        reached(&eng, 1);
        assert!(eng.catch_up(&BTreeSet::new()).is_empty());
        let held = eng.heaps.iter().flatten().count() as u64 * HEAP_BYTES;
        assert_eq!(held, bytes);
        eng.fake_budget = Some((HEADROOM - (1 << 20), 0));
        assert!(eng.catch_up(&BTreeSet::new()).is_empty());
        assert!(eng.binds.contains_key(&1));
        eng.fake_budget = Some((HEADROOM - HEAP_BYTES, 0));
        let stale = settle(&mut eng);
        assert_eq!(stale, vec![ptr as u64]);
        assert!(eng.binds.is_empty());
        unsafe { VirtualFree(ptr, 0, MEM_RELEASE) };
    }

    #[test]
    fn failed_arm_reads_the_page_back() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.note_map(page.addr() as usize, TILE as usize, 19, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, true));
        pump(&mut eng, 1);
        let resource = eng.binds.get(&1).unwrap().resource.clone();
        let _ = eng.alias_before(1, &resource, true);
        let source = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer d : register(u0);\n[RootSignature(RS)]\n[numthreads(1,1,1)]\nvoid main() { d.Store(0, 0x12121212); }\n";
        let (root, pso) = shader(&eng.device, source);
        let (_a, list) = open_list(&eng);
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(&resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, resource.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
        }
        execute(&eng, &list);
        reached(&eng, 1);
        page.fill(0);
        FAIL_ARM.store(true, Ordering::Relaxed);
        assert!(eng.catch_up(&BTreeSet::new()).is_empty());
        FAIL_ARM.store(false, Ordering::Relaxed);
        assert_eq!(page.word(), 0x12121212);
        assert!(!eng.gpu_dirty.contains_key(&eng.pages.get(&page.addr()).copied().unwrap()));
    }

    #[test]
    fn texture_span_sees_a_gpu_write() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.note_map(page.addr() as usize, TILE as usize, 20, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, true));
        pump(&mut eng, 1);
        let resource = eng.binds.get(&1).unwrap().resource.clone();
        let _ = eng.alias_before(1, &resource, true);
        let source = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer d : register(u0);\n[RootSignature(RS)]\n[numthreads(1,1,1)]\nvoid main() { d.Store(0, 0x34343434); }\n";
        let (root, pso) = shader(&eng.device, source);
        let (_a, list) = open_list(&eng);
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(
                &resource,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, resource.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
        }
        execute(&eng, &list);
        reached(&eng, 1);
        page.fill(0);
        crate::texture::note_span(1, page.addr() as usize, TILE as usize);
        assert!(eng.catch_up(&BTreeSet::new()).is_empty());
        assert_eq!(page.word(), 0x34343434);
        crate::texture::note_span(1, 0, 0);
        assert!(!eng.gpu_dirty.contains_key(&eng.pages.get(&page.addr()).copied().unwrap()));
    }

    #[test]
    fn unmap_writes_the_gpu_word_into_the_section() {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE,
            UnmapViewOfFile,
        };
        let handle = unsafe {
            CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, TILE as u32, std::ptr::null())
        };
        assert!(!handle.is_null());
        let view_a = unsafe { MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, TILE as usize).Value as usize };
        assert_ne!(view_a, 0);
        assert!(view_a.is_multiple_of(TILE as usize));
        let section = 21usize;
        crate::inplace::title_memory_section(handle as usize, TILE, true);
        let mut eng = warp();
        eng.remember_handle(section, handle as usize);
        unsafe { std::ptr::write_bytes(view_a as *mut u8, 0x11, TILE as usize) };
        eng.note_map(view_a, TILE as usize, section, 0);
        assert!(eng.serve(1, view_a as u64, TILE, TILE, true, true));
        pump(&mut eng, 1);
        let resource = eng.binds.get(&1).unwrap().resource.clone();
        let _ = eng.alias_before(1, &resource, true);
        let source = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer d : register(u0);\n[RootSignature(RS)]\n[numthreads(1,1,1)]\nvoid main() { d.Store(0, 0x56565656); }\n";
        let (root, pso) = shader(&eng.device, source);
        let (_a, list) = open_list(&eng);
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(
                &resource,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, resource.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
        }
        execute(&eng, &list);
        reached(&eng, 1);
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view_a as *mut _ });
        }
        eng.note_unmap(view_a, TILE as usize);
        let _ = eng.catch_up(&BTreeSet::new());
        let view_b = unsafe { MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, TILE as usize).Value as usize };
        assert_ne!(view_b, 0);
        let word = unsafe { (view_b as *const u32).read_unaligned() };
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view_b as *mut _ });
        }
        crate::inplace::forget_title_section(handle as usize);
        unsafe { CloseHandle(handle) };
        assert_eq!(word, 0x56565656);
    }

    #[test]
    fn changed_runs_are_byte_exact() {
        let before = vec![0u8; 64];
        let mut now = before.clone();
        now[3] = 1;
        now[4] = 2;
        now[40] = 9;
        assert_eq!(changed_runs(&now, &before), vec![(3, 2), (40, 1)]);
        assert!(changed_runs(&before, &before).is_empty());
    }

    #[test]
    fn cpu_and_gpu_bytes_of_one_page_both_survive() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.note_map(page.addr() as usize, TILE as usize, 30, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, true));
        pump(&mut eng, 1);
        let phys = eng.pages.get(&page.addr()).copied().unwrap();
        assert!(eng.snaps.contains_key(&phys), "a snapshot before the write");
        gpu_store(&mut eng, 1, 0, 0x77777777);
        // While the submission runs, the CPU stores into another part of the page.
        unsafe { (page.ptr.add(4096) as *mut u32).write_unaligned(0x55555555) };
        reached(&eng, 1);
        let newer: BTreeSet<Phys> = [phys].into_iter().collect();
        let _ = eng.catch_up(&newer);
        assert_eq!(word_at(&page, 0), 0x77777777, "the card's bytes");
        assert_eq!(word_at(&page, 4096), 0x55555555, "the CPU's bytes");
        assert_eq!(word_at(&page, 8192), 0x11111111, "untouched bytes");
        assert!(!eng.gpu_dirty.contains_key(&phys));
        assert!(eng.cpu_dirty.contains(&phys), "the merged page goes up again");
        assert!(eng.snaps.is_empty());
        pump(&mut eng, 2);
        assert!(eng.readback_phys(phys, false, true));
        let tile = eng.lab.get(&phys).unwrap();
        assert_eq!(u32::from_le_bytes(tile[0..4].try_into().unwrap()), 0x77777777);
        assert_eq!(u32::from_le_bytes(tile[4096..4100].try_into().unwrap()), 0x55555555);
    }

    #[test]
    fn a_page_still_being_written_is_left_alone() {
        let _clear = ClearEngine;
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.note_map(page.addr() as usize, TILE as usize, 31, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, false));
        pump(&mut eng, 1);
        reached(&eng, 1);
        let phys = eng.pages.get(&page.addr()).copied().unwrap();
        eng.gpu_dirty.insert(phys, 50);
        eng.sync_dirty_flag();
        let began = Instant::now();
        eng.ensure_cpu_range(page.addr() as usize, 4);
        assert!(began.elapsed().as_millis() < 1000, "no wait on an open fence");
        assert!(eng.gpu_dirty.contains_key(&phys));
        assert_eq!(page.word(), 0x11111111);
    }

    #[test]
    fn a_completed_page_is_merged_for_a_host_reader() {
        let _clear = ClearEngine;
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.note_map(page.addr() as usize, TILE as usize, 32, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, true));
        pump(&mut eng, 1);
        gpu_store(&mut eng, 1, 8, 0x2468ACE0);
        reached(&eng, 1);
        eng.sync_dirty_flag();
        eng.ensure_cpu_range(page.addr() as usize, 16);
        assert_eq!(word_at(&page, 8), 0x2468ACE0);
        assert_eq!(word_at(&page, 0), 0x11111111);
    }

    #[test]
    fn a_page_both_sides_wrote_goes_back_to_host_copies() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(0x11);
        eng.note_map(page.addr() as usize, TILE as usize, 33, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, true));
        pump(&mut eng, 1);
        gpu_store(&mut eng, 1, 0, 0x13579BDF);
        unsafe { (page.ptr.add(256) as *mut u32).write_unaligned(0x66666666) };
        let phys = eng.pages.get(&page.addr()).copied().unwrap();
        eng.cpu_dirty.insert(phys);
        let used: BTreeSet<u64> = [1].into_iter().collect();
        let (pages, writer_at) = eng.find_mixed(&used, &HashMap::new()).expect("mixed");
        assert_eq!(pages, vec![phys]);
        assert_eq!(writer_at, 1);
        reached(&eng, 1);
        assert_eq!(eng.merge_pages(&pages, crate::watch::asking_stamp()), 1);
        eng.settle_mixed(&pages, &used);
        assert_eq!(word_at(&page, 0), 0x13579BDF);
        assert_eq!(word_at(&page, 256), 0x66666666);
        pump(&mut eng, 2);
        assert!(eng.readback_phys(phys, false, true));
        let tile = eng.lab.get(&phys).unwrap();
        assert_eq!(u32::from_le_bytes(tile[256..260].try_into().unwrap()), 0x66666666, "the merged page went up");
        reached(&eng, 2);
        assert!(!eng.serve(1, page.addr(), TILE, TILE, true, false), "no longer served");
        let stale = settle(&mut eng);
        assert_eq!(stale, vec![page.addr()]);
        assert!(eng.binds.is_empty());
        assert!(!eng.serve(1, page.addr(), TILE, TILE, true, false), "not adopted again");
    }

    #[test]
    fn a_map_over_a_guarded_address_forgets_the_guard() {
        let mut eng = warp();
        let page = Page::new();
        eng.note_map(page.addr() as usize, TILE as usize, 34, 0);
        assert!(eng.arm(page.addr()));
        eng.note_map(page.addr() as usize, TILE as usize, 34, TILE);
        assert!(!eng.guarded.contains_key(&page.addr()));
        let mut old = 0u32;
        unsafe { windows_sys::Win32::System::Memory::VirtualProtect(page.ptr.cast(), TILE as usize, PAGE_READWRITE, &mut old) };
        FAULTS_ARMED.store(false, Ordering::Relaxed);
    }

    #[test]
    fn an_empty_heap_is_released_over_budget() {
        let mut eng = warp();
        let page = Page::new();
        page.fill(1);
        eng.note_map(page.addr() as usize, TILE as usize, 35, 0);
        assert!(eng.serve(1, page.addr(), TILE, TILE, true, false));
        pump(&mut eng, 1);
        reached(&eng, 1);
        assert!(eng.catch_up(&BTreeSet::new()).is_empty());
        assert_eq!(eng.heaps.iter().flatten().count(), 1);
        eng.configured = 0;
        eng.budget = 0;
        let _ = settle(&mut eng);
        assert!(eng.binds.is_empty());
        assert_eq!(eng.heaps.iter().flatten().count(), 0);
        // Kept until the queue passes it (it may already have, by now).
        assert!(eng.dying.len() <= 1);
        if let Some(&(_, value)) = eng.dying.first() {
            assert!(spin_fence(eng.upload_fence.as_ref().unwrap(), value));
        }
        eng.retire_dying();
        assert!(eng.dying.is_empty());
    }

    #[test]
    fn private_memory_is_served_for_reading_and_sent_back_when_written() {
        let mut eng = warp();
        let ptr = unsafe { VirtualAlloc(std::ptr::null(), TILE as usize * 2, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!ptr.is_null());
        unsafe { std::ptr::write_bytes(ptr, 0x5A, TILE as usize * 2) };
        // A range that starts and ends inside tiles registers only whole tiles.
        eng.note_private(ptr as usize + 16, TILE as usize * 2 - 32);
        assert!(eng.pages.is_empty());
        eng.note_private(ptr as usize, TILE as usize * 2);
        assert_eq!(eng.pages.len(), 2);
        let phys = eng.pages.get(&(ptr as u64)).copied().unwrap();
        assert_eq!(phys, Phys { section: PRIVATE, offset: ptr as u64 });
        assert!(eng.span_private(ptr as u64, TILE * 2));
        assert!(eng.serve(1, ptr as u64, TILE * 2, TILE * 2, true, false));
        assert!(eng.binds.get(&1).unwrap().private);
        pump(&mut eng, 1);
        assert_eq!(readback_word(&mut eng, phys), 0x5A5A5A5A);
        // Committed again: the bytes may be new, so they go up again.
        eng.note_private(ptr as usize, TILE as usize);
        assert!(eng.cpu_dirty.contains(&phys));
        eng.demote(1);
        assert!(!eng.serve(1, ptr as u64, TILE * 2, TILE * 2, true, false));
        unsafe { VirtualFree(ptr, 0, MEM_RELEASE) };
    }

    #[test]
    fn copy_tokens_only_grow() {
        let mut eng = warp();
        let a = Page::new();
        let b = Page::new();
        a.fill(0x11);
        b.fill(0x22);
        eng.note_map(a.addr() as usize, TILE as usize, 36, 0);
        eng.note_map(b.addr() as usize, TILE as usize, 36, TILE);
        assert!(eng.serve(1, a.addr(), TILE, TILE, true, false));
        assert!(eng.serve(2, b.addr(), TILE, TILE, true, false));
        pump(&mut eng, 1);
        reached(&eng, 1);
        let pa = eng.pages.get(&a.addr()).copied().unwrap();
        let pb = eng.pages.get(&b.addr()).copied().unwrap();
        let fence = eng.copy_fence.clone().unwrap();
        let mut last = unsafe { fence.GetCompletedValue() };
        for phys in [pa, pb, pa, pb] {
            assert!(eng.readback_phys(phys, false, true));
            let now = unsafe { fence.GetCompletedValue() };
            assert!(now > last);
            last = now;
        }
    }
}
// A measuring rig run by hand, not by the game.
#[allow(dead_code)]
mod probe {
    use std::time::Instant;

    use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::Interface;

    use crate::host::warp_adapter;

    const TILE: u64 = 64 << 10;
    /// A file whose presence says a game run holds the card
    /// (`VICTORY_PROBE_CARD_LOCK`; none: the card is free).
    fn card_lock() -> String {
        std::env::var("VICTORY_PROBE_CARD_LOCK").unwrap_or_default()
    }

    struct Rig {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        fence: ID3D12Fence,
        event: HANDLE,
        submitted: u64,
    }

    impl Rig {
        fn open(card: bool) -> windows::core::Result<Self> {
            // SAFETY: plain device, queue and fence creation.
            unsafe {
                let mut device: Option<ID3D12Device> = None;
                if card {
                    D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
                } else {
                    let adapter = warp_adapter()?;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
                }
                let device = device.ok_or_else(windows::core::Error::empty)?;
                let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })?;
                let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                let event = CreateEventW(None, false, false, None)?;
                Ok(Self {
                    device,
                    queue,
                    fence,
                    event,
                    submitted: 0,
                })
            }
        }

        fn wait(&mut self) -> bool {
            self.submitted += 1;
            let value = self.submitted;
            // SAFETY: our queue, fence and event.
            let signaled = unsafe { self.queue.Signal(&self.fence, value) };
            if signaled.is_err() {
                return false;
            }
            let armed = unsafe { self.fence.SetEventOnCompletion(value, self.event) };
            if armed.is_err() {
                return false;
            }
            let waited = unsafe { WaitForSingleObject(self.event, 20_000) };
            waited == WAIT_OBJECT_0
        }
    }

    fn ask<T: Default>(device: &ID3D12Device, feature: D3D12_FEATURE) -> Option<T> {
        let mut data = T::default();
        // SAFETY: `data` is the struct this feature writes, and lives for the call.
        let result = unsafe {
            device.CheckFeatureSupport(feature, (&raw mut data).cast(), size_of::<T>() as u32)
        };
        result.is_ok().then_some(data)
    }

    fn buffer_desc(bytes: u64, unordered: bool) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if unordered {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
        }
    }

    fn buffer_heap_flags() -> D3D12_HEAP_FLAGS {
        D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES
    }

    /// `count` one-tile regions, resource tile `scatter[i]` onto heap tile `i`.
    fn time_mappings(rig: &mut Rig, count: u32) -> Option<(u128, u128)> {
        let bytes = u64::from(count) * TILE;
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: bytes,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: buffer_heap_flags(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: a buffer-only default heap of `count` tiles.
        if unsafe { rig.device.CreateHeap(&raw const heap_desc, &raw mut heap) }.is_err() {
            eprintln!("probe: CreateHeap of {count} buffer tiles failed");
            return None;
        }
        let heap = heap?;
        let desc = buffer_desc(bytes, true);
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: a reserved buffer of `count` tiles. No clear value for a buffer.
        if unsafe {
            rig.device.CreateReservedResource(
                &raw const desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &raw mut resource,
            )
        }
        .is_err()
        {
            eprintln!("probe: CreateReservedResource of {count} tiles failed");
            return None;
        }
        let resource = resource?;
        let mut coords = Vec::with_capacity(count as usize);
        let mut sizes = Vec::with_capacity(count as usize);
        let mut flags = Vec::with_capacity(count as usize);
        let mut starts = Vec::with_capacity(count as usize);
        let mut counts = Vec::with_capacity(count as usize);
        // Scattered: resource tiles run backwards, one tile a region.
        for i in 0..count {
            coords.push(D3D12_TILED_RESOURCE_COORDINATE {
                X: count - 1 - i,
                Y: 0,
                Z: 0,
                Subresource: 0,
            });
            sizes.push(D3D12_TILE_REGION_SIZE {
                NumTiles: 1,
                ..Default::default()
            });
            flags.push(D3D12_TILE_RANGE_FLAG_NONE);
            starts.push(i);
            counts.push(1u32);
        }
        let began = Instant::now();
        // SAFETY: `count` regions and `count` ranges, each one tile, into a heap
        // of that many tiles. The arrays live until the call returns.
        unsafe {
            rig.queue.UpdateTileMappings(
                &resource,
                count,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                &heap,
                count,
                Some(flags.as_ptr()),
                Some(starts.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        let call_us = began.elapsed().as_micros();
        let idle_began = Instant::now();
        if !rig.wait() {
            eprintln!("probe: UpdateTileMappings of {count} tiles did not go idle");
            return None;
        }
        let idle_us = idle_began.elapsed().as_micros();
        eprintln!("probe: UpdateTileMappings used {count} regions");
        Some((call_us, idle_us))
    }

    /// One reserved buffer, or `count` of them, each `bytes` long.
    fn time_reserved(device: &ID3D12Device, bytes: u64, count: u32) -> Option<u128> {
        let desc = buffer_desc(bytes, true);
        let mut kept = Vec::with_capacity(count as usize);
        let began = Instant::now();
        for _ in 0..count {
            let mut resource: Option<ID3D12Resource> = None;
            // SAFETY: a reserved buffer. No heap, no clear value.
            if unsafe {
                device.CreateReservedResource(
                    &raw const desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &raw mut resource,
                )
            }
            .is_err()
            {
                return None;
            }
            kept.push(resource?);
        }
        Some(began.elapsed().as_micros())
    }

    fn time_upload(rig: &mut Rig) -> Option<(u128, u128, u128)> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = buffer_desc(TILE, false);
        let mut upload: Option<ID3D12Resource> = None;
        // SAFETY: a 64 KiB upload buffer.
        unsafe {
            rig.device.CreateCommittedResource(
                &raw const heap,
                D3D12_HEAP_FLAG_NONE,
                &raw const desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &raw mut upload,
            )
        }
        .ok()?;
        let upload = upload?;
        let default_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut dest: Option<ID3D12Resource> = None;
        // SAFETY: a 64 KiB default buffer, the upload's destination.
        unsafe {
            rig.device.CreateCommittedResource(
                &raw const default_heap,
                D3D12_HEAP_FLAG_NONE,
                &raw const desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &raw mut dest,
            )
        }
        .ok()?;
        let dest = dest?;
        let mut ptr = std::ptr::null_mut();
        let map_began = Instant::now();
        // SAFETY: the upload buffer stays mapped until Unmap below.
        unsafe { upload.Map(0, None, Some(&mut ptr)) }.ok()?;
        let map_us = map_began.elapsed().as_micros();
        // SAFETY: Map returned a pointer to 64 KiB of upload memory.
        unsafe { std::ptr::write_bytes(ptr, 0x5a, TILE as usize) };
        let wrote = Instant::now();
        // SAFETY: the byte just written covers the whole mapped buffer.
        unsafe { std::ptr::write_bytes(ptr, 0xa5, TILE as usize) };
        let fill_us = wrote.elapsed().as_micros();
        unsafe { upload.Unmap(0, None) };
        let allocator = unsafe {
            rig.device
                .CreateCommandAllocator::<ID3D12CommandAllocator>(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }
        .ok()?;
        let list: ID3D12GraphicsCommandList = unsafe {
            rig.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .ok()?;
        let before = crate::host::transition(
            &dest,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let after = crate::host::transition(
            &dest,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: our list, the upload buffer and the default buffer.
        unsafe {
            list.ResourceBarrier(&[before]);
            list.CopyBufferRegion(&dest, 0, &upload, 0, TILE);
            list.ResourceBarrier(&[after]);
            list.Close().ok()?;
        }
        let run: ID3D12CommandList = list.cast().ok()?;
        let began = Instant::now();
        unsafe { rig.queue.ExecuteCommandLists(&[Some(run)]) };
        let call_us = began.elapsed().as_micros();
        let idle_began = Instant::now();
        if !rig.wait() {
            eprintln!("probe: 64 KiB upload did not go idle");
            return None;
        }
        let idle_us = idle_began.elapsed().as_micros();
        Some((map_us + fill_us, call_us, idle_us))
    }

    fn largest_reserved(device: &ID3D12Device) -> u64 {
        let mut made = 0u64;
        let mut bytes = 256 << 20;
        while bytes <= 1 << 40 {
            let desc = buffer_desc(bytes, true);
            let mut resource: Option<ID3D12Resource> = None;
            // SAFETY: a reserved buffer. Dropped at the end of this iteration.
            let ok = unsafe {
                device.CreateReservedResource(
                    &raw const desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &raw mut resource,
                )
            };
            if ok.is_err() || resource.is_none() {
                break;
            }
            made = bytes;
            drop(resource);
            if bytes == 1 << 40 {
                break;
            }
            bytes = bytes.saturating_mul(4).min(1 << 40);
        }
        made
    }

    fn gpu_upload_heap(device: &ID3D12Device) -> &'static str {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = buffer_desc(TILE, false);
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: a 64 KiB try of the GPU upload heap. Failure is a result.
        let result = unsafe {
            device.CreateCommittedResource(
                &raw const heap,
                D3D12_HEAP_FLAG_NONE,
                &raw const desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &raw mut resource,
            )
        };
        match result {
            Ok(()) => "created a 64 KiB buffer",
            Err(e) => {
                eprintln!("probe: GPU upload heap create failed: {e}");
                "create failed"
            }
        }
    }

    fn video_memory_info(
        device: &ID3D12Device,
    ) -> windows::core::Result<(DXGI_QUERY_VIDEO_MEMORY_INFO, DXGI_QUERY_VIDEO_MEMORY_INFO)> {
        // SAFETY: the device's adapter, then its local and non-local budgets.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let adapter = factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid())?;
            let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            let mut other = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local)?;
            let _ =
                adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut other);
            Ok((local, other))
        }
    }

    fn video_memory(device: &ID3D12Device) -> String {
        let info = video_memory_info(device);
        match info {
            Ok((local, other)) => format!(
                "local budget {} MB usage {} MB, non-local budget {} MB usage {} MB",
                local.Budget >> 20,
                local.CurrentUsage >> 20,
                other.Budget >> 20,
                other.CurrentUsage >> 20
            ),
            Err(e) => format!("query failed: {e}"),
        }
    }

    /// The card is in use when the load lock exists or a `victory` process runs.
    fn card_taken() -> bool {
        let lock = card_lock();
        if !lock.is_empty() && std::path::Path::new(&lock).exists() {
            eprintln!("probe: real card skipped, {lock} exists");
            return true;
        }
        let listed = std::process::Command::new("tasklist")
            .args(["/FI", "IMAGENAME eq victory.exe", "/NH"])
            .output();
        let running = listed.is_ok_and(|o| {
            String::from_utf8_lossy(&o.stdout)
                .to_ascii_lowercase()
                .contains("victory.exe")
        });
        if running {
            eprintln!("probe: real card skipped, a victory process is running");
        }
        running
    }

    fn run(card: bool) {
        let where_ = if card { "real card" } else { "WARP" };
        let mut rig = match Rig::open(card) {
            Ok(rig) => rig,
            Err(e) => {
                eprintln!("probe: no {where_} device: {e}");
                return;
            }
        };
        eprintln!("probe: adapter is {where_}");
        let options =
            ask::<D3D12_FEATURE_DATA_D3D12_OPTIONS>(&rig.device, D3D12_FEATURE_D3D12_OPTIONS);
        if let Some(o) = &options {
            eprintln!(
                "probe: TiledResourcesTier {} ResourceHeapTier {} MaxGPUVirtualAddressBitsPerResource {} StandardSwizzle64KBSupported {}",
                o.TiledResourcesTier.0,
                o.ResourceHeapTier.0,
                o.MaxGPUVirtualAddressBitsPerResource,
                o.StandardSwizzle64KBSupported.as_bool()
            );
        } else {
            eprintln!("probe: D3D12_OPTIONS query failed");
        }
        let va = ask::<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT>(
            &rig.device,
            D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT,
        );
        if let Some(va) = &va {
            eprintln!(
                "probe: GPU_VIRTUAL_ADDRESS_SUPPORT MaxGPUVirtualAddressBitsPerResource {} MaxGPUVirtualAddressBitsPerProcess {}",
                va.MaxGPUVirtualAddressBitsPerResource, va.MaxGPUVirtualAddressBitsPerProcess
            );
        } else {
            eprintln!("probe: GPU_VIRTUAL_ADDRESS_SUPPORT query failed");
        }
        let arch =
            ask::<D3D12_FEATURE_DATA_ARCHITECTURE1>(&rig.device, D3D12_FEATURE_ARCHITECTURE1);
        if let Some(a) = &arch {
            eprintln!(
                "probe: ARCHITECTURE1 UMA {} CacheCoherentUMA {} TileBasedRenderer {} IsolatedMMU {}",
                a.UMA.as_bool(),
                a.CacheCoherentUMA.as_bool(),
                a.TileBasedRenderer.as_bool(),
                a.IsolatedMMU.as_bool()
            );
        } else {
            eprintln!("probe: ARCHITECTURE1 query failed");
        }
        let o16 =
            ask::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>(&rig.device, D3D12_FEATURE_D3D12_OPTIONS16);
        if let Some(o) = &o16 {
            eprintln!(
                "probe: OPTIONS16 GPUUploadHeapSupported {} DynamicDepthBiasSupported {}",
                o.GPUUploadHeapSupported.as_bool(),
                o.DynamicDepthBiasSupported.as_bool()
            );
        } else {
            eprintln!("probe: OPTIONS16 query failed");
        }
        eprintln!(
            "probe: ReBAR is not a CheckFeatureSupport field in this SDK (GPUUploadHeapSupported is the exposed stand-in)"
        );
        eprintln!("probe: video memory {}", video_memory(&rig.device));
        let tier = options
            .as_ref()
            .map(|o| o.TiledResourcesTier.0)
            .unwrap_or(0);
        if tier < 2 {
            eprintln!("probe: tiled resources tier {tier} is below 2; tile timings skipped");
            return;
        }
        for count in [1u32, 64, 4096] {
            match time_mappings(&mut rig, count) {
                Some((call_us, idle_us)) => eprintln!(
                    "probe: UpdateTileMappings {count} scattered tiles: call {call_us} us, until idle {idle_us} us"
                ),
                None => eprintln!("probe: UpdateTileMappings {count} scattered tiles failed"),
            }
        }
        match time_reserved(&rig.device, 1 << 20, 1) {
            Some(us) => eprintln!("probe: CreateReservedResource one 1 MiB buffer: {us} us"),
            None => eprintln!("probe: CreateReservedResource one 1 MiB buffer failed"),
        }
        match time_reserved(&rig.device, 1 << 20, 32) {
            Some(us) => eprintln!(
                "probe: CreateReservedResource 32 buffers of 1 MiB: {us} us ({:.1} us each)",
                us as f64 / 32.0
            ),
            None => eprintln!("probe: CreateReservedResource batch of 32 failed"),
        }
        match time_upload(&mut rig) {
            Some((fill_us, call_us, idle_us)) => eprintln!(
                "probe: 64 KiB upload through an UPLOAD ring: fill {fill_us} us, ExecuteCommandLists {call_us} us, until idle {idle_us} us"
            ),
            None => eprintln!("probe: 64 KiB upload failed"),
        }
        let largest = largest_reserved(&rig.device);
        eprintln!(
            "probe: largest reserved buffer created {} MB",
            largest >> 20
        );
        if o16
            .as_ref()
            .is_some_and(|o| o.GPUUploadHeapSupported.as_bool())
        {
            eprintln!("probe: GPU upload heap {}", gpu_upload_heap(&rig.device));
        } else {
            eprintln!(
                "probe: GPU upload heap not created (GPUUploadHeapSupported is false or unknown)"
            );
        }
        // The device must still be here: a removed device means a timing lied.
        let removed = unsafe { rig.device.GetDeviceRemovedReason() };
        assert!(removed.is_ok(), "probe device was removed: {removed:?}");
    }

    #[test]
    fn vram_pages_probe_warp() {
        run(false);
    }

    /// Real adapter. Refuses to open a device while a game run holds the card.
    #[test]
    #[ignore = "real card: only when ab-load.running is absent and victory is not running"]
    fn vram_pages_probe_card() {
        if card_taken() {
            return;
        }
        run(true);
    }
}
