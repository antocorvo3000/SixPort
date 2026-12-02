//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::{Mutex, MutexGuard};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;
use crate::record_timing::{HeapApplyRange, HeapApplySample, Stage, heap_apply_step};

mod batch;
use batch::BufferMetadataCache;
pub(super) mod ahead_check;
pub(super) mod ahead_fix;
pub(super) mod lean;

#[inline]
fn heap_apply_lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    let _lock = heap_apply_step(Stage::HeapApplyLock);
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

struct MirrorTracking<'a> {
    textures: Option<MutexGuard<'a, TextureQueue>>,
    placed: Option<MutexGuard<'a, Spans>>,
    buffers: Option<MutexGuard<'a, BufferSlots>>,
    changes: Option<Vec<u32>>,
    timing: bool,
    joined_profile: bool,
}

#[derive(Clone, Copy, Default)]
struct SlotBufferMetadata {
    stride: Option<u32>,
    stride_word: u32,
    address: u64,
    acceleration: Option<u64>,
}

impl SlotBufferMetadata {
    fn new(view: Option<&View>, strides: bool, addresses: bool) -> Self {
        let Some(view) = view else { return Self::default() };
        let stride = view_stride(view);
        let mut stride_word = stride.unwrap_or(0);
        if strides && stride.is_some() && victory_shader::emit::d16_int_views_on() {
            stride_word |= view_kind(view);
        }
        let acceleration = acceleration_location(view);
        let address = if addresses {
            acceleration.or_else(|| {
                buffer_range(view).and_then(|(address, bytes)| (address != 0 && bytes != 0).then_some(address))
            }).unwrap_or(0)
        } else {
            0
        };
        Self { stride, stride_word, address, acceleration }
    }
}

impl<'a> MirrorTracking<'a> {
    fn new(timing: bool) -> Self {
        Self { textures: None, placed: None, buffers: None, changes: None, timing, joined_profile: false }
    }

    fn update<T, R>(
        batch: Option<(&mut Option<MutexGuard<'a, T>>, bool, bool)>,
        lock: &'a Mutex<T>,
        update: impl FnOnce(&mut T) -> R,
    ) -> R {
        if let Some((guard, timing, profile)) = batch {
            update(guard.get_or_insert_with(|| {
                let _acquire = crate::record_timing::Scope::begin_if(Stage::HeapJoinedMetadataLock, profile);
                let _lock = crate::record_timing::Scope::begin_if(Stage::HeapApplySharedLock, timing);
                lock.lock().unwrap_or_else(|e| e.into_inner())
            }))
        } else {
            update(&mut heap_apply_lock(lock))
        }
    }
}

const FIRST_RAW_PAGE_SLOTS: u32 = 1024;
const SLOT_SHARDS: usize = 64;
const WIDE_MADE_SHARDS: usize = 1024;

#[inline]
fn slot_shard(index: u32) -> usize {
    (index as usize) & (SLOT_SHARDS - 1)
}

#[inline]
fn slot_local(index: u32) -> usize {
    (index as usize) >> 6
}

/// Lock-free hit checks (`made_keys`, `pending_keys`, `kept_has`) for
/// `HostHeap::mirror`, `keep`, and `texture_slot_made_from`
/// (`VICTORY_HEAP_LOCK_FREE=0` disables and takes the shard locks).
pub(crate) fn heap_lock_free() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| heap_lock_free_from(std::env::var("VICTORY_HEAP_LOCK_FREE").ok().as_deref()))
}

fn heap_lock_free_from(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Lock-free `HostHeap::mirror` fast path (`quick`) and placed-span skip
/// bitmap (`spanned`) (`VICTORY_QUICK_MIRROR=1`, off by default).
pub(crate) fn quick_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| quick_mirror_from(std::env::var("VICTORY_QUICK_MIRROR").ok().as_deref()))
}

fn quick_mirror_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Lock-free bitset of persistent slots that may currently be in `placed`.
struct Slots(Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Self(bits)
    }

    fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1u64 << (slot % 64), std::sync::atomic::Ordering::AcqRel);
        }
    }

    fn remove(&self, slot: u32) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1u64 << (slot % 64);
        if let Some(bits) = self.0.get(slot as usize / 64)
            && bits.load(Acquire) & bit != 0
        {
            bits.fetch_and(!bit, AcqRel);
        }
    }

    fn contains(&self, slot: u32) -> bool {
        let bit = 1u64 << (slot % 64);
        self.0
            .get(slot as usize / 64)
            .is_none_or(|bits| bits.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
    }

    fn take(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1u64 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }
}

struct RawPageRun {
    base: u32,
    slots: u32,
    populated: u32,
}

#[derive(Default)]
struct BufferSlots {
    indices: std::collections::BTreeSet<u32>,
    acceleration: std::collections::BTreeMap<u32, u64>,
    acceleration_locations: Option<std::sync::Arc<[u64]>>,
}

pub(crate) type HeapBufferRange = (std::sync::Arc<crate::shadow::Shadow>, u64, u64);
pub(crate) type HeapBufferUpdate = (u32, u64, Option<HeapBufferRange>);

#[derive(Default)]
struct BufferPassShard {
    changed: std::collections::HashSet<u32>,
    slots: std::collections::HashMap<u32, (u64, HeapBufferRange)>,
    unbacked: std::collections::HashSet<u32>,
    cached_spans: std::collections::HashMap<usize, HeapBufferRange>,
    spans_dirty: bool,
    forget_epoch: u64,
}

impl BufferPassShard {
    /// An interior range cannot determine the cached extent, and a new
    /// range covered by the remaining slots cannot grow it.
    fn extent_changed(&self, old: Option<&HeapBufferRange>, new: Option<&HeapBufferRange>) -> bool {
        if let (Some(old), Some(new)) = (old, new)
            && std::sync::Arc::ptr_eq(&old.0, &new.0)
            && (old.1, old.2) == (new.1, new.2)
        {
            return false;
        }
        let extent = |range: &HeapBufferRange| self.cached_spans.get(&(std::sync::Arc::as_ptr(&range.0) as usize));
        old.is_some_and(|r| extent(r).is_none_or(|s| r.1 <= s.1 || r.2 >= s.2))
            || new.is_some_and(|r| extent(r).is_none_or(|s| r.1 < s.1 || r.2 > s.2))
    }

    fn apply_update(
        &mut self,
        (index, key, range): HeapBufferUpdate,
        touched: Option<&mut std::collections::HashMap<usize, HeapBufferRange>>,
        delta: bool,
    ) {
        if delta {
            self.unbacked.remove(&index);
        }
        match range {
            Some(range) => {
                if let Some(touched) = touched {
                    let ptr = std::sync::Arc::as_ptr(&range.0) as usize;
                    let span = touched.entry(ptr).or_insert_with(|| range.clone());
                    span.1 = span.1.min(range.1);
                    span.2 = span.2.max(range.2);
                }
                self.spans_dirty |= !delta || (!self.spans_dirty && self.extent_changed(
                    self.slots.get(&index).map(|(_, old)| old), Some(&range),
                ));
                self.slots.insert(index, (key, range));
            }
            None => {
                if let Some((_, old)) = self.slots.remove(&index) {
                    self.spans_dirty |= !delta || self.extent_changed(Some(&old), None);
                }
                if key != 0 {
                    self.unbacked.insert(index);
                }
            }
        }
    }
}

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    pub(crate) pages: Option<std::sync::Arc<crate::pages::Descriptors>>,
    legacy_bind_frame: std::sync::atomic::AtomicU64,
    legacy_buffer_pass_frame: std::sync::atomic::AtomicU64,
    skipped_buffer_pass_frame: std::sync::atomic::AtomicU64,
    pages_buffer_pass: Mutex<()>,
    cpu: usize,
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// Title handle base for persistent slots rebuilt after a resident mip change.
    pub(super) title_start: std::sync::OnceLock<u64>,
    /// The record (view index and generation) each slot was last made from,
    /// sharded by [`HostHeap::made_slot`].
    made: Vec<Mutex<Vec<u64>>>,
    /// Draws promote an exact pending placed buffer without recording its
    /// stride, membership and texture invalidation a second time.
    reuse_pending_buffers: bool,
    /// Lock-free `HostHeap::mirror` fast path (`quick`) and placed-span skip
    /// bitmap (`spanned`) enabled (`VICTORY_QUICK_MIRROR=1`).
    quick_mirror: bool,
    /// Lock-free mirror of `made` updated after host descriptors are written,
    /// for fast hit checks (`is_made_key`).
    made_keys: Vec<std::sync::atomic::AtomicU64>,
    /// Per-slot `(generation << 32) | index` key when a persistent slot is
    /// made and stable (`0` while being changed, deferred, or null).
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// Key of a deferred buffer view (`later = true`) left null on the host
    /// until a draw uses it; cleared once made or invalidated. Avoids
    /// repeating `note_buffer` / `null_for` / `keep(None)` on duplicate
    /// non-draw writes.
    pending_keys: Vec<std::sync::atomic::AtomicU64>,
    /// A fingerprint of the record each slot held when the pass over
    /// records copied in as bytes last looked at it
    /// ([`HostHeap::mirror_copied`]; 0: never looked at). Made on first use.
    copied: Mutex<Vec<u64>>,
    /// Full records last seen by the opt-in placed-heap range scanner.
    copied_bytes: Mutex<Vec<u8>>,
    lean_records: Mutex<lean::Records>,
    lean_written: Slots,
    lean_title_keys: Vec<std::sync::atomic::AtomicU64>,
    /// The host resource each slot views, held while the slot does (sharded by
    /// [`slot_shard`]): shaders index heaps directly, so a slot the title has
    /// not rewritten since it released the resource may still be read, and a
    /// freed host resource read there is a GPU page fault (the console reads
    /// stale memory).
    kept: Vec<Mutex<KeptSlots>>,
    /// Whether `kept` currently holds `Some(_)` for each slot, avoiding
    /// locking `kept` on `keep(index, None)` when the slot is already empty.
    kept_has: Vec<std::sync::atomic::AtomicBool>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<DynamicSlots>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Guest addresses, in the same slots as the title's shader-visible views.
    /// Allocated only for programs that read a computed buffer descriptor as a pointer.
    addresses: std::sync::OnceLock<(ID3D12Resource, usize)>,
    /// Runs grow geometrically. Older reservations stay valid until this
    /// heap is destroyed because recorded command lists still use their base.
    raw_pages: Mutex<Option<RawPageRun>>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Mutex<BufferSlots>,
    /// Sharded per-slot buffer-pass state (`changed`, cached `(key, range)`,
    /// `unbacked` slots, and cached per-shadow spans), removing the global
    /// `RANGES` and `changed` mutex bottlenecks.
    buffer_shards: Vec<Mutex<BufferPassShard>>,
    joined_buffer_changes: Option<Box<Mutex<lean::BufferChanges>>>,
    /// Bitmask of `buffer_shards` whose `changed` set may be non-empty.
    changed_shards: std::sync::atomic::AtomicU64,
    /// Number of per-frame buffer passes run on this heap.
    buffer_passes: std::sync::atomic::AtomicU64,
    /// Latest frame plus one that scheduled a buffer pass on this heap.
    buffer_frame: std::sync::atomic::AtomicU64,
    /// Frame in which a draw last kicked the indexed texture pass.
    pub(crate) texture_pass_frame: std::sync::atomic::AtomicU64,
    /// `descriptor::forget_epoch()` observed at the last 1-in-16 check.
    last_forget_epoch: std::sync::atomic::AtomicU64,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// Staged textures skipped by the heap pass (`HEAP_TEXTURES_TABLED`)
    /// after deferring a staging refresh without recording a GPU copy; checked
    /// next pass so detiled updates upload even without a tabled draw.
    tabled_watch: Mutex<Vec<(u32, usize)>>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// Slots that may currently be in `placed` (`VICTORY_QUICK_MIRROR=1`):
    /// non-placed writes skip locking `placed` when their bit is clear.
    spanned: Slots,
    /// Diagnostic check for `VICTORY_HEAP_AHEAD_CHECK=1`.
    pub(crate) ahead_check: Option<Box<ahead_check::AheadCheck>>,
    /// Exactness re-validation for `VICTORY_HEAP_AHEAD_FIX=1`.
    pub(crate) ahead_fix: Option<Box<ahead_fix::AheadFix>>,
    /// Last binding generation applied to each host slot. Empty while the switch is off.
    vram_slot_gen: Mutex<std::collections::HashMap<u32, u64>>,
}

/// Re-queue `tabled` slots skipped by `heap_textures` when their deferred
/// `Staging::refresh` detiled changes (`VICTORY_TABLED_REUPLOAD=0` disables).
pub(crate) fn tabled_reupload() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_REUPLOAD").is_none_or(|v| v != "0"))
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Live shader-visible view heaps, registered at creation so idle-texture
/// sweeping can unpin descriptor slots before evicting or freeing textures.
static VIEW_HEAPS: Mutex<Vec<std::sync::Weak<HostHeap>>> = Mutex::new(Vec::new());

pub(crate) fn register_view_heap(heap: &std::sync::Arc<HostHeap>) {
    let mut heaps = VIEW_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|w| w.strong_count() > 0);
    heaps.push(std::sync::Arc::downgrade(heap));
}

/// Unmakes every descriptor slot across live shader-visible view heaps that
/// currently pins any host resource whose raw COM pointer is in `targets`.
pub(crate) fn unmake_pinned(targets: &std::collections::HashSet<usize>) -> u64 {
    if targets.is_empty() {
        return 0;
    }
    let heaps: Vec<std::sync::Arc<HostHeap>> = {
        let mut list = VIEW_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        list.retain(|w| w.strong_count() > 0);
        list.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    let mut unmade = 0u64;
    for heap in heaps {
        unmade += heap.unmake_pinned_slots(targets);
    }
    unmade
}

/// Rebuilds every persistent descriptor slot across live shader-visible view
/// heaps that currently pins `old_raw`, swapping its view to the texture's
/// current host copy and retiring the old resource reference.
pub(crate) fn swap_texture_views(old_raw: usize) -> u64 {
    if old_raw == 0 {
        return 0;
    }
    let heaps: Vec<std::sync::Arc<HostHeap>> = {
        let mut list = VIEW_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        list.retain(|w| w.strong_count() > 0);
        list.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    let mut swapped = 0u64;
    for heap in heaps {
        swapped += heap.remake_slots_for_resource(old_raw);
    }
    swapped
}

struct KeptSlots {
    slots: Vec<Option<ID3D12Resource>>,
    /// Reverse index for persistent slots (`index < count`): raw COM pointer ->
    /// slot indices currently pinning that host resource.
    by_resource: std::collections::HashMap<usize, Vec<u32>>,
    /// Position in the resource's vector, for each persistent slot in this shard.
    positions: Option<Vec<u32>>,
}

impl KeptSlots {
    fn new(shard_slots: usize, indexed_slots: Option<usize>) -> Self {
        Self {
            slots: vec![None; shard_slots],
            by_resource: std::collections::HashMap::new(),
            positions: indexed_slots.map(|n| vec![0; n]),
        }
    }

    fn get(&self, index: u32) -> Option<&ID3D12Resource> {
        self.slots.get(slot_local(index)).and_then(Option::as_ref)
    }

    fn set(
        &mut self,
        index: u32,
        count: u32,
        resource: Option<ID3D12Resource>,
    ) -> Option<ID3D12Resource> {
        let local = slot_local(index);
        let slot = self.slots.get_mut(local)?;
        let old = std::mem::replace(slot, resource);
        if index < count {
            if let Some(ref prev) = old {
                let raw = windows::core::Interface::as_raw(prev) as usize;
                if let Some(indices) = self.by_resource.get_mut(&raw) {
                    if let Some(positions) = &mut self.positions {
                        let pos = positions[local] as usize;
                        debug_assert_eq!(indices[pos], index);
                        indices.swap_remove(pos);
                        if let Some(&moved) = indices.get(pos) {
                            positions[slot_local(moved)] = pos as u32;
                        }
                    } else if let Some(pos) = indices.iter().position(|&i| i == index) {
                        indices.swap_remove(pos);
                    }
                    if indices.is_empty() {
                        self.by_resource.remove(&raw);
                    }
                }
            }
            if let Some(ref next) = *slot {
                let raw = windows::core::Interface::as_raw(next) as usize;
                let indices = self.by_resource.entry(raw).or_default();
                if let Some(positions) = &mut self.positions {
                    positions[local] = indices.len() as u32;
                    indices.push(index);
                } else if !indices.contains(&index) {
                    indices.push(index);
                }
            }
        }
        old
    }

    fn slots_for(&self, targets: &std::collections::HashSet<usize>) -> Vec<u32> {
        let mut out = Vec::new();
        for &raw in targets {
            if let Some(indices) = self.by_resource.get(&raw) {
                out.extend_from_slice(indices);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static FAILED_VIEW_REMAKES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn view_remakes_line() {
    let failed = FAILED_VIEW_REMAKES.load(std::sync::atomic::Ordering::Relaxed);
    if failed != 0 || quick_mirror() || crate::texture::outline_fix() {
        tracing::info!("failed texture view remakes invalidated since start: {failed}");
    }
}

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    first: std::collections::HashMap<u32, (u32, u64)>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).map(|&(first, _)| first).min()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start.range(start.saturating_add(HEAD)..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn holding_slots(&self, start: u64, end: u64) -> impl Iterator<Item = u32> + '_ {
        let mut inside = self.by_start.range(start..end.max(start)).peekable();
        let before = if end <= start || inside.peek().is_some_and(|&(&at, _)| at == start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(inside.map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .filter(move |&slot| self.reaches(slot, start))
    }

    #[cfg(test)]
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        self.holding_slots(start, end).collect()
    }

    fn written_slots(&self, ranges: &[(u64, u64)]) -> Vec<u32> {
        ranges.iter().flat_map(|&(start, end)| self.holding_slots(start, end)).collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). The lean producers use
/// separate queues so a burst of DirectStorage workers can publish in
/// parallel. Plain writes still use the original queue.
pub(crate) struct PageWriteRanges {
    legacy: Mutex<Vec<(u64, u64)>>,
    shards: [PageWriteShard; u32::BITS as usize],
    pending: std::sync::atomic::AtomicU32,
}

// Workers update their shard's lock and vector length on every request.
#[repr(align(64))]
struct PageWriteShard(Mutex<Vec<(u64, u64)>>);

impl PageWriteRanges {
    pub(crate) const fn new() -> Self {
        Self {
            legacy: Mutex::new(Vec::new()),
            shards: [const { PageWriteShard(Mutex::new(Vec::new())) }; u32::BITS as usize],
            pending: std::sync::atomic::AtomicU32::new(0),
        }
    }

    pub(crate) fn take(&self) -> Vec<(u64, u64)> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut writes = std::mem::take(&mut *self.legacy.lock().unwrap_or_else(|e| e.into_inner()));
        if self.pending.load(Acquire) != 0 {
            // The producer marks the first write under the shard lock.
            // A producer racing this swap either joins the drained ranges
            // or sees an empty shard and sets its bit for the next pass.
            let mut pending = self.pending.swap(0, AcqRel);
            while pending != 0 {
                let shard = pending.trailing_zeros() as usize;
                pending &= pending - 1;
                let mut ranges = self.shards[shard].0.lock().unwrap_or_else(|e| e.into_inner());
                // Keep capacity on the producer side for the next frame.
                writes.append(&mut ranges);
            }
            writes.sort_unstable();
            writes.dedup();
        }
        writes
    }
}

static PAGE_WRITTEN: PageWriteRanges = PageWriteRanges::new();

fn page_write_ranges() -> &'static PageWriteRanges {
    #[cfg(test)]
    if let Some(ranges) = PAGE_WRITTEN_IN_TEST.get() {
        return ranges;
    }
    &PAGE_WRITTEN
}

#[cfg(test)]
thread_local! {
    static PAGE_WRITTEN_IN_TEST: std::cell::Cell<Option<&'static PageWriteRanges>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_page_write_ranges<T>(ranges: &'static PageWriteRanges, f: impl FnOnce() -> T) -> T {
    PAGE_WRITTEN_IN_TEST.set(Some(ranges));
    let result = f();
    PAGE_WRITTEN_IN_TEST.set(None);
    result
}

#[cfg(test)]
pub(crate) fn page_write_texture_state(
    ranges: &[(u64, u64)],
    placed: &[(u32, usize, usize)],
    waiting: u32,
    partial: u32,
) -> [Vec<(u32, u64, u64)>; 2] {
    let mut spans = Spans::default();
    for &(slot, start, end) in placed {
        assert!(spans.note(slot, start as u64, end as u64, true).is_empty());
    }
    let mut slots = spans.written_slots(ranges);
    slots.sort_unstable();
    slots.dedup();
    [false, true].map(|immediate| {
        let mut textures = TextureQueue::default();
        textures.written(waiting, 1, 100, false);
        textures.written(partial, 1, 100, false);
        textures.partly(partial, textures.writes, 100, 4096);
        textures.pages_written(&slots, 10, true, immediate);
        textures.slots.iter().map(|(&slot, w)| (slot, w.due, w.mapped)).collect()
    })
}

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// Bumped whenever [`remapped`] or [`page_written`] observes a memory change
/// so `VICTORY_RESIDENT_LEVELS=1` can skip re-probing pages when nothing changed.
static REMAP_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
pub(crate) static TEXTURE_READY_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(crate) fn remap_epoch() -> u64 {
    REMAP_EPOCH.load(std::sync::atomic::Ordering::Relaxed)
}

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    REMAP_EPOCH.fetch_add(1, Relaxed);
    note_notice(start, end, 2);
    let mut ranges = page_write_ranges().legacy.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if crate::texture::at_once() {
        TEXTURE_READY_EPOCH.fetch_add(1, Relaxed);
    }
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Queue a physical-page request in one producer lock. Keep the original
/// byte ranges: the texture pass distinguishes a write at the start of a
/// packed texture from one that also covers its neighbour. No range is
/// dropped if a loading burst outruns the pass.
pub(crate) fn pages_written(ranges: &[(usize, usize)]) {
    use std::sync::atomic::{AtomicUsize, Ordering::{Release, Relaxed}};
    static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static SHARD: std::cell::Cell<usize> = std::cell::Cell::new(NEXT_SHARD.fetch_add(1, Relaxed) % u32::BITS as usize);
    }

    // A coarse rejection needs only one snapshot for the whole request.
    // The texture pass looks up the exact slots for the remaining ranges.
    let low = SPANNED[0].load(Relaxed);
    let high = SPANNED[1].load(Relaxed);
    let mut writes = ranges.iter().filter_map(|&(at, len)| {
        let (start, end) = (at as u64, at.saturating_add(len) as u64);
        (start < end && end > low && start < high).then_some((start, end))
    });
    let Some(first) = writes.next() else {
        return;
    };
    for &(at, len) in ranges {
        note_notice(at as u64, at.saturating_add(len) as u64, 3);
    }

    let queued = page_write_ranges();
    let shard = SHARD.get();
    let mut pending = queued.shards[shard].0.lock().unwrap_or_else(|e| e.into_inner());
    let before = pending.len();
    pending.push(first);
    pending.extend(writes);
    if before == 0 {
        queued.pending.fetch_or(1 << shard, Release);
    }
    PAGE_WRITES[0].fetch_add((pending.len() - before) as u64, Relaxed);
    REMAP_EPOCH.fetch_add(1, Relaxed);
    if crate::texture::at_once() {
        TEXTURE_READY_EPOCH.fetch_add(1, Relaxed);
    }
}

/// For the line of a texture found changed late: the last notice each
/// 64 KiB block of texture memory got, packed as the block's high bits (a
/// tag), the frame and the kind (1 mapped, unmapped or written by the
/// kernel or our copies; 2 written behind the guards; 3 DirectStorage into
/// physical pages). Lossy where two blocks share an entry.
static LAST_NOTICE: [std::sync::atomic::AtomicU64; 1 << 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 1 << 16];

fn note_notice(start: u64, end: u64, kind: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let frame = crate::frame::current() & ((1 << 36) - 1);
    let (first, last) = (start >> 16, end.saturating_sub(1) >> 16);
    for block in first..=last.min(first + 256) {
        let tag = (block >> 16) & 0xf_ffff;
        LAST_NOTICE[(block & 0xffff) as usize].store(tag << 44 | frame << 8 | kind, Relaxed);
    }
}

/// The last notice the block at `at` got ([`LAST_NOTICE`]): frames ago and
/// kind, if its entry is its own.
pub(crate) fn last_notice(at: u64) -> Option<(u64, u64)> {
    let block = at >> 16;
    let v = LAST_NOTICE[(block & 0xffff) as usize].load(std::sync::atomic::Ordering::Relaxed);
    (v != 0 && v >> 44 == (block >> 16) & 0xf_ffff)
        .then(|| ((crate::frame::current() & ((1 << 36) - 1)).saturating_sub((v >> 8) & ((1 << 36) - 1)), v & 0xff))
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64, bool)>> = Mutex::new(Vec::new());

/// More ranges came than [`REMAPPED`] keeps: the next texture pass looks
/// at every placed slot once instead ([`HostHeap::texture_slots_remapped`]).
static OVERFLOWED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Blocks (64 KiB) ever covered by a placed texture or trimmed resident texture.
static TEXTURE_BLOCKS: crate::watch::Bits = crate::watch::Bits::new();
static TEXTURE_OVERFLOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn note_texture_span(start: u64, end: u64) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    if end <= start {
        return;
    }
    let first = (start as usize) / crate::watch::PAGE;
    let last = (end as usize).div_ceil(crate::watch::PAGE);
    if !TEXTURE_BLOCKS.set_range(first, last) {
        TEXTURE_OVERFLOW.store(true, Release);
    }
    SPANNED[0].fetch_min(start, Relaxed);
    SPANNED[1].fetch_max(end, Relaxed);
}

pub(crate) fn covers(at: usize, len: usize) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    if len == 0 {
        return false;
    }
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return false;
    }
    TEXTURE_OVERFLOW.load(Acquire)
        || TEXTURE_BLOCKS.any(at / crate::watch::PAGE, at.saturating_add(len).div_ceil(crate::watch::PAGE))
}

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    remapped_with(at, len, false);
}

/// `ready` is set only by a notification after a new mapping is installed.
pub(crate) fn remapped_with(at: usize, len: usize, ready: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 20;
    if len > 0 {
        REMAP_EPOCH.fetch_add(1, Relaxed);
    }
    let ready = ready && crate::texture::at_once();
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    note_notice(start, end, 1);
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    if ready {
        TEXTURE_READY_EPOCH.fetch_add(1, Relaxed);
    }
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start && last.2 == ready
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // No pass runs (no shader that picks textures by index is bound):
        // the ranges go, and the next pass looks at every placed slot. Lost,
        // a texture streamed in there stayed stale or null for the run.
        STALE[2].fetch_add(ranges.len() as u64, Relaxed);
        OVERFLOWED.store(true, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end, ready));
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due (used when `due_ms` is `None`).
    due: u64,
    /// Wall-clock millisecond timestamp from which a periodic look is due
    /// when `VICTORY_RECHECK_SECONDS=1`; `None` for frame-scheduled slots.
    due_ms: Option<u64>,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
    /// Whether this recheck slot is waiting for a detected fingerprint
    /// mismatch to settle before re-uploading (`VICTORY_RECHECK_SECONDS=1`).
    settling: bool,
}

impl Waiting {
    fn is_due(&self, frame: u64, now_ms: u64) -> bool {
        match self.due_ms {
            Some(ms) => ms <= now_ms,
            None => self.due <= frame,
        }
    }

    fn is_recheck(&self) -> bool {
        self.checked.2 != 0
    }
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::BTreeMap<u32, Waiting>,
    writes: u64,
    baked_frame: Option<u64>,
    bake_served: Option<[u64; 3]>,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
}

impl TextureQueue {
    /// Apply one pass of page writes to the slots that hold the written bytes.
    fn pages_written(&mut self, slots: &[u32], frame: u64, due: bool, immediate: bool) -> [usize; 3] {
        let mut uploaded = 0;
        let mut queued = 0;
        for &slot in slots {
            let had_upload = self.slots.get(&slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0);
            uploaded += usize::from(had_upload);
            if due && (immediate || had_upload) {
                if immediate {
                    self.memory_ready(slot, frame);
                } else {
                    self.changed(slot, frame, frame + PAGE_WRITE_AFTER);
                }
                queued += 1;
            }
        }
        [slots.len(), uploaded, queued]
    }

    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        self.slots.insert(index, Waiting { due, due_ms: None, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0), settling: false });
    }

    fn remove(&mut self, index: u32) {
        self.slots.remove(&index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        self.due_at(frame, 0, max, None)
    }

    fn due_at(&self, frame: u64, now_ms: u64, max: usize, recheck_bytes_limit: Option<u64>) -> Vec<(u32, u64)> {
        let mut again: Vec<(u64, u32, u64)> = Vec::new();
        let mut fresh: Vec<(u64, u32, u64)> = Vec::new();
        let mut rechecks: Vec<(u64, u64, u32, u64)> = Vec::new();
        for (&index, w) in self.slots.iter().filter(|(_, w)| w.is_due(frame, now_ms)) {
            if recheck_bytes_limit.is_some() && w.is_recheck() {
                rechecks.push((w.due_ms.unwrap_or(0), w.write, index, w.checked.1));
            } else {
                let class = if w.looks > 0 || w.mapped > 0 { &mut again } else { &mut fresh };
                class.push((w.written, index, w.write));
            }
        }
        // By the number of the write, counted over the run.
        let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        again.sort_unstable_by(newest_first);
        fresh.sort_unstable_by(newest_first);
        let mut order: Vec<(u32, u64)> = again.iter().map(|&(_, index, write)| (index, write)).collect();
        let (mut new, mut old) = (0, fresh.len());
        while new < old && order.len() < max {
            order.push((fresh[new].1, fresh[new].2));
            new += 1;
            if new < old && order.len() < max {
                old -= 1;
                order.push((fresh[old].1, fresh[old].2));
            }
        }
        order.truncate(max);
        if let Some(limit) = recheck_bytes_limit && order.len() < max {
            // Periodic looks run oldest first, bounded by fingerprinted bytes
            // per pass; looks over the bound stay due for the next pass.
            rechecks.sort_unstable_by_key(|a| (a.0, a.1, a.2));
            let mut recheck_bytes = 0u64;
            for (_, write, index, len) in rechecks {
                if order.len() >= max {
                    break;
                }
                let look_bytes = len.min(crate::draw::RECHECK_FINGERPRINT_BYTES);
                if recheck_bytes > 0 && recheck_bytes + look_bytes > limit {
                    break;
                }
                recheck_bytes += look_bytes;
                order.push((index, write));
            }
        }
        order
    }

    /// Spend the next budget on the entries that have been eligible longest.
    /// Backoff retries get their new due frame instead of retaining priority.
    #[cfg(test)]
    fn oldest_due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        self.oldest_due_at(frame, 0, max, None)
    }

    fn oldest_due_at(&self, frame: u64, now_ms: u64, max: usize, recheck_bytes_limit: Option<u64>) -> Vec<(u32, u64)> {
        let mut ready: Vec<_> = self.slots.iter()
            .filter(|(_, w)| w.is_due(frame, now_ms))
            .map(|(&index, w)| {
                let timed = recheck_bytes_limit.is_some() && w.is_recheck() && w.due_ms.is_some();
                let key = w.due_ms.unwrap_or_else(|| w.due.max(w.written));
                (timed, key, w.write, index, w.checked.1, w.is_recheck())
            })
            .collect();
        ready.sort_unstable_by_key(|a| (a.0, a.1, a.2, a.3));
        let mut order = Vec::with_capacity(max.min(ready.len()));
        let mut recheck_bytes = 0u64;
        for (_, _, write, index, len, is_recheck) in ready {
            if order.len() >= max {
                break;
            }
            if let Some(limit) = recheck_bytes_limit && is_recheck {
                let look_bytes = len.min(crate::draw::RECHECK_FINGERPRINT_BYTES);
                if recheck_bytes > 0 && recheck_bytes + look_bytes > limit {
                    continue;
                }
                recheck_bytes += look_bytes;
            }
            order.push((index, write));
        }
        order
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            self.slots.remove(&index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.due_ms = None;
            w.checked = (0, 0, 0, 0, 0);
            w.settling = false;
            w.looks = w.looks.saturating_add(1);
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(due);
            w.due_ms = None;
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                w.due = w.due.min(frame);
                w.due_ms = None;
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.due_ms, w.looks, w.mapped) = (due, None, 0, mapped.max(1));
            w.checked = (0, 0, 0, 0, 0);
            w.settling = false;
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        self.recheck_at(index, write, due, None, at, print, looks, uploaded, false);
    }

    /// Like [`TextureQueue::recheck`], with an optional wall-clock due
    /// timestamp in milliseconds (`due_ms`) for `VICTORY_RECHECK_SECONDS=1`,
    /// and `settling` when waiting to confirm a changed fingerprint before
    /// re-uploading.
    #[allow(clippy::too_many_arguments)]
    fn recheck_at(
        &mut self,
        index: u32,
        write: u64,
        due: u64,
        due_ms: Option<u64>,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
        settling: bool,
    ) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.due_ms, w.looks, w.mapped) = (due, due_ms, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
            w.settling = settling;
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    #[cfg(test)]
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    /// What [`TextureQueue::recheck_at`] noted of slot `index`, along with
    /// its wall-clock due time if any and whether it is settling.
    fn checked_at(&self, index: u32) -> Option<(u64, u64, u64, u8, u64, Option<u64>, bool)> {
        self.slots
            .get(&index)
            .filter(|w| w.is_recheck())
            .map(|w| (w.checked.0, w.checked.1, w.checked.2, w.checked.3, w.checked.4, w.due_ms, w.settling))
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        self.schedule_changed(index, frame, due);
    }

    /// A mapping or write has completed. End backoff and invalidate any
    /// partial or fingerprint result from an older snapshot of these bytes.
    fn memory_ready(&mut self, index: u32, frame: u64) {
        let (written, due) = self.slots.get(&index).map_or((frame, frame), |w| (w.written, w.due.min(frame)));
        self.schedule_changed(index, written, due);
    }

    fn schedule_changed(&mut self, index: u32, written: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        self.slots.insert(index, Waiting { due, due_ms: None, written, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0), settling: false });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    #[cfg(test)]
    fn census(&self, frame: u64) -> [u64; 5] {
        self.census_at(frame, 0)
    }

    fn census_at(&self, frame: u64, now_ms: u64) -> [u64; 5] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        for w in self.slots.values() {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 && (w.due_ms.is_none() || !w.is_recheck()) {
                c[2] += 1;
            }
            if w.is_due(frame, now_ms) {
                c[1] += 1;
                if w.due_ms.is_none() || !w.is_recheck() {
                    c[4] = c[4].max(frame.saturating_sub(w.written));
                }
            }
        }
        c
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride(view: &View) -> Option<u32> {
    let (stride, raw, format) = buffer_view_desc(view)?;
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// A buffer view's structure stride, whether it is raw, and its host
/// format; `None` if `view` is not a buffer view.
fn buffer_view_desc(view: &View) -> Option<(u32, bool, DXGI_FORMAT)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format)
        }
    })
}

/// The view-stride table's format-kind bits of a buffer view: a typed view
/// (no structure stride, not raw) of an integer format gets `VIEW_INTEGER`,
/// a signed one also `VIEW_SIGNED`; anything else 0.
fn view_kind(view: &View) -> u32 {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            match desc[..10].try_into() {
                Ok(words) => (*unordered, words),
                Err(_) => return 0,
            }
        }
        _ => return 0,
    };
    let (format, typed) = if unordered {
        let desc = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        (
            desc.Format.0 as u32,
            b.StructureByteStride == 0 && b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 == 0,
        )
    } else {
        let desc = srv_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        (
            desc.Format.0 as u32,
            b.StructureByteStride == 0 && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 == 0,
        )
    };
    match (words[1] == 1 && typed)
        .then(|| integer_format(format))
        .flatten()
    {
        Some(true) => VIEW_INTEGER | VIEW_SIGNED,
        Some(false) => VIEW_INTEGER,
        None => 0,
    }
}

/// Whether a DXGI format is an integer one (`Some(false)` for `UINT`,
/// `Some(true)` for `SINT`, `None` otherwise).
fn integer_format(format: u32) -> Option<bool> {
    match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => Some(false),
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Some(true),
        _ => None,
    }
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let views = if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// 2^18 is enough). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

thread_local! {
    /// This thread is inside [`HostHeap::publish`].
    static PUBLISHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    static WIDE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Test override for [`super::heap_sync_wide`]. `None` reads the environment.
#[cfg(test)]
pub(super) fn wide_override() -> Option<bool> {
    WIDE_OVERRIDE.with(|cell| cell.get())
}

#[cfg(test)]
fn set_wide_override(on: Option<bool>) {
    WIDE_OVERRIDE.with(|cell| cell.set(on));
}

#[cfg(test)]
thread_local! {
    static DRAW_SLOT_HOOK: std::cell::Cell<Option<fn(u32, u64)>> = const { std::cell::Cell::new(None) };
}

/// Test hook run immediately before a draw mirror reads a slot's record.
#[cfg(test)]
pub(crate) fn set_draw_slot_hook(hook: Option<fn(u32, u64)>) {
    DRAW_SLOT_HOOK.with(|cell| cell.set(hook));
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static REUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static QUICK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let wide = *WIDE.get_or_init(|| {
            std::env::var_os("VICTORY_HEAP_WIDE_MADE_LOCKS").is_some_and(|v| v == "1")
        });
        let reuse = *REUSE.get_or_init(|| {
            std::env::var_os("VICTORY_HEAP_PENDING_BUFFER_REUSE").is_some_and(|v| v == "1")
        });
        let quick = *QUICK.get_or_init(quick_mirror);
        Self::new_with_options(sampler, count, wide, reuse, quick)
    }

    #[cfg(test)]
    fn new_with_made_options(sampler: bool, count: u32, wide: bool, reuse: bool) -> Option<Self> {
        Self::new_with_options(sampler, count, wide, reuse, quick_mirror())
    }

    #[cfg(test)]
    pub(super) fn new_for_ahead_check_test(sampler: bool, count: u32) -> Option<Self> {
        let mut h = Self::new_with_options(sampler, count, false, false, quick_mirror())?;
        h.ahead_check = Some(ahead_check::AheadCheck::new_for_test(h.count));
        Some(h)
    }

    #[cfg(test)]
    pub(super) fn new_for_ahead_fix_test(sampler: bool, count: u32) -> Option<Self> {
        let mut h = Self::new_with_options(sampler, count, false, false, quick_mirror())?;
        if !sampler {
            h.ahead_fix = Some(ahead_fix::AheadFix::new_for_test(h.count));
        }
        Some(h)
    }

    fn new_with_options(
        sampler: bool,
        count: u32,
        wide: bool,
        reuse: bool,
        quick_mirror: bool,
    ) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        let extra = if sampler { 0 } else { DYNAMIC };
        let pages_slots = if !sampler && crate::pages::enabled() { crate::pages::SLOTS } else { 0 };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let (heap, count, size) = if null == 0 {
            match make(count + extra + pages_slots) {
                Ok(heap) => (heap, count, count + extra + pages_slots),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            let fitted = if count + extra + pages_slots <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, "host view heap capped at {size}; views past it read a null slot");
                null - extra - pages_slots
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        crate::card_ledger::watch_views(&heap);
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let made_shards = if wide && !sampler && count as usize >= WIDE_MADE_SHARDS {
            WIDE_MADE_SHARDS
        } else {
            SLOT_SHARDS
        };
        let joined_apply = super::mirror_apply_joined();
        let mut h = HostHeap {
            heap,
            pages: None,
            legacy_bind_frame: std::sync::atomic::AtomicU64::new(0),
            legacy_buffer_pass_frame: std::sync::atomic::AtomicU64::new(0),
            skipped_buffer_pass_frame: std::sync::atomic::AtomicU64::new(0),
            pages_buffer_pass: Mutex::new(()),
            cpu,
            gpu,
            step,
            count,
            dynamic: extra,
            sampler,
            title_start: std::sync::OnceLock::new(),
            made: (0..made_shards)
                .map(|_| Mutex::new(vec![0; (count as usize).div_ceil(made_shards)]))
                .collect(),
            reuse_pending_buffers: reuse && !sampler,
            quick_mirror,
            made_keys: (0..count as usize)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            quick: (0..if quick_mirror { count as usize } else { 0 })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            pending_keys: (0..if sampler { 0 } else { count as usize })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            copied: Mutex::new(Vec::new()),
            copied_bytes: Mutex::new(Vec::new()),
            lean_records: Mutex::default(),
            lean_written: Slots::new(if joined_apply { count as usize } else { 0 }),
            lean_title_keys: (0..if joined_apply { count } else { 0 })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            kept: (0..SLOT_SHARDS)
                .map(|_| Mutex::new(KeptSlots::new(
                    ((count + extra) as usize).div_ceil(SLOT_SHARDS),
                    (joined_apply && !sampler).then(|| (count as usize).div_ceil(SLOT_SHARDS)),
                )))
                .collect(),
            kept_has: (0..(count + extra) as usize)
                .map(|_| std::sync::atomic::AtomicBool::new(false))
                .collect(),
            next: Mutex::new(DynamicSlots::new(
                DYNAMIC as usize,
                crate::record_timing::record_parallel(),
            )),
            free: std::sync::atomic::AtomicU32::new(DYNAMIC),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            addresses: std::sync::OnceLock::new(),
            raw_pages: Mutex::new(None),
            buffers: Mutex::default(),
            buffer_shards: if sampler {
                Vec::new()
            } else {
                (0..SLOT_SHARDS)
                    .map(|_| Mutex::new(BufferPassShard::default()))
                    .collect()
            },
            joined_buffer_changes: (!sampler && joined_apply).then(Box::default),
            changed_shards: std::sync::atomic::AtomicU64::new(0),
            buffer_passes: std::sync::atomic::AtomicU64::new(0),
            buffer_frame: std::sync::atomic::AtomicU64::new(0),
            texture_pass_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            last_forget_epoch: std::sync::atomic::AtomicU64::new(0),
            textures: Mutex::default(),
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            tabled_watch: Mutex::default(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            spanned: Slots::new(if quick_mirror && !sampler { count as usize } else { 0 }),
            ahead_check: ahead_check::AheadCheck::new(count),
            ahead_fix: ahead_fix::AheadFix::new(sampler, count),
            vram_slot_gen: Mutex::new(std::collections::HashMap::new()),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        if pages_slots != 0 {
            let base = size - u32::from(null != 0) - pages_slots;
            h.pages = Some(crate::pages::reserve(&h.heap, cpu, step, base));
            tracing::debug!(base = ?crate::pages::base(&h), "shader page table descriptor slots reserved");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    write_sampler(&desc, at);
}

struct DynamicSlots {
    next: u32,
    taken: Vec<bool>,
    bits: Vec<u64>,
    parallel: bool,
}

impl DynamicSlots {
    fn new(len: usize, parallel: bool) -> Self {
        Self {
            next: 0,
            taken: if parallel { Vec::new() } else { vec![false; len] },
            bits: if parallel {
                vec![0u64; len.div_ceil(64)]
            } else {
                Vec::new()
            },
            parallel,
        }
    }

    fn alloc_bitmap(&mut self, dynamic_len: usize, n: usize) -> Option<usize> {
        let next = self.next as usize;
        let first = find_run_in_range(&self.bits, next, dynamic_len, n)
            .or_else(|| find_run_in_range(&self.bits, 0, (next + n - 1).min(dynamic_len), n))?;
        set_bits(&mut self.bits, first, n);
        self.next = ((first + n) % dynamic_len) as u32;
        Some(first)
    }

    fn release_bitmap(&mut self, at: usize, n: usize, dynamic_len: usize) -> u32 {
        let end = (at + n).min(dynamic_len);
        if at >= end {
            return 0;
        }
        clear_and_count_bits(&mut self.bits, at, end - at)
    }
}

fn find_run_in_range(bits: &[u64], lo: usize, hi: usize, n: usize) -> Option<usize> {
    if n == 0 || hi.saturating_sub(lo) < n {
        return None;
    }
    let first_word = lo / 64;
    let last_word = (hi - 1) / 64;
    let mut run = 0usize;
    for w_idx in first_word..=last_word {
        let mut free_mask = !bits[w_idx];
        let bit_start = if w_idx == first_word { lo % 64 } else { 0 };
        let bit_end = if w_idx == last_word {
            let r = hi % 64;
            if r == 0 { 64 } else { r }
        } else {
            64
        };
        if bit_start > 0 {
            free_mask &= !0u64 << bit_start;
        }
        if bit_end < 64 {
            free_mask &= (1u64 << bit_end) - 1;
        }
        if free_mask == u64::MAX && bit_start == 0 && bit_end == 64 {
            run += 64;
            if run >= n {
                return Some((w_idx + 1) * 64 - run);
            }
            continue;
        }
        if free_mask == 0 {
            run = 0;
            continue;
        }
        if n == 1 {
            return Some(w_idx * 64 + free_mask.trailing_zeros() as usize);
        }
        for b in bit_start..bit_end {
            if (free_mask >> b) & 1 != 0 {
                run += 1;
                if run == n {
                    return Some(w_idx * 64 + b + 1 - n);
                }
            } else {
                run = 0;
            }
        }
    }
    None
}

fn set_bits(bits: &mut [u64], first: usize, n: usize) {
    let mut cur = first;
    let end = first + n;
    while cur < end {
        let w = cur / 64;
        let bit = cur % 64;
        let take = (64 - bit).min(end - cur);
        let mask = if take == 64 {
            u64::MAX
        } else {
            ((1u64 << take) - 1) << bit
        };
        bits[w] |= mask;
        cur += take;
    }
}

fn clear_and_count_bits(bits: &mut [u64], first: usize, n: usize) -> u32 {
    let mut cur = first;
    let end = first + n;
    let mut cleared = 0u32;
    while cur < end {
        let w = cur / 64;
        let bit = cur % 64;
        let take = (64 - bit).min(end - cur);
        let mask = if take == 64 {
            u64::MAX
        } else {
            ((1u64 << take) - 1) << bit
        };
        cleared += (bits[w] & mask).count_ones();
        bits[w] &= !mask;
        cur += take;
    }
    cleared
}

impl HostHeap {
    pub(crate) fn lock_pages_buffer_pass(&self) -> std::sync::MutexGuard<'_, ()> {
        self.pages_buffer_pass.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn note_legacy_bind(&self, frame: u64) {
        self.legacy_bind_frame.fetch_max(frame + 1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn note_legacy_buffer_pass(&self, frame: u64) {
        self.legacy_buffer_pass_frame.fetch_max(frame + 1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn needs_paged_buffer_pass(&self, frame: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        // Keep prewarming a heap's whole-buffer pass for two frames after a
        // legacy shader actually needed it. A fixed legacy table still
        // prepares its own slots on every use.
        let recent = |last: u64| last != 0 && frame.saturating_sub(last - 1) <= 2;
        recent(self.legacy_bind_frame.load(Relaxed)) && recent(self.legacy_buffer_pass_frame.load(Relaxed))
    }

    pub(crate) fn note_skipped_buffer_pass(&self, frame: u64) {
        if self.skipped_buffer_pass_frame.fetch_max(frame + 1, std::sync::atomic::Ordering::Relaxed) <= frame {
            crate::pages::skipped(crate::pages::Work::Heap, 1);
        }
    }

    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = crate::record_timing::lock_timed(&self.next);
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let first_slot = if guard.parallel {
            if enough {
                guard.alloc_bitmap(self.dynamic as usize, n as usize)
            } else {
                None
            }
        } else {
            let next = guard.next;
            let taken = &mut guard.taken;
            let n_usize = n as usize;
            // Search from `next` on, then from the start.
            let starts = (next as usize..self.dynamic as usize).chain(0..next as usize);
            let mut run = 0;
            let mut found = None;
            let mut last = usize::MAX;
            for at in starts.take(if enough { DYNAMIC as usize } else { 0 }) {
                // A run cannot wrap past the end.
                if at != last.wrapping_add(1) {
                    run = 0;
                }
                last = at;
                run = if taken[at] { 0 } else { run + 1 };
                if run == n_usize {
                    found = Some(at + 1 - n_usize);
                    break;
                }
            }
            if let Some(first) = found {
                taken[first..first + n_usize].fill(true);
                guard.next = ((first + n_usize) % DYNAMIC as usize) as u32;
            }
            found
        };
        let Some(first) = first_slot else {
            if enough {
                self.too_long.fetch_min(n, std::sync::atomic::Ordering::Relaxed);
            }
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        self.free.fetch_sub(n, std::sync::atomic::Ordering::Relaxed);
        Some(self.count + first as u32)
    }

    /// Whether more than a quarter of the dynamic slots are free (lists
    /// may take runs of them for their tables, `VICTORY_TABLE_REUSE=1`).
    pub(crate) fn dynamic_roomy(&self) -> bool {
        self.free.load(std::sync::atomic::Ordering::Relaxed) > self.dynamic / 4
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// The mapped header contains the slot count, followed by a null entry and
    /// one 64-bit title address per slot. Snapshot existing views under the
    /// same slot lock that serializes later descriptor copies and replacements.
    pub(crate) fn address_buffer(&self, heap: &super::Heap) -> Option<&ID3D12Resource> {
        if let Some((buffer, _)) = self.addresses.get() {
            return Some(buffer);
        }
        let _made: Vec<_> = self
            .made
            .iter()
            .map(|shard| shard.lock().unwrap_or_else(|e| e.into_inner()))
            .collect();
        if self.addresses.get().is_none() {
            let bytes = (u64::from(self.count) + 2) * 8;
            let (buffer, data) = host()?.upload_buffer(bytes)?;
            // SAFETY: the mapped upload buffer has room for the complete table.
            unsafe {
                std::ptr::write_bytes(data, 0, bytes as usize);
                data.cast::<u64>().write(u64::from(self.count));
            }
            let slots = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            for &slot in slots.indices.iter().chain(slots.acceleration.keys()) {
                let address = heap
                    .handle(slot)
                    .and_then(super::view)
                    .as_ref()
                    .and_then(guest_srv_address)
                    .unwrap_or(0);
                // SAFETY: the heap tracks only title slots below self.count.
                unsafe { data.cast::<u64>().add(slot as usize + 2).write(address) };
            }
            let _ = self.addresses.set((buffer, data as usize));
        }
        self.addresses.get().map(|v| &v.0)
    }

    pub(crate) fn acceleration_addresses(&self) -> std::sync::Arc<[u64]> {
        let mut views = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(locations) = &views.acceleration_locations {
            return locations.clone();
        }
        let mut locations: Vec<u64> = views.acceleration.values().copied().collect();
        locations.sort_unstable();
        locations.dedup();
        let locations: std::sync::Arc<[u64]> = locations.into();
        views.acceleration_locations = Some(locations.clone());
        locations
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    #[cfg(test)]
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        self.texture_slots_due_at(frame, 0, max, None)
    }

    /// Like [`HostHeap::texture_slots_due`], with wall-clock `now_ms` and a
    /// per-pass fingerprinted-byte limit for `VICTORY_RECHECK_SECONDS=1`.
    pub(crate) fn texture_slots_due_at(
        &self,
        frame: u64,
        now_ms: u64,
        max: usize,
        recheck_bytes_limit: Option<u64>,
    ) -> (Vec<(u32, u64)>, [u64; 5]) {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let due = if max == 0 {
            Vec::new()
        } else if crate::texture::at_once() {
            textures.oldest_due_at(frame, now_ms, max, recheck_bytes_limit)
        } else {
            textures.due_at(frame, now_ms, max, recheck_bytes_limit)
        };
        (due, textures.census_at(frame, now_ms))
    }

    /// Starts a bake pass when its frame, views or mappings changed.
    pub(crate) fn begin_bake(&self, frame: u64) -> Option<([u64; 3], bool)> {
        let mut queue = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let revision = [frame, queue.writes, remap_epoch()];
        if queue.bake_served == Some(revision) {
            return None;
        }
        let first = queue.baked_frame.replace(frame) != Some(frame);
        Some((revision, first))
    }

    pub(crate) fn finish_bake(&self, revision: [u64; 3]) {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).bake_served = Some(revision);
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let now_ms = crate::host::now_ms();
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.is_due(frame, now_ms))
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Remembers a staged slot skipped by the heap pass after deferring
    /// `Staging::refresh` without copying, to re-queue if detiling finds changes.
    pub(crate) fn watch_tabled_slot(&self, index: u32, resource: usize) {
        self.tabled_watch.lock().unwrap_or_else(|e| e.into_inner()).push((index, resource));
    }

    /// Re-queues any previously skipped staged slots whose staging buffer is
    /// now dirty (`dirty(resource)` is true).
    fn queue_dirty_tabled(&self, frame: u64, dirty: impl Fn(usize) -> bool) -> usize {
        let watched = std::mem::take(&mut *self.tabled_watch.lock().unwrap_or_else(|e| e.into_inner()));
        if watched.is_empty() {
            return 0;
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let mut requeued = 0;
        for (index, resource) in watched {
            if dirty(resource) {
                textures.changed(index, frame, frame);
                requeued += 1;
            }
        }
        requeued
    }

    /// Re-queues skipped `tabled` slots whose deferred refresh detiled new
    /// mips so the heap pass uploads them (`VICTORY_TABLED_REUPLOAD`).
    pub(crate) fn texture_slots_tabled(&self, frame: u64) -> usize {
        if !tabled_reupload() {
            return 0;
        }
        self.queue_dirty_tabled(frame, |resource| crate::texture::is_dirty(resource as _))
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck_at`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck_at(
        &self,
        index: u32,
        write: u64,
        due: u64,
        due_ms: Option<u64>,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
        settling: bool,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck_at(index, write, due, due_ms, at, print, looks, uploaded, settling);
    }

    /// See [`TextureQueue::checked_at`].
    pub(crate) fn texture_slot_checked_at(&self, index: u32) -> Option<(u64, u64, u64, u8, u64, Option<u64>, bool)> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).checked_at(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).hold(index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).room(frame)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. After ranges were dropped ([`OVERFLOWED`]) it
    /// makes every placed slot due, once. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        // Taken once: the flag is set again only by another overflow.
        let all = OVERFLOWED.swap(false, Relaxed);
        self.queue_remapped_ranges(&ranges, all, frame)
    }

    fn queue_remapped_ranges(&self, ranges: &[(u64, u64, bool)], all: bool, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        if ranges.is_empty() && !all {
            return 0;
        }
        let mut slots: Vec<(u32, usize)> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            if all {
                placed.by_slot.keys().map(|&index| (index, 0)).collect()
            } else {
                ranges.iter().enumerate().flat_map(|(event, &(start, end, _))| {
                    placed.slots_in(start, end).into_iter().map(move |index| (index, event))
                }).collect()
            }
        };
        if all {
            tracing::info!("remapped ranges overflowed: full rescan of {} slots", slots.len());
        }
        // Use the last notice for each slot. Replacing a view first
        // invalidates the old view, then confirms the new mapping.
        slots.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        slots.dedup_by_key(|slot| slot.0);
        if !tabled_placed() {
            slots.retain(|&(slot, _)| !self.tabled_lately(slot, frame));
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &(slot, event) in &slots {
            if !all && ranges[event].2 {
                textures.memory_ready(slot, frame);
            } else {
                textures.changed(slot, frame, frame + 1);
            }
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::holding_slots`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = page_write_ranges().take();
        if ranges.is_empty() {
            return 0;
        }
        self.slots_written_under(&ranges, frame, crate::watch::page_writes() & 2 != 0, crate::texture::at_once())[2]
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool, immediate: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            placed.written_slots(ranges)
        };
        slots.sort_unstable();
        slots.dedup();
        if !tabled_placed() {
            slots.retain(|&slot| !self.tabled_lately(slot, frame));
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        let [held, uploaded, queued] = textures.pages_written(&slots, frame, due, immediate);
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(uploaded as u64, Relaxed);
        [held, uploaded, queued]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now, or from an older kept view of the very same
    /// placed texture (`VICTORY_REUPLOAD_KEPT_VIEWS`). Its host texture then
    /// exists (a slot keeps what it views), so bringing the view or texture
    /// up to date takes no new memory on the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        if let Some(af) = &self.ahead_fix {
            af.fix_on_lane(self, index, handle);
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full. `made` first, then `kept`,
        // as `mirror` takes them.
        let (made_key, has_kept) = if heap_lock_free() {
            (
                self.made_keys
                    .get(index as usize)
                    .map_or(0, |mk| mk.load(std::sync::atomic::Ordering::Acquire)),
                self.kept_has
                    .get(index as usize)
                    .is_some_and(|has| has.load(std::sync::atomic::Ordering::Acquire)),
            )
        } else {
            let s = slot_shard(index);
            let (made, local) = self.made_slot(index);
            let made_key = made
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(local)
                .copied()
                .unwrap_or(0);
            let has_kept = made_key != 0
                && self.kept[s]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(index)
                    .is_some();
            (made_key, has_kept)
        };
        if made_key == 0 || !has_kept {
            return false;
        }
        slot_view_matches(made_key, key, reupload_kept_views(), view_at)
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        if !tabled_placed() {
            slots.retain(|&slot| !self.tabled_lately(slot, frame));
        }
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.into_iter().filter(|&slot| self.remake_texture_view(slot)).count()
    }

    fn remake_texture_view(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let (made, local) = self.made_slot(slot);
        let mut made = made.lock().unwrap_or_else(|e| e.into_inner());
        let Some(key) = made.get(local).copied().filter(|&key| key != 0) else {
            return false;
        };
        let invalidate_failed = self.quick_mirror || crate::texture::outline_fix();
        let view = view_at(key as u32, (key >> 32) as u32);
        if !invalidate_failed {
            let Some(kept) = view.as_ref().and_then(|view| make(view, self.cpu(slot))) else {
                return false;
            };
            self.keep(slot, kept);
            return true;
        }
        // Quick readers must wait for the descriptor and kept resource to
        // agree. A permanent failure clears the locked and published keys.
        self.quick_is(slot, 0);
        let published = self.made_keys.get(slot as usize);
        if let Some(published) = published {
            published.store(0, Release);
        }
        let record = self.title_start.get().map(|start| (start + u64::from(slot) * 32, key));
        let mut deferred = false;
        let kept = view.as_ref().and_then(|view| {
            make_checked(view, self.cpu(slot), crate::texture::show_after(), false, record, &mut deferred)
        });
        let remade = kept.is_some();
        if let Some(kept) = kept {
            self.keep(slot, kept);
        } else if !deferred {
            self.unmake(&mut made, slot, local);
            FAILED_VIEW_REMAKES.fetch_add(1, Relaxed);
            return false;
        }
        // A deferred remake still has the previous descriptor and resource.
        // publish_uploaded moves the slot when the replacement is ready.
        if let Some(published) = published {
            published.store(key, Release);
        }
        self.quick_is(slot, key);
        remade
    }

    /// The view key `key` was just taken off a slot because the title's
    /// memory under it is no longer that texture. With
    /// `VICTORY_FOLLOW_TITLE=1`, the host copy follows. The made-shard lock
    /// is not held here.
    fn note_title_left(&self, key: u64) {
        if !crate::follow::on() {
            return;
        }
        let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
            return;
        };
        let this = match &view {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::title_fills(*r as crate::object::This) =>
            {
                *r as crate::object::This
            }
            View::Placed(_, resource, desc) if resource[0] != 1 => {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let Some(found) = crate::resource::placed_known(address, resource) else {
                    return;
                };
                found
            }
            _ => return,
        };
        crate::resource::follow_release(this);
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        if !super::is_ahead_round() {
            if let Some(ac) = &self.ahead_check {
                ac.forget(index);
            }
            if let Some(af) = &self.ahead_fix {
                af.forget(index);
            }
        }
        let key = {
            let (made, local) = self.made_slot(index);
            let mut made = crate::record_timing::lock_timed(made);
            if made.get(local).is_none_or(|&key| key == 0) {
                return false;
            }
            let key = made[local];
            self.unmake(&mut made, index, local);
            key
        };
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.note_title_left(key);
        true
    }

    /// An unmapped result may clear only the record and queue write that
    /// were probed. Take the locks in the same order as a descriptor write.
    pub(crate) fn texture_slot_gone_for_write(&self, index: u32, handle: u64, key: u64, write: u64) {
        if !super::is_ahead_round() {
            if let Some(ac) = &self.ahead_check {
                ac.forget(index);
            }
            if let Some(af) = &self.ahead_fix {
                af.forget(index);
            }
        }
        let (made, local) = self.made_slot(index);
        let mut made = crate::record_timing::lock_timed(made);
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        if made[local] != 0
            && textures.slots.get(&index).is_some_and(|w| w.write == write)
            && super::view_and_key(handle).is_some_and(|(_, current)| key == current)
        {
            // The slot may still show an older mip view of this same texture.
            // The title's memory is still that texture, so its host copy is
            // not let go here (`VICTORY_FOLLOW_TITLE` leaves it alone).
            self.unmake(&mut made, index, local);
            STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether the persistent slot actually holds a resource for this key.
    /// A failed view construction can leave a made key on a null descriptor.
    pub(crate) fn texture_slot_live(&self, index: u32, key: u64) -> bool {
        self.is_made_key(index, key) && self.kept_has[index as usize].load(std::sync::atomic::Ordering::Acquire)
    }

    /// Rebuild a null or outdated persistent SRV after recording its upload.
    pub(crate) fn mirror_texture_for_draw(&self, index: u32, handle: u64, key: u64) -> bool {
        if let Some(af) = &self.ahead_fix {
            af.fix_on_lane(self, index, handle);
        }
        if let Some(ac) = &self.ahead_check {
            ac.check_on_lane(self, index, handle);
        }
        let rebuild = self.is_made_key(index, key) && !self.texture_slot_live(index, key);
        self.mirror_record(index, handle, true, Some(key), rebuild, crate::texture::show_after());
        self.texture_slot_live(index, key)
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held.
    fn unmake(&self, made: &mut [u64], index: u32, local: usize) {
        if !super::is_ahead_round() {
            if let Some(ac) = &self.ahead_check {
                ac.forget(index);
            }
            if let Some(af) = &self.ahead_fix {
                af.forget(index);
            }
        }
        self.quick_is(index, 0);
        let Some(key) = made.get_mut(local).map(std::mem::take) else {
            return;
        };
        if let Some(mk) = self.made_keys.get(index as usize) {
            mk.store(0, std::sync::atomic::Ordering::Release);
        }
        if let Some(pk) = self.pending_keys.get(index as usize) {
            pk.store(0, std::sync::atomic::Ordering::Release);
        }
        if key == 0 {
            return;
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.cpu(index)),
            None => null_view(self.cpu(index)),
        }
        self.keep(index, None);
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.slots.remove(&index).is_some() {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// Whether descriptor writes and queued uploads on recently tabled
    /// placed-texture slots keep their span tracking and stay in the queue
    /// until an upload actually lands (`VICTORY_TABLED_PLACED=0`: old
    /// behaviour).
    pub(crate) fn tabled_placed() -> bool {
        tabled_placed()
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    #[cfg(test)]
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        self.queue_texture_with(index, texture, seen, frame, None);
    }

    fn queue_texture_with<'a>(
        &'a self, index: u32, texture: bool, seen: bool, frame: u64,
        batch: Option<(&mut Option<MutexGuard<'a, TextureQueue>>, bool, bool)>,
    ) {
        if PUBLISHING.get() {
            return;
        }
        if !texture {
            MirrorTracking::update(batch, &self.textures, |textures| textures.remove(index));
            return;
        }
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        MirrorTracking::update(batch, &self.textures, |textures| if !read_now {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
            if !seen && due == 0 && crate::texture::at_once() {
                TEXTURE_READY_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            textures.remove(index);
        });
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        let buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        buffers.indices.iter().copied().collect()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    #[allow(dead_code)]
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.take_changed_with_keys()
            .into_iter()
            .map(|(index, _)| index)
            .collect()
    }

    /// Lock-free check whether any shard has queued buffer slot changes.
    pub(crate) fn has_buffer_changes(&self) -> bool {
        self.changed_shards.load(std::sync::atomic::Ordering::Acquire) != 0
    }

    /// Drains queued buffer slot changes across dirty shards only, pairing each
    /// slot with its currently cached view key (`0` if not yet cached).
    pub(crate) fn take_changed_with_keys(&self) -> Vec<(u32, u64)> {
        let mut mask = self.changed_shards.load(std::sync::atomic::Ordering::Acquire);
        if mask == 0 || self.buffer_shards.is_empty() {
            return Vec::new();
        }
        if let Some(changes) = &self.joined_buffer_changes {
            return self.take_joined_buffer_changes(changes);
        }
        let mut out = Vec::new();
        while mask != 0 {
            let s = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.changed_shards
                .fetch_and(!(1u64 << s), std::sync::atomic::Ordering::AcqRel);
            let mut shard = self.buffer_shards[s]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let BufferPassShard { changed, slots, .. } = &mut *shard;
            for index in changed.drain() {
                let stored_key = slots.get(&index).map_or(0, |e| e.0);
                out.push((index, stored_key));
            }
        }
        out
    }

    /// Drains buffer view slots whose memory had no host copy when last checked.
    pub(crate) fn take_unbacked(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for shard in &self.buffer_shards {
            let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
            out.extend(shard.unbacked.drain());
        }
        out
    }

    /// Increments and returns the previous per-frame buffer pass counter.
    pub(crate) fn next_buffer_pass(&self) -> u64 {
        self.buffer_passes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn buffer_pass_due(&self, frame: u64) -> bool {
        self.buffer_frame.load(std::sync::atomic::Ordering::Acquire) <= frame
    }

    pub(crate) fn begin_buffer_frame(&self, frame: u64) -> bool {
        self.buffer_frame.fetch_max(frame + 1, std::sync::atomic::Ordering::AcqRel) <= frame
    }

    /// Clears cached buffer-pass slots across all shards (`VICTORY_HEAP_INCREMENTAL_PASS=0`).
    pub(crate) fn clear_buffer_pass_state(&self) {
        for shard in &self.buffer_shards {
            let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
            shard.slots.clear();
            shard.unbacked.clear();
            shard.cached_spans.clear();
            shard.spans_dirty = false;
        }
    }

    /// Validates cached buffer slots without re-mirroring unchanged live slots.
    /// Returns slots whose handle changed, host descriptor is not made, or
    /// resource was released (`forget_epoch` changed).
    pub(crate) fn stale_slots_in_shards(&self, heap: &super::Heap, part: Option<usize>) -> Vec<(u32, u64)> {
        let epoch = super::forget_epoch();
        let check_all_live = part.is_none()
            && self.last_forget_epoch.swap(epoch, std::sync::atomic::Ordering::AcqRel) != epoch;
        let mut stale = Vec::new();
        let mut maybe_live: Vec<(u32, u64)> = Vec::new();
        for (i, shard) in self.buffer_shards.iter().enumerate() {
            if part.is_some_and(|part| i % 16 != part) {
                continue;
            }
            let (entries, check_live): (Vec<(u32, u64)>, bool) = {
                let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
                let check_live = if part.is_some() {
                    std::mem::replace(&mut shard.forget_epoch, epoch) != epoch
                } else {
                    check_all_live
                };
                (shard.slots.iter().map(|(&idx, &(key, _))| (idx, key)).collect(), check_live)
            };
            for (index, stored_key) in entries {
                let Some(handle) = heap.handle(index) else {
                    stale.push((index, 0));
                    continue;
                };
                // SAFETY: the handle is a descriptor slot in title memory.
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                let key = if tag == VIEW_TAG {
                    u64::from(generation) << 32 | u64::from(i)
                } else {
                    0
                };
                if key == 0 || key != stored_key || !self.is_made_key(index, key) {
                    stale.push((index, 0));
                } else if check_live {
                    maybe_live.push((index, key));
                }
            }
        }
        if !maybe_live.is_empty() {
            let keys: Vec<u64> = maybe_live.iter().map(|&(_, k)| k).collect();
            for ((index, _), live) in maybe_live.into_iter().zip(super::keys_live(&keys)) {
                if !live {
                    stale.push((index, 0));
                }
            }
        }
        stale
    }

    /// Applies resolved `(index, key, range)` updates into each slot's shard,
    /// optionally merging updated spans into `touched`.
    pub(crate) fn apply_buffer_updates(
        &self,
        updates: Vec<HeapBufferUpdate>,
        mut touched: Option<&mut std::collections::HashMap<usize, HeapBufferRange>>,
        delta: bool,
        grouped: bool,
    ) {
        if self.buffer_shards.is_empty() || updates.is_empty() {
            return;
        }
        if grouped {
            // Mid-list changes are drained in shard order and the slot
            // scan preserves it. Apply each run with one lock and no
            // per-shard vector. Frame candidates are sorted by slot instead.
            let mut updates = updates.into_iter().peekable();
            while let Some(update) = updates.next() {
                let s = slot_shard(update.0);
                let mut shard = self.buffer_shards[s].lock().unwrap_or_else(|e| e.into_inner());
                shard.apply_update(update, touched.as_deref_mut(), delta);
                while let Some(update) = updates.next_if(|update| slot_shard(update.0) == s) {
                    shard.apply_update(update, touched.as_deref_mut(), delta);
                }
            }
            return;
        }
        let mut by_shard: [Vec<HeapBufferUpdate>; SLOT_SHARDS] = std::array::from_fn(|_| Vec::new());
        for item in updates {
            by_shard[slot_shard(item.0)].push(item);
        }
        for (s, items) in by_shard.into_iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let mut shard = self.buffer_shards[s]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for update in items {
                shard.apply_update(update, touched.as_deref_mut(), delta);
            }
        }
    }

    /// Builds the per-shadow spans across all shards, recomputing a shard's
    /// cached summary only when its slots changed.
    pub(crate) fn frame_buffer_spans(
        &self,
    ) -> (u32, std::collections::HashMap<usize, HeapBufferRange>) {
        let mut views = 0u32;
        let mut spans: std::collections::HashMap<usize, HeapBufferRange> =
            std::collections::HashMap::new();
        for shard in &self.buffer_shards {
            let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
            views += shard.slots.len() as u32;
            if shard.spans_dirty {
                let mut per_shadow: std::collections::HashMap<usize, HeapBufferRange> =
                    std::collections::HashMap::new();
                for (_, (shadow, from, to)) in shard.slots.values() {
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    let span = per_shadow
                        .entry(key)
                        .or_insert_with(|| (shadow.clone(), *from, *to));
                    span.1 = span.1.min(*from);
                    span.2 = span.2.max(*to);
                }
                shard.cached_spans = per_shadow;
                shard.spans_dirty = false;
            }
            for (shadow, from, to) in shard.cached_spans.values() {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let span = spans
                    .entry(key)
                    .or_insert_with(|| (shadow.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
        }
        (views, spans)
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]): out of the queue of textures already, their host
    /// slots are the caller's to make null (it holds `made`).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<u32> {
        self.note_buffer_update(index, view, seen, false)
    }

    #[cfg(test)]
    pub(crate) fn note_test_slot(&self, index: u32, view: &View) -> Vec<u32> {
        self.note_buffer(index, Some(view), false)
    }

    fn note_buffer_update(&self, index: u32, view: Option<&View>, seen: bool, tracked_buffer: bool) -> Vec<u32> {
        self.note_slot_metadata(index, view, seen, tracked_buffer, None, None)
    }

    fn note_slot_metadata<'a>(
        &'a self, index: u32, view: Option<&View>, seen: bool, tracked_buffer: bool,
        mut batch: Option<&mut MirrorTracking<'a>>,
        cached: Option<(&mut BufferMetadataCache, u64)>,
    ) -> Vec<u32> {
        let _metadata = heap_apply_step(Stage::HeapApplyMetadata);
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            _ => false,
        };
        self.queue_texture_with(
            index, texture, seen, crate::frame::current(),
            batch.as_mut().map(|b| (&mut b.textures, b.timing, b.joined_profile)),
        );
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let keep_placed = tabled_placed();
        let is_placed_texture = matches!(
            view,
            Some(View::Placed(false, resource, _)) if resource[0] != 1
        );
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1
                    && (!self.tabled_lately(index, crate::frame::current())
                        || (keep_placed && !seen)) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held_levels = crate::resource::held_only();
                let first = if held_levels { crate::resource::first_mip(desc) } else { desc[4] };
                let held = (first > 0 && held_levels)
                    .then(|| crate::resource::placed_bytes_from(resource, first))
                    .flatten();
                Some((resource, at, first, held.map_or(u64::MAX, |held| at.saturating_add(held))))
            }
            _ => None,
        };
        let stale = if self.quick_mirror && placed_view.is_none() && !self.spanned.contains(index) {
            Vec::new()
        } else {
            MirrorTracking::update(
                batch.as_mut().map(|b| (&mut b.placed, b.timing, b.joined_profile)),
                &self.placed,
                |placed| {
                    let span = placed_view.and_then(|(resource, start, first, held)| {
                        Some((start, start.saturating_add(placed.bytes(resource)?), first, held))
                    });
                    match span {
                        Some((start, end, first, held)) => {
                            note_texture_span(start, end);
                            placed.rule = stale_rule();
                            if self.quick_mirror {
                                self.spanned.put(index);
                            }
                            let stale = placed.note(index, start, end, !seen);
                            placed.shows(index, first, held);
                            stale
                        }
                        None if keep_placed && is_placed_texture && seen => Vec::new(),
                        None => {
                            placed.forget(index);
                            if self.quick_mirror {
                                self.spanned.remove(index);
                            }
                            Vec::new()
                        }
                    }
                },
            )
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            MirrorTracking::update(
                batch.as_mut().map(|b| (&mut b.textures, b.timing, b.joined_profile)), &self.textures, |textures| {
                    for &slot in &stale {
                        textures.remove(slot);
                    }
                },
            );
        }
        let addresses = self.addresses.get();
        let strides = self.strides.is_some() && index < victory_shader::emit::SLOT_STRIDES_COUNT;
        let buffer = match cached {
            Some((cache, key)) => cache.get(key, view, strides, addresses.is_some()),
            None => SlotBufferMetadata::new(view, strides, addresses.is_some()),
        };
        let stride = buffer.stride;
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // dword, either value is one the slot had).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(buffer.stride_word) };
        }
        if let Some((_, mapping)) = addresses {
            self.write_slot_address(index, *mapping, buffer.address);
        }
        let (was, membership_changed) = if tracked_buffer {
            // Both records describe placed buffers. Under the made-slot lock
            // their membership is unchanged and neither is an acceleration SRV.
            (true, false)
        } else {
            MirrorTracking::update(
                batch.as_mut().map(|b| (&mut b.buffers, b.timing, b.joined_profile)),
                &self.buffers,
                |buffers| {
                    let location = buffer.acceleration;
                    let previous = if let Some(location) = location {
                        buffers.acceleration.insert(index, location)
                    } else {
                        buffers.acceleration.remove(&index)
                    };
                    if previous != location {
                        buffers.acceleration_locations = None;
                    }
                    if stride.is_some() {
                        let inserted = buffers.indices.insert(index);
                        (true, inserted)
                    } else {
                        let removed = buffers.indices.remove(&index);
                        (removed, removed)
                    }
                },
            )
        };
        // A draw-time `mirror(..., true)` on a slot already tracked in
        // `buffers.indices` (because the non-draw write already queued it)
        // must not re-insert `index` into `changed`, which made `heap_buffers`
        // re-process every newly written slot a second time.
        if was && (!seen || membership_changed) {
            if let Some(changes) = batch.and_then(|b| b.changes.as_mut()) {
                changes.push(index);
            } else {
                self.mark_buffer_change(index);
            }
        }
        stale
    }

    fn write_slot_address(&self, index: u32, mapping: usize, address: u64) {
        // SAFETY: slot indices below `self.count` fit in the allocated table.
        unsafe { (mapping as *mut u64).add(index as usize + 2).write_volatile(address) };
    }

    fn mark_buffer_change(&self, index: u32) {
        if let Some(changes) = &self.joined_buffer_changes {
            self.mark_joined_buffer_changes(changes, std::iter::once(index));
            return;
        }
        let s = slot_shard(index);
        if let Some(shard) = self.buffer_shards.get(s) {
            heap_apply_lock(shard).changed.insert(index);
            self.changed_shards
                .fetch_or(1u64 << s, std::sync::atomic::Ordering::Release);
        }
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = crate::record_timing::lock_timed(&self.next);
        if guard.parallel {
            let given = guard.release_bitmap(at as usize, n as usize, self.dynamic as usize);
            if given > 0 {
                self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
                self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            }
            return;
        }
        let end = (at + n).min(self.dynamic) as usize;
        if let Some(slots) = guard.taken.get_mut(at as usize..end) {
            let given = slots.iter().filter(|taken| **taken).count() as u32;
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            slots.fill(false);
        }
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let kept = make(view, self.cpu(index));
        if kept.is_none() {
            null_for(view, self.cpu(index));
        }
        self.keep(index, kept.flatten());
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        self.make_null_slot(index, false);
    }

    fn make_null_slot(&self, index: u32, cache: bool) {
        self.quick_is(index, 0);
        let _make = heap_apply_step(Stage::HeapApplyMake);
        let at = self.cpu(index);
        if self.sampler {
            copy_mirror_template(cache, true, NULL_SAMPLER_TEMPLATE, at, null_sampler);
        } else {
            copy_mirror_template(cache, false, NULL_SRV_TEMPLATE, at, null_view);
        }
        self.keep(index, None);
    }

    /// [`HostHeap::make_at`] for a dynamic slot whose host resource the
    /// caller holds for as long as the slot is its own
    /// (`VICTORY_TABLE_REUSE=1`): returned instead of kept in the slot, so
    /// the slot table's lock is not taken. A slot that still keeps a
    /// resource from an earlier owner lets go of it.
    pub(crate) fn make_held(&self, index: u32, view: &View) -> Option<ID3D12Resource> {
        let kept = make(view, self.cpu(index));
        if kept.is_none() {
            null_for(view, self.cpu(index));
        }
        self.unkeep(index);
        kept.flatten()
    }

    /// [`HostHeap::make_null`] for a dynamic slot held as by
    /// [`HostHeap::make_held`].
    pub(crate) fn make_null_held(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        self.unkeep(index);
    }

    /// Makes dynamic slot `index` a null raw buffer view (used for constant
    /// buffer fallbacks when `VICTORY_PORT_CBV=1`).
    pub(crate) fn make_null_raw(&self, index: u32, held: bool) {
        null_buffer_view(self.cpu(index));
        if held {
            self.unkeep(index);
        } else {
            self.keep(index, None);
        }
    }

    /// Renderer port 5 (`crate::port_cbv`): makes dynamic slot `index` show the
    /// constant buffer of `size` bytes at `gpu` of `buffer` (title memory in
    /// place) as a raw SRV without copying. Returns `false` if the address is
    /// not 16-byte aligned or has no room; the caller copies as before.
    pub(crate) fn constant_raw_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) -> bool {
        let Some(host) = host() else { return false };
        let Some(raw) = constant_raw_desc(buffer, gpu, size) else { return false };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), self.cpu(index)) };
        self.keep(index, Some(buffer.clone()));
        true
    }

    /// [`HostHeap::constant_raw_at`] for a dynamic slot held by the caller
    /// (`VICTORY_TABLE_REUSE=1`).
    pub(crate) fn constant_raw_held(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) -> Option<ID3D12Resource> {
        let host = host()?;
        let raw = constant_raw_desc(buffer, gpu, size)?;
        self.unkeep(index);
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), self.cpu(index)) };
        Some(buffer.clone())
    }

    /// Makes dynamic slot `index` show a constant buffer (raw SRV when
    /// `VICTORY_PORT_CBV=1`, CBV otherwise), either keeping `buffer` on the
    /// heap (`held = false`) or returning it to the caller (`held = true`).
    pub(crate) fn constant_at_mode(
        &self,
        index: u32,
        buffer: Option<&ID3D12Resource>,
        gpu: u64,
        size: u32,
        held: bool,
    ) -> Option<ID3D12Resource> {
        if crate::port_cbv::on() {
            if let Some(buf) = buffer
                && let Some(host) = host()
                && let Some(raw) = constant_raw_desc(buf, gpu, size)
            {
                if held {
                    self.unkeep(index);
                }
                // SAFETY: a slot of our heap and a live buffer covering the range.
                unsafe { host.device.CreateShaderResourceView(buf, Some(&raw), self.cpu(index)) };
                if !held {
                    self.keep(index, Some(buf.clone()));
                }
                return Some(buf.clone());
            }
            self.make_null_raw(index, held);
            return None;
        }
        if held {
            self.constant_held(index, gpu, size);
        } else {
            self.constant_at(index, gpu, size);
        }
        None
    }

    /// [`HostHeap::constant_at`] for a dynamic slot held as by
    /// [`HostHeap::make_held`].
    pub(crate) fn constant_held(&self, index: u32, gpu: u64, size: u32) {
        self.unkeep(index);
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: size.next_multiple_of(256),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.cpu(index))
        };
    }

    /// Lets go of what slot `index` keeps, if it keeps anything (checked
    /// without the lock).
    fn unkeep(&self, index: u32) {
        if self
            .kept_has
            .get(index as usize)
            .is_some_and(|has| has.load(std::sync::atomic::Ordering::Acquire))
        {
            self.keep(index, None);
        }
    }

    /// [`HostHeap::mirror`], answered without the made-slots lock when slot
    /// `index` was made from the very record the title has at `handle` now
    /// (its view index and generation): then `mirror` would make nothing
    /// and return that record's view (`VICTORY_TABLE_REUSE=1`).
    pub(crate) fn mirror_known(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if for_draw {
            if let Some(af) = &self.ahead_fix {
                af.fix_on_lane(self, index, handle);
            }
            if let Some(ac) = &self.ahead_check {
                ac.check_on_lane(self, index, handle);
            }
        }
        if let Some((i, generation)) = self.known_record(index, handle)
            && let Some(view) = view_at(i, generation)
            && !(for_draw && self.quick_mirror && self.buffer_backing_stale(index, &view))
        {
            return Some(view);
        }
        self.mirror(index, handle, for_draw)
    }

    pub(crate) fn is_made_buffer_key(&self, index: u32, handle: u64, key: u64) -> bool {
        if let Some(af) = &self.ahead_fix {
            af.fix_on_lane(self, index, handle);
        }
        self.is_made_key(index, key)
    }

    /// Whether an ahead round is tracking slots of this heap
    /// (`VICTORY_HEAP_AHEAD_FIX=1`). Callers skip the re-check when it is not.
    pub(crate) fn ahead_fix_on(&self) -> bool {
        self.ahead_fix.is_some()
    }

    /// Drops a slot mirrored ahead when its view is not the one a submit-time
    /// mirror would keep. False when the fix is off, the slot is not tracked,
    /// or the tracked view is still right (it stays tracked). True means made
    /// and kept state for `index` was cleared; the caller rebuilds the slot.
    pub(crate) fn revalidate_ahead(&self, index: u32, handle: u64) -> bool {
        self.ahead_fix
            .as_ref()
            .is_some_and(|af| af.fix_on_lane(self, index, handle))
    }

    pub(super) fn made_key_readonly(&self, index: u32) -> u64 {
        self.made_keys
            .get(index as usize)
            .map_or(0, |mk| mk.load(std::sync::atomic::Ordering::Acquire))
    }

    pub(super) fn kept_has_readonly(&self, index: u32) -> bool {
        self.kept_has
            .get(index as usize)
            .is_some_and(|has| has.load(std::sync::atomic::Ordering::Acquire))
    }

    pub(super) fn kept_raw_readonly(&self, index: u32) -> usize {
        if !self.kept_has_readonly(index) {
            return 0;
        }
        self.kept[slot_shard(index)]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(index)
            .map_or(0, |r| windows::core::Interface::as_raw(r) as usize)
    }

    /// Clears `made`, `made_keys`, `quick`, `pending_keys`, and `kept` for
    /// `index` under the `made` lock so the next mirror rebuilds it cleanly.
    pub(super) fn drop_ahead_slot(&self, index: u32) {
        if index >= self.count {
            return;
        }
        let (made, local) = self.made_slot(index);
        let mut made = crate::record_timing::lock_timed(made);
        self.quick_is(index, 0);
        if let Some(slot) = made.get_mut(local) {
            *slot = 0;
        }
        if let Some(mk) = self.made_keys.get(index as usize) {
            mk.store(0, std::sync::atomic::Ordering::Release);
        }
        if let Some(pk) = self.pending_keys.get(index as usize) {
            pk.store(0, std::sync::atomic::Ordering::Release);
        }
        self.keep(index, None);
    }

    /// Drops `index` to a null descriptor and clears any kept resource.
    pub(super) fn unmake_slot(&self, index: u32) {
        if index >= self.count {
            return;
        }
        let (made, local) = self.made_slot(index);
        let mut made = crate::record_timing::lock_timed(made);
        let had_kept = self.kept_has_readonly(index);
        if made.get(local).is_some_and(|&key| key != 0) {
            self.unmake(&mut made, index, local);
        } else {
            self.quick_is(index, 0);
            if let Some(mk) = self.made_keys.get(index as usize) {
                mk.store(0, std::sync::atomic::Ordering::Release);
            }
            if let Some(pk) = self.pending_keys.get(index as usize) {
                pk.store(0, std::sync::atomic::Ordering::Release);
            }
            if had_kept {
                self.keep(index, None);
            }
        }
    }

    pub(super) fn remirror_after_ahead(&self, index: u32, handle: u64) {
        self.mirror_slot(
            index,
            handle,
            false,
            None,
            true,
            crate::texture::show_after(),
            MirrorApply::Plain,
        );
    }

    pub(super) fn sync_copied_slot(&self, index: u32, record: Option<&[u8]>) {
        if index >= self.count {
            return;
        }
        let step = if self.sampler { 16 } else { 32 };
        let slot = index as usize;
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = copied.get_mut(slot) {
                *entry = match record {
                    Some(bytes) => record_print(&bytes[..step.min(bytes.len())]) | 1,
                    None => 0,
                };
            }
        }
        let offset = slot * step;
        {
            let mut cache = self.copied_bytes.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(dst) = cache.get_mut(offset..offset + step) {
                match record {
                    Some(bytes) if bytes.len() >= step => dst.copy_from_slice(&bytes[..step]),
                    _ => dst.fill(0),
                }
            }
        }
        {
            let mut lean = self.lean_records.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(dst) = lean.0.get_mut(offset..offset + step) {
                match record {
                    Some(bytes) if bytes.len() >= step => dst.copy_from_slice(&bytes[..step]),
                    _ => dst.fill(0),
                }
            }
        }
    }

    /// The record (view index, generation) at `handle`, if slot `index` is
    /// made from it already.
    fn known_record(&self, index: u32, handle: u64) -> Option<(u32, u32)> {
        if index >= self.count {
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let hit = if self.quick_mirror {
            self.is_quick_key(index, key)
        } else {
            self.is_made_key(index, key)
        };
        (tag == VIEW_TAG && hit).then_some((i, generation))
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        if resource.is_none()
            && (heap_lock_free() || crate::draw::table_cache())
            && self
                .kept_has
                .get(index as usize)
                .is_some_and(|has| !has.load(std::sync::atomic::Ordering::Acquire))
        {
            return;
        }
        // Update `kept_has` under the shard lock so concurrent updates on a
        // slot cannot leave `kept_has` out of sync with `kept`.
        // Release `kept` before retiring `old` so `kept` never nests with `RETIRED`.
        let old = {
            let mut kept = {
                let _lock = heap_apply_step(Stage::HeapApplyLock);
                crate::record_timing::lock_timed(&self.kept[slot_shard(index)])
            };
            if let Some(has) = self.kept_has.get(index as usize) {
                has.store(resource.is_some(), std::sync::atomic::Ordering::Release);
            }
            kept.set(index, self.count, resource)
        };
        if let Some(old) = old {
            crate::host::retire(old);
        }
    }

    /// Lock-free check whether persistent slot `index` currently holds a made
    /// host view for `key`.
    pub(crate) fn is_made_key(&self, index: u32, key: u64) -> bool {
        key != 0
            && self
                .made_keys
                .get(index as usize)
                .is_some_and(|mk| mk.load(std::sync::atomic::Ordering::Acquire) == key)
    }

    #[inline]
    fn is_quick_key(&self, index: u32, key: u64) -> bool {
        self.quick_mirror
            && key != 0
            && self
                .quick
                .get(index as usize)
                .is_some_and(|qk| qk.load(std::sync::atomic::Ordering::Acquire) == key)
    }

    /// Updates the lock-free `quick` key for persistent slot `index`.
    /// Must be cleared (`0`) before changing the slot and set only after the
    /// descriptor and kept resource are updated under the `made` lock.
    #[inline]
    pub(super) fn quick_is(&self, index: u32, key: u64) {
        if self.quick_mirror
            && let Some(qk) = self.quick.get(index as usize)
        {
            qk.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    #[inline]
    fn made_slot(&self, index: u32) -> (&Mutex<Vec<u64>>, usize) {
        // The number of shards is fixed for the life of the heap.
        let shards = self.made.len();
        (&self.made[index as usize & (shards - 1)], index as usize >> shards.trailing_zeros())
    }

    /// Lock-free check whether persistent slot `index` currently holds a
    /// deferred (`later = true`) null buffer view for `key`.
    fn is_pending_key(&self, index: u32, key: u64) -> bool {
        key != 0
            && self
                .pending_keys
                .get(index as usize)
                .is_some_and(|pk| pk.load(std::sync::atomic::Ordering::Acquire) == key)
    }

    /// Unmakes every persistent slot (`< count`) currently pinning any host
    /// resource whose raw COM pointer is in `targets`. Preserves the lock order
    /// `made` -> `kept` (`mirror`) per shard after scanning `kept` shards.
    pub(crate) fn unmake_pinned_slots(&self, targets: &std::collections::HashSet<usize>) -> u64 {
        if self.sampler || targets.is_empty() {
            return 0;
        }
        let mut candidates = Vec::new();
        for shard in &self.kept {
            candidates.extend(
                shard
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .slots_for(targets),
            );
        }
        if candidates.is_empty() {
            return 0;
        }
        let mut unmade = 0u64;
        let mut retired = Vec::new();
        for index in candidates {
            let (made, local) = self.made_slot(index);
            let mut made = crate::record_timing::lock_timed(made);
            let mut kept = self.kept[slot_shard(index)].lock().unwrap_or_else(|e| e.into_inner());
            let still_target = kept
                .get(index)
                .is_some_and(|r| targets.contains(&(windows::core::Interface::as_raw(r) as usize)));
            if !still_target {
                continue;
            }
            self.quick_is(index, 0);
            let key = made.get_mut(local).map_or(0, std::mem::take);
            if let Some(mk) = self.made_keys.get(index as usize) {
                mk.store(0, std::sync::atomic::Ordering::Release);
            }
            if let Some(pk) = self.pending_keys.get(index as usize) {
                pk.store(0, std::sync::atomic::Ordering::Release);
            }
            if key != 0 {
                match view_at(key as u32, (key >> 32) as u32) {
                    Some(view) => null_for(&view, self.cpu(index)),
                    None => null_view(self.cpu(index)),
                }
            } else {
                null_view(self.cpu(index));
            }
            if let Some(has) = self.kept_has.get(index as usize) {
                has.store(false, std::sync::atomic::Ordering::Release);
            }
            if let Some(old) = kept.set(index, self.count, None) {
                retired.push(old);
            }
            if !super::is_ahead_round()
                && let Some(af) = &self.ahead_fix
            {
                af.forget(index);
            }
            unmade += 1;
        }
        for old in retired {
            crate::host::retire(old);
        }
        unmade
    }

    /// Rebuilds every persistent slot (`< count`) currently pinning `old_raw`
    /// from its recorded title view, swapping it to the texture's new host copy
    /// and retiring the old resource reference.
    pub(crate) fn remake_slots_for_resource(&self, old_raw: usize) -> u64 {
        if self.sampler || old_raw == 0 {
            return 0;
        }
        let targets = std::collections::HashSet::from([old_raw]);
        let mut candidates = Vec::new();
        for shard in &self.kept {
            candidates.extend(
                shard
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .slots_for(&targets),
            );
        }
        if candidates.is_empty() {
            return 0;
        }
        let mut swapped = 0u64;
        for index in candidates {
            let (made, local) = self.made_slot(index);
            let mut made = crate::record_timing::lock_timed(made);
            let still_old = self.kept[slot_shard(index)]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(index)
                .is_some_and(|r| windows::core::Interface::as_raw(r) as usize == old_raw);
            if !still_old {
                continue;
            }
            let key = made.get(local).copied().unwrap_or(0);
            if key == 0 {
                continue;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            let slot = self.title_start.get().map(|start| (start + u64::from(index) * 32, key));
            let mut deferred = false;
            self.quick_is(index, 0);
            let kept = make_checked(&view, self.cpu(index), crate::texture::show_after(), false, slot, &mut deferred);
            if deferred {
                self.quick_is(index, key);
                continue;
            }
            if kept.is_none() {
                null_for(&view, self.cpu(index));
                made[local] = 0;
                if let Some(mk) = self.made_keys.get(index as usize) {
                    mk.store(0, std::sync::atomic::Ordering::Release);
                }
            }
            let made_live = kept.is_some();
            self.keep(index, kept.flatten());
            if made_live {
                self.quick_is(index, key);
            }
            if !super::is_ahead_round()
                && let Some(af) = &self.ahead_fix
            {
                af.forget(index);
            }
            swapped += 1;
        }
        swapped
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.cpu(index))
        };
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.cpu(index));
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
        self.keep(index, Some(buffer.clone()));
    }

    pub(crate) fn raw_page_views(&self, copies: &[std::sync::Arc<crate::shadow::Shadow>]) -> Option<(u32, u32)> {
        let mut run = self.raw_pages.lock().unwrap_or_else(|e| e.into_inner());
        let requested = u32::try_from(copies.len()).ok()?;
        let needed = requested.saturating_add(1);
        if run.as_ref().is_none_or(|r| needed > r.slots && r.slots < self.dynamic) {
            let slots = needed
                .checked_next_power_of_two()
                .unwrap_or(u32::MAX)
                .max(FIRST_RAW_PAGE_SLOTS)
                .min(self.dynamic);
            let reservation = self.dynamic(slots).map(|base| (base, slots)).or_else(|| {
                // An already fragmented heap can still expose a prefix on its
                // first bind. Subsequent binds retry growth as lists release slots.
                let small = needed.min(FIRST_RAW_PAGE_SLOTS);
                if run.is_some() || small >= slots {
                    return None;
                }
                self.dynamic(small).map(|base| (base, small))
            });
            if let Some((base, slots)) = reservation {
                self.null_raw_uav_at(base);
                if let Some(old) = run.as_ref() {
                    tracing::info!(previous = old.slots, slots, "grew raw memory descriptor run");
                }
                *run = Some(RawPageRun {
                    base,
                    slots,
                    populated: 0,
                });
            }
        }
        let run = run.as_mut()?;
        let count = requested.min(run.slots - 1);
        if count < requested {
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| {
                tracing::warn!(
                    requested,
                    count,
                    "raw memory bindings are limited by the available descriptor heap"
                );
            });
        }
        for (n, shadow) in copies[..count as usize].iter().enumerate().skip(run.populated as usize) {
            // Directory offsets are relative to resource byte zero. An adopted
            // buffer's byte zero is the tile start, so the width covers the in-tile offset.
            let card = shadow.card_resource();
            let resource = card.as_ref().unwrap_or(&shadow.buffer);
            let width = shadow.card_width();
            self.raw_uav_at(run.base + 1 + n as u32, resource, 0, width);
        }
        run.populated = run.populated.max(count);
        Some((run.base, count))
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        let start = if crate::draw::draw_state_cache() {
            self.gpu
        } else {
            // SAFETY: a live shader-visible heap.
            unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr }
        };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory (the list's own, which it holds).
    pub(crate) fn constant_at(&self, index: u32, gpu: u64, size: u32) {
        self.keep(index, None);
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: size.next_multiple_of(256),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.cpu(index))
        };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// For a slot on a page of the title's heap that changed with no call
    /// (`super::sync_heaps`: the title copies records into its heap as
    /// bytes): [`HostHeap::mirror`], if the `bytes` bytes of the record at
    /// `handle` are not the ones this last saw there. True if it did.
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    /// `record`: the record's bytes as the caller read them (through the
    /// kernel, which fails on a page the title unmapped meanwhile where a
    /// read in place would fault: the title unmaps heap pages too).
    pub(crate) fn mirror_copied(
        &self, index: u32, handle: u64, record: &[u8],
        mut mirrored: impl FnMut(u32, u64, &[u8]),
    ) -> bool {
        if index >= self.count {
            return false;
        }
        // A slot draws read through a table lately is left to its draws,
        // as the passes over slots picked by index leave it
        // (`texture_slots_remapped`, `slots_written_under`): the title
        // writes its per-draw tables into the same heap every frame, and
        // each draw makes what its table shows in a slot of its own. Those
        // were most of the 26,000 to 43,000 records a frame this pass
        // mirrored in run 200 and in the play session after it, each then
        // made and brought up to date once more by the pass over buffer
        // views (some 50 ms a frame). `VICTORY_HEAP_SYNC_TABLES=1`: they
        // are mirrored too, as in run 200.
        if !sync_tables() && self.tabled_lately(index, crate::frame::current()) {
            COPIED_TABLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        let n = record.len();
        // Never 0, which is "never looked at". (A multiply-and-fold over
        // the record's words: BLAKE3 here was most of the 35 to 42 ms a
        // frame this pass took over some 250,000 to 300,000 records, run
        // 200.)
        let print = record_print(record) | 1;
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if copied.is_empty() {
                copied.resize(self.count as usize, 0);
            }
            let Some(last) = copied.get_mut(index as usize) else {
                return false;
            };
            // A slot never looked at that holds nothing: as it was.
            if *last == print || (*last == 0 && record[..n].iter().all(|&b| b == 0)) {
                return false;
            }
            *last = print;
        }
        let _apply = crate::record_timing::Scope::begin(Stage::HeapSyncApply);
        let timing = crate::record_timing::enabled();
        let _counts = HeapApplyRange::begin(timing, 1);
        self.apply_range_slot(index, handle, record, mirror_apply_mode(), timing, &mut mirrored);
        true
    }

    /// [`HostHeap::mirror_copied`] for the slots of one changed range of the
    /// title's heap at once (`VICTORY_MIRROR_PAGES=1`): `slots` holds each
    /// slot's index, handle and where its record lies in `bytes`. The
    /// table of records last seen is locked once for the range, not once
    /// a slot, and the slots whose record is new are then mirrored one by
    /// one, in order, as before ([`HostHeap::mirror`] does not look at that
    /// table, so the answers are the ones slot by slot would give). Calls
    /// `mirrored` with each slot it mirrored.
    pub(crate) fn mirror_copied_range(
        &self,
        slots: &[(u32, u64, usize)],
        bytes: &[u8],
        step: usize,
        mut mirrored: impl FnMut(u32, u64, &[u8]),
    ) -> u64 {
        let frame = crate::frame::current();
        let tables = sync_tables();
        let mut due: Vec<(u32, u64, usize)> = Vec::with_capacity(slots.len());
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if copied.is_empty() {
                copied.resize(self.count as usize, 0);
            }
            for &(index, handle, at) in slots {
                if index >= self.count {
                    continue;
                }
                let Some(record) = bytes.get(at..at + step) else {
                    continue;
                };
                // As `mirror_copied`: a slot draws read through a table
                // lately is left to its draws.
                if !tables && self.tabled_lately(index, frame) {
                    COPIED_TABLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                let Some(last) = copied.get_mut(index as usize) else {
                    continue;
                };
                // A slot never looked at that holds nothing, before the
                // record's print is made: as it was.
                if *last == 0 && record.iter().all(|&b| b == 0) {
                    continue;
                }
                let print = record_print(record) | 1;
                if *last == print {
                    continue;
                }
                *last = print;
                due.push((index, handle, at));
            }
        }
        let _apply = crate::record_timing::Scope::begin(crate::record_timing::Stage::HeapSyncApply);
        let mode = mirror_apply_mode();
        let timing = crate::record_timing::enabled();
        let _counts = HeapApplyRange::begin(timing, due.len());
        for &(index, handle, at) in &due {
            self.apply_range_slot(index, handle, &bytes[at..at + step], mode, timing, &mut mirrored);
        }
        due.len() as u64
    }

    /// Compares the accepted spans directly with the last complete records.
    /// A tabled slot leaves its cached bytes alone, so it can still be
    /// mirrored later if it stops being tabled. Apply changes in snapshot
    /// order to preserve the effects of mirrors on other slots.
    pub(super) fn mirror_copied_spans<const STEP: usize>(
        &self,
        base: usize,
        bytes: &[u8],
        spans: impl Iterator<Item = (u32, usize, usize)>,
        due: &mut Vec<(u32, usize)>,
        mode: MirrorApply,
        mut mirrored: impl FnMut(u32, u64, &[u8]),
    ) -> u64 {
        #[cfg(test)]
        if mode == MirrorApply::Parallel {
            let mut work = lean::Work::new();
            let mut on_mirror = |i, handle, record: &[u8], _| mirrored(i, handle, record);
            work.capture::<STEP>(self, spans, base, bytes, false, &mut on_mirror);
            return work.finish::<STEP>(self, &mut on_mirror);
        }
        use std::sync::atomic::Ordering::Relaxed;
        let frame = crate::frame::current();
        let tables = sync_tables();
        let mut tabled = 0;
        due.clear();
        {
            let mut cache = self.copied_bytes.lock().unwrap_or_else(|e| e.into_inner());
            if cache.is_empty() {
                cache.resize(self.count as usize * STEP, 0);
            }
            for (first, at, count) in spans {
                let offset = first as usize * STEP;
                let (old, _) = cache[offset..offset + count * STEP].as_chunks_mut::<STEP>();
                let (new, _) = bytes[at..at + count * STEP].as_chunks::<STEP>();
                for (i, (old, new)) in old.iter_mut().zip(new).enumerate() {
                    let index = first + i as u32;
                    if !tables && self.tabled_lately(index, frame) {
                        tabled += 1;
                    } else if old != new {
                        *old = *new;
                        due.push((index, at + i * STEP));
                    }
                }
            }
        }
        if tabled > 0 {
            COPIED_TABLED.fetch_add(tabled, Relaxed);
        }
        let _apply = crate::record_timing::Scope::begin(crate::record_timing::Stage::HeapSyncApply);
        let timing = crate::record_timing::enabled();
        let _counts = HeapApplyRange::begin(timing, due.len());
        if mode == MirrorApply::Batch && !self.sampler {
            self.apply_batch::<STEP>(base, bytes, due, timing, &mut mirrored);
        } else if super::heap_sync_wide() {
            self.apply_due_wide::<STEP>(base, bytes, due, mode, timing, &mut mirrored);
        } else {
            for &(index, at) in due.iter() {
                let handle = (base + at) as u64;
                self.apply_range_slot(index, handle, &bytes[at..at + STEP], mode, timing, &mut mirrored);
            }
        }
        due.len() as u64
    }

    /// Applies `due` like the serial loop. Runs of slots that cannot clear
    /// another slot go out to [`heap_sync_wide_threads`](super::heap_sync_wide_threads).
    /// A placed texture is applied on this thread after every earlier slot
    /// in `due` and before every later one: its alias clear reaches slots
    /// on other pages, and a later rewrite of a cleared slot must win.
    fn apply_due_wide<const STEP: usize>(
        &self,
        base: usize,
        bytes: &[u8],
        due: &[(u32, usize)],
        mode: MirrorApply,
        timing: bool,
        mirrored: &mut impl FnMut(u32, u64, &[u8]),
    ) {
        use std::sync::atomic::Ordering::Relaxed;
        let threads = super::heap_sync_wide_threads();
        let mut i = 0;
        while i < due.len() {
            let (_, at) = due[i];
            if Self::record_clears_aliases(&bytes[at..at + STEP]) {
                HEAP_SYNC_WIDE_BARRIERS.fetch_add(1, Relaxed);
                let (index, at) = due[i];
                let handle = (base + at) as u64;
                self.apply_range_slot(index, handle, &bytes[at..at + STEP], mode, timing, mirrored);
                i += 1;
                continue;
            }
            let start = i;
            let mut seen = std::collections::HashSet::new();
            while i < due.len() {
                let (index, at) = due[i];
                if Self::record_clears_aliases(&bytes[at..at + STEP]) || !seen.insert(index) {
                    break;
                }
                i += 1;
            }
            let run = &due[start..i];
            if run.len() >= 4 && threads >= 2 {
                HEAP_SYNC_WIDE_SLOTS.fetch_add(run.len() as u64, Relaxed);
                let workers = threads.min(run.len());
                let chunk = run.len().div_ceil(workers);
                std::thread::scope(|scope| {
                    for part in run.chunks(chunk) {
                        scope.spawn(move || {
                            for &(index, at) in part {
                                self.apply_copied(index, (base + at) as u64, mode);
                            }
                        });
                    }
                });
                for &(index, at) in run {
                    mirrored(index, (base + at) as u64, &bytes[at..at + STEP]);
                }
            } else {
                for &(index, at) in run {
                    let handle = (base + at) as u64;
                    self.apply_range_slot(
                        index,
                        handle,
                        &bytes[at..at + STEP],
                        mode,
                        timing,
                        mirrored,
                    );
                }
            }
        }
    }

    /// A placed SRV texture can clear other slots, including ones on another
    /// page. Everything else forgets only its own alias entry.
    fn record_clears_aliases(record: &[u8]) -> bool {
        if record.len() < 12 {
            return false;
        }
        let tag = u32::from_le_bytes(record[0..4].try_into().unwrap());
        if tag != VIEW_TAG {
            return false;
        }
        let id = u32::from_le_bytes(record[4..8].try_into().unwrap());
        let generation = u32::from_le_bytes(record[8..12].try_into().unwrap());
        matches!(
            view_at(id, generation),
            Some(View::Placed(false, resource, _)) if resource[0] != 1
        )
    }

    fn apply_range_slot(
        &self,
        index: u32,
        handle: u64,
        record: &[u8],
        mode: MirrorApply,
        timing: bool,
        mirrored: &mut impl FnMut(u32, u64, &[u8]),
    ) {
        let _sample = HeapApplySample::begin(timing);
        {
            let _translate = heap_apply_step(Stage::HeapApplySlot);
            self.apply_copied(index, handle, mode);
        }
        mirrored(index, handle, record);
    }

    fn apply_copied(&self, index: u32, handle: u64, mode: MirrorApply) {
        self.mirror_slot(index, handle, false, None, false, crate::texture::show_after(), mode);
    }

    /// Makes host slot `index` from the record at `handle` if it is still
    /// the one with `key`, whose texture's upload is in the queue now
    /// (`crate::heap_worker`). The slot's place in the queue of textures
    /// picked by index was settled when that upload was recorded, and stays
    /// as it is. False if the title wrote the slot again.
    pub(crate) fn publish(&self, index: u32, handle: u64, key: u64) -> bool {
        if let Some(af) = &self.ahead_fix {
            af.fix_on_lane(self, index, handle);
        }
        if let Some(ac) = &self.ahead_check {
            ac.check_on_lane(self, index, handle);
        }
        PUBLISHING.set(true);
        let shown = self.mirror_record(index, handle, true, Some(key), false, crate::texture::show_after()).is_some();
        PUBLISHING.set(false);
        shown
    }

    pub(super) fn publish_uploaded(&self, index: u32, handle: u64, key: u64) {
        let Some((view, _)) = super::view_and_key(handle).filter(|(_, current)| *current == key) else {
            return;
        };
        let _held = if let View::Shader(resource, _) = view {
            let Some(held) = crate::resource::hold(resource as crate::object::This) else { return };
            Some(held)
        } else {
            None
        };
        if let Some(af) = &self.ahead_fix {
            af.fix_on_lane(self, index, handle);
        }
        if let Some(ac) = &self.ahead_check {
            ac.check_on_lane(self, index, handle);
        }
        PUBLISHING.set(true);
        self.mirror_record(index, handle, true, Some(key), true, true);
        PUBLISHING.set(false);
    }

    /// Ahead fix and check for a draw mirror, before the slot's record is
    /// read. An ahead fix may lock the made shard, so a batched draw mirror
    /// calls this before it takes that lock.
    fn prepare_draw(&self, index: u32, handle: u64) {
        #[cfg(test)]
        if let Some(hook) = DRAW_SLOT_HOOK.with(|cell| cell.get()) {
            hook(index, handle);
        }
        if let Some(af) = &self.ahead_fix {
            af.fix_on_lane(self, index, handle);
        }
        if let Some(ac) = &self.ahead_check {
            ac.check_on_lane(self, index, handle);
        }
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    #[track_caller]
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if for_draw {
            self.prepare_draw(index, handle);
        } else {
            if let Some(af) = &self.ahead_fix
                && !super::is_ahead_round() {
                    af.forget(index);
                }
            if let Some(ac) = &self.ahead_check
                && !super::is_ahead_round() {
                    ac.forget(index);
                }
        }
        self.mirror_record(index, handle, for_draw, None, false, crate::texture::show_after())
    }

    pub(super) fn mirror_title(&self, index: u32, handle: u64) {
        let before = self.lean_title_keys.get(index as usize).map(|_| lean::live_words(handle));
        self.mirror(index, handle, false);
        if let Some(words) = before {
            let key = if words == lean::live_words(handle) { lean::title_key(words) } else { lean::RETRY };
            self.note_lean_title_key(index, key);
        }
    }

    #[track_caller]
    fn mirror_record(
        &self,
        index: u32,
        handle: u64,
        for_draw: bool,
        expected_key: Option<u64>,
        rebuild: bool,
        show_after: bool,
    ) -> Option<View> {
        self.mirror_slot(index, handle, for_draw, expected_key, rebuild, show_after, MirrorApply::Plain)
    }

    #[track_caller]
    fn mirror_slot(
        &self,
        index: u32,
        handle: u64,
        for_draw: bool,
        expected_key: Option<u64>,
        rebuild: bool,
        show_after: bool,
        mode: MirrorApply,
    ) -> Option<View> {
        match self.mirror_open(index, handle, for_draw, expected_key, rebuild, mode) {
            Opened::Done(view) => view,
            Opened::Lock { tag, i, generation } => {
                let (made, local) = self.made_slot(index);
                let mut made = {
                    let _lock = heap_apply_step(Stage::HeapApplyLock);
                    if mode == MirrorApply::Parallel {
                        let _fallback_lock = crate::record_timing::Scope::begin_if(
                            Stage::HeapJoinedFallbackLock, crate::record_timing::heap_joined_profile(),
                        );
                        if crate::record_timing::heap_joined_detail() {
                            crate::record_timing::lock_timed(made)
                        } else {
                            made.lock().unwrap_or_else(|e| e.into_inner())
                        }
                    } else {
                        crate::record_timing::lock_timed(made)
                    }
                };
                let locked = self.mirror_locked(
                    index, handle, for_draw, expected_key, rebuild, show_after, mode,
                    tag, i, generation, &mut made, local,
                );
                drop(made);
                match locked {
                    LockedMirror::Leave => None,
                    LockedMirror::Keep { view, stale } => {
                        self.unmake_stale(index, stale);
                        Some(view)
                    }
                }
            }
        }
    }

    fn unmake_stale(&self, index: u32, stale: Vec<u32>) {
        for stale_index in stale {
            if stale_index == index {
                continue;
            }
            let key = {
                let (made, local) = self.made_slot(stale_index);
                let mut stale_made = {
                    let _lock = heap_apply_step(Stage::HeapApplyLock);
                    crate::record_timing::lock_timed(made)
                };
                let key = stale_made.get(local).copied().unwrap_or(0);
                self.unmake(&mut stale_made, stale_index, local);
                key
            };
            if key != 0 {
                self.note_title_left(key);
            }
        }
    }

    /// The part of [`mirror_slot`] that runs before the made-shard lock.
    fn mirror_open(
        &self,
        index: u32,
        handle: u64,
        for_draw: bool,
        expected_key: Option<u64>,
        rebuild: bool,
        mode: MirrorApply,
    ) -> Opened {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return Opened::Done(None);
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        if expected_key.is_some_and(|expected| tag != VIEW_TAG || key != expected) {
            return Opened::Done(None);
        }
        let fast = mode == MirrorApply::Templates;
        let lean = mode == MirrorApply::Lean;
        let decode = |id, generation| {
            let _decode = heap_apply_step(Stage::HeapApplyDecode);
            if lean { super::mirror_view_at(id, generation) } else { view_at(id, generation) }
        };
        if !rebuild && tag == VIEW_TAG {
            // Raw sync discards the returned view. Inline constants and placed
            // shapes do not expire on resource release like object views do.
            let inline = (fast || lean) && inline_mirror_view(generation);
            let made_hit = if self.quick_mirror {
                self.is_quick_key(index, key)
            } else if heap_lock_free() || crate::record_timing::record_parallel() {
                self.is_made_key(index, key)
            } else {
                false
            };
            if made_hit {
                if inline {
                    return Opened::Done(None);
                }
                if let Some(view) = decode(i, generation)
                    && !(for_draw && self.buffer_backing_stale(index, &view))
                {
                    return Opened::Done(Some(view));
                }
            }
            if !for_draw && heap_lock_free() && self.is_pending_key(index, key) {
                if inline {
                    return Opened::Done(None);
                }
                if let Some(view) = decode(i, generation) {
                    return Opened::Done(Some(view));
                }
            }
        }
        Opened::Lock { tag, i, generation }
    }

    /// The made-shard lock is held. A deferred slot whose pending record
    /// already names this null: another address of the same placed-buffer
    /// shape, or another constant. The host descriptor stays the null
    /// installed for that shape. The pending key was stored only after a
    /// full note, which put a placed buffer in the buffer set and took it
    /// out of the placed-texture spans; neither fact changes here.
    ///
    /// Runs before the lock is released, so the address, the pending key
    /// and the buffer-pass notice are visible to the next draw and to the
    /// submission that waits for this round.
    fn reuse_pending_record(
        &self,
        index: u32,
        key: u64,
        generation: u32,
        view: &View,
        made: &mut [u64],
        local: usize,
    ) -> bool {
        if made[local] != 0 || key == 0 {
            return false;
        }
        // A kept resource means the host slot is not the pending null.
        // The full path clears it.
        if self
            .kept_has
            .get(index as usize)
            .is_some_and(|has| has.load(std::sync::atomic::Ordering::Acquire))
        {
            return false;
        }
        // `spanned` is maintained only while the quick mirror is on. A set
        // bit means a placed span may still name this slot.
        if self.quick_mirror && self.spanned.contains(index) {
            return false;
        }
        let previous = self
            .pending_keys
            .get(index as usize)
            .map_or(0, |pending| pending.load(std::sync::atomic::Ordering::Relaxed));
        if previous == 0 {
            return false;
        }
        let previous_kind = ((previous >> 32) as u32) >> super::KIND_SHIFT;
        let kind = generation >> super::KIND_SHIFT;
        let same_buffer = kind == super::PLACED
            && previous_kind == super::PLACED
            && (key ^ previous) >> super::PLACED_ADDRESS_BITS == 0
            && matches!(view, View::Placed(_, resource, _) if resource[0] == 1);
        let same_constant = kind == super::CONSTANT
            && previous_kind == super::CONSTANT
            && matches!(view, View::Constant(..));
        if !same_buffer && !same_constant {
            return false;
        }
        let _metadata = heap_apply_step(Stage::HeapApplyMetadata);
        // A texture worker can requeue a slot from an earlier scan.
        self.queue_texture_with(index, false, false, 0, None);
        let addresses = self.addresses.get();
        let strides = self.strides.is_some() && index < victory_shader::emit::SLOT_STRIDES_COUNT;
        let buffer = SlotBufferMetadata::new(Some(view), strides, addresses.is_some());
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the stride mapping. The shape is unchanged, so
            // the word written is the one the slot already holds.
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(buffer.stride_word) };
        }
        if let Some((_, mapping)) = addresses {
            self.write_slot_address(index, *mapping, buffer.address);
        }
        if same_buffer {
            self.mark_buffer_change(index);
        }
        let _reused = heap_apply_step(Stage::HeapApplyReuseNull);
        self.quick_is(index, 0);
        made[local] = 0;
        if let Some(mk) = self.made_keys.get(index as usize) {
            mk.store(0, std::sync::atomic::Ordering::Release);
        }
        if let Some(pk) = self.pending_keys.get(index as usize) {
            pk.store(key, std::sync::atomic::Ordering::Release);
        }
        true
    }

    /// The made-shard lock is held by the caller (`made` is that shard).
    fn mirror_locked(
        &self,
        index: u32,
        handle: u64,
        for_draw: bool,
        expected_key: Option<u64>,
        rebuild: bool,
        show_after: bool,
        mode: MirrorApply,
        tag: u32,
        i: u32,
        generation: u32,
        made: &mut [u64],
        local: usize,
    ) -> LockedMirror {
        let fast = mode == MirrorApply::Templates;
        let lean = mode == MirrorApply::Lean;
        let decode = |id, generation| {
            let _decode = heap_apply_step(Stage::HeapApplyDecode);
            if lean { super::mirror_view_at(id, generation) } else { view_at(id, generation) }
        };
        let mut stale = Vec::new();
        // A raw batch may have held this slot while a direct write or
        // draw waited. Read its current record before changing it.
        let [tag, i, generation] = if super::mirror_apply_joined() {
            // SAFETY: the title owns this live descriptor slot.
            unsafe { (handle as *const [u32; 3]).read_unaligned() }
        } else {
            [tag, i, generation]
        };
        let key = u64::from(generation) << 32 | u64::from(i);
        if expected_key.is_some_and(|expected| {
            tag != VIEW_TAG || key != expected
                || super::view_and_key(handle).is_none_or(|(_, key)| key != expected)
        }) {
            return LockedMirror::Leave;
        }
        let view = (tag == VIEW_TAG).then(|| decode(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            let was_pending = self
                .pending_keys
                .get(index as usize)
                .is_some_and(|pk| pk.swap(0, std::sync::atomic::Ordering::Release) != 0);
            if made[local] != 0 || was_pending {
                self.quick_is(index, 0);
                made[local] = 0;
                if let Some(mk) = self.made_keys.get(index as usize) {
                    mk.store(0, std::sync::atomic::Ordering::Release);
                }
                self.make_null_slot(index, fast);
                let _ = self.note_buffer(index, None, false);
            } else if for_draw || self.addresses.get().is_some() {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return LockedMirror::Leave;
        };
        let changed_owner = made[local] == key
            && for_draw
            && self.buffer_backing_stale(index, &view);
        if made[local] != key || changed_owner || rebuild {
            if !for_draw
                && !rebuild
                && self.reuse_pending_record(index, key, generation, &view, made, local)
            {
                return LockedMirror::Keep { view, stale };
            }
            // A pending immutable view has a null descriptor installed.
            // Load its key under the same lock that protects the slot.
            // Plain does this too: the null kind is fixed by the record, so
            // an identical null is left in place and a placed buffer keeps
            // the membership the first note recorded.
            let (same_null, tracked_buffer) = if made[local] == 0 && (lean || !for_draw) {
                let previous = self.pending_keys.get(index as usize)
                    .map_or(0, |pending| pending.load(std::sync::atomic::Ordering::Relaxed));
                pending_reuse(&view, key, previous, decode)
            } else {
                (false, false)
            };
            // The non-draw mirror already recorded this exact placed
            // buffer's immutable metadata under the same slot lock.
            let pending_placed = self.reuse_pending_buffers
                && for_draw
                && !rebuild
                && made[local] == 0
                && self.is_pending_key(index, key)
                && matches!(&view, View::Placed(_, resource, _) if resource[0] == 1);
            if !pending_placed {
                // Views of other textures in the memory this one describes
                // are stale: their host slots read nothing from here on.
                stale = self.note_buffer_update(index, Some(&view), for_draw, tracked_buffer);
            }
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && decode(made[local] as u32, (made[local] >> 32) as u32)
                    .is_some_and(|old| same_placed_texture(&old, &view))
            {
                KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.quick_is(index, 0);
                let mut deferred = false;
                let kept = if later {
                    None
                } else if fast && self.sampler
                    && let Some(desc) = sampler_desc(&view)
                    && sampler_template_eligible(&desc)
                {
                    let _make = heap_apply_step(Stage::HeapApplyMake);
                    copy_mirror_template(true, true, key, self.cpu(index), |at| write_sampler(&desc, at));
                    Some(None)
                } else {
                    let _make = heap_apply_step(Stage::HeapApplyMake);
                    make_checked(&view, self.cpu(index), show_after, !for_draw, Some((handle, key)), &mut deferred)
                };
                let keep_previous = deferred && (made[local] == key
                    || decode(made[local] as u32, (made[local] >> 32) as u32)
                        .is_some_and(|old| same_sampled_texture(&old, &view)));
                if keep_previous {
                    self.quick_is(index, made[local]);
                } else {
                    let unmapped_skip = !later && kept.is_none() && has_no_resident_levels_view(&view);
                    let next_key = if later || deferred || unmapped_skip { 0 } else { key };
                    made[local] = next_key;
                    if kept.is_none() && !self.sampler {
                        if later && same_null {
                            let _reused = heap_apply_step(Stage::HeapApplyReuseNull);
                        } else {
                            null_for_slot(&view, self.cpu(index), fast);
                        }
                    }
                    self.keep(index, kept.flatten());
                    if let Some(mk) = self.made_keys.get(index as usize) {
                        mk.store(next_key, std::sync::atomic::Ordering::Release);
                    }
                    if let Some(pk) = self.pending_keys.get(index as usize) {
                        let pending = if later && view.is_buffer() { key } else { 0 };
                        pk.store(pending, std::sync::atomic::Ordering::Release);
                    }
                    self.quick_is(index, next_key);
                }
            }
        } else {
            if let Some(pk) = self.pending_keys.get(index as usize) {
                pk.store(0, std::sync::atomic::Ordering::Release);
            }
            self.quick_is(index, key);
        }
        LockedMirror::Keep { view, stale }
    }

    /// Whether a draw may make this slot together with others. A placed
    /// texture can clear other slots' views, and that does not commute with
    /// making those slots, so it is made on its own.
    fn draw_slot_batches(handle: u64) -> bool {
        if handle == 0 {
            return true;
        }
        // SAFETY: the handle is a descriptor slot in title memory, or null.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if tag != VIEW_TAG {
            return true;
        }
        !matches!(
            view_at(i, generation),
            Some(View::Placed(false, resource, _)) if resource[0] != 1
        )
    }

    /// Makes the draw slots in `slots` (`index`, title `handle`). Results
    /// line up with `slots`. A run of slots that cannot clear one another's
    /// views takes each made-shard lock once. Threads, when asked, own
    /// disjoint shards. A placed texture stays on [`mirror`], between those
    /// runs. With an ahead fix or check on, every slot uses [`mirror`]:
    /// that fix locks made shards and must stay immediately before the
    /// slot it fixes.
    pub(crate) fn mirror_draw_slots(&self, slots: &[(u32, u64)], threads: usize) -> Vec<Option<View>> {
        let mut out = vec![None; slots.len()];
        if self.ahead_fix.is_some() || self.ahead_check.is_some() {
            for (pos, &(index, handle)) in slots.iter().enumerate() {
                out[pos] = self.mirror(index, handle, true);
            }
            return out;
        }
        let mut cursor = 0;
        while cursor < slots.len() {
            if !Self::draw_slot_batches(slots[cursor].1) {
                out[cursor] = self.mirror(slots[cursor].0, slots[cursor].1, true);
                cursor += 1;
                continue;
            }
            let start = cursor;
            cursor += 1;
            while cursor < slots.len() && Self::draw_slot_batches(slots[cursor].1) {
                cursor += 1;
            }
            self.mirror_batch(&slots[start..cursor], &mut out[start..cursor], threads);
        }
        out
    }

    fn mirror_batch(&self, slots: &[(u32, u64)], out: &mut [Option<View>], threads: usize) {
        let shards = self.made.len();
        if shards == 0 || slots.is_empty() {
            return;
        }
        let mut groups = vec![Vec::new(); shards];
        for (pos, &(index, _)) in slots.iter().enumerate() {
            groups[index as usize & (shards - 1)].push(pos);
        }
        let workers = if threads <= 1 { 1 } else { threads.min(shards).max(1) };
        let mut pieces = Vec::with_capacity(workers);
        if workers == 1 {
            pieces.push(self.mirror_shards(slots, &groups, 0, 1));
        } else {
            std::thread::scope(|scope| {
                let mut joins = Vec::with_capacity(workers);
                for worker in 0..workers {
                    let groups = &groups;
                    joins.push(scope.spawn(move || self.mirror_shards(slots, groups, worker, workers)));
                }
                for join in joins {
                    pieces.push(join.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
                }
            });
        }
        // A slot classified as batchable was a texture by the time it was
        // read. Drop every shard lock first (the workers have joined),
        // unmake what it staled, then make the run one slot at a time.
        if pieces.iter().any(|(_, stale)| !stale.is_empty()) {
            for (_, stale_from) in pieces {
                for (index, stale) in stale_from {
                    self.unmake_stale(index, stale);
                }
            }
            for (pos, &(index, handle)) in slots.iter().enumerate() {
                out[pos] = self.mirror(index, handle, true);
            }
            return;
        }
        for (views, _) in pieces {
            for (pos, view) in views {
                out[pos] = view;
            }
        }
    }

    fn mirror_shards(
        &self,
        slots: &[(u32, u64)],
        groups: &[Vec<usize>],
        first: usize,
        step: usize,
    ) -> (Vec<(usize, Option<View>)>, Vec<(u32, Vec<u32>)>) {
        let mut views = Vec::new();
        let mut stale_from = Vec::new();
        let shards = self.made.len();
        let shift = shards.trailing_zeros();
        let mut shard = first;
        while shard < groups.len() {
            let positions = &groups[shard];
            shard += step;
            if positions.is_empty() {
                continue;
            }
            let mut pending = Vec::new();
            for &pos in positions {
                let (index, handle) = slots[pos];
                self.prepare_draw(index, handle);
                match self.mirror_open(index, handle, true, None, false, MirrorApply::Plain) {
                    Opened::Done(view) => views.push((pos, view)),
                    Opened::Lock { tag, i, generation } => {
                        pending.push((pos, index, handle, tag, i, generation));
                    }
                }
            }
            if pending.is_empty() {
                continue;
            }
            let (made_lock, _) = self.made_slot(pending[0].1);
            let mut made = crate::record_timing::lock_timed(made_lock);
            let show_after = crate::texture::show_after();
            for (pos, index, handle, tag, i, generation) in pending {
                let local = index as usize >> shift;
                match self.mirror_locked(
                    index, handle, true, None, false, show_after, MirrorApply::Plain,
                    tag, i, generation, &mut made, local,
                ) {
                    LockedMirror::Leave => views.push((pos, None)),
                    LockedMirror::Keep { view, stale } => {
                        if !stale.is_empty() {
                            stale_from.push((index, stale));
                        }
                        views.push((pos, Some(view)));
                    }
                }
            }
            drop(made);
        }
        (views, stale_from)
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        let (made, local) = self.made_slot(index);
        made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(local)
            .is_some_and(|&key| key != 0)
    }

    /// The stride dword shaders read for slot `index` (tests).
    #[cfg(test)]
    fn stride_word(&self, index: u32) -> u32 {
        let Some((_, _, data)) = &self.strides else {
            return 0;
        };
        if index >= victory_shader::emit::SLOT_STRIDES_COUNT {
            return 0;
        }
        // SAFETY: the stride table is mapped for the heap's life, one dword a slot.
        unsafe { (*data as *const u32).add(index as usize).read_volatile() }
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let kept = self.kept[slot_shard(index)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let shown = kept.get(index)?;
        Some(windows::core::Interface::as_raw(shown) == windows::core::Interface::as_raw(buffer))
    }

    /// The slot's buffer view is stale: the ray-memory owner moved, or an adopted
    /// binding was evicted. While the switch is off this is only the ray-memory check.
    fn buffer_backing_stale(&self, index: u32, view: &View) -> bool {
        if !crate::vram_pages::active() {
            return crate::memory::ray_memory() && !self.buffer_owner_current(index, view);
        }
        let generation = crate::vram_pages::bind_generation();
        if !crate::memory::ray_memory() {
            let seen = self
                .vram_slot_gen
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&index)
                .copied();
            if seen == Some(generation) {
                return false;
            }
        }
        let stale = !self.buffer_owner_current(index, view);
        if !stale {
            self.vram_slot_gen
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(index, generation);
        }
        stale
    }

    pub(crate) fn buffer_owner_current(&self, index: u32, view: &View) -> bool {
        let buffer = match view {
            View::Placed(_, resource, _) => resource[0] == 1,
            View::Shader(_, Some(desc)) | View::Unordered(_, _, Some(desc)) => desc[1] == 1,
            _ => false,
        };
        if !buffer {
            return true;
        }
        let Some((address, width)) = buffer_extent(view) else {
            return true;
        };
        let Some(shadow) = buffer_copy(view)
            .map(|(s, _, _)| s)
            .or_else(|| crate::shadow::find(address, width))
        else {
            return false;
        };
        let card = shadow.card_resource();
        let shown = card.as_ref().unwrap_or(&shadow.buffer);
        if let Some(current) = self.shows(index, shown) {
            return current;
        }
        // The previous owner may have forced a null SRV because its offset
        // could not represent the first element. Retry if the new backing
        // can describe the view. Permanently invalid views stay cached.
        let words = match view {
            View::Shader(_, Some(desc)) => desc,
            View::Placed(false, _, desc) => desc[..10].try_into().unwrap(),
            _ => return true,
        };
        let mut desc = srv_desc(words);
        // SAFETY: a live buffer. Width and offset follow the resource the slot shows.
        let host_width = shadow.card_width();
        rebase_srv(&mut desc, shadow.offset(address), host_width).is_err()
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => {
                let due = match w.due_ms {
                    Some(ms) if ms <= crate::host::now_ms() => "now".to_string(),
                    Some(ms) => format!("@{ms}ms"),
                    None if w.due <= frame => "now".to_string(),
                    None => format!("@{}", w.due),
                };
                format!(
                    "queued due={due} written@{} looks={} part_mapped={} recheck={}",
                    w.written,
                    w.looks,
                    w.mapped,
                    w.checked.2 != 0
                )
            }
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let (made, local) = self.made_slot(index);
        let key = *made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(local)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

/// The unsigned integer format with the layout of a 16-bit float or
/// signed integer format (one, two or four channels), if `format` is one.
pub(crate) fn half_format(format: u32) -> Option<u32> {
    match format {
        // R16G16B16A16_FLOAT and _SINT: R16G16B16A16_UINT.
        10 | 14 => Some(12),
        // R16G16_FLOAT and _SINT: R16G16_UINT.
        34 | 38 => Some(36),
        // R16_FLOAT and _SINT: R16_UINT.
        54 | 59 => Some(57),
        _ => None,
    }
}

/// `view` as a shader is shown it where it moves a buffer's 16-bit
/// channels as unsigned integers
/// (`victory_shader::emit::HostShader::half_views`): a buffer view in a
/// 16-bit float or signed format, in the unsigned format of the same
/// layout, through which every 16-bit pattern is read and stored as it
/// is. `None` for every other view: the title's own serves (an unsigned
/// one already carries the bits; a texture can only be viewed in the
/// formats it was made for).
pub(crate) fn half_view(view: &View) -> Option<View> {
    // Buffer views: dimension 1 in the title's description of either kind.
    const BUFFER: u32 = 1;
    match view {
        View::Shader(resource, Some(desc)) if desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Shader(*resource, Some(desc)))
        }
        View::Unordered(resource, counter, Some(desc)) if desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Unordered(*resource, *counter, Some(desc)))
        }
        View::Placed(unordered, resource, desc) if resource[0] == BUFFER && desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Placed(*unordered, *resource, desc))
        }
        _ => None,
    }
}

/// The format of `view`, a buffer view through which a shader moves
/// 16-bit channels as unsigned integers
/// (`victory_shader::emit::HostShader::half_views`), if those integers
/// are not what the console gives: a format of wider channels, a
/// normalised one or a signed 8-bit one, whose values the console converts
/// to and from halves. `None` for the formats the integers serve exactly
/// (16 bits a channel of any kind, through [`half_view`] where needed, and
/// unsigned channels of fewer bits; the title's are 16-bit unsigned) and
/// for any other view.
pub(crate) fn half_inexact(view: &View) -> Option<u32> {
    // Buffer views: dimension 1 in the title's description of either kind.
    const BUFFER: u32 = 1;
    // R16G16B16A16, R16G16 and R16 (float, unsigned, signed), then
    // R10G10B10A2, R8G8B8A8, R8G8 and R8 unsigned.
    const EXACT: [u32; 13] = [10, 12, 14, 34, 36, 38, 54, 57, 59, 25, 30, 50, 62];
    let format = match view {
        View::Shader(_, Some(desc)) | View::Unordered(_, _, Some(desc)) if desc[1] == BUFFER => {
            desc[0]
        }
        View::Placed(_, resource, desc) if resource[0] == BUFFER && desc[1] == BUFFER => desc[0],
        _ => return None,
    };
    (!EXACT.contains(&format)).then_some(format)
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// The console's buffer descriptor of buffer view `view` (shader page
/// tables, `VICTORY_SHADER_PAGES=1`), in the GFX10 layout:
/// - dword 0: the base address's low 32 bits;
/// - dword 1: its bits 32 to 47, the element stride from bit 16 (14 bits: a
///   structured view's stride, a typed view's element bytes; 0 for raw views
///   and constant buffers);
/// - dword 2: the record count (elements when the stride is not 0, else
///   bytes);
/// - dword 3: the identity channel select, the data format from bit 12
///   ([`gfx10_buffer_format`]; 32_FLOAT for raw and structured views and
///   constant buffers, 0 (invalid) for a typed format the console has not),
///   resource level 1 (bit 24), the bounds check from bit 28 (3, the byte
///   offset against the record count, for a stride of 0; 1, the index
///   against the record count, otherwise), type 0 (buffer).
///
/// Never 0 in dword 3, which slots of anything else hold. `None` for
/// anything that is not a buffer view, or one whose numbers do not fit.
pub(crate) fn buffer_descriptor(view: &View) -> Option<[u32; 4]> {
    const FLOAT32: u32 = 22;
    let (base, stride, records, format) = match view {
        View::Constant(address, size) => (*address, 0, u64::from(*size), FLOAT32),
        _ => {
            let (base, bytes) = buffer_range(view)?;
            let (structure, raw, format) = buffer_view_desc(view)?;
            let (stride, format) = if raw {
                (0, FLOAT32)
            } else if structure > 0 {
                (structure, FLOAT32)
            } else {
                let element = view_stride(view).filter(|&e| e > 0)?;
                (element, gfx10_buffer_format(format.0 as u32).unwrap_or(0))
            };
            let records = if stride == 0 { bytes } else { bytes / u64::from(stride) };
            (base, stride, records, format)
        }
    };
    if base >> 48 != 0 || stride >> 14 != 0 {
        return None;
    }
    let bounds = if stride == 0 { 3 } else { 1 };
    Some([
        base as u32,
        (base >> 32) as u32 | stride << 16,
        u32::try_from(records).ok()?,
        0xFAC | format << 12 | 1 << 24 | bounds << 28,
    ])
}

/// The GFX10 buffer data format (LLVM's `UfmtGFX10` numbers, as the
/// translator's `buffer_format` reads them) of host format `format`, if the
/// console has it.
fn gfx10_buffer_format(format: u32) -> Option<u32> {
    Some(match format {
        2 => 77,  // R32G32B32A32_FLOAT
        3 => 75,  // R32G32B32A32_UINT
        4 => 76,  // R32G32B32A32_SINT
        6 => 74,  // R32G32B32_FLOAT
        7 => 72,  // R32G32B32_UINT
        8 => 73,  // R32G32B32_SINT
        10 => 71, // R16G16B16A16_FLOAT
        11 => 65, // R16G16B16A16_UNORM
        12 => 69, // R16G16B16A16_UINT
        13 => 66, // R16G16B16A16_SNORM
        14 => 70, // R16G16B16A16_SINT
        16 => 64, // R32G32_FLOAT
        17 => 62, // R32G32_UINT
        18 => 63, // R32G32_SINT
        24 => 50, // R10G10B10A2_UNORM
        25 => 54, // R10G10B10A2_UINT
        26 => 36, // R11G11B10_FLOAT
        28 => 56, // R8G8B8A8_UNORM
        30 => 60, // R8G8B8A8_UINT
        31 => 57, // R8G8B8A8_SNORM
        32 => 61, // R8G8B8A8_SINT
        34 => 29, // R16G16_FLOAT
        35 => 23, // R16G16_UNORM
        36 => 27, // R16G16_UINT
        37 => 24, // R16G16_SNORM
        38 => 28, // R16G16_SINT
        41 => 22, // R32_FLOAT
        42 => 20, // R32_UINT
        43 => 21, // R32_SINT
        49 => 14, // R8G8_UNORM
        50 => 18, // R8G8_UINT
        51 => 15, // R8G8_SNORM
        52 => 19, // R8G8_SINT
        54 => 13, // R16_FLOAT
        56 => 7,  // R16_UNORM
        57 => 11, // R16_UINT
        58 => 8,  // R16_SNORM
        59 => 12, // R16_SINT
        61 => 1,  // R8_UNORM
        62 => 5,  // R8_UINT
        63 => 2,  // R8_SNORM
        64 => 6,  // R8_SINT
        _ => return None,
    })
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// Asks [`buffer_copy`] will make for these title records, so a pass can
/// create each host copy once before the slots are made.
pub(crate) fn warm_draw_copies(handles: &[u64]) {
    let mut seen = std::collections::HashSet::new();
    let mut asks = Vec::new();
    for &handle in handles {
        let Some(view) = super::view(handle) else { continue };
        if let Some((base, width)) = buffer_extent(&view)
            && seen.insert((base, width)) {
                asks.push((base, width));
            }
        if let Some((address, len)) = buffer_range(&view)
            && len != 0 && seen.insert((address, len)) {
                asks.push((address, len));
            }
    }
    crate::shadow::warm_finds(&asks);
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    // A view off its buffer's elements is made on a copy of its own bytes
    // (`own_bytes`): the same question `buffer_srv` and `buffer_uav` ask,
    // of the copy they find, so that the copy brought up to date is the
    // one the slot shows.
    if let Some((base, width)) = buffer_extent(view)
        && let Some((first, count, element, stride, unknown, raw)) = buffer_fields(view)
        && let Some(whole) = crate::shadow::find(base, width)
        && let Some((start, bytes)) = own_bytes(whole.offset(base), base, first, count, element, stride, unknown, raw)
        && let Some(own) = crate::shadow::exact(start, bytes)
    {
        return Some((own, start, bytes));
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((shadow, address, len));
    }
    crate::shadow::find(address, len).map(|shadow| (shadow, address, len))
}

/// A missing copy can be retried when a real buffer has bytes to back.
/// Slots replaced by other kinds of view go back through descriptor tracking.
pub(crate) fn buffer_view_needs_backing(view: &View) -> bool {
    view_stride(view).is_some() && buffer_range(view).is_none_or(|(_, len)| len != 0)
}

/// D3D12 specifies a null resource and a GPU Location in the SRV union for
/// acceleration structures. This is the guest GPU VA supplied by the title.
fn acceleration_location(view: &View) -> Option<u64> {
    let View::Shader(0, Some(words)) = view else {
        return None;
    };
    if words[1] != D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32 {
        return None;
    }
    let desc = srv_desc(words);
    // SAFETY: selected the acceleration-structure member of the SRV union.
    let address = unsafe { desc.Anonymous.RaytracingAccelerationStructure.Location };
    (address != 0).then_some(address)
}

pub(crate) fn guest_srv_address(view: &View) -> Option<u64> {
    acceleration_location(view).or_else(|| {
        buffer_range(view).and_then(|(address, bytes)| (address != 0 && bytes != 0).then_some(address))
    })
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base.checked_add(buffer.FirstElement.checked_mul(element)?)?,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// Whether the pass over records copied in as bytes also mirrors slots
/// that draws read through tables lately (`VICTORY_HEAP_SYNC_TABLES=1`;
/// off by default: [`HostHeap::mirror_copied`]).
fn sync_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_TABLES").is_some_and(|v| v == "1"))
}

pub(crate) fn tabled_placed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_PLACED").is_none_or(|v| v != "0"))
}

/// Since the last frame line: slots on changed heap pages that
/// [`HostHeap::mirror_copied`] left to their draws (tables' slots).
pub(crate) static COPIED_TABLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Slots applied on the wide threads, and placed-texture slots left on the
/// calling thread (`VICTORY_HEAP_SYNC_WIDE=1`). Both stay zero with the
/// switch off.
pub(super) static HEAP_SYNC_WIDE_SLOTS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(super) static HEAP_SYNC_WIDE_BARRIERS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// A 64-bit fingerprint of a descriptor record's bytes (16 or 32 of them):
/// equal records give equal prints, and two different records the same
/// print about once in 2^64. Not a hash anyone can attack: the records
/// are our own.
fn record_print(record: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = K ^ record.len() as u64;
    let mut words = record.chunks_exact(8);
    for word in &mut words {
        let w = u64::from_le_bytes(word.try_into().unwrap_or([0; 8]));
        h = (h ^ w).wrapping_mul(K);
        h ^= h >> 29;
    }
    for &b in words.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(K);
    }
    h ^ (h >> 32)
}

/// Whether a buffer view off its buffer's elements gets a copy of its own
/// bytes (`VICTORY_VIEW_OWN_COPY=0`: it is refused and reads zeros, as
/// before).
fn own_copy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_OWN_COPY").is_none_or(|v| v != "0"))
}

/// The title memory (start, bytes) of a buffer view that cannot be made on
/// the host copy of its buffer: `count` elements of `element` bytes from
/// element `first` of the buffer at `base`, which lies `offset` bytes into
/// that copy, where `offset` is not a whole number of elements and the view
/// cannot be a raw view of the same bytes either ([`raw_window`]:
/// `unknown`, the view has no format, and `stride` is its structure's).
/// The host counts a view's first element from its buffer's start, so such
/// a view has no host view there; it is made on a copy of its own bytes
/// (`crate::shadow::exact`), where it starts at element 0. `None`: the
/// view is made on its buffer's copy, as every other.
/// Whether raw buffer views whose shifted start falls off a 16-byte boundary
/// get a copy of their own bytes (`VICTORY_RAW_OWN_COPY=0` turns that off).
fn raw_own_copy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_OWN_COPY").is_none_or(|v| v != "0"))
}

fn own_bytes(
    offset: u64,
    base: u64,
    first: u64,
    count: u32,
    element: u64,
    stride: u32,
    unknown: bool,
    raw: bool,
) -> Option<(u64, u64)> {
    own_bytes_if(
        own_copy_on(),
        raw_own_copy_on(),
        offset,
        base,
        first,
        count,
        element,
        stride,
        unknown,
        raw,
    )
}

#[allow(clippy::too_many_arguments)]
fn own_bytes_if(
    on: bool,
    raw_on: bool,
    offset: u64,
    base: u64,
    first: u64,
    count: u32,
    element: u64,
    stride: u32,
    unknown: bool,
    raw: bool,
) -> Option<(u64, u64)> {
    if !on || element == 0 || count == 0 {
        return None;
    }
    let raw_misaligned = raw
        && raw_on
        && offset
            .checked_add(first.checked_mul(element)?)
            .is_none_or(|shifted| !shifted.is_multiple_of(16));
    if offset.is_multiple_of(element) && !raw_misaligned {
        return None;
    }
    if unknown && raw_window(offset, first, count, stride).is_some() {
        return None;
    }
    let start = base.checked_add(first.checked_mul(element)?)?;
    Some((start, u64::from(count) * element))
}

/// Of a buffer view: its first element, its elements, the bytes of one (a
/// raw view's: 4), its structure's stride, whether it has no format, and
/// whether it is a raw view.
/// As [`buffer_srv`] and [`buffer_uav`] read them from the same words.
fn buffer_fields(view: &View) -> Option<(u64, u32, u64, u32, bool, bool)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => (d[..10].try_into().ok()?, *unordered),
        _ => return None,
    };
    if unordered {
        let d = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { d.Anonymous.Buffer };
        // Writable raw views stay on their buffer's copy (see `buffer_uav`).
        let raw = false;
        let element = if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(d.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        };
        Some((b.FirstElement, b.NumElements, element, b.StructureByteStride, d.Format == DXGI_FORMAT_UNKNOWN, raw))
    } else {
        let d = srv_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { d.Anonymous.Buffer };
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0
            && d.Format == DXGI_FORMAT_R32_TYPELESS
            && b.StructureByteStride == 0;
        Some((b.FirstElement, b.NumElements, element_size(&d), b.StructureByteStride, d.Format == DXGI_FORMAT_UNKNOWN, raw))
    }
}

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (structured reads through raw views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

enum SrvError {
    Alignment,
    Layout,
    Refused,
}

fn rebase_srv(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, offset: u64, width: u64) -> Result<(), SrvError> {
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || !offset.is_multiple_of(element) {
            return Err(SrvError::Alignment);
        }
        buffer.FirstElement = buffer
            .FirstElement
            .checked_add(offset / element)
            .ok_or(SrvError::Layout)?;
    }
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    if buffer_view_ok(desc.Format, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride, raw, width) {
        Ok(())
    } else {
        Err(SrvError::Refused)
    }
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    cache: bool,
) -> Option<Kept> {
    let shadow = crate::shadow::find(address, len)?;
    let _ = shadow.card_resource();
    let offset = shadow.offset(address);
    // Off the elements of that copy: on a copy of its own bytes, from its
    // element 0 (`own_bytes`).
    let (shadow, offset) = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        let unknown = desc.Format == DXGI_FORMAT_UNKNOWN;
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0
            && desc.Format == DXGI_FORMAT_R32_TYPELESS
            && b.StructureByteStride == 0;
        match own_bytes(offset, address, b.FirstElement, b.NumElements, element_size(&desc), b.StructureByteStride, unknown, raw)
            .and_then(|(start, bytes)| crate::shadow::exact(start, bytes))
        {
            Some(own) => {
                desc.Anonymous.Buffer.FirstElement = 0;
                (own, 0)
            }
            None => (shadow, offset),
        }
    };
    let device = &host()?.device;
    // The console has no component mapping; one the host does not know is the default's.
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if cache && desc.ViewDimension == D3D12_SRV_DIMENSION_BUFFER {
        PLACED_BUFFER_SRVS.with(|cache| {
            cache
                .get_or_init(|| BufferSrvCache::new(device).map(std::cell::RefCell::new))
                .as_ref()
                .map_or_else(
                    || write_buffer_srv(device, &shadow, offset, desc, at),
                    |cache| cache.borrow_mut().write(device, &shadow, offset, desc, at),
                )
        })?;
    } else {
        write_buffer_srv(device, &shadow, offset, desc, at)?;
    }
    let card = shadow.card_resource();
    let resource = card.as_ref().unwrap_or(&shadow.buffer);
    Some(Some(resource.clone()))
}

/// Builds the descriptor against the selected copy. A cache hit names this
/// same copy and unrebased view, so it can reuse the validated descriptor.
fn write_buffer_srv(
    device: &ID3D12Device,
    shadow: &crate::shadow::Shadow,
    offset: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<()> {
    let element = element_size(&desc);
    let card = shadow.card_resource();
    let resource = card.as_ref().unwrap_or(&shadow.buffer);
    let width = shadow.card_width();
    if let Err(err) = rebase_srv(&mut desc, offset, width) {
        match err {
            SrvError::Alignment => {
                once!(
                    offset,
                    element,
                    "buffer view not on an element of its host copy"
                );
            }
            SrvError::Layout | SrvError::Refused => {
                // SAFETY: a buffer view's union member.
                let buffer = unsafe { desc.Anonymous.Buffer };
                let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
                REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                once!(
                    format = desc.Format.0,
                    first = buffer.FirstElement,
                    count = buffer.NumElements,
                    stride = buffer.StructureByteStride,
                    raw,
                    width,
                    "buffer view the host would refuse left null"
                );
            }
        }
        return None;
    }
    // SAFETY: a live buffer and a slot of a view heap on this device.
    unsafe {
        let _driver = heap_apply_step(Stage::HeapApplyCreate);
        device.CreateShaderResourceView(resource, Some(&desc), at);
    };
    Some(())
}

const BUFFER_SRV_CACHE_SLOTS: usize = 2048;
const BUFFER_SRV_CACHE_KIND: D3D12_DESCRIPTOR_HEAP_TYPE = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct BufferSrvKey {
    copy: u64,
    offset: u64,
    first: u64,
    count: u32,
    stride: u32,
    format: i32,
    flags: i32,
}

struct BufferSrvCache {
    // The cache owns only CPU descriptors. It never pins title-memory copies.
    _heap: ID3D12DescriptorHeap,
    base: usize,
    step: usize,
    entries: Vec<Option<(BufferSrvKey, bool)>>,
}

thread_local! {
    static PLACED_BUFFER_SRVS: std::cell::OnceCell<Option<std::cell::RefCell<BufferSrvCache>>> =
        const { std::cell::OnceCell::new() };
}

fn placed_buffer_srv_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_BUFFER_SRV_CACHE").is_some_and(|v| v == "1"))
}

impl BufferSrvCache {
    fn new(device: &ID3D12Device) -> Option<Self> {
        // SAFETY: a CPU-only heap of valid type and size on this device.
        let (heap, base, step) = unsafe {
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: BUFFER_SRV_CACHE_KIND,
                NumDescriptors: BUFFER_SRV_CACHE_SLOTS as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            }).ok()?;
            let base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let step = device.GetDescriptorHandleIncrementSize(BUFFER_SRV_CACHE_KIND) as usize;
            (heap, base, step)
        };
        Some(Self {
            _heap: heap,
            base,
            step,
            entries: vec![None; BUFFER_SRV_CACHE_SLOTS],
        })
    }

    fn write(
        &mut self,
        device: &ID3D12Device,
        shadow: &crate::shadow::Shadow,
        offset: u64,
        desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Option<()> {
        use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};

        // SAFETY: the caller has a buffer SRV. The component mapping is canonical.
        let buffer = unsafe { desc.Anonymous.Buffer };
        let key = BufferSrvKey {
            copy: shadow.id(),
            offset,
            first: buffer.FirstElement,
            count: buffer.NumElements,
            stride: buffer.StructureByteStride,
            format: desc.Format.0,
            flags: buffer.Flags.0,
        };
        let hash = BuildHasherDefault::<DefaultHasher>::new().hash_one(key);
        let index = hash as usize & (BUFFER_SRV_CACHE_SLOTS - 1);
        let entry = &mut self.entries[index];
        let from = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.base + index * self.step };
        match *entry {
            Some((old, ready)) if old == key => {
                if !ready {
                    write_buffer_srv(device, shadow, offset, desc, from)?;
                    *entry = Some((key, true));
                }
                // SAFETY: a CPU-only source on this device and the caller's
                // destination. The matching shadow is alive for the copy.
                unsafe {
                    let _driver = heap_apply_step(Stage::HeapApplyCopy);
                    device.CopyDescriptorsSimple(1, at, from, BUFFER_SRV_CACHE_KIND);
                };
                if ready {
                    BUFFER_SRV_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            _ => {
                // A one-off view costs one write, just as with the cache off.
                write_buffer_srv(device, shadow, offset, desc, at)?;
                *entry = Some((key, false));
            }
        }
        Some(())
    }
}

pub(crate) static BUFFER_SRV_CACHE_HITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let shadow = crate::shadow::find(address, len)?;
    let _ = shadow.card_resource();
    // Off the elements of that copy: on a copy of its own bytes, from its
    // element 0 (`own_bytes`).
    let (shadow, own) = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        let element = if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        };
        let unknown = desc.Format == DXGI_FORMAT_UNKNOWN;
        // A writable view never gets a copy of its own for alignment alone:
        // its writes would land where the other views of the same bytes (the
        // next pass reading what this one wrote) do not look.
        let raw = false;
        match own_bytes(shadow.offset(address), address, b.FirstElement, b.NumElements, element, b.StructureByteStride, unknown, raw)
            .and_then(|(start, bytes)| crate::shadow::exact(start, bytes))
        {
            Some(own) => {
                desc.Anonymous.Buffer.FirstElement = 0;
                (own, true)
            }
            None => (shadow, false),
        }
    };
    let card = shadow.card_resource();
    let resource = card.as_ref().unwrap_or(&shadow.buffer);
    // SAFETY: a live buffer.
    let flags = unsafe { resource.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = if own { 0 } else { shadow.offset(address) };
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    let width = shadow.card_width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        let _driver = heap_apply_step(Stage::HeapApplyCreate);
        host.device
            .CreateUnorderedAccessView(resource, None::<&ID3D12Resource>, Some(&desc), at)
    };
    Some(Some(resource.clone()))
}

/// Whether the host device supports viewing a texture with `desc` as
/// DXGI format `view` (`unordered`: UAV, else SRV). Cached per format.
fn format_supports_view(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    view: u32,
    unordered: bool,
) -> bool {
    static CACHE: Mutex<Option<std::collections::HashMap<u32, Option<(u32, u32)>>>> = Mutex::new(None);
    let support = {
        let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(std::collections::HashMap::new);
        *map.entry(view).or_insert_with(|| {
            let mut data = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: DXGI_FORMAT(view as i32),
                ..Default::default()
            };
            // SAFETY: plain feature query into our own struct.
            let res = unsafe {
                device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut data).cast(),
                    size_of_val(&data) as u32,
                )
            };
            res.is_ok().then_some((data.Support1.0 as u32, data.Support2.0 as u32))
        })
    };
    let Some((s1, _)) = support else {
        return false;
    };
    let dim_bit = match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => D3D12_FORMAT_SUPPORT1_TEXTURE1D.0 as u32,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => D3D12_FORMAT_SUPPORT1_TEXTURE2D.0 as u32,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => D3D12_FORMAT_SUPPORT1_TEXTURE3D.0 as u32,
        _ => return false,
    };
    if s1 & dim_bit == 0 {
        return false;
    }
    if unordered {
        s1 & (D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 as u32) != 0
    } else {
        let srv_bits = (D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0
            | D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0) as u32;
        if s1 & srv_bits == 0 {
            return false;
        }
        if desc.SampleDesc.Count > 1
            && s1 & (D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD.0 as u32) == 0
        {
            return false;
        }
        true
    }
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, typeless view formats, and in
/// another format than a typed resource's. A view of a typed texture in
/// another format of its family takes the texture's format; a view of a
/// typeless texture keeps its own format if it belongs to the same family
/// and is supported as a view on the host device.
fn fits(texture: &ID3D12Resource, format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    fits_with(texture, format, unordered, true)
}

fn fits_readonly(texture: &ID3D12Resource, format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    fits_with(texture, format, unordered, false)
}

fn fits_with(
    texture: &ID3D12Resource,
    mut format: Option<&mut DXGI_FORMAT>,
    unordered: bool,
    log: bool,
) -> bool {
    use crate::resource::{DEPTH_FORMATS, family, is_typeless};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if log {
            if unordered {
                crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            once!(
                unordered,
                format = own,
                flags = d.Flags.0,
                "view the host does not allow"
            );
        }
        return false;
    }
    let typeless = is_typeless(own);
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        if log {
            once!(view, own, "view format of another family");
        }
        return false;
    }
    if let Some(format) = format {
        if !typeless {
            *format = d.Format;
            return true;
        }
        // D3D12 forbids typeless and depth-stencil DSV formats in SRV/UAV
        // descriptors, and planar depth/stencil formats in UAVs.
        let invalid_for_view = is_typeless(view)
            || DEPTH_FORMATS.iter().any(|&(dsv, _)| dsv == view)
            || (unordered && matches!(view, 21 | 22 | 46 | 47));
        if invalid_for_view {
            if log {
                once!(view, own, unordered, "view format invalid for typeless host resource");
            }
            return false;
        }
        if let Some(host) = host()
            && !format_supports_view(&host.device, &d, view, unordered)
        {
            if log {
                once!(view, own, unordered, "host device does not support view format");
            }
            return false;
        }
    }
    true
}

/// Default SRV description for a typeless host resource when the title
/// supplied no view description (`view_format` provides the title's own format).
fn default_srv_desc(texture: &ID3D12Resource, format: u32) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    if crate::resource::is_typeless(format)
        || crate::resource::DEPTH_FORMATS.iter().any(|&(dsv, _)| dsv == format)
    {
        return None;
    }
    let stencil_plane = matches!(format, 22 | 47);
    let plane_slice = u32::from(stencil_plane);
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(format as i32),
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    let mips = u32::from(d.MipLevels);
    let slices = u32::from(d.DepthOrArraySize);
    match d.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D if stencil_plane => return None,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D if slices > 1 => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV {
                MipLevels: mips,
                ArraySize: slices,
                ..Default::default()
            };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
            desc.Anonymous.Texture1D = D3D12_TEX1D_SRV {
                MipLevels: mips,
                ..Default::default()
            };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if d.SampleDesc.Count > 1 && stencil_plane => return None,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if d.SampleDesc.Count > 1 && slices > 1 => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
            desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_SRV {
                ArraySize: slices,
                ..Default::default()
            };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if d.SampleDesc.Count > 1 => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if slices > 1 => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                MipLevels: mips,
                ArraySize: slices,
                PlaneSlice: plane_slice,
                ..Default::default()
            };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            desc.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                MipLevels: mips,
                PlaneSlice: plane_slice,
                ..Default::default()
            };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D if stencil_plane => return None,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_SRV {
                MipLevels: mips,
                ..Default::default()
            };
        }
        _ => return None,
    }
    Some(desc)
}

/// Default UAV description for a typeless host resource when the title
/// supplied no view description (`view_format` provides the title's own format).
fn default_uav_desc(texture: &ID3D12Resource, format: u32) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    if crate::resource::is_typeless(format) {
        return None;
    }
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if d.SampleDesc.Count > 1 {
        return None;
    }
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    let slices = u32::from(d.DepthOrArraySize);
    match d.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D if slices > 1 => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: slices,
                ..Default::default()
            };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if slices > 1 => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: slices,
                ..Default::default()
            };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: slices,
                ..Default::default()
            };
        }
        _ => return None,
    }
    Some(desc)
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of a host constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Renderer port 5 ([`crate::port_cbv`]): raw buffer SRV description for the
/// constant buffer of `size` bytes at `gpu` of `buffer`, clamped to the
/// remaining buffer bytes (and aligned down to 4 bytes). `None` if not on 16
/// bytes or empty.
fn constant_raw_desc(buffer: &ID3D12Resource, gpu: u64, size: u32) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    // SAFETY: a live buffer.
    let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
    let offset = gpu.checked_sub(base).filter(|&o| o < width && crate::port_cbv::raw_ok(o))?;
    let bytes = u64::from(constant_bytes(size)).min(width - offset) & !3;
    if bytes == 0 {
        return None;
    }
    Some(D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: offset / 4,
                NumElements: (bytes / 4) as u32,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    })
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_checked(view, at, crate::texture::show_after(), false, None, &mut false)
}

fn make_checked(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    show_after: bool,
    passive: bool,
    slot: Option<(u64, u64)>,
    deferred: &mut bool,
) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let card = shadow.card_resource();
            let resource = card.as_ref().unwrap_or(&shadow.buffer);
            let gpu = shadow.gpu(address);
            if crate::port_cbv::on() {
                let raw = constant_raw_desc(resource, gpu, size)?;
                // SAFETY: a slot of our heap; the range lies in the resource the view names.
                unsafe {
                    let _driver = heap_apply_step(Stage::HeapApplyCreate);
                    device.CreateShaderResourceView(resource, Some(&raw), at);
                };
                crate::port_cbv::raw_slot();
                return Some(Some(resource.clone()));
            }
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: size.next_multiple_of(256),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe {
                let _driver = heap_apply_step(Stage::HeapApplyCreate);
                device.CreateConstantBufferView(Some(&desc), at);
            };
            Some(Some(resource.clone()))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            let capture = crate::levels::copy_capture() || crate::resource::held_only();
            let upload_ahead = crate::texture::ahead::on();
            let copy = if capture || show_after || upload_ahead {
                crate::resource::host_copy(resource)
            } else {
                None
            };
            let texture = if capture || show_after || upload_ahead {
                copy.as_ref().map(|c| &c.texture)
            } else {
                crate::resource::host_resource(resource)
            };
            if let Some(texture) = texture {
                if let Some(copy) = &copy {
                    let awaiting_copy = upload_ahead && copy.first_use.hold_descriptor(
                        passive && crate::texture::ahead::eligible(copy),
                    );
                    let awaiting_growth = copy.growth_pending() && slot.is_some();
                    if (awaiting_growth || awaiting_copy || (show_after && crate::texture::title_written(texture)))
                        && !copy.upload_visibility.visible(slot)
                    {
                        *deferred = true;
                        return None;
                    }
                }
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if desc.is_none()
                    && let Some(format) = crate::resource::view_format(resource)
                {
                    desc = default_srv_desc(texture, format);
                }
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // Stencil-plane SRV formats (22, 47) require PlaneSlice == 1 and a 2D view;
                // depth-plane formats (21, 46) require PlaneSlice == 0.
                if let Some(d) = desc.as_mut()
                    && matches!(d.Format.0, 21 | 22 | 46 | 47)
                {
                    let want = u32::from(matches!(d.Format.0, 22 | 47));
                    match d.ViewDimension {
                        D3D12_SRV_DIMENSION_TEXTURE2D => d.Anonymous.Texture2D.PlaneSlice = want,
                        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => d.Anonymous.Texture2DArray.PlaneSlice = want,
                        _ if want == 1 => return None,
                        _ => {}
                    }
                }
                // Resident levels (`VICTORY_RESIDENT_LEVELS=1`): shift the view
                // from title mip space onto the host resource whose mip 0 is
                // `first_level`.
                let first_level = if let Some(c) = &copy {
                    c.first_level
                } else {
                    crate::resource::host_first_level(resource)
                };
                if first_level > 0
                    && let Some(d) = desc.as_mut()
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    let mips = u32::from(own.MipLevels);
                    if copy.as_ref().is_some_and(|copy| copy.view_limited) {
                        shift_held_srv_desc(d, first_level, mips);
                    } else {
                        crate::levels::shift_srv_desc(d, first_level, mips);
                    }
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                if first_level == 0
                    && let Some(first) = crate::resource::first_shown(resource)
                    && first > 0
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(desc.get_or_insert(whole), first, u32::from(own.MipLevels));
                }
                let desc = desc.as_ref().map(std::ptr::from_ref);
                if slot.is_some() && copy.as_ref().is_some_and(|c| c.view_limited || c.growth) {
                    make_held_srv(device, texture, desc, at);
                } else {
                    // SAFETY: a live texture and a slot of our heap.
                    unsafe {
                        let _driver = heap_apply_step(Stage::HeapApplyCreate);
                        device.CreateShaderResourceView(texture, desc, at);
                    };
                }
                Some(Some(texture.clone()))
            } else if slot.is_some() && crate::resource::waiting_for_growth(resource) {
                *deferred = true;
                None
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at, false)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if desc.is_none()
                && let Some(format) = crate::resource::view_format(resource)
            {
                desc = default_uav_desc(texture, format);
            }
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                let _driver = heap_apply_step(Stage::HeapApplyCreate);
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(_) | View::ConsoleSampler(_) => {
            let desc = sampler_desc(view)?;
            // SAFETY: a slot of our sampler heap.
            unsafe {
                let _driver = heap_apply_step(Stage::HeapApplyCreate);
                device.CreateSampler(&desc, at);
            };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make_checked(&view, at, show_after, passive, slot, deferred);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(dimension = resource[0], "placed unordered texture view not mirrored");
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
            } else {
                buffer_srv(address, len, srv_desc(words), at, placed_buffer_srv_cache_on())
            }
        }
    }
}

/// Remaps a placed 2D view and its minimum LOD in title mip space.
fn shift_held_srv_desc(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, first: u32, mips: u32) {
    if desc.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return;
    }
    // SAFETY: Texture2D is the member selected by the view dimension.
    let clamp = unsafe { desc.Anonymous.Texture2D.ResourceMinLODClamp };
    crate::levels::shift_srv_desc(desc, first, mips);
    desc.Anonymous.Texture2D.ResourceMinLODClamp = (clamp - first as f32).max(0.0);
}

/// Construct the SRV outside the shader-visible heap so readers see a
/// single descriptor copy when an upload publishes a changed view.
fn make_held_srv(
    device: &ID3D12Device,
    texture: &ID3D12Resource,
    desc: Option<*const D3D12_SHADER_RESOURCE_VIEW_DESC>,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    thread_local! {
        static SCRATCH: std::cell::OnceCell<Option<ID3D12DescriptorHeap>> = const { std::cell::OnceCell::new() };
    }
    SCRATCH.with(|scratch| {
        // SAFETY: the device, resource and destination slot are live. Each thread
        // owns a separate CPU-only descriptor and copies it before reusing it.
        unsafe {
            let heap = scratch.get_or_init(|| device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            }).ok());
            if let Some(heap) = heap {
                let from = heap.GetCPUDescriptorHandleForHeapStart();
                {
                    let _create = heap_apply_step(Stage::HeapApplyCreate);
                    device.CreateShaderResourceView(texture, desc, from);
                }
                let _copy = heap_apply_step(Stage::HeapApplyCopy);
                device.CopyDescriptorsSimple(1, at, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            } else {
                let _create = heap_apply_step(Stage::HeapApplyCreate);
                device.CreateShaderResourceView(texture, desc, at);
            }
        }
    });
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// Whether `texture_slot_made_from` accepts a newer view record of the very
/// same placed texture whose older view `mirror(..., false)` kept in `made`
/// when `keep_views()` is active (`VICTORY_REUPLOAD_KEPT_VIEWS=0` disables).
fn reupload_kept_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_KEPT_VIEWS").is_none_or(|v| v != "0"))
}

/// Matches a slot's `made_key` against the current title view `new_key`,
/// allowing a kept view replacement (`same_placed_texture`) when enabled.
fn slot_view_matches(
    made_key: u64,
    new_key: u64,
    allow_kept_placed: bool,
    lookup: impl Fn(u32, u32) -> Option<View>,
) -> bool {
    if made_key == new_key {
        return true;
    }
    if !allow_kept_placed {
        return false;
    }
    let Some(old) = lookup(made_key as u32, (made_key >> 32) as u32) else {
        return false;
    };
    let Some(new) = lookup(new_key as u32, (new_key >> 32) as u32) else {
        return false;
    };
    same_placed_texture(&old, &new)
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            // (Words 1 and 13 are the filler of the description's layout, not
            // part of what a texture is: `crate::resource::texture_at`.)
            let same = |from: usize, to: usize| resource[from..to] == other[from..to];
            resource[0] != 1
                && (resource == other || (crate::resource::held_only() && !crate::resource::placed_filler_kept()
                    && resource[0] == other[0] && same(2, 13)))
                && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

fn same_sampled_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Shader(a, a_desc), View::Shader(b, b_desc)) if a == b => {
            a_desc.as_ref().map(|d| &d[..2]) == b_desc.as_ref().map(|d| &d[..2])
        }
        (View::Placed(false, _, a_desc), View::Placed(false, _, b_desc)) => {
            a_desc[..2] == b_desc[..2] && same_placed_texture(a, b)
        }
        _ => false,
    }
}

/// Whether `view` names a title texture whose levels are currently unmapped
/// under `VICTORY_RESIDENT_LEVELS=1` (so a null slot must not be cached as
/// made).
fn has_no_resident_levels_view(view: &View) -> bool {
    if !crate::levels::on() {
        return false;
    }
    match view {
        View::Shader(r, _) => crate::resource::has_no_resident_levels(*r as crate::object::This),
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            crate::resource::placed_known(address, resource)
                .is_some_and(crate::resource::has_no_resident_levels)
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    crate::resource::want_level(texture, crate::resource::first_mip(desc));
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MirrorApply {
    Plain,
    Templates,
    Lean,
    Batch,
    Parallel,
}

/// [`HostHeap::mirror_slot`] before the made-shard lock: already answered,
/// or the record words to take under the lock.
enum Opened {
    Done(Option<View>),
    Lock { tag: u32, i: u32, generation: u32 },
}

/// What the made-shard lock's body decided. `Leave` is the old early
/// `return` from inside the lock (the slot was cleared or refused; nothing
/// further is unmade). `Keep` is the view the slot shows; the caller drops
/// the lock and then unmakes `stale`.
enum LockedMirror {
    Leave,
    Keep { view: View, stale: Vec<u32> },
}

pub(super) fn mirror_apply_mode() -> MirrorApply {
    static MODE: std::sync::OnceLock<MirrorApply> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if super::mirror_apply_joined() {
            MirrorApply::Parallel
        } else if std::env::var_os("VICTORY_MIRROR_APPLY_BATCH").is_some_and(|v| v == "1") {
            MirrorApply::Batch
        } else if std::env::var_os("VICTORY_MIRROR_APPLY_LEAN").is_some_and(|v| v == "1") {
            MirrorApply::Lean
        } else if std::env::var_os("VICTORY_MIRROR_APPLY_FAST").is_some_and(|v| v == "1") {
            MirrorApply::Templates
        } else {
            MirrorApply::Plain
        }
    })
}

fn inline_mirror_view(generation: u32) -> bool {
    matches!(generation >> super::KIND_SHIFT, super::CONSTANT | super::PLACED)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PendingNull {
    BufferSrv,
    BufferUav,
    Constant,
    TextureSrv(u32),
    TextureUav(u32),
}

/// Null descriptors selected by immutable record bits in `null_for_slot`.
/// Ignore object views, whose host descriptor can depend on the resource.
fn pending_null(view: &View) -> Option<PendingNull> {
    Some(match view {
        View::Constant(..) if crate::port_cbv::on() => PendingNull::BufferSrv,
        View::Constant(..) => PendingNull::Constant,
        View::Placed(false, resource, _) if resource[0] == 1 => PendingNull::BufferSrv,
        View::Placed(true, resource, _) if resource[0] == 1 => PendingNull::BufferUav,
        View::Placed(false, _, desc) => PendingNull::TextureSrv(desc[1]),
        View::Placed(true, _, desc) => PendingNull::TextureUav(desc[1]),
        _ => return None,
    })
}

fn pending_reuse(
    view: &View,
    key: u64,
    previous: u64,
    decode: impl FnOnce(u32, u32) -> Option<View>,
) -> (bool, bool) {
    let previous_generation = (previous >> 32) as u32;
    let previous_kind = previous_generation >> super::KIND_SHIFT;
    let placed_buffer = |view: &View| matches!(view, View::Placed(_, resource, _) if resource[0] == 1);
    match previous_kind {
        super::CONSTANT if matches!(view, View::Constant(..)) => return (true, false),
        super::PLACED if (key ^ previous) >> super::PLACED_ADDRESS_BITS == 0 => {
            // The high bits include the kind and shape ID. Only the address
            // changed, so both records have the same null and buffer type.
            return (true, placed_buffer(view));
        }
        super::CONSTANT | super::PLACED => {}
        _ => return (false, false),
    }
    let Some(null) = pending_null(view) else { return (false, false) };
    let Some(old) = decode(previous as u32, previous_generation) else { return (false, false) };
    (pending_null(&old) == Some(null), placed_buffer(view) && placed_buffer(&old))
}

const NULL_SRV_TEMPLATE: u64 = 1;
const NULL_BUFFER_TEMPLATE: u64 = 2;
const SHAPED_SRV_TEMPLATE: u64 = 4;
const NULL_UAV_TEMPLATE: u64 = 16;
const NULL_SAMPLER_TEMPLATE: u64 = u64::MAX;

fn sampler_desc(view: &View) -> Option<D3D12_SAMPLER_DESC> {
    match view {
        // SAFETY: 13 words in the host's sampler layout.
        View::Sampler(words) => Some(unsafe { std::ptr::from_ref(words).cast::<D3D12_SAMPLER_DESC>().read_unaligned() }),
        View::ConsoleSampler(words) => Some(crate::sampler::console(words)),
        _ => None,
    }
}

/// CreateSampler returns no status. Cache a conservative set of descriptors
/// that can be written to a fresh CPU slot. Leave other inputs on the direct
/// path so a driver rejection has the same effect on the destination.
fn sampler_template_eligible(desc: &D3D12_SAMPLER_DESC) -> bool {
    matches!(desc.Filter.0, 0 | 1 | 4 | 5 | 16 | 17 | 20 | 21 | 0x55)
        && [desc.AddressU, desc.AddressV, desc.AddressW].iter().all(|mode| (1..=5).contains(&mode.0))
        && (1..=8).contains(&desc.ComparisonFunc.0)
        && (1..=16).contains(&desc.MaxAnisotropy)
        && (-16.0..=15.0).contains(&desc.MipLODBias)
        && desc.MinLOD.is_finite()
        && desc.MaxLOD.is_finite()
        && desc.MinLOD <= desc.MaxLOD
        && desc.BorderColor.iter().all(|channel| (0.0..=1.0).contains(channel))
}

fn write_sampler(desc: &D3D12_SAMPLER_DESC, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if let Some(host) = host() {
        // SAFETY: a live CPU or shader-visible sampler slot on this device.
        unsafe {
            let _driver = heap_apply_step(Stage::HeapApplyCreate);
            host.device.CreateSampler(desc, at);
        };
    }
}

/// CPU-only templates for descriptors that reference no host resource. The
/// calling thread owns the heap so a source slot stays stable during a copy.
struct MirrorTemplates {
    _heap: ID3D12DescriptorHeap,
    base: usize,
    step: usize,
    keys: Box<[u64]>,
}

impl MirrorTemplates {
    fn new(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, count: u32) -> Option<Self> {
        // SAFETY: a live device and a CPU-only heap of the matching type.
        let (heap, base, step) = unsafe {
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: count,
                ..Default::default()
            }).ok()?;
            let base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            (heap, base, device.GetDescriptorHandleIncrementSize(kind) as usize)
        };
        Some(Self { _heap: heap, base, step, keys: vec![0; count as usize].into_boxed_slice() })
    }

    fn copy(
        &mut self,
        device: &ID3D12Device,
        kind: D3D12_DESCRIPTOR_HEAP_TYPE,
        key: u64,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
        create: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE),
    ) -> bool {
        debug_assert_ne!(key, 0);
        let index = key as usize & (self.keys.len() - 1);
        let entry = &mut self.keys[index];
        let from = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.base + index * self.step };
        let hit = *entry == key;
        if !hit {
            create(from);
            *entry = key;
        }
        // SAFETY: an initialized CPU-only source and a destination of the
        // same heap type on this device. The slot lock still protects `at`.
        unsafe {
            let _driver = heap_apply_step(Stage::HeapApplyCopy);
            device.CopyDescriptorsSimple(1, at, from, kind);
        };
        hit
    }
}

pub(super) static MIRROR_TEMPLATE_HITS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn copy_mirror_template(
    enabled: bool,
    sampler: bool,
    key: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    create: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE),
) {
    thread_local! {
        static VIEWS: std::cell::OnceCell<Option<std::cell::RefCell<MirrorTemplates>>> = const { std::cell::OnceCell::new() };
        static SAMPLERS: std::cell::OnceCell<Option<std::cell::RefCell<MirrorTemplates>>> = const { std::cell::OnceCell::new() };
    }
    if !enabled {
        return create(at);
    }
    let Some(host) = host() else { return create(at) };
    let (cache, kind, count) = if sampler {
        (&SAMPLERS, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 128)
    } else {
        (&VIEWS, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 32)
    };
    cache.with(|cache| {
        if let Some(cache) = cache.get_or_init(|| MirrorTemplates::new(&host.device, kind, count).map(std::cell::RefCell::new))
            && let Ok(mut cache) = cache.try_borrow_mut()
        {
            if cache.copy(&host.device, kind, key, at, create) {
                MIRROR_TEMPLATE_HITS[usize::from(sampler)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            create(at);
        }
    });
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    null_for_slot(view, at, false);
}

fn null_for_slot(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, cache: bool) {
    let _make = heap_apply_step(Stage::HeapApplyMake);
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    let buffer_srv = || copy_mirror_template(cache, false, NULL_BUFFER_TEMPLATE, at, null_buffer_view);
    let plain_srv = || copy_mirror_template(cache, false, NULL_SRV_TEMPLATE, at, null_view);
    let shaped_srv = |words: &[u32; 10]| {
        if (2..=10).contains(&words[1]) {
            copy_mirror_template(cache, false, SHAPED_SRV_TEMPLATE + u64::from(words[1]), at, |at| null_like(words, at));
        } else {
            plain_srv();
        }
    };
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return buffer_srv();
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return buffer_srv(),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return shaped_srv(desc),
        View::Shader(resource, None) if crate::texture::show_after() || crate::texture::ahead::on() => {
            if let Some(copy) = crate::resource::host_copy(*resource as crate::object::This)
                && let Some(desc) = default_srv_desc(&copy.texture, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32)
            {
                // SAFETY: a slot of our heap and a null SRV of the texture's shape.
                unsafe {
                    let _driver = heap_apply_step(Stage::HeapApplyCreate);
                    host.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at);
                };
            } else {
                plain_srv();
            }
            return;
        }
        View::Placed(false, _, desc) => {
            return shaped_srv(desc[..10].try_into().unwrap_or(&[0; 10]));
        }
        View::Constant(..) => {
            if crate::port_cbv::on() {
                return buffer_srv();
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            #[cfg(test)]
            mirror_apply_tests::capture_null(at, &[3, desc.BufferLocation as u32, (desc.BufferLocation >> 32) as u32, desc.SizeInBytes]);
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe {
                let _driver = heap_apply_step(Stage::HeapApplyCreate);
                host.device.CreateConstantBufferView(Some(&desc), at);
            };
        }
        _ => return plain_srv(),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    copy_mirror_template(cache, false, NULL_UAV_TEMPLATE + desc.ViewDimension.0 as u64, at, |at| {
        #[cfg(test)]
        mirror_apply_tests::capture_buffer_uav(at, &desc);
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            let _driver = heap_apply_step(Stage::HeapApplyCreate);
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                at,
            )
        };
    });
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    #[cfg(test)]
    mirror_apply_tests::capture_srv(at, &desc);
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        let _driver = heap_apply_step(Stage::HeapApplyCreate);
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    #[cfg(test)]
    mirror_apply_tests::capture_srv(at, &desc);
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        let _driver = heap_apply_step(Stage::HeapApplyCreate);
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    #[cfg(test)]
    mirror_apply_tests::capture_srv(at, &desc);
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        let _driver = heap_apply_step(Stage::HeapApplyCreate);
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_16_bit_float_and_signed_buffer_views_get_an_unsigned_twin() {
        for (format, unsigned) in [(10, 12), (14, 12), (34, 36), (38, 36), (54, 57), (59, 57)] {
            assert_eq!(half_format(format), Some(unsigned));
            assert_eq!(
                crate::resource::element(format),
                crate::resource::element(unsigned),
                "format {format}"
            );
        }
        // The unsigned formats themselves, normalised 16-bit formats, and
        // wider and narrower ones.
        for other in [0, 12, 36, 57, 11, 13, 35, 37, 56, 58, 42, 17, 30, 61] {
            assert_eq!(half_format(other), None, "format {other}");
        }
        const BUFFER: u32 = 1;
        let words = |format: u32, dimension: u32| [format, dimension, 5768, 0, 0, 0, 64, 0, 0, 0];
        // R16G16B16A16_FLOAT: a buffer of halves a program moves as they are.
        assert_eq!(
            half_view(&View::Unordered(7, 0, Some(words(10, BUFFER)))),
            Some(View::Unordered(7, 0, Some(words(12, BUFFER))))
        );
        assert_eq!(
            half_view(&View::Shader(7, Some(words(54, BUFFER)))),
            Some(View::Shader(7, Some(words(57, BUFFER))))
        );
        let mut placed = [0u32; 16];
        placed[..10].copy_from_slice(&words(38, BUFFER));
        placed[10] = 0x1234_0000;
        let mut twin = placed;
        twin[0] = 36;
        let memory = [BUFFER, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        assert_eq!(
            half_view(&View::Placed(true, memory, placed)),
            Some(View::Placed(true, memory, twin))
        );
        // The title's kind (R16G16B16A16_UINT and R16_UINT buffers), a
        // texture view (dimension 4: 2D), a view without a description, a
        // constant buffer: the title's own.
        assert_eq!(
            half_view(&View::Unordered(7, 0, Some(words(12, BUFFER)))),
            None
        );
        assert_eq!(half_view(&View::Shader(7, Some(words(57, BUFFER)))), None);
        assert_eq!(half_view(&View::Unordered(7, 0, Some(words(10, 4)))), None);
        assert_eq!(half_view(&View::Shader(7, None)), None);
        assert_eq!(half_view(&View::Constant(0x1000, 256)), None);
    }

    /// The buffer views through which the integers a shader moves halves
    /// as are not what the console gives are named; the title's are not.
    #[test]
    fn views_whose_values_the_console_would_convert_are_named() {
        const BUFFER: u32 = 1;
        let words = |format: u32, dimension: u32| [format, dimension, 5768, 0, 0, 0, 64, 0, 0, 0];
        for exact in [10, 12, 14, 34, 36, 38, 54, 57, 59, 25, 30, 50, 62] {
            let view = View::Unordered(7, 0, Some(words(exact, BUFFER)));
            assert_eq!(half_inexact(&view), None, "format {exact}");
        }
        // R32_FLOAT, R32_UINT, R16G16B16A16_UNORM, R8G8B8A8_UNORM, R8_SINT,
        // and a structured or raw view (no format).
        for inexact in [41, 42, 11, 28, 64, 0] {
            let view = View::Shader(7, Some(words(inexact, BUFFER)));
            assert_eq!(half_inexact(&view), Some(inexact));
        }
        let mut placed = [0u32; 16];
        placed[..10].copy_from_slice(&words(41, BUFFER));
        let memory = [BUFFER, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        assert_eq!(half_inexact(&View::Placed(true, memory, placed)), Some(41));
        // Not a buffer view.
        assert_eq!(half_inexact(&View::Shader(7, Some(words(41, 4)))), None);
        assert_eq!(half_inexact(&View::Constant(0x1000, 256)), None);
    }

    /// The two ways a translated `buffer_load_format_d16_xyzw` and
    /// `buffer_store_format_d16_xyzw` have moved a typed buffer's 16-bit
    /// channels, on the host device, over a buffer that holds every 16-bit
    /// pattern. As unsigned integers through an unsigned view (the title's
    /// own R16G16B16A16_UINT, or the twin `half_view` gives a float one)
    /// every pattern comes back as it was. By way of floats, as before
    /// (load as floats, each to its half's bits; each half widened and
    /// stored as a float): through the title's integer view that is
    /// outside what D3D12 defines, and what the device gives is printed,
    /// not checked (1 pattern of 65,536 on the cards tried: the network
    /// that moves the title's faces computed zeros).
    #[test]
    fn halves_cross_an_unsigned_buffer_view_unchanged() {
        const MOVES: &str = r#"
#define RS "DescriptorTable(UAV(u0, numDescriptors=2))"
#ifdef BY_FLOATS
RWBuffer<float4> from : register(u0);
RWBuffer<float4> to : register(u1);
#else
RWBuffer<uint4> from : register(u0);
RWBuffer<uint4> to : register(u1);
#endif
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void BY_FLOATS_OR_NOT(uint3 id : SV_DispatchThreadID) {
#ifdef BY_FLOATS
    uint4 h = f32tof16(from[id.x]);
#else
    uint4 h = from[id.x] & 0xffff;
#endif
    uint low = h.x | h.y << 16;
    uint high = h.z | h.w << 16;
#ifdef BY_FLOATS
    to[id.x] = float4(f16tof32(low), f16tof32(low >> 16), f16tof32(high), f16tof32(high >> 16));
#else
    to[id.x] = uint4(low & 0xffff, low >> 16, high & 0xffff, high >> 16);
#endif
}
"#;
        const ELEMENTS: usize = 1 << 14;
        const BYTES: u64 = ELEMENTS as u64 * 8;
        const TITLES: u32 = 12; // R16G16B16A16_UINT
        let Some(host) = host() else {
            return; // no host GPU
        };
        let heap: ID3D12DescriptorHeap = {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            // SAFETY: plain heap creation.
            unsafe { host.device.CreateDescriptorHeap(&desc) }.expect("a view heap")
        };
        // How many of the 65,536 patterns come back as they were, moved by
        // the program `by_floats` or not, through views in `format`.
        let moved = |by_floats: bool, format: u32| -> usize {
            let source = if by_floats {
                MOVES
                    .replace("BY_FLOATS_OR_NOT", "main")
                    .replace("#ifdef BY_FLOATS", "#if 1")
            } else {
                MOVES
                    .replace("BY_FLOATS_OR_NOT", "main")
                    .replace("#ifdef BY_FLOATS", "#if 0")
            };
            let code = crate::host::compile(
                &source,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
            )
            .expect("the test's shader");
            let (from, filled) = host.shared_buffer(BYTES).expect("a buffer");
            let (to, result) = host.shared_buffer(BYTES).expect("a buffer");
            // SAFETY: the shader's own root signature and plain creation
            // calls; both mappings hold `BYTES` bytes; the views are of
            // live buffers, in slots of the heap made above; an open list.
            unsafe {
                let root: ID3D12RootSignature = host
                    .device
                    .CreateRootSignature(0, &code)
                    .expect("a root signature");
                let pso: ID3D12PipelineState = host
                    .device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .expect("a pipeline");
                let filled = std::slice::from_raw_parts_mut(filled.cast::<u16>(), ELEMENTS * 4);
                for (pattern, half) in filled.iter_mut().enumerate() {
                    *half = pattern as u16;
                }
                std::ptr::write_bytes(result, 0xee, BYTES as usize);
                let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT(format as i32),
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            NumElements: ELEMENTS as u32,
                            ..Default::default()
                        },
                    },
                };
                let start = heap.GetCPUDescriptorHandleForHeapStart();
                let step = host
                    .device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize;
                host.device.CreateUnorderedAccessView(
                    &from,
                    None::<&ID3D12Resource>,
                    Some(&view),
                    start,
                );
                let second = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: start.ptr + step,
                };
                host.device.CreateUnorderedAccessView(
                    &to,
                    None::<&ID3D12Resource>,
                    Some(&view),
                    second,
                );
                let list = host.new_list().expect("a host list");
                list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list
                    .SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
                list.list.Dispatch(ELEMENTS as u32 / 64, 1, 1);
                list.close();
                host.execute(&[&list]);
                assert!(
                    host.device.GetDeviceRemovedReason().is_ok(),
                    "the device, after views in format {format}"
                );
                let result = std::slice::from_raw_parts(result.cast::<u16>(), ELEMENTS * 4);
                (0..=u16::MAX)
                    .filter(|&p| result[usize::from(p)] == p)
                    .count()
            }
        };
        // A float view of halves is shown as the title's kind of view.
        assert_eq!(half_format(10), Some(TITLES));
        let unsigned = moved(false, TITLES);
        let by_floats = moved(true, TITLES);
        eprintln!(
            "halves through an R16G16B16A16_UINT buffer view: {unsigned} of 65536 patterns came back unchanged moved as unsigned integers, {by_floats} moved by way of floats"
        );
        assert_eq!(
            unsigned, 65_536,
            "patterns unchanged, moved as unsigned integers"
        );
    }

    /// A view of a host copy that begins at a later level shows the same
    /// levels of it.
    #[test]
    fn views_count_from_the_first_level_of_the_host_copy() {
        let view = |first, levels, clamp| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            desc.Anonymous.Texture2D.ResourceMinLODClamp = clamp;
            shift_held_srv_desc(&mut desc, 3, 7);
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp)
        };
        assert_eq!(view(3, 4, 0.0), (0, 4, 0.0));
        assert_eq!(view(5, u32::MAX, 5.5), (2, u32::MAX, 2.5));
        // (Two levels the copy has not.)
        assert_eq!(view(1, 4, 0.0), (0, 2, 0.0));
    }

    /// Memory past the levels a slot's view shows is not its texture's.
    #[test]
    fn a_view_of_smaller_levels_is_not_told_of_memory_past_them() {
        let mut spans = Spans::default();
        spans.note(1, 0x10000, 0x50000, true);
        spans.shows(1, 3, 0x12000);
        spans.note(2, 0x10000, 0x50000, true);
        spans.shows(2, 0, 0x50000);
        assert_eq!(spans.slots_holding(0x11000, 0x11800), vec![1, 2]);
        assert_eq!(spans.slots_holding(0x20000, 0x21000), vec![2]);
        assert_eq!(spans.slots_in(0x20000, 0x21000), vec![2]);
        spans.forget(2);
        assert!(spans.slots_in(0x20000, 0x21000).is_empty());
        assert_eq!(spans.slots_in(0x0, 0x10001), vec![1]);
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3, u64::MAX);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1, u64::MAX);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    /// When `keep_views()` leaves an older blurry view key in `made` after
    /// the title writes a sharper placed view (`MostDetailedMip` /
    /// `ResourceMinLODClamp` lowered) to the same slot,
    /// `slot_view_matches` still matches it when `VICTORY_REUPLOAD_KEPT_VIEWS`
    /// is enabled so a full card does not block the sharper view.
    #[test]
    fn kept_sharper_placed_view_allows_reupload_when_card_is_full() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, clamp: f32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[8], desc[10], desc[11]) =
                (98, 4, first_mip, 8 - first_mip, clamp.to_bits(), address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 3.0, 0x1000_0000);
        let high = view(texture, 0, 0.0, 0x1000_0000);
        let other = view(texture, 0, 0.0, 0x2000_0000);
        let lookup = |idx: u32, _gen: u32| match idx {
            1 => Some(low.clone()),
            2 => Some(high.clone()),
            3 => Some(other.clone()),
            _ => None,
        };
        // Same view always matches; kept sharper view of the same placed texture
        // matches only when `VICTORY_REUPLOAD_KEPT_VIEWS` is enabled.
        assert!(slot_view_matches(1, 1, false, lookup));
        assert!(!slot_view_matches(1, 2, false, lookup));
        assert!(slot_view_matches(1, 2, true, lookup));
        // A different placed address is a different texture and still blocked.
        assert!(!slot_view_matches(1, 3, true, lookup));
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    #[test]
    fn at_once_serves_oldest_due_before_retries_and_new_writes() {
        let mut q = TextureQueue::default();
        q.written(9, 2, 0, false);
        q.written(1, 3, 0, false);
        q.written(2, 4, 20, false);
        let retry = q.slots[&9].write;
        q.later(9, retry, 8, 100);
        q.written(3, 10, 0, false);
        assert_eq!(q.oldest_due(10, 1)[0].0, 1);
        assert_eq!(q.oldest_due(10, 10).iter().map(|d| d.0).collect::<Vec<_>>(), [1, 9, 3]);
        q.memory_ready(2, 10);
        assert_eq!(q.oldest_due(10, 10).iter().map(|d| d.0).collect::<Vec<_>>(), [1, 9, 3, 2]);
    }

    #[test]
    fn completed_texture_memory_cancels_backoff_and_old_upload_observations() {
        let mut q = TextureQueue::default();
        q.written(1, 1, 0, false);
        let write = q.slots[&1].write;
        q.recheck(1, write, 99, (4096, 4096), 11, 2, 6);
        q.memory_ready(1, 15);
        assert_eq!(q.slots[&1].written, 1);
        assert_eq!(q.checked(1), None);
        assert_eq!(q.oldest_due(15, 5)[0].0, 1);
        q.done(1, write);
        assert_eq!(q.oldest_due(15, 5).len(), 1);
        let write = q.slots[&1].write;
        q.partly(1, write, 30, 4096);
        q.memory_ready(1, 20);
        assert_eq!(q.mapped(1), 0);
        assert_eq!(q.oldest_due(20, 5).len(), 1);
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    #[test]
    fn timed_recheck_bounds_pass_and_serves_oldest_first() {
        let mut q = TextureQueue::default();
        let limit = Some(crate::draw::RECHECK_PASS_BYTES);
        let one_meg = 1 << 20;
        let per_look = crate::draw::RECHECK_FINGERPRINT_BYTES;
        let fit = usize::try_from(crate::draw::RECHECK_PASS_BYTES / per_look).unwrap();
        let total = fit + 5;

        // Schedule `total` periodic rechecks: slots 0..fit due at 1000 ms,
        // slots fit..total due at 1100 ms.
        for i in 0..total as u32 {
            q.written(i, 1, 0, false);
            let write = q.slots[&i].write;
            let due_ms = if (i as usize) < fit { 1000 } else { 1100 };
            q.recheck_at(i, write, 1, Some(due_ms), (0x1000, one_meg), 11 + u64::from(i), 0, 1, false);
        }

        // Not due before 1000 ms even at a high frame number.
        assert!(q.due_at(10_000, 999, 8192, limit).is_empty());

        // At 1000 ms: oldest `fit` slots fit within 64 MiB.
        let pass1: Vec<u32> = q.due_at(2, 1000, 8192, limit).into_iter().map(|d| d.0).collect();
        assert_eq!(pass1.len(), fit);
        assert_eq!(pass1, (0..fit as u32).collect::<Vec<_>>());

        // At 1200 ms with all `total` due, plus a fresh slot written later:
        // fresh runs first, then oldest `fit` periodic looks (starting at 0).
        q.written(9999, 2, 0, false);
        let pass2: Vec<u32> = q.due_at(2, 1200, 8192, limit).into_iter().map(|d| d.0).collect();
        assert_eq!(pass2[0], 9999);
        assert_eq!(&pass2[1..], &(0..fit as u32).collect::<Vec<_>>()[..]);

        // Advance the first `fit` slots to 5200 ms; the 5 deferred slots at
        // 1100 ms plus a newly due slot at 1200 ms run oldest first on the next pass.
        for i in 0..fit as u32 {
            let write = q.slots[&i].write;
            q.recheck_at(i, write, 2, Some(5200), (0x1000, one_meg), 11 + u64::from(i), 1, 1, false);
        }
        q.written(9998, 2, 0, false);
        let w_new = q.slots[&9998].write;
        q.recheck_at(9998, w_new, 2, Some(1200), (0x1000, one_meg), 99, 0, 1, false);
        let w_fresh = q.slots[&9999].write;
        q.done(9999, w_fresh);

        let pass3: Vec<u32> = q.due_at(2, 1200, 8192, limit).into_iter().map(|d| d.0).collect();
        let mut expected: Vec<u32> = (fit as u32..total as u32).collect();
        expected.push(9998);
        assert_eq!(pass3, expected);

        // `later` clears timed recheck state so backoff uses frames again.
        q.later(9998, w_new, 10, 16);
        assert_eq!(q.checked_at(9998), None);
        assert!(!q.due_at(11, 1000, 8192, limit).iter().any(|d| d.0 == 9998));
        assert!(q.due_at(12, 1000, 8192, limit).contains(&(9998, w_new)));
    }

    #[test]
    fn settling_recheck_survives_hold_room_and_clears_on_later_or_reset() {
        let mut q = TextureQueue::default();
        let limit = Some(crate::draw::RECHECK_PASS_BYTES);
        q.written(7, 1, 0, false);
        let write = q.slots[&7].write;
        q.recheck_at(7, write, 1, Some(1250), (0x2000, 4096), 0xbeef, 0, 1, true);

        assert_eq!(q.checked_at(7), Some((0x2000, 4096, 0xbeef, 0, 1, Some(1250), true)));
        assert_eq!(q.census_at(1, 1200)[2], 0, "settling timed recheck is not waiting for memory");

        // Holding and restoring room keeps the settling fingerprint and state.
        q.hold(7, write, 50);
        assert_eq!(q.checked_at(7), Some((0x2000, 4096, 0xbeef, 0, 1, None, true)));
        assert_eq!(q.room(5), 1);
        assert_eq!(q.due_at(5, 1300, 16, limit), [(7, write)]);
        assert!(q.checked_at(7).unwrap().6);

        // `later` clears settling and checked state.
        q.later(7, write, 6, 16);
        assert_eq!(q.checked_at(7), None);
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true, false), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true, false), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true, false), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);

        // Partly uploaded slot (`mapped > 0`): a page write under it resets
        // `mapped` to 0 and makes it due again even if the mapped byte count
        // did not grow.
        let (queued, write) = heap.texture_slots_due(62, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, Some((70, 4096)));
        assert_eq!(heap.texture_slot_mapped(1), 4096);
        assert_eq!(slots(63), []);
        assert_eq!(heap.slots_written_under(&written, 64, true, false), [1, 1, 1]);
        assert_eq!(heap.texture_slot_mapped(1), 0);
        assert_eq!(slots(66), [1]);
    }

    #[test]
    fn at_once_completed_maps_and_writes_wake_slots_waiting_for_their_first_upload() {
        let Some(heap) = HostHeap::new(false, 8) else { return };
        let at = 0x7fe8_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        heap.note_buffer(1, Some(&view), false);
        let delay = |frame| {
            let write = heap.textures.lock().unwrap().slots[&1].write;
            heap.texture_slot_later(1, write, frame, 100);
        };
        let due = |frame| heap.texture_slots_due(frame, 8).0.len();

        delay(50);
        delay(51);
        assert_eq!(due(51), 0);
        let before = (at, at + 0x1000, false);
        let after = (at, at + 0x1000, true);
        assert_eq!(heap.queue_remapped_ranges(&[before, after], false, 51), 1);
        assert_eq!(due(51), 1);
        let write = heap.texture_slots_due(51, 8).0[0].1;
        heap.texture_slot_done(1, write, None);

        assert_eq!(heap.queue_remapped_ranges(&[after, before], false, 60), 1);
        assert_eq!(due(60), 0);
        assert_eq!(heap.slots_written_under(&[(at, at + 0x1000)], 60, true, true), [1, 0, 1]);
        assert_eq!(due(60), 1);
    }

    /// A `tabled` slot skipped by the heap pass after deferring a staging
    /// refresh is re-queued for upload once its staging buffer turns dirty.
    #[test]
    fn skipped_tabled_slot_is_requeued_when_staging_turns_dirty() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let at = 0x7fee_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let (_, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);

        // Clean deferred refresh: not re-queued.
        heap.watch_tabled_slot(1, 0x1000);
        assert_eq!(heap.queue_dirty_tabled(70, |_| false), 0);
        assert_eq!(slots(70), []);

        // Dirty after submission's `Staging::refresh`: due immediately on next pass.
        heap.watch_tabled_slot(1, 0x1000);
        assert_eq!(heap.queue_dirty_tabled(71, |res| res == 0x1000), 1);
        assert_eq!(slots(71), [1]);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let _one = REMAPPED_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [1]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// The tests that take [`REMAPPED`] and [`OVERFLOWED`], one at a time.
    static REMAPPED_TESTS: Mutex<()> = Mutex::new(());

    /// Ranges dropped on overflow make every placed slot due at the next
    /// pass, once; the pass after has nothing to do.
    #[test]
    fn overflowed_ranges_make_every_placed_slot_due_once() {
        let _one = REMAPPED_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(3, Some(&view), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 3);
        heap.texture_slot_done(3, write, None);
        REMAPPED.lock().unwrap().clear();
        OVERFLOWED.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(51), [3]);
        assert_eq!(heap.texture_slots_remapped(52), 0);
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| {
            let mut slots: Vec<_> = heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect();
            slots.sort_unstable();
            slots
        };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [2, 3]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [2, 3]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
    }

    #[test]
    fn tabled_placed_slot_keeps_its_span_for_page_writes_and_remaps() {
        let _one = REMAPPED_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let at = 0x7fec_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        let frame = crate::frame::current();
        heap.tabled_in(4, true, frame);
        assert!(heap.note_buffer(4, Some(&view), false).is_empty());
        assert_eq!(slots(frame + TABLED_GRACE), [4]);
        // A table draw looking at the same placed view removes it from the
        // queue (`read_now`), yet keeps its placed span tracked.
        assert!(heap.note_buffer(4, Some(&view), true).is_empty());
        assert_eq!(slots(u64::MAX), []);
        // A DirectStorage page write under the tabled placed slot still makes it due.
        assert_eq!(heap.slots_written_under(&[(at, at + 0x1000)], frame + TABLED_GRACE, true, false), [1, 1, 1]);
        assert_eq!(slots(frame + TABLED_GRACE + PAGE_WRITE_AFTER), [4]);
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }
}

#[cfg(test)]
mod record_print_tests {
    use super::record_print;

    /// Equal records print alike; a record that differs in any one byte,
    /// or in its length, prints otherwise.
    #[test]
    fn a_record_that_changed_prints_otherwise() {
        let record: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(37).wrapping_add(5)).collect();
        let print = record_print(&record);
        assert_eq!(print, record_print(&record.clone()));
        for at in 0..32 {
            for bit in 0..8 {
                let mut other = record.clone();
                other[at] ^= 1 << bit;
                assert_ne!(record_print(&other), print, "byte {at} bit {bit}");
            }
        }
        assert_ne!(record_print(&record[..16]), print);
        assert_ne!(record_print(&[0u8; 32]), record_print(&[0u8; 16]));
        // A record of zeros is told from "never looked at" by the caller's `| 1`.
        assert_ne!(record_print(&[0u8; 32]) | 1, 0);
    }
}

#[cfg(test)]
mod own_copy_tests {
    use super::{buffer_view_ok, own_bytes_if, DXGI_FORMAT_R32_TYPELESS};

    /// A buffer view gets a copy of its own bytes only when it has no host
    /// view on its buffer's copy: off that copy's elements, not a structured
    /// view that can be a raw view of the same bytes, or a raw view whose
    /// shifted start is off 16 bytes.
    #[test]
    fn a_view_off_its_copys_elements_gets_its_own_bytes() {
        let base = 0xd_9000_0000u64;
        // On an element: the buffer's copy (the two cases of every run's
        // log are the ones below).
        assert_eq!(own_bytes_if(true, true, 24, base, 3, 10, 12, 0, false, false), None);
        assert_eq!(own_bytes_if(true, true, 0, base, 0, 10, 12, 0, false, false), None);
        // A typed view of 12-byte elements, 5,222,240 bytes into its copy
        // (8 past an element): its own bytes, from its first element.
        assert_eq!(own_bytes_if(true, true, 5_222_240, base, 3, 10, 12, 0, false, false), Some((base + 36, 120)));
        // A structured view of 32-byte elements 8 bytes in: not on 16, so
        // no raw view of the copy either.
        assert_eq!(own_bytes_if(true, true, 8, base, 2, 4, 32, 32, true, false), Some((base + 64, 128)));
        // The same 16 bytes in: off its elements, but a raw view of the
        // copy's bytes does (as before).
        assert_eq!(own_bytes_if(true, true, 16, base, 2, 4, 32, 32, true, false), None);
        // A raw view (4-byte elements) 8 bytes into the copy (`first = 0`)
        // or at `first = 2` (`offset = 0`): `offset / 4 + first = 2` fails
        // `buffer_view_ok`'s 16-byte raw alignment and would otherwise be left
        // null; it gets its own copy starting at `base + first * 4` (`first = 0`).
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 2, 72, 0, true, 4_194_304));
        assert_eq!(own_bytes_if(true, true, 8, base, 0, 72, 4, 0, false, true), Some((base, 288)));
        assert_eq!(own_bytes_if(true, true, 0, base, 2, 72, 4, 0, false, true), Some((base + 8, 288)));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 72, 0, true, 288));
        // A raw view whose `offset + first * 4` is 16-byte aligned (`8 + 2*4 = 16`,
        // or `offset = 16, first = 0`) keeps the buffer's copy (`first = 4`).
        assert_eq!(own_bytes_if(true, true, 8, base, 2, 72, 4, 0, false, true), None);
        assert_eq!(own_bytes_if(true, true, 16, base, 0, 72, 4, 0, false, true), None);
        // `VICTORY_RAW_OWN_COPY=0` leaves misaligned raw views on the copy.
        assert_eq!(own_bytes_if(true, false, 8, base, 0, 72, 4, 0, false, true), None);
        // No elements, no size, or the switch off: as before.
        assert_eq!(own_bytes_if(true, true, 8, base, 2, 0, 32, 32, true, false), None);
        assert_eq!(own_bytes_if(true, true, 8, base, 2, 4, 0, 0, false, false), None);
        assert_eq!(own_bytes_if(false, true, 8, base, 2, 4, 32, 32, true, false), None);
    }
}

#[cfg(test)]
mod format_cast_tests {
    use super::{HostHeap, default_srv_desc, default_uav_desc, fits, host};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    pub(super) fn test_texture(device: &ID3D12Device, format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: valid device and resource description.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res)
                .unwrap();
        }
        res.unwrap()
    }

    #[test]
    fn typeless_textures_preserve_srgb_and_snorm_view_formats() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let bc7 = test_texture(&host.device, DXGI_FORMAT_BC7_TYPELESS, D3D12_RESOURCE_FLAG_NONE);
        let mut srgb = DXGI_FORMAT_BC7_UNORM_SRGB;
        assert!(fits(&bc7, Some(&mut srgb), false));
        assert_eq!(srgb, DXGI_FORMAT_BC7_UNORM_SRGB);

        let mut unorm = DXGI_FORMAT_BC7_UNORM;
        assert!(fits(&bc7, Some(&mut unorm), false));
        assert_eq!(unorm, DXGI_FORMAT_BC7_UNORM);

        let bc5 = test_texture(&host.device, DXGI_FORMAT_BC5_TYPELESS, D3D12_RESOURCE_FLAG_NONE);
        let mut snorm = DXGI_FORMAT_BC5_SNORM;
        assert!(fits(&bc5, Some(&mut snorm), false));
        assert_eq!(snorm, DXGI_FORMAT_BC5_SNORM);

        // No explicit view description requires a synthesized format on typeless textures.
        assert!(!fits(&bc7, None, false));
        let mut srv = default_srv_desc(&bc7, 99).unwrap();
        assert!(fits(&bc7, Some(&mut srv.Format), false));
        assert_eq!(srv.Format, DXGI_FORMAT_BC7_UNORM_SRGB);

        // Typeless UAV linearizes sRGB view formats while keeping explicit linear views.
        let uav_tex = test_texture(
            &host.device,
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let mut uav = default_uav_desc(&uav_tex, 29).unwrap();
        assert!(fits(&uav_tex, Some(&mut uav.Format), true));
        assert_eq!(uav.Format, DXGI_FORMAT_R8G8B8A8_UNORM);

        // Typeless resources reject typeless, depth DSV, cross-family, and invalid UAV formats.
        let mut bad_typeless = DXGI_FORMAT_BC7_TYPELESS;
        assert!(!fits(&bc7, Some(&mut bad_typeless), false));
        let r32 = test_texture(&host.device, DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_NONE);
        let mut bad_dsv = DXGI_FORMAT_D32_FLOAT;
        assert!(!fits(&r32, Some(&mut bad_dsv), false));
        assert!(default_srv_desc(&r32, 40).is_none());
        assert!(default_srv_desc(&bc7, 97).is_none());
        let r8 = test_texture(&host.device, DXGI_FORMAT_R8_TYPELESS, D3D12_RESOURCE_FLAG_NONE);
        let mut a8_on_r8 = DXGI_FORMAT_A8_UNORM;
        assert!(!fits(&r8, Some(&mut a8_on_r8), false));
        let a8 = test_texture(&host.device, DXGI_FORMAT_A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let mut r8_on_a8 = DXGI_FORMAT_R8_UNORM;
        assert!(!fits(&a8, Some(&mut r8_on_a8), false));
        let mut bc_uav = DXGI_FORMAT_BC7_UNORM;
        assert!(!fits(&uav_tex, Some(&mut bc_uav), true));
    }

    #[test]
    fn placed_a8_unorm_from_kl04_makes_valid_srv() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let mut backing = vec![0u8; 4096];
        let addr = backing.as_mut_ptr() as u64;
        // Exact Placed parameters from kl04.err line 614 (DXGI_FORMAT_A8_UNORM = 65).
        let resource_words = [3, 0, 0, 0, 4, 0, 4, 65537, 65, 1, 0, 261, 3145728, 32762];
        let mut desc_words = [65, 4, 5768, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3];
        desc_words[10] = addr as u32;
        desc_words[11] = (addr >> 32) as u32;
        let view = super::View::Placed(false, resource_words, desc_words);
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: valid device and heap description.
        let heap: ID3D12DescriptorHeap = unsafe { host.device.CreateDescriptorHeap(&heap_desc).unwrap() };
        // SAFETY: valid descriptor heap handle.
        let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        let kept = super::make(&view, at);
        assert!(kept.is_some());
        let tex = kept.unwrap().unwrap();
        // SAFETY: live resource.
        assert_eq!(unsafe { tex.GetDesc() }.Format, DXGI_FORMAT_A8_UNORM);
        assert_eq!(super::device_removed(), None);
        drop(backing);
    }

    #[test]
    fn every_castable_format_makes_valid_srv_on_host_device() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: valid device and heap description.
        let heap: ID3D12DescriptorHeap = unsafe { host.device.CreateDescriptorHeap(&heap_desc).unwrap() };
        // SAFETY: valid descriptor heap handle.
        let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        for f in 1..=191u32 {
            let widened = crate::resource::castable_format(f, 0, false, true);
            if widened == f || crate::resource::is_typeless(f) || crate::resource::DEPTH_FORMATS.iter().any(|&(d, _)| d == f) {
                continue;
            }
            let tex = test_texture(&host.device, DXGI_FORMAT(widened as i32), D3D12_RESOURCE_FLAG_NONE);
            let mut srv = default_srv_desc(&tex, f).unwrap_or_else(|| panic!("no default_srv_desc for format {f} (widened {widened})"));
            assert!(fits(&tex, Some(&mut srv.Format), false), "fits() rejected format {f} on typeless {widened}");
            // SAFETY: live texture, valid SRV desc validated by fits(), and our heap slot.
            unsafe { host.device.CreateShaderResourceView(&tex, Some(&srv), at) };
            assert_eq!(super::device_removed(), None, "CreateShaderResourceView removed device for format {f} on typeless {widened}");
        }
    }

    #[test]
    fn kept_slots_index_tracks_pins_and_unmake_pinned_clears_target_only() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(heap) = super::HostHeap::new(false, 128) else {
            return;
        };
        let tex_a = test_texture(&host.device, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let tex_b = test_texture(&host.device, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let raw_a = windows::core::Interface::as_raw(&tex_a) as usize;
        let raw_b = windows::core::Interface::as_raw(&tex_b) as usize;
        assert_ne!(raw_a, raw_b);

        let fake_key = (u64::from(u32::MAX) << 32) | 1;
        // Both pins of tex_a share a reverse-index shard. Removing the
        // first moves the second within the reverse vector.
        for (idx, offset) in [(1u32, 0u64), (2, 1), (65, 2)] {
            let (made, local) = heap.made_slot(idx);
            made.lock().unwrap_or_else(|e| e.into_inner())[local] = fake_key + offset;
        }
        heap.keep(1, Some(tex_a.clone()));
        heap.keep(2, Some(tex_b.clone()));
        heap.keep(65, Some(tex_a.clone()));

        let mut targets = std::collections::HashSet::new();
        targets.insert(raw_a);
        assert_eq!(heap.unmake_pinned_slots(&targets), 2);
        // Re-running is idempotent: no more slots pin `tex_a`.
        assert_eq!(heap.unmake_pinned_slots(&targets), 0);

        assert!(
            heap.kept[super::slot_shard(1)]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(1)
                .is_none()
        );
        assert!(
            heap.kept[super::slot_shard(65)]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(65)
                .is_none()
        );
        assert_eq!(
            heap.kept[super::slot_shard(2)]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(2)
                .map(|r| windows::core::Interface::as_raw(r) as usize),
            Some(raw_b)
        );
    }

    #[test]
    fn made_key_tracks_persistent_slots_and_clears_on_unmake() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(heap) = super::HostHeap::new(false, 4) else {
            return;
        };
        let tex = test_texture(&host.device, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let raw = windows::core::Interface::as_raw(&tex) as usize;

        assert!(!heap.is_made_key(1, 0));
        assert!(!heap.is_made_key(1, 0x1234_5678));

        let fake_key = (u64::from(u32::MAX) << 32) | 42;
        let (made, local) = heap.made_slot(1);
        made.lock().unwrap_or_else(|e| e.into_inner())[local] = fake_key;
        heap.made_keys[1].store(fake_key, std::sync::atomic::Ordering::Release);
        heap.keep(1, Some(tex));

        assert!(heap.is_made_key(1, fake_key));
        assert!(!heap.is_made_key(1, fake_key + 1));

        let mut targets = std::collections::HashSet::new();
        targets.insert(raw);
        assert_eq!(heap.unmake_pinned_slots(&targets), 1);
        assert!(!heap.is_made_key(1, fake_key));
    }

    #[test]
    fn wide_made_locks_keep_persistent_slots_independent() {
        let Some(host) = host() else { return };
        let Some(heap) = HostHeap::new_with_made_options(false, 2048, true, false) else { return };
        let slots = [1, 1 + super::SLOT_SHARDS as u32, 1 + super::WIDE_MADE_SHARDS as u32];
        let (first, first_local) = heap.made_slot(slots[0]);
        let (second, _) = heap.made_slot(slots[1]);
        let (third, third_local) = heap.made_slot(slots[2]);
        {
            let _guard = first.lock().unwrap();
            assert!(second.try_lock().is_ok());
            assert!(std::ptr::eq(first, third));
            assert_ne!(first_local, third_local);
        }

        let texture = test_texture(&host.device, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let raw = windows::core::Interface::as_raw(&texture) as usize;
        let key = (u64::from(u32::MAX) << 32) | 42;
        for slot in slots {
            let (made, local) = heap.made_slot(slot);
            made.lock().unwrap()[local] = key;
            heap.made_keys[slot as usize].store(key, std::sync::atomic::Ordering::Release);
        }
        heap.keep(slots[2], Some(texture));
        assert_eq!(heap.unmake_pinned_slots(&std::collections::HashSet::from([raw])), 1);
        assert!(heap.made(slots[0]));
        assert!(heap.made(slots[1]));
        assert!(!heap.made(slots[2]));
        assert!(!heap.is_made_key(slots[2], key));
    }

    /// The made-slots lock is skipped only for the very record a slot was
    /// made from: another generation, view, tag or no made record at all
    /// goes the locked way; slots made for tables hold their resources
    /// with the caller and let go of what an earlier owner kept.
    #[test]
    fn a_slot_is_known_only_for_the_record_it_was_made_from() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(heap) = super::HostHeap::new(false, 4) else {
            return;
        };
        let tag = crate::descriptor::VIEW_TAG;
        let mut record = [tag, 42, 7, 0, 0, 0, 0, 0u32];
        let handle = record.as_mut_ptr() as u64;
        let key = (7u64 << 32) | 42;
        assert_eq!(heap.known_record(1, handle), None);
        heap.made_keys[1].store(key, std::sync::atomic::Ordering::Release);
        heap.quick_is(1, key);
        assert_eq!(heap.known_record(1, handle), Some((42, 7)));
        // Another slot, or one past the title's.
        assert_eq!(heap.known_record(2, handle), None);
        assert_eq!(heap.known_record(4, handle), None);
        // The title rewrote the record: another generation, another view.
        record[2] = 8;
        assert_eq!(heap.known_record(1, record.as_ptr() as u64), None);
        record[2] = 7;
        record[1] = 43;
        assert_eq!(heap.known_record(1, record.as_ptr() as u64), None);
        record[1] = 42;
        record[0] = tag ^ 1;
        assert_eq!(heap.known_record(1, record.as_ptr() as u64), None);
        record[0] = tag;
        assert_eq!(heap.known_record(1, record.as_ptr() as u64), Some((42, 7)));
        // The slot unmade: not known any more.
        heap.made_keys[1].store(0, std::sync::atomic::Ordering::Release);
        heap.quick_is(1, 0);
        assert_eq!(heap.known_record(1, record.as_ptr() as u64), None);

        // A dynamic slot an earlier owner kept a texture in: made for a
        // table, it keeps nothing.
        let dynamic = heap.dynamic(2).unwrap();
        let tex = test_texture(&host.device, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        heap.keep(dynamic, Some(tex.clone()));
        assert!(heap.kept_has[dynamic as usize].load(std::sync::atomic::Ordering::Acquire));
        heap.make_null_held(dynamic);
        assert!(!heap.kept_has[dynamic as usize].load(std::sync::atomic::Ordering::Acquire));
        assert!(heap.kept[super::slot_shard(dynamic)].lock().unwrap().get(dynamic).is_none());
        heap.keep(dynamic + 1, Some(tex));
        heap.make_null_held(dynamic + 1);
        assert!(heap.kept[super::slot_shard(dynamic + 1)].lock().unwrap().get(dynamic + 1).is_none());
        heap.release(dynamic, 2);
    }

    #[test]
    fn dynamic_slots_bitmap_handles_word_boundaries_wrap_and_release() {
        let len = 256;
        let mut slots = super::DynamicSlots::new(len, true);
        let a = slots.alloc_bitmap(len, 63).unwrap();
        assert_eq!(a, 0);
        let b = slots.alloc_bitmap(len, 65).unwrap();
        assert_eq!(b, 63);
        let c = slots.alloc_bitmap(len, 128).unwrap();
        assert_eq!(c, 128);
        assert_eq!(slots.alloc_bitmap(len, 1), None);

        // Release across word boundary (slots 60..70) and verify wrapping search finds it.
        assert_eq!(slots.release_bitmap(60, 10, len), 10);
        // Double release returns 0.
        assert_eq!(slots.release_bitmap(60, 10, len), 0);
        assert_eq!(slots.alloc_bitmap(len, 11), None);
        let d = slots.alloc_bitmap(len, 10).unwrap();
        assert_eq!(d, 60);

        // Release two small gaps separated by an allocated slot; a run crossing the gap must fit.
        assert_eq!(slots.release_bitmap(10, 5, len), 5);
        assert_eq!(slots.release_bitmap(16, 4, len), 4);
        assert_eq!(slots.alloc_bitmap(len, 6), None);
        let e = slots.alloc_bitmap(len, 5).unwrap();
        assert_eq!(e, 10);
        let f = slots.alloc_bitmap(len, 1).unwrap();
        assert_eq!(f, 16);
    }
}

#[cfg(test)]
mod ray_heap_tests {
    use super::*;

    #[test]
    fn placed_buffer_slots_follow_new_and_released_owners() {
        let Some(_) = host() else { return };
        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static DATA: Aligned = Aligned([0; 512]);
        let start = DATA.0.as_ptr() as u64;
        let address = start + 256;
        let heap = HostHeap::new(false, 2).unwrap();
        let mut records = [0u64; 8];
        let handle = records.as_mut_ptr() as u64;
        let mut resource = [0; 14];
        resource[0] = 1;
        resource[4] = 64;
        let mut desc = [0; 16];
        desc[0] = super::DXGI_FORMAT_R32_UINT.0 as u32;
        desc[1] = 1;
        desc[6] = 16;
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        super::super::create_placed_srv(std::ptr::null(), &resource, &desc, handle);
        let mut unordered = desc;
        unordered[4] = 16;
        unordered[6] = 0;
        super::super::create_placed_uav(std::ptr::null(), &resource, &unordered, handle + 32);
        let verify = |shadow: &crate::shadow::Shadow| {
            for slot in 0..2 {
                heap.mirror(slot, handle + 32 * u64::from(slot), true).unwrap();
                assert_eq!(heap.shows(slot, &shadow.buffer), Some(true));
            }
        };
        crate::memory::with_ray_memory(true, || {
            crate::shadow::register(1, start, 512);
            let outer = crate::shadow::find(address, 64).unwrap();
            verify(&outer);
            crate::shadow::register(2, address, 64);
            let inner = crate::shadow::find(address, 64).unwrap();
            assert_ne!(outer.id(), inner.id());
            verify(&inner);
            crate::shadow::unregister(2, address);
            verify(&outer);
        });
        crate::shadow::unregister(1, start);
    }

    #[test]
    fn null_typed_srv_rebinds_when_a_new_owner_places_it_on_an_element() {
        let Some(_) = host() else { return };
        #[repr(align(256))]
        struct Aligned([u8; 1024]);
        static DATA: Aligned = Aligned([0; 1024]);
        let start = DATA.0.as_ptr() as u64;
        let address = start + 256; // 4 bytes beyond a whole RGB32 element
        let heap = HostHeap::new(false, 1).unwrap();
        let mut record = [0u64; 4];
        let handle = record.as_mut_ptr() as u64;
        let mut resource = [0; 14];
        resource[0] = 1;
        resource[4] = 720;
        let mut desc = [0; 16];
        desc[0] = DXGI_FORMAT_R32G32B32_FLOAT.0 as u32;
        desc[1] = 1;
        desc[6] = 60;
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        super::super::create_placed_srv(std::ptr::null(), &resource, &desc, handle);
        let view = super::super::view(handle).unwrap();
        crate::shadow::register(3, start, 1024);
        let outer = crate::shadow::find(address, 720).unwrap();
        let mut misaligned = srv_desc(desc[..10].try_into().unwrap());
        let outer_width = unsafe { outer.buffer.GetDesc() }.Width;
        assert!(rebase_srv(&mut misaligned, outer.offset(address), outer_width).is_err());
        crate::memory::with_ray_memory(true, || {
            heap.mirror(0, handle, true).unwrap();
            let initial_shadow = buffer_copy(&view).unwrap().0;
            assert_eq!(heap.shows(0, &initial_shadow.buffer), Some(true));
            assert!(heap.buffer_owner_current(0, &view));

            crate::shadow::register(4, address, 720);
            let inner = crate::shadow::find(address, 720).unwrap();
            assert!(!heap.buffer_owner_current(0, &view));
            heap.mirror(0, handle, true).unwrap();
            assert_eq!(heap.shows(0, &inner.buffer), Some(true));
            assert!(heap.buffer_owner_current(0, &view));

            crate::shadow::unregister(4, address);
            assert!(!heap.buffer_owner_current(0, &view));
            heap.mirror(0, handle, true).unwrap();
            assert_eq!(heap.shows(0, &initial_shadow.buffer), Some(true));
            assert!(heap.buffer_owner_current(0, &view));
        });
        crate::shadow::unregister(3, start);
    }

    #[test]
    fn recreated_heap_reserves_its_own_raw_page_views() {
        let Some(mut heap) = HostHeap::new(false, 4) else {
            return;
        };
        assert_eq!(heap.raw_page_views(&[]), Some((4, 0)));
        assert_eq!(heap.raw_page_views(&[]), Some((4, 0)));
        assert_eq!(heap.dynamic(1), Some(4 + super::FIRST_RAW_PAGE_SLOTS));
        heap = HostHeap::new(false, 4).unwrap();
        assert_eq!(heap.dynamic(7), Some(4));
        assert_eq!(heap.raw_page_views(&[]), Some((11, 0)));
        assert_eq!(heap.dynamic(1), Some(11 + super::FIRST_RAW_PAGE_SLOTS));
    }
}

#[cfg(test)]
mod heap_pass_hold_tests {
    use super::{HostHeap, buffer_copy, set_draw_slot_hook};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    const STEP: u64 = 32;
    const SLOTS: u32 = 96;

    fn write_buffer(handle: u64, address: u64, elements: u32) {
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 1024;
        let mut desc = [0u32; 16];
        desc[0] = super::DXGI_FORMAT_R32_UINT.0 as u32;
        desc[1] = 1;
        desc[6] = elements;
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        super::super::create_placed_srv(std::ptr::null(), &resource, &desc, handle);
    }

    fn write_texture(handle: u64, address: u64) {
        let resource = [3u32, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[5]) = (98, 4, 5768, 1);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        super::super::create_placed_srv(std::ptr::null(), &resource, &desc, handle);
    }

    /// Aligned title bytes and the descriptor records that name them.
    struct Fixture {
        /// Kept alive so the registered title addresses stay mapped.
        #[allow(dead_code)]
        data: Vec<u8>,
        records: Vec<u8>,
        start: u64,
        resource: usize,
    }

    impl Fixture {
        fn new() -> Self {
            let data = vec![0u8; 16 * 1024 + 256];
            let start = (data.as_ptr() as usize + 255) & !255;
            let start = start as u64;
            let resource = start as usize;
            crate::shadow::register(resource, start, 8192);
            crate::shadow::register(resource + 1, start + 8192, 4096);
            let mut records = vec![0u8; SLOTS as usize * STEP as usize];
            let base = records.as_mut_ptr() as u64;
            for index in 0..SLOTS {
                let handle = base + u64::from(index) * STEP;
                if index == 10 {
                    continue;
                } else if index == 70 {
                    write_texture(handle, start + 512);
                } else if index % 2 == 0 {
                    write_buffer(handle, start + 256, 16);
                } else {
                    write_buffer(handle, start + 8192, 16);
                }
            }
            Self { data, records, start, resource }
        }

        fn slots(&mut self) -> Vec<(u32, u64)> {
            let base = self.records.as_mut_ptr() as u64;
            (0..SLOTS).map(|index| (index, base + u64::from(index) * STEP)).collect()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            crate::shadow::unregister(self.resource + 1, self.start + 8192);
            crate::shadow::unregister(self.resource, self.start);
        }
    }

    type Row = (u64, u32, Option<(u64, u64, u64)>);

    fn rows(heap: &HostHeap, slots: &[(u32, u64)], threads: Option<usize>) -> Vec<Row> {
        let views = match threads {
            None => slots.iter().map(|&(index, handle)| heap.mirror(index, handle, true)).collect(),
            Some(threads) => heap.mirror_draw_slots(slots, threads),
        };
        views.iter().zip(slots).map(|(view, &(index, _))| {
            let copy = view.as_ref().and_then(buffer_copy).map(|(shadow, address, len)| (shadow.id(), address, len));
            (heap.made_key_readonly(index), heap.stride_word(index), copy)
        }).collect()
    }

    #[test]
    fn a_placed_texture_is_not_made_with_the_buffer_slots() {
        let mut bytes = [0u8; 64];
        let handle = bytes.as_mut_ptr() as u64;
        assert!(HostHeap::draw_slot_batches(0));
        assert!(HostHeap::draw_slot_batches(handle));
        write_buffer(handle, 0x1000, 4);
        assert!(HostHeap::draw_slot_batches(handle));
        write_texture(handle + 32, 0x2000);
        assert!(!HostHeap::draw_slot_batches(handle + 32));
    }

    #[test]
    fn held_slots_match_the_one_thread_pass() {
        let Some(_) = crate::host::host() else { return };
        let Some(one) = HostHeap::new(false, SLOTS) else { return };
        let Some(held) = HostHeap::new(false, SLOTS) else { return };
        let Some(wide) = HostHeap::new(false, SLOTS) else { return };
        let mut fixture = Fixture::new();
        let slots = fixture.slots();
        let serial = rows(&one, &slots, None);
        let together = rows(&held, &slots, Some(1));
        let threaded = rows(&wide, &slots, Some(4));
        assert_eq!(together, serial);
        assert_eq!(threaded, serial);
        assert!(serial.iter().any(|row| row.2.is_some()), "a buffer view found a copy");
        drop(fixture);
    }

    static HOOK_AT: AtomicU64 = AtomicU64::new(0);

    fn rewrite_on_read(index: u32, handle: u64) {
        if !index.is_multiple_of(4) || index == 70 {
            return;
        }
        write_buffer(handle, HOOK_AT.load(Ordering::Acquire), 8);
    }

    #[test]
    fn held_slots_match_when_the_record_is_rewritten_as_it_is_read() {
        let Some(_) = crate::host::host() else { return };
        let Some(one) = HostHeap::new(false, SLOTS) else { return };
        let Some(held) = HostHeap::new(false, SLOTS) else { return };
        let mut fixture = Fixture::new();
        HOOK_AT.store(fixture.start + 8192 + 256, Ordering::Release);
        struct ClearHook;
        impl Drop for ClearHook {
            fn drop(&mut self) {
                set_draw_slot_hook(None);
            }
        }
        let _clear = ClearHook;
        set_draw_slot_hook(Some(rewrite_on_read));
        let slots = fixture.slots();
        let serial = rows(&one, &slots, None);
        let together = rows(&held, &slots, Some(1));
        set_draw_slot_hook(None);
        assert_eq!(together, serial);
        drop(fixture);
    }

    #[test]
    fn title_writes_during_the_pass_leave_a_consistent_heap() {
        let Some(_) = crate::host::host() else { return };
        let Some(before) = HostHeap::new(false, SLOTS) else { return };
        let Some(held) = HostHeap::new(false, SLOTS) else { return };
        let Some(after) = HostHeap::new(false, SLOTS) else { return };
        let mut fixture = Fixture::new();
        let slots = fixture.slots();
        let original = rows(&before, &slots, None);
        let stop = AtomicBool::new(false);
        let records = fixture.records.as_mut_ptr() as u64;
        let start = fixture.start;
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| {
                let mut flip = false;
                while !stop.load(Ordering::Relaxed) {
                    for index in (0..SLOTS).filter(|index| index % 5 == 1 && *index != 70) {
                        let handle = records + u64::from(index) * STEP;
                        let address = if flip { start + 256 } else { start + 8192 };
                        write_buffer(handle, address, 16);
                    }
                    flip = !flip;
                    std::thread::yield_now();
                }
            });
            let _during = held.mirror_draw_slots(&slots, 4);
            stop.store(true, Ordering::Relaxed);
            writer.join().unwrap();
        });
        for (index, row) in original.iter().enumerate() {
            let index = index as u32;
            if index % 5 == 1 && index != 70 {
                continue;
            }
            assert_eq!(held.made_key_readonly(index), row.0, "untouched slot {index} key");
            assert_eq!(held.stride_word(index), row.1, "untouched slot {index} stride");
        }
        let repaired = rows(&held, &slots, None);
        let fresh = rows(&after, &slots, None);
        assert_eq!(repaired, fresh);
        drop(fixture);
    }
}

#[cfg(test)]
mod mirror_apply_tests {
    use super::*;

    // D3D12 handles are opaque. Capture the descriptor inputs at the driver
    // call sites, encoding their defined fields without struct padding.
    struct CapturedHeap {
        base: usize,
        step: usize,
        bytes: Vec<[u8; 40]>,
        writes: usize,
    }

    static NULL_WRITES: Mutex<Vec<CapturedHeap>> = Mutex::new(Vec::new());
    static CAPTURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    pub(super) fn capture_null(at: D3D12_CPU_DESCRIPTOR_HANDLE, words: &[u32]) {
        if !CAPTURE.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        for heap in &mut *NULL_WRITES.lock().unwrap() {
            if let Some(slot) = at.ptr.checked_sub(heap.base)
                .filter(|delta| delta % heap.step == 0)
                .and_then(|delta| heap.bytes.get_mut(delta / heap.step))
            {
                slot.fill(0);
                for (to, word) in slot.chunks_exact_mut(4).zip(words) {
                    to.copy_from_slice(&word.to_le_bytes());
                }
                heap.writes += 1;
            }
        }
    }

    pub(super) fn capture_srv(at: D3D12_CPU_DESCRIPTOR_HANDLE, desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) {
        let fields = [1, desc.Format.0 as u32, desc.ViewDimension.0 as u32, desc.Shader4ComponentMapping];
        // SAFETY: the dimension selects the union member.
        let union = unsafe { match desc.ViewDimension {
            D3D12_SRV_DIMENSION_BUFFER => {
                let view = desc.Anonymous.Buffer;
                [view.FirstElement as u32, (view.FirstElement >> 32) as u32, view.NumElements, view.StructureByteStride, view.Flags.0 as u32]
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let view = desc.Anonymous.Texture2D;
                [view.MostDetailedMip, view.MipLevels, view.PlaneSlice, view.ResourceMinLODClamp.to_bits(), 0]
            }
            _ => return,
        }};
        let mut words = [0; 9];
        words[..4].copy_from_slice(&fields);
        words[4..].copy_from_slice(&union);
        capture_null(at, &words);
    }

    pub(super) fn capture_buffer_uav(at: D3D12_CPU_DESCRIPTOR_HANDLE, desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) {
        if desc.ViewDimension == D3D12_UAV_DIMENSION_BUFFER {
            // SAFETY: the dimension selects the buffer member.
            let view = unsafe { desc.Anonymous.Buffer };
            capture_null(at, &[2, desc.Format.0 as u32, desc.ViewDimension.0 as u32, view.FirstElement as u32,
                (view.FirstElement >> 32) as u32, view.NumElements, view.StructureByteStride,
                view.CounterOffsetInBytes as u32, (view.CounterOffsetInBytes >> 32) as u32, view.Flags.0 as u32]);
        }
    }



    /// The unsigned twin of a 16-bit float or signed format has its layout,
    /// and only buffer views in such a format are shown as another view.
    fn write_placed_buffer(slot: &mut [u8], address: u64, unordered: bool, elements: u32) {
        let resource = [1, 0, 0, 0, 4096, 0, 1, 0x1_0001, 0, 0, 0, 0, 0, 0];
        let mut desc = [0; 16];
        (desc[0], desc[1], desc[2], desc[6]) = (DXGI_FORMAT_R32_UINT.0 as u32, 1, 5768, elements);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        crate::descriptor::record(slot.as_mut_ptr() as u64, View::Placed(unordered, resource, desc));
    }

    fn write_placed_texture(slot: &mut [u8], address: u64) {
        let resource = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let mut desc = [0; 16];
        (desc[0], desc[1], desc[2], desc[5]) = (98, 4, 5768, 1);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        crate::descriptor::record(slot.as_mut_ptr() as u64, View::Placed(false, resource, desc));
    }

    #[test]
    fn mirror_apply_keeps_identical_descriptor_bytes_across_overlapping_updates() {
        const SLOTS: usize = 168;
        let Some(plain) = HostHeap::new(false, SLOTS as u32) else { return };
        let lean = HostHeap::new(false, SLOTS as u32).unwrap();
        let batch = HostHeap::new(false, SLOTS as u32).unwrap();
        let parallel = HostHeap::new(false, SLOTS as u32).unwrap();
        let modes = [(&plain, MirrorApply::Plain), (&lean, MirrorApply::Lean),
            (&batch, MirrorApply::Batch), (&parallel, MirrorApply::Parallel)];
        const STEP: usize = 32;
        let mut bytes = [0; SLOTS * STEP];
        let base = bytes.as_ptr() as usize;
        let mut due = Vec::new();
        {
            let mut heaps = NULL_WRITES.lock().unwrap();
            for (heap, _) in modes {
                heaps.push(CapturedHeap { base: heap.cpu, step: heap.step as usize, bytes: vec![[0; 40]; SLOTS], writes: 0 });
            }
            CAPTURE.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        for (heap, _) in modes {
            let (buffer, data) = host().unwrap().upload_buffer(((SLOTS + 2) * 8) as u64).unwrap();
            // SAFETY: the allocation holds the address table and header.
            unsafe { data.write_bytes(0, (SLOTS + 2) * 8) };
            heap.addresses.set((buffer, data as usize)).ok().unwrap();
            for index in 0..SLOTS as u32 {
                null_view(heap.cpu(index)); // Same descriptor as the heap's initial fill.
            }
        }
        let mut compare = |bytes: &[u8], expected: &[u32]| {
            let spans = [(0, 0, 4), (2, 2 * STEP, SLOTS - 2), (0, 0, 2)];
            for (heap, mode) in modes {
                let mut applied = Vec::new();
                let count = heap.mirror_copied_spans::<STEP>(base, bytes, spans.into_iter(), &mut due, mode, |i, _, _| applied.push(i));
                assert_eq!(count as usize, expected.len());
                assert_eq!(applied, expected);
            }
            let addresses = |heap: &HostHeap| {
                let (_, data) = heap.addresses.get().unwrap();
                // SAFETY: the mapping holds a two-word header and the slots.
                unsafe { std::slice::from_raw_parts((*data as *const u64).add(2), SLOTS) }
            };
            let stride_words = |heap: &HostHeap| {
                let Some((_, _, data)) = &heap.strides else {
                    return Vec::new();
                };
                // SAFETY: the mapping holds the stride table; the fixture uses its first slots.
                unsafe { std::slice::from_raw_parts(*data as *const u32, SLOTS).to_vec() }
            };
            let keys = |heap: &HostHeap| {
                use std::sync::atomic::Ordering::Relaxed;
                (
                    heap.pending_keys.iter().map(|key| key.load(Relaxed)).collect::<Vec<_>>(),
                    heap.made_keys.iter().map(|key| key.load(Relaxed)).collect::<Vec<_>>(),
                    heap.kept_has.iter().map(|has| has.load(Relaxed)).collect::<Vec<_>>(),
                )
            };
            let mut changes = plain.buffer_changes();
            changes.sort_unstable();
            let plain_strides = stride_words(&plain);
            let plain_keys = keys(&plain);
            for heap in [&lean, &batch, &parallel] {
                assert_eq!(plain.buffer_slots(), heap.buffer_slots());
                let mut other = heap.buffer_changes();
                other.sort_unstable();
                assert_eq!(changes, other);
                assert_eq!(addresses(&plain), addresses(heap));
                assert_eq!(plain_strides, stride_words(heap));
                assert_eq!(plain_keys, keys(heap));
                assert_eq!(heap_apply_lock(&plain.placed).by_slot, heap_apply_lock(&heap.placed).by_slot);
            }
            let heaps = NULL_WRITES.lock().unwrap();
            assert_eq!(heaps[0].bytes, heaps[1].bytes);
            assert_eq!(heaps[0].bytes, heaps[2].bytes);
            assert_eq!(heaps[0].bytes, heaps[3].bytes);
            // An address-only rewrite of a null already installed does not
            // call the device again. Batch still rewrites that null, so its
            // write count is the upper bound.
            assert!(heaps[0].writes <= heaps[2].writes);
            assert!(heaps[1].writes <= heaps[2].writes);
            assert!(heaps[3].writes <= heaps[2].writes);
        };

        write_placed_buffer(&mut bytes[0..STEP], 0x100_0000, false, 8);
        write_placed_buffer(&mut bytes[2 * STEP..3 * STEP], 0x200_0000, true, 8);
        write_placed_buffer(&mut bytes[4 * STEP..5 * STEP], 0x400_0000, false, 8);
        crate::descriptor::record((base + 6 * STEP) as u64, View::Constant(0x600_0000, 256));
        compare(&bytes, &[0, 2, 4, 6]);
        compare(&bytes, &[]);

        write_placed_buffer(&mut bytes[0..STEP], 0x100_0100, false, 8);
        write_placed_buffer(&mut bytes[2 * STEP..3 * STEP], 0x200_0100, false, 8);
        bytes[4 * STEP..5 * STEP].fill(0);
        crate::descriptor::record((base + 6 * STEP) as u64, View::Constant(0x600_0100, 256));
        compare(&bytes, &[0, 2, 4, 6]);

        write_placed_buffer(&mut bytes[0..STEP], 0x100_0000, false, 8);
        bytes[3 * STEP - 1] = 1; // Same key, changed trailing byte.
        write_placed_buffer(&mut bytes[4 * STEP..5 * STEP], 0x400_0000, true, 8);
        compare(&bytes, &[0, 2, 4]);
        compare(&bytes, &[]);
        // Large enough to split descriptor writes across the worker pool.
        for (i, slot) in bytes.chunks_exact_mut(STEP).enumerate().skip(8) {
            write_placed_buffer(slot, 0x800_0000 + i as u64 * 256, i % 2 == 0, 8);
        }
        compare(&bytes, &(8..SLOTS as u32).collect::<Vec<_>>());
        compare(&bytes, &[]);
        bytes[8 * STEP..].fill(0);
        compare(&bytes, &(8..SLOTS as u32).collect::<Vec<_>>());
        CAPTURE.store(false, std::sync::atomic::Ordering::Relaxed);
        let heaps = std::mem::take(&mut *NULL_WRITES.lock().unwrap());
        assert_ne!(heaps[0].bytes[0], heaps[0].bytes[4]); // SRV and UAV stay distinct.
        assert!(heaps[0].writes <= heaps[2].writes);
        if crate::descriptor::inline() {
            assert!(heaps[0].writes < heaps[2].writes, "address-only nulls are not written again");
        }
    }

    #[test]
    fn batch_mirror_keeps_order_across_stale_texture_spans() {
        let Some(plain) = HostHeap::new(false, 6) else { return };
        let batch = HostHeap::new(false, 6).unwrap();
        let parallel = HostHeap::new(false, 6).unwrap();
        const STEP: usize = 32;
        let mut bytes = [0; 6 * STEP];
        let base = bytes.as_ptr() as usize;
        let mut due = Vec::new();
        let mut apply = |bytes: &[u8], expected: &[u32]| {
            for (heap, mode) in [(&plain, MirrorApply::Plain), (&batch, MirrorApply::Batch), (&parallel, MirrorApply::Parallel)] {
                let mut applied = Vec::new();
                heap.mirror_copied_spans::<STEP>(
                    base, bytes, [(0, 0, 6), (2, 2 * STEP, 4)].into_iter(), &mut due, mode,
                    |index, _, _| applied.push(index),
                );
                assert_eq!(applied, expected);
            }
            let tracked = |heap: &HostHeap| {
                let spans = heap_apply_lock(&heap.placed).by_slot.clone();
                let mut queued: Vec<_> = heap_apply_lock(&heap.textures).slots.keys().copied().collect();
                queued.sort_unstable();
                let keys: Vec<_> = heap.pending_keys.iter().map(|key| key.load(std::sync::atomic::Ordering::Relaxed)).collect();
                (spans, queued, keys)
            };
            assert_eq!(tracked(&plain), tracked(&batch));
            assert_eq!(tracked(&plain), tracked(&parallel));
        };
        const ADDRESS: u64 = 0x4f_3100_0000;
        write_placed_texture(&mut bytes[3 * STEP..4 * STEP], ADDRESS + 256);
        apply(&bytes, &[3]);
        write_placed_buffer(&mut bytes[..STEP], ADDRESS + 0x10000, false, 8);
        write_placed_texture(&mut bytes[STEP..2 * STEP], ADDRESS);
        bytes[4 * STEP - 1] = 1; // Scan slot 3 after the overlapping write.
        write_placed_buffer(&mut bytes[4 * STEP..5 * STEP], ADDRESS + 0x20000, true, 8);
        apply(&bytes, &[0, 1, 3, 4]);
        if stale_rule() != Rule::Never {
            let placed = heap_apply_lock(&batch.placed);
            assert!(!placed.by_slot.contains_key(&1));
            assert_eq!(placed.by_slot.get(&3), Some(&(ADDRESS + 256)));
        }
        apply(&bytes, &[]);
        bytes[STEP..2 * STEP].fill(0);
        bytes[3 * STEP..4 * STEP].fill(0);
        apply(&bytes, &[1, 3]);
    }

    #[test]
    fn batch_mirror_tracks_freed_view_and_replacement_at_the_same_address() {
        let Some(plain) = HostHeap::new(false, 2) else { return };
        let batch = HostHeap::new(false, 2).unwrap();
        let parallel = HostHeap::new(false, 2).unwrap();
        #[repr(align(256))]
        struct Aligned([u8; 4096]);
        static DATA: Aligned = Aligned([0; 4096]);
        let address = DATA.0.as_ptr() as u64;
        let create = || {
            let words = [1u32, 0, 0, 0, 4096, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
            // SAFETY: the words hold the 56-byte resource description.
            let desc = unsafe { words.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
            let iid = crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
            let mut resource = std::ptr::null();
            let result = crate::resource::create_at_address(
                std::ptr::null(), address, &desc, 0, std::ptr::null(), &iid, &mut resource,
            );
            assert_eq!(result, crate::object::S_OK);
            resource
        };
        let release = |resource| {
            let release = crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(resource, 0x10);
            assert_eq!(release(resource), 0);
        };
        const STEP: usize = 32;
        let mut bytes = [0; 2 * STEP];
        let base = bytes.as_ptr() as usize;
        let mut due = Vec::new();
        let mut apply = |bytes: &[u8], expected: &[u32]| {
            for (heap, mode) in [(&plain, MirrorApply::Plain), (&batch, MirrorApply::Batch), (&parallel, MirrorApply::Parallel)] {
                let mut applied = Vec::new();
                heap.mirror_copied_spans::<STEP>(
                    base, bytes, std::iter::once((0, 0, 2)), &mut due, mode,
                    |index, _, _| applied.push(index),
                );
                assert_eq!(applied, expected);
            }
            assert_eq!(plain.buffer_slots(), batch.buffer_slots());
            assert_eq!(plain.buffer_slots(), parallel.buffer_slots());
        };
        let record_object = |resource| {
            let desc = [DXGI_FORMAT_R32_UINT.0 as u32, 1, 5768, 0, 0, 0, 16, 0, 0, 0];
            crate::descriptor::record((base + STEP) as u64, View::Shader(resource as usize, Some(desc)));
        };
        write_placed_buffer(&mut bytes[..STEP], address, false, 16);
        let resource = create();
        record_object(resource);
        apply(&bytes, &[0, 1]);
        let first = crate::shadow::find(address, 64).unwrap();
        for heap in [&plain, &batch, &parallel] {
            for index in 0..2 {
                heap.mirror(index, (base + index as usize * STEP) as u64, true).unwrap();
                assert_eq!(heap.shows(index, &first.buffer), Some(true));
            }
        }
        // A new address with the same shape still needs to replace the
        // resource-backed descriptor with the pending null descriptor.
        write_placed_buffer(&mut bytes[..STEP], address + 256, false, 16);
        apply(&bytes, &[0]);
        for heap in [&plain, &batch, &parallel] {
            assert!(!heap.made(0));
            assert_eq!(heap.shows(0, &first.buffer), None);
        }
        write_placed_buffer(&mut bytes[..STEP], address, false, 16);
        apply(&bytes, &[0]);
        for heap in [&plain, &batch, &parallel] {
            heap.mirror(0, base as u64, true).unwrap();
            assert_eq!(heap.shows(0, &first.buffer), Some(true));
        }
        release(resource);
        bytes[2 * STEP - 1] = 1; // Old generation still in the raw record.
        apply(&bytes, &[1]);
        for heap in [&plain, &batch, &parallel] {
            assert!(!heap.made(1));
            assert_eq!(heap.shows(1, &first.buffer), None);
        }

        let resource = create();
        let replacement = crate::shadow::find(address, 64).unwrap();
        assert_ne!(first.id(), replacement.id());
        record_object(resource);
        apply(&bytes, &[1]); // The address-only placed record is unchanged.
        crate::memory::with_ray_memory(true, || {
            for heap in [&plain, &batch, &parallel] {
                for index in 0..2 {
                    heap.mirror(index, (base + index as usize * STEP) as u64, true).unwrap();
                    assert_eq!(heap.shows(index, &replacement.buffer), Some(true));
                }
            }
        });
        bytes.fill(0);
        apply(&bytes, &[0, 1]);
        for heap in [&plain, &batch, &parallel] {
            assert!(heap.buffer_slots().is_empty());
            assert_eq!(heap.shows(0, &replacement.buffer), None);
            assert_eq!(heap.shows(1, &replacement.buffer), None);
        }
        release(resource);
    }

    #[test]
    fn lean_mirror_rechecks_equal_bytes_after_an_intervening_title_write() {
        let Some(mut heap) = HostHeap::new(false, 1) else { return };
        heap.lean_written = Slots::new(1);
        heap.lean_title_keys = vec![std::sync::atomic::AtomicU64::new(0)];
        let mut record = [0; 32];
        write_placed_buffer(&mut record, 0x100_0000, false, 8);
        let mut other = [0; 32];
        write_placed_buffer(&mut other, 0x200_0000, true, 8);
        let key = |record: &[u8; 32]| u64::from_le_bytes(record[4..12].try_into().unwrap());
        let mut live = record;
        let handle = live.as_mut_ptr() as u64;
        let apply = |record: &[u8; 32]| {
            heap.mirror_copied_spans::<32>(handle as usize, record, [(0, 0, 1)].into_iter(),
                &mut Vec::new(), MirrorApply::Parallel, |_, _, _| {})
        };
        assert_eq!(apply(&record), 1);
        assert!(heap.is_pending_key(0, key(&record)));
        assert_eq!(apply(&record), 0);

        live.copy_from_slice(&other);
        heap.mirror_title(0, handle);
        assert!(heap.is_pending_key(0, key(&other)));
        live.copy_from_slice(&record);
        assert_eq!(apply(&record), 1);
        assert!(heap.is_pending_key(0, key(&record)));

        // The snapshot is superseded. Apply the live view and leave the
        // captured bytes eligible for reconsideration on the next scan.
        assert_eq!(apply(&other), 1);
        assert!(heap.is_pending_key(0, key(&record)));
        live.copy_from_slice(&other);
        assert_eq!(apply(&other), 1);
        assert!(heap.is_pending_key(0, key(&other)));
    }

    #[test]
    #[ignore = "manual headless placed-heap timing"]
    fn measure_placed_heap_apply() {
        use crate::record_timing::{HEAP_APPLY_SAMPLE_RATE, take_heap_apply_counts, take_stage};
        let mode = mirror_apply_mode();
        let profile = crate::record_timing::heap_joined_profile();
        const STEP: usize = 32;
        const SNAPSHOTS: usize = 1856;
        const PER_SNAPSHOT: usize = 18;
        const SLOTS: usize = SNAPSHOTS * PER_SNAPSHOT;
        let stages = [Stage::HeapSyncApply, Stage::HeapApplySlot, Stage::HeapApplyDecode,
            Stage::HeapApplyMetadata, Stage::HeapApplyMake, Stage::HeapApplyCreate,
            Stage::HeapApplyCopy, Stage::HeapApplyLock, Stage::HeapApplyAudit];
        for workload in ["buffers", "mixed"] {
            let heap = HostHeap::new(false, SLOTS as u32).expect("D3D12 descriptor heap");
            let mut due = Vec::new();
            let fixtures: Vec<_> = (0..2).map(|batch| {
                let mut bytes = vec![0; STEP * SLOTS];
                for (i, slot) in bytes.chunks_exact_mut(STEP).enumerate() {
                    let address = 0x1000_0000 + ((SLOTS * batch + i) * 256) as u64;
                    match i % 8 {
                        0 => crate::descriptor::record(slot.as_mut_ptr() as u64, View::Constant(address, 256)),
                        2 | 3 if workload == "mixed" => {
                            let texture = 0x20_0000_0000 + ((SLOTS * batch + i) as u64 / 2) * 0x10000;
                            write_placed_texture(slot, texture);
                        }
                        4 if workload == "mixed" && batch == 1 => {}
                        _ => write_placed_buffer(slot, address, i % 8 == 1, 8),
                    }
                }
                bytes
            }).collect();
            for frame in 0..8 {
                let started = std::time::Instant::now();
                let rows = &fixtures[frame % fixtures.len()];
                let mut lean = (mode == MirrorApply::Parallel).then(lean::Work::new);
                for (i, bytes) in rows.chunks_exact(STEP * PER_SNAPSHOT).enumerate() {
                    let first = (i * PER_SNAPSHOT) as u32;
                    let spans = [(first, 0, PER_SNAPSHOT)];
                    if let Some(work) = &mut lean {
                        work.capture::<STEP>(&heap, spans, bytes.as_ptr() as usize, bytes, false, &mut |_, _, _, _| {});
                    } else {
                        heap.mirror_copied_spans::<STEP>(bytes.as_ptr() as usize, bytes,
                            spans.into_iter(), &mut due, mode, |_, _, _| {});
                    }
                }
                if let Some(work) = lean {
                    work.finish::<STEP>(&heap, &mut |_, _, _, _| {});
                }
                let elapsed = started.elapsed();
                let counts = take_heap_apply_counts();
                let results = stages.map(take_stage);
                let estimated_ms = results.map(|(_, ns)| ns as f64 * HEAP_APPLY_SAMPLE_RATE as f64 / 1.0e6);
                let (shared_locks, shared_ns) = take_stage(Stage::HeapApplySharedLock);
                let locks = results[7].0 * HEAP_APPLY_SAMPLE_RATE + shared_locks;
                println!("{workload} frame {frame}: wall {:.3} ms, apply {:.3} ms, counts [slots/create/copy/reuse] {counts:?}, \
                    ~{locks} lock acquisitions ({shared_locks} shared, {:.3} ms); \
                    sampled ms [slot/decode/metadata/make/create/copy/lock/audit] {:?}",
                    elapsed.as_secs_f64() * 1.0e3, results[0].1 as f64 / 1.0e6, shared_ns as f64 / 1.0e6, &estimated_ms[1..]);
                if profile {
                    let split = crate::record_timing::take_heap_joined_profile().map(|ns| ns as f64 / 1.0e6);
                    println!("joined ms [capture/finish/flush/decode/plan/made-lock/previous/metadata/write-order/write/keys/buffers/retire/aliases/fallback/audit/report/metadata-lock/fallback-lock] {split:?}");
                }
            }
        }
    }
}

#[cfg(test)]
mod heap_addresses_tests {
    use super::{HostHeap, MirrorApply, View, host, view_kind, view_stride};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32_FLOAT};

    #[test]
    fn placed_buffer_srv_templates_require_the_same_backing_and_view() {
        use super::{
            BufferSrvCache, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_SRV_DIMENSION_BUFFER,
            DXGI_FORMAT_R32_UINT, srv_desc,
        };

        let Some(host) = host() else {
            return;
        };
        let heap = HostHeap::new(false, 4).unwrap();
        let mut cache = BufferSrvCache::new(&host.device).unwrap();
        #[repr(align(256))]
        struct Aligned([u8; 2048]);
        static DATA: Aligned = Aligned([0; 2048]);
        let address = DATA.0.as_ptr() as u64;
        crate::shadow::register(281, address, 2048);
        let outer = crate::shadow::find(address, 2048).unwrap();
        let view_address = address + 256;
        let offset = outer.offset(view_address);
        let words = [
            DXGI_FORMAT_R32_UINT.0 as u32,
            D3D12_SRV_DIMENSION_BUFFER.0 as u32,
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            0, 0, 0, 16, 0, 0, 0,
        ];
        let desc = srv_desc(&words);
        cache.write(&host.device, &outer, offset, desc, heap.cpu(0)).unwrap();
        assert_eq!(cache.entries.iter().flatten().filter(|(_, ready)| *ready).count(), 0);
        cache.write(&host.device, &outer, offset, desc, heap.cpu(1)).unwrap();
        cache.write(&host.device, &outer, offset, desc, heap.cpu(2)).unwrap();
        assert!(cache.entries.iter().flatten().any(|(key, ready)| {
            key.copy == outer.id() && key.offset == offset && *ready
        }));
        cache.write(&host.device, &outer, offset + 4, desc, heap.cpu(3)).unwrap();
        assert!(cache.entries.iter().flatten().any(|(key, ready)| {
            key.copy == outer.id() && key.offset == offset + 4 && !ready
        }));

        crate::shadow::register(282, view_address, 512);
        let inner = crate::shadow::find(view_address, 512).unwrap();
        assert_ne!(inner.id(), outer.id());
        cache.write(&host.device, &inner, inner.offset(view_address), desc, heap.cpu(3)).unwrap();
        assert!(cache.entries.iter().flatten().any(|(key, ready)| {
            key.copy == inner.id() && !ready
        }));
        crate::shadow::unregister(282, view_address);
        crate::shadow::unregister(281, address);
    }

    /// `HostHeap::note_buffer` writes the buffer view's title GPU VA to
    /// `addresses` at its heap index, and zeroes it when cleared or replaced
    /// with a non-buffer view.
    /// A changed range mirrored at once (`VICTORY_MIRROR_PAGES=1`) mirrors
    /// the slots that slot by slot would: the new records, not the ones
    /// last seen, not an empty slot never looked at.
    #[test]
    fn a_range_mirrors_the_slots_one_by_one_would() {
        if host().is_none() {
            return; // no host GPU
        }
        let (Some(one), Some(range)) = (HostHeap::new(false, 8), HostHeap::new(false, 8)) else {
            return; // no host GPU
        };
        const STEP: usize = 32;
        let mut bytes = vec![0u8; 8 * STEP];
        for (i, b) in bytes.iter_mut().enumerate() {
            // Slots 0 and 5 stay empty; the others hold records of no view.
            if !(0..STEP).contains(&i) && !(5 * STEP..6 * STEP).contains(&i) {
                *b = (i % 7 + 1) as u8;
            }
        }
        let base = bytes.as_ptr() as u64;
        let slots: Vec<(u32, u64, usize)> = (0..8).map(|i| (i as u32, base + (i * STEP) as u64, i * STEP)).collect();
        let by_one = |bytes: &[u8]| -> Vec<u32> {
            slots.iter().filter(|&&(index, handle, at)| {
                one.mirror_copied(index, handle, &bytes[at..at + STEP], |_, _, _| {})
            }).map(|s| s.0).collect()
        };
        let by_range = |bytes: &[u8]| -> Vec<u32> {
            let mut seen = Vec::new();
            let n = range.mirror_copied_range(&slots, bytes, STEP, |index, _, _| seen.push(index));
            assert_eq!(n as usize, seen.len());
            seen
        };
        assert_eq!(by_one(&bytes), vec![1, 2, 3, 4, 6, 7]);
        assert_eq!(by_range(&bytes), vec![1, 2, 3, 4, 6, 7]);
        assert!(by_one(&bytes).is_empty());
        assert!(by_range(&bytes).is_empty());
        bytes[3 * STEP + 4] ^= 0x55;
        bytes[5 * STEP] = 9;
        assert_eq!(by_one(&bytes), vec![3, 5]);
        assert_eq!(by_range(&bytes), vec![3, 5]);
    }

    #[test]
    fn lean_mirror_compares_whole_records_and_applies_only_accepted_spans_in_order() {
        let (Some(legacy), Some(lean)) = (HostHeap::new(false, 8), HostHeap::new(false, 8)) else {
            return;
        };
        const STEP: usize = 32;
        let mut bytes = [0u8; 8 * STEP];
        let base = bytes.as_ptr() as usize;
        let spans = [(1, 0, 3), (5, 4 * STEP, 3)];
        let slots: Vec<_> = spans.into_iter().flat_map(|(first, at, count)| {
            (0..count).map(move |i| (first + i as u32, (base + at + i * STEP) as u64, at + i * STEP))
        }).collect();
        let mut due = Vec::new();
        let mut compare = |bytes: &[u8], expected: &[u32]| {
            let mut legacy_seen = Vec::new();
            let mut lean_seen = Vec::new();
            let legacy_count = legacy.mirror_copied_range(&slots, bytes, STEP, |i, at, record| {
                legacy_seen.push((i, at, <[u8; STEP]>::try_from(record).unwrap()));
            });
            let lean_count = lean.mirror_copied_spans::<STEP>(base, bytes, spans.into_iter(), &mut due, MirrorApply::Plain, |i, at, record| {
                lean_seen.push((i, at, <[u8; STEP]>::try_from(record).unwrap()));
            });
            assert_eq!(lean_count, legacy_count);
            assert_eq!(lean_seen, legacy_seen);
            assert!(lean_seen.iter().map(|&(i, _, _)| i).eq(expected.iter().copied()));
        };
        bytes[STEP - 1] = 1;
        bytes[2 * STEP] = 5;
        bytes[3 * STEP] = 2; // Gap covered by the snapshot, outside both spans.
        bytes[4 * STEP] = 3;
        compare(&bytes, &[1, 3, 5]);
        compare(&bytes, &[]);
        bytes[STEP - 1] = 2; // Change outside the descriptor's tag/key words.
        bytes[2 * STEP] = 0;
        bytes[3 * STEP] = 4;
        compare(&bytes, &[1, 3]);
        compare(&bytes, &[]);
    }

    #[test]
    fn mirror_templates_refresh_on_a_key_collision() {
        use super::{D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, MirrorTemplates, null_sampler};

        let Some(host) = host() else { return };
        let Some(heap) = HostHeap::new(true, 4) else { return };
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        let mut cache = MirrorTemplates::new(&host.device, kind, 2).unwrap();
        assert!(!cache.copy(&host.device, kind, 1, heap.cpu(0), null_sampler));
        assert!(cache.copy(&host.device, kind, 1, heap.cpu(1), |_| panic!("template should be reused")));
        assert!(!cache.copy(&host.device, kind, 3, heap.cpu(2), null_sampler));
        assert!(!cache.copy(&host.device, kind, 1, heap.cpu(3), null_sampler));
    }

    #[test]
    fn sampler_templates_leave_unchecked_inputs_on_the_direct_path() {
        use super::{sampler_desc, sampler_template_eligible};

        let mut words = [0; 27];
        words[6..9].fill(3);
        assert!(sampler_template_eligible(&sampler_desc(&View::ConsoleSampler(words)).unwrap()));
        words[6] = 0;
        assert!(!sampler_template_eligible(&sampler_desc(&View::ConsoleSampler(words)).unwrap()));
        words[6] = 3;
        words[9] = f32::NAN.to_bits();
        assert!(!sampler_template_eligible(&sampler_desc(&View::ConsoleSampler(words)).unwrap()));
    }

    #[test]
    fn fast_raw_mirror_preserves_buffer_promotion_and_clear_order() {
        use super::DXGI_FORMAT_R32_UINT;

        let (Some(serial), Some(fast)) = (HostHeap::new(false, 4), HostHeap::new(false, 4)) else { return };
        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static DATA: Aligned = Aligned([0; 512]);
        let address = DATA.0.as_ptr() as u64;
        crate::shadow::register(583, address, 512);
        let shadow = crate::shadow::find(address, 512).unwrap();
        let resource = [1, 0, 0, 0, 128, 0, 1, 0x1_0001, 0, 0, 0, 0, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[6]) = (DXGI_FORMAT_R32_UINT.0 as u32, 1, 5768, 16);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        let mut record = [0u64; 4];
        let handle = record.as_mut_ptr() as u64;
        crate::descriptor::record(handle, View::Placed(false, resource, desc));
        let (_, key) = crate::descriptor::view_and_key(handle).unwrap();

        for (heap, enabled) in [(&serial, MirrorApply::Plain), (&fast, MirrorApply::Templates)] {
            for slot in 0..2 {
                heap.apply_copied(slot, handle, enabled);
                assert!(heap.is_pending_key(slot, key));
                assert!(!heap.made(slot));
            }
            assert_eq!(heap.buffer_changes(), vec![0, 1]);
            heap.apply_copied(0, handle, enabled);
            assert!(heap.buffer_changes().is_empty());
            assert!(heap.mirror(0, handle, true).is_some());
            assert!(heap.is_made_key(0, key));
            assert_eq!(heap.shows(0, &shadow.buffer), Some(true));
        }

        record.fill(0);
        for (heap, enabled) in [(&serial, MirrorApply::Plain), (&fast, MirrorApply::Templates)] {
            for slot in 0..2 {
                heap.apply_copied(slot, handle, enabled);
                assert!(!heap.is_pending_key(slot, key));
                assert!(!heap.made(slot));
                assert_eq!(heap.shows(slot, &shadow.buffer), None);
            }
            assert!(heap.buffer_slots().is_empty());
        }
        crate::shadow::unregister(583, address);
    }

    #[test]
    fn note_buffer_updates_slot_addresses_table() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let bytes = (u64::from(heap.count) + 2) * 8;
        let (buffer, data) = host.upload_buffer(bytes).unwrap();
        unsafe {
            std::ptr::write_bytes(data, 0, bytes as usize);
            data.cast::<u64>().write(u64::from(heap.count));
        }
        let _ = heap.addresses.set((buffer, data as usize));
        let read_addr = |slot: usize| unsafe { *(data as *const u64).add(slot + 2) };

        let at = 0x7fec_1234_5600u64;
        let mut buf_desc = [0u32; 16];
        buf_desc[1] = 1; // D3D12_SRV_DIMENSION_BUFFER
        buf_desc[6] = 8; // NumElements
        buf_desc[7] = 16; // StructureByteStride
        (buf_desc[10], buf_desc[11]) = (at as u32, (at >> 32) as u32);
        let buf_view = View::Placed(false, [1, 0, 0, 0, 128, 0, 1, 0x1_0001, 0, 0, 0, 0, 0, 0], buf_desc);

        heap.note_buffer(3, Some(&buf_view), false);
        assert_eq!(read_addr(3), at);

        let tex_view = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        heap.note_buffer(3, Some(&tex_view), false);
        assert_eq!(read_addr(3), 0);

        heap.note_buffer(3, Some(&buf_view), false);
        assert_eq!(read_addr(3), at);

        heap.note_buffer(3, None, false);
        assert_eq!(read_addr(3), 0);
    }

    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_stride_table() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        let uav = |format, stride, flags| {
            View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]))
        };
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(57, 0, 0)), VIEW_INTEGER, "R16_UINT");
        assert_eq!(
            view_kind(&uav(59, 0, 0)),
            VIEW_INTEGER | VIEW_SIGNED,
            "R16_SINT"
        );
        assert_eq!(
            view_kind(&uav(64, 0, 0)),
            VIEW_INTEGER | VIEW_SIGNED,
            "R8_SINT"
        );
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        let srv = View::Shader(0, Some([62, 1, 5768, 0, 0, 0, 64, 0, 0, 0]));
        assert_eq!(view_kind(&srv), VIEW_INTEGER, "R8_UINT");
        assert_eq!(
            view_stride(&uav(12, 0, 0)).unwrap() | view_kind(&uav(12, 0, 0)),
            8 | VIEW_INTEGER
        );
    }

    #[test]
    fn heap_lock_free_switch_defaults_on() {
        assert!(super::heap_lock_free_from(None));
        assert!(super::heap_lock_free_from(Some("")));
        assert!(super::heap_lock_free_from(Some("1")));
        assert!(!super::heap_lock_free_from(Some("0")));
        assert!(!super::heap_lock_free_from(Some(" 0 ")));
    }

    #[test]
    fn note_buffer_draw_make_does_not_requeue_tracked_slot_into_changed() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let mut buf_desc = [0u32; 16];
        buf_desc[1] = 1; // D3D12_SRV_DIMENSION_BUFFER
        buf_desc[6] = 8; // NumElements
        buf_desc[7] = 16; // StructureByteStride
        let at = 0x7fec_1234_5600u64;
        (buf_desc[10], buf_desc[11]) = (at as u32, (at >> 32) as u32);
        let buf_view = View::Placed(false, [1, 0, 0, 0, 128, 0, 1, 0x1_0001, 0, 0, 0, 0, 0, 0], buf_desc);

        // Non-draw write queues the slot once.
        let _ = heap.note_buffer(2, Some(&buf_view), false);
        assert_eq!(heap.buffer_changes(), vec![2]);
        assert!(heap.buffer_changes().is_empty());

        // Making the slot for a draw (`seen = true`) when already in `buffers`
        // must not re-insert it into `changed`.
        let _ = heap.note_buffer(2, Some(&buf_view), true);
        assert!(heap.buffer_changes().is_empty());

        // Removing the buffer view (`None`) queues the slot so callers drop it.
        let _ = heap.note_buffer(2, None, false);
        assert_eq!(heap.buffer_changes(), vec![2]);
    }

    #[test]
    fn mirror_non_draw_dedups_pending_buffer_and_draw_clears_pending() {
        let Some(_) = host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static DATA: Aligned = Aligned([0; 512]);
        let address = DATA.0.as_ptr() as u64;
        crate::shadow::register(101, address, 512);

        let mut desc = [0u32; 16];
        desc[0] = super::DXGI_FORMAT_R32_UINT.0 as u32;
        desc[1] = 1;
        desc[6] = 16;
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        let resource = [1, 0, 0, 0, 64, 0, 1, 0x1_0001, 0, 0, 0, 0, 0, 0];
        let mut records = [0u64; 4];
        let handle = records.as_mut_ptr() as u64;
        super::super::create_placed_srv(std::ptr::null(), &resource, &desc, handle);

        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        assert_eq!(tag, super::VIEW_TAG);
        let key = u64::from(generation) << 32 | u64::from(i);

        // First non-draw mirror defers making and records `pending_keys`.
        assert!(heap.mirror(1, handle, false).is_some());
        assert!(!heap.is_made_key(1, key));
        assert!(heap.is_pending_key(1, key));
        assert_eq!(heap.buffer_changes(), vec![1]);

        // Second non-draw mirror of the same pending key skips re-queueing.
        assert!(heap.mirror(1, handle, false).is_some());
        assert!(heap.buffer_changes().is_empty());
        assert!(heap.is_pending_key(1, key));

        // Draw mirror makes the descriptor and clears `pending_keys`.
        assert!(heap.mirror(1, handle, true).is_some());
        assert!(heap.is_made_key(1, key));
        assert!(!heap.is_pending_key(1, key));
        assert!(heap.buffer_changes().is_empty());

        crate::shadow::unregister(101, address);
    }

    #[test]
    fn pending_placed_buffer_reuses_metadata_only_for_the_same_record() {
        let Some(heap) = HostHeap::new_with_made_options(false, 8, false, true) else { return };
        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static DATA: Aligned = Aligned([0; 512]);
        let address = DATA.0.as_ptr() as u64;
        crate::shadow::register(144, address, 512);
        let shadow = crate::shadow::find(address, 128).unwrap();
        let resource = [1, 0, 0, 0, 128, 0, 1, 0x1_0001, 0, 0, 0, 0, 0, 0];
        let record = |handle, format: DXGI_FORMAT| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[2], desc[6]) = (format.0 as u32, 1, 5768, 16);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            crate::descriptor::record(handle, View::Placed(false, resource, desc));
            crate::descriptor::view_and_key(handle).unwrap().1
        };
        let stride = || {
            let (_, _, data) = heap.strides.as_ref().unwrap();
            // SAFETY: a live mapping with at least two dwords.
            unsafe { (*data as *const u32).add(1).read_volatile() }
        };
        let mut records = [0u64; 4];
        let handle = records.as_mut_ptr() as u64;
        let key = record(handle, DXGI_FORMAT_R32_FLOAT);
        assert!(heap.mirror(1, handle, false).is_some());
        assert!(heap.is_pending_key(1, key));
        assert_eq!(stride(), 4);
        assert_eq!(heap.buffer_changes(), vec![1]);

        assert!(heap.mirror(1, handle, true).is_some());
        assert!(heap.is_made_key(1, key));
        assert!(!heap.is_pending_key(1, key));
        assert_eq!(heap.shows(1, &shadow.buffer), Some(true));
        assert_eq!(stride(), 4);
        assert!(heap.buffer_changes().is_empty());

        assert!(heap.mirror(2, handle, false).is_some());
        assert!(heap.is_pending_key(2, key));
        let replacement = record(handle, DXGI_FORMAT_R32G32_FLOAT);
        assert!(heap.mirror(1, handle, true).is_some());
        assert!(heap.mirror(2, handle, true).is_some());
        assert_eq!(stride(), 8);
        assert!(heap.is_made_key(1, replacement));
        assert!(heap.is_made_key(2, replacement));
        assert!(!heap.is_pending_key(2, key));
        crate::shadow::unregister(144, address);
    }

    #[test]
    fn sharded_buffer_pass_updates_spans_and_detects_changed_and_stale_slots() {
        let Some(_) = host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static DATA: Aligned = Aligned([0; 512]);
        let address = DATA.0.as_ptr() as u64;
        crate::shadow::register(102, address, 512);
        let shadow = crate::shadow::find(address, 512).unwrap();

        assert!(!heap.has_buffer_changes());
        let mut buf_desc = [0u32; 16];
        buf_desc[1] = 1;
        buf_desc[6] = 8;
        buf_desc[7] = 16;
        (buf_desc[10], buf_desc[11]) = (address as u32, (address >> 32) as u32);
        let buf_view = View::Placed(false, [1, 0, 0, 0, 256, 0, 1, 0x1_0001, 0, 0, 0, 0, 0, 0], buf_desc);

        // Mark two slots across different shards as changed.
        let _ = heap.note_buffer(1, Some(&buf_view), false);
        let _ = heap.note_buffer(2, Some(&buf_view), false);
        assert!(heap.has_buffer_changes());
        let mut changed = heap.take_changed_with_keys();
        changed.sort_unstable();
        assert_eq!(changed, vec![(1, 0), (2, 0)]);
        assert!(!heap.has_buffer_changes());

        // Apply non-overlapping ranges on the same shadow and verify merged span.
        let mut touched = std::collections::HashMap::new();
        heap.apply_buffer_updates(
            vec![
                (1, 11, Some((shadow.clone(), address, address + 128))),
                (2, 22, Some((shadow.clone(), address + 128, address + 256))),
                (3, 33, None), // unbacked
            ],
            Some(&mut touched),
            false,
            false,
        );
        assert_eq!(touched.len(), 1);
        let span = touched.values().next().unwrap();
        assert_eq!((span.1, span.2), (address, address + 256));

        let (views, frame_spans) = heap.frame_buffer_spans();
        assert_eq!(views, 2);
        assert_eq!(frame_spans.len(), 1);
        let fspan = frame_spans.values().next().unwrap();
        assert_eq!((fspan.1, fspan.2), (address, address + 256));
        assert_eq!(heap.take_unbacked(), vec![3]);
        assert!(heap.take_unbacked().is_empty());

        crate::shadow::unregister(102, address);
    }

    #[test]
    fn heap_buffer_delta_retries_buffer_bytes_and_drops_other_slots() {
        let resource = [1, 0, 0, 0, 128, 0, 1, 0x1_0001, 0, 0, 0, 0, 0, 0];
        let mut desc = [0; 16];
        desc[1] = 1;
        desc[6] = 8;
        desc[7] = 16;
        assert!(super::buffer_view_needs_backing(&View::Placed(false, resource, desc)));
        desc[6] = 0;
        assert!(!super::buffer_view_needs_backing(&View::Placed(false, resource, desc)));
        assert!(!super::buffer_view_needs_backing(&View::Constant(0x1000, 256)));

        let Some(heap) = HostHeap::new(false, 8) else { return };
        heap.apply_buffer_updates(vec![(1, 10, None), (2, 20, None)], None, true, false);
        heap.apply_buffer_updates(vec![(1, 0, None), (2, 21, None)], None, true, false);
        assert_eq!(heap.take_unbacked(), vec![2]);
        assert!(heap.take_unbacked().is_empty());
        assert!(heap.buffer_pass_due(0));
        assert!(heap.begin_buffer_frame(0));
        assert!(!heap.buffer_pass_due(0));
        assert!(heap.begin_buffer_frame(3));
        assert!(!heap.begin_buffer_frame(2));
        assert!(!heap.begin_buffer_frame(3));
    }

    #[test]
    fn heap_buffer_delta_reuses_interior_spans_and_rebuilds_removed_bounds() {
        let Some(heap) = HostHeap::new(false, 256) else { return };
        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static DATA: Aligned = Aligned([0; 512]);
        let address = DATA.0.as_ptr() as u64;
        crate::shadow::register(143, address, 512);
        let shadow = crate::shadow::find(address, 512).unwrap();
        let range = |from, to| Some((shadow.clone(), address + from, address + to));
        let (first, second) = (1, 1 + super::SLOT_SHARDS as u32);
        heap.apply_buffer_updates(vec![(first, 1, range(0, 400)), (second, 2, range(64, 128))], None, true, false);
        let _ = heap.frame_buffer_spans();
        let dirty = || heap.buffer_shards[super::slot_shard(first)].lock().unwrap().spans_dirty;
        let mut touched = std::collections::HashMap::new();
        heap.apply_buffer_updates(vec![(second, 3, range(102, 240))], Some(&mut touched), true, false);
        assert!(!dirty());
        let span = touched.values().next().unwrap();
        assert_eq!((span.1, span.2), (address + 102, address + 240));

        heap.apply_buffer_updates(vec![(first, 0, None)], None, true, false);
        assert!(dirty());
        let (views, spans) = heap.frame_buffer_spans();
        let span = spans.values().next().unwrap();
        assert_eq!((views, span.1, span.2), (1, address + 102, address + 240));
        crate::shadow::unregister(143, address);
    }

    #[test]
    fn heap_buffer_grouped_updates_keep_spans_removals_and_retries() {
        let Some(heap) = HostHeap::new(false, 256) else { return };
        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static DATA: Aligned = Aligned([0; 512]);
        let address = DATA.0.as_ptr() as u64;
        crate::shadow::register(151, address, 512);
        let shadow = crate::shadow::find(address, 512).unwrap();
        let range = |from, to| Some((shadow.clone(), address + from, address + to));
        let (first, second, third) = (1, 1 + super::SLOT_SHARDS as u32, 2);
        heap.apply_buffer_updates(
            vec![(first, 1, range(0, 400)), (second, 2, None), (third, 3, range(64, 128))],
            None, true, false,
        );
        let _ = heap.frame_buffer_spans();
        let mut touched = std::collections::HashMap::new();
        heap.apply_buffer_updates(
            vec![(first, 0, None), (second, 4, range(128, 256)), (third, 5, None)],
            Some(&mut touched), true, true,
        );
        let span = touched.values().next().unwrap();
        assert_eq!((touched.len(), span.1, span.2), (1, address + 128, address + 256));
        let (views, spans) = heap.frame_buffer_spans();
        let span = spans.values().next().unwrap();
        assert_eq!((views, spans.len(), span.1, span.2), (1, 1, address + 128, address + 256));
        assert_eq!(heap.take_unbacked(), vec![third]);
        crate::shadow::unregister(151, address);
    }

    /// A slot whose texture was uploaded ahead shows it when it is
    /// published, and does not go back into the queue of textures picked by
    /// index for that; one the title wrote again is left alone.
    #[test]
    fn a_published_slot_stays_out_of_the_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let view = |at: u64| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[2], desc[5]) = (98, 4, 5768, 1);
            (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let title = [0u32; 8];
        let handle = title.as_ptr() as u64;
        crate::descriptor::record(handle, view(0x7fec_0000_0000));
        let (first, key) = crate::descriptor::view_and_key(handle).unwrap();
        assert!(heap.note_buffer(1, Some(&first), false).is_empty());
        let (index, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(index, 1);
        // Its upload was recorded: out of the queue, the slot not made yet.
        heap.texture_slot_done(1, write, None);
        assert!(!heap.made(1));
        assert!(heap.publish(1, handle, key));
        assert!(heap.made(1));
        assert!(heap.texture_slots_due(u64::MAX, 8).0.is_empty());
        // Written again since the upload was recorded.
        crate::descriptor::record(handle, view(0x7feb_0000_0000));
        assert!(!heap.publish(1, handle, key));
        assert_ne!(crate::descriptor::view_and_key(handle).unwrap().1, key);
    }

    #[test]
    fn at_once_recovers_a_cached_null_and_rejects_an_older_unmapped_result() {
        let Some(heap) = HostHeap::new(false, 8) else { return };
        #[repr(align(4096))]
        struct Aligned([u8; 4096]);
        static DATA: Aligned = Aligned([0x55; 4096]);
        let at = DATA.0.as_ptr() as u64;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[5]) = (98, 4, 5768, 1);
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        let mut title = [0u32; 8];
        let handle = title.as_mut_ptr() as u64;
        crate::descriptor::record(handle, view.clone());
        let (_, key) = crate::descriptor::view_and_key(handle).unwrap();
        heap.note_buffer(1, Some(&view), false);
        let (made, local) = heap.made_slot(1);
        made.lock().unwrap()[local] = key;
        heap.made_keys[1].store(key, std::sync::atomic::Ordering::Release);
        assert!(!heap.texture_slot_live(1, key));
        assert!(heap.mirror_texture_for_draw(1, handle, key));
        assert!(heap.texture_slot_live(1, key));
        let View::Shader(resource, _) = super::placed_texture(&view).unwrap() else { unreachable!() };
        assert!(!crate::texture::staged_uploaded(resource as crate::object::This));

        let (old, current) = {
            let mut q = heap.textures.lock().unwrap();
            let old = q.slots[&1].write;
            q.memory_ready(1, 60);
            (old, q.slots[&1].write)
        };
        heap.texture_slot_gone_for_write(1, handle, key, old);
        heap.texture_slot_gone_for_write(1, handle, key + 1, current);
        assert!(heap.texture_slot_live(1, key));
        heap.texture_slot_gone_for_write(1, handle, key, current);
        assert!(!heap.texture_slot_live(1, key));
    }

    #[test]
    fn a_sampled_view_waits_for_its_upload_and_checks_the_slot_again() {
        let Some(heap) = HostHeap::new(false, 4) else { return };
        let desc = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        // The placed resource registry can outlive this test.
        let memory = vec![0u8; crate::resource::placed_bytes(&desc).unwrap() as usize].leak();
        let resource = crate::resource::texture_at(memory.as_ptr() as u64, &desc).unwrap();
        let copy = crate::resource::host_copy(resource).unwrap();
        let view = View::Shader(resource as usize, None);
        let mut records = [[0u32; 8]; 2];
        let handles = records.each_mut().map(|record| record.as_mut_ptr() as u64);
        for (index, handle) in handles.into_iter().enumerate() {
            crate::descriptor::record(handle, view.clone());
            assert!(heap.mirror_record(index as u32, handle, true, None, false, true).is_some());
            assert_eq!(heap.shows(index as u32, &copy.texture), None);
            assert!(!heap.made(index as u32));
        }
        let mut deferred = false;
        assert!(super::make_checked(&view, heap.cpu(2), true, false, None, &mut deferred).is_none());
        assert!(deferred);

        let waiting = copy.upload_visibility.complete().unwrap();
        assert_eq!(waiting.len(), 2);
        crate::descriptor::record(handles[1], View::Constant(0, 0));
        for (index, handle) in handles.into_iter().enumerate() {
            heap.publish_uploaded(index as u32, handle, waiting[&handle]);
        }
        assert_eq!(heap.shows(0, &copy.texture), Some(true));
        assert_eq!(heap.shows(1, &copy.texture), None);
    }

    /// Renderer port 5 (`constant_raw_desc`): 16-byte alignment, clamping to the
    /// remaining buffer bytes (including the tail and views shorter than 16
    /// bytes), and rejecting unaligned or zero-sized views.
    #[test]
    fn constant_raw_desc_clamps_to_buffer_tail_and_checks_alignment() {
        let Some(host) = host() else {
            return;
        };
        let (buf, _) = host.shared_buffer(512).unwrap();
        // SAFETY: a live buffer.
        let (base, width) = unsafe { (buf.GetGPUVirtualAddress(), buf.GetDesc().Width) };

        // 16-byte aligned in middle -> rounded up to 256 bytes (64 dwords).
        let d = super::constant_raw_desc(&buf, base + 16, 8).unwrap();
        // SAFETY: raw buffer SRV.
        let b = unsafe { d.Anonymous.Buffer };
        assert_eq!(
            (b.FirstElement, b.NumElements, b.Flags),
            (4, 64, windows::Win32::Graphics::Direct3D12::D3D12_BUFFER_SRV_FLAG_RAW)
        );

        // Shorter than 16 bytes at the very end of the buffer -> clamped to remaining 16 bytes (4 dwords).
        let d = super::constant_raw_desc(&buf, base + width - 16, 8).unwrap();
        // SAFETY: raw buffer SRV.
        let b = unsafe { d.Anonymous.Buffer };
        assert_eq!((b.FirstElement, b.NumElements), ((width - 16) / 4, 4));

        // Zero size, unaligned, and past-end are rejected.
        assert!(super::constant_raw_desc(&buf, base + width - 16, 0).is_none());
        assert!(super::constant_raw_desc(&buf, base + 8, 16).is_none());
        assert!(super::constant_raw_desc(&buf, base + width, 16).is_none());
    }
}

#[cfg(test)]
mod quick_mirror_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    #[test]
    fn deferred_placed_view_remake_keeps_the_previous_descriptor() {
        if host().is_none() || !crate::resource::held_only() {
            return;
        }
        let resource = [3, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let bytes = crate::resource::placed_bytes(&resource).unwrap() as usize;
        // Placed views cache the title address for the life of the process.
        let address = Box::leak(vec![0u8; bytes].into_boxed_slice()).as_ptr() as u64;
        let mut desc = [0; 16];
        desc[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        let view = View::Placed(false, resource, desc);
        let Some(View::Shader(resource, _)) = placed_texture(&view) else { panic!("missing placed texture") };
        let resource = resource as crate::object::This;
        let old = crate::resource::host_copy(resource).unwrap();
        assert_eq!(old.first_level, 2);
        old.upload_visibility.complete();

        let mut records = [[0u32; 8]; 4];
        let start = records.as_mut_ptr() as u64;
        let handle = start + 32;
        crate::descriptor::record(handle, view);
        let (_, key) = crate::descriptor::view_and_key(handle).unwrap();
        let quick = !crate::texture::outline_fix();
        let heap = HostHeap::new_with_options(false, 4, false, false, quick).unwrap();
        heap.title_start.set(start).unwrap();
        assert!(heap.mirror(1, handle, true).is_some());
        assert_eq!(heap.shows(1, &old.texture), Some(true));

        crate::resource::want_level(resource, 0);
        let replacement = crate::resource::host_copy(resource).unwrap();
        assert!(replacement.growth_pending());
        assert!(!heap.remake_texture_view(1));
        assert_eq!(heap.is_quick_key(1, key), quick);
        assert!(heap.is_made_key(1, key));
        assert_eq!(heap.shows(1, &old.texture), Some(true));

        assert_eq!(replacement.upload_visibility.complete().unwrap().get(&handle), Some(&key));
        heap.publish_uploaded(1, handle, key);
        assert_eq!(heap.shows(1, &replacement.texture), Some(true));
    }

    #[test]
    fn failed_placed_view_remake_clears_the_slot_keys() {
        let Some(host) = host() else { return };
        let memory = vec![0u8; 4096];
        let address = memory.as_ptr() as u64;
        let resource = [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 65, 1, 0, 0x105, 0, 0];
        let mut desc = [0u32; 16];
        // A BC1 SRV cannot show an A8 texture.
        (desc[0], desc[1], desc[2], desc[5]) = (71, 4, 5768, 1);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        let mut record = [0u32; 8];
        let handle = record.as_mut_ptr() as u64;
        crate::descriptor::record(handle, View::Placed(false, resource, desc));
        let (_, key) = crate::descriptor::view_and_key(handle).unwrap();

        for quick in [false, true] {
            let heap = HostHeap::new_with_options(false, 4, false, false, quick).unwrap();
            let (made, local) = heap.made_slot(1);
            let old = super::format_cast_tests::test_texture(
                &host.device,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D12_RESOURCE_FLAG_NONE,
            );
            // SAFETY: a live resource, its default SRV, and a slot of our heap.
            unsafe { host.device.CreateShaderResourceView(&old, None, heap.cpu(1)) };
            heap.keep(1, Some(old));
            made.lock().unwrap()[local] = key;
            heap.made_keys[1].store(key, std::sync::atomic::Ordering::Release);
            heap.quick_is(1, key);

            assert!(heap.known_record(1, handle).is_some());
            assert!(!heap.remake_texture_view(1));
            let cleared = quick || crate::texture::outline_fix();
            assert_eq!(heap.known_record(1, handle).is_none(), cleared);
            assert_eq!(heap.is_made_key(1, key), !cleared);
            assert!(!heap.is_quick_key(1, key));
            assert_eq!(heap.kept_has[1].load(Relaxed), !cleared);
            assert_eq!(made.lock().unwrap()[local], if cleared { 0 } else { key });
        }
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn gen_range(&mut self, bound: usize) -> usize {
            (self.next() as usize) % bound
        }
    }

    fn write_buffer_record(slot: &mut [u32; 8], address: u64, unordered: bool, elements: u32, format: u32) {
        let resource = [1, 0, 0, 0, 4096, 0, 1, 0x1_0001, 0, 0, 0, 0, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[6]) = (format, 1, 5768, elements);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        crate::descriptor::record(slot.as_mut_ptr() as u64, View::Placed(unordered, resource, desc));
    }

    fn write_placed_tex_record(slot: &mut [u32; 8], address: u64) {
        let resource = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[5]) = (98, 4, 5768, 1);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        crate::descriptor::record(slot.as_mut_ptr() as u64, View::Placed(false, resource, desc));
    }

    fn setup_tables(heap: &HostHeap, count: u32) {
        let Some(host) = host() else { return };
        let bytes = (u64::from(count) + 2) * 8;
        let (buffer, data) = host.upload_buffer(bytes).unwrap();
        // SAFETY: the allocation holds `count + 2` 64-bit words.
        unsafe {
            std::ptr::write_bytes(data, 0, bytes as usize);
            data.cast::<u64>().write(u64::from(count));
        }
        let _ = heap.addresses.set((buffer, data as usize));
    }

    fn read_addresses(heap: &HostHeap, count: usize) -> Vec<u64> {
        let (_, data) = heap.addresses.get().unwrap();
        // SAFETY: the mapping holds a two-word header and `count` slots.
        unsafe { std::slice::from_raw_parts((*data as *const u64).add(2), count) }.to_vec()
    }

    fn read_strides(heap: &HostHeap, count: usize) -> Vec<u32> {
        let (_, _, data) = heap.strides.as_ref().unwrap();
        // SAFETY: `SLOT_STRIDES` covers `count` slots.
        unsafe { std::slice::from_raw_parts(*data as *const u32, count) }.to_vec()
    }

    fn assert_quick_invariants(heap: &HostHeap, count: u32) {
        let placed = heap.placed.lock().unwrap_or_else(|e| e.into_inner());
        for slot in 0..count {
            let (made, local) = heap.made_slot(slot);
            let made_key = made.lock().unwrap_or_else(|e| e.into_inner())[local];
            if heap.quick_mirror {
                let quick_key = heap.quick[slot as usize].load(Relaxed);
                assert_eq!(quick_key, made_key, "slot {slot} quick key must match made");
                if placed.by_slot.contains_key(&slot) || placed.first.contains_key(&slot) {
                    assert!(heap.spanned.contains(slot), "slot {slot} in placed must have spanned bit");
                }
            }
        }
    }

    fn assert_heap_parity(off: &HostHeap, on: &HostHeap, count: u32) {
        assert_eq!(off.buffer_slots(), on.buffer_slots());
        assert_eq!(off.buffer_changes(), on.buffer_changes());
        assert_eq!(read_addresses(off, count as usize), read_addresses(on, count as usize));
        assert_eq!(read_strides(off, count as usize), read_strides(on, count as usize));
        {
            let off_placed = off.placed.lock().unwrap_or_else(|e| e.into_inner());
            let on_placed = on.placed.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(off_placed.by_slot, on_placed.by_slot);
            assert_eq!(off_placed.by_start, on_placed.by_start);
            assert_eq!(off_placed.first, on_placed.first);
        }
        {
            let mut off_tex: Vec<_> = off.textures.lock().unwrap().slots.keys().copied().collect();
            let mut on_tex: Vec<_> = on.textures.lock().unwrap().slots.keys().copied().collect();
            off_tex.sort_unstable();
            on_tex.sort_unstable();
            assert_eq!(off_tex, on_tex);
        }
        for slot in 0..count {
            assert_eq!(off.made(slot), on.made(slot), "made mismatch at slot {slot}");
            assert_eq!(
                off.kept_has[slot as usize].load(Relaxed),
                on.kept_has[slot as usize].load(Relaxed),
                "kept_has mismatch at slot {slot}",
            );
            assert_eq!(
                off.pending_keys[slot as usize].load(Relaxed),
                on.pending_keys[slot as usize].load(Relaxed),
                "pending_keys mismatch at slot {slot}",
            );
            assert_eq!(
                off.made_keys[slot as usize].load(Relaxed),
                on.made_keys[slot as usize].load(Relaxed),
                "made_keys mismatch at slot {slot}",
            );
        }
        assert_quick_invariants(on, count);
    }

    #[test]
    fn quick_mirror_switch_defaults_off() {
        assert!(!super::quick_mirror_from(None));
        assert!(!super::quick_mirror_from(Some("")));
        assert!(!super::quick_mirror_from(Some("0")));
        assert!(!super::quick_mirror_from(Some(" 0 ")));
        assert!(super::quick_mirror_from(Some("1")));
        assert!(super::quick_mirror_from(Some(" 1 ")));
    }

    #[test]
    fn quick_mirror_fast_path_and_placed_span_skip_bitmap() {
        let Some(_) = host() else { return };
        let Some(off) = HostHeap::new_with_options(false, 8, false, false, false) else { return };
        let Some(on) = HostHeap::new_with_options(false, 8, false, false, true) else { return };
        assert!(off.quick.is_empty());
        assert!(off.spanned.0.is_empty());
        assert_eq!(on.quick.len(), 8);
        assert!(!on.spanned.0.is_empty());

        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static DATA: Aligned = Aligned([0; 512]);
        let address = DATA.0.as_ptr() as u64;
        crate::shadow::register(911, address, 512);

        let mut records = [[0u32; 8]; 4];
        write_buffer_record(&mut records[0], address, false, 8, DXGI_FORMAT_R32_UINT.0 as u32);
        write_buffer_record(&mut records[1], address, true, 8, DXGI_FORMAT_R32_UINT.0 as u32);
        write_placed_tex_record(&mut records[2], 0x7fe0_0000_0000);
        let h0 = records[0].as_ptr() as u64;
        let h1 = records[1].as_ptr() as u64;
        let h2 = records[2].as_ptr() as u64;
        let (_, k0) = crate::descriptor::view_and_key(h0).unwrap();

        assert!(on.mirror(0, h0, true).is_some());
        assert!(on.is_quick_key(0, k0));
        assert!(!on.spanned.contains(0));

        // Lock-free mirror hit must succeed without acquiring the made lock.
        {
            let (made, _) = on.made_slot(0);
            let _held = made.lock().unwrap();
            assert!(on.mirror(0, h0, true).is_some());
            assert_eq!(on.known_record(0, h0), Some((k0 as u32, (k0 >> 32) as u32)));
        }

        // Non-placed slot with clear spanned bit must skip locking `placed`.
        {
            let _placed_held = on.placed.lock().unwrap();
            assert!(on.mirror(1, h1, true).is_some());
        }
        assert!(!on.spanned.contains(1));

        // Placed texture sets `spanned`; replacing with non-placed clears it.
        assert!(on.mirror(2, h2, true).is_some());
        assert!(on.spanned.contains(2));
        assert!(on.placed.lock().unwrap().by_slot.contains_key(&2));
        write_buffer_record(&mut records[2], address, false, 8, DXGI_FORMAT_R32_UINT.0 as u32);
        assert!(on.mirror(2, h2, true).is_some());
        assert!(!on.spanned.contains(2));
        assert!(!on.placed.lock().unwrap().by_slot.contains_key(&2));

        // Unmaking a slot clears `quick`.
        {
            let (made, local) = on.made_slot(0);
            let mut guard = made.lock().unwrap();
            on.unmake(&mut guard, 0, local);
        }
        assert!(!on.is_quick_key(0, k0));
        assert!(!on.made(0));

        crate::shadow::unregister(911, address);
    }

    #[test]
    fn quick_mirror_parity_over_randomized_multithreaded_sequences() {
        let Some(_) = host() else { return };
        const THREADS: usize = 4;
        const SLOTS_PER_THREAD: usize = 16;
        const TOTAL_SLOTS: u32 = (THREADS * SLOTS_PER_THREAD) as u32;
        const STEP: usize = 32;
        const STEPS: usize = 200;

        #[repr(align(256))]
        struct Aligned([u8; 4096]);
        static DATA: Aligned = Aligned([0; 4096]);
        let base_addr = DATA.0.as_ptr() as u64;
        for tid in 0..THREADS {
            crate::shadow::register(920 + tid, base_addr + (tid * 512) as u64, 512);
        }

        for batch_sync in [false, true] {
            let Some(off) = HostHeap::new_with_options(false, TOTAL_SLOTS, true, false, false) else {
                return;
            };
            let Some(on) = HostHeap::new_with_options(false, TOTAL_SLOTS, true, false, true) else {
                return;
            };
            setup_tables(&off, TOTAL_SLOTS);
            setup_tables(&on, TOTAL_SLOTS);

            let run_heap = |heap: &HostHeap| {
                std::thread::scope(|scope| {
                    for tid in 0..THREADS {
                        scope.spawn(move || {
                            let mut rng = SplitMix64(0x517c_c1b7_2722_0a95 ^ ((tid as u64 + 1) * 0x9e37));
                            let mut records = [[0u32; 8]; SLOTS_PER_THREAD];
                            let mut due = Vec::new();
                            let slot_base = (tid * SLOTS_PER_THREAD) as u32;
                            let buf_addr = base_addr + (tid * 512) as u64;
                            let tex_base = 0x7fd0_0000_0000u64 + (tid as u64) * 0x0100_0000;
                            let unbacked_base = 0x7fc0_0000_0000u64 + (tid as u64) * 0x0100_0000;
                            let record_base = records.as_ptr() as usize;

                            for step in 0..STEPS {
                                let local = rng.gen_range(SLOTS_PER_THREAD);
                                let slot = slot_base + local as u32;
                                let for_draw = (rng.next() & 1) != 0;
                                let handle = records[local].as_ptr() as u64;

                                match rng.gen_range(4) {
                                    // 0: change record and mirror
                                    0 => {
                                        match rng.gen_range(5) {
                                            0 => write_buffer_record(
                                                &mut records[local],
                                                buf_addr + ((rng.gen_range(4) * 64) as u64),
                                                false,
                                                8 + rng.gen_range(8) as u32,
                                                DXGI_FORMAT_R32_UINT.0 as u32,
                                            ),
                                            1 => write_buffer_record(
                                                &mut records[local],
                                                buf_addr + ((rng.gen_range(4) * 64) as u64),
                                                true,
                                                8,
                                                DXGI_FORMAT_R32G32_FLOAT.0 as u32,
                                            ),
                                            2 => write_placed_tex_record(
                                                &mut records[local],
                                                tex_base + ((rng.gen_range(4) * 0x1_0000) as u64),
                                            ),
                                            3 => crate::descriptor::record(
                                                handle,
                                                View::Constant(buf_addr, 256),
                                            ),
                                            _ => write_buffer_record(
                                                &mut records[local],
                                                unbacked_base + ((rng.gen_range(4) * 256) as u64),
                                                false,
                                                16,
                                                DXGI_FORMAT_R32_UINT.0 as u32,
                                            ),
                                        }
                                        let _ = heap.mirror(slot, handle, for_draw);
                                    }
                                    // 1: re-mirror / mirror_known on current record
                                    1 => {
                                        if (step & 1) == 0 {
                                            let _ = heap.mirror(slot, handle, for_draw);
                                        } else {
                                            let _ = heap.mirror_known(slot, handle, for_draw);
                                        }
                                    }
                                    // 2: null record
                                    2 => {
                                        records[local].fill(0);
                                        if (rng.next() & 1) == 0 {
                                            let _ = heap.mirror(slot, handle, for_draw);
                                        } else {
                                            let bytes = unsafe {
                                                std::slice::from_raw_parts(
                                                    record_base as *const u8,
                                                    SLOTS_PER_THREAD * STEP,
                                                )
                                            };
                                            let at = local * STEP;
                                            if batch_sync {
                                                let mode = match step % 4 {
                                                    0 => MirrorApply::Plain,
                                                    1 => MirrorApply::Templates,
                                                    2 => MirrorApply::Lean,
                                                    _ => MirrorApply::Batch,
                                                };
                                                heap.mirror_copied_spans::<STEP>(
                                                    record_base,
                                                    bytes,
                                                    std::iter::once((slot, at, 1)),
                                                    &mut due,
                                                    mode,
                                                    |_, _, _| {},
                                                );
                                            } else {
                                                heap.mirror_copied(
                                                    slot,
                                                    handle,
                                                    &bytes[at..at + STEP],
                                                    |_, _, _| {},
                                                );
                                            }
                                        }
                                    }
                                    // 3: copy descriptor bytes from another slot in thread slice
                                    _ => {
                                        let src = rng.gen_range(SLOTS_PER_THREAD);
                                        let copied_words = records[src];
                                        records[local] = copied_words;
                                        let bytes = unsafe {
                                            std::slice::from_raw_parts(
                                                record_base as *const u8,
                                                SLOTS_PER_THREAD * STEP,
                                            )
                                        };
                                        let at = local * STEP;
                                        if batch_sync {
                                            let mode = match rng.gen_range(4) {
                                                0 => MirrorApply::Plain,
                                                1 => MirrorApply::Templates,
                                                2 => MirrorApply::Lean,
                                                _ => MirrorApply::Batch,
                                            };
                                            heap.mirror_copied_spans::<STEP>(
                                                record_base,
                                                bytes,
                                                std::iter::once((slot, at, 1)),
                                                &mut due,
                                                mode,
                                                |_, _, _| {},
                                            );
                                        } else {
                                            match rng.gen_range(6) {
                                                0 => {
                                                    let _ = heap.mirror(slot, handle, for_draw);
                                                }
                                                1 => {
                                                    heap.mirror_copied(
                                                        slot,
                                                        handle,
                                                        &bytes[at..at + STEP],
                                                        |_, _, _| {},
                                                    );
                                                }
                                                2 => {
                                                    heap.mirror_copied_range(
                                                        &[(slot, handle, at)],
                                                        bytes,
                                                        STEP,
                                                        |_, _, _| {},
                                                    );
                                                }
                                                3 => {
                                                    let range: Vec<_> = (0..SLOTS_PER_THREAD)
                                                        .map(|k| {
                                                            let s = slot_base + k as u32;
                                                            let h = records[k].as_ptr() as u64;
                                                            (s, h, k * STEP)
                                                        })
                                                        .collect();
                                                    heap.mirror_copied_range(&range, bytes, STEP, |_, _, _| {});
                                                }
                                                4 => heap.apply_copied(slot, handle, MirrorApply::Templates),
                                                _ => heap.apply_copied(slot, handle, MirrorApply::Lean),
                                            }
                                        }
                                    }
                                }
                            }
                            // Finalize every slot with a draw mirror for deterministic state comparison.
                            for local in 0..SLOTS_PER_THREAD {
                                let slot = slot_base + local as u32;
                                let handle = records[local].as_ptr() as u64;
                                let _ = heap.mirror(slot, handle, true);
                            }
                        });
                    }
                });
            };

            run_heap(&off);
            run_heap(&on);
            assert_heap_parity(&off, &on, TOTAL_SLOTS);
        }

        for tid in 0..THREADS {
            crate::shadow::unregister(920 + tid, base_addr + (tid * 512) as u64);
        }
    }

    #[test]
    fn quick_mirror_shared_slot_concurrency_keeps_invariants_and_parity() {
        let Some(_) = host() else { return };
        const SLOTS: usize = 8;
        const THREADS: usize = 4;
        const STEP: usize = 32;

        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static DATA: Aligned = Aligned([0; 512]);
        let buf_addr = DATA.0.as_ptr() as u64;
        crate::shadow::register(930, buf_addr, 512);
        let shadow = crate::shadow::find(buf_addr, 512).unwrap();
        let raw_buf = windows::core::Interface::as_raw(&shadow.buffer) as usize;

        let Some(on) = HostHeap::new_with_options(false, SLOTS as u32, true, false, true) else {
            return;
        };
        let Some(off) = HostHeap::new_with_options(false, SLOTS as u32, true, false, false) else {
            return;
        };
        setup_tables(&on, SLOTS as u32);
        setup_tables(&off, SLOTS as u32);

        let on_ref = &on;
        std::thread::scope(|scope| {
            for tid in 0..THREADS {
                scope.spawn(move || {
                    let mut rng = SplitMix64(0x1234_5678_9abc_def0 ^ ((tid as u64 + 1) * 0xfeed));
                    let tex_base = 0x7fb0_0000_0000u64;
                    let mut local_records = [[0u32; 8]; SLOTS];
                    let mut due = Vec::new();
                    for step in 0..160 {
                        let slot = rng.gen_range(SLOTS);
                        let for_draw = (rng.next() & 1) != 0;
                        let op = rng.gen_range(7);
                        if op == 6 && step % 16 == 0 {
                            let _ = on_ref.unmake_pinned_slots(&std::collections::HashSet::from([raw_buf]));
                            continue;
                        }
                        let words = &mut local_records[slot];
                        match rng.gen_range(4) {
                            0 => write_buffer_record(
                                words,
                                buf_addr + ((rng.gen_range(2) * 64) as u64),
                                (rng.next() & 1) != 0,
                                8,
                                DXGI_FORMAT_R32_UINT.0 as u32,
                            ),
                            1 => write_placed_tex_record(
                                words,
                                tex_base + ((rng.gen_range(3) * 0x1000) as u64),
                            ),
                            2 => crate::descriptor::record(
                                words.as_mut_ptr() as u64,
                                View::Constant(buf_addr, 256),
                            ),
                            _ => words.fill(0),
                        }
                        let handle = local_records[slot].as_ptr() as u64;
                        let record_bytes = unsafe {
                            std::slice::from_raw_parts(handle as *const u8, STEP)
                        };
                        match op {
                            0 | 1 => {
                                let _ = on_ref.mirror(slot as u32, handle, for_draw);
                            }
                            2 => {
                                let _ = on_ref.mirror_known(slot as u32, handle, for_draw);
                            }
                            3 => {
                                on_ref.mirror_copied(slot as u32, handle, record_bytes, |_, _, _| {});
                            }
                            4 => {
                                on_ref.mirror_copied_range(
                                    &[(slot as u32, handle, 0)],
                                    record_bytes,
                                    STEP,
                                    |_, _, _| {},
                                );
                            }
                            5 => on_ref.apply_copied(slot as u32, handle, MirrorApply::Templates),
                            _ => {
                                let mode = if (step & 1) == 0 {
                                    MirrorApply::Lean
                                } else {
                                    MirrorApply::Batch
                                };
                                on_ref.mirror_copied_spans::<STEP>(
                                    handle as usize,
                                    record_bytes,
                                    std::iter::once((slot as u32, 0, 1)),
                                    &mut due,
                                    mode,
                                    |_, _, _| {},
                                );
                            }
                        }
                    }
                });
            }
        });

        // After quiescence, verify `quick` and `spanned` invariants on `on`,
        // then settle both `off` and `on` on a deterministic final record set and check parity.
        assert_quick_invariants(&on, SLOTS as u32);
        let mut final_records = [[0u32; 8]; SLOTS];
        for (slot, words) in final_records.iter_mut().enumerate() {
            match slot % 4 {
                0 => write_buffer_record(words, buf_addr, false, 8, DXGI_FORMAT_R32_UINT.0 as u32),
                1 => write_placed_tex_record(words, 0x7fb0_0000_0000 + (slot as u64) * 0x2000),
                2 => crate::descriptor::record(words.as_mut_ptr() as u64, View::Constant(buf_addr, 256)),
                _ => words.fill(0),
            }
            let handle = words.as_ptr() as u64;
            let on_view = on.mirror(slot as u32, handle, true);
            let off_view = off.mirror(slot as u32, handle, true);
            assert_eq!(on_view, off_view, "settled view mismatch at slot {slot}");
        }
        assert_quick_invariants(&on, SLOTS as u32);
        for slot in 0..SLOTS as u32 {
            assert_eq!(off.made(slot), on.made(slot), "settled made mismatch at slot {slot}");
            assert_eq!(
                off.kept_has[slot as usize].load(Relaxed),
                on.kept_has[slot as usize].load(Relaxed),
                "settled kept_has mismatch at slot {slot}",
            );
            assert_eq!(
                off.shows(slot, &shadow.buffer),
                on.shows(slot, &shadow.buffer),
                "settled shows mismatch at slot {slot}",
            );
        }

        crate::shadow::unregister(930, buf_addr);
    }
}

#[cfg(test)]
mod wide_sync_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    struct WideOff;
    impl Drop for WideOff {
        fn drop(&mut self) {
            set_wide_override(None);
        }
    }

    fn placed_at(address: u64) -> View {
        let resource = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[5]) = (98, 4, 5768, 1);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        View::Placed(false, resource, desc)
    }

    fn slot_state(heap: &HostHeap, slot: u32) -> (u64, u64, bool, usize) {
        (
            heap.made_key_readonly(slot),
            heap.pending_keys[slot as usize].load(Relaxed),
            heap.kept_has_readonly(slot),
            heap.kept_raw_readonly(slot),
        )
    }

    fn apply_plain(heap: &HostHeap, records: &[[u32; 8]], spans: &[(u32, usize, usize)]) {
        let base = records.as_ptr() as usize;
        let bytes = unsafe {
            std::slice::from_raw_parts(base as *const u8, std::mem::size_of_val(records))
        };
        let mut due = Vec::new();
        heap.mirror_copied_spans::<32>(base, bytes, spans.iter().copied(), &mut due, MirrorApply::Plain, |_, _, _| {});
    }

    #[test]
    fn heap_sync_wide_defaults_off() {
        assert!(!super::super::heap_sync_wide_from(None));
        assert!(!super::super::heap_sync_wide_from(Some("0")));
        assert!(!super::super::heap_sync_wide_from(Some("")));
        assert!(super::super::heap_sync_wide_from(Some("1")));
        let _guard = WideOff;
        set_wide_override(None);
        if std::env::var("VICTORY_HEAP_SYNC_WIDE").ok().as_deref().map(str::trim) != Some("1") {
            assert!(!super::super::heap_sync_wide());
        }
    }

    #[test]
    fn wide_apply_matches_serial_across_pages_and_aliases() {
        let Some(_) = host() else { return };
        let _guard = WideOff;
        const PAGE: u32 = 2048;
        const COUNT: u32 = PAGE * 3;
        let tex_desc = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let Some(tex_bytes) = crate::resource::placed_bytes(&tex_desc) else { return };
        let mem = Box::leak(vec![0u8; tex_bytes as usize].into_boxed_slice()).as_ptr() as u64;
        let first = placed_at(mem);
        let second = placed_at(mem + 0x100);
        if placed_texture(&first).is_none() || placed_texture(&second).is_none() {
            return;
        }

        let mut records = vec![[0u32; 8]; COUNT as usize + 1];
        for slot in 0..8u32 {
            let addr = 0x10_0000 + u64::from(slot) * 256;
            crate::descriptor::record(records[slot as usize].as_mut_ptr() as u64, View::Constant(addr, 256));
        }
        crate::descriptor::record(records[20].as_mut_ptr() as u64, first);
        for slot in 0..8u32 {
            let addr = 0x20_0000 + u64::from(slot) * 256;
            let at = (PAGE + 1 + slot) as usize;
            crate::descriptor::record(records[at].as_mut_ptr() as u64, View::Constant(addr, 256));
        }
        crate::descriptor::record(records[PAGE as usize].as_mut_ptr() as u64, second.clone());
        for slot in 0..8u32 {
            let addr = 0x30_0000 + u64::from(slot) * 256;
            let at = (PAGE * 2 + slot) as usize;
            crate::descriptor::record(records[at].as_mut_ptr() as u64, View::Constant(addr, 256));
        }
        // A second write of slot 3, as a later page of marks would deliver it.
        let rewrite = COUNT as usize;
        crate::descriptor::record(
            records[rewrite].as_mut_ptr() as u64,
            View::Constant(0x40_0000, 256),
        );

        let spans = [
            (0u32, 0usize, COUNT as usize),
            (3u32, rewrite * 32, 1usize),
        ];
        let mut serials = Vec::new();
        let mut wides = Vec::new();
        for _heap in 0..2 {
            let Some(serial) = HostHeap::new_with_made_options(false, COUNT, false, false) else { return };
            let Some(wide) = HostHeap::new_with_made_options(false, COUNT, false, false) else { return };
            set_wide_override(Some(false));
            apply_plain(&serial, &records, &spans);
            set_wide_override(Some(true));
            let before = HEAP_SYNC_WIDE_SLOTS.load(Relaxed);
            let barriers_before = HEAP_SYNC_WIDE_BARRIERS.load(Relaxed);
            apply_plain(&wide, &records, &spans);
            assert!(HEAP_SYNC_WIDE_SLOTS.load(Relaxed) > before);
            assert!(HEAP_SYNC_WIDE_BARRIERS.load(Relaxed) > barriers_before);
            serials.push(serial);
            wides.push(wide);
        }
        let interesting = (0..8).chain([20]).chain(PAGE..PAGE + 9).chain(PAGE * 2..PAGE * 2 + 8);
        for slot in interesting {
            let left = slot_state(&serials[0], slot);
            assert_eq!(left, slot_state(&wides[0], slot), "slot {slot}");
            assert_eq!(left, slot_state(&serials[1], slot), "second heap slot {slot}");
            assert_eq!(left, slot_state(&wides[1], slot), "second wide heap slot {slot}");
        }
        assert!(!serials[0].made(20), "the later placed texture clears the earlier alias");
        assert!(serials[0].made(PAGE) || serials[0].kept_has_readonly(PAGE) || serials[0].pending_keys[PAGE as usize].load(Relaxed) != 0);
    }

    #[test]
    fn wide_joined_singles_match_serial_around_a_placed_texture() {
        let Some(_) = host() else { return };
        let _guard = WideOff;
        let tex_desc = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let Some(tex_bytes) = crate::resource::placed_bytes(&tex_desc) else { return };
        let mut textures = Vec::new();
        for i in 0..8 {
            let mem = Box::leak(vec![0u8; tex_bytes as usize].into_boxed_slice()).as_ptr() as u64;
            let mut desc = [0u32; 16];
            desc[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
            (desc[10], desc[11]) = (mem as u32, (mem >> 32) as u32);
            let Some(View::Shader(tex, _)) = placed_texture(&View::Placed(false, tex_desc, desc)) else {
                return;
            };
            let _ = i;
            textures.push(tex);
        }
        let mem = Box::leak(vec![0u8; tex_bytes as usize].into_boxed_slice()).as_ptr() as u64;
        let alias_a = placed_at(mem);
        let alias_b = placed_at(mem + 0x100);
        if placed_texture(&alias_a).is_none() || placed_texture(&alias_b).is_none() {
            return;
        }
        let mut records = [[0u32; 8]; 10];
        for (slot, tex) in textures.iter().enumerate() {
            let at = if slot < 4 { slot } else { slot + 2 };
            crate::descriptor::record(records[at].as_mut_ptr() as u64, View::Shader(*tex, None));
        }
        crate::descriptor::record(records[4].as_mut_ptr() as u64, alias_a);
        crate::descriptor::record(records[5].as_mut_ptr() as u64, alias_b);

        let apply = |heap: &HostHeap, wide: bool| {
            set_wide_override(Some(wide));
            let base = records.as_ptr() as usize;
            let bytes = unsafe {
                std::slice::from_raw_parts(base as *const u8, std::mem::size_of_val(&records))
            };
            let mut due = Vec::new();
            heap.mirror_copied_spans::<32>(
                base,
                bytes,
                std::iter::once((0u32, 0usize, records.len())),
                &mut due,
                MirrorApply::Parallel,
                |_, _, _| {},
            );
        };
        let Some(serial) = HostHeap::new_with_made_options(false, 10, false, false) else { return };
        let Some(wide) = HostHeap::new_with_made_options(false, 10, false, false) else { return };
        apply(&serial, false);
        let before = HEAP_SYNC_WIDE_SLOTS.load(Relaxed);
        apply(&wide, true);
        assert!(HEAP_SYNC_WIDE_SLOTS.load(Relaxed) >= before + 4);
        for slot in 0..10u32 {
            assert_eq!(slot_state(&serial, slot), slot_state(&wide, slot), "joined slot {slot}");
        }
        assert_eq!(serial.made(4), wide.made(4));
    }

    #[test]
    #[ignore = "manual headless wide heap-sync timing"]
    fn measure_heap_sync_wide() {
        let Some(_) = host() else { return };
        let _guard = WideOff;
        const N: usize = 8192;
        let mut records = vec![[0u32; 8]; N];
        for (i, rec) in records.iter_mut().enumerate() {
            let addr = 0x80_0000 + (i as u64) * 256;
            crate::descriptor::record(rec.as_mut_ptr() as u64, View::Constant(addr, 256));
        }
        let Some(serial) = HostHeap::new_with_made_options(false, N as u32, false, false) else { return };
        let Some(wide) = HostHeap::new_with_made_options(false, N as u32, false, false) else { return };
        let spans = [(0u32, 0usize, N)];
        let rounds = 5;
        set_wide_override(Some(false));
        let t0 = std::time::Instant::now();
        for _ in 0..rounds {
            apply_plain(&serial, &records, &spans);
        }
        let serial_ms = t0.elapsed().as_secs_f64() * 1000.0 / rounds as f64;
        // The copied-byte cache makes a second pass find nothing. Flip one
        // word so each round applies again.
        let flip = |records: &mut [[u32; 8]]| {
            for rec in records.iter_mut() {
                rec[7] ^= 1;
            }
        };
        set_wide_override(Some(true));
        let t1 = std::time::Instant::now();
        for _ in 0..rounds {
            flip(&mut records);
            apply_plain(&wide, &records, &spans);
            flip(&mut records);
            apply_plain(&serial, &records, &spans);
        }
        let _ = t1;
        set_wide_override(Some(false));
        let t2 = std::time::Instant::now();
        for _ in 0..rounds {
            flip(&mut records);
            apply_plain(&serial, &records, &spans);
        }
        let serial_again = t2.elapsed().as_secs_f64() * 1000.0 / rounds as f64;
        set_wide_override(Some(true));
        let t3 = std::time::Instant::now();
        for _ in 0..rounds {
            flip(&mut records);
            apply_plain(&wide, &records, &spans);
        }
        let wide_ms = t3.elapsed().as_secs_f64() * 1000.0 / rounds as f64;
        println!(
            "heap sync wide headless ({N} constants, {rounds} rounds): serial={serial_ms:.2} ms, serial_again={serial_again:.2} ms, wide={wide_ms:.2} ms"
        );

        let tex_desc = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let Some(tex_bytes) = crate::resource::placed_bytes(&tex_desc) else { return };
        const TEXTURES: usize = 48;
        let mut tex_records = vec![[0u32; 8]; TEXTURES];
        for rec in &mut tex_records {
            let mem = Box::leak(vec![0u8; tex_bytes as usize].into_boxed_slice()).as_ptr() as u64;
            let mut desc = [0u32; 16];
            desc[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
            (desc[10], desc[11]) = (mem as u32, (mem >> 32) as u32);
            let Some(View::Shader(tex, _)) = placed_texture(&View::Placed(false, tex_desc, desc)) else {
                return;
            };
            let Some(copy) = crate::resource::host_copy(tex as crate::object::This) else { return };
            let _ = copy.upload_visibility.complete();
            crate::descriptor::record(rec.as_mut_ptr() as u64, View::Shader(tex, None));
        }
        let Some(tex_serial) = HostHeap::new_with_made_options(false, TEXTURES as u32, false, false) else { return };
        let Some(tex_wide) = HostHeap::new_with_made_options(false, TEXTURES as u32, false, false) else { return };
        let tex_spans = [(0u32, 0usize, TEXTURES)];
        set_wide_override(Some(false));
        let t4 = std::time::Instant::now();
        apply_plain(&tex_serial, &tex_records, &tex_spans);
        let tex_serial_ms = t4.elapsed().as_secs_f64() * 1000.0;
        set_wide_override(Some(true));
        let t5 = std::time::Instant::now();
        apply_plain(&tex_wide, &tex_records, &tex_spans);
        let tex_wide_ms = t5.elapsed().as_secs_f64() * 1000.0;
        println!(
            "heap sync wide headless ({TEXTURES} shader textures, one round): serial={tex_serial_ms:.2} ms, wide={tex_wide_ms:.2} ms"
        );
    }
}
