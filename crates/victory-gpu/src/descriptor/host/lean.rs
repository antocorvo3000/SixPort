//! Synchronous scan and batched apply for raw writes into placed heaps.

use super::*;
use crate::descriptor::{
    CONSTANT, KIND_SHIFT, PLACED, PLACED_ADDRESS_BITS, Views, constant_of, views_read,
};
use crate::record_timing::Scope;
use std::collections::HashSet;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{Relaxed, Release},
};

const BATCH: usize = 512;
const PARALLEL_WRITES: usize = 128;

/// Whether the lean apply writes its descriptors on the calling thread
/// only (`VICTORY_MIRROR_LEAN_SERIAL=1`; off by default: runs of at least
/// [`PARALLEL_WRITES`] go to the descriptor threads).
fn lean_serial() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MIRROR_LEAN_SERIAL").is_some_and(|v| v == "1"))
}
// This generation has a reserved record kind.
pub(super) const RETRY: u64 = u64::MAX;

// Full record bytes, including the tail which does not encode the view.
#[derive(Clone, Copy)]
struct RecordBytes([u8; 32]);

impl RecordBytes {
    fn new(bytes: &[u8]) -> Self {
        let mut record = [0; 32];
        record[..bytes.len()].copy_from_slice(bytes);
        Self(record)
    }

    fn words(self) -> [u32; 3] {
        record_words(&self.0)
    }
}

fn record_words(bytes: &[u8]) -> [u32; 3] {
    std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
}

pub(super) fn title_key([tag, id, generation]: [u32; 3]) -> u64 {
    if tag == VIEW_TAG {
        u64::from(generation) << 32 | u64::from(id)
    } else {
        0
    }
}

#[derive(Default)]
pub(super) struct Records(pub(super) Vec<u8>);

pub(super) struct BufferChanges([HashSet<u32>; SLOT_SHARDS]);

impl Default for BufferChanges {
    fn default() -> Self {
        Self(std::array::from_fn(|_| HashSet::new()))
    }
}

struct Change {
    index: u32,
    handle: u64,
    record: RecordBytes,
    check: bool,
}

pub(in crate::descriptor) struct Work {
    due: Vec<Change>,
    seen: HashSet<u32>,
    prepared: Vec<Kind>,
    tables: bool,
    timing: bool,
    profile: bool,
    mirrored: u64,
    counts: Counts,
}

static TOTALS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

#[derive(Default)]
struct Counts {
    same_record: u64,
    same_target: u64,
    same_shape: u64,
    updates: u64,
    fallback: u64,
    parallel_writes: u64,
}

impl Counts {
    fn publish(self) {
        for (total, count) in TOTALS.iter().zip([
            self.same_record,
            self.same_target,
            self.same_shape,
            self.updates,
            self.fallback,
            self.parallel_writes,
        ]) {
            if count != 0 {
                total.fetch_add(count, Relaxed);
            }
        }
    }
}

pub(in crate::descriptor) fn take_counts() -> [u64; 6] {
    TOTALS.each_ref().map(|value| value.swap(0, Relaxed))
}

impl Work {
    pub(in crate::descriptor) fn new() -> Self {
        Self {
            due: Vec::new(),
            seen: HashSet::new(),
            prepared: Vec::new(),
            tables: sync_tables(),
            timing: crate::record_timing::heap_joined_detail(),
            profile: crate::record_timing::heap_joined_profile(),
            mirrored: 0,
            counts: Counts::default(),
        }
    }

    pub(in crate::descriptor) fn capture<const STEP: usize>(
        &mut self,
        heap: &HostHeap,
        spans: impl IntoIterator<Item = (u32, usize, usize)>,
        base: usize,
        bytes: &[u8],
        check: bool,
        mirrored: &mut impl FnMut(u32, u64, &[u8], bool),
    ) {
        let capture = Scope::begin_if(Stage::HeapJoinedCapture, self.profile);
        let frame = crate::frame::current();
        let mut tabled = 0;
        {
            let mut cache = heap.lean_records.lock().unwrap_or_else(|e| e.into_inner());
            if cache.0.is_empty() {
                cache.0.resize(heap.count as usize * STEP, 0);
            }
            for (first, at, count) in spans {
                let offset = first as usize * STEP;
                let (old, _) = cache.0[offset..offset + count * STEP].as_chunks_mut::<STEP>();
                let (new, _) = bytes[at..at + count * STEP].as_chunks::<STEP>();
                for (i, (old, new)) in old.iter_mut().zip(new).enumerate() {
                    let index = first + i as u32;
                    if !self.tables && heap.tabled_lately(index, frame) {
                        tabled += 1;
                        continue;
                    }
                    let written = heap.lean_written.take(index);
                    // A direct rewrite of this same view already took effect.
                    // In particular, do not bring it back if a later alias
                    // invalidated it. A different direct view can hide an
                    // intervening write between two equal raw snapshots.
                    if old == new
                        && (!written || {
                            let key = heap.lean_title_keys[index as usize]
                                .load(std::sync::atomic::Ordering::Acquire);
                            key != RETRY && key == title_key(record_words(new))
                        })
                    {
                        self.counts.same_record += 1;
                        continue;
                    }
                    *old = *new;
                    self.due.push(Change {
                        index,
                        handle: (base + at + i * STEP) as u64,
                        record: RecordBytes::new(new),
                        check,
                    });
                }
            }
        }
        if tabled != 0 {
            COPIED_TABLED.fetch_add(tabled, Relaxed);
        }
        drop(capture);
        if self.due.len() >= BATCH || check {
            // Keep audit batches at their source snapshot.
            self.flush::<STEP>(heap, mirrored);
        }
    }

    pub(in crate::descriptor) fn finish<const STEP: usize>(
        mut self,
        heap: &HostHeap,
        mirrored: &mut impl FnMut(u32, u64, &[u8], bool),
    ) -> u64 {
        if !self.due.is_empty() {
            let _mirror = Scope::begin(Stage::HeapSyncMirror);
            self.flush::<STEP>(heap, mirrored);
        }
        let _finish = Scope::begin_if(Stage::HeapJoinedFinish, self.profile);
        self.counts.publish();
        drop(self.due);
        drop(self.seen);
        drop(self.prepared);
        self.mirrored
    }

    fn flush<const STEP: usize>(
        &mut self,
        heap: &HostHeap,
        mirrored: &mut impl FnMut(u32, u64, &[u8], bool),
    ) {
        if self.due.is_empty() {
            return;
        }
        let _wall = Scope::begin(Stage::HeapSyncApply);
        let _flush = Scope::begin_if(Stage::HeapJoinedFlush, self.profile);
        for batch in self.due.chunks(BATCH) {
            let decoding = Scope::begin_if(Stage::HeapJoinedDecode, self.profile);
            self.prepared.clear();
            let mut views = None;
            for change in batch {
                let [tag, id, generation] = change.record.words();
                let kind = if tag != VIEW_TAG {
                    Kind::Clear
                } else {
                    match decode(&mut views, id, generation) {
                        Some(view @ (View::Placed(..) | View::Constant(..))) if !heap.sampler => {
                            Kind::Deferred(view)
                        }
                        Some(view @ (View::Sampler(..) | View::ConsoleSampler(..)))
                            if heap.sampler =>
                        {
                            Kind::Sampler(view)
                        }
                        _ => Kind::Single,
                    }
                };
                self.prepared.push(kind);
            }
            drop(views);
            drop(decoding);

            let mut start = 0;
            let mut run_end = 0;
            while start < batch.len() {
                if start >= run_end {
                    let _planning = Scope::begin_if(Stage::HeapJoinedPlan, self.profile);
                    self.seen.clear();
                    run_end = start
                        + batch[start..]
                            .iter()
                            .zip(&self.prepared[start..])
                            .take_while(|(change, kind)| {
                                !matches!(kind, Kind::Single) && self.seen.insert(change.index)
                            })
                            .count();
                }
                let done = if start == run_end {
                    0
                } else {
                    heap.apply_lean_run(
                        &batch[start..run_end],
                        &self.prepared[start..run_end],
                        self.timing,
                        self.profile,
                        &mut self.counts,
                    )
                };
                let end = if done == 0 {
                    let wide_end = self.wide_single_end(batch, start);
                    if wide_end > start {
                        let run = &batch[start..wide_end];
                        let before: Vec<([u32; 3], bool)> = run
                            .iter()
                            .map(|change| {
                                let words = change.record.words();
                                (words, live_words(change.handle) != words)
                            })
                            .collect();
                        let threads = crate::descriptor::heap_sync_wide_threads().min(run.len());
                        let chunk = run.len().div_ceil(threads);
                        std::thread::scope(|scope| {
                            for part in run.chunks(chunk) {
                                scope.spawn(move || {
                                    for change in part {
                                        heap.apply_copied(
                                            change.index,
                                            change.handle,
                                            MirrorApply::Parallel,
                                        );
                                    }
                                });
                            }
                        });
                        for (change, (words, superseded)) in run.iter().zip(before) {
                            if superseded || live_words(change.handle) != words {
                                heap.note_lean_title_key(change.index, RETRY);
                            }
                        }
                        HEAP_SYNC_WIDE_SLOTS.fetch_add(run.len() as u64, Relaxed);
                        self.counts.fallback += run.len() as u64;
                        wide_end
                    } else {
                        // Apply a single blocked, superseded or unsupported
                        // slot before returning to the rest of the run.
                        let change = &batch[start];
                        let _fallback = Scope::begin_if(Stage::HeapJoinedFallback, self.profile);
                        let _counts = HeapApplyRange::begin(self.timing, 1);
                        let _sample = HeapApplySample::begin(self.timing);
                        let _slot = heap_apply_step(Stage::HeapApplySlot);
                        let words = change.record.words();
                        let superseded = live_words(change.handle) != words;
                        heap.apply_copied(change.index, change.handle, MirrorApply::Parallel);
                        if superseded || live_words(change.handle) != words {
                            heap.note_lean_title_key(change.index, RETRY);
                        }
                        self.counts.fallback += 1;
                        start + 1
                    }
                } else {
                    start + done
                };
                {
                    let _audit = Scope::begin_if(Stage::HeapJoinedAudit, self.profile);
                    for change in &batch[start..end] {
                        let _sample = HeapApplySample::begin(self.timing && change.check);
                        mirrored(
                            change.index,
                            change.handle,
                            &change.record.0[..STEP],
                            change.check,
                        );
                    }
                }
                start = end;
            }
        }
        self.mirrored += self.due.len() as u64;
        self.due.clear();
    }

    /// Consecutive shader-visible singles with distinct slots, when wide
    /// sync is on and the run is long enough to be worth a set of threads.
    /// `start` when the next slot stays on this thread.
    fn wide_single_end(&self, batch: &[Change], start: usize) -> usize {
        if !crate::descriptor::heap_sync_wide() || crate::descriptor::heap_sync_wide_threads() < 2 {
            return start;
        }
        if start >= batch.len() || !matches!(self.prepared.get(start), Some(Kind::Single)) {
            return start;
        }
        let mut seen = HashSet::new();
        let mut end = start;
        while end < batch.len()
            && matches!(self.prepared.get(end), Some(Kind::Single))
            && seen.insert(batch[end].index)
        {
            end += 1;
        }
        if end - start >= 4 { end } else { start }
    }
}

fn decode(
    views: &mut Option<std::sync::RwLockReadGuard<'static, Views>>,
    id: u32,
    generation: u32,
) -> Option<View> {
    // Each batch takes the view table once. These callers only retain
    // immutable views and release the table before entering other locks.
    match generation >> KIND_SHIFT {
        CONSTANT => Some(constant_of(id, generation)),
        PLACED => views
            .get_or_insert_with(views_read)
            .placed_of(id, generation),
        0 => {
            let (view, live) = views.get_or_insert_with(views_read).list.get(id as usize)?;
            (*live == generation
                && matches!(
                    view,
                    View::Constant(..)
                        | View::Placed(..)
                        | View::Sampler(..)
                        | View::ConsoleSampler(..)
                ))
            .then(|| view.clone())
        }
        _ => None,
    }
}

pub(super) fn live_words(handle: u64) -> [u32; 3] {
    // SAFETY: accepted spans belong to the live title heap, pinned by the
    // registry for the entire sync. As on the ordinary path, use the live
    // header when a title write superseded the captured one.
    unsafe { (handle as *const [u32; 3]).read_unaligned() }
}

enum Kind {
    Single,
    Clear,
    Sampler(View),
    Deferred(View),
}

enum Write<'a> {
    Clear,
    Sampler(&'a View, u64),
    Deferred(&'a View, u64),
}

struct SlotWrite<'a> {
    index: u32,
    write: Write<'a>,
    reuse_null: bool,
}

impl HostHeap {
    pub(super) fn mark_joined_buffer_changes(
        &self,
        changes: &Mutex<BufferChanges>,
        slots: impl IntoIterator<Item = u32>,
    ) {
        let mut changes = changes.lock().unwrap_or_else(|e| e.into_inner());
        let mut dirty = 0;
        for index in slots {
            let shard = slot_shard(index);
            changes.0[shard].insert(index);
            dirty |= 1u64 << shard;
        }
        self.changed_shards.fetch_or(dirty, Release);
    }

    pub(super) fn take_joined_buffer_changes(
        &self,
        changes: &Mutex<BufferChanges>,
    ) -> Vec<(u32, u64)> {
        let mut out = Vec::new();
        {
            let mut changes = changes.lock().unwrap_or_else(|e| e.into_inner());
            let mut dirty = self.changed_shards.swap(0, Relaxed);
            while dirty != 0 {
                let shard = dirty.trailing_zeros() as usize;
                dirty &= dirty - 1;
                out.extend(changes.0[shard].drain().map(|index| (index, 0)));
            }
        }
        // The buffer pass can hold a shard while building its cached spans.
        // Publishers only need the notification lock. Read cached keys after
        // releasing it, so work on the cache cannot delay a publisher.
        for slots in out.chunk_by_mut(|a, b| slot_shard(a.0) == slot_shard(b.0)) {
            let shard = self.buffer_shards[slot_shard(slots[0].0)]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (index, key) in slots {
                *key = shard.slots.get(index).map_or(0, |entry| entry.0);
            }
        }
        out
    }

    pub(super) fn note_lean_title_key(&self, index: u32, key: u64) {
        if let Some(written) = self.lean_title_keys.get(index as usize) {
            written.store(key, Release);
            self.lean_written.put(index);
        }
    }

    fn apply_lean_run(
        &self,
        changes: &[Change],
        kinds: &[Kind],
        timing: bool,
        profile: bool,
        counts: &mut Counts,
    ) -> usize {
        let planning = Scope::begin_if(Stage::HeapJoinedPlan, profile);
        let mask = self.made.len() - 1;
        let shift = self.made.len().trailing_zeros();
        let mut made = Vec::with_capacity(changes.len().min(self.made.len()));
        let mut by_shard = [0u16; WIDE_MADE_SHARDS];
        drop(planning);
        let locked = {
            let _acquire = Scope::begin_if(Stage::HeapJoinedLock, profile);
            let _lock = Scope::begin_if(Stage::HeapApplySharedLock, timing);
            // No blocking acquisition while accumulating made guards. A
            // contended shard ends the prefix without discarding its guards.
            let mut locked = 0;
            for change in changes {
                let shard = change.index as usize & mask;
                if by_shard[shard] != 0 {
                    locked += 1;
                    continue;
                }
                let guard = match self.made[shard].try_lock() {
                    Ok(guard) => guard,
                    Err(std::sync::TryLockError::Poisoned(err)) => err.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => break,
                };
                made.push(guard);
                by_shard[shard] = made.len() as u16;
                locked += 1;
            }
            locked
        };
        if locked == 0 {
            return 0;
        }
        let changes = &changes[..locked];
        let kinds = &kinds[..locked];
        let shard_at = |slot: usize| usize::from(by_shard[slot & mask]) - 1;
        let previous = Scope::begin_if(Stage::HeapJoinedPrevious, profile);
        let lock_free = heap_lock_free();
        let lock_free_hit =
            lock_free || self.quick_mirror || crate::record_timing::record_parallel();
        let mut old_views = None;
        let mut previous_views = [(false, false, false); BATCH];
        for ((change, kind), flags) in changes.iter().zip(kinds).zip(&mut previous_views) {
            let index = change.index as usize;
            let old = made[shard_at(index)][index >> shift];
            *flags = match kind {
                Kind::Deferred(view) if old == 0 => {
                    let key = title_key(change.record.words());
                    let pending = self.pending_keys[index].load(Relaxed);
                    if pending == 0 {
                        (false, false, false)
                    } else {
                        let (reuse, tracked_buffer) =
                            pending_reuse(view, key, pending, |id, generation| {
                                decode(&mut old_views, id, generation)
                            });
                        (false, reuse, tracked_buffer)
                    }
                }
                Kind::Deferred(view @ View::Placed(false, r, _))
                    if r[0] != 1 && old != title_key(change.record.words()) && keep_views() =>
                {
                    let keep = decode(&mut old_views, old as u32, (old >> 32) as u32)
                        .is_some_and(|previous| same_placed_texture(&previous, view));
                    (keep, false, false)
                }
                _ => (false, false, false),
            };
        }
        drop(old_views);
        drop(previous);

        let metadata_wall = Scope::begin_if(Stage::HeapJoinedMetadata, profile);
        let mut tracking = MirrorTracking::new(timing);
        tracking.joined_profile = profile;
        tracking.changes = Some(Vec::new());
        let mut metadata = BufferMetadataCache::default();
        let mut writes = Vec::with_capacity(changes.len());
        let mut stale = Vec::new();
        let mut done = 0;
        for ((change, kind), (keep_old, reuse_null, tracked_buffer)) in
            changes.iter().zip(kinds).zip(previous_views)
        {
            let _sample = HeapApplySample::begin(timing);
            let _slot = heap_apply_step(Stage::HeapApplySlot);
            let words = change.record.words();
            if live_words(change.handle) != words {
                break;
            }
            let index = change.index;
            let slot = index as usize;
            let previous = made[shard_at(slot)][slot >> shift];
            let pending = self.pending_keys.get(slot);
            let pending_key = pending.map_or(0, |pending| pending.load(Relaxed));
            let key = u64::from(words[2]) << 32 | u64::from(words[1]);
            let write = match kind {
                Kind::Clear if previous != 0 || pending_key != 0 => {
                    stale = self.note_slot_metadata(
                        index,
                        None,
                        false,
                        false,
                        Some(&mut tracking),
                        None,
                    );
                    Some(Write::Clear)
                }
                Kind::Clear => {
                    if self.addresses.get().is_some() {
                        stale = self.note_slot_metadata(
                            index,
                            None,
                            false,
                            false,
                            Some(&mut tracking),
                            None,
                        );
                    }
                    None
                }
                _ if key != 0 && (previous == key || (lock_free && pending_key == key)) => {
                    if previous == key && !lock_free_hit {
                        if let Some(pending) = pending {
                            pending.store(0, Release);
                        }
                        self.quick_is(index, key);
                    }
                    counts.same_target += 1;
                    None
                }
                Kind::Sampler(view) => Some(Write::Sampler(view, key)),
                Kind::Deferred(view) => {
                    let previous_key = if previous == 0 { pending_key } else { previous };
                    let same_shape = previous_key != 0
                        && matches!(view, View::Placed(_, r, _) if r[0] == 1)
                        && words[2] >> KIND_SHIFT == PLACED
                        && (key ^ previous_key) >> PLACED_ADDRESS_BITS == 0;
                    if same_shape {
                        let _metadata = heap_apply_step(Stage::HeapApplyMetadata);
                        // The previous view already set this shape's stride
                        // and membership. Refresh the address and change
                        // notification for the buffer pass.
                        self.queue_texture_with(
                            index,
                            false,
                            false,
                            0,
                            Some((&mut tracking.textures, timing, profile)),
                        );
                        if let Some((_, mapping)) = self.addresses.get() {
                            let buffer = metadata.get(key, Some(view), false, true);
                            self.write_slot_address(index, *mapping, buffer.address);
                        }
                        tracking.changes.as_mut().unwrap().push(index);
                        counts.same_shape += 1;
                    } else {
                        stale = self.note_slot_metadata(
                            index,
                            Some(view),
                            false,
                            tracked_buffer,
                            Some(&mut tracking),
                            matches!(view, View::Placed(_, r, _) if r[0] == 1)
                                .then_some((&mut metadata, key)),
                        );
                    }
                    if keep_old {
                        KEPT_VIEWS.fetch_add(1, Relaxed);
                        None
                    } else {
                        Some(Write::Deferred(view, key))
                    }
                }
                Kind::Single => unreachable!(),
            };
            if let Some(write) = write {
                self.quick_is(index, 0);
                self.made_keys[slot].store(0, Release);
                if let Some(pending) = pending {
                    pending.store(0, Release);
                }
                writes.push(SlotWrite {
                    index,
                    write,
                    reuse_null,
                });
            }
            done += 1;
            if !stale.is_empty() {
                // Aliasing is ordered. Complete this prefix (including the
                // stale-slot clears) before looking at any later destination.
                break;
            }
        }
        let mut changed = tracking.changes.take().unwrap();
        drop(tracking);
        drop(HeapApplyRange::begin(timing, done));
        drop(metadata_wall);
        self.write_lean_slots(&mut writes, timing, profile, counts);
        let publish = Scope::begin_if(Stage::HeapJoinedPublish, profile);
        let mut kept = [const { None }; SLOT_SHARDS];
        let mut retired = Vec::new();
        for SlotWrite { index, write, .. } in writes {
            let slot = index as usize;
            let (made_key, pending_key) = match write {
                Write::Sampler(_, key) => (key, 0),
                Write::Deferred(_, key) => (0, key),
                Write::Clear => (0, 0),
            };
            if self.kept_has[slot].load(std::sync::atomic::Ordering::Acquire) {
                let shard = slot_shard(index);
                let kept = kept[shard].get_or_insert_with(|| heap_apply_lock(&self.kept[shard]));
                if let Some(old) = kept.set(index, self.count, None) {
                    retired.push(old);
                }
                self.kept_has[slot].store(false, Release);
            }
            made[shard_at(slot)][slot >> shift] = made_key;
            self.made_keys[slot].store(made_key, Release);
            if let Some(pending) = self.pending_keys.get(slot) {
                pending.store(pending_key, Release);
            }
            self.quick_is(index, made_key);
        }
        drop(kept);
        drop(publish);
        let buffers = Scope::begin_if(Stage::HeapJoinedBufferChanges, profile);
        if !changed.is_empty() {
            if let Some(queue) = &self.joined_buffer_changes {
                self.mark_joined_buffer_changes(queue, changed);
            } else {
                self.mark_lean_buffer_changes(&mut changed);
            }
        }
        drop(made);
        drop(buffers);
        if !retired.is_empty() {
            let _retire = Scope::begin_if(Stage::HeapJoinedRetire, profile);
            crate::host::retire(retired);
        }
        if !stale.is_empty() {
            let _aliases = Scope::begin_if(Stage::HeapJoinedAliases, profile);
            self.unmake_stale(changes[done - 1].index, stale);
        }
        done
    }

    fn mark_lean_buffer_changes(&self, changed: &mut [u32]) {
        changed.sort_unstable_by_key(|&index| slot_shard(index));
        let mut dirty = 0;
        for slots in changed.chunk_by(|&a, &b| slot_shard(a) == slot_shard(b)) {
            let shard = slot_shard(slots[0]);
            heap_apply_lock(&self.buffer_shards[shard])
                .changed
                .extend(slots.iter().copied());
            dirty |= 1u64 << shard;
        }
        if dirty != 0 {
            self.changed_shards.fetch_or(dirty, Release);
        }
    }

    fn write_lean_slots(
        &self,
        writes: &mut [SlotWrite<'_>],
        timing: bool,
        profile: bool,
        counts: &mut Counts,
    ) {
        if writes.is_empty() {
            return;
        }
        let order = Scope::begin_if(Stage::HeapJoinedWriteOrder, profile);
        let driver_writes = writes.iter().filter(|write| !write.reuse_null).count();
        let parallel = driver_writes >= PARALLEL_WRITES && !lean_serial();
        if parallel {
            // Distinct slots, sorted so each worker owns a separate range
            // of destination handles. The caller holds their made locks.
            writes.sort_unstable_by_key(|write| write.index);
            counts.parallel_writes += driver_writes as u64;
        }
        let stride = if parallel {
            writes.len().div_ceil(4)
        } else {
            writes.len()
        };
        drop(order);
        let _write = Scope::begin_if(Stage::HeapJoinedWrite, profile);
        let run = |part: usize| {
            let _counts = HeapApplyRange::driver_calls(timing);
            for item in &writes[part * stride..((part + 1) * stride).min(writes.len())] {
                let _sample = HeapApplySample::begin(timing);
                let at = self.cpu(item.index);
                match item.write {
                    Write::Clear => {
                        let _make = heap_apply_step(Stage::HeapApplyMake);
                        if self.sampler {
                            null_sampler(at);
                        } else {
                            null_view(at);
                        }
                    }
                    Write::Sampler(view, _) => {
                        let _make = heap_apply_step(Stage::HeapApplyMake);
                        write_sampler(&sampler_desc(view).unwrap(), at);
                    }
                    Write::Deferred(_, _) if item.reuse_null => {
                        let _reused = heap_apply_step(Stage::HeapApplyReuseNull);
                    }
                    Write::Deferred(view, _) => null_for_slot(view, at, false),
                }
            }
        };
        counts.updates += writes.len() as u64;
        if parallel {
            crate::shadow::each_descriptor_range(writes.len().div_ceil(stride), &run);
        } else {
            run(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn made_shard_contention_applies_only_the_available_prefix() {
        let heap = HostHeap::new(false, 3).expect("D3D12 descriptor heap");
        let mut records = [[0u8; 32]; 3];
        let kinds = std::array::from_fn::<_, 3, _>(|i| {
            let view = View::Constant(0x1000_0000 + i as u64 * 256, 256);
            crate::descriptor::record(records[i].as_mut_ptr() as u64, view.clone());
            Kind::Deferred(view)
        });
        let changes = std::array::from_fn::<_, 3, _>(|i| Change {
            index: i as u32,
            handle: records[i].as_ptr() as u64,
            record: RecordBytes::new(&records[i]),
            check: false,
        });
        let mut counts = Counts::default();
        let held = heap.made[1].lock().unwrap();
        assert_eq!(
            heap.apply_lean_run(&changes, &kinds, false, false, &mut counts),
            1
        );
        assert!(heap.is_pending_key(0, title_key(changes[0].record.words())));
        assert!(!heap.is_pending_key(2, title_key(changes[2].record.words())));
        drop(held);
        assert_eq!(
            heap.apply_lean_run(&changes[1..], &kinds[1..], false, false, &mut counts),
            2
        );
        for change in &changes {
            assert!(heap.is_pending_key(change.index, title_key(change.record.words())));
        }
    }

    #[test]
    fn joined_buffer_notifications_publish_with_the_cache_shard_held() {
        let mut heap = HostHeap::new(false, 128).expect("D3D12 descriptor heap");
        heap.joined_buffer_changes = Some(Box::default());
        let cache = heap.buffer_shards[slot_shard(1)].lock().unwrap();
        heap.mark_buffer_change(1);
        heap.mark_joined_buffer_changes(heap.joined_buffer_changes.as_ref().unwrap(), [1, 65, 2]);
        assert!(heap.has_buffer_changes());
        drop(cache);
        let mut changes = heap.take_changed_with_keys();
        changes.sort_unstable();
        assert_eq!(changes, [(1, 0), (2, 0), (65, 0)]);
        assert!(!heap.has_buffer_changes());
        heap.mark_buffer_change(65);
        assert_eq!(heap.take_changed_with_keys(), [(65, 0)]);
    }
}
