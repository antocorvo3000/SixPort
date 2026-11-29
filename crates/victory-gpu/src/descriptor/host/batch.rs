//! Raw heap apply for views whose decoded metadata cannot expire.

use super::{
    HeapApplySample, HostHeap, MirrorApply, MirrorTracking, SlotBufferMetadata, Stage, VIEW_TAG,
    View, heap_apply_step, heap_lock_free, keep_views, null_for_slot, same_placed_texture, view_at,
};
use crate::record_timing::{Scope, record_parallel};
use std::sync::TryLockError;
use std::sync::atomic::Ordering::{Relaxed, Release};

const RUN: usize = 16;

fn same_pending_buffer_shape(view: &View, key: u64, previous: u64) -> bool {
    use crate::descriptor::{KIND_SHIFT, PLACED, PLACED_ADDRESS_BITS};
    (key >> (32 + KIND_SHIFT)) as u32 == PLACED
        && (key ^ previous) >> PLACED_ADDRESS_BITS == 0
        && matches!(view, View::Placed(_, resource, _) if resource[0] == 1)
}

#[derive(Default)]
pub(super) struct BufferMetadataCache([Option<((u64, bool, bool), SlotBufferMetadata)>; RUN]);

impl BufferMetadataCache {
    pub(super) fn get(
        &mut self,
        key: u64,
        view: Option<&View>,
        strides: bool,
        addresses: bool,
    ) -> SlotBufferMetadata {
        use crate::descriptor::{KIND_SHIFT, PLACED, PLACED_ADDRESS_BITS};
        if !matches!(view, Some(View::Placed(_, desc, _)) if desc[0] == 1) {
            return SlotBufferMetadata::default();
        }
        // The shape fixes the format and stride. An address-table lookup
        // also needs the placement; its result is guest address arithmetic.
        let key = if !addresses && (key >> (32 + KIND_SHIFT)) as u32 == PLACED {
            key >> PLACED_ADDRESS_BITS
        } else {
            key
        };
        let index = (key ^ (key >> 32) ^ (key >> 16)) as usize % RUN;
        let key = (key, strides, addresses);
        let entry = &mut self.0[index];
        if let Some((known, data)) = *entry
            && key == known
        {
            return data;
        }
        let data = SlotBufferMetadata::new(view, strides, addresses);
        *entry = Some((key, data));
        data
    }
}

enum Record {
    Single,
    Deferred(View),
}

struct Slot {
    index: u32,
    at: usize,
    words: [u32; 3],
    record: Record,
    phase: Option<Stage>,
    write_pending: bool,
}

impl Slot {
    fn key(&self) -> u64 {
        let [_, index, generation] = self.words;
        u64::from(generation) << 32 | u64::from(index)
    }
}

impl HostHeap {
    pub(super) fn apply_batch<const STEP: usize>(
        &self,
        base: usize,
        bytes: &[u8],
        due: &[(u32, usize)],
        timing: bool,
        mirrored: &mut impl FnMut(u32, u64, &[u8]),
    ) {
        use crate::descriptor::{CONSTANT, KIND_SHIFT, PLACED, VIEWS, constant_of};
        if due.is_empty() {
            return;
        }
        let mut slots: [Slot; RUN] = std::array::from_fn(|_| Slot {
            index: 0,
            at: 0,
            words: [0; 3],
            record: Record::Single,
            phase: None,
            write_pending: false,
        });
        let mut metadata = BufferMetadataCache::default();
        for part in due.chunks(RUN) {
            let mut views = None;
            for (slot, &(index, at)) in slots.iter_mut().zip(part) {
                let words = std::array::from_fn(|i| {
                    u32::from_le_bytes(bytes[at + i * 4..at + i * 4 + 4].try_into().unwrap())
                });
                let [tag, id, generation] = words;
                let phase = HeapApplySample::phase(timing);
                let record = if tag != VIEW_TAG {
                    Record::Single
                } else {
                    let _sample = HeapApplySample::enter(phase);
                    let _slot = heap_apply_step(Stage::HeapApplySlot);
                    let kind = generation >> KIND_SHIFT;
                    let table = matches!(kind, 0 | PLACED).then(|| {
                        views.get_or_insert_with(|| {
                            let _lock = Scope::begin_if(Stage::HeapApplySharedLock, timing);
                            crate::record_timing::read_timed(&VIEWS)
                        })
                    });
                    let _decode = heap_apply_step(Stage::HeapApplyDecode);
                    let view = match kind {
                        CONSTANT => Some(constant_of(id, generation)),
                        PLACED => table.unwrap().placed_of(id, generation),
                        0 => table
                            .unwrap()
                            .list
                            .get(id as usize)
                            .filter(|(v, live)| {
                                *live == generation
                                    && matches!(v, View::Constant(..) | View::Placed(..))
                            })
                            .map(|(v, _)| v.clone()),
                        _ => None,
                    };
                    view.map_or(Record::Single, Record::Deferred)
                };
                *slot = Slot {
                    index,
                    at,
                    words,
                    record,
                    phase,
                    write_pending: false,
                };
            }
            // Object views use the ordinary generation check. Clears also
            // use the ordinary path, which writes the null before untracking.
            drop(views);
            let mut rest = &mut slots[..part.len()];
            while let Some(first) = rest.first() {
                let done = if matches!(first.record, Record::Single) {
                    let _sample = HeapApplySample::enter(first.phase);
                    let _slot = heap_apply_step(Stage::HeapApplySlot);
                    self.apply_copied(first.index, (base + first.at) as u64, MirrorApply::Plain);
                    1
                } else {
                    let end = rest
                        .iter()
                        .position(|s| matches!(s.record, Record::Single))
                        .unwrap_or(rest.len());
                    self.apply_immutable_run(base, &mut rest[..end], &mut metadata, timing)
                };
                for slot in &rest[..done] {
                    let _sample = HeapApplySample::enter(slot.phase);
                    mirrored(
                        slot.index,
                        (base + slot.at) as u64,
                        &bytes[slot.at..slot.at + STEP],
                    );
                }
                rest = &mut rest[done..];
            }
        }
    }

    fn apply_immutable_run(
        &self,
        base: usize,
        slots: &mut [Slot],
        metadata: &mut BufferMetadataCache,
        timing: bool,
    ) -> usize {
        // All writers take the made shard before tracking locks. Acquire the
        // distinct shards in order before taking any shared tracking table.
        let mask = self.made.len() - 1;
        let mut shards = [(0, 0); RUN];
        for (at, (entry, slot)) in shards.iter_mut().zip(slots.iter()).enumerate() {
            *entry = (slot.index as usize & mask, at);
        }
        let shards = &mut shards[..slots.len()];
        shards.sort_unstable_by_key(|&(shard, _)| shard);
        let mut made = [const { None }; RUN];
        let mut shard_slot = [0; RUN];
        let mut last = None;
        let mut guard_id = 0;
        for (at, &(shard, slot)) in shards.iter().enumerate() {
            if last != Some(shard) {
                let _sample = HeapApplySample::enter(slots[slot].phase);
                let _lock = heap_apply_step(Stage::HeapApplyLock);
                let guard = match self.made[shard].try_lock() {
                    Ok(guard) => guard,
                    Err(TryLockError::Poisoned(err)) => err.into_inner(),
                    Err(TryLockError::WouldBlock) => {
                        // Do not wait on a draw while holding unrelated
                        // shards. Apply this run through the ordinary path.
                        for slot in slots {
                            slot.record = Record::Single;
                        }
                        return 0;
                    }
                };
                made[at] = Some(guard);
                (last, guard_id) = (Some(shard), at);
            }
            shard_slot[slot] = guard_id;
        }
        let shift = self.made.len().trailing_zeros();
        let mut tracking = MirrorTracking::new(timing);
        let mut stale = Vec::new();
        let mut done = 0;
        for (slot, &shard) in slots.iter_mut().zip(&shard_slot) {
            let _sample = HeapApplySample::enter(slot.phase);
            let _slot = heap_apply_step(Stage::HeapApplySlot);
            // SAFETY: the handle names the live title descriptor, as on
            // the single-slot path. A concurrent rewrite uses that path.
            let now = unsafe { ((base + slot.at) as *const [u32; 3]).read_unaligned() };
            if now != slot.words {
                slot.record = Record::Single;
                break;
            }
            let local = slot.index as usize >> shift;
            let old = made[shard].as_ref().unwrap()[local];
            let key = slot.key();
            let pending = &self.pending_keys[slot.index as usize];
            match &slot.record {
                Record::Deferred(view) => {
                    let lock_free = heap_lock_free();
                    if old == key {
                        if !lock_free && !record_parallel() {
                            pending.store(0, Release);
                        }
                    } else if !lock_free || !self.is_pending_key(slot.index, key) {
                        slot.write_pending = true;
                        if old == 0 && same_pending_buffer_shape(view, key, pending.load(Relaxed)) {
                            let _metadata = heap_apply_step(Stage::HeapApplyMetadata);
                            // Earlier apply recorded the same buffer shape,
                            // stride and membership under this slot lock.
                            // A texture worker could have requeued the slot
                            // from an earlier scan, so still clear its queue.
                            self.queue_texture_with(
                                slot.index,
                                false,
                                false,
                                0,
                                Some((&mut tracking.textures, timing, false)),
                            );
                            if let Some((_, mapping)) = self.addresses.get() {
                                let buffer = metadata.get(key, Some(view), false, true);
                                self.write_slot_address(slot.index, *mapping, buffer.address);
                            }
                            self.mark_buffer_change(slot.index);
                        } else {
                            stale = self.note_slot_metadata(
                                slot.index,
                                Some(view),
                                false,
                                false,
                                Some(&mut tracking),
                                Some((metadata, key)),
                            );
                        }
                    }
                }
                Record::Single => unreachable!(),
            }
            done += 1;
            if !stale.is_empty() {
                // An overlapping texture can unmake a later slot. Publish
                // this prefix and invalidate it before considering that slot.
                break;
            }
        }
        drop(tracking);
        for (slot, &shard) in slots[..done].iter().zip(&shard_slot) {
            if !slot.write_pending {
                continue;
            }
            let _sample = HeapApplySample::enter(slot.phase);
            let _slot = heap_apply_step(Stage::HeapApplySlot);
            let local = slot.index as usize >> shift;
            let old = &mut made[shard].as_mut().unwrap()[local];
            let Record::Deferred(view) = &slot.record else {
                unreachable!()
            };
            if *old != 0
                && keep_views()
                && matches!(view, View::Placed(false, resource, _) if resource[0] != 1)
                && {
                    let _decode = heap_apply_step(Stage::HeapApplyDecode);
                    view_at(*old as u32, (*old >> 32) as u32)
                        .is_some_and(|previous| same_placed_texture(&previous, view))
                }
            {
                super::KEPT_VIEWS.fetch_add(1, Relaxed);
                continue;
            }
            self.quick_is(slot.index, 0);
            *old = 0;
            null_for_slot(view, self.cpu(slot.index), false);
            self.keep(slot.index, None);
            self.made_keys[slot.index as usize].store(0, Release);
            self.pending_keys[slot.index as usize].store(slot.key(), Release);
        }
        drop(made);
        if !stale.is_empty() {
            self.unmake_stale(slots[done - 1].index, stale);
        }
        done
    }
}
