//! Re-validates descriptor slots mirrored by uncounted ahead rounds
//! (`VICTORY_HEAP_SYNC_AHEAD=1`) before the following submission can use them
//! (`VICTORY_HEAP_AHEAD_FIX=1`, off by default).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock};

use super::ahead_check::{
    AheadEntry, PlacedCache, ShadowCache, classify_mismatch, decode_with, key_of, resolve_identity,
};
use super::{HostHeap, SLOT_SHARDS, Slots, VIEW_TAG, View, slot_shard, view_at};
use crate::descriptor::{CONSTANT, KIND_SHIFT, views_read};

/// `VICTORY_HEAP_AHEAD_FIX=1` (off by default; only acts when
/// `VICTORY_HEAP_SYNC_AHEAD=1`).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        enabled_from(
            std::env::var("VICTORY_HEAP_AHEAD_FIX").ok().as_deref(),
            super::super::sync_ahead(),
        )
    })
}

fn enabled_from(value: Option<&str>, sync_ahead: bool) -> bool {
    sync_ahead && value.is_some_and(|v| v.trim() == "1")
}

#[derive(Clone, Copy)]
pub(crate) struct AheadRawSlot {
    index: u32,
    handle: u64,
    words: [u32; 3],
    made_key: u64,
    has_kept: bool,
}

struct Stats {
    recorded: AtomicU64,
    counted_checked: AtomicU64,
    counted_fixed: AtomicU64,
    counted_ns: AtomicU64,
    lane_checked: AtomicU64,
    lane_fixed: AtomicU64,
}

static STATS: Stats = Stats {
    recorded: AtomicU64::new(0),
    counted_checked: AtomicU64::new(0),
    counted_fixed: AtomicU64::new(0),
    counted_ns: AtomicU64::new(0),
    lane_checked: AtomicU64::new(0),
    lane_fixed: AtomicU64::new(0),
};

pub(crate) struct AheadFix {
    seq: AtomicU64,
    has_pending: AtomicBool,
    present: Slots,
    shards: Vec<Mutex<HashMap<u32, AheadEntry>>>,
    recent: Mutex<Vec<(u32, u64)>>,
}

impl AheadFix {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Box<Self>> {
        if sampler || !enabled() {
            return None;
        }
        Some(Box::new(Self::with_count(count)))
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(count: u32) -> Box<Self> {
        Box::new(Self::with_count(count))
    }

    fn with_count(count: u32) -> Self {
        Self {
            seq: AtomicU64::new(0),
            has_pending: AtomicBool::new(false),
            present: Slots::new(count as usize),
            shards: (0..SLOT_SHARDS).map(|_| Mutex::new(HashMap::new())).collect(),
            recent: Mutex::new(Vec::new()),
        }
    }

    /// Captures an eligible slot mirrored during `RoundKind::Ahead` into the
    /// round-local batch without locking shared tables per slot.
    pub(crate) fn push_raw(
        &self,
        host: &HostHeap,
        index: u32,
        handle: u64,
        record: &[u8],
        out: &mut Vec<AheadRawSlot>,
    ) {
        if index >= host.count || record.len() < 12 {
            return;
        }
        let words: [u32; 3] = std::array::from_fn(|i| {
            u32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap())
        });
        let made_key = host.made_key_readonly(index);
        let has_kept = host.kept_has_readonly(index);
        if words[0] != VIEW_TAG && made_key == 0 && !has_kept {
            return;
        }
        // Deferred constant buffer views with no made key or kept resource
        // depend only on immutable record words until a draw mirrors them.
        if words[0] == VIEW_TAG
            && (words[2] >> KIND_SHIFT) == CONSTANT
            && made_key == 0
            && !has_kept
        {
            return;
        }
        out.push(AheadRawSlot {
            index,
            handle,
            words,
            made_key,
            has_kept,
        });
    }

    /// Decodes and records a batch of ahead-mirrored slots under one shared
    /// `VIEWS` read lock and round-local shadow/placed caches.
    pub(crate) fn record_batch(&self, host: &HostHeap, raw: &mut Vec<AheadRawSlot>) {
        if raw.is_empty() {
            return;
        }
        let mut deduped: Vec<AheadRawSlot> = if raw.len() == 1 {
            std::mem::take(raw)
        } else {
            let mut seen = HashSet::with_capacity(raw.len());
            let mut kept = Vec::with_capacity(raw.len());
            for item in raw.drain(..).rev() {
                if seen.insert(item.index) {
                    kept.push(item);
                }
            }
            kept.reverse();
            kept
        };

        let decoded: Vec<Option<View>> = {
            let views = views_read();
            deduped
                .iter()
                .map(|item| (item.words[0] == VIEW_TAG).then(|| decode_with(&views, item.words)).flatten())
                .collect()
        };

        let mut shadows = ShadowCache::new();
        let mut placed = PlacedCache::new();
        let mut new_recent = Vec::new();
        let mut recorded = 0u64;

        for (item, view) in deduped.drain(..).zip(decoded.into_iter()) {
            if matches!(
                view.as_ref(),
                Some(View::Sampler(..) | View::ConsoleSampler(..))
            ) {
                continue;
            }
            if item.made_key == 0
                && !item.has_kept
                && is_deferred_buffer(view.as_ref())
            {
                continue;
            }
            let ahead_kept_raw = if item.has_kept {
                host.kept_raw_readonly(item.index)
            } else {
                0
            };
            let resolved = resolve_identity(
                host,
                view.as_ref(),
                item.words[0],
                key_of(item.words),
                Some(&mut shadows),
                Some(&mut placed),
            );
            let ahead_null = ahead_kept_raw == 0;
            let seq = self.seq.fetch_add(1, Relaxed) + 1;
            let entry = AheadEntry {
                index: item.index,
                handle: item.handle,
                words: item.words,
                seq,
                ahead_made_key: item.made_key,
                ahead_kept_raw,
                ahead_null,
                resolved,
            };
            {
                let mut shard = self.shards[slot_shard(item.index)]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                shard.insert(item.index, entry);
            }
            self.present.put(item.index);
            new_recent.push((item.index, seq));
            recorded += 1;
        }

        if !new_recent.is_empty() {
            self.recent
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(new_recent);
            self.has_pending.store(true, Release);
            STATS.recorded.fetch_add(recorded, Relaxed);
        }
    }

    /// Marks `index` as re-mirrored by the active counted round.
    pub(crate) fn note_counted(&self, index: u32) {
        if self.present.contains(index) {
            self.forget(index);
        }
    }

    /// Drops any pending ahead state for `index`.
    pub(crate) fn forget(&self, index: u32) {
        if self.present.take(index) {
            self.shards[slot_shard(index)]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&index);
        }
    }

    /// Re-validates all slots mirrored ahead since the previous counted round
    /// and re-mirrors any whose resolved state diverged from the ahead round.
    pub(crate) fn validate_counted(&self, host: &HostHeap) -> usize {
        if !self.has_pending.load(Acquire) || !self.has_pending.swap(false, AcqRel) {
            return 0;
        }
        let started = std::time::Instant::now();
        let recent = std::mem::take(&mut *self.recent.lock().unwrap_or_else(|e| e.into_inner()));
        if recent.is_empty() {
            STATS
                .counted_ns
                .fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            return 0;
        }

        let mut candidates = Vec::with_capacity(recent.len());
        let mut seen = HashSet::with_capacity(recent.len());
        for (index, seq) in recent.into_iter().rev() {
            if !seen.insert(index) || !self.present.take(index) {
                continue;
            }
            let entry = self.shards[slot_shard(index)]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&index);
            if let Some(entry) = entry
                && entry.seq == seq
            {
                candidates.push(entry);
            }
        }

        if candidates.is_empty() {
            STATS
                .counted_ns
                .fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            return 0;
        }

        let decoded: Vec<Option<View>> = {
            let views = views_read();
            candidates
                .iter()
                .map(|entry| decode_with(&views, entry.words))
                .collect()
        };

        let mut shadows = ShadowCache::new();
        let mut placed = PlacedCache::new();
        let mut mismatched = Vec::new();
        let checked = candidates.len() as u64;

        for (entry, view) in candidates.into_iter().zip(decoded.iter()) {
            let now = resolve_identity(
                host,
                view.as_ref(),
                entry.words[0],
                key_of(entry.words),
                Some(&mut shadows),
                Some(&mut placed),
            );
            let current_made_key = host.made_key_readonly(entry.index);
            let current_kept_raw = if host.kept_has_readonly(entry.index) {
                host.kept_raw_readonly(entry.index)
            } else {
                0
            };
            if classify_mismatch(&entry, &now, current_kept_raw, current_made_key, false).is_some()
            {
                mismatched.push(entry);
            }
        }

        let fixed = mismatched.len();
        for entry in mismatched {
            let mut live_buf = [0u8; 32];
            if entry.handle != 0 && crate::host::read_raw(entry.handle as *const u8, &mut live_buf) {
                let live_words: [u32; 3] = std::array::from_fn(|i| {
                    u32::from_le_bytes(live_buf[i * 4..i * 4 + 4].try_into().unwrap())
                });
                host.drop_ahead_slot(entry.index);
                host.remirror_after_ahead(entry.index, entry.handle);
                if live_words != entry.words {
                    host.sync_copied_slot(entry.index, Some(&live_buf));
                }
            } else {
                host.unmake_slot(entry.index);
                host.sync_copied_slot(entry.index, None);
            }
            if let Some(ac) = &host.ahead_check {
                ac.note_counted(entry.index);
            }
        }

        STATS.counted_checked.fetch_add(checked, Relaxed);
        if fixed != 0 {
            STATS.counted_fixed.fetch_add(fixed as u64, Relaxed);
        }
        STATS
            .counted_ns
            .fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        fixed
    }

    /// Re-validates `index` on the lane if an ahead decision is still pending
    /// (for example when `VICTORY_HEAP_SYNC_EARLY` is off), dropping stale
    /// made/kept state before the lane uses the slot.
    ///
    /// A use that finds the slot still right leaves it tracked: what it names
    /// may still change before the submission (a texture made ready, a
    /// resource re-placed), and the counted round validates it again.
    pub(crate) fn fix_on_lane(&self, host: &HostHeap, index: u32, handle: u64) -> bool {
        if !self.present.contains(index) {
            return false;
        }
        let Some(entry) = self.shards[slot_shard(index)]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&index)
            .copied()
        else {
            return false;
        };
        if handle != 0 {
            // SAFETY: `handle` is a live title descriptor slot passed by the caller.
            let live = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            if live != entry.words {
                return false;
            }
        }
        STATS.lane_checked.fetch_add(1, Relaxed);
        let view = (entry.words[0] == VIEW_TAG)
            .then(|| view_at(entry.words[1], entry.words[2]))
            .flatten();
        let now = resolve_identity(
            host,
            view.as_ref(),
            entry.words[0],
            key_of(entry.words),
            None,
            None,
        );
        let current_made_key = host.made_key_readonly(index);
        let current_kept_raw = if host.kept_has_readonly(index) {
            host.kept_raw_readonly(index)
        } else {
            0
        };
        if classify_mismatch(&entry, &now, current_kept_raw, current_made_key, true).is_none() {
            return false;
        }
        // Made again by the normal path from here on: no longer tracked.
        if self.present.take(index) {
            self.shards[slot_shard(index)]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&index);
        }
        host.unmake_slot(index);
        if let Some(ac) = &host.ahead_check {
            ac.note_counted(index);
        }
        STATS.lane_fixed.fetch_add(1, Relaxed);
        true
    }
}

fn is_deferred_buffer(view: Option<&View>) -> bool {
    match view {
        Some(View::Constant(..)) => true,
        Some(View::Placed(_, resource, _)) => resource[0] == 1,
        Some(View::Shader(r, _) | View::Unordered(r, _, _)) => {
            crate::resource::buffer_bytes(*r as crate::object::This).is_some()
        }
        _ => false,
    }
}

/// Logs the per-frame `VICTORY_HEAP_AHEAD_FIX=1` summary on the frame line.
pub(crate) fn line(frames: f64) {
    if !enabled() {
        return;
    }
    let f = frames.max(1.0);
    let recorded = STATS.recorded.swap(0, Relaxed) as f64 / f;
    let counted_checked = STATS.counted_checked.swap(0, Relaxed) as f64 / f;
    let counted_fixed = STATS.counted_fixed.swap(0, Relaxed) as f64 / f;
    let lane_checked = STATS.lane_checked.swap(0, Relaxed) as f64 / f;
    let lane_fixed = STATS.lane_fixed.swap(0, Relaxed) as f64 / f;
    let counted_ms = STATS.counted_ns.swap(0, Relaxed) as f64 / 1.0e6 / f;
    tracing::info!(
        "heap ahead fix (VICTORY_HEAP_AHEAD_FIX=1) per frame: {recorded:.0} tracked; \
         counted {counted_checked:.0} checked, {counted_fixed:.1} fixed ({counted_ms:.2} ms); \
         lane {lane_checked:.0} checked, {lane_fixed:.1} fixed"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::{RoundKind, with_round_kind};
    use std::sync::atomic::Ordering::Acquire;

    #[test]
    fn ahead_fix_is_disabled_by_default_and_requires_sync_ahead() {
        assert!(!enabled_from(None, false));
        assert!(!enabled_from(None, true));
        assert!(!enabled_from(Some("0"), true));
        assert!(!enabled_from(Some("off"), true));
        assert!(!enabled_from(Some("1"), false));
        assert!(enabled_from(Some("1"), true));
    }

    #[test]
    fn ahead_fix_is_not_allocated_for_sampler_heaps() {
        let Some(sampler) = HostHeap::new_for_ahead_fix_test(true, 4) else {
            return;
        };
        assert!(sampler.ahead_fix.is_none());
    }

    fn make_placed_tex_record(words: &mut [u32; 8], address: u64) {
        let resource = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[5]) = (98, 4, 5768, 1);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        crate::descriptor::record(words.as_mut_ptr() as u64, View::Placed(false, resource, desc));
    }

    fn make_placed_buf_record(words: &mut [u32; 8], address: u64) {
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 256;
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[6]) = (61, 1, 5768, 64);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        crate::descriptor::record(words.as_mut_ptr() as u64, View::Placed(false, resource, desc));
    }

    fn run_spans(heap: &HostHeap, round: RoundKind, slots: &[[u32; 8]], indices: &[u32]) {
        let base = slots.as_ptr() as usize;
        let bytes = unsafe {
            std::slice::from_raw_parts(base as *const u8, std::mem::size_of_val(slots))
        };
        let mut due = Vec::new();
        let mut ahead_batch = Vec::new();
        with_round_kind(round, || {
            let spans = indices.iter().map(|&idx| (idx, idx as usize * 32, 1));
            heap.mirror_copied_spans::<32>(
                base,
                bytes,
                spans,
                &mut due,
                super::super::MirrorApply::Plain,
                |slot, h, rec| {
                    if let Some(af) = &heap.ahead_fix {
                        match round {
                            RoundKind::Ahead => af.push_raw(heap, slot, h, rec, &mut ahead_batch),
                            RoundKind::Counted => af.note_counted(slot),
                            RoundKind::Direct => {}
                        }
                    }
                },
            );
            if round == RoundKind::Ahead
                && let Some(af) = &heap.ahead_fix
            {
                af.record_batch(heap, &mut ahead_batch);
            }
            if round == RoundKind::Counted
                && let Some(af) = &heap.ahead_fix
            {
                let _ = af.validate_counted(heap);
            }
        });
    }

    fn assert_slot_parity(no_ahead: &HostHeap, with_fix: &HostHeap, slot: u32) {
        assert_eq!(
            no_ahead.made(slot),
            with_fix.made(slot),
            "made parity mismatch at slot {slot}"
        );
        assert_eq!(
            no_ahead.made_key_readonly(slot),
            with_fix.made_key_readonly(slot),
            "made_keys parity mismatch at slot {slot}"
        );
        assert_eq!(
            no_ahead.pending_keys[slot as usize].load(Acquire),
            with_fix.pending_keys[slot as usize].load(Acquire),
            "pending_keys parity mismatch at slot {slot}"
        );
        assert_eq!(
            no_ahead.kept_has_readonly(slot),
            with_fix.kept_has_readonly(slot),
            "kept_has parity mismatch at slot {slot}"
        );
        assert_eq!(
            no_ahead.kept_raw_readonly(slot),
            with_fix.kept_raw_readonly(slot),
            "kept resource parity mismatch at slot {slot}"
        );
    }

    #[test]
    fn ahead_fix_matches_submit_time_mirror_across_all_scenarios() {
        let Some(no_ahead) = HostHeap::new_with_made_options(false, 8, false, false) else {
            return;
        };
        let Some(with_fix) = HostHeap::new_for_ahead_fix_test(false, 8) else {
            return;
        };
        let mut records = [[0u32; 8]; 8];
        let mut no_ahead_records = [[0u32; 8]; 8];
        let tex_desc = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let tex_bytes = crate::resource::placed_bytes(&tex_desc).unwrap() as usize;

        #[repr(align(256))]
        struct Aligned([u8; 512]);

        // Scenario 1: Placed texture created/placed between ahead round and counted round.
        let tex_mem1 = Box::leak(vec![0u8; tex_bytes].into_boxed_slice()).as_ptr() as u64;
        make_placed_tex_record(&mut records[0], tex_mem1);
        no_ahead_records[0] = records[0];
        run_spans(&with_fix, RoundKind::Ahead, &records, &[0]);
        let placed_tex1 = crate::resource::texture_at(tex_mem1, &tex_desc).unwrap();
        let copy1 = crate::resource::host_copy(placed_tex1).unwrap();
        let _ = copy1.upload_visibility.complete();
        run_spans(&with_fix, RoundKind::Counted, &records, &[0]);
        run_spans(&no_ahead, RoundKind::Counted, &no_ahead_records, &[0]);
        assert_slot_parity(&no_ahead, &with_fix, 0);
        let _ = with_fix.mirror_known(0, records[0].as_ptr() as u64, true);
        let _ = no_ahead.mirror_known(0, no_ahead_records[0].as_ptr() as u64, true);
        assert_slot_parity(&no_ahead, &with_fix, 0);
        assert_eq!(with_fix.shows(0, &copy1.texture), Some(true));

        // Scenario 2: Buffer shadow re-placed between ahead round and counted round
        // when the slot already pinned the old shadow.
        static BUF_REPLACED: Aligned = Aligned([1; 512]);
        let buf_addr2 = BUF_REPLACED.0.as_ptr() as u64;
        crate::shadow::register(951, buf_addr2, 512);
        let s2_old = crate::shadow::find(buf_addr2, 512).unwrap();
        make_placed_buf_record(&mut records[1], buf_addr2);
        no_ahead_records[1] = records[1];
        // Prior draw pinned the old shadow in `with_fix`.
        let _ = with_fix.mirror(1, records[1].as_ptr() as u64, true);
        assert_eq!(with_fix.shows(1, &s2_old.buffer), Some(true));
        run_spans(&with_fix, RoundKind::Ahead, &records, &[1]);
        crate::shadow::unregister(951, buf_addr2);
        drop(s2_old);
        crate::shadow::register(952, buf_addr2, 512);
        let s2_new = crate::shadow::find(buf_addr2, 512).unwrap();
        run_spans(&with_fix, RoundKind::Counted, &records, &[1]);
        run_spans(&no_ahead, RoundKind::Counted, &no_ahead_records, &[1]);
        assert_slot_parity(&no_ahead, &with_fix, 1);
        let _ = with_fix.mirror_known(1, records[1].as_ptr() as u64, true);
        let _ = no_ahead.mirror_known(1, no_ahead_records[1].as_ptr() as u64, true);
        assert_slot_parity(&no_ahead, &with_fix, 1);
        assert_eq!(with_fix.shows(1, &s2_new.buffer), Some(true));

        // Scenario 3: Upload completion on a placed texture with growth pending.
        let tex3_desc = [3, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let tex3_bytes = crate::resource::placed_bytes(&tex3_desc).unwrap() as usize;
        let tex3_mem = Box::leak(vec![0u8; tex3_bytes].into_boxed_slice()).as_ptr() as u64;
        let mut view3_desc = [0u32; 16];
        view3_desc[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
        (view3_desc[10], view3_desc[11]) = (tex3_mem as u32, (tex3_mem >> 32) as u32);
        let View::Shader(tex3_ptr, _) =
            crate::descriptor::host::placed_texture(&View::Placed(false, tex3_desc, view3_desc))
                .expect("placed texture 3")
        else {
            unreachable!()
        };
        let tex3 = tex3_ptr as crate::object::This;
        let _old3 = crate::resource::host_copy(tex3).unwrap();
        crate::resource::want_level(tex3, 0);
        let growth3 = crate::resource::host_copy(tex3).unwrap();
        assert!(growth3.growth_pending());
        crate::descriptor::record(
            records[2].as_mut_ptr() as u64,
            View::Shader(tex3_ptr, None),
        );
        no_ahead_records[2] = records[2];
        run_spans(&with_fix, RoundKind::Ahead, &records, &[2]);
        assert!(!with_fix.made(2));
        let _ = growth3.upload_visibility.complete();
        run_spans(&with_fix, RoundKind::Counted, &records, &[2]);
        run_spans(&no_ahead, RoundKind::Counted, &no_ahead_records, &[2]);
        assert_slot_parity(&no_ahead, &with_fix, 2);
        assert_eq!(with_fix.shows(2, &growth3.texture), Some(true));

        // Scenario 4: View::Shader texture creation/upload before counted round.
        let tex4_mem = Box::leak(vec![0u8; tex_bytes].into_boxed_slice()).as_ptr() as u64;
        let tex4 = crate::resource::texture_at(tex4_mem, &tex_desc).unwrap();
        crate::descriptor::record(records[3].as_mut_ptr() as u64, View::Shader(tex4 as usize, None));
        no_ahead_records[3] = records[3];
        run_spans(&with_fix, RoundKind::Ahead, &records, &[3]);
        let copy4 = crate::resource::host_copy(tex4).unwrap();
        let _ = copy4.upload_visibility.complete();
        run_spans(&with_fix, RoundKind::Counted, &records, &[3]);
        run_spans(&no_ahead, RoundKind::Counted, &no_ahead_records, &[3]);
        assert_slot_parity(&no_ahead, &with_fix, 3);
        assert_eq!(with_fix.shows(3, &copy4.texture), Some(true));

        // Scenario 5: View::Shader with kept host texture replaced between ahead and submit.
        let tex5_mem = Box::leak(vec![0u8; tex3_bytes].into_boxed_slice()).as_ptr() as u64;
        let mut view5_desc = [0u32; 16];
        view5_desc[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
        (view5_desc[10], view5_desc[11]) = (tex5_mem as u32, (tex5_mem >> 32) as u32);
        let placed5 =
            crate::descriptor::host::placed_texture(&View::Placed(false, tex3_desc, view5_desc))
                .expect("placed texture 5");
        let View::Shader(tex5, _) = placed5 else { unreachable!() };
        let tex5_ptr = tex5 as crate::object::This;
        let old5 = crate::resource::host_copy(tex5_ptr).unwrap();
        let _ = old5.upload_visibility.complete();
        crate::descriptor::record(records[4].as_mut_ptr() as u64, View::Shader(tex5, None));
        no_ahead_records[4] = records[4];
        run_spans(&with_fix, RoundKind::Ahead, &records, &[4]);
        assert_eq!(with_fix.shows(4, &old5.texture), Some(true));
        crate::resource::want_level(tex5_ptr, 0);
        let new5 = crate::resource::host_copy(tex5_ptr).unwrap();
        let _ = new5.upload_visibility.complete();
        run_spans(&with_fix, RoundKind::Counted, &records, &[4]);
        run_spans(&no_ahead, RoundKind::Counted, &no_ahead_records, &[4]);
        assert_slot_parity(&no_ahead, &with_fix, 4);
        assert_eq!(with_fix.shows(4, &new5.texture), Some(true));

        // Scenario 6: Null then real (`made_keys = key, kept = None` because the
        // initial shadow placed the constant buffer at a 128-byte offset, then a
        // dedicated shadow aligns it at offset 0 before the counted round).
        static BUF_NULL_THEN_REAL: Aligned = Aligned([3; 512]);
        let buf_start5 = BUF_NULL_THEN_REAL.0.as_ptr() as u64;
        let buf_addr5 = buf_start5 + 128;
        crate::shadow::register(953, buf_start5, 512);
        let s5_old = crate::shadow::find(buf_addr5, 256).unwrap();
        crate::descriptor::record(records[5].as_mut_ptr() as u64, View::Constant(buf_addr5, 256));
        no_ahead_records[5] = records[5];
        let _ = with_fix.mirror(5, records[5].as_ptr() as u64, true);
        assert!(with_fix.made(5));
        assert!(!with_fix.kept_has_readonly(5));
        run_spans(&with_fix, RoundKind::Ahead, &records, &[5]);
        crate::shadow::unregister(953, buf_start5);
        drop(s5_old);
        crate::shadow::register(954, buf_addr5, 256);
        let s5 = crate::shadow::find(buf_addr5, 256).unwrap();
        run_spans(&with_fix, RoundKind::Counted, &records, &[5]);
        run_spans(&no_ahead, RoundKind::Counted, &no_ahead_records, &[5]);
        assert_slot_parity(&no_ahead, &with_fix, 5);
        let _ = with_fix.mirror_known(5, records[5].as_ptr() as u64, true);
        let _ = no_ahead.mirror_known(5, no_ahead_records[5].as_ptr() as u64, true);
        assert_slot_parity(&no_ahead, &with_fix, 5);
        assert_eq!(with_fix.shows(5, &s5.buffer), Some(true));

        // Scenario 7: Placed re-placement when `keep_views()` kept an older view.
        let tex7_mem = Box::leak(vec![0u8; tex3_bytes].into_boxed_slice()).as_ptr() as u64;
        let mut view7_a = [0u32; 16];
        view7_a[..6].copy_from_slice(&[98, 4, 5768, 1, 2, 7]);
        (view7_a[10], view7_a[11]) = (tex7_mem as u32, (tex7_mem >> 32) as u32);
        let mut view7_b = view7_a;
        view7_b[3] = 0;
        let View::Shader(tex7, _) =
            crate::descriptor::host::placed_texture(&View::Placed(false, tex3_desc, view7_a))
                .expect("placed texture 7")
        else {
            unreachable!()
        };
        let tex7_ptr = tex7 as crate::object::This;
        let old7 = crate::resource::host_copy(tex7_ptr).unwrap();
        let _ = old7.upload_visibility.complete();
        crate::descriptor::record(
            records[6].as_mut_ptr() as u64,
            View::Placed(false, tex3_desc, view7_a),
        );
        let _ = with_fix.mirror(6, records[6].as_ptr() as u64, true);
        assert_eq!(with_fix.shows(6, &old7.texture), Some(true));
        crate::descriptor::record(
            records[6].as_mut_ptr() as u64,
            View::Placed(false, tex3_desc, view7_b),
        );
        no_ahead_records[6] = records[6];
        run_spans(&with_fix, RoundKind::Ahead, &records, &[6]);
        crate::resource::want_level(tex7_ptr, 0);
        let new7 = crate::resource::host_copy(tex7_ptr).unwrap();
        let _ = new7.upload_visibility.complete();
        run_spans(&with_fix, RoundKind::Counted, &records, &[6]);
        run_spans(&no_ahead, RoundKind::Counted, &no_ahead_records, &[6]);
        assert_slot_parity(&no_ahead, &with_fix, 6);
        let _ = with_fix.mirror_known(6, records[6].as_ptr() as u64, true);
        let _ = no_ahead.mirror_known(6, no_ahead_records[6].as_ptr() as u64, true);
        assert_slot_parity(&no_ahead, &with_fix, 6);
        assert_eq!(with_fix.shows(6, &new7.texture), Some(true));

        // Scenario 8: Lane fallback (`fix_on_lane`) clears stale made/kept state
        // when a lane use happens before a counted round.
        let tex8_mem = Box::leak(vec![0u8; tex3_bytes].into_boxed_slice()).as_ptr() as u64;
        let mut view8 = [0u32; 16];
        view8[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
        (view8[10], view8[11]) = (tex8_mem as u32, (tex8_mem >> 32) as u32);
        let View::Shader(tex8, _) =
            crate::descriptor::host::placed_texture(&View::Placed(false, tex3_desc, view8))
                .expect("placed texture 8")
        else {
            unreachable!()
        };
        let tex8_ptr = tex8 as crate::object::This;
        let old8 = crate::resource::host_copy(tex8_ptr).unwrap();
        let _ = old8.upload_visibility.complete();
        crate::descriptor::record(records[7].as_mut_ptr() as u64, View::Shader(tex8, None));
        run_spans(&with_fix, RoundKind::Ahead, &records, &[7]);
        assert_eq!(with_fix.shows(7, &old8.texture), Some(true));
        crate::resource::want_level(tex8_ptr, 0);
        let new8 = crate::resource::host_copy(tex8_ptr).unwrap();
        let _ = new8.upload_visibility.complete();
        let _ = with_fix.mirror_known(7, records[7].as_ptr() as u64, true);
        assert_eq!(with_fix.shows(7, &new8.texture), Some(true));

        crate::shadow::unregister(952, buf_addr2);
        crate::shadow::unregister(954, buf_addr5);
    }

    fn blank_identity(kind: super::super::ahead_check::ViewKind) -> super::super::ahead_check::ResolvedIdentity {
        super::super::ahead_check::ResolvedIdentity {
            view_kind: kind,
            key: 7,
            address: 0,
            resource_ptr: 0,
            texture_id: 0,
            texture_ptr: 0,
            texture_ready: false,
            shadow_id: 0,
            shadow_ptr: 0,
            would_defer: false,
            would_be_null: true,
        }
    }

    fn tracked(
        kind: super::super::ahead_check::ViewKind,
        made_key: u64,
        kept: usize,
    ) -> super::super::ahead_check::AheadEntry {
        super::super::ahead_check::AheadEntry {
            index: 0,
            handle: 0,
            words: [VIEW_TAG, 1, 1],
            seq: 1,
            ahead_made_key: made_key,
            ahead_kept_raw: kept,
            ahead_null: kept == 0,
            resolved: blank_identity(kind),
        }
    }

    #[test]
    fn classify_sees_replaced_placed_uav_and_same_id_pointer_changes() {
        use super::super::ahead_check::{MismatchReason, ViewKind, classify_mismatch};

        let mut entry = tracked(ViewKind::PlacedUnorderedTexture, 0x11, 0);
        entry.resolved.resource_ptr = 0;
        let mut now = blank_identity(ViewKind::PlacedUnorderedTexture);
        now.resource_ptr = 0x40;
        now.texture_ptr = 0x80;
        assert_eq!(
            classify_mismatch(&entry, &now, 0, 0x11, true),
            Some(MismatchReason::ResourceReplaced),
            "a made null placed UAV is not a first placement"
        );
        entry.ahead_made_key = 0;
        assert_eq!(
            classify_mismatch(&entry, &now, 0, 0, true),
            None,
            "an unmade placed UAV is filled by the draw"
        );

        let mut entry = tracked(ViewKind::ShaderBuffer, 0x22, 0);
        entry.resolved.shadow_id = 9;
        entry.resolved.shadow_ptr = 0x100;
        let mut now = blank_identity(ViewKind::ShaderBuffer);
        now.shadow_id = 9;
        now.shadow_ptr = 0x200;
        assert_eq!(
            classify_mismatch(&entry, &now, 0x100, 0x22, false),
            Some(MismatchReason::KeptResourceReplaced)
        );
        assert_eq!(
            classify_mismatch(&entry, &now, 0x200, 0x22, false),
            None,
            "the slot already shows the new buffer"
        );

        let mut entry = tracked(ViewKind::ShaderTexture, 0x33, 0x300);
        entry.resolved.texture_id = 4;
        entry.resolved.texture_ptr = 0x300;
        entry.resolved.texture_ready = true;
        entry.ahead_null = false;
        let mut now = blank_identity(ViewKind::ShaderTexture);
        now.texture_id = 4;
        now.texture_ptr = 0x400;
        now.texture_ready = true;
        now.would_be_null = false;
        assert_eq!(
            classify_mismatch(&entry, &now, 0x300, 0x33, false),
            Some(MismatchReason::KeptResourceReplaced)
        );
    }

    #[test]
    fn record_use_drops_a_replaced_texture_before_the_counted_round() {
        let Some(with_fix) = HostHeap::new_for_ahead_fix_test(false, 4) else {
            return;
        };
        let Some(no_ahead) = HostHeap::new_with_made_options(false, 4, false, false) else {
            return;
        };
        let tex_desc = [3, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let Some(tex_bytes) = crate::resource::placed_bytes(&tex_desc) else {
            return;
        };
        let mem = Box::leak(vec![0u8; tex_bytes as usize].into_boxed_slice()).as_ptr() as u64;
        let mut view_desc = [0u32; 16];
        view_desc[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
        (view_desc[10], view_desc[11]) = (mem as u32, (mem >> 32) as u32);
        let Some(View::Shader(tex, _)) =
            crate::descriptor::host::placed_texture(&View::Placed(false, tex_desc, view_desc))
        else {
            return;
        };
        let tex_ptr = tex as crate::object::This;
        let Some(old) = crate::resource::host_copy(tex_ptr) else {
            return;
        };
        let _ = old.upload_visibility.complete();
        let mut records = [[0u32; 8]; 2];
        crate::descriptor::record(records[0].as_mut_ptr() as u64, View::Shader(tex, None));
        let no_records = records;
        run_spans(&with_fix, RoundKind::Ahead, &records, &[0]);
        let ahead_key = with_fix.made_key_readonly(0);
        assert_ne!(ahead_key, 0);
        assert!(with_fix.is_made_key(0, ahead_key));
        assert_eq!(with_fix.shows(0, &old.texture), Some(true));
        assert!(
            !with_fix.revalidate_ahead(0, records[0].as_ptr() as u64),
            "a use that still names the ahead resource leaves the slot tracked"
        );
        assert_eq!(with_fix.shows(0, &old.texture), Some(true));
        crate::resource::want_level(tex_ptr, 0);
        let Some(new) = crate::resource::host_copy(tex_ptr) else {
            return;
        };
        let _ = new.upload_visibility.complete();
        let key_before = with_fix.made_key_readonly(0);
        assert!(
            with_fix.revalidate_ahead(0, records[0].as_ptr() as u64),
            "a replaced texture is dropped before the list records it"
        );
        assert!(!with_fix.is_made_key(0, key_before));
        let _ = with_fix.mirror_known(0, records[0].as_ptr() as u64, true);
        assert_eq!(with_fix.shows(0, &new.texture), Some(true));
        run_spans(&with_fix, RoundKind::Counted, &records, &[0]);
        assert_eq!(with_fix.shows(0, &new.texture), Some(true));

        // Submit-time: the draw mirrors the replaced texture, and the
        // counted round keeps that descriptor (the record bytes did not change).
        let _ = no_ahead.mirror(0, no_records[0].as_ptr() as u64, true);
        run_spans(&no_ahead, RoundKind::Counted, &no_records, &[0]);
        assert_eq!(no_ahead.shows(0, &new.texture), Some(true));
        assert_slot_parity(&no_ahead, &with_fix, 0);
    }

    #[test]
    fn placed_uav_replacement_matches_submit_time() {
        let Some(with_fix) = HostHeap::new_for_ahead_fix_test(false, 4) else {
            return;
        };
        let Some(no_ahead) = HostHeap::new_with_made_options(false, 4, false, false) else {
            return;
        };
        let tex_desc = [3, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let Some(tex_bytes) = crate::resource::placed_bytes(&tex_desc) else {
            return;
        };
        let mem = Box::leak(vec![0u8; tex_bytes as usize].into_boxed_slice()).as_ptr() as u64;
        let mut view_desc = [0u32; 16];
        view_desc[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
        (view_desc[10], view_desc[11]) = (mem as u32, (mem >> 32) as u32);
        let Some(View::Shader(tex, _)) =
            crate::descriptor::host::placed_texture(&View::Placed(false, tex_desc, view_desc))
        else {
            return;
        };
        let tex_ptr = tex as crate::object::This;
        let Some(old) = crate::resource::host_copy(tex_ptr) else {
            return;
        };
        let _ = old.upload_visibility.complete();
        let mut records = [[0u32; 8]; 1];
        crate::descriptor::record(
            records[0].as_mut_ptr() as u64,
            View::Placed(true, tex_desc, view_desc),
        );
        let no_records = records;
        run_spans(&with_fix, RoundKind::Ahead, &records, &[0]);
        crate::resource::want_level(tex_ptr, 0);
        let Some(new) = crate::resource::host_copy(tex_ptr) else {
            return;
        };
        let _ = new.upload_visibility.complete();
        run_spans(&with_fix, RoundKind::Counted, &records, &[0]);
        run_spans(&no_ahead, RoundKind::Counted, &no_records, &[0]);
        assert_slot_parity(&no_ahead, &with_fix, 0);
        let shown = no_ahead.shows(0, &new.texture);
        assert_eq!(with_fix.shows(0, &new.texture), shown);
        assert_ne!(with_fix.shows(0, &old.texture), Some(true));
    }

    #[test]
    fn made_table_remake_uses_the_new_texture() {
        let Some(heap) = HostHeap::new_for_ahead_fix_test(false, 4) else {
            return;
        };
        let tex_desc = [3, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let Some(tex_bytes) = crate::resource::placed_bytes(&tex_desc) else {
            return;
        };
        let mem = Box::leak(vec![0u8; tex_bytes as usize].into_boxed_slice()).as_ptr() as u64;
        let mut view_desc = [0u32; 16];
        view_desc[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
        (view_desc[10], view_desc[11]) = (mem as u32, (mem >> 32) as u32);
        let Some(View::Shader(tex, _)) =
            crate::descriptor::host::placed_texture(&View::Placed(false, tex_desc, view_desc))
        else {
            return;
        };
        let tex_ptr = tex as crate::object::This;
        let Some(old) = crate::resource::host_copy(tex_ptr) else {
            return;
        };
        let _ = old.upload_visibility.complete();
        let view = View::Shader(tex, None);
        let mut records = [[0u32; 8]; 1];
        crate::descriptor::record(records[0].as_mut_ptr() as u64, view.clone());
        run_spans(&heap, RoundKind::Ahead, &records, &[0]);
        let key = heap.made_key_readonly(0);
        assert!(heap.is_made_key(0, key));
        let dynamic = heap.count();
        heap.make_at(dynamic, &view);
        assert_eq!(heap.shows(dynamic, &old.texture), Some(true));
        crate::resource::want_level(tex_ptr, 0);
        let Some(new) = crate::resource::host_copy(tex_ptr) else {
            return;
        };
        let _ = new.upload_visibility.complete();
        assert!(
            heap.revalidate_ahead(0, records[0].as_ptr() as u64),
            "the title slot is stale, so the reused dynamic slot must be made again"
        );
        assert!(!heap.is_made_key(0, key));
        heap.make_at(dynamic, &view);
        assert_eq!(heap.shows(dynamic, &new.texture), Some(true));
        let _ = heap.mirror_known(0, records[0].as_ptr() as u64, true);
        assert_eq!(heap.shows(0, &new.texture), Some(true));
    }

    #[test]
    #[ignore = "manual headless ahead-fix counted-round timing"]
    fn measure_ahead_fix_counted_round() {
        const TOTAL_SLOTS: usize = 16_384;
        const CONSTANTS_PER_ROUND: usize = 14_000;
        const PLACED_TEXTURES_PER_ROUND: usize = 400;
        const SHADER_TEXTURES_PER_ROUND: usize = 400;
        const ROUNDS: usize = 20;

        let Some(heap_off) = HostHeap::new_with_made_options(false, TOTAL_SLOTS as u32, false, false) else {
            return;
        };
        let Some(heap_on) = HostHeap::new_for_ahead_fix_test(false, TOTAL_SLOTS as u32) else {
            return;
        };

        let tex_desc = [3, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let tex_bytes = crate::resource::placed_bytes(&tex_desc).unwrap() as usize;
        let mut textures = Vec::with_capacity(SHADER_TEXTURES_PER_ROUND);
        for _ in 0..SHADER_TEXTURES_PER_ROUND {
            let mem = Box::leak(vec![0u8; tex_bytes].into_boxed_slice()).as_ptr() as u64;
            let mut view_desc = [0u32; 16];
            view_desc[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
            (view_desc[10], view_desc[11]) = (mem as u32, (mem >> 32) as u32);
            let View::Shader(tex_ptr, _) =
                crate::descriptor::host::placed_texture(&View::Placed(false, tex_desc, view_desc))
                    .expect("placed texture")
            else {
                unreachable!()
            };
            let tex = tex_ptr as crate::object::This;
            let copy = crate::resource::host_copy(tex).unwrap();
            let _ = copy.upload_visibility.complete();
            textures.push(tex_ptr);
        }

        let mut records_a = vec![[0u32; 8]; TOTAL_SLOTS];
        let mut records_b = vec![[0u32; 8]; TOTAL_SLOTS];
        for (batch, records) in [&mut records_a, &mut records_b].into_iter().enumerate() {
            for (i, rec) in records.iter_mut().enumerate() {
                if i < CONSTANTS_PER_ROUND {
                    let addr = 0x1000_0000 + ((batch * TOTAL_SLOTS + i) * 256) as u64;
                    crate::descriptor::record(rec.as_mut_ptr() as u64, View::Constant(addr, 256));
                } else if i < CONSTANTS_PER_ROUND + PLACED_TEXTURES_PER_ROUND {
                    let addr = 0x20_0000_0000 + ((batch * TOTAL_SLOTS + i) as u64) * 0x10000;
                    make_placed_tex_record(rec, addr);
                } else if i < CONSTANTS_PER_ROUND + PLACED_TEXTURES_PER_ROUND + SHADER_TEXTURES_PER_ROUND {
                    let tex_idx = i - CONSTANTS_PER_ROUND - PLACED_TEXTURES_PER_ROUND;
                    crate::descriptor::record(
                        rec.as_mut_ptr() as u64,
                        View::Shader(textures[(tex_idx + batch) % textures.len()], None),
                    );
                }
            }
        }

        let active_count =
            CONSTANTS_PER_ROUND + PLACED_TEXTURES_PER_ROUND + SHADER_TEXTURES_PER_ROUND;
        let indices: Vec<u32> = (0..active_count as u32).collect();

        let mut off_counted_ns = 0u64;
        let mut on_counted_ns = 0u64;
        let mut on_ahead_ns = 0u64;

        for round in 0..ROUNDS {
            let records = if round % 2 == 0 {
                &records_a
            } else {
                &records_b
            };

            run_spans(&heap_off, RoundKind::Ahead, records, &indices);
            let t0 = std::time::Instant::now();
            run_spans(&heap_off, RoundKind::Counted, records, &[]);
            off_counted_ns += t0.elapsed().as_nanos() as u64;

            let ta = std::time::Instant::now();
            run_spans(&heap_on, RoundKind::Ahead, records, &indices);
            on_ahead_ns += ta.elapsed().as_nanos() as u64;

            let t1 = std::time::Instant::now();
            run_spans(&heap_on, RoundKind::Counted, records, &[]);
            on_counted_ns += t1.elapsed().as_nanos() as u64;
        }

        let off_us = off_counted_ns as f64 / 1000.0 / ROUNDS as f64;
        let on_us = on_counted_ns as f64 / 1000.0 / ROUNDS as f64;
        let ahead_us = on_ahead_ns as f64 / 1000.0 / ROUNDS as f64;
        let extra_us = on_us - off_us;

        // Also measure a counted round that re-mirrors 32 replaced shader textures.
        const MISMATCHES: usize = 32;
        run_spans(&heap_on, RoundKind::Ahead, &records_a, &indices);
        for &tex in textures.iter().take(MISMATCHES) {
            let tex_ptr = tex as crate::object::This;
            crate::resource::want_level(tex_ptr, 0);
            let grown = crate::resource::host_copy(tex_ptr).unwrap();
            let _ = grown.upload_visibility.complete();
        }
        let tm = std::time::Instant::now();
        run_spans(&heap_on, RoundKind::Counted, &records_a, &[]);
        let mismatch_us = tm.elapsed().as_nanos() as f64 / 1000.0;

        println!(
            "ahead-fix headless benchmark ({ROUNDS} rounds, {CONSTANTS_PER_ROUND} constants, \
             {PLACED_TEXTURES_PER_ROUND} placed tex, {SHADER_TEXTURES_PER_ROUND} shader tex): \
             counted_off={off_us:.2} us, counted_on={on_us:.2} us, extra_counted={extra_us:.2} us, \
             ahead_round={ahead_us:.2} us, with_{MISMATCHES}_mismatches={mismatch_us:.2} us"
        );
    }
}
