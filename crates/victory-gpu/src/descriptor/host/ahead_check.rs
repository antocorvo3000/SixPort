//! Diagnostic check for `VICTORY_HEAP_SYNC_AHEAD=1`: remembers what each
//! ahead round decided for a slot and re-resolves those slots in the counted
//! round and at the lane's use without writing anything (`VICTORY_HEAP_AHEAD_CHECK=1`).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::core::Interface;

use super::{
    HostHeap, SLOT_SHARDS, Slots, VIEW_TAG, View, buffer_fields, default_srv_desc,
    default_uav_desc, fits_readonly, own_bytes, slot_shard, srv_desc, twin_uav, uav_desc, view_at,
};
use crate::descriptor::{CONSTANT, KIND_SHIFT, PLACED, Views, constant_of, views_read};

const SWEEP_PER_ROUND: usize = 512;
const SHARD_CAP: usize = 8192;
const MAX_WARN_LOGS: u64 = 32;
const MAX_FRAME_SAMPLES: usize = 4;

/// `VICTORY_HEAP_AHEAD_CHECK=1` (off by default; `N > 1` samples 1 in `N`
/// mirrored view slots).
pub(crate) fn stride() -> u32 {
    static STRIDE: OnceLock<u32> = OnceLock::new();
    *STRIDE.get_or_init(|| stride_from(std::env::var("VICTORY_HEAP_AHEAD_CHECK").ok().as_deref()))
}

fn stride_from(value: Option<&str>) -> u32 {
    match value.map(str::trim).and_then(|v| v.parse::<u32>().ok()) {
        Some(n) if n >= 1 => n,
        _ => 0,
    }
}

pub(crate) fn enabled() -> bool {
    stride() != 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewKind {
    None,
    Constant,
    ShaderTexture,
    ShaderBuffer,
    UnorderedTexture,
    UnorderedBuffer,
    Sampler,
    PlacedTexture,
    PlacedBuffer,
    PlacedUnorderedTexture,
}

impl ViewKind {
    fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Constant => "constant",
            Self::ShaderTexture => "shader_texture",
            Self::ShaderBuffer => "shader_buffer",
            Self::UnorderedTexture => "uav_texture",
            Self::UnorderedBuffer => "uav_buffer",
            Self::Sampler => "sampler",
            Self::PlacedTexture => "placed_texture",
            Self::PlacedBuffer => "placed_buffer",
            Self::PlacedUnorderedTexture => "placed_uav_texture",
        }
    }

    fn is_buffer(self) -> bool {
        matches!(
            self,
            Self::Constant | Self::ShaderBuffer | Self::UnorderedBuffer | Self::PlacedBuffer
        )
    }

    fn is_texture(self) -> bool {
        matches!(
            self,
            Self::ShaderTexture | Self::UnorderedTexture | Self::PlacedTexture
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MismatchReason {
    ResourceReplaced = 0,
    TextureNotReadyThenReadyNow = 1,
    KeptResourceReplaced = 2,
    NullThenRealNow = 3,
    Other = 4,
}

impl MismatchReason {
    const COUNT: usize = 5;

    fn label(self) -> &'static str {
        match self {
            Self::ResourceReplaced => "resource re-placed",
            Self::TextureNotReadyThenReadyNow => "texture not ready then / ready now",
            Self::KeptResourceReplaced => "kept resource replaced",
            Self::NullThenRealNow => "null then / real now",
            Self::Other => "other",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AheadCheckReport {
    pub(crate) checked: u64,
    pub(crate) mismatches: [u64; MismatchReason::COUNT],
}

impl AheadCheckReport {
    #[cfg(test)]
    pub(crate) fn total_mismatches(&self) -> u64 {
        self.mismatches.iter().sum()
    }

    #[cfg(test)]
    pub(crate) fn count(&self, reason: MismatchReason) -> u64 {
        self.mismatches[reason as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedIdentity {
    pub(crate) view_kind: ViewKind,
    pub(crate) key: u64,
    pub(crate) address: u64,
    pub(crate) resource_ptr: usize,
    pub(crate) texture_id: u64,
    pub(crate) texture_ptr: usize,
    pub(crate) texture_ready: bool,
    pub(crate) shadow_id: u64,
    pub(crate) shadow_ptr: usize,
    pub(crate) would_defer: bool,
    pub(crate) would_be_null: bool,
}

impl ResolvedIdentity {
    fn target_ptr(&self) -> usize {
        if self.texture_ptr != 0 {
            self.texture_ptr
        } else {
            self.shadow_ptr
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct AheadEntry {
    pub(super) index: u32,
    pub(super) handle: u64,
    pub(super) words: [u32; 3],
    pub(super) seq: u64,
    pub(super) ahead_made_key: u64,
    pub(super) ahead_kept_raw: usize,
    pub(super) ahead_null: bool,
    pub(super) resolved: ResolvedIdentity,
}

struct Stats {
    recorded: AtomicU64,
    counted_checked: AtomicU64,
    counted_mismatches: [AtomicU64; MismatchReason::COUNT],
    lane_checked: AtomicU64,
    lane_mismatches: [AtomicU64; MismatchReason::COUNT],
    logged: AtomicU64,
    samples: Mutex<Vec<String>>,
}

static STATS: Stats = Stats {
    recorded: AtomicU64::new(0),
    counted_checked: AtomicU64::new(0),
    counted_mismatches: [const { AtomicU64::new(0) }; MismatchReason::COUNT],
    lane_checked: AtomicU64::new(0),
    lane_mismatches: [const { AtomicU64::new(0) }; MismatchReason::COUNT],
    logged: AtomicU64::new(0),
    samples: Mutex::new(Vec::new()),
};

type ShadowEntry = (u64, usize, u64);
pub(super) type ShadowCache = HashMap<(u64, u64), Option<ShadowEntry>>;
pub(super) type PlacedCache = HashMap<(u64, [u32; 14]), usize>;

pub(crate) struct AheadCheck {
    stride: u32,
    sample_counter: AtomicU64,
    seq: AtomicU64,
    present: Slots,
    shards: Vec<Mutex<HashMap<u32, AheadEntry>>>,
    recent: Mutex<Vec<(u32, u64)>>,
    counted_touched: Mutex<HashSet<u32>>,
    sweep_shard: AtomicUsize,
}

impl AheadCheck {
    pub(crate) fn new(count: u32) -> Option<Box<Self>> {
        let stride = stride();
        if stride == 0 {
            return None;
        }
        Some(Box::new(Self::with_stride(count, stride)))
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(count: u32) -> Box<Self> {
        Box::new(Self::with_stride(count, 1))
    }

    fn with_stride(count: u32, stride: u32) -> Self {
        Self {
            stride,
            sample_counter: AtomicU64::new(0),
            seq: AtomicU64::new(0),
            present: Slots::new(count as usize),
            shards: (0..SLOT_SHARDS).map(|_| Mutex::new(HashMap::new())).collect(),
            recent: Mutex::new(Vec::new()),
            counted_touched: Mutex::new(HashSet::new()),
            sweep_shard: AtomicUsize::new(0),
        }
    }

    /// Remembers what an ahead mirror decided for persistent slot `index`.
    pub(crate) fn record(&self, host: &HostHeap, index: u32, handle: u64, record: &[u8]) {
        if index >= host.count || record.len() < 12 {
            return;
        }
        let words: [u32; 3] = std::array::from_fn(|i| {
            u32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap())
        });
        let ahead_kept_raw = host.kept_raw_readonly(index);
        let ahead_made_key = host.made_key_readonly(index);
        if words[0] != VIEW_TAG && ahead_kept_raw == 0 && ahead_made_key == 0 {
            return;
        }
        if self.stride > 1
            && !self
                .sample_counter
                .fetch_add(1, Relaxed)
                .is_multiple_of(u64::from(self.stride))
        {
            return;
        }
        let view = (words[0] == VIEW_TAG)
            .then(|| view_at(words[1], words[2]))
            .flatten();
        let resolved = resolve_identity(host, view.as_ref(), words[0], key_of(words), None, None);
        let ahead_null = !host.sampler && ahead_kept_raw == 0;
        let seq = self.seq.fetch_add(1, Relaxed) + 1;
        let entry = AheadEntry {
            index,
            handle,
            words,
            seq,
            ahead_made_key,
            ahead_kept_raw,
            ahead_null,
            resolved,
        };
        {
            let mut shard = self.shards[slot_shard(index)]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if shard.len() >= SHARD_CAP && !shard.contains_key(&index) {
                shard.clear();
            }
            shard.insert(index, entry);
        }
        self.present.put(index);
        self.recent
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((index, seq));
        STATS.recorded.fetch_add(1, Relaxed);
    }

    /// Marks `index` as re-mirrored during the active counted round or cleared
    /// by a non-ahead path.
    pub(crate) fn note_counted(&self, index: u32) {
        self.forget(index);
        self.counted_touched
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(index);
    }

    /// Drops any remembered ahead state for `index`.
    pub(crate) fn forget(&self, index: u32) {
        if self.present.take(index) {
            self.shards[slot_shard(index)]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&index);
        }
    }

    /// Re-resolves slots mirrored ahead in the counted round without writing
    /// anything.
    pub(crate) fn check_counted(&self, host: &HostHeap) -> AheadCheckReport {
        let recent = std::mem::take(&mut *self.recent.lock().unwrap_or_else(|e| e.into_inner()));
        let touched = std::mem::take(
            &mut *self
                .counted_touched
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        let mut candidates = Vec::with_capacity(recent.len() + SWEEP_PER_ROUND);
        let mut seen = HashSet::with_capacity(recent.len() + SWEEP_PER_ROUND);

        for (index, seq) in recent.into_iter().rev() {
            if touched.contains(&index) || !seen.insert(index) || !self.present.contains(index) {
                continue;
            }
            let entry = self.shards[slot_shard(index)]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&index)
                .copied();
            if let Some(entry) = entry
                && entry.seq == seq
            {
                candidates.push(entry);
            }
        }

        let start_shard = self.sweep_shard.fetch_add(1, Relaxed) % SLOT_SHARDS;
        let mut budget = SWEEP_PER_ROUND;
        for step in 0..SLOT_SHARDS {
            if budget == 0 {
                break;
            }
            let s = (start_shard + step) % SLOT_SHARDS;
            let shard = self.shards[s].lock().unwrap_or_else(|e| e.into_inner());
            if shard.is_empty() {
                continue;
            }
            for (&index, &entry) in shard.iter() {
                if budget == 0 {
                    break;
                }
                if !touched.contains(&index) && seen.insert(index) {
                    candidates.push(entry);
                    budget -= 1;
                }
            }
        }

        let mut report = AheadCheckReport::default();
        if candidates.is_empty() {
            return report;
        }

        // Decode every candidate view under one shared VIEWS lock before
        // touching any shadow or resource locks.
        let decoded: Vec<Option<View>> = {
            let views = views_read();
            candidates
                .iter()
                .map(|entry| decode_with(&views, entry.words))
                .collect()
        };

        let mut shadows = ShadowCache::new();
        let mut placed = PlacedCache::new();
        for (entry, view) in candidates.iter().zip(decoded.iter()) {
            report.checked += 1;
            let now = resolve_identity(
                host,
                view.as_ref(),
                entry.words[0],
                key_of(entry.words),
                Some(&mut shadows),
                Some(&mut placed),
            );
            let current_made_key = host.made_key_readonly(entry.index);
            let current_kept_raw = host.kept_raw_readonly(entry.index);
            if let Some(reason) =
                classify_mismatch(entry, &now, current_kept_raw, current_made_key, false)
            {
                report.mismatches[reason as usize] += 1;
                record_mismatch("counted", reason, entry, &now, current_kept_raw);
                self.forget(entry.index);
            }
        }
        STATS.counted_checked.fetch_add(report.checked, Relaxed);
        for (i, &count) in report.mismatches.iter().enumerate() {
            if count != 0 {
                STATS.counted_mismatches[i].fetch_add(count, Relaxed);
            }
        }
        report
    }

    /// Re-resolves `index` at the lane's use of the slot before `mirror` /
    /// `publish` updates it.
    pub(crate) fn check_on_lane(
        &self,
        host: &HostHeap,
        index: u32,
        handle: u64,
    ) -> Option<MismatchReason> {
        if !self.present.take(index) {
            return None;
        }
        let entry = self.shards[slot_shard(index)]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&index)?;
        if handle != 0 {
            // SAFETY: `handle` is a live title descriptor slot passed by the caller.
            let live = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            if live != entry.words {
                return None;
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
        let current_kept_raw = host.kept_raw_readonly(index);
        let reason = classify_mismatch(&entry, &now, current_kept_raw, current_made_key, true)?;
        STATS.lane_mismatches[reason as usize].fetch_add(1, Relaxed);
        record_mismatch("lane", reason, &entry, &now, current_kept_raw);
        Some(reason)
    }
}

pub(super) fn key_of([tag, id, generation]: [u32; 3]) -> u64 {
    if tag == VIEW_TAG {
        u64::from(generation) << 32 | u64::from(id)
    } else {
        0
    }
}

pub(super) fn decode_with(views: &Views, [tag, id, generation]: [u32; 3]) -> Option<View> {
    if tag != VIEW_TAG {
        return None;
    }
    match generation >> KIND_SHIFT {
        CONSTANT => Some(constant_of(id, generation)),
        PLACED => views.placed_of(id, generation),
        0 => {
            let (view, live) = views.list.get(id as usize)?;
            (*live == generation).then(|| view.clone())
        }
        _ => None,
    }
}

fn lookup_shadow_readonly(
    address: u64,
    len: u64,
    cache: Option<&mut ShadowCache>,
) -> Option<ShadowEntry> {
    if let Some(ref cache) = cache
        && let Some(cached) = cache.get(&(address, len))
    {
        return *cached;
    }
    let found = crate::shadow::find_readonly(address, len)
        .map(|s| (s.id, Interface::as_raw(&s.buffer) as usize, s.start));
    if let Some(cache) = cache {
        cache.insert((address, len), found);
    }
    found
}

fn lookup_exact_readonly(
    view: &View,
    address: u64,
    shadow_start: u64,
) -> Option<(u64, usize)> {
    let (first, count, element, stride, unknown, raw) = buffer_fields(view)?;
    let offset = address.checked_sub(shadow_start)?;
    let (start, bytes) = own_bytes(offset, address, first, count, element, stride, unknown, raw)?;
    crate::shadow::exact_readonly(start, bytes)
        .map(|s| (s.id, Interface::as_raw(&s.buffer) as usize))
}

fn lookup_placed_readonly(
    address: u64,
    resource: &[u32; 14],
    cache: Option<&mut PlacedCache>,
) -> Option<usize> {
    let mut key = *resource;
    if !crate::resource::placed_filler_kept() {
        key[1] = 0;
        key[13] = 0;
    }
    if let Some(ref cache) = cache
        && let Some(&ptr) = cache.get(&(address, key))
    {
        return (ptr != 0).then_some(ptr);
    }
    let found = crate::resource::placed_known(address, resource).map(|r| r as usize);
    if let Some(cache) = cache {
        cache.insert((address, key), found.unwrap_or(0));
    }
    found
}

fn copy_ready_readonly(
    resource: crate::object::This,
    copy: &crate::resource::HostTexture,
) -> bool {
    let upload_ahead = crate::texture::ahead::on();
    let show_after = crate::texture::show_after();
    let awaiting_copy = upload_ahead
        && copy
            .first_use
            .is_held_readonly(crate::texture::ahead::eligible(copy));
    let awaiting_growth = copy.growth_pending();
    let awaiting_show = show_after && crate::texture::title_written(&copy.texture);
    let deferred =
        (awaiting_growth || awaiting_copy || awaiting_show) && !copy.upload_visibility.ready();
    let no_resident =
        crate::levels::on() && crate::resource::has_no_resident_levels(resource);
    let waiting_growth = crate::resource::waiting_for_growth(resource);
    !deferred && !no_resident && !waiting_growth
}

pub(super) fn resolve_identity(
    host: &HostHeap,
    view: Option<&View>,
    tag: u32,
    key: u64,
    mut shadows: Option<&mut ShadowCache>,
    placed: Option<&mut PlacedCache>,
) -> ResolvedIdentity {
    let mut out = ResolvedIdentity {
        view_kind: ViewKind::None,
        key,
        address: 0,
        resource_ptr: 0,
        texture_id: 0,
        texture_ptr: 0,
        texture_ready: false,
        shadow_id: 0,
        shadow_ptr: 0,
        would_defer: false,
        would_be_null: true,
    };
    if tag != VIEW_TAG {
        return out;
    }
    let Some(view) = view else {
        return out;
    };
    match view {
        View::Sampler(_) | View::ConsoleSampler(_) => {
            out.view_kind = ViewKind::Sampler;
            out.would_be_null = super::sampler_desc(view).is_none();
        }
        &View::Constant(address, size) => {
            out.view_kind = ViewKind::Constant;
            out.address = address;
            out.would_defer = true;
            if let Some((id, ptr, _)) = lookup_shadow_readonly(address, u64::from(size), shadows) {
                out.shadow_id = id;
                out.shadow_ptr = ptr;
            }
        }
        View::Shader(resource, desc) => {
            let r = *resource as crate::object::This;
            out.resource_ptr = *resource;
            if let Some((data, len)) = crate::resource::buffer_bytes(r) {
                out.view_kind = ViewKind::ShaderBuffer;
                out.address = data as u64;
                out.would_defer = true;
                if let Some((id, ptr, start)) = lookup_shadow_readonly(out.address, len, shadows) {
                    let exact = lookup_exact_readonly(view, out.address, start);
                    let (id, ptr) = exact.unwrap_or((id, ptr));
                    out.shadow_id = id;
                    out.shadow_ptr = ptr;
                }
                return out;
            }
            out.view_kind = ViewKind::ShaderTexture;
            let waits = crate::resource::host_waits(r);
            let copy = crate::resource::host_made_copy(r);
            if let Some(copy) = copy {
                out.texture_id = copy.id;
                out.texture_ptr = Interface::as_raw(&copy.texture) as usize;
                let ready = !waits && copy_ready_readonly(r, &copy);
                out.texture_ready = ready;
                out.would_defer = !ready;
                if ready {
                    let mut d = desc.as_ref().map(srv_desc);
                    if d.is_none()
                        && let Some(format) = crate::resource::view_format(r)
                    {
                        d = default_srv_desc(&copy.texture, format);
                    }
                    let fits_ok =
                        fits_readonly(&copy.texture, d.as_mut().map(|d| &mut d.Format), false);
                    out.would_be_null = !fits_ok;
                }
            } else {
                out.would_defer = waits || crate::resource::waiting_for_growth(r);
            }
        }
        View::Unordered(resource, _, desc) => {
            let r = *resource as crate::object::This;
            out.resource_ptr = *resource;
            if let Some((data, len)) = crate::resource::buffer_bytes(r) {
                out.view_kind = ViewKind::UnorderedBuffer;
                out.address = data as u64;
                out.would_defer = true;
                if let Some((id, ptr, _)) = lookup_shadow_readonly(out.address, len, shadows) {
                    out.shadow_id = id;
                    out.shadow_ptr = ptr;
                }
                return out;
            }
            out.view_kind = ViewKind::UnorderedTexture;
            let waits = crate::resource::host_waits(r);
            if let Some((copy, twin, plane)) = crate::resource::host_made_with_twins(r) {
                out.texture_id = copy.id;
                let mut d = desc.as_ref().map(uav_desc);
                let target = twin
                    .as_ref()
                    .and_then(|t| twin_uav(t, d.as_ref()).map(|uav| (t, uav)))
                    .or_else(|| {
                        plane
                            .as_ref()
                            .and_then(|p| twin_uav(p, d.as_ref()).map(|uav| (p, uav)))
                    });
                let texture = match target {
                    Some((t, uav)) => {
                        d = Some(uav);
                        t
                    }
                    None => &copy.texture,
                };
                out.texture_ptr = Interface::as_raw(texture) as usize;
                out.texture_ready = !waits;
                out.would_defer = waits;
                if !waits {
                    if d.is_none()
                        && let Some(format) = crate::resource::view_format(r)
                    {
                        d = default_uav_desc(texture, format);
                    }
                    let fits_ok =
                        fits_readonly(texture, d.as_mut().map(|d| &mut d.Format), true);
                    out.would_be_null = !fits_ok;
                }
            } else {
                out.would_defer = waits;
            }
        }
        View::Placed(unordered, resource, desc) => {
            let addr = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            out.address = addr;
            out.would_defer = true;
            if resource[0] == 1 {
                out.view_kind = ViewKind::PlacedBuffer;
                let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                if len > 0
                    && let Some((id, ptr, start)) =
                        lookup_shadow_readonly(addr, len, shadows.as_deref_mut())
                {
                    let exact = lookup_exact_readonly(view, addr, start);
                    let (id, ptr) = exact.unwrap_or((id, ptr));
                    out.shadow_id = id;
                    out.shadow_ptr = ptr;
                }
            } else {
                // Unordered placed views alias the same resource as placed
                // SRVs. Leaving them unresolved made a replaced UAV look
                // unchanged for as long as the record words stayed put.
                out.view_kind = if *unordered {
                    ViewKind::PlacedUnorderedTexture
                } else {
                    ViewKind::PlacedTexture
                };
                if let Some(tex) = lookup_placed_readonly(addr, resource, placed) {
                    out.resource_ptr = tex;
                    let r = tex as crate::object::This;
                    if let Some(copy) = crate::resource::host_made_copy(r) {
                        out.texture_id = copy.id;
                        out.texture_ptr = Interface::as_raw(&copy.texture) as usize;
                        out.texture_ready = !crate::resource::host_waits(r)
                            && copy_ready_readonly(r, &copy);
                    }
                }
            }
        }
    }
    let _ = host;
    out
}

pub(super) fn classify_mismatch(
    entry: &AheadEntry,
    now: &ResolvedIdentity,
    current_kept_raw: usize,
    current_made_key: u64,
    on_lane: bool,
) -> Option<MismatchReason> {
    let then = &entry.resolved;

    // A kept resource replaced or invalidated by a release/recreation.
    if entry.ahead_kept_raw != 0 {
        if now.view_kind == ViewKind::None {
            if current_made_key != 0 || current_kept_raw != 0 {
                return Some(MismatchReason::Other);
            }
            return None;
        }
        let target_ptr = now.target_ptr();
        if ((then.texture_id != 0 && now.texture_id != then.texture_id)
            || (then.shadow_id != 0 && now.shadow_id != then.shadow_id)
            || (target_ptr != 0 && target_ptr != entry.ahead_kept_raw))
            && current_kept_raw != target_ptr
        {
            return Some(MismatchReason::KeptResourceReplaced);
        }
    }

    match then.view_kind {
        ViewKind::PlacedTexture | ViewKind::PlacedUnorderedTexture => {
            if then.resource_ptr != now.resource_ptr {
                // A slot that was never made is filled by the draw. A made
                // key with a null descriptor is not that case: the early
                // return in `mirror` would keep the null.
                if on_lane
                    && then.resource_ptr == 0
                    && entry.ahead_kept_raw == 0
                    && entry.ahead_made_key == 0
                {
                    return None;
                }
                if current_kept_raw == 0 || current_kept_raw != now.texture_ptr {
                    return Some(MismatchReason::ResourceReplaced);
                }
            }
            if !then.texture_ready
                && now.texture_ready
                && (current_kept_raw == 0 || current_kept_raw != now.texture_ptr)
            {
                return Some(MismatchReason::TextureNotReadyThenReadyNow);
            }
            if same_resource_new_pointer(
                then.texture_id,
                now.texture_id,
                then.texture_ptr,
                now.texture_ptr,
                current_kept_raw,
                entry.ahead_kept_raw,
                entry.ahead_made_key,
            ) {
                return Some(MismatchReason::KeptResourceReplaced);
            }
            if (then.texture_id != now.texture_id
                || (entry.ahead_kept_raw != 0 && then.texture_ready != now.texture_ready))
                && (current_kept_raw == 0 || current_kept_raw != now.texture_ptr)
            {
                return Some(MismatchReason::Other);
            }
            None
        }
        kind if kind.is_buffer() => {
            if then.shadow_id != now.shadow_id {
                if on_lane
                    && then.shadow_id == 0
                    && entry.ahead_kept_raw == 0
                    && entry.ahead_made_key == 0
                {
                    return None;
                }
                if entry.ahead_kept_raw != 0 {
                    return Some(MismatchReason::KeptResourceReplaced);
                }
                return Some(MismatchReason::ResourceReplaced);
            }
            if same_resource_new_pointer(
                then.shadow_id,
                now.shadow_id,
                then.shadow_ptr,
                now.shadow_ptr,
                current_kept_raw,
                entry.ahead_kept_raw,
                entry.ahead_made_key,
            ) {
                return Some(MismatchReason::KeptResourceReplaced);
            }
            None
        }
        kind if kind.is_texture() => {
            if !then.texture_ready
                && now.texture_ready
                && (current_kept_raw == 0 || current_kept_raw != now.texture_ptr)
            {
                return Some(MismatchReason::TextureNotReadyThenReadyNow);
            }
            if entry.ahead_null
                && !now.would_be_null
                && (current_kept_raw == 0 || current_kept_raw != now.texture_ptr)
            {
                return Some(MismatchReason::NullThenRealNow);
            }
            if same_resource_new_pointer(
                then.texture_id,
                now.texture_id,
                then.texture_ptr,
                now.texture_ptr,
                current_kept_raw,
                entry.ahead_kept_raw,
                entry.ahead_made_key,
            ) {
                return Some(MismatchReason::KeptResourceReplaced);
            }
            if (!entry.ahead_null && now.would_be_null && current_kept_raw != 0)
                || (then.texture_id != now.texture_id && current_kept_raw != now.texture_ptr)
                || then.would_defer != now.would_defer
                || (then.view_kind != now.view_kind
                    && (current_made_key != 0 || current_kept_raw != 0))
            {
                return Some(MismatchReason::Other);
            }
            None
        }
        _ => {
            if then.view_kind != now.view_kind
                || (!on_lane && entry.ahead_null != now.would_be_null)
            {
                Some(MismatchReason::Other)
            } else {
                None
            }
        }
    }
}

/// Same id, a different COM pointer, and the slot is not already showing
/// that pointer. A made key or a kept resource means the ahead round
/// published a descriptor; a submit-time early return would keep it.
fn same_resource_new_pointer(
    then_id: u64,
    now_id: u64,
    then_ptr: usize,
    now_ptr: usize,
    current_kept_raw: usize,
    ahead_kept_raw: usize,
    ahead_made_key: u64,
) -> bool {
    then_id != 0
        && then_id == now_id
        && then_ptr != 0
        && now_ptr != 0
        && then_ptr != now_ptr
        && current_kept_raw != now_ptr
        && (ahead_kept_raw != 0 || ahead_made_key != 0)
}

fn record_mismatch(
    where_at: &'static str,
    reason: MismatchReason,
    entry: &AheadEntry,
    now: &ResolvedIdentity,
    current_kept_raw: usize,
) {
    let n = STATS.logged.fetch_add(1, Relaxed);
    let kind = entry.resolved.view_kind.label();
    if n < MAX_WARN_LOGS {
        tracing::warn!(
            where_at,
            reason = reason.label(),
            slot = entry.index,
            handle = format_args!("{:#x}", entry.handle),
            kind,
            key = format_args!("{:#x}", entry.resolved.key),
            address = format_args!("{:#x}", entry.resolved.address),
            then_null = entry.ahead_null,
            now_null = now.would_be_null,
            then_res = format_args!("{:#x}", entry.resolved.resource_ptr),
            now_res = format_args!("{:#x}", now.resource_ptr),
            then_tex = entry.resolved.texture_id,
            now_tex = now.texture_id,
            then_ready = entry.resolved.texture_ready,
            now_ready = now.texture_ready,
            then_shadow = entry.resolved.shadow_id,
            now_shadow = now.shadow_id,
            then_kept = format_args!("{:#x}", entry.ahead_kept_raw),
            then_made = format_args!("{:#x}", entry.ahead_made_key),
            slot_kept = format_args!("{current_kept_raw:#x}"),
            "ahead heap mirror mismatch (VICTORY_HEAP_AHEAD_CHECK=1)"
        );
    }
    let mut samples = STATS.samples.lock().unwrap_or_else(|e| e.into_inner());
    if samples.len() < MAX_FRAME_SAMPLES {
        samples.push(format!(
            "{where_at} slot={} handle={:#x} addr={:#x} kind={} key={:#x} ({})",
            entry.index,
            entry.handle,
            entry.resolved.address,
            kind,
            entry.resolved.key,
            reason.label(),
        ));
    }
}

/// Logs the per-frame `VICTORY_HEAP_AHEAD_CHECK=1` summary on the frame line.
pub(crate) fn line(frames: f64) {
    if !enabled() {
        return;
    }
    let f = frames.max(1.0);
    let recorded = STATS.recorded.swap(0, Relaxed) as f64 / f;
    let counted_checked = STATS.counted_checked.swap(0, Relaxed) as f64 / f;
    let lane_checked = STATS.lane_checked.swap(0, Relaxed) as f64 / f;
    let counted: [u64; MismatchReason::COUNT] =
        std::array::from_fn(|i| STATS.counted_mismatches[i].swap(0, Relaxed));
    let lane: [u64; MismatchReason::COUNT] =
        std::array::from_fn(|i| STATS.lane_mismatches[i].swap(0, Relaxed));
    let counted_total: u64 = counted.iter().sum();
    let lane_total: u64 = lane.iter().sum();
    let samples = std::mem::take(&mut *STATS.samples.lock().unwrap_or_else(|e| e.into_inner()));
    let sample_text = if samples.is_empty() {
        String::from("none")
    } else {
        samples.join("; ")
    };
    tracing::info!(
        "heap ahead check (VICTORY_HEAP_AHEAD_CHECK={}) per frame: {recorded:.0} ahead recorded; \
         counted {counted_checked:.0} checked, {:.1} mismatches \
         [re-placed={}, not-ready-then={}, kept-replaced={}, null-then={}, other={}]; \
         lane {lane_checked:.0} checked, {:.1} mismatches \
         [re-placed={}, not-ready-then={}, kept-replaced={}, null-then={}, other={}]; \
         first: {sample_text}",
        stride(),
        counted_total as f64 / f,
        counted[MismatchReason::ResourceReplaced as usize],
        counted[MismatchReason::TextureNotReadyThenReadyNow as usize],
        counted[MismatchReason::KeptResourceReplaced as usize],
        counted[MismatchReason::NullThenRealNow as usize],
        counted[MismatchReason::Other as usize],
        lane_total as f64 / f,
        lane[MismatchReason::ResourceReplaced as usize],
        lane[MismatchReason::TextureNotReadyThenReadyNow as usize],
        lane[MismatchReason::KeptResourceReplaced as usize],
        lane[MismatchReason::NullThenRealNow as usize],
        lane[MismatchReason::Other as usize],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::{RoundKind, with_round_kind};
    use crate::host::host;

    #[test]
    fn ahead_check_is_disabled_by_default() {
        assert_eq!(stride_from(None), 0);
        assert_eq!(stride_from(Some("0")), 0);
        assert_eq!(stride_from(Some("off")), 0);
        assert_eq!(stride_from(Some("1")), 1);
        assert_eq!(stride_from(Some("8")), 8);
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

    fn run_ahead_span(heap: &HostHeap, slots: &mut [[u32; 8]], idx: u32) {
        let handle = slots[idx as usize].as_ptr() as u64;
        let bytes = unsafe { std::slice::from_raw_parts(handle as *const u8, 32) };
        let mut due = Vec::new();
        with_round_kind(RoundKind::Ahead, || {
            heap.mirror_copied_spans::<32>(
                handle as usize,
                bytes,
                std::iter::once((idx, 0, 1)),
                &mut due,
                super::super::MirrorApply::Plain,
                |slot, h, rec| {
                    if let Some(ac) = &heap.ahead_check {
                        ac.record(heap, slot, h, rec);
                    }
                },
            );
        });
    }

    #[test]
    fn ahead_check_reports_none_when_unchanged_and_flags_replacement_and_upload() {
        let Some(heap) = HostHeap::new_for_ahead_check_test(false, 8) else {
            return;
        };
        let ac = heap.ahead_check.as_ref().unwrap();
        let mut records = [[0u32; 8]; 8];

        // Slot 0: unchanged placed buffer with an existing shadow.
        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static BUF_UNCHANGED: Aligned = Aligned([0; 512]);
        let buf_addr0 = BUF_UNCHANGED.0.as_ptr() as u64;
        crate::shadow::register(940, buf_addr0, 512);
        let _s0 = crate::shadow::find(buf_addr0, 512).unwrap();
        make_placed_buf_record(&mut records[0], buf_addr0);
        run_ahead_span(&heap, &mut records, 0);

        let unchanged = ac.check_counted(&heap);
        assert_eq!(unchanged.checked, 1);
        assert_eq!(unchanged.total_mismatches(), 0);
        // Lane use of the unchanged slot also shows no mismatch.
        assert_eq!(ac.check_on_lane(&heap, 0, records[0].as_ptr() as u64), None);

        // Slot 1: placed texture created/placed between ahead round and submit.
        let tex_desc = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let tex_bytes = crate::resource::placed_bytes(&tex_desc).unwrap() as usize;
        let tex_mem1 = Box::leak(vec![0u8; tex_bytes].into_boxed_slice()).as_ptr() as u64;
        make_placed_tex_record(&mut records[1], tex_mem1);
        run_ahead_span(&heap, &mut records, 1);
        let _placed_tex = crate::resource::texture_at(tex_mem1, &tex_desc).unwrap();
        let placed_report = ac.check_counted(&heap);
        assert_eq!(placed_report.count(MismatchReason::ResourceReplaced), 1);

        // Slot 2: placed texture already placed with growth pending (not ready),
        // then uploaded/made ready before submit.
        let tex2_desc = [3, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let tex2_bytes = crate::resource::placed_bytes(&tex2_desc).unwrap() as usize;
        let tex2_mem = Box::leak(vec![0u8; tex2_bytes].into_boxed_slice()).as_ptr() as u64;
        let mut view2_desc = [0u32; 16];
        view2_desc[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
        (view2_desc[10], view2_desc[11]) = (tex2_mem as u32, (tex2_mem >> 32) as u32);
        let View::Shader(tex2_ptr, _) =
            crate::descriptor::host::placed_texture(&View::Placed(false, tex2_desc, view2_desc))
                .expect("placed texture 2")
        else {
            unreachable!()
        };
        let tex2 = tex2_ptr as crate::object::This;
        let _old2 = crate::resource::host_copy(tex2).unwrap();
        crate::resource::want_level(tex2, 0);
        let growth2 = crate::resource::host_copy(tex2).unwrap();
        assert!(growth2.growth_pending());
        crate::descriptor::record(
            records[2].as_mut_ptr() as u64,
            View::Placed(false, tex2_desc, view2_desc),
        );
        run_ahead_span(&heap, &mut records, 2);
        let _ = growth2.upload_visibility.complete();
        let upload_report = ac.check_counted(&heap);
        assert_eq!(
            upload_report.count(MismatchReason::TextureNotReadyThenReadyNow),
            1
        );

        // Slot 3: buffer shadow re-placed between ahead mirror and submit.
        static BUF_REPLACED: Aligned = Aligned([0; 512]);
        let buf_addr3 = BUF_REPLACED.0.as_ptr() as u64;
        crate::shadow::register(941, buf_addr3, 512);
        let s3_old = crate::shadow::find(buf_addr3, 512).unwrap();
        make_placed_buf_record(&mut records[3], buf_addr3);
        run_ahead_span(&heap, &mut records, 3);
        crate::shadow::unregister(941, buf_addr3);
        drop(s3_old);
        crate::shadow::register(942, buf_addr3, 512);
        let _s3_new = crate::shadow::find(buf_addr3, 512).unwrap();
        let buf_report = ac.check_counted(&heap);
        assert_eq!(buf_report.count(MismatchReason::ResourceReplaced), 1);

        // Slot 4: View::Shader texture made ready before submit.
        let tex4_mem = Box::leak(vec![0u8; tex_bytes].into_boxed_slice()).as_ptr() as u64;
        let tex4 = crate::resource::texture_at(tex4_mem, &tex_desc).unwrap();
        crate::descriptor::record(records[4].as_mut_ptr() as u64, View::Shader(tex4 as usize, None));
        run_ahead_span(&heap, &mut records, 4);
        let copy4 = crate::resource::host_copy(tex4).unwrap();
        let _ = copy4.upload_visibility.complete();
        let ready_report = ac.check_counted(&heap);
        assert_eq!(
            ready_report.count(MismatchReason::TextureNotReadyThenReadyNow),
            1
        );

        // Slot 5: View::Shader with kept host resource replaced between ahead mirror and submit.
        let tex5_desc = [3, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let tex5_bytes = crate::resource::placed_bytes(&tex5_desc).unwrap() as usize;
        let tex5_mem = Box::leak(vec![0u8; tex5_bytes].into_boxed_slice()).as_ptr() as u64;
        let mut view5_desc = [0u32; 16];
        view5_desc[..6].copy_from_slice(&[98, 4, 5768, 0, 2, 7]);
        (view5_desc[10], view5_desc[11]) = (tex5_mem as u32, (tex5_mem >> 32) as u32);
        let placed5 = crate::descriptor::host::placed_texture(&View::Placed(false, tex5_desc, view5_desc))
            .expect("placed texture");
        let View::Shader(tex5, _) = placed5 else { unreachable!() };
        let tex5_ptr = tex5 as crate::object::This;
        let old5 = crate::resource::host_copy(tex5_ptr).unwrap();
        let _ = old5.upload_visibility.complete();
        crate::descriptor::record(records[5].as_mut_ptr() as u64, View::Shader(tex5, None));
        run_ahead_span(&heap, &mut records, 5);
        assert_eq!(heap.shows(5, &old5.texture), Some(true));
        // Replace the host copy (growth) without updating slot 5 yet.
        crate::resource::want_level(tex5_ptr, 0);
        let new5 = crate::resource::host_copy(tex5_ptr).unwrap();
        let _ = new5.upload_visibility.complete();
        let kept_report = ac.check_counted(&heap);
        assert_eq!(kept_report.count(MismatchReason::KeptResourceReplaced), 1);

        // Slot 6: lane use catches a texture made ready after an ahead mirror
        // when no counted round ran in between.
        let tex6_mem = Box::leak(vec![0u8; tex_bytes].into_boxed_slice()).as_ptr() as u64;
        let tex6 = crate::resource::texture_at(tex6_mem, &tex_desc).unwrap();
        crate::descriptor::record(records[6].as_mut_ptr() as u64, View::Shader(tex6 as usize, None));
        run_ahead_span(&heap, &mut records, 6);
        let copy6 = crate::resource::host_copy(tex6).unwrap();
        let _ = copy6.upload_visibility.complete();
        assert_eq!(
            ac.check_on_lane(&heap, 6, records[6].as_ptr() as u64),
            Some(MismatchReason::TextureNotReadyThenReadyNow)
        );
        // Second check on the same slot is cleared after lane consumption.
        assert_eq!(ac.check_on_lane(&heap, 6, records[6].as_ptr() as u64), None);

        crate::shadow::unregister(940, buf_addr0);
        crate::shadow::unregister(942, buf_addr3);
        let _ = host();
    }
}
