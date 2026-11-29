//! Clamps of many indirect executions in one pass: the arguments of every
//! single-record indirect execution between two points where buffers may be
//! written are bounded together, at the first of them.
//!
//! Because later executions in the batch are not known when the pass is
//! recorded, the pass reads its jobs from a table in upload memory that the
//! CPU keeps filling while recording the list. Threads past the final count do
//! nothing. Repeated reads of the same record share one clamped slot and
//! charge the list's budget once per execution.

use windows::Win32::Graphics::Direct3D12::*;

use super::{Clamp, record_dispatches, record_transitions, record_uav_barriers, uav_barrier};
use crate::host::transition;

/// Maximum jobs in one batched clamp pass.
pub(crate) const JOBS: u32 = 256;
/// Byte size of the upload-memory job table: 16-byte header + `JOBS` 16-byte entries.
pub(crate) const TABLE: u64 = 16 + 16 * JOBS as u64;
/// Byte stride of each clamped record slot in the batch scratch buffer.
pub(crate) const SLOT: u32 = 32;
// A dispatch in parts ([`Table::place_parts`]) fills its slot with them.
const _: () = assert!(super::SPLIT as u64 * super::PART_BYTES <= SLOT as u64);
/// Maximum distinct source buffers bound to one batched clamp pass.
pub(crate) const SOURCES: usize = 4;
/// Maximum execution multiplier packed into one job entry so `cost * times`
/// never overflows 32 bits (`31 * 2^26 < 2^31`).
pub(crate) const TIMES: u32 = 31;

pub(crate) const SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), UAV(u0), UAV(u1)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
// Word 0: active job count (12 bytes padding), then per job:
//   x: source (bits 0..1) | kind (4..7) | words (8..11) | in parts (12)
//      | times (16..31)
//   y: byte offset in source
//   z: byte offset in dst_args
//   w: reserved (0)
ByteAddressBuffer jobs : register(t4);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
static const uint GROUPS = 1u << 20;
// A dispatch in parts (bit 12 of its job): its groups in x go into SPLIT
// records of at most 65,535 each, 12 bytes apart, as the per-record
// clamp writes them in parts.
static const uint SPLIT = 2;
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint largest_asked;
groupshared uint all_asked;
uint load(uint source, uint at) {
    if (source == 0) return src0.Load(at);
    if (source == 1) return src1.Load(at);
    if (source == 2) return src2.Load(at);
    return src3.Load(at);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint count = jobs.Load(0);
    bool active = id.x < count;
    uint4 job = uint4(0, 0, 0, 0);
    uint record[5] = {0, 0, 0, 0, 0};
    uint cost = 0;
    uint asked = 0;
    uint kind = 0;
    uint words = 0;
    uint times = 1;
    bool parts = false;
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
    }
    // Identical bounds to the per-record clamp shader (`super::SOURCE`).
    if (active) {
        job = jobs.Load4(16 + id.x * 16);
        kind = (job.x >> 4) & 15;
        words = min((job.x >> 8) & 15, 5);
        times = max(job.x >> 16, 1u);
        parts = kind == 2 && (job.x & 0x1000u) != 0;
        for (uint w = 0; w < words; w++) {
            record[w] = load(job.x & 3, job.y + w * 4);
        }
        if (kind <= 1) {
            record[0] = min(record[0], 1u << 24);
            record[1] = min(record[1], (1u << 26) / max(record[0], 1u));
            cost = record[0] * record[1];
        } else if (kind == 2) {
            if (record[0] <= (1u << 24) && record[1] <= 64u && record[2] <= 64u) {
                uint noted;
                budget.InterlockedMax(12, record[0], noted);
                if (record[0] > 65535u) {
                    budget.InterlockedAdd(16, times, noted);
                }
            }
            uint3 g = min(uint3(record[0], record[1], record[2]), uint3(65535u, 65535u, 65535u));
            if (parts && g.y <= 1u && g.z <= 1u && record[0] <= SPLIT * 65535u) {
                g.x = record[0];
            }
            if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
                g = uint3(0, 0, 0);
            }
            cost = g.x * g.y * g.z * 64u;
            record[0] = g.x;
            record[1] = g.y;
            record[2] = g.z;
        } else {
            asked = record[0];
            record[0] = min(record[0], 65535u);
            record[1] = min(record[1], 1u);
            record[2] = min(record[2], 1u);
            cost = record[0] * record[1] * record[2] * 128u;
        }
        cost *= times;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind > 2) {
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24) * times, was);
    }
    uint first = id.x - gi;
    uint n = count > first ? min(64u, count - first) : 0u;
    if (gi == 0 && n > 0) {
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = before;
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && next < BUDGET) {
                    next = (BUDGET - next <= c) ? BUDGET : (next + c);
                }
            }
            if (next == before) break;
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        uint at = before;
        for (uint k = 0; k < n; k++) {
            uint c = costs[k];
            uint fit = 1;
            if (c > 0) {
                fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                at = (at >= BUDGET || BUDGET - at <= c) ? BUDGET : (at + c);
            }
            fits[k] = fit;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0 && (all_asked > 0 || largest_asked > 0)) {
        uint was;
        budget.InterlockedMax(4, largest_asked, was);
        if (all_asked > 0) {
            budget.InterlockedAdd(8, all_asked, was);
        }
    }
    if (!active) {
        return;
    }
    if (fits[gi] == 0) {
        record[0] = 0;
        record[1] = 0;
        if (kind > 1) {
            record[2] = 0;
        }
    }
    if (parts) {
        for (uint part = 0; part < SPLIT; part++) {
            uint before = part * 65535u;
            uint x = record[0] > before ? min(record[0] - before, 65535u) : 0u;
            dst_args.Store3(job.z + part * 12u, uint3(x, record[1], record[2]));
        }
        return;
    }
    for (uint s = 0; s < words; s++) {
        dst_args.Store(job.z + s * 4, record[s]);
    }
}
"#;

/// Number of 32-bit words in a record of `kind` (PC indirect argument numbering).
pub(crate) fn words(kind: u32) -> Option<u32> {
    super::min_stride(kind).map(|bytes| bytes / 4)
}

/// Validates whether a record of `kind` at `offset` fits 32-bit `ByteAddressBuffer`
/// addressing with 4-byte alignment.
pub(crate) fn valid_offset(offset: u64, kind: u32) -> Option<u32> {
    let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
    offset.checked_add(words(kind)? * 4)?;
    Some(offset)
}

/// A job's bit for one dispatch in parts ([`Table::place_parts`]).
pub(crate) const PARTS: u32 = 1 << 12;
/// The key bit that keeps a record in parts apart from the same record whole.
const PARTS_KEY: u32 = 1 << 8;
/// The PC numbering's dispatch.
const DISPATCH: u32 = 2;

/// Packs a job's first word `(source, kind, words, times)`.
pub(crate) fn job(source: u32, kind: u32, times: u32) -> u32 {
    source | (kind << 4) | (words(kind).unwrap_or(0) << 8) | (times << 16)
}

/// Upload-memory job table filled by the CPU while recording a command list.
#[derive(Default)]
pub(crate) struct Table {
    at: usize,
    base: u32,
    sources: [u64; SOURCES],
    times: Vec<u32>,
    known: std::collections::HashMap<(u32, u32, u32), u32>,
}

impl Table {
    /// Initializes an empty job table at `at`.
    ///
    /// # Safety
    /// `at` must point to [`TABLE`] bytes of mapped upload memory, 4-byte aligned,
    /// remaining valid until the command list finishes executing on the GPU.
    pub(crate) unsafe fn new(at: *mut u8, base: u32, sources: [u64; SOURCES]) -> Table {
        // SAFETY: caller guarantees `at` is valid mapped upload memory.
        unsafe { at.cast::<u32>().write_volatile(0) };
        Table {
            at: at as usize,
            base,
            sources,
            ..Table::default()
        }
    }

    /// Returns the scratch-buffer byte offset for the clamped record of `kind`
    /// at `offset` in source copy `id`, inserting or reusing a job entry.
    pub(crate) fn place(&mut self, id: u64, offset: u64, kind: u32) -> Option<u64> {
        self.place_as(id, offset, kind, false)
    }

    /// [`Table::place`] for one dispatch in parts: its slot holds
    /// [`super::SPLIT`] records [`super::PART_BYTES`] apart, as
    /// [`super::bound_split`] writes them.
    pub(crate) fn place_parts(&mut self, id: u64, offset: u64) -> Option<u64> {
        self.place_as(id, offset, DISPATCH, true)
    }

    fn place_as(&mut self, id: u64, offset: u64, kind: u32, in_parts: bool) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = valid_offset(offset, kind)?;
        let key = (source, offset, kind | if in_parts { PARTS_KEY } else { 0 });
        let parts = if in_parts { PARTS } else { 0 };
        let table = self.at as *mut u32;
        let place = |i: u32| u64::from(self.base + i * SLOT);
        if let Some(&i) = self.known.get(&key)
            && self.times[i as usize] < TIMES
        {
            self.times[i as usize] += 1;
            // SAFETY: job `i` was already written within `JOBS`.
            unsafe {
                table
                    .add(4 + 4 * i as usize)
                    .write_volatile(job(source, kind, self.times[i as usize]) | parts);
            }
            return Some(place(i));
        }
        let i = self.times.len() as u32;
        if i == JOBS {
            return None;
        }
        self.times.push(1);
        self.known.insert(key, i);
        // SAFETY: `i < JOBS`, so `4 + 4 * i + 3` is within `TABLE`.
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1) | parts);
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(self.base + i * SLOT);
            to.add(3).write_volatile(0);
            table.write_volatile(i + 1);
        }
        Some(place(i))
    }
}

/// Records one batched clamp dispatch over `jobs` into `dst`, transitioning
/// `dst` from `before` to `INDIRECT_ARGUMENT`.
pub(super) fn record(
    c: &Clamp,
    rec: Option<&crate::host::rec::Rec>,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
) {
    #[cfg(feature = "diagnostics")]
    let waits = crate::copystat::barrier_test() & 2 == 0;
    #[cfg(not(feature = "diagnostics"))]
    let waits = true;
    let first = [
        uav_barrier(),
        transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    ];
    let after = transition(
        dst,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    let skip = usize::from(!waits);
    record_dispatches(1, true);
    if waits {
        record_uav_barriers(1);
    }
    record_transitions(2);
    let barrier = |b: &[D3D12_RESOURCE_BARRIER]| unsafe {
        if let Some(rec) = rec {
            rec.barriers(b);
        } else {
            l.ResourceBarrier(b);
        }
    };
    // SAFETY: an open list; our root signature and pipeline; live source,
    // table, scratch destination, and budget buffers.
    unsafe {
        barrier(&first[skip..]);
        let l = rec.map_or(l, |r| &**r);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget);
        l.Dispatch(JOBS.div_ceil(64), 1, 1);
    }
    barrier(&[after]);
}
