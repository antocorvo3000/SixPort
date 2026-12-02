//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler; a 5.1
//! shader with its root signature inside), leaving the title's argument and
//! count buffers untouched.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! shortcut: the bounds (2^24 vertices, 2^26 vertex instances, 65,535
//! groups per dimension and 2^20 per dispatch, one-dimensional mesh
//! dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use crate::host::card_clock::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{BUFFER_READ, HostList, host, transition};

pub(crate) mod batch;

/// Per-frame counts of indirect argument clamps and their barriers:
/// `[total_dispatches, batched_dispatches, uav_barriers, state_transitions,
/// dispatches clamped in parts alone, dispatches in parts placed in batches]`.
static CLAMP_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A dispatch in parts was clamped alone ([`bound_split`]) or placed in a
/// batch (`VICTORY_INDIRECT_PARTS_BATCH=1`).
pub(crate) fn record_parts(batched: bool) {
    CLAMP_COUNTS[if batched { 5 } else { 4 }].fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_dispatches(n: u64, batched: bool) {
    CLAMP_COUNTS[0].fetch_add(n, Ordering::Relaxed);
    if batched {
        CLAMP_COUNTS[1].fetch_add(n, Ordering::Relaxed);
    }
}

pub(crate) fn record_uav_barriers(n: u64) {
    CLAMP_COUNTS[2].fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn record_transitions(n: u64) {
    CLAMP_COUNTS[3].fetch_add(n, Ordering::Relaxed);
}

/// Returns and zeroes [`CLAMP_COUNTS`].
pub(crate) fn take_clamp_counts() -> [u64; 6] {
    [0, 1, 2, 3, 4, 5].map(|i| CLAMP_COUNTS[i].swap(0, Ordering::Relaxed))
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 1: the records are a
    // window clamped ahead of their draws: one that asks for more than can
    // run is left empty and costs nothing. Bit 2: one dispatch, written as
    // SPLIT records of at most 65,535 groups in x each.
    uint has_count;
    uint count_offset;
};
ByteAddressBuffer src_args : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWByteAddressBuffer dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
static const uint SPLIT = 2;
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint eff_count = records;
    bool ahead = (has_count & 2u) != 0;
    bool split = (has_count & 4u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf.Load(count_offset));
    }
    if (id.x >= eff_count) return;
    uint src_at = args_offset + id.x * stride;
    uint dst_at = id.x * stride;
    uint cost;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    if (kind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 asked = src_args.Load2(src_at);
        if (ahead && (asked.x > (1u << 24) || asked.y > (1u << 24))) {
            asked = uint2(0, 0);
        }
        uint count = min(asked.x, 1u << 24);
        uint instances = min(asked.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (kind == 2) {
        uint3 asked = src_args.Load3(src_at);
        // Diagnostics, in the budget buffer's words after the mesh ones:
        // the largest x a compute record asked for, and the records that
        // asked for more groups in x than one dispatch runs (they are cut
        // to 65,535 below unless they run in parts). Not the
        // garbage of a slot nothing wrote.
        if (asked.x <= (1u << 24) && asked.y <= 64u && asked.z <= 64u) {
            uint noted;
            budget.InterlockedMax(12, asked.x, noted);
            if (asked.x > 65535u) {
                budget.InterlockedAdd(16, 1u, noted);
            }
        }
        uint3 g = min(asked, uint3(65535u, 65535u, 65535u));
        // In parts: one dimension, and not the garbage of an argument
        // nothing wrote.
        if (split && g.y <= 1u && g.z <= 1u && asked.x <= SPLIT * 65535u) {
            g.x = asked.x;
        }
        // x * y fits 32 bits; the whole count may not.
        if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = src_args.Load3(src_at);
        // Ahead of its draw, a record over the most a dispatch runs is a
        // slot the title has not filled (the title leaves all
        // ones there): empty, and not counted below either.
        if (ahead && g.x > 65535u) {
            g = uint3(0, 0, 0);
        }
        // Diagnostics, in the budget buffer's next words: the largest
        // group count a mesh record asked for, and the groups asked in all.
        uint was;
        budget.InterlockedMax(4, g.x, was);
        budget.InterlockedAdd(8, min(g.x, 1u << 24), was);
        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
    bool over = false;
    if (cost > 0) {
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = (BUDGET - before <= cost) ? BUDGET : (before + cost);
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        over = before >= BUDGET || BUDGET - before < cost;
    }
    if (kind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args.Store2(dst_at, draw_counts);
        for (uint off = 8; off < stride; off += 4) {
            dst_args.Store(dst_at + off, src_args.Load(src_at + off));
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if (split) {
            for (uint part = 0; part < SPLIT; part++) {
                uint before = part * 65535u;
                uint x = groups.x > before ? min(groups.x - before, 65535u) : 0u;
                dst_args.Store3(dst_at + part * 12u, uint3(x, groups.yz));
            }
            return;
        }
        dst_args.Store3(dst_at, groups);
        for (uint off = 12; off < stride; off += 4) {
            dst_args.Store(dst_at + off, src_args.Load(src_at + off));
        }
    }
}
"#;

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

fn make() -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_for(device)
}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    make_from(device, SOURCE)
}

fn make_from(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("argument clamp: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso })
    }
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

/// Validates record alignment and returns the scratch byte size `stride * records`.
fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| !off.is_multiple_of(4)) {
        return None;
    }
    let bytes = u64::from(stride).checked_mul(u64::from(records))?;
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

/// Records, in `list`, the non-destructive clamp of up to `records` records of
/// `kind` (PC argument numbering) `stride` bytes apart from `src` (and bounded
/// by the 32-bit count in `count` when given) into a device-local scratch
/// buffer, leaving that scratch buffer in `INDIRECT_ARGUMENT` at offset `0`.
/// Replaces the list's compute root signature and pipeline (callers bind
/// theirs after). `None` if the clamp or alignment is not available.
pub(crate) fn bound(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> Option<ID3D12Resource> {
    let bytes = validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    let (c, budget, dst) = (clamp()?, list.budget()?, list.indirect_scratch(bytes)?);
    clamp_into(list, c, dst, budget, src, count, spec, 0)
}

/// [`bound`] for a window of records clamped ahead of the draws that will
/// read them (`crate::draw`'s windows; no count buffer). The records past
/// the ones the title filled are whatever the buffer holds, and each
/// record clamped charges the list's budget when it is clamped: a slot of
/// all ones, clamped to the most a mesh dispatch runs (65,535 groups),
/// charged a sixteenth of the budget, so sixteen of them emptied every
/// draw of the list after them (run 93: "the largest group count asked for
/// 4294967295", 43 to 153 such records a frame). Here a record that asks
/// for more than can run is left empty and charges nothing; a record
/// clamped alone is clamped and charged as before.
pub(crate) fn bound_ahead(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    spec: (u32, u32, u32),
) -> Option<ID3D12Resource> {
    let bytes = validate_layout(spec, src.1, None)?;
    let (c, budget, dst) = (clamp()?, list.budget()?, list.indirect_scratch(bytes)?);
    clamp_into(list, c, dst, budget, src, None, spec, AHEAD)
}

/// The parts [`bound_split`] makes of a dispatch, the most groups of each,
/// and the bytes between them.
pub(crate) const SPLIT: u32 = 2;
pub(crate) const PART: u32 = 65_535;
pub(crate) const PART_BYTES: u64 = 12;

/// [`bound`] for one dispatch that a program with a group base runs
/// (`victory_shader::emit::USER_GROUP_BASE`): [`SPLIT`] records follow each
/// other in the scratch buffer, of which the first has the first [`PART`]
/// groups in x and the next the ones after (empty if there are none). The
/// console runs 115,200 groups in one dispatch (the title's final
/// gather of indirect light: 8 for each 16x16 tile of 2560x1440); clamped
/// to what the host runs, the tiles at the bottom of the screen kept what
/// they showed before.
pub(crate) fn bound_split(list: &HostList, src: (&ID3D12Resource, u64)) -> Option<ID3D12Resource> {
    let spec = (2, 12, 1);
    validate_layout(spec, src.1, None)?;
    let (c, budget) = (clamp()?, list.budget()?);
    let dst = list.indirect_scratch(u64::from(SPLIT) * PART_BYTES)?;
    record_parts(false);
    clamp_into(list, c, dst, budget, src, None, spec, IN_PARTS)
}

/// Keep the private clamp scratch readable until the next clamp or list close.
pub(crate) fn carry_scratch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::barriers::lean_or("VICTORY_INDIRECT_SCRATCH_STAY"))
}

#[allow(clippy::too_many_arguments)]
fn clamp_into(
    list: &HostList,
    c: &Clamp,
    dst: ID3D12Resource,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    how: u32,
) -> Option<ID3D12Resource> {
    sources_read(list, src, count);
    let carry = carry_scratch();
    let before = if carry { list.indirect_scratch_state(&dst) } else { D3D12_RESOURCE_STATE_COMMON };
    let recorded = list.clock_span(crate::host::card_clock::Kind::Indirect, || {
        record_clamp_from(c, Some(&list.list), &list.list, (&dst, before), budget, src, count, spec, how)
    });
    if recorded {
        #[cfg(feature = "diagnostics")]
        let waits = crate::copystat::barrier_test() & 2 == 0;
        #[cfg(not(feature = "diagnostics"))]
        let waits = true;
        if waits {
            list.clear_uav_write_keys(&[], true);
        }
        if carry {
            list.indirect_scratch_readable(&dst);
        }
    }
    recorded.then_some(dst)
}

/// Bits of the clamp's `has_count`.
const AHEAD: u32 = 2;
const IN_PARTS: u32 = 4;

/// The clamp is a command of its own that reads the title's arguments and
/// count from their host copies (upstream VIctory #334's state tracking).
fn sources_read(list: &HostList, src: (&ID3D12Resource, u64), count: Option<(&ID3D12Resource, u64)>) {
    list.begin_command();
    list.buffer_state(src.0, BUFFER_READ);
    if let Some((c, _)) = count {
        list.buffer_state(c, BUFFER_READ);
    }
}

#[cfg(test)]
fn record_clamp(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst: &ID3D12Resource,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> bool {
    record_clamp_as(c, l, dst, budget, src, count, spec, 0)
}

/// [`record_clamp`]; `how`: [`AHEAD`], the records are a window clamped
/// ahead of their draws ([`bound_ahead`]); [`IN_PARTS`], one dispatch in
/// parts ([`bound_split`]).
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn record_clamp_as(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst: &ID3D12Resource,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    how: u32,
) -> bool {
    record_clamp_from(c, None, l, (dst, D3D12_RESOURCE_STATE_COMMON), budget, src, count, spec, how)
}

#[allow(clippy::too_many_arguments)]
fn record_clamp_from(
    c: &Clamp,
    rec: Option<&crate::host::rec::Rec>,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    how: u32,
) -> bool {
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        return false;
    };
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress()) };
    if !src_base.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else {
                return false;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        return false;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let constants = [kind, stride, records, args_offset, has_count | how, count_offset];
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` are
    // in `GENERIC_READ` (`sources_read`, host lists) while `dst`
    // transitions from its tracked state to UAV and then INDIRECT_ARGUMENT.
    // Diagnostics: counted; `VICTORY_BARRIER_TEST=indirect` leaves the two
    // waits for every earlier shader write out (the state changes stay).
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    #[cfg(feature = "diagnostics")]
    let waits = crate::copystat::barrier_test() & 2 == 0;
    #[cfg(not(feature = "diagnostics"))]
    let waits = true;
    let first = [
        uav_barrier(),
        transition(
            dst,
            before,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
    ];
    let second = [
        uav_barrier(),
        transition(
            dst,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];
    let skip = usize::from(!waits);
    if records > 0 {
        record_dispatches(1, false);
    }
    if waits {
        record_uav_barriers(2);
    }
    record_transitions(2);
    let barrier = |b: &[D3D12_RESOURCE_BARRIER]| unsafe {
        if let Some(rec) = rec {
            rec.barriers(b);
        } else {
            l.ResourceBarrier(b);
        }
    };
    // Earlier shader writes (the title's argument and count passes) first.
    barrier(&first[skip..]);
    if records > 0 {
        let l = rec.map_or(l, |r| &**r);
        unsafe {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.SetComputeRootUnorderedAccessView(4, budget);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
    }
    barrier(&second[skip..]);
    true
}

/// The batched clamp's pipeline ([`batch`]).
fn batch_clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| {
            let made = host()
                .ok_or_else(windows::core::Error::empty)
                .and_then(|h| make_from(&h.device, batch::SOURCE));
            match made {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "no batched argument clamp: records are clamped as before");
                    None
                }
            }
        })
        .as_ref()
}

/// Opens a batch in `list` ([`batch`]): records one clamp pass that reads
/// `source` and up to `batch::SOURCES - 1` `recent` host copies, returning the
/// job table to populate for subsequent indirect commands and the batch scratch
/// buffer (left in `INDIRECT_ARGUMENT`).
pub(crate) fn open_batch(
    list: &HostList,
    source: (u64, &ID3D12Resource),
    recent: &[(u64, ID3D12Resource)],
) -> Option<(batch::Table, ID3D12Resource)> {
    let gpu = |b: &ID3D12Resource| {
        // SAFETY: a live D3D12 buffer resource.
        Some(unsafe { b.GetGPUVirtualAddress() }).filter(|at| at.is_multiple_of(4))
    };
    let primary_gpu = gpu(source.1)?;
    let c = batch_clamp()?;
    let budget = list.budget()?;
    let (jobs, at) = list.scratch(batch::TABLE)?;
    let (dst, base, before) = list.batch_place()?;
    list.begin_command();
    list.buffer_state(source.1, BUFFER_READ);
    list.keep(source.1);
    let mut ids = [0u64; batch::SOURCES];
    let mut sources = [primary_gpu; batch::SOURCES];
    ids[0] = source.0;
    let others = recent
        .iter()
        .filter(|r| r.0 != source.0)
        .take(batch::SOURCES - 1);
    for (i, (id, buffer)) in others.enumerate() {
        if let Some(addr) = gpu(buffer) {
            list.buffer_state(buffer, BUFFER_READ);
            list.keep(buffer);
            (ids[i + 1], sources[i + 1]) = (*id, addr);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    list.clock_span(crate::host::card_clock::Kind::Indirect, || {
        batch::record(c, Some(&list.list), &list.list, (&dst, before), budget, sources, jobs);
        true
    });
    #[cfg(feature = "diagnostics")]
    let waits = crate::copystat::barrier_test() & 2 == 0;
    #[cfg(not(feature = "diagnostics"))]
    let waits = true;
    if waits {
        list.clear_uav_write_keys(&[], true);
    }
    // SAFETY: `at` is `batch::TABLE` bytes of mapped upload memory owned by
    // `list` until reset.
    Some((unsafe { batch::Table::new(at, base, ids) }, dst))
}

/// After indirect execution (or if preparation failed after [`bound`]):
/// returns the scratch buffer to the common state for the next call.
pub(crate) fn done(list: &HostList, scratch: &ID3D12Resource) {
    if !carry_scratch() {
        list.flush_pass();
        if list.profile_sample() != 0 {
            list.profile_operation(Command::BarrierGroup, || {
                done_on(&list.list, scratch);
            });
        } else {
            record_transitions(1);
            // SAFETY: an open list and a live scratch buffer in INDIRECT_ARGUMENT.
            unsafe {
                list.barriers(&[transition(
                    scratch,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COMMON,
                )])
            };
        }
    }
}

pub(crate) fn record_done_transition() {
    record_transitions(1);
}

pub(crate) fn done_on(list: &ID3D12GraphicsCommandList, scratch: &ID3D12Resource) {
    record_transitions(1);
    // SAFETY: an open list and a live scratch buffer in INDIRECT_ARGUMENT.
    unsafe {
        list.ResourceBarrier(&[transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        )])
    };
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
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

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    const WORKER_CS: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer hits : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint prev;
    hits.InterlockedAdd(0, 1, prev);
}
"#;

    struct WarpHarness {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        clamp: Clamp,
        worker: Clamp,
    }

    impl WarpHarness {
        fn new() -> Option<Self> {
            // SAFETY: plain DXGI WARP query and D3D12 test harness setup.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                    return None;
                }
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                let clamp = make_for(&device).expect("clamp shader must compile on WARP");
                let worker = compile_cs(&device, WORKER_CS).expect("worker shader must compile");
                Some(Self {
                    device,
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    clamp,
                    worker,
                })
            }
        }

        /// CPU-mapped L0 write-back buffer matching `Shadow`'s heap type.
        fn shared_buffer(&self, size: u64) -> (ID3D12Resource, *mut u8, u64) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(4),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            let mut data = std::ptr::null_mut();
            // SAFETY: plain buffer creation and persistent CPU mapping.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
                let buffer = buffer.unwrap();
                buffer.Map(0, None, Some(&mut data)).unwrap();
                let gpu = buffer.GetGPUVirtualAddress();
                (buffer, data.cast(), gpu)
            }
        }

        /// Device-local `DEFAULT`-heap UAV scratch buffer.
        fn default_uav(&self, size: u64) -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(64 << 10),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain device-local buffer creation.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
            }
            buffer.unwrap()
        }

        fn signature(&self, kind: u32, stride: u32) -> ID3D12CommandSignature {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: valid single-argument command signature description.
            unsafe {
                self.device
                    .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                    .unwrap();
            }
            sig.unwrap()
        }

        fn submit_and_wait(&mut self) {
            self.submitted += 1;
            // SAFETY: closing, executing, waiting on fence, and resetting our list.
            unsafe {
                self.list.Close().unwrap();
                let cmd: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(cmd)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence
                    .SetEventOnCompletion(self.submitted, self.event)
                    .unwrap();
                WaitForSingleObject(self.event, INFINITE);
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }
    }

    fn compile_cs(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: source and entry names outlive `D3DCompile`.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("worker"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(Clamp { root, pso })
        }
    }

    /// The compare of copies in the card's memory (`crate::host`), on the
    /// software adapter. Told 1 it flags the pieces whose bytes are not
    /// what was hashed last and leaves the hashes: a piece a shader changed
    /// and a later one changed back then looks untouched, which is right
    /// only if the piece was fetched after both. Told 2 (submissions sent
    /// ahead with the relay, whose pieces are fetched flight by flight) it
    /// stores the hash it made: each compare flags what changed since the
    /// compare before it, also a change back.
    #[test]
    fn warp_card_compare_stores_the_hash_it_made_when_told() {
        card_compare_checks(&crate::host::card_compare_source(false));
    }

    /// The same with eight loads in flight per lane (`VICTORY_CARD_HASH_WIDE`).
    #[test]
    fn warp_card_compare_wide_stores_the_hash_it_made_when_told() {
        card_compare_checks(&crate::host::card_compare_source(true));
    }

    /// The wide loop changes the shader.
    #[test]
    fn card_compare_wide_source_differs() {
        assert_ne!(crate::host::card_compare_source(true), crate::host::card_compare_source(false));
        assert_eq!(crate::host::card_compare_source(false), crate::host::CARD_COMPARE);
    }

    /// Both loops make the same hashes, also of pieces cut by a copy that
    /// starts inside its first piece and ends inside its last
    /// (`VICTORY_CARD_HASH_WIDE` changes no stored hash).
    #[test]
    fn warp_card_compare_wide_makes_the_same_hashes() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let narrow = compile_cs(&warp.device, &crate::host::card_compare_source(false)).expect("narrow compare compiles");
        let wide = compile_cs(&warp.device, &crate::host::card_compare_source(true)).expect("wide compare compiles");
        const PIECE: usize = 64 << 10;
        const PIECES: u32 = 4;
        let size = PIECE * PIECES as usize;
        let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
        let (_differs, _, differs_gpu) = warp.shared_buffer(64);
        let content: Vec<u8> = (0..size).map(|i| ((i * 2654435761usize) >> 13) as u8).collect();
        // SAFETY: the mapping holds `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size) };
        for (skew, cut) in [(0u32, size as u32), (4096 + 48, size as u32 - 4096 - 48 - 4000), (32_784, 3 * PIECE as u32 - 32_784 + 100)] {
            let mut made = Vec::new();
            for shader in [&narrow, &wide] {
                let (_hashes, hashes_ptr, hashes_gpu) = warp.shared_buffer(16 * u64::from(PIECES));
                // SAFETY: our open list, live buffers, the compare's own
                // root signature.
                unsafe {
                    warp.list.SetComputeRootSignature(&shader.root);
                    warp.list.SetPipelineState(&shader.pso);
                    let constants = [0u32, skew, cut, PIECES, 0, 0];
                    warp.list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                    warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                    warp.list.Dispatch(PIECES, 1, 1);
                }
                warp.submit_and_wait();
                // SAFETY: the mapping holds the hashes.
                made.push(unsafe { std::slice::from_raw_parts(hashes_ptr, 16 * PIECES as usize) }.to_vec());
            }
            assert_eq!(made[0], made[1], "skew {skew} size {cut}");
            assert!(made[0].iter().any(|&b| b != 0));
        }
    }

    fn card_compare_checks(source: &str) {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let compare = compile_cs(&warp.device, source).expect("the card compare must compile on WARP");
        const PIECE: usize = 64 << 10;
        const PIECES: u32 = 3;
        let size = PIECE * PIECES as usize;
        let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
        let (_hashes, _, hashes_gpu) = warp.shared_buffer(16 * u64::from(PIECES));
        let (_differs, differs_ptr, differs_gpu) = warp.shared_buffer(64);
        let content: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
        // SAFETY: the mapping holds `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size) };
        // One pass over the three pieces; what it left in `differs` (7s
        // where it stored nothing).
        let run = |warp: &mut WarpHarness, mode: u32| -> [u32; 3] {
            // SAFETY: our open list, live buffers, the compare's own root
            // signature; the mappings hold what is read and written.
            unsafe {
                for piece in 0..PIECES as usize {
                    differs_ptr.cast::<u32>().add(piece).write_volatile(7);
                }
                warp.list.SetComputeRootSignature(&compare.root);
                warp.list.SetPipelineState(&compare.pso);
                let constants = [0u32, 0, size as u32, PIECES, 0, mode];
                warp.list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                warp.list.Dispatch(PIECES, 1, 1);
            }
            warp.submit_and_wait();
            // SAFETY: as above.
            [0, 1, 2].map(|piece| unsafe { differs_ptr.cast::<u32>().add(piece).read_volatile() })
        };
        let at = PIECE + 1234;
        // SAFETY (each): inside the mapping.
        let set = |value: u8| unsafe { now_ptr.add(at).write_volatile(value) };
        // 0: the hashes are stored, nothing is flagged.
        assert_eq!(run(&mut warp, 0), [7, 7, 7]);
        assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        // A change in the second piece: flagged, and with 1 flagged again
        // (the hash stays the old one).
        set(content[at] ^ 0x40);
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        // Changed back: with 1 the piece looks untouched.
        set(content[at]);
        assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        // With 2 the change is flagged once, and the hash is the new one.
        set(content[at] ^ 0x40);
        assert_eq!(run(&mut warp, 2), [0, 1, 0]);
        assert_eq!(run(&mut warp, 2), [0, 0, 0]);
        // Changed back: flagged, where 1 saw nothing.
        set(content[at]);
        assert_eq!(run(&mut warp, 2), [0, 1, 0]);
        assert_eq!(run(&mut warp, 2), [0, 0, 0]);
        // Every lane's slice is hashed: first byte of piece 0 (lane 0),
        // last byte of piece 2 (lane 63), and swapping two 16-byte blocks
        // across lanes in piece 1 must all be detected.
        for &(offset, expected) in &[
            (0usize, [1, 0, 0]),
            (PIECE * 3 - 1, [0, 0, 1]),
            (63 * 16 + 7, [1, 0, 0]),
        ] {
            // SAFETY: offset is inside the mapped buffer.
            unsafe { now_ptr.add(offset).write_volatile(content[offset] ^ 0x01) };
            assert_eq!(run(&mut warp, 1), expected);
            // SAFETY: restore original byte.
            unsafe { now_ptr.add(offset).write_volatile(content[offset]) };
            assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        }
        // Swap lane 0's first 16 bytes with lane 1's first 16 bytes in piece 1.
        // SAFETY: both 16-byte blocks are inside piece 1 of the mapped buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(content[PIECE + 16..PIECE + 32].as_ptr(), now_ptr.add(PIECE), 16);
            std::ptr::copy_nonoverlapping(content[PIECE..PIECE + 16].as_ptr(), now_ptr.add(PIECE + 16), 16);
        }
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        // Restore piece 1, then flip the sign bit of the first u32 in both
        // lane 0's and lane 32's final 16-byte loads of piece 0 (offsets
        // 64,512 and 65,024). The asymmetric reduction must not let the pair
        // cancel out.
        // SAFETY: all offsets are inside the mapped buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(content[PIECE..PIECE + 32].as_ptr(), now_ptr.add(PIECE), 32);
            now_ptr.add(64_512 + 3).write_volatile(content[64_512 + 3] ^ 0x80);
            now_ptr.add(65_024 + 3).write_volatile(content[65_024 + 3] ^ 0x80);
        }
        assert_eq!(run(&mut warp, 1), [1, 0, 0]);
    }

    /// The fetch inside flights (`crate::host::CARD_FETCH`), on the software
    /// adapter, in one list behind the compare as `Host::card_before`
    /// records it: each flagged piece takes a ticket and, while it is
    /// within the slots of the lowest ticket in the air, its bytes go to
    /// its slot; an unflagged piece's entry says so; a ticket past the
    /// slots is written but copies nothing.
    #[test]
    fn warp_card_fetch_copies_flagged_pieces_to_their_slots() {
        card_fetch_checks(&crate::host::card_fetch_source(false));
    }

    /// The same with eight loads in flight per lane
    /// (`VICTORY_CARD_FETCH_WIDE=1`): the same tickets and slots, byte for
    /// byte.
    #[test]
    fn warp_wide_card_fetch_copies_flagged_pieces_to_their_slots() {
        let wide = crate::host::card_fetch_source(true);
        assert_ne!(wide, crate::host::card_fetch_source(false));
        assert_eq!(crate::host::card_fetch_source(false), crate::host::CARD_FETCH);
        card_fetch_checks(&wide);
    }

    /// The same with more threads to a group (`VICTORY_CARD_FETCH_LANES`),
    /// narrow and wide: the same tickets and slots, byte for byte.
    #[test]
    fn warp_card_fetch_lanes_copy_flagged_pieces_to_their_slots() {
        use crate::host::{card_fetch_source, card_fetch_source_lanes};
        assert_eq!(card_fetch_source_lanes(false, 64), card_fetch_source(false));
        assert_eq!(card_fetch_source_lanes(true, 64), card_fetch_source(true));
        for lanes in [128u32, 256, 512, 1024] {
            for wide in [false, true] {
                let source = card_fetch_source_lanes(wide, lanes);
                assert!(source.contains(&format!("[numthreads({lanes}, 1, 1)]")), "{lanes} {wide}");
                assert!(!source.contains("at += 1024u"), "{lanes} {wide}");
                card_fetch_checks(&source);
            }
        }
    }

    /// `VICTORY_CARD_FETCH_LANES`: 64 unless one of the group sizes it takes.
    #[test]
    fn card_fetch_lanes_switch() {
        use crate::host::parse_card_fetch_lanes as parse;
        assert_eq!(parse(None), 64);
        assert_eq!(parse(Some("")), 64);
        assert_eq!(parse(Some("1")), 64);
        assert_eq!(parse(Some("64")), 64);
        assert_eq!(parse(Some("100")), 64);
        assert_eq!(parse(Some("2048")), 64);
        assert_eq!(parse(Some(" 256 ")), 256);
        assert_eq!(parse(Some("128")), 128);
        assert_eq!(parse(Some("512")), 512);
        assert_eq!(parse(Some("1024")), 1024);
    }

    fn card_fetch_checks(source: &str) {
        use crate::host::{CARD_COMPARE, INFLIGHT_NONE, INFLIGHT_SLOT};
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let compare = compile_cs(&warp.device, CARD_COMPARE).expect("the card compare must compile on WARP");
        let fetch = compile_cs(&warp.device, source).expect("the card fetch must compile on WARP");
        const PIECE: usize = 64 << 10;
        const PIECES: u32 = 3;
        // The copy starts 40 bytes into its piece 0: piece 0 is short, the
        // others straddle title pieces and start off a multiple of 16.
        const SKEW: u32 = 40;
        let size = PIECE * PIECES as usize;
        let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
        let (_hashes, _, hashes_gpu) = warp.shared_buffer(16 * u64::from(PIECES + 1));
        let (_differs, _, differs_gpu) = warp.shared_buffer(64);
        let (_table, table_ptr, table_gpu) = warp.shared_buffer(4 + 64);
        let slots = 1u32;
        let (_fetched, fetched_ptr, fetched_gpu) = warp.shared_buffer(INFLIGHT_SLOT * u64::from(slots));
        let content: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
        // SAFETY: the mappings hold what is written.
        unsafe {
            std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size);
            table_ptr.cast::<u32>().write_volatile(0);
        }
        let pieces = PIECES + 1;
        let run = |warp: &mut WarpHarness, mode: u32, landed: u32| -> Vec<u32> {
            // SAFETY: our open list, live buffers, the shaders' own root
            // signatures; the mappings hold what is read and written.
            unsafe {
                warp.list.SetComputeRootSignature(&compare.root);
                warp.list.SetPipelineState(&compare.pso);
                let constants = [0u32, SKEW, size as u32, pieces, 0, mode];
                warp.list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                // One group per piece (`CARD_COMPARE`).
                warp.list.Dispatch(pieces, 1, 1);
                if mode == 2 {
                    warp.list.ResourceBarrier(&[uav_barrier()]);
                    warp.list.SetComputeRootSignature(&fetch.root);
                    warp.list.SetPipelineState(&fetch.pso);
                    // Two groups for four pieces: the loop over pieces.
                    let constants = [0u32, SKEW, size as u32, pieces, 0, landed, slots, 2];
                    warp.list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                    warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(2, differs_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(3, table_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(4, fetched_gpu);
                    warp.list.Dispatch(2, 1, 1);
                }
            }
            warp.submit_and_wait();
            // SAFETY: as above.
            (0..=pieces as usize).map(|i| unsafe { table_ptr.cast::<u32>().add(i).read_volatile() }).collect()
        };
        // SAFETY (each): inside the mapping of the copy.
        let set = |at: usize, value: u8| unsafe { now_ptr.add(at).write_volatile(value) };
        // SAFETY (each): the slot's mapping holds `INFLIGHT_SLOT` bytes.
        let slot = |len: usize| unsafe { std::slice::from_raw_parts(fetched_ptr, len).to_vec() };
        run(&mut warp, 0, 0);
        // Piece 2 of the copy (title piece 2: bytes 2 * 64 KiB - 40 on), its
        // slot from the multiple of 16 below to the one above its end.
        let from = 2 * PIECE - SKEW as usize;
        let widened = from & !15;
        assert_ne!(widened, from);
        set(from + 100, content[from + 100] ^ 0x40);
        let table = run(&mut warp, 2, 0);
        assert_eq!(table, [1, INFLIGHT_NONE, INFLIGHT_NONE, 0, INFLIGHT_NONE]);
        let mut wanted = content[widened..widened + INFLIGHT_SLOT as usize].to_vec();
        wanted[from + 100 - widened] ^= 0x40;
        assert_eq!(slot(INFLIGHT_SLOT as usize), wanted, "piece 2 in slot 0");
        // Two pieces flagged with one slot, ticket 0 not landed: tickets 1
        // and 2 get none and the slot keeps what it held.
        set(5, content[5] ^ 1);
        set(PIECE + 7, content[PIECE + 7] ^ 1);
        let table = run(&mut warp, 2, 0);
        assert_eq!(table[0], 3);
        let mut tickets = [table[1], table[2]];
        tickets.sort_unstable();
        assert_eq!(tickets, [1, 2]);
        assert_eq!(&table[3..], [INFLIGHT_NONE, INFLIGHT_NONE]);
        assert_eq!(slot(INFLIGHT_SLOT as usize), wanted);
        // Every ticket up to 2 landed: the next one, 3, gets slot 0. Piece
        // 0 starts at the copy's start.
        set(9, content[9] ^ 2);
        let table = run(&mut warp, 2, 3);
        assert_eq!(table, [4, 3, INFLIGHT_NONE, INFLIGHT_NONE, INFLIGHT_NONE]);
        let mut piece0 = content[..PIECE - SKEW as usize].to_vec();
        piece0[5] ^= 1;
        piece0[9] ^= 2;
        assert_eq!(slot(PIECE - SKEW as usize), piece0);
    }

    /// The compare by page (`VICTORY_CARD_FETCH_PAGES=1`,
    /// `crate::host::CARD_COMPARE_PAGES`) on the software adapter: a piece's
    /// result is the mask of its 4 KiB pages that changed (from the piece's
    /// lower bound widened to 16 bytes), with modes 0, 1 and 2 as the
    /// compare by piece, a swap across lanes seen, and a copy that starts
    /// off a multiple of 16 in its piece giving 17 pages, the last of them
    /// shared with the next piece's first.
    #[test]
    fn warp_card_compare_pages_flags_the_pages_that_changed() {
        card_compare_page_checks((false, false), (true, false));
    }

    #[test]
    fn warp_parallel_card_pages_preserve_hashes_and_masks() {
        card_compare_page_checks((false, false), (false, true));
        card_compare_page_checks((true, false), (true, true));
    }

    #[test]
    fn warp_direct_rgb9e5_alias_copy_preserves_packed_texels() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP};
        let Some(mut warp) = WarpHarness::new() else { return };
        const WIDTH: u32 = 64;
        const HEIGHT: u32 = 4;
        const BYTES: usize = (WIDTH * HEIGHT * 4) as usize;
        let (upload, at, _) = warp.shared_buffer(BYTES as u64);
        let (readback, read, _) = warp.shared_buffer(BYTES as u64);
        let want: Vec<u8> = (0..BYTES).map(|i| (i * 113 + i / 7) as u8).collect();
        let texture = |format, state| {
            let mut texture: Option<ID3D12Resource> = None;
            // SAFETY: valid texture description and an owned out pointer.
            unsafe {
                warp.device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(WIDTH), Height: HEIGHT, DepthOrArraySize: 1, MipLevels: 1,
                        Format: format, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    },
                    state, None, &mut texture,
                ).unwrap();
            }
            texture.unwrap()
        };
        let source = texture(DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_STATE_COPY_DEST);
        let alias = texture(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, D3D12_RESOURCE_STATE_COPY_DEST);
        let part = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed COM pointer held through execution.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let linear = |resource: &ID3D12Resource, format| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: format, Width: WIDTH, Height: HEIGHT, Depth: 1, RowPitch: WIDTH * 4,
                    },
                },
            },
        };
        // SAFETY: the copy footprints fill the live buffers and match the
        // textures, which are moved from destination to source in order.
        unsafe {
            std::ptr::copy_nonoverlapping(want.as_ptr(), at, BYTES);
            warp.list.CopyTextureRegion(&part(&source), 0, 0, 0, &linear(&upload, DXGI_FORMAT_R32_UINT), None);
            warp.list.ResourceBarrier(&[transition(&source, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            warp.list.CopyResource(&alias, &source);
            warp.list.ResourceBarrier(&[transition(&alias, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            warp.list.CopyTextureRegion(&linear(&readback, DXGI_FORMAT_R9G9B9E5_SHAREDEXP), 0, 0, 0, &part(&alias), None);
        }
        warp.submit_and_wait();
        // SAFETY: the mapped buffer remains live after its GPU copy completed.
        assert_eq!(unsafe { std::slice::from_raw_parts(read, BYTES) }, want);
    }

    fn card_compare_page_checks(base: (bool, bool), variant: (bool, bool)) {
        use crate::host::{PIECE_PAGES, card_compare_pages_source};
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let baseline = compile_cs(&warp.device, &card_compare_pages_source(base.0, base.1)).expect("baseline page compare");
        let variant = compile_cs(&warp.device, &card_compare_pages_source(variant.0, variant.1)).expect("variant page compare");
        const PIECE: usize = 64 << 10;
        const PIECES: u32 = 3;
        let size = PIECE * PIECES as usize;
        let content: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
        for (skew, compare, other) in [(0u32, &baseline, &variant), (40, &variant, &baseline)] {
            let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
            let (_hashes, _, hashes_gpu) = warp.shared_buffer(crate::shadow::card_hash_bytes_of(size as u64, true));
            let (_differs, differs_ptr, differs_gpu) = warp.shared_buffer(64);
            // SAFETY: the mapping holds `size` bytes.
            unsafe { std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size) };
            let pieces = PIECES + u32::from(skew != 0);
            let dispatch = |warp: &mut WarpHarness, mode: u32, compare: &Clamp| -> Vec<u32> {
                // SAFETY: our open list, live buffers, the compare's own
                // root signature; the mappings hold what is read and written.
                unsafe {
                    for piece in 0..pieces as usize {
                        differs_ptr.cast::<u32>().add(piece).write_volatile(0xdead);
                    }
                    warp.list.SetComputeRootSignature(&compare.root);
                    warp.list.SetPipelineState(&compare.pso);
                    let constants = [0u32, skew, size as u32, pieces, 0, mode];
                    warp.list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                    warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                    warp.list.Dispatch(pieces, 1, 1);
                }
                warp.submit_and_wait();
                // SAFETY: as above.
                (0..pieces as usize).map(|piece| unsafe { differs_ptr.cast::<u32>().add(piece).read_volatile() }).collect()
            };
            let run = |warp: &mut WarpHarness, mode: u32| dispatch(warp, mode, compare);
            // SAFETY (each): inside the mapping.
            let flip = |at: usize, bits: u8| unsafe { now_ptr.add(at).write_volatile(now_ptr.add(at).read_volatile() ^ bits) };
            let zero = vec![0u32; pieces as usize];
            let one = |piece: usize, mask: u32| {
                let mut v = vec![0u32; pieces as usize];
                v[piece] = mask;
                v
            };
            // Piece 1's lower bound in the copy, widened down to 16 bytes.
            let lo1 = (PIECE - skew as usize) & !15;
            assert_eq!(run(&mut warp, 0), vec![0xdead; pieces as usize], "skew {skew}");
            assert_eq!(dispatch(&mut warp, 1, other), zero, "same initial hashes, skew {skew}");
            assert_eq!(run(&mut warp, 1), zero, "skew {skew}");
            // Page 0 and page 5 of piece 1; mode 1 keeps flagging.
            flip(lo1 + 1234, 0x40);
            flip(lo1 + 5 * 4096 + 7, 0x01);
            assert_eq!(run(&mut warp, 1), one(1, 1 | 1 << 5), "skew {skew}");
            assert_eq!(run(&mut warp, 1), one(1, 1 | 1 << 5), "skew {skew}");
            // Mode 2 flags once and stores, also the change back.
            assert_eq!(run(&mut warp, 2), one(1, 1 | 1 << 5), "skew {skew}");
            assert_eq!(dispatch(&mut warp, 1, other), zero, "same updated hashes, skew {skew}");
            assert_eq!(run(&mut warp, 2), zero, "skew {skew}");
            flip(lo1 + 1234, 0x40);
            assert_eq!(run(&mut warp, 2), one(1, 1), "skew {skew}");
            flip(lo1 + 5 * 4096 + 7, 0x01);
            assert_eq!(run(&mut warp, 2), one(1, 1 << 5), "skew {skew}");
            assert_eq!(run(&mut warp, 1), zero, "skew {skew}");
            // Two lanes' 16 bytes of page 9 of piece 1 swapped.
            let at = lo1 + 9 * 4096;
            // SAFETY: inside the mapping.
            unsafe {
                std::ptr::copy_nonoverlapping(content[at + 16..at + 32].as_ptr(), now_ptr.add(at), 16);
                std::ptr::copy_nonoverlapping(content[at..at + 16].as_ptr(), now_ptr.add(at + 16), 16);
            }
            assert_eq!(run(&mut warp, 2), one(1, 1 << 9), "skew {skew}");
            // The last byte of the copy: the last page of the last piece.
            flip(size - 1, 0x80);
            let last = pieces as usize - 1;
            let last_lo = ((last * PIECE).saturating_sub(skew as usize)) & !15;
            let page = (size - 1 - last_lo) / 4096;
            assert_eq!(run(&mut warp, 2), one(last, 1 << page), "skew {skew}");
            if skew != 0 {
                // 17 pages in piece 1: its last is 16 bytes, which piece 2's
                // widened first page holds too.
                let hi1 = (2 * PIECE - skew as usize + 15) & !15;
                assert_eq!((hi1 - lo1).div_ceil(4096), PIECE_PAGES);
                flip(hi1 - 4, 0x02);
                let mut both = zero.clone();
                both[1] = 1 << 16;
                both[2] = 1;
                assert_eq!(run(&mut warp, 2), both, "skew {skew}");
            }
            assert_eq!(run(&mut warp, 1), zero, "skew {skew}");
        }
    }

    /// The fetch by page (`crate::host::card_fetch_pages_source`), behind
    /// the compare by page as `Host::card_before` records it: a flagged
    /// piece takes a ticket as before, and only its changed pages go to
    /// their places in the slot; the rest of the slot is left as it was.
    #[test]
    fn warp_card_fetch_pages_copies_the_changed_pages_alone() {
        use crate::host::{CARD_COMPARE_PAGES, INFLIGHT_NONE, INFLIGHT_SLOT, card_fetch_pages_source};
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let compare = compile_cs(&warp.device, CARD_COMPARE_PAGES).expect("the page compare must compile on WARP");
        for lanes in [64u32, 256, 1024] {
            let source = card_fetch_pages_source(lanes);
            assert!(source.contains(&format!("[numthreads({lanes}, 1, 1)]")));
            let fetch = compile_cs(&warp.device, &source).expect("the page fetch must compile on WARP");
            const PIECE: usize = 64 << 10;
            const PIECES: u32 = 3;
            const SKEW: u32 = 40;
            let size = PIECE * PIECES as usize;
            let pieces = PIECES + 1;
            let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
            let (_hashes, _, hashes_gpu) = warp.shared_buffer(crate::shadow::card_hash_bytes_of(size as u64, true));
            let (_differs, _, differs_gpu) = warp.shared_buffer(64);
            let (_table, table_ptr, table_gpu) = warp.shared_buffer(4 + 64);
            let slots = 2u32;
            let (_fetched, fetched_ptr, fetched_gpu) = warp.shared_buffer(INFLIGHT_SLOT * u64::from(slots));
            let content: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
            // SAFETY: the mappings hold what is written.
            unsafe {
                std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size);
                table_ptr.cast::<u32>().write_volatile(0);
                std::ptr::write_bytes(fetched_ptr, 0xAA, (INFLIGHT_SLOT * u64::from(slots)) as usize);
            }
            let run = |warp: &mut WarpHarness, mode: u32| -> Vec<u32> {
                // SAFETY: our open list, live buffers, the shaders' own root
                // signatures; the mappings hold what is read and written.
                unsafe {
                    warp.list.SetComputeRootSignature(&compare.root);
                    warp.list.SetPipelineState(&compare.pso);
                    let constants = [0u32, SKEW, size as u32, pieces, 0, mode];
                    warp.list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                    warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                    warp.list.Dispatch(pieces, 1, 1);
                    if mode == 2 {
                        warp.list.ResourceBarrier(&[uav_barrier()]);
                        warp.list.SetComputeRootSignature(&fetch.root);
                        warp.list.SetPipelineState(&fetch.pso);
                        let constants = [0u32, SKEW, size as u32, pieces, 0, 0, slots, 2];
                        warp.list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                        warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                        warp.list.SetComputeRootUnorderedAccessView(2, differs_gpu);
                        warp.list.SetComputeRootUnorderedAccessView(3, table_gpu);
                        warp.list.SetComputeRootUnorderedAccessView(4, fetched_gpu);
                        warp.list.Dispatch(2, 1, 1);
                    }
                }
                warp.submit_and_wait();
                // SAFETY: as above.
                (0..=pieces as usize).map(|i| unsafe { table_ptr.cast::<u32>().add(i).read_volatile() }).collect()
            };
            run(&mut warp, 0);
            // Piece 2 (widened lower bound below its first byte): pages 3
            // and 16 (the 16 bytes past 64 KiB) change.
            let from = (2 * PIECE - SKEW as usize) & !15;
            let hi = (3 * PIECE - SKEW as usize + 15) & !15;
            // SAFETY: inside the mapping.
            unsafe {
                now_ptr.add(from + 3 * 4096 + 77).write_volatile(content[from + 3 * 4096 + 77] ^ 0x10);
                now_ptr.add(hi - 1).write_volatile(content[hi - 1] ^ 0x10);
            }
            let table = run(&mut warp, 2);
            // Piece 3 holds the 16 bytes past piece 2 too: flagged as well.
            assert_eq!(table[0], 2, "{lanes}");
            assert_eq!(table[1..3], [INFLIGHT_NONE, INFLIGHT_NONE], "{lanes}");
            let mut tickets = [table[3], table[4]];
            tickets.sort_unstable();
            assert_eq!(tickets, [0, 1], "{lanes}");
            let (two, three) = (table[3] as usize, table[4] as usize);
            // SAFETY: the mapping holds two slots.
            let slot = |k: usize| unsafe { std::slice::from_raw_parts(fetched_ptr.add(k * INFLIGHT_SLOT as usize), INFLIGHT_SLOT as usize) }.to_vec();
            let s2 = slot(two);
            let mut page3 = content[from + 3 * 4096..from + 4 * 4096].to_vec();
            page3[77] ^= 0x10;
            assert_eq!(&s2[3 * 4096..4 * 4096], &page3[..], "{lanes}");
            let mut page16 = content[from + 16 * 4096..hi].to_vec();
            *page16.last_mut().unwrap() ^= 0x10;
            assert_eq!(&s2[16 * 4096..hi - from], &page16[..], "{lanes}");
            assert!(s2[..3 * 4096].iter().chain(&s2[4 * 4096..16 * 4096]).all(|&b| b == 0xAA), "{lanes}");
            // Piece 3 is the copy's last 48 bytes, one page.
            let s3 = slot(three);
            let mut tail = content[size - 48..].to_vec();
            tail[15] ^= 0x10;
            assert_eq!(hi - 16, size - 48);
            assert_eq!(s3[..48], tail[..], "{lanes}");
            assert!(s3[48..].iter().all(|&b| b == 0xAA), "{lanes}");
        }
    }

    /// What the landing merges of a piece fetched by page
    /// (`crate::host::inflight_page_runs`): the flagged pages cut to the
    /// piece's bytes, joined where they touch under one ticket, each page
    /// from the first ticket that flagged it.
    #[test]
    fn inflight_page_runs_cover_the_flagged_pages_alone() {
        use crate::host::inflight_page_runs as runs;
        let from = 65_488;
        let (lo, hi) = (65_496, 65_496 + 65_536);
        assert!(runs(lo, hi, from, &[(4, 0)]).is_empty());
        // Page 0 is cut to the piece's first byte; pages 1 and 2 touch.
        assert_eq!(runs(lo, hi, from, &[(4, 0b111)]), vec![(lo, from + 3 * 4096, 4)]);
        assert_eq!(
            runs(lo, hi, from, &[(4, 1 << 3 | 1 << 5)]),
            vec![(from + 3 * 4096, from + 4 * 4096, 4), (from + 5 * 4096, from + 6 * 4096, 4)]
        );
        // Page 16 is cut to the piece's end.
        assert_eq!(runs(lo, hi, from, &[(4, 1 << 16)]), vec![(from + 16 * 4096, hi, 4)]);
        // A declared range that ends inside page 2 cuts it there.
        assert_eq!(runs(lo, from + 8192 + 100, from, &[(4, 0b100)]), vec![(from + 8192, from + 8192 + 100, 4)]);
        // Two tickets: each page from the first that flagged it.
        assert_eq!(
            runs(lo, hi, from, &[(4, 0b0110), (9, 0b1100)]),
            vec![(from + 4096, from + 3 * 4096, 4), (from + 3 * 4096, from + 4 * 4096, 9)]
        );
    }

    /// The hashes by page take 17 times the room of those by piece.
    #[test]
    fn card_hash_bytes_by_page() {
        use crate::shadow::card_hash_bytes_of as bytes;
        assert_eq!(bytes(1 << 20, false), 18 * 16);
        assert_eq!(bytes(1 << 20, true), 18 * 16 * 17);
    }

    /// The clamp compiles with the system's compiler and the host takes it.
    #[test]
    fn argument_clamp_builds() {
        if super::host().is_none() {
            return; // no host GPU here
        }
        assert!(super::clamp().is_some());
    }

    #[test]
    fn rejects_unaligned_or_undersized_layouts() {
        assert_eq!(validate_layout((0, 16, 4), 0, None), Some(64));
        assert_eq!(validate_layout((1, 20, 4), 64, Some(128)), Some(80));
        assert_eq!(validate_layout((2, 12, 0), 0, Some(0)), Some(0));
        assert_eq!(validate_layout((10, 16, 2), 8, None), Some(32));
        // Undersized strides for each kind.
        assert_eq!(validate_layout((0, 12, 1), 0, None), None);
        assert_eq!(validate_layout((1, 16, 1), 0, None), None);
        assert_eq!(validate_layout((2, 8, 1), 0, None), None);
        assert_eq!(validate_layout((10, 8, 1), 0, None), None);
        // Unknown kind.
        assert_eq!(validate_layout((3, 16, 1), 0, None), None);
        // Unaligned stride, source offset, or count offset.
        assert_eq!(validate_layout((0, 18, 1), 0, None), None);
        assert_eq!(validate_layout((0, 16, 1), 2, None), None);
        assert_eq!(validate_layout((0, 16, 1), 0, Some(6)), None);
        // Total byte size exceeding 32-bit ByteAddressBuffer indexing.
        assert_eq!(validate_layout((1, 20, u32::MAX), 0, None), None);
    }

    /// WARP D3D12 execution test proving:
    /// (a) `countBuffer` with a small count (`3`) and `4,093` garbage tail slots
    ///     (`max = 4096`) does NOT blow `BUDGET` or zero valid dispatches in
    ///     this or subsequent `ExecuteIndirect` calls in the same list,
    /// (b) `src_args` (and `count_buf`) are NOT mutated in-place, and
    /// (c) full `stride` bytes (`stride = 24` > `12`) are copied for active
    ///     records into `dst_args` at offset `0`.
    #[test]
    fn warp_count_buffer_ignores_garbage_tail_and_preserves_source() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 24; // 6 dwords: 3 dispatch group counts + 3 extra payload dwords
        const MAX: u32 = 4096;
        const ARGS_OFFSET: usize = 64; // non-zero offset with sentinel prefix
        const COUNT_OFFSET_1: usize = 128;
        const COUNT_OFFSET_2: usize = 192;

        let src_bytes = ARGS_OFFSET + (STRIDE as usize) * (MAX as usize) + 64;
        let (src_buf, src_ptr, _) = warp.shared_buffer(src_bytes as u64);
        let (count_buf, count_ptr, _) = warp.shared_buffer(512);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer((STRIDE * 8) as u64);
        let dst_buf = warp.default_uav(u64::from(STRIDE) * u64::from(MAX));
        let sig = warp.signature(KIND_DISPATCH, STRIDE);

        // Fill the entire source buffer with non-zero sentinel bytes, then
        // populate 3 valid records at `ARGS_OFFSET` and 4,093 huge garbage
        // records in `3..MAX` that would exhaust `BUDGET` ~2,000x over if read.
        let mut initial_src = vec![0xA5u8; src_bytes];
        let write_record = |buf: &mut [u8], idx: usize, words: [u32; 6]| {
            let base = ARGS_OFFSET + idx * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                buf[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        };
        write_record(
            &mut initial_src,
            0,
            [3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666],
        );
        write_record(
            &mut initial_src,
            1,
            [5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC],
        );
        // Record 2 exceeds 65,535 in X -> clamped to (65535, 1, 1).
        write_record(
            &mut initial_src,
            2,
            [100_000, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567],
        );
        for slot in 3..MAX as usize {
            // Each garbage slot would clamp to 65535 * 16 * 1 = 1,048,560 groups
            // (`cost = 67,107,840 ~= BUDGET / 2`), exhausting `BUDGET` immediately!
            write_record(
                &mut initial_src,
                slot,
                [0xFFFF_FFFF, 16, 1, 0xDEAD_BEEF, 0xBAD0_C0DE, slot as u32],
            );
        }

        // Second indirect call's source records (at offset 0 of a second buffer,
        // or later in `count_buf`): put 2 active records + garbage tail in a
        // second range to run back-to-back in the SAME command list.
        let mut initial_count = vec![0x5Au8; 512];
        initial_count[COUNT_OFFSET_1..COUNT_OFFSET_1 + 4].copy_from_slice(&3u32.to_le_bytes());
        initial_count[COUNT_OFFSET_2..COUNT_OFFSET_2 + 4].copy_from_slice(&2u32.to_le_bytes());

        // SAFETY: buffers are mapped with exact capacities above.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, src_bytes);
            std::ptr::copy_nonoverlapping(initial_count.as_ptr(), count_ptr, 512);
            (budget_ptr as *mut u32).write_volatile(0);
            (hits_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, (STRIDE * 8) as usize);
        }

        // Record Call #1 (`eff_count = 3` out of `MAX = 4096`), copy the first
        // 5 records of `dst_buf` out for inspection, then record Call #2
        // (`eff_count = 2` out of `MAX = 4096`) reusing `dst_buf` in the same list!
        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_1 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_1 as u64,
            );
        }
        done_on(&warp.list, &dst_buf);

        // Snapshot `dst_buf` after Call #1 (from `COMMON`, copy 5 * STRIDE bytes,
        // then return `dst_buf` to `COMMON` before Call #2).
        // SAFETY: open command list; `dst_buf` returned to `COMMON` by `done_on`.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, u64::from(STRIDE * 5));
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }

        // Call #2 in the SAME command list (`eff_count = 2` -> records 0 and 1:
        // 6 + 5 = 11 groups). Would run empty if Call #1's tail blew `BUDGET`!
        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_2 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_2 as u64,
            );
        }
        done_on(&warp.list, &dst_buf);

        warp.submit_and_wait();

        // SAFETY: GPU execution finished; read mapped host results.
        let (hits, spent, after_src, after_count, clamped_words) = unsafe {
            let hits = (hits_ptr as *const u32).read_volatile();
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), src_bytes).to_vec();
            let after_count = std::slice::from_raw_parts(count_ptr.cast_const(), 512).to_vec();
            let words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                (STRIDE as usize / 4) * 5,
            )
            .to_vec();
            (hits, spent, after_src, after_count, words)
        };

        // Call #1: (3*2*1) + (5*1*1) + (65535*1*1) = 65,546 groups.
        // Call #2: (3*2*1) + (5*1*1) = 11 groups.
        let expected_groups = (6 + 5 + 65_535) + (6 + 5);
        assert_eq!(
            hits, expected_groups,
            "valid indirect dispatches must all execute"
        );
        assert_eq!(
            spent,
            expected_groups * 64,
            "budget must reflect only active records below countBuffer"
        );
        assert_eq!(
            after_src, initial_src,
            "src_args must never be mutated in-place"
        );
        assert_eq!(
            after_count, initial_count,
            "count_buf must never be mutated"
        );

        // Check `dst_args` records 0..3: clamped group counts + preserved extra stride words.
        assert_eq!(
            &clamped_words[0..6],
            &[3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666]
        );
        assert_eq!(
            &clamped_words[6..12],
            &[5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC]
        );
        assert_eq!(
            &clamped_words[12..18],
            &[65_535, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567]
        );
        // Inactive slot 3 was never copied from `src_args`.
        assert_ne!(clamped_words[21], 0xDEAD_BEEF);
    }

    /// WARP D3D12 test proving `BUDGET` saturates without 32-bit unsigned
    /// wraparound across >64 huge indexed-draw records (`count = None`), while
    /// preserving `StartIndexLocation`, `BaseVertexLocation`,
    /// `StartInstanceLocation`, and custom stride padding, and leaving
    /// `src_args` untouched.
    /// One dispatch in parts: groups past what the host runs in one
    /// dimension go into the second record; what nothing wrote stays
    /// clamped, or empty.
    #[test]
    fn warp_large_dispatch_is_made_in_parts() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let cases: [([u32; 3], [u32; 6]); 6] = [
            ([115_200, 1, 1], [65_535, 1, 1, 49_665, 1, 1]),
            ([65_535, 1, 1], [65_535, 1, 1, 0, 1, 1]),
            ([65_536, 1, 1], [65_535, 1, 1, 1, 1, 1]),
            ([5, 3, 2], [5, 3, 2, 0, 3, 2]),
            ([0, 1, 1], [0, 1, 1, 0, 1, 1]),
            // Past both parts: as before, what one dispatch runs.
            ([200_000, 1, 1], [65_535, 1, 1, 0, 1, 1]),
        ];
        for (asked, parts) in cases {
            let (src_buf, src_ptr, _) = warp.shared_buffer(16);
            let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
            let (readback_buf, readback_ptr, _) = warp.shared_buffer(64);
            let dst_buf = warp.default_uav(64);
            // SAFETY: mapped buffers of these sizes.
            unsafe {
                std::ptr::copy_nonoverlapping(asked.as_ptr().cast(), src_ptr, 12);
                std::ptr::write_bytes(budget_ptr, 0, 256);
                std::ptr::write_bytes(readback_ptr, 0, 64);
            }
            assert!(record_clamp_as(
                &warp.clamp,
                &warp.list,
                &dst_buf,
                budget_gpu,
                (&src_buf, 0),
                None,
                (2, 12, 1),
                IN_PARTS,
            ));
            done_on(&warp.list, &dst_buf);
            // SAFETY: an open list and live buffers.
            unsafe { warp.list.CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, 24) };
            warp.submit_and_wait();
            // SAFETY: the mapping holds 24 bytes the copy wrote.
            let made: [u32; 6] = unsafe { readback_ptr.cast::<[u32; 6]>().read_volatile() };
            assert_eq!(made, parts, "{asked:?}");
        }
    }

    /// A window of mesh records clamped ahead: the filled ones come out as
    /// they are and are charged, the slots of all ones come out empty and
    /// charge nothing; clamped as single records the same slots are clamped
    /// to the most and spend the budget.
    #[test]
    fn warp_window_leaves_unfilled_slots_empty_and_uncharged() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_MESH: u32 = 10;
        const STRIDE: u32 = 32;
        const RECORDS: u32 = 16;
        let filled = [5u32, 0, 519];
        let total = (STRIDE * RECORDS) as usize;
        let mut src = vec![0xffu8; total];
        for (i, groups) in filled.into_iter().enumerate() {
            let words = [groups, 1, 1, 0xAB00 + i as u32];
            for (w, word) in words.into_iter().enumerate() {
                let at = i * STRIDE as usize + w * 4;
                src[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        for ahead in [true, false] {
            let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
            let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
            let (readback_buf, readback_ptr, _) = warp.shared_buffer(total as u64);
            let dst_buf = warp.default_uav(total as u64);
            // SAFETY: mapped buffers of these sizes.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), src_ptr, total);
                std::ptr::write_bytes(budget_ptr, 0, 256);
                std::ptr::write_bytes(readback_ptr, 0, total);
            }
            assert!(record_clamp_as(
                &warp.clamp,
                &warp.list,
                &dst_buf,
                budget_gpu,
                (&src_buf, 0),
                None,
                (KIND_MESH, STRIDE, RECORDS),
                if ahead { AHEAD } else { 0 },
            ));
            done_on(&warp.list, &dst_buf);
            // SAFETY: an open list; the scratch buffer is copied for the check.
            unsafe {
                warp.list.ResourceBarrier(&[transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                warp.list.CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total as u64);
                warp.list.ResourceBarrier(&[transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }
            warp.submit_and_wait();
            // SAFETY: the work is done; mapped buffers.
            let (spent, largest, out) = unsafe {
                (
                    (budget_ptr as *const u32).read_volatile(),
                    (budget_ptr as *const u32).add(1).read_volatile(),
                    std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), total / 4).to_vec(),
                )
            };
            for (i, groups) in filled.into_iter().enumerate() {
                let rec = &out[i * 8..i * 8 + 4];
                assert_eq!(rec, [groups, u32::from(groups > 0).max(1).min(1), 1, 0xAB00 + i as u32], "filled record {i}, ahead {ahead}");
            }
            let charged_filled = (5 + 519) * 128;
            if ahead {
                for i in filled.len()..RECORDS as usize {
                    assert_eq!(out[i * 8..i * 8 + 3], [0, 0, 0], "unfilled slot {i} must come out empty");
                    assert_eq!(out[i * 8 + 3], u32::MAX, "the words after the record are copied as they are");
                }
                assert_eq!(spent, charged_filled, "unfilled slots charge nothing");
                assert_eq!(largest, 519, "and are not counted as asked for");
            } else {
                // Thirteen slots at 65,535 groups: sixteen would be all of it.
                assert_eq!(spent, charged_filled + 13 * 65535 * 128, "clamped one by one, each slot is charged the most");
                assert_eq!(largest, u32::MAX);
            }
        }
    }

    #[test]
    fn warp_budget_saturates_without_wraparound_and_preserves_draw_fields() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_INDEXED: u32 = 1;
        const STRIDE: u32 = 24; // 5 indexed-draw words + 1 trailing custom word
        const RECORDS: u32 = 128; // 2 waves of 64: old InterlockedAdd wrapped 2^32 at 64!
        const BUDGET_CAP: u32 = 1 << 27;

        let total_bytes = (STRIDE * RECORDS) as usize;
        let (src_buf, src_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let dst_buf = warp.default_uav(total_bytes as u64);

        let mut initial_src = vec![0u8; total_bytes];
        for i in 0..RECORDS as usize {
            let words: [u32; 6] = [
                u32::MAX,                    // IndexCount -> clamps to 1 << 24
                u32::MAX,                    // InstanceCount -> clamps to 4 (cost = 1 << 26)
                1000 + i as u32,             // StartIndexLocation
                (-200i32 + i as i32) as u32, // BaseVertexLocation
                5000 + i as u32,             // StartInstanceLocation
                0xCAFE_0000 | (i as u32),    // Extra stride word
            ];
            let base = i * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                initial_src[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        }

        // SAFETY: mapped buffers have sufficient capacity.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, total_bytes);
            (budget_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, total_bytes);
        }

        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, 0),
            None,
            (KIND_INDEXED, STRIDE, RECORDS),
        ));
        done_on(&warp.list, &dst_buf);

        // SAFETY: open command list; copy clamped scratch buffer for verification.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total_bytes as u64);
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        warp.submit_and_wait();

        // SAFETY: GPU work completed.
        let (spent, after_src, out_words) = unsafe {
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), total_bytes).to_vec();
            let out_words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                total_bytes / 4,
            )
            .to_vec();
            (spent, after_src, out_words)
        };

        assert_eq!(
            spent, BUDGET_CAP,
            "budget must saturate at BUDGET without wrapping"
        );
        assert_eq!(after_src, initial_src, "src_args must remain untouched");

        let mut kept = 0usize;
        let mut zeroed = 0usize;
        for i in 0..RECORDS as usize {
            let rec = &out_words[i * 6..(i + 1) * 6];
            if rec[0] == (1 << 24) && rec[1] == 4 {
                kept += 1;
            } else {
                assert_eq!((rec[0], rec[1]), (0, 0), "excess draw must be zeroed");
                zeroed += 1;
            }
            assert_eq!(rec[2], 1000 + i as u32);
            assert_eq!(rec[3], (-200i32 + i as i32) as u32);
            assert_eq!(rec[4], 5000 + i as u32);
            assert_eq!(rec[5], 0xCAFE_0000 | (i as u32));
        }
        assert_eq!((kept, zeroed), (2, (RECORDS as usize) - 2));
    }

    /// Exercises `HostList::indirect_scratch`, `bound`, `done`, `Host::execute`,
    /// and `HostList::reset` end-to-end on the host device.
    #[test]
    fn host_list_reuses_and_grows_scratch_across_submissions() {
        let Some(host) = super::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let Some((src_buf, src_ptr)) = host.shared_buffer(256 << 10) else {
            return;
        };
        let Some((count_buf, count_ptr)) = host.shared_buffer(256) else {
            return;
        };
        // SAFETY: mapped host buffers.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0x7F, 256 << 10);
            (count_ptr as *mut u32).write_volatile(2);
        }

        // First two calls fit inside the initial 64 KiB scratch buffer and
        // must reuse the exact same `ID3D12Resource`.
        let b1 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (0, 16, 64)).unwrap();
        done(&list, &b1);
        let expected = if carry_scratch() {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };
        assert_eq!(list.indirect_scratch_state(&b1), expected);
        let b2 = bound(&list, (&src_buf, 64), Some((&count_buf, 0)), (1, 20, 128)).unwrap();
        done(&list, &b2);
        assert_eq!(
            b1.as_raw(),
            b2.as_raw(),
            "scratch buffer within capacity must be reused"
        );

        // A call needing >64 KiB grows the scratch buffer mid-list while keeping
        // `b1` alive until reset.
        let b3 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 5000)).unwrap();
        done(&list, &b3);
        assert_eq!(list.indirect_scratch_state(&b1), D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(list.indirect_scratch_state(&b3), expected);
        assert_ne!(
            b3.as_raw(),
            b1.as_raw(),
            "larger request must grow scratch buffer"
        );

        list.close();
        assert_eq!(list.indirect_scratch_state(&b3), D3D12_RESOURCE_STATE_COMMON);
        host.execute(&[&list]);
        list.reset();

        // After reset, requests up to the grown high-water mark reuse `b3` with
        // zero new allocations.
        let b4 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 4096)).unwrap();
        done(&list, &b4);
        assert_eq!(
            b4.as_raw(),
            b3.as_raw(),
            "grown scratch buffer must persist across reset"
        );
        list.close();
        host.execute(&[&list]);
        list.reset();
    }

    #[test]
    fn batch_tables() {
        use batch::{JOBS, SLOT, TABLE, TIMES, Table, job};
        let mut memory = vec![0xffff_ffffu32; TABLE as usize / 4 + 1];
        // SAFETY: the vector holds `TABLE` bytes and outlives `Table`.
        let mut t = unsafe { Table::new(memory.as_mut_ptr().cast(), 4096, [7, 9, 0, 0]) };
        assert_eq!(t.place(7, 64, 10), Some(4096));
        assert_eq!(t.place(9, 64, 10), Some(4096 + u64::from(SLOT)));
        assert_eq!(
            t.place(7, 64, 2),
            Some(4096 + 2 * u64::from(SLOT)),
            "another kind gets another slot"
        );
        // Same record again: same slot, incremented execution count.
        assert_eq!(t.place(9, 64, 10), Some(4096 + u64::from(SLOT)));
        assert_eq!(&memory[..4], [3, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff]);
        assert_eq!(memory[4..8], [job(0, 10, 1), 64, 4096, 0]);
        assert_eq!(memory[8..12], [job(1, 10, 2), 64, 4096 + SLOT, 0]);
        assert_eq!(job(1, 10, 2), 1 | (10 << 4) | (3 << 8) | (2 << 16));
        // Invalid source id, unaligned offset, >4 GiB offset, unknown kind.
        for (id, offset, kind) in [
            (8, 64, 10),
            (7, 66, 10),
            (7, 1 << 32, 10),
            (7, u64::from(u32::MAX) & !3, 10),
            (7, 64, 3),
        ] {
            assert_eq!(t.place(id, offset, kind), None);
        }
        // Exhausting `TIMES` opens a new job entry for the same record.
        for _ in 1..TIMES {
            assert_eq!(t.place(7, 64, 10), Some(4096));
        }
        assert_eq!(t.place(7, 64, 10), Some(4096 + 3 * u64::from(SLOT)));
        assert_eq!(t.place(7, 64, 10), Some(4096 + 3 * u64::from(SLOT)));
        for i in 4..u64::from(JOBS) {
            assert_eq!(
                t.place(7, 1024 + 16 * i, 0),
                Some(4096 + i * u64::from(SLOT))
            );
        }
        assert_eq!(t.place(7, 1024, 1), None, "table full");
        assert_eq!(
            t.place(7, 1024 + 16 * 5, 0),
            Some(4096 + 5 * u64::from(SLOT))
        );
        assert_eq!((memory[0], memory[TABLE as usize / 4]), (JOBS, 0xffff_ffff));
    }

    /// A dispatch in parts gets a slot apart from the same record whole, its
    /// job word carries the parts bit, and repeats share its slot.
    #[test]
    fn batch_tables_keep_dispatches_in_parts_apart() {
        use batch::{PARTS, SLOT, TABLE, Table, job};
        let mut memory = vec![0u32; TABLE as usize / 4];
        // SAFETY: the vector holds `TABLE` bytes and outlives `Table`.
        let mut t = unsafe { Table::new(memory.as_mut_ptr().cast(), 0, [5, 0, 0, 0]) };
        assert_eq!(t.place(5, 32, 2), Some(0));
        assert_eq!(t.place_parts(5, 32), Some(u64::from(SLOT)));
        assert_eq!(t.place_parts(5, 32), Some(u64::from(SLOT)));
        assert_eq!(t.place(5, 32, 2), Some(0));
        assert_eq!(memory[0], 2);
        assert_eq!(memory[4..8], [job(0, 2, 2), 32, 0, 0]);
        assert_eq!(memory[8..12], [job(0, 2, 2) | PARTS, 32, SLOT, 0]);
        assert_eq!(job(0, 2, 31) & PARTS, 0, "the parts bit is free of the others");
        assert_eq!(t.place_parts(5, 34), None, "unaligned");
        assert_eq!(t.place_parts(6, 32), None, "unknown source");
    }

    /// A batch writes a dispatch in parts as the clamp alone in parts does
    /// ([`bound_split`]), and charges the budget the same.
    #[test]
    fn warp_batch_makes_dispatches_in_parts_as_alone() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let pass = make_from(&warp.device, batch::SOURCE).expect("the batched clamp must compile on WARP");
        let cases: [[u32; 3]; 9] = [
            [115_200, 1, 1],
            [65_535, 1, 1],
            [65_536, 1, 1],
            [131_070, 1, 1],
            [131_071, 1, 1],
            [5, 3, 2],
            [0, 1, 1],
            [200_000, 1, 1],
            [u32::MAX, u32::MAX, u32::MAX],
        ];
        for asked in cases {
            let (src, src_ptr, src_gpu) = warp.shared_buffer(64);
            let (_budget, budget_ptr, budget_gpu) = warp.shared_buffer(256);
            let (back, back_ptr, _) = warp.shared_buffer(64);
            let (_table, table_ptr, table_gpu) = warp.shared_buffer(batch::TABLE);
            let dst = warp.default_uav(256);
            // SAFETY: mapped buffers of these sizes.
            unsafe { std::ptr::copy_nonoverlapping(asked.as_ptr().cast(), src_ptr.add(16), 12) };
            let mut seen = Vec::new();
            for batched in [false, true] {
                // SAFETY: the card is idle; mapped buffers of these sizes.
                unsafe {
                    std::ptr::write_bytes(budget_ptr, 0, 256);
                    std::ptr::write_bytes(back_ptr, 0, 64);
                }
                if batched {
                    batch::record(
                        &pass,
                        None,
                        &warp.list,
                        (&dst, D3D12_RESOURCE_STATE_COMMON),
                        budget_gpu,
                        [src_gpu; 4],
                        table_gpu,
                    );
                    // SAFETY: `table_ptr` holds `batch::TABLE` mapped bytes.
                    let mut table = unsafe { batch::Table::new(table_ptr, 64, [1, 0, 0, 0]) };
                    // A whole dispatch first: the one in parts is the second slot.
                    assert_eq!(table.place(1, 16, 2), Some(64));
                    assert_eq!(table.place_parts(1, 16), Some(64 + u64::from(batch::SLOT)));
                } else {
                    assert!(record_clamp_as(
                        &warp.clamp,
                        &warp.list,
                        &dst,
                        budget_gpu,
                        (&src, 16),
                        None,
                        (2, 12, 1),
                        IN_PARTS,
                    ));
                }
                let at = if batched { 64 + u64::from(batch::SLOT) } else { 0 };
                // SAFETY: an open list; `dst` is in `INDIRECT_ARGUMENT`.
                unsafe {
                    warp.list.ResourceBarrier(&[transition(
                        &dst,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    warp.list.CopyBufferRegion(&back, 0, &dst, at, 24);
                    warp.list.ResourceBarrier(&[transition(
                        &dst,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    )]);
                }
                warp.submit_and_wait();
                // SAFETY: the card finished; mapped buffers.
                let (made, spent) = unsafe {
                    (back_ptr.cast::<[u32; 6]>().read_volatile(), budget_ptr.cast::<u32>().read_volatile())
                };
                seen.push((made, spent));
            }
            // The batch also charged the whole dispatch it clamped first.
            let whole = {
                let g = asked.map(|v| v.min(65_535));
                if g[2] != 0 && u64::from(g[0]) * u64::from(g[1]) > u64::from((1u32 << 20) / g[2]) {
                    0
                } else {
                    g[0] * g[1] * g[2] * 64
                }
            };
            assert_eq!(seen[1].0, seen[0].0, "{asked:?}");
            assert_eq!(seen[1].1, seen[0].1 + whole, "{asked:?}");
        }
    }

    #[test]
    fn warp_batch_clamps_as_per_record_clamping() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let pass =
            make_from(&warp.device, batch::SOURCE).expect("the batched clamp must compile on WARP");
        let kinds = [0u32, 1, 2, 10];
        let values = [
            0u32,
            1,
            3,
            100,
            65_535,
            65_536,
            1 << 20,
            1 << 24,
            (1 << 26) + 1,
            u32::MAX,
        ];
        let mut records: Vec<(u32, [u32; 5])> = Vec::new();
        for kind in kinds {
            for (i, a) in values.into_iter().enumerate() {
                for (k, b) in values.into_iter().enumerate() {
                    records.push((kind, [a, b, values[(i * 3 + k) % 4], 77, 0xABCD]));
                }
            }
        }
        let (src, src_ptr, src_gpu) = warp.shared_buffer(64 << 10);
        let (_other, other_ptr, other_gpu) = warp.shared_buffer(64 << 10);
        for (i, (_, words)) in records.iter().enumerate() {
            for (w, word) in words.iter().enumerate() {
                // SAFETY: 400 records of 32 bytes fit in 64 KiB.
                unsafe {
                    src_ptr.cast::<u32>().add(i * 8 + w).write_volatile(*word);
                    other_ptr.cast::<u32>().add(i * 8 + w).write_volatile(*word);
                }
            }
        }
        let (_budget, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (back, back_ptr, _) = warp.shared_buffer(64 << 10);
        let dst = warp.default_uav(64 << 10);
        let (_table, table_ptr, table_gpu) = warp.shared_buffer(batch::TABLE);
        for (i, (kind, _)) in records.iter().enumerate().step_by(3) {
            let offset = i as u64 * 32;
            let words = batch::words(*kind).unwrap();
            let stride = words * 4;
            let read = |p: *mut u8| -> Vec<u32> {
                // SAFETY: mapping is larger than `words * 4`.
                (0..words as usize)
                    .map(|w| unsafe { p.cast::<u32>().add(w).read_volatile() })
                    .collect()
            };
            let mut seen = Vec::new();
            for batched in [false, true] {
                // SAFETY: GPU is idle; `budget_ptr` is 256 bytes.
                unsafe { std::ptr::write_bytes(budget_ptr, 0, 256) };
                if batched {
                    batch::record(
                        &pass,
                        None,
                        &warp.list,
                        (&dst, D3D12_RESOURCE_STATE_COMMON),
                        budget_gpu,
                        [src_gpu, other_gpu, src_gpu, src_gpu],
                        table_gpu,
                    );
                    // SAFETY: `table_ptr` holds `batch::TABLE` mapped bytes.
                    let mut table = unsafe { batch::Table::new(table_ptr, 0, [1, 2, 0, 0]) };
                    assert_eq!(table.place(1 + i as u64 % 2, offset, *kind), Some(0));
                } else {
                    assert!(record_clamp_as(
                        &warp.clamp,
                        &warp.list,
                        &dst,
                        budget_gpu,
                        (&src, offset),
                        None,
                        (*kind, stride, 1),
                        0,
                    ));
                }
                // SAFETY: open list; `dst` is in `INDIRECT_ARGUMENT`.
                unsafe {
                    warp.list.ResourceBarrier(&[transition(
                        &dst,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    warp.list
                        .CopyBufferRegion(&back, 0, &dst, 0, u64::from(stride));
                    warp.list.ResourceBarrier(&[transition(
                        &dst,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    )]);
                }
                warp.submit_and_wait();
                // SAFETY: GPU finished; read clamped words and all 5 budget words.
                let budget: Vec<u32> = (0..5)
                    .map(|k| unsafe { budget_ptr.cast::<u32>().add(k).read_volatile() })
                    .collect();
                seen.push((read(back_ptr), budget));
            }
            assert_eq!(
                seen[0], seen[1],
                "record {i} of kind {kind}: {:?}",
                records[i].1
            );
        }
    }

    #[test]
    fn warp_batch_charges_every_execution() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let pass =
            make_from(&warp.device, batch::SOURCE).expect("the batched clamp must compile on WARP");
        const BUDGET: u32 = 1 << 27;
        for (times, records, filled) in [(1u32, 3u64, 2usize), (2, 1, 1), (1, 1, 1), (3, 1, 0)] {
            let (_src, src_ptr, src_gpu) = warp.shared_buffer(64 << 10);
            let (_budget, budget_ptr, budget_gpu) = warp.shared_buffer(256);
            let (back, back_ptr, _) = warp.shared_buffer(1024);
            let (_table, table_ptr, table_gpu) = warp.shared_buffer(batch::TABLE);
            let dst = warp.default_uav(64 << 10);
            batch::record(
                &pass,
                None,
                &warp.list,
                (&dst, D3D12_RESOURCE_STATE_COMMON),
                budget_gpu,
                [src_gpu; 4],
                table_gpu,
            );
            // SAFETY: GPU is idle and mappings hold these byte ranges.
            let mut table = unsafe {
                std::ptr::write_bytes(budget_ptr, 0, 256);
                for r in 0..records {
                    for (w, word) in [1u32 << 24, 4, 5, 6].into_iter().enumerate() {
                        src_ptr
                            .cast::<u32>()
                            .add(r as usize * 4 + w)
                            .write_volatile(word);
                    }
                }
                batch::Table::new(table_ptr, 0, [1, 0, 0, 0])
            };
            for _ in 0..times {
                for r in 0..records {
                    assert_eq!(
                        table.place(1, r * 16, 0),
                        Some(r * u64::from(batch::SLOT))
                    );
                }
            }
            // SAFETY: open list; `dst` is in `INDIRECT_ARGUMENT`.
            unsafe {
                warp.list.ResourceBarrier(&[transition(
                    &dst,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                warp.list.CopyBufferRegion(&back, 0, &dst, 0, 256);
            }
            warp.submit_and_wait();
            // SAFETY: GPU finished; mapped buffers.
            let (spent, out): (u32, Vec<u32>) = unsafe {
                (
                    budget_ptr.cast::<u32>().read_volatile(),
                    (0..records as usize)
                        .map(|r| {
                            back_ptr
                                .cast::<u32>()
                                .add(r * batch::SLOT as usize / 4)
                                .read_volatile()
                        })
                        .collect(),
                )
            };
            assert_eq!(
                out.iter().filter(|&&v| v == 1 << 24).count(),
                filled,
                "{times} times {records}: {out:?}"
            );
            assert!(out.iter().all(|&v| v == 0 || v == 1 << 24));
            assert_eq!(spent, BUDGET.min((1 << 26) * times * records as u32));
        }
    }

    #[test]
    fn host_list_batches_and_respects_argument_writes() {
        let Some(host) = super::host() else {
            return;
        };
        let _ = host.log_messages();
        let Ok(list) = host.new_list() else {
            return;
        };
        let worker = compile_cs(&host.device, WORKER_CS).expect("worker shader must compile");
        const WRITER_CS: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer args : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    args.Store3(0, uint3(99, 1, 1));
    args.Store3(32, uint3(5, 1, 1));
}
"#;
        let writer = compile_cs(&host.device, WRITER_CS).expect("writer shader must compile");
        let sig_arg = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE(2),
            ..Default::default()
        };
        let sig_desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 12,
            NumArgumentDescs: 1,
            pArgumentDescs: &sig_arg,
            NodeMask: 0,
        };
        let mut signature: Option<ID3D12CommandSignature> = None;
        // SAFETY: valid single-argument dispatch signature.
        unsafe {
            host.device
                .CreateCommandSignature(&sig_desc, None::<&ID3D12RootSignature>, &mut signature)
                .unwrap();
        }
        let signature = signature.unwrap();

        let mut sources = Vec::new();
        let mut ptrs = Vec::new();
        for first in [1u32, 100] {
            let Some((buffer, ptr)) = host.shared_buffer(1024) else {
                return;
            };
            for i in 0..16u32 {
                for (w, word) in [first + i, 1, 1].into_iter().enumerate() {
                    // SAFETY: inside the 1024-byte mapping.
                    unsafe { ptr.cast::<u32>().add(i as usize * 8 + w).write_volatile(word) };
                }
            }
            sources.push(buffer);
            ptrs.push(ptr);
        }
        let Some((hits_buf, hits_ptr)) = host.shared_buffer(256) else {
            return;
        };
        // SAFETY: live buffers.
        let (hits_gpu, args0_gpu) =
            unsafe { (hits_buf.GetGPUVirtualAddress(), sources[0].GetGPUVirtualAddress()) };

        // Part 1: 12 batches across two submissions (> BATCHES = 8) execute accurately.
        for _ in 0..2 {
            // SAFETY: GPU is idle; mapped buffer.
            unsafe { std::ptr::write_bytes(hits_ptr, 0, 256) };
            let mut expected = 0;
            for k in 0..12u32 {
                let (mut table, scratch) = open_batch(
                    &list,
                    (1, &sources[0]),
                    &[(1, sources[0].clone()), (2, sources[1].clone())],
                )
                .unwrap();
                // SAFETY: open list with live PSO/root and UAV.
                unsafe {
                    list.list.SetComputeRootSignature(&worker.root);
                    list.list.SetPipelineState(&worker.pso);
                    list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
                }
                for (id, record) in [(1u64, 3 + k % 4), (2, 5), (1, 0), (2, 5)] {
                    let at = table.place(id, u64::from(record) * 32, 2).unwrap();
                    // SAFETY: open list; clamped slot in `scratch`.
                    unsafe { list.list.ExecuteIndirect(&signature, 1, &scratch, at, None, 0) };
                    expected += record + if id == 1 { 1 } else { 100 };
                }
            }
            list.close();
            assert_eq!(host.log_messages(), None, "debug layer found an error");
            host.execute(&[&list]);
            list.reset();
            // SAFETY: GPU finished; mapped buffer.
            let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
            assert_eq!(hits, expected, "every batched execution must run");
        }

        // Part 2: A record written by a command in the same list must not be
        // clamped before that command runs, and a record read before that
        // command must not observe its later overwrite.
        // SAFETY: GPU is idle; set offset 0 -> [2, 1, 1], offset 32 -> [0, 1, 1].
        unsafe {
            std::ptr::write_bytes(hits_ptr, 0, 256);
            ptrs[0].cast::<u32>().write_volatile(2);
            ptrs[0].cast::<u32>().add(8).write_volatile(0);
        }
        let (mut b1, s1) = open_batch(&list, (1, &sources[0]), &[]).unwrap();
        let at1 = b1.place(1, 0, 2).unwrap();
        // SAFETY: open list; execute dispatch #1 before writer runs.
        unsafe {
            list.list.SetComputeRootSignature(&worker.root);
            list.list.SetPipelineState(&worker.pso);
            list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            list.list.ExecuteIndirect(&signature, 1, &s1, at1, None, 0);
        }
        // Shader write to `sources[0]` mid-list (transitions `BUFFER_READ -> BUFFER_WRITE`).
        list.begin_command();
        list.buffer_state(&sources[0], crate::host::BUFFER_WRITE);
        // SAFETY: open list; `sources[0]` is in `UNORDERED_ACCESS`.
        unsafe {
            list.list.SetComputeRootSignature(&writer.root);
            list.list.SetPipelineState(&writer.pso);
            list.list.SetComputeRootUnorderedAccessView(0, args0_gpu);
            list.list.Dispatch(1, 1, 1);
        }
        // New batch opened AFTER the write transitions `sources[0]` back to
        // `BUFFER_READ` and clamps the newly written [5, 1, 1] and [99, 1, 1].
        let (mut b2, s2) = open_batch(&list, (1, &sources[0]), &[]).unwrap();
        let at2_new = b2.place(1, 32, 2).unwrap();
        let at2_overwritten = b2.place(1, 0, 2).unwrap();
        // SAFETY: open list; execute both post-write indirect dispatches.
        unsafe {
            list.list.SetComputeRootSignature(&worker.root);
            list.list.SetPipelineState(&worker.pso);
            list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            list.list.ExecuteIndirect(&signature, 1, &s2, at2_new, None, 0);
            list.list
                .ExecuteIndirect(&signature, 1, &s2, at2_overwritten, None, 0);
        }
        list.close();
        assert_eq!(host.log_messages(), None, "debug layer found an error");
        host.execute(&[&list]);
        list.reset();
        // SAFETY: GPU finished; mapped buffer.
        let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
        assert_eq!(
            hits,
            2 + 5 + 99,
            "pre-write dispatch must see 2, post-write dispatches must see 5 and 99"
        );
    }
}

/// What one small draw costs this card, bare and with one thing changed
/// between every two draws: a measurement, not a check (it asserts only
/// that the card answered). The timing run of the lit scene (run 187) has
/// some 11,000 small commands a frame at 5 to 16 microseconds each, and no
/// log says whether that is what we put around a command or what the card
/// takes for one. Each variant here is 10,000 one-triangle draws into a
/// 2560x1440 target, timed on the card by one pair of timestamps around
/// the whole batch (not one per command, which would time the stamps).
///
/// Run by name, no game needed:
/// `cargo test -p victory-gpu --release -- --ignored bare_command_cost --nocapture`
#[cfg(test)]
mod bare_cost {
    use windows::Win32::Foundation::{HANDLE, RECT};
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, s};

    use crate::host::{compile, transition};

    /// Draws in a batch.
    const DRAWS: u32 = 10_000;
    const WIDTH: u32 = 2560;
    const HEIGHT: u32 = 1440;

    /// One small triangle in the middle of the target (about 180 pixels),
    /// and two pixel programs that read one texel of a texture through a
    /// table, so that the view heap set is in use.
    const DRAW: &str = r#"
#define RS "DescriptorTable(SRV(t0))"
Texture2D<float4> image : register(t0);
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float2 p = float2((i << 1) & 2, i & 2);
    return float4(p * 0.02 - 0.01, 0.5, 1.0);
}
[RootSignature(RS)]
float4 first(float4 at : SV_Position) : SV_Target {
    return image.Load(int3(0, 0, 0));
}
[RootSignature(RS)]
float4 second(float4 at : SV_Position) : SV_Target {
    return 1.0 - image.Load(int3(0, 0, 0));
}
"#;

    /// A compute pass of next to nothing, as our clamp of an indirect
    /// record is: one group of one thread that writes one word.
    const WORK: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer words : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void work() {
    words.Store(0, words.Load(0) + 1);
}
"#;

    /// What changes between every two draws of a batch.
    #[derive(Clone, Copy, PartialEq)]
    enum Between {
        /// Nothing.
        Nothing,
        /// The pipeline: two alternate.
        Pipeline,
        /// A second texture goes from target to shader read and back.
        BarrierPair,
        /// The depth texture bound for testing goes from write to read or
        /// back.
        DepthMove,
        /// The pair of descriptor heaps: two pairs alternate.
        Heaps,
        /// The colour target: two alternate.
        Targets,
        /// A compute pass of ours of one group, and the pipeline back.
        Compute,
        /// The same between two waits for every earlier shader write, as
        /// the clamp records them.
        ComputeWithWaits,
    }

    struct Rig {
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        root: ID3D12RootSignature,
        pipelines: [ID3D12PipelineState; 2],
        work_root: ID3D12RootSignature,
        work: ID3D12PipelineState,
        words: ID3D12Resource,
        other: ID3D12Resource,
        depth: ID3D12Resource,
        /// Kept alive: the views below name them.
        _kept: Vec<ID3D12Resource>,
        _target_heaps: [ID3D12DescriptorHeap; 2],
        heap_pairs: [[Option<ID3D12DescriptorHeap>; 2]; 2],
        tables: [D3D12_GPU_DESCRIPTOR_HANDLE; 2],
        targets: [D3D12_CPU_DESCRIPTOR_HANDLE; 2],
        #[allow(dead_code)]
        depth_written: D3D12_CPU_DESCRIPTOR_HANDLE,
        depth_tested: D3D12_CPU_DESCRIPTOR_HANDLE,
        stamps: ID3D12QueryHeap,
        back: ID3D12Resource,
        card: String,
    }

    fn texture(
        device: &ID3D12Device,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain texture creation.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .unwrap();
        }
        out.unwrap()
    }

    fn buffer(
        device: &ID3D12Device,
        size: u64,
        kind: D3D12_HEAP_TYPE,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: kind,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain buffer creation.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .unwrap();
        }
        out.unwrap()
    }

    fn heap(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, count: u32, visible: bool) -> ID3D12DescriptorHeap {
        let flags = if visible {
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
        } else {
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE
        };
        // SAFETY: plain heap creation.
        unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: count,
                    Flags: flags,
                    NodeMask: 0,
                })
                .unwrap()
        }
    }

    fn pipeline(device: &ID3D12Device, root: &ID3D12RootSignature, vs: &[u8], ps: &[u8]) -> ID3D12PipelineState {
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        // SAFETY: the description points at live data and never releases
        // its pointer to the root signature.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                VS: code(vs),
                PS: code(ps),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Depth is tested and never written, so the texture may be
                // in the write state or in the read state under one view.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT_D32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            device.CreateGraphicsPipelineState(&desc).unwrap()
        }
    }

    impl Rig {
        /// The default adapter, as the layer takes it; `None` without one
        /// or on a software adapter.
        fn new() -> Option<Self> {
            let vs = compile(DRAW, s!("corner"), s!("vs_5_1")).ok()?;
            let ps = [
                compile(DRAW, s!("first"), s!("ps_5_1")).ok()?,
                compile(DRAW, s!("second"), s!("ps_5_1")).ok()?,
            ];
            let cs = compile(WORK, s!("work"), s!("cs_5_1")).ok()?;
            // SAFETY: plain object creation on a device of our own; the
            // views are made in heaps that live as long as the rig.
            unsafe {
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                let desc = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                    .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
                    .ok()?
                    .cast::<IDXGIAdapter1>()
                    .ok()?
                    .GetDesc1()
                    .ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    return None;
                }
                let card = String::from_utf16_lossy(&desc.Description)
                    .trim_end_matches('\0')
                    .to_owned();
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;

                let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs[..]).ok()?;
                let pipelines = [
                    pipeline(&device, &root, &vs, &ps[0]),
                    pipeline(&device, &root, &vs, &ps[1]),
                ];
                let work_root: ID3D12RootSignature = device.CreateRootSignature(0, &cs[..]).ok()?;
                let work: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&work_root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: cs.as_ptr().cast(),
                            BytecodeLength: cs.len(),
                        },
                        ..Default::default()
                    })
                    .ok()?;

                let size = (WIDTH, HEIGHT);
                let colour = |state| texture(&device, size, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, state);
                let target = [
                    colour(D3D12_RESOURCE_STATE_RENDER_TARGET),
                    colour(D3D12_RESOURCE_STATE_RENDER_TARGET),
                ];
                let other = colour(D3D12_RESOURCE_STATE_RENDER_TARGET);
                let depth = texture(
                    &device,
                    size,
                    DXGI_FORMAT_D32_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                );
                let image = texture(
                    &device,
                    (4, 4),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                );
                let words = buffer(
                    &device,
                    64 << 10,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let back = buffer(
                    &device,
                    16,
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let mut stamps: Option<ID3D12QueryHeap> = None;
                device
                    .CreateQueryHeap(
                        &D3D12_QUERY_HEAP_DESC {
                            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                            Count: 2,
                            NodeMask: 0,
                        },
                        &mut stamps,
                    )
                    .ok()?;
                let stamps = stamps?;

                // Target and depth views.
                let rtvs = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, false);
                let rtv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
                let mut targets = [rtvs.GetCPUDescriptorHandleForHeapStart(); 2];
                targets[1].ptr += rtv_step;
                device.CreateRenderTargetView(&target[0], None, targets[0]);
                device.CreateRenderTargetView(&target[1], None, targets[1]);
                let dsvs = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2, false);
                let dsv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
                let depth_written = dsvs.GetCPUDescriptorHandleForHeapStart();
                let mut depth_tested = depth_written;
                depth_tested.ptr += dsv_step;
                device.CreateDepthStencilView(&depth, None, depth_written);
                let tested = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: DXGI_FORMAT_D32_FLOAT,
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    Flags: D3D12_DSV_FLAG_READ_ONLY_DEPTH,
                    ..Default::default()
                };
                device.CreateDepthStencilView(&depth, Some(&tested), depth_tested);

                // Two pairs of shader-visible heaps: views (one view of the
                // small texture each) and samplers (none used).
                let view_heaps = [
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true),
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true),
                ];
                let sampler_heaps = [
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 1, true),
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 1, true),
                ];
                for views in &view_heaps {
                    device.CreateShaderResourceView(&image, None, views.GetCPUDescriptorHandleForHeapStart());
                }
                let tables = [
                    view_heaps[0].GetGPUDescriptorHandleForHeapStart(),
                    view_heaps[1].GetGPUDescriptorHandleForHeapStart(),
                ];
                let heap_pairs = [
                    [Some(view_heaps[0].clone()), Some(sampler_heaps[0].clone())],
                    [Some(view_heaps[1].clone()), Some(sampler_heaps[1].clone())],
                ];

                // The first list: both targets and the depth texture cleared.
                list.ClearRenderTargetView(targets[0], &[0.0; 4], None);
                list.ClearRenderTargetView(targets[1], &[0.0; 4], None);
                list.ClearDepthStencilView(depth_written, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                let [first_target, second_target] = target;
                let mut rig = Rig {
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    root,
                    pipelines,
                    work_root,
                    work,
                    words,
                    other,
                    depth,
                    _kept: vec![first_target, second_target, image],
                    _target_heaps: [rtvs, dsvs],
                    heap_pairs,
                    tables,
                    targets,
                    depth_written,
                    depth_tested,
                    stamps,
                    back,
                    card,
                };
                rig.finish();
                Some(rig)
            }
        }

        /// Closes the open list, runs it, waits for the card and opens the
        /// list again.
        fn finish(&mut self) {
            self.submitted += 1;
            // SAFETY: our list, queue and fence; the allocator is reset
            // only after the card finished everything recorded from it.
            unsafe {
                self.list.Close().unwrap();
                let run: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(run)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence.SetEventOnCompletion(self.submitted, self.event).unwrap();
                WaitForSingleObject(self.event, INFINITE);
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }

        /// What every list starts with: a new list has nothing set.
        fn begin(&self) {
            let l = &self.list;
            // SAFETY: an open list and live objects and views.
            unsafe {
                l.SetDescriptorHeaps(&self.heap_pairs[0]);
                l.SetGraphicsRootSignature(&self.root);
                l.SetPipelineState(&self.pipelines[0]);
                l.SetGraphicsRootDescriptorTable(0, self.tables[0]);
                l.OMSetRenderTargets(1, Some(&self.targets[0]), false, Some(&self.depth_tested));
                l.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: WIDTH as f32,
                    Height: HEIGHT as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                l.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: WIDTH as i32,
                    bottom: HEIGHT as i32,
                }]);
                // A triangle list.
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            }
        }

        /// One batch of [`DRAWS`] draws in `lists` lists run one by one,
        /// with `between` recorded before every draw: the microseconds a
        /// draw took on the card, and the milliseconds recording took.
        fn batch(&mut self, between: Between, lists: u32) -> (f64, f64) {
            let (target, read, written, tested) = (
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_DEPTH_READ,
            );
            let started = std::time::Instant::now();
            let mut drawn = 0u32;
            for part in 0..lists {
                let l = &self.list;
                // SAFETY: an open list; our query heap; live objects.
                unsafe {
                    if part == 0 {
                        l.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    }
                }
                self.begin();
                // SAFETY: an open list with everything set; live objects.
                // Every state moved is moved back within the batch (the
                // draws of a list are an even number).
                unsafe {
                    for _ in 0..DRAWS / lists {
                        let odd = (drawn % 2) as usize;
                        match between {
                            Between::Nothing => {}
                            Between::Pipeline => l.SetPipelineState(&self.pipelines[odd]),
                            Between::BarrierPair => {
                                l.ResourceBarrier(&[transition(&self.other, target, read)]);
                                l.ResourceBarrier(&[transition(&self.other, read, target)]);
                            }
                            Between::DepthMove => {
                                let (from, to) = if odd == 0 { (written, tested) } else { (tested, written) };
                                l.ResourceBarrier(&[transition(&self.depth, from, to)]);
                            }
                            Between::Heaps => {
                                l.SetDescriptorHeaps(&self.heap_pairs[odd]);
                                l.SetGraphicsRootDescriptorTable(0, self.tables[odd]);
                            }
                            Between::Targets => {
                                l.OMSetRenderTargets(1, Some(&self.targets[odd]), false, Some(&self.depth_tested));
                            }
                            Between::Compute | Between::ComputeWithWaits => {
                                let waits = between == Between::ComputeWithWaits;
                                if waits {
                                    l.ResourceBarrier(&[super::uav_barrier()]);
                                }
                                l.SetComputeRootSignature(&self.work_root);
                                l.SetPipelineState(&self.work);
                                l.SetComputeRootUnorderedAccessView(0, self.words.GetGPUVirtualAddress());
                                l.Dispatch(1, 1, 1);
                                if waits {
                                    l.ResourceBarrier(&[super::uav_barrier()]);
                                }
                                l.SetPipelineState(&self.pipelines[0]);
                            }
                        }
                        l.DrawInstanced(3, 1, 0, 0);
                        drawn += 1;
                    }
                    if part + 1 < lists {
                        // The next list of the batch: this one is sent on
                        // its own and the list is opened again at once
                        // (the allocator is not reset before the card is
                        // done with all of them).
                        l.Close().unwrap();
                        let run: ID3D12CommandList = l.cast().unwrap();
                        self.queue.ExecuteCommandLists(&[Some(run)]);
                        l.Reset(&self.allocator, None).unwrap();
                    } else {
                        l.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                        l.ResolveQueryData(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.back, 0);
                    }
                }
            }
            let recording = started.elapsed().as_secs_f64() * 1e3;
            self.finish();
            let mut data = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: 16 };
            // SAFETY: a read-back buffer the finished list resolved two
            // timestamps into.
            let ticks = unsafe {
                self.back.Map(0, Some(&range), Some(&mut data)).unwrap();
                let stamps = std::slice::from_raw_parts(data.cast::<u64>(), 2).to_vec();
                self.back.Unmap(0, None);
                stamps[1].saturating_sub(stamps[0])
            };
            // SAFETY: a plain query of our queue.
            let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1).max(1);
            (ticks as f64 * 1e6 / frequency as f64 / f64::from(drawn.max(1)), recording)
        }
    }

    #[test]
    #[ignore = "a measurement on the card: run it by name with --ignored --nocapture"]
    fn bare_command_cost() {
        let Some(mut rig) = Rig::new() else {
            eprintln!("no hardware adapter, or our shaders did not compile; skipped");
            return;
        };
        eprintln!("bare command cost on {}: {DRAWS} one-triangle draws into {WIDTH}x{HEIGHT}, three batches each", rig.card);
        // The first batch pays for whatever the driver does at first use.
        rig.batch(Between::Nothing, 1);
        let variants = [
            ("(a) nothing changes between draws", Between::Nothing, 1),
            ("(b) another pipeline every draw", Between::Pipeline, 1),
            ("(c) a barrier pair on a second texture every draw", Between::BarrierPair, 1),
            ("(d) the tested depth texture moved between write and read every draw", Between::DepthMove, 1),
            ("(e) another pair of descriptor heaps every draw", Between::Heaps, 1),
            ("(f) another colour target every draw", Between::Targets, 1),
            ("(g) nothing changes, in 100 lists run one by one", Between::Nothing, 100),
            ("(h) a compute pass of ours of one group before every draw", Between::Compute, 1),
            ("(i) the same pass between two waits for earlier shader writes", Between::ComputeWithWaits, 1),
        ];
        let mut least = Vec::new();
        for (name, between, lists) in variants {
            let mut runs: Vec<(f64, f64)> = (0..3).map(|_| rig.batch(between, lists)).collect();
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            eprintln!(
                "{name}: {:.2} microseconds a draw on the card (the three: {:.2}, {:.2}, {:.2}); recording took {:.1} ms",
                runs[0].0, runs[0].0, runs[1].0, runs[2].0, runs[0].1
            );
            least.push(runs[0].0);
        }
        assert!(least.iter().all(|us| us.is_finite() && *us > 0.0), "the card gave no time for a batch");
    }
}
