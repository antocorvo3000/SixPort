//! The title's barriers as the host records them, and what can be left out
//! of them without changing what any command sees.
//!
//! The title passes enhanced barriers: groups `(type, count, barriers)` of
//! global (16-byte), texture (64-byte) and buffer (40-byte) barriers, each
//! starting with the stages and accesses before and after it. Until now
//! every call became one wait for every earlier shader write (a global
//! unordered-access barrier), whatever it held: some 700 a frame, each
//! draining the card. Three switches, each off by default:
//!
//! - `VICTORY_GROUP_WAITS=1`: the groups are read, and the wait is recorded
//!   only if one of their barriers orders something: an access before that
//!   writes (or is "any", or cannot be read), or a read before a write
//!   after. Barriers with nothing before them (no stages, or no access) and
//!   barriers between reads order nothing and record nothing.
//! - `VICTORY_GROUP_NARROW=1` (with the above): where every barrier that
//!   orders something is on a texture with a host resource, the wait is an
//!   unordered-access barrier on those textures, not on every resource.
//! - `VICTORY_WAIT_MERGE=1`: a wait for every earlier shader write that
//!   follows another with nothing recorded in between (no title call that
//!   reaches the host list) is left out: the earlier one already ordered
//!   all there was.
//!
//! And `VICTORY_BUFFERS_STAY=1` (in `host`): the host copies of title
//! memory stay in their state between the lists of one submission, and are
//! moved back to the common state once, after its last list, not by every
//! list and out again by the next list's prelude.
//!
//! Per frame the log counts the barriers by kind and the waits recorded,
//! left out and narrowed.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The stages a barrier waits for or blocks (`D3D12_BARRIER_SYNC`).
pub(crate) const SYNC_NONE: u32 = 0;
/// The split flag of a barrier's stages: one half of a split barrier.
pub(crate) const SYNC_SPLIT: u32 = 0x8000_0000;
/// Every stage value the host knows (through copies of acceleration
/// structures), and the split flag.
const SYNC_KNOWN: u32 = 0x01F0_FFFF | SYNC_SPLIT;

/// "Any access" (`D3D12_BARRIER_ACCESS_COMMON`).
pub(crate) const ACCESS_COMMON: u32 = 0;
/// No access (`D3D12_BARRIER_ACCESS_NO_ACCESS`).
pub(crate) const ACCESS_NONE: u32 = 0x8000_0000;
/// Accesses that write: render target 0x8, unordered access 0x10, depth
/// write 0x20, stream output 0x100, copy destination 0x400, resolve
/// destination 0x1000, acceleration structure write 0x8000, video decode,
/// process and encode writes.
pub(crate) const ACCESS_WRITES: u32 = 0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000 | 0x8000 | 0x4_0000 | 0x10_0000 | 0x40_0000;
/// Accesses that only read: vertex 0x1, constant 0x2, index 0x4, depth
/// read 0x40, shader resource 0x80, indirect argument 0x200, copy source
/// 0x800, resolve source 0x2000, acceleration structure read 0x4000,
/// shading rate 0x1_0000, video reads.
pub(crate) const ACCESS_READS: u32 =
    0x1 | 0x2 | 0x4 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000 | 0x4000 | 0x1_0000 | 0x2_0000 | 0x8_0000 | 0x20_0000;

/// A barrier group's type (`D3D12_BARRIER_TYPE`).
pub(crate) const GLOBAL: u32 = 0;
pub(crate) const TEXTURE: u32 = 1;
pub(crate) const BUFFER: u32 = 2;

/// The size of one barrier of each group type, as the title lays them out.
pub(crate) const fn barrier_bytes(kind: u32) -> Option<usize> {
    match kind {
        GLOBAL => Some(16),
        TEXTURE => Some(64),
        BUFFER => Some(40),
        _ => None,
    }
}

/// Where a texture's or buffer's resource lies in its barrier.
pub(crate) const fn resource_at(kind: u32) -> Option<usize> {
    match kind {
        TEXTURE => Some(24),
        BUFFER => Some(16),
        _ => None,
    }
}

/// What a barrier orders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// Nothing before it: no stages, or no access.
    NothingBefore,
    /// Reads before, reads (or no access) after.
    ReadRead,
    /// Reads before, a write (or any access) after.
    ReadWrite,
    /// A write (or any access) before.
    Written,
    /// A split half, or values the host does not know: ordered as a write.
    Unknown,
}

impl Order {
    /// Whether the barrier needs earlier work to be done first.
    pub(crate) fn waits(self) -> bool {
        matches!(self, Order::ReadWrite | Order::Written | Order::Unknown)
    }
}

fn reads_only(access: u32) -> bool {
    access == ACCESS_NONE || (access != ACCESS_COMMON && access & !ACCESS_READS == 0)
}

/// What a barrier with these stages and accesses orders.
pub(crate) fn order(sync_before: u32, sync_after: u32, access_before: u32, access_after: u32) -> Order {
    let known_access = |a: u32| a == ACCESS_NONE || a & !(ACCESS_READS | ACCESS_WRITES) == 0;
    if sync_before & !SYNC_KNOWN != 0
        || sync_after & !SYNC_KNOWN != 0
        || !known_access(access_before)
        || !known_access(access_after)
        || sync_before & SYNC_SPLIT != 0
        || sync_after & SYNC_SPLIT != 0
    {
        return Order::Unknown;
    }
    if sync_before == SYNC_NONE || access_before == ACCESS_NONE {
        return Order::NothingBefore;
    }
    if !reads_only(access_before) {
        return Order::Written;
    }
    if reads_only(access_after) { Order::ReadRead } else { Order::ReadWrite }
}

/// One barrier read from a group: its type, what it orders and its
/// resource (null for global barriers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Read {
    pub(crate) kind: u32,
    pub(crate) order: Order,
    pub(crate) resource: usize,
    /// The stages it waits for and blocks (`D3D12_BARRIER_SYNC`).
    pub(crate) before: u32,
    pub(crate) after: u32,
}

/// The most barriers read from one call; a call with more is ordered as a
/// write without being read.
const MOST: usize = 4096;

/// The barriers of `count` groups at `groups`, or `None` where a group
/// cannot be read (an unknown type, a null pointer, too many barriers).
///
/// # Safety
/// `groups` must point at `count` groups of 16 bytes, each naming `count`
/// barriers of its type, as the title passes them.
pub(crate) unsafe fn read(count: u32, groups: *const u8) -> Option<Vec<Read>> {
    if groups.is_null() {
        return None;
    }
    let mut out = Vec::new();
    for g in 0..count as usize {
        // SAFETY: inside the groups (caller).
        let (kind, n, barriers) = unsafe {
            let at = groups.add(g * 16);
            (
                at.cast::<u32>().read_unaligned(),
                at.add(4).cast::<u32>().read_unaligned() as usize,
                at.add(8).cast::<*const u8>().read_unaligned(),
            )
        };
        let size = barrier_bytes(kind)?;
        if n == 0 {
            continue;
        }
        if barriers.is_null() || out.len() + n > MOST {
            return None;
        }
        for b in 0..n {
            // SAFETY: inside the group's barriers (caller).
            let (words, resource) = unsafe {
                let at = barriers.add(b * size);
                let w = |i: usize| at.add(i * 4).cast::<u32>().read_unaligned();
                let resource = resource_at(kind).map_or(0, |r| at.add(r).cast::<usize>().read_unaligned());
                ([w(0), w(1), w(2), w(3)], resource)
            };
            out.push(Read {
                kind,
                order: order(words[0], words[1], words[2], words[3]),
                resource,
                before: words[0],
                after: words[1],
            });
        }
    }
    Some(out)
}

/// What a call's barriers need recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Nothing: no barrier orders anything.
    None,
    /// An unordered-access barrier on each of these textures (title
    /// resources).
    Textures(Vec<usize>),
    /// A wait for every earlier shader write.
    All,
}

/// The wait `barriers` need (`None`: they could not be read), with `narrow`
/// on textures where every barrier that waits is a texture's.
pub(crate) fn wait_for(barriers: Option<&[Read]>, narrow: bool) -> Wait {
    let Some(barriers) = barriers else {
        return Wait::All;
    };
    let waiting: Vec<&Read> = barriers.iter().filter(|b| b.order.waits()).collect();
    if waiting.is_empty() {
        return Wait::None;
    }
    if narrow && waiting.iter().all(|b| b.kind == TEXTURE && b.resource != 0) {
        let mut textures: Vec<usize> = waiting.iter().map(|b| b.resource).collect();
        textures.sort_unstable();
        textures.dedup();
        return Wait::Textures(textures);
    }
    Wait::All
}

/// The stages (`D3D12_BARRIER_SYNC`) the host knows by name.
pub(crate) mod sync {
    pub(crate) const ALL: u32 = 0x1;
    pub(crate) const DRAW: u32 = 0x2;
    pub(crate) const INDEX_INPUT: u32 = 0x4;
    pub(crate) const VERTEX_SHADING: u32 = 0x8;
    pub(crate) const PIXEL_SHADING: u32 = 0x10;
    pub(crate) const DEPTH_STENCIL: u32 = 0x20;
    pub(crate) const RENDER_TARGET: u32 = 0x40;
    pub(crate) const COMPUTE_SHADING: u32 = 0x80;
    pub(crate) const ALL_SHADING: u32 = 0x1000;
    pub(crate) const NON_PIXEL_SHADING: u32 = 0x2000;
    pub(crate) const CLEAR_UNORDERED_ACCESS_VIEW: u32 = 0x8000;
    /// Stages of a draw: the host may run any of them in another stage of
    /// a draw (vertex work as mesh shaders), so they are all one.
    pub(crate) const DRAWING: u32 = DRAW | INDEX_INPUT | VERTEX_SHADING | PIXEL_SHADING | DEPTH_STENCIL | RENDER_TARGET;
    /// Stages that run compute shaders, or host clears that may.
    pub(crate) const COMPUTING: u32 = COMPUTE_SHADING | CLEAR_UNORDERED_ACCESS_VIEW;
    /// Every stage a narrowed wait may name; anything else (copies,
    /// resolves, indirect arguments, ray tracing, video, acceleration
    /// structures) keeps the wait for everything.
    pub(crate) const NARROWABLE: u32 = ALL | DRAWING | COMPUTING | ALL_SHADING | NON_PIXEL_SHADING;
}

/// One side of a narrowed wait: the host stages that cover the title's
/// `stages`, or `None` where it must wait for everything.
fn host_stages(stages: u32) -> Option<u32> {
    use sync::*;
    if stages & !NARROWABLE != 0 || stages == SYNC_NONE {
        return None;
    }
    if stages & ALL != 0 {
        return Some(ALL);
    }
    let mut out = 0;
    if stages & DRAWING != 0 {
        out |= DRAW;
    }
    if stages & COMPUTING != 0 {
        out |= COMPUTING;
    }
    if stages & ALL_SHADING != 0 {
        out |= ALL_SHADING | CLEAR_UNORDERED_ACCESS_VIEW;
    }
    if stages & NON_PIXEL_SHADING != 0 {
        out |= NON_PIXEL_SHADING | CLEAR_UNORDERED_ACCESS_VIEW;
    }
    Some(out)
}

/// The stages `(before, after)` a wait for earlier shader writes needs for
/// `barriers` (`VICTORY_GROUP_STAGES=1`): those of the barriers that order
/// something, a draw's stages taken together and compute with the host's
/// clears. `None` (wait for everything, as before) where they could not be
/// read, one is split or unknown, nothing waits, or a stage is not a
/// shader's (copies, resolves, indirect arguments: the host does those its
/// own ways, and the clamps of indirect arguments must find every write
/// done).
pub(crate) fn stages_for(barriers: Option<&[Read]>) -> Option<(u32, u32)> {
    let (mut before, mut after) = (0u32, 0u32);
    let mut any = false;
    for b in barriers?.iter().filter(|b| b.order.waits()) {
        if b.order == Order::Unknown {
            return None;
        }
        before |= b.before;
        after |= b.after;
        any = true;
    }
    if !any {
        return None;
    }
    Some((host_stages(before)?, host_stages(after)?))
}

/// What a narrowed wait's stages are, for the line.
pub(crate) fn stages_kind((before, after): (u32, u32)) -> N {
    use sync::*;
    let both = before | after;
    if both & (ALL | ALL_SHADING | NON_PIXEL_SHADING) != 0 || both & DRAW != 0 && both & COMPUTE_SHADING != 0 {
        N::StagesMixed
    } else if both & DRAW != 0 {
        N::StagesDraws
    } else {
        N::StagesCompute
    }
}

/// Which way a wait across or wider goes, for the line: compute before and
/// draws after, draws before and compute after, a side naming every stage
/// or every shader, or both kinds on one side (several barriers of one call
/// taken together, or one barrier naming both).
pub(crate) fn mixed_kind((before, after): (u32, u32)) -> N {
    use sync::*;
    let wide = ALL | ALL_SHADING | NON_PIXEL_SHADING;
    if (before | after) & wide != 0 {
        N::MixedWide
    } else if before & DRAW == 0 && after & COMPUTE_SHADING == 0 {
        N::MixedComputeToDraws
    } else if before & COMPUTE_SHADING == 0 && after & DRAW == 0 {
        N::MixedDrawsToCompute
    } else {
        N::MixedBoth
    }
}

/// Whether a wait with both kinds on one side comes from barriers that each
/// alone go one way only (compute to compute, draws to draws, or one across),
/// so that one global barrier each would hold back less than their union.
pub(crate) fn mixed_splits(barriers: Option<&[Read]>) -> bool {
    let Some(barriers) = barriers else {
        return false;
    };
    let mut ways = 0;
    for b in barriers.iter().filter(|b| b.order.waits()) {
        let Some(s) = host_stages(b.before).zip(host_stages(b.after)) else {
            return false;
        };
        if matches!(stages_kind(s), N::StagesMixed) && !matches!(mixed_kind(s), N::MixedComputeToDraws | N::MixedDrawsToCompute) {
            return false;
        }
        ways += 1;
    }
    ways > 1
}

/// `VICTORY_GROUP_STAGES=1` (default off): a barrier call that waits for
/// every earlier shader write waits instead, where the card takes enhanced
/// barriers, for the shader writes of the stages its barriers name before
/// them, and holds back only the stages they name after: one global
/// barrier on unordered access (what the wait for every shader write
/// orders), with the stages of [`stages_for`]. A wait from compute to
/// compute no longer drains the draws in flight, nor one between draws the
/// compute work.
pub(crate) fn group_stages() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_GROUP_STAGES"))
}

fn switch(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

#[cfg(test)]
thread_local! {
    static LEAN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static BUFFERS_STAY_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_lean_for_test<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            LEAN_IN_TEST.with(|c| c.set(self.0));
        }
    }
    let prev = LEAN_IN_TEST.with(|c| c.replace(Some(on)));
    let _reset = Reset(prev);
    f()
}

#[cfg(test)]
pub(crate) fn with_buffers_stay_for_test<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            BUFFERS_STAY_IN_TEST.with(|c| c.set(self.0));
        }
    }
    let prev = BUFFERS_STAY_IN_TEST.with(|c| c.replace(Some(on)));
    let _reset = Reset(prev);
    f()
}

/// `VICTORY_CARD_BARRIERS_LEAN=1`: turns on buffer state carrying across lists,
/// per-resource UAV barrier tracking (replacing full card drains when written
/// resources are known), and expanded single-list indirect clamp batching.
pub(crate) fn lean() -> bool {
    #[cfg(test)]
    if let Some(on) = LEAN_IN_TEST.with(|c| c.get()) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_CARD_BARRIERS_LEAN"))
}

pub(crate) fn lean_or(name: &str) -> bool {
    match std::env::var_os(name) {
        Some(v) => v == "1",
        None => lean(),
    }
}

/// `VICTORY_GROUP_WAITS=1`: see the module.
pub(crate) fn group_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GROUP_WAITS").is_none_or(|v| v != "0"))
}

/// `VICTORY_GROUP_NARROW=1`: see the module.
pub(crate) fn group_narrow() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| group_waits() && lean_or("VICTORY_GROUP_NARROW"))
}

/// `VICTORY_WAIT_MERGE=1`: see the module.
pub(crate) fn wait_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_MERGE").is_none_or(|v| v != "0"))
}

/// `VICTORY_BUFFERS_STAY=1`: see the module.
pub(crate) fn buffers_stay() -> bool {
    #[cfg(test)]
    if let Some(on) = BUFFERS_STAY_IN_TEST.with(|c| c.get()) {
        return on;
    }
    #[cfg(test)]
    if LEAN_IN_TEST.with(|c| c.get()).is_some() {
        return lean_or("VICTORY_BUFFERS_STAY");
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| lean_or("VICTORY_BUFFERS_STAY"))
}

/// Whether a wait for every earlier shader write is needed in a list whose
/// title calls so far number `calls`, the last such wait recorded at
/// `waited` calls (`u64::MAX`: none yet).
pub(crate) fn merge_needed(calls: u64, waited: u64) -> bool {
    calls != waited
}

/// Counters since the last line.
#[derive(Clone, Copy)]
pub(crate) enum N {
    /// Calls with barrier groups, and the barriers in them by type.
    GroupCalls,
    Globals,
    Textures,
    Buffers,
    /// Barriers by what they order.
    NothingBefore,
    ReadRead,
    ReadWrite,
    Written,
    Unknown,
    /// Calls whose groups could not be read.
    Unread,
    /// Waits for every earlier shader write recorded for barrier groups,
    /// calls that recorded none, and calls narrowed to textures (and the
    /// textures).
    GroupAll,
    GroupNone,
    GroupNarrowed,
    NarrowTextures,
    /// Waits for every earlier shader write recorded for barriers on
    /// buffers (the older call).
    BufferAll,
    /// Waits left out by `VICTORY_WAIT_MERGE`.
    Merged,
    /// Buffer transitions recorded at list ends (and after a submission's
    /// last list) and in preludes, and those lists moving every buffer back
    /// to common one by one would record.
    BufferEnds,
    BufferStarts,
    BufferOneByOne,
    /// Waits narrowed to their stages by `VICTORY_GROUP_STAGES`: compute to
    /// compute, draws to draws, the two or wider; waits it kept whole
    /// (stages it cannot narrow), and calls on a card without enhanced
    /// barriers.
    StagesCompute,
    StagesDraws,
    StagesMixed,
    StagesKept,
    StagesUnsupported,
    /// The waits across or wider by way ([`mixed_kind`]), and those of them
    /// with both kinds on a side whose barriers each go one way only
    /// ([`mixed_splits`]).
    MixedComputeToDraws,
    MixedDrawsToCompute,
    MixedWide,
    MixedBoth,
    MixedSplits,
    /// Redundant UAV barriers covered by a global wait in one legacy call.
    LegacyUavCollapsed,
    /// Barrier group calls replaced with targeted per-resource UAV barriers
    /// (`VICTORY_CARD_BARRIERS_LEAN=1`), and how many resource UAV barriers
    /// they emitted.
    GroupTargeted,
    TargetedResources,
    /// Barrier group calls skipped because no tracked UAV write since the
    /// last wait matched their resources (with all writes known).
    GroupSkippedWritten,
    /// Legacy `barrier` calls with buffers narrowed or skipped instead of a
    /// full wait.
    LegacyBufferTargeted,
}
const COUNTERS: usize = N::LegacyBufferTargeted as usize + 1;
static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

pub(crate) fn add(n: N, by: u64) {
    COUNT[n as usize].fetch_add(by, Relaxed);
}

#[cfg(test)]
pub(crate) fn get(n: N) -> u64 {
    COUNT[n as usize].load(Relaxed)
}

/// Counts one call's barriers.
pub(crate) fn count(barriers: Option<&[Read]>) {
    add(N::GroupCalls, 1);
    let Some(barriers) = barriers else {
        add(N::Unread, 1);
        return;
    };
    for b in barriers {
        add(
            match b.kind {
                GLOBAL => N::Globals,
                TEXTURE => N::Textures,
                _ => N::Buffers,
            },
            1,
        );
        add(
            match b.order {
                Order::NothingBefore => N::NothingBefore,
                Order::ReadRead => N::ReadRead,
                Order::ReadWrite => N::ReadWrite,
                Order::Written => N::Written,
                Order::Unknown => N::Unknown,
            },
            1,
        );
    }
}

/// The line, per frame over `frames` frames.
pub(crate) fn log(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let c: Vec<f64> = COUNT.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
    let n = |k: N| c[k as usize];
    tracing::info!(
        "barriers per frame: {:.0} calls with barrier groups ({:.0} unread) holding {:.0} global, {:.0} texture and {:.0} \
         buffer barriers; by what they order: {:.0} nothing before, {:.0} reads to reads, {:.0} reads to writes, {:.0} \
         writes before, {:.0} split or unknown. Waits for every earlier shader write: {:.0} for groups, {:.0} for older \
         barriers on buffers, {:.0} left out after another (VICTORY_WAIT_MERGE={}); group calls with no wait {:.0} \
         (VICTORY_GROUP_WAITS={}), narrowed to {:.0} textures in {:.0} calls (VICTORY_GROUP_NARROW={}). Buffer \
         transitions: {:.0} at list ends, {:.0} in preludes, {:.0} with every list going back to common (VICTORY_BUFFERS_STAY={}). \n         Waits narrowed to their stages (VICTORY_GROUP_STAGES={}): {:.0} compute to compute, {:.0} draws to draws, {:.0} \n         across or wider ({:.0} compute to draws, {:.0} draws to compute, {:.0} naming every stage or shader, {:.0} both on a side, {:.0} of them from barriers each going one way); {:.0} kept whole, {:.0} with no enhanced barriers on the card",
        n(N::GroupCalls),
        n(N::Unread),
        n(N::Globals),
        n(N::Textures),
        n(N::Buffers),
        n(N::NothingBefore),
        n(N::ReadRead),
        n(N::ReadWrite),
        n(N::Written),
        n(N::Unknown),
        n(N::GroupAll),
        n(N::BufferAll),
        n(N::Merged),
        u8::from(wait_merge()),
        n(N::GroupNone),
        u8::from(group_waits()),
        n(N::NarrowTextures),
        n(N::GroupNarrowed),
        u8::from(group_narrow()),
        n(N::BufferEnds),
        n(N::BufferStarts),
        n(N::BufferOneByOne),
        u8::from(buffers_stay()),
        u8::from(group_stages()),
        n(N::StagesCompute),
        n(N::StagesDraws),
        n(N::StagesMixed),
        n(N::MixedComputeToDraws),
        n(N::MixedDrawsToCompute),
        n(N::MixedWide),
        n(N::MixedBoth),
        n(N::MixedSplits),
        n(N::StagesKept),
        n(N::StagesUnsupported),
    );
    #[cfg(windows)]
    if crate::list::collapse_global_uav() {
        tracing::info!(
            "legacy UAV barriers collapsed per frame (VICTORY_UAV_GROUP_COLLAPSE=1): {:.1}",
            n(N::LegacyUavCollapsed),
        );
    }
    if lean() {
        tracing::info!(
            "lean card barriers per frame (VICTORY_CARD_BARRIERS_LEAN=1): {:.0} calls narrowed to {:.0} written resources, {:.0} skipped with no matching UAV writes, {:.0} legacy buffer calls narrowed",
            n(N::GroupTargeted),
            n(N::TargetedResources),
            n(N::GroupSkippedWritten),
            n(N::LegacyBufferTargeted),
        );
    }
}

/// The transitions between the lists of one submission with
/// `VICTORY_BUFFERS_STAY=1`: buffers carried from the list before in their
/// last state. Each list's first uses move a buffer from where it was
/// carried (or the common state); a carried buffer the list does not use
/// goes back to common before it (the list may read it untracked, through
/// a heap, by promotion from common, as before); its last states are
/// carried on, and after the last list everything goes back to common.
/// Each list thus finds every buffer as it did when every list moved its
/// buffers back to common.
pub(crate) struct Carry<R> {
    by: std::collections::HashMap<usize, (R, u32)>,
}

impl<R> Default for Carry<R> {
    fn default() -> Self {
        Carry {
            by: std::collections::HashMap::new(),
        }
    }
}

impl<R: Clone> Carry<R> {
    /// A list that starts each buffer of `firsts` in its state and leaves
    /// each of `lasts` in its state: the transitions `(buffer, from, to)`
    /// its prelude records (`common` the state between submissions).
    #[cfg(test)]
    pub(crate) fn list(
        &mut self,
        firsts: impl Iterator<Item = (usize, R, u32)>,
        lasts: impl Iterator<Item = (usize, R, u32)>,
        common: u32,
    ) -> Vec<(R, u32, u32)> {
        self.list_written(firsts, lasts, common, None).0
    }

    /// [`Carry::list`], and the buffers that the list before left in
    /// `written` (the unordered-access state) and this one starts in it
    /// too: no transition names them, so nothing orders this list's
    /// accesses after the shader writes of the one before. Going back to
    /// common at every list end did (a transition out of unordered access
    /// waits for its writes); carried, the prelude must wait for them
    /// itself (an unordered-access barrier). Run 68 (lines across the
    /// picture in cutscenes with `VICTORY_BUFFERS_STAY=1`) had no such
    /// wait: a list read through unordered access what the list before it
    /// was still writing.
    #[allow(dead_code)]
    pub(crate) fn list_written(
        &mut self,
        firsts: impl Iterator<Item = (usize, R, u32)>,
        lasts: impl Iterator<Item = (usize, R, u32)>,
        common: u32,
        written: Option<u32>,
    ) -> (Vec<(R, u32, u32)>, Vec<R>) {
        let mut out = Vec::new();
        let mut waits = Vec::new();
        let mut before = std::mem::take(&mut self.by);
        for (key, r, first) in firsts {
            let from = before.remove(&key).map_or(common, |(_, s)| s);
            if from != first {
                out.push((r, from, first));
            } else if written.is_some_and(|w| w != common && from == w) {
                waits.push(r);
            }
        }
        out.extend(before.into_values().filter(|(_, s)| *s != common).map(|(r, s)| (r, s, common)));
        for (key, r, last) in lasts {
            self.by.insert(key, (r, last));
        }
        (out, waits)
    }

    /// [`Carry::list_written`], keeping read-state buffers carried across
    /// lists that do not name them when `keep_read(key)` holds, and demoting
    /// unused written buffers to `read_state` instead of `common` when
    /// `demote_to_read(key)` holds (so subsequent heap or read lists need no
    /// transition back from `common`).
    pub(crate) fn list_written_stay(
        &mut self,
        firsts: impl Iterator<Item = (usize, R, u32)>,
        lasts: impl Iterator<Item = (usize, R, u32)>,
        common: u32,
        read_state: u32,
        written: Option<u32>,
        mut keep_read: impl FnMut(usize) -> bool,
        mut demote_to_read: impl FnMut(usize) -> bool,
    ) -> (Vec<(R, u32, u32)>, Vec<R>) {
        let mut out = Vec::new();
        let mut waits = Vec::new();
        let mut before = std::mem::take(&mut self.by);
        for (key, r, first) in firsts {
            let from = before.remove(&key).map_or(common, |(_, s)| s);
            if from != first {
                out.push((r, from, first));
            } else if written.is_some_and(|w| w != common && from == w) {
                waits.push(r);
            }
        }
        for (key, (r, s)) in before {
            if s == common {
                continue;
            }
            if s == read_state && keep_read(key) {
                self.by.insert(key, (r, s));
            } else if written == Some(s) && demote_to_read(key) {
                out.push((r.clone(), s, read_state));
                self.by.insert(key, (r, read_state));
            } else {
                out.push((r, s, common));
            }
        }
        for (key, r, last) in lasts {
            self.by.insert(key, (r, last));
        }
        (out, waits)
    }

    /// After the last list: every buffer back to `common`.
    pub(crate) fn end(&mut self, common: u32) -> Vec<(R, u32, u32)> {
        self.by
            .drain()
            .filter(|(_, (_, s))| *s != common)
            .map(|(_, (r, s))| (r, s, common))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: u32 = 0x1;
    const COMPUTE: u32 = 0x80;
    const UAV: u32 = 0x10;
    const SRV: u32 = 0x80;
    const RT: u32 = 0x8;
    const ARGS: u32 = 0x200;

    #[test]
    fn barriers_order_what_their_accesses_say() {
        assert_eq!(order(COMPUTE, COMPUTE, UAV, UAV), Order::Written);
        assert_eq!(order(ALL, ALL, RT, SRV), Order::Written);
        assert_eq!(order(COMPUTE, ALL, UAV, ARGS), Order::Written);
        assert_eq!(order(ALL, ALL, ACCESS_COMMON, SRV), Order::Written);
        assert_eq!(order(ALL, COMPUTE, SRV, UAV), Order::ReadWrite);
        assert_eq!(order(ALL, COMPUTE, SRV, ACCESS_COMMON), Order::ReadWrite);
        assert_eq!(order(ALL, ALL, SRV, ARGS | SRV), Order::ReadRead);
        assert_eq!(order(ALL, SYNC_NONE, SRV, ACCESS_NONE), Order::ReadRead);
        assert_eq!(order(SYNC_NONE, ALL, ACCESS_NONE, RT), Order::NothingBefore);
        assert_eq!(order(ALL, ALL, ACCESS_NONE, UAV), Order::NothingBefore);
        assert_eq!(order(SYNC_NONE, COMPUTE, UAV, UAV), Order::NothingBefore);
        // Split halves and values not known wait as writes.
        assert_eq!(order(SYNC_SPLIT, ALL, SRV, SRV), Order::Unknown);
        assert_eq!(order(ALL, SYNC_SPLIT, SRV, SRV), Order::Unknown);
        assert_eq!(order(ALL, ALL, 0x4000_0000, SRV), Order::Unknown);
        assert_eq!(order(0x4000_0000, ALL, SRV, SRV), Order::Unknown);
        for o in [Order::ReadWrite, Order::Written, Order::Unknown] {
            assert!(o.waits());
        }
        assert!(!Order::ReadRead.waits() && !Order::NothingBefore.waits());
    }

    fn global(words: [u32; 4]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn texture(words: [u32; 4], resource: usize) -> Vec<u8> {
        let mut b = vec![0u8; 64];
        for (i, w) in words.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        b[24..32].copy_from_slice(&(resource as u64).to_le_bytes());
        b
    }

    fn buffer(words: [u32; 4], resource: usize) -> Vec<u8> {
        let mut b = vec![0u8; 40];
        for (i, w) in words.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        b[16..24].copy_from_slice(&(resource as u64).to_le_bytes());
        b[24..32].copy_from_slice(&7u64.to_le_bytes());
        b[32..40].copy_from_slice(&0x100u64.to_le_bytes());
        b
    }

    fn group(kind: u32, n: u32, barriers: &[u8]) -> Vec<u8> {
        let mut g = Vec::new();
        g.extend_from_slice(&kind.to_le_bytes());
        g.extend_from_slice(&n.to_le_bytes());
        g.extend_from_slice(&(barriers.as_ptr() as u64).to_le_bytes());
        g
    }

    #[test]
    fn groups_are_read_as_the_title_lays_them_out() {
        let textures = [texture([ALL, ALL, RT, SRV], 0x1000), texture([ALL, ALL, SRV, SRV], 0x2000)].concat();
        let buffers = buffer([COMPUTE, COMPUTE, SRV, UAV], 0x3000);
        let globals = global([SYNC_NONE, ALL, ACCESS_NONE, UAV]);
        let groups = [group(TEXTURE, 2, &textures), group(BUFFER, 1, &buffers), group(GLOBAL, 1, &globals), group(BUFFER, 0, &[])].concat();
        // SAFETY: four groups laid out as the title does.
        let read = unsafe { read(4, groups.as_ptr()) }.unwrap();
        assert_eq!(
            read,
            [
                Read { kind: TEXTURE, order: Order::Written, resource: 0x1000, before: ALL, after: ALL },
                Read { kind: TEXTURE, order: Order::ReadRead, resource: 0x2000, before: ALL, after: ALL },
                Read { kind: BUFFER, order: Order::ReadWrite, resource: 0x3000, before: COMPUTE, after: COMPUTE },
                Read { kind: GLOBAL, order: Order::NothingBefore, resource: 0, before: SYNC_NONE, after: ALL },
            ]
        );
        // An unknown group type or a null list is not read.
        let bad = group(5, 1, &globals);
        // SAFETY: one group.
        assert_eq!(unsafe { super::read(1, bad.as_ptr()) }, None);
        let mut null_group = group(GLOBAL, 1, &globals);
        null_group[8..16].copy_from_slice(&0u64.to_le_bytes());
        // SAFETY: one group.
        assert_eq!(unsafe { super::read(1, null_group.as_ptr()) }, None);
        // SAFETY: a null pointer is refused before it is read.
        assert_eq!(unsafe { super::read(1, std::ptr::null()) }, None);
    }

    #[test]
    fn a_call_waits_only_when_a_barrier_orders_something() {
        let r = |kind, order, resource| Read { kind, order, resource, before: 0, after: 0 };
        assert_eq!(wait_for(None, true), Wait::All);
        assert_eq!(wait_for(Some(&[]), true), Wait::None);
        let quiet = [r(TEXTURE, Order::ReadRead, 1), r(GLOBAL, Order::NothingBefore, 0)];
        assert_eq!(wait_for(Some(&quiet), false), Wait::None);
        let textures = [r(TEXTURE, Order::Written, 9), r(TEXTURE, Order::ReadRead, 4), r(TEXTURE, Order::ReadWrite, 3), r(TEXTURE, Order::Written, 9)];
        assert_eq!(wait_for(Some(&textures), true), Wait::Textures(vec![3, 9]));
        assert_eq!(wait_for(Some(&textures), false), Wait::All);
        let with_buffer = [r(TEXTURE, Order::Written, 9), r(BUFFER, Order::Written, 5)];
        assert_eq!(wait_for(Some(&with_buffer), true), Wait::All);
        let with_global = [r(TEXTURE, Order::Written, 9), r(GLOBAL, Order::Written, 0)];
        assert_eq!(wait_for(Some(&with_global), true), Wait::All);
        let unnamed = [r(TEXTURE, Order::Written, 0)];
        assert_eq!(wait_for(Some(&unnamed), true), Wait::All);
        // A buffer read to read with a texture written: the texture only.
        let mixed = [r(BUFFER, Order::ReadRead, 5), r(TEXTURE, Order::Unknown, 2)];
        assert_eq!(wait_for(Some(&mixed), true), Wait::Textures(vec![2]));
    }

    #[test]
    fn a_wait_merges_only_with_nothing_recorded_since() {
        assert!(merge_needed(0, u64::MAX));
        assert!(!merge_needed(5, 5));
        assert!(merge_needed(6, 5));
    }

    /// The buffers' states over a submission are those of lists that each
    /// went back to common: every list starts each buffer in its first
    /// state, and after the last every buffer is common again.
    #[test]
    fn buffers_carried_between_lists_reach_every_first_state() {
        const COMMON: u32 = 0;
        const READ: u32 = 1;
        const WRITE: u32 = 2;
        type List = (Vec<(usize, u32)>, Vec<(usize, u32)>);
        let lists: Vec<List> = vec![
            (vec![(1, WRITE), (2, READ)], vec![(1, READ), (2, READ)]),
            (vec![(1, READ)], vec![(1, WRITE)]),
            (vec![(3, WRITE), (2, WRITE)], vec![(3, WRITE), (2, READ)]),
            (vec![(1, WRITE), (2, READ)], vec![(1, WRITE), (2, READ)]),
        ];
        let mut carry: Carry<usize> = Carry::default();
        let mut real: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
        let mut recorded = 0;
        for (firsts, lasts) in &lists {
            for (b, from, to) in carry.list(
                firsts.iter().map(|&(b, s)| (b, b, s)),
                lasts.iter().map(|&(b, s)| (b, b, s)),
                COMMON,
            ) {
                let now = real.entry(b).or_insert(COMMON);
                assert_eq!(*now, from, "a transition from the state the buffer is in");
                *now = to;
                recorded += 1;
            }
            for (&b, &s) in &real {
                let wanted = firsts.iter().find(|f| f.0 == b).map_or(COMMON, |f| f.1);
                assert_eq!(s, wanted, "each list finds its first states, and common for the others");
            }
            for &(b, s) in firsts {
                assert_eq!(real.get(&b).copied().unwrap_or(COMMON), s);
            }
            for &(b, s) in lasts {
                real.insert(b, s);
            }
        }
        for (b, from, to) in carry.end(COMMON) {
            assert_eq!(real[&b], from);
            real.insert(b, to);
            recorded += 1;
        }
        assert!(real.values().all(|&s| s == COMMON));
        // Each list going back to common and out again: 14 transitions
        // (2+1+2+2 out, 2+1+2+2 back); carried: 10.
        assert_eq!(recorded, 10);
        // Nothing carried: nothing at the end.
        assert!(Carry::<usize>::default().end(COMMON).is_empty());
    }

    /// Run 68's case: a list leaves a buffer in the unordered-access state
    /// and the next starts it there. No transition is recorded, so the
    /// carried form must name it for a wait on the earlier list's writes;
    /// a buffer that changes state, or stays in a read state, needs none.
    #[test]
    fn a_buffer_written_by_one_list_and_written_on_by_the_next_gets_a_wait() {
        const COMMON: u32 = 0;
        const READ: u32 = 1;
        const WRITE: u32 = 8;
        let mut carry: Carry<usize> = Carry::default();
        let (t, w) = carry.list_written(
            [(1, 1, WRITE), (2, 2, READ), (3, 3, WRITE)].into_iter(),
            [(1, 1, WRITE), (2, 2, READ), (3, 3, WRITE)].into_iter(),
            COMMON,
            Some(WRITE),
        );
        assert_eq!(t, vec![(1, COMMON, WRITE), (2, COMMON, READ), (3, COMMON, WRITE)]);
        assert!(w.is_empty(), "from common: the transitions order them");
        let (t, w) = carry.list_written(
            [(1, 1, WRITE), (2, 2, READ), (3, 3, READ)].into_iter(),
            [(1, 1, WRITE), (2, 2, READ), (3, 3, READ)].into_iter(),
            COMMON,
            Some(WRITE),
        );
        // 1 stays written on: a wait; 2 stays read: nothing; 3 goes from
        // unordered access to read: its transition waits.
        assert_eq!(t, vec![(3, WRITE, READ)]);
        assert_eq!(w, vec![1]);
        // Without the state named, as before: no waits.
        let (_, w) = carry.list_written([(1, 1, WRITE)].into_iter(), [(1, 1, WRITE)].into_iter(), COMMON, None);
        assert!(w.is_empty());
    }

    #[test]
    fn buffers_stay_resets_cleanly_between_execution_segments() {
        const COMMON: u32 = 0;
        const READ: u32 = 1;
        const WRITE: u32 = 8;
        let mut carry: Carry<usize> = Carry::default();
        // Segment 0, list 0: buffer 1 leaves WRITE, buffer 2 leaves READ.
        let (moves0, waits0) = carry.list_written_stay(
            [(1, 1, WRITE), (2, 2, READ)].into_iter(),
            [(1, 1, WRITE), (2, 2, READ)].into_iter(),
            COMMON,
            READ,
            Some(WRITE),
            |k| k == 1,
            |_| false,
        );
        assert_eq!(moves0, vec![(1, COMMON, WRITE), (2, COMMON, READ)]);
        assert!(waits0.is_empty());
        // Segment 0, list 1: uses buffer 3; buffer 2 cannot stay carried (`keep_read(2) == false`),
        // buffer 1 returns to COMMON (`demote_to_read == false`).
        let (mut moves1, waits1) = carry.list_written_stay(
            [(3, 3, READ)].into_iter(),
            [(3, 3, READ)].into_iter(),
            COMMON,
            READ,
            Some(WRITE),
            |k| k != 2,
            |_| false,
        );
        moves1.sort_unstable();
        assert_eq!(moves1, vec![(1, WRITE, COMMON), (2, READ, COMMON), (3, COMMON, READ)]);
        assert!(waits1.is_empty());
        // At segment boundary (`ExecuteCommandLists` cut), remaining carried buffers return to COMMON.
        assert_eq!(carry.end(COMMON), vec![(3, READ, COMMON)]);
        assert!(carry.end(COMMON).is_empty());
        // Segment 1 starts fresh from COMMON.
        let (moves2, waits2) = carry.list_written_stay(
            [(1, 1, READ)].into_iter(),
            [(1, 1, READ)].into_iter(),
            COMMON,
            READ,
            Some(WRITE),
            |_| true,
            |_| false,
        );
        assert_eq!(moves2, vec![(1, COMMON, READ)]);
        assert!(waits2.is_empty());
        assert_eq!(carry.end(COMMON), vec![(1, READ, COMMON)]);
    }

    #[test]
    fn lean_switch_enables_buffers_stay_with_override() {
        with_lean_for_test(false, || {
            assert!(!lean());
            if std::env::var_os("VICTORY_BUFFERS_STAY").is_none() {
                assert!(!buffers_stay());
            }
            with_buffers_stay_for_test(true, || assert!(buffers_stay()));
        });
        with_lean_for_test(true, || {
            assert!(lean());
            if std::env::var_os("VICTORY_BUFFERS_STAY").is_none() {
                assert!(buffers_stay());
            }
            with_buffers_stay_for_test(false, || assert!(!buffers_stay()));
        });
    }
}

#[cfg(test)]
mod stage_tests {
    use super::sync::*;
    use super::*;

    fn r(order: Order, before: u32, after: u32) -> Read {
        Read { kind: BUFFER, order, resource: 1, before, after }
    }

    #[test]
    fn waits_are_narrowed_to_the_stages_their_barriers_name() {
        // Compute to compute: compute and the host's clears, no draws.
        let c = [r(Order::Written, COMPUTE_SHADING, COMPUTE_SHADING), r(Order::ReadRead, PIXEL_SHADING, PIXEL_SHADING)];
        let s = stages_for(Some(&c)).unwrap();
        assert_eq!(s, (COMPUTING, COMPUTING));
        assert!(matches!(stages_kind(s), N::StagesCompute));
        // A draw's stages are all one: vertex work may run as mesh shaders.
        let d = [r(Order::Written, RENDER_TARGET | PIXEL_SHADING, VERTEX_SHADING)];
        let s = stages_for(Some(&d)).unwrap();
        assert_eq!(s, (DRAW, DRAW));
        assert!(matches!(stages_kind(s), N::StagesDraws));
        // Compute to draws, taken together over the waiting barriers.
        let x = [r(Order::Written, COMPUTE_SHADING, PIXEL_SHADING), r(Order::ReadWrite, VERTEX_SHADING, COMPUTE_SHADING)];
        let s = stages_for(Some(&x)).unwrap();
        assert_eq!(s, (COMPUTING | DRAW, DRAW | COMPUTING));
        assert!(matches!(stages_kind(s), N::StagesMixed));
        let all = [r(Order::Written, ALL, COMPUTE_SHADING)];
        assert_eq!(stages_for(Some(&all)), Some((ALL, COMPUTING)));
        let wide = [r(Order::Written, NON_PIXEL_SHADING, ALL_SHADING)];
        let s = stages_for(Some(&wide)).unwrap();
        assert_eq!(s, (NON_PIXEL_SHADING | CLEAR_UNORDERED_ACCESS_VIEW, ALL_SHADING | CLEAR_UNORDERED_ACCESS_VIEW));
        assert!(matches!(stages_kind(s), N::StagesMixed));
    }

    #[test]
    fn waits_across_are_told_by_way() {
        let one = |b: &[Read]| stages_for(Some(b)).unwrap();
        let c2d = [r(Order::Written, COMPUTE_SHADING, PIXEL_SHADING)];
        assert!(matches!(mixed_kind(one(&c2d)), N::MixedComputeToDraws));
        assert!(!mixed_splits(Some(&c2d)));
        let d2c = [r(Order::Written, RENDER_TARGET, COMPUTE_SHADING)];
        assert!(matches!(mixed_kind(one(&d2c)), N::MixedDrawsToCompute));
        let wide = [r(Order::Written, ALL_SHADING, COMPUTE_SHADING)];
        assert!(matches!(mixed_kind(one(&wide)), N::MixedWide));
        assert!(!mixed_splits(Some(&wide)));
        // Two barriers, each one way: their union has both kinds on a side.
        let two = [r(Order::Written, COMPUTE_SHADING, PIXEL_SHADING), r(Order::ReadWrite, VERTEX_SHADING, COMPUTE_SHADING)];
        assert!(matches!(mixed_kind(one(&two)), N::MixedBoth));
        assert!(mixed_splits(Some(&two)));
        // One barrier naming both kinds on a side does not split.
        let both = [r(Order::Written, COMPUTE_SHADING | PIXEL_SHADING, COMPUTE_SHADING)];
        assert!(matches!(mixed_kind(one(&both)), N::MixedBoth));
        assert!(!mixed_splits(Some(&both)));
        // Barriers ordering nothing do not count as a way.
        let quiet = [r(Order::Written, COMPUTE_SHADING, PIXEL_SHADING), r(Order::NothingBefore, SYNC_NONE, ALL)];
        assert!(!mixed_splits(Some(&quiet)));
    }

    #[test]
    fn waits_it_cannot_narrow_stay_whole() {
        const COPY: u32 = 0x200;
        const EXECUTE_INDIRECT: u32 = 0x800;
        // Unread, nothing waiting, unknown or split.
        assert_eq!(stages_for(None), None);
        assert_eq!(stages_for(Some(&[])), None);
        assert_eq!(stages_for(Some(&[r(Order::ReadRead, COMPUTE_SHADING, COMPUTE_SHADING)])), None);
        assert_eq!(stages_for(Some(&[r(Order::Unknown, COMPUTE_SHADING, COMPUTE_SHADING)])), None);
        // Copies before, indirect arguments after (the clamps read them).
        assert_eq!(stages_for(Some(&[r(Order::Written, COPY, COMPUTE_SHADING)])), None);
        assert_eq!(stages_for(Some(&[r(Order::Written, COMPUTE_SHADING, EXECUTE_INDIRECT)])), None);
        assert_eq!(
            stages_for(Some(&[r(Order::Written, COMPUTE_SHADING, COMPUTE_SHADING), r(Order::ReadWrite, EXECUTE_INDIRECT, COMPUTE_SHADING)])),
            None
        );
        // No stage after a write.
        assert_eq!(stages_for(Some(&[r(Order::Written, COMPUTE_SHADING, SYNC_NONE)])), None);
        // A barrier that orders nothing does not widen the others.
        let quiet_copy = [r(Order::Written, COMPUTE_SHADING, COMPUTE_SHADING), r(Order::NothingBefore, SYNC_NONE, COPY)];
        assert_eq!(stages_for(Some(&quiet_copy)), Some((COMPUTING, COMPUTING)));
    }

    #[test]
    fn stages_are_read_from_the_titles_groups() {
        let mut b = [0u8; 40];
        for (i, w) in [COMPUTE_SHADING, PIXEL_SHADING, ACCESS_WRITES & 0x10, 0x80].iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut g = Vec::new();
        g.extend_from_slice(&BUFFER.to_le_bytes());
        g.extend_from_slice(&1u32.to_le_bytes());
        g.extend_from_slice(&(b.as_ptr() as u64).to_le_bytes());
        // SAFETY: one group laid out as the title does.
        let read = unsafe { read(1, g.as_ptr()) }.unwrap();
        assert_eq!((read[0].before, read[0].after), (COMPUTE_SHADING, PIXEL_SHADING));
        assert_eq!(stages_for(Some(&read)), Some((COMPUTING, DRAW)));
    }
}
