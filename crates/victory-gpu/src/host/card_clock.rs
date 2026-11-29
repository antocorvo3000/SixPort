//! The card's time per kind of list (`VICTORY_CARD_CLOCK=1`; off by
//! default).
//!
//! The frame line's "card's clock" says how long the card had nothing of
//! ours queued, not what it spent its busy time on. `VICTORY_GPU_TIMING`
//! (diagnostics builds) times each command, but runs each list alone and
//! waits for it. This one stays out of the way: every list gets a GPU
//! timestamp where it starts and where it ends (`EndQuery`, which does not
//! wait for anything), and so do the blocks of ours recorded inside the
//! title's lists (texture uploads, indirect clamps, the ambient pass) and
//! the parts of our own lists (copies sent up into card copies and their
//! hashes; compares and the fetch in flight). The stamps of a send are
//! resolved by one small list at its end, into PC memory; they are read
//! when the clock's fence ([`super::CardClock`]) says the send has run,
//! with nothing waited for.
//!
//! Stamps are taken in blocks of [`BLOCK`] from a ring of [`SLOTS`]: a
//! list takes a block when it first stamps, and another when that is full.
//! A block's slots are zeroed in PC memory when it is taken, and a pair is
//! counted only if both its stamps came back nonzero and in order (a pair
//! whose slots were taken again before it was read is dropped as lost).
//! `VICTORY_CARD_PROFILE=1` uses the same readback path for one frame of
//! individual commands every five seconds. Its ring blocks are leased.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// Whether lists are timed per kind (`VICTORY_CARD_CLOCK=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_CLOCK").is_some_and(|v| v == "1"))
}

/// Whether a sampled window every [`passes_every`] seconds times each
/// draw/dispatch run per pipeline (`VICTORY_CARD_PASSES=1`; default off).
pub(crate) fn passes_on() -> bool {
    profile_on() || legacy_passes_on()
}

fn legacy_passes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_PASSES").is_some_and(|v| v == "1"))
}

pub(crate) fn profile_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_PROFILE").is_some_and(|v| v == "1"))
}

/// Either per-list timing or sampled per-pipeline pass timing is on.
#[inline]
pub(crate) fn active() -> bool {
    on() || passes_on()
}

/// Detailed attribution for the full UAV wait before in-place argument clamps.
pub(crate) fn order_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ORDER_CLOCK").is_some_and(|v| v == "1"))
}

fn parse_every_s(value: Option<&str>) -> Duration {
    let secs = value
        .map(str::trim)
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(10.0)
        .max(0.1);
    Duration::from_secs_f64(secs)
}

/// Interval between sampled frames (`VICTORY_CARD_PASSES_EVERY_S`, default 10).
pub(crate) fn passes_every() -> Duration {
    if profile_on() {
        return Duration::from_secs(5);
    }
    static EVERY: OnceLock<Duration> = OnceLock::new();
    *EVERY.get_or_init(|| parse_every_s(std::env::var("VICTORY_CARD_PASSES_EVERY_S").ok().as_deref()))
}

fn parse_passes_frames(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(1).clamp(1, 8)
}

/// Presents to sample per window (VICTORY_CARD_PASSES_FRAMES, default 1).
fn passes_frames() -> u64 {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    *FRAMES.get_or_init(|| parse_passes_frames(std::env::var("VICTORY_CARD_PASSES_FRAMES").ok().as_deref()))
}

/// Kind of a pipeline for pass timing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PassKind {
    Compute,
    Mesh,
    Pixel,
}

impl PassKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            PassKind::Compute => "compute",
            PassKind::Mesh => "mesh",
            PassKind::Pixel => "pixel",
        }
    }
}

/// Pipeline identity and shader hashes for pass timing reports.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) struct PipelineTag {
    pub(crate) id: u64,
    pub(crate) kind: PassKind,
    pub(crate) shaders: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Command {
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
    DrawIndirect,
    DrawIndexedIndirect,
    MeshIndirect,
    DispatchIndirect,
    Clear,
    Copy,
    TranslatedCopy,
    AliasCopyThrough,
    AliasCopyDirect,
    DepthTwinCopy,
    TextureReadback,
    Resolve,
    BarrierGroup,
    GlobalUavBarrier,
    EnhancedBarrier,
    DepthPlane,
}

impl Command {
    fn translated_copy(detail: Self) -> Self {
        static ON: OnceLock<bool> = OnceLock::new();
        if *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_COPY_DETAIL").is_some_and(|v| v == "1")) {
            detail
        } else {
            Self::TranslatedCopy
        }
    }

    pub(crate) fn alias_through() -> Self {
        Self::translated_copy(Self::AliasCopyThrough)
    }

    pub(crate) fn alias_direct() -> Self {
        Self::translated_copy(Self::AliasCopyDirect)
    }

    pub(crate) fn depth_twin() -> Self {
        Self::translated_copy(Self::DepthTwinCopy)
    }

    pub(crate) fn texture_readback() -> Self {
        Self::translated_copy(Self::TextureReadback)
    }

    fn is_pipeline_work(self) -> bool {
        matches!(
            self,
            Self::Draw
                | Self::DrawIndexed
                | Self::Dispatch
                | Self::DispatchMesh
                | Self::DrawIndirect
                | Self::DrawIndexedIndirect
                | Self::MeshIndirect
                | Self::DispatchIndirect
                | Self::DepthPlane
        )
    }
}

/// An attachment's view format and effective mip size, plus the resource
/// format/flags and MSAA sample count used by the host.
#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Attachment {
    pub(crate) depth: bool,
    pub(crate) slot: usize,
    pub(crate) format: i32,
    pub(crate) resource_format: i32,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) samples: u32,
    pub(crate) flags: i32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CommandKey {
    command: Command,
    tag: Option<Arc<PipelineTag>>,
    targets: Option<Arc<[Attachment]>>,
}

static NEXT_PIPELINE_ID: AtomicU64 = AtomicU64::new(1);

impl PipelineTag {
    pub(crate) fn new(kind: PassKind, shaders: String) -> Arc<Self> {
        Arc::new(Self {
            id: NEXT_PIPELINE_ID.fetch_add(1, Ordering::Relaxed),
            kind,
            shaders,
        })
    }
}

/// What a timed stretch of the card's work is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Kind {
    /// A title's list, less what of ours is timed inside it.
    Title = 0,
    /// The list of steps done on the card ahead of a submission's.
    CardSteps,
    /// A list's prelude: texture transitions, twin copies (less detiles).
    Prelude,
    /// Detiles on the card, inside preludes.
    Detile,
    /// The present's copy.
    Present,
    /// Ranges sent up into copies in the card's memory.
    CardUp,
    /// The hashes of the pieces sent up.
    CardRehash,
    /// The compares after a submission's lists.
    CardCompare,
    /// The fetch inside flights, behind the compares.
    CardFetchInflight,
    /// Fetches of card copies' pieces with lists of their own.
    Fetch,
    /// Texture uploads recorded inside title lists.
    Upload,
    /// Clamps of indirect arguments inside title lists.
    Indirect,
    /// The ambient pass inside title lists.
    Ambient,
    /// Any other list of ours.
    Other,
    /// Full waits before clamping arguments read from title memory in place.
    IndirectOrder,
}

pub(crate) const KINDS: usize = 15;

const NAMES: [&str; KINDS] = [
    "title lists",
    "card steps",
    "preludes",
    "detiles in preludes",
    "present",
    "copies sent up into card copies",
    "their hashes",
    "compares after the lists",
    "fetches in flight",
    "fetches of their own",
    "texture uploads in title lists",
    "indirect clamps in title lists",
    "ambient pass in title lists",
    "other lists of ours",
    "ordered indirect waits in title lists",
];

impl Kind {
    pub(crate) fn from_u8(v: u8) -> Kind {
        match v {
            0 => Kind::Title,
            1 => Kind::CardSteps,
            2 => Kind::Prelude,
            3 => Kind::Detile,
            4 => Kind::Present,
            5 => Kind::CardUp,
            6 => Kind::CardRehash,
            7 => Kind::CardCompare,
            8 => Kind::CardFetchInflight,
            9 => Kind::Fetch,
            10 => Kind::Upload,
            11 => Kind::Indirect,
            12 => Kind::Ambient,
            14 => Kind::IndirectOrder,
            _ => Kind::Other,
        }
    }
}

/// Stamps in the ring.
pub(crate) const SLOTS: u32 = 1 << 18;
/// Stamps taken at a time by a list.
pub(crate) const BLOCK: u32 = 32;

/// Two stamps, and what lies between them: `inside` is the kind of the
/// stretch it is timed inside of (its time is taken off that one's).
/// `sample` is nonzero when this pair belongs to a sampled frame of
/// `VICTORY_CARD_PASSES=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pair {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) kind: Kind,
    pub(crate) inside: Option<Kind>,
    pub(crate) sample: u64,
}

/// An open run of consecutive draws/dispatches with the same pipeline.
struct PassOpen {
    sample: u64,
    from: u32,
    tag: Arc<PipelineTag>,
    count: u32,
}

#[derive(Clone)]
enum PassLabel {
    Run(Arc<PipelineTag>),
    Command(CommandKey),
}

/// A timed command or a run of draws/dispatches on the same pipeline.
#[derive(Clone)]
struct PassPair {
    sample: u64,
    from: u32,
    to: u32,
    label: PassLabel,
    count: u32,
}

/// The ring's next block, for [`Marks::slot`].
static NEXT_BLOCK: AtomicU32 = AtomicU32::new(0);
static FREE_BLOCKS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Profile blocks remain reserved while a recorded list can execute its
/// timestamp commands, and until the fence's reader has read the resolve.
struct BlockLease {
    first: u32,
    free: &'static Mutex<Vec<u32>>,
}

impl Drop for BlockLease {
    fn drop(&mut self) {
        self.free
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(self.first);
    }
}

/// A block of the ring: its first slot. Its slots in PC memory are zeroed.
fn take_block(leases: &mut Vec<Arc<BlockLease>>) -> Option<u32> {
    let clock = clock()?;
    let first = if profile_on() {
        let recycled = FREE_BLOCKS.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let first = recycled.or_else(|| {
            NEXT_BLOCK
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                    (n < SLOTS / BLOCK).then_some(n + 1)
                })
                .ok()
                .map(|n| n * BLOCK)
        })?;
        leases.push(Arc::new(BlockLease {
            first,
            free: &FREE_BLOCKS,
        }));
        first
    } else {
        (NEXT_BLOCK.fetch_add(1, Ordering::Relaxed) % (SLOTS / BLOCK)) * BLOCK
    };
    // SAFETY: the mapping holds SLOTS stamps; a block is written by the
    // card only after the list that took it is sent.
    unsafe { std::ptr::write_bytes(clock.data.add(first as usize), 0, BLOCK as usize) };
    Some(first)
}

/// The stamps a list (or a send's lists of ours) took while recorded, until
/// they are sent.
#[derive(Default)]
pub(crate) struct Marks {
    /// The block being filled: first slot, slots used.
    block: Option<(u32, u32)>,
    /// Every block used, with the slots used of it (to resolve).
    blocks: Vec<(u32, u32)>,
    leases: Vec<Arc<BlockLease>>,
    /// The stamp the list's own stretch started at.
    open: Option<u32>,
    /// Stretches of ours open inside the list (only the outermost is timed).
    depth: u32,
    pairs: Vec<Pair>,
    /// Open run of consecutive draws/dispatches with the same pipeline.
    pass_open: Option<PassOpen>,
    /// Completed pass runs on this list.
    pass_pairs: Vec<PassPair>,
    dropped: u64,
    dropped_lists: Vec<(u64, u64)>,
    pub(crate) title_submitted: u64,
}

#[derive(Default)]
pub(crate) struct Readback {
    pairs: Vec<Pair>,
    pass_pairs: Vec<PassPair>,
    leases: Vec<Arc<BlockLease>>,
    dropped: Vec<(u64, u64)>,
    title_submitted: u64,
    pub(super) ring: Option<crate::queue::Ring>,
}

impl Marks {
    /// The next slot, from the block or a new one.
    fn slot(&mut self) -> Option<u32> {
        let next = self
            .block
            .filter(|&(_, used)| used < BLOCK)
            .map(|(first, _)| first)
            .or_else(|| take_block(&mut self.leases))?;
        self.slot_with(|| Some(next))
    }

    fn slot_with(&mut self, take: impl FnOnce() -> Option<u32>) -> Option<u32> {
        match &mut self.block {
            Some((first, used)) if *used < BLOCK => {
                let s = *first + *used;
                *used += 1;
                if let Some(b) = self.blocks.last_mut() {
                    b.1 = *used;
                }
                Some(s)
            }
            _ => {
                let first = take()?;
                self.block = Some((first, 1));
                self.blocks.push((first, 1));
                Some(first)
            }
        }
    }

    /// A stamp now in `list`.
    fn stamp(&mut self, list: &ID3D12GraphicsCommandList) -> Option<u32> {
        let clock = clock()?;
        let s = self.slot()?;
        // SAFETY: an open list and our query heap.
        unsafe { list.EndQuery(&clock.heap, D3D12_QUERY_TYPE_TIMESTAMP, s) };
        Some(s)
    }

    /// The list's own stretch starts (a list just opened).
    pub(crate) fn begin(&mut self, list: &ID3D12GraphicsCommandList) {
        self.open = self.stamp(list);
    }

    /// Starts the list's own stretch if not started yet (e.g. a list reset
    /// before the sampled frame began).
    pub(crate) fn ensure_open(&mut self, list: &ID3D12GraphicsCommandList) {
        if self.open.is_none() {
            self.open = self.stamp(list);
        }
    }

    /// The list's own stretch ends (about to close), as `kind`.
    pub(crate) fn end(&mut self, list: &ID3D12GraphicsCommandList, kind: Kind, sample: u64) {
        if let Some(from) = self.open.take()
            && let Some(to) = self.stamp(list)
        {
            self.pairs.push(Pair {
                from,
                to,
                kind,
                inside: None,
                sample: if kind == Kind::Title { sample } else { 0 },
            });
        } else if sample != 0 && profile_on() {
            self.dropped += 1;
        }
    }

    /// A stretch of ours inside a list starts: the stamp to give
    /// [`Marks::inner_end`], if it is timed (the outermost only).
    pub(crate) fn inner_begin(&mut self, list: &ID3D12GraphicsCommandList, sample: u64) -> Option<u32> {
        if !on() && sample == 0 {
            return None;
        }
        self.depth += 1;
        if self.depth > 1 {
            return None;
        }
        let stamp = self.stamp(list);
        if stamp.is_none() && sample != 0 && profile_on() {
            self.dropped += 1;
        }
        stamp
    }

    /// The stretch [`Marks::inner_begin`] started ends, as `kind`, inside
    /// a stretch of `inside` (whose time it is taken off).
    pub(crate) fn inner_end(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        from: Option<u32>,
        kind: Kind,
        inside: Option<Kind>,
        sample: u64,
    ) {
        if !on() && sample == 0 {
            return;
        }
        self.depth = self.depth.saturating_sub(1);
        if let Some(from) = from {
            if let Some(to) = self.stamp(list) {
                self.pairs.push(Pair {
                    from,
                    to,
                    kind,
                    inside,
                    sample: if inside == Some(Kind::Title) {
                        sample
                    } else {
                        0
                    },
                });
            } else if sample != 0 && profile_on() {
                self.dropped += 1;
            }
        }
    }

    /// A stretch of a list of ours, from its own two stamps.
    pub(crate) fn part(&mut self, list: &ID3D12GraphicsCommandList, from: Option<u32>, kind: Kind) -> Option<u32> {
        self.part_sampled(list, from, kind, 0)
    }

    pub(crate) fn part_sampled(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        from: Option<u32>,
        kind: Kind,
        sample: u64,
    ) -> Option<u32> {
        let to = self.mark_sampled(list, sample);
        if let (Some(from), Some(to)) = (from, to) {
            self.pairs.push(Pair {
                from,
                to,
                kind,
                inside: None,
                sample,
            });
        }
        to
    }

    /// A stamp to start a [`Marks::part`] with.
    pub(crate) fn mark(&mut self, list: &ID3D12GraphicsCommandList) -> Option<u32> {
        self.mark_sampled(list, 0)
    }

    pub(crate) fn mark_sampled(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        sample: u64,
    ) -> Option<u32> {
        if !on() && sample == 0 {
            return None;
        }
        let stamp = self.stamp(list);
        if stamp.is_none() && sample != 0 {
            self.dropped += 1;
        }
        stamp
    }

    /// Starts or continues a run of draws/dispatches with `tag`.
    pub(crate) fn begin_pass(&mut self, list: &ID3D12GraphicsCommandList, sample: u64, tag: &Arc<PipelineTag>) {
        self.ensure_open(list);
        if let Some(open) = &mut self.pass_open
            && open.tag.id == tag.id
            && open.sample == sample
        {
            open.count += 1;
            return;
        }
        self.flush_pass(list);
        if let Some(from) = self.stamp(list) {
            self.pass_open = Some(PassOpen {
                sample,
                from,
                tag: tag.clone(),
                count: 1,
            });
        }
    }

    /// Ends any open pass run on `list`.
    pub(crate) fn flush_pass(&mut self, list: &ID3D12GraphicsCommandList) {
        if let Some(open) = self.pass_open.take()
            && let Some(to) = self.stamp(list)
        {
            self.pass_pairs.push(PassPair {
                sample: open.sample,
                from: open.from,
                to,
                label: PassLabel::Run(open.tag),
                count: open.count,
            });
        }
    }

    pub(crate) fn command_begin(&mut self, list: &ID3D12GraphicsCommandList) -> Option<u32> {
        // Translator spans (clamps, uploads, etc.) already account for their
        // nested commands in the list total.
        if self.depth != 0 {
            return None;
        }
        self.stamp(list)
    }

    pub(crate) fn command_end(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        sample: u64,
        from: Option<u32>,
        command: Command,
        tag: Option<&Arc<PipelineTag>>,
        targets: Option<&Arc<[Attachment]>>,
    ) {
        if self.depth != 0 {
            return;
        }
        if let Some(from) = from
            && let Some(to) = self.stamp(list)
        {
            self.pass_pairs.push(PassPair {
                sample,
                from,
                to,
                count: 1,
                label: PassLabel::Command(CommandKey {
                    command,
                    tag: tag.cloned(),
                    targets: targets.cloned(),
                }),
            });
        } else {
            self.dropped += 1;
        }
    }

    /// Takes what another's marks hold (they are sent with these).
    pub(crate) fn join(&mut self, other: &mut Marks, sample: u64) {
        if !other.blocks.is_empty() {
            self.leases.extend(other.leases.iter().cloned());
        }
        self.blocks.append(&mut other.blocks);
        self.pairs.append(&mut other.pairs);
        self.pass_pairs.append(&mut other.pass_pairs);
        if other.dropped != 0 {
            self.dropped_lists
                .push((sample, std::mem::take(&mut other.dropped)));
        }
        other.block = None;
        other.open = None;
        other.pass_open = None;
    }

    /// Forgets everything (a list reset before it was sent).
    pub(crate) fn clear(&mut self) {
        *self = Marks::default();
    }

    /// Records into `list` (open, at its end) the resolve of every block,
    /// for lists of ours sent alone.
    pub(crate) fn resolve_into(&mut self, list: &ID3D12GraphicsCommandList) {
        if let Some(clock) = clock() {
            resolve(&clock.heap, &clock.back, list, &self.blocks);
        }
        self.blocks.clear();
        self.block = None;
    }

    /// The pairs and pass pairs, the blocks being resolved elsewhere.
    pub(crate) fn take_pairs(&mut self) -> Readback {
        self.blocks.clear();
        self.block = None;
        Readback {
            pairs: std::mem::take(&mut self.pairs),
            pass_pairs: std::mem::take(&mut self.pass_pairs),
            leases: std::mem::take(&mut self.leases),
            dropped: std::mem::take(&mut self.dropped_lists),
            title_submitted: std::mem::take(&mut self.title_submitted),
            ring: None,
        }
    }
}

fn resolve(heap: &ID3D12QueryHeap, back: &ID3D12Resource, list: &ID3D12GraphicsCommandList, blocks: &[(u32, u32)]) {
    for &(first, used) in blocks {
        if used == 0 {
            continue;
        }
        // SAFETY: an open list, our heap, a buffer of SLOTS stamps.
        unsafe { list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, first, used, back, u64::from(first) * 8) };
    }
}

/// The ring and where it is read.
struct Clock {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    data: *mut u64,
    frequency: u64,
    /// Lists that resolve a send's blocks, with the clock's signal that
    /// follows their last send (free once it is reached).
    resolves: Mutex<Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>>,
    /// Pairs sent, with the clock's signal behind them.
    flying: Mutex<VecDeque<(u64, Readback)>>,
}

// SAFETY: D3D12 objects are free-threaded; the mapping is written by the
// card and the zeroing of a block taken, read when the card has written it.
unsafe impl Send for Clock {}
// SAFETY: as above.
unsafe impl Sync for Clock {}

static CLOCK: OnceLock<Option<Clock>> = OnceLock::new();

fn clock() -> Option<&'static Clock> {
    CLOCK.get()?.as_ref()
}

/// Active sample id when recording a sampled frame (`0` on all other frames).
static ACTIVE_SAMPLE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static RECORDING_SAMPLE: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Thin translation may run after the present that closed the sample.
/// Use the sample captured when the title began the recording.
pub(crate) fn with_recording_sample<R>(sample: u64, f: impl FnOnce() -> R) -> R {
    if !profile_on() {
        return f();
    }
    struct Restore(Option<u64>);
    impl Drop for Restore {
        fn drop(&mut self) {
            RECORDING_SAMPLE.set(self.0);
        }
    }
    let _restore = Restore(RECORDING_SAMPLE.replace(Some(sample)));
    f()
}

/// Nonzero sample id while recording a sampled frame (`0` otherwise).
#[inline]
pub(crate) fn passes_sampling() -> u64 {
    if !passes_on() {
        return 0;
    }
    if profile_on()
        && let Some(sample) = RECORDING_SAMPLE.get()
    {
        return sample;
    }
    ACTIVE_SAMPLE.load(Ordering::Acquire)
}

#[derive(Default)]
struct PipelineAccum {
    tag: Option<Arc<PipelineTag>>,
    ticks: u64,
    count: u64,
}

#[derive(Default)]
struct SampleAcc {
    title_ticks: i64,
    passes_ticks: i64,
    ordered_ticks: u64,
    title_lists: u64,
    title_lost: u64,
    read: u64,
    lost: u64,
    runs: u64,
    pipelines: HashMap<u64, PipelineAccum>,
    commands: HashMap<CommandKey, (u64, u64)>,
    title_intervals: Vec<(u64, u64)>,
    prelude_intervals: Vec<(u64, u64)>,
    title_submitted: u64,
    title_rings: BTreeMap<crate::queue::Ring, RingTime>,
    inner_ticks: [u64; KINDS],
    dropped: u64,
}

impl SampleAcc {
    fn add_readback(&mut self, sample: u64, readback: &Readback, stamp: impl Fn(u32) -> u64) {
        let before = (self.title_ticks, self.title_lists);
        add_sample_pairs(sample, &readback.pairs, &readback.pass_pairs, stamp, self);
        if let Some(ring) = readback.ring {
            let ticks = self.title_ticks - before.0;
            let stretches = self.title_lists - before.1;
            if stretches != 0 || ticks != 0 {
                self.title_rings.entry(ring).or_default().add_stretches(ticks, stretches);
            }
        }
        self.dropped += readback.dropped.iter().filter(|&&(id, _)| id == sample).map(|&(_, n)| n).sum::<u64>();
    }
}

struct PassSample {
    id: u64,
    started: Instant,
    first: u64,
    last: u64,
    max_fence: u64,
    acc: SampleAcc,
}

enum PassesPhase {
    Idle {
        next_at: Instant,
    },
    Sampling(PassSample),
    WaitingHostPresent(PassSample),
    Draining(PassSample),
}

struct PassesCollector {
    next_id: u64,
    phase: Option<PassesPhase>,
    title_since_present: u64,
}

impl PassesCollector {
    fn new() -> Self {
        Self {
            next_id: 0,
            phase: None,
            title_since_present: 0,
        }
    }

    fn recording_id(&self) -> u64 {
        match &self.phase {
            Some(PassesPhase::Sampling(sample)) => sample.id,
            _ => 0,
        }
    }

    fn sample_for(&mut self, fence: u64) -> Option<&mut PassSample> {
        match &mut self.phase {
            Some(PassesPhase::Sampling(sample) | PassesPhase::WaitingHostPresent(sample)) => Some(sample),
            Some(PassesPhase::Draining(sample)) if fence <= sample.max_fence => Some(sample),
            _ => None,
        }
    }

    fn note_sent(&mut self, value: u64, readback: &Readback) {
        self.title_since_present += readback.title_submitted;
        let Some(PassesPhase::Sampling(sample) | PassesPhase::WaitingHostPresent(sample)) = &mut self.phase else {
            return;
        };
        if readback.pairs.iter().any(|p| p.sample == sample.id)
            || readback.pass_pairs.iter().any(|p| p.sample == sample.id)
            || readback.dropped.iter().any(|&(id, _)| id == sample.id)
        {
            sample.max_fence = sample.max_fence.max(value);
        }
    }

    fn on_present_call(&mut self, presented_frame: u64, now: Instant, every: Duration, frames: u64) {
        let phase = self.phase.take().unwrap_or(PassesPhase::Idle { next_at: now + every });
        self.phase = Some(match phase {
            PassesPhase::Idle { next_at } if now >= next_at => {
                self.next_id += 1;
                PassesPhase::Sampling(PassSample {
                    id: self.next_id,
                    started: now,
                    first: presented_frame + 1,
                    last: presented_frame + frames,
                    max_fence: 0,
                    acc: SampleAcc::default(),
                })
            }
            PassesPhase::Sampling(sample) if presented_frame >= sample.last => {
                PassesPhase::WaitingHostPresent(sample)
            }
            other => other,
        });
    }

    fn on_host_presented(&mut self, frame: u64) {
        let title_submitted = std::mem::take(&mut self.title_since_present);
        self.phase = self.phase.take().map(|phase| match phase {
            PassesPhase::WaitingHostPresent(mut sample) if frame >= sample.last => {
                sample.acc.title_submitted = title_submitted;
                PassesPhase::Draining(sample)
            }
            other => other,
        });
    }

    fn finish_if_drained(&mut self, completed: u64, now: Instant, every: Duration) -> Option<PassSample> {
        let ready = matches!(
            &self.phase,
            Some(PassesPhase::Draining(sample)) if completed >= sample.max_fence
        );
        if !ready {
            return None;
        }
        let Some(PassesPhase::Draining(sample)) = self.phase.take() else {
            return None;
        };
        let next_at = if profile_on() {
            sample.started + every
        } else {
            now + every
        };
        self.phase = Some(PassesPhase::Idle { next_at });
        Some(sample)
    }
}

static PASSES: Mutex<Option<PassesCollector>> = Mutex::new(None);

fn with_passes<R>(f: impl FnOnce(&mut PassesCollector) -> R) -> R {
    let mut guard = PASSES.lock().unwrap_or_else(|e| e.into_inner());
    let c = guard.get_or_insert_with(PassesCollector::new);
    f(c)
}

/// Called from `queue::present` at the end of `presented_frame`.
pub(crate) fn passes_on_present_call(presented_frame: u64) {
    if !passes_on() {
        return;
    }
    let now = Instant::now();
    let every = passes_every();
    with_passes(|c| {
        c.on_present_call(
            presented_frame,
            now,
            every,
            if profile_on() { 1 } else { passes_frames() },
        );
        ACTIVE_SAMPLE.store(c.recording_id(), Ordering::Release);
    });
}

/// Called once the host finishes submitting/presenting `frame`.
pub(crate) fn passes_host_presented(frame: u64, completed: u64) {
    if !passes_on() {
        return;
    }
    with_passes(|c| c.on_host_presented(frame));
    drain(completed);
}

/// Makes the ring at the first send with the switch on (`None` from then on
/// if it cannot be made: nothing is timed).
pub(crate) fn start(host: &super::Host) {
    if !active() {
        return;
    }
    CLOCK.get_or_init(|| {
        let made = (|| -> Option<Clock> {
            let mut heap: Option<ID3D12QueryHeap> = None;
            // SAFETY: plain object creation.
            unsafe {
                host.device
                    .CreateQueryHeap(
                        &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: SLOTS, NodeMask: 0 },
                        &mut heap,
                    )
                    .ok()?;
            }
            let (back, data) = host.shared_buffer(u64::from(SLOTS) * 8)?;
            super::name(&back, || "the card's clock per kind of list".into());
            // SAFETY: a plain query of our queue.
            let frequency = unsafe { host.queue.GetTimestampFrequency() }.ok()?.max(1);
            Some(Clock {
                heap: heap?,
                back,
                data: data.cast(),
                frequency,
                resolves: Mutex::new(Vec::new()),
                flying: Mutex::new(VecDeque::new()),
            })
        })();
        match &made {
            Some(c) => {
                if on() {
                    tracing::info!(frequency = c.frequency, "the card's time per kind of list is measured (VICTORY_CARD_CLOCK=1)");
                }
                if profile_on() {
                    tracing::info!(frequency = c.frequency, "the card's title commands are sampled for one frame every five seconds (VICTORY_CARD_PROFILE=1)");
                } else if legacy_passes_on() {
                    tracing::info!(
                        frequency = c.frequency,
                        every_s = passes_every().as_secs_f64(),
                        frames = passes_frames(),
                        "the card's pipelines are sampled per frame (VICTORY_CARD_PASSES=1)"
                    );
                }
            }
            None => tracing::warn!("no timestamps for the card's clock"),
        }
        made
    });
}

/// A list that resolves `marks`' blocks, to go last in a send: its index,
/// for [`sent`]. `completed` is the clock's signal the card has reached.
pub(crate) fn resolve_list(
    host: &super::Host,
    marks: &Marks,
    completed: u64,
) -> Option<(ID3D12CommandList, usize)> {
    let clock = clock()?;
    if marks.blocks.is_empty() {
        return None;
    }
    let mut resolves = clock.resolves.lock().unwrap_or_else(|e| e.into_inner());
    let i = match resolves.iter().position(|r| r.2 <= completed) {
        Some(i) => {
            crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::CardListsReused, 1);
            i
        }
        None => {
            let (allocator, list) = host.make_prelude()?;
            crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::CardListsMade, 1);
            resolves.push((allocator, list, u64::MAX));
            resolves.len() - 1
        }
    };
    let (allocator, list, last) = &mut resolves[i];
    // Taken: not free before its next signal is known.
    *last = u64::MAX;
    // SAFETY: the list's last run finished (its signal was reached).
    let recorded = unsafe {
        (|| -> windows::core::Result<ID3D12CommandList> {
            allocator.Reset()?;
            list.Reset(&*allocator, None)?;
            resolve(&clock.heap, &clock.back, list, &marks.blocks);
            list.Close()?;
            list.cast()
        })()
    };
    match recorded {
        Ok(l) => Some((l, i)),
        Err(e) => {
            *last = 0;
            tracing::warn!(error = %e, "the card's clock: a resolve list did not record");
            None
        }
    }
}

/// Lists with stamps went to the queue, followed by the
/// clock's signal `value`; `resolve` the resolve list among them ([`resolve_list`]).
pub(crate) fn sent(readback: Readback, resolve: Option<usize>, value: u64) {
    let Some(clock) = clock() else {
        return;
    };
    if let Some(i) = resolve
        && let Some(r) = clock.resolves.lock().unwrap_or_else(|e| e.into_inner()).get_mut(i)
    {
        r.2 = value;
    }
    if !readback.pairs.is_empty()
        || !readback.pass_pairs.is_empty()
        || !readback.dropped.is_empty()
        || !readback.leases.is_empty()
        || readback.title_submitted != 0
    {
        let mut flying = clock.flying.lock().unwrap_or_else(|e| e.into_inner());
        if passes_on() {
            with_passes(|c| c.note_sent(value, &readback));
        }
        if !readback.pairs.is_empty()
            || !readback.pass_pairs.is_empty()
            || !readback.dropped.is_empty()
            || !readback.leases.is_empty()
        {
            flying.push_back((value, readback));
        }
    }
}

/// Since the last frame line: ticks per kind (less those timed inside),
/// stretches per kind, pairs read, pairs lost.
static TICKS: [AtomicI64; KINDS] = [const { AtomicI64::new(0) }; KINDS];
static COUNTS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static READ: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[derive(Default)]
struct RingTime {
    lists: u64,
    fence_signals: u64,
    fence_waits: u64,
    stretches: u64,
    ticks: i64,
}

impl RingTime {
    fn add_stretches(&mut self, ticks: i64, stretches: u64) {
        self.ticks += ticks;
        self.stretches += stretches;
    }
}

static RINGS: Mutex<BTreeMap<crate::queue::Ring, RingTime>> = Mutex::new(BTreeMap::new());

/// Count title lists at the queue call, before a memory wait can split one.
pub(crate) fn title_lists(ring: crate::queue::Ring, lists: &[crate::object::This]) {
    if !on() {
        return;
    }
    let count = lists.iter().filter(|list| !list.is_null()).count() as u64;
    if count != 0 {
        RINGS.lock().unwrap_or_else(|e| e.into_inner()).entry(ring).or_default().lists += count;
    }
}

/// Guest queue API calls, including waits that have already been satisfied.
pub(crate) fn title_fence_call(ring: crate::queue::Ring, signal: bool) {
    if !on() {
        return;
    }
    let mut rings = RINGS.lock().unwrap_or_else(|e| e.into_inner());
    let time = rings.entry(ring).or_default();
    if signal {
        time.fence_signals += 1;
    } else {
        time.fence_waits += 1;
    }
}

fn title_ring_line(frames: f64, frequency: u64) {
    let rings = std::mem::take(&mut *RINGS.lock().unwrap_or_else(|e| e.into_inner()));
    for (ring, time) in rings {
        tracing::info!(
            ring = ring.name(),
            kind = ring.kind,
            console_pipe_ring = ?ring.console,
            host_queue = "direct",
            lists_per_frame = format_args!("{:.2}", time.lists as f64 / frames),
            timed_stretches_per_frame = format_args!("{:.2}", time.stretches as f64 / frames),
            card_ms_per_frame = format_args!("{:.3}", time.ticks as f64 * 1e3 / frequency as f64 / frames),
            fence_waits_per_frame = format_args!("{:.2}", time.fence_waits as f64 / frames),
            fence_signals_per_frame = format_args!("{:.2}", time.fence_signals as f64 / frames),
            "title ring time per frame (VICTORY_CARD_CLOCK=1)"
        );
    }
}

/// Reads the pairs of sends the card has run (`completed`: the clock's
/// signal it reached).
pub(crate) fn drain(completed: u64) {
    let Some(clock) = clock() else {
        return;
    };
    // Keep collection and completion ordered if both the present and the
    // submitter check the same fence while it advances.
    let mut flying = clock.flying.lock().unwrap_or_else(|e| e.into_inner());
    while flying.front().is_some_and(|(value, _)| *value <= completed) {
        let (fence, readback) = flying.pop_front().unwrap();
        // SAFETY: the mapping holds SLOTS stamps; these were resolved by
        // lists the card has run.
        let read_stamp = |s: u32| unsafe { clock.data.add(s as usize).read_volatile() };
        if on() && !readback.pairs.is_empty() {
            let mut sums = [0i64; KINDS];
            let mut counts = [0u64; KINDS];
            let (read, lost) = add_pairs(&readback.pairs, read_stamp, &mut sums, &mut counts);
            if let Some(ring) = readback.ring {
                let mut rings = RINGS.lock().unwrap_or_else(|e| e.into_inner());
                rings.entry(ring).or_default().add_stretches(sums[Kind::Title as usize], counts[Kind::Title as usize]);
            }
            for k in 0..KINDS {
                if sums[k] != 0 {
                    TICKS[k].fetch_add(sums[k], Ordering::Relaxed);
                }
                if counts[k] != 0 {
                    COUNTS[k].fetch_add(counts[k], Ordering::Relaxed);
                }
            }
            READ[0].fetch_add(read, Ordering::Relaxed);
            READ[1].fetch_add(lost, Ordering::Relaxed);
        }
        if passes_on() && (!readback.pairs.is_empty() || !readback.pass_pairs.is_empty() || !readback.dropped.is_empty()) {
            with_passes(|c| {
                if let Some(sample) = c.sample_for(fence) {
                    sample.acc.add_readback(sample.id, &readback, read_stamp);
                }
            });
        }
    }
    let done = if passes_on() {
        let now = Instant::now();
        let every = passes_every();
        with_passes(|c| c.finish_if_drained(completed, now, every))
    } else {
        None
    };
    drop(flying);
    if let Some(sample) = done {
        if profile_on() {
            log_profile(sample, clock.frequency);
        } else {
            log_passes(&sample, clock.frequency);
        }
    }
}

fn add_sample_pairs(
    sample_id: u64,
    pairs: &[Pair],
    pass_pairs: &[PassPair],
    stamp: impl Fn(u32) -> u64,
    acc: &mut SampleAcc,
) {
    for p in pairs {
        if p.sample != sample_id {
            continue;
        }
        let (a, b) = (stamp(p.from), stamp(p.to));
        if a == 0 || b == 0 || b < a || b - a > 1_000_000_000 {
            acc.title_lost += 1;
            continue;
        }
        let d = (b - a) as i64;
        if p.kind == Kind::Title {
            acc.title_ticks += d;
            acc.title_lists += 1;
            acc.title_intervals.push((a, b));
        } else if p.inside == Some(Kind::Title) {
            acc.title_ticks -= d;
            acc.inner_ticks[p.kind as usize] += d as u64;
            if p.kind == Kind::IndirectOrder {
                acc.ordered_ticks += d as u64;
            }
        } else if matches!(p.kind, Kind::Prelude | Kind::Detile) {
            acc.prelude_intervals.push((a, b));
        }
    }
    for pp in pass_pairs {
        if pp.sample != sample_id {
            continue;
        }
        let (a, b) = (stamp(pp.from), stamp(pp.to));
        if a == 0 || b == 0 || b < a || b - a > 1_000_000_000 {
            acc.lost += 1;
            continue;
        }
        let d = b - a;
        acc.read += 1;
        acc.runs += 1;
        acc.passes_ticks += d as i64;
        match &pp.label {
            PassLabel::Command(key) => {
                let (ticks, count) = acc.commands.entry(key.clone()).or_default();
                *ticks += d;
                *count += u64::from(pp.count);
            }
            PassLabel::Run(tag) => {
                let entry = acc.pipelines.entry(tag.id).or_default();
                if entry.tag.is_none() {
                    entry.tag = Some(tag.clone());
                }
                entry.ticks += d;
                entry.count += u64::from(pp.count);
            }
        }
    }
}

/// Time between sampled title list spans on this queue. A list that starts
/// before the previous one ends contributes overlap, never a negative gap.
fn between_lists(intervals: &mut [(u64, u64)], preludes: &mut [(u64, u64)]) -> (u64, u64, u64) {
    intervals.sort_unstable();
    preludes.sort_unstable();
    let (mut end, mut gap, mut overlap, mut known) = (None::<u64>, 0, 0, 0);
    let mut preludes = preludes.iter().copied().peekable();
    for &(a, b) in intervals.iter() {
        if let Some(previous) = end {
            if a > previous {
                gap += a - previous;
                let mut covered = previous;
                while let Some((start, finish)) =
                    preludes.peek().copied().filter(|&(start, _)| start < a)
                {
                    let clipped = finish.min(a);
                    known += clipped.saturating_sub(start.max(covered));
                    covered = covered.max(clipped);
                    if finish > a {
                        break;
                    }
                    preludes.next();
                }
            }
            overlap += previous.min(b).saturating_sub(a);
        }
        end = Some(end.map_or(b, |previous| previous.max(b)));
    }
    (gap, overlap, known)
}

fn rank_profile(acc: &SampleAcc) -> Vec<RankedPipeline> {
    let mut totals = HashMap::<u64, RankedPipeline>::new();
    for (key, &(ticks, count)) in &acc.commands {
        if let Some(tag) = &key.tag {
            let row = totals.entry(tag.id).or_insert_with(|| RankedPipeline {
                tag: tag.clone(),
                ticks: 0,
                count: 0,
            });
            row.ticks += ticks;
            row.count += count;
        }
    }
    let mut rows: Vec<_> = totals.into_values().collect();
    rows.sort_unstable_by(|a, b| b.ticks.cmp(&a.ticks).then_with(|| a.tag.id.cmp(&b.tag.id)));
    rows.truncate(25);
    rows
}

fn profile_totals(acc: &SampleAcc) -> (u64, u64, u64, i64) {
    let (mut work, mut transfers, mut barriers) = (0, 0, 0);
    for (key, &(ticks, _)) in &acc.commands {
        match key.command {
            Command::BarrierGroup | Command::GlobalUavBarrier | Command::EnhancedBarrier => {
                barriers += ticks
            }
            command if command.is_pipeline_work() => work += ticks,
            _ => transfers += ticks,
        }
    }
    (
        work,
        transfers,
        barriers,
        acc.title_ticks - (work + transfers + barriers) as i64,
    )
}

fn log_profile(mut sample: PassSample, frequency: u64) {
    let acc = &mut sample.acc;
    let frames = (sample.last - sample.first + 1) as f64;
    let ms = |ticks: i64| ticks as f64 * 1e3 / frequency.max(1) as f64 / frames;
    let (work, transfers, barriers, residual) = profile_totals(acc);
    let (between, overlap, preludes) =
        between_lists(&mut acc.title_intervals, &mut acc.prelude_intervals);
    tracing::info!(
        "card profile (VICTORY_CARD_PROFILE=1), frame {}, ms/frame: title {:.2}, draw/dispatch {:.2}, clear/copy/resolve {:.2}, +         barrier groups {:.2}, unassigned inside lists {:.2}, translator spans {:.2}, between sampled lists {:.2}, +         list overlap {:.2}; {}/{} title stretches timed, {} commands timed, {} command pairs lost, {} list/inner pairs lost, {} commands or spans dropped",
        sample.first,
        ms(acc.title_ticks),
        ms(work as i64),
        ms(transfers as i64),
        ms(barriers as i64),
        ms(residual),
        ms(acc.inner_ticks.iter().sum::<u64>() as i64),
        ms(between as i64),
        ms(overlap as i64),
        acc.title_lists,
        acc.title_submitted,
        acc.read,
        acc.lost,
        acc.title_lost,
        acc.dropped,
    );
    tracing::info!(
        "  inside translator spans: uploads {:.3}, clamps {:.3}, ordered indirect waits {:.3}, ambient {:.3} ms/frame; +         between lists: {:.3} ms/frame in sampled preludes or detiles, {:.3} ms/frame outside those",
        ms(acc.inner_ticks[Kind::Upload as usize] as i64),
        ms(acc.inner_ticks[Kind::Indirect as usize] as i64),
        ms(acc.inner_ticks[Kind::IndirectOrder as usize] as i64),
        ms(acc.inner_ticks[Kind::Ambient as usize] as i64),
        ms(preludes as i64),
        ms((between - preludes) as i64),
    );
    for (ring, time) in &acc.title_rings {
        tracing::info!(
            frame = sample.first,
            ring = ring.name(),
            kind = ring.kind,
            console_pipe_ring = ?ring.console,
            timed_stretches = time.stretches,
            card_ms_per_frame = format_args!("{:.3}", ms(time.ticks)),
            "card profile title ring (VICTORY_CARD_PROFILE=1)"
        );
    }
    let mut rows: Vec<_> = acc.commands.iter().collect();
    rows.sort_unstable_by(|(a, _), (b, _)| {
        a.command
            .cmp(&b.command)
            .then_with(|| a.targets.cmp(&b.targets))
            .then_with(|| {
                a.tag
                    .as_ref()
                    .map(|t| t.id)
                    .cmp(&b.tag.as_ref().map(|t| t.id))
            })
    });
    for (key, &(ticks, calls)) in rows.iter().copied().filter(|(k, _)| k.tag.is_none()) {
        tracing::info!(
            "  {:?}: {:.3} ms/frame, {calls} calls",
            key.command,
            ms(ticks as i64)
        );
    }
    for (rank, p) in rank_profile(acc).into_iter().enumerate() {
        let kind = if p.tag.kind == PassKind::Compute {
            "compute"
        } else {
            "graphics"
        };
        tracing::info!(
            "  pipeline #{:02} id={} {kind} ({}): {:.3} ms/frame, {} calls, shaders [{}]",
            rank + 1,
            p.tag.id,
            p.tag.kind.as_str(),
            ms(p.ticks as i64),
            p.count,
            p.tag.shaders,
        );
        for (key, &(ticks, calls)) in rows
            .iter()
            .copied()
            .filter(|(k, _)| k.tag.as_ref().is_some_and(|t| t.id == p.tag.id))
        {
            let targets = key
                .targets
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(|a| {
                    let slot = if a.depth {
                        String::from("DSV")
                    } else {
                        format!("RT{}", a.slot)
                    };
                    format!(
                        "{slot}={} {}x{} samples={} resource_format={} flags={:#x}",
                        a.format, a.width, a.height, a.samples, a.resource_format, a.flags
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            tracing::info!(
                "    {:?}: {:.3} ms/frame, {calls} calls, attachments [{}]",
                key.command,
                ms(ticks as i64),
                targets
            );
        }
    }
}

struct RankedPipeline {
    tag: Arc<PipelineTag>,
    ticks: u64,
    count: u64,
}

fn rank_passes(acc: &SampleAcc) -> (Vec<RankedPipeline>, u64, u64) {
    let mut list: Vec<RankedPipeline> = acc
        .pipelines
        .values()
        .filter_map(|v| {
            Some(RankedPipeline {
                tag: v.tag.clone()?,
                ticks: v.ticks,
                count: v.count,
            })
        })
        .collect();
    let total_draws: u64 = list.iter().map(|e| e.count).sum();
    let pipelines_count = list.len() as u64;
    list.sort_unstable_by(|a, b| b.ticks.cmp(&a.ticks).then_with(|| b.count.cmp(&a.count)).then_with(|| a.tag.id.cmp(&b.tag.id)));
    list.truncate(30);
    (list, total_draws, pipelines_count)
}

fn log_passes(sample: &PassSample, frequency: u64) {
    let acc = &sample.acc;
    let frames = (sample.last - sample.first + 1) as f64;
    let freq = frequency.max(1) as f64;
    let to_ms = |ticks: i64| ticks as f64 * 1e3 / freq / frames;
    let title_ticks = acc.title_ticks.max(0);
    let passes_ticks = acc.passes_ticks.max(0);
    let gaps_ticks = (title_ticks - passes_ticks).max(0);
    let title_ms = to_ms(title_ticks);
    let passes_ms = to_ms(passes_ticks);
    let gaps_ms = to_ms(gaps_ticks);
    let ordered_ms = to_ms(acc.ordered_ticks as i64);
    let base_ticks = title_ticks.max(passes_ticks);
    let gaps_pct = if base_ticks > 0 {
        100.0 * gaps_ticks as f64 / base_ticks as f64
    } else {
        0.0
    };
    let (top, total_draws, pipelines_count) = rank_passes(acc);
    tracing::info!(
        "the card's passes in frames {}-{} (VICTORY_CARD_PASSES=1, ms/frame): title lists {title_ms:.2} ms in {:.1} lists/frame, \
         pipelines {passes_ms:.2} ms ({:.0} draws/dispatches per frame, {} runs, {pipelines_count} pipelines in the window), \
         barriers/gaps {gaps_ms:.2} ms ({gaps_pct:.1}%), ordered indirect waits {ordered_ms:.2} ms (VICTORY_CARD_ORDER_CLOCK={}), \
         {} pipeline pairs read, {} lost, {} list/inner pairs lost",
        sample.first,
        sample.last,
        acc.title_lists as f64 / frames,
        total_draws as f64 / frames,
        acc.runs,
        u8::from(order_on()),
        acc.read,
        acc.lost,
        acc.title_lost,
    );
    for (rank, entry) in top.iter().enumerate() {
        let ms = to_ms(entry.ticks as i64);
        let pct = if base_ticks > 0 {
            100.0 * entry.ticks as f64 / base_ticks as f64
        } else {
            0.0
        };
        tracing::info!(
            "  pass #{:2}: {:>7.3} ms/frame ({:>5.1}%), count/frame {:>7.1}, kind {:<7}, shaders [{}]",
            rank + 1,
            ms,
            pct,
            entry.count as f64 / frames,
            entry.tag.kind.as_str(),
            entry.tag.shaders,
        );
    }
}

/// Adds the pairs' ticks to `sums` by kind, a pair timed inside another
/// kind taken off that one's: (pairs read, pairs lost). A pair is lost if
/// a stamp is 0 (not written, or its block was taken again) or they are
/// out of order or a second or more apart (at any frequency the card
/// reports, more than 10^9 ticks).
pub(crate) fn add_pairs(pairs: &[Pair], stamp: impl Fn(u32) -> u64, sums: &mut [i64; KINDS], counts: &mut [u64; KINDS]) -> (u64, u64) {
    let (mut read, mut lost) = (0, 0);
    for p in pairs {
        let (a, b) = (stamp(p.from), stamp(p.to));
        if a == 0 || b == 0 || b < a || b - a > 1_000_000_000 {
            lost += 1;
            continue;
        }
        let d = (b - a) as i64;
        sums[p.kind as usize] += d;
        counts[p.kind as usize] += 1;
        if let Some(inside) = p.inside {
            sums[inside as usize] -= d;
        }
        read += 1;
    }
    (read, lost)
}

/// The info line, per frame, after the frame line's "card's clock".
/// `completed`: the clock's signal the card reached.
pub(crate) fn line(frames: f64, completed: u64) {
    if !on() {
        return;
    }
    drain(completed);
    let Some(clock) = clock() else {
        return;
    };
    let ms = |k: Kind| TICKS[k as usize].swap(0, Ordering::Relaxed) as f64 * 1e3 / clock.frequency as f64 / frames.max(1e-9);
    let counts: Vec<f64> = (0..KINDS).map(|k| COUNTS[k].swap(0, Ordering::Relaxed) as f64 / frames.max(1e-9)).collect();
    let times: Vec<f64> = (0..KINDS as u8).map(|k| ms(Kind::from_u8(k))).collect();
    let ours: f64 = times.iter().skip(1).sum();
    let mut parts = String::new();
    for k in 1..KINDS {
        if counts[k] > 0.0 || times[k] != 0.0 {
            parts.push_str(&format!(", {} {:.1} ms ({:.1})", NAMES[k], times[k], counts[k]));
        }
    }
    let [read, lost] = [0, 1].map(|i| READ[i].swap(0, Ordering::Relaxed) as f64 / frames.max(1e-9));
    tracing::info!(
        "the card's time by list per frame (VICTORY_CARD_CLOCK=1; ms, and stretches): the title's lists {:.1} ms ({:.1}); \
         ours {ours:.1} ms{parts}; {read:.0} pairs of stamps read, {lost:.1} lost",
        times[0],
        counts[0],
    );
    title_ring_line(frames.max(1e-9), clock.frequency);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_attributes_stretches_and_internal_costs_to_the_submitting_ring() {
        use crate::queue::Ring;
        let graphics = Ring { kind: 0, console: Some((0, 0)) };
        let compute = Ring { kind: 2, console: Some((1, 0)) };
        let other_compute = Ring { kind: 2, console: Some((1, 1)) };
        let mut acc = SampleAcc::default();
        let title = |from, to, sample| Pair { from, to, kind: Kind::Title, inside: None, sample };
        for (ring, pairs) in [
            (graphics, vec![title(1, 101, 7), title(101, 141, 6)]),
            (compute, vec![
                title(101, 151, 7),
                title(151, 201, 7),
                Pair { from: 110, to: 130, kind: Kind::Indirect, inside: Some(Kind::Title), sample: 7 },
            ]),
            (other_compute, vec![title(201, 211, 7)]),
        ] {
            acc.add_readback(7, &Readback { pairs, ring: Some(ring), ..Readback::default() }, u64::from);
        }
        assert_eq!(acc.title_lists, 4);
        assert_eq!(acc.title_ticks, 190);
        assert_eq!(acc.title_rings[&graphics].ticks, 100);
        assert_eq!(acc.title_rings[&compute].ticks, 80);
        assert_eq!(acc.title_rings[&compute].stretches, 2);
        assert_eq!(acc.title_rings[&other_compute].ticks, 10);
    }

    #[test]
    fn slots_come_from_blocks_and_new_blocks_when_full() {
        let mut m = Marks::default();
        let mut next = 0u32;
        let mut take = || {
            let b = next;
            next += BLOCK;
            Some(b)
        };
        let mut got = Vec::new();
        for _ in 0..BLOCK + 3 {
            got.push(m.slot_with(&mut take).unwrap());
        }
        assert_eq!(got[0], 0);
        assert_eq!(got[(BLOCK - 1) as usize], BLOCK - 1);
        assert_eq!(got[BLOCK as usize], BLOCK);
        assert_eq!(m.blocks, vec![(0, BLOCK), (BLOCK, 3)]);
    }

    #[test]
    fn pairs_inside_are_taken_off_their_list_and_bad_ones_are_lost() {
        let stamps = [0u64, 100, 400, 150, 250, 0, 500, 450, 460];
        let pairs = [
            Pair { from: 1, to: 2, kind: Kind::Title, inside: None, sample: 0 },
            Pair { from: 3, to: 4, kind: Kind::Upload, inside: Some(Kind::Title), sample: 0 },
            // A stamp never written.
            Pair { from: 5, to: 6, kind: Kind::Prelude, inside: None, sample: 0 },
            // Out of order.
            Pair { from: 6, to: 7, kind: Kind::Prelude, inside: None, sample: 0 },
            Pair { from: 7, to: 8, kind: Kind::CardUp, inside: None, sample: 0 },
        ];
        let mut sums = [0i64; KINDS];
        let mut counts = [0u64; KINDS];
        let (read, lost) = add_pairs(&pairs, |s| stamps[s as usize], &mut sums, &mut counts);
        assert_eq!((read, lost), (3, 2));
        assert_eq!(sums[Kind::Title as usize], 300 - 100);
        assert_eq!(sums[Kind::Upload as usize], 100);
        assert_eq!(sums[Kind::CardUp as usize], 10);
        assert_eq!(sums[Kind::Prelude as usize], 0);
        assert_eq!(counts[Kind::Title as usize], 1);
        assert_eq!(counts[Kind::Upload as usize], 1);
    }

    #[test]
    fn kinds_round_trip_and_have_names() {
        for k in 0..KINDS as u8 {
            assert_eq!(Kind::from_u8(k) as u8, k);
            assert!(!NAMES[k as usize].is_empty());
        }
    }

    #[test]
    fn parse_every_s_defaults_to_ten() {
        assert_eq!(parse_every_s(None), Duration::from_secs(10));
        assert_eq!(parse_every_s(Some("")), Duration::from_secs(10));
        assert_eq!(parse_every_s(Some("0")), Duration::from_secs(10));
        assert_eq!(parse_every_s(Some("5")), Duration::from_secs(5));
        assert_eq!(parse_every_s(Some("0.5")), Duration::from_millis(500));
    }

    #[test]
    fn pass_window_defaults_to_one_and_caps_query_volume() {
        assert_eq!(parse_passes_frames(None), 1);
        assert_eq!(parse_passes_frames(Some("0")), 1);
        assert_eq!(parse_passes_frames(Some(" 6 ")), 6);
        assert_eq!(parse_passes_frames(Some("80")), 8);
    }

    #[test]
    fn sample_pairs_rank_top_thirty_and_subtract_inner() {
        let stamps = [0u64, 100, 1100, 200, 300, 350, 750, 800, 1000];
        let mut tags = Vec::new();
        for i in 0..35 {
            tags.push(PipelineTag::new(PassKind::Compute, format!("compute {i:016x}")));
        }
        let pairs = [
            // Title list: 1000 ticks, minus 100 ticks of Indirect = 900 ticks title work.
            Pair { from: 1, to: 2, kind: Kind::Title, inside: None, sample: 7 },
            Pair { from: 3, to: 4, kind: Kind::IndirectOrder, inside: Some(Kind::Title), sample: 7 },
            Pair { from: 0, to: 4, kind: Kind::Title, inside: None, sample: 7 },
            // Other sample ignored.
            Pair { from: 1, to: 2, kind: Kind::Title, inside: None, sample: 8 },
        ];
        let mut pass_pairs = vec![
            PassPair {
                sample: 7,
                from: 5,
                to: 6,
                label: PassLabel::Run(tags[0].clone()),
                count: 3,
            },
            PassPair {
                sample: 7,
                from: 7,
                to: 8,
                label: PassLabel::Run(tags[1].clone()),
                count: 2,
            },
            // Bad pair (stamp 0) counted as lost.
            PassPair {
                sample: 7,
                from: 0,
                to: 8,
                label: PassLabel::Run(tags[0].clone()),
                count: 1,
            },
        ];
        for tag in &tags[2..] {
            pass_pairs.push(PassPair {
                sample: 7,
                from: 7,
                to: 8,
                label: PassLabel::Run(tag.clone()),
                count: 1,
            });
        }
        let mut acc = SampleAcc::default();
        add_sample_pairs(7, &pairs, &pass_pairs, |s| stamps[s as usize], &mut acc);
        assert_eq!(acc.title_ticks, 900);
        assert_eq!(acc.ordered_ticks, 100);
        assert_eq!(acc.title_lists, 1);
        assert_eq!(acc.title_lost, 1);
        assert_eq!(acc.read, 35);
        assert_eq!(acc.lost, 1);
        let (ranked, total_draws, pipelines_count) = rank_passes(&acc);
        assert_eq!(pipelines_count, 35);
        assert_eq!(total_draws, 3 + 2 + 33);
        assert_eq!(ranked.len(), 30);
        assert_eq!(ranked[0].tag.id, tags[0].id);
        assert_eq!(ranked[0].ticks, 400);
        assert_eq!(ranked[0].count, 3);
    }

    #[test]
    fn profile_counts_each_command_and_rolls_target_variants_up_by_pipeline() {
        let tag = PipelineTag::new(PassKind::Pixel, "vs ab ps cd".into());
        let targets = |width, height| -> Arc<[Attachment]> {
            Arc::from([Attachment {
                depth: false,
                slot: 0,
                format: 28,
                resource_format: 27,
                width,
                height,
                samples: 1,
                flags: 1,
            }])
        };
        let a = targets(3840, 2160);
        let b = targets(1920, 1080);
        let pair = |command, tag, targets, from, to| PassPair {
            sample: 7,
            from,
            to,
            label: PassLabel::Command(CommandKey {
                command,
                tag,
                targets,
            }),
            count: 1,
        };
        let rows = [
            pair(Command::Draw, Some(tag.clone()), Some(a.clone()), 125, 150),
            pair(Command::Draw, Some(tag.clone()), Some(a), 150, 200),
            pair(Command::DrawIndexed, Some(tag.clone()), Some(b), 210, 230),
            pair(Command::Copy, None, None, 230, 240),
            pair(Command::Clear, None, None, 240, 245),
            pair(Command::Resolve, None, None, 245, 250),
            pair(Command::GlobalUavBarrier, None, None, 250, 260),
            pair(Command::Dispatch, None, None, 261, 0),
            PassPair {
                sample: 8,
                ..pair(Command::Copy, None, None, 260, 285)
            },
        ];
        let ranges = [
            Pair {
                sample: 7,
                from: 100,
                to: 320,
                kind: Kind::Title,
                inside: None,
            },
            Pair {
                sample: 7,
                from: 260,
                to: 280,
                kind: Kind::Indirect,
                inside: Some(Kind::Title),
            },
        ];
        let mut acc = SampleAcc::default();
        add_sample_pairs(7, &ranges, &rows, u64::from, &mut acc);
        assert_eq!(
            (
                acc.title_ticks,
                acc.inner_ticks[Kind::Indirect as usize],
                acc.read,
                acc.lost
            ),
            (200, 20, 7, 1)
        );
        assert_eq!(profile_totals(&acc), (95, 20, 10, 75));
        let ranked = rank_profile(&acc);
        assert_eq!(ranked.len(), 1);
        assert_eq!(
            (ranked[0].tag.id, ranked[0].ticks, ranked[0].count),
            (tag.id, 95, 3)
        );
        assert_eq!(
            acc.commands.keys().filter(|k| k.targets.is_some()).count(),
            2
        );
        for id in 0..29 {
            let tag = PipelineTag::new(PassKind::Compute, format!("cs {id:016x}"));
            acc.commands.insert(
                CommandKey {
                    command: Command::Dispatch,
                    tag: Some(tag),
                    targets: None,
                },
                (id, 1),
            );
        }
        assert_eq!(rank_profile(&acc).len(), 25);
        assert_eq!(rank_profile(&acc)[0].tag.id, tag.id);
    }

    #[test]
    fn between_lists_uses_the_union_even_if_intervals_are_out_of_order() {
        let mut intervals = [(30, 40), (6, 8), (5, 15), (10, 20), (40, 45)];
        let mut preludes = [(25, 28), (17, 23), (21, 26), (29, 35), (0, 5)];
        assert_eq!(between_lists(&mut intervals, &mut preludes), (10, 7, 9));
        assert_eq!(between_lists(&mut [], &mut []), (0, 0, 0));
    }

    #[test]
    fn readback_keeps_a_block_reserved_after_the_list_resets() {
        static FREE: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let lease = Arc::new(BlockLease {
            first: 32,
            free: &FREE,
        });
        let probe = Arc::downgrade(&lease);
        let mut list = Marks {
            leases: vec![lease],
            blocks: vec![(32, 1)],
            ..Marks::default()
        };
        let mut send = Marks::default();
        send.join(&mut list, 1);
        let readback = send.take_pairs();
        list.clear();
        assert!(probe.upgrade().is_some());
        drop(readback);
        assert!(probe.upgrade().is_none());
        assert_eq!(*FREE.lock().unwrap(), vec![32]);
    }

    #[test]
    fn collector_waits_for_last_host_present_and_its_sampled_lists() {
        let mut c = PassesCollector::new();
        let t0 = Instant::now();
        let every = Duration::from_secs(10);
        let t1 = t0 + every;
        c.on_present_call(1, t0, every, 3);
        assert_eq!(c.recording_id(), 0);
        c.on_present_call(2, t1, every, 3);
        let id = c.recording_id();
        assert_ne!(id, 0);
        c.on_present_call(3, t1, every, 3);
        c.on_present_call(4, t1, every, 3);
        assert_eq!(c.recording_id(), id);
        c.on_present_call(5, t1, every, 3);
        assert_eq!(c.recording_id(), 0);
        let pair = Pair {
            from: 1,
            to: 2,
            kind: Kind::Title,
            inside: None,
            sample: id,
        };
        c.note_sent(
            42,
            &Readback {
                pairs: vec![pair],
                title_submitted: 2,
                ..Readback::default()
            },
        );
        c.on_host_presented(4);
        assert!(c.finish_if_drained(42, t1, every).is_none());
        c.on_host_presented(5);
        c.note_sent(
            43,
            &Readback {
                pairs: vec![pair],
                ..Readback::default()
            },
        );
        assert!(c.sample_for(43).is_none());
        assert!(c.sample_for(42).is_some());
        assert!(c.finish_if_drained(41, t1, every).is_none());
        let done = c.finish_if_drained(42, t1, every).unwrap();
        assert_eq!((done.first, done.last), (3, 5));
        assert_eq!(c.recording_id(), 0);
    }

    #[test]
    fn empty_present_window_rearms_sampling() {
        let mut c = PassesCollector::new();
        let t0 = Instant::now();
        let every = Duration::from_secs(10);
        let t1 = t0 + every;
        c.on_present_call(1, t0, every, 1);
        c.on_present_call(2, t1, every, 1);
        c.on_present_call(3, t1, every, 1);
        c.on_host_presented(3);
        let empty = c.finish_if_drained(0, t1, every).unwrap();
        assert_eq!(empty.acc.title_lists, 0);
        c.on_present_call(4, t1 + every, every, 1);
        assert_eq!(c.recording_id(), empty.id + 1);
    }
}
