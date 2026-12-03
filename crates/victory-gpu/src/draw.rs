//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use victory_shader::resource::{RootHeapRead, RootIndexedView};
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::host::card_clock::{Attachment, Command};
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// Prepare a decoration bake's texture inputs on its own list.
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| bake_exact_from(std::env::var_os("VICTORY_BAKE_EXACT").as_deref()))
}

fn bake_exact_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// Whether startup texture staging and decoration-bake passes avoid long
/// single-frame stalls (`VICTORY_START_SMOOTH=1`; off by default).
pub(crate) fn start_smooth() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| start_smooth_from(std::env::var("VICTORY_START_SMOOTH").ok().as_deref()))
}

fn start_smooth_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Budget `(ms, bytes)` for a synchronous early-texture or decoration-bake
/// pass on one frame.
fn early_pass_budget(bake: bool, first: bool, early_ms: u64, left: u64, smooth: bool) -> Option<(u64, u64)> {
    if bake && left > 0 {
        // What a bake may read must be there now: up to 2 GiB (spread per
        // frame when `VICTORY_START_SMOOTH=1`).
        let ms = if smooth { left.min(early_ms.max(12)) } else { left };
        Some((ms, 2 << 30))
    } else if first && early_ms > 0 {
        Some((early_ms, 64 << 20))
    } else {
        None
    }
}

fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_some_and(|v| v == "1"))
}

/// Whether textures picked by index are looked at again by wall time
/// (`VICTORY_RECHECK_SECONDS=1`; off by default).
fn recheck_seconds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| recheck_seconds_from(std::env::var_os("VICTORY_RECHECK_SECONDS").as_deref()))
}

fn recheck_seconds_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// Whether a recheck look in the frame schedule marks history dirty and keeps
/// a changed slot in the queue when nothing was staged (`VICTORY_RECHECK_KEEP=1`;
/// off by default, always active when `VICTORY_RECHECK_SECONDS=1`).
fn recheck_keep() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| recheck_keep_from(std::env::var_os("VICTORY_RECHECK_KEEP").as_deref()))
}

fn recheck_keep_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

#[test]
fn exact_bakes_require_opt_in() {
    use std::ffi::OsStr;
    assert!(!bake_exact_from(None));
    assert!(!bake_exact_from(Some(OsStr::new("0"))));
    assert!(bake_exact_from(Some(OsStr::new("1"))));
}

#[test]
fn start_smooth_defaults_off_and_caps_single_frame_bake_budget() {
    assert!(!start_smooth_from(None));
    assert!(!start_smooth_from(Some("0")));
    assert!(!start_smooth_from(Some("yes")));
    assert!(start_smooth_from(Some(" 1 ")));

    // Default behavior keeps the full remaining bake budget in one frame.
    assert_eq!(early_pass_budget(true, true, 12, 1500, false), Some((1500, 2 << 30)));
    assert_eq!(early_pass_budget(false, true, 12, 1500, false), Some((12, 64 << 20)));
    assert_eq!(early_pass_budget(false, false, 12, 1500, false), None);

    // Smooth startup spreads bake passes per frame while respecting smaller `left`.
    assert_eq!(early_pass_budget(true, true, 12, 1500, true), Some((12, 2 << 30)));
    assert_eq!(early_pass_budget(true, false, 20, 1500, true), Some((20, 2 << 30)));
    assert_eq!(early_pass_budget(true, true, 0, 5, true), Some((5, 2 << 30)));
    assert_eq!(early_pass_budget(true, true, 12, 0, true), Some((12, 64 << 20)));
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours, until one of these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_none_or(|v| v != "0"))
}

/// Whether indirect executions whose arguments or count lie in title memory
/// the card reads in place (renderer port 1, `VICTORY_PORT_CONSTANTS=1`) are
/// clamped alone, right before they run (`VICTORY_PORT_CONSTANTS_ORDER`, on by
/// default when port 1 is on; `=0`: in batches and windows as any other).
///
/// A batch or a window clamps records ahead: in the pass recorded where it
/// was opened, before the commands between it and the execution that reads
/// the record. For a host copy that is fine, its bytes are the title's of
/// the submission. Where the card reads the title's memory in place, the
/// records the title's culling passes write between the two are read before
/// they are written, so the execution draws records of an earlier frame or
/// none.
fn in_place_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        in_place_order_from(
            crate::port::on(),
            std::env::var("VICTORY_PORT_CONSTANTS_ORDER").ok().as_deref(),
        )
    })
}

fn in_place_order_from(port1: bool, value: Option<&str>) -> bool {
    // On with port 1: the title's objects show from their first frame. Each
    // clamp first waits for every shader write before it (stripes over the
    // whole picture without that wait, kl77 and kl95; none with it, kl100).
    port1 && value.is_none_or(|v| v.trim() != "0")
}

/// With [`in_place_order`]: whether such executions never share a batch
/// (unset or `VICTORY_PORT_CONSTANTS_ORDER_ALONE=1`: clamped alone right
/// before running; `=0`: allowed in a batch opened after the last shader write).
fn in_place_alone() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| in_place_alone_from(std::env::var("VICTORY_PORT_CONSTANTS_ORDER_ALONE").ok().as_deref()))
}

fn in_place_alone_from(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Since the last line: indirect executions with arguments or count in place,
/// those ordered for it, and the 1 MiB ranges they came from (diagnostics).
static IN_PLACE_INDIRECT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static IN_PLACE_RANGES: std::sync::Mutex<std::collections::BTreeMap<u64, [u64; 3]>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Records an indirect execution of `kind` with arguments or count at `arguments` in place.
fn in_place_indirect(arguments: u64, kind: u32) {
    IN_PLACE_INDIRECT[0].fetch_add(1, Ordering::Relaxed);
    IN_PLACE_INDIRECT[1].fetch_add(u64::from(in_place_order()), Ordering::Relaxed);
    let slot = match kind {
        2 => 1,
        10 => 2,
        _ => 0,
    };
    let mut ranges = IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    ranges.entry(arguments >> 20).or_default()[slot] += 1;
}

/// Logs indirect executions with arguments or count in place per frame over
/// `frames`, and the 1 MiB ranges most of them came from.
pub(crate) fn in_place_indirect_line(frames: f64) {
    let [all, alone] = [0, 1].map(|i| IN_PLACE_INDIRECT[i].swap(0, Ordering::Relaxed));
    if all == 0 {
        return;
    }
    let ranges = std::mem::take(&mut *IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner()));
    let mut by: Vec<(u64, [u64; 3])> = ranges.into_iter().collect();
    by.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
    let top: Vec<String> = by
        .iter()
        .take(6)
        .map(|(mb, n)| {
            format!(
                "{:#x}+1MiB: {:.0} draws {:.0} dispatches {:.0} mesh",
                mb << 20,
                n[0] as f64 / frames,
                n[1] as f64 / frames,
                n[2] as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "renderer port 1: indirect executions with arguments or count in place per frame: {:.0}, of them {:.0} clamped after every shader write before them (VICTORY_PORT_CONSTANTS_ORDER); from {} ranges of 1 MiB, the busiest: {}",
        all as f64 / frames,
        alone as f64 / frames,
        by.len(),
        top.join("; ")
    );
}

/// Whether single-record indirect executions without a count buffer are clamped
/// in batches (`VICTORY_INDIRECT_BATCH=1` or `2`; default `0`, off).
///
/// Mode `1` closes a batch whenever a dispatch or a buffer-storing/unknown
/// draw is recorded so any argument writes are visible to subsequent batches.
/// Mode `2` keeps a batch open across dispatches until a barrier, sync, or
/// draw (`State::synced`), avoiding redundant waits between independent
/// dispatches.
pub(crate) fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_INDIRECT_BATCH").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some(v) => {
            let n = batches_from(Some(v));
            if n == 0 {
                u8::from(crate::barriers::lean())
            } else {
                n
            }
        }
        None => u8::from(crate::barriers::lean()),
    })
}

/// Whether single-record dispatches of programs that take the number of
/// their first group (run in two parts, [`crate::indirect::bound_split`])
/// are clamped in the open batch too (`VICTORY_INDIRECT_PARTS_BATCH=1`;
/// off by default; acts only with [`batches`]).
///
/// Every one-dimensional compute program that reads its group number takes
/// a group base, so nearly all of the title's indirect dispatches run in
/// parts, and those were never batched: each was clamped alone between two
/// waits for every shader write (kl158: 3,046 clamp dispatches and 6,092
/// such waits a frame, 0 batched; kl111 with `VICTORY_INDIRECT_BATCH=2`:
/// 54 of 2,500 batched). The batch writes the same two records into the
/// record's slot as the clamp alone does, so the same groups run.
pub(crate) fn parts_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_INDIRECT_PARTS_BATCH").ok().as_deref() {
        Some(v) => parts_batch_from(Some(v)),
        None => crate::barriers::lean(),
    })
}

fn parts_batch_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Keep an indirect batch open at a sync after dispatches which cannot
/// write buffers. A new buffer write binding still ends reuse of the batch.
fn batch_read_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::barriers::lean_or("VICTORY_INDIRECT_BATCH_READ_ONLY"))
}

/// Whether a dispatch (`parts`: one in parts) may be clamped in a batch.
fn batchable(alone: bool, mode: u8, parts: bool, parts_batch: bool, max: u32, count: bool) -> bool {
    !alone && mode > 0 && (!parts || parts_batch) && max == 1 && !count
}

fn batches_from(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Records clamped by the currently open batch pass ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Whether dispatches ran since this batch opened (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
    /// The list's [`HostList::writes_so_far`] when the batch opened.
    writes: u64,
    /// A sync passed without a dispatch known to store since opening.
    passed_sync: bool,
}

/// Whether a batch opened when the list's write count was `opened` may take
/// one more record now that it is `now` (`VICTORY_INDIRECT_BATCH=1`).
///
/// The batch's pass is recorded where it opens and reads every record it
/// takes there, also those of executions recorded later; so a record that
/// something recorded in between wrote would be read before it was
/// written. Dispatches and draws whose shaders store close the batch
/// ([`State::buffers_written`], [`State::drew`]), but other commands of
/// ours that bind a host copy for writing (expanded rectangles, passes
/// over heap buffers, anything new) did not, and run 62 drew lines across
/// the picture with the switch. With mode 1 any host copy moved to the
/// write state since the batch opened closes it, wherever it was asked
/// from. Mode 2 keeps its own rule (it stays open across dispatches until
/// a wait).
fn batch_still_open(mode: u8, passed_sync: bool, opened: u64, now: u64) -> bool {
    (mode != 1 && !passed_sync) || opened == now
}

/// Recent host copies used for indirect arguments, so a newly opened batch can
/// bind up to `SOURCES` buffers upfront.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> =
    std::sync::Mutex::new(Vec::new());

/// Returns live copies from [`ARGUMENT_COPIES`] and moves `first` to the front.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter(|s| s.id() != first.id())
        .collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// Whether per-list draw-state caching is on (`VICTORY_DRAW_STATE_CACHE=1`;
/// off by default). Skips redundant root/IA/target bindings, avoids per-draw
/// `user_data` allocations, caches resolved pipelines/buffers/root views per
/// list, and caches host RTV/DSV descriptors by `(resource, desc)`.
pub(crate) fn draw_state_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| draw_state_cache_from(std::env::var("VICTORY_DRAW_STATE_CACHE").ok().as_deref()))
}

fn draw_state_cache_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Whether redundant host `Set*Root*` calls are skipped using the per-list
/// root signature and root argument cache (`VICTORY_ROOT_BIND_CACHE=1`; off by default).
pub(crate) fn root_bind_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| root_bind_cache_from(std::env::var("VICTORY_ROOT_BIND_CACHE").ok().as_deref()))
}

fn root_bind_cache_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Whether descriptor table and view resolution caching is on
/// (`VICTORY_TABLE_CACHE=1`; off by default). Caches per-list non-fresh table
/// entries, shares dynamic tables across ring-buffer addresses with identical
/// slot contents, replaces per-draw SipHash with word hashing + exact check,
/// caches `ResolvedReadable` actions on hits, and caches per-list texture
/// transition states.
pub(crate) fn table_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| table_cache_from(std::env::var("VICTORY_TABLE_CACHE").ok().as_deref()))
}

fn table_cache_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[derive(Clone)]
struct ResolvedReadable {
    buffer: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64, bool, bool)>,
    tex_srv: Option<(usize, Option<ID3D12Resource>, Option<usize>)>,
    tex_uav: Option<usize>,
    is_texture: bool,
    last_copy_gen: u64,
}

impl ResolvedReadable {
    fn is_texture(&self) -> bool {
        self.is_texture
    }
}

type FreshSlotEntry = (Vec<[u32; 3]>, u32, Vec<u32>);

fn fast_hash_words(words: &[[u32; 3]]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = K ^ (words.len() as u64);
    for &[a, b, c] in words {
        let x = u64::from(a) | (u64::from(b) << 32);
        h = (h ^ x).wrapping_mul(K);
        h ^= h >> 29;
        h = (h ^ u64::from(c)).wrapping_mul(K);
        h ^= h >> 31;
    }
    h ^ (h >> 32)
}

fn fast_hash_selected(slot: u8, selected: &[u32]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = K ^ u64::from(slot) ^ ((selected.len() as u64) << 16);
    for &idx in selected {
        h = (h ^ u64::from(idx)).wrapping_mul(K);
        h ^= h >> 31;
    }
    h ^ (h >> 32)
}

fn kind_tag(kind: ResourceType) -> u8 {
    match kind {
        ResourceType::Cbv => 0,
        ResourceType::Srv => 1,
        ResourceType::Uav => 2,
        ResourceType::Sampler => 3,
        ResourceType::Other(v) => v.saturating_add(4),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RootConstants {
    len: u8,
    vals: [u32; 64],
}

impl RootConstants {
    fn from_slice(values: &[u32]) -> Option<Self> {
        if values.len() > 64 {
            return None;
        }
        let mut vals = [0u32; 64];
        vals[..values.len()].copy_from_slice(values);
        Some(Self {
            len: values.len() as u8,
            vals,
        })
    }

    #[inline]
    fn matches(&self, values: &[u32]) -> bool {
        usize::from(self.len) == values.len() && &self.vals[..usize::from(self.len)] == values
    }
}

#[derive(Clone, PartialEq, Eq)]
enum BoundRoot {
    None,
    Constants(RootConstants),
    LargeConstants(Vec<u32>),
    Table(u64),
    Cbv(u64),
    Srv(u64),
    Uav(u64),
}

impl BoundRoot {
    fn constants(values: &[u32]) -> Self {
        match RootConstants::from_slice(values) {
            Some(c) => Self::Constants(c),
            None => Self::LargeConstants(values.to_vec()),
        }
    }
}

#[derive(Clone)]
struct ResolvedBuffer {
    address: u64,
    size: u32,
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    gpu: u64,
    copy_gen: u64,
    vram_gen: u64,
}

#[derive(Clone)]
struct RootShadow {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    base_gpu: u64,
    unordered_ok: Option<bool>,
    refreshed: Option<(u64, u64)>,
    generation: u64,
    vram_gen: u64,
}

struct ResolvedSlots([Option<ResolvedBuffer>; 32]);

impl Default for ResolvedSlots {
    fn default() -> Self {
        Self([const { None }; 32])
    }
}

#[derive(Default)]
struct HostVbViews([D3D12_VERTEX_BUFFER_VIEW; 32]);


/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// Open batch of clamped indirect records ([`batches`]).
    batch: Option<Batch>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), u32>,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// Draw-state caches (`VICTORY_DRAW_STATE_CACHE=1`).
    cached_skipped: Option<(usize, bool)>,
    cached_pipeline: Option<(usize, usize, bool)>,
    /// The variant chosen for the current command, including a pending PSO.
    command_pipeline: Option<Option<(usize, bool)>>,
    host_root_params: [Vec<BoundRoot>; 2],
    user_data_scratch: Vec<u32>,
    vb_cache: ResolvedSlots,
    ib_cache: Option<ResolvedBuffer>,
    host_vb_mask: u32,
    host_vb_count: usize,
    host_vb_views: HostVbViews,
    host_ib_view: Option<D3D12_INDEX_BUFFER_VIEW>,
    root_shadows: std::collections::HashMap<u64, RootShadow>,
    unaligned_cbv_cache: std::collections::HashMap<(u64, u64), (u64, u64)>,
    host_targets_valid: bool,
    host_rtv_records: Vec<Option<crate::descriptor::RtvRecord>>,
    host_dsv_record: Option<crate::descriptor::RtvRecord>,
    profile_targets: Option<Arc<[Attachment]>>,
    /// Descriptor table caches (`VICTORY_TABLE_CACHE=1`).
    table_entry_cache: std::collections::HashMap<(u64, u64, bool, u8), Option<ResolvedReadable>>,
    tabled_marked: std::collections::HashSet<(usize, u32)>,
    fresh_table_slots: std::collections::HashMap<(usize, u32, u64), Vec<FreshSlotEntry>>,
    fresh_table_readables: std::collections::HashMap<(u32, usize, u64, bool), Vec<ResolvedReadable>>,
    tables_fresh_scratch: Vec<u8>,
    tables_selected_scratch: Vec<u32>,
    tables_words_scratch: Vec<[u32; 3]>,
    /// Table reuse (`VICTORY_TABLE_REUSE=1`): the tables made afresh in
    /// this list by what their slots hold, wherever the title wrote them.
    made_tables: MadeTables,
    /// The dynamic slots this list takes its tables' from without a lock.
    slot_chunks: SlotChunks,
    /// The host resources this list's dynamic slots view, held while the
    /// slots are its own (instead of in the heap's lock-guarded table).
    held: std::collections::HashMap<usize, ID3D12Resource>,
    #[cfg(test)]
    root_cache_override: Option<bool>,
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        if !self.held.is_empty() {
            crate::host::retire(std::mem::take(&mut self.held));
        }
    }
}

fn profile_attachment(
    depth: bool,
    slot: usize,
    format: Option<DXGI_FORMAT>,
    mip: u32,
    texture: Option<&ID3D12Resource>,
) -> Attachment {
    // SAFETY: the resource, if any, is live.
    let desc = texture.map_or_else(D3D12_RESOURCE_DESC::default, |r| unsafe { r.GetDesc() });
    Attachment {
        depth,
        slot,
        format: format.unwrap_or(desc.Format).0,
        resource_format: desc.Format.0,
        width: if texture.is_some() {
            desc.Width.checked_shr(mip).unwrap_or(0).max(1)
        } else {
            0
        },
        height: if texture.is_some() {
            desc.Height.checked_shr(mip).unwrap_or(0).max(1)
        } else {
            0
        },
        samples: desc.SampleDesc.Count,
        flags: desc.Flags.0,
    }
}

fn rtv_mip(view: &D3D12_RENDER_TARGET_VIEW_DESC) -> u32 {
    // SAFETY: the view dimension selects the union field.
    unsafe {
        match view.ViewDimension {
            D3D12_RTV_DIMENSION_TEXTURE1D => view.Anonymous.Texture1D.MipSlice,
            D3D12_RTV_DIMENSION_TEXTURE1DARRAY => view.Anonymous.Texture1DArray.MipSlice,
            D3D12_RTV_DIMENSION_TEXTURE2D => view.Anonymous.Texture2D.MipSlice,
            D3D12_RTV_DIMENSION_TEXTURE2DARRAY => view.Anonymous.Texture2DArray.MipSlice,
            D3D12_RTV_DIMENSION_TEXTURE3D => view.Anonymous.Texture3D.MipSlice,
            _ => 0,
        }
    }
}

fn dsv_mip(view: &D3D12_DEPTH_STENCIL_VIEW_DESC) -> u32 {
    // SAFETY: the view dimension selects the union field.
    unsafe {
        match view.ViewDimension {
            D3D12_DSV_DIMENSION_TEXTURE1D => view.Anonymous.Texture1D.MipSlice,
            D3D12_DSV_DIMENSION_TEXTURE1DARRAY => view.Anonymous.Texture1DArray.MipSlice,
            D3D12_DSV_DIMENSION_TEXTURE2D => view.Anonymous.Texture2D.MipSlice,
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY => view.Anonymous.Texture2DArray.MipSlice,
            _ => 0,
        }
    }
}

/// Whether descriptor tables made afresh are reused across a list's draws
/// by what their slots hold, made without the heap's slot locks, and their
/// dynamic slots taken from runs the list holds (`VICTORY_TABLE_REUSE=1`;
/// off by default). See [`State::tables_reused`].
pub(crate) fn table_reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| table_reuse_from(std::env::var("VICTORY_TABLE_REUSE").ok().as_deref().or(Some("fresh"))))
}

fn table_reuse_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim(), "1" | "fresh"))
}

/// Whether, with [`table_reuse`], the entries of tables read from the
/// title's own slots are found made without the made-slots lock too
/// (`VICTORY_TABLE_REUSE=1`; `=fresh` leaves them as before). See
/// [`State::table_entry_reused`].
fn table_reuse_title() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| table_reuse_title_from(std::env::var("VICTORY_TABLE_REUSE").ok().as_deref()))
}

fn table_reuse_title_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Tables a list made afresh, by title heap, slot count and the records
/// their slots held (tag, view index, generation): a record the title
/// rewrites gets another generation, so a table whose slots changed in any
/// way is never found.
#[derive(Default)]
struct MadeTables(std::collections::HashMap<(usize, u32, u64), Vec<(Vec<[u32; 3]>, u32)>>);

impl MadeTables {
    fn find(&self, heap: usize, words: &[[u32; 3]]) -> Option<u32> {
        self.0
            .get(&(heap, words.len() as u32, fast_hash_words(words)))?
            .iter()
            .find(|(w, _)| w.as_slice() == words)
            .map(|&(_, first)| first)
    }

    fn insert(&mut self, heap: usize, words: &[[u32; 3]], first: u32) {
        self.0
            .entry((heap, words.len() as u32, fast_hash_words(words)))
            .or_default()
            .push((words.to_vec(), first));
    }

    fn clear(&mut self) {
        self.0.clear();
    }
}

/// Runs of dynamic slots a list took from a heap at once, its tables'
/// slots taken from them in turn with no lock: the heap's lock is taken
/// once a run, not once a table. Runs start at [`SlotChunks::FIRST`] slots
/// and double up to [`SlotChunks::MOST`], so a list of few tables holds
/// few slots it does not use; and none is taken once the heap has less
/// than a quarter of its dynamic slots free (the title has thousands of
/// lists in flight), the tables' slots then taken alone as before.
#[derive(Default)]
struct SlotChunks {
    /// Title heap, next free, end.
    runs: Vec<(usize, u32, u32)>,
    size: u32,
}

impl SlotChunks {
    const FIRST: u32 = 16;
    const MOST: u32 = 256;

    /// `n` slots of heap `heap`; `take` asks the heap for a run of the
    /// slots it is given and returns the first; `roomy`: whether the heap
    /// has room for runs. The run taken, if one was, comes back with the
    /// slots: the list gives it back whole.
    fn take(
        &mut self,
        heap: usize,
        n: u32,
        roomy: bool,
        mut take: impl FnMut(u32) -> Option<u32>,
    ) -> Option<(u32, Option<(u32, u32)>)> {
        if n == 0 {
            return None;
        }
        if let Some(run) = self.runs.iter_mut().find(|r| r.0 == heap)
            && run.2 - run.1 >= n
        {
            let first = run.1;
            run.1 += n;
            return Some((first, None));
        }
        let size = self.size.clamp(Self::FIRST, Self::MOST);
        if roomy
            && n < size
            && let Some(first) = take(size)
        {
            self.size = (size * 2).min(Self::MOST);
            let run = (heap, first + n, first + size);
            match self.runs.iter_mut().find(|r| r.0 == heap) {
                Some(r) => *r = run,
                None => self.runs.push(run),
            }
            return Some((first, Some((first, size))));
        }
        // Too long for a run, or no room for one: the slots alone.
        let first = take(n)?;
        Some((first, Some((first, n))))
    }

    fn clear(&mut self) {
        self.runs.clear();
        self.size = 0;
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        self.fresh_tables.clear();
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.vb_cache = ResolvedSlots::default();
        self.ib_cache = None;
        self.root_shadows.clear();
        self.unaligned_cbv_cache.clear();
        self.table_entry_cache.clear();
        self.tabled_marked.clear();
        self.fresh_table_slots.clear();
        self.fresh_table_readables.clear();
        self.made_tables.clear();
        self.slot_chunks.clear();
        if !self.held.is_empty() {
            crate::host::retire(std::mem::take(&mut self.held));
        }
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Why a draw, mesh dispatch or compute dispatch was counted in [`DROPPED`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum DropReason {
    BuilderOff = 0,
    NoPipeline = 1,
    Skipped = 2,
    BeingMade = 3,
    Untranslated = 4,
    NotInLibrary = 5,
    Refused = 6,
    Other = 7,
}

const DROP_REASONS: [(DropReason, &str); 8] = [
    (DropReason::BuilderOff, "builder_off"),
    (DropReason::NoPipeline, "no_pipeline"),
    (DropReason::Skipped, "skipped"),
    (DropReason::BeingMade, "making"),
    (DropReason::Untranslated, "untranslated"),
    (DropReason::NotInLibrary, "not_in_library"),
    (DropReason::Refused, "refused"),
    (DropReason::Other, "other"),
];

static DROPPED_BY_REASON: [AtomicU64; DROP_REASONS.len()] = [const { AtomicU64::new(0) }; DROP_REASONS.len()];

fn record_drop(reason: DropReason) {
    DROPPED.fetch_add(1, Ordering::Relaxed);
    DROPPED_BY_REASON[reason as usize].fetch_add(1, Ordering::Relaxed);
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

/// Per-reason counts for [`take_dropped`] since the last call.
pub(crate) fn take_dropped_reasons() -> [u64; DROP_REASONS.len()] {
    std::array::from_fn(|i| DROPPED_BY_REASON[i].swap(0, Ordering::Relaxed))
}

/// Formats per-frame drop counts by reason for the host frame line.
pub(crate) fn format_dropped_reasons(counts: &[u64; DROP_REASONS.len()], frames: f64) -> String {
    DROP_REASONS
        .iter()
        .map(|(reason, label)| format!("{label}={:.1}", counts[*reason as usize] as f64 / frames))
        .collect::<Vec<_>>()
        .join(" ")
}
#[derive(Default)]
struct RootSlot {
    generation: u64,
    index: Option<u32>,
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    vram_gen: u64,
}

impl RootSlot {
    /// A title can replace the buffer behind an unchanged root address while
    /// recording a list. Only allocate another descriptor if its owner changed.
    fn resolve(&mut self, find: impl FnOnce() -> Option<std::sync::Arc<crate::shadow::Shadow>>) {
        let generation = crate::shadow::buffer_generation();
        if self.index.is_none() || (crate::memory::ray_memory() && self.generation != generation) {
            let current = find();
            if self.shadow.as_ref().map(|s| s.id()) != current.as_ref().map(|s| s.id()) {
                self.index = None;
            }
            self.shadow = current;
            self.generation = generation;
        }
    }
}

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Where the pass over textures picked by index records its uploads: into
/// a list of the title's, or into lists of the thread that runs it ahead
/// (`crate::heap_worker`).
pub(crate) enum Into<'a> {
    List(&'a HostList),
    Ahead(&'a mut crate::heap_worker::Batch),
}

impl Into<'_> {
    /// The list to record into now (a list of the worker's is opened when
    /// first needed).
    fn list(&mut self) -> Option<&HostList> {
        match self {
            Into::List(list) => Some(list),
            Into::Ahead(batch) => batch.list(),
        }
    }
}
/// Of [`HEAP_BUFFER_MICROS`], since the last frame line: [0] the
/// microseconds of the pass over textures picked by index that runs inside
/// it (`heap_textures`), [1] the buffer slots the pass over buffer views
/// looked at, [2] the microseconds of its look at them, [3] of what
/// follows (the spans of the copies and their refreshes), [4] the passes
/// that looked at every slot (one in 16), and, of the look, an estimate
/// from one slot in 16 of the microseconds of [5] the host slots made
/// (`HostHeap::mirror`) and [6] the copies found (`buffer_copy`), summed
/// over the threads.
pub(crate) static HEAP_PASS_PARTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The longest single look since the last frame line: microseconds in the
/// high half, slot count in the low half. A longer look is always the
/// greater value.
static HEAP_PASS_LONGEST: AtomicU64 = AtomicU64::new(0);

fn note_longest_pass(us: u64, slots: u64) {
    let packed = (us.min(u32::MAX as u64) << 32) | slots.min(u32::MAX as u64);
    HEAP_PASS_LONGEST.fetch_max(packed, Ordering::Relaxed);
}

pub(crate) fn take_longest_pass() -> (u64, u64) {
    let packed = HEAP_PASS_LONGEST.swap(0, Ordering::Relaxed);
    (packed >> 32, packed & 0xffff_ffff)
}

/// Whether the heap pass's look at the slots written since the last pass
/// (`State::heap_buffers`) is spread over several threads
/// (`VICTORY_HEAP_PASS_WIDE`: unset or 0, the default, one thread as
/// before; 1, up to a quarter of the processor's threads, at most 6; a
/// larger number, that many, at most 16).
///
/// kl02: "heap buffers 1.0 passes 79-126 ms" a frame, for 43,000 slots
/// looked at a frame and 115,000 in the frames of the full pass. Each slot
/// is made on the host from the view it holds (`HostHeap::mirror`, behind
/// the host heap's own lock) and the host copy its view reads is found
/// (`buffer_copy`, the copies' tables, each behind its own lock). Slots do
/// not depend on one another there: with the switch a run of slots goes to
/// each thread, and the results are taken into the pass's table in the
/// slots' order, as one thread takes them.
pub(crate) fn heap_pass_wide() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let asked = std::env::var("VICTORY_HEAP_PASS_WIDE").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0);
        heap_pass_threads_for(asked, std::thread::available_parallelism().map_or(4, |n| n.get()))
    })
}

/// Hold each made-shard lock once per run of buffer slots, and remember
/// the host copy of each buffer for the whole look
/// (`VICTORY_HEAP_PASS_HOLD=1`, off by default). Off, each slot takes the
/// lock and finds its copy on its own, as before.
pub(crate) fn heap_pass_hold() -> bool {
    #[cfg(test)]
    if let Some(on) = HOLD_OVERRIDE.with(|cell| cell.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| heap_pass_hold_from(std::env::var("VICTORY_HEAP_PASS_HOLD").ok().as_deref()))
}

fn heap_pass_hold_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
thread_local! {
    static HOLD_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn set_heap_pass_hold(on: Option<bool>) {
    HOLD_OVERRIDE.with(|cell| cell.set(on));
}

/// [`heap_pass_wide`]'s threads for a switch's value and the processor's
/// threads.
fn heap_pass_threads_for(asked: usize, cpus: usize) -> usize {
    match asked {
        0 => 1,
        1 => (cpus / 4).clamp(2, 6),
        n => n.min(16),
    }
}

/// The threads for a look at `slots` slots: one below 4,096 slots (a
/// thread's start costs more than the look then).
fn heap_pass_threads(slots: usize) -> usize {
    heap_pass_split(heap_pass_wide(), slots)
}

/// Threads for `slots` slots with `wide` threads at most: 1 below 4,096,
/// and never fewer than 2,048 slots a thread.
fn heap_pass_split(wide: usize, slots: usize) -> usize {
    if wide <= 1 || slots < 4096 {
        return 1;
    }
    wide.min(slots / 2048).max(1)
}

/// `look` over `items` cut into `threads` runs, one to a thread (this one
/// with one run), and the results put back together in the items' order:
/// what `look(items)` gives, when `look` takes each item on its own.
fn in_runs<T: Sync, R: Send>(items: &[T], threads: usize, look: impl Fn(&[T]) -> Vec<R> + Sync) -> Vec<R> {
    if threads <= 1 || items.len() < 2 {
        return look(items);
    }
    let part = items.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let look = &look;
        let runs: Vec<_> = items.chunks(part).map(|p| scope.spawn(move || look(p))).collect();
        runs.into_iter()
            .flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    })
}

/// `VICTORY_HEAP_INCREMENTAL_PASS=0`: on every 16th frame pass, clear cached
/// heap buffer slots and re-mirror all buffer slots instead of validating
/// changed/unbacked/released slots incrementally (default `1`).
fn heap_incremental_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        heap_incremental_pass_from(std::env::var("VICTORY_HEAP_INCREMENTAL_PASS").ok().as_deref())
    })
}

fn heap_incremental_pass_from(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

fn heap_buffer_delta() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_BUFFER_DELTA").is_some_and(|v| v == "1"))
}

/// Batch slot updates and watched refreshes in the incremental buffer
/// pass (`VICTORY_HEAP_BUFFER_BATCH=1`, default off).
fn heap_buffer_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_BUFFER_BATCH").is_some_and(|v| v == "1"))
}

pub(crate) fn selected_heap_buffers_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SELECTED_HEAP_BUFFERS").is_some_and(|v| v == "1"))
}

fn trace_heap_buffer_shader(hash: &str, stage: &str, slot: u8, indexed_layout: bool, selected: bool) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_BUFFER_TRACE").is_some_and(|v| v == "1")) {
        return;
    }
    static SEEN: std::sync::Mutex<Option<std::collections::HashMap<String, u8>>> =
        std::sync::Mutex::new(None);
    let table_only = slot == victory_shader::emit::SLOT_TABLE_STRIDES;
    let bit = if selected { 4 } else { 1 << u8::from(table_only) };
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(Default::default);
        if let Some(mask) = seen.get_mut(hash) {
            if *mask & bit != 0 {
                return;
            }
            *mask |= bit;
        } else {
            seen.insert(hash.to_owned(), bit);
        }
    }
    tracing::info!(hash, stage, table_only, indexed_layout, selected, "shader bound buffer stride metadata");
}

fn heap_buffers_need_pass(
    first_on_list: bool,
    needs_heap_reads: bool,
    has_changes: bool,
    track_state: bool,
) -> bool {
    if track_state {
        first_on_list || needs_heap_reads || has_changes
    } else {
        first_on_list
    }
}

#[cfg(test)]
mod heap_pass_tests {
    use super::{
        heap_pass_hold, heap_pass_hold_from, heap_pass_split, heap_pass_threads_for, in_runs,
        note_longest_pass, set_heap_pass_hold, take_longest_pass, HEAP_PASS_LONGEST,
    };
    use std::sync::atomic::Ordering;

    /// On several threads the look gives what it gives on one, in order,
    /// whatever the cut; and every item is looked at once.
    #[test]
    fn runs_on_threads_give_what_one_thread_gives() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let items: Vec<u32> = (0..5_001u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        let look = |part: &[u32]| -> Vec<(u32, Option<u64>)> {
            part.iter().map(|&i| (i, (i % 3 != 0).then(|| u64::from(i) * 7))).collect()
        };
        let one = look(&items);
        for threads in [1usize, 2, 3, 6, 16, 61] {
            let seen = AtomicUsize::new(0);
            let many = in_runs(&items, threads, |p: &[u32]| {
                seen.fetch_add(p.len(), Ordering::Relaxed);
                look(p)
            });
            assert_eq!(many, one, "{threads} threads");
            assert_eq!(seen.load(Ordering::Relaxed), items.len());
        }
        assert!(in_runs(&[] as &[u32], 4, look).is_empty());
    }

    #[test]
    fn the_switch_gives_one_thread_unless_set() {
        assert_eq!(heap_pass_threads_for(0, 20), 1);
        assert_eq!(heap_pass_threads_for(1, 20), 5);
        assert_eq!(heap_pass_threads_for(1, 4), 2);
        assert_eq!(heap_pass_threads_for(1, 64), 6);
        assert_eq!(heap_pass_threads_for(8, 20), 8);
        assert_eq!(heap_pass_threads_for(99, 20), 16);
    }

    #[test]
    fn small_looks_stay_on_one_thread() {
        assert_eq!(heap_pass_split(1, 1_000_000), 1);
        assert_eq!(heap_pass_split(6, 4095), 1);
        assert_eq!(heap_pass_split(6, 4096), 2);
        assert_eq!(heap_pass_split(6, 43_000), 6);
        assert_eq!(heap_pass_split(6, 9000), 4);
    }

    /// The runs the slots are cut into for the threads, taken back in
    /// order, are the slots in their order: each slot once.
    #[test]
    fn the_runs_cover_the_slots_in_order() {
        for (wide, n) in [(2usize, 4096usize), (5, 43_001), (6, 115_235), (16, 70_000)] {
            let slots: Vec<u32> = (0..n as u32).map(|i| i * 3 + 1).collect();
            let threads = heap_pass_split(wide, slots.len());
            let part = slots.len().div_ceil(threads);
            let back: Vec<u32> = slots.chunks(part).flat_map(|p| p.iter().copied()).collect();
            assert_eq!(back, slots);
            assert!(slots.chunks(part).count() <= threads);
        }
    }

    #[test]
    fn heap_pass_hold_is_off_unless_set() {
        assert!(!heap_pass_hold_from(None));
        assert!(!heap_pass_hold_from(Some("0")));
        assert!(!heap_pass_hold_from(Some("")));
        assert!(heap_pass_hold_from(Some("1")));
        assert!(heap_pass_hold_from(Some(" 1 ")));
        set_heap_pass_hold(Some(false));
        assert!(!heap_pass_hold());
        set_heap_pass_hold(Some(true));
        assert!(heap_pass_hold());
        set_heap_pass_hold(None);
    }

    #[test]
    fn longest_pass_keeps_the_slowest_look() {
        HEAP_PASS_LONGEST.store(0, Ordering::Relaxed);
        note_longest_pass(1_500, 100);
        note_longest_pass(900, 50_000);
        note_longest_pass(1_500, 200);
        let (us, slots) = take_longest_pass();
        assert_eq!(us, 1_500);
        assert_eq!(slots, 200);
        let (us, slots) = take_longest_pass();
        assert_eq!((us, slots), (0, 0));
    }
}
/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Milliseconds after a whole upload of a texture picked by index at which
/// its memory is looked at again when `VICTORY_RECHECK_SECONDS=1`, each
/// counted from the look before, then repeating the last for as long as the
/// slot holds the same texture.
const RECHECK_MS: [u64; 5] = [250, 500, 1000, 2000, 4000];

/// At most this many fingerprinted bytes of periodic looks per pass when
/// `VICTORY_RECHECK_SECONDS=1`.
pub(crate) const RECHECK_PASS_BYTES: u64 = 64 << 20;

/// Bytes read by `crate::texture::fingerprint` per look (3 windows of 16 KiB).
pub(crate) const RECHECK_FINGERPRINT_BYTES: u64 = 48 << 10;

/// When the next recheck look for a whole-uploaded texture slot is due:
/// either at a frame number (`Frame`) or at a wall-clock timestamp (`Time`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecheckDue {
    Frame { frame: u64, looks: u8 },
    Time { due_ms: u64, looks: u8 },
}

/// Computes when the next recheck look is due (`None` when the frame schedule
/// has finished). `prev` is `None` on an upload and `Some((looks, due_ms))`
/// after a look, where `due_ms` is `None` when that look was frame-scheduled
/// (such as `again_in = 1` after a change).
fn next_recheck(
    seconds: bool,
    soon: bool,
    frame: u64,
    now_ms: u64,
    prev: Option<(u8, Option<u64>)>,
    changed: bool,
) -> Option<RecheckDue> {
    if !seconds {
        if changed || prev.is_none() {
            let wait = if changed && soon { 1 } else { RECHECK_FRAMES[0] };
            return Some(RecheckDue::Frame { frame: frame + wait, looks: 0 });
        }
        let (looks, _) = prev?;
        let wait = *RECHECK_FRAMES.get(usize::from(looks) + 1)?;
        return Some(RecheckDue::Frame { frame: frame + wait, looks: looks + 1 });
    }
    if changed {
        return Some(if soon {
            RecheckDue::Frame { frame: frame + 1, looks: 0 }
        } else {
            RecheckDue::Time { due_ms: now_ms + RECHECK_MS[0], looks: 0 }
        });
    }
    match prev {
        None | Some((_, None)) => Some(RecheckDue::Time { due_ms: now_ms + RECHECK_MS[0], looks: 0 }),
        Some((looks, Some(_))) => {
            let next_looks = looks.saturating_add(1);
            let delay = RECHECK_MS[usize::from(next_looks).min(RECHECK_MS.len() - 1)];
            Some(RecheckDue::Time { due_ms: now_ms + delay, looks: next_looks })
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecheckLook {
    Defer {
        next: Option<RecheckDue>,
        print: u64,
        settling: bool,
        count_unchanged: bool,
    },
    Upload,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_recheck_look(
    seconds: bool,
    soon: bool,
    frame: u64,
    now_ms: u64,
    stored_print: u64,
    current_print: u64,
    looks: u8,
    due_ms: Option<u64>,
    settling: bool,
) -> RecheckLook {
    if !seconds {
        if current_print == stored_print {
            return RecheckLook::Defer {
                next: next_recheck(false, soon, frame, now_ms, Some((looks, due_ms)), false),
                print: stored_print,
                settling: false,
                count_unchanged: true,
            };
        }
        return RecheckLook::Upload;
    }
    if current_print != stored_print {
        // Settle before uploading on a periodic look: store the new
        // fingerprint and upload only when the next look sees it unchanged.
        return RecheckLook::Defer {
            next: Some(RecheckDue::Time { due_ms: now_ms + RECHECK_MS[0], looks: 0 }),
            print: current_print,
            settling: true,
            count_unchanged: false,
        };
    }
    if settling {
        return RecheckLook::Upload;
    }
    RecheckLook::Defer {
        next: next_recheck(true, soon, frame, now_ms, Some((looks, due_ms)), false),
        print: stored_print,
        settling: false,
        count_unchanged: true,
    }
}

#[allow(clippy::too_many_arguments)]
fn schedule_recheck(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    write: u64,
    next: Option<RecheckDue>,
    at: (u64, u64),
    print: u64,
    uploaded: u64,
    settling: bool,
) {
    match next {
        Some(RecheckDue::Frame { frame, looks }) => {
            host.texture_slot_recheck_at(index, write, frame, None, at, print, looks, uploaded, settling);
        }
        Some(RecheckDue::Time { due_ms, looks }) => {
            host.texture_slot_recheck_at(index, write, uploaded, Some(due_ms), at, print, looks, uploaded, settling);
        }
        None => host.texture_slot_done(index, write, None),
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_recheck_slot(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    write: u64,
    use_seconds: bool,
    soon: bool,
    keep: bool,
    frame: u64,
    now_ms: u64,
    found_change: bool,
    again: Option<(u64, u64)>,
    recheck: Option<(u64, u64, Option<u64>)>,
    changed_recheck: Option<(u64, u64, u64, u64)>,
) {
    match recheck {
        // Whole and uploaded: looked at again.
        Some((at, len, print)) => {
            let print = print.unwrap_or_else(|| crate::texture::fingerprint(at, len));
            let next = next_recheck(use_seconds, soon, frame, now_ms, None, found_change);
            schedule_recheck(host, index, write, next, (at, len), print, frame, false);
        }
        None if again.is_none() && keep && let Some((at, len, keep_print, uploaded)) = changed_recheck => {
            // A change was detected, but nothing was staged: keep the slot
            // due in TextureQueue so it looks again rather than dropping it.
            let next = next_recheck(use_seconds, soon, frame, now_ms, None, true);
            schedule_recheck(host, index, write, next, (at, len), keep_print, uploaded, use_seconds);
        }
        None => host.texture_slot_done(index, write, again),
    }
}

#[test]
fn recheck_schedule_follows_frames_when_off_and_wall_time_when_on() {
    use std::ffi::OsStr;
    assert!(!recheck_seconds_from(None));
    assert!(!recheck_seconds_from(Some(OsStr::new("0"))));
    assert!(recheck_seconds_from(Some(OsStr::new("1"))));
    assert!(!recheck_keep_from(None));
    assert!(!recheck_keep_from(Some(OsStr::new("0"))));
    assert!(recheck_keep_from(Some(OsStr::new("1"))));

    // Switch off: old frame schedule [4, 12, 40, 120, 400], then stop.
    let mut frame = 100;
    let mut prev = None;
    let mut frames = Vec::new();
    while let Some(RecheckDue::Frame { frame: due, looks }) =
        next_recheck(false, false, frame, 5_000, prev, false)
    {
        frames.push(due - frame);
        frame = due;
        prev = Some((looks, None));
    }
    assert_eq!(frames, RECHECK_FRAMES);
    assert_eq!(
        next_recheck(false, true, 200, 9_000, Some((2, None)), true),
        Some(RecheckDue::Frame { frame: 201, looks: 0 })
    );
    assert_eq!(
        next_recheck(false, false, 200, 9_000, Some((2, None)), true),
        Some(RecheckDue::Frame { frame: 204, looks: 0 })
    );

    // Switch on: 0.25, 0.5, 1, 2, 4 s, then every 4 s without stopping, at any fps.
    let mut t = 1_000;
    let mut f = 10;
    let mut prev = None;
    let mut delays = Vec::new();
    for step in 0..8 {
        let next = next_recheck(true, false, f, t, prev, false).expect("never stops");
        let RecheckDue::Time { due_ms, looks } = next else {
            panic!("expected wall-time schedule on step {step}");
        };
        delays.push(due_ms - t);
        t = due_ms;
        // Vary fps wildly between steps (1 frame or 200 frames per step).
        f += if step % 2 == 0 { 1 } else { 200 };
        prev = Some((looks, Some(due_ms)));
    }
    assert_eq!(delays, [250, 500, 1000, 2000, 4000, 4000, 4000, 4000]);

    // Looks continue past u8::MAX without overflowing or stopping.
    assert_eq!(
        next_recheck(true, false, 999, 50_000, Some((u8::MAX, Some(50_000))), false),
        Some(RecheckDue::Time { due_ms: 54_000, looks: u8::MAX })
    );

    // Finding a change restarts at RECHECK_MS[0] unless VICTORY_RECHECK_SOON=1.
    assert_eq!(
        next_recheck(true, false, 500, 20_000, Some((4, Some(20_000))), true),
        Some(RecheckDue::Time { due_ms: 20_250, looks: 0 })
    );
    assert_eq!(
        next_recheck(true, true, 500, 20_000, Some((4, Some(20_000))), true),
        Some(RecheckDue::Frame { frame: 501, looks: 0 })
    );
    assert_eq!(
        next_recheck(true, true, 501, 20_016, Some((0, None)), false),
        Some(RecheckDue::Time { due_ms: 20_266, looks: 0 })
    );
    assert_eq!(
        next_recheck(true, false, 516, 20_266, Some((0, Some(20_266))), false),
        Some(RecheckDue::Time { due_ms: 20_766, looks: 1 })
    );
}

#[test]
fn recheck_settles_before_uploading_on_periodic_look() {
    // Periodic look sees matching print: advances schedule without settling.
    assert_eq!(
        evaluate_recheck_look(true, false, 100, 10_000, 0x11, 0x11, 1, Some(10_000), false),
        RecheckLook::Defer {
            next: Some(RecheckDue::Time { due_ms: 11_000, looks: 2 }),
            print: 0x11,
            settling: false,
            count_unchanged: true,
        }
    );

    // Periodic look sees mismatch 0x11 -> 0x22: stores 0x22 and waits RECHECK_MS[0] to settle.
    assert_eq!(
        evaluate_recheck_look(true, true, 100, 10_000, 0x11, 0x22, 4, Some(10_000), false),
        RecheckLook::Defer {
            next: Some(RecheckDue::Time { due_ms: 10_250, looks: 0 }),
            print: 0x22,
            settling: true,
            count_unchanged: false,
        }
    );

    // Still changing during settle (0x22 -> 0x33): keeps looking with 0x33, does not upload.
    assert_eq!(
        evaluate_recheck_look(true, false, 105, 10_250, 0x22, 0x33, 0, Some(10_250), true),
        RecheckLook::Defer {
            next: Some(RecheckDue::Time { due_ms: 10_500, looks: 0 }),
            print: 0x33,
            settling: true,
            count_unchanged: false,
        }
    );

    // Same fingerprint seen on settle look (0x33 == 0x33): upload now.
    assert_eq!(
        evaluate_recheck_look(true, false, 110, 10_500, 0x33, 0x33, 0, Some(10_500), true),
        RecheckLook::Upload
    );

    // Frame schedule (switch off) uploads on mismatch without settling.
    assert_eq!(
        evaluate_recheck_look(false, false, 110, 0, 0x11, 0x22, 0, None, false),
        RecheckLook::Upload
    );
}

#[test]
fn changed_recheck_without_staged_memory_keeps_slot_only_when_enabled() {
    let Some(heap) = crate::descriptor::host::HostHeap::new(false, 8) else {
        return;
    };
    let at = 0x7fe0_0000_0000u64;
    let mut desc = [0u32; 16];
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    let view = crate::descriptor::View::Placed(
        false,
        [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0],
        desc,
    );

    // Both switches off: legacy path drops the slot if nothing was staged.
    assert!(heap.note_test_slot(1, &view).is_empty());
    let write = heap.texture_slots_due(10, 8).0[0].1;
    heap.texture_slot_recheck_at(1, write, 14, None, (at, 4096), 0x11, 0, 10, false);
    finish_recheck_slot(&heap, 1, write, false, false, false, 14, 0, true, None, None, Some((at, 4096, 0x11, 10)));
    assert_eq!(heap.texture_slot_checked_at(1), None);
    assert!(heap.texture_slots_due(100, 8).0.is_empty());

    // Frame schedule with VICTORY_RECHECK_KEEP=1: keeps old fingerprint and stays due.
    assert!(heap.note_test_slot(2, &view).is_empty());
    let write = heap.texture_slots_due(10, 8).0[0].1;
    heap.texture_slot_recheck_at(2, write, 14, None, (at, 4096), 0x11, 0, 10, false);
    finish_recheck_slot(&heap, 2, write, false, false, true, 14, 0, true, None, None, Some((at, 4096, 0x11, 10)));
    assert_eq!(heap.texture_slot_checked_at(2), Some((at, 4096, 0x11, 0, 10, None, false)));
    assert!(heap.texture_slots_due(17, 8).0.is_empty());
    assert_eq!(heap.texture_slots_due(18, 8).0, [(2, write)]);

    // VICTORY_RECHECK_SECONDS=1: keeps settled fingerprint + settling=true and stays due.
    assert!(heap.note_test_slot(3, &view).is_empty());
    let write = heap.texture_slots_due(10, 8).0[0].1;
    heap.texture_slot_recheck_at(3, write, 10, Some(1_000), (at, 4096), 0x22, 0, 10, true);
    finish_recheck_slot(&heap, 3, write, true, false, true, 14, 1_000, true, None, None, Some((at, 4096, 0x22, 10)));
    assert_eq!(heap.texture_slot_checked_at(3), Some((at, 4096, 0x22, 0, 10, Some(1_250), true)));
    assert!(heap.texture_slots_due_at(14, 1_249, 8, Some(RECHECK_PASS_BYTES)).0.is_empty());
    assert_eq!(heap.texture_slots_due_at(14, 1_250, 8, Some(RECHECK_PASS_BYTES)).0, [(3, write)]);
}

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether the pass over textures picked by index is enabled.
pub(crate) fn heap_textures_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Draw-time indexed SRVs recovered, unmapped, held for room or unresolved.
pub(crate) static TEXTURES_AT_ONCE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let card = shadow.card_resource();
    let buffer = card.as_ref().unwrap_or(&shadow.buffer);
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        if crate::memory::ray_memory()
            && list.first_use(windows::core::Interface::as_raw(buffer) as usize)
        {
            list.keep(buffer);
        }
        list.shadow_buffer_state(&shadow, crate::host::BUFFER_READ);
        return Some(gpu);
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill_root(to, address as *const u8, len as usize);
    Some(gpu)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    /// The host list's pipeline, root signatures and heaps are unknown (host
    /// work bound its own): bind the title's again before the next command.
    pub(crate) fn forget_host(&mut self) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_root_params[0].clear();
        self.host_root_params[1].clear();
        self.host_vb_mask = 0;
        self.host_vb_count = 0;
        self.host_ib_view = None;
        self.host_targets_valid = false;
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    fn root_cache_on(&self) -> bool {
        #[cfg(test)]
        if let Some(on) = self.root_cache_override {
            return on;
        }
        draw_state_cache() || root_bind_cache()
    }

    fn bind_root_signature(
        &mut self,
        l: &ID3D12GraphicsCommandList,
        compute: bool,
        root_sig: &ID3D12RootSignature,
    ) -> bool {
        let root = root_sig.as_raw() as usize;
        if self.host_roots[usize::from(compute)] == root {
            return false;
        }
        // SAFETY: an open list and a live root signature.
        unsafe {
            if compute {
                l.SetComputeRootSignature(root_sig);
            } else {
                l.SetGraphicsRootSignature(root_sig);
            }
        }
        self.host_roots[usize::from(compute)] = root;
        self.invalidate_root_params(compute);
        true
    }

    fn invalidate_root_params(&mut self, compute: bool) {
        self.host_root_params[usize::from(compute)].clear();
    }

    fn invalidate_root_param(&mut self, compute: bool, param: u32) {
        if let Some(slot) = self.host_root_params[usize::from(compute)].get_mut(param as usize) {
            *slot = BoundRoot::None;
        }
    }

    fn need_set_root_param(&mut self, compute: bool, param: u32, bound: BoundRoot) -> bool {
        if !self.root_cache_on() {
            return true;
        }
        let params = &mut self.host_root_params[usize::from(compute)];
        let idx = param as usize;
        if params.len() <= idx {
            params.resize(idx + 1, BoundRoot::None);
        }
        if params[idx] == bound {
            return false;
        }
        params[idx] = bound;
        true
    }

    fn need_set_root_constants(&mut self, compute: bool, param: u32, values: &[u32]) -> bool {
        if !self.root_cache_on() {
            return true;
        }
        let params = &mut self.host_root_params[usize::from(compute)];
        let idx = param as usize;
        if params.len() <= idx {
            params.resize(idx + 1, BoundRoot::None);
        }
        match &mut params[idx] {
            BoundRoot::Constants(prev) if prev.matches(values) => false,
            BoundRoot::LargeConstants(prev) if prev.as_slice() == values => false,
            BoundRoot::LargeConstants(prev) if values.len() > 64 => {
                prev.clear();
                prev.extend_from_slice(values);
                true
            }
            slot => {
                *slot = BoundRoot::constants(values);
                true
            }
        }
    }

    fn pipeline_skipped(&mut self) -> bool {
        if !draw_state_cache() {
            return crate::pipeline::is_skipped(self.pipeline as This);
        }
        if let Some((ptr, skipped)) = self.cached_skipped
            && ptr == self.pipeline
        {
            return skipped;
        }
        let skipped = crate::pipeline::is_skipped(self.pipeline as This);
        self.cached_skipped = Some((self.pipeline, skipped));
        skipped
    }

    fn resolve_pipeline(&mut self) -> Option<(&HostPipeline, bool)> {
        if let Some(selected) = self.command_pipeline {
            // SAFETY: this command still owns the title pipeline from which
            // draw_memory_path obtained the pointer.
            return selected.map(|(p, builder)| (unsafe { &*(p as *const HostPipeline) }, builder));
        }
        let this = self.pipeline as This;
        let view_heap = self.heaps[0];
        let (p, builder) = self.resolve_primary_pipeline()?;
        if p.pages_base.is_some() && crate::pages::enabled() && Self::needs_legacy_variant(p, view_heap) {
            return Some((crate::pipeline::legacy_host_pipeline(this)?, builder));
        }
        Some((p, builder))
    }

    fn resolve_primary_pipeline(&mut self) -> Option<(&HostPipeline, bool)> {
        if !draw_state_cache() {
            let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
            return Some((p, crate::pipeline::is_builder(self.pipeline as This)));
        }
        if let Some((ptr, host_ptr, builder)) = self.cached_pipeline
            && ptr == self.pipeline
        {
            // SAFETY: `ptr == self.pipeline` and `HostPipeline` lives inside
            // `Pipeline::host`'s `OnceLock` for the lifetime of `Pipeline`,
            // matching `crate::pipeline::host_pipeline`.
            return Some((unsafe { &*(host_ptr as *const HostPipeline) }, builder));
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        let builder = crate::pipeline::is_builder(self.pipeline as This);
        self.cached_pipeline = Some((self.pipeline, std::ptr::from_ref(p) as usize, builder));
        Some((p, builder))
    }

    fn needs_legacy_variant(p: &HostPipeline, view_heap: usize) -> bool {
        let Some(heap) = (view_heap != 0).then(|| crate::descriptor::heap(view_heap as This)) else {
            return true;
        };
        let uses_buffer_descriptors = p.stages.iter().any(|s| {
            s.translated().host.user_data.iter().any(|u| {
                u.root == RootType::Other(victory_shader::emit::USER_HEAP_ADDRESS)
            })
        });
        uses_buffer_descriptors && (!heap.title_backed() || crate::descriptor::legacy_only_views())
    }

    pub(crate) fn draw_memory_path(&mut self, compute: bool) -> (crate::host::MemoryPath, bool) {
        use crate::host::MemoryPath;
        if self.pipeline == 0 || self.pipeline_skipped() {
            return (MemoryPath::Legacy, false);
        }
        let selected = self.resolve_pipeline();
        let path = selected.filter(|(p, _)| p.pages_base.is_some() && compute == p.compute)
            .map_or((MemoryPath::Legacy, false), |(p, _)| {
                let writes = p.stages.iter().any(|s| s.translated().host.writes_guest_memory);
                let copies = p.slots != 0 || p.stages.iter().any(|s| {
                    let t = s.translated();
                    t.indexed_layout || t.used.iter().any(|u| {
                        u.dwords == 8 && matches!(u.kind, ResourceType::Srv | ResourceType::Uav)
                    })
                });
                (if writes { MemoryPath::PagedWrite } else { MemoryPath::Paged }, copies)
            });
        self.command_pipeline = Some(selected.map(|(p, builder)| (std::ptr::from_ref(p) as usize, builder)));
        path
    }

    pub(crate) fn finish_draw_command(&mut self) {
        self.command_pipeline = None;
    }

    /// GPU address of the binding's start: the reserved resource plus the in-tile
    /// offset when the pages are in video memory, otherwise the host copy.
    fn buffer_gpu(shadow: &crate::shadow::Shadow) -> u64 {
        shadow.gpu(shadow.start)
    }

    fn cached_root_shadow(&mut self, address: u64) -> Option<(&std::sync::Arc<crate::shadow::Shadow>, u64)> {
        let generation = if crate::memory::ray_memory() {
            crate::shadow::buffer_generation()
        } else {
            0
        };
        let vram = crate::vram_pages::bind_generation();
        if let Some(entry) = self.root_shadows.get_mut(&address) {
            if crate::memory::ray_memory() && entry.generation != generation {
                if let Some(shadow) = crate::shadow::find(address, 1)
                    && shadow.id() != entry.shadow.id()
                {
                    entry.base_gpu = Self::buffer_gpu(&shadow);
                    entry.shadow = shadow;
                    entry.unordered_ok = None;
                    entry.refreshed = None;
                    entry.vram_gen = vram;
                }
                entry.generation = generation;
            }
            if entry.vram_gen != vram {
                entry.base_gpu = Self::buffer_gpu(&entry.shadow);
                entry.vram_gen = vram;
                // The copy behind the address changed: refresh it again.
                entry.refreshed = None;
            }
        } else {
            let shadow = crate::shadow::find(address, 1)?;
            let base_gpu = Self::buffer_gpu(&shadow);
            self.root_shadows.insert(
                address,
                RootShadow {
                    shadow,
                    base_gpu,
                    unordered_ok: None,
                    refreshed: None,
                    generation,
                    vram_gen: vram,
                },
            );
        }
        let entry = self.root_shadows.get(&address)?;
        Some((&entry.shadow, entry.base_gpu))
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        let p = pipeline as usize;
        if self.pipeline != p {
            self.pipeline = p;
            self.cached_pipeline = None;
            self.cached_skipped = None;
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::TargetsState);
        let Some(host) = crate::host::host() else {
            return;
        };
        if draw_state_cache() {
            let mut rtv_recs = Vec::with_capacity(handles.len());
            for &h in handles {
                rtv_recs.push(crate::descriptor::rtv_record(h));
            }
            let dsv_rec = crate::descriptor::dsv_record(depth);
            // (With the title's calls written down the handles are the
            // places of the views' copies, new at every call: the views
            // themselves tell.)
            let same_handles = (self.target_handles.as_slice() == handles && self.depth_handle == depth)
                || (crate::list::thin_on()
                    && self.target_handles.len() == handles.len()
                    && (self.depth_handle == 0) == (depth == 0));
            if self.host_targets_valid
                && self.targets_set
                && same_handles
                && self.host_rtv_records == rtv_recs
                && self.host_dsv_record == dsv_rec
            {
                return;
            }
            self.host_rtv_records = rtv_recs;
            self.host_dsv_record = dsv_rec;
            self.host_targets_valid = true;
        }
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        let mut rtvs = Vec::new();
        let mut attachments = (list.profile_sample() != 0).then(Vec::new);
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    if let Some(attachments) = &mut attachments {
                        attachments.push(profile_attachment(
                            false,
                            rtvs.len(),
                            Some(desc.Format),
                            0,
                            None,
                        ));
                    }
                    rtvs.push(host.rtv(None, Some(&desc)));
                }
                continue;
            };
            if crate::host::legal_state(texture, 0x4) != 0x4 {
                once!(resource = ?record.resource, "title render target has no writable host view");
                continue;
            }
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            let desc = record.desc();
            if let Some(attachments) = &mut attachments {
                attachments.push(profile_attachment(
                    false,
                    rtvs.len(),
                    desc.as_ref().map(|d| d.Format),
                    desc.as_ref().map_or(0, rtv_mip),
                    Some(texture),
                ));
            }
            rtvs.push(host.rtv(Some(texture), desc.as_ref()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            let desc = record.depth_desc();
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, desc.as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            if let Some(attachments) = &mut attachments {
                attachments.push(profile_attachment(
                    true,
                    0,
                    desc.as_ref().map(|d| d.Format),
                    desc.as_ref().map_or(0, dsv_mip),
                    Some(texture),
                ));
            }
            Some(host.dsv(texture, desc.as_ref()))
        });
        self.profile_targets = attachments.map(Arc::from);
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.window = None;
        self.batch = None;
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_root_params[0].clear();
        self.host_root_params[1].clear();
        self.host_vb_mask = 0;
        self.host_vb_count = 0;
        self.host_ib_view = None;
        self.host_targets_valid = false;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{
            USER_GROUP_BASE, USER_HEAP_ADDRESS, USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_TITLE_TABLE_OFFSET,
            USER_VIEW_ADDRESS, USER_VIEW_BIAS,
        };
        // Set between the parts of a large dispatch (`group_base`).
        if kind == USER_GROUP_BASE || kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| if dword == 0 { m.base } else { m.count });
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => {
                    if draw_state_cache()
                        && let Some(entry) = self.root_shadows.get(&address)
                    {
                        return ((entry.shadow.gpu(address) - entry.base_gpu) & 15) as u32;
                    }
                    crate::shadow::find(address, 1).map_or(0, |s| {
                        let base = s.gpu(s.start);
                        ((s.gpu(address) - base) & 15) as u32
                    })
                }
                _ => 0,
            };
        }
        // Shader page tables (`VICTORY_SHADER_PAGES`): a paged program reads
        // the title's descriptors and root views itself, by their title
        // addresses, through the page table.
        if kind == USER_HEAP_ADDRESS || kind == USER_HEAP_ADDRESS + 1 {
            let start = match self.heaps[0] {
                0 => 0,
                h => crate::descriptor::heap(h as This).start,
            };
            return if kind == USER_HEAP_ADDRESS { start as u32 } else { (start >> 32) as u32 };
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            let address = match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => address,
                _ => 0,
            };
            return if kind == USER_ROOT_ADDRESS { address as u32 } else { (address >> 32) as u32 };
        }
        if kind == USER_TITLE_TABLE_OFFSET {
            return self.user_value(compute, slot, RootType::Table, 0);
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        // The title address of the buffer view at that dword of the table.
        let address = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| {
                    if crate::memory::ray_memory() {
                        crate::descriptor::host::guest_srv_address(&view)
                    } else {
                        crate::descriptor::host::buffer_range(&view).map(|range| range.0)
                    }
                })
                .unwrap_or(0),
            _ => 0,
        };
        if address == 0 {
            once!(slot, dword, "a shader takes the address of a buffer view that is not there: it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(
        &self,
        list: &HostList,
        compute: bool,
        writes: bool,
        shader: &victory_shader::emit::HostShader,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        if crate::memory::ray_memory()
            && shader
                .root_srvs
                .contains(&victory_shader::emit::SLOT_VIEW_ADDRESSES)
        {
            addresses.extend_from_slice(&heap.acceleration_addresses());
        }
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        crate::memory::ready(list, heap, &addresses, &constants, writes)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        self.prepare_reason(list, indexed, mesh).is_ok()
    }

    /// Brings the host list up to date for a draw; returns `Err(reason)` if
    /// the draw cannot run on the host.
    fn prepare_reason(&mut self, list: &HostList, indexed: bool, mesh: bool) -> Result<(), DropReason> {
        let pipe_started = crate::record_timing::start();
        #[cfg(windows)]
        if self.pipeline_skipped() {
            crate::record_timing::add_since(crate::record_timing::Stage::PipelineLookup, pipe_started);
            return Err(DropReason::Skipped);
        }
        let Some((p, _)) = self.resolve_pipeline() else {
            crate::record_timing::add_since(crate::record_timing::Stage::PipelineLookup, pipe_started);
            return Err(crate::pipeline::missing_reason(self.pipeline as This));
        };
        // SAFETY: `p` lives for `self.pipeline` and `self.bind` does not mutate
        // pipeline entries. Re-borrow as raw pointer to allow `&mut self` calls.
        let p_ptr = std::ptr::from_ref(p);
        let p = unsafe { &*p_ptr };
        crate::record_timing::add_since(crate::record_timing::Stage::PipelineLookup, pipe_started);
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return Err(DropReason::Other);
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return Err(DropReason::Other);
        }
        if p.stages.iter().any(|s| s.shader.draws_sky)
            && let Some(&sky) = self.targets.first()
        {
            crate::ambient::sky_drawn(sky);
        }
        let l = &list.list;
        let vi_started = crate::record_timing::start();
        let cache_on = draw_state_cache();
        let copy_gen = if cache_on { list.copy_gen() } else { 0 };
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let gpu = if cache_on {
                if let Some(cached) = self.vb_cache.0[slot]
                    .as_mut()
                    .filter(|c| c.address == v.address && c.size == v.size)
                {
                    if cached.copy_gen != copy_gen {
                        cached.shadow.refresh(list, v.address, u64::from(v.size));
                        cached.copy_gen = copy_gen;
                    }
                    crate::vram_pages::sync_binding(&mut cached.vram_gen, || {
                        // The binding moved (onto the card or back to the host
                        // copy): what it moved to is brought up to date first.
                        cached.shadow.refresh(list, v.address, u64::from(v.size));
                        cached.gpu = cached.shadow.gpu(v.address);
                    });
                    // After `bind`: a shader may have written the buffer before.
                    list.shadow_buffer_state(&cached.shadow, crate::host::BUFFER_READ);
                    cached.gpu
                } else {
                    let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                        continue;
                    };
                    shadow.refresh(list, v.address, u64::from(v.size));
                    list.shadow_buffer_state(&shadow, crate::host::BUFFER_READ);
                    let gpu = shadow.gpu(v.address);
                    self.vb_cache.0[slot] = Some(ResolvedBuffer {
                        address: v.address,
                        size: v.size,
                        shadow,
                        gpu,
                        copy_gen,
                        vram_gen: crate::vram_pages::bind_generation(),
                    });
                    gpu
                }
            } else {
                let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                    continue;
                };
                shadow.refresh(list, v.address, u64::from(v.size));
                // After `bind`: a shader may have written the buffer before.
                list.shadow_buffer_state(&shadow, crate::host::BUFFER_READ);
                shadow.gpu(v.address)
            };
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: v.size,
                StrideInBytes: v.stride,
            };
        }
        let need_vb = !cache_on
            || self.host_vb_mask != p.slots
            || self.host_vb_count != count
            || self.host_vb_views.0[..count] != views[..count];
        if count > 0 && need_vb {
            // SAFETY: an open list; the views name live host buffers.
            unsafe { l.IASetVertexBuffers(0, Some(&views[..count])) };
        }
        if cache_on && need_vb {
            self.host_vb_mask = p.slots;
            self.host_vb_count = count;
            self.host_vb_views.0[..count].copy_from_slice(&views[..count]);
        }
        if indexed {
            let v = self.index;
            let gpu = if cache_on {
                if let Some(cached) = self
                    .ib_cache
                    .as_mut()
                    .filter(|c| c.address == v.address && c.size == v.size)
                {
                    if cached.copy_gen != copy_gen {
                        cached.shadow.refresh(list, v.address, u64::from(v.size));
                        cached.copy_gen = copy_gen;
                    }
                    crate::vram_pages::sync_binding(&mut cached.vram_gen, || {
                        // The binding moved (onto the card or back to the host
                        // copy): what it moved to is brought up to date first.
                        cached.shadow.refresh(list, v.address, u64::from(v.size));
                        cached.gpu = cached.shadow.gpu(v.address);
                    });
                    list.shadow_buffer_state(&cached.shadow, crate::host::BUFFER_READ);
                    cached.gpu
                } else {
                    let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                        crate::record_timing::add_since(crate::record_timing::Stage::VertexIndex, vi_started);
                        return Err(DropReason::Other);
                    };
                    shadow.refresh(list, v.address, u64::from(v.size));
                    list.shadow_buffer_state(&shadow, crate::host::BUFFER_READ);
                    let gpu = shadow.gpu(v.address);
                    self.ib_cache = Some(ResolvedBuffer {
                        address: v.address,
                        size: v.size,
                        shadow,
                        gpu,
                        copy_gen,
                        vram_gen: crate::vram_pages::bind_generation(),
                    });
                    gpu
                }
            } else {
                let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                    crate::record_timing::add_since(crate::record_timing::Stage::VertexIndex, vi_started);
                    return Err(DropReason::Other);
                };
                shadow.refresh(list, v.address, u64::from(v.size));
                list.shadow_buffer_state(&shadow, crate::host::BUFFER_READ);
                shadow.gpu(v.address)
            };
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            let need_ib = !cache_on || self.host_ib_view.as_ref() != Some(&view);
            if need_ib {
                // SAFETY: an open list; the view names a live host buffer.
                unsafe { l.IASetIndexBuffer(Some(&view)) };
                if cache_on {
                    self.host_ib_view = Some(view);
                }
            }
        }
        crate::record_timing::add_since(crate::record_timing::Stage::VertexIndex, vi_started);
        let _ts = crate::record_timing::Scope::begin(crate::record_timing::Stage::TargetsState);
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            crate::list::ensure_state(list, self.depth as This, state);
        }
        Ok(())
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let hdr_started = crate::record_timing::start();
        list.begin_command();
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if self.host_heaps != self.heaps {
            let heaps: Vec<Option<ID3D12DescriptorHeap>> = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .filter_map(|&h| crate::descriptor::heap(h as This).host())
                .map(|h| Some(h.heap.clone()))
                .collect();
            heaps.iter().flatten().for_each(|h| list.keep(h));
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps) };
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
            self.invalidate_root_params(false);
            self.invalidate_root_params(true);
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        self.bind_root_signature(l, compute, &p.root);
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            list.flush_pass();
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            list.used_pipeline(&p.name);
            // The title may release the pipeline before it submits the list.
            list.keep(&p.pso);
            list.keep(&p.root);
        }
        // Shader page tables (`VICTORY_SHADER_PAGES`): a paged program finds
        // the page table and the sections at this index of the bound view
        // heap. Without them its buffer accesses would read zeros: the draw
        // is dropped instead.
        let paged = p.pages_base.is_some();
        let view_heap = if crate::pages::enabled() && self.heaps[0] != 0 {
            let heap = crate::descriptor::heap(self.heaps[0] as This);
            heap.host().map(|host| (heap, host))
        } else {
            None
        };
        if let Some(param) = p.pages_base {
            let base = view_heap.and_then(|(_, host)| crate::pages::base(host));
            let Some(base) = base else {
                once!("a paged program with no page table on its view heap is dropped");
                return false;
            };
            crate::pages::note_paged_bind();
            list.sync_paged_access();
            let writes = p.stages.iter().any(|s| s.translated().host.writes_guest_memory);
            list.record_memory_path(if writes { crate::host::MemoryPath::PagedWrite } else { crate::host::MemoryPath::Paged });
            if writes {
                list.note_unknown_uav_write();
            }
            // Shader pages in video memory: a program that stores may write
            // through any root view it is given.
            if crate::pages::vram::on() {
                for root in self.roots_ref(compute) {
                    if let Root::View(address) = *root {
                        crate::pages::vram::note_root(address, writes);
                    }
                }
            }
            // SAFETY: an open list; `param` is the root signature's own.
            unsafe {
                if compute {
                    l.SetComputeRoot32BitConstant(param, base, 0);
                } else {
                    l.SetGraphicsRoot32BitConstant(param, base, 0);
                }
            }
        } else if crate::pages::enabled() {
            crate::pages::note_legacy_bind();
            list.record_memory_path(crate::host::MemoryPath::Legacy);
        }
        if let Some((heap, host)) = view_heap {
            let frame = crate::frame::current();
            if !paged {
                host.note_legacy_bind(frame);
            } else if p.stages.iter().any(|s| s.translated().indexed_layout) {
                if host.needs_paged_buffer_pass(frame) {
                    self.heap_buffers(list, false);
                } else {
                    host.note_skipped_buffer_pass(frame);
                }
                if host.texture_pass_frame.swap(frame, Ordering::Relaxed) != frame {
                    Self::heap_textures_for_draw(list, heap, host);
                }
            }
        }
        crate::record_timing::add_since(crate::record_timing::Stage::BindHeader, hdr_started);
        for stage in &p.stages {
            let t = stage.translated();
            if t.indexed_layout && crate::texture::at_once() && heap_textures_on() {
                self.indexed_textures(list, &t.root_heap_textures, compute);
            }
            STORES.set(t.stores);
            let made = self.tables_impl(list, &t.used, &t.host.root_indexed_views, &t.host.half_views, compute, paged);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let publish = !crate::pipeline::builder_quarantined(self.pipeline as This);
            let writes = publish && (t.stores || !write_skip());
            // Title memory by address: what the shader finds it by.
            let rv_started = crate::record_timing::start();
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                let raw_writes = if crate::memory::ray_memory() {
                    publish && (t.host.writes_guest_memory || !write_skip())
                } else {
                    writes
                };
                let Some(ready) = self.memory_ready(list, compute, raw_writes, &t.host) else {
                    crate::record_timing::add_since(crate::record_timing::Stage::RootViews, rv_started);
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                if raw_writes {
                    list.note_unknown_uav_write();
                }
                Some(ready)
            } else {
                None
            };
            crate::record_timing::add_since(crate::record_timing::Stage::RootViews, rv_started);
            if let Some((param, dwords)) = stage.user_data {
                let _ud = crate::record_timing::Scope::begin(crate::record_timing::Stage::UserData);
                let mut stack = [0u32; 64];
                let cache_roots = self.root_cache_on();
                let use_stack = cache_roots && (dwords as usize) <= stack.len();
                let mut heap_buf = if use_stack {
                    Vec::new()
                } else {
                    let mut buf = std::mem::take(&mut self.user_data_scratch);
                    buf.clear();
                    buf.resize(dwords as usize, 0);
                    buf
                };
                let values: &mut [u32] = if use_stack {
                    &mut stack[..dwords as usize]
                } else {
                    &mut heap_buf
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        if kind == victory_shader::emit::USER_ROOT_ADDRESS {
                            crate::pages::skip_buffer(t.stores);
                        }
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                let ptr = values.as_ptr();
                let need = if cache_roots {
                    if use_stack {
                        self.need_set_root_constants(compute, param, &stack[..dwords as usize])
                    } else {
                        self.need_set_root_constants(compute, param, &heap_buf)
                    }
                } else {
                    true
                };
                if need {
                    // SAFETY: an open list; `values` covers the parameter.
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, dwords, ptr.cast(), 0);
                        } else {
                            l.SetGraphicsRoot32BitConstants(param, dwords, ptr.cast(), 0);
                        }
                    }
                }
                if !use_stack {
                    self.user_data_scratch = heap_buf;
                }
            }
            let rv_started = crate::record_timing::start();
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory
                            && self.need_set_root_param(compute, param, BoundRoot::Srv(m.directory))
                        {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_VIEW_ADDRESSES {
                        let bound = self
                            .heaps
                            .iter()
                            .filter(|&&h| h != 0)
                            .map(|&h| crate::descriptor::heap(h as This))
                            .find(|h| !h.samplers())
                            .and_then(|title_heap| Some((title_heap, title_heap.host()?)))
                            .and_then(|(title_heap, host_heap)| {
                                host_heap.address_buffer(title_heap).map(|buffer| {
                                    if list.first_use(windows::core::Interface::as_raw(buffer) as usize) {
                                        list.keep(buffer);
                                    }
                                    // SAFETY: an open list; the list holds the buffer.
                                    unsafe { buffer.GetGPUVirtualAddress() }
                                })
                            });
                        match bound {
                            Some(gpu) => {
                                if self.need_set_root_param(compute, param, BoundRoot::Srv(gpu)) {
                                    // SAFETY: an open list; the address buffer lives as long as the heap.
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader reads descriptor addresses without a bound view heap"),
                        }
                        continue;
                    }
                    if srv && matches!(slot, victory_shader::emit::SLOT_STRIDES | victory_shader::emit::SLOT_TABLE_STRIDES) {
                        let hb_started = crate::record_timing::start();
                        let mut selected = false;
                        let (heap_gpu, timing) = if paged || slot == victory_shader::emit::SLOT_TABLE_STRIDES {
                            (self.table_strides(list), crate::record_timing::Stage::RootTableStrides)
                        } else if let Some(gpu) = t.root_heap_reads.as_deref()
                            .and_then(|reads| self.selected_heap_buffers(list, reads, compute))
                        {
                            selected = true;
                            (Some(gpu), crate::record_timing::Stage::RootSelectedHeapBuffers)
                        } else {
                            (self.heap_buffers(list, true), crate::record_timing::Stage::RootHeapBuffers)
                        };
                        trace_heap_buffer_shader(&stage.shader.hash, stage.shader.stage, slot, t.indexed_layout, selected);
                        crate::record_timing::add_since(timing, hb_started);
                        match heap_gpu {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => {
                                if self.need_set_root_param(compute, param, BoundRoot::Srv(gpu)) {
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            crate::record_timing::add_since(crate::record_timing::Stage::RootViews, rv_started);
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        let rt_started = crate::record_timing::start();
                        let made = self.root_srv_table(list, Some(address), param, compute, biased);
                        crate::record_timing::add_since(crate::record_timing::Stage::RootTable, rt_started);
                        if !made {
                            crate::record_timing::add_since(crate::record_timing::Stage::RootViews, rv_started);
                            return false;
                        }
                        continue;
                    }
                    let rf_started = crate::record_timing::start();
                    let gpu_opt = if draw_state_cache() {
                        self.root_view_cached(list, address, srv)
                    } else {
                        root_view(list, address, srv)
                    };
                    crate::record_timing::add_since(crate::record_timing::Stage::RootFind, rf_started);
                    let Some(mut gpu) = gpu_opt else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    let bound = if srv { BoundRoot::Srv(gpu) } else { BoundRoot::Cbv(gpu) };
                    if self.need_set_root_param(compute, param, bound) {
                        // SAFETY: an open list; the address is in live memory.
                        unsafe {
                            match (compute, srv) {
                                (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                                (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                                (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                                (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                            }
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory
                        && self.need_set_root_param(compute, param, BoundRoot::Uav(m.faults))
                    {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                let writes_slot = if crate::memory::ray_memory() {
                    writes && (!write_skip() || t.host.written_root_uavs.contains(&slot))
                } else {
                    writes
                };
                if !self.root_uav(list, address, param, compute, writes_slot) {
                    crate::record_timing::add_since(crate::record_timing::Stage::RootViews, rv_started);
                    return false;
                }
            }
            crate::record_timing::add_since(crate::record_timing::Stage::RootViews, rv_started);
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            let card = s.card_resource();
            let buffer = card.as_ref().unwrap_or(&s.buffer);
            if crate::memory::ray_memory()
                && list.first_use(windows::core::Interface::as_raw(buffer) as usize)
            {
                list.keep(buffer);
            }
            // Bound for unordered access, written or not.
            list.shadow_buffer_state(s, crate::host::BUFFER_WRITE);
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let (a, s) = if draw_state_cache() {
                let Some(a) = address else {
                    once!("a root UAV with nothing to bind: the draw is dropped");
                    return false;
                };
                let ok = if let Some(entry) = self.root_shadows.get(&a)
                    && let Some(ok) = entry.unordered_ok
                {
                    ok
                } else {
                    let Some((s, _)) = self.cached_root_shadow(a) else {
                        once!("a root UAV with nothing to bind: the draw is dropped");
                        return false;
                    };
                    // SAFETY: a live buffer.
                    let flags = unsafe { s.buffer.GetDesc() }.Flags;
                    let ok = flags.0 & UNORDERED != 0;
                    if let Some(entry) = self.root_shadows.get_mut(&a) {
                        entry.unordered_ok = Some(ok);
                    }
                    ok
                };
                if !ok {
                    once!("a root UAV of a buffer whose host copy shaders cannot write");
                    once!("a root UAV with nothing to bind: the draw is dropped");
                    return false;
                }
                let entry = self.root_shadows.get(&a).unwrap();
                (a, entry.shadow.clone())
            } else {
                let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                    once!("a root UAV with nothing to bind: the draw is dropped");
                    return false;
                };
                (a, s)
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // The base is the binding start (reserved VA plus the in-tile offset).
            let base = if draw_state_cache() {
                let _ = self.cached_root_shadow(a);
                self.root_shadows.get(&a).map(|e| e.base_gpu).unwrap_or_else(|| s.gpu(s.start))
            } else {
                s.gpu(s.start)
            };
            let gpu = base + ((s.gpu(a) - base) & !15);
            if self.need_set_root_param(compute, param, BoundRoot::Uav(gpu)) {
                // SAFETY: an open list; the address is in a live buffer.
                unsafe {
                    if compute {
                        list.list.SetComputeRootUnorderedAccessView(param, gpu);
                    } else {
                        list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                    }
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = {
            let entry = self.root_uav_slots.entry(key).or_default();
            entry.resolve(|| address.and_then(find));
            let mut rewrite = false;
            crate::vram_pages::sync_binding(&mut entry.vram_gen, || rewrite = true);
            if let Some(index) = entry.index.filter(|_| !rewrite) {
                (index, address.zip(entry.shadow.clone()))
            } else {
                let shadow = address.zip(entry.shadow.clone());
                let index = if let Some(index) = entry.index {
                    index
                } else {
                    let Some(index) = host.dynamic(1) else {
                        return false;
                    };
                    self.dynamic.push((key.0, index, 1));
                    entry.index = Some(index);
                    index
                };
                if let Some((a, s)) = &shadow {
                    let card = s.card_resource();
                    let buffer = card.as_ref().unwrap_or(&s.buffer);
                    // SAFETY: a live buffer. Byte 0 of the reserved resource, so
                    // the element includes the in-tile offset.
                    let base = unsafe { buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        if self.need_set_root_param(compute, param, BoundRoot::Table(handle.ptr)) {
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = {
            let entry = self.root_srv_slots.entry(key).or_default();
            entry.resolve(|| address.and_then(|a| crate::shadow::find(a, 1)));
            let mut rewrite = false;
            crate::vram_pages::sync_binding(&mut entry.vram_gen, || rewrite = true);
            if let Some(index) = entry.index.filter(|_| !rewrite) {
                (index, address.zip(entry.shadow.clone()))
            } else {
                let shadow = address.zip(entry.shadow.clone());
                let index = if let Some(index) = entry.index {
                    index
                } else {
                    let Some(index) = host.dynamic(1) else {
                        return false;
                    };
                    self.dynamic.push((key.0, index, 1));
                    entry.index = Some(index);
                    index
                };
                match &shadow {
                    Some((a, s)) => {
                        let card = s.card_resource();
                        let buffer = card.as_ref().unwrap_or(&s.buffer);
                        // SAFETY: a live buffer. Byte 0 of the reserved resource.
                        let base = unsafe { buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
            let card = s.card_resource();
            let buffer = card.as_ref().unwrap_or(&s.buffer);
            if crate::memory::ray_memory()
                && list.first_use(windows::core::Interface::as_raw(buffer) as usize)
            {
                list.keep(buffer);
            }
            list.shadow_buffer_state(s, crate::host::BUFFER_READ);
        }
        let handle = host.gpu_handle(index);
        if self.need_set_root_param(compute, param, BoundRoot::Table(handle.ptr)) {
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list (and incrementally mid-list when slots
    /// change or UAV writes need barriers).
    fn heap_buffers(&self, list: &HostList, legacy: bool) -> Option<u64> {
        use crate::record_timing::{Scope, Stage};
        let setup = Scope::begin(Stage::HeapBufferSetup);
        let sync_reads = || {
            let _timing = Scope::begin(Stage::HeapBufferReadSync);
            list.sync_heap_reads();
        };
        static STATE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // `VICTORY_HEAP_BUFFER_STATE=0` disables intra-list UAV->SRV barriers
        // and intra-frame changed-slot refreshes for heap buffer views.
        let track_state = *STATE_ON
            .get_or_init(|| std::env::var_os("VICTORY_HEAP_BUFFER_STATE").is_none_or(|v| v != "0"));
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        let shader_pages = crate::pages::enabled();
        if legacy && shader_pages {
            host.note_legacy_buffer_pass(crate::frame::current());
        }
        let delta = heap_buffer_delta();
        let batch = delta && heap_buffer_batch();
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        let first_on_list = list.first_use(if delta || shader_pages { gpu as usize | 1 } else { ONCE });
        if first_on_list {
            list.mark_untracked_heap_reads();
            // The list may outlive the title's heap object, which owns the table.
            if let Some(buffer) = host.strides_buffer() {
                list.keep(buffer);
            }
        }
        // A paged writer can complete before this list even within a
        // frame whose heap slots have not changed. Record its legacy
        // refreshes here, so they run after that writer at submission.
        let legacy_first_use = legacy && shader_pages && first_on_list;
        // The first pass's full set of spans must be ready even if lists
        // using the same heap were recorded on other threads.
        let page_pass = shader_pages.then(|| host.lock_pages_buffer_pass());
        let has_changes = (track_state || legacy_first_use) && host.has_buffer_changes();
        let needs_pass = legacy_first_use || heap_buffers_need_pass(first_on_list, list.needs_heap_reads(), has_changes, track_state);
        if !delta && !needs_pass {
            return Some(gpu);
        }
        let frame = crate::frame::current();
        let frame_due = (delta || shader_pages) && host.buffer_pass_due(frame);
        if !needs_pass && !frame_due {
            return Some(gpu);
        }
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let new_frame = if delta || shader_pages {
            frame_due && host.begin_buffer_frame(frame)
        } else {
            FRAME.swap(frame, Ordering::Relaxed) != frame
        };
        if !track_state && !new_frame && !legacy_first_use {
            return Some(gpu);
        }
        // `VICTORY_HEAP_PASS_EVERY_MS=<ms>` (off by default): within a frame
        // the changed slots are looked at again at most that often; lists in
        // between only get their read barriers.
        static EVERY_US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let every_us = *EVERY_US.get_or_init(|| {
            std::env::var("VICTORY_HEAP_PASS_EVERY_MS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0)
                * 1000
        });
        static LAST_PASS_US: AtomicU64 = AtomicU64::new(0);
        if every_us > 0 && !new_frame && !legacy_first_use {
            let now_us = crate::host::now_ms().saturating_mul(1000);
            let last = LAST_PASS_US.load(Ordering::Relaxed);
            if now_us.saturating_sub(last) < every_us
                || LAST_PASS_US
                    .compare_exchange(last, now_us, Ordering::Relaxed, Ordering::Relaxed)
                    .is_err()
            {
                drop(setup);
                if track_state {
                    sync_reads();
                }
                return Some(gpu);
            }
        }
        drop(setup);
        let pre_changed = if !new_frame {
            if !has_changes && !legacy_first_use {
                sync_reads();
                return Some(gpu);
            }
            let changed = if has_changes { host.take_changed_with_keys() } else { Vec::new() };
            if changed.is_empty() && !legacy_first_use {
                sync_reads();
                return Some(gpu);
            }
            Some(changed)
        } else {
            None
        };
        if !shader_pages && crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    heap.host()
                        .filter(|h| h.strides_gpu() == Some(gpu))
                        .map(|h| {
                            Self::heap_buffer_pass(heap, h, frame, new_frame, false, pre_changed, delta, batch, None)
                        })
                })
                .flatten()
                .unwrap_or_default()
            });
        } else {
            let _ = Self::heap_buffer_pass(heap, host, frame, new_frame, legacy_first_use, pre_changed, delta, batch, Some(list));
        }
        drop(page_pass);
        if track_state {
            sync_reads();
        }
        if new_frame
            && (!(victory_shader::emit::table_strides_on() || selected_heap_buffers_on())
                || host.texture_pass_frame.swap(frame, Ordering::Relaxed) != frame)
        {
            let _timing = Scope::begin(Stage::HeapBufferTextures);
            Self::heap_textures_for_draw(list, heap, host);
        }
        Some(gpu)
    }

    /// The held look: same updates as one thread walking the slots, with
    /// each host copy found once for the run and each made shard locked
    /// once per batchable run.
    #[allow(clippy::too_many_arguments)]
    fn heap_buffer_look_held(
        host: &crate::descriptor::host::HostHeap,
        part: &[(u32, u64)],
        handles: &[(u32, u64, Option<u64>)],
        batch: bool,
        delta: bool,
        mut alive: bool,
        profile: bool,
        handle_at: &impl Fn(u32) -> Option<u64>,
        threads: usize,
        gone: &std::sync::atomic::AtomicBool,
    ) -> Vec<crate::descriptor::host::HeapBufferUpdate> {
        use crate::record_timing::{self, Stage};
        let len = if batch { part.len() } else { handles.len() };
        let slot_at = |n: usize| {
            if batch {
                let (index, stored_key) = part[n];
                (index, stored_key, handle_at(index))
            } else {
                handles[n]
            }
        };
        let ray_memory = crate::memory::ray_memory();
        enum Plan {
            Skip,
            Empty(u32),
            Make { n: usize, index: u32, key: u64, at: usize },
        }
        thread_local! {
            static SAMPLE_PHASE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        let phase = if profile {
            SAMPLE_PHASE.with(|phase| phase.replace((phase.get() + len) % 16))
        } else {
            0
        };
        let mut plan = Vec::with_capacity(len);
        let mut needs = Vec::new();
        let mut need_handles = Vec::new();
        let mut sampled_mirrors = 0usize;
        for n in 0..len {
            let (index, stored_key, handle) = slot_at(n);
            let Some(handle) = handle else {
                plan.push(Plan::Empty(index));
                continue;
            };
            // SAFETY: the handle is a descriptor slot in title memory.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = if tag == crate::descriptor::VIEW_TAG {
                u64::from(generation) << 32 | u64::from(i)
            } else {
                0
            };
            if !ray_memory
                && key != 0
                && key == stored_key
                && host.is_made_buffer_key(index, handle, key)
            {
                plan.push(Plan::Skip);
                continue;
            }
            if (n + phase) % 16 == 0 {
                sampled_mirrors += 1;
            }
            plan.push(Plan::Make { n, index, key, at: needs.len() });
            needs.push((index, handle));
            need_handles.push(handle);
        }
        let _cache = crate::shadow::PassCacheGuard::begin();
        crate::descriptor::host::warm_draw_copies(&need_handles);
        let mirror_threads = if needs.len() < 4096 { 1 } else { threads };
        let mirror_began = std::time::Instant::now();
        let mut made = host.mirror_draw_slots(&needs, mirror_threads);
        let mirror_elapsed = mirror_began.elapsed().as_nanos() as u64;
        let (mut mirrors, mut mirror_ns, mut copies, mut copy_ns) = (0u64, 0u64, 0u64, 0u64);
        if sampled_mirrors != 0 && !needs.is_empty() {
            mirrors = sampled_mirrors as u64;
            mirror_ns = mirror_elapsed * sampled_mirrors as u64 / needs.len() as u64;
        }
        let mut updates = Vec::new();
        for item in plan {
            match item {
                Plan::Skip => {}
                Plan::Empty(index) => updates.push((index, 0, None)),
                Plan::Make { n, index, key, at } => {
                    let view = made.get_mut(at).and_then(Option::take);
                    let Some(view) = view else {
                        updates.push((index, 0, None));
                        continue;
                    };
                    if alive
                        && n % 64 == 63
                        && let Some(why) = crate::descriptor::host::device_removed()
                    {
                        alive = false;
                        gone.store(true, Ordering::Relaxed);
                        let last: Vec<String> = (n - 63..=n)
                            .map(slot_at)
                            .filter_map(|(i, _, h)| crate::descriptor::view(h?).map(|v| format!("{i}: {v:?}")))
                            .map(|s| s.chars().take(200).collect())
                            .collect();
                        tracing::error!(why, slot = index, "the host device went while buffer views of the heap were made; one of: {last:#?}");
                        crate::host::log_removal_context();
                    }
                    let began = ((n + phase) % 16 == 0).then(std::time::Instant::now);
                    let found = crate::descriptor::host::buffer_copy(&view);
                    if let Some(began) = began {
                        copies += 1;
                        copy_ns += began.elapsed().as_nanos() as u64;
                    }
                    let Some((shadow, address, len)) = found else {
                        let retry = !delta || crate::descriptor::host::buffer_view_needs_backing(&view);
                        updates.push((index, if retry { key } else { 0 }, None));
                        continue;
                    };
                    #[cfg(feature = "diagnostics")]
                    if host.shows(index, &shadow.buffer) == Some(false) {
                        HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                    }
                    updates.push((index, key, Some((shadow, address, address + len))));
                }
            }
        }
        if mirrors != 0 {
            HEAP_PASS_PARTS[5].fetch_add(16 * mirror_ns / 1000, Ordering::Relaxed);
            if profile {
                record_timing::add_many(Stage::HeapBufferMirrorSample, mirrors, mirror_ns);
            }
        }
        if copies != 0 {
            HEAP_PASS_PARTS[6].fetch_add(16 * copy_ns / 1000, Ordering::Relaxed);
            if profile {
                record_timing::add_many(Stage::HeapBufferCopySample, copies, copy_ns);
            }
        }
        updates
    }

    #[allow(clippy::too_many_arguments)]
    fn heap_buffer_pass(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        new_frame: bool,
        legacy_first_use: bool,
        pre_changed: Option<Vec<(u32, u64)>>,
        delta: bool,
        batch: bool,
        list: Option<&HostList>,
    ) -> Vec<crate::host::aside::Refresh> {
        use crate::record_timing::{self, Scope, Stage};
        let started = std::time::Instant::now();
        let _pages = crate::pages::Work::Heap.measure();
        let candidates = Scope::begin(Stage::HeapBufferCandidates);
        type HeapRange = crate::descriptor::host::HeapBufferRange;
        let (passes_full, slots): (bool, Vec<(u32, u64)>) = if !new_frame {
            (false, pre_changed.unwrap_or_else(|| host.take_changed_with_keys()))
        } else {
            let pass_num = host.next_buffer_pass();
            let full = pass_num == 0 || (!heap_incremental_pass() && pass_num.is_multiple_of(16));
            if full {
                host.clear_buffer_pass_state();
                let _ = host.take_changed_with_keys();
                (
                    true,
                    host.buffer_slots().into_iter().map(|i| (i, 0u64)).collect(),
                )
            } else {
                let mut candidates = host.take_changed_with_keys();
                for index in host.take_unbacked() {
                    candidates.push((index, 0));
                }
                if delta && heap_incremental_pass() {
                    candidates.extend(host.stale_slots_in_shards(heap, Some(pass_num as usize % 16)));
                } else if pass_num.is_multiple_of(16) {
                    candidates.extend(host.stale_slots_in_shards(heap, None));
                }
                if delta {
                    // A forced recheck (key zero) takes precedence over a
                    // changed entry that could still hit the cached key.
                    candidates.sort_unstable();
                } else {
                    candidates.sort_unstable_by_key(|&(idx, _)| idx);
                }
                candidates.dedup_by_key(|e| e.0);
                (false, candidates)
            }
        };
        drop(candidates);
        // Whether the device was there before the pass: a view that removes
        // it is named below.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let device = Scope::begin(Stage::HeapBufferDeviceCheck);
        let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
        drop(device);
        HEAP_PASS_PARTS[1].fetch_add(slots.len() as u64, Ordering::Relaxed);
        if passes_full {
            HEAP_PASS_PARTS[4].fetch_add(1, Ordering::Relaxed);
        }
        let ray_memory = crate::memory::ray_memory();
        let profile = record_timing::enabled();
        let handle_at = heap.handle_lookup();
        let look = |part: &[(u32, u64)], handles: &[(u32, u64, Option<u64>)]| {
            let len = if batch { part.len() } else { handles.len() };
            let slot_at = |n: usize| {
                if batch {
                    let (index, stored_key) = part[n];
                    (index, stored_key, handle_at(index))
                } else {
                    handles[n]
                }
            };
            let mut alive = alive;
            let mut updates = Vec::with_capacity(len);
            let (mut mirrors, mut mirror_ns, mut copies, mut copy_ns) = (0, 0, 0, 0);
            thread_local! {
                // Carry the sampling phase across short mid-list scans.
                static SAMPLE_PHASE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
            }
            let phase = if profile {
                SAMPLE_PHASE.with(|phase| phase.replace((phase.get() + len) % 16))
            } else {
                0
            };
            for n in 0..len {
                let (index, stored_key, handle) = slot_at(n);
                let sampled = (n + phase) % 16 == 0;
                let Some(handle) = handle else {
                    updates.push((index, 0, None));
                    continue;
                };
                // SAFETY: the handle is a descriptor slot in title memory.
                let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                let key = if tag == crate::descriptor::VIEW_TAG {
                    u64::from(generation) << 32 | u64::from(i)
                } else {
                    0
                };
                // Unchanged and already made: no per-slot mirror or copy lookup needed.
                if !ray_memory
                    && key != 0
                    && key == stored_key
                    && host.is_made_buffer_key(index, handle, key)
                {
                    continue;
                }
                let began = sampled.then(std::time::Instant::now);
                let view = host.mirror(index, handle, true);
                if let Some(began) = began {
                    mirrors += 1;
                    mirror_ns += began.elapsed().as_nanos() as u64;
                }
                let Some(view) = view else {
                    updates.push((index, 0, None));
                    continue;
                };
                if alive
                    && n % 64 == 63
                    && let Some(why) = crate::descriptor::host::device_removed()
                {
                    alive = false;
                    GONE.store(true, Ordering::Relaxed);
                    let last: Vec<String> = (n - 63..=n)
                        .map(slot_at)
                        .filter_map(|(i, _, h)| crate::descriptor::view(h?).map(|v| format!("{i}: {v:?}")))
                        .map(|s| s.chars().take(200).collect())
                        .collect();
                    tracing::error!(why, slot = index, "the host device went while buffer views of the heap were made; one of: {last:#?}");
                    crate::host::log_removal_context();
                }
                let began = sampled.then(std::time::Instant::now);
                let found = crate::descriptor::host::buffer_copy(&view);
                if let Some(began) = began {
                    copies += 1;
                    copy_ns += began.elapsed().as_nanos() as u64;
                }
                let Some((shadow, address, len)) = found else {
                    let retry = !delta || crate::descriptor::host::buffer_view_needs_backing(&view);
                    updates.push((index, if retry { key } else { 0 }, None));
                    continue;
                };
                #[cfg(feature = "diagnostics")]
                if host.shows(index, &shadow.buffer) == Some(false) {
                    HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                }
                updates.push((index, key, Some((shadow, address, address + len))));
            }
            if mirrors != 0 {
                HEAP_PASS_PARTS[5].fetch_add(16 * mirror_ns / 1000, Ordering::Relaxed);
                if profile {
                    record_timing::add_many(Stage::HeapBufferMirrorSample, mirrors, mirror_ns);
                }
            }
            if copies != 0 {
                HEAP_PASS_PARTS[6].fetch_add(16 * copy_ns / 1000, Ordering::Relaxed);
                if profile {
                    record_timing::add_many(Stage::HeapBufferCopySample, copies, copy_ns);
                }
            }
            updates
        };
        let looking = std::time::Instant::now();
        let threads = heap_pass_threads(slots.len());
        let updates = if heap_pass_hold() {
            if batch {
                Self::heap_buffer_look_held(host, &slots, &[], true, delta, alive, profile, &handle_at, threads, &GONE)
            } else {
                let handles: Vec<_> = slots
                    .iter()
                    .map(|&(i, stored)| (i, stored, handle_at(i)))
                    .collect();
                Self::heap_buffer_look_held(host, &[], &handles, false, delta, alive, profile, &handle_at, threads, &GONE)
            }
        } else if batch {
            in_runs(&slots, threads, |part| look(part, &[]))
        } else {
            let handles: Vec<_> = slots
                .iter()
                .map(|&(i, stored)| (i, stored, handle_at(i)))
                .collect();
            in_runs(&handles, threads, |part| look(&[], part))
        };
        if profile {
            record_timing::add(Stage::HeapBufferScan, looking.elapsed().as_nanos() as u64);
        }
        HEAP_PASS_PARTS[2].fetch_add(looking.elapsed().as_micros() as u64, Ordering::Relaxed);
        note_longest_pass(looking.elapsed().as_micros() as u64, slots.len() as u64);
        let spanning = std::time::Instant::now();
        let apply = Scope::begin(Stage::HeapBufferApply);
        let mut touched_spans: std::collections::HashMap<usize, HeapRange> =
            std::collections::HashMap::new();
        host.apply_buffer_updates(
            updates,
            if new_frame || legacy_first_use {
                None
            } else {
                Some(&mut touched_spans)
            },
            delta,
            batch && !new_frame,
        );
        drop(apply);
        let (views, spans): (u32, std::collections::HashMap<usize, HeapRange>) = if new_frame || legacy_first_use {
            let _timing = Scope::begin(Stage::HeapBufferFrameSpans);
            host.frame_buffer_spans()
        } else {
            (0, touched_spans)
        };
        let refresh = Scope::begin(Stage::HeapBufferRefresh);
        static WHOLE: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> =
            std::sync::Mutex::new(None);
        let mut whole_guard = None;
        let mut out = Vec::new();
        let mut ranges = spans.values().peekable();
        if let Some(list) = list.filter(|_| legacy_first_use) {
            list.defer_heap_refreshes(ranges.by_ref());
        }
        while let Some(range @ (shadow, from, to)) = ranges.next() {
            if shadow.unwatched() {
                let key = shadow.id() as usize;
                static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let every = *EVERY.get_or_init(|| {
                    std::env::var("VICTORY_UNWATCHED_FRAMES")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(1)
                });
                let guard = whole_guard.get_or_insert_with(|| WHOLE.lock().unwrap_or_else(|e| e.into_inner()));
                let whole = guard.get_or_insert_with(Default::default);
                match whole.get(&key) {
                    Some(&last) if frame < last + every => continue,
                    _ => {
                        whole.insert(key, frame);
                    }
                }
            } else if batch && let Some(list) = list {
                // Keep the unwatched range check outside the list lock.
                // A watched run can be queued without alternating locks.
                let watched = std::iter::once(range).chain(std::iter::from_fn(|| {
                    ranges.next_if(|(shadow, _, _)| !shadow.unwatched())
                }));
                list.defer_heap_refreshes(watched);
                continue;
            }
            if let Some(list) = list {
                shadow.refresh(list, *from, to - from);
            } else {
                let len = (to - from).min(shadow.left(*from));
                out.push((shadow.clone(), *from as usize, len as usize));
            }
        }
        drop(whole_guard);
        drop(refresh);
        let finish = Scope::begin(Stage::HeapBufferFinish);
        HEAP_PASS_PARTS[3].fetch_add(spanning.elapsed().as_micros() as u64, Ordering::Relaxed);
        if !new_frame {
            drop(spans);
            drop(slots);
            return out;
        }
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
            tracing::info!(
                slots = slots.len(),
                views,
                copies = spans.len(),
                mb = bytes >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views of the heap made ready for shaders that pick them by index"
            );
        }
        drop(spans);
        drop(slots);
        drop(finish);
        out
    }

    /// Binds format metadata for fixed table views already prepared by the draw.
    fn table_strides(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        Self::keep_strides(list, heap, host, gpu);
        Some(gpu)
    }

    /// Prepares the specific read-only buffers whose heap slots the shader
    /// derives from root constants. A slot without a live buffer uses the
    /// regular pass, as does a shader with any unproven heap read.
    pub(crate) fn selected_heap_buffers(
        &self,
        list: &HostList,
        reads: &[RootHeapRead],
        compute: bool,
    ) -> Option<u64> {
        // Keep the typical one-buffer draw on the stack.
        let mut ranges = [const { None }; 4];
        let ranges = ranges.get_mut(..reads.len())?;
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        let view_limit = victory_shader::emit::view_heap_limit();
        for (read, range) in reads.iter().zip(ranges.iter_mut()) {
            let value = if let Some((slot, word)) = read.constant {
                let Root::Constants(values) = self.roots_ref(compute).get(usize::from(slot))? else {
                    return None;
                };
                *values.get(word as usize)?
            } else {
                0
            };
            let index = read.index(value);
            if index >= host.count() || (view_limit != 0 && index >= view_limit) {
                return None;
            }
            let view = host.mirror(index, heap.handle(index)?, true)?;
            if !matches!(view, View::Shader(..) | View::Placed(false, ..)) {
                return None;
            }
            *range = Some(crate::descriptor::host::buffer_copy(&view)?);
        }
        for (shadow, address, len) in ranges.iter().flatten() {
            shadow.refresh(list, *address, *len);
            list.shadow_buffer_state(shadow, crate::host::BUFFER_READ);
        }
        Self::keep_strides(list, heap, host, gpu);
        Some(gpu)
    }

    fn keep_strides(
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        gpu: u64,
    ) {
        // The stride buffer is aligned. This key is distinct from resource keys.
        if list.first_use(gpu as usize | 2) {
            if let Some(buffer) = host.strides_buffer() {
                list.keep(buffer);
            }
            let frame = crate::frame::current();
            if host.texture_pass_frame.swap(frame, Ordering::Relaxed) != frame {
                Self::heap_textures_for_draw(list, heap, host);
            }
        }
    }

    fn heap_textures_for_draw(
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        let started = std::time::Instant::now();
        if !crate::heap_worker::kick(heap) {
            Self::heap_textures(Into::List(list), heap, host);
        }
        HEAP_PASS_PARTS[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// A shader can sometimes select the SRV using only its root constants.
    /// Prepare those slots on the recording list, with the same deferred
    /// staging as a texture read through a table.
    fn indexed_textures(&self, list: &HostList, reads: &[RootHeapRead], compute: bool) {
        let Some(heap) = self.heaps.iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        if reads.is_empty() {
            crate::heap_worker::kick_on_use(heap);
            return;
        }
        let Some(host) = heap.host() else { return };
        let view_limit = victory_shader::emit::view_heap_limit();
        for read in reads {
            let value = if let Some((slot, word)) = read.constant {
                let Some(Root::Constants(values)) = self.roots_ref(compute).get(usize::from(slot)) else {
                    continue;
                };
                let Some(&value) = values.get(word as usize) else { continue };
                value
            } else {
                0
            };
            let index = read.index(value);
            if index >= host.count() || (view_limit != 0 && index >= view_limit) {
                continue;
            }
            let Some(handle) = heap.handle(index) else { continue };
            let Some((view, key)) = crate::descriptor::view_and_key(handle) else { continue };
            // An ahead mirror can leave `made_key` set on a view the submit
            // round would rebuild. Drop that before trusting the slot.
            if host.ahead_fix_on() {
                let _ = host.revalidate_ahead(index, handle);
            }
            let live = host.texture_slot_live(index, key);
            if live && list.indexed_texture_prepared(handle, key) {
                continue;
            }
            let _held = match view {
                View::Shader(resource, _) => {
                    let Some(held) = crate::resource::hold(resource as This) else { continue };
                    Some(held)
                }
                View::Placed(false, resource, _) if resource[0] != 1 => None,
                _ => continue,
            };
            // A descriptor write can make the SRV before anything uploads
            // its texels, so a live slot alone does not satisfy first use.
            if live && known_sampled_texture(&view).is_some_and(|texture| {
                !crate::resource::needs_resident_sync(texture) && crate::texture::staged_uploaded(texture)
            }) {
                list.note_indexed_texture_prepared(handle, key);
                continue;
            }
            if !crate::resource::room_lately() && !texture_can_reuse_copy(&view) {
                TEXTURES_AT_ONCE[2].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if let View::Placed(false, resource, desc) = &view {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    TEXTURES_AT_ONCE[1].fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            }
            sync_resident_for_view(list, &view);
            readable(list, ResourceType::Srv, &view);
            let ready = host.mirror_texture_for_draw(index, handle, key);
            if ready {
                list.note_indexed_texture_prepared(handle, key);
            }
            TEXTURES_AT_ONCE[if ready { 0 } else { 3 }].fetch_add(1, Ordering::Relaxed);
        }
        crate::heap_worker::kick_on_use(heap);
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0
            && p.stages.iter().any(|s| BAKE_PIXEL_SHADERS.contains(&s.shader.hash.as_str()));
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let smooth = start_smooth();
        let Some(budget) = early_pass_budget(bake, first, early_ms, left, smooth) else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        // What can wait for a later list is the worker's (and with
        // `VICTORY_START_SMOOTH=1`, bake uploads also go to the worker
        // instead of blocking the recording thread).
        if (!bake || smooth) && crate::heap_worker::kick(heap) {
            return;
        }
        let _pass = crate::heap_worker::on().then(crate::heap_worker::urgent);
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some(budget));
        crate::texture::BAKING.set(bake && bake_exact());
        Self::heap_textures(Into::List(list), heap, host);
        crate::texture::BAKING.set(false);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    /// On a thread of its own the pass records into lists of its own, and
    /// the slots show what they upload from then on
    /// (`crate::heap_worker`).
    pub(crate) fn heap_textures(
        mut into: Into<'_>,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        if !heap_textures_on() {
            return;
        }
        let at_once = crate::texture::at_once();
        /// Bytes of texture memory staged per frame.
        // `VICTORY_TEXTURE_STAGE_MB` (or `VICTORY_TEXTURE_QUEUE_MB`) sets it, 1024 by
        // default: at 3-4 fps the earlier 192 left thousands of textures waiting for minutes.
        static PER_FRAME_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let per_frame: u64 = *PER_FRAME_MB.get_or_init(|| {
            ["VICTORY_TEXTURE_STAGE_MB", "VICTORY_TEXTURE_QUEUE_MB"]
                .iter()
                .find_map(|k| std::env::var(k).ok().and_then(|v| v.trim().parse().ok()))
                .unwrap_or(1024)
        }) << 20;
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        // Per-second budget (`VICTORY_UPLOAD_SECONDS=1`). A bake pass sets
        // `PASS_BUDGET` and keeps counting bytes for this frame only.
        let seconds = crate::texture::rate::on() && PASS_BUDGET.get().is_none();
        let baking = crate::texture::BAKING.get();
        let bake = if baking {
            let Some(bake) = host.begin_bake(frame) else {
                return;
            };
            Some(bake)
        } else {
            None
        };
        // The frame counter still resets every frame, including while the
        // per-second budget is on, so a bake allowance is not charged for
        // the previous frame. That reset does not grant another second of
        // bytes: with the switch on the stop below reads the window.
        let frame_changed = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if frame_changed {
            SPENT.store(0, Ordering::Relaxed);
        }
        let _per_second_ignores_the_frame =
            seconds && !crate::texture::rate::clear_frame_spent(seconds, frame_changed);
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room();
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`).
        if room {
            host.texture_slots_room(frame);
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        // Levels on demand: the slots of textures whose first level with
        // memory changed since the last pass are made again from it.
        host.texture_views_remade();
        // Staged textures whose deferred refresh detiled changes after the
        // previous pass skipped copying are made due now.
        host.texture_slots_tabled(frame);
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            host.texture_slots_waiting(frame);
        }
        let limit = if baking && !start_smooth() { 1 << 16 } else { 4096 };
        let use_seconds = recheck_seconds();
        let keep = use_seconds || recheck_keep();
        let now_recheck = if use_seconds { crate::host::now_ms() } else { 0 };
        let recheck_limit = use_seconds.then_some(RECHECK_PASS_BYTES);
        let (mut due, census) = host.texture_slots_due_at(frame, now_recheck, limit, recheck_limit);
        let on_time = due.len();
        if let Some((_, first_bake)) = bake
            && on_time < limit
        {
            let known: std::collections::HashSet<_> = due.iter().map(|&(index, _)| index).collect();
            let lookahead = BAKE_AHEAD[usize::from(!first_bake)];
            let (ahead, _) =
                host.texture_slots_due_at(frame.saturating_add(lookahead), now_recheck, limit, recheck_limit);
            due.extend(ahead.into_iter().filter(|(index, _)| !known.contains(index)).take(limit - on_time));
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        // The worker may run two passes in a frame: no shorter than that.
        let took = if matches!(into, Into::Ahead(_)) { took.max(100) } else { took };
        let most = (4000 / took).clamp(16, 256);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            ["VICTORY_TEXTURE_STAGE_MS", "VICTORY_TEXTURE_QUEUE_MS"]
                .iter()
                .find_map(|k| std::env::var(k).ok().and_then(|v| v.trim().parse().ok()))
                .unwrap_or(1000)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due) may get three times the
        // bytes and the time until it drains: `VICTORY_TEXTURE_CATCHUP=1` (off by default
        // here, the 1024 MB / 1000 ms budget being already above the earlier tripled one).
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_some_and(|v| v != "0"));
        let (per_frame, span) = if catchup && on_time >= 1024 { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (mut span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // The upload thread yields the pass after a short slice. The
        // recording thread keeps the long slice.
        if seconds && matches!(into, Into::Ahead(_)) {
            span = std::time::Duration::from_millis(crate::texture::rate::pass_ms());
        }
        let began = std::time::Instant::now();
        let served = due.len() < limit;
        let mut recheck_bytes = 0u64;
        for (index, write) in due {
            if crate::texture::rate::pass_should_stop(
                seconds,
                SPENT.load(Ordering::Relaxed),
                crate::texture::rate::window_spent(crate::host::now_ms()),
                bytes_at_most,
                crate::texture::rate::limit_bytes(),
                began.elapsed(),
                span,
            ) {
                return;
            }
            let ahead = matches!(into, Into::Ahead(_));
            if ahead && crate::heap_worker::make_way() {
                return;
            }
            // The record the slot has now, and the texture it names held
            // while a thread of ours works on it. (Released meanwhile, or
            // not a texture: nothing to upload.)
            let record = heap.handle(index).and_then(crate::descriptor::view_and_key);
            let _held = match &record {
                Some((View::Shader(object, _), _)) if ahead => {
                    let held = crate::resource::hold(*object as This);
                    if held.is_none() {
                        host.texture_slot_done(index, write, None);
                        continue;
                    }
                    held
                }
                _ => None,
            };
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`, or by wall time when `VICTORY_RECHECK_SECONDS=1`):
            // the title writes a texture's view, and may fill the texture's memory
            // itself only afterwards, with no descriptor write and nothing from
            // the runtime to tell of it. The host copy then kept what the memory
            // held at the first look for the rest of the run. The look reads
            // 48 KiB; only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            let mut found_change = false;
            let mut changed_recheck: Option<(u64, u64, u64, u64)> = None;
            if !baking
                && let Some((at, len, print, looks, uploaded, due_ms, settling)) =
                    host.texture_slot_checked_at(index)
            {
                if use_seconds {
                    let look_bytes = len.min(RECHECK_FINGERPRINT_BYTES);
                    if recheck_bytes > 0 && recheck_bytes + look_bytes > RECHECK_PASS_BYTES {
                        continue;
                    }
                    recheck_bytes += look_bytes;
                }
                let now = if use_seconds { crate::host::now_ms() } else { 0 };
                let current_print = crate::texture::fingerprint(at, len);
                match evaluate_recheck_look(
                    use_seconds,
                    recheck_soon(),
                    frame,
                    now,
                    print,
                    current_print,
                    looks,
                    due_ms,
                    settling,
                ) {
                    RecheckLook::Defer { next, print, settling, count_unchanged } => {
                        if count_unchanged {
                            HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                        }
                        schedule_recheck(host, index, write, next, (at, len), print, uploaded, settling);
                        continue;
                    }
                    RecheckLook::Upload => {
                        found_change = true;
                        let keep_print = if use_seconds { current_print } else { print };
                        changed_recheck = Some((at, len, keep_print, uploaded));
                    }
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    tracing::warn!(
                        first_level = first,
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        memory = %crate::watch::texture_change_note(at as usize, len as usize),
                        last_notice = ?crate::descriptor::host::last_notice(at),
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            if let Some(View::Placed(false, resource, desc)) = record.as_ref().map(|(view, _)| view.clone()) {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(&desc);
                let len = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    if at_once {
                        if let (Some(handle), Some((_, key))) = (heap.handle(index), &record) {
                            host.texture_slot_gone_for_write(index, handle, *key, write);
                        }
                    } else {
                        host.texture_slot_gone(index);
                    }
                    if crate::levels::on()
                        && let Some(tex) = crate::resource::placed_known(address, &resource)
                    {
                        let Some(list) = into.list() else {
                            return;
                        };
                        sync_resident_for_resource(list, tex, false);
                    }
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                if mapped < len {
                    if host.ahead_fix_on()
                        && let Some(handle) = heap.handle(index)
                    {
                        let _ = host.revalidate_ahead(index, handle);
                    }
                    if mapped <= host.texture_slot_mapped(index)
                        && (!at_once || record.as_ref().is_some_and(|(_, key)| host.texture_slot_live(index, *key)))
                    {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = record.as_ref().map(|(view, _)| view.clone())
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room {
                let has_its_texture = reupload_when_full()
                    && (heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle))
                        || (at_once && record.as_ref().is_some_and(|(view, _)| texture_can_reuse_copy(view))));
                if !has_its_texture {
                    refused += 1;
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            return;
                        }
                    } else if refused > 256 {
                        return;
                    }
                    continue;
                }
            }
            // On the worker the slot shows the view when the upload is in
            // the queue ([`crate::heap_worker::Batch::publish`]).
            let view = match &into {
                Into::List(_) => heap.handle(index).and_then(|handle| host.mirror(index, handle, true)),
                Into::Ahead(_) => record.as_ref().map(|(view, _)| view.clone()),
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    if (at_once && view.as_ref().is_some_and(crate::descriptor::host::is_texture_view))
                        || matches!(view.as_ref(), Some(View::Shader(res, _))
                            if crate::resource::has_no_resident_levels(*res as This))
                    {
                        host.texture_slot_later(index, write, frame, most);
                    } else {
                        host.texture_slot_done(index, write, None);
                    }
                    continue;
                }
            };
            let Some(list) = into.list() else {
                return;
            };
            let deferred_growth = sync_resident_for_resource(list, resource, room);
            let texture = crate::resource::host_resource(resource);
            let title_fills = texture.is_some_and(crate::texture::title_written);
            if !title_fills {
                // a render target, a depth or unordered access texture: the host's own
                if (at_once && texture.is_none() && crate::resource::title_fills(resource))
                    || crate::resource::has_no_resident_levels(resource) || crate::resource::waiting_for_growth(resource)
                {
                    host.texture_slot_later(index, write, frame, most);
                } else {
                    host.texture_slot_done(index, write, None);
                }
                continue;
            }
            if deferred_growth {
                host.texture_slot_held(index, write, frame + most);
                continue;
            }
            if found_change && keep {
                crate::texture::mark_dirty(resource);
            }
            let tabled = crate::texture::is_staged(resource);
            if !baking && !tabled && let Some((at, len)) = crate::texture::same_on_card(resource) {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if let Into::Ahead(batch) = &mut into
                    && let (Some(handle), Some((_, key))) = (heap.handle(index), &record)
                {
                    batch.publish(index, handle, *key);
                }
                if partly.is_none() && heap_recheck() {
                    let print = crate::texture::fingerprint(at, len);
                    let now = if use_seconds { crate::host::now_ms() } else { 0 };
                    let next = next_recheck(use_seconds, recheck_soon(), frame, now, None, found_change);
                    schedule_recheck(host, index, write, next, (at, len), print, frame, false);
                } else {
                    host.texture_slot_done(index, write, partly.map(|mapped| (frame + 1, mapped)));
                }
                continue;
            }
            let unchanged = !baking && crate::texture::unchanged_on_card(resource);
            if !room && !unchanged {
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let copied = if !baking && ahead && !unchanged && !tabled && room {
                heap.handle(index).zip(record.as_ref()).and_then(|(handle, (_, key))| {
                    crate::texture::ahead::upload(resource, (handle, *key), heap_recheck())
                })
            } else {
                None
            };
            if copied.is_none() && let Some(view) = &view {
                let Some(list) = into.list() else {
                    return;
                };
                readable(list, sampled.kind, view);
                if let Into::Ahead(batch) = &mut into
                    && let (Some(handle), Some((_, key))) = (heap.handle(index), &record)
                {
                    batch.publish(index, handle, *key);
                }
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return;
            }
            let (bytes, whole) = copied.as_ref().map_or_else(
                || crate::texture::staged(resource).unwrap_or((0, true)),
                |upload| (upload.bytes, true),
            );
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                if crate::descriptor::host::HostHeap::tabled_placed()
                    && !crate::texture::staged_uploaded(resource)
                {
                    // Staged by a table draw whose upload has not submitted cleanly yet:
                    // keep the slot queued for the next pass instead of dropping it.
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more. If deferred refresh
                // detiles changes at submission, re-queue the slot next pass.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                if crate::descriptor::host::tabled_reupload() {
                    host.watch_tabled_slot(index, resource as usize);
                }
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let recheck = if again.is_none() && heap_recheck() {
                if let Some(upload) = &copied {
                    upload.recheck.map(|(at, len, print)| (at, len, Some(print)))
                } else {
                    crate::texture::staged_memory(resource).map(|(at, len)| (at, len, None))
                }
            } else {
                None
            };
            if copied.is_none() {
                crate::texture::unstage(resource);
            }
            if seconds {
                crate::texture::rate::charge(bytes);
            } else {
                SPENT.fetch_add(bytes, Ordering::Relaxed);
            }
            if copied.is_none() && let Into::Ahead(batch) = &mut into {
                batch.uploaded(bytes);
            }
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room();
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            if !unchanged {
                HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            }
            let now = if use_seconds { crate::host::now_ms() } else { 0 };
            finish_recheck_slot(
                host,
                index,
                write,
                use_seconds,
                recheck_soon(),
                keep,
                frame,
                now,
                found_change,
                again,
                recheck,
                changed_recheck,
            );
        }
        if served && let Some((revision, _)) = bake {
            host.finish_bake(revision);
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    fn root_view_cached(&mut self, list: &HostList, address: u64, srv: bool) -> Option<u64> {
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_VIEW_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let copy_gen = list.copy_gen();
        let _ = self.cached_root_shadow(address)?;
        let entry = self.root_shadows.get_mut(&address)?;
        let len = entry.shadow.left(address).min(if srv { limit } else { 1 << 16 });
        let card = entry.shadow.card_resource();
        let buffer = card.as_ref().unwrap_or(&entry.shadow.buffer);
        let gpu = entry.shadow.gpu(address);
        if srv || gpu % 256 == 0 {
            if entry.refreshed != Some((len, copy_gen)) {
                entry.shadow.refresh(list, address, len);
                entry.refreshed = Some((len, copy_gen));
            }
            if crate::memory::ray_memory()
                && list.first_use(windows::core::Interface::as_raw(buffer) as usize)
            {
                list.keep(buffer);
            }
            list.shadow_buffer_state(&entry.shadow, crate::host::BUFFER_READ);
            return Some(gpu);
        }
        if let Some(&(cached_gpu, cached_gen)) = self.unaligned_cbv_cache.get(&(address, len))
            && cached_gen == copy_gen
        {
            return Some(cached_gpu);
        }
        let (scratch_gpu, to) = list.scratch(len)?;
        list.defer_fill_root(to, address as *const u8, len as usize);
        self.unaligned_cbv_cache.insert((address, len), (scratch_gpu, copy_gen));
        Some(scratch_gpu)
    }

    fn ray_dispatch_from(dispatch: Option<&std::ffi::OsStr>, rays: Option<&std::ffi::OsStr>) -> bool {
        match dispatch {
            Some(v) => v == "1",
            None => rays.is_some_and(|v| v == "1"),
        }
    }

    /// Whether `DispatchX` thread-counted group sizing and tail-lane masking are active
    /// (`VICTORY_RAY_DISPATCH`, inheriting `VICTORY_RAYS`, off by default).
    pub(crate) fn ray_dispatch() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            Self::ray_dispatch_from(
                std::env::var_os("VICTORY_RAY_DISPATCH").as_deref(),
                std::env::var_os("VICTORY_RAYS").as_deref(),
            )
        })
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: Option<u32>) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        let builder = crate::pipeline::is_builder(self.pipeline as This);
        #[cfg(feature = "diagnostics")]
        if builder && Self::ray_dispatch() {
            match flags {
                Some(flags) => self.trace_builder_args(
                    list,
                    format_args!("direct groups={x}x{y}x{z} entry=DispatchX flags={flags:#x}"),
                ),
                None => self.trace_builder_args(
                    list,
                    format_args!("direct groups={x}x{y}x{z} entry=Dispatch"),
                ),
            }
        }
        let pipe_started = crate::record_timing::start();
        #[cfg(windows)]
        if self.pipeline_skipped() {
            if builder && Self::ray_dispatch() {
                crate::pipeline::builder_off("a builder stage was explicitly skipped");
            }
            crate::record_timing::add_since(crate::record_timing::Stage::PipelineLookup, pipe_started);
            record_drop(DropReason::Skipped);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        let Some((p, is_builder)) = self.resolve_pipeline() else {
            crate::record_timing::add_since(crate::record_timing::Stage::PipelineLookup, pipe_started);
            if builder && !crate::pipeline::builder_runs() {
                record_drop(DropReason::BuilderOff);
                #[cfg(feature = "diagnostics")]
                {
                    crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                    self.list_dropped_roots([x, y, z]);
                }
                return;
            }
            if builder {
                crate::pipeline::builder_off("a builder dispatch has no host pipeline");
            }
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            record_drop(crate::pipeline::missing_reason(self.pipeline as This));
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        let p = unsafe { &*std::ptr::from_ref(p) };
        // The ray-tracing structure builder's stages run all or none.
        if is_builder && !crate::pipeline::builder_runs() {
            crate::record_timing::add_since(crate::record_timing::Stage::PipelineLookup, pipe_started);
            record_drop(DropReason::BuilderOff);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        crate::record_timing::add_since(crate::record_timing::Stage::PipelineLookup, pipe_started);
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            record_drop(DropReason::Other);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_off("one of its dispatches could not be bound");
            }
            return;
        }
        let thread_group = (Self::ray_dispatch() && is_builder && flags.unwrap_or(0) & 0x20 != 0)
            .then(|| p.stages[0].translated().compute_threads)
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = thread_group.map_or(threads, |size| dispatch_groups(threads, size));
        let tail = thread_group.and_then(|size| {
            compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X)
                .map(|(param, word)| (param, word, size[0]))
        });
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        // A split dispatch starts host group IDs at zero again. Its guard
        // therefore needs the count of guest threads left in this part.
        let set_tail = |base: u32| {
            if let Some((param, word, width)) = tail {
                let left = threads[0] - base * width;
                // SAFETY: the translated shader declares this root word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, left, word) };
            }
        };
        list.begin_pass(&p.tag);
        match group_base(p) {
            Some((param, dword)) if x > crate::indirect::PART => {
                // More than the host runs in one dimension: in parts.
                // SAFETY: an open list with everything set; the parameter
                // and dword are the pipeline's.
                unsafe {
                    let mut base = 0;
                    while base < x {
                        set_tail(base);
                        list.list.SetComputeRoot32BitConstant(param, base, dword);
                        let count = (x - base).min(crate::indirect::PART);
                        list.profile_command(Command::Dispatch, Some(&p.tag), None, || {
                            list.list.Dispatch(count, y, z)
                        });
                        base += count;
                    }
                    list.list.SetComputeRoot32BitConstant(param, 0, dword);
                }
                self.invalidate_root_param(true, param);
            }
            // SAFETY: an open list with everything set.
            _ => {
                set_tail(0);
                list.profile_command(Command::Dispatch, Some(&p.tag), None, || unsafe {
                    list.list.Dispatch(x, y, z)
                });
            }
        }
        if let Some((param, word, _)) = tail {
            // SAFETY: restore the unmasked root word for subsequent dispatches on this pipeline.
            unsafe { list.list.SetComputeRoot32BitConstant(param, 0, word) };
            self.invalidate_root_param(true, param);
        }
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        self.dispatched(p);
        // Ambient fixes follow their writers and bind their own state.
        if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            && self.ambient(list, p)
        {
            self.forget_host();
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    #[cfg(feature = "diagnostics")]
    fn compute_root_text(&self) -> String {
        use std::fmt::Write;
        // A D3D12 root signature has at most 64 dwords. Bound diagnostics even
        // if the title retained surplus slots or constants from another layout.
        const MAX: usize = 64;
        let mut text = String::new();
        for (slot, root) in self.compute.iter().take(MAX).enumerate() {
            match root {
                Root::None => {}
                Root::Table(a) => {
                    let _ = write!(text, " {slot}=table {a:#x}");
                }
                Root::Constants(v) => {
                    let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(MAX)]);
                    if v.len() > MAX {
                        let _ = write!(text, " (first {MAX} of {})", v.len());
                    }
                }
                Root::View(a) => {
                    let _ = write!(text, " {slot}=view {a:#x}");
                    match crate::shadow::extent(*a) {
                        Some((start, len)) => {
                            let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                        }
                        None => text.push_str(" in no registered buffer"),
                    }
                }
            }
        }
        if self.compute.len() > MAX {
            let _ = write!(text, " (first {MAX} of {} slots)", self.compute.len());
        }
        text
    }

    #[cfg(feature = "diagnostics")]
    fn trace_builder_args(&self, list: &HostList, dispatch: std::fmt::Arguments<'_>) {
        crate::pipeline::trace_builder_args(self.pipeline as This, |hash, ordinal| {
            tracing::info!(
                hash,
                ordinal,
                frame = crate::queue::presented() + 1,
                list = ?std::ptr::from_ref(list),
                buffer_generation = crate::shadow::buffer_generation(),
                %dispatch,
                roots = %self.compute_root_text(),
                "ray-tracing builder dispatch arguments at record attempt"
            );
        });
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let drop_reason = if mesh_test() == 1 || !mesh_kept(self.pipeline) {
            Some(DropReason::Other)
        } else if let Err(reason) = self.prepare_reason(list, false, true) {
            Some(reason)
        } else {
            match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    let host_p = crate::pipeline::host_pipeline(self.pipeline as This);
                    if let Some(p) = host_p {
                        list.begin_pass(&p.tag);
                    }
                    // SAFETY: an open list with everything set.
                    list.profile_command(
                        Command::DispatchMesh,
                        host_p.map(|p| &p.tag),
                        self.profile_targets.as_ref(),
                        || unsafe { l6.DispatchMesh(x, 1, 1) },
                    );
                    self.drew(host_p);
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    None
                }
                Err(_) => Some(DropReason::Other),
            }
        };
        if let Some(reason) = drop_reason {
            record_drop(reason);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    /// After a dispatch of `p`: the least indirect light, if it is the
    /// program that resolves that, captures surface radiance, or writes
    /// reflections or one of the lighting volumes.
    fn ambient(&self, list: &HostList, p: &crate::pipeline::host::HostPipeline) -> bool {
        let Some(stage) = p.stages.first() else {
            return false;
        };
        let view = |kind: ResourceType, (slot, offset): (u8, u32)| {
            let u = stage.translated().used.iter().find(|u| {
                u.kind == kind
                    && u.root == RootType::Table
                    && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(u.slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
        };
        if let Some(volume) = stage.shader.ambient_volume {
            let Some(multiple) = volume.multiple() else { return false };
            return match view(ResourceType::Uav, volume.output()) {
                Some(View::Unordered(r, _, desc)) if r != 0 => {
                    crate::ambient::bound_volume(list, volume, r as This, desc.as_ref(), multiple)
                }
                _ => {
                    once!(?volume, "no ambient volume bound: missing output UAV");
                    false
                }
            };
        }
        if stage.shader.caches_radiance {
            if !crate::ambient::gi_on() && !crate::ambient::volumes_on() {
                return false;
            }
            return match view(ResourceType::Uav, crate::ambient::RADIANCE) {
                Some(View::Unordered(r, ..)) if r != 0 => crate::ambient::keep(list, r as This),
                _ => false,
            };
        }
        #[cfg(feature = "diagnostics")]
        if stage.shader.resolves_light {
            static LISTED: std::sync::Once = std::sync::Once::new();
            LISTED.call_once(|| {
                for u in stage.translated().used.iter().filter(|u| u.root == RootType::Table) {
                    let r = match view(u.kind, (u.slot, u.table_offset_dwords)) {
                        Some(View::Shader(r, _)) | Some(View::Unordered(r, ..)) => r,
                        _ => continue,
                    };
                    let Some(t) = crate::resource::host_resource(r as This) else { continue };
                    // SAFETY: a live resource.
                    let d = unsafe { t.GetDesc() };
                    tracing::info!(
                        kind = ?u.kind, slot = u.slot, offset = u.table_offset_dwords,
                        format = d.Format.0, width = d.Width, height = d.Height,
                        depth = d.DepthOrArraySize, flags = d.Flags.0,
                        "the light resolve reads"
                    );
                }
            });
        }
        if !stage.shader.resolves_light {
            if !stage.shader.ends_reflections {
                return false;
            }
            // The reflections, held to the light around.
            return match view(ResourceType::Uav, crate::ambient::REFLECTIONS) {
                Some(View::Unordered(r, ..)) if r != 0 => crate::ambient::hold(list, r as This),
                _ => false,
            };
        }
        let light = match view(ResourceType::Uav, crate::ambient::LIGHT) {
            Some(View::Unordered(r, ..)) => r,
            _ => 0,
        };
        if light == 0 {
            once!("no ambient light: other tables");
            return false;
        }
        let depth = match view(ResourceType::Srv, crate::ambient::DEPTH)
            .map(|v| crate::descriptor::host::placed_texture(&v).unwrap_or(v))
        {
            Some(View::Shader(r, _)) => Some(r as This),
            _ => None,
        };
        crate::ambient::raise(list, light as This, depth)
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(&mut self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if table_cache() {
            // SAFETY: a descriptor slot in title memory.
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(i);
            let stores = STORES.get();
            if tag == crate::descriptor::VIEW_TAG {
                let stale = host.ahead_fix_on() && host.revalidate_ahead(index, handle);
                if stale {
                    // The cached resolution names the resource the ahead round
                    // saw. The next lookup must miss and mirror again.
                    self.table_entry_cache
                        .remove(&(handle, key, stores, kind_tag(u.kind)));
                }
                if !stale && host.is_made_key(index, key) {
                    let cache_key = (handle, key, stores, kind_tag(u.kind));
                    if let Some(cached) = self.table_entry_cache.get_mut(&cache_key) {
                        if let Some(resolved) = cached {
                            let copy_gen = list.copy_gen();
                            apply_resolved_readable(list, resolved, copy_gen);
                            if resolved.is_texture()
                                && self.tabled_marked.insert((std::ptr::from_ref(host) as usize, index))
                            {
                                host.texture_slot_tabled(index, true);
                            }
                        }
                        return;
                    }
                    if let Some(view) = host.mirror(index, handle, true) {
                        let mut resolved = resolve_readable(u.kind, &view, stores);
                        let copy_gen = list.copy_gen();
                        apply_resolved_readable(list, &mut resolved, copy_gen);
                        if crate::descriptor::host::is_texture_view(&view)
                            && self.tabled_marked.insert((std::ptr::from_ref(host) as usize, index))
                        {
                            host.texture_slot_tabled(index, true);
                        }
                        self.table_entry_cache.insert(cache_key, Some(resolved));
                    } else {
                        self.table_entry_cache.insert(cache_key, None);
                    }
                    return;
                }
            }
        }
        if let Some(view) = host.mirror(index, handle, true) {
            readable(list, u.kind, &view);
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            }
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    ///
    /// `half`: the table descriptors the shader moves sixteen bits a
    /// channel as unsigned integers (`HostShader::half_views`). A table
    /// with a 16-bit float or signed buffer view at one of them is made
    /// afresh as well, with that view in the unsigned format of the same
    /// layout (`descriptor::host::half_view`): the title's own slot keeps
    /// the title's format for the shaders that read it as floats.
    #[cfg(test)]
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        half: &[(u8, u32)],
        compute: bool,
    ) -> Vec<(u8, u32)> {
        self.tables_impl(list, used, indexed, half, compute, false)
    }

    fn tables_impl(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        half: &[(u8, u32)],
        compute: bool,
        paged: bool,
    ) -> Vec<(u8, u32)> {
        let paged_resources;
        let used = if paged {
            // Native resource records distinguish 4-dword buffer descriptors
            // from 8-dword images. The title still supplies host images and
            // samplers, including mixed buffer/image root tables.
            paged_resources = used.iter().copied().filter(|u| {
                let buffer = u.kind == ResourceType::Cbv
                    || (u.dwords == 4 && matches!(u.kind, ResourceType::Srv | ResourceType::Uav));
                if buffer && u.root == RootType::Table {
                    crate::pages::skip_buffer(u.kind == ResourceType::Uav && STORES.get());
                    false
                } else {
                    true
                }
            }).collect::<Vec<_>>();
            &paged_resources[..]
        } else {
            used
        };
        // (A shader that moves halves through a table's views takes the
        // path below: only it shows them in the unsigned twin format.)
        if !paged && table_reuse() && half.is_empty() {
            return self.tables_reused(list, used, indexed, compute);
        }
        if !paged && table_cache() && half.is_empty() {
            return self.tables_cached(list, used, indexed, compute);
        }
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        let mut fresh: Vec<u8> = used
            .iter()
            .filter(tables)
            .filter(|u| u.kind == ResourceType::Cbv)
            .map(|u| u.slot)
            .collect();
        // The view shown in place of the title's at dword `at` of the table
        // in root parameter `slot`, if the shader moves halves there and
        // the title's view is a 16-bit float or signed buffer view.
        let halved = |state: &Self, slot: u8, at: u32| -> Option<View> {
            if !half.contains(&(slot, at)) {
                return None;
            }
            let Some(&Root::Table(table)) = state.roots_ref(compute).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::host::half_view(&crate::descriptor::view(table + u64::from(at) * 4)?)
        };
        for &(slot, at) in half {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let Some(view) = crate::descriptor::view(table + u64::from(at) * 4) else {
                continue;
            };
            if crate::descriptor::host::half_view(&view).is_some() {
                if !fresh.contains(&slot) {
                    fresh.push(slot);
                }
            } else if let Some(format) = crate::descriptor::host::half_inexact(&view) {
                once!(
                    format,
                    "a shader moves a buffer's 16-bit channels as integers through a view whose values the console converts: they are read and written unconverted"
                );
            }
        }
        // Tables reaching past a host heap smaller than the title's (the
        // host's limit, 1,000,000 views on NVIDIA) are made afresh too: the
        // title's slots there have no host slot of their own.
        for u in used.iter().filter(tables) {
            if fresh.contains(&u.slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            let end = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
                continue;
            };
            if index >= host.count() {
                fresh.push(u.slot);
            }
        }
        fresh.sort_unstable();
        fresh.dedup();
        let nf_started = crate::record_timing::start();
        for u in used.iter().filter(tables) {
            if !fresh.contains(&u.slot) {
                self.table_entry(list, u, compute);
            }
        }
        crate::record_timing::add_since(crate::record_timing::Stage::TablesNonFresh, nf_started);
        let mut made = Vec::new();
        for slot in fresh {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries: Vec<&UsedResource> = used
                .iter()
                .filter(tables)
                .filter(|u| u.slot == slot)
                .collect();
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Vec<u32> = indexed
                .iter()
                .filter(|index| index.table_slot == slot)
                .map(|index| {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                })
                .collect();
            // The descriptors the shader moves halves through are made too,
            // and the table reaches them: they may lie past the range starts
            // the entries give (a range of several views names only its
            // first).
            selected.extend(
                half.iter()
                    .filter(|&&(s, _)| s == slot)
                    .map(|&(_, at)| at / 8),
            );
            selected.sort_unstable();
            selected.dedup();
            let n = entries
                .iter()
                .map(|u| u.table_offset_dwords / 8)
                .chain(selected.last().copied())
                .max()
                .unwrap_or(0)
                + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The table and what its entries hold (record words).
            let hash_started = crate::record_timing::start();
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    unsafe { (at as *const [u32; 3]).read_unaligned() }.hash(&mut h);
                    // (Another table than the same slots made for a shader
                    // that reads them in the title's formats.)
                    half.contains(&(slot, k * 8)).hash(&mut h);
                }
                (table, n, h.finish())
            };
            crate::record_timing::add_since(crate::record_timing::Stage::TablesHash, hash_started);
            if let Some(&first) = self.fresh_tables.get(&key) {
                let hit_started = crate::record_timing::start();
                for u in entries.iter() {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        if u.kind == ResourceType::Cbv {
                            constants_read_again(list, &view);
                        } else {
                            readable(list, u.kind, &view);
                        }
                    }
                }
                for k in selected {
                    if entries.iter().any(|u| u.table_offset_dwords / 8 == k) {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                made.push((slot, first * 32));
                crate::record_timing::add_since(crate::record_timing::Stage::TablesHit, hit_started);
                continue;
            }
            let alloc_started = crate::record_timing::start();
            let Some(first) = host.dynamic(n) else {
                crate::record_timing::add_since(crate::record_timing::Stage::TablesAllocMake, alloc_started);
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(key, first);
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, first, n));
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                let used = entries.iter().find(|u| u.table_offset_dwords / 8 == k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) if !paged => {
                        self.bind_table_constant(
                            list,
                            host,
                            std::ptr::from_ref(heap) as usize,
                            index,
                            address,
                            size,
                            false,
                        );
                    }
                    Some(view) if !paged || !view.is_buffer_view() => {
                        sync_resident_for_view(list, &view);
                        match halved(self, slot, k * 8) {
                            Some(shown) => host.make_at(index, &shown),
                            None => host.make_at(index, &view),
                        }
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            readable(list, kind, &view);
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror(title + k, table + u64::from(k) * 32, true);
                            }
                        }
                    }
                    _ => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            made.push((slot, first * 32));
            crate::record_timing::add_since(crate::record_timing::Stage::TablesAllocMake, alloc_started);
        }
        made
    }

    /// A table's entry the shader reads from the title's own slot
    /// (`VICTORY_TABLE_REUSE=1`): as [`State::table_entry`], with the slot
    /// found made from the record the title has there now without the
    /// heap's made-slots lock. Such entries (11,000 to 20,000 a frame)
    /// took 6 to 9 us each, most of it waiting for that lock, which the
    /// pass over buffer views holds for each slot it makes; the slot is
    /// made from the same record nearly every time. The lock is taken as
    /// before when the record is another (the title rewrote the slot) or
    /// the slot was never made.
    fn table_entry_reused(&mut self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if let Some(view) = host.mirror_known(index, handle, true) {
            readable(list, u.kind, &view);
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            }
        }
    }

    /// [`State::tables`] with tables reused (`VICTORY_TABLE_REUSE=1`).
    ///
    /// What a table made afresh cost each time (7,300 to 15,700 a frame of
    /// the title, 26 to 40 us each over the recording threads): the heap's
    /// lock on dynamic slots; for each of its slots the view looked up, a
    /// host descriptor made, and the host resource it views kept in the
    /// heap's table of kept resources, under a lock the pass over buffer
    /// views takes for each of its slots too (some 500 to 700 ms a frame
    /// of waits on it, and as much again on the made-slots lock the
    /// title's own texture slots were brought up to date under). Within a
    /// list a table was made once only for the same records at the same
    /// address: the title writes its tables to a ring, a new address each
    /// draw.
    ///
    /// Here, within the list:
    /// - a table is found by the records its slots hold (tag, view index,
    ///   generation), wherever the title wrote it: a slot the title
    ///   rewrote has another generation and is never found;
    /// - its slots come from runs of dynamic slots the list holds, taken
    ///   from the heap under its lock once a run ([`SlotChunks`]);
    /// - the host resources its slots view are held by the list until the
    ///   list has run, as the slots are, not in the heap's table;
    /// - the title's own slots, and those of tables not made afresh, are
    ///   found made already without the made-slots lock when the record
    ///   is the one they were made from (`HostHeap::mirror_known`).
    ///
    /// Tables are not shared between lists: a table made afresh holds a
    /// constant buffer, and its slot views the list's own copy of the
    /// constants, made when that list is submitted; another list
    /// submitted later must read the constants as they are then.
    ///
    /// What every draw does stays: each entry the shader reads is brought
    /// up to date for it and put in the state it reads it in.
    fn tables_reused(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        compute: bool,
    ) -> Vec<(u8, u32)> {
        let mut fresh = std::mem::take(&mut self.tables_fresh_scratch);
        fresh.clear();
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        for u in used.iter().filter(tables) {
            if u.kind == ResourceType::Cbv {
                fresh.push(u.slot);
            }
        }
        for u in used.iter().filter(tables) {
            if fresh.contains(&u.slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            let end = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
                continue;
            };
            if index >= host.count() {
                fresh.push(u.slot);
            }
        }
        fresh.sort_unstable();
        fresh.dedup();
        let nf_started = crate::record_timing::start();
        for u in used.iter().filter(tables) {
            if fresh.contains(&u.slot) {
                continue;
            }
            if table_reuse_title() {
                self.table_entry_reused(list, u, compute);
            } else {
                self.table_entry(list, u, compute);
            }
        }
        crate::record_timing::add_since(crate::record_timing::Stage::TablesNonFresh, nf_started);
        let mut made = Vec::new();
        let mut selected = std::mem::take(&mut self.tables_selected_scratch);
        let mut words = std::mem::take(&mut self.tables_words_scratch);
        for &slot in &fresh {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            selected.clear();
            for index in indexed.iter().filter(|index| index.table_slot == slot) {
                let constant = self.user_value(
                    compute,
                    index.constant_slot,
                    RootType::Constants,
                    index.constant_dword,
                );
                // The shader adds i32 byte offsets and shifts by 5.
                selected.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
            }
            selected.sort_unstable();
            selected.dedup();
            let entries = || used.iter().filter(tables).filter(move |u| u.slot == slot);
            let n = entries()
                .map(|u| u.table_offset_dwords / 8)
                .chain(selected.last().copied())
                .max()
                .unwrap_or(0)
                + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            let hash_started = crate::record_timing::start();
            words.clear();
            for k in 0..n {
                let at = table + u64::from(k) * 32;
                // SAFETY: a descriptor slot in title memory.
                words.push(unsafe { (at as *const [u32; 3]).read_unaligned() });
            }
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            let found = self.made_tables.find(heap_ptr, &words);
            crate::record_timing::add_since(crate::record_timing::Stage::TablesHash, hash_started);
            // The title's own slots of this table, at this address.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // What the shader reads of slot `k` of the table, and how: the
            // entries its used-resource list names, and those it picks by
            // index.
            let read_kind = |k: u32, view: &View| {
                entries()
                    .find(|u| u.table_offset_dwords / 8 == k)
                    .map(|u| u.kind)
                    .or_else(|| selected.binary_search(&k).ok().and_then(|_| view_kind(view)))
            };
            if let Some(first) = found {
                let hit_started = crate::record_timing::start();
                // Dynamic slots were filled from the title view at the first
                // miss. The counted round fixes the title slot only, so a
                // reused table would keep the old resource in the list.
                // Rebuild those dynamic slots in place when a read title
                // slot is no longer the view the ahead round published.
                if host.ahead_fix_on()
                    && let Some(title) = title_first
                {
                    let mut stale_rows = Vec::new();
                    for k in 0..n {
                        let named = entries().any(|u| u.table_offset_dwords / 8 == k);
                        if !named && selected.binary_search(&k).is_err() {
                            continue;
                        }
                        let handle = table + u64::from(k) * 32;
                        if host.revalidate_ahead(title + k, handle) {
                            stale_rows.push(k);
                        }
                    }
                    for k in stale_rows {
                        let index = first + k;
                        let handle = table + u64::from(k) * 32;
                        match crate::descriptor::view(handle) {
                            Some(View::Constant(address, size)) => {
                                self.bind_table_constant(
                                    list, host, heap_ptr, index, address, size, true,
                                );
                            }
                            Some(view) => {
                                if let Some(resource) = host.make_held(index, &view) {
                                    self.held.entry(resource.as_raw() as usize).or_insert(resource);
                                }
                            }
                            None => host.make_null_held(index),
                        }
                    }
                }
                for k in 0..n {
                    let named = entries().any(|u| u.table_offset_dwords / 8 == k);
                    if !named && selected.binary_search(&k).is_err() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    let Some(view) = crate::descriptor::view(handle) else {
                        continue;
                    };
                    // Constants: the list's copy, made at submission, or the
                    // title's bytes in place.
                    if matches!(view, View::Constant(..)) {
                        constants_read_again(list, &view);
                        continue;
                    }
                    let Some(kind) = read_kind(k, &view) else {
                        continue;
                    };
                    readable(list, kind, &view);
                    if let Some(title) = title_first
                        && crate::descriptor::host::is_texture_view(&view)
                    {
                        host.texture_slot_tabled(title + k, true);
                        host.mirror_known(title + k, handle, true);
                    }
                }
                made.push((slot, first * 32));
                crate::record_timing::add_since(crate::record_timing::Stage::TablesHit, hit_started);
                continue;
            }
            let alloc_started = crate::record_timing::start();
            let taking = crate::record_timing::Scope::begin(crate::record_timing::Stage::TablesTake);
            let taken = self.slot_chunks.take(heap_ptr, n, host.dynamic_roomy(), |count| host.dynamic(count));
            drop(taking);
            let Some((first, run)) = taken else {
                crate::record_timing::add_since(crate::record_timing::Stage::TablesAllocMake, alloc_started);
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            if let Some((at, count)) = run {
                self.dynamic.push((heap_ptr, at, count));
            }
            self.made_tables.insert(heap_ptr, &words, first);
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                let handle = table + u64::from(k) * 32;
                match crate::descriptor::view(handle) {
                    Some(View::Constant(address, size)) => {
                        let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::TablesConstant);
                        self.bind_table_constant(list, host, heap_ptr, index, address, size, true);
                    }
                    Some(view) => {
                        {
                            let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::TablesResident);
                            sync_resident_for_view(list, &view);
                        }
                        {
                            let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::TablesMake);
                            if let Some(resource) = host.make_held(index, &view) {
                                self.held.entry(resource.as_raw() as usize).or_insert(resource);
                            }
                        }
                        let kind = read_kind(k, &view);
                        if let Some(kind) = kind {
                            let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::TablesReadable);
                            readable(list, kind, &view);
                        }
                        let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::TablesTitleSlot);
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            if kind.is_none() {
                                host.texture_slot_tabled(title + k, false);
                            } else {
                                host.texture_slot_tabled(title + k, true);
                                host.mirror_known(title + k, handle, true);
                            }
                        }
                    }
                    None => {
                        host.make_null_held(index);
                        if entries().any(|u| u.table_offset_dwords / 8 == k) {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            made.push((slot, first * 32));
            crate::record_timing::add_since(crate::record_timing::Stage::TablesAllocMake, alloc_started);
        }
        self.tables_fresh_scratch = fresh;
        self.tables_selected_scratch = selected;
        self.tables_words_scratch = words;
        made
    }

    /// Binds one table constant-buffer slot: under `VICTORY_PORT_CBV=1`
    /// (`port_cbv`), title memory in place is made a raw SRV with nothing
    /// copied; otherwise (or if unaligned / out of place) it is copied to
    /// scratch (or bound via port 1 when 256-byte aligned).
    #[allow(clippy::too_many_arguments)]
    fn bind_table_constant(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_ptr: usize,
        index: u32,
        address: u64,
        size: u32,
        held: bool,
    ) {
        if crate::port_cbv::on() {
            if crate::port_cbv::in_place_on() {
                match crate::shadow::find(address, u64::from(size)).filter(|s| s.in_place()) {
                    Some(shadow) => {
                        let kept = if held {
                            host.constant_raw_held(index, &shadow.buffer, shadow.gpu(address), size)
                        } else {
                            host.constant_raw_at(index, &shadow.buffer, shadow.gpu(address), size)
                                .then(|| shadow.buffer.clone())
                        };
                        if let Some(res) = kept {
                            if held {
                                self.held.entry(res.as_raw() as usize).or_insert(res);
                            }
                            list.shadow_buffer_state(&shadow, crate::host::BUFFER_READ);
                            crate::port_cbv::in_place(size);
                            return;
                        }
                        crate::port_cbv::copied(false);
                    }
                    None => crate::port_cbv::copied(true),
                }
            }
            let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
                host.make_null_raw(index, held);
                return;
            };
            list.defer_constants(
                to,
                address as *const u8,
                size as usize,
                heap_ptr,
                index,
                held,
                Some(buffer.clone()),
                gpu,
                size,
            );
            if let Some(res) = host.constant_at_mode(index, Some(&buffer), gpu, size, held)
                && held
            {
                self.held.entry(res.as_raw() as usize).or_insert(res);
            }
            return;
        }
        if let Some(gpu) = constants_at_title(list, address, size) {
            let _ = host.constant_at_mode(index, None, gpu, size, held);
            return;
        }
        let Some((gpu, to)) = list.scratch(u64::from(size)) else {
            if held {
                host.make_null_held(index);
            } else {
                host.make_null(index);
            }
            return;
        };
        list.defer_constants(
            to,
            address as *const u8,
            size as usize,
            heap_ptr,
            index,
            held,
            None,
            gpu,
            size,
        );
        let _ = host.constant_at_mode(index, None, gpu, size, held);
    }

    fn tables_cached(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        compute: bool,
    ) -> Vec<(u8, u32)> {
        let mut fresh = std::mem::take(&mut self.tables_fresh_scratch);
        fresh.clear();
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        for u in used.iter().filter(tables) {
            if u.kind == ResourceType::Cbv {
                fresh.push(u.slot);
            }
        }
        for u in used.iter().filter(tables) {
            if fresh.contains(&u.slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            let end = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
                continue;
            };
            if index >= host.count() {
                fresh.push(u.slot);
            }
        }
        fresh.sort_unstable();
        fresh.dedup();
        let nf_started = crate::record_timing::start();
        for u in used.iter().filter(tables) {
            if !fresh.contains(&u.slot) {
                self.table_entry(list, u, compute);
            }
        }
        crate::record_timing::add_since(crate::record_timing::Stage::TablesNonFresh, nf_started);
        let mut made = Vec::new();
        let mut selected = std::mem::take(&mut self.tables_selected_scratch);
        let mut words = std::mem::take(&mut self.tables_words_scratch);
        let stores = STORES.get();
        for &slot in &fresh {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            selected.clear();
            for index in indexed.iter().filter(|index| index.table_slot == slot) {
                let constant = self.user_value(
                    compute,
                    index.constant_slot,
                    RootType::Constants,
                    index.constant_dword,
                );
                selected.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
            }
            selected.sort_unstable();
            selected.dedup();
            let mut max_idx = selected.last().copied().unwrap_or(0);
            for u in used.iter().filter(tables).filter(|u| u.slot == slot) {
                max_idx = max_idx.max(u.table_offset_dwords / 8);
            }
            let n = max_idx + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            let hash_started = crate::record_timing::start();
            words.clear();
            words.reserve(n as usize);
            for k in 0..n {
                let at = table + u64::from(k) * 32;
                // SAFETY: a descriptor slot in title memory.
                words.push(unsafe { (at as *const [u32; 3]).read_unaligned() });
            }
            let words_hash = fast_hash_words(&words);
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            crate::record_timing::add_since(crate::record_timing::Stage::TablesHash, hash_started);

            if let Some((first, has_tex)) = self
                .fresh_table_slots
                .get(&(heap_ptr, n, words_hash))
                .and_then(|bucket| bucket.iter().find(|(w, _, _)| w.as_slice() == words.as_slice()))
                .map(|(_, first, tex_offsets)| (*first, !tex_offsets.is_empty()))
            {
                let hit_started = crate::record_timing::start();
                let read_key = (
                    first,
                    used.as_ptr() as usize,
                    fast_hash_selected(slot, &selected),
                    stores,
                );
                if let Some(readables) = self.fresh_table_readables.get_mut(&read_key) {
                    for r in readables.iter_mut() {
                        apply_resolved_readable(list, r, list.copy_gen());
                    }
                } else {
                    let mut readables = Vec::new();
                    for u in used
                        .iter()
                        .filter(tables)
                        .filter(|u| u.slot == slot && u.kind != ResourceType::Cbv)
                    {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        if let Some(view) = crate::descriptor::view(handle) {
                            let mut r = resolve_readable(u.kind, &view, stores);
                            apply_resolved_readable(list, &mut r, list.copy_gen());
                            readables.push(r);
                        }
                    }
                    for &k in &selected {
                        if used
                            .iter()
                            .filter(tables)
                            .any(|u| u.slot == slot && u.table_offset_dwords / 8 == k)
                        {
                            continue;
                        }
                        let handle = table + u64::from(k) * 32;
                        if let Some(view) = crate::descriptor::view(handle)
                            && let Some(kind) = view_kind(&view)
                        {
                            let mut r = resolve_readable(kind, &view, stores);
                            apply_resolved_readable(list, &mut r, list.copy_gen());
                            readables.push(r);
                        }
                    }
                    self.fresh_table_readables.insert(read_key, readables);
                }
                if has_tex
                    && let Some(title) = heap.index(table).filter(|tf| tf + n <= host.count())
                    && let Some((_, _, tex_offsets)) = self
                        .fresh_table_slots
                        .get(&(heap_ptr, n, words_hash))
                        .and_then(|bucket| bucket.iter().find(|(_, f, _)| *f == first))
                {
                    for &k in tex_offsets {
                        let used_k = used
                            .iter()
                            .filter(tables)
                            .any(|u| u.slot == slot && u.table_offset_dwords / 8 == k)
                            || selected.binary_search(&k).is_ok();
                        if used_k && self.tabled_marked.insert((heap_ptr, title + k)) {
                            host.texture_slot_tabled(title + k, true);
                            host.mirror(title + k, table + u64::from(k) * 32, true);
                        }
                    }
                }
                made.push((slot, first * 32));
                crate::record_timing::add_since(crate::record_timing::Stage::TablesHit, hit_started);
                continue;
            }

            let alloc_started = crate::record_timing::start();
            let Some(first) = host.dynamic(n) else {
                crate::record_timing::add_since(crate::record_timing::Stage::TablesAllocMake, alloc_started);
                made.push((slot, u32::MAX));
                continue;
            };
            self.dynamic.push((heap_ptr, first, n));
            let title_first = heap.index(table).filter(|tf| tf + n <= host.count());
            let mut tex_offsets = Vec::new();
            let mut readables = Vec::new();
            for k in 0..n {
                let index = first + k;
                let entry_u = used
                    .iter()
                    .filter(tables)
                    .find(|u| u.slot == slot && u.table_offset_dwords / 8 == k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) => {
                        self.bind_table_constant(
                            list,
                            host,
                            std::ptr::from_ref(heap) as usize,
                            index,
                            address,
                            size,
                            false,
                        );
                    }
                    Some(view) => {
                        sync_resident_for_view(list, &view);
                        host.make_at(index, &view);
                        let kind = entry_u.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            let mut r = resolve_readable(kind, &view, stores);
                            apply_resolved_readable(list, &mut r, list.copy_gen());
                            if entry_u.is_some_and(|u| u.kind != ResourceType::Cbv)
                                || selected.binary_search(&k).is_ok()
                            {
                                readables.push(r);
                            }
                        }
                        if crate::descriptor::host::is_texture_view(&view) {
                            tex_offsets.push(k);
                            if let Some(title) = title_first {
                                if kind.is_some() {
                                    self.tabled_marked.insert((heap_ptr, title + k));
                                }
                                host.texture_slot_tabled(title + k, kind.is_some());
                                if kind.is_some() {
                                    host.mirror(title + k, table + u64::from(k) * 32, true);
                                }
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if entry_u.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            self.fresh_table_slots
                .entry((heap_ptr, n, words_hash))
                .or_default()
                .push((words.clone(), first, tex_offsets));
            let read_key = (
                first,
                used.as_ptr() as usize,
                fast_hash_selected(slot, &selected),
                stores,
            );
            self.fresh_table_readables.insert(read_key, readables);
            made.push((slot, first * 32));
            crate::record_timing::add_since(crate::record_timing::Stage::TablesAllocMake, alloc_started);
        }
        self.tables_fresh_scratch = fresh;
        self.tables_selected_scratch = selected;
        self.tables_words_scratch = words;
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let ready = self.prepare_reason(list, false, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let drop_reason = match ready {
            Err(reason) => Some(reason),
            Ok(()) if rects && !self.rectangles(list, vertices, first) => Some(DropReason::Other),
            Ok(()) => None,
        };
        if drop_reason.is_none() {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            let host_p = crate::pipeline::host_pipeline(self.pipeline as This);
            if let Some(p) = host_p {
                list.begin_pass(&p.tag);
            }
            // SAFETY: an open list with everything set.
            list.profile_command(
                Command::Draw,
                host_p.map(|p| &p.tag),
                self.profile_targets.as_ref(),
                || unsafe {
                    list.list
                        .DrawInstanced(count, instances, from, first_instance)
                },
            );
            self.drew(host_p);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(reason) = drop_reason {
            record_drop(reason);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&mut self) -> bool {
        self.resolve_pipeline().is_some_and(|(p, _)| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, count: u32, first: u32) -> bool {
        let Some((p, _)) = self.resolve_pipeline() else {
            return false;
        };
        let p = unsafe { &*std::ptr::from_ref(p) };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading(from, n * 3 * stride);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(from as *const u8, n * 3 * stride),
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
            self.host_vb_mask = 0;
            self.host_vb_count = 0;
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let drop_reason = if lost {
            Some(if self.pipeline_skipped() {
                DropReason::Skipped
            } else if self.resolve_pipeline().is_none() {
                crate::pipeline::missing_reason(self.pipeline as This)
            } else {
                DropReason::Other
            })
        } else {
            self.prepare_reason(list, true, false).err()
        };
        if drop_reason.is_none() {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            let host_p = crate::pipeline::host_pipeline(self.pipeline as This);
            if let Some(p) = host_p {
                list.begin_pass(&p.tag);
            }
            // SAFETY: an open list with everything set.
            list.profile_command(
                Command::DrawIndexed,
                host_p.map(|p| &p.tag),
                self.profile_targets.as_ref(),
                || unsafe {
                    list.list
                        .DrawIndexedInstanced(indices, instances, first, base, first_instance)
                },
            );
            self.drew(host_p);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(reason) = drop_reason {
            record_drop(reason);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// A dispatch was recorded: any open batch must end before subsequent
    /// indirect executions (or wait for a barrier/sync under mode 2).
    fn dispatched(&mut self, p: &crate::pipeline::host::HostPipeline) {
        let may_write = !batch_read_only() || p.stages.iter().any(|stage| stage.translated().stores);
        self.dispatched_with(batches(), may_write);
    }

    fn dispatched_with(&mut self, mode: u8, may_write: bool) {
        if may_write {
            self.buffers_written_with(mode);
        }
    }

    fn buffers_written_with(&mut self, mode: u8) {
        match &mut self.batch {
            Some(batch) if mode == 2 => batch.wrote = true,
            batch => *batch = None,
        }
    }

    /// A draw with pipeline `p` was recorded: close the open batch if its
    /// shaders can store to buffers or the pipeline is unknown.
    fn drew(&mut self, p: Option<&crate::pipeline::host::HostPipeline>) {
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.batch = None;
        }
    }

    /// The title ordered earlier shader writes before subsequent work (barrier
    /// or pipeline sync).
    pub(crate) fn synced(&mut self) {
        self.synced_with(batch_read_only());
    }

    fn synced_with(&mut self, keep_read_only: bool) {
        match &mut self.batch {
            Some(batch) if batch.wrote => self.batch = None,
            Some(batch) if keep_read_only => batch.passed_sync = true,
            _ => {}
        }
    }

    /// Places a single-record indirect execution in the open batch or opens a
    /// new batch pass on `list` (`parts`: a dispatch in parts, whose
    /// slot holds both, [`parts_batch`]).
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
        parts: bool,
    ) -> Option<(ID3D12Resource, u64)> {
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        if kind != DISPATCH {
            self.synced();
        }
        let args_card = args.card_resource();
        let args_buf = args_card.as_ref().unwrap_or(&args.buffer);
        let (id, offset) = (args.id(), args.offset(arguments));
        crate::indirect::batch::valid_offset(offset, kind)?;
        let place = |t: &mut crate::indirect::batch::Table| {
            if parts { t.place_parts(id, offset) } else { t.place(id, offset, kind) }
        };
        if self
            .batch
            .as_ref()
            .is_some_and(|b| !batch_still_open(batches(), b.passed_sync, b.writes, list.writes_so_far()))
        {
            self.batch = None;
        }
        if let Some(b) = &mut self.batch
            && let Some(at) = place(&mut b.table)
        {
            return Some((b.scratch.clone(), at));
        }
        self.batch = None;
        let (mut table, scratch) =
            crate::indirect::open_batch(list, (id, args_buf), &argument_copies(args))?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.invalidate_root_params(true);
        let at = place(&mut table)?;
        self.batch = Some(Batch {
            table,
            scratch: scratch.clone(),
            wrote: false,
            writes: list.writes_so_far(),
            passed_sync: false,
        });
        Some((scratch, at))
    }
    /// Enforces per-execution ordering for indirect arguments or count sitting
    /// in title memory read in place, returning `(ordered, alone)`.
    fn apply_in_place_order(&mut self, in_place: bool, order: bool, alone_flag: bool) -> (bool, bool) {
        let ordered = in_place && order;
        let alone = ordered && alone_flag;
        if ordered {
            if alone || self.batch.as_ref().is_some_and(|b| b.wrote) {
                self.batch = None;
            }
            self.window = None;
        }
        (ordered, alone)
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        let pipe_started = crate::record_timing::start();
        #[cfg(windows)]
        if self.pipeline_skipped() {
            crate::record_timing::add_since(crate::record_timing::Stage::PipelineLookup, pipe_started);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some((p, is_builder)) = self.resolve_pipeline() else {
            crate::record_timing::add_since(crate::record_timing::Stage::PipelineLookup, pipe_started);
            if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
                return false;
            }
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        let p = unsafe { &*std::ptr::from_ref(p) };
        if is_builder && !crate::pipeline::builder_runs() {
            crate::record_timing::add_since(crate::record_timing::Stage::PipelineLookup, pipe_started);
            return false;
        }
        crate::record_timing::add_since(crate::record_timing::Stage::PipelineLookup, pipe_started);
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let ind_started = crate::record_timing::start();
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            crate::record_timing::add_since(crate::record_timing::Stage::IndirectBound, ind_started);
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    crate::record_timing::add_since(crate::record_timing::Stage::IndirectBound, ind_started);
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            crate::record_timing::add_since(crate::record_timing::Stage::IndirectBound, ind_started);
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            crate::record_timing::add_since(crate::record_timing::Stage::IndirectBound, ind_started);
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // Renderer port 1: arguments (or their count) in title memory read in
        // place ([`in_place_order`]): clamped alone, right before execution,
        // rather than ahead in an earlier batch or window.
        let in_place = args.in_place() || counter.as_ref().is_some_and(|(s, _)| s.in_place());
        if in_place {
            in_place_indirect(arguments, kind);
        }
        let (ordered, alone) = self.apply_in_place_order(in_place, in_place_order(), in_place_alone());
        list.shadow_buffer_state(&args, crate::host::BUFFER_READ);
        // The title's own passes wrote these arguments just before, through
        // views of the same memory our state tracking cannot all name (the
        // title's barriers on them come through as narrower ones, or not
        // at all): the clamp waits for every shader write before it. Read
        // while those passes still ran, rows of the picture lost their draws.
        // Every time: skipped when no title call came since the last wait
        // (`wait_all_needed`), the stripes came back (kl103).
        if ordered {
            crate::barriers::add(crate::barriers::N::GroupAll, 1);
            let barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            };
            if crate::host::card_clock::order_on() {
                list.clock_span(crate::host::card_clock::Kind::IndirectOrder, || unsafe {
                    list.list.ResourceBarrier(&[barrier]);
                });
                list.clear_uav_write_keys(&[], true);
            } else if crate::host::card_clock::profile_on() {
                list.profile_operation(Command::GlobalUavBarrier, || unsafe {
                    list.list.ResourceBarrier(&[barrier]);
                });
                list.clear_uav_write_keys(&[], true);
            } else {
                // SAFETY: an open list; a global UAV barrier.
                unsafe { list.barriers(&[barrier]) };
            }
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let args_card = args.card_resource();
        let args_buf = args_card.as_ref().unwrap_or(&args.buffer);
        let offset = args.offset(arguments);
        // A dispatch that may have more groups than the host runs in one
        // dimension, by a program that takes the number of its first group.
        let parts = if kind == DISPATCH && max == 1 && count.is_none() {
            group_base(p).zip(host_signature(DISPATCH, crate::indirect::PART_BYTES as u32))
        } else {
            None
        };
        let batch = if batchable(alone, batches(), parts.is_some(), parts_batch(), max, count.is_some()) {
            args.refresh(list, arguments, len);
            self.batched(list, &args, arguments, kind, parts.is_some())
        } else {
            None
        };
        let from_batch = batch.is_some();
        if !from_batch && batch_read_only() {
            // A separate clamp can spend the same list budget. Keep any
            // later job out of the preceding batch, ahead of that clamp.
            self.batch = None;
        }
        if from_batch {
            self.window = None;
            if parts.is_some() {
                crate::indirect::record_parts(true);
            }
        }
        let windowed = windows()
            && !ordered
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base));
        let (bounded, at) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_card = counter.as_ref().and_then(|(s, _)| s.card_resource());
                let count_arg = counter.as_ref().map(|(s, at)| {
                    (count_card.as_ref().unwrap_or(&s.buffer), s.offset(*at))
                });
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if parts.is_some() {
                    crate::indirect::bound_split(list, (args_buf, offset))
                } else if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (args_buf, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (args_buf, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    crate::record_timing::add_since(crate::record_timing::Stage::IndirectBound, ind_started);
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.invalidate_root_params(true);
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        crate::record_timing::add_since(crate::record_timing::Stage::IndirectBound, ind_started);
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            if !from_batch {
                crate::indirect::done(list, &bounded);
            }
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // The count is read from the title's host copy, after the command's
        // own binding (a copy that command writes stays writable).
        if let Some((s, _)) = &counter {
            list.shadow_buffer_state(s, crate::host::BUFFER_READ);
        }
        list.begin_pass(&p.tag);
        let count_held = counter.as_ref().and_then(|(s, _)| s.card_resource());
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            if let Some(((param, dword), signature)) = &parts {
                for part in 0..crate::indirect::SPLIT {
                    list.list.SetComputeRoot32BitConstant(*param, part * crate::indirect::PART, *dword);
                    let at = at + u64::from(part) * crate::indirect::PART_BYTES;
                    list.profile_command(Command::DispatchIndirect, Some(&p.tag), None, || {
                        list.list
                            .ExecuteIndirect(signature, 1, &bounded, at, None, 0);
                    });
                }
                list.list.SetComputeRoot32BitConstant(*param, 0, *dword);
                self.invalidate_root_param(true, *param);
            } else {
                let (command, targets) = match kind {
                    DRAW => (Command::DrawIndirect, self.profile_targets.as_ref()),
                    INDEXED => (Command::DrawIndexedIndirect, self.profile_targets.as_ref()),
                    MESH => (Command::MeshIndirect, self.profile_targets.as_ref()),
                    _ => (Command::DispatchIndirect, None),
                };
                list.profile_command(command, Some(&p.tag), targets, || {
                    list.list.ExecuteIndirect(
                        &signature,
                        max,
                        &bounded,
                        at,
                        counter.as_ref().map(|(s, _)| count_held.as_ref().unwrap_or(&s.buffer)),
                        counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                    )
                });
            }
        };
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if !from_batch {
            crate::indirect::done(list, &bounded);
        }
        if kind == DISPATCH {
            self.dispatched(p);
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
                && self.ambient(list, p)
            {
                self.forget_host();
            }
        } else {
            self.drew(Some(p));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

fn compute_word(p: &crate::pipeline::host::HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage
        .translated()
        .host
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

/// Where a compute pipeline's program takes the number of its first thread
/// group (`victory_shader::emit::USER_GROUP_BASE`): the root parameter of
/// its user data and the dword in it.
fn group_base(p: &crate::pipeline::host::HostPipeline) -> Option<(u32, u32)> {
    compute_word(p, victory_shader::emit::USER_GROUP_BASE)
}

fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

fn known_sampled_texture(view: &View) -> Option<This> {
    match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            crate::resource::placed_known(address, resource)
        }
        View::Shader(resource, _) => Some(*resource as This),
        _ => None,
    }
}

/// A different slot may already keep the texture this view needs. Reuse
/// that copy at the card's limit if the view does not need more levels.
fn texture_can_reuse_copy(view: &View) -> bool {
    match view {
        View::Placed(false, _, desc) => {
            let first = crate::resource::first_mip(desc);
            known_sampled_texture(view).is_some_and(|tex| {
                crate::resource::host_id(tex).is_some() && first >= crate::resource::host_first_level(tex)
            })
        }
        View::Shader(resource, _) => {
            let resource = *resource as This;
            !crate::resource::title_fills(resource) || crate::resource::host_id(resource).is_some()
        }
        _ => false,
    }
}

fn sync_resident_for_resource(list: &HostList, resource: This, allow_grow: bool) -> bool {
    if !crate::levels::on() || resource.is_null() {
        return false;
    }
    match crate::resource::sync_resident_levels(resource, allow_grow) {
        crate::resource::ResidentSync::Unchanged => false,
        crate::resource::ResidentSync::DeferredGrowth => true,
        crate::resource::ResidentSync::Swapped {
            new_host,
            old_host,
            old_raw,
        } => {
            if new_host.growth {
                crate::texture::upload_copy(list, resource, &new_host);
                return false;
            }
            if crate::levels::copy_capture() {
                crate::texture::upload_copy(list, resource, &new_host);
            } else {
                crate::texture::upload(list, resource, &new_host.texture);
            }
            crate::descriptor::host::swap_texture_views(old_raw);
            crate::host::retire(old_host);
            false
        }
        crate::resource::ResidentSync::Dropped { old_host, old_raw } => {
            let targets = std::collections::HashSet::from([old_raw]);
            crate::descriptor::host::unmake_pinned(&targets);
            crate::host::retire(old_host);
            false
        }
    }
}

fn sync_resident_for_view(list: &HostList, view: &View) {
    if !crate::levels::on() {
        return;
    }
    let resource = match view {
        View::Shader(r, _) => *r as This,
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let Some(tex) = crate::resource::placed_known(address, resource) else {
                return;
            };
            tex
        }
        _ => return,
    };
    if crate::resource::needs_resident_sync(resource) {
        sync_resident_for_resource(list, resource, crate::resource::room_lately());
    }
}

/// Renderer port 1 (`crate::port::constants_in_place`,
/// `VICTORY_PORT_CONSTANTS=1`): the host GPU address of the constants at
/// `address` (`size` bytes) where the title has them, when that memory is in
/// place and a constant buffer view can be made there (256-byte aligned, the
/// view rounded up still inside the buffer). The list holds the buffer and
/// reads it in the read state. `None`: a copy at submission, as before.
///
/// The console's card reads a table's constants where the title wrote them
/// when the draw runs; a copy taken at submission is a step of ours. The
/// title reuses that memory only once its fences say the card is done.
fn constants_at_title(list: &HostList, address: u64, size: u32) -> Option<u64> {
    if !crate::port::constants_in_place() || size == 0 {
        return None;
    }
    let shadow = crate::shadow::find(address, u64::from(size))?;
    if !shadow.in_place() {
        return None;
    }
    let gpu = shadow.gpu(address);
    let (start, len) = shadow.span();
    // A buffer in place reaches to the 64 KiB page after its last byte.
    let room = (start + len).next_multiple_of(1 << 16).saturating_sub(address);
    if gpu % 256 != 0 || u64::from(size).next_multiple_of(256) > room || shadow.left(address) < u64::from(size) {
        return None;
    }
    // Nothing to bring up to date; the list holds the buffer (and so its
    // heap) with its state.
    list.shadow_buffer_state(&shadow, crate::host::BUFFER_READ);
    crate::port::bound();
    Some(gpu)
}

/// For a table found made earlier on the list: constants in place
/// ([`constants_at_title`] or renderer port 5) are read in the read state
/// again (a shader may have written their buffer since).
fn constants_read_again(list: &HostList, view: &View) {
    if !crate::port::constants_in_place() && !crate::port_cbv::in_place_on() {
        return;
    }
    if let View::Constant(address, size) = *view
        && let Some(shadow) = crate::shadow::find(address, u64::from(size))
        && shadow.in_place()
    {
        list.shadow_buffer_state(&shadow, crate::host::BUFFER_READ);
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        list.shadow_buffer_state(
            &shadow,
            if kind == ResourceType::Uav {
                crate::host::BUFFER_WRITE
            } else {
                crate::host::BUFFER_READ
            },
        );
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let ptr = *resource as This;
            let (aliased, alias_copy) = crate::texture::alias_current(list, ptr);
            let capture = crate::levels::copy_capture() || crate::resource::held_only();
            let copy = alias_copy.or_else(|| capture.then(|| crate::resource::host_copy(ptr)).flatten());
            if !aliased {
                let t = if let Some(copy) = &copy {
                    Some(&copy.texture)
                } else if capture {
                    None
                } else {
                    crate::resource::host_resource(ptr)
                };
                if let Some(t) = t
                    && crate::texture::title_written(t)
                {
                    match &copy {
                        Some(c) => crate::texture::upload_copy(list, ptr, c),
                        None => crate::texture::upload(list, ptr, t),
                    }
                }
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(ptr, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            match &copy {
                Some(c) => crate::list::ensure_state_copy(list, ptr, c, state),
                None => crate::list::ensure_state(list, ptr, state),
            }
            #[cfg(feature = "diagnostics")]
            if let Some(t) = crate::resource::host_resource(ptr) {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Read by the title's CPU code: copied back into title memory.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

fn resolve_readable(kind: ResourceType, view: &View, stores: bool) -> ResolvedReadable {
    let is_texture = crate::descriptor::host::is_texture_view(view);
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    let buffer = crate::descriptor::host::buffer_copy(view).map(|(shadow, address, len)| {
        let is_uav = kind == ResourceType::Uav;
        let writes = is_uav && (stores || !write_skip());
        (shadow, address, len, is_uav, writes)
    });
    let (tex_srv, tex_uav) = match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            let r = *resource as This;
            let alias_source = if crate::texture::outline_fix() {
                None
            } else {
                crate::resource::alias_of(r).map(|s| s as usize)
            };
            let host_res = crate::resource::host_resource(r).cloned();
            (Some((*resource, host_res, alias_source)), None)
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => (None, Some(*resource)),
        _ => (None, None),
    };
    ResolvedReadable {
        buffer,
        tex_srv,
        tex_uav,
        is_texture,
        // A newly resolved view has not refreshed any command list. A
        // fresh host list's generation can be zero, even when its shadow
        // contains bytes from before a paged submission.
        last_copy_gen: if crate::pages::enabled() { u64::MAX } else { 0 },
    }
}

fn apply_resolved_readable(list: &HostList, r: &mut ResolvedReadable, copy_gen: u64) {
    const UNORDERED_ACCESS: u32 = 0x8;
    if let Some((ref shadow, address, len, is_uav, writes)) = r.buffer {
        if r.last_copy_gen != copy_gen {
            shadow.refresh(list, address, len);
            r.last_copy_gen = list.copy_gen();
        }
        list.shadow_buffer_state(
            shadow,
            if is_uav {
                crate::host::BUFFER_WRITE
            } else {
                crate::host::BUFFER_READ
            },
        );
        if is_uav {
            if writes {
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    if let Some((resource, ref host_res, alias_source)) = r.tex_srv {
        let ptr = resource as This;
        let (aliased, alias_copy) = if crate::texture::outline_fix() {
            crate::texture::alias_current(list, ptr)
        } else {
            (alias_source.is_some_and(|source| crate::texture::alias(list, ptr, source as This)), None)
        };
        let copy = alias_copy.or_else(|| {
            if crate::resource::held_only() || (crate::levels::on() && crate::levels::copy_capture()) {
                crate::resource::host_copy(ptr)
            } else {
                None
            }
        });
        if !aliased {
            let current = if let Some(c) = &copy {
                Some(&c.texture)
            } else if crate::levels::on() {
                crate::resource::host_resource(ptr)
            } else {
                host_res.as_ref()
            };
            if let Some(t) = current
                && crate::texture::title_written(t)
            {
                match &copy {
                    Some(c) => crate::texture::upload_copy(list, ptr, c),
                    None => crate::texture::upload(list, ptr, t),
                }
            }
        }
        list.twin_use(ptr, false, false);
        let (tested, _) = TESTED_DEPTH.get();
        let state = if tested != 0 && tested == resource {
            TESTED_DEPTH.set((tested, true));
            DEPTH_READ | SHADER_RESOURCE
        } else {
            SHADER_RESOURCE
        };
        match &copy {
            Some(c) => crate::list::ensure_state_copy(list, ptr, c, state),
            None => crate::list::ensure_state(list, ptr, state),
        }
    }
    if let Some(resource) = r.tex_uav {
        let ptr = resource as This;
        #[cfg(feature = "diagnostics")]
        crate::capture::note_target(ptr);
        list.texture_written(ptr);
        if !list.twin_use(ptr, true, true) {
            crate::list::ensure_state(list, ptr, UNORDERED_ACCESS);
        }
    }
}

#[cfg(test)]
pub(crate) fn cached_texture_read(placed: This) -> impl FnMut(&HostList) {
    let mut cached = resolve_readable(ResourceType::Srv, &View::Shader(placed as usize, None), false);
    move |list| apply_resolved_readable(list, &mut cached, list.copy_gen())
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

#[cfg(test)]
mod draw_state_cache_tests {
    use super::*;

    #[test]
    fn draw_state_cache_switch_defaults_off() {
        assert!(!draw_state_cache_from(None));
        assert!(!draw_state_cache_from(Some("0")));
        assert!(draw_state_cache_from(Some("1")));
    }

    #[test]
    fn root_bind_cache_switch_defaults_off() {
        assert!(!root_bind_cache_from(None));
        assert!(!root_bind_cache_from(Some("0")));
        assert!(root_bind_cache_from(Some("1")));
        assert!(root_bind_cache_from(Some(" 1 ")));
    }

    #[test]
    fn bound_root_params_dedup_and_invalidate_on_reset_or_root_change() {
        let mut s = State::default();
        s.root_cache_override = Some(true);
        assert!(s.need_set_root_constants(false, 0, &[1, 2, 3]));
        assert!(!s.need_set_root_constants(false, 0, &[1, 2, 3]));
        assert!(s.need_set_root_constants(false, 0, &[1, 2, 4]));
        assert!(s.need_set_root_param(false, 1, BoundRoot::Srv(0x1000)));
        assert!(!s.need_set_root_param(false, 1, BoundRoot::Srv(0x1000)));
        // Compute params are independent from graphics params.
        assert!(s.need_set_root_param(true, 1, BoundRoot::Srv(0x1000)));
        // Invalidating graphics param 1 forces rebind on graphics only.
        s.invalidate_root_param(false, 1);
        assert!(s.need_set_root_param(false, 1, BoundRoot::Srv(0x1000)));
        assert!(!s.need_set_root_param(true, 1, BoundRoot::Srv(0x1000)));
        // `forget_host` clears both graphics and compute bindings.
        s.forget_host();
        assert!(s.need_set_root_constants(false, 0, &[1, 2, 4]));
        assert!(s.need_set_root_param(true, 1, BoundRoot::Srv(0x1000)));
        // Disabled cache always binds.
        s.root_cache_override = Some(false);
        assert!(s.need_set_root_constants(false, 0, &[1, 2, 4]));
        assert!(s.need_set_root_param(true, 1, BoundRoot::Srv(0x1000)));
    }

    #[test]
    fn warp_root_bind_cache_dedups_and_invalidates_around_host_passes() {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        use windows::core::{Interface, s};

        let Some(device) = crate::inplace::tests::warp() else {
            return;
        };
        let cs_source = r#"
            #define RS "RootConstants(num32BitConstants=2, b0), UAV(u0)"
            cbuffer Args : register(b0) { uint idx; uint val; };
            RWByteAddressBuffer dst : register(u0);
            [RootSignature(RS)]
            [numthreads(1, 1, 1)]
            void main() {
                dst.Store(idx * 4, val);
            }
        "#;
        let other_source = r#"
            #define RS "UAV(u0)"
            RWByteAddressBuffer dst : register(u0);
            [RootSignature(RS)]
            [numthreads(1, 1, 1)]
            void main() {
                dst.Store(12, 0xDEAD);
            }
        "#;
        let code_a = crate::host::compile(cs_source, s!("main"), s!("cs_5_1")).unwrap();
        let code_b = crate::host::compile(other_source, s!("main"), s!("cs_5_1")).unwrap();
        // SAFETY: plain WARP objects and compiled shader bytecode.
        let (queue, _alloc, list, root_a, pso_a, root_b, pso_b, uav_buf, readback) = unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();
            let root_a: ID3D12RootSignature = device.CreateRootSignature(0, &code_a).unwrap();
            let pso_a: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root_a),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code_a.as_ptr().cast(),
                        BytecodeLength: code_a.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            let root_b: ID3D12RootSignature = device.CreateRootSignature(0, &code_b).unwrap();
            let pso_b: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root_b),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code_b.as_ptr().cast(),
                        BytecodeLength: code_b.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            let make_buf = |heap_type: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, flags: D3D12_RESOURCE_FLAGS| {
                let mut res: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: heap_type,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: 256,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut res,
                    )
                    .unwrap();
                res.unwrap()
            };
            let uav_buf = make_buf(
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            );
            let readback = make_buf(
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_FLAG_NONE,
            );
            (queue, alloc, list, root_a, pso_a, root_b, pso_b, uav_buf, readback)
        };

        // SAFETY: live UAV buffer.
        let gpu = unsafe { uav_buf.GetGPUVirtualAddress() };
        let mut state = State::default();
        state.root_cache_override = Some(true);

        // First bind emits root signature, constants, and UAV.
        assert!(state.bind_root_signature(&list, true, &root_a));
        // SAFETY: open list and live PSO.
        unsafe { list.SetPipelineState(&pso_a) };
        let c0 = [0u32, 0x1111_2222];
        assert!(state.need_set_root_constants(true, 0, &c0));
        assert!(state.need_set_root_param(true, 1, BoundRoot::Uav(gpu)));
        // SAFETY: open list with root signature `root_a` and valid arguments.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 2, c0.as_ptr().cast(), 0);
            list.SetComputeRootUnorderedAccessView(1, gpu);
            list.Dispatch(1, 1, 1);
        }

        // Second identical bind skips root signature, constants, and UAV, and
        // still dispatches using the active bindings.
        assert!(!state.bind_root_signature(&list, true, &root_a));
        assert!(!state.need_set_root_constants(true, 0, &c0));
        assert!(!state.need_set_root_param(true, 1, BoundRoot::Uav(gpu)));
        // SAFETY: open list still has `root_a` and previous arguments bound.
        unsafe { list.Dispatch(1, 1, 1) };

        // Changing constants rebinds only constants; UAV remains cached.
        let c1 = [1u32, 0x3333_4444];
        assert!(!state.bind_root_signature(&list, true, &root_a));
        assert!(state.need_set_root_constants(true, 0, &c1));
        assert!(!state.need_set_root_param(true, 1, BoundRoot::Uav(gpu)));
        // SAFETY: open list with `root_a` and `gpu` still bound.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 2, c1.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
        }

        // Simulate an internal host pass (like ambient/indirect clamp) changing
        // root signature directly on the list, then calling `forget_host`.
        // SAFETY: open list and `root_b`/`pso_b`.
        unsafe {
            list.SetComputeRootSignature(&root_b);
            list.SetPipelineState(&pso_b);
            list.SetComputeRootUnorderedAccessView(0, gpu);
            list.Dispatch(1, 1, 1);
        }
        state.forget_host();

        // After `forget_host`, `root_a`, `c1` (or `c2`), and `gpu` must all rebind!
        assert!(state.bind_root_signature(&list, true, &root_a));
        // SAFETY: open list and `pso_a`.
        unsafe { list.SetPipelineState(&pso_a) };
        let c2 = [2u32, 0x5555_6666];
        assert!(state.need_set_root_constants(true, 0, &c2));
        assert!(state.need_set_root_param(true, 1, BoundRoot::Uav(gpu)));
        // SAFETY: open list with `root_a` rebound.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 2, c2.as_ptr().cast(), 0);
            list.SetComputeRootUnorderedAccessView(1, gpu);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[crate::host::transition(
                &uav_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(&readback, 0, &uav_buf, 0, 16);
            list.Close().unwrap();
            let cmd: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event: HANDLE = CreateEventW(None, false, false, None).unwrap();
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, INFINITE);
            let mut ptr = std::ptr::null_mut();
            readback
                .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut ptr))
                .unwrap();
            let words = ptr.cast::<[u32; 4]>().read();
            readback.Unmap(0, Some(&D3D12_RANGE::default()));
            assert_eq!(words, [0x1111_2222, 0x3333_4444, 0x5555_6666, 0xDEAD]);
        }
    }

    #[test]
    fn table_cache_switch_defaults_off() {
        assert!(!table_cache_from(None));
        assert!(!table_cache_from(Some("0")));
        assert!(table_cache_from(Some("1")));
        assert!(table_cache_from(Some(" 1 ")));
    }

    #[test]
    fn fast_hash_words_and_selected_distinguish_changes() {
        let a = [[1u32, 2, 3], [4, 5, 6]];
        let b = [[1u32, 2, 3], [4, 5, 7]];
        let c = [[4u32, 5, 6], [1, 2, 3]];
        assert_eq!(fast_hash_words(&a), fast_hash_words(&a));
        assert_ne!(fast_hash_words(&a), fast_hash_words(&b));
        assert_ne!(fast_hash_words(&a), fast_hash_words(&c));

        assert_eq!(fast_hash_selected(1, &[0, 3]), fast_hash_selected(1, &[0, 3]));
        assert_ne!(fast_hash_selected(1, &[0, 3]), fast_hash_selected(2, &[0, 3]));
        assert_ne!(fast_hash_selected(1, &[0, 3]), fast_hash_selected(1, &[0, 4]));
    }

    #[test]
    fn table_reuse_switch_defaults_off() {
        assert!(!table_reuse_from(None));
        assert!(!table_reuse_from(Some("0")));
        assert!(table_reuse_from(Some("1")));
        assert!(table_reuse_from(Some(" 1 ")));
        assert!(table_reuse_from(Some("fresh")));
        assert!(!table_reuse_title_from(None));
        assert!(!table_reuse_title_from(Some("fresh")));
        assert!(table_reuse_title_from(Some("1")));
    }

    /// A table made once is found again by the records its slots hold,
    /// wherever the title wrote it; a slot the title rewrote (another
    /// generation, another view, another tag) or a table one slot longer
    /// or in another heap is never found, and nothing is after a clear.
    #[test]
    fn made_tables_are_found_only_for_the_same_records() {
        let mut made = MadeTables::default();
        let words = [[crate::descriptor::VIEW_TAG, 7, 1], [crate::descriptor::VIEW_TAG, 9, 3], [crate::descriptor::VIEW_TAG, 2, 5]];
        made.insert(1, &words, 100);
        assert_eq!(made.find(1, &words), Some(100));
        for k in 0..words.len() {
            for field in 0..3 {
                let mut changed = words;
                changed[k][field] = changed[k][field].wrapping_add(1);
                assert_eq!(made.find(1, &changed), None, "slot {k} word {field}");
            }
        }
        assert_eq!(made.find(2, &words), None);
        assert_eq!(made.find(1, &words[..2]), None);
        let mut longer = words.to_vec();
        longer.push([crate::descriptor::VIEW_TAG, 1, 1]);
        assert_eq!(made.find(1, &longer), None);
        // Another table with the next generation of slot 1: both found.
        let mut next = words;
        next[1][2] += 1;
        made.insert(1, &next, 200);
        assert_eq!(made.find(1, &words), Some(100));
        assert_eq!(made.find(1, &next), Some(200));
        made.clear();
        assert_eq!(made.find(1, &words), None);
    }

    /// Records whose hashes collide are told apart by their words.
    #[test]
    fn made_tables_with_one_hash_are_told_apart() {
        let mut made = MadeTables::default();
        let a = [[1, 2, 3]];
        let b = [[4, 5, 6]];
        let key = (1usize, 1u32, fast_hash_words(&a));
        made.0.entry(key).or_default().push((b.to_vec(), 50));
        assert_eq!(made.find(1, &a), None);
        made.0.entry(key).or_default().push((a.to_vec(), 60));
        assert_eq!(made.find(1, &a), Some(60));
    }

    /// Slots come from runs taken from the heap once a run, never twice
    /// the same, the runs doubling; a table longer than a run, or with no
    /// room for one, takes its slots alone; each heap has its own run.
    #[test]
    fn slot_chunks_hand_out_runs_without_overlap() {
        let next = std::cell::Cell::new(1000u32);
        let asked = std::cell::RefCell::new(Vec::new());
        let take = |count: u32| {
            asked.borrow_mut().push(count);
            let first = next.get();
            next.set(first + count);
            Some(first)
        };
        let mut chunks = SlotChunks::default();
        let mut taken = Vec::new();
        let mut runs = Vec::new();
        for n in [3, 5, 1, 20, 8, 30, 600, 2, 40] {
            let (first, run) = chunks.take(1, n, true, take).unwrap();
            runs.extend(run);
            taken.push((first, n));
        }
        // Every table's slots lie in a run the list holds.
        for &(first, n) in &taken {
            assert!(runs.iter().any(|&(at, count)| first >= at && first + n <= at + count));
        }
        // No two tables share a slot.
        let mut sorted = taken.clone();
        sorted.sort_unstable();
        for pair in sorted.windows(2) {
            assert!(pair[0].0 + pair[0].1 <= pair[1].0, "{pair:?}");
        }
        assert_eq!(*asked.borrow(), [16, 32, 64, 600, 128]);
        // Another heap: a run of its own.
        let (first, run) = chunks.take(2, 4, true, take).unwrap();
        assert_eq!(run.map(|r| r.1), Some(256));
        assert!(first >= 1000 + 16 + 32 + 64 + 600 + 128);
        // A heap short of room: the slots alone.
        let (_, run) = chunks.take(3, 4, false, take).unwrap();
        assert_eq!(run.map(|r| r.1), Some(4));
        // No room for a run: the slots alone; none at all: none.
        let mut room = 10u32;
        let mut tight = |count: u32| {
            (count <= room).then(|| {
                room -= count;
                7
            })
        };
        let mut chunks = SlotChunks::default();
        assert_eq!(chunks.take(1, 4, true, &mut tight), Some((7, Some((7, 4)))));
        assert_eq!(chunks.take(1, 7, true, &mut tight), None);
        assert_eq!(chunks.take(1, 0, true, &mut tight), None);
    }

    #[test]
    fn ray_dispatch_switch_defaults_off_and_inherits_victory_rays() {
        use std::ffi::OsStr;
        assert!(!State::ray_dispatch_from(None, None));
        assert!(State::ray_dispatch_from(None, Some(OsStr::new("1"))));
        assert!(!State::ray_dispatch_from(
            Some(OsStr::new("0")),
            Some(OsStr::new("1"))
        ));
        assert!(State::ray_dispatch_from(Some(OsStr::new("1")), None));
    }

    #[test]
    fn thread_dimensions_use_the_kernels_declared_group_size() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
        assert_eq!(dispatch_groups([u32::MAX, 1, 1], [64, 1, 1]), [1 << 26, 1, 1]);
    }

    #[test]
    fn recorded_root_views_follow_the_buffer_at_a_reused_address() {
        use windows::core::{IUnknown, s};
        let Some(host) = crate::host::host() else {
            assert!(
                std::env::var_os("VICTORY_D3D12_WARP").is_none(),
                "WARP unavailable"
            );
            return;
        };
        #[repr(C)]
        struct HeapArgs(D3D12_DESCRIPTOR_HEAP_DESC, [u64; 2]);
        let args = HeapArgs(
            D3D12_DESCRIPTOR_HEAP_DESC {
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            },
            [0; 2],
        );
        let null = std::ptr::null();
        let mut object = null;
        assert_eq!(
            crate::descriptor::create_heap(
                null,
                std::ptr::from_ref(&args).cast(),
                &crate::resource::PAGEABLE_IIDS[0],
                &mut object,
            ),
            0
        );
        // Own the title heap until after the recorded list releases all its slots.
        let _owner = unsafe { IUnknown::from_raw(object.cast_mut().cast()) };
        let heap = crate::descriptor::heap(object);
        let list = host.new_list().unwrap();
        let signature = r#"[RootSignature("DescriptorTable(SRV(t0)),DescriptorTable(UAV(u0))")]
            [numthreads(1,1,1)] void main() {}"#;
        let code = crate::host::compile(signature, s!("main"), s!("cs_5_1")).unwrap();
        // SAFETY: the test heap and both one-entry tables match the root signature.
        let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &code).unwrap() };
        unsafe {
            list.list
                .SetDescriptorHeaps(&[Some(heap.host().unwrap().heap.clone())]);
            list.list.SetComputeRootSignature(&root);
        }
        let mut state = State::default();
        state.set_heaps(&[object]);
        static DATA: [u32; 32] = [0; 32];
        let address = DATA.as_ptr() as u64;
        let key = (std::ptr::from_ref(heap) as usize, address);
        let bind = |state: &mut State| {
            assert!(state.root_srv_table(&list, Some(address), 0, true, false));
            assert!(state.root_uav(&list, Some(address), 1, true, false));
            [&state.root_srv_slots[&key], &state.root_uav_slots[&key]]
                .map(|slot| (slot.index.unwrap(), slot.shadow.as_ref().unwrap().id()))
        };
        crate::memory::with_ray_memory(true, || {
            crate::shadow::register(1, address, 64);
            let first = bind(&mut state);
            assert_eq!(first[0].1, first[1].1);
            crate::shadow::register(3, address + 64, 64);
            assert_eq!(bind(&mut state), first);
            crate::shadow::unregister(1, address);
            crate::shadow::register(2, address, 64);
            let second = bind(&mut state);
            for (prior, current) in first.into_iter().zip(second) {
                assert_ne!(prior.0, current.0, "recorded descriptor overwritten");
                assert_ne!(prior.1, current.1, "stale backing on the second dispatch");
            }
            assert_eq!(second[0].1, second[1].1);
            assert_eq!(bind(&mut state), second);
            list.close();
            host.execute(&[&list]);
            crate::shadow::unregister(2, address);
            crate::shadow::unregister(3, address + 64);
        });
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn builder_trace_describes_guest_roots_without_reading_their_contents() {
        let storage = [0u32; 64];
        let base = storage.as_ptr() as u64;
        let mut state = State::default();
        state.set_table(true, 0, 0x80);
        state.set_constants(true, 1, &[0xbaad, 0xfeed], 0);
        state.set_view(true, 2, base + 32);
        state.set_constants(true, 3, &[0; 65], 0);
        crate::shadow::register(base as usize, base, 256);
        let roots = state.compute_root_text();
        crate::shadow::unregister(base as usize, base);
        assert!(roots.contains("0=table 0x80 1=constants [baad, feed]"));
        assert!(roots.contains(&format!("2=view {:#x} in buffer {base:#x}+0x100", base + 32)));
        assert!(roots.ends_with("(first 64 of 65)"));
    }

    #[test]
    fn heap_incremental_pass_switch_defaults_on() {
        assert!(super::heap_incremental_pass_from(None));
        assert!(super::heap_incremental_pass_from(Some("")));
        assert!(super::heap_incremental_pass_from(Some("1")));
        assert!(!super::heap_incremental_pass_from(Some("0")));
        assert!(!super::heap_incremental_pass_from(Some(" 0 ")));
    }

    #[test]
    fn heap_buffers_need_pass_triggers_only_when_needed() {
        assert!(!super::heap_buffers_need_pass(false, false, false, true));
        assert!(super::heap_buffers_need_pass(true, false, false, true));
        assert!(super::heap_buffers_need_pass(false, true, false, true));
        assert!(super::heap_buffers_need_pass(false, false, true, true));
        assert!(!super::heap_buffers_need_pass(false, true, true, false));
        assert!(super::heap_buffers_need_pass(true, false, false, false));
    }

    #[test]
    fn heap_buffer_pass_aside_matches_inline_refreshes_and_joins_at_close() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else { return };
        let args = (
            D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 8,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            },
            [0usize; 2],
        );
        let null = std::ptr::null();
        let mut heap_obj = null;
        assert_eq!(
            crate::descriptor::create_heap(
                null,
                std::ptr::from_ref(&args).cast(),
                &crate::resource::PAGEABLE_IIDS[0],
                &mut heap_obj,
            ),
            0
        );
        let _owner = unsafe { windows::core::IUnknown::from_raw(heap_obj.cast_mut().cast()) };
        let heap = crate::descriptor::heap(heap_obj);
        let host_heap = heap.host().unwrap();
        let gpu = host_heap.strides_gpu().unwrap();

        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static BUFFER_DATA: Aligned = Aligned([0; 512]);
        let buf_addr = BUFFER_DATA.0.as_ptr() as u64;
        crate::shadow::register(buf_addr as usize, buf_addr, 512);
        let shadow = crate::shadow::find(buf_addr, 512).unwrap();

        // A placed raw SRV is included in the indexed buffer pass.
        let resource = [1, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut srv = [0; 16];
        srv[..10].copy_from_slice(&[39, 1, 5768, 0, 0, 0, 64, 0, 1, 0]);
        srv[10] = buf_addr as u32;
        srv[11] = (buf_addr >> 32) as u32;
        let handle0 = heap.handle(0).unwrap();
        crate::descriptor::create_placed_srv(null, &resource, &srv, handle0);

        let mut fill_dst = [0u8; 64];
        let mut copy_dst = [0u8; 64];
        let src = [1u8; 64];

        let inline_list = host.new_list().unwrap();
        inline_list.defer_fill(fill_dst.as_mut_ptr(), src.as_ptr(), src.len());
        let _ = super::State::heap_buffer_pass(
            heap,
            host_heap,
            1,
            false,
            false,
            Some(vec![(0, 0)]),
            true,
            true,
            Some(&inline_list),
        );
        inline_list.defer_copy(copy_dst.as_mut_ptr(), src.as_ptr(), src.len());
        inline_list.defer_refresh(&shadow, buf_addr as usize, 256);
        inline_list.close();

        // Re-mark slot 0 and run the pass off-thread via `refreshes_coming`.
        crate::descriptor::create_placed_srv(null, &resource, &srv, handle0);
        let aside_list = host.new_list().unwrap();
        aside_list.defer_fill(fill_dst.as_mut_ptr(), src.as_ptr(), src.len());
        let at = std::ptr::from_ref(heap) as usize;
        aside_list.refreshes_coming(move || {
            crate::descriptor::with_heap(at, |heap| {
                heap.host()
                    .filter(|h| h.strides_gpu() == Some(gpu))
                    .map(|h| {
                        super::State::heap_buffer_pass(
                            heap,
                            h,
                            1,
                            false,
                            false,
                            Some(vec![(0, 0)]),
                            true,
                            true,
                            None,
                        )
                    })
            })
            .flatten()
            .unwrap_or_default()
        });
        aside_list.defer_copy(copy_dst.as_mut_ptr(), src.as_ptr(), src.len());
        aside_list.defer_refresh(&shadow, buf_addr as usize, 256);
        aside_list.close();

        let inline_steps = inline_list.debug_steps();
        let aside_steps = aside_list.debug_steps();
        assert_eq!(aside_steps, inline_steps);
        assert!(aside_steps.iter().any(|&(k, id, _, _)| k == 1 && id == shadow.id()));

        if crate::pages::enabled() {
            // Same frame and identical descriptors, but a legacy draw on
            // a new list can follow a paged shader that wrote the bytes.
            host_heap.begin_buffer_frame(crate::frame::current());
            host_heap.take_changed_with_keys();
            let mut state = State::default();
            state.set_heaps(&[heap_obj]);
            let legacy = host.new_list().unwrap();
            assert_eq!(state.heap_buffers(&legacy, true), Some(gpu));
            legacy.close();
            assert!(legacy.debug_steps().iter().any(|&(kind, id, _, _)| kind == 1 && id == shadow.id()));
        }

        crate::shadow::unregister(buf_addr as usize, buf_addr);
    }

    #[test]
    fn indirect_batch_closes_after_any_buffer_write_in_mode_one() {
        // Nothing asked for writing since it opened: the batch takes more.
        assert!(super::batch_still_open(1, false, 7, 7));
        // A host copy moved to the write state meanwhile (by any command):
        // its records could be written before they are drawn.
        assert!(!super::batch_still_open(1, false, 7, 8));
        // Mode 2 keeps its own rule; off, nothing to say.
        assert!(super::batch_still_open(2, false, 7, 9));
        assert!(super::batch_still_open(0, false, 7, 9));
        assert!(super::batch_still_open(2, true, 7, 7));
        assert!(!super::batch_still_open(2, true, 7, 9));
    }

    #[test]
    fn indirect_batch_switch_defaults_off() {
        assert_eq!(super::batches_from(None), 0);
        assert_eq!(super::batches_from(Some("0")), 0);
        assert_eq!(super::batches_from(Some("1")), 1);
        assert_eq!(super::batches_from(Some(" 2 ")), 2);
        assert_eq!(super::batches_from(Some("invalid")), 0);
    }

    /// Dispatches in parts join a batch only with `VICTORY_INDIRECT_PARTS_BATCH=1`
    /// (off by default), and only where any other record would.
    #[test]
    fn dispatches_in_parts_are_batched_only_with_their_switch() {
        assert!(!super::parts_batch_from(None));
        assert!(!super::parts_batch_from(Some("0")));
        assert!(!super::parts_batch_from(Some("yes")));
        assert!(super::parts_batch_from(Some(" 1 ")));
        use super::batchable;
        // (alone, mode, parts, parts_batch, max, count)
        assert!(batchable(false, 2, false, false, 1, false));
        assert!(!batchable(false, 2, true, false, 1, false), "in parts, switch off: alone as before");
        assert!(batchable(false, 2, true, true, 1, false));
        assert!(batchable(false, 1, true, true, 1, false));
        assert!(!batchable(false, 0, true, true, 1, false), "no batches at all");
        assert!(!batchable(true, 2, true, true, 1, false), "ordered alone");
        assert!(!batchable(false, 2, true, true, 2, false), "more than one record");
        assert!(!batchable(false, 2, true, true, 1, true), "a count buffer");
    }

    #[test]
    fn indirect_batch_stops_at_writes_and_reopens_afterwards() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let storage = [1u32; 64];
        let base = storage.as_ptr() as u64;
        crate::shadow::register(base as usize, base, 256);
        let args = crate::shadow::find_any(base, 256).expect("registered buffer");
        let mut state = State::default();

        // Two consecutive records share the same open batch.
        let (b1, at1) = state.batched(&list, &args, base, 2, false).expect("batch 1 opens");
        let (b1b, at1b) = state
            .batched(&list, &args, base + 32, 10, false)
            .expect("shares batch 1");
        assert_eq!(b1.as_raw(), b1b.as_raw());
        assert_ne!(at1, at1b);
        // A dispatch in parts of the same record shares the batch, in a slot
        // of its own (`VICTORY_INDIRECT_PARTS_BATCH`); again, the same slot.
        let (b1c, at1c) = state.batched(&list, &args, base, 2, true).expect("parts share batch 1");
        assert_eq!(b1.as_raw(), b1c.as_raw());
        assert!(at1c != at1 && at1c != at1b);
        assert_eq!(state.batched(&list, &args, base, 2, true).map(|(_, at)| at), Some(at1c));
        // A dispatch was recorded (mode 2): the next dispatch in parts stays in.
        state.buffers_written_with(2);
        let (b1d, _) = state.batched(&list, &args, base + 96, 2, true).expect("parts after a dispatch");
        assert_eq!(b1.as_raw(), b1d.as_raw());

        // A storing/unknown draw closes the batch so later records are not
        // clamped before that draw writes their arguments.
        state.drew(None);
        assert!(state.batch.is_none());
        let (b2, at2) = state
            .batched(&list, &args, base + 64, 10, false)
            .expect("batch 2 opens after storing draw");
        assert_ne!(at2, 0);

        // Mode 1 closes immediately on a dispatch; mode 2 defers closing until
        // a barrier/sync or draw.
        state.buffers_written_with(1);
        assert!(state.batch.is_none());
        let (_b3, _at3) = state.batched(&list, &args, base, 2, false).expect("batch 3 opens");
        state.dispatched_with(2, false);
        state.synced_with(true);
        assert!(state.batch.as_ref().is_some_and(|b| b.passed_sync), "a dispatch that cannot store keeps the batch at sync");
        state.dispatched_with(2, true);
        assert!(state.batch.as_ref().is_some_and(|b| b.wrote));
        state.synced();
        assert!(state.batch.is_none());

        // `replay` clears any open batch for a new host list.
        let _ = state.batched(&list, &args, base, 2, false).expect("batch 4 opens");
        assert!(state.batch.is_some());
        state.replay(&list);
        assert!(state.batch.is_none());

        let _ = b2;
        list.close();
        assert_eq!(host.log_messages(), None, "debug layer must be clean");
        host.execute(&[&list]);
        list.reset();
        crate::shadow::unregister(base as usize, base);
    }

    #[test]
    fn in_place_order_defaults_on_only_when_port1_is_on() {
        assert!(super::in_place_order_from(true, None));
        assert!(super::in_place_order_from(true, Some("1")));
        assert!(!super::in_place_order_from(true, Some("0")));
        assert!(!super::in_place_order_from(true, Some(" 0 ")));
        assert!(!super::in_place_order_from(false, None));
        assert!(!super::in_place_order_from(false, Some("1")));

        assert!(super::in_place_alone_from(None));
        assert!(super::in_place_alone_from(Some("1")));
        assert!(!super::in_place_alone_from(Some("0")));
        assert!(!super::in_place_alone_from(Some(" 0 ")));
    }

    #[test]
    fn in_place_order_closes_batch_and_window_when_active() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let storage = [1u32; 64];
        let base = storage.as_ptr() as u64;
        crate::shadow::register(base as usize, base, 256);
        let args = crate::shadow::find_any(base, 256).expect("registered buffer");
        let mut state = State::default();

        let dummy_window = |args: &std::sync::Arc<crate::shadow::Shadow>| super::Window {
            copy: args.id(),
            kind: 2,
            stride: 12,
            step: 12,
            base: 0,
            records: 1,
            scratch: args.buffer.clone(),
        };

        // Open a batch and a window, then mark a dispatch write (mode 2).
        let _ = state.batched(&list, &args, base, 2, false).expect("batch opens");
        state.buffers_written_with(2);
        state.window = Some(dummy_window(&args));
        assert!(state.batch.as_ref().is_some_and(|b| b.wrote));

        // When not in place or order is disabled, batch, window, and ordering stay unchanged.
        assert_eq!(state.apply_in_place_order(false, true, true), (false, false));
        assert!(state.batch.is_some());
        assert!(state.window.is_some());
        assert_eq!(state.apply_in_place_order(true, false, true), (false, false));
        assert!(state.batch.is_some());
        assert!(state.window.is_some());

        // With in_place + ordered + alone=false, a wrote batch and window close.
        assert_eq!(state.apply_in_place_order(true, true, false), (true, false));
        assert!(state.batch.is_none());
        assert!(state.window.is_none());

        // With in_place + ordered + alone=false, a fresh batch stays open while window closes.
        let _ = state.batched(&list, &args, base, 2, false).expect("batch opens");
        state.window = Some(dummy_window(&args));
        assert_eq!(state.apply_in_place_order(true, true, false), (true, false));
        assert!(state.batch.is_some());
        assert!(state.window.is_none());

        // With in_place + ordered + alone=true, even a fresh batch and window close.
        state.window = Some(dummy_window(&args));
        assert!(state.batch.is_some());
        assert_eq!(state.apply_in_place_order(true, true, true), (true, true));
        assert!(state.batch.is_none());
        assert!(state.window.is_none());

        list.close();
        host.execute(&[&list]);
        list.reset();
        crate::shadow::unregister(base as usize, base);
    }

    #[test]
    fn dropped_reasons_match_total_and_format() {
        let _ = super::take_dropped();
        let _ = super::take_dropped_reasons();
        super::record_drop(super::DropReason::BuilderOff);
        super::record_drop(super::DropReason::BuilderOff);
        super::record_drop(super::DropReason::Refused);
        super::record_drop(super::DropReason::NoPipeline);
        let total = super::take_dropped();
        let counts = super::take_dropped_reasons();
        assert_eq!(total, 4);
        assert_eq!(counts.iter().sum::<u64>(), total);
        assert_eq!(
            super::format_dropped_reasons(&counts, 2.0),
            "builder_off=1.0 no_pipeline=0.5 skipped=0.0 making=0.0 untranslated=0.0 not_in_library=0.0 refused=0.5 other=0.0"
        );
        assert_eq!(super::take_dropped(), 0);
        assert_eq!(super::take_dropped_reasons(), [0; super::DROP_REASONS.len()]);
    }
}
