//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<std::sync::Arc<host::HostHeap>>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    #[cfg(windows)]
    pub(crate) fn title_backed(&self) -> bool {
        self.memory.is_none()
    }

    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_deref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = std::sync::Arc::new(host::HostHeap::new(self.samplers(), self.desc.count)?);
                if !self.samplers() {
                    let _ = h.title_start.set(self.start);
                    host::register_view_heap(&h);
                }
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_deref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        self.handle_lookup()(index)
    }

    /// Address calculation usable by slot workers while their caller holds the heap.
    #[cfg(windows)]
    pub(crate) fn handle_lookup(&self) -> impl Fn(u32) -> Option<u64> + Sync + use<> {
        let (start, count, step) = (self.start, self.desc.count, increment(self.desc.kind));
        move |index| {
            let step = u64::from(step?);
            (index < count).then(|| start + u64::from(index) * step)
        }
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// The shader-visible heap holding `handle`, and the descriptor's index.
#[cfg(windows)]
fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
    let at = if crate::record_timing::record_parallel() {
        let heaps = crate::record_timing::read_timed(&SHADER_HEAPS);
        heaps
            .iter()
            .find(|&&(start, end, _)| (start..end).contains(&handle))
            .map(|&(_, _, at)| at)?
    } else {
        let heaps = crate::record_timing::write_timed(&SHADER_HEAPS);
        heaps
            .iter()
            .find(|&&(start, end, _)| (start..end).contains(&handle))
            .map(|&(_, _, at)| at)?
    };
    // SAFETY: registered heaps are live (removed when dropped).
    let heap = unsafe { &*(at as *const Heap) };
    Some((heap, heap.index(handle)?))
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap.
#[cfg(windows)]
fn mirror(handle: u64) {
    let Some((heap, index)) = shader_slot(handle) else {
        return;
    };
    // Renderer port #2: its record is looked at again with the title's own.
    crate::port_descriptors::mark(handle);
    if crate::record_timing::record_parallel()
        && let Some(host) = heap.host.get()
    {
        if let Some(host) = host {
            host.mirror_title(index, handle);
        }
        return;
    }
    let mut pending = crate::record_timing::lock_timed(&heap.pending);
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror_title(index, handle);
            }
        }
    }
}

/// Whether [`sync_heaps`] is enabled (`VICTORY_HEAP_SYNC=0`: disabled).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether journal rounds run heap sync in the background. The lean apply
/// starts its scan on the submitting thread, after the submission arrives.
#[cfg(windows)]
fn sync_aside() -> bool {
    sync_on() && (!mirror_apply_joined() || joined_early_trial()) && crate::port_journal::on()
}

/// `VICTORY_JOINED_EARLY_TRIAL=1` (off by default, for game trials only):
/// with `VICTORY_HEAP_SYNC_EARLY=1` the joined apply also runs on the
/// heap-sync thread. It lost the card in 2 of 4 runs (kl243, kl245); the
/// trials look for the part responsible.
#[cfg(windows)]
fn joined_early_trial() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::port_journal::early() && std::env::var_os("VICTORY_JOINED_EARLY_TRIAL").is_some_and(|v| v == "1")
    })
}

/// `VICTORY_HEAP_SYNC_AHEAD=1` (off by default): the heap-sync thread
/// mirrors what was written while no round is asked (see its loop).
#[cfg(windows)]
pub(crate) fn sync_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_AHEAD").is_some_and(|v| v == "1"))
}

/// `VICTORY_HEAP_SYNC_WIDE=1` (off by default). Safe slots of one round are
/// applied on several threads. A placed texture, which can clear slots on
/// other pages, stays on the calling thread in source order.
#[cfg(windows)]
pub(crate) fn heap_sync_wide() -> bool {
    #[cfg(test)]
    if let Some(on) = host::wide_override() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| heap_sync_wide_from(std::env::var("VICTORY_HEAP_SYNC_WIDE").ok().as_deref()))
}

#[cfg(windows)]
fn heap_sync_wide_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Threads for [`heap_sync_wide`]. `VICTORY_HEAP_SYNC_WIDE_THREADS` overrides
/// the default of a quarter of the machine, clamped to 1..=6. `1` keeps the
/// apply on the calling thread.
#[cfg(windows)]
pub(crate) fn heap_sync_wide_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_HEAP_SYNC_WIDE_THREADS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get() / 4)
                    .unwrap_or(2)
            })
            .clamp(1, 6)
    })
}

/// With `VICTORY_HEAP_SYNC_EARLY=1`: held by the submitting lane from the
/// end of its wait for a submission's round until that submission is sent,
/// and by the heap-sync thread over each round. A round that ran while the
/// lane prepared a submission changed host heap slots and their kept
/// resources under it, and the card stopped responding a few minutes into
/// the game; with the gate rounds run only while the lane is between
/// submissions (waiting for the title or the card).
#[cfg(windows)]
static PREP_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Whether [`PREP_GATE`] is used: with rounds ahead only (a gate alone did
/// not keep the card from hanging with them, kl252, and the early rounds
/// without it are left as they were).
#[cfg(windows)]
pub(crate) fn prep_gated() -> bool {
    crate::port_journal::early() && sync_ahead()
}

#[cfg(windows)]
pub(crate) fn prep_gate() -> std::sync::MutexGuard<'static, ()> {
    PREP_GATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Rounds ahead not run because the lane held [`PREP_GATE`], for the frame line.
#[cfg(windows)]
pub(crate) static AHEAD_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Uncounted rounds run ahead ([`sync_ahead`]), for the frame line.
#[cfg(windows)]
pub(crate) static AHEAD_ROUNDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoundKind {
    Direct,
    Ahead,
    Counted,
}

#[cfg(windows)]
thread_local! {
    static ROUND_KIND: std::cell::Cell<RoundKind> = const { std::cell::Cell::new(RoundKind::Direct) };
}

#[cfg(windows)]
pub(crate) fn is_ahead_round() -> bool {
    ROUND_KIND.with(|k| k.get() == RoundKind::Ahead)
}

#[cfg(windows)]
pub(crate) fn with_round_kind<T>(kind: RoundKind, f: impl FnOnce() -> T) -> T {
    struct Reset(RoundKind);
    impl Drop for Reset {
        fn drop(&mut self) {
            ROUND_KIND.with(|k| k.set(self.0));
        }
    }
    let prev = ROUND_KIND.with(|k| {
        let prev = k.get();
        k.set(kind);
        prev
    });
    let _reset = Reset(prev);
    f()
}

/// Background heap-sync rounds: `(asked, done)`.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) =
    (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`sync_heaps`], begun; finished when dropped (when [`sync_aside`] is active)
/// or immediately.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new()
            .name("victory-heap-sync".into())
            .spawn(|| {
                // The lane waits for this thread's rounds.
                crate::shadow::fast_host_thread(2);
                let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
                /// Marks the round done even if `sync_heaps` unwinds.
                struct Over;
                impl Drop for Over {
                    fn drop(&mut self) {
                        SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
                        SYNC_ROUNDS.1.notify_all();
                    }
                }
                loop {
                    let mut r = rounds();
                    while r.0 == r.1 {
                        if !sync_ahead() {
                            r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                            continue;
                        }
                        // `VICTORY_HEAP_SYNC_AHEAD=1`: with no round asked,
                        // what the title has written to its heaps so far is
                        // mirrored now, uncounted, so the round a submission
                        // waits for finds little left. That round still
                        // begins after it was asked: one asked meanwhile
                        // waits for this one to end.
                        let (g, waited) = SYNC_ROUNDS
                            .1
                            .wait_timeout(r, std::time::Duration::from_millis(1))
                            .unwrap_or_else(|e| e.into_inner());
                        r = g;
                        if waited.timed_out() && r.0 == r.1 {
                            drop(r);
                            // Only while the lane is between submissions.
                            match PREP_GATE.try_lock() {
                                Ok(_gate) => {
                                    let _ = std::panic::catch_unwind(|| {
                                        with_round_kind(RoundKind::Ahead, sync_heaps);
                                    });
                                    AHEAD_ROUNDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                                Err(_) => {
                                    AHEAD_SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                            r = rounds();
                        }
                    }
                    drop(r);
                    let _over = Over;
                    let _gate = prep_gated().then(prep_gate);
                    let _ = std::panic::catch_unwind(|| {
                        with_round_kind(RoundKind::Counted, sync_heaps);
                    });
                }
            });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

/// [`begin_sync_heaps`] for a submission that needs round `mark` (asked for
/// earlier if not already requested). `0` falls back to [`begin_sync_heaps`].
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    drop(rounds);
    if asked {
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::LATE_ROUNDS]
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        crate::port_journal::STATS[crate::port_journal::EARLY_ROUNDS]
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// Returns a heap-sync round that begins after this call, requesting one if
/// none is waiting to begin. Returns `0` when background heap sync is inactive
/// or has not started yet.
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::port_journal::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::ROUNDS_ASKED]
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// Returns the first heap-sync round that begins after this call without
/// requesting it (`begin_sync_heaps_after` requests it if needed).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible descriptor heap.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    let (from, to) = (at as u64, (at as u64).saturating_add(len as u64));
    SHADER_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(start, end, _)| from < end && start < to)
}

#[cfg(windows)]
impl SyncedHeaps {
    /// Waits until the round this stands for is done (at once if it is).
    pub(crate) fn wait(&self) {
        let Some(mine) = self.0 else {
            return;
        };
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        self.wait();
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this project runs, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    // One submit must finish applying the marks it took before another
    // submit can find those marks consumed and proceed.
    static LEAN_SYNC: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _lean = mirror_apply_joined().then(|| LEAN_SYNC.lock().unwrap_or_else(|e| e.into_inner()));
    let (mut pages, mut looked, mut mirrored) = (0u64, 0u64, 0u64);
    let mut page_bytes: Vec<u8> = Vec::new();
    if crate::record_timing::record_parallel() {
        let g = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        sync_heaps_with(&g, &mut page_bytes, &mut pages, &mut looked, &mut mirrored);
    } else {
        let g = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        sync_heaps_with(&g, &mut page_bytes, &mut pages, &mut looked, &mut mirrored);
    }
    let elapsed = started.elapsed();
    if crate::record_timing::enabled() {
        crate::record_timing::add(crate::record_timing::Stage::HeapSyncWall, elapsed.as_nanos() as u64);
    }
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, elapsed.as_micros() as u64]) {
        count.fetch_add(n, Relaxed);
    }
}

#[cfg(windows)]
fn sync_heaps_with(
    heaps: &[(u64, u64, usize)],
    page_bytes: &mut Vec<u8>,
    pages: &mut u64,
    looked: &mut u64,
    mirrored: &mut u64,
) {
    let range_mirror = mirror_pages();
    let apply = host::mirror_apply_mode();
    let batch = apply == host::MirrorApply::Batch;
    let parallel = apply == host::MirrorApply::Parallel;
    let full_records = parallel || batch || (range_mirror && mirror_lean());
    let mut due = Vec::new();
    let mut audit = Vec::new();
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        // Ranges of the heap to look at, and whether a range is one the
        // fallback of renderer port #2 looks at whole.
        let mut parts: Vec<(usize, usize, bool)> = Vec::new();
        let port = crate::port_descriptors::adopted(start);
        if port {
            // Renderer port #2 (`VICTORY_PORT_DESCRIPTORS=1`): the slots the
            // title's patched stores, its copies and our calls marked, in
            // place of the changed pages; and a few of the pages the watch
            // says were written, looked at whole.
            for (first, n) in crate::port_descriptors::take(start).unwrap_or_default() {
                let from = start as usize + first as usize * step as usize;
                parts.push((from, from + n as usize * step as usize, false));
            }
            let frame = crate::frame::current();
            if crate::port_descriptors::ask_due(frame) {
                crate::port_descriptors::asked(&written.take(start as usize, end as usize));
            }
            for page in crate::port_descriptors::to_check(frame) {
                parts.push((page.max(start as usize), (page + crate::watch::PAGE).min(end as usize), true));
            }
        } else {
            for (range_from, range_end) in written.take(start as usize, end as usize) {
                let mut page = range_from & !(crate::watch::PAGE - 1);
                while page < range_end {
                    parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end), false));
                    page += crate::watch::PAGE;
                }
            }
        }
        let mut lean = parallel.then(host::lean::Work::new);
        let views = heap.desc.kind == VIEWS_KIND;
        let round = ROUND_KIND.with(|k| k.get());
        let mut ahead_batch = Vec::new();
        let mut record_ahead_slot = |index, handle, record: &[u8]| {
            if let Some(ac) = &host.ahead_check {
                match round {
                    RoundKind::Ahead => ac.record(host, index, handle, record),
                    RoundKind::Counted => ac.note_counted(index),
                    RoundKind::Direct => {}
                }
            }
            if let Some(af) = &host.ahead_fix {
                match round {
                    RoundKind::Ahead => af.push_raw(host, index, handle, record, &mut ahead_batch),
                    RoundKind::Counted => af.note_counted(index),
                    RoundKind::Direct => {}
                }
            }
        };
        visit_heap_reads(&parts, page_bytes, port && batch_heap_reads(), crate::host::read_into, |parts, base, bytes| {
            use crate::record_timing::{Scope, Stage};
            let _mirror = Scope::begin(Stage::HeapSyncMirror);
            // When batching is on, groups contain only the exact marked
            // ranges. A fallback scan stays in its own snapshot.
            let check = parts[0].2;
            let checking = check.then(std::time::Instant::now);
            if !port || check {
                *pages += 1;
            }
            let part_slots = |from, to| changed_slots(from, to, start as usize, step, mirrored_count);
            let mut did_mirror = |index, handle, record: &[u8], audit_this| {
                record_ahead_slot(index, handle, record);
                if audit_this {
                    let view = views && record.starts_with(&VIEW_TAG.to_le_bytes());
                    if batch || parallel {
                        let sample = crate::record_timing::heap_apply_sampled(Stage::HeapApplyAudit);
                        audit.push((index, handle, view, sample));
                    } else {
                        let _audit = crate::record_timing::heap_apply_step(Stage::HeapApplyAudit);
                        crate::port_descriptors::missed(index, handle, view);
                    }
                }
            };
            if full_records {
                let spans = parts.iter().filter_map(|&(from, to, _)| {
                    let (first, at, count) = complete_slots(from, to, start as usize, step as usize, mirrored_count)?;
                    *looked += count as u64;
                    Some((first, at - base, count))
                });
                if let Some(work) = &mut lean {
                    if views {
                        work.capture::<32>(host, spans, base, bytes, check, &mut did_mirror);
                    } else {
                        work.capture::<16>(host, spans, base, bytes, check, &mut did_mirror);
                    }
                } else if views {
                    *mirrored += host.mirror_copied_spans::<32>(base, bytes, spans, &mut due, apply,
                        |i, handle, record| did_mirror(i, handle, record, check));
                } else {
                    *mirrored += host.mirror_copied_spans::<16>(base, bytes, spans, &mut due, apply,
                        |i, handle, record| did_mirror(i, handle, record, check));
                }
            } else {
                let mut each = if range_mirror {
                    Vec::with_capacity(parts.iter().map(|&(from, to, _)| part_slots(from, to).count()).sum())
                } else {
                    Vec::new()
                };
                for &(from, to, _) in parts {
                    let slots = part_slots(from, to);
                    for index in slots {
                        let handle = start + index * step;
                        let handle_at = handle as usize;
                        if handle_at < from || handle_at + step as usize > to {
                            continue;
                        }
                        let at = handle_at - base;
                        *looked += 1;
                        if range_mirror {
                            each.push((index as u32, handle, at));
                            continue;
                        }
                        let record = &bytes[at..at + step as usize];
                        if host.mirror_copied(index as u32, handle, record, |i, handle, record| did_mirror(i, handle, record, check)) {
                            *mirrored += 1;
                        }
                    }
                }
                if range_mirror {
                    *mirrored += host.mirror_copied_range(&each, bytes, step as usize, |i, handle, record| did_mirror(i, handle, record, check));
                }
            }
            if !audit.is_empty() {
                let _apply = Scope::begin(Stage::HeapSyncApply);
                let _report = Scope::begin_if(Stage::HeapJoinedAuditReport, parallel && crate::record_timing::heap_joined_profile());
                crate::port_descriptors::missed_range(&audit);
                audit.clear();
            }
            if let Some(began) = checking {
                crate::port_descriptors::CHECKED[4].fetch_add(began.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
        });
        if let Some(work) = lean {
            let mut no_audit = |index, handle, record: &[u8], check: bool| {
                debug_assert!(!check);
                record_ahead_slot(index, handle, record);
            };
            *mirrored += if views {
                work.finish::<32>(host, &mut no_audit)
            } else {
                work.finish::<16>(host, &mut no_audit)
            };
        }
        if round == RoundKind::Ahead
            && let Some(af) = &host.ahead_fix
        {
            af.record_batch(host, &mut ahead_batch);
        }
        if round == RoundKind::Counted {
            if let Some(af) = &host.ahead_fix {
                let _ = af.validate_counted(host);
            }
            if let Some(ac) = &host.ahead_check {
                let _ = ac.check_counted(host);
            }
        }
    }
}

/// Compares complete records directly in each snapshot (off by default).
#[cfg(windows)]
pub(crate) fn mirror_lean() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MIRROR_LEAN").is_some_and(|v| v == "1"))
}

/// Batches the placed-heap apply and joins descriptor writes before submit.
#[cfg(windows)]
fn mirror_apply_joined() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MIRROR_APPLY_JOINED").is_some_and(|v| v == "1"))
}

/// Shares a snapshot between sparse port 2 marks (`VICTORY_HEAP_SYNC_BATCH_READS=1`).
/// The default reads each marked run separately.
#[cfg(windows)]
fn batch_heap_reads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_BATCH_READS").is_some_and(|v| v == "1"))
}

/// Reads heap ranges in order. A group may cover gaps within already
/// requested kernel pages, but only the original ranges may mirror slots.
/// Full-page audits stay independent. If a larger read fails, retry the
/// input ranges so an unreadable one cannot hide other readable marks.
#[cfg(windows)]
fn visit_heap_reads(
    mut parts: &[(usize, usize, bool)],
    bytes: &mut Vec<u8>,
    batch: bool,
    mut read: impl FnMut(*const u8, &mut [u8]) -> bool,
    mut visit: impl FnMut(&[(usize, usize, bool)], usize, &[u8]),
) {
    use crate::copyback::KERNEL_PAGE;
    use crate::record_timing::{Scope, Stage};
    const MAX_READ: usize = 64 * 1024;
    let mut read_range = |from, to, audit: bool, bytes: &mut Vec<u8>| {
        let _read = Scope::begin(Stage::HeapSyncRead);
        let checking = audit.then(std::time::Instant::now);
        bytes.resize(to - from, 0);
        let ok = read(from as *const u8, bytes);
        if let Some(began) = checking {
            crate::port_descriptors::CHECKED[4].fetch_add(began.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        ok
    };
    while let Some(&(from, mut to, check)) = parts.first() {
        let mut count = 1;
        if from < to && batch && !check {
            for &(next, end, audit) in &parts[1..] {
                if audit
                    || next < to
                    || next >= end
                    || (to - 1) / KERNEL_PAGE != next / KERNEL_PAGE
                    || end - from > MAX_READ
                {
                    break;
                }
                to = end;
                count += 1;
            }
        }
        let group = &parts[..count];
        parts = &parts[count..];
        if from >= to {
            continue;
        }
        if read_range(from, to, check, bytes) {
            visit(group, from, bytes);
        } else if count > 1 {
            for part @ &(from, to, _) in group {
                if read_range(from, to, false, bytes) {
                    visit(std::slice::from_ref(part), from, bytes);
                }
            }
        }
    }
}

/// Whether [`sync_heaps`] mirrors the slots of each changed range of a heap
/// at once (`VICTORY_MIRROR_PAGES=1`; off by default: slot by slot, each
/// taking the table of records last seen on its own). The same slots are
/// mirrored, in the same order.
#[cfg(windows)]
fn mirror_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MIRROR_PAGES").is_none_or(|v| v != "0"))
}

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen (mirrored), and the microseconds it took.
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    crate::port_descriptors::line(frames);
    crate::draw::in_place_indirect_line(frames);
    host::ahead_fix::line(frames);
    host::ahead_check::line(frames);
    use std::sync::atomic::Ordering::Relaxed;
    let [same_bytes, same_target, same_shape, writes, fallback, parallel] = host::lean::take_counts();
    if same_bytes | same_target | same_shape | writes | fallback != 0 {
        tracing::info!(
            "placed heap lean mirror per frame: {:.0} unchanged records, {:.0} unchanged targets, {:.0} reused buffer metadata, \
             {:.0} slot updates ({:.0} in parallel ranges), {:.0} ordinary applies",
            same_bytes as f64 / frames, same_target as f64 / frames, same_shape as f64 / frames,
            writes as f64 / frames, parallel as f64 / frames, fallback as f64 / frames,
        );
    }
    let wide_slots = host::HEAP_SYNC_WIDE_SLOTS.swap(0, Relaxed);
    let wide_barriers = host::HEAP_SYNC_WIDE_BARRIERS.swap(0, Relaxed);
    if wide_slots | wide_barriers != 0 {
        tracing::info!(
            "heap sync wide (VICTORY_HEAP_SYNC_WIDE=1) per frame: {:.0} slots applied on the wide threads, \
             {:.0} placed-texture slots left in source order",
            wide_slots as f64 / frames,
            wide_barriers as f64 / frames,
        );
    }
    let [nulls, samplers] = host::MIRROR_TEMPLATE_HITS.each_ref().map(|hits| hits.swap(0, Relaxed));
    if nulls != 0 || samplers != 0 {
        tracing::info!(
            "placed heap mirror templates reused per frame: {:.0} null views, {:.0} samplers",
            nulls as f64 / frames,
            samplers as f64 / frames,
        );
    }
    let [pages, looked, mirrored, micros] = [0, 1, 2, 3].map(|i| SYNCED[i].swap(0, Relaxed));
    if pages == 0 {
        return;
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.0} left to the \n         draws that read them through tables (VICTORY_HEAP_SYNC_TABLES=1 mirrors those too), {:.2} ms",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        host::COPIED_TABLED.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames,
        micros as f64 / 1000.0 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// Whole slots inside a snapshot span, clipped to the persistent host slots.
#[cfg(windows)]
fn complete_slots(from: usize, to: usize, start: usize, step: usize, count: u32) -> Option<(u32, usize, usize)> {
    let first = (from - start).div_ceil(step);
    let end = ((to - start) / step).min(count as usize);
    (first < end).then(|| (first as u32, start + first * step, end - first))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view (or raw view
/// under `VICTORY_PORT_CBV=1`) of `size` bytes at `gpu` of `buffer` (`held`:
/// as `constant_held` made it, else as `constant_at`).
#[cfg(windows)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: Option<&windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    gpu: u64,
    size: u32,
    held: bool,
) {
    let found = {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps.iter().any(|&(_, _, h)| h == heap)
    };
    if found
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        let _ = host.constant_at_mode(index, buffer, gpu, size, held);
    }
}

/// Batched [`constant_slot`] holding `SHADER_HEAPS` once across `slots`.
#[cfg(windows)]
pub(crate) fn constant_slots(
    buffer: Option<&windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    slots: &[(usize, u32, u64, u32, bool)],
) {
    if slots.is_empty() {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut cached: Option<(usize, &host::HostHeap)> = None;
    for &(heap, index, gpu, size, held) in slots {
        let host = match cached {
            Some((h, host)) if h == heap => Some(host),
            _ => {
                let found = heaps
                    .iter()
                    .any(|&(_, _, h)| h == heap)
                    .then(|| unsafe { &*(heap as *const Heap) }.host.get().and_then(|o| o.as_deref()))
                    .flatten();
                if let Some(host) = found {
                    cached = Some((heap, host));
                }
                found
            }
        };
        if let Some(host) = host {
            let _ = host.constant_at_mode(index, buffer, gpu, size, held);
        }
    }
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let found = if crate::record_timing::record_parallel() {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps.iter().any(|&(_, _, h)| h == heap)
    } else {
        let heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.iter().any(|&(_, _, h)| h == heap)
    };
    if found
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` on the registered shader-visible heap at `heap` if it is still
/// alive, keeping `SHADER_HEAPS` read-locked until `f` finishes.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps stay live while `SHADER_HEAPS` is read-locked
    // because `Drop for Heap` takes the write lock before freeing `self`.
    heaps
        .iter()
        .any(|&(_, _, h)| h == heap)
        .then(|| f(unsafe { &*(heap as *const Heap) }))
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        crate::port_descriptors::let_go(self.start);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

fn write_rtv_record(resource: This, desc: *const [u32; 6], handle: u64, tag: u32) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    #[cfg(windows)]
    let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::DescriptorWriteCall);
    write_rtv_record(resource, desc, handle, RTV_TAG);
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    #[cfg(windows)]
    let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::DescriptorWriteCall);
    write_rtv_record(resource, desc, handle, DSV_TAG);
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether this descriptor views a buffer, including a placed buffer.
    /// Placed textures also use the deferred mirror path.
    #[cfg(windows)]
    pub(crate) fn is_buffer_view(&self) -> bool {
        match self {
            View::Placed(_, resource, _) => resource[0] == 1,
            _ => self.is_buffer(),
        }
    }

    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
});
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let shape = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        Some(placed_view(payload, shape))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

fn placed_view(payload: u64, &(unordered, resource, ref rest): &Shape) -> View {
    let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    View::Placed(unordered, resource, desc)
}

/// Placed shape IDs are append-only. The shape may be reused even when the
/// address changes. Object views still check their live generation in VIEWS.
#[cfg(windows)]
fn mirror_view_at(i: u32, generation: u32) -> Option<View> {
    if generation >> KIND_SHIFT != PLACED {
        return view_at(i, generation);
    }
    const CACHE_SIZE: usize = 64;
    thread_local! {
        static SHAPES: [std::cell::Cell<Option<(usize, Shape)>>; CACHE_SIZE] =
            const { [const { std::cell::Cell::new(None) }; CACHE_SIZE] };
    }
    let payload = payload(i, generation);
    let id = (payload >> PLACED_ADDRESS_BITS) as usize;
    SHAPES.with(|cache| {
        let entry = &cache[id % CACHE_SIZE];
        if let Some((previous, shape)) = entry.get() && previous == id {
            return Some(placed_view(payload, &shape));
        }
        let shape = *views_read().shapes.get(id)?;
        entry.set(Some((id, shape)));
        Some(placed_view(payload, &shape))
    })
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| views_write().shape(shape));
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    #[cfg(windows)]
    {
        let _lock = crate::record_timing::heap_apply_step(crate::record_timing::Stage::HeapApplyLock);
        crate::record_timing::read_timed(&VIEWS)
    }
    #[cfg(not(windows))]
    {
        VIEWS.read().unwrap_or_else(|e| e.into_inner())
    }
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            let Some((heap, index)) = shader_slot(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, !crate::texture::ahead::on());
            }
        }
    }
}

#[cfg(windows)]
static UPLOADED_SLOTS: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// A fence has completed for this exact host texture generation.
#[cfg(windows)]
pub(crate) fn uploaded(visibility: &crate::texture::UploadVisibility, slot: Option<(u64, u64)>) {
    let waiting = visibility.complete();
    let extra = slot.filter(|(handle, key)| waiting.as_ref().and_then(|w| w.get(handle)) != Some(key));
    if waiting.is_some() || extra.is_some() {
        UPLOADED_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).extend(waiting.into_iter().flatten().chain(extra));
    }
}

#[cfg(windows)]
static UPLOADED_GROWTH: std::sync::Mutex<Vec<std::sync::Arc<crate::resource::HostTexture>>> =
    std::sync::Mutex::new(Vec::new());

/// A replacement copy has completed its upload. Keep its old copies alive
/// until the submitting thread has moved their persistent views.
#[cfg(windows)]
pub(crate) fn uploaded_texture(copy: &crate::resource::HostTexture, slot: Option<(u64, u64)>) {
    uploaded(&copy.upload_visibility, slot);
    let mut replaced = copy.replaced.lock().unwrap_or_else(|e| e.into_inner());
    if !replaced.is_empty() {
        UPLOADED_GROWTH.lock().unwrap_or_else(|e| e.into_inner()).append(&mut replaced);
    }
}

/// Drain ready slots on the submitting thread, after synchronizing the heaps.
#[cfg(windows)]
pub(crate) fn publish_uploaded() {
    use windows::core::Interface;
    let grown = std::mem::take(&mut *UPLOADED_GROWTH.lock().unwrap_or_else(|e| e.into_inner()));
    for old in grown {
        host::swap_texture_views(old.texture.as_raw() as usize);
        crate::host::retire(old);
    }
    let slots = std::mem::take(&mut *UPLOADED_SLOTS.lock().unwrap_or_else(|e| e.into_inner()));
    for (handle, key) in slots {
        let this = {
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            let this = at as This;
            if !object::add_ref_alive(this) {
                continue;
            }
            this
        };
        let heap = heap(this);
        if let (Some(index), Some(Some(host))) = (heap.index(handle), heap.host.get()) {
            host.publish_uploaded(index, handle, key);
        }
        object::release_boxed::<Heap>(this);
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    #[cfg(windows)]
    let descriptor = (shader_pages() && !matches!(view, View::Sampler(_) | View::ConsoleSampler(_)))
        .then(|| {
            let words = host::buffer_descriptor(&view).unwrap_or_default();
            if words[3] & (0x7f << 12) == 0 && view.is_buffer_view() {
                LEGACY_ONLY_VIEWS.store(true, std::sync::atomic::Ordering::Release);
            }
            words
        });
    // Shader pages in video memory: what the card reads, what it may write.
    #[cfg(windows)]
    crate::pages::vram::note_view(&view);
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    if let Some(words) = descriptor {
        // SAFETY: a view slot is 32 bytes; the record takes the first 12.
        unsafe { ((handle + 16) as *mut [u32; 4]).write_unaligned(words) };
        crate::pages::note_buffer_format(words[3]);
    }
    #[cfg(windows)]
    mirror(handle);
}

#[cfg(windows)]
static LEGACY_ONLY_VIEWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A buffer with no GFX10 descriptor can be copied by the title as raw
/// bytes, possibly to a computed slot in another heap.
#[cfg(windows)]
pub(crate) fn legacy_only_views() -> bool {
    LEGACY_ONLY_VIEWS.load(std::sync::atomic::Ordering::Acquire)
}

/// Shader page tables (`VICTORY_SHADER_PAGES=1`, off by default): each view
/// slot also holds, in its last 16 bytes, the console's descriptor of the
/// buffer it views ([`host::buffer_descriptor`]; zeros for other views), which
/// translated shaders read from the title's memory through the page table.
/// Titles that copy slots, by call or as bytes, carry it along.
#[cfg(windows)]
pub(crate) fn shader_pages() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SHADER_PAGES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_PAGES").is_some_and(|v| v == "1"))
}

#[cfg(all(windows, test))]
thread_local! {
    /// A test's choice for [`shader_pages`], for its thread only.
    static TEST_SHADER_PAGES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Incremented whenever [`forget`] invalidates at least one view entry,
/// allowing periodic heap passes to skip liveness scans when nothing was freed.
static FORGET_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn forget_epoch() -> u64 {
    FORGET_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

/// Batch liveness check for packed `(generation << 32) | index` view keys.
pub(crate) fn keys_live(keys: &[u64]) -> Vec<bool> {
    if keys.is_empty() {
        return Vec::new();
    }
    let views = views_read();
    keys.iter()
        .map(|&key| {
            let i = key as u32;
            let generation = (key >> 32) as u32;
            if generation == 0 {
                return false;
            }
            if generation >> KIND_SHIFT != 0 {
                return true;
            }
            views
                .list
                .get(i as usize)
                .is_some_and(|(_, current)| *current == generation)
        })
        .collect()
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    let mut invalidated = false;
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
        invalidated = true;
    }
    if invalidated {
        FORGET_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

/// The view recorded at `handle`, and what says which record that is
/// (`host::HostHeap::publish`).
#[cfg(windows)]
pub(crate) fn view_and_key(handle: u64) -> Option<(View, u64)> {
    if handle == 0 {
        return None;
    }
    // SAFETY: as in `view`.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    Some((view_at(i, generation)?, u64::from(generation) << 32 | u64::from(i)))
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    #[cfg(windows)]
    let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::DescriptorWriteCall);
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    #[cfg(windows)]
    let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::DescriptorWriteCall);
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    #[cfg(windows)]
    let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::DescriptorWriteCall);
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    #[cfg(windows)]
    let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::DescriptorWriteCall);
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    #[cfg(windows)]
    let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::DescriptorWriteCall);
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    #[cfg(windows)]
    let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::DescriptorWriteCall);
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    #[cfg(windows)]
    let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::DescriptorWriteCall);
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

fn copy_simple_inner(count: u32, dst: u64, src: u64, kind: u32) {
    let step = u64::from(increment(kind).unwrap_or(0));
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    #[cfg(windows)]
    let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::DescriptorWriteCall);
    copy_simple_inner(count, dst, src, kind);
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    #[cfg(windows)]
    let _t = crate::record_timing::Scope::begin(crate::record_timing::Stage::DescriptorWriteCall);
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple_inner(n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    // Renderer port #2: the title's own stores tell this heap's slots.
    #[cfg(windows)]
    if placed && visible && desc.kind == VIEWS_KIND && heap.written.is_some() {
        crate::port_descriptors::adopt(start, desc.count);
    }
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

#[cfg(all(test, windows))]
pub(crate) fn page_test_heap(address: u64, count: u32) -> This {
    #[repr(C)]
    struct Extended(HeapDesc, Placement);
    let desc = Extended(
        HeapDesc { kind: VIEWS_KIND, count, flags: SHADER_VISIBLE, nodes: 0 },
        Placement { address, size: u64::from(count) * 32 },
    );
    let mut result = std::ptr::null();
    assert_eq!(create_heap(std::ptr::null(), &desc.0, &HEAP_IIDS[0], &mut result), crate::object::S_OK);
    result
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[cfg(windows)]
    #[test]
    fn lean_heap_spans_include_only_complete_persistent_slots() {
        let start = 0x1004;
        for step in [16, 32] {
            let cap = 6;
            assert_eq!(
                complete_slots(start + 2 * step + 1, start + 5 * step + 1, start, step, cap),
                Some((3, start + 3 * step, 2))
            );
            assert_eq!(
                complete_slots(start + 5 * step, start + 8 * step, start, step, cap),
                Some((5, start + 5 * step, 1))
            );
            assert_eq!(complete_slots(start + step + 1, start + 2 * step + 1, start, step, cap), None);
            assert_eq!(complete_slots(start + 8 * step, start + 9 * step, start, step, cap), None);
        }
    }

    #[cfg(windows)]
    #[test]
    fn marked_heap_reads_share_snapshots_but_leave_audits_and_gaps_alone() {
        let parts = [
            (0x1020, 0x1040, false),
            (0x1100, 0x1120, false),
            (0x2020, 0x2040, false),
            (0x2000, 0x3000, true),
        ];
        let run = |batch| {
            let mut reads = Vec::new();
            let mut seen = Vec::new();
            visit_heap_reads(
                &parts,
                &mut Vec::new(),
                batch,
                |src, bytes| {
                    let from = src as usize;
                    reads.push((from, from + bytes.len()));
                    for (offset, byte) in bytes.iter_mut().enumerate() {
                        *byte = ((from + offset) >> 5) as u8;
                    }
                    true
                },
                |group, base, bytes| {
                    for &(from, to, audit) in group {
                        seen.push((from, audit, bytes[from - base..to - base].to_vec()));
                    }
                },
            );
            (reads, seen)
        };
        let (separate, expected) = run(false);
        let (batched, actual) = run(true);
        assert_eq!(separate, [(0x1020, 0x1040), (0x1100, 0x1120), (0x2020, 0x2040), (0x2000, 0x3000)]);
        assert_eq!(batched, [(0x1020, 0x1120), (0x2020, 0x2040), (0x2000, 0x3000)]);
        assert_eq!(actual, expected);
    }

    #[cfg(windows)]
    #[test]
    fn marked_heap_reads_retry_exact_ranges_after_a_failed_snapshot() {
        let parts = [(0x1000, 0x1020, false), (0x1040, 0x1060, false), (0x1080, 0x10a0, false)];
        let mut reads = Vec::new();
        let mut seen = Vec::new();
        visit_heap_reads(
            &parts,
            &mut Vec::new(),
            true,
            |src, bytes| {
                let from = src as usize;
                let to = from + bytes.len();
                reads.push((from, to));
                bytes.fill((from >> 5) as u8);
                to <= 0x1040 || from >= 0x1060
            },
            |group, base, bytes| {
                assert_eq!(group.len(), 1);
                assert!(bytes.iter().all(|&b| b == (base >> 5) as u8));
                seen.push(group[0]);
            },
        );
        assert_eq!(reads, [(0x1000, 0x10a0), (0x1000, 0x1020), (0x1040, 0x1060), (0x1080, 0x10a0)]);
        assert_eq!(seen, [parts[0], parts[2]]);
    }

    /// A table made afresh for a draw holds the descriptors its shader
    /// moves halves through (`HostShader::half_views`), also past the range
    /// starts its used-resource entries give: with one entry for a range
    /// from dword 0 and a 16-bit float buffer view at dword 8, the table
    /// takes two dynamic slots, so the next allocation does not land on the
    /// view's.
    #[cfg(windows)]
    #[test]
    fn a_fresh_table_holds_the_half_views_past_its_range_starts() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let list = device.new_list().expect("a host list");
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 2,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let title = heap(h);
        let host_heap = title.host().expect("a host view heap");
        let (first, second) = (title.handle(0).unwrap(), title.handle(1).unwrap());
        // An R16G16B16A16_FLOAT buffer view of memory in the second slot.
        let memory = [0u64; 64];
        let address = memory.as_ptr() as u64;
        let resource = [1, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut words = [0u32; 16];
        words[..10].copy_from_slice(&[10, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
        words[10] = address as u32;
        words[11] = (address >> 32) as u32;
        create_placed_srv(std::ptr::null(), &resource, &words, second);
        assert!(view(second).as_ref().and_then(host::half_view).is_some());
        let mut state = crate::draw::State::default();
        state.set_heaps(&[h]);
        state.set_table(true, 1, first);
        let range = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 8,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let made = state.tables(&list, &[range], &[], &[(1, 8)], true);
        let [(1, offset)] = made[..] else {
            panic!("one fresh table for root parameter 1, not {made:?}");
        };
        assert_ne!(offset, u32::MAX, "the table found no dynamic slots");
        let next = host_heap.dynamic(1).expect("a dynamic slot");
        host_heap.release(next, 1);
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        assert_eq!(
            next,
            offset / 32 + 2,
            "the next allocation took the table's second slot"
        );
    }

    #[cfg(windows)]
    #[test]
    fn selected_heap_buffer_prepares_only_the_slot_for_the_current_root_constant() {
        use victory_shader::{HwStage, NativeProgram, RootParam, RootType};
        let Some(device) = crate::host::host() else {
            return;
        };
        let list = device.new_list().expect("a host list");
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 2,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, Placement { address: 0, size: 0 }, &mut h), S_OK);
        let title = heap(h);
        let host_heap = title.host().expect("a host view heap");
        let mut state = crate::draw::State::default();
        state.set_heaps(&[h]);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 5,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 6,
                    slot: 4,
                },
                RootParam {
                    root: RootType::ResourceHeap,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 10,
                    slot: 0,
                },
            ],
            used: Vec::new(),
            io: Default::default(),
            code: [0x8f08_850eu32, 0xbe93_0380, 0xf408_0209, 0x1000_0000, 0xe000_2000, 0x8002_0400, 0xbf81_0000]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        };
        let reads = victory_shader::resource::root_heap_reads(&native).expect("a root-indexed read");
        let memory = [0u64; 64];
        let address = memory.as_ptr() as u64;
        crate::shadow::register(address as usize, address, 512);
        let resource = [1, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut words = [0u32; 16];
        words[..10].copy_from_slice(&[10, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
        words[10] = address as u32;
        words[11] = (address >> 32) as u32;
        let keys = [0, 1].map(|index| {
            let handle = title.handle(index).unwrap();
            create_placed_srv(std::ptr::null(), &resource, &words, handle);
            view_and_key(handle).unwrap().1
        });
        let results = [1, 0, 2].map(|index| {
            // This heap has only buffers. Keep the fixture from draining the
            // texture pass's shared notifications during other tests.
            host_heap.texture_pass_frame.store(
                crate::frame::current(),
                std::sync::atomic::Ordering::Relaxed,
            );
            list.begin_command();
            state.set_constants(false, 4, &[index], 0);
            (
                state.selected_heap_buffers(&list, &reads, false),
                [0, 1].map(|i| host_heap.is_made_key(i, keys[i as usize])),
            )
        });
        let gpu = host_heap.strides_gpu();
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        crate::shadow::unregister(address as usize, address);
        assert!(gpu.is_some());
        assert_eq!(results, [(gpu, [false, true]), (gpu, [true, true]), (None, [true, true])]);
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
            // Replacing a previously mirrored sampler with a zero record
            // must clear its made slot, unlike a zero record never seen.
            unsafe { memory.cast::<u8>().add(5 * 16).write_bytes(0, 16) };
            sync_heaps();
            assert!(!host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// Renderer port #2: in a heap whose slots are marked, a record copied
    /// in as bytes is made at the next sync when its slot was marked (as the
    /// title's patched stores and its copies mark them), without asking the
    /// write watch for the page.
    #[test]
    fn marked_records_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let _turn = crate::port_descriptors::TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: plain allocation for the test.
        let memory = unsafe {
            VirtualAlloc(std::ptr::null(), crate::watch::PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        };
        assert!(!memory.is_null());
        let desc = HeapDesc { kind: VIEWS_KIND, count: 64, flags: SHADER_VISIBLE, nodes: 1 };
        let placement = Placement { address: memory as u64, size: 64 * 32 };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        assert!(crate::port_descriptors::adopt_for_test(memory as u64, 64));
        assert!(crate::port_descriptors::adopted(memory as u64));
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 4];
            let source = elsewhere.as_mut_ptr() as u64;
            // A view made at once (a buffer view waits for a draw).
            create_srv(std::ptr::null(), std::ptr::null(), std::ptr::null(), source);
            // SAFETY: the heap slot and source both hold 32 descriptor bytes.
            unsafe { std::ptr::copy_nonoverlapping(source as *const u8, memory.cast::<u8>().add(5 * 32), 32) };
            assert!(!host.made(5));
            crate::port_descriptors::mark(memory as u64 + 5 * 32);
            sync_heaps();
            assert!(host.made(5), "the marked slot is made");
            // Its mark was taken: nothing is left to take.
            assert_eq!(crate::port_descriptors::take(memory as u64), Some(Vec::new()));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        assert!(!crate::port_descriptors::adopted(memory as u64), "the heap went");
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// Shader page tables: a view slot's last 16 bytes hold the console's
    /// descriptor of the buffer it views (zeros for a texture), and nothing
    /// is written there with the switch off.
    #[cfg(windows)]
    #[test]
    fn view_slots_carry_buffer_descriptors_with_shader_pages() {
        // Format, resource level 1, bounds check: 3 by bytes, 1 by index.
        let word3 = |format: u32, bounds: u32| 0xFAC | format << 12 | 1 << 24 | bounds << 28;
        let null = std::ptr::null();
        let slots = [u64::MAX; 4];
        let at = slots.as_ptr() as u64;
        // SAFETY: a slot of 32 bytes above.
        let tail = || unsafe { *((at + 16) as *const [u32; 4]) };
        let cbv = [0x2345_6780, 0x12, 768, 0];
        TEST_SHADER_PAGES.set(Some(false));
        create_cbv(null, &cbv, at);
        assert_eq!(tail(), [u32::MAX; 4], "nothing past the record with the switch off");
        TEST_SHADER_PAGES.set(Some(true));
        create_cbv(null, &cbv, at);
        assert_eq!(tail(), [0x2345_6780, 0x12, 768, word3(22, 3)]);
        // A structured view of placed memory: 40 elements of 12 bytes from
        // element 3 of a buffer at 0x7_0000_1000.
        let mut resource = [0u32; 14];
        resource[0] = 1;
        let mut desc = [0u32; 16];
        desc[1] = 1; // buffer
        desc[2] = 0x1688; // default channel mapping
        (desc[4], desc[6], desc[7]) = (3, 40, 12);
        (desc[10], desc[11]) = (0x1000, 7);
        create_placed_srv(null, &resource, &desc, at);
        let base = 0x7_0000_1000u64 + 3 * 12;
        assert_eq!(tail(), [base as u32, 7 | 12 << 16, 40, word3(22, 1)]);
        // The same as a raw view: bytes, no stride.
        desc[0] = 39; // R32_TYPELESS
        (desc[4], desc[6], desc[7], desc[8]) = (2, 64, 0, 1);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(tail(), [0x1008, 7, 256, word3(22, 3)]);
        // Typed, R8G8B8A8_UNORM: 4-byte elements, the console's 8_8_8_8_UNORM.
        desc[0] = 28;
        (desc[4], desc[6], desc[8]) = (1, 10, 0);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(tail(), [0x1004, 7 | 4 << 16, 10, word3(56, 1)]);
        // A view of no buffer: zeros.
        create_srv(null, std::ptr::null_mut(), std::ptr::null(), at);
        assert_eq!(tail(), [0; 4]);
        TEST_SHADER_PAGES.set(None);
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        // A made-up resource: no console descriptor is made from it
        // (`VICTORY_SHADER_PAGES` would read the resource).
        TEST_SHADER_PAGES.set(Some(false));
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
        TEST_SHADER_PAGES.set(None);
    }

    #[cfg(windows)]
    #[test]
    fn scalar_heap_addresses_follow_title_descriptor_creation_copies_and_reuse() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;

        let Some(_) = crate::host::host() else { return };
        let null = std::ptr::null();
        let mut object = null;
        let desc = HeapDesc { kind: 0, count: 6, flags: 1, nodes: 0 };
        assert_eq!(create(desc, Placement { address: 0, size: 0 }, &mut object), S_OK);
        let title = heap(object);
        let gpu = title.host().unwrap();
        let slot = |index| title.handle(index).unwrap();

        // The null-resource RTAS description captured from the City heap.
        let mut acceleration = [0, 11, 5768, 0, 1608386816, 13, 0, 0, 0, 0];
        let tlas = u64::from(acceleration[4]) | u64::from(acceleration[5]) << 32;
        create_srv(null, null, &acceleration, slot(1));
        copy_simple(null, 1, slot(2), slot(1), 0);

        // A placed typed buffer with FirstElement = 2 reads eight bytes in.
        let backing = [0u64; 8];
        let base = backing.as_ptr() as u64;
        let mut resource = [0; 14];
        resource[0] = 1;
        resource[4] = 64;
        let mut placed = [0; 16];
        placed[0] = 41; // R32_FLOAT
        placed[1] = 1; // BUFFER
        placed[4] = 2;
        placed[6] = 4;
        placed[10] = base as u32;
        placed[11] = (base >> 32) as u32;
        create_placed_srv(null, &resource, &placed, slot(3));

        let table = gpu.address_buffer(title).unwrap();
        let contents = || unsafe {
            // SAFETY: this read maps the eight u64 words allocated for the six-slot heap.
            let mut data = std::ptr::null_mut();
            table.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 64 }), Some(&mut data)).unwrap();
            let words = data.cast::<[u64; 8]>().read_volatile();
            table.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            words
        };
        assert_eq!(contents(), [6, 0, 0, tlas, tlas, base + 8, 0, 0]);
        assert_eq!(&*gpu.acceleration_addresses(), [tlas]);
        acceleration[4] += 256;
        create_srv(null, null, &acceleration, slot(1));
        copy_simple(null, 1, slot(4), slot(3), 0);
        copy_simple(null, 1, slot(3), slot(0), 0); // untagged, deferred source
        create_srv(null, null, null.cast(), slot(2));
        assert_eq!(contents(), [6, 0, 0, tlas + 256, 0, 0, base + 8, 0]);
        assert_eq!(&*gpu.acceleration_addresses(), [tlas + 256]);
        assert_eq!(release(object), 0);
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }
}
