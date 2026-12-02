//! Per-stage CPU timing for command list recording and submission preparation.
//!
//! Off by default (`VICTORY_RECORD_TIMING=1` enables it in any build, including
//! release builds without `diagnostics`). When disabled, every measurement
//! compiles down to a single relaxed `OnceLock` check with no allocations or
//! clock reads.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Whether per-stage recording CPU timing is enabled (`VICTORY_RECORD_TIMING=1`,
/// off by default).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_from(std::env::var("VICTORY_RECORD_TIMING").ok().as_deref()))
}

pub(crate) fn enabled_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Whether parallel command-list recording fast paths (shared RwLock reads,
/// lock-free descriptor mirroring, bitmap dynamic allocation) are enabled
/// (`VICTORY_RECORD_PARALLEL=1`, off by default).
pub(crate) fn record_parallel() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        record_parallel_from(std::env::var("VICTORY_RECORD_PARALLEL").ok().as_deref().or(Some("1")))
    })
}

pub(crate) fn record_parallel_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[derive(Clone, Copy)]
#[repr(usize)]
#[allow(clippy::enum_variant_names)]
pub(crate) enum Stage {
    DrawCall = 0,
    DispatchCall = 1,
    SetTargetsCall = 2,
    StateSetCall = 3,
    DescriptorWriteCall = 4,
    PipelineLookup = 5,
    BindHeader = 6,
    TablesNonFresh = 7,
    TablesHash = 8,
    TablesHit = 9,
    TablesAllocMake = 10,
    UserData = 11,
    RootViews = 12,
    VertexIndex = 13,
    TargetsState = 14,
    IndirectBound = 15,
    LockWait = 16,
    SubmitAskOnce = 17,
    SubmitCopyFill = 18,
    SubmitRefresh = 19,
    SubmitTexture = 20,
    SubmitSnapshots = 21,
    SubmitCardBefore = 22,
    SubmitPrelude = 23,
    RootHeapBuffers = 24,
    RootTable = 25,
    RootFind = 26,
    RefreshMaterialize = 27,
    RefreshWatch = 28,
    RefreshCopy = 29,
    AskKernel = 30,
    AskSettle = 31,
    WatchView = 32,
    WatchKernel = 33,
    RootTableStrides = 34,
    RootSelectedHeapBuffers = 35,
    HeapBufferSetup,
    HeapBufferCandidates,
    HeapBufferDeviceCheck,
    HeapBufferScan,
    HeapBufferApply,
    HeapBufferFrameSpans,
    HeapBufferRefresh,
    HeapBufferReadSync,
    HeapBufferTextures,
    HeapBufferFinish,
    HeapBufferMirrorSample,
    HeapBufferCopySample,
    SubmitBeforePrepare,
    SubmitPrepareWall,
    SubmitRefreshPlan,
    SubmitStaleScan,
    SubmitStaleStage,
    SubmitFrontPlan,
    SubmitFrontRefresh,
    SubmitDeferred,
    SubmitFinalize,
    SubmitQueue,
    SubmitLock,
    SubmitCardSteps,
    SubmitDependencies,
    SubmitHeapBegin,
    SubmitSweep,
    SubmitWaitingViews,
    SubmitHeapWait,
    SubmitPublishViews,
    SubmitDeferredSteps,
    SubmitDeferredFlush,
    SubmitDeferredTextures,
    SubmitDeferredHost,
    SubmitDeferredCopy,
    HeapSyncRead,
    HeapSyncMirror,
    HeapSyncApply,
    HeapSyncWall,
    /// Inside the tables made afresh (`TablesAllocMake`), by entry: the
    /// dynamic slots taken, constants bound, resident textures brought up to
    /// date, host slots made, the reads told to the list, and the title's
    /// slots told as tabled and mirrored.
    TablesTake,
    TablesConstant,
    TablesResident,
    TablesMake,
    TablesReadable,
    TablesTitleSlot,
    RefreshCopyMemcpy,
    RefreshCopyDiff,
    HeapApplySlot,
    HeapApplyDecode,
    HeapApplyMetadata,
    HeapApplyMake,
    HeapApplyCreate,
    HeapApplyCopy,
    HeapApplyLock,
    HeapApplySharedLock,
    HeapApplyAudit,
    HeapApplyReuseNull,
    HeapJoinedCapture,
    HeapJoinedFinish,
    HeapJoinedFlush,
    HeapJoinedDecode,
    HeapJoinedPlan,
    HeapJoinedLock,
    HeapJoinedPrevious,
    HeapJoinedMetadata,
    HeapJoinedMetadataLock,
    HeapJoinedWriteOrder,
    HeapJoinedWrite,
    HeapJoinedPublish,
    HeapJoinedBufferChanges,
    HeapJoinedRetire,
    HeapJoinedAliases,
    HeapJoinedFallback,
    HeapJoinedFallbackLock,
    HeapJoinedAudit,
    HeapJoinedAuditReport,
    SubmitDeferredCpuCopy,
    SubmitDeferredFill,
    SubmitDeferredCopyPreFlush,
    SubmitDeferredRefreshAdd,
    SubmitDeferredGpuWrite,
    SubmitDeferredGpuWriteCollect,
    SubmitDeferredGpuWriteDeclare,
    SubmitDeferredGpuWriteRefresh,
    SubmitDeferredTexSetup,
    SubmitDeferredFillSetup,
    SubmitDeferredFillLaunch,
    SubmitDeferredCopySetup,
    SubmitDeferredRunSetup,
    SubmitDeferredFinalFlush,
    WatchReadLock,
    WatchCoverage,
    WatchCleanNotes,
    WatchAnswerNotes,
    WatchAskingHold,
    WatchGuardLookup,
    SubmitPreludePlan,
    SubmitPreludeRecord,
    SubmitCardDeclared,
    SubmitCardDirty,
    SubmitCardRecord,
    SubmitCardPlan,
    SubmitCardStepsScan,
    SubmitCardStepsRecord,
    SubmitQueueExecute,
    SubmitQueueBook,
    SubmitPlanFold,
    SubmitPlanAsked,
    SubmitStalePrep,
    SubmitStaleSetup,
    SubmitStaleScanWork,
    SubmitStaleCollect,
    SubmitFrontSetup,
    SubmitFrontAskAhead,
    SubmitFrontExecute,
}

const STAGE_COUNT: usize = Stage::SubmitFrontExecute as usize + 1;

static CALLS: [AtomicU64; STAGE_COUNT] = [const { AtomicU64::new(0) }; STAGE_COUNT];
static NS: [AtomicU64; STAGE_COUNT] = [const { AtomicU64::new(0) }; STAGE_COUNT];
static DEFERRED_FLUSH_RANGES: AtomicU64 = AtomicU64::new(0);
static DEFERRED_FLUSH_BYTES: AtomicU64 = AtomicU64::new(0);
static DEFERRED_FLUSH_JOINABLE: AtomicU64 = AtomicU64::new(0);
static PREP_WATCH_PARALLEL_FLUSHES: AtomicU64 = AtomicU64::new(0);
static PREP_WATCH_SMALL_PARALLEL_FLUSHES: AtomicU64 = AtomicU64::new(0);
static PREP_WATCH_ASK_AHEAD_SKIPPED: AtomicU64 = AtomicU64::new(0);
static PREP_REST_COUNTERS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static REFRESH_COPY_COUNT: AtomicU64 = AtomicU64::new(0);
static REFRESH_COPY_BYTES: AtomicU64 = AtomicU64::new(0);
static REFRESH_COPY_WRITTEN_BYTES: AtomicU64 = AtomicU64::new(0);
static REFRESH_COPY_SUB_4K: AtomicU64 = AtomicU64::new(0);
static REFRESH_COPY_MAX_BYTES: AtomicU64 = AtomicU64::new(0);
static PLAN_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[inline]
pub(crate) fn add_plan_stats(steps: u64, shadows: u64, asked_spans: u64) {
    if !enabled() {
        return;
    }
    if steps != 0 {
        PLAN_STATS[0].fetch_add(steps, Ordering::Relaxed);
    }
    if shadows != 0 {
        PLAN_STATS[1].fetch_add(shadows, Ordering::Relaxed);
    }
    if asked_spans != 0 {
        PLAN_STATS[2].fetch_add(asked_spans, Ordering::Relaxed);
    }
}

fn take_plan_stats() -> [u64; 3] {
    std::array::from_fn(|i| PLAN_STATS[i].swap(0, Ordering::Relaxed))
}

/// Per-submission counters for `snapshots and card setup` reported on the
/// `submit preparation wall` line when `VICTORY_RECORD_TIMING=1`.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum CardSetupStat {
    SnapCalls = 0,
    SnapBytes = 1,
    SnapAllocs = 2,
    CardBeforeCalls = 3,
    CardDirtyScanned = 4,
    CardDirtyCopies = 5,
    CardDirtyBytes = 6,
    CardGpuWriteSteps = 7,
    CardSidesCalls = 8,
    CardAllocs = 9,
    CardListsMade = 10,
    CardListsReused = 11,
    CardFencesMade = 12,
    CardBuffersMade = 13,
    CardBuffersBytes = 14,
    CardUploadReused = 15,
}

const CARD_SETUP_STAT_COUNT: usize = CardSetupStat::CardUploadReused as usize + 1;
static CARD_SETUP: [AtomicU64; CARD_SETUP_STAT_COUNT] =
    [const { AtomicU64::new(0) }; CARD_SETUP_STAT_COUNT];

#[cfg(test)]
thread_local! {
    static TRACK_CARD_SETUP_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
pub(crate) fn tracking_card_setup() -> bool {
    #[cfg(test)]
    if TRACK_CARD_SETUP_IN_TEST.get() {
        return true;
    }
    enabled()
}

#[inline]
pub(crate) fn add_card_setup(stat: CardSetupStat, count: u64) {
    if count != 0 && tracking_card_setup() {
        CARD_SETUP[stat as usize].fetch_add(count, Ordering::Relaxed);
    }
}

pub(crate) fn take_card_setup() -> [u64; CARD_SETUP_STAT_COUNT] {
    std::array::from_fn(|i| CARD_SETUP[i].swap(0, Ordering::Relaxed))
}

#[cfg(test)]
pub(crate) static CARD_SETUP_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn with_card_setup_tracking_for_test<R>(f: impl FnOnce() -> R) -> R {
    let _guard = CARD_SETUP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = TRACK_CARD_SETUP_IN_TEST.replace(true);
    let result = f();
    TRACK_CARD_SETUP_IN_TEST.set(prev);
    result
}

/// Per-thread recording totals `(thread_id, ns, calls)`.
static THREADS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());

thread_local! {
    static UNSENT: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

pub(crate) struct Scope {
    stage: Stage,
    started: Option<Instant>,
}

impl Scope {
    #[inline]
    pub(crate) fn begin(stage: Stage) -> Self {
        Self {
            stage,
            started: enabled().then(Instant::now),
        }
    }

    #[inline]
    pub(crate) fn begin_if(stage: Stage, measure: bool) -> Self {
        Self {
            stage,
            started: measure.then(Instant::now),
        }
    }
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        if let Some(started) = self.started {
            add(self.stage, started.elapsed().as_nanos() as u64);
        }
    }
}

pub(crate) const HEAP_APPLY_SAMPLE_RATE: u64 = 16;

/// Detailed per-slot probes are opt-in for joined apply. The run-level wall
/// breakdown can be collected independently to measure the probe overhead.
#[cfg(windows)]
pub(crate) fn heap_joined_detail() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled() && *ON.get_or_init(|| std::env::var_os("VICTORY_MIRROR_APPLY_DETAIL").is_some_and(|v| v == "1"))
}

#[cfg(windows)]
pub(crate) fn heap_joined_profile() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled() && *ON.get_or_init(|| std::env::var_os("VICTORY_MIRROR_APPLY_PROFILE").is_some_and(|v| v == "1"))
}

#[cfg(windows)]
pub(crate) fn take_heap_joined_profile() -> [u64; 19] {
    use Stage::*;
    [
        HeapJoinedCapture, HeapJoinedFinish, HeapJoinedFlush, HeapJoinedDecode, HeapJoinedPlan,
        HeapJoinedLock, HeapJoinedPrevious, HeapJoinedMetadata, HeapJoinedWriteOrder, HeapJoinedWrite,
        HeapJoinedPublish, HeapJoinedBufferChanges, HeapJoinedRetire, HeapJoinedAliases,
        HeapJoinedFallback, HeapJoinedAudit, HeapJoinedAuditReport, HeapJoinedMetadataLock,
        HeapJoinedFallbackLock,
    ].map(|stage| take_stage(stage).1)
}

static HEAP_APPLY_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

thread_local! {
    static HEAP_APPLY_SEQUENCE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static HEAP_APPLY_STAGE: std::cell::Cell<Option<Stage>> = const { std::cell::Cell::new(None) };
    static HEAP_APPLY_CALLS: std::cell::Cell<Option<[u64; 4]>> = const { std::cell::Cell::new(None) };
}

/// Publish exact slot and driver-call counts once per nonempty snapshot.
pub(crate) struct HeapApplyRange(bool);

impl HeapApplyRange {
    pub(crate) fn begin(timing: bool, slots: usize) -> Self {
        Self::start(timing && slots != 0, slots)
    }

    pub(crate) fn driver_calls(timing: bool) -> Self {
        Self::start(timing, 0)
    }

    fn start(active: bool, slots: usize) -> Self {
        if active {
            HEAP_APPLY_CALLS.set(Some([slots as u64, 0, 0, 0]));
        }
        Self(active)
    }
}

impl Drop for HeapApplyRange {
    fn drop(&mut self) {
        if self.0 && let Some(counts) = HEAP_APPLY_CALLS.take() {
            for (counter, count) in HEAP_APPLY_COUNTS.iter().zip(counts) {
                if count != 0 {
                    counter.fetch_add(count, Ordering::Relaxed);
                }
            }
        }
    }
}

/// Time each phase on a different one in sixteen changed slots. This keeps
/// the timers for nested phases out of the enclosing phase's samples.
pub(crate) struct HeapApplySample(bool);

impl HeapApplySample {
    #[inline]
    pub(crate) fn begin(timing: bool) -> Self {
        Self::enter(Self::phase(timing))
    }

    #[inline]
    pub(crate) fn phase(timing: bool) -> Option<Stage> {
        if !timing {
            return None;
        }
        HEAP_APPLY_SEQUENCE.with(|sequence| {
            let next = sequence.get().wrapping_add(1);
            sequence.set(next);
            const PHASES: [Stage; 8] = [
                Stage::HeapApplySlot, Stage::HeapApplyDecode, Stage::HeapApplyMetadata,
                Stage::HeapApplyMake, Stage::HeapApplyCreate, Stage::HeapApplyCopy,
                Stage::HeapApplyLock, Stage::HeapApplyAudit,
            ];
            // Rotate each phase's position across blocks to vary the sampled kinds.
            let mask = HEAP_APPLY_SAMPLE_RATE - 1;
            let sample = (next ^ (next / HEAP_APPLY_SAMPLE_RATE)) & mask;
            PHASES.get(sample as usize).copied()
        })
    }

    #[inline]
    pub(crate) fn enter(phase: Option<Stage>) -> Self {
        if phase.is_some() {
            HEAP_APPLY_STAGE.set(phase);
        }
        Self(phase.is_some())
    }
}

impl Drop for HeapApplySample {
    #[inline]
    fn drop(&mut self) {
        if self.0 {
            HEAP_APPLY_STAGE.set(None);
        }
    }
}

#[inline]
pub(crate) fn heap_apply_step(stage: Stage) -> Scope {
    let call = match stage {
        Stage::HeapApplyCreate => Some(1),
        Stage::HeapApplyCopy => Some(2),
        Stage::HeapApplyReuseNull => Some(3),
        _ => None,
    };
    if let Some(call) = call && let Some(mut counts) = HEAP_APPLY_CALLS.get() {
        counts[call] += 1;
        HEAP_APPLY_CALLS.set(Some(counts));
    }
    Scope::begin_if(stage, heap_apply_sampled(stage))
}

#[inline]
pub(crate) fn heap_apply_sampled(stage: Stage) -> bool {
    HEAP_APPLY_STAGE.get().is_some_and(|phase| phase as usize == stage as usize)
}

pub(crate) fn take_heap_apply_counts() -> [u64; 4] {
    std::array::from_fn(|i| HEAP_APPLY_COUNTS[i].swap(0, Ordering::Relaxed))
}

#[inline]
pub(crate) fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

#[inline]
pub(crate) fn add(stage: Stage, ns: u64) {
    add_many(stage, 1, ns);
}

#[inline]
pub(crate) fn add_many(stage: Stage, calls: u64, ns: u64) {
    CALLS[stage as usize].fetch_add(calls, Ordering::Relaxed);
    NS[stage as usize].fetch_add(ns, Ordering::Relaxed);
}

#[inline]
pub(crate) fn add_since(stage: Stage, started: Option<Instant>) {
    if let Some(started) = started {
        add(stage, started.elapsed().as_nanos() as u64);
    }
}

/// Records one recording entry-point call on the current OS thread.
#[inline]
pub(crate) fn record_thread_call(started: Option<Instant>) {
    let Some(started) = started else {
        return;
    };
    let ns = started.elapsed().as_nanos() as u64;
    let (unsent_ns, unsent_calls) = UNSENT.with(|u| u.get());
    let (unsent_ns, unsent_calls) = (unsent_ns + ns, unsent_calls + 1);
    if unsent_ns < 2_000_000 {
        UNSENT.with(|u| u.set((unsent_ns, unsent_calls)));
        return;
    }
    UNSENT.with(|u| u.set((0, 0)));
    // SAFETY: a plain thread id query.
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let mut threads = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    match threads.iter_mut().find(|t| t.0 == tid) {
        Some(t) => {
            t.1 += unsent_ns;
            t.2 += unsent_calls;
        }
        None => threads.push((tid, unsent_ns, unsent_calls)),
    }
}

/// Acquires `mutex`, recording wait time in [`Stage::LockWait`] when `VICTORY_RECORD_TIMING=1`
/// and the lock is contended.
#[inline]
#[track_caller]
pub(crate) fn lock_timed<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    if !enabled() {
        return mutex.lock().unwrap_or_else(|e| e.into_inner());
    }
    if let Ok(guard) = mutex.try_lock() {
        return guard;
    }
    let started = Instant::now();
    let guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
    let ns = started.elapsed().as_nanos() as u64;
    add(Stage::LockWait, ns);
    note_site(std::panic::Location::caller(), ns);
    guard
}

/// Acquires a read guard on `rwlock`, recording wait time in [`Stage::LockWait`] when
/// `VICTORY_RECORD_TIMING=1` and the lock is contended.
#[inline]
#[track_caller]
pub(crate) fn read_timed<T>(rwlock: &std::sync::RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    if !enabled() {
        return rwlock.read().unwrap_or_else(|e| e.into_inner());
    }
    if let Ok(guard) = rwlock.try_read() {
        return guard;
    }
    let started = Instant::now();
    let guard = rwlock.read().unwrap_or_else(|e| e.into_inner());
    let ns = started.elapsed().as_nanos() as u64;
    add(Stage::LockWait, ns);
    note_site(std::panic::Location::caller(), ns);
    guard
}

/// Acquires a write guard on `rwlock`, recording wait time in [`Stage::LockWait`] when
/// `VICTORY_RECORD_TIMING=1` and the lock is contended.
#[inline]
#[track_caller]
pub(crate) fn write_timed<T>(rwlock: &std::sync::RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    if !enabled() {
        return rwlock.write().unwrap_or_else(|e| e.into_inner());
    }
    if let Ok(guard) = rwlock.try_write() {
        return guard;
    }
    let started = Instant::now();
    let guard = rwlock.write().unwrap_or_else(|e| e.into_inner());
    let ns = started.elapsed().as_nanos() as u64;
    add(Stage::LockWait, ns);
    note_site(std::panic::Location::caller(), ns);
    guard
}

/// Contended lock waits by where the lock was taken: (file, line) to
/// (waits, ns), since the last report.
static SITES: Mutex<Option<std::collections::HashMap<(&'static str, u32), (u64, u64)>>> = Mutex::new(None);

fn note_site(at: &'static std::panic::Location<'static>, ns: u64) {
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = sites.get_or_insert_with(Default::default).entry((at.file(), at.line())).or_default();
    e.0 += 1;
    e.1 += ns;
}

/// The six places whose locks were waited for longest since the last call.
fn take_sites(frames: f64) -> String {
    let taken = SITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = taken.into_iter().collect();
    all.sort_by_key(|(_, (_, ns))| std::cmp::Reverse(*ns));
    all.iter()
        .take(6)
        .map(|((file, line), (n, ns))| {
            let file = file
                .rsplit_once("/src/")
                .or_else(|| file.rsplit_once("\\src\\"))
                .map_or(*file, |(_, source)| source);
            format!("{file}:{line} {:.0} waits {:.1} ms", *n as f64 / frames, *ns as f64 / (1e6 * frames))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub(crate) fn take_stage(stage: Stage) -> (u64, u64) {
    let i = stage as usize;
    (
        CALLS[i].swap(0, Ordering::Relaxed),
        NS[i].swap(0, Ordering::Relaxed),
    )
}

/// Records ranges, bytes, and joinable count for a deferred refresh flush.
pub(crate) fn add_deferred_flush(ranges: u64, bytes: u64, joinable: u64) {
    DEFERRED_FLUSH_RANGES.fetch_add(ranges, Ordering::Relaxed);
    DEFERRED_FLUSH_BYTES.fetch_add(bytes, Ordering::Relaxed);
    DEFERRED_FLUSH_JOINABLE.fetch_add(joinable, Ordering::Relaxed);
}

fn take_deferred_flush() -> (u64, u64, u64) {
    (
        DEFERRED_FLUSH_RANGES.swap(0, Ordering::Relaxed),
        DEFERRED_FLUSH_BYTES.swap(0, Ordering::Relaxed),
        DEFERRED_FLUSH_JOINABLE.swap(0, Ordering::Relaxed),
    )
}

pub(crate) fn add_prep_watch_parallel_flush(small_2_3: bool) {
    PREP_WATCH_PARALLEL_FLUSHES.fetch_add(1, Ordering::Relaxed);
    if small_2_3 {
        PREP_WATCH_SMALL_PARALLEL_FLUSHES.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn add_prep_watch_ask_ahead_skipped() {
    PREP_WATCH_ASK_AHEAD_SKIPPED.fetch_add(1, Ordering::Relaxed);
}

fn take_prep_watch_counts() -> (u64, u64, u64) {
    (
        PREP_WATCH_PARALLEL_FLUSHES.swap(0, Ordering::Relaxed),
        PREP_WATCH_SMALL_PARALLEL_FLUSHES.swap(0, Ordering::Relaxed),
        PREP_WATCH_ASK_AHEAD_SKIPPED.swap(0, Ordering::Relaxed),
    )
}

#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum PrepRestStat {
    CopyFillBatches = 0,
    CopyFillOps = 1,
    AsyncFillBatches = 2,
    TexOverlapped = 3,
    ParallelPreludes = 4,
    ReusedAllocs = 5,
}

#[inline]
pub(crate) fn add_prep_rest(stat: PrepRestStat, count: u64) {
    if count == 0 {
        return;
    }
    #[cfg(test)]
    if TRACK_CARD_SETUP_IN_TEST.get() {
        PREP_REST_COUNTERS[stat as usize].fetch_add(count, Ordering::Relaxed);
        return;
    }
    if enabled() {
        PREP_REST_COUNTERS[stat as usize].fetch_add(count, Ordering::Relaxed);
    }
}

pub(crate) fn take_prep_rest_counts() -> [u64; 6] {
    std::array::from_fn(|i| PREP_REST_COUNTERS[i].swap(0, Ordering::Relaxed))
}

/// Records one refresh copy's requested bytes and written bytes when `VICTORY_RECORD_TIMING=1`.
pub(crate) fn add_refresh_copy(bytes: u64, written: u64) {
    if !enabled() {
        return;
    }
    REFRESH_COPY_COUNT.fetch_add(1, Ordering::Relaxed);
    REFRESH_COPY_BYTES.fetch_add(bytes, Ordering::Relaxed);
    REFRESH_COPY_WRITTEN_BYTES.fetch_add(written, Ordering::Relaxed);
    if bytes < 4096 {
        REFRESH_COPY_SUB_4K.fetch_add(1, Ordering::Relaxed);
    }
    REFRESH_COPY_MAX_BYTES.fetch_max(bytes, Ordering::Relaxed);
}

fn take_refresh_copy() -> (u64, u64, u64, u64, u64) {
    (
        REFRESH_COPY_COUNT.swap(0, Ordering::Relaxed),
        REFRESH_COPY_BYTES.swap(0, Ordering::Relaxed),
        REFRESH_COPY_WRITTEN_BYTES.swap(0, Ordering::Relaxed),
        REFRESH_COPY_SUB_4K.swap(0, Ordering::Relaxed),
        REFRESH_COPY_MAX_BYTES.swap(0, Ordering::Relaxed),
    )
}

/// Logs per-frame CPU recording and preparing breakdowns when `VICTORY_RECORD_TIMING=1`.
pub(crate) fn log(frames: f64) {
    if !enabled() {
        return;
    }
    let frames = frames.max(1.0);
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let cnt = |c: u64| c as f64 / frames;

    let (draws, draw_ns) = take_stage(Stage::DrawCall);
    let (dispatches, dispatch_ns) = take_stage(Stage::DispatchCall);
    let (targets, targets_ns) = take_stage(Stage::SetTargetsCall);
    let (states, state_ns) = take_stage(Stage::StateSetCall);
    let (descs, desc_ns) = take_stage(Stage::DescriptorWriteCall);
    let (waits, wait_ns) = take_stage(Stage::LockWait);

    let mut threads = std::mem::take(&mut *THREADS.lock().unwrap_or_else(|e| e.into_inner()));
    threads.sort_by_key(|t| std::cmp::Reverse(t.1));
    let top_threads: Vec<String> = threads
        .iter()
        .take(4)
        .map(|&(tid, ns, calls)| format!("tid {tid}: {:.1} ms ({:.0})", ms(ns), cnt(calls)))
        .collect();

    tracing::info!(
        "record CPU/frame: draws {:.0} ({:.2} ms), dispatches {:.0} ({:.2} ms), set_targets {:.0} ({:.2} ms), \
         state {:.0} ({:.2} ms), descriptors {:.0} ({:.2} ms), contended locks {:.0} ({:.2} ms); threads={}: [{}]",
        cnt(draws),
        ms(draw_ns),
        cnt(dispatches),
        ms(dispatch_ns),
        cnt(targets),
        ms(targets_ns),
        cnt(states),
        ms(state_ns),
        cnt(descs),
        ms(desc_ns),
        cnt(waits),
        ms(wait_ns),
        threads.len(),
        top_threads.join(", "),
    );

    let (_, pipe_ns) = take_stage(Stage::PipelineLookup);
    let (_, bind_hdr_ns) = take_stage(Stage::BindHeader);
    let (nf_cnt, nf_ns) = take_stage(Stage::TablesNonFresh);
    let (hash_cnt, hash_ns) = take_stage(Stage::TablesHash);
    let (hit_cnt, hit_ns) = take_stage(Stage::TablesHit);
    let (make_cnt, make_ns) = take_stage(Stage::TablesAllocMake);
    let (_, ud_ns) = take_stage(Stage::UserData);
    let (_, rv_ns) = take_stage(Stage::RootViews);
    let (_, vi_ns) = take_stage(Stage::VertexIndex);
    let (_, ts_ns) = take_stage(Stage::TargetsState);
    let (ind_cnt, ind_ns) = take_stage(Stage::IndirectBound);

    tracing::info!(
        "record stages CPU/frame: pipeline {:.2} ms, bind_hdr {:.2} ms, \
         tables[nonfresh {:.0}: {:.2} ms, hash {:.0}: {:.2} ms, hit {:.0}: {:.2} ms, alloc+make {:.0}: {:.2} ms], \
         user_data {:.2} ms, root_views {:.2} ms, vb/ib {:.2} ms, targets_state {:.2} ms, indirect {:.0}: {:.2} ms",
        ms(pipe_ns),
        ms(bind_hdr_ns),
        cnt(nf_cnt),
        ms(nf_ns),
        cnt(hash_cnt),
        ms(hash_ns),
        cnt(hit_cnt),
        ms(hit_ns),
        cnt(make_cnt),
        ms(make_ns),
        ms(ud_ns),
        ms(rv_ns),
        ms(vi_ns),
        ms(ts_ns),
        cnt(ind_cnt),
        ms(ind_ns),
    );

    let (take_cnt, take_ns) = take_stage(Stage::TablesTake);
    let (const_cnt, const_ns) = take_stage(Stage::TablesConstant);
    let (res_cnt, res_ns) = take_stage(Stage::TablesResident);
    let (mk_cnt, mk_ns) = take_stage(Stage::TablesMake);
    let (rd_cnt, rd_ns) = take_stage(Stage::TablesReadable);
    let (ts_cnt, ts_ns2) = take_stage(Stage::TablesTitleSlot);
    tracing::info!(
        "tables made afresh CPU/frame, by step: slots taken {:.0}: {:.2} ms, constants bound {:.0}: {:.2} ms,          resident textures brought up to date {:.0}: {:.2} ms, host slots made {:.0}: {:.2} ms, reads told {:.0}: {:.2} ms,          title slots tabled and mirrored {:.0}: {:.2} ms",
        cnt(take_cnt),
        ms(take_ns),
        cnt(const_cnt),
        ms(const_ns),
        cnt(res_cnt),
        ms(res_ns),
        cnt(mk_cnt),
        ms(mk_ns),
        cnt(rd_cnt),
        ms(rd_ns),
        cnt(ts_cnt),
        ms(ts_ns2),
    );

    let (hb_cnt, hb_ns) = take_stage(Stage::RootHeapBuffers);
    let (ts_cnt, ts_ns) = take_stage(Stage::RootTableStrides);
    let (sel_cnt, sel_ns) = take_stage(Stage::RootSelectedHeapBuffers);
    let (rt_cnt, rt_ns) = take_stage(Stage::RootTable);
    let (rf_cnt, rf_ns) = take_stage(Stage::RootFind);
    tracing::info!(
        "root views CPU/frame: heap buffers {:.0}: {:.2} ms, table strides {:.0}: {:.2} ms, selected heap buffers {:.0}: {:.2} ms, root SRV tables {:.0}: {:.2} ms, root views found {:.0}: {:.2} ms; locks waited longest: {}",
        cnt(hb_cnt),
        ms(hb_ns),
        cnt(ts_cnt),
        ms(ts_ns),
        cnt(sel_cnt),
        ms(sel_ns),
        cnt(rt_cnt),
        ms(rt_ns),
        cnt(rf_cnt),
        ms(rf_ns),
        take_sites(frames)
    );
    let heap_steps = [
        ("setup", Stage::HeapBufferSetup),
        ("candidates", Stage::HeapBufferCandidates),
        ("device check", Stage::HeapBufferDeviceCheck),
        ("scan slots", Stage::HeapBufferScan),
        ("apply updates", Stage::HeapBufferApply),
        ("frame spans", Stage::HeapBufferFrameSpans),
        ("record refreshes", Stage::HeapBufferRefresh),
        ("UAV read sync", Stage::HeapBufferReadSync),
        ("textures", Stage::HeapBufferTextures),
        ("finish", Stage::HeapBufferFinish),
    ];
    let mut total_ns = 0;
    let steps = heap_steps.map(|(name, stage)| {
        let (calls, ns) = take_stage(stage);
        total_ns += ns;
        (name, calls, ns)
    });
    let (mirrors, mirror_ns) = take_stage(Stage::HeapBufferMirrorSample);
    let (copies, copy_ns) = take_stage(Stage::HeapBufferCopySample);
    if hb_cnt != 0 {
        let us_per_call = |ns: u64| ns as f64 / (1e3 * hb_cnt as f64);
        let steps = steps.map(|(name, calls, ns)| format!("{name} {:.0}: {:.2} ms", cnt(calls), ms(ns)));
        tracing::info!(
            "heap buffer call steps CPU/frame: {}; steps {:.2} us/call, root {:.2} us/call",
            steps.join(", "),
            us_per_call(total_ns),
            us_per_call(hb_ns),
        );
        tracing::info!(
            "heap buffer scan samples CPU/frame (1 in 16 candidates, nested in scan slots): mirror {:.0} samples, {:.2} ms estimated; copy lookup {:.0} samples, {:.2} ms estimated",
            cnt(mirrors),
            ms(mirror_ns * 16),
            cnt(copies),
            ms(copy_ns * 16),
        );
    }
    let (_, ask_ns) = take_stage(Stage::SubmitAskOnce);
    let (_, copy_ns) = take_stage(Stage::SubmitCopyFill);
    let (_, ref_ns) = take_stage(Stage::SubmitRefresh);
    let (_, tex_ns) = take_stage(Stage::SubmitTexture);
    let (_, snap_ns) = take_stage(Stage::SubmitSnapshots);
    let (_, card_ns) = take_stage(Stage::SubmitCardBefore);
    let (_, prel_ns) = take_stage(Stage::SubmitPrelude);
    let (mat_cnt, mat_ns) = take_stage(Stage::RefreshMaterialize);
    let (watch_cnt, watch_ns) = take_stage(Stage::RefreshWatch);
    let (rcopy_cnt, rcopy_ns) = take_stage(Stage::RefreshCopy);
    let (_, rcopy_memcpy_ns) = take_stage(Stage::RefreshCopyMemcpy);
    let (_, rcopy_diff_ns) = take_stage(Stage::RefreshCopyDiff);
    let rcopy_bookkeeping_ns = rcopy_ns.saturating_sub(rcopy_memcpy_ns + rcopy_diff_ns);
    let (rcopy_copies, rcopy_bytes, rcopy_written, rcopy_sub_4k, rcopy_max) = take_refresh_copy();
    let rcopy_avg_kb = if rcopy_copies > 0 {
        rcopy_bytes as f64 / rcopy_copies as f64 / 1024.0
    } else {
        0.0
    };
    let rcopy_max_kb = rcopy_max as f64 / 1024.0;
    let (ask_subs, kernel_ns) = take_stage(Stage::AskKernel);
    let (_, settle_ns) = take_stage(Stage::AskSettle);
    let [ao_calls, ao_pages, ao_clean, ao_unused_ranges, ao_unused_pages] =
        crate::watch::ask_once_counters();
    let ao_parallel_groups = crate::watch::ask_once_parallel_groups();
    let subs = ask_subs.max(1) as f64;
    let calls_per_sub = ao_calls as f64 / subs;
    let parallel_groups_per_sub = ao_parallel_groups as f64 / subs;
    let pages_per_call = if ao_calls > 0 {
        ao_pages as f64 / ao_calls as f64
    } else {
        0.0
    };
    let clean_per_sub = ao_clean as f64 / subs;
    let unused_ranges_per_sub = ao_unused_ranges as f64 / subs;
    let unused_pages_per_sub = ao_unused_pages as f64 / subs;
    let (view_cnt, view_ns) = take_stage(Stage::WatchView);
    let (kern_cnt, kern_ns) = take_stage(Stage::WatchKernel);
    let (_, before_ns) = take_stage(Stage::SubmitBeforePrepare);
    let (_, wall_ns) = take_stage(Stage::SubmitPrepareWall);
    let (_, planning_ns) = take_stage(Stage::SubmitRefreshPlan);
    let (_, stale_ns) = take_stage(Stage::SubmitStaleScan);
    let (_, staging_ns) = take_stage(Stage::SubmitStaleStage);
    let (_, front_plan_ns) = take_stage(Stage::SubmitFrontPlan);
    let (_, front_ns) = take_stage(Stage::SubmitFrontRefresh);
    let (_, deferred_ns) = take_stage(Stage::SubmitDeferred);
    let (finalize_subs, finalize_ns) = take_stage(Stage::SubmitFinalize);
    let cs = take_card_setup();
    let fsubs = finalize_subs.max(1) as f64;
    let per_sub = |stat: CardSetupStat| cs[stat as usize] as f64 / fsubs;
    let kb_per_sub = |stat: CardSetupStat| cs[stat as usize] as f64 / (1024.0 * fsubs);
    let (_, queue_ns) = take_stage(Stage::SubmitQueue);
    let (_, lock_ns) = take_stage(Stage::SubmitLock);
    let (_, steps_ns) = take_stage(Stage::SubmitCardSteps);
    let (_, deps_ns) = take_stage(Stage::SubmitDependencies);
    let (_, heap_begin_ns) = take_stage(Stage::SubmitHeapBegin);
    let (_, sweep_ns) = take_stage(Stage::SubmitSweep);
    let (_, waiting_views_ns) = take_stage(Stage::SubmitWaitingViews);
    let (_, heap_wait_ns) = take_stage(Stage::SubmitHeapWait);
    let (_, publish_views_ns) = take_stage(Stage::SubmitPublishViews);
    let (_, deferred_steps_ns) = take_stage(Stage::SubmitDeferredSteps);
    let (flush_cnt, flush_ns) = take_stage(Stage::SubmitDeferredFlush);
    let (flush_ranges, flush_bytes, flush_joinable) = take_deferred_flush();
    let (pw_parallel_flushes, pw_small_parallel, pw_ask_ahead_skipped) = take_prep_watch_counts();
    let flush_ranges_per = if flush_cnt > 0 { flush_ranges as f64 / flush_cnt as f64 } else { 0.0 };
    let flush_kb_per = if flush_cnt > 0 { flush_bytes as f64 / flush_cnt as f64 / 1024.0 } else { 0.0 };
    let (_, deferred_tex_ns) = take_stage(Stage::SubmitDeferredTextures);
    let (_, deferred_host_ns) = take_stage(Stage::SubmitDeferredHost);
    let (_, deferred_copy_ns) = take_stage(Stage::SubmitDeferredCopy);
    let (d_cpu_copy_cnt, d_cpu_copy_ns) = take_stage(Stage::SubmitDeferredCpuCopy);
    let (d_fill_cnt, d_fill_ns) = take_stage(Stage::SubmitDeferredFill);
    let (_, d_copy_preflush_ns) = take_stage(Stage::SubmitDeferredCopyPreFlush);
    let (d_ref_add_cnt, d_ref_add_ns) = take_stage(Stage::SubmitDeferredRefreshAdd);
    let (d_gpu_write_cnt, d_gpu_write_ns) = take_stage(Stage::SubmitDeferredGpuWrite);
    let (_, d_gpu_collect_ns) = take_stage(Stage::SubmitDeferredGpuWriteCollect);
    let (_, d_gpu_declare_ns) = take_stage(Stage::SubmitDeferredGpuWriteDeclare);
    let (_, d_gpu_refresh_ns) = take_stage(Stage::SubmitDeferredGpuWriteRefresh);
    let (d_tex_setup_cnt, d_tex_setup_ns) = take_stage(Stage::SubmitDeferredTexSetup);
    let (d_fill_setup_cnt, d_fill_setup_ns) = take_stage(Stage::SubmitDeferredFillSetup);
    let (d_fill_launch_cnt, d_fill_launch_ns) = take_stage(Stage::SubmitDeferredFillLaunch);
    let (d_copy_setup_cnt, d_copy_setup_ns) = take_stage(Stage::SubmitDeferredCopySetup);
    let (d_run_setup_cnt, d_run_setup_ns) = take_stage(Stage::SubmitDeferredRunSetup);
    let (_, d_final_flush_ns) = take_stage(Stage::SubmitDeferredFinalFlush);
    let (_, prel_plan_ns) = take_stage(Stage::SubmitPreludePlan);
    let (_, prel_rec_ns) = take_stage(Stage::SubmitPreludeRecord);
    let (_, card_decl_ns) = take_stage(Stage::SubmitCardDeclared);
    let (_, card_dirty_ns) = take_stage(Stage::SubmitCardDirty);
    let (_, card_rec_ns) = take_stage(Stage::SubmitCardRecord);
    let (_, card_plan_ns) = take_stage(Stage::SubmitCardPlan);
    let (_, csteps_scan_ns) = take_stage(Stage::SubmitCardStepsScan);
    let (_, csteps_rec_ns) = take_stage(Stage::SubmitCardStepsRecord);
    let (_, q_exec_ns) = take_stage(Stage::SubmitQueueExecute);
    let (_, q_book_ns) = take_stage(Stage::SubmitQueueBook);
    let [pr_batches, pr_ops, pr_async_fills, pr_tex_ov, pr_preludes, pr_allocs] = take_prep_rest_counts();
    let (heap_reads, heap_read_ns) = take_stage(Stage::HeapSyncRead);
    let (heap_mirrors, heap_mirror_ns) = take_stage(Stage::HeapSyncMirror);
    let (heap_applies, heap_apply_ns) = take_stage(Stage::HeapSyncApply);
    let [heap_slots, heap_creates, heap_copies, heap_reused] = take_heap_apply_counts();
    let (_, heap_slot_ns) = take_stage(Stage::HeapApplySlot);
    let (heap_decodes, heap_decode_ns) = take_stage(Stage::HeapApplyDecode);
    let (_, heap_metadata_ns) = take_stage(Stage::HeapApplyMetadata);
    let (_, heap_make_ns) = take_stage(Stage::HeapApplyMake);
    let (_, heap_create_ns) = take_stage(Stage::HeapApplyCreate);
    let (_, heap_copy_ns) = take_stage(Stage::HeapApplyCopy);
    let (heap_locks, heap_lock_ns) = take_stage(Stage::HeapApplyLock);
    let (heap_shared_locks, heap_shared_lock_ns) = take_stage(Stage::HeapApplySharedLock);
    let (heap_audits, heap_audit_ns) = take_stage(Stage::HeapApplyAudit);
    let (_, heap_wall_ns) = take_stage(Stage::HeapSyncWall);

    tracing::info!(
        "submit preparing CPU/frame: ask_once {:.2} ms, copy/fill {:.2} ms, refresh {:.2} ms, \
         textures {:.2} ms, snapshots {:.2} ms, card_before {:.2} ms, prelude {:.2} ms",
        ms(ask_ns),
        ms(copy_ns),
        ms(ref_ns),
        ms(tex_ns),
        ms(snap_ns),
        ms(card_ns),
        ms(prel_ns),
    );
    tracing::info!(
        "submit preparing split per frame: ask_once = asking the kernel {:.2} ms ({:.1} calls/sub, {:.1} parallel groups/sub, {:.1} 64K pages/call, {:.1} guarded/published/sub, {:.1} unused ranges / {:.1} unused 64K pages/sub) + settles behind flights {:.2} ms;          refresh = copy-backs made first {:.0}: {:.2} ms, write-watch answers {:.0}: {:.2} ms, copying {:.0}: {:.2} ms ({:.0} copies, {:.2} MB [{:.2} MB written], avg {:.1} KB, max {:.1} KB, {:.0} <4KB; memcpy {:.2} ms, diff {:.2} ms, lookups/locks/bookkeeping {:.2} ms);          of the answers: views the guards answer {:.0}: {:.2} ms, waits for the journal's writer lock {:.0}: {:.2} ms",
        ms(kernel_ns),
        calls_per_sub,
        parallel_groups_per_sub,
        pages_per_call,
        clean_per_sub,
        unused_ranges_per_sub,
        unused_pages_per_sub,
        ms(settle_ns),
        cnt(mat_cnt),
        ms(mat_ns),
        cnt(watch_cnt),
        ms(watch_ns),
        cnt(rcopy_cnt),
        ms(rcopy_ns),
        cnt(rcopy_copies),
        rcopy_bytes as f64 / (1024.0 * 1024.0) / frames,
        rcopy_written as f64 / (1024.0 * 1024.0) / frames,
        rcopy_avg_kb,
        rcopy_max_kb,
        cnt(rcopy_sub_4k),
        ms(rcopy_memcpy_ns),
        ms(rcopy_diff_ns),
        ms(rcopy_bookkeeping_ns),
        cnt(view_cnt),
        ms(view_ns),
        cnt(kern_cnt),
        ms(kern_ns),
    );
    let accounted = planning_ns + kernel_ns + stale_ns + staging_ns + front_plan_ns + front_ns + deferred_ns + finalize_ns;
    tracing::info!(
        "submit preparation wall ms/frame (net of settles): {:.2} total, refresh plan {:.2}, write-watch prepass {:.2}, \
         stale scan {:.2}, stale upload staging {:.2}, front plan {:.2}, front refresh {:.2}, deferred steps and preludes {:.2}, \
         snapshots and card setup {:.2} (snaps {:.2} calls / {:.1} KB / {:.2} allocs per sub; card_before {:.2} calls/sub [{:.1} scanned, {:.1} dirty, {:.1} KB, {:.1} GpuWrite, {:.1} sides], objects/sub: {:.1} allocs, {:.2} lists made ({:.2} reused), {:.2} fences made, {:.2} buffers made ({:.1} KB, {:.2} upload reused)), \
         other {:.2}. Outside preparation: entry through descriptor sync {:.2}, late queue and bookkeeping {:.2}",
        ms(wall_ns),
        ms(planning_ns),
        ms(kernel_ns),
        ms(stale_ns),
        ms(staging_ns),
        ms(front_plan_ns),
        ms(front_ns),
        ms(deferred_ns),
        ms(finalize_ns),
        per_sub(CardSetupStat::SnapCalls),
        kb_per_sub(CardSetupStat::SnapBytes),
        per_sub(CardSetupStat::SnapAllocs),
        per_sub(CardSetupStat::CardBeforeCalls),
        per_sub(CardSetupStat::CardDirtyScanned),
        per_sub(CardSetupStat::CardDirtyCopies),
        kb_per_sub(CardSetupStat::CardDirtyBytes),
        per_sub(CardSetupStat::CardGpuWriteSteps),
        per_sub(CardSetupStat::CardSidesCalls),
        per_sub(CardSetupStat::CardAllocs),
        per_sub(CardSetupStat::CardListsMade),
        per_sub(CardSetupStat::CardListsReused),
        per_sub(CardSetupStat::CardFencesMade),
        per_sub(CardSetupStat::CardBuffersMade),
        kb_per_sub(CardSetupStat::CardBuffersBytes),
        per_sub(CardSetupStat::CardUploadReused),
        ms(wall_ns.saturating_sub(accounted)),
        ms(before_ns),
        ms(queue_ns),
    );
    tracing::info!(
        "submit entry wall ms/frame: {:.2} lock, {:.2} card steps, {:.2} dependency checks and waits, \
         {:.2} heap sync or kickoff, {:.2} sweep, {:.2} waiting views before preparation, {:.2} other. \
         Final preparation: {:.2} heap worker wait, {:.2} waiting and uploaded views",
        ms(lock_ns), ms(steps_ns), ms(deps_ns), ms(heap_begin_ns), ms(sweep_ns),
        ms(waiting_views_ns),
        ms(before_ns.saturating_sub(lock_ns + steps_ns + deps_ns + heap_begin_ns + sweep_ns + waiting_views_ns)),
        ms(heap_wait_ns), ms(publish_views_ns),
    );
    tracing::info!(
        "placed heap sync work per frame: {:.0} snapshot reads {:.2} ms, {:.0} snapshots scanned and mirrored {:.2} ms, {:.2} ms finding ranges and other",
        cnt(heap_reads), ms(heap_read_ns), cnt(heap_mirrors), ms(heap_mirror_ns),
        ms(heap_wall_ns.saturating_sub(heap_read_ns + heap_mirror_ns)),
    );
    if heap_applies > 0 && heap_slots == 0 {
        tracing::info!(
            "placed heap range mirror ms/frame: {:.2} scan and compare, {:.2} apply and audit reporting",
            ms(heap_mirror_ns.saturating_sub(heap_apply_ns)), ms(heap_apply_ns),
        );
    }
    if heap_applies > 0 && heap_slots > 0 {
        let sampled_ms = |ns| ms(ns * HEAP_APPLY_SAMPLE_RATE);
        let sampled_count = |n| cnt(n * HEAP_APPLY_SAMPLE_RATE);
        tracing::info!(
            "placed heap range mirror ms/frame: {:.2} scan and compare, {:.2} apply and audit reporting; \
             apply detail (time sampled 1 in 16 changed slots): {:.0} slots processed in {:.2} ms \
             (including {:.0} decoded in {:.2} ms, {:.2} ms metadata, {:.2} ms making views); \
             {:.0} Create*View or CreateSampler calls {:.2} ms, {:.0} CopyDescriptorsSimple calls/slots {:.2} ms, \
             ~{:.0} lock acquisitions {:.2} ms (nested), ~{:.0} audit calls {:.2} ms, {:.0} identical null writes skipped",
            ms(heap_mirror_ns.saturating_sub(heap_apply_ns)), ms(heap_apply_ns),
            cnt(heap_slots), sampled_ms(heap_slot_ns), sampled_count(heap_decodes), sampled_ms(heap_decode_ns),
            sampled_ms(heap_metadata_ns), sampled_ms(heap_make_ns), cnt(heap_creates), sampled_ms(heap_create_ns),
            cnt(heap_copies), sampled_ms(heap_copy_ns), sampled_count(heap_locks) + cnt(heap_shared_locks),
            sampled_ms(heap_lock_ns) + ms(heap_shared_lock_ns),
            sampled_count(heap_audits), sampled_ms(heap_audit_ns), cnt(heap_reused),
        );
    }
    #[cfg(windows)]
    if heap_joined_profile() {
        let [capture, finish, flush, decode, plan, lock, previous, metadata, order, write, publish,
            buffers, retire, aliases, fallback, audit, report, metadata_lock, fallback_lock] =
            take_heap_joined_profile();
        let accounted = decode + plan + lock + previous + metadata + order + write + publish
            + buffers + retire + aliases + fallback + audit;
        tracing::info!(
            "placed heap joined wall ms/frame (slot probes {}): {:.2} capture (including unchanged records), \
             {:.2} flush, {:.2} audit reporting, {:.2} finish outside flush; flush split: {:.2} decode, \
             {:.2} plan, {:.2} made shard acquisition, {:.2} previous views, {:.2} metadata and staging ({:.2} shared locks), \
             {:.2} write ordering, {:.2} descriptor writes and join, {:.2} kept slots and keys, \
             {:.2} buffer change publication, {:.2} retirement, {:.2} alias clears, {:.2} ordinary fallback ({:.2} made lock), \
             {:.2} audit collection, {:.2} other flush work",
            heap_joined_detail(), ms(capture), ms(flush), ms(report), ms(finish), ms(decode), ms(plan),
            ms(lock), ms(previous), ms(metadata), ms(metadata_lock), ms(order), ms(write), ms(publish),
            ms(buffers), ms(retire), ms(aliases), ms(fallback), ms(fallback_lock), ms(audit),
            ms(flush.saturating_sub(accounted)),
        );
    }
    let other_steps_ns =
        deferred_steps_ns.saturating_sub(flush_ns + deferred_tex_ns + deferred_copy_ns + deferred_host_ns);
    let d_gpu_setup_ns = d_gpu_write_ns.saturating_sub(d_gpu_refresh_ns);
    let other_accounted_ns = d_ref_add_ns
        + d_fill_setup_ns
        + d_fill_launch_ns
        + d_copy_setup_ns
        + d_gpu_setup_ns
        + d_gpu_declare_ns
        + d_tex_setup_ns
        + d_run_setup_ns
        + d_final_flush_ns;
    let other_loop_ns = other_steps_ns.saturating_sub(other_accounted_ns);
    tracing::info!(
        "deferred preparation wall ms/frame: {:.2} steps and final flush, of those {:.0} refresh flushes {:.2} ms \
         ({:.2} ranges/flush, {:.1} KB/flush, {:.0} could join previous, {:.0} parallel [{:.0} 2-3 entries], {:.0} ask_ahead skipped, VICTORY_PREP_WATCH_PARALLEL={}), \
         {:.2} texture batches and checks, {:.2} CPU copy/fill, {:.2} host callbacks, {:.2} other steps \
         [refresh add {:.0}: {:.2}, fill setup {:.0}: {:.2} + launch {:.0}: {:.2}, copy setup {:.0}: {:.2}, \
          gpu_write {:.0}: {:.2} (setup {:.2}, declare {:.2}), tex setup {:.0}: {:.2}, run/host setup {:.0}: {:.2}, \
          final flush {:.2}, loop/other {:.2}, VICTORY_STEPS_LEAN={}]; \
         {:.2} preludes; {:.2} list assembly and other",
        ms(deferred_steps_ns), cnt(flush_cnt), ms(flush_ns),
        flush_ranges_per, flush_kb_per, cnt(flush_joinable),
        cnt(pw_parallel_flushes), cnt(pw_small_parallel), cnt(pw_ask_ahead_skipped),
        u8::from(crate::watch::prep_watch_parallel()),
        ms(deferred_tex_ns), ms(deferred_copy_ns), ms(deferred_host_ns),
        ms(other_steps_ns),
        cnt(d_ref_add_cnt), ms(d_ref_add_ns),
        cnt(d_fill_setup_cnt), ms(d_fill_setup_ns),
        cnt(d_fill_launch_cnt), ms(d_fill_launch_ns),
        cnt(d_copy_setup_cnt), ms(d_copy_setup_ns),
        cnt(d_gpu_write_cnt), ms(d_gpu_setup_ns + d_gpu_declare_ns),
        ms(d_gpu_setup_ns), ms(d_gpu_declare_ns),
        cnt(d_tex_setup_cnt), ms(d_tex_setup_ns),
        cnt(d_run_setup_cnt), ms(d_run_setup_ns),
        ms(d_final_flush_ns), ms(other_loop_ns),
        u8::from(crate::host::steps_lean()),
        ms(prel_ns), ms(deferred_ns.saturating_sub(deferred_steps_ns + prel_ns)),
    );
    tracing::info!(
        "submit rest split per frame (VICTORY_PREP_REST={}): copy {:.0}: {:.2} ms (preflush {:.2}), fill {:.0}: {:.2} ms, \
         refresh add {:.0}: {:.2} ms, gpu_write {:.0}: {:.2} ms (actual refresh {:.2}, collect {:.2}, batch setup {:.2}, declaration {:.2} separately), \
         tex setup {:.2} ms; prelude (plan {:.2}, record {:.2}); \
         card_steps (scan {:.2}, record {:.2}); card_before (decl {:.2}, dirty {:.2}, record {:.2}, plan {:.2}); \
         late queue (exec {:.2}, book {:.2}); rest[batches {:.0}, ops {:.0}, async_fills {:.0}, tex_ov {:.0}, preludes {:.0}, reused_allocs {:.0}]",
        u8::from(crate::host::prep_rest()),
        cnt(d_cpu_copy_cnt), ms(d_cpu_copy_ns), ms(d_copy_preflush_ns),
        cnt(d_fill_cnt), ms(d_fill_ns),
        cnt(d_ref_add_cnt), ms(d_ref_add_ns),
        cnt(d_gpu_write_cnt), ms(d_gpu_write_ns), ms(d_gpu_refresh_ns), ms(d_gpu_collect_ns),
        ms(d_gpu_write_ns.saturating_sub(d_gpu_refresh_ns + d_gpu_collect_ns)), ms(d_gpu_declare_ns),
        ms(d_tex_setup_ns),
        ms(prel_plan_ns), ms(prel_rec_ns),
        ms(csteps_scan_ns), ms(csteps_rec_ns),
        ms(card_decl_ns), ms(card_dirty_ns), ms(card_rec_ns), ms(card_plan_ns),
        ms(q_exec_ns), ms(q_book_ns),
        cnt(pr_batches), cnt(pr_ops), cnt(pr_async_fills), cnt(pr_tex_ov), cnt(pr_preludes), cnt(pr_allocs),
    );
    let [clean, dirty, observed, written] = crate::watch::ask_once_write_counts();
    let [al_calls, al_groups_skipped, al_groups_scanned, al_pages_skipped] =
        crate::watch::answer_lean_counts();
    let costs = [
        Stage::WatchReadLock, Stage::WatchCoverage, Stage::WatchCleanNotes,
        Stage::WatchAnswerNotes, Stage::WatchAskingHold, Stage::WatchGuardLookup,
    ].map(take_stage);
    let us = |(n, ns): (u64, u64)| ns as f64 / n.max(1) as f64 / 1e3;
    let hold_extra = crate::watch::ask_hold_ranges_suffix(frames);
    if clean + dirty != 0 || al_calls != 0 || costs.iter().any(|&(n, _)| n != 0) || !hold_extra.is_empty() {
        tracing::info!(
            "write-watch per frame (VICTORY_WATCH_LEAN={}, VICTORY_ANSWER_LEAN={}): prepass {:.0} clean and {:.0} dirty coverage ranges, \
             {:.0} of {:.0} 64K pages written; answer lean {:.0} calls ({:.0} groups skipped / {:.0} scanned, {:.0} clean notes omitted); \
             sampled mean us: shared journal lock {:.2}, coverage lookup {:.2}, \
             clean notes {:.2}, answer notes and allocation {:.2}, AskingHold acquisition {:.2}, view lookup {:.2}{hold_extra}",
            u8::from(crate::watch::watch_lean()), u8::from(crate::watch::answer_lean()),
            cnt(clean), cnt(dirty), cnt(written), cnt(observed),
            cnt(al_calls), cnt(al_groups_skipped), cnt(al_groups_scanned), cnt(al_pages_skipped),
            us(costs[0]), us(costs[1]), us(costs[2]), us(costs[3]), us(costs[4]), us(costs[5]),
            hold_extra = hold_extra,
        );
    }
    let (_, plan_fold_ns) = take_stage(Stage::SubmitPlanFold);
    let (_, plan_asked_ns) = take_stage(Stage::SubmitPlanAsked);
    let [plan_steps, plan_shadows, plan_spans] = take_plan_stats();
    let (_, stale_prep_ns) = take_stage(Stage::SubmitStalePrep);
    let (_, stale_setup_ns) = take_stage(Stage::SubmitStaleSetup);
    let (_, stale_work_ns) = take_stage(Stage::SubmitStaleScanWork);
    let (_, stale_collect_ns) = take_stage(Stage::SubmitStaleCollect);
    let (_, front_setup_ns) = take_stage(Stage::SubmitFrontSetup);
    let (_, front_ahead_ns) = take_stage(Stage::SubmitFrontAskAhead);
    let (_, front_exec_ns) = take_stage(Stage::SubmitFrontExecute);
    tracing::info!(
        "submit plan/stale/front split per frame (VICTORY_PLAN_LEAN={}): \
         refresh plan {:.2} ms (fold {:.2} [{:.0} steps, {:.0} copies], asked {:.2} [{:.0} spans]); \
         stale scan {:.2} ms (prep/join {:.2}, setup {:.2}, scan work {:.2}, collect {:.2}); \
         front plan {:.2} ms, front refresh {:.2} ms (setup {:.2}, ask_ahead {:.2}, execute {:.2})",
        u8::from(crate::host::plan_lean()),
        ms(planning_ns),
        ms(plan_fold_ns), cnt(plan_steps), cnt(plan_shadows),
        ms(plan_asked_ns), cnt(plan_spans),
        ms(stale_ns),
        ms(stale_prep_ns), ms(stale_setup_ns), ms(stale_work_ns), ms(stale_collect_ns),
        ms(front_plan_ns),
        ms(front_ns),
        ms(front_setup_ns), ms(front_ahead_ns), ms(front_exec_ns),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_timing_switch_defaults_off() {
        assert!(!enabled_from(None));
        assert!(!enabled_from(Some("")));
        assert!(!enabled_from(Some("0")));
        assert!(enabled_from(Some("1")));
        assert!(enabled_from(Some(" 1 ")));
    }

    #[test]
    fn record_parallel_switch_defaults_off() {
        assert!(!record_parallel_from(None));
        assert!(!record_parallel_from(Some("")));
        assert!(!record_parallel_from(Some("0")));
        assert!(record_parallel_from(Some("1")));
        assert!(record_parallel_from(Some(" 1 ")));
    }

    #[test]
    fn stage_counters_accumulate_and_drain() {
        let _ = take_stage(Stage::PipelineLookup);
        add(Stage::PipelineLookup, 1_500_000);
        add(Stage::PipelineLookup, 500_000);
        let (calls, ns) = take_stage(Stage::PipelineLookup);
        assert!(calls >= 2);
        assert!(ns >= 2_000_000);
        let (calls2, ns2) = take_stage(Stage::PipelineLookup);
        assert_eq!((calls2, ns2), (0, 0));
    }

    #[test]
    fn heap_buffer_samples_keep_the_number_of_slots() {
        let stage = Stage::HeapBufferMirrorSample;
        let _ = take_stage(stage);
        add_many(stage, 3, 2_500);
        add_many(stage, 2, 1_500);
        assert_eq!(take_stage(stage), (5, 4_000));
        assert_eq!(take_stage(stage), (0, 0));
    }

    #[test]
    fn deferred_flush_counters_accumulate_and_drain() {
        let _ = take_deferred_flush();
        add_deferred_flush(3, 4096, 1);
        add_deferred_flush(2, 2048, 0);
        let (ranges, bytes, joinable) = take_deferred_flush();
        assert!(ranges >= 5);
        assert!(bytes >= 6144);
        assert!(joinable >= 1);
        assert_eq!(take_deferred_flush(), (0, 0, 0));
    }

    #[test]
    fn card_setup_counters_accumulate_and_drain() {
        with_card_setup_tracking_for_test(|| {
            let _ = take_card_setup();
            add_card_setup(CardSetupStat::CardDirtyScanned, 42);
            add_card_setup(CardSetupStat::CardListsReused, 3);
            add_card_setup(CardSetupStat::CardBuffersBytes, 4096);
            let taken = take_card_setup();
            assert_eq!(taken[CardSetupStat::CardDirtyScanned as usize], 42);
            assert_eq!(taken[CardSetupStat::CardListsReused as usize], 3);
            assert_eq!(taken[CardSetupStat::CardBuffersBytes as usize], 4096);
            assert_eq!(take_card_setup(), [0; CARD_SETUP_STAT_COUNT]);
        });
    }

    #[test]
    fn refresh_copy_counters_accumulate_and_drain() {
        let _ = take_refresh_copy();
        REFRESH_COPY_COUNT.fetch_add(2, Ordering::Relaxed);
        REFRESH_COPY_BYTES.fetch_add(1024 + 8192, Ordering::Relaxed);
        REFRESH_COPY_WRITTEN_BYTES.fetch_add(1024 + 4096, Ordering::Relaxed);
        REFRESH_COPY_SUB_4K.fetch_add(1, Ordering::Relaxed);
        REFRESH_COPY_MAX_BYTES.fetch_max(8192, Ordering::Relaxed);
        let (copies, bytes, written, sub_4k, max) = take_refresh_copy();
        assert!(copies >= 2);
        assert!(bytes >= 9216);
        assert!(written >= 5120);
        assert!(sub_4k >= 1);
        assert!(max >= 8192);
        assert_eq!(take_refresh_copy(), (0, 0, 0, 0, 0));
    }

    #[test]
    fn prep_rest_split_stages_and_stats_accumulate_and_drain() {
        for stage in [
            Stage::SubmitDeferredCpuCopy,
            Stage::SubmitDeferredFill,
            Stage::SubmitDeferredCopyPreFlush,
            Stage::SubmitDeferredRefreshAdd,
            Stage::SubmitDeferredGpuWrite,
            Stage::SubmitDeferredTexSetup,
            Stage::SubmitDeferredFillSetup,
            Stage::SubmitDeferredFillLaunch,
            Stage::SubmitDeferredCopySetup,
            Stage::SubmitDeferredRunSetup,
            Stage::SubmitDeferredFinalFlush,
            Stage::SubmitPreludePlan,
            Stage::SubmitPreludeRecord,
            Stage::SubmitCardDeclared,
            Stage::SubmitCardDirty,
            Stage::SubmitCardRecord,
            Stage::SubmitCardPlan,
            Stage::SubmitCardStepsScan,
            Stage::SubmitCardStepsRecord,
            Stage::SubmitQueueExecute,
            Stage::SubmitQueueBook,
            Stage::SubmitPlanFold,
            Stage::SubmitPlanAsked,
            Stage::SubmitStalePrep,
            Stage::SubmitStaleSetup,
            Stage::SubmitStaleScanWork,
            Stage::SubmitStaleCollect,
            Stage::SubmitFrontSetup,
            Stage::SubmitFrontAskAhead,
            Stage::SubmitFrontExecute,
        ] {
            let _ = take_stage(stage);
            add(stage, 100);
            let (calls, ns) = take_stage(stage);
            assert!(calls >= 1);
            assert!(ns >= 100);
            assert_eq!(take_stage(stage), (0, 0));
        }
        with_card_setup_tracking_for_test(|| {
            let _ = take_prep_rest_counts();
            add_prep_rest(PrepRestStat::CopyFillBatches, 2);
            add_prep_rest(PrepRestStat::CopyFillOps, 10);
            add_prep_rest(PrepRestStat::AsyncFillBatches, 3);
            add_prep_rest(PrepRestStat::TexOverlapped, 4);
            add_prep_rest(PrepRestStat::ParallelPreludes, 5);
            add_prep_rest(PrepRestStat::ReusedAllocs, 6);
            let snap = take_prep_rest_counts();
            assert_eq!(snap, [2, 10, 3, 4, 5, 6]);
            assert_eq!(take_prep_rest_counts(), [0; 6]);
        });
    }
}
