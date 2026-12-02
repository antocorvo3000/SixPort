//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough. When `VICTORY_DRAW_STATE_CACHE=1`,
/// additional persistent slots hold cached views by `(resource, desc)`.
const RTV_RING: u32 = 1024;
const RTV_CACHE_SLOTS: usize = 1024;

type ViewCacheKey = (usize, bool, [u32; 6]);

struct RtvDsvCache {
    map: std::collections::HashMap<ViewCacheKey, u32>,
    ring: Vec<Option<ViewCacheKey>>,
    next: usize,
}

impl RtvDsvCache {
    fn new() -> Self {
        Self {
            map: std::collections::HashMap::new(),
            ring: vec![None; RTV_CACHE_SLOTS],
            next: 0,
        }
    }

    fn get(&self, key: &ViewCacheKey) -> Option<u32> {
        self.map.get(key).copied()
    }

    fn insert(&mut self, key: ViewCacheKey) -> u32 {
        if let Some(&slot) = self.map.get(&key) {
            return slot;
        }
        let idx = self.next;
        self.next = (self.next + 1) % self.ring.len();
        if let Some(old) = self.ring[idx].take() {
            self.map.remove(&old);
        }
        let slot = RTV_RING + idx as u32;
        self.ring[idx] = Some(key);
        self.map.insert(key, slot);
        slot
    }

    fn invalidate(&mut self, resource_raw: usize) {
        self.map.retain(|k, _| k.0 != resource_raw);
        for slot in &mut self.ring {
            if slot.is_some_and(|k| k.0 == resource_raw) {
                *slot = None;
            }
        }
    }
}

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_cpu_start: usize,
    rtv_size: u32,
    rtv_cache: Mutex<RtvDsvCache>,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_cpu_start: usize,
    dsv_size: u32,
    dsv_cache: Mutex<RtvDsvCache>,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<Vec<(u64, Retired)>> = Mutex::new(Vec::new());
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Keep retired resources alive long enough to cover cross-submission GPU lifetimes.
const KEEP_FRAMES: u64 = 32;
const KEEP_TIME: std::time::Duration = std::time::Duration::from_secs(8);

/// A retired object, dropped on whatever thread finishes the submission.
struct Retired {
    #[allow(dead_code)]
    object: Box<dyn std::any::Any>,
    frame: u64,
    at: std::time::Instant,
}
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((now_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// Idle time and byte target under the DXGI budget retention policy.
pub(crate) fn vram_keep(budget: u64, used: u64) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 1_500;
    if budget == 0 {
        return (IDLE_MS, u64::MAX);
    }
    let share = |percent: u64| budget / 100 * percent;
    if used < share(88) {
        (KEPT_MS, u64::MAX)
    } else if used < share(95) {
        (IDLE_MS, used - share(85))
    } else {
        (SHORT_MS, used - share(85))
    }
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// The free physical memory under which the sweep lets go of memory kept
/// for reuse (`VICTORY_RAM_TRIM_MB`, in MiB; off by default).
pub(crate) fn ram_trim_bytes() -> Option<u64> {
    static LIMIT: OnceLock<Option<u64>> = OnceLock::new();
    *LIMIT.get_or_init(|| ram_trim_from(std::env::var("VICTORY_RAM_TRIM_MB").ok().as_deref()))
}

fn ram_trim_from(value: Option<&str>) -> Option<u64> {
    value.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&mb| mb > 0).map(|mb| mb << 20)
}

/// Whether the PC's free physical memory is under `VICTORY_RAM_TRIM_MB`:
/// the sweep then runs twice a second, and lets go of the snapshot memory
/// kept for reuse (`crate::shadow`) and of the idle host lists past 16
/// (`crate::list::let_go_idle`), which keep upload memory.
pub(crate) fn ram_pressure() -> bool {
    let Some(limit) = ram_trim_bytes() else {
        return false;
    };
    available_physical_ram().is_some_and(|free| free < limit)
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills); twice a second, and also of
/// memory kept for reuse, under `VICTORY_RAM_TRIM_MB` ([`ram_pressure`]).
/// `VICTORY_SWEEP=0` keeps everything, as before.
fn sweep(host: &Host, submitted: &mut u64) {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let pressure = ram_pressure();
    let interval = if pressure { 500 } else { 1000 };
    let last = LAST.load(Ordering::Relaxed);
    if now < last + interval
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    crate::pipeline::trim_library();
    trim_pools();
    if pressure {
        crate::shadow::let_go_pool();
        crate::list::let_go_idle();
    }
    crate::shadow::let_go_idle(|gone| {
        if lean_on() {
            for shadow in gone {
                host.flush_cold(submitted, None, Some(shadow.id));
            }
        }
    });
    crate::texture::let_go_idle();
    crate::resource::let_go_idle();
}

/// Whether a submission can still read a resource: one has been started
/// or queued and not yet finished. The same test [`retire`] uses before it
/// drops at once.
pub(crate) fn submission_open() -> bool {
    let started = STARTED.load(Ordering::Acquire) + crate::queue::queued();
    started > FINISHED.load(Ordering::Acquire)
}

/// Drops `object` once every submission running now has finished: at once
/// if none is (or after a grace window when ray memory is enabled).
pub(crate) fn retire<T: 'static>(object: T) {
    // Submissions queued on the async submit thread have not started on the
    // host yet, so they get the next numbers.
    let started = STARTED.load(Ordering::Acquire) + crate::queue::queued();
    let now = std::time::Instant::now();
    if !crate::memory::ray_memory() && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((
            started,
            Retired {
                object: Box::new(object),
                frame: crate::frame::current(),
                at: now,
            },
        ));
}

/// Drops what waited for submissions up to `finished`.
fn bury(finished: u64) {
    let done: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            return;
        }
        let now = std::time::Instant::now();
        let current_frame = crate::frame::current();
        let (done, keep) = std::mem::take(&mut *retired)
            .into_iter()
            .partition(|(at, item)| buried(finished, now, current_frame, *at, item));
        *retired = keep;
        done
    };
    drop(done);
}

/// Whether what [`retire`] kept until submission `at` ran can go now that
/// submissions up to `finished` did.
fn buried(finished: u64, now: std::time::Instant, current_frame: u64, at: u64, item: &Retired) -> bool {
    at <= finished
        && (!crate::memory::ray_memory()
            || now.saturating_duration_since(item.at) >= KEEP_TIME
            || current_frame.saturating_sub(item.frame) >= KEEP_FRAMES)
}

/// Whether the thread that lands flights buries aside ([`bury_aside`]):
/// `VICTORY_BURY_ASIDE=1`; off by default ([`bury`], as before).
fn bury_aside_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BURY_ASIDE").is_none_or(|v| v != "0"))
}

/// [`bury`] for the landings, with [`bury_aside_on`]: what is done with is
/// taken out of [`RETIRED`] where it lies, the others staying in place
/// (the partition in [`bury`] moves every one of them at each landing),
/// and dropped on a thread of its own (`victory-bury`), not in the
/// landing. Dropping later is always allowed: these objects only wait for
/// the card.
fn bury_aside(finished: u64) {
    static TO: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Vec<(u64, Retired)>>>>> = OnceLock::new();
    if !bury_aside_on() {
        bury(finished);
        return;
    }
    let done = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        let current_frame = crate::frame::current();
        let mut done = Vec::new();
        let mut i = 0;
        while i < retired.len() {
            if buried(finished, now, current_frame, retired[i].0, &retired[i].1) {
                done.push(retired.swap_remove(i));
            } else {
                i += 1;
            }
        }
        done
    };
    if done.is_empty() {
        return;
    }
    let to = TO.get_or_init(|| {
        let (to, from) = std::sync::mpsc::channel::<Vec<(u64, Retired)>>();
        std::thread::Builder::new()
            .name("victory-bury".into())
            .spawn(move || {
                for done in from {
                    drop(done);
                }
            })
            .ok()
            .map(|_| Mutex::new(to))
    });
    match to {
        // (No thread to take them: dropped here.)
        Some(to) => {
            if let Err(e) = to.lock().unwrap_or_else(|e| e.into_inner()).send(done) {
                drop(e.0);
            }
        }
        None => drop(done),
    }
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !trail_on() || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
        drop(state);
        if card_clock::profile_on() {
            // SAFETY: a plain query of the clock's fence.
            card_clock::drain(unsafe { clock.fence.GetCompletedValue() });
        }
    }
}

/// Samples of `submitted - completed` taken under the submission lock, just
/// after a submission sent ahead was signalled. Sum, count, and the most.
static IN_FLIGHT_SUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static IN_FLIGHT_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static IN_FLIGHT_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_submission_depth(submitted: u64, done: u64) {
    if !crate::signal_wait::enabled() {
        return;
    }
    let Some(depth) = fence_depth(done, submitted) else {
        return;
    };
    IN_FLIGHT_SUM.fetch_add(depth, Ordering::Relaxed);
    IN_FLIGHT_N.fetch_add(1, Ordering::Relaxed);
    IN_FLIGHT_MAX.fetch_max(depth, Ordering::Relaxed);
}

fn in_flight_line() -> (f64, f64) {
    let n = IN_FLIGHT_N.swap(0, Ordering::Relaxed) as f64;
    let sum = IN_FLIGHT_SUM.swap(0, Ordering::Relaxed) as f64;
    let max = IN_FLIGHT_MAX.swap(0, Ordering::Relaxed) as f64;
    (if n > 0.0 { sum / n } else { 0.0 }, max)
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    let [idle, behind, stood] = [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
    if crate::signal_wait::enabled() {
        let [events, blocking, pacing, spins] = crate::signal_wait::per_frame(frames);
        let title_wait = events + spins + blocking;
        let (inflight, inflight_max) = in_flight_line();
        tracing::info!(
            "GPU overlap per frame: direct queue idle {idle:.2} ms; summed title wait time \
             {title_wait:.2} ms for our signals ({events:.2} ms in fence event waits, \
             {spins:.2} ms in polls for a signal, {blocking:.2} ms in blocking fence calls), \
             {pacing:.2} ms in frame pacing; {inflight:.1} submissions in flight \
             (at most {inflight_max:.0}) (VICTORY_OVERLAP_WAIT_TIMING=1)"
        );
    }
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// Drops any cached host RTV/DSV entries for a host texture resource about to
/// be released.
pub(crate) fn invalidate_views(resource_raw: usize) {
    if resource_raw == 0 || !crate::draw::draw_state_cache() {
        return;
    }
    if let Some(Some(host)) = HOST.get() {
        host.rtv_cache.lock().unwrap_or_else(|e| e.into_inner()).invalidate(resource_raw);
        host.dsv_cache.lock().unwrap_or_else(|e| e.into_inner()).invalidate(resource_raw);
    }
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

/// The host if one already exists. Does not create a device.
pub(crate) fn host_ready() -> Option<&'static Host> {
    HOST.get().and_then(|slot| slot.as_ref())
}

/// Submissions the card has not finished: `submitted - done`.
/// `None` when `done` is ahead of `submitted`, which is what a removed
/// device reports (`u64::MAX`) and must not look like an empty queue.
pub(crate) fn fence_depth(done: u64, submitted: u64) -> Option<u64> {
    if done > submitted { None } else { Some(submitted - done) }
}

impl Host {
    #[cfg(test)]
    pub(crate) fn is_software(&self) -> bool {
        self.adapter.as_ref()
            // SAFETY: querying the live adapter.
            .and_then(|adapter| unsafe { adapter.GetDesc1() }.ok())
            .is_some_and(|desc| desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0)
    }

    /// How many host submissions the card has not finished.
    /// `None` when the fence is ahead of what we submitted (the device was
    /// removed) or the submission lock is busy. An empty queue is `Some(0)`.
    pub(crate) fn submission_queue_depth(&self) -> Option<u64> {
        let submitted = self.submitted.try_lock().ok()?;
        // SAFETY: a plain query of our submission fence.
        let done = unsafe { self.fence.GetCompletedValue() };
        fence_depth(done, *submitted)
    }

    /// Whether the GPU has reached the most recent host submission fence.
    /// The submission lane can use this to send its next part on its own.
    pub(crate) fn submission_queue_empty(&self) -> bool {
        self.submission_queue_depth() == Some(0)
    }

    pub(crate) fn pipeline_adapter_fingerprint(&self, hash: &mut blake3::Hasher) {
        let Some(adapter) = &self.adapter else { return };
        // SAFETY: the adapter is live and both calls only query its identity.
        unsafe {
            if let Ok(desc) = adapter.GetDesc1() {
                for id in [desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision] {
                    hash.update(&id.to_le_bytes());
                }
            }
            if let Ok(version) = adapter.CheckInterfaceSupport(&IDXGIDevice::IID) {
                hash.update(&version.to_le_bytes());
            }
        }
    }
}

fn create() -> windows::core::Result<Host> {
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug =
            cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DEBUG").is_some();
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if std::env::var_os("VICTORY_D3D12_GBV").is_some()
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_on() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(any(feature = "diagnostics", test)) && std::env::var_os("VICTORY_D3D12_WARP").is_some() {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        if victory_shader::emit::shader_pages_enabled() {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS11::default();
            let supported = device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS11,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
                .is_ok()
                && options.AtomicInt64OnDescriptorHeapResourceSupported.as_bool();
            victory_shader::emit::set_shader_pages_atomic64(supported);
        }
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(ok = set.is_ok(), "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)");
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            // `VICTORY_HOST_WAVE=32`: compute programs translated as for a 32-lane host (NVIDIA's
            // forms) on a host of 64-lane waves too
            let lanes = std::env::var("VICTORY_HOST_WAVE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(o1.WaveLaneCountMax);
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, compute = lanes, "host wave lanes");
            victory_shader::emit::set_host_max_wave(lanes);
            victory_shader::emit::set_host_pixel_wave(o1.WaveLaneCountMax);
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING + RTV_CACHE_SLOTS as u32,
                ..Default::default()
            })?;
        let rtv_cpu_start = rtvs.GetCPUDescriptorHandleForHeapStart().ptr;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING + RTV_CACHE_SLOTS as u32,
                ..Default::default()
            })?;
        let dsv_cpu_start = dsvs.GetCPUDescriptorHandleForHeapStart().ptr;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        tracing::info!("host D3D12 device ready");
        Ok(Host {
            device,
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_cpu_start,
            rtv_size,
            rtv_cache: Mutex::new(RtvDsvCache::new()),
            dsvs,
            dsv_cpu_start,
            dsv_size,
            dsv_cache: Mutex::new(RtvDsvCache::new()),
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
            adapter,
        })
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests {
    use super::{BUFFER_READ, BUFFER_WRITE, BufferStates};

    #[test]
    fn heap_refresh_batch_keeps_range_order_and_title_copy_boundaries() {
        let Some(host) = super::host() else { return };
        let list = host.new_list().unwrap();
        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static DATA: Aligned = Aligned([0; 512]);
        let address = DATA.0.as_ptr() as u64;
        let resource = address as usize;
        crate::shadow::register(resource, address, 512);
        let shadow = crate::shadow::find(address, 512).unwrap();
        let spans = [
            (shadow.clone(), address, address + 64),
            (shadow.clone(), address + 128, address + 1024),
        ];
        shadow.refresh(&list, address, 64);
        list.defer_heap_refreshes(spans.iter());
        list.defer(|| {});
        list.defer_heap_refreshes(spans.iter());
        {
            use super::Step;
            let deferred = list.deferred();
            let steps: Vec<_> = deferred.copies.iter().map(|step| match step {
                Step::Refresh(shadow, from, len) => Some((shadow.id(), *from as u64, *len)),
                Step::Run(_) => None,
                _ => panic!("unexpected step"),
            }).collect();
            let first = Some((shadow.id(), address, 64));
            let second = Some((shadow.id(), address + 128, 384));
            assert_eq!(steps, [first, second, None, first, second]);
        }
        crate::shadow::unregister(resource, address);
    }

    #[test]
    fn async_recycle_switch_defaults_off_and_respects_backpressure_cap() {
        assert!(!super::async_recycle_from(None));
        assert!(!super::async_recycle_from(Some("")));
        assert!(!super::async_recycle_from(Some("0")));
        assert!(super::async_recycle_from(Some("1")));
        assert!(super::async_recycle_from(Some(" 1 ")));

        let mut poke = false;
        assert_eq!(super::recycle_inline_decision(true, false, 4, &mut poke), (true, false));
        assert!(!poke);
        assert_eq!(super::recycle_inline_decision(false, true, 4, &mut poke), (true, false));
        assert!(!poke);
        assert_eq!(super::recycle_inline_decision(true, true, 0, &mut poke), (false, false));
        assert!(!poke);
        assert_eq!(super::recycle_inline_decision(true, true, 64, &mut poke), (false, true));
        assert!(poke);
        poke = false;
        assert_eq!(super::recycle_inline_decision(true, true, 65, &mut poke), (true, false));
        assert!(!poke);
    }

    #[test]
    fn aside_refreshes_join_at_close_and_keep_deferred_copies_parity() {
        let Some(host) = super::host() else { return };
        #[repr(align(256))]
        struct Aligned([u8; 512]);
        static BUF_A: Aligned = Aligned([0; 512]);
        static BUF_B: Aligned = Aligned([0; 512]);
        let addr_a = BUF_A.0.as_ptr() as u64;
        let addr_b = BUF_B.0.as_ptr() as u64;
        crate::shadow::register(addr_a as usize, addr_a, 512);
        crate::shadow::register(addr_b as usize, addr_b, 512);
        let sa = crate::shadow::find(addr_a, 512).unwrap();
        let sb = crate::shadow::find(addr_b, 512).unwrap();
        let mut upload = [0u8; 64];
        let mut copy_dst = [0u8; 64];

        let snapshot_steps = |list: &super::HostList| -> Vec<(u8, u64, usize, usize)> {
            use super::Step;
            list.deferred()
                .copies
                .iter()
                .map(|step| match step {
                    Step::Refresh(s, from, len) => (1, s.id(), *from, *len),
                    Step::Fill(dst, src, len, _) => (2, 0, *dst ^ *src, *len),
                    Step::Copy(dst, src, len) => (3, 0, *dst ^ *src, *len),
                    Step::Run(_) => (4, 0, 0, 0),
                    Step::GpuWrite(s, from, len) => (5, s.id(), *from, *len),
                    _ => (9, 0, 0, 0),
                })
                .collect()
        };

        // 1. Inline baseline (VICTORY_HEAP_PASS_ASIDE off).
        let inline_list = host.new_list().unwrap();
        inline_list.defer_refresh(&sa, addr_a as usize, 64);
        // Pass 1 at step 1: duplicates (sa, 0, 64) and adds (sb, 0, 128).
        inline_list.defer_refresh(&sa, addr_a as usize, 64);
        inline_list.defer_refresh(&sb, addr_b as usize, 128);
        // Recorded after pass 1: duplicate of sb (must be skipped) + fill + copy + post-copy refresh.
        inline_list.defer_refresh(&sb, addr_b as usize, 128);
        inline_list.defer_fill(upload.as_mut_ptr(), addr_a as *const u8, 64);
        inline_list.defer_copy(copy_dst.as_mut_ptr(), addr_a as *const u8, 64);
        inline_list.defer_refresh(&sb, addr_b as usize, 128);
        // Pass 2 at current step: adds (sa, 256, 64) and duplicates post-copy sb (skipped).
        inline_list.defer_refresh(&sa, addr_a as usize + 256, 64);
        inline_list.defer_refresh(&sb, addr_b as usize, 128);
        inline_list.defer(|| {});
        inline_list.defer_gpu_write(&sa, addr_a as usize, 64);
        inline_list.close();

        // 2. Aside path (VICTORY_HEAP_PASS_ASIDE on) with a blocked worker joined by close().
        let aside_list = host.new_list().unwrap();
        aside_list.defer_refresh(&sa, addr_a as usize, 64);
        let sa_p1 = sa.clone();
        let sb_p1 = sb.clone();
        aside_list.refreshes_coming(move || {
            vec![
                (sa_p1, addr_a as usize, 64),
                (sb_p1, addr_b as usize, 128),
            ]
        });
        aside_list.defer_refresh(&sb, addr_b as usize, 128);
        aside_list.defer_fill(upload.as_mut_ptr(), addr_a as *const u8, 64);
        aside_list.defer_copy(copy_dst.as_mut_ptr(), addr_a as *const u8, 64);
        aside_list.defer_refresh(&sb, addr_b as usize, 128);
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let sa_p2 = sa.clone();
        let sb_p2 = sb.clone();
        aside_list.refreshes_coming(move || {
            let _ = rx.recv();
            let out = vec![
                (sa_p2, addr_a as usize + 256, 64),
                (sb_p2, addr_b as usize, 128),
            ];
            let _ = done_tx.send(());
            out
        });
        aside_list.defer(|| {});
        aside_list.defer_gpu_write(&sa, addr_a as usize, 64);
        // Release pass 2 from another thread; `aside_list.close()` must wait for it.
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(15));
            tx.send(()).unwrap();
        });
        aside_list.close();
        assert!(done_rx.try_recv().is_ok(), "close() returned before aside worker finished");
        releaser.join().unwrap();

        assert_eq!(snapshot_steps(&aside_list), snapshot_steps(&inline_list));
        assert_eq!(aside_list.deferred().refreshed, inline_list.deferred().refreshed);

        // Reset discards unjoined off-thread work without hanging or leaking into next recording.
        aside_list.reset();
        let (tx2, rx2) = std::sync::mpsc::channel::<()>();
        let sb_drop = sb.clone();
        aside_list.refreshes_coming(move || {
            let _ = rx2.recv();
            vec![(sb_drop, addr_b as usize, 64)]
        });
        assert!(!aside_list.untouched());
        // SAFETY: `aside_list` is open; closing the underlying D3D12 list without
        // calling `HostList::close` leaves `coming` pending for `reset()` to discard.
        unsafe { aside_list.list.Close().unwrap() };
        aside_list.reset();
        let _ = tx2.send(());
        aside_list.close();
        assert!(aside_list.deferred().copies.is_empty());

        crate::shadow::unregister(addr_a as usize, addr_a);
        crate::shadow::unregister(addr_b as usize, addr_b);
    }

    #[test]
    fn buffer_states_transition_between_writes_and_reads() {
        let mut s = BufferStates::default();
        // First uses: the prelude's.
        assert_eq!(s.update(1, 'a', BUFFER_WRITE), None);
        assert_eq!(s.update(2, 'b', BUFFER_READ), None);
        assert_eq!(s.update(1, 'a', BUFFER_WRITE), None);
        s.next_command();
        assert_eq!(s.update(1, 'a', BUFFER_READ), Some(BUFFER_WRITE));
        assert_eq!(s.update(1, 'a', BUFFER_READ), None);
        s.next_command();
        assert_eq!(s.update(1, 'a', BUFFER_WRITE), Some(BUFFER_READ));
        let sorted = |mut v: Vec<(char, u32)>| {
            v.sort_unstable();
            v
        };
        let firsts = sorted(s.firsts().map(|(r, f)| (*r, f)).collect());
        assert_eq!(firsts, [('a', BUFFER_WRITE), ('b', BUFFER_READ)]);
        let lasts = sorted(s.lasts().map(|(r, l)| (*r, l)).collect());
        assert_eq!(lasts, [('a', BUFFER_WRITE), ('b', BUFFER_READ)]);
        s.clear();
        assert_eq!(s.firsts().count(), 0);
    }

    /// One command that writes a copy and reads it: the write state wins
    /// whichever is bound first; the next command reads again.
    #[test]
    fn buffer_states_keep_a_command_writing() {
        let mut s = BufferStates::default();
        s.next_command();
        assert_eq!(s.update(1, 'a', BUFFER_WRITE), None);
        assert_eq!(s.update(1, 'a', BUFFER_READ), None);
        s.next_command();
        assert_eq!(s.update(1, 'a', BUFFER_READ), Some(BUFFER_WRITE));
        assert_eq!(s.update(1, 'a', BUFFER_WRITE), Some(BUFFER_READ));
        assert_eq!(s.update(1, 'a', BUFFER_READ), None);
        s.next_command();
        assert_eq!(s.update(1, 'a', BUFFER_READ), Some(BUFFER_WRITE));
        let lasts: Vec<_> = s.lasts().map(|(r, l)| (*r, l)).collect();
        assert_eq!(lasts, [('a', BUFFER_READ)]);
    }

    #[test]
    fn heap_buffer_reads_sync_after_writes_and_across_lists() {
        let mut list = BufferStates::default();
        let (mut writes, mut synced) = (0u64, u64::MAX);
        assert!(super::heap_sync_needed(writes, synced));
        let (barriers, kept) = list.sync_written_to_read();
        assert!(barriers.is_empty());
        assert!(!kept);
        synced = writes;
        assert!(!super::heap_sync_needed(writes, synced));

        // Compute skinning writes `'a'` on the list (`BUFFER_WRITE`).
        list.next_command();
        assert_eq!(list.update(1, 'a', BUFFER_WRITE), None);
        writes += 1;
        assert!(super::heap_sync_needed(writes, synced));

        // Same command calling `heap_buffers` leaves `'a'` in WRITE and keeps sync pending.
        let (barriers, kept) = list.sync_written_to_read();
        assert!(barriers.is_empty());
        assert!(kept);
        assert_eq!(list.state(1), Some(BUFFER_WRITE));
        assert!(super::heap_sync_needed(writes, synced));

        // Next command (mesh draw) emits `BUFFER_WRITE -> BUFFER_READ` for `'a'` and clears sync.
        list.next_command();
        let (barriers, kept) = list.sync_written_to_read();
        assert_eq!(barriers, [('a', BUFFER_WRITE)]);
        assert!(!kept);
        assert_eq!(list.state(1), Some(BUFFER_READ));
        synced = writes;
        assert!(!super::heap_sync_needed(writes, synced));
    }

    #[test]
    fn indexed_heap_buffer_reads_match_the_full_state_scan() {
        let mut full = BufferStates::new(false);
        let mut indexed = BufferStates::new(true);
        let mut seed = 7123u64;
        for command in 0..128 {
            full.next_command();
            indexed.next_command();
            for _ in 0..31 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let copy = (seed >> 32) as usize % 64;
                let state = if seed >> 61 == 0 { BUFFER_WRITE } else { BUFFER_READ };
                assert_eq!(full.update(copy, copy, state), indexed.update(copy, copy, state));
            }
            if command % 3 != 1 {
                let (mut expected, kept) = full.sync_written_to_read();
                let (mut got, indexed_kept) = indexed.sync_written_to_read();
                expected.sort_unstable();
                got.sort_unstable();
                assert_eq!(got, expected);
                assert_eq!(indexed_kept, kept);
            }
            for copy in 0..64 {
                assert_eq!(full.state(copy), indexed.state(copy));
            }
            if command % 11 == 0 {
                full.clear();
                indexed.clear();
                assert!(indexed.written.as_ref().unwrap().is_empty());
            }
        }
    }

    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 5 << 16;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                    expected[..4096].fill(0);
                    let at = base.add(1 << 16);
                    assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    at.write_bytes(0xc7, 4096);
                    expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }

    #[test]
    fn coalesce_ranges_in_place_merges_overlaps_and_touches() {
        let mut empty: Vec<(usize, usize)> = Vec::new();
        super::Host::coalesce_ranges_in_place(&mut empty);
        assert!(empty.is_empty());

        let mut single = vec![(16, 32)];
        super::Host::coalesce_ranges_in_place(&mut single);
        assert_eq!(single, vec![(16, 32)]);

        let mut many = vec![(20, 30), (0, 8), (8, 12), (10, 15), (0, 8), (40, 50)];
        super::Host::coalesce_ranges_in_place(&mut many);
        assert_eq!(many, vec![(0, 15), (20, 30), (40, 50)]);
    }

    #[test]
    fn card_before_scratch_reuses_plan_vectors_up_to_cap() {
        let mut scratch = super::CardBeforeScratch::default();
        let ranges = Vec::with_capacity(8);
        let synced = Vec::with_capacity(4);
        let lists = Vec::with_capacity(2);
        let ranges_ptr = ranges.as_ptr();
        let synced_ptr = synced.as_ptr();
        let lists_ptr = lists.as_ptr();

        scratch.give_plan(ranges, synced, lists);

        let reused_ranges = scratch.take_plan_ranges();
        let reused_synced = scratch.take_plan_synced();
        let reused_lists = scratch.take_plan_lists();
        assert_eq!(reused_ranges.as_ptr(), ranges_ptr);
        assert_eq!(reused_synced.as_ptr(), synced_ptr);
        assert_eq!(reused_lists.as_ptr(), lists_ptr);
        assert!(reused_ranges.capacity() >= 8);
        assert!(reused_synced.capacity() >= 4);
        assert!(reused_lists.capacity() >= 2);

        for _ in 0..(super::CardBeforeScratch::MAX_POOLED + 10) {
            scratch.give_plan(
                Vec::with_capacity(1),
                Vec::with_capacity(1),
                Vec::with_capacity(1),
            );
        }
        assert_eq!(scratch.plan_ranges.len(), super::CardBeforeScratch::MAX_POOLED);
        assert_eq!(scratch.plan_synced.len(), super::CardBeforeScratch::MAX_POOLED);
        assert_eq!(scratch.plan_lists.len(), super::CardBeforeScratch::MAX_POOLED);
    }

    #[test]
    fn prep_rest_switch_defaults_off_and_accepts_one() {
        assert!(!super::prep_rest_from(None));
        assert!(!super::prep_rest_from(Some("")));
        assert!(!super::prep_rest_from(Some("0")));
        assert!(!super::prep_rest_from(Some("true")));
        assert!(super::prep_rest_from(Some("1")));
        assert!(super::prep_rest_from(Some(" 1 ")));
        assert!(super::with_prep_rest(true, super::prep_rest));
        assert!(!super::with_prep_rest(false, super::prep_rest));
    }

    #[test]
    fn prep_rest_batch_reuse_and_overlapped_texture_checks() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        crate::record_timing::with_card_setup_tracking_for_test(|| {
            // Isolate REUSED_BATCH and verify state clears and capacities survive.
            let mut b = Batch::take_reused(true, true, false, true);
            let a = std::sync::Arc::new(1u32);
            assert!(b.texture_due(&a));
            b.index.insert(0x1111, 0);
            b.texture_spans.insert(0x1234, (0x1000, 0x2000));
            b.ahead.insert(0x5678, (0, 64));
            Batch::give_reused(b);

            let _ = crate::record_timing::take_prep_rest_counts();
            let mut b2 = Batch::take_reused(true, true, false, true);
            assert!(b2.index.is_empty() && b2.index.capacity() > 0);
            assert!(b2.texture_spans.is_empty() && b2.texture_spans.capacity() > 0);
            assert!(b2.ahead.is_empty() && b2.ahead.capacity() > 0);
            assert!(b2.textures.is_empty() && b2.textures.capacity() > 0);
            assert!(b2.texture_due(&a));
            let stats = crate::record_timing::take_prep_rest_counts();
            assert!(stats[crate::record_timing::PrepRestStat::ReusedAllocs as usize] >= 4);

            let ran = std::sync::Arc::new(AtomicUsize::new(0));
            let r1 = ran.clone();
            let r2 = ran.clone();
            b2.push_tex_async(Box::new(move || { r1.fetch_add(1, Ordering::Relaxed); }), (0x10_000, 0x11_000));
            b2.launch_tex_queue();
            b2.push_tex_async(Box::new(move || { r2.fetch_add(2, Ordering::Relaxed); }), (0x40_000, 0x41_000));
            b2.launch_tex_queue();
            assert_eq!(b2.pending_tex.len(), 2);
            // Disjoint page does not force a join.
            b2.join_tex_overlapping(0x20_000, 0x100);
            assert_eq!(b2.pending_tex.len(), 2);
            // Overlapping page joins the conflicting task immediately.
            b2.join_tex_overlapping(0x10_080, 0x40);
            assert_eq!(b2.pending_tex.len(), 1);
            b2.finish_rest();
            assert!(b2.pending_tex.is_empty());
            assert_eq!(ran.load(Ordering::Relaxed), 3);
            Batch::give_reused(b2);
        });
    }

    #[test]
    fn prep_rest_deferred_copy_refresh_and_fill_ordering_matches_sequential() {
        let Some(host) = super::host() else { return };
        #[repr(align(256))]
        struct Aligned([u8; 8192]);
        let run_case = |rest: bool| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            super::with_prep_rest(rest, || {
                let mut title = Box::new(Aligned([0x11; 8192]));
                let addr = title.0.as_mut_ptr() as usize;
                crate::shadow::register(addr, addr as u64, 8192);
                let shadow = crate::shadow::find(addr as u64, 8192).unwrap();

                let (snap_before, ptr_before) = host.shared_buffer(2048).unwrap();
                let (snap_after, ptr_after) = host.shared_buffer(2048).unwrap();
                let new_front = vec![0x22u8; 2048];
                let fill_src: Vec<u8> = (0..4096).map(|i| (i * 7 + 3) as u8).collect();
                let mut extra_dst = vec![0u8; 4096];

                // Submission 1: refreshes [0, 2048) BEFORE overwriting it via Step::Copy,
                // then issues parallelizable disjoint copies + fills across [2048..6144] & extra_dst.
                let l1 = host.new_list().unwrap();
                l1.defer_refresh(&shadow, addr, 2048);
                // SAFETY: live buffers and closed list ordering.
                unsafe {
                    l1.list.CopyBufferRegion(&snap_before, 0, &shadow.buffer, 0, 2048);
                }
                l1.defer_copy(addr as *mut u8, new_front.as_ptr(), 2048);
                for k in 0..4 {
                    let off = k * 1024;
                    l1.defer_fill((addr + 2048 + off) as *mut u8, fill_src[off..].as_ptr(), 1024);
                    l1.defer_copy(unsafe { extra_dst.as_mut_ptr().add(off) }, fill_src[off..].as_ptr(), 1024);
                }
                l1.close();
                host.execute(&[&l1]);

                // Submission 2: refreshes after Submission 1's Step::Copy completed.
                let l2 = host.new_list().unwrap();
                l2.defer_refresh(&shadow, addr, 2048);
                // SAFETY: live buffers and closed list ordering.
                unsafe {
                    l2.list.CopyBufferRegion(&snap_after, 0, &shadow.buffer, 0, 2048);
                }
                l2.close();
                host.execute(&[&l2]);

                l1.keep(&snap_before);
                l2.keep(&snap_after);
                // SAFETY: 2 KiB shared mappings, GPU execution finished.
                let before_bytes = unsafe { std::slice::from_raw_parts(ptr_before, 2048).to_vec() };
                let after_bytes = unsafe { std::slice::from_raw_parts(ptr_after, 2048).to_vec() };
                crate::shadow::unregister(addr, addr as u64);
                assert!(before_bytes.iter().all(|&b| b == 0x11));
                assert_eq!(after_bytes, new_front);
                (before_bytes, after_bytes, extra_dst)
            })
        };
        assert_eq!(run_case(false), run_case(true));
    }

    #[test]
    fn prep_rest_parallel_preludes_and_allocation_reuse_match_default() {
        let Some(host) = super::host() else { return };
        crate::barriers::with_buffers_stay_for_test(false, || {
            crate::record_timing::with_card_setup_tracking_for_test(|| {
                let run_seq = |rest: bool| -> Vec<Vec<u8>> {
                    super::with_prep_rest(rest, || {
                        let mut outs = Vec::new();
                        for round in 0..2u8 {
                            let mut lists = Vec::new();
                            let mut bufs = Vec::new();
                            for idx in 0..3u8 {
                                let (src, sptr) = host.shared_buffer(512).unwrap();
                                let (dst, dptr) = host.shared_buffer(512).unwrap();
                                unsafe {
                                    std::slice::from_raw_parts_mut(sptr, 512).fill(0x30 + round * 10 + idx);
                                    std::slice::from_raw_parts_mut(dptr, 512).fill(0);
                                }
                                let l = host.new_list().unwrap();
                                l.buffer_state(&src, super::BUFFER_READ);
                                l.buffer_state(&dst, super::BUFFER_WRITE);
                                unsafe {
                                    l.list.CopyBufferRegion(&dst, 0, &src, 0, 512);
                                }
                                l.close();
                                l.keep(&src);
                                l.keep(&dst);
                                lists.push(l);
                                bufs.push(dptr);
                            }
                            let refs: Vec<&super::HostList> = lists.iter().collect();
                            let _ = crate::record_timing::take_prep_rest_counts();
                            host.execute(&refs);
                            let stats = crate::record_timing::take_prep_rest_counts();
                            if rest {
                                assert!(stats[crate::record_timing::PrepRestStat::ParallelPreludes as usize] >= 3);
                                if round > 0 {
                                    assert!(stats[crate::record_timing::PrepRestStat::ReusedAllocs as usize] >= 1);
                                }
                            }
                            outs.extend(bufs.into_iter().map(|p| unsafe { std::slice::from_raw_parts(p, 512).to_vec() }));
                        }
                        outs
                    })
                };
                assert_eq!(run_seq(false), run_seq(true));
            });
        });
    }
}

/// Maximum batched clamp regions packed into one device-local scratch buffer
/// ([`HostList::batch_place`]).
const BATCHES: u32 = 8;

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    allocator: ID3D12CommandAllocator,
    pub(crate) list: rec::Rec,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Which backing the title's buffer commands on this host list use.
    memory_path: std::sync::atomic::AtomicU8,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// Per-title-resource cached state/flags/copy for `VICTORY_TABLE_CACHE=1`.
    resource_states: Mutex<std::collections::HashMap<usize, (std::sync::Arc<crate::resource::HostTexture>, u32, u32)>>,
    /// The states of the host copies of title memory the list uses.
    buffers: Mutex<BufferStates<ID3D12Resource>>,
    /// Incremented when any buffer on this list enters [`BUFFER_WRITE`].
    buffer_writes: std::sync::atomic::AtomicU64,
    /// [`buffer_writes`] as of the latest heap-buffer read sync on this list
    /// (`u64::MAX` until synced).
    heap_reads_at: std::sync::atomic::AtomicU64,
    /// Whether this list bound an untracked full-heap descriptor table.
    untracked_heap_reads: std::sync::atomic::AtomicBool,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<std::collections::HashMap<usize, TwinUse>>,
    /// The list that runs those transitions just before this one, made
    /// when the list first has such transitions ([`lazy_prelude`]), or
    /// borrowed from [`prelude_pool::IDLE`] under `VICTORY_PRELUDE_POOL=1`.
    prelude: prelude_pool::Slot,
    /// With `VICTORY_BUFFERS_STAY=1`: the list after this one when it is
    /// the last of a submission, moving the buffers back to common.
    epilogue: prelude_pool::Slot,
    /// Title calls that reached this list since its reset, and their count
    /// at its last wait for every earlier shader write (`u64::MAX`: none),
    /// for `VICTORY_WAIT_MERGE` ([`crate::barriers`]).
    title_calls: std::sync::atomic::AtomicU64,
    waited_at: std::sync::atomic::AtomicU64,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: Mutex<std::collections::BTreeSet<String>>,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Device-local scratch buffers for batched indirect clamps (`indirect::batch`),
    /// and how many batches of the current recording were placed in them.
    batch_args: Mutex<(Vec<ID3D12Resource>, u32)>,
    /// Incremented whenever a deferred title-memory copy/run or reset happens
    /// on this list, so per-list draw caches know when a refresh can be skipped.
    copy_gen: std::sync::atomic::AtomicU64,
    /// Refreshes of host copies being discovered off-thread, and the step
    /// index where they belong (`aside`).
    coming: Mutex<Option<(usize, std::sync::Arc<aside::Coming>)>>,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: Mutex<Vec<Note>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// The stamps of the card's clock per kind of list taken while it was
    /// recorded ([`card_clock`]), and the kind of its own stretch.
    clock: Mutex<card_clock::Marks>,
    clock_kind: std::sync::atomic::AtomicU8,
    /// Nonzero sample id when this list is recorded during a
    /// `VICTORY_CARD_PASSES=1` sampled frame.
    pass_sample: std::sync::atomic::AtomicU64,
    /// Host resources written through unordered access on this list since
    /// the last wait covering them, plus per-buffer write epochs for batching.
    uav_writes: Mutex<UavWrites>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MemoryPath {
    Unset,
    Legacy,
    Paged,
    PagedWrite,
}

impl MemoryPath {
    pub(crate) fn paged(self) -> bool {
        matches!(self, Self::Paged | Self::PagedWrite)
    }

    pub(crate) fn conflicts(self, next: Self) -> bool {
        self != Self::Unset && self.paged() != next.paged()
    }
}

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

struct ExtraPrelude(Option<Prelude>);

// SAFETY: D3D12 command allocators and graphics command lists are free-threaded;
// `ExtraPrelude` is kept alive until the GPU fence for its submission completes.
unsafe impl Send for ExtraPrelude {}

impl Drop for ExtraPrelude {
    fn drop(&mut self) {
        if let Some(prelude) = self.0.take() {
            prelude_pool::IDLE.give(prelude);
        }
    }
}

/// One resource known to have pending shader UAV writes since the last wait
/// that ordered it on a `HostList`.
struct UavWriteEntry {
    key: usize,
    resource: ID3D12Resource,
    is_buffer: bool,
    /// Title address range `[start, end)` when this resource backs a `Shadow`.
    span: Option<(u64, u64)>,
}

#[derive(Default)]
struct UavWrites {
    entries: Vec<UavWriteEntry>,
    /// Set whenever a command writes UAVs without naming every written host
    /// resource (e.g. `memory_ready` writes, `ffx`, `ambient`, placed aliasing).
    unknown: bool,
}

/// What a barrier group call needs emitted when `VICTORY_CARD_BARRIERS_LEAN=1`.
pub(crate) enum GroupWaitAction {
    None,
    Targeted(Vec<ID3D12Resource>),
    Global,
}

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

/// Every read of a host copy of title memory (vertex, index, constant and
/// shader-resource data, indirect counts, the argument clamp's sources).
pub(crate) const BUFFER_READ: u32 = D3D12_RESOURCE_STATE_GENERIC_READ.0 as u32;
/// Shader writes to a host copy of title memory.
pub(crate) const BUFFER_WRITE: u32 = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;

/// The states of the host copies of title memory (buffers) one list uses,
/// by copy: the state it starts in and the one it is in now (upstream
/// VIctory #334). A buffer is in the common state between lists: the
/// list's prelude moves it to its first state and the list moves it back
/// before it closes. A buffer a shader writes and a later command reads
/// (the meshlet cull's arguments and counts, vertices) is transitioned in
/// between; the implicit promotion from common it relied on allows either
/// use in a list, not both.
///
/// Within one command (a draw, a dispatch, the argument clamp) the write
/// state wins: a copy one command both writes and reads (one host copy
/// backs most of the title's buffers) stays writable, whatever order the
/// command's views are bound in.
///
/// shortcut: buffers read only through directly indexed heaps are not
/// tracked, and a command that both writes a buffer and reads it as
/// vertices, indices or counts reads them in the write state.
pub(crate) struct BufferStates<R> {
    /// First state, current state, the command that last wrote it.
    by_copy: std::collections::HashMap<usize, (u32, u32, Option<u64>, R)>,
    command: u64,
    /// Copies written since the last indexed check. Their last-write command
    /// doubles as membership, so repeated writes need no second lookup.
    written: Option<Vec<usize>>,
    /// Resource pointers belonging to placed/aliased buffers (`Shadow::place`).
    placed: std::collections::HashSet<usize>,
}

impl<R> Default for BufferStates<R> {
    fn default() -> Self {
        Self::new(false)
    }
}

impl<R> BufferStates<R> {
    fn new(index_writes: bool) -> Self {
        BufferStates {
            by_copy: std::collections::HashMap::new(),
            command: 0,
            written: index_writes.then(Vec::new),
            placed: std::collections::HashSet::new(),
        }
    }

    /// Uses from here on belong to the next command.
    pub(crate) fn next_command(&mut self) {
        self.command += 1;
    }

    /// The list uses `copy` (`resource`) in `wanted`: the state it leaves,
    /// if a transition must be recorded now. A first use records nothing:
    /// the prelude moves the buffer there.
    pub(crate) fn update(&mut self, copy: usize, resource: R, wanted: u32) -> Option<u32> {
        let command = self.command;
        let wrote = (wanted == BUFFER_WRITE).then_some(command);
        match self.by_copy.entry(copy) {
            std::collections::hash_map::Entry::Vacant(v) => {
                if wrote.is_some() && let Some(written) = &mut self.written {
                    written.push(copy);
                }
                v.insert((wanted, wanted, wrote, resource));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let e = o.get_mut();
                if wrote.is_some() {
                    if e.2.is_none() && let Some(written) = &mut self.written {
                        written.push(copy);
                    }
                    e.2 = wrote;
                } else if e.2 == Some(command) {
                    return None;
                }
                let before = std::mem::replace(&mut e.1, wanted);
                (before != wanted).then_some(before)
            }
        }
    }

    /// The prelude's transitions: each buffer from common to its first state.
    pub(crate) fn firsts(&self) -> impl Iterator<Item = (&R, u32)> {
        self.by_copy.values().map(|(first, _, _, r)| (r, *first))
    }

    /// The list's closing transitions: each buffer from its last state back
    /// to common.
    pub(crate) fn lasts(&self) -> impl Iterator<Item = (&R, u32)> {
        self.by_copy.values().map(|(_, last, _, r)| (r, *last))
    }

    pub(crate) fn clear(&mut self) {
        self.by_copy.clear();
        if let Some(written) = &mut self.written {
            written.clear();
        }
        self.placed.clear();
    }

    pub(crate) fn update_placed(&mut self, copy: usize, resource: R, wanted: u32, placed: bool) -> Option<u32> {
        if placed {
            self.placed.insert(copy);
        }
        self.update(copy, resource, wanted)
    }

    pub(crate) fn first_state(&self, copy: usize) -> Option<u32> {
        self.by_copy.get(&copy).map(|&(first, _, _, _)| first)
    }

    fn contains_any(&self, raws: &[usize]) -> bool {
        raws.iter().any(|r| self.by_copy.contains_key(r))
    }

    fn copy_keys(&self) -> impl Iterator<Item = usize> + '_ {
        self.by_copy.keys().copied()
    }

    #[cfg(test)]
    pub(crate) fn state(&self, copy: usize) -> Option<u32> {
        self.by_copy.get(&copy).map(|(_, last, _, _)| *last)
    }

    /// Transitions buffers currently in [`BUFFER_WRITE`] from earlier commands
    /// back to [`BUFFER_READ`], returning `(resource, before)` transitions and
    /// whether the current command kept any buffer in [`BUFFER_WRITE`].
    pub(crate) fn sync_written_to_read(&mut self) -> (Vec<(R, u32)>, bool)
    where
        R: Clone,
    {
        let command = self.command;
        let mut barriers = Vec::new();
        let mut sync = |(_, last, wrote, r): &mut (u32, u32, Option<u64>, R)| {
            if *last != BUFFER_WRITE {
                return false;
            }
            if *wrote == Some(command) {
                return true;
            }
            barriers.push((r.clone(), *last));
            *last = BUFFER_READ;
            false
        };
        let kept_write = if let Some(written) = &mut self.written {
            written.retain(|copy| {
                let state = self.by_copy.get_mut(copy).expect("indexed buffer state");
                if sync(state) {
                    return true;
                }
                state.2 = None;
                false
            });
            !written.is_empty()
        } else {
            // Visit every entry even if the current command keeps one writable.
            let mut kept_write = false;
            for state in self.by_copy.values_mut() {
                kept_write |= sync(state);
            }
            kept_write
        };
        (barriers, kept_write)
    }
}

fn heap_write_index() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_WRITE_INDEX").is_some_and(|v| v == "1"))
}

pub(crate) fn heap_sync_needed(writes: u64, synced_at: u64) -> bool {
    synced_at == u64::MAX || synced_at != writes
}

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with one or two
/// passes a frame the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(PlanePass::new).as_ref()
}

impl PlanePass {
    /// A pass's heap of views, with no pipeline made yet.
    fn new() -> Option<Self> {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            crate::card_ledger::watch_views(&views);
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    }
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("victory"),
            None,
            None,
            entry,
            target,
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
            tracing::warn!("a shader of ours: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        self.made_with(steps, format, Self::make)
    }

    /// The pipeline `make` makes for (`steps`, `format`), made once (the
    /// present pass ([`record_layers`]) reads `steps` as "blended").
    fn made_with(
        &self,
        steps: bool,
        format: DXGI_FORMAT,
        make: fn(bool, DXGI_FORMAT) -> windows::core::Result<PlanePipeline>,
    ) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline for a pass of ours (a depth plane from its twin, or present planes): what it draws stays as it is"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: it is for a list that
/// records nothing of the title's after it.
fn record_plane_pass(recording: &HostList, depth: &ID3D12Resource, plane: &ID3D12Resource) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    let list = &recording.list;
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                recording.profile_operation(card_clock::Command::DepthPlane, || {
                    list.DrawInstanced(3, 1, 0, 0);
                });
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some()
    })
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame line: the largest group count in x an indirect
/// compute record asked for, and the records that asked for more than the
/// 65,535 one dispatch runs (cut to that: the groups past it do not run).
static COMPUTE_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_TIMING").is_some())
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if dred_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping and its host GPU address.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// Whether upload buffers are pooled across lists and texture staging
/// (`VICTORY_UPLOAD_POOL=0`: allocates and frees a committed upload buffer
/// per use, as before).
fn upload_pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_POOL").is_none_or(|v| v != "0"))
}

/// Maximum bytes kept idle in the shared upload buffer pool
/// (`VICTORY_UPLOAD_POOL_MB`, default 128 MiB).
fn upload_pool_max_bytes() -> u64 {
    static MAX: OnceLock<u64> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VICTORY_UPLOAD_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(128 << 20, |mb| mb.min(2048) << 20)
    })
}

/// Whether read-back buffers are pooled across lists (`VICTORY_READBACK_POOL=0`
/// allocates and frees a committed read-back buffer per use).
fn readback_pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READBACK_POOL").is_none_or(|v| v != "0"))
}

const READBACK_POOL_MAX_BYTES: u64 = 32 << 20;

/// A size-bucketed pool of reusable host buffers that tracks total kept bytes
/// and return timestamps for idle trimming.
struct SizedPool<T> {
    kept: Vec<(T, u64, u64)>,
    bytes: u64,
}

impl<T> SizedPool<T> {
    const fn new() -> Self {
        SizedPool {
            kept: Vec::new(),
            bytes: 0,
        }
    }

    /// Takes the smallest entry with capacity in `[min_size, max_cap]`.
    fn take(&mut self, min_size: u64, max_cap: u64) -> Option<(T, u64)> {
        let mut best: Option<(usize, u64)> = None;
        for (i, (_, cap, _)) in self.kept.iter().enumerate() {
            if *cap >= min_size
                && *cap <= max_cap
                && best.is_none_or(|(_, best_cap)| *cap < best_cap)
            {
                best = Some((i, *cap));
            }
        }
        let (idx, cap) = best?;
        self.bytes -= cap;
        Some((self.kept.swap_remove(idx).0, cap))
    }

    /// Keeps `item` of `cap` bytes unless doing so would exceed `max_bytes`;
    /// otherwise returns `Some(item)` to drop outside the lock.
    fn give(&mut self, item: T, cap: u64, max_bytes: u64, now: u64) -> Option<T> {
        if cap == 0 || self.bytes.saturating_add(cap) > max_bytes {
            return Some(item);
        }
        self.bytes += cap;
        self.kept.push((item, cap, now));
        None
    }

    /// Removes entries that have sat idle for at least `max_age_ms`.
    fn trim_idle(&mut self, max_age_ms: u64, now: u64) -> Vec<T> {
        let mut dropped = Vec::new();
        let mut i = 0;
        while i < self.kept.len() {
            if now.saturating_sub(self.kept[i].2) >= max_age_ms {
                let (item, cap, _) = self.kept.swap_remove(i);
                self.bytes -= cap;
                dropped.push(item);
            } else {
                i += 1;
            }
        }
        dropped
    }
}

struct UploadBuf(ID3D12Resource, usize);
// SAFETY: a D3D12 upload buffer resource and its persistent CPU mapping.
unsafe impl Send for UploadBuf {}

static UPLOAD_POOL: Mutex<SizedPool<UploadBuf>> = Mutex::new(SizedPool::new());
static READBACK_POOL: Mutex<SizedPool<ID3D12Resource>> = Mutex::new(SizedPool::new());

/// Upload pool hits, misses; read-back pool hits, misses.
pub(crate) static POOL_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn pool_max_cap(size: u64) -> u64 {
    size.saturating_mul(2).max(size.saturating_add(64 << 10))
}

/// Returns a pooled upload buffer `(buffer, mapping, capacity)` to the pool.
pub(crate) fn give_upload(buffer: ID3D12Resource, data: *mut u8, cap: u64) {
    if !upload_pool_on() || cap == 0 {
        drop(buffer);
        return;
    }
    let max_bytes = upload_pool_max_bytes();
    let dropped = {
        let mut pool = UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.give(UploadBuf(buffer, data as usize), cap, max_bytes, now_ms())
    };
    drop(dropped);
}

/// Returns a pooled read-back buffer to the pool.
pub(crate) fn give_read_back(buffer: ID3D12Resource, cap: u64) {
    if !readback_pool_on() || cap == 0 {
        drop(buffer);
        return;
    }
    let dropped = {
        let mut pool = READBACK_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.give(buffer, cap, READBACK_POOL_MAX_BYTES, now_ms())
    };
    drop(dropped);
}

/// Trims idle upload and read-back buffers from the shared pools.
fn trim_pools() {
    let age = ram_idle_ms(available_physical_ram());
    let now = now_ms();
    let dropped_up = UPLOAD_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .trim_idle(age, now);
    let dropped_rb = READBACK_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .trim_idle(age, now);
    drop(dropped_up);
    drop(dropped_rb);
}

pub(crate) fn pool_bytes() -> [u64; 2] {
    let up = UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner()).bytes;
    let rb = READBACK_POOL.lock().unwrap_or_else(|e| e.into_inner()).bytes;
    [up, rb]
}

/// Whether lists' scratch memory (constants and tables, which shaders read)
/// lies in the card's memory, written by the CPU through the bus
/// (`VICTORY_SCRATCH_BAR=1`; the default is upload memory, which the card
/// reads through the bus).
fn scratch_on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_BAR").is_some_and(|v| v == "1"))
}

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if scratch_pool()
        && let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let mapped = if scratch_on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "list scratch".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
        gpu,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            let back = if scratch_pool() {
                spare.give(chunk, size, SPARE_MOST)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Reusable scratch buffers and `CardPlan` vectors kept in `CardWork` when
/// `VICTORY_CARD_SETUP_LEAN=1`.
#[derive(Default)]
struct CardBeforeScratch {
    moved: Vec<D3D12_RESOURCE_BARRIER>,
    runs: Vec<crate::shadow::CardSpan>,
    whole: Vec<usize>,
    plan_ranges: Vec<Vec<CardRange>>,
    plan_synced: Vec<Vec<std::sync::Arc<crate::shadow::Shadow>>>,
    plan_lists: Vec<Vec<(bool, Prelude)>>,
}

#[derive(Default)]
struct CardBeforeInputs {
    declared: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    dirty: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    range_vecs: Vec<Vec<(usize, usize)>>,
}

impl CardBeforeInputs {
    const MAX_RANGES: usize = 256;

    fn take_range_vec(&mut self) -> (Vec<(usize, usize)>, bool) {
        match self.range_vecs.pop() {
            Some(v) => (v, true),
            None => (Vec::new(), false),
        }
    }

    fn give_range_vec(&mut self, mut v: Vec<(usize, usize)>) {
        if v.capacity() > 0 && self.range_vecs.len() < Self::MAX_RANGES {
            v.clear();
            self.range_vecs.push(v);
        }
    }
}

static CARD_INPUTS: Mutex<CardBeforeInputs> = Mutex::new(CardBeforeInputs {
    declared: Vec::new(),
    dirty: Vec::new(),
    range_vecs: Vec::new(),
});

impl CardBeforeScratch {
    const MAX_POOLED: usize = 64;

    fn take_plan_ranges(&mut self) -> Vec<CardRange> {
        self.plan_ranges.pop().unwrap_or_default()
    }

    fn take_plan_synced(&mut self) -> Vec<std::sync::Arc<crate::shadow::Shadow>> {
        self.plan_synced.pop().unwrap_or_default()
    }

    fn take_plan_lists(&mut self) -> Vec<(bool, Prelude)> {
        self.plan_lists.pop().unwrap_or_default()
    }

    fn give_plan(
        &mut self,
        mut ranges: Vec<CardRange>,
        mut synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
        mut lists: Vec<(bool, Prelude)>,
    ) {
        if ranges.capacity() > 0 && self.plan_ranges.len() < Self::MAX_POOLED {
            ranges.clear();
            self.plan_ranges.push(ranges);
        }
        if synced.capacity() > 0 && self.plan_synced.len() < Self::MAX_POOLED {
            synced.clear();
            self.plan_synced.push(synced);
        }
        if lists.capacity() > 0 && self.plan_lists.len() < Self::MAX_POOLED {
            lists.clear();
            self.plan_lists.push(lists);
        }
    }
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, set where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
    /// The fetch inside flights ([`inflight_fetch`]), if it is on and was
    /// made.
    inflight: Option<CardInflight>,
    /// Reusable scratch and vector pools (`VICTORY_CARD_SETUP_LEAN=1`).
    scratch: CardBeforeScratch,
    /// Dedicated copy queue for async card uploads (`VICTORY_CARD_UPLOAD_LEAN=1`).
    copy_queue: Option<CardCopyQueue>,
    /// Last direct-queue fence per raw buffer pointer, and per untracked heap read.
    last_buffer_fence: std::collections::HashMap<usize, u64>,
    last_heap_fence: u64,
}

struct CardCopyQueue {
    queue: ID3D12CommandQueue,
    ready: ID3D12Fence,
    done: ID3D12Fence,
    seq: u64,
    lists: Vec<Prelude>,
}

impl CardCopyQueue {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        // SAFETY: plain D3D12 COPY queue, fence, and command list creation.
        unsafe {
            let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let ready = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let done = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let allocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            Ok(Self {
                queue,
                ready,
                done,
                seq: 0,
                lists: vec![(allocator, list)],
            })
        }
    }

    fn take_list(&mut self, device: &ID3D12Device) -> windows::core::Result<Prelude> {
        if let Some(list) = self.lists.pop() {
            return Ok(list);
        }
        // SAFETY: plain D3D12 COPY allocator and list creation.
        unsafe {
            let allocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            Ok((allocator, list))
        }
    }

    fn give_list(&mut self, list: Prelude) {
        if self.lists.len() < 32 {
            self.lists.push(list);
        }
    }
}

/// What the fetch inside flights needs ([`inflight_fetch`], [`CARD_FETCH`]).
struct CardInflight {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// PC memory, mapped (buffer, mapping, bytes): dword 0 the counter of
    /// tickets, then one dword per dword of `CardWork::differs`, the entry
    /// of that piece.
    table: (ID3D12Resource, usize, u64),
    /// PC memory, mapped (buffer, mapping, slots of [`INFLIGHT_SLOT`]
    /// bytes): where the pieces come down.
    fetched: (ID3D12Resource, usize, u32),
    /// Every ticket below it belongs to a landed flight: its slot may be
    /// written over. Raised by the thread that lands flights; read when a
    /// compare's list is recorded (an older value only gives fewer slots).
    landed: u32,
    /// What fetches the old way brought (copy, offsets, and the highest
    /// send whose lists were surely on the queue ahead of the fetch: its
    /// order of the queue less one). A flight sent at or before that ran
    /// ahead of the fetch, so the CPU's side holds those bytes as the card
    /// had them after the flight, or newer: the flight's own slot is older
    /// there and is not merged there. Dropped once every flight sent up to
    /// it has landed.
    brought: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one 64-thread group per 64 KiB piece (cut at
/// multiples of 64 KiB of title memory, as `Shadow::card_piece` cuts them):
/// each lane strides through the piece 1024 bytes at a time for coalesced
/// 16-byte loads, then the group reduces the 64 partial hashes in shared
/// memory. `differs` gets a dword per piece, 1 where a byte differs. The
/// offsets are widened to 16 bytes; buffers are multiples of 64 KiB, and a
/// piece flagged for a byte just outside the range costs a fetch that finds
/// nothing.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 shared_h[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = gid.x;
    if (idx >= pieces) return;
    uint lane = gtid.x;
    uint piece = first + idx;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) ^ (lane * 0x9E3779B9u);
    [loop]
    for (uint at = lo + lane * 16u; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    shared_h[lane] = h;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            uint4 a = shared_h[lane];
            uint4 b = shared_h[lane + stride];
            // Mix `b` asymmetrically (fmix32 + component swizzle) before
            // combining with `a` so identical high-bit flips on paired lanes
            // (e.g. lane 0 and lane 32's last loads) cannot cancel in `a ^ b`.
            b ^= b >> 16;
            b *= uint4(0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu, 0x165667B1u);
            b ^= b >> 13;
            b *= uint4(0xC2B2AE35u, 0x27D4EB2Fu, 0x165667B1u, 0x85EBCA6Bu);
            b ^= b >> 16;
            a = (a ^ b.zwxy) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
            shared_h[lane] = a.yzwx ^ (a >> 15);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u) {
        uint4 final_h = shared_h[0];
        if (compare != 0u) {
            differs.Store(out_at + idx * 4u, any(final_h != hashes.Load4(piece * 16u)) ? 1u : 0u);
            // With the copy-back on its own thread: the next compare of the
            // piece finds what is written from here on.
            if (compare == 2u) hashes.Store4(piece * 16u, final_h);
        } else {
            hashes.Store4(piece * 16u, final_h);
        }
    }
}
"#;

/// The loop of [`CARD_COMPARE`] that [`card_compare_source`] replaces.
const CARD_COMPARE_LOOP: &str = r#"    [loop]
    for (uint at = lo + lane * 16u; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
"#;

/// The same loop with eight loads in flight per lane: the same bytes mixed
/// in the same order, so the same hashes.
const CARD_COMPARE_LOOP_WIDE: &str = r#"    uint at = lo + lane * 16u;
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du); h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
"#;

/// [`CARD_COMPARE`], or with `wide` the same shader whose lanes have eight
/// loads in flight ([`card_hash_wide`]).
pub(crate) fn card_compare_source(wide: bool) -> String {
    debug_assert!(CARD_COMPARE.contains(CARD_COMPARE_LOOP));
    if wide { CARD_COMPARE.replace(CARD_COMPARE_LOOP, CARD_COMPARE_LOOP_WIDE) } else { CARD_COMPARE.to_string() }
}

/// Pages of a piece as [`CARD_COMPARE_PAGES`] cuts it: 4 KiB from the
/// compare's lower bound of the piece (widened down to 16 bytes), so at
/// most 17 (a piece widened at both ends is 64 KiB and 16 bytes).
pub(crate) const PIECE_PAGES: usize = 17;

/// [`CARD_COMPARE`] by page ([`card_fetch_pages`]): the same cut of each
/// piece, then a 128-bit hash of each 4 KiB page of it (from the piece's
/// lower bound, widened to 16 bytes: no 16-byte load crosses two pages),
/// stored at `(piece * 17 + page) * 16` of `hashes`; `differs` gets the
/// piece's mask of pages whose hash is another (bit `j` for page `j`), so
/// 0 where nothing changed, as before. Each lane mixes its loads of a page
/// salted by its lane, finishes them, and the group joins the lanes by
/// xor; a page's hash is compared and stored by lane `j`.
pub(crate) const CARD_COMPARE_PAGES: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
#define PAGES 17u
#ifdef PARALLEL_PAGES
#define PAGE_LANES 4
#else
#define PAGE_LANES 1
#endif
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per page of each piece of the copy, 17 pages a piece.
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
#ifdef STRIPED_XOR
// Four lanes contribute to each accumulator instead of all 64. The odd
// stride spreads both the writes and the final reduction across LDS banks.
#define STRIPES 16u
#define STRIPE_WORDS (PAGES * 4u + 1u)
groupshared uint shared_h[STRIPES * STRIPE_WORDS];
#else
groupshared uint shared_h[PAGES * 4u];
#endif
groupshared uint shared_mask;
#ifdef STRIPED_XOR
uint reduce_hash(uint component) {
    uint h = 0u;
    [unroll]
    for (uint s = 0u; s < STRIPES; s++) h ^= shared_h[s * STRIPE_WORDS + component];
    return h;
}
#endif
[RootSignature(RS)]
[numthreads(64, PAGE_LANES, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint idx = gid.x;
    if (idx >= pieces) return;
    uint lane = gtid.x;
    uint thread = lane + gtid.y * 64u;
    uint piece = first + idx;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint pages = hi > lo ? (hi - lo + 4095u) / 4096u : 0u;
#ifdef STRIPED_XOR
    for (uint s = thread; s < STRIPES * STRIPE_WORDS; s += 64u * PAGE_LANES) shared_h[s] = 0u;
#else
    for (uint s = thread; s < PAGES * 4u; s += 64u * PAGE_LANES) shared_h[s] = 0u;
#endif
    if (thread == 63u) shared_mask = 0u;
    GroupMemoryBarrierWithGroupSync();
    [loop]
    for (uint j = gtid.y; j < pages; j += PAGE_LANES) {
        uint plo = lo + j * 4096u;
        uint phi = min(plo + 4096u, hi);
        uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) ^ (lane * 0x9E3779B9u + j * 0x7FEB352Du);
        [loop]
        for (uint at = plo + lane * 16u; at < phi; at += 1024u) {
            h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
            h = h.yzwx ^ (h >> 15);
        }
        h ^= h >> 16;
        h *= uint4(0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu, 0x165667B1u);
        h ^= h >> 13;
        h *= uint4(0xC2B2AE35u, 0x27D4EB2Fu, 0x165667B1u, 0x85EBCA6Bu);
        h ^= h >> 16;
        uint o;
#ifdef STRIPED_XOR
        uint stripe = (lane & (STRIPES - 1u)) * STRIPE_WORDS + j;
        InterlockedXor(shared_h[stripe], h.x, o);
        InterlockedXor(shared_h[stripe + PAGES], h.y, o);
        InterlockedXor(shared_h[stripe + PAGES * 2u], h.z, o);
        InterlockedXor(shared_h[stripe + PAGES * 3u], h.w, o);
#else
        InterlockedXor(shared_h[j * 4u + 0u], h.x, o);
        InterlockedXor(shared_h[j * 4u + 1u], h.y, o);
        InterlockedXor(shared_h[j * 4u + 2u], h.z, o);
        InterlockedXor(shared_h[j * 4u + 3u], h.w, o);
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread < pages) {
#ifdef STRIPED_XOR
        uint4 final_h = uint4(reduce_hash(lane), reduce_hash(lane + PAGES),
                             reduce_hash(lane + PAGES * 2u), reduce_hash(lane + PAGES * 3u));
#else
        uint4 final_h = uint4(shared_h[lane * 4u], shared_h[lane * 4u + 1u], shared_h[lane * 4u + 2u], shared_h[lane * 4u + 3u]);
#endif
        uint at = (piece * PAGES + lane) * 16u;
        if (compare != 0u) {
            if (any(final_h != hashes.Load4(at))) {
                uint o;
                InterlockedOr(shared_mask, 1u << lane, o);
            }
            if (compare == 2u) hashes.Store4(at, final_h);
        } else {
            hashes.Store4(at, final_h);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0u && compare != 0u) differs.Store(out_at + idx * 4u, shared_mask);
}
"#;

pub(crate) fn card_compare_pages_source(striped: bool, parallel: bool) -> String {
    let stripes = if striped { "#define STRIPED_XOR\n" } else { "" };
    let pages = if parallel { "#define PARALLEL_PAGES\n" } else { "" };
    format!("{stripes}{pages}{CARD_COMPARE_PAGES}")
}

/// Whether copies in the card's memory are compared, fetched inside flights
/// and landed by 4 KiB page, not by 64 KiB piece (`VICTORY_CARD_FETCH_PAGES=1`;
/// off by default).
///
/// kl131: 1,340 pieces fetched a frame inside flights (83 MB, 25 ms of the
/// card's time, bound by the bytes going to the PC's memory: more lanes a
/// group changed nothing), of whose pages 13,310 held a new byte (54 MB).
/// With the switch the compare hashes each page ([`CARD_COMPARE_PAGES`]),
/// its result is a mask of the pages that changed, the fetch copies those
/// pages alone into the slot ([`card_fetch_pages_source`]) and the landing
/// merges those alone ([`inflight_page_runs`]). A page whose hash is the one
/// stored holds what the CPU's side was given or merged last, as a piece
/// whose hash is the same does today. The hashes are 17 times as many
/// (`crate::shadow::card_hash_bytes`); a landing the old way still fetches
/// and merges whole flagged pieces.
pub(crate) fn card_fetch_pages() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_FETCH_PAGES").is_some_and(|v| v == "1"))
}

/// With [`card_fetch_pages`], of a flagged piece: what is merged of it,
/// offsets `[lo, hi)` of the copy (`Shadow::card_piece`), the piece's slot
/// start `from` ([`inflight_piece_from`]) and every `(ticket, mask)` the
/// compares of the plan gave it (two ranges may share a piece). The runs
/// to merge, each with the ticket whose slot holds it: every page flagged
/// under any of them, cut to `[lo, hi)`, from the first ticket that flagged
/// it; pages that touch, of one ticket, as one run.
pub(crate) fn inflight_page_runs(lo: usize, hi: usize, from: usize, flagged: &[(u32, u32)]) -> Vec<(usize, usize, u32)> {
    let mut runs: Vec<(usize, usize, u32)> = Vec::new();
    for j in 0..PIECE_PAGES {
        let Some(&(k, _)) = flagged.iter().find(|(_, m)| m >> j & 1 != 0) else {
            continue;
        };
        let (a, b) = (lo.max(from + j * 4096), hi.min(from + (j + 1) * 4096));
        if a >= b {
            continue;
        }
        match runs.last_mut() {
            Some(last) if last.2 == k && last.1 == a => last.1 = b,
            _ => runs.push((a, b, k)),
        }
    }
    runs
}

/// Whether the hashes and compares of copies in the card's memory have
/// eight loads in flight per lane (`VICTORY_CARD_HASH_WIDE=1`; off by
/// default).
///
/// Each lane of [`CARD_COMPARE`] walks its piece with one load at a time,
/// and every step's mix waits for its load: 64 trips to the card's memory
/// one after the other per piece, and the frame line counts some 17,000
/// pieces compared a frame and 800 hashed again. The wide loop issues
/// eight loads, then mixes them in the same order: the same hashes (a
/// switch that changed them would flag every piece once).
fn card_hash_wide() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_WIDE").is_none_or(|v| v != "0"))
}

/// Dispatch [`CARD_COMPARE`] for `pieces` pieces (one thread group per piece),
/// chunking at D3D12's 65,535-group per-dimension limit if ever exceeded.
///
/// # Safety
/// The caller must have bound [`CARD_COMPARE`]'s root signature, pipeline,
/// SRV, and UAVs on `list`, and `list` must be open for recording.
unsafe fn dispatch_card_compare(
    list: &ID3D12GraphicsCommandList,
    first: u32,
    skew: u32,
    size: u32,
    pieces: u32,
    out_at_bytes: u32,
    compare: u32,
) {
    const MAX_GROUPS: u32 = 65_535;
    let mut done = 0u32;
    while done < pieces {
        let chunk = (pieces - done).min(MAX_GROUPS);
        let constants = [first + done, skew, size, chunk, out_at_bytes + done * 4, compare];
        // SAFETY: caller guarantees `list` is open with CARD_COMPARE bound.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(chunk, 1, 1);
        }
        done += chunk;
    }
}

/// Whether the pieces a flight's compare flags come down to the PC inside
/// the flight itself (`VICTORY_CARD_FETCH_INFLIGHT=1`; off by default, and
/// only with [`relay`]).
///
/// With the relay the thread that lands flights fetched the flagged pieces
/// with a list of its own on the host's queue, the one the submitting
/// thread keeps filling: the fetch ran behind every flight sent meanwhile.
/// Measured on an RTX 3070 Laptop: 140.9 ms a frame of that thread waiting
/// for fetches, for 63 pieces (3.2 MB) in about five fetches, some 28 ms a
/// fetch spent queued behind newer flights; and the submitting thread
/// waited 81.7 ms a frame in "title memory read" settles for that thread.
///
/// With the switch the compare's list does the fetch: right behind the
/// compare, [`CARD_FETCH`] copies each piece it flagged into a slot of a
/// buffer in the PC's memory ([`CardInflight`]), so when the flight's fence
/// is reached its bytes are there, and the landing merges them
/// (`Shadow::card_merge_relay`) with no list, signal or wait of its own.
/// The merge's "fetched after" is the flight's own send number
/// (`CardPlan::sent_as`): see [`Host::relay_card_back`] for why that is
/// exact and when a landing falls back to the old fetch.
fn inflight_fetch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_CARD_FETCH_INFLIGHT").is_none_or(|v| v != "0"))
}

/// The bytes of the PC's memory pieces fetched inside flights go to
/// ([`inflight_fetch`]; `VICTORY_CARD_FETCH_INFLIGHT_MB`, 64): 1,024 slots
/// ([`inflight_slots`]). A flight whose flagged pieces find no free slot
/// lands the old way.
fn inflight_fetch_bytes() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_FETCH_INFLIGHT_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64).max(1) << 20
    })
}

/// A slot of [`CARD_FETCH`]: a 64 KiB piece as the compare cuts it, widened
/// to 16 bytes at both ends (one more 16-byte step where the copy does not
/// start at a multiple of 16 in its piece).
pub(crate) const INFLIGHT_SLOT: u64 = (64 << 10) + 16;

/// The slots for `bytes` asked of [`inflight_fetch_bytes`]: one per 64 KiB,
/// rounded down to a power of two (at least 1, at most 2^15: the shader's
/// byte offsets into the slots are 32-bit), so that
/// `ticket % slots` runs on without a jump when the 32-bit ticket wraps
/// (2^32 is a multiple of it; with 1,023 slots it would jump by 4 and two
/// tickets in the air could share a slot). The buffer is `slots` times
/// [`INFLIGHT_SLOT`], a little over `bytes`.
pub(crate) fn inflight_slots(bytes: u64) -> u32 {
    let wanted = (bytes >> 16).clamp(1, 1 << 15);
    1u32 << (63 - wanted.leading_zeros())
}

/// [`CARD_FETCH`]'s table entry for a piece the compare did not flag.
pub(crate) const INFLIGHT_NONE: u32 = 0xffff_ffff;

/// Where piece `i` of `span` starts in its [`CARD_FETCH`] slot, as an
/// offset of the copy: the compare's lower bound of the piece, widened down
/// to 16 bytes (`CARD_COMPARE`, before clamping to the declared range).
/// What `Shadow::card_piece` gives for the piece lies at or above it, and
/// within [`INFLIGHT_SLOT`] of it.
pub(crate) fn inflight_piece_from(span: &crate::shadow::CardSpan, i: u32) -> usize {
    let lo = (span.first + i) as usize * 65536;
    let lo = lo.saturating_sub(span.skew as usize);
    lo & !15
}

/// Whether the ticket `k` of [`CARD_FETCH`]'s counter gets a slot, with
/// every ticket below `floor` landed and `slots` slots: the slot is
/// `k % slots`. The tickets of flights still in the air are at or above
/// `floor` (they are taken in the queue's order and flights land in that
/// order), so two that get a slot are fewer than `slots` apart and never
/// share one. The arithmetic of the shader, for the tests.
pub(crate) fn inflight_gets_slot(k: u32, floor: u32, slots: u32) -> bool {
    k.wrapping_sub(floor) < slots
}

/// The fetch inside a flight ([`inflight_fetch`]), run in the compare's list
/// right behind the compare of a declared range (a UAV barrier between):
/// one group per piece (looping where a range has more than 65,535); where
/// `differs` flags the piece, its first thread takes a ticket of the
/// counter (`table`'s dword 0) and, if [`inflight_gets_slot`], the group
/// copies the piece, cut and widened as the compare hashes it, into slot
/// `ticket % slots` of `fetched`. Every piece's entry in `table` (dword 1 +
/// its dword in `differs`) is written: the ticket, also one that got no
/// slot (the landing repeats the test with the plan's `landed`), or
/// [`INFLIGHT_NONE`].
pub(crate) const CARD_FETCH: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2)"
#define SLOT 65552u
#define NONE 0xffffffffu
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint landed;   // every ticket below it is landed
    uint slots;    // slots of `fetched`
    uint groups;   // groups dispatched
};
ByteAddressBuffer now : register(t0);
RWByteAddressBuffer differs : register(u0);
RWByteAddressBuffer table : register(u1);
RWByteAddressBuffer fetched : register(u2);
groupshared uint ticket;
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    [loop]
    for (uint i = group.x; i < pieces; i += groups) {
        if (t == 0u) {
            uint entry = NONE;
            if (differs.Load(out_at + i * 4u) != 0u) {
                uint k;
                table.InterlockedAdd(0, 1u, k);
                entry = k;
            }
            table.Store(4u + out_at + i * 4u, entry);
            ticket = entry;
        }
        GroupMemoryBarrierWithGroupSync();
        uint k = ticket;
        GroupMemoryBarrierWithGroupSync();
        if (k != NONE && (k - landed) < slots) {
            uint piece = first + i;
            uint lo = piece * 65536u;
            lo = lo > skew ? lo - skew : 0u;
            uint hi = min((piece + 1u) * 65536u - skew, size);
            lo = lo & ~15u;
            hi = (hi + 15u) & ~15u;
            uint into = (k % slots) * SLOT;
            [loop]
            for (uint at = lo + t * 16u; at < hi; at += 1024u) {
                fetched.Store4(into + (at - lo), now.Load4(at));
            }
        }
    }
}
"#;

/// The copy loop of [`CARD_FETCH`] that [`card_fetch_source`] replaces.
const CARD_FETCH_LOOP: &str = r#"            [loop]
            for (uint at = lo + t * 16u; at < hi; at += 1024u) {
                fetched.Store4(into + (at - lo), now.Load4(at));
            }
"#;

/// The same copy with eight loads in flight per lane, then their eight
/// stores: the same bytes to the same places of the slot.
const CARD_FETCH_LOOP_WIDE: &str = r#"            uint at = lo + t * 16u;
            [loop]
            for (; at + 7168u < hi; at += 8192u) {
                uint4 v0 = now.Load4(at);
                uint4 v1 = now.Load4(at + 1024u);
                uint4 v2 = now.Load4(at + 2048u);
                uint4 v3 = now.Load4(at + 3072u);
                uint4 v4 = now.Load4(at + 4096u);
                uint4 v5 = now.Load4(at + 5120u);
                uint4 v6 = now.Load4(at + 6144u);
                uint4 v7 = now.Load4(at + 7168u);
                uint o = into + (at - lo);
                fetched.Store4(o, v0);
                fetched.Store4(o + 1024u, v1);
                fetched.Store4(o + 2048u, v2);
                fetched.Store4(o + 3072u, v3);
                fetched.Store4(o + 4096u, v4);
                fetched.Store4(o + 5120u, v5);
                fetched.Store4(o + 6144u, v6);
                fetched.Store4(o + 7168u, v7);
            }
            [loop]
            for (; at < hi; at += 1024u) {
                fetched.Store4(into + (at - lo), now.Load4(at));
            }
"#;

/// [`CARD_FETCH`], or with `wide` the same shader whose lanes have eight
/// loads in flight ([`card_fetch_wide`]).
pub(crate) fn card_fetch_source(wide: bool) -> String {
    debug_assert!(CARD_FETCH.contains(CARD_FETCH_LOOP));
    if wide { CARD_FETCH.replace(CARD_FETCH_LOOP, CARD_FETCH_LOOP_WIDE) } else { CARD_FETCH.to_string() }
}

/// The group size of [`CARD_FETCH`]'s line in [`card_fetch_source_lanes`].
const CARD_FETCH_GROUP: &str = "[numthreads(64, 1, 1)]";

/// [`card_fetch_source`] with `lanes` threads to a group (a power of two
/// from 64 to 1,024; 64 gives [`card_fetch_source`] itself): each lane
/// copies 16 bytes every `lanes * 16` bytes of its piece, and with `wide`
/// has as many loads in flight as fit in the piece, up to eight
/// ([`card_fetch_lanes`]). The same tickets, slots and bytes.
pub(crate) fn card_fetch_source_lanes(wide: bool, lanes: u32) -> String {
    if lanes == 64 {
        return card_fetch_source(wide);
    }
    debug_assert!(lanes.is_power_of_two() && (64..=1024).contains(&lanes));
    debug_assert!(CARD_FETCH.contains(CARD_FETCH_GROUP));
    let step = lanes * 16;
    let mut copy = String::new();
    let in_flight = (65536 / step).clamp(1, 8);
    if wide && in_flight > 1 {
        let last = step * (in_flight - 1);
        copy += "            uint at = lo + t * 16u;\n            [loop]\n";
        copy += &format!("            for (; at + {last}u < hi; at += {}u) {{\n", step * in_flight);
        for k in 0..in_flight {
            copy += &format!("                uint4 v{k} = now.Load4(at + {}u);\n", step * k);
        }
        copy += "                uint o = into + (at - lo);\n";
        for k in 0..in_flight {
            copy += &format!("                fetched.Store4(o + {}u, v{k});\n", step * k);
        }
        copy += "            }\n            [loop]\n";
        copy += &format!("            for (; at < hi; at += {step}u) {{\n");
    } else {
        copy += "            [loop]\n";
        copy += &format!("            for (uint at = lo + t * 16u; at < hi; at += {step}u) {{\n");
    }
    copy += "                fetched.Store4(into + (at - lo), now.Load4(at));\n            }\n";
    CARD_FETCH.replace(CARD_FETCH_LOOP, &copy).replace(CARD_FETCH_GROUP, &format!("[numthreads({lanes}, 1, 1)]"))
}

/// [`CARD_FETCH`] with [`card_fetch_pages`] and `lanes` threads to a group
/// (as [`card_fetch_source_lanes`]): the piece's dword of `differs` is the
/// mask of its pages that changed ([`CARD_COMPARE_PAGES`]), and only those
/// pages are copied, each to its place in the slot (the slot as before:
/// page `j` at `j * 4096` from the piece's widened lower bound). The rest
/// of the slot is not written and not read ([`inflight_page_runs`]).
pub(crate) fn card_fetch_pages_source(lanes: u32) -> String {
    let lanes = if lanes.is_power_of_two() && (64..=1024).contains(&lanes) { lanes } else { 64 };
    debug_assert!(CARD_FETCH.contains(CARD_FETCH_LOOP) && CARD_FETCH.contains(CARD_FETCH_GROUP));
    let step = lanes * 16;
    let copy = format!(
        r#"            uint mask = differs.Load(out_at + i * 4u);
            [loop]
            for (uint j = 0u; j < {PIECE_PAGES}u; j++) {{
                if (((mask >> j) & 1u) == 0u) continue;
                uint plo = lo + j * 4096u;
                uint phi = min(plo + 4096u, hi);
                [loop]
                for (uint at = plo + t * 16u; at < phi; at += {step}u) {{
                    fetched.Store4(into + (at - lo), now.Load4(at));
                }}
            }}
"#
    );
    CARD_FETCH.replace(CARD_FETCH_LOOP, &copy).replace(CARD_FETCH_GROUP, &format!("[numthreads({lanes}, 1, 1)]"))
}

/// The threads of a group of the fetch inside flights
/// (`VICTORY_CARD_FETCH_LANES`: 64, the default, as before; 128, 256, 512
/// or 1024; anything else is 64).
///
/// The card's clock put "fetches in flight" at 25 ms a frame for 1,341
/// pieces, 83 MB (kl128): 3.3 GB/s into the PC's memory. A flagged piece is
/// one group, and a list's fetch has some 110 flagged pieces: one or two
/// 64-lane waves per compute unit of the card, each lane storing 16 bytes
/// to the PC's memory at a time, so the card waits on the trip of few
/// stores. With 256 lanes a piece is four waves on its unit, with 1,024
/// sixteen, each lane a quarter or a sixteenth of the trips; an unflagged
/// piece still ends at its first thread's look at `differs`.
fn card_fetch_lanes() -> u32 {
    static LANES: OnceLock<u32> = OnceLock::new();
    *LANES.get_or_init(|| parse_card_fetch_lanes(std::env::var("VICTORY_CARD_FETCH_LANES").ok().as_deref()))
}

/// [`card_fetch_lanes`]'s reading of its switch.
#[allow(clippy::manual_unwrap_or)]
pub(crate) fn parse_card_fetch_lanes(value: Option<&str>) -> u32 {
    match value.and_then(|v| v.trim().parse::<u32>().ok()) {
        Some(n @ (128 | 256 | 512 | 1024)) => n,
        _ => 64,
    }
}

/// Whether the fetch inside flights ([`inflight_fetch`]) has eight loads in
/// flight per lane (`VICTORY_CARD_FETCH_WIDE=1`; off by default).
///
/// The card's clock puts "fetches in flight" at some 19 ms a frame for
/// 69 MB (kl56): about 3.6 GB/s, for pieces that go from the card's memory
/// to the PC's. Each lane of [`CARD_FETCH`] loads 16 bytes and stores them
/// before its next load, 64 trips one after the other per piece, and one
/// group copies a piece: some 65 groups a flight. The wide loop issues
/// eight loads, then their eight stores; the bytes and the slot are the
/// same.
fn card_fetch_wide() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_FETCH_WIDE").is_none_or(|v| v != "0"))
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists, and no timing so far names them: each walks its 64 KiB pieces
/// 16 bytes at a time, 4,096 steps one after the other, so a pass takes
/// the time of one piece however few its pieces are. Run 102 sent up 514
/// ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1"))
}

/// Whether the list that sends ranges up into copies in the card's memory
/// sends up every copy's ranges first, then moves them all with one barrier
/// and hashes them all (`VICTORY_CARD_SYNC_BATCH=1`; off by default).
///
/// It went copy by copy: the ranges, a barrier, the copy's hashes, and the
/// next copy's ranges. A barrier waits for the card to finish what is before
/// it, so a submission with forty copies to send up drained the card forty
/// times in this list, each copy's few small hash passes alone on it. The
/// same copies, hashes and states, in two stretches.
fn card_sync_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_SYNC_BATCH").is_none_or(|v| v != "0"))
}

/// Fewer and cheaper uploads to copies in the card's memory
/// (`VICTORY_CARD_UPLOAD_LEAN=1`; off by default):
/// 1. Dirty runs and patches are merged into fewer, larger copies.
/// 2. Uploads run on a copy queue alongside title lists; the direct queue waits
///    on its fence only right before the first list that reads or writes them.
/// 3. Hashes are skipped or deferred when copies have no dirty run or no
///    `GpuWrite` since the last compare.
pub(crate) fn card_upload_lean() -> bool {
    #[cfg(test)]
    if let Some(on) = CARD_UPLOAD_LEAN_IN_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_UPLOAD_LEAN").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static CARD_UPLOAD_LEAN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_card_upload_lean_for_test<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = CARD_UPLOAD_LEAN_IN_TEST.replace(Some(on));
    let out = f();
    CARD_UPLOAD_LEAN_IN_TEST.set(prev);
    out
}

/// Telemetry for `VICTORY_CARD_UPLOAD_LEAN=1`:
/// 0: bytes copied on the copy queue
/// 1: `CopyBufferRegion` calls emitted on the copy queue
/// 2: copy-queue batches submitted
/// 3: direct-queue waits placed at run 0
/// 4: direct-queue waits placed at run > 0 (overlapped with earlier lists)
/// 5: direct-queue waits placed at end (overlapped with all lists)
/// 6: rehash piece runs deferred/skipped (no GpuWrite in submission)
/// 7: rehash passes run
/// 8: stale patch runs merged away (raw - merged)
/// 9: transient staging patches merged away (raw - merged)
static CARD_UPLOAD_LEAN_STATS: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

pub(crate) fn note_stale_patch_merge(raw: u64, merged: u64) {
    CARD_UPLOAD_LEAN_STATS[8].fetch_add(raw.saturating_sub(merged), Ordering::Relaxed);
}

pub(crate) fn note_transient_patch_merge(raw: u64, merged: u64) {
    CARD_UPLOAD_LEAN_STATS[9].fetch_add(raw.saturating_sub(merged), Ordering::Relaxed);
}

static RELAY_FETCH_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PENDING_COPY_WAIT: Mutex<Option<(ID3D12Fence, u64)>> = Mutex::new(None);

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each.
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// Whether the thread that lands flights ([`relay`]) merges the pieces it
/// fetched on several threads (`VICTORY_RELAY_WIDE_MERGE=1`; off by
/// default). [`wide_merge`] is for the merge without the relay.
///
/// kl02: the landing thread was 138-155 ms a frame landing, of which
/// 101-113 ms waiting for fetches; the rest is mostly the merge of some
/// 1,240 pieces (80 MB) a frame, one after the other, each read from title
/// memory and written back through the kernel (`Shadow::card_merge_relay`).
/// The submitting thread waits for that thread in its settles. With the
/// switch the pieces are merged on the threads kept for the snapshots
/// ([`crate::shadow::wide_run`]) in groups ([`merge_groups`]): pieces of
/// copies whose title memory overlaps are one group, merged on one thread
/// in the order the landing gives them, so a title byte two copies hold,
/// or a piece two flights brought, is merged as one thread merges it.
fn relay_wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY_WIDE_MERGE").is_none_or(|v| v != "0"))
}

/// A piece the relay merges: the copy, its offsets `[lo, hi)`, the address
/// of the card's bytes for them in the PC's memory, and the number of the
/// send it was fetched after (`Shadow::card_merge_relay`).
type RelayPiece = (std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64);

/// Merges one piece; the bytes written into title memory.
fn merge_relay_piece(
    piece: &RelayPiece,
    title: &mut Vec<u8>,
    walls: bool,
    owners: &crate::writeback::Owners,
) -> usize {
    let (shadow, lo, hi, at, after) = piece;
    // SAFETY: the caller's: `[at, at + hi - lo)` is mapped memory the card
    // has written, and stays so until the merge returns.
    let gpu = unsafe { std::slice::from_raw_parts(*at as *const u8, hi - lo) };
    let merged = shadow.card_merge_relay(*lo, gpu, *after, title, owners);
    crate::copyback::stat_fetched_merged(shadow, (hi - lo) as u64, merged as u64);
    crate::copyback::probe_copied_back(shadow, shadow.start as usize + *lo, hi - lo);
    if walls {
        shadow.walls_merged(gpu.len(), merged);
    }
    merged
}

/// The relay's merge of `pieces`, in their order on this thread, or with
/// [`relay_wide_merge`] in [`merge_groups`] on several. The bytes written
/// into title memory. The pieces' card bytes must stay mapped and unchanged
/// until it returns (it returns when every piece is merged).
fn merge_relay_pieces(
    pieces: &[RelayPiece],
    walls: bool,
    owners: &crate::writeback::Owners,
) -> usize {
    // Distinct title addresses can show the same physical block. Dword
    // landing keeps the input order across those views as well as overlaps.
    let groups = if !crate::land::active() && relay_wide_merge() && pieces.len() >= 8 {
        merge_groups(
            &pieces
                .iter()
                .map(|p| {
                    let (start, len) = p.0.span();
                    (start, start + len)
                })
                .collect::<Vec<_>>(),
        )
    } else {
        Vec::new()
    };
    if groups.len() < 2 {
        let mut title = Vec::new();
        return pieces
            .iter()
            .map(|p| merge_relay_piece(p, &mut title, walls, owners))
            .sum();
    }
    RELAY_WIDE[0].fetch_add(1, Ordering::Relaxed);
    RELAY_WIDE[1].fetch_add(groups.len() as u64, Ordering::Relaxed);
    let total = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let jobs: Vec<Box<dyn FnOnce() + Send>> = groups
        .into_iter()
        .map(|group| {
            let mine: Vec<RelayPiece> = group.iter().map(|&i| pieces[i].clone()).collect();
            let total = total.clone();
            let owners = owners.clone();
            Box::new(move || {
                let mut title = Vec::new();
                let n: usize = mine
                    .iter()
                    .map(|p| merge_relay_piece(p, &mut title, walls, &owners))
                    .sum();
                total.fetch_add(n, Ordering::Relaxed);
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    crate::shadow::wide_run(jobs);
    total.load(Ordering::Relaxed)
}

/// Since the last frame line, with [`relay_wide_merge`]: merges spread
/// over threads, and the groups they were cut into.
static RELAY_WIDE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The pieces (by their copies' title ranges `[start, end)`, in the order
/// they are to be merged) in groups that can be merged at the same time:
/// pieces whose ranges overlap, directly or through others, are in one
/// group, each group's pieces in their order, the groups in the order of
/// their first piece. Every piece is in one group.
fn merge_groups(ranges: &[(u64, u64)]) -> Vec<Vec<usize>> {
    let mut by_start: Vec<usize> = (0..ranges.len()).collect();
    by_start.sort_by_key(|&i| (ranges[i].0, i));
    let mut group_of = vec![0usize; ranges.len()];
    let (mut groups, mut end) = (0usize, None::<u64>);
    for &i in &by_start {
        let (a, b) = ranges[i];
        match end {
            Some(e) if a < e => end = Some(e.max(b)),
            _ => {
                groups += 1;
                end = Some(b);
            }
        }
        group_of[i] = groups - 1;
    }
    // In the order of their first piece; each in the pieces' order.
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut slot: Vec<Option<usize>> = vec![None; groups];
    for (i, &g) in group_of.iter().enumerate() {
        let at = *slot[g].get_or_insert_with(|| {
            out.push(Vec::new());
            out.len() - 1
        });
        out[at].push(i);
    }
    out
}

#[cfg(test)]
mod merge_group_tests {
    use super::merge_groups;

    fn overlap(a: (u64, u64), b: (u64, u64)) -> bool {
        a.0 < b.1 && b.0 < a.1
    }

    #[test]
    fn overlapping_copies_share_a_group_and_order_is_kept() {
        // Copy A [0,100) twice, B [100,200) touching A, C [150,300)
        // overlapping B, D [1000,1100) apart.
        let a = (0, 100);
        let b = (100, 200);
        let c = (150, 300);
        let d = (1000, 1100);
        let ranges = [c, a, d, b, a, c, d];
        let groups = merge_groups(&ranges);
        assert_eq!(groups, vec![vec![0, 3, 5], vec![1, 4], vec![2, 6]]);
    }

    /// Random ranges: every piece once, each group in order, no two pieces
    /// of different groups overlap, and pieces of one group are joined by
    /// overlaps.
    #[test]
    fn random_ranges_give_groups_apart_from_one_another() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..300 {
            let n = (next() % 40) as usize;
            let ranges: Vec<(u64, u64)> = (0..n)
                .map(|_| {
                    let a = next() % 2000;
                    (a, a + 1 + next() % 200)
                })
                .collect();
            let groups = merge_groups(&ranges);
            let mut seen: Vec<usize> = groups.iter().flatten().copied().collect();
            for g in &groups {
                assert!(g.windows(2).all(|w| w[0] < w[1]), "a group keeps the pieces' order");
            }
            assert!(groups.windows(2).all(|w| w[0][0] < w[1][0]), "groups in the order of their first piece");
            seen.sort_unstable();
            assert_eq!(seen, (0..n).collect::<Vec<_>>());
            for (x, gx) in groups.iter().enumerate() {
                for gy in &groups[x + 1..] {
                    for &i in gx {
                        for &j in gy {
                            assert!(!overlap(ranges[i], ranges[j]), "pieces of two groups overlap");
                        }
                    }
                }
                // Joined: from the first piece every other is reached by overlaps.
                let mut reached = vec![gx[0]];
                let mut grew = true;
                while grew {
                    grew = false;
                    for &i in gx {
                        if !reached.contains(&i) && reached.iter().any(|&r| overlap(ranges[r], ranges[i])) {
                            reached.push(i);
                            grew = true;
                        }
                    }
                }
                assert_eq!(reached.len(), gx.len(), "a group is joined by overlaps");
            }
        }
    }
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
    /// Whether what shaders wrote there stays on the card: nothing of it is
    /// fetched or landed (`crate::wcskip`, `VICTORY_SKIP_WC_BACK=1`).
    left: bool,
    /// Whether this range was compared ahead of sends (`lean::Lean::ahead`).
    ahead: bool,
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// Hash the bytes forwarded by card steps before the title lists run.
    mirror_before: Option<ID3D12CommandList>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    _stale_upload: Option<stale_upload::Upload>,
    _ordinary_upload: Option<stale_upload::Ordinary>,
    transient_upload: Option<(card_staging::Upload, u64)>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`relay`], the number of this plan's send of changed ranges
    /// (`QUEUE_ORDER`); else 0.
    sent_as: u64,
    /// Whether the compare's list fetches the flagged pieces itself
    /// ([`inflight_fetch`]): every compared range has its [`CARD_FETCH`].
    inflight: bool,
    /// The `CardInflight::landed` its [`CARD_FETCH`] was told: which of its
    /// tickets got a slot ([`inflight_gets_slot`]).
    inflight_landed: u32,
    /// Async copy-queue upload state (`VICTORY_CARD_UPLOAD_LEAN=1`).
    copy_upload: Option<(ID3D12Fence, u64, Prelude)>,
    copy_wait: Option<(ID3D12Fence, u64)>,
    wait_at_run: usize,
    post_rehash: Option<ID3D12CommandList>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextureRefresh {
    Check,
    Upload,
    Bake,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, and how
    /// the card could bring the bytes instead ([`card_steps`]).
    Fill(usize, usize, usize, card_steps::FillTo),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>, TextureRefresh),
    /// Checks whether an already-uploaded texture (whose staging buffer was
    /// dropped) changed in title memory: once per submission.
    TextureCheck(std::sync::Arc<crate::texture::History>),
}

#[derive(Default)]
struct RawCopyCoverage {
    directory: usize,
    revision: u64,
    read: usize,
    written: usize,
}

impl RawCopyCoverage {
    fn advance(
        &mut self,
        count: usize,
        writes: bool,
    ) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        let reads = self.read..count;
        self.read = count;
        let new_writes = if writes { self.written..count } else { count..count };
        if writes {
            self.written = count;
        }
        (reads, new_writes)
    }
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    /// Upload buffers held until list reset: (buffer, mapped ptr, cap, return to pool).
    uploads: Vec<(ID3D12Resource, usize, u64, bool)>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize)>,
    raw_copies: RawCopyCoverage,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize>,
    /// Last alias source copied into each host destination on this list.
    alias_copies: std::collections::HashMap<usize, usize>,
    /// Indexed texture records already prepared by this list.
    indexed_textures: std::collections::HashSet<(u64, u64)>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, its
    /// capacity, the title memory they go to, the bytes of a row, the rows,
    /// the title's row pitch.
    backs: Vec<(ID3D12Resource, u64, usize, [usize; 3])>,
    after: Vec<Box<dyn Fn() + Send>>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    back_wanted: Vec<usize>,
    /// Those copies, whose texels go to title memory once the list has run.
    texture_backs: Vec<crate::texback::Back>,
    /// Title memory used in place that the list's shaders may write
    /// (address, end): nothing is copied back, but CPU reads of it wait
    /// for the list ([`placed_writes_wait`]).
    placed_writes: Vec<PlacedWrite>,
    /// Whether a step zeroes the indirect-work budget.
    budget_zeroed: bool,
    /// The private scratch buffer a clamp left in INDIRECT_ARGUMENT.
    indirect_readable: usize,
    /// Textures detiled on the card that the list uploads: the prelude
    /// detiles them (`crate::detile`).
    detiles: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// Eligible 2D textures detiled together in the prelude into one shared
    /// scratch buffer (`VICTORY_DETILE_BATCH=1`), copied directly to each
    /// destination texture (already in `COPY_DEST`).
    batched_detiles: Vec<(std::sync::Arc<crate::texture::Staging>, ID3D12Resource)>,
}

impl Deferred {
    fn refresh(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if self.refreshed.insert(key) {
            self.copies.push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Inserts off-thread refreshes at `at` while preserving exact `copies`
    /// and `refreshed` epoch deduplication across steps recorded meanwhile.
    fn insert_refreshes_at(&mut self, at: usize, found: Vec<aside::Refresh>) {
        if found.is_empty() {
            return;
        }
        let at = at.min(self.copies.len());
        let epoch_start = self.copies[..at]
            .iter()
            .rposition(|s| matches!(s, Step::Copy(..) | Step::Run(_)))
            .map_or(0, |p| p + 1);
        let mut seen: std::collections::HashSet<(usize, usize, usize)> = self.copies[epoch_start..at]
            .iter()
            .filter_map(|s| match s {
                Step::Refresh(shadow, addr, len) => {
                    Some((std::sync::Arc::as_ptr(shadow) as usize, *addr, *len))
                }
                _ => None,
            })
            .collect();
        let mut inserted_keys = std::collections::HashSet::new();
        let mut steps = Vec::new();
        for (shadow, addr, len) in found {
            let key = (std::sync::Arc::as_ptr(&shadow) as usize, addr, len);
            if seen.insert(key) {
                inserted_keys.insert(key);
                steps.push(Step::Refresh(shadow, addr, len));
            }
        }
        if steps.is_empty() {
            return;
        }
        let tail_end = self.copies[at..]
            .iter()
            .position(|s| matches!(s, Step::Copy(..) | Step::Run(_)))
            .map_or(self.copies.len(), |p| at + p);
        let same_epoch_to_end = tail_end == self.copies.len();
        if tail_end > at {
            let mut write = at;
            for read in at..tail_end {
                let dup = matches!(
                    &self.copies[read],
                    Step::Refresh(s, addr, len)
                        if inserted_keys.contains(&(std::sync::Arc::as_ptr(s) as usize, *addr, *len))
                );
                if !dup {
                    if write != read {
                        self.copies.swap(write, read);
                    }
                    write += 1;
                }
            }
            if write < tail_end {
                self.copies.drain(write..tail_end);
            }
        }
        if same_epoch_to_end {
            self.refreshed.extend(inserted_keys);
        }
        self.copies.splice(at..at, steps);
    }

    fn invalidate_refreshes(&mut self) {
        self.refreshed.clear();
        self.raw_copies.read = 0;
    }

    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, data: usize, cap: u64, size: u64, pooled: bool) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push((buffer, data, cap, pooled));
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
        for (buffer, data, cap, pooled) in self.uploads.drain(..) {
            if pooled {
                give_upload(buffer, data as *mut u8, cap);
            }
        }
        for (buffer, cap, _, _) in self.backs.drain(..) {
            give_read_back(buffer, cap);
        }
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1`; off by default, and off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
/// (`VICTORY_ASYNC_PRESENT=1` enables this at any [`late`] stage without
/// enabling [`late_exact`]; `=0` keeps presents synchronous; off by default
/// under `VICTORY_LATE_WAIT=1`).
pub(crate) fn late_free_present() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        late_free_present_for(
            late_stage(),
            std::env::var("VICTORY_ASYNC_PRESENT").ok().as_deref().or(Some("1")),
        )
    })
}

fn late_free_present_for(stage: u8, async_present: Option<&str>) -> bool {
    if stage == 0 {
        return false;
    }
    match async_present.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => stage > 2,
    }
}

/// The relay's first stage (`VICTORY_RELAY=1`; off by default; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default
    // since the walls of the first room were found drawn in every run with
    // this set and in fewer than half without it).
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_none_or(|v| v == "2"))
}

/// Use a dedicated copy queue for the relay's fallback card-buffer fetches.
fn relay_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY_COPY").is_none_or(|v| v != "0"))
}

/// Whether landed host lists are reset and recycled off the submitting and
/// recording threads (`VICTORY_ASYNC_RECYCLE=1`; off by default).
pub(crate) fn async_recycle_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| async_recycle_from(std::env::var("VICTORY_ASYNC_RECYCLE").ok().as_deref()))
}

fn async_recycle_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Decides whether `land()` runs inline on the submitting thread or is poked
/// onto `victory-late-wait`. Returns `(recycle_inline, wake_helper)`.
fn recycle_inline_decision(
    relay_active: bool,
    async_recycle: bool,
    pending: usize,
    poke: &mut bool,
) -> (bool, bool) {
    if !relay_active || !async_recycle {
        return (true, false);
    }
    if pending > 0 && pending <= 64 {
        *poke = true;
        (false, true)
    } else {
        (pending > 64, false)
    }
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
static RELAY_COPY_FETCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Fences and labels published before a later flight in the same landing was copied back.
static EARLY_FENCES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Paged stores whose effects have not been published to the CPU watchers.
static PAGED_WRITERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since the last frame-rate line, with [`inflight_fetch`]: pieces merged
/// from the slots their flights fetched them to, their bytes, landings that
/// went the old way because a plan's pieces overflowed the slots, and
/// landings that fetched the old way (for any reason, overflow too).
static INFLIGHT_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// After a fetch the old way taken with the queue's count at `after`, for
/// plans whose highest send is `landed`: up to which send the notes of
/// sends to card copies may go (`crate::shadow::relay_fetched`).
///
/// Without [`inflight_fetch`] every later merge is of a later fetch, whose
/// count is `after` or more: notes up to `after` are of no use, as before.
/// With it, a flight still in the air, sent before the fetch, merges its
/// own slot with "fetched after" its own send, which may be below `after`:
/// it needs the notes of the sends between, or it takes the title's bytes
/// that went up in them for its shaders' writes and puts its older card
/// bytes over them. (Flights 5, 6, 7 in the air; 5 lands the old way with
/// the count at 7; a title byte went up in send 7 into a piece 6's shaders
/// write; 6 lands from its slot, which holds that byte from before send 7.)
/// So the mark goes only to the landed plans' highest send: every flight
/// still to land was sent after it, and every later fetch the old way
/// takes a count at least that high. (`CardInflight::brought` is another
/// matter: the card's bytes the fetch put in the CPU's side, not the
/// title's.)
pub(crate) fn fallback_fetched_mark(inflight: bool, after: u64, landed: Option<u64>) -> u64 {
    match (inflight, landed) {
        (false, _) => after,
        (true, Some(landed)) => landed.min(after),
        (true, None) => 0,
    }
}

/// The landed mark of [`CARD_FETCH`]'s tickets after ticket `k` landed: one
/// past `k` if that is ahead of `landed`, in wrapping order (tickets in the
/// air are always within 2^31 of the mark), else `landed`.
pub(crate) fn inflight_raise(landed: u32, k: u32) -> u32 {
    let next = k.wrapping_add(1);
    if (next.wrapping_sub(landed) as i32) > 0 { next } else { landed }
}

/// With [`inflight_fetch`], after a landing merged (either way): the tickets
/// these plans' fetches took are landed, and their slots may be written
/// over. Plans land in the line's order and tickets are taken in the
/// queue's (a UAV barrier opens every compare's list), so every ticket of a
/// plan in the air is ahead of these.
///
/// The counter is never reset and wraps after 2^32 tickets: the mark is
/// raised in wrapping order ([`inflight_raise`]), and the slots are a power
/// of two, so `k % slots` runs on across the wrap. shortcut: ticket
/// 0xffff_ffff reads as [`INFLIGHT_NONE`]; a flagged piece that draws it
/// copies nothing and its landing goes the old way, once every 2^32.
fn inflight_tickets_landed(plans: &[&CardPlan]) {
    let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = work.as_mut() else {
        return;
    };
    let dwords = (work.differs.2 / 4) as usize;
    let Some(inflight) = work.inflight.as_mut() else {
        return;
    };
    // SAFETY: the mapping of the tickets; these plans' fetches have run.
    let table = unsafe { std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords) };
    for plan in plans.iter().filter(|p| p.inflight) {
        for r in plan.ranges.iter().filter(|r| r.compared) {
            for p in 0..r.span.pieces {
                if let Some(&k) = table.get((r.at + p) as usize)
                    && k != INFLIGHT_NONE
                {
                    inflight.landed = inflight_raise(inflight.landed, k);
                }
            }
        }
    }
    // Every flight still to land was sent after these: what fetches the old
    // way brought up to them concerns none of them.
    if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
        inflight.brought.retain(|b| b.3 > last);
    }
}

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed`: everything ahead of the first flight it has not run. A
/// later flight never lands before an earlier one, and what follows a
/// flight (its bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<u64>], completed: u64) -> usize {
    line.iter().position(|f| f.is_some_and(|f| f > completed)).unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range: all of them
/// flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
/// A range left on the card (`crate::wcskip`): its pieces the compare
/// flagged are counted, nothing else; not compared
/// (`crate::wcskip::left_uncompared`), nothing is known of them and nothing
/// is counted.
fn left_on_card(r: &CardRange, differs: &[u32]) {
    if !r.compared {
        return;
    }
    for p in 0..r.span.pieces {
        if r.compared && differs.get((r.at + p) as usize).is_some_and(|&d| d == 0) {
            continue;
        }
        let (lo, hi) = r.shadow.card_piece(&r.span, p);
        if lo < hi {
            crate::wcskip::skipped((hi - lo) as u64);
        }
    }
}

/// Whether a plan with ranges `(compared, left)` lands from the slots its
/// compare's list fetched into ([`Host::relay_card_inflight`]), the list
/// having done so for every compared range not left (`inflight`): every
/// range is compared, as before; with [`crate::wcskip::left_uncompared`]
/// the left ones need not be (nothing of them lands), and a plan of left
/// ranges alone, which has no compare at all, lands with nothing to merge.
fn lands_in_flight(inflight: bool, ranges: impl Iterator<Item = (bool, bool)>) -> bool {
    lands_in_flight_with(inflight, ranges, crate::wcskip::left_uncompared())
}

fn lands_in_flight_with(inflight: bool, ranges: impl Iterator<Item = (bool, bool)>, uncompared: bool) -> bool {
    let mut landed = 0usize;
    for (compared, left) in ranges {
        if uncompared && left && !compared {
            continue;
        }
        if !compared {
            return false;
        }
        landed += 1;
    }
    inflight || landed == 0
}

fn flagged_pieces(flags: &[(usize, u32, bool)]) -> std::collections::HashSet<(usize, u32)> {
    flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect()
}

#[cfg(test)]
mod relay_tests {
    use super::{flagged_pieces, landable, lands_in_flight_with};

    #[test]
    fn left_ranges_not_compared_still_land_in_flight_only_with_the_switch() {
        // (compared, left) of each range.
        let all = [(true, false), (true, true)];
        let left_out = [(true, false), (false, true)];
        let only_left = [(false, true), (false, true)];
        let unknown = [(false, false), (true, true)];
        for on in [false, true] {
            // As before: every range compared and fetched by the list.
            assert!(lands_in_flight_with(true, all.into_iter(), on));
            assert!(!lands_in_flight_with(false, all.into_iter(), on), "the list did not fetch them all");
            // A range neither compared nor left lands the old way, always.
            assert!(!lands_in_flight_with(true, unknown.into_iter(), on));
        }
        // Off: a left range not compared (no hashes, no room) goes the old way, as before.
        assert!(!lands_in_flight_with(true, left_out.into_iter(), false));
        assert!(!lands_in_flight_with(false, only_left.into_iter(), false));
        // On: nothing of a left range lands, so it does not matter.
        assert!(lands_in_flight_with(true, left_out.into_iter(), true));
        assert!(!lands_in_flight_with(false, left_out.into_iter(), true), "the other range was not fetched");
        // Left ranges alone have no compare and nothing to merge.
        assert!(lands_in_flight_with(false, only_left.into_iter(), true));
    }

    #[test]
    fn copy_queue_reads_between_direct_writes() -> windows::core::Result<()> {
        use super::*;

        let Ok(adapter) = warp_adapter() else { return Ok(()) };
        // SAFETY: the lists are closed before submission. Their resources and
        // allocators are kept alive through completion of the final copy.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            let device = device.unwrap();
            let direct: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())?;
            let (copy, queue) = RelayCopyQueue::new(&device)?;
            let done: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let buffer = |heap, state| -> windows::core::Result<ID3D12Resource> {
                let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let mut result = None;
                device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut result)?;
                Ok(result.unwrap())
            };
            let upload = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let source = buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)?;
            let result = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let mut data = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut data))?;
            data.cast::<[u8; 8]>().write([1, 2, 3, 4, 5, 6, 7, 8]);
            upload.Unmap(0, None);
            let write = |offset| -> windows::core::Result<Prelude> {
                let allocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.CopyBufferRegion(&source, 0, &upload, offset, 4);
                list.Close()?;
                Ok((allocator, list))
            };
            let first = write(0)?;
            let second = write(4)?;
            let (allocator, list) = &copy;
            let read = |offset, value| -> windows::core::Result<()> {
                allocator.Reset()?;
                list.Reset(allocator, None)?;
                list.CopyBufferRegion(&result, offset, &source, 0, 4);
                list.Close()?;
                queue.submit(&direct, &[Some(list.cast()?)], &done, value)
            };
            direct.ExecuteCommandLists(&[Some(first.1.cast()?)]);
            read(0, 1)?;
            direct.ExecuteCommandLists(&[Some(second.1.cast()?)]);
            done.SetEventOnCompletion(1, HANDLE::default())?;
            read(4, 2)?;
            done.SetEventOnCompletion(2, HANDLE::default())?;
            device.GetDeviceRemovedReason()?;
            result.Map(0, None, Some(&mut data))?;
            assert_eq!(data.cast::<[u8; 8]>().read(), [1, 2, 3, 4, 5, 6, 7, 8]);
            result.Unmap(0, None);
        }
        Ok(())
    }

    #[test]
    fn fence_depth_is_empty_only_when_the_card_has_caught_the_submission() {
        assert_eq!(super::fence_depth(0, 0), Some(0));
        assert_eq!(super::fence_depth(4, 4), Some(0));
        assert_eq!(super::fence_depth(3, 5), Some(2));
        // A removed device reports u64::MAX. That is not an empty queue.
        assert_eq!(super::fence_depth(u64::MAX, 5), None);
        assert_eq!(super::fence_depth(6, 5), None);
    }

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (fence 5), its write, a signal, flight (fence 6), its write.
        let line = [Some(5), None, None, Some(6), None];
        assert_eq!(landable(&line, 4), 0);
        assert_eq!(landable(&line, 5), 3);
        assert_eq!(landable(&line, 6), 5);
        assert_eq!(landable(&line, u64::MAX), 5);
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable(&[None, None], 0), 2);
        assert_eq!(landable(&[None, Some(9), None], 8), 1);
        assert_eq!(landable(&[], 3), 0);
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(&line[3..], 5), 0);
        assert_eq!(landable(&line[3..], 6), 2);
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [(a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
        let fetch = flagged_pieces(&flags);
        assert!(fetch.contains(&(a, 3)));
        assert!(!fetch.contains(&(a, 4)));
        assert!(!fetch.contains(&(b, 3)));
        assert!(fetch.contains(&(b, 9)));
        assert_eq!(fetch.len(), 2);
    }

    fn bare(number: u64, placed: Option<(usize, usize)>) -> super::Flight {
        super::Flight {
            paged_writes: None,
            number,
            fence: number,
            lists: Vec::new(),
            order: Vec::new(),
            card: None,
            back: Vec::new(),
            own: None,
            placed: placed
                .into_iter()
                .map(|range| super::PlacedWrite { range, shadow: None })
                .collect(),
            extra_preludes: Vec::new(),
        }
    }

    fn run(number: u64, placed: Option<(usize, usize)>) -> super::Late {
        super::Late::Run(bare(number, placed))
    }

    fn write_at(at: usize, bytes: usize) -> super::Late {
        super::Late::Write(at, crate::queue::Written::Value(1), bytes)
    }

    fn signal(fence: usize, value: u64) -> super::Late {
        super::Late::Signal(fence, value)
    }

    fn publish_log(mut items: Vec<super::Late>, on: bool) -> Vec<String> {
        let mut log = Vec::new();
        if on {
            loop {
                let cut = super::landing_publish_cut(&items);
                if cut == 0 || cut >= items.len() {
                    break;
                }
                for item in items.drain(..cut) {
                    log.push(publish_mark(&item));
                }
            }
        }
        for item in &items {
            if let super::Late::Run(flight) = item
                && super::guards_title_bytes(flight)
            {
                log.push(format!("copy {}", flight.number));
            }
        }
        for item in &items {
            log.push(publish_mark(item));
        }
        log
    }

    fn publish_mark(item: &super::Late) -> String {
        match item {
            super::Late::Run(flight) => format!("run {}", flight.number),
            super::Late::Write(at, _, bytes) => format!("write {at}+{bytes}"),
            super::Late::Signal(fence, value) => format!("signal {fence}:{value}"),
        }
    }

    fn of_kind(log: &[String], kind: &str) -> Vec<String> {
        let mut found: Vec<String> = log.iter().filter(|s| s.starts_with(kind)).cloned().collect();
        found.sort();
        found
    }

    /// Leading flights that guard no title bytes can publish before a later
    /// flight's copy-back. A guarded flight, a write that shares its bytes,
    /// and a landing with nothing left to copy stay one batch. On and off,
    /// the signals and writes are the same and a guarded flight's signal
    /// stays behind its copy.
    #[test]
    fn publish_each_releases_only_unguarded_flights_before_a_later_copy() {
        let guarded_first = vec![run(1, Some((0, 4))), signal(10, 1), run(2, None), signal(11, 1)];
        assert_eq!(super::landing_publish_cut(&guarded_first), 0);

        let all_clear = vec![run(1, None), signal(10, 1), run(2, None), signal(11, 1)];
        assert_eq!(super::landing_publish_cut(&all_clear), 0);
        assert_eq!(super::landing_publish_cut(&[signal(10, 1)]), 0);

        let split = vec![run(1, None), signal(10, 1), run(2, Some((0, 8))), signal(11, 2)];
        assert_eq!(super::landing_publish_cut(&split), 2);

        let overlapped = vec![run(1, None), write_at(0, 4), signal(10, 1), run(2, Some((0, 8)))];
        assert_eq!(super::landing_publish_cut(&overlapped), 0);

        let apart = vec![run(1, None), write_at(100, 4), signal(10, 1), run(2, Some((0, 8))), signal(11, 2)];
        assert_eq!(super::landing_publish_cut(&apart), 3);

        // The second flight's write meets the third flight's bytes, so the
        // second flight stays with that write. The first signal can go.
        let rewind = vec![
            run(1, None),
            signal(10, 1),
            run(2, None),
            write_at(0, 4),
            run(3, Some((0, 8))),
        ];
        assert_eq!(super::landing_publish_cut(&rewind), 2);

        let make = || vec![run(1, None), write_at(100, 4), signal(10, 1), run(2, Some((0, 8))), signal(11, 2)];
        let off = publish_log(make(), false);
        let on = publish_log(make(), true);
        assert_eq!(of_kind(&off, "signal"), of_kind(&on, "signal"));
        assert_eq!(of_kind(&off, "write"), of_kind(&on, "write"));
        assert_eq!(of_kind(&off, "run"), of_kind(&on, "run"));
        assert_eq!(of_kind(&off, "copy"), of_kind(&on, "copy"));
        let at = |log: &[String], line: &str| log.iter().position(|s| s == line).unwrap();
        assert!(at(&off, "copy 2") < at(&off, "signal 11:2"));
        assert!(at(&on, "copy 2") < at(&on, "signal 11:2"));
        assert!(at(&off, "copy 2") < at(&off, "signal 10:1"));
        assert!(at(&on, "signal 10:1") < at(&on, "copy 2"));
        assert!(at(&off, "write 100+4") < at(&off, "signal 10:1"));
        assert!(at(&on, "write 100+4") < at(&on, "signal 10:1"));
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1)
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

#[derive(Clone)]
struct PlacedWrite {
    range: (usize, usize),
    /// The backing resource, kept when card steps can consume placed writes.
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
}

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// What was taken off it to be done on the card ([`card_steps`]).
    own: Option<card_steps::Taken>,
    /// Its bottom-of-pipe writes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Title memory in place its shaders may write.
    placed: Vec<PlacedWrite>,
    paged_writes: Option<crate::pages::Snapshot>,
    /// Pooled preludes used when a `HostList` ran more than once in `runs`.
    extra_preludes: Vec<ExtraPrelude>,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The value signalled on the host's fence behind it.
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// The list of ours that ran ahead of them ([`card_steps`]).
    own: Option<card_steps::Taken>,
    /// Title memory in place its shaders may write.
    placed: Vec<PlacedWrite>,
    paged_writes: Option<crate::pages::Snapshot>,
    #[allow(dead_code)] // Held for its `Drop`, which returns extra preludes to the pool on landing.
    extra_preludes: Vec<ExtraPrelude>,
}

impl Flight {
    fn publish_paged_writes(&self) {
        if let Some(pages) = &self.paged_writes {
            pages.publish_writes();
            PAGED_WRITERS.fetch_sub(1, Ordering::Release);
        }
    }
}

fn writeback_owners<'a>(mut flights: impl Iterator<Item = &'a Flight>) -> crate::writeback::Owners {
    let first = flights.next().expect("at least one finished flight");
    let mut owners = crate::writeback::Owners::single(first.number);
    if !crate::writeback::changed_since(first.number) {
        return owners;
    }
    for flight in flights {
        for (shadow, ranges) in &flight.back {
            owners.declare(flight.number, shadow.id(), ranges);
        }
    }
    owners
}

/// One thing in the line of what waits for the card, in order.
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders may write (address, end), in
    /// order and joined.
    written: Vec<(usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// The value signalled on the host's fence behind the last flight.
    target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// With [`card_steps`]: what the flights being landed write.
    landing: Vec<card_steps::Writer>,
    /// With [`relay`]: host copies (`Arc::as_ptr`) declared by flights currently
    /// being landed (before `copy_back_done` runs).
    landing_back: Vec<usize>,
    /// Pages staged while an older writer could still land through them.
    stale_alias_sources: std::collections::BTreeSet<usize>,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    lists: 0,
    target: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
    landing_back: Vec::new(),
    stale_alias_sources: std::collections::BTreeSet::new(),
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_WRITES: usize = 9;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
pub(crate) fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

fn page_dependencies(runs: &[&HostList], paged: bool) -> bool {
    if PAGED_WRITERS.load(Ordering::Acquire) != 0
        && (!paged || runs.iter().any(|l| l.has_page_consumers()))
    {
        return true;
    }
    if !paged {
        return false;
    }
    let line = line();
    line.settling || line.line.iter().any(|item| match item {
        Late::Run(flight) => has_host_writeback(flight),
        Late::Write(..) => true,
        Late::Signal(..) => false,
    })
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
fn late_blocked(runs: &[&HostList], own: Option<&card_steps::Taken>) -> Option<usize> {
    let (written, copies) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), card_steps::copies(&line))
    };
    blocked_skipping(&written, runs, true, &|list, i| own.is_some_and(|own| own.takes(list, i)))
        .or_else(|| card_steps::copied_read(&copies, runs, own).then_some(WHY_READ))
}

/// Whether flights that write `written` stop a read of `len` bytes at `src`.
fn read_blocked(written: &[(usize, usize)], src: usize, len: usize) -> bool {
    touches(written, src, src + len)
}

/// Whether they stop a title buffer copy (by its source or its destination).
fn copy_blocked(written: &[(usize, usize)], dst: usize, src: usize, len: usize) -> bool {
    read_blocked(written, src, len) || touches(written, dst, dst + len)
}

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(written: &[(usize, usize)], runs: &[&HostList], count: bool) -> Option<usize> {
    blocked_skipping(written, runs, count, &|_, _| false)
}

/// [`blocked_by`], leaving out the steps `skip` names (a list, a step's
/// place in it): those done on the card ([`card_steps`]).
fn blocked_skipping(
    written: &[(usize, usize)],
    runs: &[&HostList],
    count: bool,
    skip: &dyn Fn(&HostList, usize) -> bool,
) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    for list in runs {
        for (i, step) in list.deferred().copies.iter().enumerate() {
            match step {
                &Step::Copy(dst, src, len) => {
                    if copy_blocked(written, dst, src, len) && !skip(list, i) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            card_steps::blocked_read(card_steps::Kind::Copy, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Fill(_, src, len, to) => {
                    if read_blocked(written, *src, *len) && !skip(list, i) {
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                            card_steps::blocked_read(to.kind(), *len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Texture(staging, _) => {
                    let (at, len) = staging.memory();
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            card_steps::blocked_read(card_steps::Kind::Texture, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Run(_) => return Some(WHY_RUN),
                Step::Refresh(_, at, len) | Step::GpuWrite(_, at, len)
                    if crate::memory::ray_memory()
                        && crate::writeback::needs_new_snapshot(*at, at + len, written) =>
                {
                    return Some(WHY_READ);
                }
                &Step::Host(_, (from, to)) if card_steps::placed() && touches(written, from, to) => {
                    return Some(WHY_READ);
                }
                Step::Refresh(..) | Step::GpuWrite(..) | Step::Host(..) | Step::TextureCheck(_) => {}
            }
        }
    }
    None
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
///
/// The answer is the title memory concerned (in order, joined): with
/// [`late_exact`] the ranges where the title's bytes could not be put in
/// beside the flights' writes. Empty: no settle is due. `count`: what was
/// found goes on the frame line.
fn flight_written_copies() -> (Vec<usize>, Vec<usize>) {
    let line = line();
    let mut in_air: Vec<usize> = line
        .line
        .iter()
        .filter_map(|item| match item {
            Late::Run(flight) => Some(flight),
            _ => None,
        })
        .flat_map(|flight| flight.back.iter().map(|(s, _)| std::sync::Arc::as_ptr(s) as usize))
        .collect();
    in_air.sort_unstable();
    in_air.dedup();
    let landing = if line.settling {
        line.landing_back.clone()
    } else {
        Vec::new()
    };
    (in_air, landing)
}

enum StalePlan<'a> {
    None,
    Legacy(&'a refresh_plan::Plan<'a>),
    Lean(&'a refresh_plan::LeanPlan),
}

fn stale_under_flights(
    runs: &[&HostList],
    count: bool,
    candidates: Option<&mut stale_upload::Candidates>,
    plan: Option<&refresh_plan::Plan<'_>>,
) -> Vec<(usize, usize)> {
    let source = match plan {
        Some(plan) => StalePlan::Legacy(plan),
        None => StalePlan::None,
    };
    stale_under_flights_with_source(runs, count, candidates, source)
}

fn stale_under_flights_with_source(
    runs: &[&HostList],
    count: bool,
    candidates: Option<&mut stale_upload::Candidates>,
    source: StalePlan<'_>,
) -> Vec<(usize, usize)> {
    let prep_started = crate::record_timing::start();
    let (in_air, landing) = flight_written_copies();
    let (stale, scan, no_flight_copies) = stale_under_flights_inner(
        runs,
        candidates,
        source,
        &in_air,
        &landing,
        stale_scan_lean(),
        prep_started,
    );
    record_stale_scan_counts(count, &stale, &scan, no_flight_copies);
    stale
}

fn record_stale_scan_counts(
    count: bool,
    stale: &[(usize, usize)],
    scan: &crate::shadow::StaleScan,
    no_flight_copies: u64,
) {
    if count {
        if late_exact() {
            if !stale.is_empty() {
                STALE_STATS[0].fetch_add(1, Ordering::Relaxed);
                STALE_STATS[2].fetch_add(stale.iter().map(|r| (r.1 - r.0) as u64).sum::<u64>() >> 10, Ordering::Relaxed);
            }
        } else {
            stale_count(scan, no_flight_copies);
        }
    }
}

struct PreparedStaleEntry {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    from: usize,
    to: usize,
    skip_no_flight: bool,
    prep: Option<crate::shadow::StalePrepared>,
}

struct EarlyStaleResult {
    own_stale: Vec<(usize, usize)>,
    prepared: Vec<PreparedStaleEntry>,
    no_flight_copies: u64,
    phase1_us: u64,
}

#[derive(Clone, Copy)]
struct StaleRunsPtr(*const *const HostList, usize);
// SAFETY: `EarlyStaleScan` joins its `WideHandle` before `_lists` or the caller's
// `runs` slice can be dropped.
unsafe impl Send for StaleRunsPtr {}
unsafe impl Sync for StaleRunsPtr {}

struct EarlyStaleScan {
    handle: crate::shadow::WideHandle,
    result: std::sync::Arc<Mutex<Option<EarlyStaleResult>>>,
    _lists: Vec<*const HostList>,
}

fn prepare_stale_entries(
    spans: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)],
    in_air: &[usize],
    landing: &[usize],
    lean: bool,
) -> (Vec<PreparedStaleEntry>, u64) {
    let mut no_flight_copies = 0u64;
    let mut prepared = Vec::with_capacity(spans.len());
    for (shadow, from, to) in spans {
        if *from >= *to {
            prepared.push(PreparedStaleEntry {
                shadow: shadow.clone(),
                from: *from,
                to: *to,
                skip_no_flight: false,
                prep: None,
            });
            continue;
        }
        let ptr = std::sync::Arc::as_ptr(shadow) as usize;
        let has_in_air = in_air.binary_search(&ptr).is_ok();
        let mut skip_no_flight = false;
        if !has_in_air {
            no_flight_copies += 1;
            if lean && landing.binary_search(&ptr).is_err() {
                skip_no_flight = true;
            }
        }
        let prep = if skip_no_flight {
            None
        } else {
            shadow.stale_scan_prepare(*from, *to - *from)
        };
        prepared.push(PreparedStaleEntry {
            shadow: shadow.clone(),
            from: *from,
            to: *to,
            skip_no_flight,
            prep,
        });
    }
    (prepared, no_flight_copies)
}

fn start_early_stale_scan(runs: &[&HostList], lean: bool) -> EarlyStaleScan {
    let lists: Vec<*const HostList> = runs.iter().map(|&list| std::ptr::from_ref(list)).collect();
    let at = StaleRunsPtr(lists.as_ptr(), lists.len());
    let result = std::sync::Arc::new(Mutex::new(None));
    let out = result.clone();
    let job: Box<dyn FnOnce() + Send> = Box::new(move || {
        let began = std::time::Instant::now();
        let at = at;
        // SAFETY: `EarlyStaleScan` holds `_lists` until `handle` is joined.
        let run_ptrs = unsafe { std::slice::from_raw_parts(at.0, at.1) };
        let runs: Vec<&HostList> = run_ptrs.iter().map(|&p| unsafe { &*p }).collect();
        let (in_air, landing) = flight_written_copies();
        let mut own_stale = Vec::new();
        let spans = pending_refresh_spans(&runs, &mut own_stale);
        let (prepared, no_flight_copies) = prepare_stale_entries(&spans, &in_air, &landing, lean);
        let phase1_us = began.elapsed().as_micros() as u64;
        *out.lock().unwrap_or_else(|e| e.into_inner()) = Some(EarlyStaleResult {
            own_stale,
            prepared,
            no_flight_copies,
            phase1_us,
        });
    });
    STALE_PARALLEL_STATS[0].fetch_add(1, Ordering::Relaxed);
    let handle = crate::shadow::wide_begin(vec![job]);
    EarlyStaleScan {
        handle,
        result,
        _lists: lists,
    }
}

fn finish_early_stale_scan(
    early: EarlyStaleScan,
    count: bool,
    candidates: Option<&mut stale_upload::Candidates>,
    lean: bool,
) -> Vec<(usize, usize)> {
    let prep_started = crate::record_timing::start();
    early.handle.join();
    let res = early
        .result
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .expect("early stale scan finished without result");
    crate::record_timing::add_since(crate::record_timing::Stage::SubmitStalePrep, prep_started);
    STALE_PARALLEL_STATS[1].fetch_add(res.phase1_us, Ordering::Relaxed);
    let (stale, scan) =
        stale_under_flights_prepared(res.own_stale, res.prepared, candidates, lean);
    let collect_started = crate::record_timing::start();
    record_stale_scan_counts(count, &stale, &scan, res.no_flight_copies);
    crate::record_timing::add_since(crate::record_timing::Stage::SubmitStaleCollect, collect_started);
    stale
}

fn stale_scan_single_copy_parallel(
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    prep: crate::shadow::StalePrepared,
    ask: bool,
    verify: bool,
    lean: bool,
    wide: bool,
) -> (Vec<(usize, usize)>, crate::shadow::StaleScan) {
    let mut scan = crate::shadow::StaleScan { copies: 1, ..Default::default() };
    if prep.busy.is_empty() || prep.unwatched {
        return shadow.stale_scan_finish_prepared(prep, ask, verify, lean);
    }
    let to_scan = shadow.stale_scan_filter_clean(prep.busy, ask, verify, lean, &mut scan);
    if to_scan.is_empty() {
        return (Vec::new(), scan);
    }
    if to_scan.len() < 2 {
        let mut stale = Vec::new();
        let mut clean_updates = Vec::new();
        let mut dirty_ranges = Vec::new();
        for (a, e) in to_scan {
            let (clean_up, dirty) =
                shadow.stale_scan_range(a, e, ask, verify, lean, wide, true, &mut scan, &mut stale);
            if let Some(u) = clean_up {
                clean_updates.push(u);
            }
            if let Some(d) = dirty {
                dirty_ranges.push(d);
            }
        }
        if lean {
            shadow.stale_scan_update_clean(ask, verify, clean_updates, dirty_ranges);
        }
        shadow.stale_scan_finish_stats(&mut stale, &mut scan);
        return (stale, scan);
    }
    let count = to_scan.len();
    type RangeOut = (
        Vec<(usize, usize)>,
        crate::shadow::StaleScan,
        Option<((usize, usize), u64)>,
        Option<(usize, usize)>,
    );
    let results: std::sync::Arc<Vec<Mutex<Option<RangeOut>>>> =
        std::sync::Arc::new((0..count).map(|_| Mutex::new(None)).collect());
    let mut weighted: Vec<(usize, usize, usize, usize)> = to_scan
        .into_iter()
        .enumerate()
        .map(|(i, (a, e))| (i, a, e, e - a))
        .collect();
    weighted.sort_unstable_by_key(|a| std::cmp::Reverse(a.3));
    let jobs: Vec<Box<dyn FnOnce() + Send>> = weighted
        .into_iter()
        .map(|(i, a, e, _)| {
            let shadow = shadow.clone();
            let out = results.clone();
            Box::new(move || {
                let mut local_scan = crate::shadow::StaleScan::default();
                let mut local_stale = Vec::new();
                let (clean_up, dirty) =
                    shadow.stale_scan_range(a, e, ask, verify, lean, wide, true, &mut local_scan, &mut local_stale);
                *out[i].lock().unwrap_or_else(|err| err.into_inner()) =
                    Some((local_stale, local_scan, clean_up, dirty));
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    crate::shadow::wide_run(jobs);
    let mut stale = Vec::new();
    let mut clean_updates = Vec::new();
    let mut dirty_ranges = Vec::new();
    for slot in results.iter() {
        if let Some((mut r_stale, r_scan, clean_up, dirty)) =
            slot.lock().unwrap_or_else(|err| err.into_inner()).take()
        {
            scan.merge_into(r_scan);
            stale.append(&mut r_stale);
            if let Some(u) = clean_up {
                clean_updates.push(u);
            }
            if let Some(d) = dirty {
                dirty_ranges.push(d);
            }
        }
    }
    if lean {
        shadow.stale_scan_update_clean(ask, verify, clean_updates, dirty_ranges);
    }
    shadow.stale_scan_finish_stats(&mut stale, &mut scan);
    (stale, scan)
}

fn stale_under_flights_prepared(
    own_stale: Vec<(usize, usize)>,
    mut prepared: Vec<PreparedStaleEntry>,
    candidates: Option<&mut stale_upload::Candidates>,
    lean: bool,
) -> (Vec<(usize, usize)>, crate::shadow::StaleScan) {
    use crate::record_timing::{self, Stage};
    let setup_started = record_timing::start();
    let ask = crate::shadow::stale_ask();
    let verify = stale_diff();
    let wide = crate::shadow::under_wide();
    let n = prepared.len();
    let mut active: Vec<(usize, usize)> = Vec::new();
    for (i, entry) in prepared.iter().enumerate() {
        if !entry.skip_no_flight
            && let Some(prep) = &entry.prep
            && !prep.busy.is_empty()
        {
            let bytes: usize = prep.busy.iter().map(|&(a, e)| e - a).sum();
            let weight = prep.busy.len().saturating_mul(65_536).saturating_add(bytes);
            active.push((i, weight));
        }
    }
    STALE_PARALLEL_STATS[2].fetch_add(1, Ordering::Relaxed);
    STALE_PARALLEL_STATS[3].fetch_add(active.len() as u64, Ordering::Relaxed);

    if plan_lean() {
        let mut single_res: Option<(usize, Vec<(usize, usize)>, crate::shadow::StaleScan)> = None;
        let mut multi_res: Vec<Option<(Vec<(usize, usize)>, crate::shadow::StaleScan)>> = Vec::new();
        if active.is_empty() {
            record_timing::add_since(Stage::SubmitStaleSetup, setup_started);
        } else if active.len() == 1 {
            let (idx, _) = active[0];
            let prep = prepared[idx].prep.take().unwrap();
            record_timing::add_since(Stage::SubmitStaleSetup, setup_started);
            let work_started = record_timing::start();
            let res = stale_scan_single_copy_parallel(&prepared[idx].shadow, prep, ask, verify, lean, wide);
            record_timing::add_since(Stage::SubmitStaleScanWork, work_started);
            single_res = Some((idx, res.0, res.1));
        } else {
            active.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
            let shared_out: std::sync::Arc<Mutex<Vec<(usize, Vec<(usize, usize)>, crate::shadow::StaleScan)>>> =
                std::sync::Arc::new(Mutex::new(Vec::with_capacity(active.len())));
            let jobs: Vec<Box<dyn FnOnce() + Send>> = active
                .into_iter()
                .map(|(i, _)| {
                    let shadow = prepared[i].shadow.clone();
                    let prep = prepared[i].prep.take().unwrap();
                    let out = shared_out.clone();
                    Box::new(move || {
                        let (found, local_scan) = shadow.stale_scan_finish_prepared(prep, ask, verify, lean);
                        out.lock().unwrap_or_else(|e| e.into_inner()).push((i, found, local_scan));
                    }) as Box<dyn FnOnce() + Send>
                })
                .collect();
            record_timing::add_since(Stage::SubmitStaleSetup, setup_started);
            let work_started = record_timing::start();
            crate::shadow::wide_run(jobs);
            record_timing::add_since(Stage::SubmitStaleScanWork, work_started);
            multi_res.resize_with(n, || None);
            for (i, found, local_scan) in shared_out.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
                multi_res[i] = Some((found, local_scan));
            }
        }
        let collect_started = record_timing::start();
        let mut stale = Vec::new();
        let mut scan = crate::shadow::StaleScan::default();
        let mut candidates = candidates;
        for (i, entry) in prepared.iter().enumerate() {
            if entry.from >= entry.to {
                continue;
            }
            if entry.skip_no_flight {
                scan.copies += 1;
                continue;
            }
            let res = if let Some((_idx, found, local_scan)) = single_res.as_mut().filter(|r| r.0 == i) {
                Some((std::mem::take(found), std::mem::take(local_scan)))
            } else {
                multi_res.get_mut(i).and_then(Option::take)
            };
            if let Some((found, local_scan)) = res {
                scan.merge_into(local_scan);
                if let Some(candidates) = &mut candidates
                    && !found.is_empty()
                {
                    candidates.push((entry.shadow.clone(), found.clone()));
                }
                join_ranges(&mut stale, found);
            } else if entry.prep.is_some() {
                // `prep` had `busy.is_empty()`, matching `scan.copies += 1` in `stale_scan_with_options`.
                scan.copies += 1;
            }
        }
        if let Some(candidates) = candidates
            && (!own_stale.is_empty() || scan.unknown != 0 || scan.unwatched != 0)
        {
            candidates.clear();
        }
        join_ranges(&mut stale, own_stale);
        record_timing::add_since(Stage::SubmitStaleCollect, collect_started);
        return (stale, scan);
    }

    let results: std::sync::Arc<Vec<Mutex<Option<(Vec<(usize, usize)>, crate::shadow::StaleScan)>>>> =
        std::sync::Arc::new((0..n).map(|_| Mutex::new(None)).collect());
    if active.len() == 1 {
        let (idx, _) = active[0];
        let prep = prepared[idx].prep.take().unwrap();
        record_timing::add_since(Stage::SubmitStaleSetup, setup_started);
        let work_started = record_timing::start();
        let res = stale_scan_single_copy_parallel(&prepared[idx].shadow, prep, ask, verify, lean, wide);
        record_timing::add_since(Stage::SubmitStaleScanWork, work_started);
        *results[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
    } else if active.len() >= 2 {
        active.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        let jobs: Vec<Box<dyn FnOnce() + Send>> = active
            .into_iter()
            .map(|(i, _)| {
                let shadow = prepared[i].shadow.clone();
                let prep = prepared[i].prep.take().unwrap();
                let out = results.clone();
                Box::new(move || {
                    let res = shadow.stale_scan_finish_prepared(prep, ask, verify, lean);
                    *out[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                }) as Box<dyn FnOnce() + Send>
            })
            .collect();
        record_timing::add_since(Stage::SubmitStaleSetup, setup_started);
        let work_started = record_timing::start();
        crate::shadow::wide_run(jobs);
        record_timing::add_since(Stage::SubmitStaleScanWork, work_started);
    } else {
        record_timing::add_since(Stage::SubmitStaleSetup, setup_started);
    }
    let collect_started = record_timing::start();
    let mut stale = Vec::new();
    let mut scan = crate::shadow::StaleScan::default();
    let mut candidates = candidates;
    for (i, entry) in prepared.iter().enumerate() {
        if entry.from >= entry.to {
            continue;
        }
        if entry.skip_no_flight {
            scan.copies += 1;
            continue;
        }
        if let Some((found, local_scan)) =
            results[i].lock().unwrap_or_else(|e| e.into_inner()).take()
        {
            scan.merge_into(local_scan);
            if let Some(candidates) = &mut candidates
                && !found.is_empty()
            {
                candidates.push((entry.shadow.clone(), found.clone()));
            }
            join_ranges(&mut stale, found);
        } else if entry.prep.is_some() {
            // `prep` had `busy.is_empty()`, matching `scan.copies += 1` in `stale_scan_with_options`.
            scan.copies += 1;
        }
    }
    if let Some(candidates) = candidates
        && (!own_stale.is_empty() || scan.unknown != 0 || scan.unwatched != 0)
    {
        candidates.clear();
    }
    join_ranges(&mut stale, own_stale);
    record_timing::add_since(Stage::SubmitStaleCollect, collect_started);
    (stale, scan)
}

#[cfg(test)]
fn stale_under_flights_with(
    runs: &[&HostList],
    candidates: Option<&mut stale_upload::Candidates>,
    plan: Option<&refresh_plan::Plan<'_>>,
    in_air: &[usize],
    landing: &[usize],
    lean: bool,
) -> (Vec<(usize, usize)>, crate::shadow::StaleScan, u64) {
    let source = match plan {
        Some(plan) => StalePlan::Legacy(plan),
        None => StalePlan::None,
    };
    stale_under_flights_inner(runs, candidates, source, in_air, landing, lean, None)
}

fn stale_under_flights_inner(
    runs: &[&HostList],
    mut candidates: Option<&mut stale_upload::Candidates>,
    source: StalePlan<'_>,
    in_air: &[usize],
    landing: &[usize],
    lean: bool,
    prep_started: Option<std::time::Instant>,
) -> (Vec<(usize, usize)>, crate::shadow::StaleScan, u64) {
    use crate::record_timing::{self, Stage};
    let mut own_stale = Vec::new();
    if prep_stale_parallel()
        && !late_exact()
        && let StalePlan::Lean(lean_plan) = source
    {
        let (prepared, no_flight_copies) =
            lean_plan.prepare_stale(runs, in_air, landing, lean, &mut own_stale);
        record_timing::add_since(Stage::SubmitStalePrep, prep_started);
        let (stale, scan) = stale_under_flights_prepared(own_stale, prepared, candidates, lean);
        return (stale, scan, no_flight_copies);
    }
    let spans = match source {
        StalePlan::Legacy(plan) => plan.pending(&mut own_stale),
        StalePlan::Lean(plan) => plan.pending(runs, &mut own_stale),
        StalePlan::None => pending_refresh_spans(runs, &mut own_stale),
    };
    let mut stale = Vec::new();
    let mut scan = crate::shadow::StaleScan::default();
    if late_exact() {
        record_timing::add_since(Stage::SubmitStalePrep, prep_started);
        let work_started = record_timing::start();
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done. At most this
        // many changed runs go up to copies in the card's memory, each a
        // copy of its own there.
        let mut runs_left = 512;
        for (shadow, from, to) in &spans {
            if shadow.merge_under_writes(*from, *to - *from, &mut runs_left, &mut stale) && !stale_precise() {
                // (Everything is settled: the other copies need not be looked at.)
                break;
            }
        }
        join_ranges(&mut stale, own_stale);
        record_timing::add_since(Stage::SubmitStaleScanWork, work_started);
        return (stale, scan, 0);
    }
    if prep_stale_parallel() {
        let (prepared, no_flight_copies) = prepare_stale_entries(&spans, in_air, landing, lean);
        record_timing::add_since(Stage::SubmitStalePrep, prep_started);
        let (stale, scan) = stale_under_flights_prepared(own_stale, prepared, candidates, lean);
        return (stale, scan, no_flight_copies);
    }
    record_timing::add_since(Stage::SubmitStalePrep, prep_started);
    let work_started = record_timing::start();
    let mut no_flight_copies = 0u64;
    let verify = stale_diff();
    for (shadow, from, to) in &spans {
        if *from >= *to {
            continue;
        }
        let ptr = std::sync::Arc::as_ptr(shadow) as usize;
        let has_in_air = in_air.binary_search(&ptr).is_ok();
        if !has_in_air {
            no_flight_copies += 1;
            if lean && landing.binary_search(&ptr).is_err() {
                scan.copies += 1;
                continue;
            }
        }
        let found = shadow.stale_scan_with_lean(*from, *to - *from, crate::shadow::stale_ask(), verify, lean, &mut scan);
        if let Some(candidates) = &mut candidates
            && !found.is_empty()
        {
            candidates.push((shadow.clone(), found.clone()));
        }
        join_ranges(&mut stale, found);
    }
    record_timing::add_since(Stage::SubmitStaleScanWork, work_started);
    let collect_started = record_timing::start();
    if let Some(candidates) = candidates
        && (!own_stale.is_empty() || scan.unknown != 0 || scan.unwatched != 0)
    {
        candidates.clear();
    }
    join_ranges(&mut stale, own_stale);
    record_timing::add_since(Stage::SubmitStaleCollect, collect_started);
    (stale, scan, no_flight_copies)
}

fn pending_refresh_spans(
    runs: &[&HostList],
    own_stale: &mut Vec<(usize, usize)>,
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    let mut clean: Vec<usize> = Vec::new();
    // The list of ours that does reads on the card ([`card_steps`]) reads
    // exactly the ranges it refreshes: the title's bytes are put in beside
    // the flights' writes there, range by range, at either stage.
    for list in runs {
        if card_steps::is_own(list) {
            card_steps::merge_own(list, own_stale);
            continue;
        }
        for step in &list.deferred().copies {
            if let Step::Refresh(shadow, address, len) = step {
                if let Some(s) = spans.iter_mut().find(|s| Arc::ptr_eq(&s.0, shadow)) {
                    (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len));
                    continue;
                }
                let ptr = Arc::as_ptr(shadow) as usize;
                if clean.contains(&ptr) {
                    continue;
                }
                if shadow.writes_pending() {
                    spans.push((shadow.clone(), *address, *address + *len));
                } else {
                    clean.push(ptr);
                }
            }
        }
    }
    spans
}

/// Whether `stale_under_flights` skips copies with no flight in the air (or
/// landing) writing them and ranges whose previous clean scan saw nothing new
/// written since (`VICTORY_STALE_SCAN_LEAN=1`; off by default).
fn stale_scan_lean() -> bool {
    #[cfg(test)]
    if let Some(on) = STALE_SCAN_LEAN_IN_TEST.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| stale_scan_lean_from(std::env::var("VICTORY_STALE_SCAN_LEAN").ok().as_deref()))
}

fn stale_scan_lean_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

#[cfg(test)]
thread_local! {
    static STALE_SCAN_LEAN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static PREP_STALE_PARALLEL_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

static STALE_PARALLEL_STATS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Whether stale scans and front refreshes run across worker threads by copy
/// and overlap `refresh_plan` + `ask_once` (`VICTORY_PREP_STALE_PARALLEL=1`;
/// off by default).
fn prep_stale_parallel() -> bool {
    #[cfg(test)]
    if let Some(on) = PREP_STALE_PARALLEL_IN_TEST.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| prep_stale_parallel_from(std::env::var("VICTORY_PREP_STALE_PARALLEL").ok().as_deref()))
}

fn prep_stale_parallel_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

#[cfg(test)]
fn with_prep_stale_parallel<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            PREP_STALE_PARALLEL_IN_TEST.set(self.0);
        }
    }
    let prev = PREP_STALE_PARALLEL_IN_TEST.replace(Some(on));
    let _reset = Reset(prev);
    f()
}

#[cfg(test)]
thread_local! {
    static PREP_REST_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Parallelize remaining submission preparation work: independent CPU copy/fill
/// runs, overlapped texture checks/uploads, parallel preludes, allocation reuse,
/// and entry/card_steps reductions (`VICTORY_PREP_REST=1`; off by default).
pub(crate) fn prep_rest() -> bool {
    #[cfg(test)]
    if let Some(on) = PREP_REST_IN_TEST.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| prep_rest_from(std::env::var("VICTORY_PREP_REST").ok().as_deref()))
}

fn prep_rest_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

#[cfg(test)]
pub(crate) fn with_prep_rest<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            PREP_REST_IN_TEST.set(self.0);
        }
    }
    let prev = PREP_REST_IN_TEST.replace(Some(on));
    let _reset = Reset(prev);
    f()
}

#[cfg(test)]
thread_local! {
    static STEPS_LEAN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Streamlines `HostList::run_deferred` and `Batch` step handling:
/// cached `ahead` lookups in `Batch::add`, fast-path fill batching and inline
/// small-fill flushes, deduplicated `Shadow::writing` declarations with O(1)
/// write tracking, and skipping fill stalls across `Step::Host`
/// (`VICTORY_STEPS_LEAN=1`; off by default).
pub(crate) fn steps_lean() -> bool {
    #[cfg(test)]
    if let Some(on) = STEPS_LEAN_IN_TEST.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| steps_lean_from(std::env::var("VICTORY_STEPS_LEAN").ok().as_deref()))
}

fn steps_lean_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

#[cfg(test)]
pub(crate) fn with_steps_lean<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            STEPS_LEAN_IN_TEST.set(self.0);
        }
    }
    let prev = STEPS_LEAN_IN_TEST.replace(Some(on));
    let _reset = Reset(prev);
    f()
}

#[cfg(test)]
thread_local! {
    static PLAN_LEAN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Folds deferred buffer steps once per submission into a reusable per-shadow
/// summary feeding `ask_once`, `stale_scan`, and `front_refresh`, avoiding
/// per-step hashing, repeated traversals, and redundant front-refresh jobs
/// (`VICTORY_PLAN_LEAN=1`; off by default).
pub(crate) fn plan_lean() -> bool {
    #[cfg(test)]
    if let Some(on) = PLAN_LEAN_IN_TEST.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| plan_lean_from(std::env::var("VICTORY_PLAN_LEAN").ok().as_deref()))
}

fn plan_lean_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

#[cfg(test)]
pub(crate) fn with_plan_lean<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            PLAN_LEAN_IN_TEST.set(self.0);
        }
    }
    let prev = PLAN_LEAN_IN_TEST.replace(Some(on));
    let _reset = Reset(prev);
    f()
}

/// Fast non-cryptographic hasher for pointer-sized integer keys in per-submission maps.
#[derive(Default)]
struct PtrHasher(u64);

impl std::hash::Hasher for PtrHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type PtrBuildHasher = std::hash::BuildHasherDefault<PtrHasher>;
type PtrHashMap<K, V> = std::collections::HashMap<K, V, PtrBuildHasher>;
type PtrHashSet<K> = std::collections::HashSet<K, PtrBuildHasher>;

/// Whether `stale_under_flights` verifies the bytes of journal-flagged stale
/// pages inside pending shader-written ranges against the copy's held
/// reference (`VICTORY_STALE_DIFF=1`; off by default).
///
/// Copy-back writes into title memory dirty Windows write-watch pages and
/// title writes elsewhere in a 64 KiB page mark the whole page written, so
/// `stale_scan` often settles flights when the shader-written sub-range
/// itself never changed in title memory. When title memory inside the pending
/// range still matches what the copy holds (and the title cannot observe the
/// flight's GPU writes before its own wait), skipping the settle lets the
/// flight finish at that wait while still settling whenever title bytes inside
/// the pending range actually changed.
fn stale_diff() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| stale_diff_from(std::env::var("VICTORY_STALE_DIFF").ok().as_deref().or(Some("1"))))
}

fn stale_diff_from(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

/// Whether a settle for title memory changed under shader writes waits only
/// until the flights that may write that memory have landed, not for
/// everything in the air (`VICTORY_STALE_PRECISE=1`; off by default; with
/// the relay only). As the relay's second stage does for title memory read
/// ([`relay_exact`]): the flights after them go on running on the card while
/// the submission is prepared. Should the memory still be found under
/// shader writes after that (it is looked at again), everything is settled.
fn stale_precise() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_STALE_PRECISE").is_none_or(|v| v != "0"))
}

/// Allow two more precise waits if a landing exposes stale bytes in a
/// different range. By default one precise wait precedes the full settle.
fn stale_precise_retry() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STALE_PRECISE_RETRY").is_some_and(|v| v == "1"))
}

/// Stage independent VRAM refreshes before the stale-write settle.
fn stale_refresh_overlap() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_STALE_REFRESH_OVERLAP").is_some_and(|v| v == "1")
            && !late_exact()
            && relay()
            && inflight_fetch()
            && crate::inplace::level() == 0
            && !crate::port::on()
            && !crate::port::buffers_on()
            && !crate::memory::ray_memory()
            && !crate::copyback::defer_enabled()
            && !crate::copyback::defer_pc_enabled()
            && !crate::copyback::probe_enabled()
    })
}

/// Refresh batches, copies, and CPU microseconds spent before stale waits.
static STALE_REFRESH: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether asking again after the bounded precise waits cleared every range.
fn recheck_stale(
    mut stale: Vec<(usize, usize)>,
    attempts: usize,
    mut wait: impl FnMut(&[(usize, usize)]),
    mut scan: impl FnMut() -> Vec<(usize, usize)>,
) -> bool {
    for _ in 0..attempts {
        wait(&stale);
        stale = scan();
        if stale.is_empty() {
            return true;
        }
    }
    false
}

/// Since the last frame-rate line, about the looks for title memory changed
/// under shader writes that found some ([`stale_under_flights`]): the looks;
/// the copies; their stale kilobytes; stale pages the journal named; ranges
/// taken as written whole because the copy is not write-watched, and because
/// the journal could not answer; ranges asked about beyond the submission's
/// asking (`VICTORY_STALE_ASK=1`); kilobytes of ranges shaders may be
/// writing looked at. Then, of the precise waits ([`stale_precise`]): the
/// waits, the flights in the air at them, the flights they waited for, and
/// those that had to settle everything after all. Then: clean ranges
/// (`VICTORY_STALE_LIGHT_SCAN=1`), total scans, copies looked at, ranges
/// looked at, ranges found stale, and copies looked at with no flight in the
/// air writing them.
static STALE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];
/// Stale pages and bytes skipped as matching the held copy (`VICTORY_STALE_DIFF=1`).
static STALE_VERIFIED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// Ranges skipped by `VICTORY_STALE_SCAN_LEAN=1`.
static STALE_LEAN_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The copies stale memory was found in since the last frame-rate line:
/// number -> (times, bytes, in the card's memory, a window).
static STALE_COPIES: Mutex<Vec<(u64, u64, u64, bool, bool)>> = Mutex::new(Vec::new());

fn stale_count(scan: &crate::shadow::StaleScan, no_flight_copies: u64) {
    STALE_STATS[13].fetch_add(1, Ordering::Relaxed);
    STALE_STATS[14].fetch_add(scan.copies, Ordering::Relaxed);
    STALE_STATS[15].fetch_add(scan.ranges, Ordering::Relaxed);
    STALE_STATS[16].fetch_add(scan.stale_ranges, Ordering::Relaxed);
    STALE_STATS[17].fetch_add(no_flight_copies, Ordering::Relaxed);
    if scan.skipped_ranges != 0 {
        STALE_LEAN_SKIPPED.fetch_add(scan.skipped_ranges, Ordering::Relaxed);
    }
    STALE_STATS[7].fetch_add(scan.busy >> 10, Ordering::Relaxed);
    STALE_STATS[6].fetch_add(scan.asked, Ordering::Relaxed);
    if scan.clean != 0 {
        STALE_STATS[12].fetch_add(scan.clean, Ordering::Relaxed);
    }
    STALE_VERIFIED[0].fetch_add(scan.unchanged_pages, Ordering::Relaxed);
    STALE_VERIFIED[1].fetch_add(scan.unchanged_bytes, Ordering::Relaxed);
    if scan.stale_copies == 0 {
        return;
    }
    STALE_STATS[0].fetch_add(1, Ordering::Relaxed);
    STALE_STATS[1].fetch_add(scan.stale_copies, Ordering::Relaxed);
    STALE_STATS[2].fetch_add(scan.stale >> 10, Ordering::Relaxed);
    STALE_STATS[3].fetch_add(scan.pages, Ordering::Relaxed);
    STALE_STATS[4].fetch_add(scan.unwatched, Ordering::Relaxed);
    STALE_STATS[5].fetch_add(scan.unknown, Ordering::Relaxed);
    if let Some((id, bytes, card, window)) = scan.copy {
        let mut copies = STALE_COPIES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = copies.iter_mut().find(|c| c.0 == id) {
            c.1 += 1;
        } else if copies.len() < 256 {
            copies.push((id, 1, bytes, card, window));
        }
    }
}

/// Of `flights` (each the title memory its shaders may write, in the
/// line's order): how many from the first on must land before none of
/// them may write `stale` any more.
fn flights_to_land<'a>(flights: impl Iterator<Item = &'a [(usize, usize)]>, stale: &[(usize, usize)]) -> usize {
    let mut need = 0;
    for (i, back) in flights.enumerate() {
        if back.iter().any(|&(a, e)| touches(stale, a, e)) {
            need = i + 1;
        }
    }
    need
}

/// Whether shader writes into title memory used in place count as writes
/// of the flights in the air (on by default; `VICTORY_PLACED_WRITES_WAIT=0`
/// as before: not told). In place the card writes the title's own bytes,
/// so nothing is copied back; but CPU reads of those bytes at a later
/// submission (fills of constants, the title's buffer copies) did not
/// wait for the flights still writing them and read them half written:
/// lines across the picture with the constants heap in place
/// (`VICTORY_PORT_CONSTANTS`, kl65). Told, such reads settle the flights
/// first or are done on the card behind them ([`card_steps`]).
pub(crate) fn placed_writes_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_WRITES_WAIT").is_none_or(|v| v != "0"))
}

/// Whether none of `stale` is in `written` (both in order, joined).
fn clear_of(written: &[(usize, usize)], stale: &[(usize, usize)]) -> bool {
    !stale.iter().any(|&(a, e)| touches(written, a, e))
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// How many parts of submissions, and lists, the submit thread gives to the
/// host as one (`VICTORY_JOIN_PARTS=<n>`, off by default; `1` enables with up
/// to `VICTORY_JOIN_MOST` parts, default 8; `N >= 2` sets up to `N` parts;
/// `VICTORY_JOIN_LISTS`, default 48).
pub(crate) fn joins() -> (usize, usize) {
    if !crate::queue::async_submit() {
        return (1, 1);
    }
    static MOST: OnceLock<(usize, usize)> = OnceLock::new();
    let of = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok());
    *MOST.get_or_init(|| {
        let lists = of("VICTORY_JOIN_LISTS").unwrap_or(48).max(1);
        // Up to `VICTORY_JOIN_MOST` parts by default (kl106); `=0`: one.
        let asked = of("VICTORY_JOIN_PARTS").unwrap_or(1);
        let parts = match asked {
            0 => 1,
            1 => of("VICTORY_JOIN_MOST").unwrap_or(8).max(2),
            n => n,
        };
        if parts > 1 {
            tracing::info!(
                parts,
                lists,
                "parts that follow one another on a queue's line are prepared together (VICTORY_JOIN_PARTS)"
            );
        }
        (parts, lists)
    })
}

/// Whether `next` can be prepared together with `ahead`, which goes before it
/// and has not been sent: neither side writes title memory during preparation
/// (`Step::Copy`, `Step::Run`), and nothing done on the CPU for `next` reads
/// what `ahead` gives its shaders, writes back, or writes at the bottom of the
/// pipe.
pub(crate) fn joinable<'a>(ahead: impl Iterator<Item = &'a HostList>, next: &[&HostList]) -> bool {
    let ahead: Vec<&HostList> = ahead.collect();
    if ahead
        .iter()
        .chain(next)
        .any(|l| l.deferred().copies.iter().any(|s| matches!(s, Step::Copy(..) | Step::Run(_))))
    {
        return false;
    }
    let mut written: Vec<(usize, usize)> = declared_writes(&ahead)
        .into_iter()
        .flat_map(|(_, ranges)| ranges)
        .collect();
    for list in &ahead {
        let deferred = list.deferred();
        written.extend(deferred.writes.iter().map(|&(at, _, bytes)| (at, at + bytes)));
        written.extend(
            deferred
                .backs
                .iter()
                .map(|&(_, _, at, [row, rows, pitch])| (at, at + rows.saturating_sub(1) * pitch + row)),
        );
        written.extend(deferred.texture_backs.iter().map(crate::texback::Back::range));
        written.extend(deferred.placed_writes.iter().map(|w| w.range));
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, written);
    blocked_by(&joined, next, false).is_none()
}

/// Whether a bottom-of-pipe write of `ahead` meets `wait`.
pub(crate) fn will_meet<'a>(
    ahead: impl Iterator<Item = &'a HostList>,
    wait: &crate::list::ValueWait,
) -> bool {
    let (address, bytes) = wait.place();
    let mut last = None;
    for list in ahead {
        for &(at, what, n) in &list.deferred().writes {
            if at < address + bytes && address < at + n {
                last = Some((at, what, n));
            }
        }
    }
    matches!(
        last,
        Some((at, crate::queue::Written::Value(v), n))
            if at == address && n >= bytes && wait.holds_for(v)
    )
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    if let Some(met) = late_met_known(wait) {
        return met;
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// [`late_met`] without waiting for the card; `None`: it has to be settled.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    if lean_cold_overlaps(address, address + bytes) {
        return None;
    }
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return Some(false);
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed.)
        let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, what, n) => Some((at, what, n)),
            _ => None,
        }));
        for (at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return Some(true);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return Some(false);
        }
    }
    None
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Takes a snapshot for the heap copy queue only when no flight may be
/// writing the same title bytes. A busy submission or guarded/unmapped
/// page leaves the upload to the regular submission preparation.
pub(crate) fn try_texture_snapshot(memory: *const u8, bytes: &mut [u8]) -> bool {
    let Some(host) = host() else { return false };
    let Ok(_submitted) = host.submitted.try_lock() else { return false };
    if PAGED_WRITERS.load(Ordering::Acquire) != 0 {
        return false;
    }
    let start = memory as usize;
    let Some(end) = start.checked_add(bytes.len()) else { return false };
    let flights = line();
    !flights.settling
        && !touches(&flights.written, start, end)
        && !lean_cold_overlaps(start, end)
        && !flights.line.iter().any(|item| {
            matches!(item, Late::Write(at, _, n) if *at < end && start < at.saturating_add(*n))
        })
        && read_raw(memory, bytes)
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`).
fn land() {
    let landed = std::mem::take(&mut line().landed);
    for (lists, order) in landed {
        crate::list::recycle(lists, &order);
    }
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            land();
            crate::queue::release_held(false);
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        // SAFETY: our fence and event.
        unsafe {
            if host.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            free_present = late_free_present(),
            stale_diff = stale_diff(),
            under_wide = crate::shadow::under_wide(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    copy: Option<RelayCopyQueue>,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
}

struct RelayCopyQueue {
    queue: ID3D12CommandQueue,
    ready: ID3D12Fence,
}

impl RelayCopyQueue {
    fn new(device: &ID3D12Device) -> windows::core::Result<(Prelude, Self)> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let ready = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok(((allocator, list), Self { queue, ready }))
        }
    }

    /// The caller holds QUEUE_ORDER across the handoff, keeping uploads and
    /// title lists on either side of it. Buffers decay to COMMON at the end
    /// of ExecuteCommandLists. Both fences are needed: later shaders can
    /// write the source again as soon as their lists reach it.
    unsafe fn submit(
        &self,
        direct: &ID3D12CommandQueue,
        lists: &[Option<ID3D12CommandList>],
        done: &ID3D12Fence,
        value: u64,
    ) -> windows::core::Result<()> {
        // SAFETY: closed COPY lists with live resources, and a fence per queue.
        unsafe {
            direct.Signal(&self.ready, value)?;
            self.queue.Wait(&self.ready, value)?;
            self.queue.ExecuteCommandLists(lists);
            self.queue.Signal(done, value)?;
            direct.Wait(done, value)
        }
    }
}

/// Publish a fence as soon as the flight it follows has its bytes, instead of
/// after every flight in the landing has been copied back (`VICTORY_OVERLAP_PUBLISH_EACH=1`).
fn publish_each_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OVERLAP_PUBLISH_EACH").is_some_and(|v| v == "1"))
}

/// A flight guards title bytes when landing it copies shader results, read-backs,
/// or placed shader writes into title memory. A label for that flight has to
/// wait for those bytes.
fn guards_title_bytes(flight: &Flight) -> bool {
    flight.paged_writes.is_some() || has_host_writeback(flight)
}

fn has_host_writeback(flight: &Flight) -> bool {
    if flight.own.is_some() || flight.card.is_some() || !flight.back.is_empty() || !flight.placed.is_empty() {
        return true;
    }
    flight.order.iter().any(|&i| {
        let deferred = flight.lists[i].host().deferred();
        !deferred.after.is_empty() || !deferred.backs.is_empty() || !deferred.texture_backs.is_empty()
    })
}

/// A bottom-of-pipe write published before a later flight's copy-back would
/// lose to that copy where they share bytes. Unknown guarded bytes (a card
/// plan, a list of ours, a read-back) count as overlapping.
fn write_overlaps_later(at: usize, bytes: usize, later: &[Late]) -> bool {
    for item in later {
        let Late::Run(flight) = item else {
            continue;
        };
        if flight.paged_writes.is_some() || flight.own.is_some() || flight.card.is_some() {
            return true;
        }
        if flight.order.iter().any(|&i| {
            let deferred = flight.lists[i].host().deferred();
            !deferred.after.is_empty() || !deferred.backs.is_empty() || !deferred.texture_backs.is_empty()
        }) {
            return true;
        }
        let write_end = at.saturating_add(bytes);
        for (_, ranges) in &flight.back {
            if ranges.iter().any(|&(start, end)| ranges_overlap(at, write_end, start, end)) {
                return true;
            }
        }
        if flight.placed.iter().any(|w| ranges_overlap(at, write_end, w.range.0, w.range.1)) {
            return true;
        }
    }
    false
}

fn same_write(
    a: &(usize, crate::queue::Written, usize),
    b: &(usize, crate::queue::Written, usize),
) -> bool {
    if a.0 != b.0 || a.2 != b.2 {
        return false;
    }
    match (a.1, b.1) {
        (crate::queue::Written::Value(x), crate::queue::Written::Value(y)) => x == y,
        (crate::queue::Written::GpuTimestamp, crate::queue::Written::GpuTimestamp) => true,
        (crate::queue::Written::SystemTimestamp, crate::queue::Written::SystemTimestamp) => true,
        _ => false,
    }
}

/// How many leading items can be published before a later flight's copy-back.
/// `0` keeps the landing in one batch: nothing to split, no signal in the
/// prefix, or the prefix would leave a flight's write behind its signal.
fn landing_publish_cut(items: &[Late]) -> usize {
    let mut cut = 0;
    let mut saw_run = false;
    let mut run_at = 0;
    for (i, item) in items.iter().enumerate() {
        match item {
            Late::Run(flight) => {
                if guards_title_bytes(flight) {
                    break;
                }
                saw_run = true;
                run_at = i;
                cut = i + 1;
            }
            Late::Write(at, _, bytes) => {
                if !saw_run || write_overlaps_later(*at, *bytes, &items[i + 1..]) {
                    cut = run_at;
                    break;
                }
                cut = i + 1;
            }
            Late::Signal(_, _) => {
                if !saw_run {
                    break;
                }
                cut = i + 1;
            }
        }
    }
    if cut == 0 || cut >= items.len() {
        return 0;
    }
    let prefix_has_signal = items[..cut].iter().any(|item| matches!(item, Late::Signal(_, _)));
    let later_run = items[cut..].iter().any(|item| matches!(item, Late::Run(_)));
    if prefix_has_signal && later_run { cut } else { 0 }
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<u64>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some(flight.fence),
                        _ => None,
                    })
                    .collect();
                // SAFETY: a plain query.
                let completed = unsafe { host.fence.GetCompletedValue() };
                let n = landable(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or(0));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                if card_steps::stage() > 0 {
                    line.landing = card_steps::writers(&items);
                }
                line.landing_back = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Run(flight) => Some(flight),
                        _ => None,
                    })
                    .flat_map(|f| f.back.iter().map(|(s, _)| std::sync::Arc::as_ptr(s) as usize))
                    .collect();
                line.landing_back.sort_unstable();
                line.landing_back.dedup();
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err(target) => {
                let waiting = std::time::Instant::now();
                // SAFETY: the host's fence and this thread's event.
                let waited = unsafe {
                    host.fence.SetEventOnCompletion(target, event).map(|()| {
                        WaitForSingleObject(event, INFINITE);
                    })
                };
                if waited.is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards).
fn relay_hand_back(back: &[Declared], owners: &crate::writeback::Owners) {
    let _pages = crate::pages::Work::CopyBack.measure_units(back.len() as u64);
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    if work.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    // Looked through without a lock: a piece that changes meanwhile (a
    // later flight writing, the title's bytes going in) is found now or by
    // that flight's landing, and the merge looks again under the lock.
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    let (mut now, mut title) = (Vec::new(), Vec::new());
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let mut written = 0;
        for (at, n) in found {
            if crate::copyback::defer_pc_enabled()
                && let Some(slice) = shadow.pc_before_slice(at, n)
                && crate::copyback::try_defer_pc_piece(shadow, at, at + n, &slice)
            {
                continue;
            }
            let merged = shadow.relay_merge(at, n, &mut now, &mut title, owners);
            crate::copyback::stat_fetched_merged(shadow, n as u64, merged as u64);
            crate::copyback::probe_copied_back(shadow, shadow.start as usize + at, n);
            written += merged;
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
        let _ = (from, to);
    }
}

pub(crate) mod aside;
mod awake;
pub(crate) mod card_staging;
mod card_steps;
mod lean;
pub(crate) mod stale_upload;
pub(crate) use card_steps::writable_mirrors as writable_card_mirrors;
pub(crate) mod card_clock;
mod fills;
mod panel;
mod prelude_pool;
pub(crate) mod rec;
mod refresh_plan;

/// Whether declared ranges are compared whole only once in `D` submissions
/// (`VICTORY_CARD_COMPARE_EVERY=<D>`; off by default, requires the relay).
fn lean_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = lean::every().is_some() && relay();
        if lean::every().is_some() {
            tracing::info!(
                on,
                every = lean::every(),
                hot = lean::hot_span(),
                ahead = lean::ahead_on(),
                "compares read a declared range whole once in so many submissions and its hot pieces between \
                 (VICTORY_CARD_COMPARE_EVERY; needs the relay)"
            );
        }
        on
    })
}

/// Earlier fence publication needs all shader results from its preceding
/// work to reach title memory through the normal landing path.
pub(crate) fn full_fence_writeback() -> bool {
    !crate::copyback::defer_enabled()
        && !crate::copyback::defer_pc_enabled()
        && !crate::wcskip::skip_wc_back()
        && !lean_on()
}

/// Lock order: taken after `QUEUE_ORDER` and `CARD_WORK` where those are held,
/// or alone when reading compare results or checking cold overlaps.
static LEAN: Mutex<Option<lean::Lean>> = Mutex::new(None);

fn lean_cold_overlaps(from: usize, to: usize) -> bool {
    lean_on()
        && LEAN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|l| l.cold_overlaps(from, to))
}

fn lean_cold_overlaps_other(except_copy: u64, from: usize, to: usize) -> bool {
    lean_on()
        && LEAN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|l| l.cold_overlaps_other(except_copy, from, to))
}

fn lean_has_cold_for(copy: u64) -> bool {
    lean_on()
        && LEAN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|l| l.has_cold_for(copy))
}

fn record_lean_found(found: &[(u64, u32, u64)]) {
    if found.is_empty() {
        return;
    }
    let mut lean = LEAN.lock().unwrap_or_else(|e| e.into_inner());
    let lean = lean.get_or_insert_with(Default::default);
    for &(copy, piece, sent_as) in found {
        lean.found(copy, piece, sent_as);
    }
}

/// Flushes any uncompared cold pieces of `copy` when its buffer is unregistered.
pub(crate) fn flush_cold_for_shadow(copy: u64) {
    if !lean_has_cold_for(copy) {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.flush_cold(&mut submitted, None, Some(copy));
}

fn chosen_parts(
    shadow: &crate::shadow::Shadow,
    span: &crate::shadow::CardSpan,
    chosen: &[bool],
) -> Vec<crate::shadow::CardSpan> {
    let mut parts = Vec::new();
    let mut i = 0u32;
    while i < span.pieces {
        if !chosen.get(i as usize).copied().unwrap_or(true) {
            i += 1;
            continue;
        }
        let from = i;
        while i < span.pieces && chosen.get(i as usize).copied().unwrap_or(true) {
            i += 1;
        }
        parts.push(crate::shadow::CardSpan {
            from: shadow.card_piece(span, from).0 as u32,
            to: shadow.card_piece(span, i - 1).1 as u32,
            first: span.first + from,
            pieces: i - from,
            skew: span.skew,
        });
    }
    parts
}

fn global_uav_barrier() -> D3D12_RESOURCE_BARRIER {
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

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    card_steps::log(frames);
    crate::port::log(frames);
    crate::port_cbv::log(frames);
    crate::watch::port_guard_line(frames);
    crate::port_journal::line(frames);
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), a step of ours {:.1}, {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
        );
    }
    {
        let t: Vec<f64> = STALE_STATS.iter().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        let mut copies = std::mem::take(&mut *STALE_COPIES.lock().unwrap_or_else(|e| e.into_inner()));
        copies.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        let most: Vec<String> = copies
            .iter()
            .take(6)
            .map(|&(id, n, bytes, card, window)| {
                format!(
                    "#{id} {:.1} MB{}{} {:.1}x",
                    bytes as f64 / (1 << 20) as f64,
                    if card { " on the card" } else { "" },
                    if window { " window" } else { "" },
                    n as f64 / frames
                )
            })
            .collect();
        let scans = t[13];
        let per_scan = |v: f64| if scans > 0.0 { v / scans } else { 0.0 };
        tracing::info!(
            "title memory found changed under shader writes per frame: {:.1} looks found some ({:.2} MB of {:.1} MB looked at) in {:.1} copies; \
             {scans:.1} scans looked at {:.1} copies ({:.1} with no flight writing them), {:.1} ranges, {:.1} ranges stale \
             (per submission: {:.2} copies, {:.2} without flight, {:.2} ranges, {:.2} stale); \
             {:.1} stale pages named by the journal, {:.1} ranges taken as written whole (copy not write-watched), {:.1} the journal \
             could not answer for, {:.1} asked beyond the submission's asking (VICTORY_STALE_ASK=1: {}); waits only for the flights \
             concerned (VICTORY_STALE_PRECISE=1: {}): {:.1}, with {:.1} flights in the air they waited for {:.1}, {:.1} settled all \
             after all; copies most often: {}",
            t[0],
            t[2] / 1024.0,
            t[7] / 1024.0,
            t[1],
            t[14],
            t[17],
            t[15],
            t[16],
            per_scan(t[14]),
            per_scan(t[17]),
            per_scan(t[15]),
            per_scan(t[16]),
            t[3],
            t[4],
            t[5],
            t[6],
            if crate::shadow::stale_ask() { "on" } else { "off" },
            if stale_precise() { "on" } else { "off" },
            t[8],
            t[9],
            t[10],
            t[11],
            if most.is_empty() { "none".to_string() } else { most.join(", ") },
        );
        if stale_diff() {
            let [pages, bytes] = [0, 1].map(|i| STALE_VERIFIED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            tracing::info!(
                "stale pages verified unchanged under shader writes per frame (VICTORY_STALE_DIFF=1): {pages:.1} pages ({:.2} MB) deferred",
                bytes / (1 << 20) as f64
            );
        }
        if t[12] != 0.0 {
            tracing::info!(
                "stale ranges under shader writes known clean per frame (VICTORY_STALE_LIGHT_SCAN=1): {:.1}",
                t[12]
            );
        }
        let skipped = STALE_LEAN_SKIPPED.swap(0, Ordering::Relaxed) as f64 / frames;
        if stale_scan_lean() || skipped != 0.0 {
            tracing::info!(
                "stale ranges under shader writes skipped unchanged per frame (VICTORY_STALE_SCAN_LEAN=1): {skipped:.1}"
            );
        }
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if publish_each_on() {
            let n = EARLY_FENCES.swap(0, Ordering::Relaxed) as f64 / frames;
            tracing::info!(
                "fences and labels published before a later flight's copy-back: {n:.1} per frame (VICTORY_OVERLAP_PUBLISH_EACH=1)"
            );
        }
        if relay_copy() {
            let copies = RELAY_COPY_FETCHES.swap(0, Ordering::Relaxed) as f64 / frames;
            tracing::info!("relay fallback fetches on the copy queue per frame (VICTORY_RELAY_COPY=1): {copies:.1}");
        }
        if inflight_fetch() {
            let i: Vec<f64> = INFLIGHT_STATS.iter().map(|i| i.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::info!(
                "card copies' pieces fetched inside their flights per frame (VICTORY_CARD_FETCH_INFLIGHT=1): {:.1} pieces \
                 ({:.2} MB) merged with no fetch of their own; {:.1} landings fetched the old way (the wait above), {:.1} of \
                 them because a flight's pieces overflowed the slots",
                i[0],
                i[1] / (1 << 20) as f64,
                i[3],
                i[2],
            );
        }
        if crate::copyback::land_echo_enabled() && crate::copyback::echo_merge() {
            let [pieces, pages, bytes] = crate::shadow::echo_merge_stats().map(|n| n as f64 / frames);
            tracing::info!(
                "dword landings merged in place per frame (VICTORY_ECHO_MERGE=1): {pieces:.1} pieces, {pages:.1} pages of                  4 KiB that differed, {:.2} MB put",
                bytes / (1 << 20) as f64
            );
        }
        if crate::copyback::land_echo_enabled() && crate::copyback::echo_span_read() {
            let [spans, bytes] = crate::shadow::echo_span_stats().map(|n| n as f64 / frames);
            tracing::info!(
                "dword landings read in one span per frame (VICTORY_ECHO_SPAN_READ=1): {spans:.1} spans, {:.2} MB read",
                bytes / (1 << 20) as f64
            );
        }
    }
    if stale_refresh_overlap() {
        let [batches, copies, us] = STALE_REFRESH.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!(
            "VRAM refreshes before stale waits per frame (VICTORY_STALE_REFRESH_OVERLAP=1): \
             {batches:.1} batches, {copies:.1} copies, {:.2} ms of preparation",
            us / 1000.0,
        );
    }
    stale_upload::log(frames);
    if prep_stale_parallel() {
        let [early, overlap_us, scans, copies, fronts, front_copies] =
            STALE_PARALLEL_STATS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!(
            "parallel stale scan and front refresh per frame (VICTORY_PREP_STALE_PARALLEL=1): \
             {early:.1} early scans ({:.2} ms prep overlapped), {scans:.1} parallel scans ({copies:.1} copies), \
             {fronts:.1} front refreshes ({front_copies:.1} copies)",
            overlap_us / 1000.0,
        );
    }
    if late_exact() {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
}

#[cfg(test)]
mod late_tests {
    use super::{
        Step, WHY_READ, WHY_RUN, blocked_by, clear_of, continues, flights_to_land,
        join_ranges, late_free_present_for, recheck_stale, stale_diff_from, touches,
    };

    #[test]
    fn stale_diff_switch_defaults_off() {
        assert!(!stale_diff_from(None));
        assert!(!stale_diff_from(Some("")));
        assert!(!stale_diff_from(Some("0")));
        assert!(stale_diff_from(Some("1")));
        assert!(stale_diff_from(Some(" 1 ")));
    }

    #[test]
    fn preparing_still_blocks_when_reading_or_writing_gpu_written_memory() {
        let Some(host) = super::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let written = [(0x1000usize, 0x2000usize)];
        // Copy reading GPU-written memory -> WHY_READ.
        list.deferred().copies.push(Step::Copy(0x8000, 0x1500, 64));
        assert_eq!(blocked_by(&written, &[&list], false), Some(WHY_READ));
        list.deferred().copies.clear();
        // Copy writing into GPU-written range -> WHY_READ.
        list.deferred().copies.push(Step::Copy(0x1800, 0x8000, 64));
        assert_eq!(blocked_by(&written, &[&list], false), Some(WHY_READ));
        list.deferred().copies.clear();
        // Fill reading GPU-written memory -> WHY_READ.
        list.deferred().copies.push(Step::Fill(0x9000, 0x1200, 128, super::card_steps::FillTo::Cpu));
        assert_eq!(blocked_by(&written, &[&list], false), Some(WHY_READ));
        list.deferred().copies.clear();
        // Step::Run -> WHY_RUN.
        list.deferred().copies.push(Step::Run(Box::new(|| {})));
        assert_eq!(blocked_by(&written, &[&list], false), Some(WHY_RUN));
        list.deferred().copies.clear();
        // Disjoint Copy/Fill does not block.
        list.deferred().copies.push(Step::Copy(0x8000, 0x9000, 64));
        list.deferred().copies.push(Step::Fill(0xa000, 0x2000, 64, super::card_steps::FillTo::Cpu));
        assert_eq!(blocked_by(&written, &[&list], false), None);
    }

    #[test]
    fn deferred_settle_still_delivers_gpu_written_shadow_and_data_at_wait() {
        // Model a GPU pass writing shadow/culling bytes [0, 64) in flight 0 while
        // a later GPU pass refreshes an overlapping page whose bytes match held,
        // followed by a CPU read / fence wait that lands flight 0.
        let mut title = vec![0u8; 4096];
        let mut copy = title.clone();
        let mut snapshot = copy.clone();
        let mut card = copy.clone();

        // Flight 0 writes GPU shadow/visibility bytes [0, 64) on the card.
        card[0..64].fill(0xab);
        // Copy-back from an earlier pass dirtied page 0 at offset 1024, matching
        // `snapshot` so `title[0..64] == snapshot[0..64]`.
        title[1024] = 0x11;
        copy[1024] = 0x11;
        snapshot[1024] = 0x11;

        // With VICTORY_STALE_DIFF, [0..64) matches snapshot -> flight 0 stays in flight,
        // and GPU pass 1 on the card still sees flight 0's [0..64) = 0xab.
        let subrange_differs = title[0..64] != snapshot[0..64];
        assert!(!subrange_differs);
        assert!(card[0..64].iter().all(|&b| b == 0xab));

        // Title fence wait / preparing read lands flight 0: GPU-written bytes reach
        // title memory before the fence signal is visible to the title.
        for i in 0..64 {
            if card[i] != snapshot[i] {
                title[i] = card[i];
                snapshot[i] = card[i];
            }
        }
        assert!(title[0..64].iter().all(|&b| b == 0xab));
    }

    #[test]
    fn async_present_switch_defaults_off_at_stage_1_and_allows_present_behind_flights() {
        assert!(!late_free_present_for(0, None));
        assert!(!late_free_present_for(0, Some("1")));
        assert!(!late_free_present_for(1, None));
        assert!(!late_free_present_for(1, Some("")));
        assert!(!late_free_present_for(1, Some("0")));
        assert!(late_free_present_for(1, Some("1")));
        assert!(late_free_present_for(1, Some(" 1 ")));
        assert!(!late_free_present_for(2, None));
        assert!(late_free_present_for(2, Some("1")));
        assert!(late_free_present_for(3, None));
        assert!(!late_free_present_for(3, Some("0")));
        assert!(late_free_present_for(3, Some("1")));
    }

    #[test]
    fn async_present_list_keeps_resources_until_flight_finishes_and_resets() {
        // Model slot selection in `Host::present` (`p.ahead`): an in-flight
        // slot (`flown > finished`) is left undisturbed while a finished slot
        // (`flown <= finished`) is reused; resizing clears all `flown` to 0.
        let mut ahead: Vec<(usize, u64)> = Vec::new();
        let mut next_id = 0usize;
        let pick_slot = |ahead: &mut Vec<(usize, u64)>, next_id: &mut usize, finished: u64| {
            if let Some(i) = ahead.iter().position(|&(_, flown)| flown <= finished) {
                i
            } else {
                let id = *next_id;
                *next_id += 1;
                ahead.push((id, 0));
                ahead.len() - 1
            }
        };

        let s0 = pick_slot(&mut ahead, &mut next_id, 0);
        assert_eq!(s0, 0);
        ahead[s0].1 = 10;

        // While flight 10 has not finished (`finished == 9`), a second present
        // allocates a second list instead of overwriting slot 0.
        let s1 = pick_slot(&mut ahead, &mut next_id, 9);
        assert_eq!(s1, 1);
        ahead[s1].1 = 11;
        assert_eq!(ahead.len(), 2);

        // Once flight 10 finishes (`finished == 10`), slot 0 is reused.
        let s2 = pick_slot(&mut ahead, &mut next_id, 10);
        assert_eq!(s2, 0);
        ahead[s2].1 = 12;

        // Resize settles and resets every `ahead` list back to `flown = 0`.
        for (_, flown) in &mut ahead {
            *flown = 0;
        }
        assert_eq!(pick_slot(&mut ahead, &mut next_id, 0), 0);

        // Also exercise `HostList::keep` + `HostList::reset` on a real host list
        // when D3D12 is available: kept COM objects stay alive until `reset()`.
        let Some(host) = super::host() else {
            return;
        };
        let Ok(copy) = host.new_list() else {
            return;
        };
        let Ok(target) = host.new_list() else {
            return;
        };
        copy.keep(&*target.list);
        assert_eq!(copy.deferred().kept.len(), 1);
        copy.close();
        copy.reset();
        assert!(copy.deferred().kept.is_empty());
        copy.close();
        target.close();
    }

    /// The precise wait for title memory changed under shader writes
    /// (`VICTORY_STALE_PRECISE=1`), on a model of one host copy: title
    /// memory, the copy the card reads, and flights in the air, each with
    /// the ranges it declared and the bytes its shaders wrote. A refresh
    /// leaves ranges still declared alone, as `Shadow::update` does; a
    /// landing puts the card's bytes into title memory and the copy. The
    /// wait lands the flights in order until no flight left in the air
    /// declares the stale memory.
    #[test]
    fn a_precise_stale_wait_keeps_both_sides_bytes() {
        struct Flight {
            back: Vec<(usize, usize)>,
            wrote: Vec<(usize, u8)>,
        }
        let mut title = vec![0u8; 4096];
        let mut copy = title.clone();
        let mut line = vec![
            // 0: writes [0, 1000) and wrote byte 10.
            Flight { back: vec![(0, 1000)], wrote: vec![(10, 0xa0)] },
            // 1: writes [2000, 3000) and wrote byte 2500.
            Flight { back: vec![(2000, 3000)], wrote: vec![(2500, 0xb1)] },
            // 2: writes [3500, 4000) and wrote byte 3600.
            Flight { back: vec![(3500, 4000)], wrote: vec![(3600, 0xc2)] },
        ];
        // What each flight's shaders wrote is in the card's copy only.
        let mut card = copy.clone();
        for f in &line {
            for &(at, b) in &f.wrote {
                card[at] = b;
            }
        }
        let written = |line: &[Flight]| {
            let mut w = Vec::new();
            join_ranges(&mut w, line.iter().flat_map(|f| f.back.iter().copied()));
            w
        };
        // The title wrote byte 2100, under flight 1's range: its page is
        // the stale memory (here [2048, 3000), the range cut to the page).
        title[2100] = 0x77;
        let stale = vec![(2048, 3000)];
        assert!(!clear_of(&written(&line), &stale));
        let need = flights_to_land(line.iter().map(|f| f.back.as_slice()), &stale);
        assert_eq!(need, 2, "flights 0 and 1, not flight 2");
        // The wait: land in order until clear.
        let mut landed = 0;
        while !clear_of(&written(&line), &stale) {
            let f = line.remove(0);
            for &(a, e) in &f.back {
                for at in a..e {
                    if card[at] != copy[at] {
                        title[at] = card[at];
                        copy[at] = card[at];
                    }
                }
            }
            landed += 1;
        }
        assert_eq!(landed, need);
        assert_eq!(line.len(), 1, "flight 2 is still in the air");
        // The refresh: the title's bytes go to the copy outside what is
        // still declared.
        let still = written(&line);
        for at in 0..title.len() {
            if !touches(&still, at, at + 1) {
                copy[at] = title[at];
            }
        }
        // A title write before a GPU read reaches the GPU's copy.
        assert_eq!(copy[2100], 0x77);
        // A title read after a GPU write sees the GPU's bytes.
        assert_eq!(title[10], 0xa0);
        assert_eq!(title[2500], 0xb1);
        // The flight still in the air keeps its range: not overwritten by
        // the refresh, and its write lands later.
        assert_eq!(card[3600], 0xc2);
        assert_eq!(copy[3600], 0);
        // Nothing declares the stale memory: a second look is clear.
        assert!(clear_of(&still, &stale));
    }

    /// The flights to land are those up to the last that declared any of
    /// the stale memory; none if none did.
    #[test]
    fn flights_to_land_reach_the_last_that_declared_it() {
        let backs: Vec<Vec<(usize, usize)>> = vec![vec![(0, 10)], vec![(20, 30), (40, 50)], vec![(60, 70)], vec![(0, 5)]];
        let of = |stale: &[(usize, usize)]| flights_to_land(backs.iter().map(|b| b.as_slice()), stale);
        assert_eq!(of(&[(45, 46)]), 2);
        assert_eq!(of(&[(2, 3)]), 4);
        assert_eq!(of(&[(65, 66)]), 3);
        assert_eq!(of(&[(10, 20)]), 0);
        assert_eq!(of(&[]), 0);
        assert!(clear_of(&[(0, 10)], &[(10, 20)]));
        assert!(!clear_of(&[(0, 11)], &[(10, 20)]));
    }

    #[test]
    fn stale_recheck_waits_for_new_conflicts_only_and_is_bounded() {
        let mut flights = std::collections::VecDeque::from([[(0, 10)], [(20, 30)], [(60, 70)]]);
        let mut scans = [vec![(22, 23)], Vec::new()].into_iter();
        assert!(recheck_stale(vec![(2, 3)], 3, |stale| {
            let count = flights_to_land(flights.iter().map(|back| back.as_slice()), stale);
            flights.drain(..count);
        }, || scans.next().unwrap()));
        assert_eq!(flights.into_iter().collect::<Vec<_>>(), vec![[(60, 70)]]);

        let mut waits = 0;
        assert!(!recheck_stale(vec![(2, 3)], 3, |_| waits += 1, || vec![(2, 3)]));
        assert_eq!(waits, 3);
        assert!(!recheck_stale(vec![(2, 3)], 1, |_| {}, || vec![(22, 23)]));
    }

    #[test]
    fn stale_scan_lean_switch_defaults_off_and_accepts_one() {
        assert!(!super::stale_scan_lean_from(None));
        assert!(!super::stale_scan_lean_from(Some("")));
        assert!(!super::stale_scan_lean_from(Some("0")));
        assert!(super::stale_scan_lean_from(Some("1")));
        assert!(super::stale_scan_lean_from(Some(" 1 ")));
    }

    #[test]
    fn stale_scan_lean_skips_copies_without_flights_and_repeat_clean_looks_while_scanning_live_flights() {
        use crate::shadow;
        use crate::watch::PAGE;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let Some(host) = super::host() else { return };
        let _turn = crate::watch::ask_once_turn();
        // SAFETY: private write-watched regions of two pages, freed at end.
        let mem_a = unsafe {
            VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        };
        let mem_b = unsafe {
            VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        };
        assert!(!mem_a.is_null() && !mem_b.is_null());
        let addr_a = mem_a as usize;
        let addr_b = mem_b as usize;
        shadow::register(1, addr_a as u64, PAGE as u64);
        shadow::register(1, addr_b as u64, PAGE as u64);
        let copy_a = shadow::find(addr_a as u64, PAGE as u64).unwrap();
        let copy_b = shadow::find(addr_b as u64, PAGE as u64).unwrap();

        assert_eq!(copy_a.update(addr_a, PAGE), PAGE);
        assert_eq!(copy_b.update(addr_b, PAGE), PAGE);
        copy_a.writing(addr_a, 256);
        copy_b.writing(addr_b, 256);
        shadow::take_snapshots();

        let list = host.new_list().unwrap();
        list.defer_refresh(&copy_a, addr_a, 256);
        list.defer_refresh(&copy_b, addr_b, 256);
        let runs = [&list];

        // Only copy_a has a flight in the air writing it; copy_b does not.
        let in_air = [std::sync::Arc::as_ptr(&copy_a) as usize];

        // Without lean: both copies are looked at; copy_b is counted in no_flight_copies.
        crate::watch::ask_once(&[(addr_a, addr_a + 256), (addr_b, addr_b + 256)]);
        let (stale, scan, no_flight) = super::stale_under_flights_with(&runs, None, None, &in_air, &[], false);
        assert!(stale.is_empty(), "stale={stale:?} scan={scan:?}");
        assert_eq!(scan.copies, 2);
        assert_eq!(scan.ranges, 2);
        assert_eq!(scan.stale_ranges, 0);
        assert_eq!(no_flight, 1);
        assert_eq!(scan.skipped_ranges, 0);
        crate::watch::ask_once_end();

        // With lean: copy_b (no flight writing it) is skipped; copy_a (written by flight in air) is scanned.
        crate::watch::ask_once(&[(addr_a, addr_a + 256), (addr_b, addr_b + 256)]);
        let (stale, scan, no_flight) = super::stale_under_flights_with(&runs, None, None, &in_air, &[], true);
        assert!(stale.is_empty());
        assert_eq!(scan.copies, 2);
        assert_eq!(scan.ranges, 1);
        assert_eq!(no_flight, 1);
        assert_eq!(scan.skipped_ranges, 0);
        crate::watch::ask_once_end();

        // Repeat submission with nothing new written: copy_b skipped (no flight), copy_a skipped (repeat clean).
        crate::watch::ask_once(&[(addr_a, addr_a + 256), (addr_b, addr_b + 256)]);
        let (stale, scan, no_flight) = super::stale_under_flights_with(&runs, None, None, &in_air, &[], true);
        assert!(stale.is_empty());
        assert_eq!(scan.copies, 2);
        assert_eq!(scan.ranges, 0);
        assert_eq!(no_flight, 1);
        assert_eq!(scan.skipped_ranges, 1);
        crate::watch::ask_once_end();

        // Title writes to copy_a AND copy_b: copy_a (flight in the air) MUST still be scanned and found stale!
        unsafe {
            (addr_a as *mut u8).write_volatile(0x77);
            (addr_b as *mut u8).write_volatile(0x88);
        }
        crate::watch::ask_once(&[(addr_a, addr_a + 256), (addr_b, addr_b + 256)]);
        let (stale, scan, no_flight) = super::stale_under_flights_with(&runs, None, None, &in_air, &[], true);
        assert_eq!(stale, [(addr_a, addr_a + 256)]);
        assert_eq!(scan.copies, 2);
        assert_eq!(scan.ranges, 1);
        assert_eq!(scan.stale_ranges, 1);
        assert_eq!(no_flight, 1);
        assert_eq!(scan.skipped_ranges, 0);
        crate::watch::ask_once_end();

        copy_a.copy_back_done(&[(addr_a, addr_a + 256)]);
        copy_b.copy_back_done(&[(addr_b, addr_b + 256)]);
        shadow::unregister(1, addr_a as u64);
        shadow::unregister(1, addr_b as u64);
        assert_ne!(unsafe { VirtualFree(mem_a, 0, MEM_RELEASE) }, 0);
        assert_ne!(unsafe { VirtualFree(mem_b, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn prep_stale_parallel_switch_defaults_off_and_accepts_one() {
        assert!(!super::prep_stale_parallel_from(None));
        assert!(!super::prep_stale_parallel_from(Some("")));
        assert!(!super::prep_stale_parallel_from(Some("0")));
        assert!(super::prep_stale_parallel_from(Some("1")));
        assert!(super::prep_stale_parallel_from(Some(" 1 ")));
    }

    #[test]
    fn stale_scan_parallel_and_early_match_sequential_across_copies_and_ranges() {
        use crate::shadow;
        use crate::watch::PAGE;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let Some(host) = super::host() else { return };
        let _turn = crate::watch::ask_once_turn();

        let alloc = |pages: usize| {
            let ptr = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    pages * PAGE,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            };
            assert!(!ptr.is_null());
            ptr
        };
        let mem_a = alloc(2);
        let mem_b = alloc(1);
        let mem_c = alloc(1);
        let mem_d = alloc(1);
        let (addr_a, addr_b, addr_c, addr_d) = (mem_a as usize, mem_b as usize, mem_c as usize, mem_d as usize);

        shadow::register(1, addr_a as u64, (2 * PAGE) as u64);
        shadow::register(1, addr_b as u64, PAGE as u64);
        shadow::register(1, addr_c as u64, PAGE as u64);
        shadow::register(1, addr_d as u64, PAGE as u64);
        let copy_a = shadow::find(addr_a as u64, (2 * PAGE) as u64).unwrap();
        let copy_b = shadow::find(addr_b as u64, PAGE as u64).unwrap();
        let copy_c = shadow::find(addr_c as u64, PAGE as u64).unwrap();
        let copy_d = shadow::find(addr_d as u64, PAGE as u64).unwrap();

        assert_eq!(copy_a.update(addr_a, 2 * PAGE), 2 * PAGE);
        assert_eq!(copy_b.update(addr_b, PAGE), PAGE);
        assert_eq!(copy_c.update(addr_c, PAGE), PAGE);
        assert_eq!(copy_d.update(addr_d, PAGE), PAGE);
        // copy_a has two disjoint pending ranges; copy_b/c/d have one each.
        copy_a.writing(addr_a, 256);
        copy_a.writing(addr_a + PAGE, 256);
        copy_b.writing(addr_b, 256);
        copy_c.writing(addr_c, 256);
        copy_d.writing(addr_d, 256);
        shadow::take_snapshots();

        let list = host.new_list().unwrap();
        list.defer_refresh(&copy_a, addr_a, 256);
        list.defer_refresh(&copy_a, addr_a + PAGE, 256);
        list.defer_refresh(&copy_b, addr_b, 256);
        list.defer_refresh(&copy_c, addr_c, 256);
        list.defer_refresh(&copy_d, addr_d, 256);
        let runs = [&list];
        let mut in_air = [
            std::sync::Arc::as_ptr(&copy_a) as usize,
            std::sync::Arc::as_ptr(&copy_b) as usize,
            std::sync::Arc::as_ptr(&copy_c) as usize,
        ];
        in_air.sort_unstable();

        // Write title bytes on copy_a page 0, copy_b, and copy_d (no flight on d).
        unsafe {
            (addr_a as *mut u8).write_volatile(0x77);
            (addr_b as *mut u8).write_volatile(0x88);
            (addr_d as *mut u8).write_volatile(0x99);
        }

        let scan_sig = |s: &shadow::StaleScan| {
            (
                [
                    s.busy,
                    s.copies,
                    s.ranges,
                    s.stale_ranges,
                    s.skipped_ranges,
                    s.pages,
                    s.unwatched,
                    s.unknown,
                    s.asked,
                    s.clean,
                    s.stale_copies,
                    s.stale,
                    s.unchanged_pages,
                    s.unchanged_bytes,
                ],
                s.copy,
            )
        };
        let cand_sig = |c: &[(std::sync::Arc<shadow::Shadow>, Vec<(usize, usize)>)]| {
            c.iter()
                .map(|(s, r)| (s.id(), r.clone()))
                .collect::<Vec<_>>()
        };

        for lean in [false, true] {
            let asked_ranges = [
                (addr_a, addr_a + PAGE + 256),
                (addr_b, addr_b + 256),
                (addr_c, addr_c + 256),
                (addr_d, addr_d + 256),
            ];
            crate::watch::ask_once(&asked_ranges);
            let mut cand_off = Vec::new();
            let (stale_off, sc_off, nf_off) = super::with_prep_stale_parallel(false, || {
                super::stale_under_flights_with(&runs, Some(&mut cand_off), None, &in_air, &[], lean)
            });
            let mut cand_on = Vec::new();
            let (stale_on, sc_on, nf_on) = super::with_prep_stale_parallel(true, || {
                super::stale_under_flights_with(&runs, Some(&mut cand_on), None, &in_air, &[], lean)
            });
            assert_eq!(stale_on, stale_off, "lean={lean}");
            assert_eq!(cand_sig(&cand_on), cand_sig(&cand_off), "lean={lean}");
            assert_eq!(scan_sig(&sc_on), scan_sig(&sc_off), "lean={lean}");
            assert_eq!(nf_on, nf_off, "lean={lean}");
            crate::watch::ask_once_end();
        }

        // Also verify single-copy multi-range splitting matches sequential.
        let single_list = host.new_list().unwrap();
        single_list.defer_refresh(&copy_a, addr_a, 256);
        single_list.defer_refresh(&copy_a, addr_a + PAGE, 256);
        let single_runs = [&single_list];
        let single_in_air = [std::sync::Arc::as_ptr(&copy_a) as usize];
        crate::watch::ask_once(&[(addr_a, addr_a + PAGE + 256)]);
        let mut sc_cand_off = Vec::new();
        let (s_off, sc_s_off, _) = super::with_prep_stale_parallel(false, || {
            super::stale_under_flights_with(&single_runs, Some(&mut sc_cand_off), None, &single_in_air, &[], false)
        });
        let mut sc_cand_on = Vec::new();
        let (s_on, sc_s_on, _) = super::with_prep_stale_parallel(true, || {
            super::stale_under_flights_with(&single_runs, Some(&mut sc_cand_on), None, &single_in_air, &[], false)
        });
        assert_eq!(s_on, s_off);
        assert_eq!(cand_sig(&sc_cand_on), cand_sig(&sc_cand_off));
        assert_eq!(scan_sig(&sc_s_on), scan_sig(&sc_s_off));
        crate::watch::ask_once_end();

        // Also verify early start overlapping refresh_plan + ask_once matches sequential.
        let early = super::start_early_stale_scan(&runs, false);
        let plan = super::refresh_plan::Plan::new(&runs, &[], true, true, false);
        let asked = plan.asked();
        crate::watch::ask_once(&asked);
        let mut cand_early = Vec::new();
        let early_res = super::finish_early_stale_scan(early, false, Some(&mut cand_early), false);
        let mut cand_seq = Vec::new();
        let (seq_res, _, _) = super::with_prep_stale_parallel(false, || {
            let (in_air_now, landing_now) = super::flight_written_copies();
            super::stale_under_flights_with(&runs, Some(&mut cand_seq), Some(&plan), &in_air_now, &landing_now, false)
        });
        assert_eq!(early_res, seq_res);
        assert_eq!(cand_sig(&cand_early), cand_sig(&cand_seq));
        crate::watch::ask_once_end();

        copy_a.copy_back_done(&[(addr_a, addr_a + 256), (addr_a + PAGE, addr_a + PAGE + 256)]);
        copy_b.copy_back_done(&[(addr_b, addr_b + 256)]);
        copy_c.copy_back_done(&[(addr_c, addr_c + 256)]);
        copy_d.copy_back_done(&[(addr_d, addr_d + 256)]);
        for addr in [addr_a, addr_b, addr_c, addr_d] {
            shadow::unregister(1, addr as u64);
        }
        for mem in [mem_a, mem_b, mem_c, mem_d] {
            assert_ne!(unsafe { VirtualFree(mem, 0, MEM_RELEASE) }, 0);
        }
    }

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::new();
        join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }

    #[test]
    fn everything_is_refreshed_in_front_but_what_a_part_gave_its_shaders() {
        use super::{Touch, front_spans};
        use Touch::{Part, Refresh, Write};
        let found = front_spans(
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Write(1),
                // (Around what the part's own shaders write.)
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Part,
                // The next part's bytes under the first one's writes.
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
            .into_iter(),
        );
        assert_eq!(found, [(1, 10, 40), (2, 0, 5)]);
    }

    #[test]
    fn joinable_and_will_meet_check_reads_writes_and_waits() {
        let Some(host) = super::host() else {
            return;
        };
        let (Ok(a), Ok(b)) = (host.new_list(), host.new_list()) else {
            return;
        };
        // Bottom-of-pipe write on `a` blocks overlapping Fill on `b`, not disjoint Fill.
        a.deferred()
            .writes
            .push((0x1000, crate::queue::Written::Value(7), 8));
        b.deferred().copies.push(Step::Fill(0x5000, 0x1000, 8, super::card_steps::FillTo::Cpu));
        assert!(!super::joinable(std::iter::once(&a), &[&b]));

        b.deferred().copies.clear();
        b.deferred().copies.push(Step::Fill(0x5000, 0x2000, 8, super::card_steps::FillTo::Cpu));
        assert!(super::joinable(std::iter::once(&a), &[&b]));

        // Step::Copy or Step::Run on either side prevents joining.
        b.deferred().copies.push(Step::Copy(0x6000, 0x7000, 8));
        assert!(!super::joinable(std::iter::once(&a), &[&b]));
        b.deferred().copies.clear();
        a.deferred().copies.push(Step::Run(Box::new(|| {})));
        assert!(!super::joinable(std::iter::once(&a), &[&b]));

        // `will_meet` checks the last write at the wait's address.
        let wait_eq_7 = crate::list::ValueWait::for_test(0x1000, 3, 7, true);
        let wait_eq_9 = crate::list::ValueWait::for_test(0x1000, 3, 9, true);
        assert!(super::will_meet(std::iter::once(&a), &wait_eq_7));
        a.deferred()
            .writes
            .push((0x1000, crate::queue::Written::Value(9), 8));
        assert!(!super::will_meet(std::iter::once(&a), &wait_eq_7));
        assert!(super::will_meet(std::iter::once(&a), &wait_eq_9));

        a.close();
        b.close();
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
fn join_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_COPIES").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                let range = (*address, *address + *len);
                match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                    Some((_, ranges)) => {
                        if !ranges.contains(&range) {
                            ranges.push(range);
                        }
                    }
                    None => back.push((shadow.clone(), vec![range])),
                }
            }
        }
    }
    back
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`; only with
/// `VICTORY_REFRESH_CHECK=1` as well: it costs about 100 ms a frame), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2"))
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    for work in &list.deferred().after {
        work();
    }
    // Textures shaders wrote that the title reads on the CPU
    // ([`crate::texback`]).
    for back in &list.deferred().texture_backs {
        crate::texback::land(back);
    }
    for (buffer, _, at, [row, rows, pitch]) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                // The walls trace: what the title is handed (one row of at
                // most 24 values: its 5x1 and 1x1 float targets).
                if walls_trace() && *rows == 1 && *row <= 96 {
                    let mut values = [0f32; 24];
                    std::ptr::copy_nonoverlapping(from, values.as_mut_ptr().cast::<u8>(), *row & !3);
                    tracing::info!(
                        frame = crate::frame::current(),
                        to = format_args!("{:#x}", *at),
                        bytes = *row,
                        values = ?&values[..*row / 4],
                        "walls trace: a read-back lands in title memory"
                    );
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared], owners: &crate::writeback::Owners) {
    let _pages = crate::pages::Work::CopyBack.measure_units(back.len() as u64);
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let defer_pc = crate::copyback::defer_pc_enabled();
            let mut filtered = if defer_pc { Some(Vec::with_capacity(found.len())) } else { None };
            for &(at, n) in &found {
                crate::copyback::stat_pieces_checked(shadow, 1, 1);
                if defer_pc
                    && let Some(slice) = shadow.pc_before_slice(at, n)
                    && crate::copyback::try_defer_pc_piece(shadow, at, at + n, &slice)
                {
                    continue;
                }
                if let Some(f) = filtered.as_mut() {
                    f.push((at, n));
                }
            }
            let pass = filtered.unwrap_or(found);
            if pass.is_empty() {
                continue;
            }
            let fetched_bytes: u64 = pass.iter().map(|&(_, n)| n as u64).sum();
            let written = shadow.copy_back_with(*from, to - from, Some(pass), owners);
            crate::copyback::stat_fetched_merged(shadow, fetched_bytes, written as u64);
            crate::copyback::probe_copied_back(shadow, *from, to - from);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(declared);
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            shadow.copy_back_done(declared);
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back_with(from, to - from, None, owners);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        card_clock::start(self);
        let list = self.make_list();
        if let Ok(l) = &list {
            let sample = card_clock::passes_sampling();
            if sample != 0 {
                l.pass_sample.store(sample, Ordering::Relaxed);
            }
            if card_clock::on() || sample != 0 {
                l.clock_marks().begin(&l.list);
            }
        }
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    fn make_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            let prelude = prelude_pool::Slot::new(self);
            Ok(HostList {
                memory_path: std::sync::atomic::AtomicU8::new(MemoryPath::Unset as u8),
                allocator,
                list: rec::Rec::new(list),
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                resource_states: Mutex::default(),
                buffers: Mutex::new(BufferStates::new(heap_write_index())),
                buffer_writes: std::sync::atomic::AtomicU64::new(0),
                heap_reads_at: std::sync::atomic::AtomicU64::new(u64::MAX),
                untracked_heap_reads: std::sync::atomic::AtomicBool::new(false),
                twins: Mutex::default(),
                prelude,
                epilogue: prelude_pool::Slot::new_lazy(),
                title_calls: std::sync::atomic::AtomicU64::new(0),
                waited_at: std::sync::atomic::AtomicU64::new(u64::MAX),
                pipelines: Mutex::default(),
                budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                batch_args: Mutex::default(),
                copy_gen: std::sync::atomic::AtomicU64::new(0),
                coming: Mutex::default(),
                _alive: Counted::new(),
                clock: Mutex::default(),
                clock_kind: std::sync::atomic::AtomicU8::new(card_clock::Kind::Title as u8),
                pass_sample: std::sync::atomic::AtomicU64::new(0),
                #[cfg(feature = "diagnostics")]
                notes: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                uav_writes: Mutex::default(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::CardFencesMade, 1);
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        self.card_sent_marked(card_clock::Readback::default(), None);
    }

    /// The clock's signal the card has reached (0 without the clock).
    pub(crate) fn card_clock_reached(&self) -> u64 {
        self.card_clock().map_or(0, |clock| {
            // SAFETY: a plain query of the clock's fence.
            unsafe { clock.fence.GetCompletedValue() }
        })
    }

    /// [`Host::card_sent`], for lists that carried timestamp readback.
    fn card_sent_marked(&self, readback: card_clock::Readback, resolve: Option<usize>) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if card_clock::active() {
            card_clock::sent(readback, resolve, state.0);
            // SAFETY: a plain query of the clock's fence.
            card_clock::drain(unsafe { clock.fence.GetCompletedValue() });
        }
        if let Some((since, worked_then)) = state.1.take() {
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        let compare_source = if card_fetch_pages() {
            let striped = std::env::var_os("VICTORY_CARD_PAGE_HASH_STRIPES").is_some_and(|v| v == "1");
            if striped {
                tracing::info!("page compare hashes use striped shared accumulators (VICTORY_CARD_PAGE_HASH_STRIPES=1)");
            }
            // Four sets of 64 lanes hash independent pages of a piece at
            // once. The lane mix, stored hashes and result mask stay the same.
            let parallel = std::env::var_os("VICTORY_CARD_PARALLEL_PAGES").is_some_and(|v| v == "1");
            card_compare_pages_source(striped, parallel)
        } else {
            card_compare_source(card_hash_wide())
        };
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                compare_source.as_ptr().cast(),
                compare_source.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
                taken: 0,
                out: 0,
                inflight: if inflight_fetch() { self.make_card_inflight(RESULTS) } else { None },
                scratch: CardBeforeScratch::default(),
                copy_queue: None,
                last_buffer_fence: std::collections::HashMap::new(),
                last_heap_fence: 0,
            })
        }
    }

    /// [`CardInflight`] for `results` bytes of the compare's results; `None`
    /// (and the old fetch) if the shader or the memory cannot be had.
    fn make_card_inflight(&self, results: u64) -> Option<CardInflight> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let made = (|| -> windows::core::Result<CardInflight> {
            let mut code: Option<ID3DBlob> = None;
            // SAFETY: the source and names live through the call; the out
            // pointer is ours.
            let source = if card_fetch_pages() {
                card_fetch_pages_source(card_fetch_lanes())
            } else {
                card_fetch_source_lanes(card_fetch_wide(), card_fetch_lanes())
            };
            unsafe {
                D3DCompile(
                    source.as_ptr().cast(),
                    source.len(),
                    windows::core::s!("card fetch in flight"),
                    None,
                    None,
                    windows::core::s!("main"),
                    windows::core::s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    None,
                )?;
            }
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let slots = inflight_slots(inflight_fetch_bytes());
            let (table, table_data) = self.shared_buffer(4 + results).ok_or_else(windows::core::Error::empty)?;
            name(&table, || "card fetch in flight: tickets".into());
            let fetched_bytes = u64::from(slots) * INFLIGHT_SLOT;
            let (fetched, fetched_data) = self.shared_buffer(fetched_bytes).ok_or_else(windows::core::Error::empty)?;
            name(&fetched, || "card fetch in flight: pieces".into());
            // SAFETY: the mapping holds the counter; nothing of ours ran
            // on the card with it yet.
            unsafe { table_data.cast::<u32>().write_volatile(0) };
            // SAFETY: the blob's own bytes; the root signature is inside
            // the shader.
            unsafe {
                let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
                let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
                let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })?;
                Ok(CardInflight {
                    root,
                    pso,
                    table: (table, table_data as usize, 4 + results),
                    fetched: (fetched, fetched_data as usize, slots),
                    landed: 0,
                    brought: Vec::new(),
                })
            }
        })();
        match made {
            Ok(inflight) => {
                tracing::info!(
                    slots = inflight.fetched.2,
                    lanes = card_fetch_lanes(),
                    "card copies' flagged pieces come down inside their flights (VICTORY_CARD_FETCH_INFLIGHT=1; VICTORY_CARD_FETCH_LANES threads a group)"
                );
                Some(inflight)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no fetch inside flights (VICTORY_CARD_FETCH_INFLIGHT=1): pieces are fetched the old way");
                None
            }
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    fn coalesce_ranges_in_place(ranges: &mut Vec<(usize, usize)>) {
        if ranges.len() <= 1 {
            return;
        }
        ranges.sort_unstable();
        let mut write = 0usize;
        for i in 1..ranges.len() {
            let (from, to) = ranges[i];
            if from <= ranges[write].1 {
                ranges[write].1 = ranges[write].1.max(to);
            } else {
                write += 1;
                ranges[write] = (from, to);
            }
        }
        ranges.truncate(write + 1);
    }

    fn card_before(
        &self,
        runs: &[&HostList],
        flown: bool,
        own: Option<&card_steps::Taken>,
        stale_upload: Option<stale_upload::Upload>,
        fence: u64,
        marks: &mut card_clock::Marks,
        pre_declared: Option<(Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>, u64)>,
    ) -> Option<CardPlan> {
        use crate::record_timing::{CardSetupStat, PrepRestStat, Scope, Stage, add_card_setup, add_prep_rest};
        use std::sync::Arc;
        let rest = prep_rest();
        let mut return_ranges: Vec<Vec<(usize, usize)>> = Vec::new();
        if !crate::shadow::cards() {
            if let Some((mut d, _)) = pre_declared
                && rest {
                    let mut inputs = CARD_INPUTS.lock().unwrap_or_else(|e| e.into_inner());
                    for (_, r) in d.drain(..) {
                        inputs.give_range_vec(r);
                    }
                    if inputs.declared.capacity() < d.capacity() {
                        inputs.declared = d;
                    }
                }
            return None;
        }
        add_card_setup(CardSetupStat::CardBeforeCalls, 1);
        let lean = crate::shadow::card_setup_lean();
        let mut allocs = 0u64;
        let mut gpu_write_steps = 0u64;
        let mut reused_count = 0u64;
        // The ranges this submission's shaders may write, per copy.
        let mut declared: Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)> = {
            let _decl_scope = Scope::begin(Stage::SubmitCardDeclared);
            if let Some((pre_decl, pre_steps)) = pre_declared {
                gpu_write_steps = pre_steps;
                reused_count += 1;
                pre_decl
            } else {
                let mut decl = if rest {
                    let mut inputs = CARD_INPUTS.lock().unwrap_or_else(|e| e.into_inner());
                    let mut d = std::mem::take(&mut inputs.declared);
                    d.clear();
                    if d.capacity() > 0 {
                        reused_count += 1;
                    }
                    d
                } else {
                    Vec::new()
                };
                if lean {
                    let mut last: Option<(usize, usize, (usize, usize))> = None;
                    for list in runs {
                        for step in &list.deferred().copies {
                            if let Step::GpuWrite(shadow, address, len) = step
                                && shadow.carded()
                            {
                                gpu_write_steps += 1;
                                let ptr = Arc::as_ptr(shadow) as usize;
                                let range = (*address, *address + *len);
                                if let Some((last_ptr, last_idx, last_range)) = &mut last
                                    && *last_ptr == ptr
                                {
                                    if *last_range != range {
                                        let ranges = &mut decl[*last_idx].1;
                                        if ranges.len() >= 16 || !ranges.contains(&range) {
                                            ranges.push(range);
                                            if ranges.len() >= 64 {
                                                Self::coalesce_ranges_in_place(ranges);
                                            }
                                        }
                                        *last_range = range;
                                    }
                                    continue;
                                }
                                if let Some(idx) = decl.iter().position(|(s, _)| Arc::ptr_eq(s, shadow)) {
                                    let ranges = &mut decl[idx].1;
                                    if ranges.len() >= 16 || !ranges.contains(&range) {
                                        ranges.push(range);
                                        if ranges.len() >= 64 {
                                            Self::coalesce_ranges_in_place(ranges);
                                        }
                                    }
                                    last = Some((ptr, idx, range));
                                } else {
                                    if decl.capacity() == decl.len() {
                                        allocs += 1;
                                    }
                                    let mut rv = if rest {
                                        let (v, reused) = CARD_INPUTS.lock().unwrap_or_else(|e| e.into_inner()).take_range_vec();
                                        if reused {
                                            reused_count += 1;
                                        } else {
                                            allocs += 1;
                                        }
                                        v
                                    } else {
                                        allocs += 1;
                                        Vec::new()
                                    };
                                    rv.clear();
                                    rv.push(range);
                                    let idx = decl.len();
                                    decl.push((shadow.clone(), rv));
                                    last = Some((ptr, idx, range));
                                }
                            }
                        }
                    }
                } else {
                    for list in runs {
                        for step in &list.deferred().copies {
                            if let Step::GpuWrite(shadow, address, len) = step
                                && shadow.carded()
                            {
                                gpu_write_steps += 1;
                                let range = (*address, *address + *len);
                                match decl.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                                    Some((_, ranges)) => {
                                        if !ranges.contains(&range) {
                                            ranges.push(range);
                                        }
                                    }
                                    None => {
                                        if decl.capacity() == decl.len() {
                                            allocs += 1;
                                        }
                                        allocs += 1;
                                        decl.push((shadow.clone(), vec![range]));
                                    }
                                }
                            }
                        }
                    }
                }
                decl
            }
        };
        add_card_setup(CardSetupStat::CardGpuWriteSteps, gpu_write_steps);
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let dirty_started = crate::record_timing::start();
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let mut dirty = if rest {
            let mut inputs = CARD_INPUTS.lock().unwrap_or_else(|e| e.into_inner());
            let mut d = std::mem::take(&mut inputs.dirty);
            d.clear();
            if d.capacity() > 0 {
                reused_count += 1;
            }
            crate::shadow::card_dirty_into(
                sent_as,
                stale_upload.is_some(),
                &mut d,
                &mut inputs.range_vecs,
                true,
            );
            d
        } else {
            crate::shadow::card_dirty(sent_as, stale_upload.is_some())
        };
        if let Some(upload) = &stale_upload {
            for shadow in upload.destinations() {
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    if dirty.capacity() == dirty.len() {
                        allocs += 1;
                    }
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        let mirror_baseline = own.filter(|own| own.has_mirror_baseline());
        let transient = crate::shadow::card_staging_lean().then(card_staging::take).flatten();
        let upload_lean = card_upload_lean();
        let any_pending_rehash = upload_lean && declared.iter().any(|(s, _)| s.has_pending_card_rehash());
        if declared.is_empty()
            && dirty.is_empty()
            && mirror_baseline.is_none()
            && transient.is_none()
            && !any_pending_rehash
        {
            crate::record_timing::add_since(Stage::SubmitCardDirty, dirty_started);
            if rest {
                let mut inputs = CARD_INPUTS.lock().unwrap_or_else(|e| e.into_inner());
                declared.clear();
                dirty.clear();
                if inputs.declared.capacity() < declared.capacity() {
                    inputs.declared = declared;
                }
                if inputs.dirty.capacity() < dirty.capacity() {
                    inputs.dirty = dirty;
                }
                add_prep_rest(PrepRestStat::ReusedAllocs, reused_count);
            }
            add_card_setup(CardSetupStat::CardAllocs, allocs);
            return None;
        }
        let ordinary_upload = flown.then(|| stale_upload::Ordinary::stage(self, &dirty, &declared, sent_as)).flatten();
        crate::record_timing::add_since(Stage::SubmitCardDirty, dirty_started);
        let track_staging = flown && stale_upload::green_fix();
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            if transient.is_some() {
                fail(format_args!("no card sync list for transient uploads"));
            }
            if rest {
                for (_, r) in declared.drain(..) {
                    if r.capacity() > 0 && return_ranges.len() < CardBeforeInputs::MAX_RANGES {
                        return_ranges.push(r);
                    }
                }
                for (_, r) in dirty.drain(..) {
                    if r.capacity() > 0 && return_ranges.len() < CardBeforeInputs::MAX_RANGES {
                        return_ranges.push(r);
                    }
                }
                let mut inputs = CARD_INPUTS.lock().unwrap_or_else(|e| e.into_inner());
                for r in return_ranges {
                    inputs.give_range_vec(r);
                }
                if inputs.declared.capacity() < declared.capacity() {
                    inputs.declared = declared;
                }
                if inputs.dirty.capacity() < dirty.capacity() {
                    inputs.dirty = dirty;
                }
                add_prep_rest(PrepRestStat::ReusedAllocs, reused_count);
            }
            add_card_setup(CardSetupStat::CardAllocs, allocs);
            return None;
        };
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        work.scratch.whole.clear();
        let mut whole_legacy: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for (shadow, _) in &declared {
            if shadow.card_make_before(|size| {
                let bytes = crate::shadow::card_hash_bytes(size);
                let before = self.uav_buffer(bytes)?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                add_card_setup(CardSetupStat::CardBuffersMade, 1);
                add_card_setup(CardSetupStat::CardBuffersBytes, bytes);
                Some(before)
            }) {
                if lean {
                    if work.scratch.whole.capacity() == work.scratch.whole.len() {
                        allocs += 1;
                    }
                    work.scratch.whole.push(Arc::as_ptr(shadow) as usize);
                } else {
                    if whole_legacy.capacity() == whole_legacy.len() {
                        allocs += 1;
                    }
                    whole_legacy.push(shadow.clone());
                }
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    if dirty.capacity() == dirty.len() {
                        allocs += 1;
                    }
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        let mut used: Vec<(bool, Prelude)> = if lean {
            let v = work.scratch.take_plan_lists();
            if v.capacity() == 0 {
                allocs += 1;
            } else if rest {
                reused_count += 1;
            }
            v
        } else {
            allocs += 1;
            Vec::new()
        };
        let mut lists_reused = 0u64;
        let mut lists_made = 0u64;
        let mut dirty_bytes = 0u64;
        let compare_addrs = |shadow: &crate::shadow::Shadow| -> Option<(u64, u64, u64)> {
            if lean {
                shadow.card_compare_addrs()
            } else {
                let (_, Some(before), size) = shadow.card_sides()? else {
                    return None;
                };
                // SAFETY: live D3D12 buffers held by `shadow`.
                Some(unsafe {
                    (
                        shadow.buffer.GetGPUVirtualAddress(),
                        before.GetGPUVirtualAddress(),
                        shadow.card_hashed().unwrap_or(size),
                    )
                })
            }
        };
        let is_whole_now = |shadow: &Arc<crate::shadow::Shadow>| {
            if lean {
                work.scratch.whole.contains(&(Arc::as_ptr(shadow) as usize))
            } else {
                whole_legacy.iter().any(|s| Arc::ptr_eq(s, shadow))
            }
        };
        // With `lean_on`: pieces left cold by an earlier compare that a send
        // or forwarded mirror baseline is about to rehash in mode 0 are
        // compared first (mode 2), before `sync` / `mirror_before` overwrites
        // their stored hashes.
        let mut ahead: Vec<CardRange> = Vec::new();
        if flown && lean_on() && lean::ahead_on() && (!dirty.is_empty() || mirror_baseline.is_some()) {
            let mut candidates: Vec<(&Arc<crate::shadow::Shadow>, Vec<(u32, u32)>)> = Vec::new();
            let push_runs = |shadow: &Arc<crate::shadow::Shadow>,
                             extra: &[(usize, usize)],
                             out: &mut Vec<(u32, u32)>| {
                for &(a, b) in extra {
                    if a < b {
                        let run = shadow.card_run(a, b);
                        out.push((run.first, run.first + run.pieces));
                    }
                }
            };
            for (shadow, ranges) in &dirty {
                if is_whole_now(shadow) || compare_addrs(shadow).is_none() {
                    continue;
                }
                let mut runs = Vec::new();
                push_runs(shadow, ranges, &mut runs);
                if let Some(upload) = &stale_upload {
                    for (a, b) in upload.ranges(shadow) {
                        if a < b {
                            let run = shadow.card_run(a, b);
                            runs.push((run.first, run.first + run.pieces));
                        }
                    }
                }
                if let Some(own) = mirror_baseline {
                    for (ms, (from, to)) in own.mirror_ranges() {
                        if Arc::ptr_eq(ms, shadow) && from < to {
                            let start = shadow.start as usize;
                            let run = shadow.card_run(from.saturating_sub(start), to.saturating_sub(start));
                            runs.push((run.first, run.first + run.pieces));
                        }
                    }
                }
                if !runs.is_empty() {
                    candidates.push((shadow, runs));
                }
            }
            if let Some(own) = mirror_baseline {
                for (shadow, (from, to)) in own.mirror_ranges() {
                    if from >= to
                        || is_whole_now(shadow)
                        || compare_addrs(shadow).is_none()
                        || dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow))
                    {
                        continue;
                    }
                    let start = shadow.start as usize;
                    let run = shadow.card_run(from.saturating_sub(start), to.saturating_sub(start));
                    if let Some((_, runs)) = candidates.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                        runs.push((run.first, run.first + run.pieces));
                    } else {
                        candidates.push((shadow, vec![(run.first, run.first + run.pieces)]));
                    }
                }
            }
            if !candidates.is_empty() {
                let mut book = LEAN.lock().unwrap_or_else(|e| e.into_inner());
                let book = book.get_or_insert_with(Default::default);
                for (shadow, runs) in candidates {
                    let mut spans: Vec<crate::shadow::CardSpan> = Vec::new();
                    for (piece, from, to) in book.ahead(shadow.id(), Some(&runs)) {
                        let range = shadow.card_run(from as usize, to as usize);
                        if piece < range.first || piece - range.first >= range.pieces {
                            continue;
                        }
                        let (lo, hi) = shadow.card_piece(&range, piece - range.first);
                        if lo >= hi {
                            continue;
                        }
                        match spans.last_mut() {
                            Some(last) if last.first + last.pieces == piece && last.to as usize == lo => {
                                last.pieces += 1;
                                last.to = hi as u32;
                            }
                            _ => spans.push(shadow.card_run(lo, hi)),
                        }
                    }
                    let base = shadow.span().0 as usize;
                    for span in spans {
                        let room = u64::from(work.taken + span.pieces) * 4 <= work.differs.2;
                        let at = work.taken;
                        if room {
                            work.taken += span.pieces;
                        } else {
                            lean::LEAN_STATS[lean::lean_stat::AHEAD_UNCOMPARED]
                                .fetch_add(u64::from(span.pieces), Ordering::Relaxed);
                        }
                        let declared = (base + span.from as usize, base + span.to as usize);
                        let left = crate::wcskip::skip_back(shadow.len, declared);
                        ahead.push(CardRange {
                            shadow: shadow.clone(),
                            declared,
                            span,
                            at,
                            compared: room,
                            left,
                            ahead: true,
                        });
                    }
                }
            }
        }
        let mut ahead_ran = false;
        let rec_sync_started = crate::record_timing::start();
        if ahead.iter().any(|r| r.compared) {
            let pre = match work.check.pop() {
                Some(list) => {
                    lists_reused += 1;
                    list
                }
                None => {
                    let Some(list) = self.make_prelude() else {
                        fail(format_args!("no host list to compare pieces of host copies in the card's memory ahead of their sends"));
                    };
                    lists_made += 1;
                    list
                }
            };
            let (allocator, list) = &pre;
            // SAFETY: the list's last run finished; live buffers; compare root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let from = marks.mark(list);
                    list.ResourceBarrier(&[global_uav_barrier()]);
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for r in ahead.iter().filter(|r| r.compared) {
                        let Some((shadow_gpu, before_gpu, hashed_len)) = compare_addrs(&r.shadow) else {
                            continue;
                        };
                        list.SetComputeRootShaderResourceView(1, shadow_gpu);
                        list.SetComputeRootUnorderedAccessView(2, before_gpu);
                        dispatch_card_compare(
                            list,
                            r.span.first,
                            r.span.skew,
                            hashed_len as u32,
                            r.span.pieces,
                            r.at * 4,
                            2,
                        );
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    marks.part(list, from, card_clock::Kind::CardCompare);
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("the compare of host copies in the card's memory ahead of their sends could not be sent ({e})"));
            }
            ahead_ran = true;
            used.push((true, pre));
        }
        let mut copy_upload: Option<(ID3D12Fence, u64, Prelude)> = None;
        let mut copy_wait: Option<(ID3D12Fence, u64)> = None;
        let mut wait_at_run = runs.len();
        let mut post_rehash: Option<ID3D12CommandList> = None;
        if !dirty.is_empty() || transient.is_some() || any_pending_rehash {
            let stale_ref = &stale_upload;
            let fill_runs = |shadow: &Arc<crate::shadow::Shadow>, ranges: &[(usize, usize)], out: &mut Vec<crate::shadow::CardSpan>, allocs: &mut u64| {
                out.clear();
                let is_whole = if lean {
                    work.scratch.whole.contains(&(Arc::as_ptr(shadow) as usize))
                } else {
                    whole_legacy.iter().any(|s| Arc::ptr_eq(s, shadow))
                };
                if is_whole {
                    if out.capacity() == 0 {
                        *allocs += 1;
                    }
                    out.push(shadow.card_run(0, usize::MAX));
                } else {
                    for &(a, b) in ranges {
                        if out.capacity() == out.len() {
                            *allocs += 1;
                        }
                        out.push(shadow.card_run(a, b));
                    }
                    if let Some(upload) = stale_ref {
                        for (a, b) in upload.ranges(shadow) {
                            if out.capacity() == out.len() {
                                *allocs += 1;
                            }
                            out.push(shadow.card_run(a, b));
                        }
                    }
                }
                if upload_lean || stale_ref.as_ref().is_some_and(|upload| upload.ranges(shadow).next().is_some()) || rehash_runs() {
                    if lean || upload_lean {
                        crate::shadow::joined_piece_runs_in_place(out);
                    } else {
                        *allocs += 1;
                        *out = crate::shadow::joined_piece_runs(std::mem::take(out));
                    }
                }
            };
            let copy_ranges = |list: &ID3D12GraphicsCommandList, shadow: &crate::shadow::Shadow, staging: &ID3D12Resource, ranges: &[(usize, usize)], dirty_bytes: &mut u64| -> u64 {
                let private = ordinary_upload.as_ref().and_then(|upload| upload.source(shadow));
                if track_staging && private.is_none() && !ranges.is_empty() {
                    shadow.note_staging_read(fence);
                }
                let mut next = private.map_or(0, |(_, offset)| offset);
                for &(a, b) in ranges {
                    let (source, offset) = private.map_or((staging, a as u64), |(source, _)| (source, next));
                    let bytes = (b - a) as u64;
                    // SAFETY: live buffers and bounded ranges.
                    unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, offset, bytes) };
                    next += bytes;
                    *dirty_bytes += bytes;
                    crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                }
                // SAFETY: list is recording and plan holds buffers through fence.
                let (bytes, stale_runs) = unsafe { stale_upload.as_ref().map_or((0, 0), |upload| upload.record(list, shadow, ranges)) };
                if bytes != 0 {
                    *dirty_bytes += bytes;
                    crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                }
                let emitted_runs = ranges.len() as u64 + stale_runs;
                crate::shadow::CARD_STATS[1].fetch_add(emitted_runs, Ordering::Relaxed);
                emitted_runs
            };
            if upload_lean {
                if work.copy_queue.is_none() {
                    match CardCopyQueue::new(&self.device) {
                        Ok(cq) => work.copy_queue = Some(cq),
                        Err(e) => tracing::warn!(error = %e, "card copy queue unavailable; using direct queue"),
                    }
                }
                let mut uploaded_ids: Vec<u64> = Vec::new();
                let mut uploaded_raws: Vec<usize> = Vec::new();
                let mut note_uploaded = |shadow: &crate::shadow::Shadow| {
                    let id = shadow.id();
                    if !uploaded_ids.contains(&id) {
                        uploaded_ids.push(id);
                        uploaded_raws.push(shadow.buffer.as_raw() as usize);
                    }
                };
                if let Some(t) = transient.as_ref().filter(|t| !t.is_empty()) {
                    for s in t.destinations() {
                        note_uploaded(s);
                    }
                }
                for (shadow, ranges) in &dirty {
                    let has_sync = if lean {
                        shadow.card_sync_info().is_some()
                    } else {
                        shadow.card_sides().is_some()
                    };
                    if has_sync
                        && (!ranges.is_empty()
                            || stale_upload.as_ref().is_some_and(|u| u.ranges(shadow).next().is_some()))
                    {
                        note_uploaded(shadow);
                    }
                }
                if !uploaded_ids.is_empty() {
                    if let Some(cq) = work.copy_queue.as_mut() {
                        let copy_list_pair = match cq.take_list(&self.device) {
                            Ok(pair) => pair,
                            Err(e) => fail(format_args!("no copy list for card uploads ({e})")),
                        };
                        let (copy_alloc, copy_list) = &copy_list_pair;
                        let mut emitted_copies = 0u64;
                        let bytes_before = dirty_bytes;
                        let runs_before = crate::shadow::CARD_STATS[1].load(Ordering::Relaxed);
                        // SAFETY: copy allocator and list are idle and resources live through fence.
                        let recorded = unsafe {
                            (|| -> windows::core::Result<()> {
                                copy_alloc.Reset()?;
                                copy_list.Reset(copy_alloc, None)?;
                                if let Some(transient) = &transient {
                                    dirty_bytes += transient.record(copy_list);
                                }
                                for (shadow, ranges) in &dirty {
                                    let staging = if lean {
                                        let Some((staging, _, _)) = shadow.card_sync_info() else {
                                            continue;
                                        };
                                        staging
                                    } else {
                                        let Some((staging, _, _)) = shadow.card_sides() else {
                                            continue;
                                        };
                                        staging
                                    };
                                    emitted_copies += copy_ranges(copy_list, shadow, staging, ranges, &mut dirty_bytes);
                                }
                                copy_list.Close()?;
                                cq.seq += 1;
                                let seq = cq.seq;
                                if ahead_ran || RELAY_FETCH_PENDING.swap(false, Ordering::AcqRel) {
                                    self.queue.Signal(&cq.ready, seq)?;
                                    cq.queue.Wait(&cq.ready, seq)?;
                                } else {
                                    let mut wait_fence = work.last_heap_fence;
                                    for r in &uploaded_raws {
                                        if let Some(&f) = work.last_buffer_fence.get(r) {
                                            wait_fence = wait_fence.max(f);
                                        }
                                    }
                                    if wait_fence > 0 && self.fence.GetCompletedValue() < wait_fence {
                                        cq.queue.Wait(&self.fence, wait_fence)?;
                                    }
                                }
                                cq.queue.ExecuteCommandLists(&[Some(copy_list.cast()?)]);
                                cq.queue.Signal(&cq.done, seq)?;
                                Ok(())
                            })()
                        };
                        if let Err(e) = recorded {
                            fail(format_args!("card copy-queue uploads could not be sent ({e})"));
                        }
                        let transient_copies =
                            crate::shadow::CARD_STATS[1].load(Ordering::Relaxed).saturating_sub(runs_before);
                        let total_copies = transient_copies.max(emitted_copies);
                        CARD_UPLOAD_LEAN_STATS[0].fetch_add(dirty_bytes - bytes_before, Ordering::Relaxed);
                        CARD_UPLOAD_LEAN_STATS[1].fetch_add(total_copies, Ordering::Relaxed);
                        CARD_UPLOAD_LEAN_STATS[2].fetch_add(1, Ordering::Relaxed);
                        let seq = cq.seq;
                        *PENDING_COPY_WAIT.lock().unwrap_or_else(|e| e.into_inner()) = Some((cq.done.clone(), seq));
                        copy_wait = Some((cq.done.clone(), seq));
                        copy_upload = Some((cq.done.clone(), seq, copy_list_pair));
                        let mut first_access = runs.len();
                        for (r, list) in runs.iter().enumerate() {
                            let accessed = list.has_untracked_heap_reads()
                                || list.uses_any_buffer(&uploaded_raws)
                                || list.deferred().copies.iter().any(|step| match step {
                                    Step::Refresh(s, ..) | Step::GpuWrite(s, ..) => uploaded_ids.contains(&s.id()),
                                    _ => false,
                                });
                            if accessed {
                                first_access = r;
                                break;
                            }
                        }
                        if first_access > 1
                            && mirror_baseline
                                .is_some_and(|own| own.mirror_ranges().any(|(s, _)| uploaded_ids.contains(&s.id())))
                        {
                            first_access = 1;
                        }
                        wait_at_run = first_access;
                        if wait_at_run == 0 {
                            CARD_UPLOAD_LEAN_STATS[3].fetch_add(1, Ordering::Relaxed);
                        } else if wait_at_run < runs.len() {
                            CARD_UPLOAD_LEAN_STATS[4].fetch_add(1, Ordering::Relaxed);
                        } else {
                            CARD_UPLOAD_LEAN_STATS[5].fetch_add(1, Ordering::Relaxed);
                        }
                    } else {
                        let sync = match work.sync.pop() {
                            Some(list) => {
                                lists_reused += 1;
                                list
                            }
                            None => {
                                let Some(list) = self.make_prelude() else {
                                    fail(format_args!("no host list to bring host copies in the card's memory up to date"));
                                };
                                lists_made += 1;
                                list
                            }
                        };
                        let (allocator, list) = &sync;
                        // SAFETY: idle sync list and live buffers.
                        let recorded = unsafe {
                            (|| -> windows::core::Result<()> {
                                allocator.Reset()?;
                                list.Reset(allocator, None)?;
                                let from = marks.mark(list);
                                if let Some(transient) = &transient {
                                    dirty_bytes += transient.record(list);
                                }
                                for (shadow, ranges) in &dirty {
                                    let staging = if lean {
                                        let Some((staging, _, _)) = shadow.card_sync_info() else {
                                            continue;
                                        };
                                        staging
                                    } else {
                                        let Some((staging, _, _)) = shadow.card_sides() else {
                                            continue;
                                        };
                                        staging
                                    };
                                    copy_ranges(list, shadow, staging, ranges, &mut dirty_bytes);
                                }
                                marks.part(list, from, card_clock::Kind::CardUp);
                                list.Close()?;
                                self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                                Ok(())
                            })()
                        };
                        if let Err(e) = recorded {
                            fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
                        }
                        used.push((false, sync));
                        uploaded_ids.clear();
                    }
                }
                if let Some(transient) = &transient {
                    transient.note_sent(fence);
                }
                // Rehash only copies that have a `GpuWrite` in this submission;
                // defer dirty piece runs on copies without a `GpuWrite` until
                // their next `GpuWrite` (Goal 3).
                type RehashItem = (Arc<crate::shadow::Shadow>, (u64, u64, u64), Vec<crate::shadow::CardSpan>);
                let mut pre_items: Vec<RehashItem> = Vec::new();
                let mut post_items: Vec<RehashItem> = Vec::new();
                let mut runs_buf = Vec::new();
                for (shadow, ranges) in &dirty {
                    let Some(addrs) = compare_addrs(shadow) else {
                        continue;
                    };
                    fill_runs(shadow, ranges, &mut runs_buf, &mut allocs);
                    let has_write = declared.iter().any(|(s, _)| Arc::ptr_eq(s, shadow));
                    if has_write {
                        let extra = shadow.take_pending_card_rehash();
                        if !extra.is_empty() {
                            runs_buf.extend(extra);
                            crate::shadow::joined_piece_runs_in_place(&mut runs_buf);
                        }
                        if !runs_buf.is_empty() {
                            let item = (shadow.clone(), addrs, std::mem::take(&mut runs_buf));
                            if uploaded_ids.contains(&shadow.id()) {
                                post_items.push(item);
                            } else {
                                pre_items.push(item);
                            }
                        }
                    } else if !runs_buf.is_empty() {
                        CARD_UPLOAD_LEAN_STATS[6].fetch_add(
                            runs_buf.iter().map(|r| u64::from(r.pieces)).sum::<u64>(),
                            Ordering::Relaxed,
                        );
                        shadow.push_pending_card_rehash(&runs_buf);
                    }
                }
                for (shadow, _) in &declared {
                    if dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                        continue;
                    }
                    if !shadow.has_pending_card_rehash() {
                        continue;
                    }
                    let Some(addrs) = compare_addrs(shadow) else {
                        continue;
                    };
                    let extra = shadow.take_pending_card_rehash();
                    if !extra.is_empty() {
                        pre_items.push((shadow.clone(), addrs, extra));
                    }
                }
                let mut record_rehash = |items: &[RehashItem], to_common: bool, execute: bool| -> Option<(Prelude, ID3D12CommandList)> {
                    if items.is_empty() {
                        return None;
                    }
                    let sync = match work.sync.pop() {
                        Some(list) => {
                            lists_reused += 1;
                            list
                        }
                        None => {
                            let Some(list) = self.make_prelude() else {
                                fail(format_args!("no host list to hash updated host copies in the card's memory"));
                            };
                            lists_made += 1;
                            list
                        }
                    };
                    let (allocator, list) = &sync;
                    // SAFETY: idle sync list and live buffers.
                    let recorded = unsafe {
                        (|| -> windows::core::Result<ID3D12CommandList> {
                            allocator.Reset()?;
                            list.Reset(allocator, None)?;
                            let from = marks.mark(list);
                            list.SetComputeRootSignature(&work.root);
                            list.SetPipelineState(&work.pso);
                            list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                            for (shadow, (shadow_gpu, before_gpu, hashed_len), piece_runs) in items {
                                list.SetComputeRootShaderResourceView(1, *shadow_gpu);
                                list.SetComputeRootUnorderedAccessView(2, *before_gpu);
                                CARD_PASSES[0].fetch_add(piece_runs.len() as u64, Ordering::Relaxed);
                                CARD_PASSES[1].fetch_add(
                                    piece_runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(),
                                    Ordering::Relaxed,
                                );
                                CARD_UPLOAD_LEAN_STATS[7].fetch_add(1, Ordering::Relaxed);
                                for run in piece_runs {
                                    dispatch_card_compare(list, run.first, run.skew, *hashed_len as u32, run.pieces, 0, 0);
                                }
                                if to_common {
                                    list.ResourceBarrier(&[transition(
                                        &shadow.buffer,
                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                        D3D12_RESOURCE_STATE_COMMON,
                                    )]);
                                }
                            }
                            marks.part(list, from, card_clock::Kind::CardRehash);
                            list.Close()?;
                            let cmd: ID3D12CommandList = list.cast()?;
                            if execute {
                                self.queue.ExecuteCommandLists(&[Some(cmd.clone())]);
                            }
                            Ok(cmd)
                        })()
                    };
                    let cmd = match recorded {
                        Ok(cmd) => cmd,
                        Err(e) => fail(format_args!("host copy hashes in the card's memory could not be recorded ({e})")),
                    };
                    Some((sync, cmd))
                };
                if let Some((sync, _)) = record_rehash(&pre_items, false, true) {
                    used.push((false, sync));
                }
                if let Some((sync, cmd)) = record_rehash(&post_items, true, false) {
                    post_rehash = Some(cmd);
                    used.push((false, sync));
                }
            } else {
            let sync = match work.sync.pop() {
                Some(list) => {
                    lists_reused += 1;
                    list
                }
                None => {
                    let Some(list) = self.make_prelude() else {
                        fail(format_args!("no host list to bring host copies in the card's memory up to date"));
                    };
                    lists_made += 1;
                    list
                }
            };
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let from = marks.mark(list);
                    if let Some(transient) = &transient {
                        dirty_bytes += transient.record(list);
                    }
                    if card_sync_batch() {
                        // Every copy's ranges first, one barrier for all,
                        // then every hash: not a barrier (a wait for the
                        // card to drain) between one copy's hashes and the
                        // next copy's ranges.
                        let mut moved_local: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
                        let moved: &mut Vec<D3D12_RESOURCE_BARRIER> = if lean {
                            work.scratch.moved.clear();
                            &mut work.scratch.moved
                        } else {
                            &mut moved_local
                        };
                        let mut seen = (!lean).then(std::collections::HashSet::new);
                        if !lean {
                            allocs += 2; // moved_local + seen
                        }
                        for (shadow, ranges) in &dirty {
                            let (staging, has_before) = if lean {
                                let Some((staging, has_before, _)) = shadow.card_sync_info() else {
                                    continue;
                                };
                                (staging, has_before)
                            } else {
                                let Some((staging, before, _)) = shadow.card_sides() else {
                                    continue;
                                };
                                (staging, before.is_some())
                            };
                            let copied = copy_ranges(list, shadow, staging, ranges, &mut dirty_bytes) != 0;
                            let unique = match seen.as_mut() {
                                Some(seen) => seen.insert(Arc::as_ptr(shadow) as usize),
                                None => true,
                            };
                            if has_before && copied && unique {
                                if moved.capacity() == moved.len() {
                                    allocs += 1;
                                }
                                moved.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        }
                        let from = marks.part(list, from, card_clock::Kind::CardUp);
                        if !moved.is_empty() {
                            list.ResourceBarrier(moved);
                        }
                        let mut bound = false;
                        let mut runs_local = Vec::new();
                        for (shadow, ranges) in &dirty {
                            let (shadow_gpu, before_gpu, hashed_len) = if lean {
                                let Some(addrs) = shadow.card_compare_addrs() else {
                                    continue;
                                };
                                addrs
                            } else {
                                let Some((_, Some(before), size)) = shadow.card_sides() else {
                                    continue;
                                };
                                (
                                    shadow.buffer.GetGPUVirtualAddress(),
                                    before.GetGPUVirtualAddress(),
                                    shadow.card_hashed().unwrap_or(size),
                                )
                            };
                            if !bound {
                                list.SetComputeRootSignature(&work.root);
                                list.SetPipelineState(&work.pso);
                                list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                                bound = true;
                            }
                            list.SetComputeRootShaderResourceView(1, shadow_gpu);
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            let runs = if lean {
                                &mut work.scratch.runs
                            } else {
                                &mut runs_local
                            };
                            fill_runs(shadow, ranges, runs, &mut allocs);
                            CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                            CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                            for run in runs.iter() {
                                dispatch_card_compare(list, run.first, run.skew, hashed_len as u32, run.pieces, 0, 0);
                            }
                        }
                        if !moved.is_empty() {
                            for b in moved.iter_mut() {
                                // Return card shadows from NON_PIXEL_SHADER_RESOURCE to COMMON
                                // so subsequent submissions find them in COMMON as assumed.
                                let t = &mut b.Anonymous.Transition;
                                t.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                                t.StateAfter = D3D12_RESOURCE_STATE_COMMON;
                            }
                            list.ResourceBarrier(moved);
                        }
                        marks.part(list, from, card_clock::Kind::CardRehash);
                    } else {
                        let mut runs_local = Vec::new();
                        let mut moved_back = Vec::new();
                        for (shadow, ranges) in &dirty {
                            let (copied, has_before, before_gpu, shadow_gpu, hashed_len) = if lean {
                                let Some((staging, has_before, size)) = shadow.card_sync_info() else {
                                    continue;
                                };
                                let copied = copy_ranges(list, shadow, staging, ranges, &mut dirty_bytes) != 0;
                                if !has_before {
                                    continue;
                                }
                                let Some((shadow_gpu, before_gpu, hashed_len)) = shadow.card_compare_addrs() else {
                                    continue;
                                };
                                (copied, has_before, before_gpu, shadow_gpu, hashed_len.max(size.min(hashed_len)))
                            } else {
                                let Some((staging, before, size)) = shadow.card_sides() else {
                                    continue;
                                };
                                let copied = copy_ranges(list, shadow, staging, ranges, &mut dirty_bytes) != 0;
                                let Some(before) = before else {
                                    continue;
                                };
                                (
                                    copied,
                                    true,
                                    before.GetGPUVirtualAddress(),
                                    shadow.buffer.GetGPUVirtualAddress(),
                                    shadow.card_hashed().unwrap_or(size),
                                )
                            };
                            let _ = has_before;
                            if copied {
                                list.ResourceBarrier(&[transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                )]);
                                moved_back.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    D3D12_RESOURCE_STATE_COMMON,
                                ));
                            }
                            list.SetComputeRootSignature(&work.root);
                            list.SetPipelineState(&work.pso);
                            list.SetComputeRootShaderResourceView(1, shadow_gpu);
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                            let runs = if lean {
                                &mut work.scratch.runs
                            } else {
                                &mut runs_local
                            };
                            fill_runs(shadow, ranges, runs, &mut allocs);
                            CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                            CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                            for run in runs.iter() {
                                dispatch_card_compare(list, run.first, run.skew, hashed_len as u32, run.pieces, 0, 0);
                            }
                        }
                        if !moved_back.is_empty() {
                            list.ResourceBarrier(&moved_back);
                        }
                        marks.part(list, from, card_clock::Kind::CardUp);
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            if let Some(transient) = &transient {
                transient.note_sent(fence);
            }
            used.push((false, sync));
            }
        }
        crate::record_timing::add_since(Stage::SubmitCardRecord, rec_sync_started);
        drop(order);
        let mut plan = CardPlan {
            ranges: if lean {
                let v = work.scratch.take_plan_ranges();
                if v.capacity() == 0 {
                    allocs += 1;
                } else if rest {
                    reused_count += 1;
                }
                v
            } else {
                allocs += 1;
                Vec::new()
            },
            mirror_before: None,
            check: None,
            _synced: if lean {
                let mut v = work.scratch.take_plan_synced();
                if v.capacity() < dirty.len() {
                    allocs += 1;
                } else if rest && v.capacity() > 0 {
                    reused_count += 1;
                }
                if rest {
                    for (shadow, r) in dirty.drain(..) {
                        v.push(shadow);
                        if r.capacity() > 0 && return_ranges.len() < CardBeforeInputs::MAX_RANGES {
                            return_ranges.push(r);
                        }
                    }
                } else {
                    v.extend(dirty.drain(..).map(|(shadow, _)| shadow));
                }
                v
            } else {
                allocs += 1;
                dirty.drain(..).map(|(shadow, _)| shadow).collect()
            },
            _stale_upload: stale_upload,
            _ordinary_upload: ordinary_upload,
            transient_upload: transient.map(|upload| (upload, fence)),
            lists: used,
            sent_as,
            inflight: false,
            inflight_landed: 0,
            copy_upload,
            copy_wait,
            wait_at_run,
            post_rehash,
        };
        if let Some(own) = mirror_baseline {
            let mut ranges: std::collections::HashMap<u64, _> = std::collections::HashMap::new();
            for (shadow, (from, to)) in own.mirror_ranges() {
                let addrs = if lean {
                    shadow.card_compare_addrs()
                } else {
                    shadow
                        .card_sides()
                        .and_then(|(_, before, size)| {
                            before.map(|b| (
                                // SAFETY: live D3D12 buffers held by `shadow`.
                                unsafe { shadow.buffer.GetGPUVirtualAddress() },
                                unsafe { b.GetGPUVirtualAddress() },
                                shadow.card_hashed().unwrap_or(size),
                            ))
                        })
                };
                if let Some((shadow_gpu, before_gpu, hashed_len)) = addrs
                    && let Some(span) = shadow.card_span(from, to)
                {
                    ranges
                        .entry(shadow.id())
                        .or_insert_with(|| {
                            allocs += 1;
                            (shadow, shadow_gpu, before_gpu, hashed_len, Vec::new())
                        })
                        .4
                        .push(span);
                }
            }
            if !ranges.is_empty() {
                allocs += 1; // HashMap
                let sync = match work.sync.pop() {
                    Some(list) => {
                        lists_reused += 1;
                        list
                    }
                    None => {
                        let Some(list) = self.make_prelude() else {
                            fail(format_args!("no host list for hashes of forwarded title copies"));
                        };
                        lists_made += 1;
                        list
                    }
                };
                let (allocator, list) = &sync;
                // SAFETY: a free prelude and live buffers. The mirror list
                // leaves these buffers in COMMON and precedes this prelude.
                let recorded = unsafe {
                    (|| -> windows::core::Result<ID3D12CommandList> {
                        allocator.Reset()?;
                        list.Reset(allocator, None)?;
                        let from = marks.mark(list);
                        list.SetComputeRootSignature(&work.root);
                        list.SetPipelineState(&work.pso);
                        list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                        for (shadow, shadow_gpu, before_gpu, hashed_len, mut runs) in ranges.into_values() {
                            let source = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                            list.SetComputeRootShaderResourceView(1, shadow_gpu);
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            if lean {
                                crate::shadow::joined_piece_runs_in_place(&mut runs);
                            } else {
                                allocs += 1;
                                runs = crate::shadow::joined_piece_runs(runs);
                            }
                            for run in runs {
                                dispatch_card_compare(list, run.first, run.skew, hashed_len as u32, run.pieces, 0, 0);
                            }
                            list.ResourceBarrier(&[transition(&shadow.buffer, source, D3D12_RESOURCE_STATE_COMMON)]);
                        }
                        marks.part(list, from, card_clock::Kind::CardRehash);
                        list.Close()?;
                        list.cast()
                    })()
                };
                plan.mirror_before = Some(recorded.unwrap_or_else(|e| fail(format_args!("could not record hashes of forwarded title copies ({e})"))));
                plan.lists.push((false, sync));
            }
        }
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air.
        if !ahead.is_empty() {
            plan.ranges.extend(ahead);
        }
        let mut at = work.taken;
        let mut book = (flown && lean_on()).then(|| LEAN.lock().unwrap_or_else(|e| e.into_inner()));
        let every = lean::every().unwrap_or(0);
        let hot_span = lean::hot_span();
        let uncompared = crate::wcskip::left_uncompared();
        let mut plan_range = |shadow: &Arc<crate::shadow::Shadow>, from: usize, to: usize, twin: bool, allocs: &mut u64| {
            let Some(span) = shadow.card_span(from, to) else {
                return;
            };
            let left = crate::wcskip::skip_back(shadow.len, (from, to));
            if left && uncompared {
                crate::wcskip::left_planned(span.pieces, false);
                if plan.ranges.capacity() == plan.ranges.len() {
                    *allocs += 1;
                }
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    span,
                    at,
                    compared: false,
                    left: true,
                    ahead: false,
                });
                return;
            }
            let chosen = match book.as_mut() {
                Some(book) if twin => book.get_or_insert_with(Default::default).plan(
                    sent_as,
                    every,
                    hot_span,
                    shadow.id(),
                    Arc::downgrade(shadow),
                    shadow.start,
                    span.first,
                    span.pieces,
                    (span.from, span.to),
                    left,
                ),
                _ => None,
            };
            let parts = match chosen {
                Some(chosen) => chosen_parts(shadow, &span, &chosen),
                None => vec![span],
            };
            for part in parts {
                let fits = u64::from(at + part.pieces) * 4 <= work.differs.2;
                let compared = twin && fits;
                if left {
                    crate::wcskip::left_planned(part.pieces, compared);
                }
                if plan.ranges.capacity() == plan.ranges.len() {
                    *allocs += 1;
                }
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    span: part,
                    at,
                    compared,
                    left,
                    ahead: false,
                });
                if compared {
                    at += part.pieces;
                }
            }
        };
        let plan_started = crate::record_timing::start();
        if lean {
            for (shadow, mut ranges) in declared.drain(..) {
                Self::coalesce_ranges_in_place(&mut ranges);
                let twin = shadow.has_card_hashes_fast();
                for &(from, to) in &ranges {
                    plan_range(&shadow, from, to, twin, &mut allocs);
                }
                if rest && ranges.capacity() > 0 && return_ranges.len() < CardBeforeInputs::MAX_RANGES {
                    return_ranges.push(ranges);
                }
            }
        } else {
            for (shadow, ranges) in &declared {
                let mut sorted = ranges.clone();
                sorted.sort_unstable();
                let mut spans: Vec<(usize, usize)> = Vec::new();
                allocs += 2; // sorted + spans
                for (from, to) in sorted {
                    match spans.last_mut() {
                        Some(last) if from <= last.1 => last.1 = last.1.max(to),
                        _ => spans.push((from, to)),
                    }
                }
                let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
                for (from, to) in spans {
                    plan_range(shadow, from, to, twin, &mut allocs);
                }
            }
        }
        drop(book);
        crate::record_timing::add_since(Stage::SubmitCardPlan, plan_started);
        work.taken = at;
        let has_post_compare = plan.ranges.iter().any(|r| r.compared && !r.ahead);
        let has_inflight_fetch = flown
            && work.inflight.is_some()
            && plan.ranges.iter().any(|r| r.compared && !r.left);
        if has_post_compare || has_inflight_fetch {
            let _rec_check = Scope::begin(Stage::SubmitCardRecord);
            let check = match work.check.pop() {
                Some(list) => {
                    lists_reused += 1;
                    list
                }
                None => {
                    let Some(list) = self.make_prelude() else {
                        fail(format_args!("no host list for the compare of host copies in the card's memory"));
                    };
                    lists_made += 1;
                    list
                }
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let from = marks.mark(list);
                    if has_post_compare {
                        // What the submission's shaders wrote, first.
                        list.ResourceBarrier(&[global_uav_barrier()]);
                        list.SetComputeRootSignature(&work.root);
                        list.SetPipelineState(&work.pso);
                        list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                        for r in plan.ranges.iter().filter(|r| r.compared && !r.ahead) {
                            let (shadow_gpu, before_gpu, hashed_len) = if lean {
                                let Some(addrs) = r.shadow.card_compare_addrs() else {
                                    continue;
                                };
                                addrs
                            } else {
                                let Some((_, Some(before), size)) = r.shadow.card_sides() else {
                                    continue;
                                };
                                (
                                    r.shadow.buffer.GetGPUVirtualAddress(),
                                    before.GetGPUVirtualAddress(),
                                    r.shadow.card_hashed().unwrap_or(size),
                                )
                            };
                            list.SetComputeRootShaderResourceView(1, shadow_gpu);
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            dispatch_card_compare(
                                list,
                                r.span.first,
                                r.span.skew,
                                hashed_len as u32,
                                r.span.pieces,
                                r.at * 4,
                                if flown { 2 } else { 1 },
                            );
                            CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let from = marks.part(list, from, card_clock::Kind::CardCompare);
                    // The fetch inside the flight (`inflight_fetch`): behind
                    // every compare of the list, the pieces they flagged go
                    // to slots in the PC's memory.
                    if flown && let Some(inflight) = &work.inflight {
                        list.ResourceBarrier(&[global_uav_barrier()]);
                        list.SetComputeRootSignature(&inflight.root);
                        list.SetPipelineState(&inflight.pso);
                        list.SetComputeRootUnorderedAccessView(2, work.differs.0.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(3, inflight.table.0.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(4, inflight.fetched.0.GetGPUVirtualAddress());
                        let mut every = true;
                        // Ranges left on the card (`crate::wcskip`): compared
                        // (their hashes stay current), not fetched.
                        for r in plan.ranges.iter().filter(|r| r.compared && !r.left) {
                            let (shadow_gpu, size) = if lean {
                                let Some(info) = r.shadow.card_fetch_info() else {
                                    every = false;
                                    continue;
                                };
                                info
                            } else {
                                let Some((_, Some(_), size)) = r.shadow.card_sides() else {
                                    every = false;
                                    continue;
                                };
                                (r.shadow.buffer.GetGPUVirtualAddress(), size)
                            };
                            let groups = r.span.pieces.clamp(1, 65535);
                            let constants =
                                [r.span.first, r.span.skew, size as u32, r.span.pieces, r.at * 4, inflight.landed, inflight.fetched.2, groups];
                            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                            list.SetComputeRootShaderResourceView(1, shadow_gpu);
                            list.Dispatch(groups, 1, 1);
                        }
                        plan.inflight = every;
                        plan.inflight_landed = inflight.landed;
                        marks.part(list, from, card_clock::Kind::CardFetchInflight);
                    }
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        add_card_setup(CardSetupStat::CardAllocs, allocs);
        add_card_setup(CardSetupStat::CardListsReused, lists_reused);
        add_card_setup(CardSetupStat::CardListsMade, lists_made);
        add_card_setup(CardSetupStat::CardDirtyBytes, dirty_bytes);
        work.out += 1;
        if rest {
            let mut inputs = CARD_INPUTS.lock().unwrap_or_else(|e| e.into_inner());
            for r in return_ranges {
                inputs.give_range_vec(r);
            }
            if inputs.declared.capacity() < declared.capacity() {
                declared.clear();
                inputs.declared = declared;
            }
            if inputs.dirty.capacity() < dirty.capacity() {
                dirty.clear();
                inputs.dirty = dirty;
            }
            add_prep_rest(PrepRestStat::ReusedAllocs, reused_count);
        }
        Some(plan)
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, mut plan: CardPlan) {
        if let Some((_, fence)) = &plan.transient_upload {
            // SAFETY: the queue signals this fence after the sync list ran.
            if unsafe { self.fence.GetCompletedValue() } < *fence {
                fail(format_args!("transient card uploads did not reach their submission fence"));
            }
        }
        if let Some((fence, seq, _)) = &plan.copy_upload {
            // SAFETY: the direct queue waited on `(fence, seq)` before signaling `self.fence`.
            if unsafe { fence.GetCompletedValue() } < *seq {
                fail(format_args!("copy-queue card uploads did not reach their copy fence"));
            }
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        if let Some((_, _, copy_list)) = plan.copy_upload.take()
            && let Some(cq) = work.copy_queue.as_mut()
        {
            cq.give_list(copy_list);
        }
        for (check, list) in plan.lists.drain(..) {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        if crate::shadow::card_setup_lean() {
            work.scratch.give_plan(plan.ranges, plan._synced, plan.lists);
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }

    fn record_direct_fences(&self, runs: &[&HostList], fence: u64) {
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for list in runs {
            if list.has_untracked_heap_reads() {
                work.last_heap_fence = work.last_heap_fence.max(fence);
            }
            let buffers = list.buffers.lock().unwrap_or_else(|e| e.into_inner());
            for key in buffers.copy_keys() {
                work.last_buffer_fence.insert(key, fence);
            }
            let deferred = list.deferred();
            for s in &deferred.copies {
                if let Step::Refresh(shadow, ..) | Step::GpuWrite(shadow, ..) = s {
                    work.last_buffer_fence.insert(shadow.buffer.as_raw() as usize, fence);
                }
            }
        }
        if work.last_buffer_fence.len() > 4096 {
            // SAFETY: plain fence query.
            let completed = unsafe { self.fence.GetCompletedValue() };
            work.last_buffer_fence.retain(|_, f| *f > completed);
        }
    }

}

struct SendRelayFetch(RelayFetch);
// SAFETY: protected by `MATERIALIZE_FETCH` mutex; used by one thread at a time.
unsafe impl Send for SendRelayFetch {}

static MATERIALIZE_FETCH: Mutex<Option<SendRelayFetch>> = Mutex::new(None);

/// Fetches deferred GPU card-buffer pieces for `crate::copyback::materialize_range`
/// on a dedicated command list (never taking `RelayFetch` or `Host::submitted`).
pub(crate) fn fetch_deferred_card_pieces(
    pieces: &[crate::copyback::DeferredPiece],
) -> Option<(Vec<Vec<u8>>, u64)> {
    let host = host()?;
    host.fetch_card_pieces_now(pieces)
}

impl Host {
    fn fetch_card_pieces_now(
        &self,
        pieces: &[crate::copyback::DeferredPiece],
    ) -> Option<(Vec<Vec<u8>>, u64)> {
        if pieces.is_empty() {
            return Some((Vec::new(), *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner())));
        }
        let mut total = 0u64;
        for p in pieces {
            total += (p.hi - p.lo) as u64;
        }
        let mut guard = MATERIALIZE_FETCH.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = self.make_relay_fetch(false).map(SendRelayFetch);
        }
        let f = &mut guard.as_mut()?.0;
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(4 << 20);
            f.buffer = self
                .shared_buffer(size)
                .map(|(buffer, data)| (buffer, data as usize, size));
        }
        let (buffer, data, _) = f.buffer.clone()?;
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        // SAFETY: dedicated `MATERIALIZE_FETCH` allocator/list/fence/event,
        // live shared buffer, and deferred `Arc<Shadow>` buffers kept alive by caller.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                let mut marks = card_clock::Marks::default();
                let from = marks.mark(&list);
                let mut offset = 0u64;
                for p in pieces {
                    let bytes = (p.hi - p.lo) as u64;
                    list.CopyBufferRegion(&buffer, offset, &p.shadow.buffer, p.lo as u64, bytes);
                    offset += bytes;
                }
                marks.part(&list, from, card_clock::Kind::Fetch);
                marks.resolve_into(&list);
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((copy_done, copy_seq)) =
                    PENDING_COPY_WAIT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().cloned()
                {
                    self.queue.Wait(&copy_done, copy_seq)?;
                }
                RELAY_FETCH_PENDING.store(true, Ordering::Release);
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent_marked(marks.take_pairs(), None);
                self.queue.Signal(&fence, sent)?;
                fence.SetEventOnCompletion(sent, event)?;
                WaitForSingleObject(event, INFINITE);
                Ok(after)
            })()
        };
        let after = ran.ok()?;
        let mut out = Vec::with_capacity(pieces.len());
        let mut offset = 0usize;
        for p in pieces {
            let n = p.hi - p.lo;
            // SAFETY: `data + offset..data + offset + n` was written by CopyBufferRegion
            // above and waited on by `fence`/`event`.
            let slice = unsafe { std::slice::from_raw_parts((data + offset) as *const u8, n) };
            out.push(slice.to_vec());
            offset += n;
        }
        Some((out, after))
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self, copy: bool) -> Option<RelayFetch> {
        let (list, copy) = match copy.then(|| RelayCopyQueue::new(&self.device)) {
            Some(Ok((list, queue))) => (list, Some(queue)),
            Some(Err(e)) => {
                tracing::warn!(error = %e, "no relay copy queue (VICTORY_RELAY_COPY=1); using the direct queue");
                (self.make_prelude()?, None)
            }
            None => (self.make_prelude()?, None),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                copy,
                fence,
                event,
                sent: 0,
                buffer: None,
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up.
    ///
    /// With [`inflight_fetch`] the pieces are first looked for where the
    /// flights' own compare lists put them ([`Host::relay_card_inflight`]);
    /// only a landing that cannot take them from there fetches, as here.
    fn relay_card_back(
        &self,
        plans: &[&CardPlan],
        fetch: &mut Option<RelayFetch>,
        owners: &crate::writeback::Owners,
    ) {
        let _pages = crate::pages::Work::CopyBack.measure_units(plans.iter().map(|plan| plan.ranges.len() as u64).sum());
        if inflight_fetch() {
            let landed = self.relay_card_inflight(plans, owners);
            inflight_tickets_landed(plans);
            if landed {
                return;
            }
        }
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        let mut found: Vec<(u64, u32, u64)> = Vec::new();
        let record_found = lean_on();
        if let Some((differs, dwords)) = differs {
            // SAFETY: the mapping of the results. The compares of these
            // plans have run, and their dwords are given to no other plan
            // before these are done with (`card_done`).
            let differs = unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) };
            let mut seen = std::collections::HashSet::new();
            for plan in plans {
                for r in plan.ranges.iter().filter(|r| r.left) {
                    left_on_card(r, differs);
                    if record_found && r.compared {
                        for p in 0..r.span.pieces {
                            if differs.get((r.at + p) as usize).is_some_and(|&d| d != 0) {
                                found.push((r.shadow.id(), r.span.first + p, plan.sent_as));
                                if r.ahead {
                                    lean::LEAN_STATS[lean::lean_stat::AHEAD_FOUND].fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                }
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .filter(|r| !r.left)
                    .flat_map(|r| {
                        (0..r.span.pieces).map(move |p| {
                            let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| d != 0);
                            (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, flagged)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in plan.ranges.iter().filter(|r| !r.left) {
                    if record_found && r.compared {
                        for p in 0..r.span.pieces {
                            if differs.get((r.at + p) as usize).is_some_and(|&d| d != 0) {
                                found.push((r.shadow.id(), r.span.first + p, plan.sent_as));
                                if r.ahead {
                                    lean::LEAN_STATS[lean::lean_stat::AHEAD_FOUND].fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    let mut diff_count = 0u64;
                    for p in 0..r.span.pieces {
                        if !fetched.contains(&(copy, r.span.first + p)) {
                            continue;
                        }
                        diff_count += 1;
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && seen.insert((copy, lo, hi)) {
                            crate::copyback::note_gpu_reuse(&r.shadow, r.shadow.start as usize + lo, hi - lo);
                            if crate::copyback::try_defer_card_piece(&r.shadow, lo, hi) {
                                continue;
                            }
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::copyback::stat_pieces_checked(&r.shadow, u64::from(r.span.pieces), diff_count);
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        record_lean_found(&found);
        if pieces.is_empty() {
            if inflight_fetch() {
                // The next merge may be of a flight in the air now, with
                // bytes from when it ran: only sends up to these plans' are
                // older than it.
                if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
                    crate::shadow::relay_fetched(last);
                }
                return;
            }
            // Nothing to fetch: every send so far is older than the next fetch.
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
            return;
        }
        if inflight_fetch() {
            INFLIGHT_STATS[3].fetch_add(1, Ordering::Relaxed);
        }
        if fetch.is_none() {
            *fetch = self.make_relay_fetch(relay_copy());
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let waiting = std::time::Instant::now();
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                let mut marks = card_clock::Marks::default();
                let from = if f.copy.is_none() { marks.mark(&list) } else { None };
                for (shadow, lo, hi, at) in &pieces {
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                if f.copy.is_none() {
                    marks.part(&list, from, card_clock::Kind::Fetch);
                    marks.resolve_into(&list);
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((copy_done, copy_seq)) =
                    PENDING_COPY_WAIT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().cloned()
                {
                    self.queue.Wait(&copy_done, copy_seq)?;
                }
                RELAY_FETCH_PENDING.store(true, Ordering::Release);
                if let Some(copy) = &f.copy {
                    copy.submit(&self.queue, &lists, &fence, sent)?;
                    let after = *order;
                    drop(order);
                    fence.SetEventOnCompletion(sent, event)?;
                    if WaitForSingleObject(event, INFINITE) != windows::Win32::Foundation::WAIT_OBJECT_0 {
                        return Err(windows::core::Error::from_thread());
                    }
                    self.device.GetDeviceRemovedReason()?;
                    RELAY_COPY_FETCHES.fetch_add(1, Ordering::Relaxed);
                    return Ok(after);
                }
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent_marked(marks.take_pairs(), None);
                self.queue.Signal(&fence, sent)?;
                fence.SetEventOnCompletion(sent, event)?;
                WaitForSingleObject(event, INFINITE);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        // This fetch may bring bytes of flights in the air now: their own
        // slots are older than what it puts in the CPU's side there
        // (`relay_card_inflight`). Sends up to `after` are numbered, and the
        // submission numbered `after` may not have its lists on the queue
        // yet; every one before it has (the submission lock).
        if inflight_fetch()
            && after > 1
            && let Some(inflight) = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|w| w.inflight.as_mut())
        {
            inflight.brought.extend(pieces.iter().map(|(shadow, lo, hi, _)| (shadow.clone(), *lo, *hi, after - 1)));
        }
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        // The mapping of the fetched bytes, `total` of them; the copy into
        // it has run, and nothing writes it before the next fetch.
        let pieces: Vec<RelayPiece> =
            pieces.into_iter().map(|(shadow, lo, hi, at)| (shadow, lo, hi, data + at as usize, after)).collect();
        let written = merge_relay_pieces(&pieces, true, owners);
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        // Sends up to `after` are of no use to any later merge; with the
        // fetch inside flights only those up to these plans' are
        // (`fallback_fetched_mark`).
        let landed = plans.iter().map(|p| p.sent_as).max();
        crate::shadow::relay_fetched(fallback_fetched_mark(inflight_fetch(), after, landed));
    }

    /// [`Host::relay_card_back`] with [`inflight_fetch`]: the pieces these
    /// plans' compares flagged are taken from the slots their own compare
    /// lists copied them to ([`CARD_FETCH`]) and merged, plan by plan in the
    /// line's order, with no list or wait of ours. `false` (nothing merged)
    /// if any plan cannot land so; the caller then lands them all the old
    /// way, as without the switch.
    ///
    /// The merge's "fetched after" (`Shadow::card_merge_relay`) is the
    /// plan's own `sent_as`. `QUEUE_ORDER` is raised only in
    /// `Host::card_before`, under the submission lock, and that lock is held
    /// until the submission's lists and its compare's list are on the queue
    /// behind its sync list: so when the compare's list ran, the card had
    /// received exactly the sends 1..=`sent_as` of title bytes and no later
    /// one, which is what the merge's skip of later sends asks. (The old
    /// fetch, by contrast, ran whenever it reached the queue, and took the
    /// count at its own ExecuteCommandLists.)
    ///
    /// When a landing goes the old way instead, all of it does: a fetch the
    /// old way brings the card's bytes as they are now, newer than the slots
    /// of plans in the air then, and merging an older slot after it would
    /// put a flight's bytes back over a later flight's. For the same reason
    /// the bytes such a fetch brought (`CardInflight::brought`) are left
    /// out of the slots of flights whose lists were on the queue ahead of
    /// it: the CPU's side holds what the card held after them there. The
    /// rest of their slots is merged, newer than anything merged there
    /// before. (Left out whole, a flight sent before such a fetch would have
    /// had to land the old way, its fetch taking a later count still: one
    /// overflow kept every landing on the old way while flights were in
    /// the air.) Plans land in the line's order, each plan's slot as it was
    /// right behind its own lists, so every merge here is of bytes at least
    /// as new as the CPU's side holds.
    ///
    /// shortcut: all or nothing per landing, and a plan whose pieces overflow
    /// the slots lands the old way for all its pieces, not only the ones
    /// left out.
    fn relay_card_inflight(
        &self,
        plans: &[&CardPlan],
        owners: &crate::writeback::Owners,
    ) -> bool {
        use std::sync::Arc;
        type Piece = (Arc<crate::shadow::Shadow>, usize, usize, usize, u64);
        let mut pieces: Vec<Piece> = Vec::new();
        let mut found: Vec<(u64, u32, u64)> = Vec::new();
        let record_found = lean_on();
        {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let Some(work) = work.as_ref() else {
                return false;
            };
            let Some(inflight) = &work.inflight else {
                return false;
            };
            let dwords = (work.differs.2 / 4) as usize;
            // SAFETY: the mappings of the results and the tickets. The
            // compares and fetches of these plans have run, and their dwords
            // are given to no other plan before these are done with
            // (`card_done`).
            let (differs, table) = unsafe {
                (
                    std::slice::from_raw_parts(work.differs.1 as *const u32, dwords),
                    std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords),
                )
            };
            let slots = inflight.fetched.2;
            let pages = card_fetch_pages();
            for plan in plans {
                if plan.ranges.is_empty() {
                    continue;
                }
                if !lands_in_flight(plan.inflight, plan.ranges.iter().map(|r| (r.compared, r.left))) {
                    return false;
                }
                // Pieces (copy, number) the compare flagged, with their ticket.
                let mut tickets: std::collections::HashMap<(usize, u32), u32> = std::collections::HashMap::new();
                // With `card_fetch_pages`: every (ticket, mask of pages) a piece got.
                let mut masks: std::collections::HashMap<(usize, u32), Vec<(u32, u32)>> = std::collections::HashMap::new();
                let mut flags: Vec<(usize, u32, bool)> = Vec::new();
                for r in &plan.ranges {
                    if r.left {
                        // Not fetched in the flight (no ticket): nothing lands.
                        left_on_card(r, differs);
                        if record_found && r.compared {
                            for p in 0..r.span.pieces {
                                if differs.get((r.at + p) as usize).is_some_and(|&d| d != 0) {
                                    found.push((r.shadow.id(), r.span.first + p, plan.sent_as));
                                    if r.ahead {
                                        lean::LEAN_STATS[lean::lean_stat::AHEAD_FOUND].fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let at = (r.at + p) as usize;
                        let (Some(&flag), Some(&entry)) = (differs.get(at), table.get(at)) else {
                            return false;
                        };
                        if flag != 0 {
                            if entry == INFLIGHT_NONE {
                                return false;
                            }
                            if !inflight_gets_slot(entry, plan.inflight_landed, slots) {
                                INFLIGHT_STATS[2].fetch_add(1, Ordering::Relaxed);
                                return false;
                            }
                            tickets.insert((copy, r.span.first + p), entry);
                            if pages {
                                masks.entry((copy, r.span.first + p)).or_default().push((entry, flag));
                            }
                            if record_found && r.compared {
                                found.push((r.shadow.id(), r.span.first + p, plan.sent_as));
                                if r.ahead {
                                    lean::LEAN_STATS[lean::lean_stat::AHEAD_FOUND].fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                        flags.push((copy, r.span.first + p, flag != 0));
                    }
                }
                let fetched = flagged_pieces(&flags);
                let mut seen = std::collections::HashSet::new();
                for r in plan.ranges.iter().filter(|r| !r.left) {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let piece = r.span.first + p;
                        if !fetched.contains(&(copy, piece)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo >= hi || !seen.insert((copy, lo, hi)) {
                            continue;
                        }
                        let from = inflight_piece_from(&r.span, p);
                        let Some(&k) = tickets.get(&(copy, piece)) else {
                            return false;
                        };
                        if lo < from || (hi - from) as u64 > INFLIGHT_SLOT {
                            return false;
                        }
                        // The runs to merge, each with the ticket of its slot:
                        // the whole piece, or with `card_fetch_pages` the
                        // pages that changed (the rest of the slot is not
                        // written).
                        let runs = match masks.get(&(copy, piece)) {
                            Some(flagged) if pages => inflight_page_runs(lo, hi, from, flagged),
                            _ => vec![(lo, hi, k)],
                        };
                        for (lo, hi, k) in runs {
                            let slot = inflight.fetched.1 + (k % slots) as usize * INFLIGHT_SLOT as usize;
                            // Bytes a fetch the old way brought after this flight ran.
                            let newer: Vec<(usize, usize)> = inflight
                                .brought
                                .iter()
                                .filter(|b| b.3 >= plan.sent_as && Arc::ptr_eq(&b.0, &r.shadow) && b.1 < hi && b.2 > lo)
                                .map(|b| (b.1, b.2))
                                .collect();
                            for (a, b) in crate::shadow::outside(lo, hi, newer) {
                                pieces.push((r.shadow.clone(), a, b, slot + (a - from), plan.sent_as));
                            }
                        }
                    }
                }
            }
        }
        // Outside the lock: no slot of these plans is written over before
        // their tickets are landed (`inflight_tickets_landed`, after this).
        // Inside the mapping of the slots (checked above); the copy into it
        // ran in the plan's flight, which the card has run.
        let written = merge_relay_pieces(&pieces, walls_trace(), owners);
        let bytes: u64 = pieces.iter().map(|p| (p.2 - p.1) as u64).sum();
        for plan in plans {
            for r in plan.ranges.iter().filter(|r| r.compared) {
                crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
            }
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        INFLIGHT_STATS[0].fetch_add(pieces.len() as u64, Ordering::Relaxed);
        INFLIGHT_STATS[1].fetch_add(bytes, Ordering::Relaxed);
        // The next merge is of a later plan, or a fetch the old way sent now.
        if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
            crate::shadow::relay_fetched(last);
        }
        record_lean_found(&found);
        true
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    /// With [`publish_each_on`], a leading flight that guards no title bytes
    /// is told before a later flight in this landing is copied back. A write
    /// moves with it only when that later copy does not cover the write.
    /// The later flight's signal still waits for its own bytes.
    fn relay_land(&self, mut items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        let mut copying = landing;
        if publish_each_on() {
            // SAFETY: a plain query. A removed device stays on the one path, which reports it.
            let device_ok = unsafe { self.device.GetDeviceRemovedReason() }.is_ok();
            if device_ok {
                loop {
                    let cut = landing_publish_cut(&items);
                    if cut == 0 || cut >= items.len() {
                        break;
                    }
                    let head = items.drain(..cut).collect();
                    self.publish_reached(head);
                    copying = std::time::Instant::now();
                }
            }
        }
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let owners = writeback_owners(flights.iter().copied());
                let mut plans = Vec::new();
                for flight in &flights {
                    if let Some(plan) = &flight.card {
                        if let Some(own) = flight.own.as_ref().filter(|own| own.has_mirror_baseline()) {
                            if !plans.is_empty() {
                                self.relay_card_back(&plans, fetch, &owners);
                                plans.clear();
                            }
                            own.land_mirror_baseline(plan.sent_as);
                        }
                        plans.push(plan);
                    }
                }
                self.relay_card_back(&plans, fetch, &owners);
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                relay_hand_back(&back, &owners);
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        let mut last = 0;
        let mut landed = Vec::new();
        for item in items {
            match item {
                Late::Run(flight) => {
                    last = flight.number;
                    flight.publish_paged_writes();
                    for &i in &flight.order {
                        read_backs(flight.lists[i].host());
                    }
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    if let Some(own) = flight.own {
                        own.landed();
                    }
                    landed.push((flight.lists, flight.order));
                }
                Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
            }
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            bury_aside(last);
        }
        self.log_messages();
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                landing,
                landing_back,
                ..
            } = &mut *line;
            kept.extend(landed);
            in_hand.clear();
            landing.clear();
            landing_back.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                    ranges.extend(flight.placed.iter().map(|w| w.range));
                }
            }
            join_ranges(written, ranges);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
    }

    /// Publishes a prefix of a landing: read-backs, writes, and signals, in
    /// order, before the rest of the landing is copied back. The caller has
    /// already kept every flight that guards title bytes out of `items`.
    fn publish_reached(&self, items: Vec<Late>) {
        let mut signals = 0u64;
        let mut flights = 0u64;
        let mut last = 0u64;
        let mut landed = Vec::new();
        let mut writes = Vec::new();
        for item in items {
            match item {
                Late::Run(flight) => {
                    flights += 1;
                    last = flight.number;
                    flight.publish_paged_writes();
                    for &i in &flight.order {
                        read_backs(flight.lists[i].host());
                    }
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    if let Some(own) = flight.own {
                        own.landed();
                    }
                    landed.push((flight.lists, flight.order));
                }
                Late::Write(at, what, bytes) => {
                    writes.push((at, what, bytes));
                    what.write(at as *mut u8, bytes);
                }
                Late::Signal(fence, value) => {
                    signals += 1;
                    crate::fence::set(fence as crate::object::This, value);
                }
            }
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            bury_aside(last);
        }
        RELAY_STATS[1].fetch_add(flights, Ordering::Relaxed);
        EARLY_FENCES.fetch_add(signals, Ordering::Relaxed);
        if !landed.is_empty() || !writes.is_empty() {
            let mut line = line();
            line.landed.extend(landed);
            for write in writes {
                if let Some(i) = line.in_hand.iter().position(|held| same_write(held, &write)) {
                    line.in_hand.swap_remove(i);
                }
            }
        }
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
        owners: &crate::writeback::Owners,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let _pages = crate::pages::Work::CopyBack.measure_units(plan.ranges.len() as u64);
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        for (i, r) in plan.ranges.iter().enumerate() {
            if r.left {
                left_on_card(r, differs);
                continue;
            }
            let mut diff_count = 0u64;
            for p in 0..r.span.pieces {
                if r.compared && differs[(r.at + p) as usize] == 0 {
                    continue;
                }
                diff_count += 1;
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    crate::copyback::note_gpu_reuse(&r.shadow, r.shadow.start as usize + lo, hi - lo);
                    if crate::copyback::try_defer_card_piece(&r.shadow, lo, hi) {
                        continue;
                    }
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::copyback::stat_pieces_checked(&r.shadow, u64::from(r.span.pieces), diff_count);
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let mut marks = card_clock::Marks::default();
                    let from = marks.mark(list);
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    marks.part(list, from, card_clock::Kind::Fetch);
                    marks.resolve_into(list);
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent_marked(marks.take_pairs(), None);
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    self.fence.SetEventOnCompletion(*submitted, self.event)?;
                    let was_working = working(false);
                    WaitForSingleObject(self.event, INFINITE);
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        let owners = owners.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title, &owners);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title, owners);
                    crate::copyback::stat_fetched_merged(&plan.ranges[i].shadow, (hi - lo) as u64, merged as u64);
                    crate::copyback::probe_copied_back(
                        &plan.ranges[i].shadow,
                        plan.ranges[i].shadow.start as usize + lo,
                        hi - lo,
                    );
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        self.execute_ring(runs, None);
    }

    pub(crate) fn execute_ring(&self, runs: &[&HostList], ring: Option<crate::queue::Ring>) {
        self.execute_ring_mapped(runs, ring, &crate::pages::Snapshot::default());
    }

    pub(crate) fn execute_ring_mapped(
        &self,
        runs: &[&HostList],
        ring: Option<crate::queue::Ring>,
        pages: &crate::pages::Snapshot,
    ) {
        // Behind what the title's queues were given before it.
        crate::queue::before_sync();
        if crate::pages::enabled() && runs.iter().any(|l| l.memory_path().paged()) {
            self.execute_page_runs(runs, &[], ring, pages);
        } else {
            let _ = self.submit(runs, &[], false, ring, pages);
        }
    }

    fn execute_page_runs(
        &self,
        runs: &[&HostList],
        parts: &[usize],
        ring: Option<crate::queue::Ring>,
        pages: &crate::pages::Snapshot,
    ) {
        let mut start = 0;
        let mut paged = runs.first().is_some_and(|l| l.memory_path().paged());
        let mut wrote = false;
        for (i, list) in runs.iter().enumerate() {
            let path = list.memory_path();
            if i > start && (path.paged() != paged || parts.contains(&i) || (wrote && list.has_page_consumers())) {
                let _ = self.submit(&runs[start..i], &[], false, ring, pages);
                start = i;
                wrote = false;
                paged = path.paged();
            }
            wrote |= path == MemoryPath::PagedWrite;
        }
        if start < runs.len() {
            let _ = self.submit(&runs[start..], &[], false, ring, pages);
        }
    }

    fn needs_page_split(runs: &[&HostList]) -> bool {
        let Some(first) = runs.first() else { return false };
        let paged = first.memory_path().paged();
        let mut wrote = false;
        for list in runs {
            let path = list.memory_path();
            if path.paged() != paged || (wrote && list.has_page_consumers()) {
                return true;
            }
            wrote |= path == MemoryPath::PagedWrite;
        }
        false
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    /// With submissions prepared together ([`joins`]), another part begins
    /// at each index of `order` in `parts`.
    pub(crate) fn execute_ring_parts(
        &self,
        mut lists: Vec<crate::list::Detached>,
        mut order: Vec<usize>,
        parts: &[usize],
        ring: Option<crate::queue::Ring>,
        pages: &crate::pages::Snapshot,
    ) {
        // Textures uploaded ahead (`crate::heap_worker`): their lists run
        // before the title's, in the first part.
        let ahead = crate::heap_worker::take_ready();
        let shifted: Vec<usize>;
        let parts = if ahead.is_empty() {
            parts
        } else {
            let first = lists.len();
            order.splice(0..0, first..first + ahead.len());
            shifted = parts.iter().map(|&at| at + ahead.len()).collect();
            lists.extend(ahead.into_iter().map(crate::list::Detached::ours));
            &shifted
        };
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        late_threads();
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            if crate::pages::enabled()
                && runs.iter().any(|l| l.memory_path().paged())
                && Self::needs_page_split(&runs)
            {
                self.execute_page_runs(&runs, parts, ring, pages);
                crate::list::recycle(lists, &order);
                return;
            }
            self.submit(&runs, parts, true, ring, pages)
        };
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let told = !sent.writes.is_empty();
        let most = {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back.iter().flat_map(|(_, ranges)| ranges.iter().copied()).chain(sent.placed.iter().map(|w| w.range)),
            );
            *flying += order.len();
            *target = *submitted;
            items.push(Late::Run(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                placed: sent.placed,
                paged_writes: sent.paged_writes,
                own: sent.own,
                extra_preludes: sent.extra_preludes,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            *flying >= late_most()
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        let (recycle_inline, wake_helper) = {
            let mut l = line();
            let pending = l.landed.len();
            recycle_inline_decision(relay(), async_recycle_on(), pending, &mut l.poke)
        };
        if wake_helper {
            LINE_MOVED.notify_one();
        }
        if recycle_inline {
            land();
        }
    }

    #[cfg(test)]
    fn execute_parts(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        self.execute_ring_parts(lists, order, parts, None, &crate::pages::Snapshot::default());
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], &[], true, None, &crate::pages::Snapshot::default()) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back.iter().flat_map(|(_, ranges)| ranges.iter().copied()).chain(sent.placed.iter().map(|w| w.range)),
            );
            *flying += 1;
            *target = *submitted;
            items.push(Late::Run(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                placed: sent.placed,
                paged_writes: sent.paged_writes,
                own: sent.own,
                extra_preludes: sent.extra_preludes,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// The settle for title memory changed under shader writes (`stale`,
    /// from [`stale_under_flights`]), then `ask` (the write-watch asking
    /// made again: the copy-back wrote title memory). With
    /// [`stale_precise`] it waits only until the flights that may write
    /// `stale` have landed. If the next scan finds another conflict,
    /// `VICTORY_STALE_PRECISE_RETRY=1` allows two further precise attempts
    /// before settling every flight.
    fn settle_stale(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        stale: Vec<(usize, usize)>,
        ask: impl Fn(),
        lean_plan: Option<&refresh_plan::LeanPlan>,
    ) {
        if !stale_precise() {
            self.settle(submitted, WHY_STALE);
            ask();
            return;
        }
        let (need, flights) = {
            let line = line();
            let backs: Vec<Vec<(usize, usize)>> = line
                .line
                .iter()
                .filter_map(|l| match l {
                    Late::Run(f) => Some(f.back.iter().flat_map(|(_, r)| r.iter().copied()).collect()),
                    _ => None,
                })
                .collect();
            (flights_to_land(backs.iter().map(|b| b.as_slice()), &stale), backs.len())
        };
        STALE_STATS[8].fetch_add(1, Ordering::Relaxed);
        STALE_STATS[9].fetch_add(flights as u64, Ordering::Relaxed);
        STALE_STATS[10].fetch_add(need as u64, Ordering::Relaxed);
        let attempts = if stale_precise_retry() { 3 } else { 1 };
        if !recheck_stale(stale, attempts, |ranges| {
            relay_wait(WHY_STALE, |line| clear_of(&line.written, ranges));
            ask();
        }, || match lean_plan {
            Some(lp) => stale_under_flights_with_source(runs, false, None, StalePlan::Lean(lp)),
            None => stale_under_flights(runs, false, None, None),
        }) {
            STALE_STATS[11].fetch_add(1, Ordering::Relaxed);
            self.settle(submitted, WHY_STALE);
            ask();
        }
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    /// Flushes non-`left` uncompared cold pieces matching `filter` / `shadow_id`
    /// (or all of them when both are `None`) into title memory before a CPU
    /// readback, settle, or buffer release.
    fn flush_cold(
        &self,
        submitted: &mut u64,
        filter: Option<&[(usize, usize)]>,
        shadow_id: Option<u64>,
    ) {
        if !lean_on() {
            return;
        }
        let has = {
            let lean = LEAN.lock().unwrap_or_else(|e| e.into_inner());
            let Some(lean) = lean.as_ref() else {
                return;
            };
            match (shadow_id, filter) {
                (Some(id), _) => lean.has_cold_for(id),
                (None, Some(ranges)) => ranges.iter().any(|&(a, b)| lean.cold_overlaps(a, b)),
                (None, None) => lean.has_non_left_cold(),
            }
        };
        if !has {
            return;
        }
        if relay() {
            relay_wait(WHY_READ, |line| line.line.is_empty() && !line.settling);
        }
        let extracted = {
            let mut lean = LEAN.lock().unwrap_or_else(|e| e.into_inner());
            let Some(lean) = lean.as_mut() else {
                return;
            };
            lean.take_cold(filter, shadow_id)
        };
        if extracted.is_empty() {
            return;
        }
        let sent_as = STARTED.load(Ordering::Relaxed).max(1);
        let after = *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
        let mut flat: Vec<(std::sync::Arc<crate::shadow::Shadow>, crate::shadow::CardSpan)> = Vec::new();
        for (shadow, spans) in extracted {
            for span in spans {
                flat.push((shadow.clone(), span));
            }
        }
        let mut found: Vec<(u64, u32, u64)> = Vec::new();
        {
            let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let Some(work) = work.as_mut() else {
                return;
            };
            let max_dwords = (work.differs.2 / 4) as u32;
            let pages = card_fetch_pages();
            let lean_setup = crate::shadow::card_setup_lean();
            let owners = crate::writeback::Owners::single(u64::MAX);
            let mut title = Vec::new();
            let mut idx = 0usize;
            while idx < flat.len() {
                let mut batch: Vec<(usize, u32)> = Vec::new();
                let mut used_dwords = 0u32;
                while idx < flat.len() {
                    let pieces = flat[idx].1.pieces;
                    if !batch.is_empty() && used_dwords.saturating_add(pieces) > max_dwords {
                        break;
                    }
                    batch.push((idx, used_dwords));
                    used_dwords = used_dwords.saturating_add(pieces);
                    idx += 1;
                }
                let (allocator, list) = &work.fetch;
                // SAFETY: `work.fetch` is idle under `submitted` + `CARD_WORK`; live buffers.
                let compared = unsafe {
                    (|| -> windows::core::Result<()> {
                        allocator.Reset()?;
                        list.Reset(allocator, None)?;
                        list.ResourceBarrier(&[global_uav_barrier()]);
                        list.SetComputeRootSignature(&work.root);
                        list.SetPipelineState(&work.pso);
                        list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                        for &(flat_i, out_at) in &batch {
                            let (shadow, span) = &flat[flat_i];
                            let addrs = if lean_setup {
                                shadow.card_compare_addrs()
                            } else {
                                shadow.card_sides().and_then(|(_, before, size)| {
                                    before.map(|b| {
                                        (
                                            shadow.buffer.GetGPUVirtualAddress(),
                                            b.GetGPUVirtualAddress(),
                                            shadow.card_hashed().unwrap_or(size),
                                        )
                                    })
                                })
                            };
                            let Some((shadow_gpu, before_gpu, hashed_len)) = addrs else {
                                continue;
                            };
                            list.SetComputeRootShaderResourceView(1, shadow_gpu);
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            dispatch_card_compare(
                                list,
                                span.first,
                                span.skew,
                                hashed_len as u32,
                                span.pieces,
                                out_at * 4,
                                2,
                            );
                            CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                        }
                        list.Close()?;
                        self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                        *submitted += 1;
                        self.queue.Signal(&self.fence, *submitted)?;
                        self.fence.SetEventOnCompletion(*submitted, self.event)?;
                        WaitForSingleObject(self.event, INFINITE);
                        Ok(())
                    })()
                };
                if let Err(e) = compared {
                    fail(format_args!("cold card pieces compare failed ({e})"));
                }
                // SAFETY: compare finished on `self.fence`, `work.differs` holds `used_dwords`.
                let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, used_dwords as usize) };
                let mut fetch_runs: Vec<(usize, usize, usize, u64)> = Vec::new();
                let mut total = 0u64;
                for &(flat_i, out_at) in &batch {
                    let (shadow, span) = &flat[flat_i];
                    for p in 0..span.pieces {
                        let flag = differs[(out_at + p) as usize];
                        if flag == 0 {
                            continue;
                        }
                        found.push((shadow.id(), span.first + p, sent_as));
                        let (lo, hi) = shadow.card_piece(span, p);
                        if lo >= hi {
                            continue;
                        }
                        if pages {
                            let from = inflight_piece_from(span, p);
                            for j in 0..PIECE_PAGES {
                                if (flag >> j) & 1 == 0 {
                                    continue;
                                }
                                let a = lo.max(from + j * 4096);
                                let b = hi.min(from + (j + 1) * 4096);
                                if a < b {
                                    fetch_runs.push((flat_i, a, b, total));
                                    total += (b - a) as u64;
                                }
                            }
                        } else {
                            fetch_runs.push((flat_i, lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(span.pieces), Ordering::Relaxed);
                }
                if !fetch_runs.is_empty() {
                    if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                        let size = total.next_multiple_of(16 << 20);
                        work.fetched = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
                    }
                    let Some((fetched, data, _)) = &work.fetched else {
                        fail(format_args!("no memory to fetch flushed cold card pieces ({total} bytes)"));
                    };
                    let (allocator, list) = &work.fetch;
                    // SAFETY: `work.fetch` finished above; live buffers.
                    let fetched_ok = unsafe {
                        (|| -> windows::core::Result<()> {
                            allocator.Reset()?;
                            list.Reset(allocator, None)?;
                            for &(flat_i, lo, hi, at) in &fetch_runs {
                                list.CopyBufferRegion(fetched, at, &flat[flat_i].0.buffer, lo as u64, (hi - lo) as u64);
                            }
                            list.Close()?;
                            self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                            *submitted += 1;
                            self.queue.Signal(&self.fence, *submitted)?;
                            self.fence.SetEventOnCompletion(*submitted, self.event)?;
                            WaitForSingleObject(self.event, INFINITE);
                            Ok(())
                        })()
                    };
                    if let Err(e) = fetched_ok {
                        fail(format_args!("cold card pieces fetch failed ({e})"));
                    }
                    let mut written = 0usize;
                    for &(flat_i, lo, hi, at) in &fetch_runs {
                        // SAFETY: fetch finished on `self.fence`, `data + at..+ (hi - lo)` holds fetched bytes.
                        let slice = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                        written += flat[flat_i].0.card_merge_relay(lo, slice, after, &mut title, &owners);
                    }
                    COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
                    crate::shadow::CARD_STATS[3].fetch_add(fetch_runs.len() as u64, Ordering::Relaxed);
                    crate::shadow::CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                }
            }
        }
        record_lean_found(&found);
    }

    fn flush_cold_for_runs(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        own: Option<&card_steps::Taken>,
    ) {
        if !lean_on() {
            return;
        }
        let has_cold = LEAN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(lean::Lean::has_non_left_cold);
        if !has_cold {
            return;
        }
        let mut flush_all = false;
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                let skipped = own.is_some_and(|own| own.takes(list, i));
                match step {
                    &Step::Copy(dst, src, len) if !skipped => {
                        ranges.push((src, src + len));
                        ranges.push((dst, dst + len));
                    }
                    Step::Fill(_, src, len, _) if !skipped => {
                        ranges.push((*src, *src + *len));
                    }
                    Step::Texture(staging, _) => {
                        let (at, len) = staging.memory();
                        ranges.push((at, at + len));
                    }
                    Step::Run(_) => {
                        flush_all = true;
                        break;
                    }
                    &Step::Host(_, (from, to)) if card_steps::placed() && from < to => {
                        ranges.push((from, to));
                    }
                    Step::Refresh(shadow, at, len) if lean_cold_overlaps_other(shadow.id, *at, at + len) => {
                        ranges.push((*at, *at + *len));
                    }
                    _ => {}
                }
            }
            if flush_all {
                break;
            }
        }
        if flush_all {
            self.flush_cold(submitted, None, None);
        } else if !ranges.is_empty() {
            self.flush_cold(submitted, Some(&ranges), None);
        }
    }

    fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            if why != WHY_MOST && lean_on() {
                self.flush_cold(submitted, None, None);
            }
            return;
        }
        let was_working = working(true);
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.lists = 0;
                std::mem::take(&mut line.line)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fence and event are ours, under the
                // submission lock; `submitted` is the last value signalled.
                unsafe {
                    match self.fence.SetEventOnCompletion(*submitted, self.event) {
                        Ok(()) => {
                            working(false);
                            WaitForSingleObject(self.event, INFINITE);
                            stood(waiting);
                            working(true);
                        }
                        Err(e) => tracing::warn!(error = %e, "submissions sent ahead not waited for"),
                    }
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let owners = writeback_owners(items.iter().filter_map(|item| match item {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                }));
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen, &owners);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back, &owners);
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for item in items {
                match item {
                    Late::Run(flight) => {
                        last = flight.number;
                        flight.publish_paged_writes();
                        for &i in &flight.order {
                            read_backs(flight.lists[i].host());
                        }
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        if let Some(own) = flight.own {
                            own.landed();
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                    Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            if last > 0 {
                if crate::memory::ray_memory() {
                    crate::writeback::published(last);
                }
                FINISHED.store(last, Ordering::Release);
                bury_aside(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_ring_parts`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the indices in `runs` where joined parts begin ([`joins`]);
    /// each part still goes to the host queue in its own `ExecuteCommandLists`
    /// call.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        parts: &[usize],
        late: bool,
        ring: Option<crate::queue::Ring>,
        pages: &crate::pages::Snapshot,
    ) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        use crate::record_timing::{self as timing, Stage};
        let entered = timing::start();
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let paged = crate::pages::enabled() && runs.iter().any(|l| l.memory_path().paged());
        let paged_writes = paged && runs.iter().any(|l| l.memory_path() == MemoryPath::PagedWrite);
        timing::add_since(Stage::SubmitLock, entered);
        crate::vram_pages::catch_up(self);
        let was_working = working(true);
        submitting(1, runs.len());
        if crate::memory::ray_memory() {
            crate::writeback::starting(STARTED.load(Ordering::Relaxed) + 1);
        }
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or those reads are done on the card, behind the flights
        // ([`card_steps`]); what is left waits as before.
        {
            let _dependencies = timing::Scope::begin(Stage::SubmitDependencies);
            if late && crate::pages::enabled() && page_dependencies(runs, paged) {
                self.settle(&mut submitted, WHY_READ);
            }
            if late && stale_upload::pending_alias_use(runs) {
                self.settle(&mut submitted, WHY_READ);
            }
            if late && card_steps::mirrors_on() {
                // CPU refreshes and snapshots of a shared mirror must see
                // its GPU copy complete before touching the same mapping.
                relay_wait(WHY_READ, |line| !card_steps::mirror_busy(line, runs));
            }
        }
        let steps_began = timing::start();
        let own = if late { self.card_steps(runs) } else { None };
        timing::add_since(Stage::SubmitCardSteps, steps_began);
        let dependencies_began = timing::start();
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if let Some(why) = late_blocked(runs, own.as_ref()) {
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                let skip = |list: &HostList, i: usize| own.as_ref().is_some_and(|own| own.takes(list, i));
                relay_wait(why, |line| {
                    blocked_skipping(&line.written, runs, false, &skip).is_none()
                        && !card_steps::copied_read(&card_steps::copies(line), runs, own.as_ref())
                });
            } else {
                self.settle(&mut submitted, why);
            }
        }
        if late {
            self.flush_cold_for_runs(&mut submitted, runs, own.as_ref());
        }
        if paged {
            // A GPU page load cannot fault on a pending legacy copy-back.
            crate::copyback::flush_all(crate::copyback::AccessReason::Preparing);
        }
        timing::add_since(Stage::SubmitDependencies, dependencies_began);
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let shifted: Vec<usize>;
        let (runs, parts) = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                let parts = if (card_steps::placed() || card_steps::mirrors_on()) && !parts.is_empty() {
                    // Keep the original cuts between title lists, including
                    // the cuts seen by the CPU's front refresh.
                    shifted = parts.iter().map(|&at| at + 1).collect();
                    &shifted[..]
                } else {
                    parts
                };
                (&with[..], parts)
            }
            None => (runs, parts),
        };
        if late && relay() && stale_upload::green_fix() {
            self.wait_for_staging_reads(runs);
        }
        if crate::shadow::card_staging_lean() {
            self.prepare_card_staging(runs, own.as_ref());
        }
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted.
        let heaps_began = timing::start();
        let heaps_on = crate::port_journal::on();
        let heaps_synced = if heaps_on {
            Some(match crate::port_journal::needed() {
                0 => crate::descriptor::begin_sync_heaps(),
                mark => crate::descriptor::begin_sync_heaps_after(mark),
            })
        } else {
            let heaps_began = std::time::Instant::now();
            crate::descriptor::sync_heaps();
            crate::port_journal::heaps_waited(heaps_began.elapsed().as_nanos() as u64, false);
            None
        };
        timing::add_since(Stage::SubmitHeapBegin, heaps_began);
        // (`VICTORY_HEAP_SYNC_EARLY=1`) The round began at the title's
        // submit; nothing of this submission is prepared before it is done.
        if crate::port_journal::early()
            && let Some(heaps_synced) = &heaps_synced
        {
            let waiting = std::time::Instant::now();
            heaps_synced.wait();
            let waited = waiting.elapsed().as_nanos() as u64;
            crate::port_journal::heaps_waited(waited, true);
            if timing::enabled() {
                timing::add(Stage::SubmitHeapWait, waited);
            }
        }
        // No heap round runs while this submission is prepared and sent
        // (`crate::descriptor::prep_gate`).
        let _prep_gate = crate::descriptor::prep_gated().then(crate::descriptor::prep_gate);
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let sweep_began = timing::start();
        if !behind {
            sweep(self, &mut submitted);
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + 1500 {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            self.settle(&mut submitted, WHY_SYNC);
            sweep(self, &mut submitted);
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        timing::add_since(Stage::SubmitSweep, sweep_began);
        let behind = late && flying();
        if !heaps_on {
            let _waiting = timing::Scope::begin(Stage::SubmitWaitingViews);
            // The slots that waited for a texture's host copy, before the
            // lists that may read them run.
            crate::descriptor::make_waiting();
        }
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let use_plan_lean = plan_lean();
        let early_stale = (!use_plan_lean && behind && prep_stale_parallel() && !late_exact())
            .then(|| start_early_stale_scan(runs, stale_scan_lean()));
        let started = std::time::Instant::now();
        if let Some(entered) = entered {
            timing::add(Stage::SubmitBeforePrepare, (started - entered).as_nanos() as u64);
        }
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let parallel = crate::watch::prep_watch_parallel();
        let rest = prep_rest();
        let mut batch = if rest {
            Batch::take_reused(flush_join() || parallel, parallel, false, true)
        } else {
            Batch { join: flush_join() || parallel, parallel, ..Batch::default() }
        };
        let mut front = None;
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        let ask_once_started = timing::start();
        let ask = crate::watch::once();
        let watch_lean = crate::watch::watch_lean();
        let ask_lean = ask && (watch_lean || crate::watch::ask_once_lean());
        let (plan, mut lean_plan, asked) = if use_plan_lean {
            let ask_mode = if !ask {
                refresh_plan::AskMode::None
            } else if watch_lean {
                refresh_plan::AskMode::ForSubmit { join: batch.join }
            } else if ask_lean {
                refresh_plan::AskMode::Lean
            } else {
                refresh_plan::AskMode::Legacy
            };
            let need_front = !parts.is_empty() || (behind && stale_refresh_overlap());
            let mut lp = (ask_mode != refresh_plan::AskMode::None || behind || need_front)
                .then(|| refresh_plan::LeanPlan::build(runs, parts, ask_mode, behind, need_front, own.as_ref()));
            let asked = lp.as_mut().and_then(|p| p.take_asked());
            (None, lp, asked)
        } else {
            let reuse_plan = refresh_plan::enabled();
            let plan_front = reuse_plan && !parts.is_empty() && !crate::watch::port_guard_plan();
            let plan = (reuse_plan && ((ask && !ask_lean) || behind || plan_front))
                .then(|| refresh_plan::Plan::new(runs, parts, ask && !ask_lean, behind, plan_front));
            let asked = ask.then(|| {
                if watch_lean {
                    refresh_plan::asked_for_submit(runs, parts, behind, batch.join, own.as_ref())
                } else if ask_lean {
                    refresh_plan::asked_lean(runs, parts, behind)
                } else {
                    match &plan {
                        Some(plan) => plan.asked(),
                        None => refresh_plan::asked_legacy(runs),
                    }
                }
            });
            (plan, None, asked)
        };
        timing::add_since(Stage::SubmitRefreshPlan, ask_once_started);
        if let Some(ranges) = &asked {
            let _asking = timing::Scope::begin(Stage::AskKernel);
            crate::watch::ask_once_for_submit(ranges);
        }
        // Copy-back can write title memory other copies refresh. Ask again
        // after landing, and refresh the dependent copies in the usual order.
        let mut early_refresh = std::time::Duration::ZERO;
        let mut stale_upload = None;
        if behind {
            let mut candidates = stale_upload::on().then(Vec::new);
            let scanning = timing::start();
            let stale = match early_stale {
                Some(early) => finish_early_stale_scan(early, true, candidates.as_mut(), stale_scan_lean()),
                None => match &lean_plan {
                    Some(lp) => stale_under_flights_with_source(runs, true, candidates.as_mut(), StalePlan::Lean(lp)),
                    None => stale_under_flights(runs, true, candidates.as_mut(), plan.as_ref()),
                },
            };
            timing::add_since(Stage::SubmitStaleScan, scanning);
            let mut wait = !stale.is_empty();
            let mut wait_all = false;
            if wait && let Some(candidates) = candidates {
                let _staging = timing::Scope::begin(Stage::SubmitStaleStage);
                match stale_upload::stage(self, &candidates, runs, own.as_ref()) {
                    Ok(upload) => {
                        stale_upload = upload;
                        wait = false;
                    }
                    Err(why) => {
                        wait_all = why.needs_full_settle();
                        stale_upload::fallback(why);
                    }
                }
            }
            if wait {
                if !wait_all && stale_refresh_overlap() {
                    let began = std::time::Instant::now();
                    front = batch.refresh_while_stale(runs, parts, own.as_ref(), lean_plan.as_ref());
                    early_refresh = began.elapsed();
                    if entered.is_some() {
                        timing::add(Stage::SubmitFrontRefresh, early_refresh.as_nanos() as u64);
                    }
                }
                let settling = std::time::Instant::now();
                let ask = || {
                    if let Some(ranges) = &asked {
                        crate::watch::ask_once_for_submit(ranges);
                    }
                };
                if wait_all {
                    self.settle(&mut submitted, WHY_STALE);
                    ask();
                } else {
                    self.settle_stale(&mut submitted, runs, stale, ask, lean_plan.as_ref());
                }
                let elapsed = settling.elapsed();
                settled += elapsed;
                if asked.is_some() {
                    crate::record_timing::add(crate::record_timing::Stage::AskSettle, elapsed.as_nanos() as u64);
                }
            }
        }
        if let Some(started) = ask_once_started {
            crate::record_timing::add(
                crate::record_timing::Stage::SubmitAskOnce,
                started.elapsed().saturating_sub(early_refresh).as_nanos() as u64,
            );
        }
        if !parts.is_empty() {
            if let Some(front) = front {
                drop(lean_plan);
                drop(plan);
                let _refreshing = timing::Scope::begin(Stage::SubmitFrontRefresh);
                batch.refresh_front(front);
            } else if let Some(lp) = lean_plan.take() {
                drop(plan);
                let planning = timing::start();
                timing::add_since(Stage::SubmitFrontPlan, planning);
                {
                    let _refreshing = timing::Scope::begin(Stage::SubmitFrontRefresh);
                    batch.refresh_front_lean(&lp);
                }
                drop(lp);
            } else {
                let planning = timing::start();
                let plan_front = plan.is_some() && !crate::watch::port_guard_plan();
                let front = match &plan {
                    Some(plan) if plan_front => plan.front(),
                    _ => Batch::plan_front(runs, parts),
                };
                timing::add_since(Stage::SubmitFrontPlan, planning);
                drop(plan);
                let _refreshing = timing::Scope::begin(Stage::SubmitFrontRefresh);
                batch.refresh_front(front);
            }
        } else {
            drop(lean_plan);
            drop(plan);
        }
        let running = timing::start();
        batch.measure_deferred = running.is_some();
        // The stamps of the card's clock per kind of list the lists carry.
        let mut marks = card_clock::Marks::default();
        // `VICTORY_BUFFERS_STAY=1`: buffers go from list to list in their
        // states, and back to common at every `ExecuteCommandLists` boundary.
        #[cfg(feature = "diagnostics")]
        let per_list_timing = !late && timing();
        #[cfg(not(feature = "diagnostics"))]
        let per_list_timing = false;
        let carry_on = crate::barriers::buffers_stay() && !per_list_timing;
        #[derive(Clone, Copy)]
        struct SyncHostListPtr(*const HostList);
        // SAFETY: `runs` stays borrowed for all of `Host::submit` and the worker
        // `WideHandle` is joined inside `Host::submit` before returning.
        unsafe impl Send for SyncHostListPtr {}
        struct QueuedPrelude {
            list_idx: usize,
            slot: usize,
            plan: PreludePlan,
        }
        let mut extra_preludes: Vec<ExtraPrelude> = Vec::new();
        let join_marks = |list: &HostList, marks: &mut card_clock::Marks| {
            let sample = list.pass_sample.load(Ordering::Relaxed);
            if card_clock::profile_on()
                && list.clock_kind.load(Ordering::Relaxed) == card_clock::Kind::Title as u8
            {
                marks.title_submitted += 1;
            }
            if card_clock::on() || sample != 0 {
                marks.join(&mut list.clock_marks(), sample);
            }
        };
        if carry_on {
            for &list in runs {
                list.run_deferred(&mut batch, &|i| own.as_ref().is_some_and(|own| own.takes(list, i)));
                join_marks(list, &mut marks);
            }
            let flush_began = timing::start();
            batch.flush();
            timing::add_since(Stage::SubmitDeferredSteps, flush_began);
        } else {
            let parallel_preludes = rest && runs.len() >= 2 && all_unique_lists(runs);
            let mut prelude_tasks: Vec<QueuedPrelude> = Vec::new();
            let mut detile_preludes: Vec<QueuedPrelude> = Vec::new();
            let mut placed_carried: std::collections::HashSet<usize> = std::collections::HashSet::new();
            let mut seen_preludes: Vec<usize> = if parallel_preludes {
                Vec::new()
            } else {
                Vec::with_capacity(runs.len())
            };
            for (idx, &list) in runs.iter().enumerate() {
                list.run_deferred(&mut batch, &|i| own.as_ref().is_some_and(|own| own.takes(list, i)));
                firsts.push(lists.len());
                if parallel_preludes {
                    if let Some(plan) = list.prelude_plan(None) {
                        let slot = lists.len();
                        lists.push(None);
                        if plan.detiles.is_empty() && plan.batched_detiles.is_empty() {
                            prelude_tasks.push(QueuedPrelude { list_idx: idx, slot, plan });
                        } else {
                            detile_preludes.push(QueuedPrelude { list_idx: idx, slot, plan });
                        }
                    }
                } else {
                    let ptr = std::ptr::from_ref(list) as usize;
                    let extra = if seen_preludes.contains(&ptr) {
                        true
                    } else {
                        seen_preludes.push(ptr);
                        false
                    };
                    if let Some(prelude) = list.prelude_with(
                        None,
                        &mut placed_carried,
                        &[],
                        extra.then_some(&mut extra_preludes),
                    ) {
                        lists.push(Some(prelude));
                    }
                }
                lists.push(list.list.cast().ok());
                if !parallel_preludes {
                    join_marks(list, &mut marks);
                }
            }
            let prelude_results: Option<(
                crate::shadow::WideHandle,
                std::sync::Arc<Mutex<Vec<(usize, Option<SendCmdList>)>>>,
            )> = if parallel_preludes && prelude_tasks.len() >= 2 {
                let task_count = prelude_tasks.len();
                crate::record_timing::add_prep_rest(
                    crate::record_timing::PrepRestStat::ParallelPreludes,
                    task_count as u64,
                );
                let results = std::sync::Arc::new(Mutex::new(Vec::with_capacity(task_count)));
                let chunks = 4usize.min(task_count);
                let chunk_size = task_count.div_ceil(chunks);
                let mut jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::with_capacity(chunks);
                let mut iter = prelude_tasks.into_iter();
                loop {
                    let mut chunk: Vec<(SyncHostListPtr, usize, PreludePlan)> = Vec::with_capacity(chunk_size);
                    for q in iter.by_ref().take(chunk_size) {
                        chunk.push((SyncHostListPtr(runs[q.list_idx] as *const HostList), q.slot, q.plan));
                    }
                    if chunk.is_empty() {
                        break;
                    }
                    let results = results.clone();
                    jobs.push(Box::new(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for (ptr, slot, plan) in chunk {
                            // SAFETY: `runs` is alive until `WideHandle::join` completes below.
                            let list = unsafe { &*ptr.0 };
                            let cmd = list.prelude_record(&plan).map(|c| SendCmdList(Some(c)));
                            local.push((slot, cmd));
                        }
                        results.lock().unwrap_or_else(|e| e.into_inner()).extend(local);
                    }));
                }
                Some((crate::shadow::wide_begin(jobs), results))
            } else {
                for q in prelude_tasks {
                    lists[q.slot] = runs[q.list_idx].prelude_record(&q.plan);
                }
                None
            };
            let flush_began = timing::start();
            batch.flush();
            timing::add_since(Stage::SubmitDeferredSteps, flush_began);
            if parallel_preludes {
                if let Some((handle, results)) = prelude_results {
                    let _pre = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitPrelude);
                    handle.join();
                    let mut out = results.lock().unwrap_or_else(|e| e.into_inner());
                    for (slot, cmd) in out.drain(..) {
                        lists[slot] = cmd.and_then(|c| c.0);
                    }
                }
                if !detile_preludes.is_empty() {
                    let _pre = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitPrelude);
                    for q in detile_preludes {
                        lists[q.slot] = runs[q.list_idx].prelude_record(&q.plan);
                    }
                }
                for &list in runs {
                    join_marks(list, &mut marks);
                }
            }
        }
        crate::watch::ask_once_end();
        timing::add_since(Stage::SubmitDeferred, running);
        let finishing = timing::start();
        let settled_before_card = settled;
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            let _snap_timing = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitSnapshots);
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        let card_started = crate::record_timing::start();
        let pre_declared = rest.then(|| (std::mem::take(&mut batch.gpu_writes_carded), batch.gpu_write_steps));
        let mut card = self.card_before(
            runs,
            flown,
            own.as_ref(),
            stale_upload,
            *submitted + 1,
            &mut marks,
            pre_declared,
        );
        crate::record_timing::add_since(crate::record_timing::Stage::SubmitCardBefore, card_started);
        if carry_on && !runs.is_empty() {
            let mut seg_ends = vec![false; runs.len()];
            seg_ends[runs.len() - 1] = true;
            if late {
                for &n in parts {
                    if n > 0 && n <= runs.len() {
                        seg_ends[n - 1] = true;
                    }
                }
            }
            if let Some(ref c) = card {
                if c.wait_at_run > 0 && c.wait_at_run <= runs.len() {
                    seg_ends[c.wait_at_run - 1] = true;
                }
                if c.mirror_before.is_some() {
                    seg_ends[0] = true;
                }
            }
            let mut carry = crate::barriers::Carry::default();
            let mut seen_preludes: Vec<usize> = Vec::with_capacity(runs.len());
            let mut seen_epilogues: Vec<usize> = Vec::with_capacity(runs.len());
            let mut placed_carried: std::collections::HashSet<usize> = std::collections::HashSet::new();
            let mut seg_start = 0usize;
            for idx in 0..runs.len() {
                if !seg_ends[idx] {
                    continue;
                }
                let seg = &runs[seg_start..=idx];
                for (offset, &list) in seg.iter().enumerate() {
                    firsts.push(lists.len());
                    let ptr = std::ptr::from_ref(list) as usize;
                    let extra = if seen_preludes.contains(&ptr) {
                        true
                    } else {
                        seen_preludes.push(ptr);
                        false
                    };
                    let future = &seg[offset + 1..];
                    if let Some(prelude) = list.prelude_with(
                        Some(&mut carry),
                        &mut placed_carried,
                        future,
                        extra.then_some(&mut extra_preludes),
                    ) {
                        lists.push(Some(prelude));
                    }
                    lists.push(list.list.cast().ok());
                }
                if let Some(&last) = seg.last() {
                    let ptr = std::ptr::from_ref(last) as usize;
                    let extra = if seen_epilogues.contains(&ptr) {
                        true
                    } else {
                        seen_epilogues.push(ptr);
                        false
                    };
                    if let Some(epilogue) = last.epilogue_with(&mut carry, extra.then_some(&mut extra_preludes)) {
                        lists.push(Some(epilogue));
                    }
                }
                placed_carried.clear();
                seg_start = idx + 1;
            }
        }
        if let Some(hash) = card.as_ref().and_then(|c| c.mirror_before.clone()) {
            lists.insert(firsts[1], Some(hash));
            for first in firsts.iter_mut().skip(2) {
                *first += 1;
            }
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        // Last: the resolve of the stamps the lists carry.
        let mut resolve = None;
        if card_clock::active()
            && let Some((list, i)) = card_clock::resolve_list(self, &marks, self.card_clock_reached())
        {
            lists.push(Some(list));
            resolve = Some(i);
        }
        let mut readback = if resolve.is_some() || card_clock::profile_on() {
            marks.take_pairs()
        } else {
            card_clock::Readback::default()
        };
        readback.ring = ring;
        if let Some(heaps_synced) = heaps_synced {
            let heaps_began = std::time::Instant::now();
            drop(heaps_synced);
            let waited = heaps_began.elapsed().as_nanos() as u64;
            crate::port_journal::heaps_waited(waited, true);
            if timing::enabled() {
                timing::add(Stage::SubmitHeapWait, waited);
            }
            // The slots that waited for a texture's host copy, before the
            // lists that may read them run.
            let _waiting = timing::Scope::begin(Stage::SubmitPublishViews);
            crate::descriptor::make_waiting();
        }
        if crate::texture::show_after() || crate::texture::ahead::on() {
            let _publishing = timing::Scope::begin(Stage::SubmitPublishViews);
            crate::descriptor::publish_uploaded();
        }
        let prepared = std::time::Instant::now();
        if let Some(finishing) = finishing {
            let wall = (prepared - started).saturating_sub(settled);
            let finalizing = (prepared - finishing).saturating_sub(settled - settled_before_card);
            timing::add(Stage::SubmitFinalize, finalizing.as_nanos() as u64);
            timing::add(Stage::SubmitPrepareWall, wall.as_nanos() as u64);
        }
        let copy_wait = card.as_ref().and_then(|c| c.copy_wait.clone());
        let wait_at = card.as_ref().map_or(lists.len(), |c| {
            if c.wait_at_run < firsts.len() {
                firsts[c.wait_at_run]
            } else {
                lists.len()
            }
        });
        let post_rehash = card.as_mut().and_then(|c| c.post_rehash.take());
        if !runs.is_empty()
            && let Err(e) = crate::pages::prepare_submission(self, pages)
        {
            fail(format_args!("could not prepare shader page tables: {e}"));
        }
        if late {
            let cuts: Vec<usize> = parts.iter().filter_map(|&n| firsts.get(n).copied()).collect();
            if let (Some(own), Some(card)) = (&own, &card) {
                own.note_mirror_baseline(card.sent_as);
            }
            *submitted += 1;
            crate::vram_pages::before_execute(self, *submitted);
            // SAFETY: closed lists; the fence is ours.
            let exec_began = crate::record_timing::start();
            let signalled = unsafe {
                (|| -> windows::core::Result<()> {
                    let _order = (relay_copy() || copy_wait.is_some())
                        .then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
                    let execute_range = |from: usize, to: usize| {
                        if to > from {
                            self.queue.ExecuteCommandLists(&lists[from..to]);
                            awake::sent(&self.device);
                        }
                    };
                    let mut waited = false;
                    let flush_copy_wait = |waited: &mut bool| -> windows::core::Result<()> {
                        if !*waited {
                            *waited = true;
                            if let Some((ref fence, seq)) = copy_wait {
                                self.queue.Wait(fence, seq)?;
                                *PENDING_COPY_WAIT.lock().unwrap_or_else(|e| e.into_inner()) = None;
                            }
                            if let Some(ref rehash) = post_rehash {
                                self.queue.ExecuteCommandLists(&[Some(rehash.clone())]);
                            }
                        }
                        Ok(())
                    };
                    let mut from = 0;
                    for to in cuts.into_iter().chain([lists.len()]) {
                        if !waited && wait_at >= from && wait_at < to {
                            execute_range(from, wait_at);
                            flush_copy_wait(&mut waited)?;
                            execute_range(wait_at, to);
                        } else {
                            execute_range(from, to);
                        }
                        from = to;
                    }
                    flush_copy_wait(&mut waited)?;
                    self.queue.Signal(&self.fence, *submitted)
                })()
            };
            crate::record_timing::add_since(crate::record_timing::Stage::SubmitQueueExecute, exec_began);
            let _book = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitQueueBook);
            self.card_sent_marked(std::mem::take(&mut readback), resolve);
            if let Err(e) = signalled {
                fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
            }
            if card_upload_lean() {
                self.record_direct_fences(runs, *submitted);
            }
            let back = if rest {
                std::mem::take(&mut batch.gpu_writes_all)
            } else {
                declared_writes(runs)
            };
            let (writes, placed) = if rest {
                let mut w_cap = 0usize;
                let mut p_cap = 0usize;
                for l in runs {
                    let d = l.deferred();
                    w_cap += d.writes.len();
                    p_cap += d.placed_writes.len();
                }
                let mut writes = Vec::with_capacity(w_cap);
                let mut placed = Vec::with_capacity(p_cap);
                for l in runs {
                    let d = l.deferred();
                    writes.extend_from_slice(&d.writes);
                    placed.extend_from_slice(&d.placed_writes);
                }
                (writes, placed)
            } else {
                (
                    runs.iter().flat_map(|l| l.deferred().writes.clone()).collect(),
                    runs.iter().flat_map(|l| l.deferred().placed_writes.clone()).collect(),
                )
            };
            if rest {
                Batch::give_reused(batch);
            }
            if entered.is_some() {
                timing::add_since(Stage::SubmitQueue, Some(prepared));
            }
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                card,
                back,
                own,
                writes,
                placed,
                paged_writes: paged_writes.then(|| pages.clone()),
                extra_preludes,
            };
            if sent.paged_writes.is_some() {
                PAGED_WRITERS.fetch_add(1, Ordering::Release);
            }
            working(was_working);
            if crate::signal_wait::enabled() {
                // SAFETY: a plain query of our submission fence, still under its lock.
                let done = unsafe { self.fence.GetCompletedValue() };
                note_submission_depth(*submitted, done);
            }
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let group_ranges: Vec<(usize, usize)> = if timing() {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| (a, b))
                .collect()
        } else {
            vec![(0, lists.len())]
        };
        #[cfg(not(feature = "diagnostics"))]
        let group_ranges = [(0, lists.len())];
        crate::vram_pages::before_execute(self, *submitted + group_ranges.len() as u64);
        submitting(2, runs.len());
        let last_group = group_ranges.len().saturating_sub(1);
        let mut sync_waited = false;
        for (i, &(a, b)) in group_ranges.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                let mut wait_failed: Option<windows::core::Error> = None;
                let flush_sync_copy_wait = |waited: &mut bool| -> windows::core::Result<()> {
                    if !*waited {
                        *waited = true;
                        if let Some((ref fence, seq)) = copy_wait {
                            self.queue.Wait(fence, seq)?;
                            *PENDING_COPY_WAIT.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        }
                        if let Some(ref rehash) = post_rehash {
                            self.queue.ExecuteCommandLists(&[Some(rehash.clone())]);
                        }
                    }
                    Ok(())
                };
                if !sync_waited && wait_at >= a && wait_at < b {
                    if wait_at > a {
                        self.queue.ExecuteCommandLists(&lists[a..wait_at]);
                        awake::sent(&self.device);
                    }
                    if let Err(e) = flush_sync_copy_wait(&mut sync_waited) {
                        wait_failed = Some(e);
                    }
                    if b > wait_at {
                        self.queue.ExecuteCommandLists(&lists[wait_at..b]);
                        awake::sent(&self.device);
                    }
                } else if b > a {
                    self.queue.ExecuteCommandLists(&lists[a..b]);
                    awake::sent(&self.device);
                }
                if i == last_group && !sync_waited
                    && let Err(e) = flush_sync_copy_wait(&mut sync_waited) {
                        wait_failed = Some(e);
                    }
                if i == last_group {
                    self.card_sent_marked(std::mem::take(&mut readback), resolve);
                } else {
                    self.card_sent();
                }
                let waited = match wait_failed {
                    Some(e) => Err(e),
                    None => self
                        .queue
                        .Signal(&self.fence, *submitted)
                        .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event)),
                };
                match waited {
                    Ok(()) => {
                        working(false);
                        WaitForSingleObject(self.event, INFINITE);
                        stood(started);
                        working(true);
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        drop(extra_preludes);
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        let owners = crate::writeback::Owners::single(this_submission);
        if let Some(card) = &card {
            self.card_back(
                card,
                &mut submitted,
                &mut std::collections::HashSet::new(),
                &owners,
            );
        }
        let back = if rest {
            std::mem::take(&mut batch.gpu_writes_all)
        } else {
            declared_writes(runs)
        };
        if rest {
            Batch::give_reused(batch);
        }
        if !paged || !back.is_empty() {
            hand_back(&back, &owners);
        }
        if paged_writes {
            pages.publish_writes();
        }
        if crate::memory::ray_memory() {
            crate::writeback::published(this_submission);
        }
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        if crate::draw::draw_state_cache() {
            let raw = resource.map_or(0, |r| r.as_raw() as usize);
            let words = desc.map_or([0; 6], |d| {
                // SAFETY: D3D12_RENDER_TARGET_VIEW_DESC is 24 bytes ([u32; 6]).
                unsafe { std::ptr::from_ref(d).cast::<[u32; 6]>().read_unaligned() }
            });
            let key = (raw, desc.is_some(), words);
            let mut cache = self.rtv_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = cache.get(&key) {
                return D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: self.rtv_cpu_start + (slot * self.rtv_size) as usize,
                };
            }
            let slot = cache.insert(key);
            drop(cache);
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: self.rtv_cpu_start + (slot * self.rtv_size) as usize,
            };
            // SAFETY: a slot of our heap and a live resource or null typed view.
            unsafe {
                self.device
                    .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            }
            return handle;
        }
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        if crate::draw::draw_state_cache() {
            let raw = resource.as_raw() as usize;
            let words = desc.map_or([0; 6], |d| {
                // SAFETY: D3D12_DEPTH_STENCIL_VIEW_DESC is 24 bytes ([u32; 6]).
                unsafe { std::ptr::from_ref(d).cast::<[u32; 6]>().read_unaligned() }
            });
            let key = (raw, desc.is_some(), words);
            let mut cache = self.dsv_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = cache.get(&key) {
                return D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: self.dsv_cpu_start + (slot * self.dsv_size) as usize,
                };
            }
            let slot = cache.insert(key);
            drop(cache);
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: self.dsv_cpu_start + (slot * self.dsv_size) as usize,
            };
            // SAFETY: a slot of our heap and a live resource.
            unsafe {
                self.device
                    .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            }
            return handle;
        }
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    /// The stamps of the card's clock taken while recorded ([`card_clock`]).
    pub(crate) fn clock_marks(&self) -> std::sync::MutexGuard<'_, card_clock::Marks> {
        self.clock.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What the list's own stretch counts as on the card's clock (a title's
    /// list unless told).
    pub(crate) fn set_clock_kind(&self, kind: card_clock::Kind) {
        self.clock_kind.store(kind as u8, Ordering::Relaxed);
    }

    /// Starts or continues a per-pipeline pass timing run when this list
    /// belongs to a `VICTORY_CARD_PASSES=1` sampled frame.
    pub(crate) fn begin_pass(&self, tag: &std::sync::Arc<card_clock::PipelineTag>) {
        if !card_clock::passes_on() || card_clock::profile_on() {
            return;
        }
        let active = card_clock::passes_sampling();
        let mut sample = self.pass_sample.load(Ordering::Relaxed);
        if sample == 0 {
            if active == 0 {
                return;
            }
            sample = active;
            self.pass_sample.store(sample, Ordering::Relaxed);
        }
        self.clock_marks().begin_pass(&self.list, sample, tag);
    }

    /// Closes any open per-pipeline pass timing run before a barrier, copy,
    /// clear or non-title work inside the list.
    pub(crate) fn flush_pass(&self) {
        if !card_clock::passes_on() || self.pass_sample.load(Ordering::Relaxed) == 0 {
            return;
        }
        self.clock_marks().flush_pass(&self.list);
    }

    /// Ensures any open pass run is closed and that the list's stretch is
    /// opened when a barrier/copy/clear occurs during a sampled frame.
    pub(crate) fn touch_pass(&self) {
        if !card_clock::passes_on() || card_clock::profile_on() {
            return;
        }
        let active = card_clock::passes_sampling();
        let sample = self.pass_sample.load(Ordering::Relaxed);
        if active == 0 && sample == 0 {
            return;
        }
        let mut marks = self.clock_marks();
        marks.flush_pass(&self.list);
        if sample == 0 && active != 0 {
            self.pass_sample.store(active, Ordering::Relaxed);
            marks.ensure_open(&self.list);
        }
    }

    /// The profile window this recording was opened in, if sampled.
    pub(crate) fn profile_sample(&self) -> u64 {
        if card_clock::profile_on()
            && self.clock_kind.load(Ordering::Relaxed) == card_clock::Kind::Title as u8
        {
            self.pass_sample.load(Ordering::Relaxed)
        } else {
            0
        }
    }

    /// Times a native command or group inside a sampled title stretch.
    #[inline]
    pub(crate) fn profile_command<R>(
        &self,
        command: card_clock::Command,
        tag: Option<&Arc<card_clock::PipelineTag>>,
        targets: Option<&Arc<[card_clock::Attachment]>>,
        f: impl FnOnce() -> R,
    ) -> R {
        let sample = self.profile_sample();
        if sample == 0 {
            return f();
        }
        let from = self.clock_marks().command_begin(&self.list);
        let value = f();
        self.clock_marks()
            .command_end(&self.list, sample, from, command, tag, targets);
        value
    }

    #[inline]
    pub(crate) fn profile_operation<R>(
        &self,
        command: card_clock::Command,
        f: impl FnOnce() -> R,
    ) -> R {
        self.profile_command(command, None, None, f)
    }

    /// Records a native barrier call, timing the group together when profiling
    /// or batching via `Rec` otherwise.
    ///
    /// # Safety
    /// An open list and barriers naming live resources.
    pub(crate) unsafe fn barriers(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        let has_global_uav = barriers.iter().any(|b| {
            // SAFETY: test the discriminant before looking at the UAV.
            b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV
                && unsafe { b.Anonymous.UAV.pResource.is_none() }
        });
        if has_global_uav {
            self.clear_uav_write_keys(&[], true);
        }
        if self.profile_sample() != 0 {
            self.list.flush();
            let command = if has_global_uav {
                card_clock::Command::GlobalUavBarrier
            } else {
                card_clock::Command::BarrierGroup
            };
            self.profile_operation(command, || {
                // SAFETY: the caller's.
                unsafe { self.list.ResourceBarrier(barriers) };
            });
            return;
        }
        // SAFETY: the caller's.
        unsafe { self.list.barriers(barriers) };
    }

    /// Records what `f` records as a stretch of `kind` on the card's clock
    /// ([`card_clock`], `VICTORY_CARD_CLOCK=1`), its time taken off the
    /// list's own.
    pub(crate) fn clock_span<R>(&self, kind: card_clock::Kind, f: impl FnOnce() -> R) -> R {
        if !card_clock::active() {
            return f();
        }
        let from = self.clock_inner_begin();
        let r = f();
        self.clock_inner_end(from, kind);
        r
    }

    /// [`HostList::clock_span`] in two halves: the start's stamp...
    pub(crate) fn clock_inner_begin(&self) -> Option<u32> {
        if !card_clock::active() {
            return None;
        }
        self.touch_pass();
        let sample = self.pass_sample.load(Ordering::Relaxed);
        self.clock_marks().inner_begin(&self.list, sample)
    }

    /// ...and the end, as `kind`.
    pub(crate) fn clock_inner_end(&self, from: Option<u32>, kind: card_clock::Kind) {
        if !card_clock::active() {
            return;
        }
        let sample = self.pass_sample.load(Ordering::Relaxed);
        let inside = card_clock::Kind::from_u8(self.clock_kind.load(Ordering::Relaxed));
        self.clock_marks().inner_end(&self.list, from, kind, Some(inside), sample);
    }

    pub(crate) fn close(&self) {
        self.flush_pass();
        self.twins_to_depth();
        self.textures_back();
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // The buffers it used back to common, where the next list's prelude
        // expects them; with `VICTORY_BUFFERS_STAY=1` they stay, and the
        // submission moves them (`HostList::prelude_after`).
        if crate::indirect::carry_scratch()
            && let Some((scratch, _)) = &*self.indirect_args.lock().unwrap_or_else(|e| e.into_inner())
        {
            self.indirect_scratch_common(scratch);
        }
        self.batches_common();
        let back: Vec<D3D12_RESOURCE_BARRIER> = if crate::barriers::buffers_stay() {
            Vec::new()
        } else {
            self.buffers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .lasts()
                .filter(|&(_, last)| last != D3D12_RESOURCE_STATE_COMMON.0 as u32)
                .map(|(b, last)| transition(b, D3D12_RESOURCE_STATES(last as i32), D3D12_RESOURCE_STATE_COMMON))
                .collect()
        };
        crate::barriers::add(crate::barriers::N::BufferEnds, back.len() as u64);
        if !back.is_empty() {
            // SAFETY: an open list and buffers the list holds.
            unsafe { self.barriers(&back) };
        }
        self.list.flush();
        self.take_coming();
        let sample = self.pass_sample.load(Ordering::Relaxed);
        if card_clock::on() || sample != 0 {
            self.clock_marks().end(
                &self.list,
                card_clock::Kind::from_u8(self.clock_kind.load(Ordering::Relaxed)),
                sample,
            );
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// Runs `work` on the background aside worker and inserts its refreshes
    /// at the current step position by the time [`HostList::close`] returns.
    pub(crate) fn refreshes_coming(&self, work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static) {
        self.take_coming();
        let at = self.deferred().copies.len();
        let coming = aside::begin(work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
    }

    fn take_coming(&self) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let found = coming.wait();
        if found.is_empty() {
            return;
        }
        self.deferred().insert_refreshes_at(at, found);
    }

    #[cfg(test)]
    pub(crate) fn debug_steps(&self) -> Vec<(u8, u64, usize, usize)> {
        self.deferred()
            .copies
            .iter()
            .map(|step| match step {
                Step::Refresh(s, from, len) => (1, s.id(), *from, *len),
                Step::Fill(dst, src, len, _) => (2, 0, *dst ^ *src, *len),
                Step::Copy(dst, src, len) => (3, 0, *dst ^ *src, *len),
                Step::Run(_) => (4, 0, 0, 0),
                Step::GpuWrite(s, from, len) => (5, s.id(), *from, *len),
                _ => (9, 0, 0, 0),
            })
            .collect()
    }

    /// Ensures a pooled host list picked up on a recording thread carries any
    /// active pass-sampling state started after its background reset.
    pub(crate) fn refresh_clock_sample(&self) {
        if !card_clock::active() || self.pass_sample.load(Ordering::Relaxed) != 0 {
            return;
        }
        let sample = card_clock::passes_sampling();
        if sample != 0 {
            self.pass_sample.store(sample, Ordering::Relaxed);
            if !card_clock::on() {
                self.clock_marks().begin(&self.list);
            }
        }
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self._alive.used();
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.copy_gen.fetch_add(1, Ordering::Relaxed);
        *self.deferred() = Deferred::default();
        self.memory_path.store(MemoryPath::Unset as u8, Ordering::Relaxed);
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.resource_states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.buffers.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.buffer_writes.store(0, Ordering::Relaxed);
        self.heap_reads_at.store(u64::MAX, Ordering::Relaxed);
        self.untracked_heap_reads.store(false, Ordering::Relaxed);
        self.title_calls.store(0, Ordering::Relaxed);
        self.waited_at.store(u64::MAX, Ordering::Relaxed);
        *self.uav_writes.lock().unwrap_or_else(|e| e.into_inner()) = UavWrites::default();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        self.list.clear_held();
        self.prelude.recycle(&prelude_pool::IDLE);
        self.epilogue.recycle(&prelude_pool::IDLE);
        // SAFETY: the list is not executing.
        let reset = unsafe {
            self.allocator
                .Reset()
                .and_then(|()| self.list.Reset(&self.allocator, None))
        };
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        self.pass_sample.store(0, Ordering::Relaxed);
        if card_clock::active() {
            let mut marks = self.clock_marks();
            marks.clear();
            let sample = card_clock::passes_sampling();
            if sample != 0 {
                self.pass_sample.store(sample, Ordering::Relaxed);
            }
            if card_clock::on() || sample != 0 {
                marks.begin(&self.list);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        if crate::levels::copy_capture() {
            let copy = crate::resource::host_copy(resource)?;
            return self.transition_copy(resource, &copy, wanted);
        }
        if crate::draw::table_cache() && !resource.is_null() {
            let mut rstates = self.resource_states.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((copy, flags, last)) = rstates.get_mut(&(resource as usize))
                && (!crate::levels::on() || crate::resource::is_host_current(resource, copy.id))
            {
                let wanted = legal_for(*flags, wanted);
                // SAFETY: `copy` is held alive inside `states` until list reset.
                let tex = unsafe { &*std::ptr::from_ref(&copy.texture) };
                if *last == wanted {
                    self.track_texture_uav(tex, wanted, wanted);
                    return None;
                }
                let before = std::mem::replace(last, wanted);
                let copy_key = std::sync::Arc::as_ptr(copy) as usize;
                let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = states.get_mut(&copy_key) {
                    entry.1 = wanted;
                }
                self.track_texture_uav(tex, before, wanted);
                return Some((tex, before));
            }
            drop(rstates);
            let copy = crate::resource::host_copy(resource)?;
            if crate::texture::ahead::on() {
                copy.first_use.direct();
            }
            // SAFETY: live resource.
            let flags = unsafe { copy.texture.GetDesc() }.Flags.0 as u32;
            let wanted = legal_for(flags, wanted);
            let copy_key = std::sync::Arc::as_ptr(&copy) as usize;
            let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
            let result = match states.entry(copy_key) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert((wanted, wanted, copy.clone()));
                    self.track_texture_uav(&copy.texture, wanted, wanted);
                    None
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    let before = std::mem::replace(&mut o.get_mut().1, wanted);
                    self.track_texture_uav(&copy.texture, before, wanted);
                    if before != wanted {
                        // SAFETY: `copy` is held alive inside `states` until list reset.
                        Some((unsafe { &*std::ptr::from_ref(&copy.texture) }, before))
                    } else {
                        None
                    }
                }
            };
            drop(states);
            self.resource_states
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(resource as usize, (copy, flags, wanted));
            return result;
        }
        let texture = crate::resource::host_resource(resource)?;
        let copy = crate::resource::host_copy(resource)?;
        if crate::texture::ahead::on() {
            copy.first_use.direct();
        }
        let wanted = legal_state(texture, wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                self.track_texture_uav(texture, wanted, wanted);
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                self.track_texture_uav(texture, before, wanted);
                (before != wanted).then_some((texture, before))
            }
        }
    }

    /// Moves the captured host copy `copy` of `resource` to `wanted` in this
    /// list, keeping `copy` alive inside `states` until list reset.
    pub(crate) fn transition_copy(
        &self,
        resource: crate::object::This,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        if crate::texture::ahead::on() {
            copy.first_use.direct();
        }
        if crate::draw::table_cache() && !resource.is_null() {
            let mut rstates = self.resource_states.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((cached, flags, last)) = rstates.get_mut(&(resource as usize))
                && cached.id == copy.id
            {
                let wanted = legal_for(*flags, wanted);
                // SAFETY: `cached` is held alive inside `states` until list reset.
                let tex = unsafe { &*std::ptr::from_ref(&cached.texture) };
                if *last == wanted {
                    self.track_texture_uav(tex, wanted, wanted);
                    return None;
                }
                let before = std::mem::replace(last, wanted);
                let copy_key = std::sync::Arc::as_ptr(cached) as usize;
                let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = states.get_mut(&copy_key) {
                    entry.1 = wanted;
                }
                self.track_texture_uav(tex, before, wanted);
                return Some((tex, before));
            }
            drop(rstates);
            // SAFETY: live resource.
            let flags = unsafe { copy.texture.GetDesc() }.Flags.0 as u32;
            let wanted = legal_for(flags, wanted);
            let copy_key = std::sync::Arc::as_ptr(copy) as usize;
            let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
            let result = match states.entry(copy_key) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert((wanted, wanted, copy.clone()));
                    self.track_texture_uav(&copy.texture, wanted, wanted);
                    None
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    let before = std::mem::replace(&mut o.get_mut().1, wanted);
                    self.track_texture_uav(&copy.texture, before, wanted);
                    if before != wanted {
                        // SAFETY: `copy` is held alive inside `states` until list reset.
                        Some((unsafe { &*std::ptr::from_ref(&copy.texture) }, before))
                    } else {
                        None
                    }
                }
            };
            drop(states);
            if crate::resource::is_host_current(resource, copy.id) {
                self.resource_states
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(resource as usize, (copy.clone(), flags, wanted));
            }
            return result;
        }
        let wanted = legal_state(&copy.texture, wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                self.track_texture_uav(&copy.texture, wanted, wanted);
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                self.track_texture_uav(&copy.texture, before, wanted);
                (before != wanted).then(|| {
                    // SAFETY: `copy` is held alive inside `states` until list reset.
                    (unsafe { &*std::ptr::from_ref(&copy.texture) }, before)
                })
            }
        }
    }

    /// Reserves `texture` in `self.states` as starting in `COPY_DEST` for a
    /// prelude-batched upload if it has not been used in this list yet.
    /// Returns `false` if `texture` already has state in this list or cannot be
    /// matched to its `HostTexture`, so the caller falls back to recording the
    /// copy on the list itself.
    pub(crate) fn prepare_copy_dest_in_prelude(
        &self,
        resource: crate::object::This,
        copy: Option<&std::sync::Arc<crate::resource::HostTexture>>,
        texture: &ID3D12Resource,
    ) -> bool {
        const COPY_DEST: u32 = 0x400;
        let resolved;
        let copy = match copy {
            Some(c) => c,
            None => {
                let Some(c) = crate::resource::host_copy(resource) else {
                    return false;
                };
                resolved = c;
                &resolved
            }
        };
        if copy.texture.as_raw() != texture.as_raw() {
            return false;
        }
        if crate::texture::ahead::on() {
            copy.first_use.direct();
        }
        // SAFETY: live resource.
        let flags = unsafe { copy.texture.GetDesc() }.Flags.0 as u32;
        let wanted = legal_for(flags, COPY_DEST);
        if wanted != COPY_DEST {
            return false;
        }
        let copy_key = std::sync::Arc::as_ptr(copy) as usize;
        if crate::draw::table_cache() && !resource.is_null() {
            let mut rstates = self.resource_states.lock().unwrap_or_else(|e| e.into_inner());
            let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
            if states.contains_key(&copy_key) {
                return false;
            }
            states.insert(copy_key, (wanted, wanted, copy.clone()));
            if crate::resource::is_host_current(resource, copy.id) {
                rstates.insert(resource as usize, (copy.clone(), flags, wanted));
            }
            return true;
        }
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        if states.contains_key(&copy_key) {
            return false;
        }
        states.insert(copy_key, (wanted, wanted, copy.clone()));
        true
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_state(&copy.texture, wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                self.track_texture_uav(&copy.texture, wanted, wanted);
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                self.track_texture_uav(&copy.texture, before, wanted);
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            self.touch_pass();
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.barriers(&[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => u.writing = true,
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        // shortcut: the depth plane's twin is not drawn into the plane
        // here: the pass sets a pipeline and a target of ours, which a list
        // still recording the title's commands cannot take. This use sees
        // the plane as it was; the pass runs when the list closes
        // (`twins_to_depth`). Counted.
        if copy && !colour && twin.plane.is_some() {
            u.late = true;
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state. Only
    /// for a list that records nothing of the title's afterwards
    /// (`record_plane_pass`).
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        record_plane_pass(self, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        self.profile_operation(card_clock::Command::depth_twin(), || {
            record_twin_copy(&self.list, &depth.texture, twin, colour);
        });
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    fn twins_to_depth(&self) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true) || u.late)
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            // Nothing of the title's is recorded after this: the pass may
            // leave its own pipeline and target set.
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// A draw or dispatch being prepared writes title texture `resource`
    /// through unordered access: if it is of a kind copied back
    /// ([`crate::texback`]), the list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        if !deferred.back_wanted.contains(&(resource as usize)) {
            deferred.back_wanted.push(resource as usize);
        }
    }

    /// Before the list closes: the textures its shaders wrote that are copied
    /// back go into read-back buffers ([`crate::texback::record`]).
    fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        for resource in wanted {
            let resource = resource as crate::object::This;
            let Some(copy) = crate::resource::host_copy(resource) else {
                continue;
            };
            self.settle(&copy, COPY_SOURCE);
            if let Some(back) = self.profile_operation(card_clock::Command::texture_readback(), || {
                crate::texback::record(&self.list, resource, &copy.texture)
            }) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
        }
    }

    /// A title call reached the list: it may record work
    /// ([`crate::barriers::wait_merge`]).
    pub(crate) fn title_call(&self) {
        self.title_calls.fetch_add(1, Ordering::Relaxed);
    }

    /// A wait for every earlier shader write is about to be recorded: false
    /// if `VICTORY_WAIT_MERGE=1` leaves it out (the last one was recorded
    /// with no title call reaching the list since). Either way the list has
    /// waited here.
    pub(crate) fn wait_all_needed(&self) -> bool {
        let calls = self.title_calls.load(Ordering::Relaxed);
        let waited = self.waited_at.swap(calls, Ordering::Relaxed);
        if crate::barriers::wait_merge() && !crate::barriers::merge_needed(calls, waited) {
            crate::barriers::add(crate::barriers::N::Merged, 1);
            return false;
        }
        let mut uav = self.uav_writes.lock().unwrap_or_else(|e| e.into_inner());
        uav.entries.clear();
        uav.unknown = false;
        true
    }

    /// Whether a narrower wait would follow a wait for every earlier shader
    /// write with nothing recorded since (`VICTORY_WAIT_MERGE=1`): then it
    /// orders nothing.
    pub(crate) fn wait_all_merged(&self) -> bool {
        crate::barriers::wait_merge()
            && !crate::barriers::merge_needed(
                self.title_calls.load(Ordering::Relaxed),
                self.waited_at.load(Ordering::Relaxed),
            )
    }

    /// The uses of host copies that follow belong to a new command (draw,
    /// dispatch, argument clamp): see [`BufferStates`].
    pub(crate) fn begin_command(&self) {
        self.buffers.lock().unwrap_or_else(|e| e.into_inner()).next_command();
    }

    pub(crate) fn memory_path(&self) -> MemoryPath {
        match self.memory_path.load(Ordering::Relaxed) {
            n if n == MemoryPath::PagedWrite as u8 => MemoryPath::PagedWrite,
            n if n == MemoryPath::Paged as u8 => MemoryPath::Paged,
            n if n == MemoryPath::Legacy as u8 => MemoryPath::Legacy,
            _ => MemoryPath::Unset,
        }
    }

    pub(crate) fn record_memory_path(&self, path: MemoryPath) {
        self.memory_path.fetch_max(path as u8, Ordering::Relaxed);
    }

    pub(crate) fn continue_after(&self, previous: &Self) {
        self.copy_gen.store(previous.copy_gen().wrapping_add(1), Ordering::Relaxed);
    }

    pub(crate) fn sync_paged_access(&self) {
        if matches!(self.memory_path(), MemoryPath::Unset | MemoryPath::PagedWrite) {
            // SAFETY: a previous draw, possibly in another host list in
            // the same ExecuteCommandLists, may have written any section UAV.
            unsafe { self.barriers(&[global_uav_barrier()]) };
        }
    }

    fn has_page_consumers(&self) -> bool {
        self.deferred().copies.iter().any(|step| !matches!(step, Step::GpuWrite(..)))
    }

    /// Moves a host copy of title memory to `wanted` ([`BUFFER_READ`] or
    /// [`BUFFER_WRITE`]) in this list: see [`BufferStates`].
    pub(crate) fn buffer_state(&self, buffer: &ID3D12Resource, wanted: u32) {
        self.record_buffer_state(buffer, wanted, None, false);
    }

    /// [`HostList::buffer_state`] for a [`crate::shadow::Shadow`] buffer,
    /// recording its title address span and placed-aliasing status.
    pub(crate) fn shadow_buffer_state(&self, shadow: &crate::shadow::Shadow, wanted: u32) {
        let (start, len) = shadow.span();
        let card = shadow.card_resource();
        if let Some(resource) = card.as_ref()
            && let Some(barrier) = crate::vram_pages::alias_barrier(shadow.id(), resource, wanted == BUFFER_WRITE)
        {
            // SAFETY: an open list and two buffers it holds.
            unsafe { self.barriers(&[barrier]) };
        }
        let buffer = card.as_ref().unwrap_or(&shadow.buffer);
        self.record_buffer_state(
            buffer,
            wanted,
            start.checked_add(len).map(|end| (start, end)),
            shadow.in_place(),
        );
    }

    fn record_buffer_state(
        &self,
        buffer: &ID3D12Resource,
        wanted: u32,
        span: Option<(u64, u64)>,
        placed: bool,
    ) {
        if wanted == BUFFER_WRITE {
            self.buffer_writes.fetch_add(1, Ordering::Relaxed);
        }
        let key = buffer.as_raw() as usize;
        let before_state = {
            let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            buffers.update_placed(key, buffer.clone(), wanted, placed)
        };
        if let Some(before) = before_state {
            self.touch_pass();
            let barrier = transition(
                buffer,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a buffer the list holds.
            unsafe { self.barriers(&[barrier]) };
            if before == BUFFER_WRITE && wanted != BUFFER_WRITE {
                self.note_uav_transition_out(key);
            }
        }
        if wanted == BUFFER_WRITE {
            self.note_buffer_uav_write(key, buffer, span, placed);
        }
    }

    fn track_texture_uav(&self, texture: &ID3D12Resource, before: u32, wanted: u32) {
        const UNORDERED_ACCESS: u32 = 0x8;
        let key = texture.as_raw() as usize;
        if before == UNORDERED_ACCESS && wanted != UNORDERED_ACCESS {
            self.note_uav_transition_out(key);
        }
        if wanted == UNORDERED_ACCESS {
            let mut uav = self.uav_writes.lock().unwrap_or_else(|e| e.into_inner());
            if !uav.entries.iter().any(|e| e.key == key) {
                uav.entries.push(UavWriteEntry {
                    key,
                    resource: texture.clone(),
                    is_buffer: false,
                    span: None,
                });
            }
        }
    }

    fn note_buffer_uav_write(
        &self,
        key: usize,
        buffer: &ID3D12Resource,
        span: Option<(u64, u64)>,
        placed: bool,
    ) {
        let mut uav = self.uav_writes.lock().unwrap_or_else(|e| e.into_inner());
        if placed {
            // Overlapping placed buffers share physical memory through distinct
            // ID3D12Resource handles; keep full UAV waits conservative.
            uav.unknown = true;
        }
        if let Some(existing) = uav.entries.iter_mut().find(|e| e.key == key) {
            existing.is_buffer = true;
            if existing.span.is_none() {
                existing.span = span;
            }
        } else {
            uav.entries.push(UavWriteEntry {
                key,
                resource: buffer.clone(),
                is_buffer: true,
                span,
            });
        }
    }

    fn note_uav_transition_out(&self, key: usize) {
        let mut uav = self.uav_writes.lock().unwrap_or_else(|e| e.into_inner());
        uav.entries.retain(|e| e.key != key);
    }

    /// Marks that an untracked UAV write occurred on this list since the last
    /// full wait (used for `memory_ready` guest-memory writes, ambient, or ffx).
    pub(crate) fn note_unknown_uav_write(&self) {
        let mut uav = self.uav_writes.lock().unwrap_or_else(|e| e.into_inner());
        uav.unknown = true;
    }

    /// Resolves a title `barrier_groups` call under `VICTORY_CARD_BARRIERS_LEAN=1`:
    /// emits targeted `uav_barrier_on` only for resources written since the last
    /// wait that cover `barriers`, skips when no matching writes occurred, and
    /// falls back to `GroupWaitAction::Global` whenever unknown writes exist.
    pub(crate) fn resolve_barrier_groups(&self, barriers: Option<&[crate::barriers::Read]>) -> GroupWaitAction {
        let Some(barriers) = barriers else {
            return GroupWaitAction::Global;
        };
        let mut has_global = false;
        let mut has_wait = false;
        for b in barriers {
            if !b.order.waits() {
                continue;
            }
            has_wait = true;
            if b.order == crate::barriers::Order::Unknown {
                return GroupWaitAction::Global;
            }
            if b.kind == crate::barriers::GLOBAL {
                has_global = true;
            } else if b.resource == 0 {
                return GroupWaitAction::Global;
            }
        }
        if !has_wait {
            return GroupWaitAction::None;
        }
        let mut uav = self.uav_writes.lock().unwrap_or_else(|e| e.into_inner());
        if uav.unknown {
            return GroupWaitAction::Global;
        }
        if uav.entries.is_empty() {
            return GroupWaitAction::None;
        }
        if has_global {
            let drained: Vec<ID3D12Resource> = uav.entries.drain(..).map(|e| e.resource).collect();
            return if drained.is_empty() {
                GroupWaitAction::None
            } else {
                GroupWaitAction::Targeted(drained)
            };
        }
        // Map waiting barriers to match indices inside `uav.entries`.
        let mut matched = vec![false; uav.entries.len()];
        let copy_capture = crate::levels::copy_capture() || crate::resource::held_only();
        let match_texture_keys = |t: crate::object::This| -> [Option<usize>; 4] {
            [
                crate::resource::host_resource(t).map(|h| h.as_raw() as usize),
                crate::resource::twin_resource(t).map(|tw| tw.as_raw() as usize),
                crate::resource::twin_plane_resource(t).map(|tw| tw.as_raw() as usize),
                copy_capture
                    .then(|| crate::resource::host_copy(t).map(|c| c.texture.as_raw() as usize))
                    .flatten(),
            ]
        };
        for b in barriers.iter().filter(|b| b.order.waits()) {
            if b.kind == crate::barriers::TEXTURE {
                let t = b.resource as crate::object::This;
                let keys = match_texture_keys(t);
                let alias_keys = crate::resource::alias_of(t).map(match_texture_keys);
                let any_known = keys.iter().any(Option::is_some)
                    || alias_keys.as_ref().is_some_and(|a| a.iter().any(Option::is_some));
                if !any_known {
                    return GroupWaitAction::Global;
                }
                for (i, entry) in uav.entries.iter().enumerate() {
                    if !entry.is_buffer
                        && (keys.contains(&Some(entry.key))
                            || alias_keys.as_ref().is_some_and(|a| a.contains(&Some(entry.key))))
                    {
                        matched[i] = true;
                    }
                }
            } else if !mark_buffer_uav_matches(&uav.entries, &mut matched, b.resource as crate::object::This) {
                return GroupWaitAction::Global;
            }
        }
        drain_matched_uav_entries(&mut uav.entries, &matched)
    }

    /// Resolves legacy buffer barriers (`Barrier` with buffer `first`) into
    /// targeted per-resource UAV waits when all writes are tracked.
    pub(crate) fn resolve_legacy_buffer_barrier(&self, buffers: &[crate::object::This]) -> GroupWaitAction {
        if buffers.is_empty() {
            return GroupWaitAction::None;
        }
        let mut uav = self.uav_writes.lock().unwrap_or_else(|e| e.into_inner());
        if uav.unknown {
            return GroupWaitAction::Global;
        }
        if uav.entries.is_empty() {
            return GroupWaitAction::None;
        }
        let mut matched = vec![false; uav.entries.len()];
        for &res in buffers {
            if !mark_buffer_uav_matches(&uav.entries, &mut matched, res) {
                return GroupWaitAction::Global;
            }
        }
        drain_matched_uav_entries(&mut uav.entries, &matched)
    }

    /// Removes `keys` from tracked pending UAV writes (used when legacy `barrier`
    /// emits explicit resource UAV/transition barriers).
    pub(crate) fn clear_uav_write_keys(&self, keys: &[usize], global: bool) {
        let mut uav = self.uav_writes.lock().unwrap_or_else(|e| e.into_inner());
        if global {
            uav.entries.clear();
            uav.unknown = false;
        } else if !keys.is_empty() {
            uav.entries.retain(|e| !keys.contains(&e.key));
        }
    }

    /// How many times so far this recording asked for a host copy in the
    /// write state ([`HostList::buffer_state`] with [`BUFFER_WRITE`]): a
    /// count that moves whenever anything recorded may write a buffer.
    pub(crate) fn writes_so_far(&self) -> u64 {
        self.buffer_writes.load(Ordering::Relaxed)
    }

    pub(crate) fn mark_untracked_heap_reads(&self) {
        self.untracked_heap_reads.store(true, Ordering::Relaxed);
    }

    fn has_untracked_heap_reads(&self) -> bool {
        self.untracked_heap_reads.load(Ordering::Relaxed)
    }

    fn uses_any_buffer(&self, raws: &[usize]) -> bool {
        !raws.is_empty() && self.buffers.lock().unwrap_or_else(|e| e.into_inner()).contains_any(raws)
    }

    /// Whether heap buffer read states must be (re-)applied on this list.
    pub(crate) fn needs_heap_reads(&self) -> bool {
        heap_sync_needed(
            self.buffer_writes.load(Ordering::Relaxed),
            self.heap_reads_at.load(Ordering::Relaxed),
        )
    }

    /// Transitions any host buffers previously placed in [`BUFFER_WRITE`] on
    /// this list into [`BUFFER_READ`] for subsequent indexed heap reads.
    pub(crate) fn sync_heap_reads(&self) {
        if heap_write_index() && !self.needs_heap_reads() {
            return;
        }
        let writes = self.buffer_writes.load(Ordering::Relaxed);
        let (barriers, kept_write) = self
            .buffers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sync_written_to_read();
        if !barriers.is_empty() {
            self.touch_pass();
            let raw: Vec<D3D12_RESOURCE_BARRIER> = barriers
                .iter()
                .map(|(b, before)| {
                    transition(
                        b,
                        D3D12_RESOURCE_STATES(*before as i32),
                        D3D12_RESOURCE_STATES(BUFFER_READ as i32),
                    )
                })
                .collect();
            // SAFETY: an open list and buffers the list holds.
            unsafe { self.barriers(&raw) };
            for (b, _) in &barriers {
                self.note_uav_transition_out(b.as_raw() as usize);
            }
        }
        if !kept_write {
            self.heap_reads_at.store(writes, Ordering::Relaxed);
        }
    }
}

fn mark_buffer_uav_matches(entries: &[UavWriteEntry], matched: &mut [bool], res: crate::object::This) -> bool {
    let Some((ptr, len)) = crate::resource::buffer_bytes(res) else {
        return false;
    };
    let b_start = ptr as u64;
    let Some(b_end) = b_start.checked_add(len.max(1)) else {
        return false;
    };
    for (i, entry) in entries.iter().enumerate() {
        if !entry.is_buffer {
            continue;
        }
        let overlaps = match entry.span {
            Some((e_start, e_end)) => e_start < b_end && b_start < e_end,
            None => true,
        };
        if overlaps {
            matched[i] = true;
        }
    }
    true
}

fn drain_matched_uav_entries(entries: &mut Vec<UavWriteEntry>, matched: &[bool]) -> GroupWaitAction {
    let mut targets = Vec::new();
    let mut i = 0usize;
    entries.retain(|entry| {
        let take = matched[i];
        i += 1;
        if take {
            targets.push(entry.resource.clone());
            false
        } else {
            true
        }
    });
    if targets.is_empty() {
        GroupWaitAction::None
    } else {
        GroupWaitAction::Targeted(targets)
    }
}

struct PreludePlan {
    detiles: Vec<std::sync::Arc<crate::texture::Staging>>,
    batched_detiles: Vec<(std::sync::Arc<crate::texture::Staging>, ID3D12Resource)>,
    syncs: Vec<(std::sync::Arc<crate::resource::HostTexture>, std::sync::Arc<crate::resource::Twin>, bool)>,
    to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
    _keep: Vec<ID3D12Resource>,
}

// SAFETY: D3D12 resources and barrier pointers in `PreludePlan` are kept alive by
// `_keep` and the owning `HostList` until `submit` finishes recording and sending.
unsafe impl Send for PreludePlan {}

struct SendCmdList(Option<ID3D12CommandList>);
// SAFETY: a closed D3D12 command list is free-threaded.
unsafe impl Send for SendCmdList {}

impl HostList {
    fn prelude_plan(&self, carry: Option<&mut crate::barriers::Carry<ID3D12Resource>>) -> Option<PreludePlan> {
        let mut placed = std::collections::HashSet::new();
        self.prelude_plan_with(carry, &mut placed, &[])
    }

    fn prelude_plan_with(
        &self,
        carry: Option<&mut crate::barriers::Carry<ID3D12Resource>>,
        placed_carried: &mut std::collections::HashSet<usize>,
        future: &[&HostList],
    ) -> Option<PreludePlan> {
        let _plan_timing = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitPreludePlan);
        // Textures detiled on the card, from what the refreshes just left
        // in their staging buffers.
        let (detiles, batched_detiles, has_raw_memory) = {
            let deferred = self.deferred();
            (
                deferred.detiles.clone(),
                deferred.batched_detiles.clone(),
                deferred.raw_copies.directory != 0,
            )
        };
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(
                        &texture.texture,
                        host_state(real),
                        host_state(state),
                    ));
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(state),
                            host_state(real),
                        ));
                    }
                }
            }
        }
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = copying.get(key).copied().unwrap_or(real);
            if real != *first {
                Some(transition(&copy.texture, host_state(real), host_state(*first)))
            } else if crate::barriers::lean() && real == 0x8 {
                // Texture carried in UNORDERED_ACCESS from an earlier list into
                // UNORDERED_ACCESS here: emit a per-resource UAV barrier so this
                // list's barrier tracking has no un-ordered prior UAV writes.
                Some(uav_barrier_on(&copy.texture))
            } else {
                None
            }
        }));
        drop(states);
        let mut keep: Vec<ID3D12Resource> = Vec::new();
        let rest = prep_rest();
        let common = D3D12_RESOURCE_STATE_COMMON.0 as u32;
        let (firsts_vec, lasts_vec) = {
            let buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            let one_by_one = buffers.firsts().filter(|&(_, f)| f != common).count()
                + buffers.lasts().filter(|&(_, l)| l != common).count();
            crate::barriers::add(crate::barriers::N::BufferOneByOne, one_by_one as u64);
            if carry.is_some() {
                placed_carried.extend(buffers.placed.iter().copied());
                let firsts: Vec<(usize, ID3D12Resource, u32)> = buffers
                    .firsts()
                    .map(|(b, first)| (b.as_raw() as usize, b.clone(), first))
                    .collect();
                let lasts: Vec<(usize, ID3D12Resource, u32)> = buffers
                    .lasts()
                    .map(|(b, last)| (b.as_raw() as usize, b.clone(), last))
                    .collect();
                (firsts, lasts)
            } else {
                if rest {
                    let mut starts = 0u64;
                    for (b, first) in buffers.firsts() {
                        if first != common {
                            barriers.push(transition(b, host_state(common), host_state(first)));
                            starts += 1;
                        }
                    }
                    crate::barriers::add(crate::barriers::N::BufferStarts, starts);
                } else {
                    let carried: Vec<(ID3D12Resource, u32, u32)> = buffers
                        .firsts()
                        .map(|(b, first)| (b.clone(), common, first))
                        .filter(|&(_, from, to)| from != to)
                        .collect();
                    crate::barriers::add(crate::barriers::N::BufferStarts, carried.len() as u64);
                    for (b, from, to) in carried {
                        barriers.push(transition(&b, host_state(from), host_state(to)));
                        keep.push(b);
                    }
                }
                (Vec::new(), Vec::new())
            }
        };
        if let Some(carry) = carry {
            let safe_future_end = future
                .iter()
                .position(|l| l.deferred().raw_copies.directory != 0)
                .unwrap_or(future.len());
            let safe_future = &future[..safe_future_end];
            let (moves, waits) = carry.list_written_stay(
                firsts_vec.into_iter(),
                lasts_vec.into_iter(),
                common,
                BUFFER_READ,
                Some(BUFFER_WRITE),
                |key| !has_raw_memory && !placed_carried.contains(&key),
                |key| {
                    !has_raw_memory
                        && !placed_carried.contains(&key)
                        && safe_future.iter().find_map(|l| {
                            l.buffers
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .first_state(key)
                        }) == Some(BUFFER_READ)
                },
            );
            crate::barriers::add(crate::barriers::N::BufferStarts, moves.len() as u64);
            for (b, from, to) in moves {
                barriers.push(transition(&b, host_state(from), host_state(to)));
                keep.push(b);
            }
            // Carried in unordered access from the list before into this one's
            // unordered access: a wait for the earlier writes
            // ([`crate::barriers::Carry::list_written`]).
            for b in waits {
                barriers.push(uav_barrier_on(&b));
                keep.push(b);
            }
        }
        if barriers.is_empty() && syncs.is_empty() && detiles.is_empty() && batched_detiles.is_empty() {
            return None;
        }
        Some(PreludePlan {
            detiles,
            batched_detiles,
            syncs,
            to_copy,
            barriers,
            _keep: keep,
        })
    }

    fn prelude_record(&self, plan: &PreludePlan) -> Option<ID3D12CommandList> {
        self.prelude_record_with(plan, None)
    }

    fn prelude_record_with(&self, plan: &PreludePlan, extra: Option<&mut Vec<ExtraPrelude>>) -> Option<ID3D12CommandList> {
        let _rec_timing = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitPreludeRecord);
        let record_into = |(allocator, list): &Prelude| -> Option<ID3D12CommandList> {
            // SAFETY: the prelude is not executing (every submission is waited
            // for); the textures are live.
            let sample = self.profile_sample();
            let mut marks = self.clock_marks();
            let recorded = unsafe {
                allocator.Reset().and_then(|()| {
                    list.Reset(allocator, None)?;
                    let from = marks.mark_sampled(list, sample);
                    if !plan.to_copy.is_empty() {
                        list.ResourceBarrier(&plan.to_copy);
                    }
                    for (depth, twin, colour) in &plan.syncs {
                        record_twin_copy(list, &depth.texture, twin, *colour);
                    }
                    if !plan.barriers.is_empty() {
                        list.ResourceBarrier(&plan.barriers);
                    }
                    let from = marks.part_sampled(list, from, card_clock::Kind::Prelude, sample);
                    if !plan.detiles.is_empty() || !plan.batched_detiles.is_empty() {
                        for staging in &plan.detiles {
                            staging.record_detile(list);
                        }
                        if !plan.batched_detiles.is_empty() {
                            crate::texture::record_batched_detiles(self, list, &plan.batched_detiles);
                        }
                        marks.part_sampled(list, from, card_clock::Kind::Detile, sample);
                    }
                    list.Close()
                })
            };
            drop(marks);
            if let Err(e) = recorded {
                fail(format_args!("a host state prelude did not record ({e})"));
            }
            list.cast().ok()
        };
        if let Some(extras) = extra {
            let Some(p) = prelude_pool::IDLE.take_with(|| host().and_then(Host::make_prelude)) else {
                fail(format_args!("no host list for a repeated list's state prelude"));
            };
            let cmd = record_into(&p);
            extras.push(ExtraPrelude(Some(p)));
            cmd
        } else {
            let Some(recorded) = self.prelude.record(&prelude_pool::IDLE, record_into) else {
                fail(format_args!("no host list for a state prelude"));
            };
            recorded
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind.
    ///
    /// With `carry` (`VICTORY_BUFFERS_STAY=1`) the buffers come from the
    /// states the lists before it in the submission left them in, not from
    /// common, and this list's last states are carried on.
    fn prelude_with(
        &self,
        carry: Option<&mut crate::barriers::Carry<ID3D12Resource>>,
        placed_carried: &mut std::collections::HashSet<usize>,
        future: &[&HostList],
        extra: Option<&mut Vec<ExtraPrelude>>,
    ) -> Option<ID3D12CommandList> {
        let _prelude_timing = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitPrelude);
        let plan = self.prelude_plan_with(carry, placed_carried, future)?;
        self.prelude_record_with(&plan, extra)
    }

    /// With `VICTORY_BUFFERS_STAY=1`, after a carried segment or the last list
    /// of a submission: the list that moves the buffers `carry` holds back to common.
    fn epilogue_with(
        &self,
        carry: &mut crate::barriers::Carry<ID3D12Resource>,
        extra: Option<&mut Vec<ExtraPrelude>>,
    ) -> Option<ID3D12CommandList> {
        let back = carry.end(D3D12_RESOURCE_STATE_COMMON.0 as u32);
        if back.is_empty() {
            return None;
        }
        crate::barriers::add(crate::barriers::N::BufferEnds, back.len() as u64);
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = back
            .iter()
            .map(|(b, from, to)| transition(b, D3D12_RESOURCE_STATES(*from as i32), D3D12_RESOURCE_STATES(*to as i32)))
            .collect();
        let record_into = |(allocator, list): &Prelude| -> Option<ID3D12CommandList> {
            // SAFETY: the epilogue is not executing (every submission of the
            // list is waited for before it is submitted again); the buffers are
            // held by the lists of the submission until they are reset.
            let recorded = unsafe {
                allocator.Reset().and_then(|()| {
                    list.Reset(allocator, None)?;
                    list.ResourceBarrier(&barriers);
                    list.Close()
                })
            };
            if let Err(e) = recorded {
                fail(format_args!("a host list moving buffers back to common did not record ({e})"));
            }
            list.cast().ok()
        };
        let recorded = if let Some(extras) = extra {
            let Some(p) = prelude_pool::IDLE.take_with(|| host().and_then(Host::make_prelude)) else {
                fail(format_args!("no host list for a repeated list's state epilogue"));
            };
            let cmd = record_into(&p);
            extras.push(ExtraPrelude(Some(p)));
            cmd
        } else {
            let Some(recorded) = self.epilogue.record(&prelude_pool::IDLE, record_into) else {
                fail(format_args!("no host list to move buffers back to common after a submission"));
            };
            recorded
        };
        drop(back);
        recorded
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.after.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.coming.lock().unwrap_or_else(|e| e.into_inner()).is_none()
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Generation counter incremented whenever title-memory writes (`defer_copy`,
    /// `defer`, `reset`) clear `deferred.refreshed`.
    pub(crate) fn copy_gen(&self) -> u64 {
        self.copy_gen.load(Ordering::Relaxed)
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        self.copy_gen.fetch_add(1, Ordering::Relaxed);
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.invalidate_refreshes();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    #[allow(dead_code)] // every caller now says what kind of memory it fills
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, card_steps::FillTo::Cpu));
    }

    /// As [`HostList::defer_fill`], for upload memory that only descriptor
    /// slot `index` of the host heap behind title heap `heap` shows (a
    /// constant buffer of a table made for the draw); `held`: the slot was
    /// made with `constant_held`.
    /// `buffer`, `gpu`, `size`: the resource and view the slot is made with here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn defer_constants(
        &self,
        dst: *mut u8,
        src: *const u8,
        len: usize,
        heap: usize,
        index: u32,
        held: bool,
        buffer: Option<ID3D12Resource>,
        gpu: u64,
        size: u32,
    ) {
        let to = if card_steps::stage() > 0 {
            card_steps::FillTo::Slot { heap, index, held, buffer, gpu, size, moved: std::sync::atomic::AtomicBool::new(false) }
        } else {
            card_steps::FillTo::Cpu
        };
        self.deferred().copies.push(Step::Fill(dst as usize, src as usize, len, to));
    }

    /// As [`HostList::defer_fill`], for the beginning of `buffer`, made by
    /// [`HostList::upload_card`] (a texture upload's source).
    pub(crate) fn defer_fill_buffer(&self, buffer: &ID3D12Resource, dst: *mut u8, src: *const u8, len: usize) {
        let to = if card_steps::stage() > 1 {
            card_steps::FillTo::Buffer(buffer.clone())
        } else {
            card_steps::FillTo::Upload
        };
        self.deferred().copies.push(Step::Fill(dst as usize, src as usize, len, to));
    }

    /// As [`HostList::defer_fill`], for scratch memory a root constant
    /// buffer view names (the kind is told apart for the frame line).
    pub(crate) fn defer_fill_root(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, card_steps::FillTo::Root));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        self.deferred().refresh(shadow, address, len);
    }

    /// Records a run of watched heap buffer spans while holding the list's
    /// deferred lock once. Callers keep the same range order and copy epoch
    /// as for individual refreshes. `ranges` only reads the local span map.
    pub(crate) fn defer_heap_refreshes<'a>(
        &self,
        ranges: impl Iterator<Item = &'a crate::descriptor::host::HeapBufferRange>,
    ) {
        let mut deferred = self.deferred();
        for (shadow, from, to) in ranges {
            let len = (to - from).min(shadow.left(*from));
            deferred.refresh(shadow, *from as usize, len as usize);
        }
    }

    /// Shaders of the list may write `[address, address + len)` of title
    /// memory used in place ([`placed_writes_wait`]).
    pub(crate) fn defer_placed_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        if len > 0 {
            self.deferred().placed_writes.push(PlacedWrite {
                range: (address, address + len),
                shadow: card_steps::placed().then(|| shadow.clone()),
            });
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        self.deferred()
            .copies
            .push(Step::GpuWrite(shadow.clone(), address, len));
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, cap: u64, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, cap, dst as usize, [row, rows, pitch]));
    }

    /// Runs `work` when the list's read-backs land in title memory.
    #[allow(dead_code)]
    pub(crate) fn defer_after(&self, work: impl Fn() + Send + 'static) {
        self.deferred().after.push(Box::new(work));
    }

    /// Tracks which raw-memory directory slots `[read..count)` and `[written..count)`
    /// this list still needs to refresh / declare writable.
    pub(crate) fn raw_memory_ranges(
        &self,
        directory: &ID3D12Resource,
        revision: u64,
        count: usize,
        writes: bool,
    ) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        let mut deferred = self.deferred();
        let id = windows::core::Interface::as_raw(directory) as usize;
        if deferred.raw_copies.directory != id {
            deferred.kept.push(directory.clone().into());
        }
        if deferred.raw_copies.directory != id || deferred.raw_copies.revision != revision {
            deferred.raw_copies = RawCopyCoverage {
                directory: id,
                revision,
                ..Default::default()
            };
        }
        deferred.raw_copies.advance(count, writes)
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset (taken from the shared upload pool and returned on reset).
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data, cap) = host.take_upload(size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), data as usize, cap, size, true);
        Some((buffer, data))
    }

    /// As [`HostList::upload`], with `VICTORY_CARD_STEPS=2` in memory the
    /// card can write too ([`card_steps`]: the fill may be done there).
    pub(crate) fn upload_card(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if card_steps::stage() < 2 {
            return self.upload(host, size);
        }
        let (buffer, data) = host.shared_buffer(size)?;
        name(&buffer, || format!("list upload (card-writable) {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), data as usize, size, size, false);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (_, gpu, data) = self.scratch_at(len, false)?;
        Some((gpu, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold as a resource view.
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, gpu, data) = self.scratch_at(len, true)?;
        Some((buffer?, gpu, data))
    }

    fn scratch_at(&self, len: u64, need_buffer: bool) -> Option<(Option<ID3D12Resource>, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data, cap) = host.take_upload(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let kept = need_buffer.then(|| buffer.clone());
            self.deferred().hold_upload(buffer, data as usize, cap, len, true);
            return Some((kept, gpu, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let chunk = &s.chunks[s.current].0;
        let (data, gpu) = (chunk.data, chunk.gpu);
        let kept = need_buffer.then(|| chunk.buffer.clone());
        let at = s.used;
        s.used += len;
        Some((kept, gpu + at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all): taken, then zeroed.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                // And of its indirect compute records: the largest x asked
                // for, and how many asked for more than a dispatch runs.
                let (widest, cut) = (words.add(3).read_volatile(), words.add(4).read_volatile());
                COMPUTE_GROUPS[0].fetch_max(u64::from(widest), Ordering::Relaxed);
                COMPUTE_GROUPS[1].fetch_add(u64::from(cut), Ordering::Relaxed);
                for k in 0..5 {
                    words.add(k).write_volatile(0);
                }
            }), (0, 0)));
        }
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() })
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        let buffer = host()?.uav_buffer(alloc)?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            if crate::indirect::carry_scratch() {
                self.indirect_scratch_common(&old_buf);
            }
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    pub(crate) fn indirect_scratch_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    pub(crate) fn indirect_scratch_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// A list leaves scratch in COMMON for future executions of its recording.
    fn indirect_scratch_common(&self, scratch: &ID3D12Resource) {
        let readable = std::mem::take(&mut self.deferred().indirect_readable);
        if readable != 0 {
            debug_assert_eq!(readable, scratch.as_raw() as usize);
            self.flush_pass();
            if self.profile_sample() != 0 {
                self.profile_operation(card_clock::Command::BarrierGroup, || {
                    crate::indirect::done_on(&self.list, scratch);
                });
            } else {
                crate::indirect::record_done_transition();
                // SAFETY: an open list and a live scratch buffer in INDIRECT_ARGUMENT.
                unsafe {
                    self.barriers(&[transition(
                        scratch,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_COMMON,
                    )])
                };
            }
        }
    }

    /// Allocates a region in a device-local scratch buffer for the next batched
    /// clamp pass, returning the buffer, the region's byte offset, and the
    /// buffer's current resource state (`COMMON` on first use in a recording,
    /// `INDIRECT_ARGUMENT` for subsequent batches in the same buffer).
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::indirect::batch::{JOBS, SLOT};
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, i) = ((args.1 / BATCHES) as usize, args.1 % BATCHES);
        if buffer == args.0.len() {
            let size = u64::from(BATCHES * JOBS * SLOT);
            let made = host()?.uav_buffer(size)?;
            name(&made, || format!("indirect batches {size:#x}"));
            args.0.push(made);
        }
        args.1 += 1;
        let state = if i == 0 {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        };
        Some((args.0[buffer].clone(), i * JOBS * SLOT, state))
    }

    /// Transitions batch scratch buffers used in this recording back to `COMMON`
    /// before closing the command list.
    fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let used = std::mem::take(&mut args.1).div_ceil(BATCHES) as usize;
        if used > 0 {
            crate::indirect::record_transitions(used as u64);
            let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
                .iter()
                .map(|b| transition(b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
                .collect();
            // SAFETY: an open list and live buffers left in `INDIRECT_ARGUMENT`.
            unsafe { self.barriers(&barriers) };
        }
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    pub(crate) fn alias_copied(&self, to: &ID3D12Resource, from: &ID3D12Resource) -> bool {
        self.deferred().alias_copies.get(&(to.as_raw() as usize)) == Some(&(from.as_raw() as usize))
    }

    pub(crate) fn note_alias_copy(&self, to: &ID3D12Resource, from: &ID3D12Resource) {
        self.deferred().alias_copies.insert(to.as_raw() as usize, from.as_raw() as usize);
    }

    pub(crate) fn indexed_texture_prepared(&self, handle: u64, key: u64) -> bool {
        self.deferred().indexed_textures.contains(&(handle, key))
    }

    pub(crate) fn note_indexed_texture_prepared(&self, handle: u64, key: u64) {
        self.deferred().indexed_textures.insert((handle, key));
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        self.copy_gen.fetch_add(1, Ordering::Relaxed);
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.invalidate_refreshes();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (0, 0)));
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(&self, from: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (from, from + len)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging, TextureRefresh::Check));
    }

    /// Refreshes the staging buffer used by a recorded GPU texture copy.
    pub(crate) fn defer_texture_upload(&self, staging: std::sync::Arc<crate::texture::Staging>, baking: bool) {
        let mode = if baking { TextureRefresh::Bake } else { TextureRefresh::Upload };
        self.deferred().copies.push(Step::Texture(staging, mode));
    }

    /// Detiles a texture's staging buffer on the card in the list's
    /// prelude, at every submission, after the refreshes.
    pub(crate) fn defer_detile(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().detiles.push(staging);
    }

    /// Detiles and copies an eligible 2D texture in the list's prelude as part
    /// of a shared scratch batch (`VICTORY_DETILE_BATCH=1`).
    pub(crate) fn defer_batched_detile(
        &self,
        staging: std::sync::Arc<crate::texture::Staging>,
        texture: ID3D12Resource,
    ) {
        self.deferred().batched_detiles.push((staging, texture));
    }

    /// Checks a texture's content hash / write-watch at submission when its
    /// staging buffer was dropped after upload.
    pub(crate) fn defer_texture_check(&self, history: std::sync::Arc<crate::texture::History>) {
        self.deferred().copies.push(Step::TextureCheck(history));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    ///
    /// Copies and fills that `taken` names (by their place) are left out:
    /// they are done on the card ([`card_steps`]).
    fn run_deferred(&self, batch: &mut Batch, taken: &dyn Fn(usize) -> bool) {
        use crate::record_timing::{Scope, Stage};
        let _steps = Scope::begin(Stage::SubmitDeferredSteps);
        let rest = prep_rest();
        // With `wide_textures`: texture refreshes waiting to run together,
        // done before any step that writes title memory or our copies.
        let mut textures: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
        let deferred = self.deferred();
        let steps = &deferred.copies;
        let workers = fills::fill_workers();
        // The steps up to here were done as part of a run of fills/copies.
        let mut ran_to = 0;
        for (i, step) in steps.iter().enumerate() {
            if i < ran_to {
                continue;
            }
            if matches!(step, Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            if !rest
                && !textures.is_empty()
                && !matches!(step, Step::Texture(..) | Step::TextureCheck(_) | Step::Refresh(..) | Step::Fill(..))
            {
                run_textures(std::mem::take(&mut textures));
            }
            match step {
                Step::Copy(..) if rest => {
                    ran_to = Self::run_deferred_copy_rest(batch, steps, i, taken);
                }
                &Step::Copy(dst, src, len) => Self::run_deferred_copy(batch, dst, src, len),
                &Step::Fill(dst, src, len, ref to) if rest => {
                    Self::run_deferred_fill_rest(batch, dst, src, len, to);
                }
                Step::Fill(..) if workers > 1 => {
                    ran_to = Self::run_deferred_fill_workers(batch, steps, i, workers, taken);
                }
                &Step::Fill(dst, src, len, ref to) => Self::run_deferred_fill(batch, dst, src, len, to),
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::copystat::add(crate::copystat::C::Refreshes, 1);
                        crate::copystat::add(crate::copystat::C::RefreshBytes, *len as u64);
                    }
                    let t_ref = batch.step_timing.refresh_add.enter(batch.measure_deferred);
                    batch.add(shadow, *address, *len);
                    batch.step_timing.refresh_add.exit(t_ref);
                }
                Step::Run(work) => Self::run_deferred_run_or_host(batch, &**work, true, rest),
                Step::Host(work, _) => Self::run_deferred_run_or_host(batch, &**work, false, rest),
                Step::GpuWrite(shadow, address, len) => {
                    Self::run_deferred_gpu_write(batch, shadow, *address, *len);
                }
                Step::Texture(staging, mode) => {
                    Self::run_deferred_texture(batch, staging, *mode, rest, &mut textures);
                }
                Step::TextureCheck(history) => {
                    Self::run_deferred_texture_check(batch, history, rest, &mut textures);
                }
            }
        }
        if rest {
            batch.launch_tex_queue();
            let launch_end = if batch.lean {
                batch.pending_fill_bytes >= (32 << 10) || batch.pending_fills.len() >= 256
            } else {
                batch.pending_fills.len() >= 16 || batch.pending_fill_bytes >= (16 << 10)
            };
            if launch_end {
                batch.launch_pending_fills();
            }
        } else if !textures.is_empty() {
            run_textures(textures);
        }
        batch.flush_step_timings();
    }

    fn run_deferred_copy_rest(batch: &mut Batch, steps: &[Step], start: usize, taken: &dyn Fn(usize) -> bool) -> usize {
        use crate::record_timing::{PrepRestStat, Scope, Stage, add_prep_rest};
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        let copy_setup_began = batch.measure_deferred.then(std::time::Instant::now);
        let mut copy_excluded_ns = 0u64;
        batch.cpu_ops_scratch.clear();
        batch.cpu_writes_scratch.clear();
        batch.cpu_reads_scratch.clear();
        let mut ran_to = start;
        let mut total_bytes = 0usize;
        while let Some(s) = steps.get(ran_to) {
            if matches!(s, Step::Copy(..) | Step::Fill(..)) && taken(ran_to) {
                ran_to += 1;
                continue;
            }
            match *s {
                Step::Copy(c_dst, c_src, c_len) => {
                    let ok = if batch.cpu_ops_scratch.is_empty() {
                        // A single Copy handles self-overlap via ReadProcessMemory/safecopy.
                        let Some(d_end) = c_dst.checked_add(c_len) else { break };
                        let Some(s_end) = c_src.checked_add(c_len) else { break };
                        if c_len > 0 {
                            batch.cpu_writes_scratch.insert_disjoint(c_dst, d_end);
                            batch.cpu_reads_scratch.insert_merged(c_src, s_end);
                        }
                        true
                    } else {
                        fills::can_add_independent(
                            &mut batch.cpu_writes_scratch,
                            &mut batch.cpu_reads_scratch,
                            c_dst,
                            c_src,
                            c_len,
                        )
                    };
                    if !ok {
                        break;
                    }
                    copy_excluded_ns += batch.join_tex_overlapping(c_dst, c_len);
                    copy_excluded_ns += batch.join_fills_conflicting(c_dst, c_src, c_len);
                    {
                        let pf_began = batch.measure_deferred.then(std::time::Instant::now);
                        let flush_ns = batch.title_written_at(c_dst, c_len);
                        copy_excluded_ns += flush_ns;
                        if let Some(b) = pf_began {
                            crate::record_timing::add(
                                Stage::SubmitDeferredCopyPreFlush,
                                b.elapsed().as_nanos() as u64,
                            );
                        }
                    }
                    batch.cpu_ops_scratch.push(fills::CpuOp::Copy {
                        dst: c_dst,
                        src: c_src,
                        len: c_len,
                    });
                    total_bytes += c_len;
                    ran_to += 1;
                }
                Step::Fill(f_dst, f_src, f_len, ref to) => {
                    if !fills::can_add_independent(
                        &mut batch.cpu_writes_scratch,
                        &mut batch.cpu_reads_scratch,
                        f_dst,
                        f_src,
                        f_len,
                    ) {
                        break;
                    }
                    copy_excluded_ns += batch.join_fills_conflicting(f_dst, f_src, f_len);
                    to.on_cpu();
                    crate::port::filled(f_src, f_len);
                    batch.cpu_ops_scratch.push(fills::CpuOp::Fill {
                        dst: f_dst,
                        src: f_src,
                        len: f_len,
                    });
                    total_bytes += f_len;
                    ran_to += 1;
                }
                _ => break,
            }
        }
        if let Some(b) = copy_setup_began {
            crate::record_timing::add(
                Stage::SubmitDeferredCopySetup,
                (b.elapsed().as_nanos() as u64).saturating_sub(copy_excluded_ns),
            );
        }
        let op_count = batch.cpu_ops_scratch.len();
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, op_count as u64);
            add(C::CopyBytes, total_bytes as u64);
        }
        let started = std::time::Instant::now();
        let _copy = Scope::begin_if(Stage::SubmitDeferredCopy, batch.measure_deferred);
        let _cpu_copy = Scope::begin_if(Stage::SubmitDeferredCpuCopy, batch.measure_deferred);
        if op_count <= 1 {
            for op in batch.cpu_ops_scratch.drain(..) {
                op.run();
            }
        } else {
            let ops = std::mem::take(&mut batch.cpu_ops_scratch);
            let threads = fills::run_cpu_ops_parallel(ops);
            if threads > 1 {
                add_prep_rest(PrepRestStat::CopyFillBatches, 1);
                add_prep_rest(PrepRestStat::CopyFillOps, op_count as u64);
            }
        }
        let copy_us = started.elapsed().as_micros() as u64;
        crate::record_timing::add_since(Stage::SubmitCopyFill, Some(started));
        PREPARING[0].fetch_add(copy_us, Ordering::Relaxed);
        PREPARING[1].fetch_add(total_bytes as u64, Ordering::Relaxed);
        ran_to
    }

    fn run_deferred_copy(batch: &mut Batch, dst: usize, src: usize, len: usize) {
        use crate::record_timing::{Scope, Stage};
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, 1);
            add(C::CopyBytes, len as u64);
        }
        {
            let pf_began = batch.measure_deferred.then(std::time::Instant::now);
            let flush_ns = batch.title_written_at(dst, len);
            if let Some(b) = pf_began {
                let elapsed = b.elapsed().as_nanos() as u64;
                crate::record_timing::add(Stage::SubmitDeferredCopyPreFlush, elapsed);
                crate::record_timing::add(
                    Stage::SubmitDeferredCopySetup,
                    elapsed.saturating_sub(flush_ns),
                );
            }
        }
        let started = std::time::Instant::now();
        let _copy = Scope::begin_if(Stage::SubmitDeferredCopy, batch.measure_deferred);
        let _cpu_copy = Scope::begin_if(Stage::SubmitDeferredCpuCopy, batch.measure_deferred);
        crate::port::copied(dst, src, len);
        if crate::descriptor::in_shader_heap(dst, len) {
            crate::port_journal::prep_wrote();
        }
        copy_mapped(dst as *mut u8, src as *const u8, len, true);
        // With the submission's one asking: the journal learns it.
        crate::watch::wrote(dst, len);
        let copy_us = started.elapsed().as_micros() as u64;
        crate::record_timing::add_since(Stage::SubmitCopyFill, Some(started));
        PREPARING[0].fetch_add(copy_us, Ordering::Relaxed);
        PREPARING[1].fetch_add(len as u64, Ordering::Relaxed);
    }

    fn run_deferred_fill_rest(
        batch: &mut Batch,
        dst: usize,
        src: usize,
        len: usize,
        to: &card_steps::FillTo,
    ) {
        use crate::record_timing::{Scope, Stage};
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        let t_fill = batch.step_timing.fill_setup.enter(batch.measure_deferred);
        to.on_cpu();
        crate::port::filled(src, len);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, 1);
            add(C::CopyBytes, len as u64);
        }
        let independent = fills::can_add_independent(
            &mut batch.pending_fill_writes,
            &mut batch.pending_fill_reads,
            dst,
            src,
            len,
        ) && !batch.in_flight_fills_overlap(dst, src, len);
        if !independent {
            batch.step_timing.fill_setup.exit(t_fill);
            batch.flush_pending_fills_sync();
            batch.join_fills_conflicting(dst, src, len);
            let started = std::time::Instant::now();
            let _copy = Scope::begin_if(Stage::SubmitDeferredCopy, batch.measure_deferred);
            let _fill = Scope::begin_if(Stage::SubmitDeferredFill, batch.measure_deferred);
            copy_mapped(dst as *mut u8, src as *const u8, len, false);
            let copy_us = started.elapsed().as_micros() as u64;
            crate::record_timing::add_since(Stage::SubmitCopyFill, Some(started));
            PREPARING[0].fetch_add(copy_us, Ordering::Relaxed);
            PREPARING[1].fetch_add(len as u64, Ordering::Relaxed);
        } else {
            batch.pending_fills.push(fills::Fill { dst, src, len });
            batch.pending_fill_bytes += len;
            batch.step_timing.fill_setup.exit(t_fill);
            let launch_now = if batch.lean {
                batch.pending_fill_bytes >= (64 << 10) || batch.pending_fills.len() >= 256
            } else {
                batch.pending_fills.len() >= 64 || batch.pending_fill_bytes >= (64 << 10)
            };
            if launch_now {
                batch.launch_pending_fills();
            }
        }
    }

    fn run_deferred_fill_workers(
        batch: &Batch,
        steps: &[Step],
        start: usize,
        workers: usize,
        taken: &dyn Fn(usize) -> bool,
    ) -> usize {
        use crate::record_timing::{Scope, Stage};
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        let started = std::time::Instant::now();
        let _copy = Scope::begin_if(Stage::SubmitDeferredCopy, batch.measure_deferred);
        let _fill = Scope::begin_if(Stage::SubmitDeferredFill, batch.measure_deferred);
        // The run of fills this one starts (up to the next other
        // step), its copies shared among threads
        // (`VICTORY_FILL_WORKERS`); what each fill tells is told
        // here, in order.
        let mut run = Vec::new();
        let mut ran_to = start;
        while let Some(Step::Fill(dst, src, len, to)) = steps.get(ran_to) {
            if !taken(ran_to) {
                to.on_cpu();
                crate::port::filled(*src, *len);
                run.push(fills::Fill { dst: *dst, src: *src, len: *len });
            }
            ran_to += 1;
        }
        let bytes = run.iter().map(|f| f.len).sum::<usize>();
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, run.len() as u64);
            add(C::CopyBytes, bytes as u64);
        }
        fills::run_fills(&run, workers);
        let copy_us = started.elapsed().as_micros() as u64;
        crate::record_timing::add_since(Stage::SubmitCopyFill, Some(started));
        PREPARING[0].fetch_add(copy_us, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes as u64, Ordering::Relaxed);
        ran_to
    }

    fn run_deferred_fill(batch: &Batch, dst: usize, src: usize, len: usize, to: &card_steps::FillTo) {
        use crate::record_timing::{Scope, Stage};
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        let started = std::time::Instant::now();
        let _copy = Scope::begin_if(Stage::SubmitDeferredCopy, batch.measure_deferred);
        let _fill = Scope::begin_if(Stage::SubmitDeferredFill, batch.measure_deferred);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, 1);
            add(C::CopyBytes, len as u64);
        }
        to.on_cpu();
        crate::port::filled(src, len);
        copy_mapped(dst as *mut u8, src as *const u8, len, false);
        let copy_us = started.elapsed().as_micros() as u64;
        crate::record_timing::add_since(Stage::SubmitCopyFill, Some(started));
        PREPARING[0].fetch_add(copy_us, Ordering::Relaxed);
        PREPARING[1].fetch_add(len as u64, Ordering::Relaxed);
    }

    fn run_deferred_run_or_host(batch: &mut Batch, work: &dyn Fn(), is_run: bool, rest: bool) {
        use crate::record_timing::Stage;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let run_setup_began = batch.measure_deferred.then(std::time::Instant::now);
        let mut run_excluded_ns = 0u64;
        if rest {
            run_excluded_ns += batch.join_all_textures();
            if !batch.lean || is_run {
                run_excluded_ns += batch.flush_pending_fills_sync();
                run_excluded_ns += batch.join_all_in_flight_fills();
            }
        }
        if is_run {
            run_excluded_ns += batch.title_written();
            crate::port_journal::prep_wrote();
        }
        {
            let work_began = batch.measure_deferred.then(std::time::Instant::now);
            work();
            if let Some(b) = work_began {
                let ns = b.elapsed().as_nanos() as u64;
                crate::record_timing::add(Stage::SubmitDeferredHost, ns);
                run_excluded_ns += ns;
            }
        }
        // It wrote title memory, where is not known here: the
        // submission's one asking ends, later refreshes ask anew.
        if is_run {
            crate::watch::ask_once_end();
        }
        if let Some(b) = run_setup_began {
            crate::record_timing::add(
                Stage::SubmitDeferredRunSetup,
                (b.elapsed().as_nanos() as u64).saturating_sub(run_excluded_ns),
            );
        }
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::Runs, 1);
            crate::copystat::add(crate::copystat::C::RunUs, started.elapsed().as_micros() as u64);
        }
    }

    fn run_deferred_gpu_write(
        batch: &mut Batch,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        // The shaders start from the title's data: this copy's
        // pending refresh first. The other copies' wait for
        // the next flush of all (flushing all of them at every
        // range a dispatch writes made thousands of write-watch
        // askings a frame).
        let t_gw = batch.step_timing.gpu_write.enter(batch.measure_deferred);
        let refresh_ns = batch.flush_one_at(shadow, address, len);
        let t_col = batch.step_timing.gpu_collect.enter(batch.measure_deferred);
        let repeated = if batch.collect_gpu_writes {
            !batch.record_gpu_write(shadow, address, len)
        } else if batch.lean {
            !batch.seen_gpu_write(shadow, address, len)
        } else {
            false
        };
        batch.step_timing.gpu_collect.exit(t_col);
        batch.step_timing.gpu_write.exit_minus(t_gw, refresh_ns);
        #[cfg(feature = "diagnostics")]
        let snapshot = std::time::Instant::now();
        let t_decl = batch.step_timing.gpu_declare.enter(batch.measure_deferred);
        let t_snap = batch.step_timing.gpu_snapshots.enter(crate::record_timing::enabled());
        // The relay retains this exact range until every flight
        // that declared it lands. This submission cannot land yet.
        if !(repeated && (batch.lean || (crate::watch::watch_lean() && relay()))) {
            shadow.writing(address, len);
        }
        batch.step_timing.gpu_snapshots.exit(t_snap);
        batch.step_timing.gpu_declare.exit(t_decl);
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::GpuWrites, 1);
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
        }
    }

    fn run_deferred_texture(
        batch: &mut Batch,
        staging: &std::sync::Arc<crate::texture::Staging>,
        mode: TextureRefresh,
        rest: bool,
        textures: &mut Vec<Box<dyn FnOnce() + Send>>,
    ) {
        let t_tex = batch.step_timing.tex_setup.enter(batch.measure_deferred);
        let baking = mode == TextureRefresh::Bake;
        let refresh = batch.texture_due_in(staging, || {
            let (at, len) = staging.memory();
            (at, at.saturating_add(len))
        }) || baking;
        let upload = mode != TextureRefresh::Check;
        if refresh || upload {
            let span = if rest && wide_textures() {
                let key = std::sync::Arc::as_ptr(staging) as usize;
                batch.texture_spans.get(&key).copied().unwrap_or_else(|| {
                    let (at, len) = staging.memory();
                    (at, at.saturating_add(len))
                })
            } else {
                (0, 0)
            };
            let staging = staging.clone();
            let work = move || {
                let _tex_timing =
                    crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitTexture);
                if refresh {
                    staging.refresh(baking);
                }
                if upload {
                    staging.note_upload();
                }
            };
            if wide_textures() {
                if rest {
                    batch.push_tex_async(Box::new(work), span);
                } else {
                    textures.push(Box::new(work));
                }
                batch.step_timing.tex_setup.exit(t_tex);
            } else {
                batch.step_timing.tex_setup.exit(t_tex);
                let _texture = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitDeferredTextures);
                work();
            }
        } else {
            batch.step_timing.tex_setup.exit(t_tex);
        }
    }

    fn run_deferred_texture_check(
        batch: &mut Batch,
        history: &std::sync::Arc<crate::texture::History>,
        rest: bool,
        textures: &mut Vec<Box<dyn FnOnce() + Send>>,
    ) {
        let t_tex = batch.step_timing.tex_setup.enter(batch.measure_deferred);
        if batch.texture_due_in(history, || history.span()) {
            if wide_textures() {
                let span = if rest {
                    let key = std::sync::Arc::as_ptr(history) as usize;
                    batch.texture_spans.get(&key).copied().unwrap_or_else(|| history.span())
                } else {
                    (0, 0)
                };
                let history = history.clone();
                let work = move || {
                    let _tex_timing =
                        crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitTexture);
                    history.check();
                };
                if rest {
                    batch.push_tex_async(Box::new(work), span);
                } else {
                    textures.push(Box::new(work));
                }
                batch.step_timing.tex_setup.exit(t_tex);
            } else {
                batch.step_timing.tex_setup.exit(t_tex);
                let _texture = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitDeferredTextures);
                let _tex_timing =
                    crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitTexture);
                history.check();
            }
        } else {
            batch.step_timing.tex_setup.exit(t_tex);
        }
    }
}

/// Whether a buffer copy into title memory at submission makes only the
/// textures read from memory it meets due for another check
/// (`VICTORY_TEXTURE_DUE_RANGE=1`; off by default: every texture of the
/// submission is checked again after each copy).
///
/// kl138: some 500 texture checks a frame, 21-26 ms of them asking the
/// write watch and the guards; a texture sampled by a submission's lists
/// is checked again after each of its copies, which write the title's
/// buffers, seldom a texture's memory. A write to the same pages through
/// another view is not seen by this (nor by the guards): the turn's hash
/// finds it.
fn texture_due_range() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_DUE_RANGE").is_some_and(|v| v == "1"))
}

/// Whether a write of `[at, at + len)` may change a texture read from
/// `span` (from, to); a span not known (empty) may be.
fn texture_written(span: (usize, usize), at: usize, len: usize) -> bool {
    let (from, to) = span;
    from >= to || (at < to && from < at.saturating_add(len))
}

/// Whether a submission's texture refreshes (title memory read, compared
/// and detiled into each texture's staging buffer) run on several threads,
/// a texture to a thread (`VICTORY_WIDE_TEXTURES=1`; off by default).
///
/// They ran one after the other on the submitting thread: the frame line's
/// "textures", 20 ms a frame at rest and 50 ms with 90-100 MB a frame when
/// the player walks into a new area. Each texture's refresh holds its own
/// lock and writes its own staging buffer; those of a run of texture steps
/// (no title buffer copy or work of ours between them) go together.
fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0"))
}

/// Runs texture refreshes on the threads kept for the snapshots; the frame
/// line's "textures" counts the time it took, not the threads' sum.
fn run_textures(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    let _textures = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitDeferredTextures);
    let started = std::time::Instant::now();
    let before = PREPARING[2].load(Ordering::Relaxed);
    crate::shadow::wide_run(jobs);
    let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
    PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (on by default; `VICTORY_WIDE_REFRESH=0` turns it off).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_REFRESH").is_none_or(|v| v != "0"))
}

/// Whether non-conflicting refresh flushes stay pending to join the next flush
/// (`VICTORY_FLUSH_JOIN=1`; off by default).
fn flush_join() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flush_join_from(std::env::var("VICTORY_FLUSH_JOIN").ok().as_deref()))
}

fn flush_join_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

fn ranges_overlap(a0: usize, a1: usize, b0: usize, b1: usize) -> bool {
    a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1
}

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
type RefreshEntry = (std::sync::Arc<crate::shadow::Shadow>, usize, usize);

struct PendingTex {
    handle: crate::shadow::WideHandle,
    from: usize,
    to: usize,
    unknown: bool,
}

#[derive(Default)]
struct SampledStage {
    calls: u64,
    sampled_calls: u64,
    sampled_ns: u64,
}

impl SampledStage {
    #[inline]
    fn enter(&mut self, measure: bool) -> Option<std::time::Instant> {
        if !measure {
            return None;
        }
        let c = self.calls;
        self.calls = c + 1;
        ((c & 15) == 0).then(std::time::Instant::now)
    }

    #[inline]
    fn exit(&mut self, started: Option<std::time::Instant>) {
        if let Some(started) = started {
            self.sampled_calls += 1;
            self.sampled_ns += started.elapsed().as_nanos() as u64;
        }
    }

    #[inline]
    fn exit_minus(&mut self, started: Option<std::time::Instant>, sub_ns: u64) {
        if let Some(started) = started {
            self.sampled_calls += 1;
            self.sampled_ns += (started.elapsed().as_nanos() as u64).saturating_sub(sub_ns);
        }
    }

    fn flush(&mut self, stage: crate::record_timing::Stage) {
        if self.calls > 0 {
            let ns = if self.sampled_calls > 0 {
                ((self.sampled_ns as u128 * self.calls as u128) / self.sampled_calls as u128) as u64
            } else {
                0
            };
            crate::record_timing::add_many(stage, self.calls, ns);
            *self = Self::default();
        }
    }
}

#[derive(Default)]
struct BatchStepTiming {
    refresh_add: SampledStage,
    fill_setup: SampledStage,
    gpu_write: SampledStage,
    gpu_collect: SampledStage,
    gpu_declare: SampledStage,
    gpu_snapshots: SampledStage,
    tex_setup: SampledStage,
    gpu_write_refresh_ns: u64,
}

impl BatchStepTiming {
    fn flush(&mut self) {
        if self.gpu_write.calls > 0 || self.gpu_write_refresh_ns > 0 {
            let calls = self.gpu_write.calls;
            let non_refresh_ns = if self.gpu_write.sampled_calls > 0 {
                ((self.gpu_write.sampled_ns as u128 * calls as u128) / self.gpu_write.sampled_calls as u128) as u64
            } else {
                0
            };
            crate::record_timing::add_many(
                crate::record_timing::Stage::SubmitDeferredGpuWrite,
                calls,
                non_refresh_ns + self.gpu_write_refresh_ns,
            );
            self.gpu_write = SampledStage::default();
            self.gpu_write_refresh_ns = 0;
        }
        self.refresh_add.flush(crate::record_timing::Stage::SubmitDeferredRefreshAdd);
        self.fill_setup.flush(crate::record_timing::Stage::SubmitDeferredFillSetup);
        self.gpu_collect.flush(crate::record_timing::Stage::SubmitDeferredGpuWriteCollect);
        self.gpu_declare.flush(crate::record_timing::Stage::SubmitDeferredGpuWriteDeclare);
        self.gpu_snapshots.flush(crate::record_timing::Stage::SubmitSnapshots);
        self.tex_setup.flush(crate::record_timing::Stage::SubmitDeferredTexSetup);
    }
}

impl Drop for BatchStepTiming {
    fn drop(&mut self) {
        self.flush();
    }
}

struct Batch {
    /// Attribute flushes during deferred execution separately from front refreshes.
    measure_deferred: bool,
    /// Hold non-conflicting refreshes to join the next flush (`VICTORY_FLUSH_JOIN=1`).
    join: bool,
    /// Skip per-flush `ask_ahead` while `ask_once` stands and parallelize 2+ entry flushes
    /// (`VICTORY_PREP_WATCH_PARALLEL=1`).
    parallel: bool,
    /// Streamlined step handling (`VICTORY_STEPS_LEAN=1`).
    lean: bool,
    refreshes: Vec<RefreshEntry>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: PtrHashMap<usize, usize>,
    /// 1-entry cache `(shadow_ptr, refreshes_index)` for repeated `Batch::add`.
    last_refresh: (usize, usize),
    /// 1-entry cache `(shadow_ptr, ahead_span)` for repeated `Batch::add`.
    last_ahead: (usize, Option<(usize, usize)>),
    /// Staging buffers (by address) refreshed since the last title write.
    textures: PtrHashSet<usize>,
    /// 1-entry cache of a texture/history pointer already noted in `textures`.
    last_tex_seen: usize,
    /// With `VICTORY_TEXTURE_DUE_RANGE=1`: the title memory (from, to)
    /// each of `textures` is read from.
    texture_spans: PtrHashMap<usize, (usize, usize)>,
    /// Copies (by address) brought up to date ahead of the steps, and the
    /// range (from, to) ([`Batch::refresh_front`]).
    ahead: PtrHashMap<usize, (usize, usize)>,
    /// `ahead` holds everything the submission refreshes ahead of shader writes
    /// ([`Batch::refresh_front`]).
    front: bool,
    /// Ranges `(shadow_key, from, to)` of the previous deferred flush while no
    /// intervening step read or overwrote them (when `measure_deferred`).
    prev_flush: Vec<(usize, usize, usize)>,
    flush_count: u64,
    flush_ranges: u64,
    flush_bytes: u64,
    flush_joinable: u64,
    tex_queue: Vec<(Box<dyn FnOnce() + Send>, (usize, usize))>,
    pending_tex: Vec<PendingTex>,
    pending_fills: Vec<fills::Fill>,
    pending_fill_writes: fills::IntervalSet,
    pending_fill_reads: fills::IntervalSet,
    pending_fill_bytes: usize,
    in_flight_fills: Vec<(crate::shadow::WideHandle, fills::IntervalSet, fills::IntervalSet)>,
    collect_gpu_writes: bool,
    gpu_writes_all: Vec<Declared>,
    gpu_writes_carded: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    gpu_write_steps: u64,
    last_gpu_all: Option<(usize, usize, (usize, usize))>,
    last_gpu_carded: Option<(usize, usize, (usize, usize))>,
    last_gpu_seen: (usize, (usize, usize)),
    gpu_write_seen: PtrHashSet<(usize, usize, usize)>,
    gpu_write_all_idx: PtrHashMap<usize, usize>,
    gpu_write_carded_idx: PtrHashMap<usize, usize>,
    cpu_ops_scratch: Vec<fills::CpuOp>,
    cpu_writes_scratch: fills::IntervalSet,
    cpu_reads_scratch: fills::IntervalSet,
    step_timing: BatchStepTiming,
}

impl Default for Batch {
    fn default() -> Self {
        Self {
            measure_deferred: false,
            join: false,
            parallel: false,
            lean: steps_lean(),
            refreshes: Vec::new(),
            index: PtrHashMap::default(),
            last_refresh: (0, 0),
            last_ahead: (0, None),
            textures: PtrHashSet::default(),
            last_tex_seen: 0,
            texture_spans: PtrHashMap::default(),
            ahead: PtrHashMap::default(),
            front: false,
            prev_flush: Vec::new(),
            flush_count: 0,
            flush_ranges: 0,
            flush_bytes: 0,
            flush_joinable: 0,
            tex_queue: Vec::new(),
            pending_tex: Vec::new(),
            pending_fills: Vec::new(),
            pending_fill_writes: fills::IntervalSet::default(),
            pending_fill_reads: fills::IntervalSet::default(),
            pending_fill_bytes: 0,
            in_flight_fills: Vec::new(),
            collect_gpu_writes: false,
            gpu_writes_all: Vec::new(),
            gpu_writes_carded: Vec::new(),
            gpu_write_steps: 0,
            last_gpu_all: None,
            last_gpu_carded: None,
            last_gpu_seen: (0, (0, 0)),
            gpu_write_seen: PtrHashSet::default(),
            gpu_write_all_idx: PtrHashMap::default(),
            gpu_write_carded_idx: PtrHashMap::default(),
            cpu_ops_scratch: Vec::new(),
            cpu_writes_scratch: fills::IntervalSet::default(),
            cpu_reads_scratch: fills::IntervalSet::default(),
            step_timing: BatchStepTiming::default(),
        }
    }
}

static REUSED_BATCH: Mutex<Option<Batch>> = Mutex::new(None);

struct FrontRefresh {
    spans: Vec<(usize, usize, usize)>,
    copies: std::collections::HashMap<usize, std::sync::Arc<crate::shadow::Shadow>>,
}

fn page_overlaps(from: usize, to: usize, at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    if from >= to {
        return true;
    }
    let p_mask = !(crate::watch::PAGE - 1);
    let f0 = from & p_mask;
    let f1 = to.next_multiple_of(crate::watch::PAGE);
    let a0 = at & p_mask;
    let a1 = at.saturating_add(len).next_multiple_of(crate::watch::PAGE);
    f0 < a1 && a0 < f1
}

fn all_unique_lists(runs: &[&HostList]) -> bool {
    if runs.len() <= 16 {
        for (i, &a) in runs.iter().enumerate() {
            let pa = a as *const HostList as usize;
            if runs[..i].iter().any(|&b| b as *const HostList as usize == pa) {
                return false;
            }
        }
        return true;
    }
    let mut seen: PtrHashSet<usize> =
        PtrHashSet::with_capacity_and_hasher(runs.len(), std::hash::BuildHasherDefault::default());
    runs.iter().all(|&l| seen.insert(l as *const HostList as usize))
}

impl Batch {
    fn flush_step_timings(&mut self) {
        self.step_timing.flush();
    }

    fn take_reused(join: bool, parallel: bool, measure_deferred: bool, collect_gpu_writes: bool) -> Self {
        let taken = REUSED_BATCH
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let was_reused = taken.is_some();
        let mut batch = taken.unwrap_or_default();
        let reused_caps = u64::from(was_reused)
            + u64::from(batch.index.capacity() > 0)
            + u64::from(batch.refreshes.capacity() > 0)
            + u64::from(batch.textures.capacity() > 0)
            + u64::from(batch.texture_spans.capacity() > 0)
            + u64::from(batch.ahead.capacity() > 0);
        if reused_caps > 0 {
            crate::record_timing::add_prep_rest(crate::record_timing::PrepRestStat::ReusedAllocs, reused_caps);
        }
        batch.measure_deferred = measure_deferred;
        batch.join = join;
        batch.parallel = parallel;
        batch.lean = steps_lean();
        batch.collect_gpu_writes = collect_gpu_writes;
        if collect_gpu_writes && batch.gpu_writes_carded.is_empty() && crate::shadow::cards() {
            let mut inputs = CARD_INPUTS.lock().unwrap_or_else(|e| e.into_inner());
            let mut d = std::mem::take(&mut inputs.declared);
            d.clear();
            batch.gpu_writes_carded = d;
        }
        batch.front = false;
        batch.last_refresh = (0, 0);
        batch.last_ahead = (0, None);
        batch.last_tex_seen = 0;
        batch.flush_count = 0;
        batch.flush_ranges = 0;
        batch.flush_bytes = 0;
        batch.flush_joinable = 0;
        batch.pending_fill_bytes = 0;
        batch.gpu_write_steps = 0;
        batch.last_gpu_all = None;
        batch.last_gpu_carded = None;
        batch.last_gpu_seen = (0, (0, 0));
        batch
    }

    fn give_reused(mut batch: Self) {
        batch.flush_step_timings();
        batch.refreshes.clear();
        batch.index.clear();
        batch.last_refresh = (0, 0);
        batch.last_ahead = (0, None);
        batch.textures.clear();
        batch.last_tex_seen = 0;
        batch.texture_spans.clear();
        batch.ahead.clear();
        batch.prev_flush.clear();
        batch.tex_queue.clear();
        batch.pending_tex.clear();
        batch.pending_fills.clear();
        batch.pending_fill_writes.clear();
        batch.pending_fill_reads.clear();
        batch.pending_fill_bytes = 0;
        batch.in_flight_fills.clear();
        batch.gpu_writes_all.clear();
        batch.gpu_writes_carded.clear();
        batch.gpu_write_steps = 0;
        batch.last_gpu_all = None;
        batch.last_gpu_carded = None;
        batch.last_gpu_seen = (0, (0, 0));
        batch.gpu_write_seen.clear();
        batch.gpu_write_all_idx.clear();
        batch.gpu_write_carded_idx.clear();
        batch.cpu_ops_scratch.clear();
        batch.cpu_writes_scratch.clear();
        batch.cpu_reads_scratch.clear();
        *REUSED_BATCH.lock().unwrap_or_else(|e| e.into_inner()) = Some(batch);
    }

    fn seen_gpu_write(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) -> bool {
        let ptr = std::sync::Arc::as_ptr(shadow) as usize;
        let range = (address, address + len);
        if self.last_gpu_seen == (ptr, range) {
            return false;
        }
        self.last_gpu_seen = (ptr, range);
        self.gpu_write_seen.insert((ptr, address, range.1))
    }

    fn record_gpu_write(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) -> bool {
        use std::sync::Arc;
        let ptr = Arc::as_ptr(shadow) as usize;
        let range = (address, address + len);
        if self.lean {
            let carded = shadow.carded();
            if carded {
                self.gpu_write_steps += 1;
            }
            if self.last_gpu_seen == (ptr, range) {
                return false;
            }
            self.last_gpu_seen = (ptr, range);
            if !self.gpu_write_seen.insert((ptr, address, range.1)) {
                return false;
            }
            match self.gpu_write_all_idx.get(&ptr).copied() {
                Some(idx) => self.gpu_writes_all[idx].1.push(range),
                None => {
                    let idx = self.gpu_writes_all.len();
                    self.gpu_write_all_idx.insert(ptr, idx);
                    self.gpu_writes_all.push((shadow.clone(), vec![range]));
                }
            }
            if carded {
                match self.gpu_write_carded_idx.get(&ptr).copied() {
                    Some(idx) => {
                        let ranges = &mut self.gpu_writes_carded[idx].1;
                        ranges.push(range);
                        if ranges.len() >= 64 {
                            Host::coalesce_ranges_in_place(ranges);
                        }
                    }
                    None => {
                        let mut rv = CARD_INPUTS
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take_range_vec()
                            .0;
                        rv.clear();
                        rv.push(range);
                        let idx = self.gpu_writes_carded.len();
                        self.gpu_write_carded_idx.insert(ptr, idx);
                        self.gpu_writes_carded.push((shadow.clone(), rv));
                    }
                }
            }
            return true;
        }
        let push_all = |target: &mut Vec<Declared>,
                        last: &mut Option<(usize, usize, (usize, usize))>| {
            if let Some((last_ptr, last_idx, last_range)) = last
                && *last_ptr == ptr
            {
                if *last_range == range {
                    return false;
                }
                let ranges = &mut target[*last_idx].1;
                *last_range = range;
                if ranges.contains(&range) {
                    return false;
                }
                ranges.push(range);
                return true;
            }
            if let Some(idx) = target.iter().position(|(s, _)| Arc::ptr_eq(s, shadow)) {
                let ranges = &mut target[idx].1;
                *last = Some((ptr, idx, range));
                if ranges.contains(&range) {
                    return false;
                }
                ranges.push(range);
            } else {
                let idx = target.len();
                target.push((shadow.clone(), vec![range]));
                *last = Some((ptr, idx, range));
            }
            true
        };
        let first = push_all(&mut self.gpu_writes_all, &mut self.last_gpu_all);
        if shadow.carded() {
            self.gpu_write_steps += 1;
            if let Some((last_ptr, last_idx, last_range)) = &mut self.last_gpu_carded
                && *last_ptr == ptr
            {
                if *last_range != range {
                    let ranges = &mut self.gpu_writes_carded[*last_idx].1;
                    if ranges.len() >= 16 || !ranges.contains(&range) {
                        ranges.push(range);
                        if ranges.len() >= 64 {
                            Host::coalesce_ranges_in_place(ranges);
                        }
                    }
                    *last_range = range;
                }
                return first;
            }
            if let Some(idx) = self.gpu_writes_carded.iter().position(|(s, _)| Arc::ptr_eq(s, shadow)) {
                let ranges = &mut self.gpu_writes_carded[idx].1;
                if ranges.len() >= 16 || !ranges.contains(&range) {
                    ranges.push(range);
                    if ranges.len() >= 64 {
                        Host::coalesce_ranges_in_place(ranges);
                    }
                }
                self.last_gpu_carded = Some((ptr, idx, range));
            } else {
                let mut rv = CARD_INPUTS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take_range_vec()
                    .0;
                rv.clear();
                rv.push(range);
                let idx = self.gpu_writes_carded.len();
                self.gpu_writes_carded.push((shadow.clone(), rv));
                self.last_gpu_carded = Some((ptr, idx, range));
            }
        }
        first
    }

    fn push_tex_async(&mut self, job: Box<dyn FnOnce() + Send>, span: (usize, usize)) {
        self.tex_queue.push((job, span));
        let limit = if self.lean { 8 } else { 4 };
        if self.tex_queue.len() >= limit {
            self.launch_tex_queue();
        }
    }

    fn launch_tex_queue(&mut self) {
        if self.tex_queue.is_empty() {
            return;
        }
        let mut jobs = Vec::with_capacity(self.tex_queue.len());
        let mut from = usize::MAX;
        let mut to = 0usize;
        let mut unknown = false;
        for (job, (a, b)) in self.tex_queue.drain(..) {
            jobs.push(job);
            if a >= b {
                unknown = true;
            } else {
                from = from.min(a);
                to = to.max(b);
            }
        }
        crate::record_timing::add_prep_rest(
            crate::record_timing::PrepRestStat::TexOverlapped,
            jobs.len() as u64,
        );
        let handle = crate::shadow::wide_begin(jobs);
        self.pending_tex.push(PendingTex {
            handle,
            from,
            to,
            unknown,
        });
    }

    fn join_tex_overlapping(&mut self, dst: usize, len: usize) -> u64 {
        self.launch_tex_queue();
        if self.pending_tex.is_empty() {
            return 0;
        }
        let mut i = 0;
        let mut joined_any = false;
        let mut tex_ns = 0u64;
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        while i < self.pending_tex.len() {
            let p = &self.pending_tex[i];
            if p.unknown || page_overlaps(p.from, p.to, dst, len) {
                let item = self.pending_tex.swap_remove(i);
                let t = crate::record_timing::start();
                item.handle.join();
                if let Some(t) = t {
                    let ns = t.elapsed().as_nanos() as u64;
                    crate::record_timing::add(crate::record_timing::Stage::SubmitDeferredTextures, ns);
                    tex_ns += ns;
                }
                joined_any = true;
            } else {
                i += 1;
            }
        }
        if joined_any {
            let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        }
        tex_ns
    }

    fn join_all_textures(&mut self) -> u64 {
        self.launch_tex_queue();
        if self.pending_tex.is_empty() {
            return 0;
        }
        let t = crate::record_timing::start();
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        for item in self.pending_tex.drain(..) {
            item.handle.join();
        }
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        t.map_or(0, |t| {
            let ns = t.elapsed().as_nanos() as u64;
            crate::record_timing::add(crate::record_timing::Stage::SubmitDeferredTextures, ns);
            ns
        })
    }

    fn in_flight_fills_overlap(&self, dst: usize, src: usize, len: usize) -> bool {
        if len == 0 || self.in_flight_fills.is_empty() {
            return false;
        }
        let dst_end = dst.saturating_add(len);
        let src_end = src.saturating_add(len);
        self.in_flight_fills.iter().any(|(_, writes, reads)| {
            writes.overlaps(dst, dst_end) || reads.overlaps(dst, dst_end) || writes.overlaps(src, src_end)
        })
    }

    fn launch_pending_fills(&mut self) {
        if self.pending_fills.is_empty() {
            return;
        }
        let t = self.measure_deferred.then(std::time::Instant::now);
        let count = self.pending_fills.len() as u64;
        let fills = std::mem::take(&mut self.pending_fills);
        let writes = std::mem::take(&mut self.pending_fill_writes);
        let reads = std::mem::take(&mut self.pending_fill_reads);
        self.pending_fill_bytes = 0;
        let handle = fills::begin_fills_async(fills);
        self.in_flight_fills.push((handle, writes, reads));
        crate::record_timing::add_prep_rest(crate::record_timing::PrepRestStat::AsyncFillBatches, 1);
        crate::record_timing::add_prep_rest(crate::record_timing::PrepRestStat::CopyFillOps, count);
        if let Some(t) = t {
            crate::record_timing::add(
                crate::record_timing::Stage::SubmitDeferredFillLaunch,
                t.elapsed().as_nanos() as u64,
            );
        }
    }

    fn flush_pending_fills_sync(&mut self) -> u64 {
        if self.pending_fills.is_empty() {
            return 0;
        }
        let bytes = self.pending_fill_bytes;
        let count = self.pending_fills.len();
        let started = std::time::Instant::now();
        let parallel = if self.lean {
            bytes >= (32 << 10) || count >= 256
        } else {
            count >= 8 || bytes >= (8 << 10)
        };
        if parallel {
            let ops: Vec<fills::CpuOp> = self
                .pending_fills
                .drain(..)
                .map(|f| fills::CpuOp::Fill { dst: f.dst, src: f.src, len: f.len })
                .collect();
            let threads = fills::run_cpu_ops_parallel(ops);
            if threads > 1 {
                crate::record_timing::add_prep_rest(crate::record_timing::PrepRestStat::CopyFillBatches, 1);
                crate::record_timing::add_prep_rest(crate::record_timing::PrepRestStat::CopyFillOps, count as u64);
            }
        } else {
            for f in self.pending_fills.drain(..) {
                copy_mapped(f.dst as *mut u8, f.src as *const u8, f.len, false);
            }
        }
        self.pending_fill_writes.clear();
        self.pending_fill_reads.clear();
        self.pending_fill_bytes = 0;
        let elapsed = started.elapsed();
        let copy_us = elapsed.as_micros() as u64;
        let copy_ns = elapsed.as_nanos() as u64;
        if self.measure_deferred {
            crate::record_timing::add(crate::record_timing::Stage::SubmitDeferredCopy, copy_ns);
            crate::record_timing::add(crate::record_timing::Stage::SubmitDeferredFill, copy_ns);
        }
        crate::record_timing::add_since(crate::record_timing::Stage::SubmitCopyFill, Some(started));
        PREPARING[0].fetch_add(copy_us, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes as u64, Ordering::Relaxed);
        if self.measure_deferred { copy_ns } else { 0 }
    }

    fn join_fills_conflicting(&mut self, dst: usize, src: usize, len: usize) -> u64 {
        if len == 0 {
            return 0;
        }
        let mut copy_ns = 0u64;
        let dst_end = dst.saturating_add(len);
        let src_end = src.saturating_add(len);
        if !self.pending_fills.is_empty()
            && (self.pending_fill_writes.overlaps(dst, dst_end)
                || self.pending_fill_reads.overlaps(dst, dst_end)
                || self.pending_fill_writes.overlaps(src, src_end))
        {
            copy_ns += self.flush_pending_fills_sync();
        }
        let mut i = 0;
        while i < self.in_flight_fills.len() {
            let (_, writes, reads) = &self.in_flight_fills[i];
            if writes.overlaps(dst, dst_end) || reads.overlaps(dst, dst_end) || writes.overlaps(src, src_end) {
                let (handle, _, _) = self.in_flight_fills.swap_remove(i);
                let t = self.measure_deferred.then(std::time::Instant::now);
                handle.join();
                if let Some(t) = t {
                    let ns = t.elapsed().as_nanos() as u64;
                    crate::record_timing::add(crate::record_timing::Stage::SubmitDeferredCopy, ns);
                    crate::record_timing::add(crate::record_timing::Stage::SubmitDeferredFill, ns);
                    copy_ns += ns;
                }
            } else {
                i += 1;
            }
        }
        copy_ns
    }

    fn join_all_in_flight_fills(&mut self) -> u64 {
        if self.in_flight_fills.is_empty() {
            return 0;
        }
        let t = self.measure_deferred.then(std::time::Instant::now);
        for (handle, _, _) in self.in_flight_fills.drain(..) {
            handle.join();
        }
        t.map_or(0, |t| {
            let ns = t.elapsed().as_nanos() as u64;
            crate::record_timing::add(crate::record_timing::Stage::SubmitDeferredCopy, ns);
            crate::record_timing::add(crate::record_timing::Stage::SubmitDeferredFill, ns);
            ns
        })
    }

    fn finish_rest(&mut self) -> u64 {
        let mut excluded = self.join_all_in_flight_fills();
        excluded += self.flush_pending_fills_sync();
        excluded += self.join_all_textures();
        excluded
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self.lean {
            if !self.ahead.is_empty() {
                let covered = if self.last_ahead.0 == key {
                    self.last_ahead.1.is_some_and(|(from, to)| from <= address && end <= to)
                } else {
                    let found = self.ahead.get(&key).copied();
                    self.last_ahead = (key, found);
                    found.is_some_and(|(from, to)| from <= address && end <= to)
                };
                if covered {
                    return;
                }
            }
        } else if self.ahead.get(&key).is_some_and(|&(from, to)| from <= address && end <= to) {
            return;
        }
        if self.last_refresh.0 == key
            && let Some(r) = self.refreshes.get_mut(self.last_refresh.1) {
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
                return;
            }
        match self.index.get(&key) {
            Some(&at) => {
                self.last_refresh = (key, at);
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                let at = self.refreshes.len();
                self.index.insert(key, at);
                self.last_refresh = (key, at);
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    fn record_flush(&mut self, entries: &[RefreshEntry]) {
        if !self.measure_deferred || entries.is_empty() {
            return;
        }
        let ranges = entries.len() as u64;
        let bytes: u64 = entries.iter().map(|(_, from, to)| to.saturating_sub(*from) as u64).sum();
        let joinable = u64::from(!self.prev_flush.is_empty());
        self.flush_count += 1;
        self.flush_ranges += ranges;
        self.flush_bytes += bytes;
        self.flush_joinable += joinable;
        crate::record_timing::add_deferred_flush(ranges, bytes, joinable);
        self.prev_flush.clear();
        self.prev_flush.extend(
            entries
                .iter()
                .map(|(s, from, to)| (std::sync::Arc::as_ptr(s) as usize, *from, *to)),
        );
    }

    fn note_copy_write(&mut self, at: usize, len: usize) {
        if !self.measure_deferred || self.prev_flush.is_empty() || len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        if self.prev_flush.iter().any(|&(_, from, to)| ranges_overlap(from, to, at, end)) {
            self.prev_flush.clear();
        }
    }

    fn note_gpu_write(&mut self, key: usize, address: usize, len: usize) {
        if !self.measure_deferred || self.prev_flush.is_empty() || len == 0 {
            return;
        }
        let end = address.saturating_add(len);
        if self
            .prev_flush
            .iter()
            .any(|&(k, from, to)| k == key && ranges_overlap(from, to, address, end))
        {
            self.prev_flush.clear();
        }
    }

    /// Before shaders are given `[address, address + len)` of `shadow`'s copy:
    /// its pending refresh is done (when `join` is off or the ranges overlap),
    /// while the others stay pending. Returns the refresh nanoseconds when
    /// `measure_deferred` is active.
    fn flush_one_at(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) -> u64 {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if !self.front && (!self.lean || !self.ahead.is_empty()) {
            self.ahead.remove(&key);
            if self.last_ahead.0 == key {
                self.last_ahead = (0, None);
            }
        }
        let mut refresh_ns = 0u64;
        if (!self.lean || !self.refreshes.is_empty())
            && let Some(&at) = self.index.get(&key)
        {
            let (_, from, to) = self.refreshes[at];
            if !self.join || ranges_overlap(from, to, address, address.saturating_add(len)) {
                self.index.remove(&key);
                self.last_refresh = (0, 0);
                let (shadow, from, to) = self.refreshes.swap_remove(at);
                // The last entry took its place.
                if let Some(moved) = self.refreshes.get(at) {
                    self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
                }
                if self.measure_deferred {
                    let bytes = to.saturating_sub(from) as u64;
                    let joinable = u64::from(!self.prev_flush.is_empty());
                    self.flush_count += 1;
                    self.flush_ranges += 1;
                    self.flush_bytes += bytes;
                    self.flush_joinable += joinable;
                    crate::record_timing::add_deferred_flush(1, bytes, joinable);
                    self.prev_flush.clear();
                    self.prev_flush.push((key, from, to));
                }
                use crate::record_timing::{Stage, add};
                let refresh = self.measure_deferred.then(std::time::Instant::now);
                Self::update(&shadow, from, to);
                if let Some(started) = refresh {
                    refresh_ns = started.elapsed().as_nanos() as u64;
                    add(Stage::SubmitDeferredFlush, refresh_ns);
                    add(Stage::SubmitDeferredGpuWriteRefresh, refresh_ns);
                    self.step_timing.gpu_write_refresh_ns += refresh_ns;
                }
            }
        }
        self.note_gpu_write(key, address, len);
        refresh_ns
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let copied = shadow.update(from, to - from);
        let us = started.elapsed().as_micros() as u64;
        crate::record_timing::add_since(crate::record_timing::Stage::SubmitRefresh, Some(started));
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
    }

    /// Brings a gathered batch of `(shadow, from, to)` entries up to date
    /// with one timing and `PREPARING` update for the whole batch.
    fn update_batch(items: &[RefreshEntry]) {
        if items.is_empty() {
            return;
        }
        if let [(shadow, from, to)] = items {
            Self::update(shadow, *from, *to);
            return;
        }
        let started = std::time::Instant::now();
        let mut total_copied = 0usize;
        for (shadow, from, to) in items {
            let copied = shadow.update(*from, to - from);
            total_copied += copied;
            #[cfg(feature = "diagnostics")]
            crate::copystat::range(*from, to - from, 0, 0);
        }
        let elapsed = started.elapsed();
        crate::record_timing::add_many(
            crate::record_timing::Stage::SubmitRefresh,
            items.len() as u64,
            elapsed.as_nanos() as u64,
        );
        PREPARING[0].fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(total_copied as u64, Ordering::Relaxed);
    }

    /// Gathers small refresh entries into combined worker jobs so small copies
    /// pay one worker-pool and timing bookkeeping step per batch. Each job
    /// retains its entries in flush order, and distinct copies can run in parallel.
    #[cfg(test)]
    fn gather_jobs(
        due: &mut Vec<RefreshEntry>,
        update: impl Fn(&[RefreshEntry]) + Clone + Send + 'static,
    ) -> Vec<Box<dyn FnOnce() + Send>> {
        Self::gather_jobs_with(due, false, update)
    }

    fn gather_jobs_with(
        due: &mut Vec<RefreshEntry>,
        parallel_small: bool,
        update: impl Fn(&[RefreshEntry]) + Clone + Send + 'static,
    ) -> Vec<Box<dyn FnOnce() + Send>> {
        const GATHER_BYTES: usize = 256 << 10;
        let min_items = if parallel_small { 1 } else { 2 };
        let max_items = due.len().div_ceil(6).max(min_items);
        let mut jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
        let mut group = Vec::new();
        let mut group_bytes = 0usize;
        let flush_group = |group: &mut Vec<RefreshEntry>, jobs: &mut Vec<Box<dyn FnOnce() + Send>>| {
            if !group.is_empty() {
                let items = std::mem::take(group);
                let update = update.clone();
                jobs.push(Box::new(move || update(&items)));
            }
        };
        for item in due.drain(..) {
            let len = item.2.saturating_sub(item.1);
            if len >= GATHER_BYTES {
                flush_group(&mut group, &mut jobs);
                group_bytes = 0;
                let update = update.clone();
                jobs.push(Box::new(move || update(std::slice::from_ref(&item))));
                continue;
            }
            if !group.is_empty() && (group.len() >= max_items || group_bytes + len > GATHER_BYTES) {
                flush_group(&mut group, &mut jobs);
                group_bytes = 0;
            }
            group_bytes += len;
            group.push(item);
        }
        flush_group(&mut group, &mut jobs);
        jobs
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        let key = std::sync::Arc::as_ptr(staging) as *const () as usize;
        if self.lean && self.last_tex_seen == key {
            return false;
        }
        let inserted = self.textures.insert(key);
        if self.lean {
            self.last_tex_seen = key;
        }
        inserted
    }

    /// [`Batch::texture_due`], noting the title memory the texture is read
    /// from (`span`, asked only when it is due) for
    /// [`Batch::title_written_at`].
    fn texture_due_in<T>(&mut self, staging: &std::sync::Arc<T>, span: impl FnOnce() -> (usize, usize)) -> bool {
        let due = self.texture_due(staging);
        if due && texture_due_range() {
            self.texture_spans.insert(std::sync::Arc::as_ptr(staging) as *const () as usize, span());
        }
        due
    }

    /// Before a step that writes arbitrary title memory (`Step::Run`): pending
    /// refreshes are done first, and textures are checked again after it.
    fn title_written(&mut self) -> u64 {
        let flush_ns = self.flush_refreshes_only();
        self.ahead.clear();
        self.last_ahead = (0, None);
        self.front = false;
        self.textures.clear();
        self.last_tex_seen = 0;
        self.texture_spans.clear();
        self.prev_flush.clear();
        flush_ns
    }

    /// [`Batch::title_written`] for a step that writes `[at, at + len)` of
    /// title memory alone (a buffer copy): with `VICTORY_FLUSH_JOIN=1` only
    /// pending refreshes overlapping `[at, at + len)` are flushed here; with
    /// `VICTORY_TEXTURE_DUE_RANGE=1` only textures read from memory it meets
    /// (or whose memory is not known) are checked again after it.
    fn title_written_at(&mut self, at: usize, len: usize) -> u64 {
        let flush_ns = if self.join {
            self.flush_overlapping(at, len)
        } else {
            self.flush_refreshes_only()
        };
        self.ahead.clear();
        self.last_ahead = (0, None);
        self.front = false;
        self.last_tex_seen = 0;
        if texture_due_range() {
            self.keep_unwritten_textures(at, len);
        } else {
            self.textures.clear();
            self.texture_spans.clear();
        }
        self.note_copy_write(at, len);
        flush_ns
    }

    fn keep_unwritten_textures(&mut self, at: usize, len: usize) {
        if prep_rest() {
            let spans = &mut self.texture_spans;
            self.textures.retain(|key| {
                spans.get(key).is_some_and(|&span| !texture_written(span, at, len))
            });
            spans.retain(|_, &mut span| !texture_written(span, at, len));
            return;
        }
        let textures = std::mem::take(&mut self.textures);
        let mut spans = std::mem::take(&mut self.texture_spans);
        for key in textures {
            if let Some(span) = spans.remove(&key)
                && !texture_written(span, at, len)
            {
                self.textures.insert(key);
                self.texture_spans.insert(key, span);
            }
        }
    }

    /// [`Batch::title_written_at`] keeping non-overlapping textures.
    #[cfg(test)]
    fn title_written_keeping(&mut self, at: usize, len: usize) {
        self.flush_refreshes_only();
        self.ahead.clear();
        self.last_ahead = (0, None);
        self.front = false;
        self.last_tex_seen = 0;
        self.keep_unwritten_textures(at, len);
        self.note_copy_write(at, len);
    }

    /// Refresh independently staged buffers while the stale writers run.
    /// The submission lock keeps new writers and uploads from joining the
    /// queue while the relay can only finish the ones in this snapshot.
    fn refresh_while_stale(
        &mut self,
        runs: &[&HostList],
        parts: &[usize],
        own: Option<&card_steps::Taken>,
        lean_plan: Option<&refresh_plan::LeanPlan>,
    ) -> Option<FrontRefresh> {
        // A CPU copy can make a refresh stale before it is used. A card
        // step runs after staging is done. A Run can write anywhere.
        let mut written = Vec::new();
        for &list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                match *step {
                    Step::Copy(dst, _, len) if own.is_none_or(|own| !own.takes(list, i)) => {
                        written.push((dst, dst + len));
                    }
                    Step::Run(_) => return None,
                    _ => {}
                }
            }
        }
        let flight_ranges = {
            let line = line();
            // At stage 0 there is no list of the relay's current landings.
            if line.settling && card_steps::stage() == 0 {
                return None;
            }
            written.extend_from_slice(&line.written);
            card_steps::writers(&line.line).iter().chain(&line.landing)
                .map(card_steps::Writer::range).collect::<Vec<_>>()
        };
        join_ranges(&mut written, flight_ranges);
        let plan = match lean_plan {
            Some(lp) => lp.front(),
            None => Self::plan_front(runs, parts),
        };
        for &(key, from, to) in &plan.spans {
            let shadow = &plan.copies[&key];
            if early_refresh_range(&written, from, to) && shadow.early_card_refresh(from, to) {
                self.ahead.insert(key, (from, to));
                self.last_ahead = (0, None);
                self.refreshes.push((shadow.clone(), from, to));
            }
        }
        let copies = self.refreshes.len();
        if copies > 0 {
            let began = std::time::Instant::now();
            if prep_stale_parallel() {
                self.flush_front_parallel();
            } else if prep_rest() {
                self.flush_refreshes_only();
            } else {
                self.flush();
            }
            STALE_REFRESH[0].fetch_add(1, Ordering::Relaxed);
            STALE_REFRESH[1].fetch_add(copies as u64, Ordering::Relaxed);
            STALE_REFRESH[2].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        Some(plan)
    }

    /// Refreshes each copy's span up to its first shader write in each
    /// joined part, before an earlier part marks it pending.
    fn refresh_front(&mut self, FrontRefresh { spans, mut copies }: FrontRefresh) {
        let setup_started = crate::record_timing::start();
        let lean = plan_lean();
        self.front = true;
        for (key, from, to) in spans {
            if self.ahead.contains_key(&key) {
                continue;
            }
            let Some(shadow) = copies.remove(&key) else {
                continue;
            };
            self.ahead.insert(key, (from, to));
            self.last_ahead = (0, None);
            if !lean {
                self.index.insert(key, self.refreshes.len());
            }
            self.refreshes.push((shadow, from, to));
        }
        crate::record_timing::add_since(crate::record_timing::Stage::SubmitFrontSetup, setup_started);
        if prep_stale_parallel() {
            self.flush_front_parallel();
        } else {
            let _exec = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitFrontExecute);
            self.flush_refreshes_only();
        }
    }

    fn refresh_front_lean(&mut self, plan: &refresh_plan::LeanPlan) {
        let setup_started = crate::record_timing::start();
        self.front = true;
        for (key, shadow, from, to) in plan.front_entries() {
            if !self.ahead.is_empty() && self.ahead.contains_key(&key) {
                continue;
            }
            self.ahead.insert(key, (from, to));
            self.last_ahead = (0, None);
            self.refreshes.push((shadow.clone(), from, to));
        }
        crate::record_timing::add_since(crate::record_timing::Stage::SubmitFrontSetup, setup_started);
        if prep_stale_parallel() {
            self.flush_front_parallel();
        } else {
            let _exec = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitFrontExecute);
            self.flush_refreshes_only();
        }
    }

    /// Parallelizes disjoint per-copy front refreshes across `Workers` starting
    /// at `due.len() >= 2`, scheduled largest-span-first.
    fn flush_front_parallel(&mut self) {
        use crate::record_timing::{self, Stage};
        let lean = plan_lean();
        let setup_started = record_timing::start();
        self.index.clear();
        self.last_refresh = (0, 0);
        let mut due = std::mem::take(&mut self.refreshes);
        if due.len() <= 1 {
            record_timing::add_since(Stage::SubmitFrontSetup, setup_started);
            let _exec = record_timing::Scope::begin(Stage::SubmitFrontExecute);
            self.flush_entries(due);
            return;
        }
        STALE_PARALLEL_STATS[4].fetch_add(1, Ordering::Relaxed);
        STALE_PARALLEL_STATS[5].fetch_add(due.len() as u64, Ordering::Relaxed);
        let _refresh = record_timing::Scope::begin_if(
            Stage::SubmitDeferredFlush,
            self.measure_deferred,
        );
        self.record_flush(&due);
        record_timing::add_since(Stage::SubmitFrontSetup, setup_started);
        let ahead = !crate::watch::once() || crate::watch::ask_once_lean() || crate::watch::watch_lean();
        let do_ahead = ahead && (!lean || !crate::watch::ask_once_kept());
        if do_ahead {
            let ahead_started = record_timing::start();
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = due
                .iter()
                .filter(|r| !r.0.unwatched())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            record_timing::add_since(Stage::SubmitFrontAskAhead, ahead_started);
        }
        let sort_started = record_timing::start();
        due.sort_unstable_by_key(|a| std::cmp::Reverse(a.2.saturating_sub(a.1)));
        let jobs: Vec<Box<dyn FnOnce() + Send>> = if lean {
            Self::gather_jobs_with(&mut due, true, Self::update_batch)
        } else {
            due.drain(..)
                .map(|(shadow, from, to)| Box::new(move || Self::update(&shadow, from, to)) as Box<dyn FnOnce() + Send>)
                .collect()
        };
        if lean {
            self.refreshes = due;
        }
        record_timing::add_since(Stage::SubmitFrontSetup, sort_started);
        let exec_started = record_timing::start();
        let started = std::time::Instant::now();
        let before = PREPARING[0].load(Ordering::Relaxed);
        crate::shadow::wide_run(jobs);
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        record_timing::add_since(Stage::SubmitFrontExecute, exec_started);
        if do_ahead {
            let ahead_started = record_timing::start();
            crate::watch::ask_ahead_done();
            record_timing::add_since(Stage::SubmitFrontAskAhead, ahead_started);
        }
    }

    fn plan_front(runs: &[&HostList], parts: &[usize]) -> FrontRefresh {
        let steps: usize = runs.iter().map(|list| list.deferred().copies.len()).sum();
        let (spans, copies) = if crate::watch::port_guard_plan()
            && runs.len() >= 2
            && steps >= WIDE_PLAN_STEPS
        {
            #[derive(Clone, Copy)]
            struct Lists(*const *const HostList, usize);
            // SAFETY: the lists outlive `wide_run`, which finishes all jobs before returning.
            unsafe impl Send for Lists {}
            unsafe impl Sync for Lists {}
            let lists: Vec<*const HostList> =
                runs.iter().map(|&list| std::ptr::from_ref(list)).collect();
            let at = Lists(lists.as_ptr(), lists.len());
            let fronts: std::sync::Arc<Vec<std::sync::Mutex<Option<ListFront>>>> =
                std::sync::Arc::new((0..runs.len()).map(|_| std::sync::Mutex::new(None)).collect());
            let jobs: Vec<Box<dyn FnOnce() + Send>> = (0..runs.len())
                .map(|n| {
                    let out = fronts.clone();
                    Box::new(move || {
                        let at = at;
                        debug_assert!(n < at.1);
                        // SAFETY: as above; `list.deferred()` takes the list's own lock.
                        let list = unsafe { &**at.0.add(n) };
                        let front = list_front(&list.deferred().copies);
                        *out[n].lock().unwrap_or_else(|e| e.into_inner()) = Some(front);
                    }) as Box<dyn FnOnce() + Send>
                })
                .collect();
            crate::shadow::wide_run(jobs);
            drop(lists);
            let fronts: Vec<ListFront> = fronts
                .iter()
                .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default())
                .collect();
            join_fronts(&fronts, parts)
        } else {
            let mut copies: std::collections::HashMap<usize, std::sync::Arc<crate::shadow::Shadow>> =
                std::collections::HashMap::new();
            let mut touches = Vec::new();
            for (n, list) in runs.iter().enumerate() {
                if parts.contains(&n) {
                    touches.push(Touch::Part);
                }
                let mut last = 0;
                for step in &list.deferred().copies {
                    match step {
                        Step::Refresh(shadow, at, len) => {
                            let key = std::sync::Arc::as_ptr(shadow) as usize;
                            if key != last {
                                copies.entry(key).or_insert_with(|| shadow.clone());
                                last = key;
                            }
                            touches.push(Touch::Refresh(key, *at, *at + *len));
                        }
                        Step::GpuWrite(shadow, ..) => {
                            touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize));
                        }
                        _ => {}
                    }
                }
            }
            (front_spans(touches.into_iter()), copies)
        };
        FrontRefresh { spans, copies }
    }

    fn flush_refreshes_only(&mut self) -> u64 {
        self.index.clear();
        self.last_refresh = (0, 0);
        let due = std::mem::take(&mut self.refreshes);
        self.flush_entries(due)
    }

    fn flush(&mut self) {
        let total_began = self.measure_deferred.then(std::time::Instant::now);
        let mut excluded_ns = self.flush_refreshes_only();
        if prep_rest() {
            excluded_ns += self.finish_rest();
        }
        self.flush_step_timings();
        if let Some(began) = total_began {
            crate::record_timing::add(
                crate::record_timing::Stage::SubmitDeferredFinalFlush,
                (began.elapsed().as_nanos() as u64).saturating_sub(excluded_ns),
            );
        }
    }

    fn flush_overlapping(&mut self, at: usize, len: usize) -> u64 {
        if len == 0 || self.refreshes.is_empty() {
            return 0;
        }
        let end = at.saturating_add(len);
        if !self.refreshes.iter().any(|&(_, from, to)| ranges_overlap(from, to, at, end)) {
            return 0;
        }
        let mut due = Vec::new();
        let mut keep = Vec::with_capacity(self.refreshes.len());
        self.index.clear();
        self.last_refresh = (0, 0);
        for entry in self.refreshes.drain(..) {
            if ranges_overlap(entry.1, entry.2, at, end) {
                due.push(entry);
            } else {
                self.index.insert(std::sync::Arc::as_ptr(&entry.0) as usize, keep.len());
                keep.push(entry);
            }
        }
        self.refreshes = keep;
        self.flush_entries(due)
    }

    fn flush_entries(&mut self, mut due: Vec<RefreshEntry>) -> u64 {
        if due.is_empty() {
            return 0;
        }
        let started_flush = self.measure_deferred.then(std::time::Instant::now);
        self.record_flush(&due);
        // One write-watch asking for the copies that lie close together,
        // not one per copy, unless `ask_once` already covers the submission.
        let skip_ahead = (self.parallel || crate::watch::watch_lean()) && crate::watch::ask_once_kept();
        if skip_ahead && due.len() > 1 && self.measure_deferred {
            crate::record_timing::add_prep_watch_ask_ahead_skipped();
        }
        let ahead = due.len() > 1 && !skip_ahead;
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = due
                .iter()
                .filter(|r| !r.0.unwatched())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let min_wide = if self.parallel { 2 } else { 4 };
        if wide_refresh() && due.len() >= min_wide {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            if self.parallel && self.measure_deferred {
                crate::record_timing::add_prep_watch_parallel_flush(due.len() < 4);
            }
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            let jobs: Vec<Box<dyn FnOnce() + Send>> = if crate::shadow::refresh_copy_fast() {
                Self::gather_jobs_with(&mut due, self.parallel, Self::update_batch)
            } else {
                due.drain(..)
                    .map(|(shadow, from, to)| Box::new(move || Self::update(&shadow, from, to)) as Box<dyn FnOnce() + Send>)
                    .collect()
            };
            crate::shadow::wide_run(jobs);
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        } else if crate::shadow::refresh_copy_fast() && due.len() > 1 {
            Self::update_batch(&due);
        } else {
            for (shadow, from, to) in due.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
        started_flush.map_or(0, |b| {
            let ns = b.elapsed().as_nanos() as u64;
            crate::record_timing::add(crate::record_timing::Stage::SubmitDeferredFlush, ns);
            ns
        })
    }
}

fn early_refresh_range(written: &[(usize, usize)], from: usize, to: usize) -> bool {
    // Copy-back and watch operate pagewise. Physical views can also be
    // written through another title address.
    let first = from & !(crate::watch::PAGE - 1);
    let end = to.next_multiple_of(crate::watch::PAGE);
    !touches(written, first, end) && crate::inplace::views_between(first, end).is_empty()
}

/// What a step is to the copies' refreshes, for [`front_spans`].
enum Touch {
    Refresh(usize, usize, usize),
    Write(usize),
    Part,
}

/// Per copy what is refreshed in front of joined parts' steps: everything
/// refreshed up to the copy's first shader write in each part (`Touch::Part`
/// begins another part). What a part refreshes after giving a copy to its
/// shaders stays where it stands (around what its shaders write).
fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut at: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let (mut part, mut last) = (1u32, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// Steps of a submission's lists from which [`Batch::refresh_front`] builds
/// each list's part on worker threads (`VICTORY_PORT_GUARD_PLAN`).
const WIDE_PLAN_STEPS: usize = 4096;

/// One list's part of [`front_spans`].
#[derive(Default)]
struct ListFront {
    /// Copies touched in order of first touch: `(key, min_from, max_to, written)`.
    copies: Vec<(usize, usize, usize, bool)>,
    /// Copies the list refreshes, by address.
    shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)>,
}

/// Folds one list's deferred steps into its [`ListFront`].
fn list_front(steps: &[Step]) -> ListFront {
    let mut shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)> = Vec::new();
    let mut refreshed: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let touches = steps.iter().filter_map(|step| match step {
        Step::Refresh(shadow, from, len) => {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if refreshed.insert(key) {
                shadows.push((key, shadow.clone()));
            }
            Some(Touch::Refresh(key, *from, *from + *len))
        }
        Step::GpuWrite(shadow, ..) => Some(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
        _ => None,
    });
    ListFront {
        copies: fold_touches(touches),
        shadows,
    }
}

/// Folds touches of one list per copy in first-touch order into
/// `(key, from, to, written)` before the first shader write in the list.
fn fold_touches(touches: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize, bool)> {
    let mut at: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut copies: Vec<(usize, usize, usize, bool)> = Vec::new();
    let mut last = usize::MAX;
    for touch in touches {
        let (key, range) = match touch {
            Touch::Refresh(key, from, to) => (key, Some((from, to))),
            Touch::Write(key) => (key, None),
            _ => continue,
        };
        let i = if copies.get(last).is_some_and(|c| c.0 == key) {
            last
        } else {
            *at.entry(key).or_insert_with(|| {
                copies.push((key, usize::MAX, 0, false));
                copies.len() - 1
            })
        };
        last = i;
        let c = &mut copies[i];
        match range {
            Some((from, to)) if !c.3 => (c.1, c.2) = (c.1.min(from), c.2.max(to)),
            Some(_) => {}
            None => c.3 = true,
        }
    }
    copies
}

/// Joins per-list folds in list order across `parts` boundaries, producing the
/// exact same spans in the exact same order as [`front_spans`].
fn join_keys<'a>(
    lists: impl Iterator<Item = &'a [(usize, usize, usize, bool)]>,
    parts: &[usize],
) -> Vec<(usize, usize, usize)> {
    let mut at: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let mut part = 1u32;
    for (n, copies) in lists.enumerate() {
        if parts.contains(&n) {
            part += 1;
        }
        for &(key, from, to, written) in copies {
            let i = *at.entry(key).or_insert_with(|| {
                spans.push((key, usize::MAX, 0));
                given.push(0);
                spans.len() - 1
            });
            if given[i] != part && from < to {
                (spans[i].1, spans[i].2) = (spans[i].1.min(from), spans[i].2.max(to));
            }
            if written {
                given[i] = part;
            }
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// Joins per-list [`ListFront`]s into `front_spans` and a map of copies.
fn join_fronts(
    fronts: &[ListFront],
    parts: &[usize],
) -> (
    Vec<(usize, usize, usize)>,
    std::collections::HashMap<usize, std::sync::Arc<crate::shadow::Shadow>>,
) {
    let mut shadows: std::collections::HashMap<usize, std::sync::Arc<crate::shadow::Shadow>> =
        std::collections::HashMap::new();
    for front in fronts {
        for (key, shadow) in &front.shadows {
            shadows.entry(*key).or_insert_with(|| shadow.clone());
        }
    }
    let spans = join_keys(fronts.iter().map(|f| f.copies.as_slice()), parts);
    (spans, shadows)
}

#[cfg(test)]
mod front_tests {
    use super::{Touch, fold_touches, front_spans, join_keys};

    #[test]
    fn an_early_refresh_avoids_the_whole_page_of_a_pending_write() {
        use crate::watch::PAGE;
        let base = 8 * PAGE;
        let written = [(base + 16, base + 32)];
        assert!(!super::early_refresh_range(&written, base + 64, base + 128));
        assert!(super::early_refresh_range(&written, base + PAGE, base + PAGE + 32));
    }

    #[test]
    #[ignore = "needs stale refresh overlap, relay and VRAM buffers in a process of its own"]
    fn a_stale_wait_overlaps_an_independent_vram_refresh() {
        use super::*;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

        let host = host().expect("the blocked producer test needs a D3D12 device");
        assert!(stale_refresh_overlap() && late());
        const PAGE: usize = crate::watch::PAGE;
        const WRITE_WATCH: u32 = 0x20_0000;
        let title = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
        assert!(!title.is_null());
        let addresses = [0, 1, 2, 3].map(|i| (title as usize + i * PAGE) as u64);
        let [pending, independent, uploading, cpu_written] = addresses.map(|at| {
            crate::shadow::register(1, at, PAGE as u64);
            let shadow = crate::shadow::find(at, PAGE as u64).unwrap();
            assert!(shadow.carded());
            shadow
        });
        let (upload, data) = host.upload_buffer(PAGE as u64).unwrap();
        let (out, read) = host.shared_buffer(PAGE as u64).unwrap();
        let producer = host.new_list().unwrap();
        unsafe {
            data.write(0x91);
            title.add(2 * PAGE).write(0x22);
        }
        pending.refresh(&producer, addresses[0], PAGE as u64);
        pending.gpu_writes(&producer, addresses[0], PAGE as u64);
        uploading.refresh(&producer, addresses[2], PAGE as u64);
        // The first flight reads its own upload and writes a byte beside
        // the byte the title will change in the pending buffer.
        unsafe {
            producer.list.CopyBufferRegion(&out, 0, &uploading.buffer, 0, 1);
            producer.list.CopyBufferRegion(&pending.buffer, 4, &upload, 0, 1);
            producer.list.ResourceBarrier(&[transition(&pending.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
        }
        producer.close();
        let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        unsafe { host.queue.Wait(&gate, 1).unwrap() };
        host.execute_parts(vec![crate::list::Detached::ours(producer)], vec![0], &[]);

        unsafe {
            title.add(8).write(0x83);
            title.add(PAGE).write(0x44);
            title.add(2 * PAGE).write(0x55);
        }
        let consumer = host.new_list().unwrap();
        unsafe { consumer.defer_copy(title.add(3 * PAGE), title.add(PAGE), 1) };
        for (shadow, at) in [&pending, &independent, &uploading, &cpu_written].into_iter().zip(addresses) {
            shadow.refresh(&consumer, at, PAGE as u64);
        }
        unsafe {
            consumer.list.CopyBufferRegion(&out, 8, &pending.buffer, 0, 16);
            consumer.list.CopyBufferRegion(&out, 24, &independent.buffer, 0, 1);
            consumer.list.CopyBufferRegion(&out, 25, &uploading.buffer, 0, 1);
            consumer.list.CopyBufferRegion(&out, 26, &cpu_written.buffer, 0, 1);
        }
        consumer.close();
        let before = STALE_REFRESH[1].load(Ordering::Relaxed);
        let release = std::thread::spawn(move || {
            let started = std::time::Instant::now();
            while STALE_REFRESH[1].load(Ordering::Relaxed) == before && started.elapsed().as_secs() < 5 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let early = STALE_REFRESH[1].load(Ordering::Relaxed) - before;
            unsafe { gate.Signal(1).unwrap() };
            early
        });
        host.execute_parts(vec![crate::list::Detached::ours(consumer)], vec![0], &[]);
        let early = release.join().unwrap();
        settle_now(WHY_SYNC);
        assert_eq!(early, 1, "only the independent copy should refresh before the fence");
        unsafe {
            assert_eq!(read.read(), 0x22, "queued upload must keep its original bytes");
            assert_eq!(read.add(12).read(), 0x91);
            assert_eq!(read.add(16).read(), 0x83);
            assert_eq!(read.add(24).read(), 0x44);
            assert_eq!(read.add(25).read(), 0x55);
            assert_eq!(read.add(26).read(), 0x44);
        }
        for at in addresses {
            crate::shadow::unregister(1, at);
        }
        assert_ne!(unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) }, 0);
    }

    /// Verifies that folding each list independently and joining in order
    /// matches `front_spans` across random submissions of lists, parts,
    /// refreshes, and shader writes.
    #[test]
    fn lists_folded_apart_and_joined_give_the_submissions_spans() {
        let mut seed = 0x9e37_79b9_u64;
        let mut next = |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            let lists = 1 + next(8);
            let copies = 1 + next(6);
            let mut parts = Vec::new();
            let mut whole: Vec<Touch> = Vec::new();
            let mut folds = Vec::new();
            for n in 0..lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    whole.push(Touch::Part);
                }
                let mut mine: Vec<Touch> = Vec::new();
                for _ in 0..next(12) {
                    let key = 0x1000 * (1 + next(copies));
                    if next(5) == 0 {
                        mine.push(Touch::Write(key));
                        whole.push(Touch::Write(key));
                    } else {
                        let from = next(100);
                        let to = from + 1 + next(50);
                        mine.push(Touch::Refresh(key, from, to));
                        whole.push(Touch::Refresh(key, from, to));
                    }
                }
                folds.push(fold_touches(mine.into_iter()));
            }
            let want = front_spans(whole.into_iter());
            let got = join_keys(folds.iter().map(|f| f.as_slice()), &parts);
            assert_eq!(got, want, "parts {parts:?}");
        }
    }

    #[test]
    fn front_refresh_parallel_matches_sequential_bytes_and_ahead() {
        use crate::shadow;
        use crate::watch::PAGE;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let Some(host) = super::host() else { return };
        let _turn = crate::watch::ask_once_turn();

        let run_case = |parallel: bool| -> (Vec<Vec<u8>>, Vec<(usize, usize)>) {
            let mem = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    3 * PAGE,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
            };
            assert!(!mem.is_null());
            let base = mem as usize;
            let addrs = [base, base + PAGE, base + 2 * PAGE];
            for (i, &addr) in addrs.iter().enumerate() {
                shadow::register(1, addr as u64, PAGE as u64);
                unsafe { std::ptr::write_bytes(addr as *mut u8, (0x20 + i * 0x11) as u8, 512) };
            }
            let shadows: Vec<_> = addrs
                .iter()
                .map(|&addr| shadow::find(addr as u64, PAGE as u64).unwrap())
                .collect();

            let l1 = host.new_list().unwrap();
            l1.defer_refresh(&shadows[0], addrs[0], 128);
            l1.defer_refresh(&shadows[1], addrs[1] + 64, 128);
            let l2 = host.new_list().unwrap();
            l2.defer_gpu_write(&shadows[0], addrs[0], PAGE);
            l2.defer_refresh(&shadows[0], addrs[0] + 256, 64);
            l2.defer_refresh(&shadows[2], addrs[2], 256);
            let runs = [&l1, &l2];
            let parts = [1];

            let mut batch = super::Batch::default();
            let front = super::Batch::plan_front(&runs, &parts);
            super::with_prep_stale_parallel(parallel, || {
                batch.refresh_front(front);
            });
            let mut ahead: Vec<(usize, usize)> = batch
                .ahead
                .iter()
                .map(|(k, &(from, to))| {
                    let idx = shadows
                        .iter()
                        .position(|s| std::sync::Arc::as_ptr(s) as usize == *k)
                        .unwrap();
                    (idx, (from - addrs[idx]) * 10_000 + (to - addrs[idx]))
                })
                .collect();
            ahead.sort_unstable();
            let bytes = shadows.iter().map(|s| s.copy_bytes()).collect();
            for &addr in &addrs {
                shadow::unregister(1, addr as u64);
            }
            assert_ne!(unsafe { VirtualFree(mem, 0, MEM_RELEASE) }, 0);
            (bytes, ahead)
        };

        let (bytes_off, ahead_off) = run_case(false);
        let (bytes_on, ahead_on) = run_case(true);
        assert_eq!(bytes_on, bytes_off);
        assert_eq!(ahead_on, ahead_off);
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    crate::vram_pages::ensure_cpu(src as usize, len);
    if title_dst {
        crate::vram_pages::ensure_cpu(dst as usize, len);
    }
    crate::copyback::materialize_range(src as usize, len, crate::copyback::AccessReason::Preparing);
    if title_dst {
        crate::copyback::materialize_range(
            dst as usize,
            len,
            crate::copyback::AccessReason::Preparing,
        );
    }
    copy_mapped_raw(dst, src, len, title_dst);
}

pub(crate) fn copy_mapped_raw(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    if title_dst {
        // The kernel writes the destination: it must not be guarded.
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let whole = read(src, dst, len);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining);
            break;
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    zero(to, n);
                }
            });
        }
    });
}

/// Zeros at `to` (at most a 4 KiB piece). It may be title memory (the
/// destination of a title's copy), which can go between the question whether
/// it is there and this: with `VICTORY_SAFE_COPY=1` a page that went fails
/// the write instead of faulting.
fn zero(to: *mut u8, n: usize) {
    static ZEROS: [u8; 4096] = [0; 4096];
    if n <= ZEROS.len() && crate::safecopy::on() {
        // SAFETY: a destination page that is not there fails the copy.
        let _ = unsafe { crate::safecopy::copy(to, ZEROS.as_ptr(), n) };
        return;
    }
    // SAFETY: inside the destination, which is mapped.
    unsafe { to.write_bytes(0, n) };
}

/// Reads title memory at `src` into `dst`; materializes any deferred copy-back
/// covering `[src, src + dst.len())` first.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    crate::copyback::materialize_range(
        src as usize,
        dst.len(),
        crate::copyback::AccessReason::Preparing,
    );
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Reads title memory at `src` into `dst` without triggering lazy copy-back
/// materialization (for internal merge / diagnostics readers).
pub(crate) fn read_raw(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    crate::vram_pages::ensure_cpu(src as usize, len);
    if crate::safecopy::on() {
        // SAFETY: the destination is mapped writable memory of `len` bytes
        // (or title memory, whose page that is not there or not writable
        // fails the copy, as the kernel's would); so is a source page.
        return unsafe { crate::safecopy::copy(dst, src, len) };
    }
    // Physical pages the title shows as one run: through the section's own
    // view, with no kernel call and no first-touch faults on the title's view.
    // Not over pages a copy-back keeps unreadable until it lands (the
    // kernel's read fails there, and callers that do not land it first rely
    // on that).
    if !crate::copyback::range_has_guarded_pages(src as usize, len)
        && crate::inplace::read_through_section(src as usize, dst, len)
    {
        return true;
    }
    crate::watch::realize(src as usize, len);
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    crate::watch::realize(dst as usize, len);
    let direct = direct_writes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        if crate::safecopy::on() {
            // SAFETY: the source is our mapped host copy; a destination page
            // that is not there, or not writable, fails the copy (the caller
            // opened its guards: `crate::watch::writing`).
            return unsafe { crate::safecopy::copy(at as *mut u8, from, n) };
        }
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    // In place first, with `VICTORY_COPY_PLAIN=1` (`crate::plaincopy`): a
    // page it cannot write sends the whole write to the kernel, as before.
    if len == 0 || crate::plaincopy::write(dst, src, len) || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                write(at, n);
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// The queue everything of ours runs on, for a call that must go to it
    /// in order with the lists (`crate::tiles`: a texture's levels are
    /// given memory ahead of the list that uploads them).
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// The fence each submission signals, for a layer that retires its own copies.
    pub(crate) fn submission_fence(&self) -> &ID3D12Fence {
        &self.fence
    }

    /// The adapter this device was opened on, if the system named one.
    pub(crate) fn local_adapter(&self) -> Option<&IDXGIAdapter3> {
        self.adapter.as_ref()
    }

    /// A read-back buffer of at least `size` bytes, reusing one from the
    /// shared pool when available. Returns `(buffer, capacity)`.
    pub(crate) fn take_read_back(&self, size: u64) -> Option<(ID3D12Resource, u64)> {
        let min_size = size.max(1);
        if readback_pool_on() {
            let max_cap = pool_max_cap(min_size);
            if let Some((buf, cap)) = READBACK_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take(min_size, max_cap)
            {
                POOL_STATS[2].fetch_add(1, Ordering::Relaxed);
                return Some((buf, cap));
            }
            POOL_STATS[3].fetch_add(1, Ordering::Relaxed);
        }
        let alloc = if readback_pool_on() {
            min_size.next_multiple_of(64 << 10)
        } else {
            min_size
        };
        let buffer = self.read_back_buffer(alloc)?;
        Some((buffer, alloc))
    }

    /// A buffer in the upload heap, mapped for writing, reusing one from the
    /// shared pool when available. Returns `(buffer, mapping, capacity)`.
    pub(crate) fn take_upload(&self, size: u64) -> Option<(ID3D12Resource, *mut u8, u64)> {
        self.take_upload_counted(size).map(|(buffer, data, cap, _)| (buffer, data, cap))
    }

    /// Like [`Host::take_upload`], also returning whether the buffer came from `UPLOAD_POOL`.
    pub(crate) fn take_upload_counted(&self, size: u64) -> Option<(ID3D12Resource, *mut u8, u64, bool)> {
        let min_size = size.max(1);
        if upload_pool_on() {
            let max_cap = pool_max_cap(min_size);
            if let Some((UploadBuf(buf, ptr), cap)) = UPLOAD_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take(min_size, max_cap)
            {
                POOL_STATS[0].fetch_add(1, Ordering::Relaxed);
                return Some((buf, ptr as *mut u8, cap, true));
            }
            POOL_STATS[1].fetch_add(1, Ordering::Relaxed);
        }
        let alloc = if upload_pool_on() {
            min_size.next_multiple_of(64 << 10)
        } else {
            min_size
        };
        let (buffer, data) = self.upload_buffer(alloc)?;
        Some((buffer, data, alloc, false))
    }

    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }
}

/// One resource of a present plane, as [`Host::present`] shows it.
pub(crate) struct Layer<'a> {
    pub(crate) texture: &'a ID3D12Resource,
    /// Its host state, which it stays in.
    pub(crate) state: u32,
    /// The texels shown (left, top, right, bottom); `None`: all of them.
    pub(crate) source: Option<[i32; 4]>,
    /// Where they go, in fractions of the window; `None`: all of it.
    pub(crate) place: Option<[f32; 4]>,
}

impl Layer<'_> {
    /// The source rectangle in texels, clamped to a texture of `width` by
    /// `height`: the whole texture if none or an empty one is given.
    fn texels(&self, width: u32, height: u32) -> [i32; 4] {
        texels(self.source, width, height)
    }

    /// The destination as fractions of the window.
    fn fractions(&self) -> [f32; 4] {
        fractions(self.place)
    }
}

/// [`Layer::texels`].
fn texels(source: Option<[i32; 4]>, width: u32, height: u32) -> [i32; 4] {
    let (w, h) = (width as i32, height as i32);
    match source {
        Some([l, t, r, b]) => {
            let [l, r] = [l.clamp(0, w), r.clamp(0, w)];
            let [t, b] = [t.clamp(0, h), b.clamp(0, h)];
            if r > l && b > t { [l, t, r, b] } else { [0, 0, w, h] }
        }
        None => [0, 0, w, h],
    }
}

/// [`Layer::fractions`]: the whole window if no placement, or one that is
/// not a rectangle of fractions, is given.
// ponytail: the console's placement record is read as four fractions (the
// log shows its raw words); read it otherwise once a title shows another
// layout.
fn fractions(place: Option<[f32; 4]>) -> [f32; 4] {
    match place {
        Some([l, t, r, b])
            if [l, t, r, b].iter().all(|v| (-0.01..=1.01).contains(v)) && r > l && b > t =>
        {
            [l, t, r, b]
        }
        _ => [0.0, 0.0, 1.0, 1.0],
    }
}

/// The present pass: each layer's source rectangle drawn over its
/// destination (one triangle over a viewport the size of the destination,
/// sampled bilinearly), the first layer as it is, the others blended over
/// it with premultiplied alpha (`VICTORY_PRESENT_STRAIGHT=1`: straight).
const LAYER: &str = r#"
#define RS "RootConstants(num32BitConstants = 4, b0), DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter = FILTER_MIN_MAG_MIP_LINEAR, addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)"
cbuffer source : register(b0) { float4 source; };
Texture2DArray<float4> plane : register(t0);
SamplerState bilinear : register(s0);
struct Corner { float4 p : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
Corner corner(uint i : SV_VertexID) {
    float2 t = float2(i & 1, i >> 1) * 2.0;
    Corner c;
    c.p = float4(t.x * 2.0 - 1.0, 1.0 - t.y * 2.0, 0.0, 1.0);
    c.uv = lerp(source.xy, source.zw, t);
    return c;
}
[RootSignature(RS)]
float4 layer(Corner c) : SV_Target {
    return plane.Sample(bilinear, float3(c.uv, 0.0));
}
"#;

fn layer_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(PlanePass::new).as_ref()
}

/// Straight alpha for the planes over the first (`VICTORY_PRESENT_STRAIGHT=1`).
fn straight_alpha() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRESENT_STRAIGHT").is_some_and(|v| v == "1"))
}

/// The present pass's pipeline for a target of `format`, blending
/// (`blended`) or not.
fn make_layer(blended: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
    use windows::core::s;
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    let vs = compile(LAYER, s!("corner"), s!("vs_5_1"))?;
    let ps = compile(LAYER, s!("layer"), s!("ps_5_1"))?;
    let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    };
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: blended.into(),
        LogicOpEnable: false.into(),
        SrcBlend: if straight_alpha() { D3D12_BLEND_SRC_ALPHA } else { D3D12_BLEND_ONE },
        DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
    };
    let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
    formats[0] = format;
    // SAFETY: the root signature is inside the pixel shader; the
    // description points at live data and never releases its pointer.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: code(&vs[..]),
            PS: code(&ps[..]),
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: formats,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
        Ok((root, pipeline))
    }
}

/// The format a presented texture is read as: its family's plain one
/// (UNORM rather than sRGB, so the bytes reach the window as a copy would
/// take them). `None`: not one we read.
fn layer_view_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(DXGI_FORMAT(match format.0 {
        1..=4 => 2,
        9..=14 => 10,
        23..=25 => 24,
        26 => 26,
        27..=32 => 28,
        67 => 67,
        87 | 90 | 91 => 87,
        88 | 92 | 93 => 88,
        _ => return None,
    }))
}

/// Records into `list` the layers drawn into `back` (a `width` by `height`
/// back buffer of `format`, in the present state, left in it), each layer
/// left in its state.
fn record_layers(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    layers: &[Layer],
    (width, height, format): (u32, u32, DXGI_FORMAT),
) {
    const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    let Some(pass) = layer_pass() else { return };
    // Each texture once, those not readable by pixel shaders made so.
    let mut moved: Vec<(&ID3D12Resource, D3D12_RESOURCE_STATES)> = Vec::new();
    for l in layers {
        let state = D3D12_RESOURCE_STATES(l.state as i32);
        if state.0 & READ.0 == 0 && !moved.iter().any(|(t, _)| t.as_raw() == l.texture.as_raw()) {
            moved.push((l.texture, state));
        }
    }
    let mut to: Vec<_> = moved.iter().map(|(t, s)| transition(t, *s, READ)).collect();
    to.push(transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
    let target = host.rtv(Some(back), None);
    let (fw, fh) = (width as f32, height as f32);
    // SAFETY: an open list; live resources; our views and pipelines live as
    // long as the process.
    unsafe {
        list.ResourceBarrier(&to);
        list.ClearRenderTargetView(target, &[0.0, 0.0, 0.0, 1.0], None);
        list.OMSetRenderTargets(1, Some(&target), false, None);
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        for (i, l) in layers.iter().enumerate() {
            let desc = l.texture.GetDesc();
            let (Some(view_format), 1) = (layer_view_format(desc.Format), desc.SampleDesc.Count)
            else {
                continue;
            };
            let Some((root, pipeline)) = pass.made_with(i > 0, format, make_layer) else {
                continue;
            };
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: view_format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        FirstArraySlice: 0,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            host.device.CreateShaderResourceView(
                l.texture,
                Some(&view),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: pass.cpu + (slot * pass.step) as usize,
                },
            );
            let [sl, st, sr, sb] = l.texels(desc.Width as u32, desc.Height);
            let (w, h) = (desc.Width as f32, desc.Height as f32);
            let uv = [sl as f32 / w, st as f32 / h, sr as f32 / w, sb as f32 / h];
            let [dl, dt, dr, db] = l.fractions();
            list.SetGraphicsRootSignature(&root);
            list.SetPipelineState(&pipeline);
            list.SetGraphicsRoot32BitConstants(0, 4, uv.as_ptr().cast(), 0);
            list.SetGraphicsRootDescriptorTable(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: pass.gpu + u64::from(slot * pass.step),
                },
            );
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: dl * fw,
                TopLeftY: dt * fh,
                Width: (dr - dl) * fw,
                Height: (db - dt) * fh,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.RSSetScissorRects(&[RECT {
                left: (dl * fw).max(0.0) as i32,
                top: (dt * fh).max(0.0) as i32,
                right: (dr * fw).min(fw).ceil() as i32,
                bottom: (db * fh).min(fh).ceil() as i32,
            }]);
            list.DrawInstanced(3, 1, 0, 0);
        }
        let mut back_to: Vec<_> = moved.iter().map(|(t, s)| transition(t, READ, *s)).collect();
        back_to.push(transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT));
        list.ResourceBarrier(&back_to);
    }
}

#[cfg(test)]
mod layer_tests {
    use super::{fractions, texels};

    #[test]
    fn rectangles() {
        assert_eq!(texels(None, 1920, 1080), [0, 0, 1920, 1080]);
        assert_eq!(texels(Some([0, 0, 1280, 720]), 1920, 1080), [0, 0, 1280, 720]);
        assert_eq!(texels(Some([-5, 0, 4000, 720]), 1920, 1080), [0, 0, 1920, 720]);
        assert_eq!(texels(Some([10, 10, 10, 20]), 1920, 1080), [0, 0, 1920, 1080]);
        assert_eq!(fractions(None), [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(fractions(Some([0.0, 0.5, 1.0, 1.0])), [0.0, 0.5, 1.0, 1.0]);
        assert_eq!(fractions(Some([0.0, 0.0, 1920.0, 1080.0])), [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(fractions(Some([f32::NAN, 0.0, 1.0, 1.0])), [0.0, 0.0, 1.0, 1.0]);
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: HWND,
    meter: Meter,
    /// Presenting through AMD's frame generation swap chain
    /// (`VICTORY_FRAMEGEN=1`, [`crate::ffx`]).
    framegen: bool,
    /// With it, the interface plane drawn alone ([`framegen_ui`]).
    ui: Option<ID3D12Resource>,
    /// The run's numbers on the picture (`VICTORY_PANEL=1`, F3).
    panel: panel::Panel,
}

/// Counts across all frames since the last five-second frame-rate line.
#[derive(Default)]
struct FrameWindow {
    frames: u32,
    drawn: u64,
    longest: std::time::Duration,
    over_50ms: u32,
    over_100ms: u32,
    over_300ms: u32,
}

struct WindowSummary {
    frames: f64,
    fps: f64,
    ms: f64,
    draws: f64,
    longest_ms: f64,
    over_50ms: u32,
    over_100ms: u32,
    over_300ms: u32,
}

impl FrameWindow {
    fn new(drawn: u64) -> Self {
        Self {
            drawn,
            ..Self::default()
        }
    }

    fn record(&mut self, dt: std::time::Duration) {
        self.frames += 1;
        self.longest = self.longest.max(dt);
        if dt > std::time::Duration::from_millis(50) {
            self.over_50ms += 1;
        }
        if dt > std::time::Duration::from_millis(100) {
            self.over_100ms += 1;
        }
        if dt > std::time::Duration::from_millis(300) {
            self.over_300ms += 1;
        }
    }

    fn take(&mut self, elapsed: std::time::Duration, drawn: u64) -> WindowSummary {
        let frames = f64::from(self.frames.max(1));
        let secs = elapsed.as_secs_f64();
        let summary = WindowSummary {
            frames,
            fps: if secs > 0.0 { frames / secs } else { 0.0 },
            ms: secs * 1000.0 / frames,
            draws: drawn.saturating_sub(self.drawn) as f64 / frames,
            longest_ms: self.longest.as_secs_f64() * 1000.0,
            over_50ms: self.over_50ms,
            over_100ms: self.over_100ms,
            over_300ms: self.over_300ms,
        };
        *self = Self::new(drawn);
        summary
    }
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
struct Meter {
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    last_frame: std::time::Instant,
    window: FrameWindow,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        let drawn = crate::draw::drawn();
        Meter {
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn,
            logged: now,
            last_frame: now,
            window: FrameWindow::new(drawn),
            caption: None,
        }
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        let now = std::time::Instant::now();
        self.window.record(now.saturating_duration_since(self.last_frame));
        self.last_frame = now;
        self.frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let elapsed = now.saturating_duration_since(self.since);
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (now, 0, drawn);
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        tracing::info!(
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame"
        );
        let compute_widest = COMPUTE_GROUPS[0].swap(0, Ordering::Relaxed);
        let compute_cut = COMPUTE_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        tracing::info!(
            "indirect compute dispatches: the largest group count in x asked for {compute_widest} (run: at most 65535),              {compute_cut:.1} records per frame asked for more and were cut to that"
        );
        {
            let [clamp_dispatches, clamp_batched, clamp_uav, clamp_transitions, parts_alone, parts_batched] =
                crate::indirect::take_clamp_counts().map(|n| n as f64 / frames);
            tracing::info!(
                "indirect argument clamps per frame: {clamp_dispatches:.1} dispatches ({clamp_batched:.1} batched), {clamp_uav:.1} UAV barriers, {clamp_transitions:.1} resource transitions (VICTORY_INDIRECT_BATCH={}); dispatches in two parts (programs that take their first group): {parts_alone:.1} clamped alone, {parts_batched:.1} placed in batches (VICTORY_INDIRECT_PARTS_BATCH={})",
                crate::draw::batches(),
                u8::from(crate::draw::parts_batch())
            );
        }
        {
            let [texture_us, slots, look_us, span_us, full, mirror_us, copy_us] =
                [0, 1, 2, 3, 4, 5, 6].map(|i| crate::draw::HEAP_PASS_PARTS[i].swap(0, Ordering::Relaxed));
            let (long_us, long_slots) = crate::draw::take_longest_pass();
            tracing::info!(
                "the pass over the heap per frame (the frame line's \"heap buffers ... ms\" is both parts): {:.1} ms in its                  pass over textures picked by index; {:.0} buffer slots looked at by its pass over buffer views",
                texture_us as f64 / 1e3 / frames,
                slots as f64 / frames
            );
            tracing::info!(
                "the pass over the heap's buffer views per frame: {:.1} ms looking at the slots ({:.2} passes of all slots; \
                 summed over the threads, about {:.1} ms making host slots and {:.1} ms finding host copies), {:.1} ms on the \
                 copies' spans and refreshes; longest single pass {:.1} ms over {} slots \
                 (VICTORY_HEAP_PASS_WIDE: {} threads, VICTORY_HEAP_PASS_HOLD: {})",
                look_us as f64 / 1e3 / frames,
                full as f64 / frames,
                mirror_us as f64 / 1e3 / frames,
                copy_us as f64 / 1e3 / frames,
                span_us as f64 / 1e3 / frames,
                long_us as f64 / 1e3,
                long_slots,
                crate::draw::heap_pass_wide(),
                u8::from(crate::draw::heap_pass_hold())
            );
            let cached = crate::descriptor::host::BUFFER_SRV_CACHE_HITS.swap(0, Ordering::Relaxed);
            if cached != 0 {
                tracing::info!(per_frame = cached as f64 / frames, "placed buffer SRV templates reused");
            }
        }
        crate::shadow::exact_line(frames);
        crate::shadow::lookup_line(frames);
        crate::plaincopy::line(frames);
        crate::safecopy::line(frames);
        crate::titlewrite::line(frames);
        crate::pool::line(frames);
        crate::descriptor::sync_line(frames);
        late_line(frames);
        crate::barriers::log(frames);
        rec::line(frames);
        crate::queue::behind_line(frames);
        {
            let [busy, _, lists, shown, again, _] =
                std::array::from_fn::<f64, 6, _>(|i| crate::heap_worker::STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if busy > 0.0 {
                tracing::info!(
                    "textures picked by index, their own thread (VICTORY_HEAP_WORKER), per frame: {:.1} ms at work;                      {lists:.1} lists, {shown:.0} slots shown, {again:.1} written again before",
                    busy / 1e6
                );
            }
        }
        card_clock_line(frames, ms);
        if card_clock::active()
            && let Some(h) = host()
        {
            let reached = h.card_clock_reached();
            if card_clock::on() {
                card_clock::line(frames, reached);
            } else {
                card_clock::drain(reached);
            }
        }
        crate::shadow::back_line(frames);
        crate::land::log(frames);
        crate::shadow::copy_line(frames);
        if let Some(line) = crate::vram_pages::frame_line(frames) {
            tracing::info!("{line}");
        }
        {
            let [bytes, writes, written] = crate::shadow::mapped_window_stats();
            if bytes > 0 || writes > 0 {
                tracing::info!(
                    "windows in card memory the CPU writes: {} MB, {:.1} shader writes ({:.2} MB) declared on them (per frame)",
                    bytes >> 20,
                    writes as f64 / frames.max(1.0),
                    written as f64 / frames.max(1.0) / (1024.0 * 1024.0),
                );
            }
        }
        crate::record_timing::log(frames);
        crate::refresh_split::line(frames);
        crate::texture::outline_line();
        crate::descriptor::host::view_remakes_line();
        {
            let [merges, groups] = [0, 1].map(|i| RELAY_WIDE[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if merges > 0.0 {
                tracing::info!(
                    "landings merged on several threads per frame (VICTORY_RELAY_WIDE_MERGE=1): {merges:.1}, in {groups:.1}                      groups of copies apart from one another"
                );
            }
        }
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if passes + compares > 0.0 {
                tracing::info!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes",
                    if rehash_runs() { "on" } else { "off" }
                );
            }
        }
        lean::lean_line(frames);
        {
            let [own, asking, still, all] =
                [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
            if all >= 1.0 {
                tracing::info!(
                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                );
            }
            if let Some(line) = crate::texture::turns::line(frames) {
                tracing::info!("{line}");
            }
            let [through, left] = [0, 1].map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if through + left > 0.0 {
                tracing::info!(
                    "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                     {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there)"
                );
            }
            let [changes, waiting, under_way] = [0, 1, 2].map(|i| {
                crate::watch::REMAPS[i].swap(0, Ordering::Relaxed) as f64 / [1.0, 1e3, 1e3][i] / frames
            });
            let [same_page, unmap_map, already_committed, same_protect, uncovered_notices] =
                crate::watch::redundant_counts().map(|n| n as f64 / frames);
            let [notes_textures, notes_inplace, notes_rest] =
                [0, 1, 2].map(|i| crate::watch::REMAP_NOTES[i].swap(0, Ordering::Relaxed) as f64 / 1e3 / frames);
            if changes > 0.0
                || same_page + unmap_map + already_committed + same_protect + uncovered_notices > 0.0
            {
                tracing::info!(
                    "changes of title memory's mapping per frame: {changes:.0}, {waiting:.1} ms of them waiting for reads in place, \
                     {under_way:.1} ms under way (our notes in them: textures placed there {notes_textures:.1} ms, in-place views \
                     {notes_inplace:.1} ms, guards and the rest {notes_rest:.1} ms; the rest of the time is Windows' calls) \
                     (each holds {}; VICTORY_MAPPING_RANGES=0 holds all of title memory); \
                     redundant: {same_page:.0} same page, {unmap_map:.0} unmap+map, {already_committed:.0} already committed, \
                     {same_protect:.0} same protection, {uncovered_notices:.0} uncovered GPU notices (VICTORY_MAP_SKIP_SAME=1: now {})",
                    if crate::watch::by_range() { "the bytes it changes" } else { "all of title memory" },
                    if crate::watch::map_skip_same() { "on" } else { "off" }
                );
            }
            let calls = crate::watch::MAP_CALLS.each_ref().map(|c| c.each_ref().map(|n| n.swap(0, Ordering::Relaxed)));
            if calls.iter().any(|c| c[0] > 0) {
                let names = ["views taken away", "placeholders split", "placeholders joined", "placeholders looked up", "views mapped", "commits"];
                let parts: Vec<String> = names
                    .iter()
                    .zip(&calls)
                    .filter(|(_, c)| c[0] > 0)
                    .map(|(name, c)| {
                        format!(
                            "{:.1} {name} {:.2} ms ({:.0} µs each, {:.0} KiB each)",
                            c[0] as f64 / frames,
                            c[1] as f64 / 1e3 / frames,
                            c[1] as f64 / c[0] as f64,
                            c[2] as f64 / 1024.0 / c[0] as f64
                        )
                    })
                    .collect();
                tracing::info!("Windows' calls of the mapping changes per frame: {}", parts.join(", "));
            }
        }
        {
            let [copies, joined] = [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if copies > 0.0 {
                tracing::info!(
                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                    if join_copies() { "on" } else { "off" }
                );
            }
        }
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        let window_elapsed = now.saturating_duration_since(self.logged);
        if window_elapsed >= std::time::Duration::from_secs(5) {
            self.logged = now;
            let w = self.window.take(window_elapsed, drawn);
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            {
                let [up_hit, up_miss, rb_hit, rb_miss] = [0, 1, 2, 3].map(|i| POOL_STATS[i].load(Ordering::Relaxed));
                let [up_bytes, rb_bytes] = pool_bytes();
                let read_bytes = crate::texture::read_pool_bytes();
                tracing::info!(
                    "scratch pools: upload {} hits / {} misses ({} MB kept), readback {} hits / {} misses ({} MB kept), read scratch {} MB kept",
                    up_hit,
                    up_miss,
                    up_bytes >> 20,
                    rb_hit,
                    rb_miss,
                    rb_bytes >> 20,
                    read_bytes >> 20,
                );
                let [dropped_stg, checks_ok, skipped_reup] = crate::texture::history_stats();
                tracing::info!(
                    "texture staging & hash reuse: {dropped_stg} staging buffers dropped after upload, {checks_ok} submission checks unchanged, {skipped_reup} heap re-uploads skipped by hash"
                );
                let [soft_evict, restored, hard_drop, unpinned, evicted_bytes] = crate::resource::lru_stats();
                tracing::info!(
                    "texture LRU eviction: {soft_evict} soft-evicted ({} MB currently nonresident), {restored} restored without re-upload, {hard_drop} hard-dropped, {unpinned} pinned slots cleared",
                    evicted_bytes >> 20
                );
            }
            crate::tiles::status();
            {
                let [queued, due, away, partly, oldest] =
                    [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest written {oldest} frames ago), \
                     {away} waiting for their memory, {partly} uploaded in part; since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                     {} made slots found unmapped and made null",
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
            }
            if let Some(line) = crate::resource::follow_line() {
                tracing::info!("{line}");
            }
            if crate::texture::at_once() {
                let [ready, unmapped, full, unresolved] =
                    crate::draw::TEXTURES_AT_ONCE.each_ref().map(|c| c.load(Ordering::Relaxed));
                tracing::info!(
                    "indexed textures at draw (VICTORY_TEXTURES_AT_ONCE=1), since the start: +                     {ready} slots made ready, {unmapped} unmapped looks, {full} looks held for room, {unresolved} views still unresolved"
                );
            }
            let equal_uploads = crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed);
            if crate::resource::held_only() || equal_uploads != 0 {
                let [copies, bytes, grown, whole] = [0, 1, 2, 3].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                     levels viewed alone ({} MB on the card, {} MB of title memory whole), {grown} replaced by one with more levels, \
                     {equal_uploads} equal uploads skipped (VICTORY_TEXTURE_SAME=0: disabled)",
                    bytes >> 20,
                    whole >> 20,
                );
            }
            {
                let mode = crate::watch::page_writes();
                let [writes, bytes, guarded, plain] = [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                let [kept, dropped, slots, uploaded] =
                    [0, 1, 2, 3].map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                let faults = crate::watch::FAULT_TEXTURE_NOTICES.load(Ordering::Relaxed);
                let late = crate::draw::HEAP_TEXTURES_RECHECKED[1].load(Ordering::Relaxed);
                let beside = crate::watch::ALIAS_TEXTURE_NOTICES.load(Ordering::Relaxed);
                tracing::info!(
                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {faults} guarded blocks under texture views opened by the title's write faults, {beside} textures told of a write at another address showing their pages;                      {late} textures picked by index found changed later with nothing to tell of it;                      {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or all acts on all, guards opens guarded blocks, 1, slots, 0 counts only)",
                    bytes >> 20,
                    if mode & 1 != 0 { "opened, taken again" } else { "left as they were" },
                    if mode & 4 != 0 { "told as well" } else { "counted only" },
                    if mode & 2 != 0 { "made due again" } else { "left as they were" }
                );
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
                if crate::shadow::card_staging_lean() {
                    tracing::info!(
                        "card copies without a permanent CPU reference (VICTORY_CARD_STAGING_LEAN=1): {} MiB of title buffers, {} MiB of windows",
                        card[10] >> 20,
                        card[11] >> 20
                    );
                }
                if card_upload_lean() {
                    let [bytes, copies, batches, w0, w_mid, w_end, rehash_skipped, rehash_run, stale_merged, trans_merged] =
                        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(|i| CARD_UPLOAD_LEAN_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
                    tracing::info!(
                        "card uploads lean (VICTORY_CARD_UPLOAD_LEAN=1) per frame: {:.2} MB copied on copy queue in {:.1} copies ({:.1} batches; merged away {:.0} stale + {:.0} transient runs); \
                         direct waits: {:.1} at start, {:.1} mid-submission, {:.1} at end; rehash passes: {:.1} run, {:.1} pieces deferred/skipped",
                        bytes / 1e6,
                        copies,
                        batches,
                        stale_merged,
                        trans_merged,
                        w0,
                        w_mid,
                        w_end,
                        rehash_run,
                        rehash_skipped,
                    );
                }
                if let Some([compared, uncompared, flagged, mb]) = crate::wcskip::take_left(frames) {
                    tracing::info!(
                        "ranges left on the card (VICTORY_SKIP_WC_BACK=1) per frame: {compared:.0} pieces compared after the lists, \
                         {uncompared:.0} not compared (VICTORY_CARD_LEFT_UNCOMPARED={}); {flagged:.0} pieces found changed and left there ({mb:.1} MB)",
                        u8::from(crate::wcskip::left_uncompared())
                    );
                }
            }
            // Of a frame in the window, ms preparing submissions and ms waiting for the GPU.
            let [cpu, gpu] = [0, 1].map(|i| {
                SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / w.frames
            });
            let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
                let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
                PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / w.frames
            });
            let [back_ms, back_mb] = [0, 1].map(|i| {
                COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / w.frames
            });
            let dropped = crate::draw::take_dropped() as f64 / w.frames;
            let drop_reasons = crate::draw::take_dropped_reasons();
            let indirect = crate::list::take_indirect() as f64 / w.frames;
            // Passes over the heap's buffer views for shaders that pick them by index.
            let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / w.frames;
            let picked_ms =
                crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / w.frames;
            // Copies between depth textures and their colour twins, each way.
            let [twin_to_depth, twin_to_colour] =
                [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / w.frames);
            // Depth planes drawn from their twins.
            let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / w.frames;
            // Page faults of this process per frame (soft and hard alike), and
            // its working set and commit: a copy that touches pages first
            // faults each, and the faults wait for the same lock of the
            // address space as the title's mapping changes.
            {
                use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
                use windows_sys::Win32::System::Threading::GetCurrentProcess;
                static LAST_FAULTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
                // SAFETY: our own process and a sized structure.
                if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0 {
                    let faults = u64::from(c.PageFaultCount);
                    let before = LAST_FAULTS.swap(faults, Ordering::Relaxed);
                    if before != 0 {
                        static LAST_READS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
                        let [reads, read_bytes] = [0, 1].map(|i| {
                            let now = crate::inplace::SECTION_READS[i].load(Ordering::Relaxed);
                            now.wrapping_sub(LAST_READS[i].swap(now, Ordering::Relaxed)) as f64 / w.frames
                        });
                        tracing::info!(
                            "page faults per frame: {:.0}; working set {} MB, committed {} MB; title memory read through its sections' own views: {reads:.0} reads, {:.1} MB",
                            faults.wrapping_sub(before) as f64 / w.frames,
                            c.WorkingSetSize >> 20,
                            c.PagefileUsage >> 20,
                            read_bytes / 1e6
                        );
                    }
                }
            }
            tracing::info!(
                "{w_fps:.1} fps, {w_ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {w_draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made; {drop_reasons}) and\
                 {indirect:.0} indirect; heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}; \
                 longest frame {longest:.1} ms, {over_50} frames over 50 ms, {over_100} over 100 ms, {over_300} over 300 ms",
                w_fps = w.fps,
                w_ms = w.ms,
                w_draws = w.draws,
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{}; depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                drop_reasons = crate::draw::format_dropped_reasons(&drop_reasons, w.frames),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed),
                longest = w.longest_ms,
                over_50 = w.over_50ms,
                over_100 = w.over_100ms,
                over_300 = w.over_300ms,
            );
            crate::texture_store::log();
            crate::pipeline::log_hold();
            crate::texture::rate::log();
            let skipped = crate::texture::skipped_counts();
            if skipped.iter().any(|&n| n > 0) {
                tracing::info!(
                    "title textures skipped at upload: no_layout={} unaddressable_swizzle={} msaa={} xor_disabled={} no_upload_buffer={} detile_failed={}",
                    skipped[0], skipped[1], skipped[2], skipped[3], skipped[4], skipped[5]
                );
            }
            if crate::detile::on() {
                let [made, whole, pages, page_bytes, cpu] = crate::texture::on_card_counts();
                tracing::info!(
                    "title textures detiled on the card so far: {made} staging buffers ({cpu} left to the CPU), {whole} whole copies of their memory, {pages} copies of the pages written ({:.1} MB)",
                    page_bytes as f64 / 1e6
                );
            }
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let text = format!(" | VIctory {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows `layers`, each in its state (a host state) and staying in it,
    /// as frame `frame` (saved if captures are on): one whole texture of a
    /// swap chain format is copied, as before; else they are drawn one over
    /// the other ([`record_layers`]) into a window the size of the largest.
    /// `None` if nothing was shown; else, in diagnostics builds, whether the
    /// frame was black (known for a copied texture only).
    pub(crate) fn present(&self, layers: &[Layer], frame: u64) -> Option<bool> {
        crate::copyback::maybe_report();
        let first = layers.first()?;
        let texture = first.texture;
        let state = first.state;
        // SAFETY: live resources.
        let descs: Vec<_> = layers.iter().map(|l| unsafe { l.texture.GetDesc() }).collect();
        let desc = &descs[0];
        let whole = [0, 0, desc.Width as i32, desc.Height as i32];
        let copied = layers.len() == 1
            && first.texels(desc.Width as u32, desc.Height) == whole
            && first.fractions() == [0.0, 0.0, 1.0, 1.0]
            && swap_format(desc.Format).is_some();
        let (format, width, height) = if copied {
            (swap_format(desc.Format)?, desc.Width as u32, desc.Height)
        } else {
            let Some(format) = descs.iter().find_map(|d| swap_format(d.Format)) else {
                tracing::warn!(format = desc.Format.0, "cannot present this format");
                return None;
            };
            let width = descs.iter().map(|d| d.Width as u32).max()?;
            (format, width, descs.iter().map(|d| d.Height).max()?)
        };
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            for (list, flown) in &mut p.ahead {
                list.reset();
                list.close();
                *flown = 0;
            }
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(BUFFERS, width, height, format, DXGI_SWAP_CHAIN_FLAG(0))
            };
            match resized {
                Ok(()) => {
                    (p.width, p.height, p.format) = (width, height, format);
                    if p.framegen {
                        crate::ffx::framegen_display(width, height, format.0);
                        p.ui = None;
                    }
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "the swap chain's buffers were made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                    watch_swap_buffers(&p.swap_chain);
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state as i32);
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            #[cfg(feature = "diagnostics")]
            let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            let list = &copy.list;
            #[cfg(feature = "diagnostics")]
            let mut seen = (None, None);
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            let mut ui = None;
            if copied {
                list.ResourceBarrier(&[
                    transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(
                        &back,
                        D3D12_RESOURCE_STATE_PRESENT,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ),
                ]);
                list.CopyResource(&back, texture);
                #[cfg(feature = "diagnostics")]
                {
                    seen.0 = crate::capture::wanted(frame)
                        .then(|| crate::capture::read_back(&self.device, list, texture))
                        .flatten();
                    seen.1 = if slot.is_some() { None } else { crate::capture::probe(&self.device, list, texture) };
                }
                list.ResourceBarrier(&[
                    transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state),
                    transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_PRESENT,
                    ),
                ]);
            } else {
                // With frame generation a full-window interface plane is
                // drawn alone, for the SDK to compose over real and
                // generated frames (else it would be interpolated too).
                ui = (p.framegen && layers.len() == 2 && layers[1].fractions() == [0.0, 0.0, 1.0, 1.0])
                    .then(|| framegen_ui(self, &mut p.ui, (width, height, format)))
                    .flatten();
                match &ui {
                    Some(ui) => {
                        record_layers(self, list, &back, &layers[..1], (width, height, format));
                        record_layers(self, list, ui, &layers[1..], (width, height, format));
                    }
                    None => record_layers(self, list, &back, layers, (width, height, format)),
                }
            }
            #[cfg(feature = "diagnostics")]
            let (capture, probe) = seen;
            // (`VICTORY_PANEL=1`: the box of numbers over the picture.)
            p.panel.draw(self, copy, &back, (width, height), format);
            if slot.is_some() {
                copy.keep(&back);
                for l in layers {
                    copy.keep(l.texture);
                }
                if let Some(ui) = &ui {
                    copy.keep(ui);
                }
            }
            copy.set_clock_kind(card_clock::Kind::Present);
            copy.close();
            match slot {
                Some(i) => {
                    let flown = self.execute_own(copy);
                    p.ahead[i].1 = flown;
                }
                None => self.execute(&[copy]),
            }
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            if p.framegen {
                crate::ffx::framegen_before_present(ui.as_ref(), !straight_alpha());
            }
            let _ = p.swap_chain.Present(0, DXGI_PRESENT(0));
            if p.framegen {
                crate::ffx::framegen_after_present(p.swap_chain.GetLastPresentCount().ok());
            }
            p.meter.frame(p.hwnd);
            p.panel.frame(false);
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let framegen = if crate::ffx::framegen_on() {
                crate::ffx::framegen_swap_chain(hwnd, &desc, &factory, &self.queue)
            } else {
                None
            };
            let swap_chain = match &framegen {
                Some(swap_chain) => {
                    crate::ffx::framegen_display(width, height, format.0);
                    swap_chain.clone()
                }
                None => factory
                    .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                    .cast::<IDXGISwapChain3>()?,
            };
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, format = format.0, "presenting to a window");
            self.log_video_memory("right after the swap chain is made");
            watch_swap_buffers(&swap_chain);
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
                meter: Meter::new(),
                panel: panel::Panel::new(),
                framegen: framegen.is_some(),
                ui: None,
            })
        }
    }
}

/// The swap chain's buffers are the card's memory, made by DXGI rather than
/// by a host texture. Watching again after a resize counts the new ones;
/// a buffer already watched is not counted twice.
fn watch_swap_buffers(swap_chain: &IDXGISwapChain3) {
    for index in 0..BUFFERS {
        // SAFETY: our swap chain. A buffer that is not made yet is skipped.
        if let Ok(back) = unsafe { swap_chain.GetBuffer::<ID3D12Resource>(index) } {
            crate::card_ledger::watch_committed(&back, crate::card_ledger::FRAME);
        }
    }
}

/// The interface texture frame generation composes ([`crate::ffx`]): the
/// window's size and format, in the common state, made once per size.
fn framegen_ui(
    host: &Host,
    ui: &mut Option<ID3D12Resource>,
    (width, height, format): (u32, u32, DXGI_FORMAT),
) -> Option<ID3D12Resource> {
    if ui.is_none() {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width.into(),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        // SAFETY: plain creation of a render target.
        let made = unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, ui)
        };
        if let Err(e) = made {
            static REPORTED: std::sync::Once = std::sync::Once::new();
            REPORTED.call_once(|| {
                tracing::warn!(error = %e, "no interface texture for frame generation: the interface is composed into the image");
            });
        } else if let Some(texture) = ui.as_ref() {
            crate::card_ledger::watch_committed(texture, crate::card_ledger::FRAME);
        }
    }
    ui.clone()
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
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
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// Whether buffers can lie in the card's memory and be mapped by the CPU
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, and a system and driver
    /// that offer it); logged once.
    pub(crate) fn mapped_card_memory(&self) -> bool {
        static THERE: OnceLock<bool> = OnceLock::new();
        *THERE.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS16,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.GPUUploadHeapSupported.as_bool();
            tracing::info!(supported, "card memory the CPU maps");
            supported
        })
    }

    /// A buffer in the card's own memory that the CPU maps, shaders read and
    /// (with `written`) may write. The CPU should only write it: a read of the
    /// mapping crosses the bus a few bytes at a time.
    pub(crate) fn mapped_card_buffer(&self, size: u64, written: bool) -> Option<(ID3D12Resource, *mut u8)> {
        if !self.mapped_card_memory() {
            return None;
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if written {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no buffer in card memory the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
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
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => {
                if let Some(buffer) = buffer.as_ref() {
                    crate::card_ledger::watch_committed(buffer, crate::card_ledger::UAV);
                }
                buffer
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

/// A wait for every earlier unordered-access write to `resource`.
pub(crate) fn uav_barrier_on(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    }
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("VIctory"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod trail {
    /// The trail keeps the newest things, and the report made when the
    /// host device is removed says them and the pipeline library's state
    /// (no card is asked for any of it).
    #[test]
    fn the_removal_report_says_the_newest_things_done() {
        for n in 0..super::TRAIL_MOST + 5 {
            super::trail(|| format!("thing {n} done"));
        }
        let text = super::removal_context();
        assert!(text.contains("the submitting thread was"));
        assert!(text.contains("pipeline library: no call running"));
        assert!(text.contains(&format!("thing {} done", super::TRAIL_MOST + 4)));
        assert!(!text.contains("thing 4 done"), "the oldest entries are dropped");
    }
}

#[cfg(test)]
mod spare {
    use super::Spare;

    /// Kept things come back by size, the last given first, and nothing is
    /// kept past the limit.
    #[test]
    fn kept_things_come_back_by_size_within_the_limit() {
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.give(1, 4, 10), None);
        assert_eq!(spare.give(2, 1, 10), None);
        assert_eq!(spare.give(3, 4, 10), None);
        assert_eq!(spare.bytes, 9);
        // Past the limit: handed back, nothing changes.
        assert_eq!(spare.give(4, 4, 10), Some(4));
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(2), None, "no thing of that size");
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.take(4), Some(1));
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.take(1), Some(2));
        assert_eq!(spare.bytes, 0);
        assert!(spare.kept.is_empty());
    }
}

#[cfg(test)]
mod batch {   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::Batch;
    use std::sync::Arc;

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn texture_written_by_overlap_or_unknown_span() {
        assert!(super::texture_written((0x1000, 0x2000), 0x1fff, 1));
        assert!(super::texture_written((0x1000, 0x2000), 0x0, 0x1001));
        assert!(!super::texture_written((0x1000, 0x2000), 0x2000, 0x100));
        assert!(!super::texture_written((0x1000, 0x2000), 0x0, 0x1000));
        assert!(super::texture_written((0, 0), 0x5000, 4));
        assert!(super::texture_written((0x3000, 0x3000), 0x5000, 4));
        assert!(!super::texture_written((0x1000, 0x2000), usize::MAX - 4, 8));
    }

    #[test]
    fn a_copy_elsewhere_keeps_textures_checked() {
        let mut batch = Batch::default();
        let (a, b, c) = (Arc::new(1u32), Arc::new(2u32), Arc::new(3u32));
        // Noted with their spans, as `texture_due_in` does with the switch;
        // `c` with none known.
        for (t, span) in [(&a, (0x10_000, 0x20_000)), (&b, (0x40_000, 0x50_000)), (&c, (0, 0))] {
            assert!(batch.texture_due(t));
            batch.texture_spans.insert(Arc::as_ptr(t) as usize, span);
        }
        batch.title_written_keeping(0x48_000, 0x100);
        // `a` was not written: still checked; `b` was, and `c` may have been.
        assert!(!batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        assert!(batch.texture_due(&c));
        // A texture noted with no span (switch off when it was due) is due again.
        let d = Arc::new(4u32);
        assert!(batch.texture_due(&d));
        batch.title_written_keeping(0x90_000, 0x100);
        assert!(batch.texture_due(&d));
        // Without the switch every copy makes all due again.
        if !super::texture_due_range() {
            assert!(!batch.texture_due(&a));
            batch.title_written_at(0x90_000, 0x100);
            assert!(batch.texture_due(&a));
        }
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn vram_idle_ms_scales_with_pressure() {
        use super::vram_idle_ms;
        let gib = 1024 * 1024 * 1024;
        // Normal (< 75%)
        assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
        // Moderate (75%..85%)
        assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
        // High (>= 85%, including over-budget)
        assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
        // Missing or zero budget falls back to normal
        assert_eq!(vram_idle_ms(None), 5_000);
        assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
    }

    #[test]
    fn ram_trim_switch_reads_mebibytes_and_defaults_off() {
        assert_eq!(super::ram_trim_from(None), None);
        assert_eq!(super::ram_trim_from(Some("0")), None);
        assert_eq!(super::ram_trim_from(Some("x")), None);
        assert_eq!(super::ram_trim_from(Some(" 4096 ")), Some(4096 << 20));
    }

    #[test]
    fn textures_are_kept_while_the_card_has_room() {
        use super::vram_keep;
        let gib = 1 << 30;
        assert_eq!(vram_keep(100 * gib, 87 * gib).0, 600_000);
        // Past it: the longest idle ones, enough to come down to 85 %.
        let (ms, bytes) = vram_keep(100 * gib, 90 * gib);
        assert_eq!((ms, bytes), (5_000, 5 * gib));
        assert_eq!(vram_keep(100 * gib, 120 * gib), (1_500, 35 * gib));
        assert_eq!(vram_keep(0, 7).0, 5_000);
    }

    #[test]
    fn ram_idle_ms_scales_with_pressure() {
        use super::ram_idle_ms;
        let gib = 1024 * 1024 * 1024;
        // Normal (>= 4 GiB)
        assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
        // Moderate (2 GiB..4 GiB)
        assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
        // High (< 2 GiB)
        assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
        // Missing falls back to normal
        assert_eq!(ram_idle_ms(None), 10_000);
    }

    #[test]
    fn sized_pool_reuses_smallest_fit_respects_cap_and_trims_idle() {
        use super::{SizedPool, pool_max_cap};
        let mut pool: SizedPool<&'static str> = SizedPool::new();
        assert_eq!(pool.give("a", 64 << 10, 512 << 10, 100), None);
        assert_eq!(pool.give("b", 256 << 10, 512 << 10, 200), None);
        assert_eq!(pool.give("c", 192 << 10, 512 << 10, 300), None);
        // Exceeding max_bytes rejects the entry.
        assert_eq!(pool.give("too_big", 128 << 10, 512 << 10, 350), Some("too_big"));
        assert_eq!(pool.bytes, (64 + 256 + 192) << 10);

        // Requesting 128 KiB picks 192 KiB (smallest fit <= max_cap), not 256 KiB.
        assert_eq!(pool.take(128 << 10, pool_max_cap(128 << 10)), Some(("c", 192 << 10)));
        // Requesting 16 KiB does not take 256 KiB because 256 KiB > pool_max_cap(16 KiB) = 80 KiB.
        assert_eq!(pool.take(16 << 10, pool_max_cap(16 << 10)), Some(("a", 64 << 10)));
        assert_eq!(pool.take(16 << 10, pool_max_cap(16 << 10)), None);

        // Idle trimming removes only entries older than max_age_ms.
        assert_eq!(pool.give("fresh", 64 << 10, 512 << 10, 1_500), None);
        let dropped = pool.trim_idle(1_000, 1_600);
        assert_eq!(dropped, vec!["b"]);
        assert_eq!(pool.bytes, 64 << 10);
    }

    #[test]
    fn rtv_dsv_cache_hits_evicts_and_invalidates_by_resource() {
        use super::{RTV_CACHE_SLOTS, RtvDsvCache};
        let mut cache = RtvDsvCache::new();
        let k1 = (0x1000, true, [1, 2, 3, 4, 5, 6]);
        let k2 = (0x2000, false, [0; 6]);
        let s1 = cache.insert(k1);
        let s2 = cache.insert(k2);
        assert_eq!(cache.get(&k1), Some(s1));
        assert_eq!(cache.get(&k2), Some(s2));
        assert_ne!(s1, s2);
        cache.invalidate(0x1000);
        assert_eq!(cache.get(&k1), None);
        assert_eq!(cache.get(&k2), Some(s2));
        for i in 0..RTV_CACHE_SLOTS {
            cache.insert((0x3000 + i * 16, false, [0; 6]));
        }
        assert_eq!(cache.get(&k2), None);
    }

    #[test]
    fn raw_memory_reads_follow_each_list_and_guest_copies() {
        let mut first = super::Deferred::default();
        let mut second = super::Deferred::default();
        assert_eq!(first.raw_copies.advance(2, false), (0..2, 2..2));
        assert_eq!(second.raw_copies.advance(5, true), (0..5, 0..5));
        assert_eq!(first.raw_copies.advance(5, true), (2..5, 0..5));
        assert_eq!(first.raw_copies.advance(5, true), (5..5, 5..5));
        first.invalidate_refreshes();
        assert_eq!(first.raw_copies.advance(5, false), (0..5, 5..5));
        assert_eq!(first.raw_copies.advance(6, true), (5..6, 5..6));
    }

    #[test]
    fn frame_window_counts_all_frames_and_hitches_and_resets() {
        use std::time::Duration;
        use super::FrameWindow;

        let mut window = FrameWindow::new(100);
        // Earlier frames in the 5-second window include hitches and exact boundaries;
        // the last slice has only fast 20 ms frames.
        let dts_ms = [
            20, 50, 51, 100, 101, 300, 301, 420,
            20, 20, 20, 20,
        ];
        for ms in dts_ms {
            window.record(Duration::from_millis(ms));
        }
        let elapsed = Duration::from_secs(5);
        let s = window.take(elapsed, 100 + 240);
        assert_eq!(s.frames, 12.0);
        assert!((s.fps - 2.4).abs() < 1e-9);
        assert!((s.ms - 5000.0 / 12.0).abs() < 1e-9);
        assert!((s.draws - 20.0).abs() < 1e-9);
        assert!((s.longest_ms - 420.0).abs() < 1e-9);
        // Strict > 50 ms: 51, 100, 101, 300, 301, 420 (6 frames)
        // Strict > 100 ms: 101, 300, 301, 420 (4 frames)
        // Strict > 300 ms: 301, 420 (2 frames)
        assert_eq!((s.over_50ms, s.over_100ms, s.over_300ms), (6, 4, 2));

        // Reset: a clean subsequent window starts from the new drawn baseline.
        for _ in 0..4 {
            window.record(Duration::from_millis(25));
        }
        let s2 = window.take(Duration::from_millis(100), 340 + 40);
        assert_eq!(s2.frames, 4.0);
        assert!((s2.fps - 40.0).abs() < 1e-9);
        assert!((s2.ms - 25.0).abs() < 1e-9);
        assert_eq!(s2.draws, 10.0);
        assert!((s2.longest_ms - 25.0).abs() < 1e-9);
        assert_eq!((s2.over_50ms, s2.over_100ms, s2.over_300ms), (0, 0, 0));
    }

    #[test]
    fn flush_join_switch_defaults_off() {
        assert!(!super::flush_join_from(None));
        assert!(!super::flush_join_from(Some("")));
        assert!(!super::flush_join_from(Some("0")));
        assert!(super::flush_join_from(Some("1")));
        assert!(super::flush_join_from(Some(" 1 ")));
    }

    fn read_shadow(shadow: &crate::shadow::Shadow, offset: usize, len: usize) -> Vec<u8> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: test shadows are small (< 64 KiB) host-mapped buffers.
        unsafe {
            shadow.buffer.Map(0, None, Some(&mut ptr)).unwrap();
            let slice = std::slice::from_raw_parts((ptr as *const u8).add(offset), len);
            let out = slice.to_vec();
            shadow.buffer.Unmap(0, None);
            out
        }
    }

    #[test]
    fn flush_join_combines_non_conflicting_flushes_across_copy_and_gpu_write() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = super::host() else { return };
        let page = crate::watch::PAGE;
        let title = unsafe {
            VirtualAlloc(std::ptr::null(), 5 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(!title.is_null());
        let base = title as usize;
        let (a, b, c, src, dst) = (base, base + page, base + 2 * page, base + 3 * page, base + 4 * page);
        unsafe {
            std::ptr::write_bytes(a as *mut u8, 0x11, 1024);
            std::ptr::write_bytes(b as *mut u8, 0x22, 1024);
            std::ptr::write_bytes(c as *mut u8, 0x33, 1024);
            std::ptr::write_bytes(src as *mut u8, 0x55, 256);
            std::ptr::write_bytes(dst as *mut u8, 0x00, 256);
        }

        for join in [false, true] {
            crate::shadow::register(1, a as u64, 1024);
            crate::shadow::register(2, b as u64, 1024);
            crate::shadow::register(3, c as u64, 1024);
            let s1 = crate::shadow::find(a as u64, 1024).unwrap();
            let s2 = crate::shadow::find(b as u64, 1024).unwrap();
            let s3 = crate::shadow::find(c as u64, 1024).unwrap();

            let list = host.new_list().unwrap();
            list.defer_refresh(&s1, a, 256);
            list.defer_gpu_write(&s1, a + 512, 128);
            list.defer_refresh(&s2, b, 256);
            list.defer_copy(dst as *mut u8, src as *const u8, 256);
            list.defer_refresh(&s3, c, 256);

            let mut batch = Batch {
                measure_deferred: true,
                join,
                ..Batch::default()
            };
            list.run_deferred(&mut batch, &|_| false);
            batch.flush();

            if !join {
                assert_eq!(batch.flush_count, 3);
                assert_eq!(batch.flush_ranges, 3);
                assert_eq!(batch.flush_bytes, 3 * 256);
                assert_eq!(batch.flush_joinable, 2);
            } else {
                assert_eq!(batch.flush_count, 1);
                assert_eq!(batch.flush_ranges, 3);
                assert_eq!(batch.flush_bytes, 3 * 256);
                assert_eq!(batch.flush_joinable, 0);
            }
            assert_eq!(read_shadow(&s1, 0, 256), vec![0x11; 256]);
            assert_eq!(read_shadow(&s2, 0, 256), vec![0x22; 256]);
            assert_eq!(read_shadow(&s3, 0, 256), vec![0x33; 256]);

            s1.copy_back_done(&[(a + 512, a + 640)]);
            crate::shadow::unregister(1, a as u64);
            crate::shadow::unregister(2, b as u64);
            crate::shadow::unregister(3, c as u64);
        }

        assert_ne!(unsafe { VirtualFree(title, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn flush_whose_range_is_read_before_next_flush_stays_in_place() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = super::host() else { return };
        let page = crate::watch::PAGE;
        let title = unsafe {
            VirtualAlloc(std::ptr::null(), 5 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(!title.is_null());
        let base = title as usize;
        let (a, b, c, src, dst) = (base, base + page, base + 2 * page, base + 3 * page, base + 4 * page);

        // 1. A GpuWrite overlapping the pending refresh forces the flush to stay in place.
        unsafe {
            std::ptr::write_bytes(a as *mut u8, 0x11, 1024);
            std::ptr::write_bytes(b as *mut u8, 0x22, 1024);
        }
        crate::shadow::register(11, a as u64, 1024);
        crate::shadow::register(12, b as u64, 1024);
        let s1 = crate::shadow::find(a as u64, 1024).unwrap();
        let s2 = crate::shadow::find(b as u64, 1024).unwrap();
        let list = host.new_list().unwrap();
        list.defer_refresh(&s1, a, 256);
        list.defer_gpu_write(&s1, a + 128, 128);
        list.defer_refresh(&s2, b, 256);
        let mut batch = Batch { measure_deferred: true, join: true, ..Batch::default() };
        list.run_deferred(&mut batch, &|_| false);
        batch.flush();
        assert_eq!(batch.flush_count, 2);
        assert_eq!(batch.flush_ranges, 2);
        assert_eq!(batch.flush_joinable, 0);
        assert_eq!(read_shadow(&s1, 0, 256), vec![0x11; 256]);
        s1.copy_back_done(&[(a + 128, a + 256)]);
        crate::shadow::unregister(11, a as u64);
        crate::shadow::unregister(12, b as u64);

        // 2. A Copy overwriting `a` keeps `s1` in place (gets pre-copy 0x11),
        //    while non-overlapping `s2` stays pending and joins `s3`.
        unsafe {
            std::ptr::write_bytes(a as *mut u8, 0x11, 1024);
            std::ptr::write_bytes(b as *mut u8, 0x22, 1024);
            std::ptr::write_bytes(c as *mut u8, 0x33, 1024);
            std::ptr::write_bytes(src as *mut u8, 0x77, 256);
        }
        crate::shadow::register(21, a as u64, 1024);
        crate::shadow::register(22, b as u64, 1024);
        crate::shadow::register(23, c as u64, 1024);
        let s1 = crate::shadow::find(a as u64, 1024).unwrap();
        let s2 = crate::shadow::find(b as u64, 1024).unwrap();
        let s3 = crate::shadow::find(c as u64, 1024).unwrap();
        let list = host.new_list().unwrap();
        list.defer_refresh(&s1, a, 256);
        list.defer_refresh(&s2, b, 256);
        list.defer_copy(a as *mut u8, src as *const u8, 256);
        list.defer_refresh(&s3, c, 256);
        let mut batch = Batch { measure_deferred: true, join: true, ..Batch::default() };
        list.run_deferred(&mut batch, &|_| false);
        batch.flush();
        assert_eq!(batch.flush_count, 2);
        assert_eq!(batch.flush_ranges, 3);
        assert_eq!(batch.flush_joinable, 0);
        assert_eq!(read_shadow(&s1, 0, 256), vec![0x11; 256]);
        assert_eq!(read_shadow(&s2, 0, 256), vec![0x22; 256]);
        assert_eq!(read_shadow(&s3, 0, 256), vec![0x33; 256]);
        crate::shadow::unregister(21, a as u64);
        crate::shadow::unregister(22, b as u64);
        crate::shadow::unregister(23, c as u64);

        // 3. A non-overlapping Copy flush followed by a GpuWrite reading that
        //    range before the next flush must not count as joinable (join=false),
        //    and with join=true flushes at GpuWrite before `writing` reads it.
        unsafe {
            std::ptr::write_bytes(a as *mut u8, 0x44, 1024);
            std::ptr::write_bytes(b as *mut u8, 0x66, 1024);
            std::ptr::write_bytes(dst as *mut u8, 0x00, 256);
        }
        for join in [false, true] {
            crate::shadow::register(31, a as u64, 1024);
            crate::shadow::register(32, b as u64, 1024);
            let s1 = crate::shadow::find(a as u64, 1024).unwrap();
            let s2 = crate::shadow::find(b as u64, 1024).unwrap();
            let list = host.new_list().unwrap();
            list.defer_refresh(&s1, a, 256);
            list.defer_copy(dst as *mut u8, src as *const u8, 256);
            list.defer_gpu_write(&s1, a, 256);
            list.defer_refresh(&s2, b, 256);
            let mut batch = Batch { measure_deferred: true, join, ..Batch::default() };
            list.run_deferred(&mut batch, &|_| false);
            batch.flush();
            assert_eq!(batch.flush_count, 2);
            assert_eq!(batch.flush_ranges, 2);
            assert_eq!(batch.flush_joinable, 0);
            assert_eq!(read_shadow(&s1, 0, 256), vec![0x44; 256]);
            assert_eq!(read_shadow(&s2, 0, 256), vec![0x66; 256]);
            s1.copy_back_done(&[(a, a + 256)]);
            crate::shadow::unregister(31, a as u64);
            crate::shadow::unregister(32, b as u64);
        }

        assert_ne!(unsafe { VirtualFree(title, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn batch_gather_jobs_combines_small_copies_and_matches_plain_flush() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = super::host() else { return };
        const COUNT: usize = 10;
        let page = crate::watch::PAGE;
        // SAFETY: test allocation of `COUNT` 64 KiB pages.
        let title = unsafe {
            VirtualAlloc(std::ptr::null(), COUNT * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(!title.is_null());
        let base = title as usize;
        let sizes = [128usize, 255, 513, 1024, 1500, 2049, 3072, 4095, 64, 777];
        for (i, &sz) in sizes.iter().enumerate() {
            let p = base + i * page;
            // SAFETY: inside `title`.
            let slice = unsafe { std::slice::from_raw_parts_mut(p as *mut u8, sz) };
            for (j, b) in slice.iter_mut().enumerate() {
                *b = ((i * 29 + j * 7 + 3) & 0xFF) as u8;
            }
        }

        let mut expected = Vec::new();
        for fast in [false, true] {
            let mut shadows = Vec::new();
            let list = host.new_list().unwrap();
            for (i, &sz) in sizes.iter().enumerate() {
                let p = base + i * page;
                let res_id = 500 + i + if fast { 100 } else { 0 };
                crate::shadow::register(res_id, p as u64, sz as u64);
                let s = crate::shadow::find(p as u64, sz as u64).unwrap();
                list.defer_refresh(&s, p, sz);
                shadows.push((res_id, p, sz, s));
            }
            let mut batch = Batch { measure_deferred: true, ..Batch::default() };
            list.run_deferred(&mut batch, &|_| false);
            if fast {
                let mut preview = batch.refreshes.clone();
                assert_eq!(preview.len(), COUNT);
                // Include a standalone job between groups of small jobs.
                preview[3].2 = preview[3].1 + (256 << 10);
                let entries = |items: &[super::RefreshEntry]| {
                    items.iter().map(|(shadow, from, to)| (shadow.id, *from, *to)).collect::<Vec<_>>()
                };
                let expected_order = entries(&preview);
                let applied = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
                let called = applied.clone();
                let jobs = Batch::gather_jobs(&mut preview, move |items| {
                    called.lock().unwrap().extend(entries(items));
                });
                assert!(preview.is_empty());
                assert!(jobs.len() < COUNT, "small entries should share worker jobs");
                for job in jobs {
                    job();
                }
                assert_eq!(*applied.lock().unwrap(), expected_order);
            }
            crate::shadow::with_refresh_copy_fast(fast, || batch.flush());
            let mut got = Vec::new();
            for (res_id, p, sz, s) in shadows {
                let bytes = read_shadow(&s, 0, sz);
                // SAFETY: this range is inside the live title allocation.
                let source = unsafe { std::slice::from_raw_parts(p as *const u8, sz) };
                assert_eq!(bytes, source);
                got.push(bytes);
                crate::shadow::unregister(res_id, p as u64);
            }
            if !fast {
                expected = got;
            } else {
                assert_eq!(got, expected);
            }
        }

        // SAFETY: `title` was allocated by this test.
        assert_ne!(unsafe { VirtualFree(title, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn prep_watch_parallel_batch_gathers_small_flushes_runs_2_plus_parallel_and_matches_off() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let Some(host) = super::host() else { return };
        let _turn = crate::watch::ask_once_turn();
        let page = crate::watch::PAGE;
        const PAGES: usize = 8;
        // SAFETY: test write-watched allocation freed at the end of the test.
        let title = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGES * page,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!title.is_null());
        let base = title as usize;
        let addr = |i: usize| base + i * page;

        let mut expected_bytes: Vec<Vec<u8>> = Vec::new();
        let mut flush_counts = [0u64; 2];

        for (idx, parallel) in [false, true].into_iter().enumerate() {
            // 0..=5: refreshed shadows; 6: copy source; 7: unrelated copy dst.
            for i in 0..6 {
                // SAFETY: inside `title`.
                unsafe { std::ptr::write_bytes(addr(i) as *mut u8, (0x10 + i) as u8, 512) };
            }
            // SAFETY: inside `title`.
            unsafe {
                std::ptr::write_bytes(addr(6) as *mut u8, 0xAA, 256);
                std::ptr::write_bytes(addr(7) as *mut u8, 0x00, 256);
            }

            let mut shadows = Vec::new();
            for i in 0..6 {
                let res_id = addr(i);
                crate::shadow::register(res_id, addr(i) as u64, 512);
                shadows.push((res_id, crate::shadow::find(addr(i) as u64, 512).unwrap()));
            }

            let list = host.new_list().unwrap();
            // Two entries before a non-conflicting Copy -> gathered when parallel=true, separate when parallel=false.
            list.defer_refresh(&shadows[0].1, addr(0), 256);
            list.defer_refresh(&shadows[1].1, addr(1), 256);
            list.defer_copy(addr(7) as *mut u8, addr(6) as *const u8, 256);
            // Third entry before a conflicting Copy on addr(0) -> addr(0) must still see pre-copy 0x10!
            list.defer_refresh(&shadows[2].1, addr(2), 256);
            list.defer_copy(addr(0) as *mut u8, addr(6) as *const u8, 256);
            // Non-overlapping GpuWrite on shadows[2] followed by Run -> must flush before Run.
            list.defer_gpu_write(&shadows[2].1, addr(2) + 256, 128);
            list.defer_refresh(&shadows[3].1, addr(3), 256);
            list.defer(|| {});
            list.defer_gpu_write(&shadows[2].1, addr(2) + 256, 128);
            // Post-Run 2-entry flush (ask_once has ended, so ask_ahead + 2-entry wide_run apply).
            list.defer_refresh(&shadows[4].1, addr(4), 256);
            list.defer_refresh(&shadows[5].1, addr(5), 256);

            let asked: Vec<(usize, usize)> = if crate::watch::watch_lean() {
                super::refresh_plan::asked_for_submit(&[&list], &[], false, parallel, None)
            } else {
                (0..6).map(|i| (addr(i), addr(i) + 512)).collect()
            };
            let mut batch = Batch {
                measure_deferred: true,
                join: parallel,
                parallel,
                collect_gpu_writes: true,
                ..Batch::default()
            };

            if parallel {
                let mut two = vec![
                    (shadows[0].1.clone(), addr(0), addr(0) + 256),
                    (shadows[1].1.clone(), addr(1), addr(1) + 256),
                ];
                let jobs_par = Batch::gather_jobs_with(&mut two, true, Batch::update_batch);
                assert_eq!(jobs_par.len(), 2, "2-entry flush should fan out to 2 worker jobs");
                let mut two_legacy = vec![
                    (shadows[0].1.clone(), addr(0), addr(0) + 256),
                    (shadows[1].1.clone(), addr(1), addr(1) + 256),
                ];
                let jobs_off = Batch::gather_jobs_with(&mut two_legacy, false, Batch::update_batch);
                assert_eq!(jobs_off.len(), 1);
            }

            crate::watch::with_prep_watch_parallel_for_test(parallel, || {
                crate::watch::ask_once_for_submit(&asked);
                list.run_deferred(&mut batch, &|_| false);
                batch.flush();
                crate::watch::ask_once_end();
            });

            flush_counts[idx] = batch.flush_count;
            assert_eq!(batch.gpu_writes_all.len(), 1);
            assert_eq!(batch.gpu_writes_all[0].1, [(addr(2) + 256, addr(2) + 384)]);
            let got: Vec<Vec<u8>> = shadows.iter().map(|(_, s)| read_shadow(s, 0, 256)).collect();
            // Copy overwrote addr(0) with 0xAA after shadows[0] flushed, so shadows[0] must keep pre-copy 0x10.
            assert_eq!(got[0], vec![0x10; 256]);
            for i in 1..6 {
                assert_eq!(got[i], vec![(0x10 + i) as u8; 256]);
            }

            if !parallel {
                expected_bytes = got;
            } else {
                assert_eq!(got, expected_bytes);
            }

            shadows[2].1.copy_back_done(&[(addr(2) + 256, addr(2) + 384)]);
            assert!(!shadows[2].1.writes_pending());
            for (i, (res_id, _)) in shadows.into_iter().enumerate() {
                crate::shadow::unregister(res_id, addr(i) as u64);
            }
        }

        assert!(
            flush_counts[1] < flush_counts[0],
            "parallel batch should gather non-conflicting flushes: parallel={} vs off={}",
            flush_counts[1],
            flush_counts[0]
        );
        // SAFETY: `title` was allocated by this test.
        assert_ne!(unsafe { VirtualFree(title, 0, MEM_RELEASE) }, 0);
        crate::watch::tests::forget_written(base, PAGES * page);
    }

    #[test]
    fn card_upload_lean_switch_defaults_off() {
        assert!(!super::card_upload_lean());
    }

    #[test]
    fn card_upload_lean_host_list_tracks_buffer_uses_and_untracked_heaps() {
        use windows::core::Interface;
        let Some(host) = super::host() else { return };
        let list = host.new_list().unwrap();
        assert!(!list.has_untracked_heap_reads());
        let (buf_a, _) = host.shared_buffer(64).unwrap();
        let (buf_b, _) = host.shared_buffer(64).unwrap();
        list.buffer_state(&buf_a, super::BUFFER_READ);
        let raw_a = buf_a.as_raw() as usize;
        let raw_b = buf_b.as_raw() as usize;
        assert!(list.uses_any_buffer(&[raw_a]));
        assert!(!list.uses_any_buffer(&[raw_b]));
        list.mark_untracked_heap_reads();
        assert!(list.has_untracked_heap_reads());
        list.close();
        list.reset();
        assert!(!list.has_untracked_heap_reads());
        assert!(!list.uses_any_buffer(&[raw_a]));
    }

    #[test]
    #[ignore = "needs VRAM buffers in a process of its own"]
    fn card_upload_lean_matches_legacy_on_copy_queue_waits_and_rehash_skips() {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = super::host() else { return };
        if !crate::shadow::cards() {
            return;
        }
        let len = 1 << 20;
        const WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: private test title memory for three independent card copies.
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), 3 * len, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(mem, 0);

        let run_workload = |lean: bool| -> (Vec<u8>, Vec<u8>, Vec<u8>, [u64; 10], u64) {
            for stat in &super::CARD_UPLOAD_LEAN_STATS {
                stat.store(0, Ordering::Relaxed);
            }
            super::CARD_PASSES[0].store(0, Ordering::Relaxed);
            super::with_card_upload_lean_for_test(lean, || {
                let addr_a = mem;
                let addr_b = mem + len;
                let addr_c = mem + 2 * len;
                // SAFETY: inside `mem` allocation.
                unsafe {
                    std::ptr::write_bytes(addr_a as *mut u8, 0x11, len);
                    std::ptr::write_bytes(addr_b as *mut u8, 0x22, len);
                    std::ptr::write_bytes(addr_c as *mut u8, 0x33, len);
                }
                let id_base = if lean { 9100 } else { 9000 };
                crate::shadow::register(id_base, addr_a as u64, len as u64);
                crate::shadow::register(id_base + 1, addr_b as u64, len as u64);
                crate::shadow::register(id_base + 2, addr_c as u64, len as u64);
                let sa = crate::shadow::find(addr_a as u64, len as u64).unwrap();
                let sb = crate::shadow::find(addr_b as u64, len as u64).unwrap();
                let sc = crate::shadow::find(addr_c as u64, len as u64).unwrap();
                assert!(sa.carded() && sb.carded() && sc.carded(), "test copies must reside in card memory");

                let (out_buf, out_ptr) = host.shared_buffer(1024).unwrap();
                let (src_up, src_up_ptr) = host.upload_buffer(128).unwrap();

                // 1. First submission: establish `before` hashes on `sa` via a GpuWrite,
                //    and initialize `sb` and `sc` cleanly.
                let l0 = host.new_list().unwrap();
                let page = crate::watch::PAGE as u64;
                sa.refresh(&l0, addr_a as u64, page);
                sb.refresh(&l0, addr_b as u64, page);
                sa.gpu_writes(&l0, addr_a as u64, 256);
                l0.buffer_state(&sa.buffer, super::BUFFER_WRITE);
                l0.buffer_state(&sb.buffer, super::BUFFER_READ);
                l0.close();
                host.execute(&[&l0]);

                // 2. Second submission: `sa` gets CPU dirty bytes WITHOUT a `GpuWrite`
                //    in this submission, while `l_first` only reads `sb` and `l_second`
                //    reads `sa` (so copy queue runs alongside `l_first`, waits before `l_second`,
                //    and `sa`'s rehash is deferred).
                // SAFETY: inside `mem` and `out_buf`.
                unsafe {
                    ((addr_a + 16) as *mut u8).write_bytes(0x5a, 32);
                    ((addr_a + 128) as *mut u8).write_bytes(0x7c, 16);
                }
                let passes_before_skip = super::CARD_PASSES[0].load(Ordering::Relaxed);
                let l_first = host.new_list().unwrap();
                sb.refresh(&l_first, addr_b as u64, 64);
                l_first.buffer_state(&sb.buffer, super::BUFFER_READ);
                // SAFETY: live buffers.
                unsafe { l_first.list.CopyBufferRegion(&out_buf, 0, &sb.buffer, 0, 64) };
                l_first.close();

                let l_second = host.new_list().unwrap();
                sa.refresh(&l_second, addr_a as u64, 256);
                l_second.buffer_state(&sa.buffer, super::BUFFER_READ);
                // SAFETY: live buffers.
                unsafe { l_second.list.CopyBufferRegion(&out_buf, 64, &sa.buffer, 0, 256) };
                l_second.close();
                host.execute(&[&l_first, &l_second]);
                let rehash_passes_no_gpuwrite =
                    super::CARD_PASSES[0].load(Ordering::Relaxed) - passes_before_skip;
                if lean {
                    assert_eq!(rehash_passes_no_gpuwrite, 0, "rehash must be skipped/deferred without GpuWrite");
                }

                // 3. Third submission: `sa` gets MORE dirty bytes and a `GpuWrite` that
                //    modifies bytes `[64..80)` on the GPU. Verify deferred rehash runs before
                //    the `GpuWrite` and `card_back` writes the GPU bytes back to title memory!
                // SAFETY: inside `mem` and `src_up_ptr`.
                unsafe {
                    ((addr_a + 48) as *mut u8).write_bytes(0x9e, 16);
                    std::ptr::write_bytes(src_up_ptr, 0xd4, 16);
                }
                let l_third = host.new_list().unwrap();
                sa.refresh(&l_third, addr_a as u64, 64);
                sa.gpu_writes(&l_third, (addr_a + 64) as u64, 64);
                // SAFETY: live buffers; copy simulates shader writing `[64..80)`.
                unsafe { l_third.list.CopyBufferRegion(&sa.buffer, 64, &src_up, 0, 16) };
                l_third.close();
                host.execute(&[&l_third]);

                // 4. Fourth submission: `sc` is refreshed, while `l_untracked` marks
                //    untracked heap reads (must wait at run 0) and reads `sc`.
                // SAFETY: inside `mem`.
                unsafe { ((addr_c + 8) as *mut u8).write_bytes(0xab, 32) };
                let l_untracked = host.new_list().unwrap();
                sc.refresh(&l_untracked, addr_c as u64, 64);
                l_untracked.mark_untracked_heap_reads();
                // SAFETY: live buffers.
                unsafe { l_untracked.list.CopyBufferRegion(&out_buf, 320, &sc.buffer, 0, 64) };
                l_untracked.close();
                host.execute(&[&l_untracked]);

                // 5. Fifth submission: `sb` gets dirty bytes, but `l_unrelated` only touches
                //    `sc` (wait happens at end of submission, then `l_read_sb` reads `sb`).
                // SAFETY: inside `mem`.
                unsafe { ((addr_b + 8) as *mut u8).write_bytes(0xef, 24) };
                let l_unrelated = host.new_list().unwrap();
                l_unrelated.buffer_state(&sc.buffer, super::BUFFER_READ);
                l_unrelated.close();
                host.execute(&[&l_unrelated]);

                let l_read_sb = host.new_list().unwrap();
                l_read_sb.buffer_state(&sb.buffer, super::BUFFER_READ);
                // SAFETY: live buffers.
                unsafe { l_read_sb.list.CopyBufferRegion(&out_buf, 384, &sb.buffer, 0, 64) };
                l_read_sb.close();
                host.execute(&[&l_read_sb]);

                // Verify fragmented stale patch merging on `sa` directly.
                let mut now_buf = vec![0u8; 512];
                // SAFETY: read back `sa` title memory after `card_back`.
                let title_a = unsafe { std::slice::from_raw_parts(addr_a as *const u8, 256) }.to_vec();
                let mut out_bytes = vec![0u8; 448];
                // SAFETY: `out_ptr` has 1024 bytes.
                unsafe { std::ptr::copy_nonoverlapping(out_ptr, out_bytes.as_mut_ptr(), 448) };
                let staged_patches = {
                    // SAFETY: `addr_a + 300..428` holds `sa`'s current bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (addr_a + 300) as *const u8,
                            now_buf[300..428].as_mut_ptr(),
                            128,
                        );
                    }
                    for i in 0..16 {
                        let at = 300 + i * 8;
                        now_buf[at] ^= 0x1f;
                    }
                    // Write into title memory at `addr_a + 300..300+128` for `stage_card_patches`.
                    // SAFETY: inside `mem` (`len = 4 * PAGE`).
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            now_buf[300..428].as_ptr(),
                            (addr_a + 300) as *mut u8,
                            128,
                        );
                    }
                    let mut scratch = vec![0u8; 512];
                    crate::shadow::stage_card_patches(
                        &[(sa.clone(), vec![(addr_a + 300, addr_a + 428)])],
                        &mut scratch,
                        false,
                        4096,
                    )
                    .unwrap()
                    .len() as u64
                };

                crate::shadow::unregister(id_base, addr_a as u64);
                crate::shadow::unregister(id_base + 1, addr_b as u64);
                crate::shadow::unregister(id_base + 2, addr_c as u64);

                let stats = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
                    .map(|i| super::CARD_UPLOAD_LEAN_STATS[i].load(Ordering::Relaxed));
                (out_bytes, title_a, now_buf[300..428].to_vec(), stats, staged_patches)
            })
        };

        let (off_out, off_title, _, _, off_patches) = run_workload(false);
        let (on_out, on_title, _, on_stats, on_patches) = run_workload(true);
        assert_eq!(on_out, off_out, "card reads must be byte-identical with VICTORY_CARD_UPLOAD_LEAN=1");
        assert_eq!(on_title, off_title, "title memory after gpu writeback must be byte-identical");
        assert_eq!(off_patches, 16);
        assert_eq!(on_patches, 1, "16 small stale runs within 512B gap should merge into 1 patch");
        assert!(on_stats[0] > 0, "copy queue bytes must be recorded");
        assert!(on_stats[1] > 0, "copy queue copies must be recorded");
        assert!(on_stats[2] > 0, "copy queue batches must be recorded");
        assert!(on_stats[3] > 0, "untracked heap list must wait at run 0");
        assert!(on_stats[4] > 0, "unrelated run 0 must allow mid-submission wait before run 1");
        assert!(on_stats[6] > 0, "rehash without GpuWrite must be skipped/deferred");
        assert!(on_stats[8] == 15, "15 stale runs merged away");

        crate::watch::title_memory_remapped(mem, 3 * len);
        // SAFETY: `mem` was allocated by `VirtualAlloc`.
        assert_ne!(unsafe { VirtualFree(mem as *mut _, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    #[ignore = "headless WARP test with relay and lean card staging"]
    fn card_upload_lean_relay_parts_match_legacy() {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = super::host() else { return };
        if !(super::late() && super::relay() && crate::shadow::cards()) {
            return;
        }
        let len = 1 << 20;
        const WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: private write-watched allocation for two card copies.
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * len, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(mem, 0);

        let run_one = |lean: bool| -> (Vec<u8>, [u64; 10]) {
            for stat in &super::CARD_UPLOAD_LEAN_STATS {
                stat.store(0, Ordering::Relaxed);
            }
            super::with_card_upload_lean_for_test(lean, || {
                let addr_a = mem;
                let addr_b = mem + len;
                // SAFETY: inside `mem`.
                unsafe {
                    std::ptr::write_bytes(addr_a as *mut u8, 0x41, len);
                    std::ptr::write_bytes(addr_b as *mut u8, 0x62, len);
                }
                let id_base = if lean { 9400 } else { 9300 };
                crate::shadow::register(id_base, addr_a as u64, len as u64);
                crate::shadow::register(id_base + 1, addr_b as u64, len as u64);
                let sa = crate::shadow::find(addr_a as u64, len as u64).unwrap();
                let sb = crate::shadow::find(addr_b as u64, len as u64).unwrap();
                let (out_buf, out_ptr) = host.shared_buffer(256).unwrap();

                // Initialize both copies.
                let init = host.new_list().unwrap();
                sa.refresh(&init, addr_a as u64, 128);
                sb.refresh(&init, addr_b as u64, 128);
                init.buffer_state(&sa.buffer, super::BUFFER_READ);
                init.buffer_state(&sb.buffer, super::BUFFER_READ);
                init.close();
                host.execute_parts(vec![crate::list::Detached::ours(init)], vec![0], &[]);
                super::settle_now(super::WHY_SYNC);

                // Dirty `sa`, send two joined parts: part 0 reads `sb` only, part 1 reads `sa`.
                // SAFETY: inside `mem`.
                unsafe { ((addr_a + 16) as *mut u8).write_bytes(0x9d, 48) };
                let p0 = host.new_list().unwrap();
                p0.buffer_state(&sb.buffer, super::BUFFER_READ);
                // SAFETY: live buffers.
                unsafe { p0.list.CopyBufferRegion(&out_buf, 0, &sb.buffer, 0, 64) };
                p0.close();

                let p1 = host.new_list().unwrap();
                sa.refresh(&p1, addr_a as u64, 128);
                p1.buffer_state(&sa.buffer, super::BUFFER_READ);
                // SAFETY: live buffers.
                unsafe { p1.list.CopyBufferRegion(&out_buf, 64, &sa.buffer, 0, 128) };
                p1.close();

                host.execute_parts(
                    vec![crate::list::Detached::ours(p0), crate::list::Detached::ours(p1)],
                    vec![0, 1],
                    &[1],
                );
                super::settle_now(super::WHY_SYNC);

                let mut out_bytes = vec![0u8; 192];
                // SAFETY: `out_ptr` has 256 bytes.
                unsafe { std::ptr::copy_nonoverlapping(out_ptr, out_bytes.as_mut_ptr(), 192) };
                crate::shadow::unregister(id_base, addr_a as u64);
                crate::shadow::unregister(id_base + 1, addr_b as u64);
                let stats = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
                    .map(|i| super::CARD_UPLOAD_LEAN_STATS[i].load(Ordering::Relaxed));
                (out_bytes, stats)
            })
        };

        let (off_bytes, _) = run_one(false);
        let (on_bytes, on_stats) = run_one(true);
        assert_eq!(on_bytes, off_bytes, "relay parts with copy queue must match legacy bytes");
        assert!(on_stats[0] > 0 && on_stats[2] > 0 && on_stats[4] > 0);

        crate::watch::title_memory_remapped(mem, 2 * len);
        // SAFETY: `mem` was allocated by `VirtualAlloc`.
        assert_ne!(unsafe { VirtualFree(mem as *mut _, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn steps_lean_switch_defaults_off() {
        assert!(!super::steps_lean_from(None));
        assert!(!super::steps_lean_from(Some("")));
        assert!(!super::steps_lean_from(Some("0")));
        assert!(super::steps_lean_from(Some("1")));
        assert!(super::steps_lean_from(Some(" 1 ")));
    }

    #[test]
    fn steps_lean_deferred_steps_and_gpu_writes_match_legacy_bytes_and_lists() {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = super::host() else { return };
        let page = crate::watch::PAGE;
        let len = 4 * page;
        // SAFETY: private title allocation freed at the end of the test.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(mem, 0);

        fn run_case(
            host: &super::Host,
            mem: usize,
            page: usize,
            rest: bool,
            lean: bool,
        ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<(usize, usize)>) {
            super::with_prep_rest(rest, || {
                super::with_steps_lean(lean, || {
                    let addr_a = mem;
                    let addr_b = mem + page;
                    let addr_c = mem + 2 * page;
                    let addr_scratch = mem + 3 * page;
                    // SAFETY: inside `mem`.
                    unsafe {
                        std::ptr::write_bytes(addr_a as *mut u8, 0x11, page);
                        std::ptr::write_bytes(addr_b as *mut u8, 0x22, page);
                        std::ptr::write_bytes(addr_c as *mut u8, 0x33, page);
                        std::ptr::write_bytes(addr_scratch as *mut u8, 0x44, page);
                    }
                    let id_base = if lean { 9700 } else { 9600 } + if rest { 50 } else { 0 };
                    crate::shadow::register(id_base, addr_a as u64, page as u64);
                    crate::shadow::register(id_base + 1, addr_b as u64, page as u64);
                    let sa = crate::shadow::find(addr_a as u64, page as u64).unwrap();
                    let sb = crate::shadow::find(addr_b as u64, page as u64).unwrap();

                    let (read_a, read_a_ptr) = host.shared_buffer(1024).unwrap();
                    let (read_b, read_b_ptr) = host.shared_buffer(1024).unwrap();
                    let (fill_buf, fill_buf_ptr) = host.shared_buffer(128 * 256).unwrap();
                    let (gpu_src, gpu_src_ptr) = host.upload_buffer(256).unwrap();
                    // SAFETY: mapped upload buffer.
                    unsafe {
                        for idx in 0..256 {
                            *gpu_src_ptr.add(idx) = (0x80u8).wrapping_add(idx as u8);
                        }
                    }

                    // Build a list exercising Refresh (with ahead + repeats), many independent
                    // Fills, Step::Host mid-fill, conflicting Fill, repeated Step::GpuWrite
                    // on same/different ranges, and Step::Run writing title memory.
                    let l1 = host.new_list().unwrap();
                    for k in 0..16 {
                        l1.defer_refresh(&sa, addr_a + k * 32, 64);
                    }
                    l1.defer_refresh(&sb, addr_b, 256);
                    for k in 0..80usize {
                        // SAFETY: inside `fill_buf_ptr` and `addr_c`.
                        let dst = unsafe { fill_buf_ptr.add(k * 256) };
                        let src = (addr_c + (k % 8) * 16) as *const u8;
                        l1.defer_fill(dst, src, 128);
                    }
                    let host_saw_before_run = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
                    let flag = host_saw_before_run.clone();
                    l1.defer_host(move || {
                        // SAFETY: `addr_a` is live title memory.
                        flag.store(unsafe { *(addr_a as *const u8) }, Ordering::Relaxed);
                    });
                    for k in 80..128usize {
                        // SAFETY: inside `fill_buf_ptr` and `addr_c`.
                        let dst = unsafe { fill_buf_ptr.add(k * 256) };
                        let src = (addr_c + (k % 8) * 16) as *const u8;
                        l1.defer_fill(dst, src, 128);
                    }
                    // Conflicting fill overwriting an earlier fill destination.
                    l1.defer_fill(fill_buf_ptr, addr_scratch as *const u8, 64);
                    l1.buffer_state(&sa.buffer, super::BUFFER_READ);
                    l1.buffer_state(&sb.buffer, super::BUFFER_READ);
                    // SAFETY: live buffers.
                    unsafe {
                        l1.list.CopyBufferRegion(&read_a, 0, &sa.buffer, 0, 512);
                        l1.list.CopyBufferRegion(&read_b, 0, &sb.buffer, 0, 256);
                    }
                    l1.close();

                    let l2 = host.new_list().unwrap();
                    l2.defer_refresh(&sa, addr_a + 512, 256);
                    for _ in 0..24 {
                        l2.defer_gpu_write(&sa, addr_a + 512, 128);
                        l2.defer_gpu_write(&sb, addr_b, 128);
                    }
                    l2.defer_gpu_write(&sa, addr_a + 640, 128);
                    // Simulated shader write to `sa` [512..640).
                    l2.buffer_state(&sa.buffer, super::BUFFER_WRITE);
                    // SAFETY: live buffers.
                    unsafe {
                        l2.list.CopyBufferRegion(&sa.buffer, 512, &gpu_src, 0, 128);
                    }
                    // Step::Run writes title memory `addr_b` [256..384) before final refresh.
                    l2.defer(move || {
                        // SAFETY: inside `mem`.
                        unsafe { std::ptr::write_bytes((addr_b + 256) as *mut u8, 0x5c, 128) };
                    });
                    l2.defer_refresh(&sb, addr_b + 256, 128);
                    l2.buffer_state(&sb.buffer, super::BUFFER_READ);
                    // SAFETY: live buffers.
                    unsafe {
                        l2.list.CopyBufferRegion(&read_b, 256, &sb.buffer, 256, 128);
                    }
                    l2.close();

                    host.execute(&[&l1, &l2]);
                    super::settle_now(super::WHY_SYNC);
                    assert_eq!(host_saw_before_run.load(Ordering::Relaxed), 0x11);

                    // Inspect `Batch::add` and `record_gpu_write` on a standalone batch too.
                    let mut inspect = Box::new(Batch {
                        measure_deferred: true,
                        join: true,
                        parallel: true,
                        collect_gpu_writes: true,
                        ..Batch::default()
                    });
                    l1.run_deferred(&mut inspect, &|_| false);
                    l2.run_deferred(&mut inspect, &|_| false);
                    let recorded_ranges = inspect
                        .gpu_writes_all
                        .iter()
                        .find(|(s, _)| std::sync::Arc::ptr_eq(s, &sa))
                        .map(|(_, r)| r.clone())
                        .unwrap_or_default();
                    inspect.flush();
                    sa.copy_back_done(&[(addr_a + 512, addr_a + 640), (addr_a + 640, addr_a + 768)]);
                    sb.copy_back_done(&[(addr_b, addr_b + 128)]);

                    // SAFETY: live mapped shared buffers.
                    let out_a = unsafe { std::slice::from_raw_parts(read_a_ptr, 512).to_vec() };
                    let out_b = unsafe { std::slice::from_raw_parts(read_b_ptr, 512).to_vec() };
                    let out_fills = unsafe { std::slice::from_raw_parts(fill_buf_ptr, 128 * 256).to_vec() };
                    let out_title_a = unsafe { std::slice::from_raw_parts((addr_a + 512) as *const u8, 128).to_vec() };
                    l1.keep(&read_a);
                    l1.keep(&read_b);
                    l1.keep(&fill_buf);
                    l2.keep(&gpu_src);
                    crate::shadow::unregister(id_base, addr_a as u64);
                    crate::shadow::unregister(id_base + 1, addr_b as u64);
                    (out_a, out_b, out_fills, out_title_a, recorded_ranges)
                })
            })
        }

        for rest in [false, true] {
            let off = run_case(host, mem, page, rest, false);
            let on = run_case(host, mem, page, rest, true);
            assert_eq!(on, off, "VICTORY_STEPS_LEAN=1 must match legacy bytes and gpu_writes (rest={rest})");
        }

        crate::watch::title_memory_remapped(mem, len);
        // SAFETY: `mem` was allocated by `VirtualAlloc`.
        assert_ne!(unsafe { VirtualFree(mem as *mut _, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn deferred_step_timing_records_all_other_step_kinds_when_enabled() {
        use crate::record_timing::{Stage, take_stage};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = super::host() else { return };
        let _guard = crate::record_timing::CARD_SETUP_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let page = crate::watch::PAGE;
        // SAFETY: private allocation freed at the end of the test.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), 2 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(mem, 0);
        // SAFETY: inside `mem`.
        unsafe { std::ptr::write_bytes(mem as *mut u8, 0x3a, 2 * page) };
        crate::shadow::register(9801, mem as u64, page as u64);
        let sa = crate::shadow::find(mem as u64, page as u64).unwrap();

        let (fill_buf, fill_ptr) = host.shared_buffer(4096).unwrap();
        let copy_src = [0x7bu8; 128];

        let list = host.new_list().unwrap();
        for i in 0..20 {
            list.defer_refresh(&sa, mem + i * 16, 32);
        }
        for i in 0..20 {
            // SAFETY: inside `fill_ptr` and `mem`.
            list.defer_fill(unsafe { fill_ptr.add(i * 64) }, (mem + page) as *const u8, 64);
        }
        list.defer_copy((mem + page + 512) as *mut u8, copy_src.as_ptr(), copy_src.len());
        list.defer_gpu_write(&sa, mem, 64);
        list.defer(|| {});
        list.keep(&fill_buf);

        for stage in [
            Stage::SubmitDeferredRefreshAdd,
            Stage::SubmitDeferredFillSetup,
            Stage::SubmitDeferredCopySetup,
            Stage::SubmitDeferredGpuWrite,
            Stage::SubmitDeferredGpuWriteDeclare,
            Stage::SubmitDeferredRunSetup,
            Stage::SubmitDeferredFinalFlush,
        ] {
            let _ = take_stage(stage);
        }

        super::with_prep_rest(true, || {
            let mut batch = Box::new(Batch {
                measure_deferred: true,
                join: true,
                parallel: true,
                collect_gpu_writes: true,
                ..Batch::default()
            });
            list.run_deferred(&mut batch, &|_| false);
            batch.flush();
        });

        assert!(take_stage(Stage::SubmitDeferredRefreshAdd).0 >= 20);
        assert!(take_stage(Stage::SubmitDeferredFillSetup).0 >= 20);
        assert!(take_stage(Stage::SubmitDeferredCopySetup).0 >= 1);
        assert!(take_stage(Stage::SubmitDeferredGpuWrite).0 >= 1);
        assert!(take_stage(Stage::SubmitDeferredGpuWriteDeclare).0 >= 1);
        assert!(take_stage(Stage::SubmitDeferredRunSetup).0 >= 1);
        assert!(take_stage(Stage::SubmitDeferredFinalFlush).0 >= 1);

        sa.copy_back_done(&[(mem, mem + 64)]);
        crate::shadow::unregister(9801, mem as u64);
        crate::watch::title_memory_remapped(mem, 2 * page);
        // SAFETY: `mem` was allocated by `VirtualAlloc`.
        assert_ne!(unsafe { VirtualFree(mem as *mut _, 0, MEM_RELEASE) }, 0);
    }
}

#[cfg(test)]
mod card_barriers_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    #[test]
    fn buffers_stay_matches_legacy_on_multipart_and_repeated_lists() {
        let Some(host) = super::host() else { return };
        let len = 1 << 16;
        const WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: private write-watched title allocation for buffer copy/state test.
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * len, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(mem, 0);

        let _ = host.log_messages();
        let run_with_stay = |stay: bool| -> (Vec<u8>, u64, u64) {
            crate::barriers::with_buffers_stay_for_test(stay, || {
                let addr_a = mem;
                let addr_b = mem + len;
                let id_base = if stay { 9600 } else { 9500 };
                crate::shadow::register(id_base, addr_a as u64, len as u64);
                crate::shadow::register(id_base + 1, addr_b as u64, len as u64);
                let sa = crate::shadow::find(addr_a as u64, len as u64).unwrap();
                let sb = crate::shadow::find(addr_b as u64, len as u64).unwrap();
                let (up_a, ptr_a) = host.upload_buffer(128).unwrap();
                let (up_b, ptr_b) = host.upload_buffer(128).unwrap();
                // SAFETY: `ptr_a` and `ptr_b` have 128 mapped bytes.
                unsafe {
                    std::ptr::write_bytes(ptr_a, 0x3a, 128);
                    std::ptr::write_bytes(ptr_b, 0x5c, 128);
                }
                let (out_buf, out_ptr) = host.shared_buffer(256).unwrap();

                let init = host.new_list().unwrap();
                init.keep(&sa.buffer);
                init.keep(&sb.buffer);
                init.keep(&up_a);
                init.keep(&up_b);
                // SAFETY: live buffers in COMMON; COPY_DEST -> COMMON restores clean state.
                unsafe {
                    init.list.CopyBufferRegion(&sa.buffer, 0, &up_a, 0, 128);
                    init.list.CopyBufferRegion(&sb.buffer, 0, &up_b, 0, 128);
                    init.list.ResourceBarrier(&[
                        transition(&sa.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
                        transition(&sb.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
                    ]);
                }
                init.close();
                host.execute_ring(&[&init], None);

                // Reset counters right before the multi-part submission:
                // Segment 0: [l0] -> cut at 1
                // Segment 1: [l1, l2] -> carries `sb` without returning to COMMON between l1 and l2 -> cut at 3
                // Segment 2: [l3] -> distinct closed list so no command list is re-executed before its fence completes
                let starts_before = crate::barriers::get(crate::barriers::N::BufferStarts);
                let ends_before = crate::barriers::get(crate::barriers::N::BufferEnds);

                let l0 = host.new_list().unwrap();
                l0.keep(&out_buf);
                l0.shadow_buffer_state(&sa, super::BUFFER_READ);
                // SAFETY: live buffers.
                unsafe { l0.list.CopyBufferRegion(&out_buf, 0, &sa.buffer, 0, 64) };
                l0.close();

                let l1 = host.new_list().unwrap();
                l1.keep(&out_buf);
                l1.shadow_buffer_state(&sb, super::BUFFER_READ);
                // SAFETY: live buffers.
                unsafe { l1.list.CopyBufferRegion(&out_buf, 64, &sb.buffer, 0, 64) };
                l1.close();

                let l2 = host.new_list().unwrap();
                l2.keep(&out_buf);
                l2.shadow_buffer_state(&sb, super::BUFFER_READ);
                l2.begin_command();
                l2.shadow_buffer_state(&sa, super::BUFFER_WRITE);
                // SAFETY: live buffers.
                unsafe { l2.list.CopyBufferRegion(&out_buf, 128, &sb.buffer, 0, 64) };
                l2.close();

                let l3 = host.new_list().unwrap();
                l3.keep(&out_buf);
                l3.shadow_buffer_state(&sa, super::BUFFER_READ);
                // SAFETY: live buffers.
                unsafe { l3.list.CopyBufferRegion(&out_buf, 192, &sa.buffer, 0, 64) };
                l3.close();

                let wait_submit = |runs: &[&HostList], parts: &[usize]| {
                    if let Some((submitted, sent)) = host.submit(runs, parts, true, None, &crate::pages::Snapshot::default()) {
                        let fence_val = *submitted;
                        drop(submitted);
                        // SAFETY: `fence_val` was signaled at the end of `submit`; hold `sent` until completion.
                        unsafe {
                            host.fence.SetEventOnCompletion(fence_val, host.event).unwrap();
                            WaitForSingleObject(host.event, INFINITE);
                        }
                        drop(sent);
                    }
                };
                wait_submit(&[&l0, &l1, &l2, &l3], &[1, 3]);
                // Re-submitting a closed list (`l0`) is valid once its prior fence has completed.
                wait_submit(&[&l0], &[]);

                // SAFETY: plain device health check.
                assert_eq!(unsafe { host.device.GetDeviceRemovedReason() }, Ok(()));
                assert_eq!(host.log_messages(), None, "debug layer found an error");

                let mut out_bytes = vec![0u8; 256];
                // SAFETY: `out_ptr` is at least 256 bytes.
                unsafe { std::ptr::copy_nonoverlapping(out_ptr, out_bytes.as_mut_ptr(), 256) };
                crate::shadow::unregister(id_base, addr_a as u64);
                crate::shadow::unregister(id_base + 1, addr_b as u64);
                let starts = crate::barriers::get(crate::barriers::N::BufferStarts) - starts_before;
                let ends = crate::barriers::get(crate::barriers::N::BufferEnds) - ends_before;
                (out_bytes, starts, ends)
            })
        };

        let (off_bytes, off_starts, off_ends) = run_with_stay(false);
        let (on_bytes, on_starts, on_ends) = run_with_stay(true);
        assert!(off_bytes[..64].iter().all(|&b| b == 0x3a), "sa bytes missing in baseline");
        assert!(off_bytes[64..192].iter().all(|&b| b == 0x5c), "sb bytes missing in baseline");
        assert!(off_bytes[192..256].iter().all(|&b| b == 0x3a), "segment 2 sa bytes missing in baseline");
        assert_eq!(on_bytes, off_bytes, "BUFFERS_STAY output must match legacy path");
        assert!(
            on_starts + on_ends < off_starts + off_ends,
            "BUFFERS_STAY should avoid intermediate COMMON round-trips inside a segment (on={} vs off={})",
            on_starts + on_ends,
            off_starts + off_ends
        );

        crate::watch::title_memory_remapped(mem, 2 * len);
        // SAFETY: allocated with `VirtualAlloc`.
        assert_ne!(unsafe { VirtualFree(mem as *mut _, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn buffers_stay_carries_across_segments_validly() {
        let Some(host) = super::host() else { return };
        let len = 1 << 16;
        const WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: private write-watched allocation for multi-segment carry test.
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * len, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(mem, 0);

        let _ = host.log_messages();
        let run_case = |lean: bool, stay: bool| -> (Vec<u8>, u64, u64) {
            crate::barriers::with_lean_for_test(lean, || {
                crate::barriers::with_buffers_stay_for_test(stay, || {
                    let addr_a = mem;
                    let addr_b = mem + len;
                    let id_base = match (lean, stay) {
                        (false, false) => 9800,
                        (false, true) => 9810,
                        (true, true) => 9820,
                        (true, false) => 9830,
                    };
                    crate::shadow::register(id_base, addr_a as u64, len as u64);
                    crate::shadow::register(id_base + 1, addr_b as u64, len as u64);
                    let sa = crate::shadow::find(addr_a as u64, len as u64).unwrap();
                    let sb = crate::shadow::find(addr_b as u64, len as u64).unwrap();
                    let (up_a, ptr_a) = host.upload_buffer(128).unwrap();
                    let (up_b, ptr_b) = host.upload_buffer(128).unwrap();
                    // SAFETY: `ptr_a` and `ptr_b` have 128 mapped bytes.
                    unsafe {
                        std::ptr::write_bytes(ptr_a, 0x2b, 128);
                        std::ptr::write_bytes(ptr_b, 0x7e, 128);
                    }
                    let (out_buf, out_ptr) = host.shared_buffer(256).unwrap();

                    let init = host.new_list().unwrap();
                    init.keep(&sa.buffer);
                    init.keep(&sb.buffer);
                    init.keep(&up_a);
                    init.keep(&up_b);
                    // SAFETY: live buffers in COMMON; COPY_DEST -> COMMON restores clean state.
                    unsafe {
                        init.list.CopyBufferRegion(&sa.buffer, 0, &up_a, 0, 128);
                        init.list.CopyBufferRegion(&sb.buffer, 0, &up_b, 0, 128);
                        init.list.ResourceBarrier(&[
                            transition(&sa.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
                            transition(&sb.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
                        ]);
                    }
                    init.close();
                    host.execute_ring(&[&init], None);

                    let starts_before = crate::barriers::get(crate::barriers::N::BufferStarts);
                    let ends_before = crate::barriers::get(crate::barriers::N::BufferEnds);

                    // Segment 0: [l0] -> cut at 1
                    let l0 = host.new_list().unwrap();
                    l0.keep(&out_buf);
                    l0.shadow_buffer_state(&sa, super::BUFFER_READ);
                    // SAFETY: live buffers.
                    unsafe { l0.list.CopyBufferRegion(&out_buf, 0, &sa.buffer, 0, 64) };
                    l0.close();

                    // Segment 1: [l1, l2, l3] -> cut at 4
                    // l1: sa READ, sb WRITE
                    let l1 = host.new_list().unwrap();
                    l1.keep(&out_buf);
                    l1.shadow_buffer_state(&sa, super::BUFFER_READ);
                    l1.begin_command();
                    l1.shadow_buffer_state(&sb, super::BUFFER_WRITE);
                    // SAFETY: live buffers.
                    unsafe { l1.list.CopyBufferRegion(&out_buf, 64, &sa.buffer, 0, 64) };
                    l1.close();

                    // l2: sa READ (carried from l1), sb WRITE (carried WRITE->WRITE -> targeted UAV barrier)
                    let l2 = host.new_list().unwrap();
                    l2.shadow_buffer_state(&sa, super::BUFFER_READ);
                    l2.begin_command();
                    l2.shadow_buffer_state(&sb, super::BUFFER_WRITE);
                    l2.close();

                    // l3: skips sa (`keep_read` under LEAN), transitions sb WRITE->READ and reads sb
                    let l3 = host.new_list().unwrap();
                    l3.keep(&out_buf);
                    l3.shadow_buffer_state(&sb, super::BUFFER_READ);
                    // SAFETY: live buffers.
                    unsafe { l3.list.CopyBufferRegion(&out_buf, 128, &sb.buffer, 0, 64) };
                    l3.close();

                    // Segment 2: [l4] -> runs after segment 1 epilogue returns sa and sb to COMMON
                    let l4 = host.new_list().unwrap();
                    l4.keep(&out_buf);
                    l4.shadow_buffer_state(&sa, super::BUFFER_READ);
                    l4.begin_command();
                    l4.shadow_buffer_state(&sb, super::BUFFER_READ);
                    // SAFETY: live buffers.
                    unsafe { l4.list.CopyBufferRegion(&out_buf, 192, &sa.buffer, 0, 64) };
                    l4.close();

                    if let Some((submitted, sent)) = host.submit(&[&l0, &l1, &l2, &l3, &l4], &[1, 4], true, None, &crate::pages::Snapshot::default()) {
                        let fence_val = *submitted;
                        drop(submitted);
                        // SAFETY: `fence_val` was signaled at the end of `submit`; hold `sent` until completion.
                        unsafe {
                            host.fence.SetEventOnCompletion(fence_val, host.event).unwrap();
                            WaitForSingleObject(host.event, INFINITE);
                        }
                        drop(sent);
                    }

                    // SAFETY: plain device health check.
                    assert_eq!(unsafe { host.device.GetDeviceRemovedReason() }, Ok(()));
                    assert_eq!(host.log_messages(), None, "debug layer found an error");

                    let mut out_bytes = vec![0u8; 256];
                    // SAFETY: `out_ptr` is at least 256 bytes.
                    unsafe { std::ptr::copy_nonoverlapping(out_ptr, out_bytes.as_mut_ptr(), 256) };
                    crate::shadow::unregister(id_base, addr_a as u64);
                    crate::shadow::unregister(id_base + 1, addr_b as u64);
                    let starts = crate::barriers::get(crate::barriers::N::BufferStarts) - starts_before;
                    let ends = crate::barriers::get(crate::barriers::N::BufferEnds) - ends_before;
                    (out_bytes, starts, ends)
                })
            })
        };

        let (base_bytes, base_starts, base_ends) = run_case(false, false);
        let (stay_bytes, stay_starts, stay_ends) = run_case(false, true);
        let (lean_bytes, lean_starts, lean_ends) = run_case(true, true);
        assert!(base_bytes[..128].iter().all(|&b| b == 0x2b));
        assert!(base_bytes[128..192].iter().all(|&b| b == 0x7e));
        assert!(base_bytes[192..256].iter().all(|&b| b == 0x2b));
        assert_eq!(stay_bytes, base_bytes);
        assert_eq!(lean_bytes, base_bytes);
        assert!(stay_starts + stay_ends < base_starts + base_ends);
        assert!(lean_starts + lean_ends <= stay_starts + stay_ends);

        crate::watch::title_memory_remapped(mem, 2 * len);
        // SAFETY: allocated with `VirtualAlloc`.
        assert_ne!(unsafe { VirtualFree(mem as *mut _, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn lean_barriers_resolve_targeted_and_unknown_waits_accurately() {
        let Some(host) = super::host() else { return };
        let len = 1 << 16;
        const WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: private write-watched allocation for two distinct shadow buffers.
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * len, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(mem, 0);
        let addr_a = mem as u64;
        let addr_b = (mem + len) as u64;
        crate::shadow::register(9700, addr_a, len as u64);
        crate::shadow::register(9701, addr_b, len as u64);
        let sa = crate::shadow::find(addr_a, len as u64).unwrap();
        let resource_iid: crate::object::Iid = [
            0xbe, 0x42, 0x64, 0x69, 0x2e, 0xa7, 0x59, 0x40, 0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad,
        ];
        // SAFETY: `D3D12_RESOURCE_DESC` and `crate::resource::ResourceDesc` are ABI-identical (`#[repr(C)]`, 56 bytes).
        let buf_desc: crate::resource::ResourceDesc = unsafe {
            std::mem::transmute(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: len as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            })
        };
        let mut title_a: crate::object::This = std::ptr::null();
        let mut title_b: crate::object::This = std::ptr::null();
        assert_eq!(
            crate::resource::create_at_address(
                std::ptr::null(),
                addr_a,
                &buf_desc,
                0,
                std::ptr::null(),
                &resource_iid,
                &mut title_a,
            ),
            0
        );
        assert_eq!(
            crate::resource::create_at_address(
                std::ptr::null(),
                addr_b,
                &buf_desc,
                0,
                std::ptr::null(),
                &resource_iid,
                &mut title_b,
            ),
            0
        );

        // SAFETY: `D3D12_HEAP_PROPERTIES` and `D3D12_RESOURCE_DESC` match `resource` types in layout and size.
        let (heap_props, tex_desc): (crate::resource::HeapProperties, crate::resource::ResourceDesc) = unsafe {
            (
                std::mem::transmute::<D3D12_HEAP_PROPERTIES, crate::resource::HeapProperties>(D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                }),
                std::mem::transmute::<D3D12_RESOURCE_DESC, crate::resource::ResourceDesc>(D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 16,
                    Height: 16,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                }),
            )
        };
        let mut title_t: crate::object::This = std::ptr::null();
        assert_eq!(
            crate::resource::create_committed(
                std::ptr::null(),
                &heap_props,
                0,
                &tex_desc,
                0,
                std::ptr::null(),
                &resource_iid,
                &mut title_t,
            ),
            0
        );
        let tex = crate::resource::host_resource(title_t).unwrap().clone();

        let read_b = [crate::barriers::Read {
            kind: crate::barriers::BUFFER,
            order: crate::barriers::Order::Written,
            resource: title_b as usize,
            before: crate::barriers::sync::COMPUTE_SHADING,
            after: crate::barriers::sync::COMPUTE_SHADING,
        }];
        let read_a = [crate::barriers::Read {
            kind: crate::barriers::BUFFER,
            order: crate::barriers::Order::Written,
            resource: title_a as usize,
            before: crate::barriers::sync::COMPUTE_SHADING,
            after: crate::barriers::sync::COMPUTE_SHADING,
        }];
        let read_t = [crate::barriers::Read {
            kind: crate::barriers::TEXTURE,
            order: crate::barriers::Order::Written,
            resource: title_t as usize,
            before: crate::barriers::sync::COMPUTE_SHADING,
            after: crate::barriers::sync::PIXEL_SHADING,
        }];

        // Under LEAN, only matching buffer spans or matching textures wait; non-overlapping skips.
        crate::barriers::with_lean_for_test(true, || {
            let list = host.new_list().unwrap();
            list.shadow_buffer_state(&sa, super::BUFFER_WRITE);
            list.track_texture_uav(&tex, 0, 0x8);

            // Reading unwritten `sb` must not wait on `sa` or falsely consume `tex`!
            assert!(matches!(list.resolve_barrier_groups(Some(&read_b)), GroupWaitAction::None));

            // Reading `sa` gets a targeted UAV barrier on `sa.buffer`, leaving `tex` pending.
            match list.resolve_barrier_groups(Some(&read_a)) {
                GroupWaitAction::Targeted(res) => {
                    assert_eq!(res.len(), 1);
                    // The buffer shaders see: the host copy, or the video-memory
                    // binding when that layer is on and took it.
                    let card = sa.card_resource();
                    let seen = card.as_ref().unwrap_or(&sa.buffer);
                    assert_eq!(res[0].as_raw(), seen.as_raw());
                }
                _ => panic!("expected Targeted([sa])"),
            }
            // Now `sa` was waited on, so a second read of `sa` needs no barrier.
            assert!(matches!(list.resolve_barrier_groups(Some(&read_a)), GroupWaitAction::None));

            // `tex` must STILL have its pending UAV write and resolve as Targeted([tex]).
            match list.resolve_barrier_groups(Some(&read_t)) {
                GroupWaitAction::Targeted(res) => {
                    assert_eq!(res.len(), 1);
                    assert_eq!(res[0].as_raw(), tex.as_raw());
                }
                _ => panic!("expected Targeted([tex])"),
            }

            // Transitioning `sa` out of WRITE (`BUFFER_WRITE -> BUFFER_READ`) clears `sa`.
            list.begin_command();
            list.shadow_buffer_state(&sa, super::BUFFER_WRITE);
            list.begin_command();
            list.shadow_buffer_state(&sa, super::BUFFER_READ);
            assert!(matches!(list.resolve_barrier_groups(Some(&read_a)), GroupWaitAction::None));

            // Unknown UAV write (e.g. `raw_writes`) restores Global wait, and global clear drops it.
            list.note_unknown_uav_write();
            assert!(matches!(list.resolve_barrier_groups(Some(&read_b)), GroupWaitAction::Global));
            list.clear_uav_write_keys(&[], true);
            assert!(matches!(list.resolve_barrier_groups(Some(&read_b)), GroupWaitAction::None));

            list.close();
        });

        type Release = extern "system" fn(crate::object::This) -> u32;
        for obj in [title_a, title_b, title_t] {
            crate::object::slot::<Release>(obj, 0x10)(obj);
        }
        crate::shadow::unregister(9700, addr_a);
        crate::shadow::unregister(9701, addr_b);
        crate::watch::title_memory_remapped(mem, 2 * len);
        // SAFETY: allocated with `VirtualAlloc`.
        assert_ne!(unsafe { VirtualFree(mem as *mut _, 0, MEM_RELEASE) }, 0);
    }
}
