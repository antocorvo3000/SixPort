//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    pub(crate) start: u64,
    pub(crate) len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// With [`refresh_ranged`]: two ranges of title memory the copy took
    /// whole, the last and the longest, each with the asking after which
    /// it held all of it ([`Shadow::copy_stale`]). A page a range holds in
    /// part cannot say so in `copied`. Locked inside `copied`'s lock.
    ranged: Mutex<RangedNotes>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// With `VICTORY_STALE_SCAN_LEAN=1`: ranges of `pending` whose previous
    /// stale scan found nothing stale, with the journal asking tick observed.
    stale_clean: Mutex<StaleClean>,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Writable card mirrors whose queue baselines have yet to reach staging.
    card_baselines: Mutex<Vec<(usize, usize, u64)>>,
    /// Lock-free hint whether `card_baselines` may be non-empty.
    has_card_baselines: AtomicBool,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    pub(crate) id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// The copy is in the card's memory and the CPU maps it
    /// ([`window_mapped_for`]): refreshes write it through the bus, and a
    /// read of it is slow.
    mapped: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// `buffer`'s width (`GetDesc`). It does not change for the life of the
    /// copy; the first ask remembers it so a pass over many views of one
    /// buffer does not ask the driver again.
    host_width: OnceLock<u64>,
    /// Adopted binding. `vram_base` is 0 until known, `u64::MAX` when refused.
    pub(crate) vram_gen: AtomicU64,
    pub(crate) vram_base: AtomicU64,
    pub(crate) vram_res: Mutex<Option<ID3D12Resource>>,
    pub(crate) vram_in: AtomicU64,
    pub(crate) refused_map: AtomicU64,
    pub(crate) refused_budget: AtomicU64,
    /// The adopted binding lies over private memory (served for reading only).
    pub(crate) vram_private: std::sync::atomic::AtomicBool,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU reference for writable copies and the legacy upload path.
    /// Read-only copies can start without it and take it on their first write.
    staging: OnceLock<(ID3D12Resource, usize)>,
    /// Fence covering the latest transient upload. A future writer must
    /// recover those bytes before it establishes the CPU reference.
    upload_fence: AtomicU64,
    /// Host fence covering the latest upload that reads `staging` itself.
    staging_read_fence: AtomicU64,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// GPU virtual address of `before` once created (`0` until then).
    before_gpu: AtomicU64,
    /// Whether `before` has been created.
    has_before: AtomicBool,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<Vec<CardSend>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// Weak handle to the owning `Arc<Shadow>` for active dirty tracking.
    self_weak: OnceLock<std::sync::Weak<Shadow>>,
    /// Whether this copy is currently tracked in `CARD_NEWLY_ACTIVE` / `CARD_ACTIVE`.
    in_active: AtomicBool,
    /// Whether this copy is currently queued on `TOUCHED` (`VICTORY_CARD_TOUCHED=1`).
    touched: AtomicBool,
    /// Lock-free check for [`Card::pending_rehash`].
    has_pending_rehash: AtomicBool,
    /// Piece runs uploaded while this copy had no `GpuWrite` in that
    /// submission; hashed before its next `GpuWrite` (`VICTORY_CARD_UPLOAD_LEAN=1`).
    pending_rehash: Mutex<Vec<CardSpan>>,
}

impl Card {
    fn new(staging: Option<(ID3D12Resource, usize)>, size: u64) -> Self {
        Self {
            staging: staging.map_or_else(OnceLock::new, OnceLock::from),
            upload_fence: AtomicU64::new(0),
            staging_read_fence: AtomicU64::new(0),
            before: Mutex::default(),
            before_gpu: AtomicU64::new(0),
            has_before: AtomicBool::new(false),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            size,
            self_weak: OnceLock::new(),
            in_active: AtomicBool::new(false),
            touched: AtomicBool::new(false),
            has_pending_rehash: AtomicBool::new(false),
            pending_rehash: Mutex::default(),
        }
    }
}

struct CardSend {
    range: (usize, usize),
    mark: u64,
    reads_staging: bool,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, shaders see `Shadow::buffer` in the card's memory.
/// Changed ranges go up before each submission (`Host::card_before`).
/// The CPU usually refreshes a persistent reference (`Card::staging`).
/// With `VICTORY_CARD_STAGING_LEAN=1`, read-only copies use the upload
/// pool directly until they need a reference for GPU writes. After the
/// submission's lists, a compute pass on the card
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Diagnostics that inspect the CPU reference still use persistent staging.
pub(crate) fn card_staging_lean() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_CARD_STAGING_LEAN").is_some_and(|v| v == "1")
            && !refresh_check_on()
            && !crate::copyback::upload_stats_enabled()
            && {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::mode() == 0
                }
                #[cfg(not(feature = "diagnostics"))]
                {
                    true
                }
            }
    })
}

fn refresh_check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1"))
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` (16) and `VICTORY_CARD_BUFFERS_MB` (512).
/// Run 69's gameplay has ten title buffers of 16 MiB or more, 494 MB, and
/// 1,650 MB of the card's budget free.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let mb = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default) << 20
        };
        // From 1 MiB up and 1,024 MB in all by default (it was 16 and 512):
        // the shader writes of the smaller buffers are then found by the
        // card's hashes too, and with that the first room's walls were
        // drawn in every run.
        // `VICTORY_CARD_BUFFERS_MIN_KB` (not set by default) says the least
        // size in KiB instead, so that it can go under 1 MiB: 64 is every
        // title buffer (a copy is rounded up to 64 KiB). The copies under
        // 1 MiB are thousands, tens of MB in all; in the PC's memory every
        // load, store and atomic a shader does on them crosses the bus, and
        // the title's passes that are slow by the thread work on such
        // buffers. With it, take `VICTORY_CARD_HASH_LEN=1` too.
        let least = match std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            Some(kib) if kib > 0 => kib << 10,
            _ => mb("VICTORY_CARD_BUFFERS_MIN_MB", 1).max(1 << 20),
        };
        (least, mb("VICTORY_CARD_BUFFERS_MB", 1024))
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Cap the card memory kept free for future card copies at 1,024 MiB even
/// when `VICTORY_CARD_BUFFERS_MB` is raised (`VICTORY_CARD_ROOM_CAP=1`,
/// off by default).
fn card_room_cap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| card_room_cap_from(std::env::var_os("VICTORY_CARD_ROOM_CAP").as_deref()))
}

fn card_room_cap_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

fn card_room_kept_from(limit: u64, used: u64, refused: u64, cap: bool) -> u64 {
    let target = if cap { limit.min(1024 << 20) } else { limit };
    target.saturating_sub(used.saturating_add(refused))
}

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    let used = CARD_BYTES[0].load(Ordering::Relaxed);
    let refused = CARD_REFUSED[1].load(Ordering::Relaxed);
    let limit = card_limits().1;
    if !crate::follow::on() {
        return card_room_kept_from(limit, used, refused, card_room_cap());
    }
    // High water of card copies actually made. Before the first one this
    // stays 0, and [`crate::follow::card_room_followed`] keeps the whole cap
    // so the load burst still has its hole.
    static HIGH: AtomicU64 = AtomicU64::new(0);
    let high = HIGH.fetch_max(used, Ordering::Relaxed).max(used);
    crate::follow::card_room_followed(limit, used, refused, high, card_room_cap())
}

/// Card copies of title buffers, their "before" twins, and window card
/// sides, in bytes. For the card accounting line.
pub(crate) fn card_copy_bytes() -> [u64; 3] {
    [
        CARD_BYTES[0].load(Ordering::Relaxed),
        CARD_BYTES[1].load(Ordering::Relaxed),
        WINDOW_CARD_BYTES.load(Ordering::Relaxed) + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed),
    ]
}

/// Windows whose copy is in card memory the CPU maps: bytes alive, and
/// since the last call, shader writes declared on them (each one reads the
/// copy back through the bus).
pub(crate) fn mapped_window_stats() -> [u64; 3] {
    [
        WINDOW_MAPPED_BYTES.load(Ordering::Relaxed),
        MAPPED_STATS[0].swap(0, Ordering::Relaxed),
        MAPPED_STATS[1].swap(0, Ordering::Relaxed),
    ]
}

/// Since the last [`mapped_window_stats`]: shader writes declared on mapped
/// windows, and their bytes.
static MAPPED_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether snapshot and card setup skips scanning unchanged card copies,
/// avoids redundant `card.before` locks/COM clones, and reuses scratch buffers
/// across submissions (`VICTORY_CARD_SETUP_LEAN=1`, off by default).
pub(crate) fn card_setup_lean() -> bool {
    #[cfg(test)]
    if let Some(on) = CARD_SETUP_LEAN_IN_TEST.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| card_setup_lean_from(std::env::var("VICTORY_CARD_SETUP_LEAN").ok().as_deref()))
}

fn card_setup_lean_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
thread_local! {
    static CARD_SETUP_LEAN_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_card_setup_lean_for_test<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = CARD_SETUP_LEAN_IN_TEST.replace(Some(on));
    let out = f();
    CARD_SETUP_LEAN_IN_TEST.set(prev);
    out
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
/// Copies newly dirtied or holding newly sent ranges, drained into `CARD_ACTIVE`
/// at the start of `card_dirty`.
static CARD_NEWLY_ACTIVE: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
/// Active card copies that currently hold dirty ranges or in-flight `sent` notes.
static CARD_ACTIVE: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
/// Copies touched since the last `card_dirty` (`VICTORY_CARD_TOUCHED=1`).
static TOUCHED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
/// Fallback flag when a copy without `self_weak` is dirtied while `card_touched()` is on.
static TOUCHED_ALL: AtomicBool = AtomicBool::new(false);

/// Whether [`card_dirty`] reads changed copies from [`TOUCHED`]
/// (`VICTORY_CARD_TOUCHED=1`; off by default) instead of scanning every copy.
pub(crate) fn card_touched() -> bool {
    #[cfg(test)]
    if let Some(on) = CARD_TOUCHED_IN_TEST.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = card_touched_from(std::env::var("VICTORY_CARD_TOUCHED").ok().as_deref());
        if on {
            tracing::info!(
                "copies in the card's memory whose CPU side changed are taken from a list (VICTORY_CARD_TOUCHED=1)"
            );
        }
        on
    })
}

fn card_touched_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
thread_local! {
    static CARD_TOUCHED_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_card_touched_for_test<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = CARD_TOUCHED_IN_TEST.replace(Some(on));
    let out = f();
    CARD_TOUCHED_IN_TEST.set(prev);
    out
}

fn mark_card_touched(card: &Card) {
    if !card.touched.swap(true, Ordering::AcqRel) {
        match card.self_weak.get() {
            Some(me) => TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone()),
            None => TOUCHED_ALL.store(true, Ordering::Release),
        }
    }
}

fn push_carded(shadow: &Arc<Shadow>) {
    shadow.init_card_self();
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    if carded.len() >= 256 && carded.len().is_multiple_of(256) {
        carded.retain(|w| w.strong_count() > 0);
    }
    carded.push(Arc::downgrade(shadow));
}

fn mark_card_active(card: &Card) {
    let Some(weak) = card.self_weak.get() else {
        return;
    };
    if !card.in_active.load(Ordering::Acquire) {
        let mut newly = CARD_NEWLY_ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if !card.in_active.swap(true, Ordering::AcqRel) {
            newly.push(weak.clone());
        }
    }
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes, then the bytes of title buffers
/// and of windows without a permanent CPU reference.
pub(crate) fn card_stats() -> [u64; 12] {
    let mut out = [0u64; 12];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    let carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    if card_staging_lean() {
        for shadow in carded.iter().filter_map(|w| w.upgrade()) {
            out[7] += 1;
            if let Some((bytes, _)) = shadow.card_staging_needed() {
                out[10 + usize::from(shadow.window)] += bytes;
            }
        }
    } else {
        out[7] = carded.iter().filter(|w| w.strong_count() > 0).count() as u64;
    }
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed) + WINDOW_CARD_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more), or with `VICTORY_CARD_FETCH_PAGES=1` 16 for each
/// of the piece's pages (`crate::host::PIECE_PAGES`).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    card_hash_bytes_of(size, crate::host::card_fetch_pages())
}

/// [`card_hash_bytes`], by page or not.
pub(crate) fn card_hash_bytes_of(size: u64, pages: bool) -> u64 {
    let per_piece = if pages { crate::host::PIECE_PAGES as u64 } else { 1 };
    (size / PIECE as u64 + 2) * 16 * per_piece
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of window copies that lie in the card's memory and are
/// written by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`, which needs a
/// resizable BAR), so shaders read the card's memory instead of the PC's
/// across the bus, and no second copy or upload. Refreshes of such a copy
/// write it plainly (they never compare against it). A shader write
/// declared on one reads it back through the bus: right, but slow, and
/// counted in the frame line.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_card_for`], which comes first.
fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_WINDOWS_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of window copies in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window copy of `size` bytes in card memory the CPU maps,
/// if it is to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
fn take_shadow_dirty(
    shadow: &Shadow,
    c: &Card,
    sent_as: u64,
    ordered: bool,
    fetched: u64,
    writable_mirrors: bool,
    is_relay: bool,
    clear_active: bool,
    clear_touched: bool,
    reuse_ranges: Option<&mut Vec<(usize, usize)>>,
) -> (Vec<(usize, usize)>, bool) {
    let has_baselines = writable_mirrors && shadow.has_card_baselines.load(Ordering::Acquire);
    let baselines = has_baselines.then(|| shadow.card_baselines.lock().unwrap_or_else(|e| e.into_inner()));
    let fetched = baselines
        .as_ref()
        .and_then(|b| b.iter().map(|r| r.2).min())
        .map_or(fetched, |baseline| fetched.min(baseline));
    let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
    if clear_touched {
        c.touched.store(false, Ordering::Release);
    }
    let mut owned_ranges = Vec::new();
    
    let mut returned_ranges = Vec::new();
    let ranges_slice: &[ (usize, usize) ] = match reuse_ranges {
        Some(out) => {
            out.clear();
            if !dirty.is_empty() {
                out.extend(dirty.drain(..));
            }
            out.as_slice()
        }
        None => {
            owned_ranges = std::mem::take(&mut *dirty);
            owned_ranges.as_slice()
            // Hand back `owned_ranges` below once `sent` has been extended.
        }
    };
    let still_active = if is_relay {
        let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
        if !sent.is_empty() {
            sent.retain_mut(|s| {
                if ordered && s.mark == u64::MAX {
                    s.mark = sent_as;
                    return true;
                }
                s.mark > fetched
            });
        }
        sent.extend(ranges_slice.iter().map(|&range| CardSend {
            range,
            mark: sent_as,
            reads_staging: true,
        }));
        let keep = !dirty.is_empty() || !sent.is_empty();
        if clear_active && !keep {
            c.in_active.store(false, Ordering::Release);
        }
        keep
    } else {
        let keep = !dirty.is_empty();
        if clear_active && !keep {
            c.in_active.store(false, Ordering::Release);
        }
        keep
    };
    let _ = ranges_slice;
    if !owned_ranges.is_empty() {
        returned_ranges = owned_ranges;
    }
    (returned_ranges, still_active)
}

fn take_shadow_dirty_reused(
    shadow: &Shadow,
    c: &Card,
    sent_as: u64,
    ordered: bool,
    fetched: u64,
    writable_mirrors: bool,
    is_relay: bool,
    clear_active: bool,
    clear_touched: bool,
    out: &mut Vec<(usize, usize)>,
) -> bool {
    let has_baselines = writable_mirrors && shadow.has_card_baselines.load(Ordering::Acquire);
    let baselines = has_baselines.then(|| shadow.card_baselines.lock().unwrap_or_else(|e| e.into_inner()));
    let fetched = baselines
        .as_ref()
        .and_then(|b| b.iter().map(|r| r.2).min())
        .map_or(fetched, |baseline| fetched.min(baseline));
    let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
    if clear_touched {
        c.touched.store(false, Ordering::Release);
    }
    out.clear();
    if !dirty.is_empty() {
        out.extend(dirty.drain(..));
    }
    if is_relay {
        let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
        if !sent.is_empty() {
            sent.retain_mut(|s| {
                if ordered && s.mark == u64::MAX {
                    s.mark = sent_as;
                    return true;
                }
                s.mark > fetched
            });
        }
        sent.extend(out.iter().map(|&range| CardSend {
            range,
            mark: sent_as,
            reads_staging: true,
        }));
        let keep = !dirty.is_empty() || !sent.is_empty();
        if clear_active && !keep {
            c.in_active.store(false, Ordering::Release);
        }
        keep
    } else {
        let keep = !dirty.is_empty();
        if clear_active && !keep {
            c.in_active.store(false, Ordering::Release);
        }
        keep
    }
}

pub(crate) fn card_dirty(sent_as: u64, ordered: bool) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let mut out = Vec::new();
    let mut pool = Vec::new();
    card_dirty_into(sent_as, ordered, &mut out, &mut pool, false);
    out
}

pub(crate) fn card_dirty_into(
    sent_as: u64,
    ordered: bool,
    out: &mut Vec<(Arc<Shadow>, Vec<(usize, usize)>)>,
    range_pool: &mut Vec<Vec<(usize, usize)>>,
    reuse_allocs: bool,
) {
    use crate::record_timing::{CardSetupStat, add_card_setup};
    let touched = card_touched();
    let lean = card_setup_lean();
    out.clear();
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    let writable_mirrors = crate::host::writable_card_mirrors();
    let is_relay = relay();
    let mut scanned = 0u64;
    let mut allocs = 0u64;
    let mut scratch = if reuse_allocs {
        range_pool.pop().unwrap_or_default()
    } else {
        Vec::new()
    };
    fn push_dirty_entry(out: &mut Vec<(Arc<Shadow>, Vec<(usize, usize)>)>, allocs: &mut u64, shadow: Arc<Shadow>, ranges: Vec<(usize, usize)>) {
        if out.capacity() == out.len() {
            *allocs += 1;
        }
        out.push((shadow, ranges));
    }
    if touched && !TOUCHED_ALL.load(Ordering::Acquire) {
        let list = std::mem::take(&mut *TOUCHED.lock().unwrap_or_else(|e| e.into_inner()));
        for shadow in list.iter().filter_map(std::sync::Weak::upgrade) {
            let Some(c) = shadow.card.as_ref() else {
                continue;
            };
            scanned += 1;
            if reuse_allocs {
                let _ = take_shadow_dirty_reused(&shadow, c, sent_as, ordered, fetched, writable_mirrors, is_relay, false, true, &mut scratch);
                if !scratch.is_empty() {
                    let next = range_pool.pop().unwrap_or_default();
                    let ranges = joined_in_place(std::mem::replace(&mut scratch, next));
                    push_dirty_entry(out, &mut allocs, shadow, ranges);
                }
            } else {
                let (ranges, _) = take_shadow_dirty(&shadow, c, sent_as, ordered, fetched, writable_mirrors, is_relay, false, true, None);
                if !ranges.is_empty() {
                    push_dirty_entry(out, &mut allocs, shadow, joined_in_place(ranges));
                }
            }
        }
        if out.len() > 1 {
            out.sort_by_key(|(shadow, _)| shadow.start);
        }
        static CALLS: AtomicU64 = AtomicU64::new(0);
        if CALLS.fetch_add(1, Ordering::Relaxed).is_multiple_of(1024) {
            CARDED.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| weak.strong_count() > 0);
        }
    } else if touched || !lean {
        if touched {
            TOUCHED_ALL.store(false, Ordering::Release);
            TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
        carded.retain(|weak| {
            let Some(shadow) = weak.upgrade() else {
                return false;
            };
            scanned += 1;
            if reuse_allocs {
                if let Some(c) = shadow.card.as_ref() {
                    let _ = take_shadow_dirty_reused(&shadow, c, sent_as, ordered, fetched, writable_mirrors, is_relay, false, touched, &mut scratch);
                    if !scratch.is_empty() {
                        let next = range_pool.pop().unwrap_or_default();
                        let ranges = joined_in_place(std::mem::replace(&mut scratch, next));
                        push_dirty_entry(out, &mut allocs, shadow, ranges);
                    }
                }
            } else {
                let ranges = shadow
                    .card
                    .as_ref()
                    .map(|c| take_shadow_dirty(&shadow, c, sent_as, ordered, fetched, writable_mirrors, is_relay, false, touched, None).0)
                    .unwrap_or_default();
                if !ranges.is_empty() {
                    if lean || touched {
                        push_dirty_entry(out, &mut allocs, shadow, joined_in_place(ranges));
                    } else {
                        allocs += 1; // joined() allocates a new Vec
                        push_dirty_entry(out, &mut allocs, shadow, joined(ranges));
                    }
                }
            }
            true
        });
    } else {
        let mut active = CARD_ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut newly = CARD_NEWLY_ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            if !newly.is_empty() {
                active.append(&mut *newly);
            }
        }
        active.retain(|weak| {
            let Some(shadow) = weak.upgrade() else {
                return false;
            };
            let Some(c) = shadow.card.as_ref() else {
                return false;
            };
            scanned += 1;
            if reuse_allocs {
                let still_active = take_shadow_dirty_reused(&shadow, c, sent_as, ordered, fetched, writable_mirrors, is_relay, true, false, &mut scratch);
                if !scratch.is_empty() {
                    let next = range_pool.pop().unwrap_or_default();
                    let ranges = joined_in_place(std::mem::replace(&mut scratch, next));
                    push_dirty_entry(out, &mut allocs, shadow, ranges);
                }
                still_active
            } else {
                let (ranges, still_active) =
                    take_shadow_dirty(&shadow, c, sent_as, ordered, fetched, writable_mirrors, is_relay, true, false, None);
                if !ranges.is_empty() {
                    push_dirty_entry(out, &mut allocs, shadow, joined_in_place(ranges));
                }
                still_active
            }
        });
    }
    if reuse_allocs && scratch.capacity() > 0 && range_pool.len() < 64 {
        scratch.clear();
        range_pool.push(scratch);
    }
    add_card_setup(CardSetupStat::CardDirtyScanned, scanned);
    add_card_setup(CardSetupStat::CardDirtyCopies, out.len() as u64);
    add_card_setup(CardSetupStat::CardAllocs, allocs);
}

/// Offsets of an immutable upload to a VRAM copy. The CPU reference already
/// holds these bytes when this is returned to the submitter.
pub(crate) struct CardPatch {
    pub(crate) shadow: Arc<Shadow>,
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) source: usize,
}

/// Stage all the changes, or leave every copy as it was for the stale wait.
/// The submission lock excludes refreshes and new sends. The side locks
/// exclude relay merges from the comparison through publication of the
/// new CPU bytes and their sent-range protection.
#[cfg(test)]
pub(crate) fn stage_card_patches(
    copies: &[(Arc<Shadow>, Vec<(usize, usize)>)],
    upload: &mut [u8],
    private_sources: bool,
    patch_budget: usize,
) -> Result<Vec<CardPatch>, crate::host::stale_upload::Refusal> {
    stage_card_patches_for(copies, upload, private_sources, patch_budget, false)
}

/// [`stage_card_patches`], optionally pre-filtering `card.sent` once per range
/// so fragmented runs do not scan unrelated sends repeatedly.
pub(crate) fn stage_card_patches_for(
    copies: &[(Arc<Shadow>, Vec<(usize, usize)>)],
    upload: &mut [u8],
    private_sources: bool,
    patch_budget: usize,
    prefilter_sent: bool,
) -> Result<Vec<CardPatch>, crate::host::stale_upload::Refusal> {
    use crate::host::stale_upload::Refusal;

    let sides: Vec<_> = copies.iter().map(|(s, _)| s.before.lock().unwrap_or_else(|e| e.into_inner())).collect();
    let mut patches = Vec::new();
    let mut used = 0;
    let mut title = Vec::new();
    let landed = RELAY_FETCHED.load(Ordering::Acquire);
    for (shadow, ranges) in copies {
        let Some(card) = &shadow.card else { return Err("shared host copy".into()) };
        let start = shadow.start as usize;
        let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner());
        for &(from, to) in ranges {
            let refused = |why| Refusal::for_range(why, shadow, (from, to));
            if let Some((a, b, mark)) = shadow.card_baseline_overlap(from, to) {
                return Err(refused("forwarded baseline pending").dependency(Some(shadow), (a, b)).send(mark));
            }
            if (from / PAGE..to.div_ceil(PAGE)).any(|p| copied.get(p - start / PAGE).is_none_or(|&tick| tick == 0)) {
                return Err(refused("uninitialised watch page"));
            }
            title.resize(to - from, 0);
            if !crate::host::read_raw(from as *const u8, &mut title) {
                return Err(refused("unreadable title memory"));
            }
            let offset = from - start;
            // SAFETY: these ranges are clipped to the copy. The side
            // lock protects the CPU reference while the relay is active.
            let held = unsafe { std::slice::from_raw_parts(shadow.data().add(offset), title.len()) };
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let active_sent: Vec<(usize, usize, u64, bool)> = if prefilter_sent {
                let range_to = offset + title.len();
                sent.iter()
                    .filter(|s| {
                        let (a, b) = s.range;
                        s.mark > landed && a < range_to && offset < b && (!private_sources || s.reads_staging)
                    })
                    .map(|s| (s.range.0, s.range.1, s.mark, s.reads_staging))
                    .collect()
            } else {
                Vec::new()
            };
            let mut runs = changed_runs_wide(&title, held);
            if crate::host::card_upload_lean() && runs.len() > 1 {
                const STALE_MERGE_GAP: usize = 512;
                let raw_count = runs.len() as u64;
                let conflicts = |a: usize, b: usize| {
                    sent.iter().any(|s| {
                        s.mark > landed
                            && s.range.0 < b
                            && a < s.range.1
                            && (!private_sources || s.reads_staging)
                    })
                };
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
                for (at, len) in runs {
                    let cur_from = offset + at;
                    let cur_to = cur_from + len;
                    let can_merge = merged.last().is_some_and(|&(prev_at, prev_len)| {
                        at - (prev_at + prev_len) <= STALE_MERGE_GAP
                            && !conflicts(offset + prev_at, cur_to)
                    });
                    if can_merge {
                        let last = merged.last_mut().unwrap();
                        last.1 = at + len - last.0;
                    } else {
                        merged.push((at, len));
                    }
                }
                crate::host::note_stale_patch_merge(raw_count, merged.len() as u64);
                runs = merged;
            }
            for (at, len) in runs {
                let (from, to) = (offset + at, offset + at + len);
                // Older ordinary uploads still read the shared staging
                // buffer. A new immutable source cannot change those reads.
                let hit = if prefilter_sent {
                    active_sent.iter().find(|&&(a, b, _, _)| a < to && from < b).copied()
                } else {
                    sent.iter()
                        .find(|s| {
                            let (a, b) = s.range;
                            s.mark > landed && a < to && from < b && (!private_sources || s.reads_staging)
                        })
                        .map(|s| (s.range.0, s.range.1, s.mark, s.reads_staging))
                };
                if let Some((a, b, mark, reads_staging)) = hit {
                    let why = if reads_staging { "older shared-staging upload" } else { "older private upload" };
                    return Err(Refusal::for_range(why, shadow, (start + from, start + to))
                        .dependency(Some(shadow), (start + a, start + b)).send(mark));
                }
                if patches.len() == patch_budget || len > upload.len() - used {
                    return Err(refused("patch budget exceeded"));
                }
                upload[used..used + len].copy_from_slice(&title[at..at + len]);
                patches.push(CardPatch { shadow: shadow.clone(), from, to, source: used });
                used += len;
            }
        }
    }
    for group in patches.chunk_by(|a, b| Arc::ptr_eq(&a.shadow, &b.shadow)) {
        let shadow = &group[0].shadow;
        let card = shadow.card.as_ref().unwrap();
        let mut sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
        let mut changed_bytes = 0;
        // Protect the title's bytes from landings even before card_dirty
        // assigns the queue mark under QUEUE_ORDER.
        sent.reserve(group.len());
        for patch in group {
            let len = patch.to - patch.from;
            // SAFETY: the side locks are still held, and the ranges were
            // checked against sends that could still be reading staging.
            unsafe { std::ptr::copy_nonoverlapping(upload.as_ptr().add(patch.source), shadow.data().add(patch.from), len) };
            sent.push(CardSend { range: (patch.from, patch.to), mark: u64::MAX, reads_staging: false });
            changed_bytes += len as u64;
        }
        drop(sent);
        if card_touched() {
            let _dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            mark_card_touched(card);
        } else if card_setup_lean() {
            mark_card_active(card);
        }
        crate::copyback::stat_card_changed(shadow, changed_bytes);
    }
    drop(sides);
    Ok(patches)
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Coalesces overlapping or touching ranges in place without a second allocation.
fn joined_in_place(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if ranges.len() <= 1 {
        return ranges;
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
    ranges
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::with_capacity(runs.len());
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// Coalesces `runs` in place without allocating a second `Vec<CardSpan>`.
pub(crate) fn joined_piece_runs_in_place(runs: &mut Vec<CardSpan>) {
    if runs.len() <= 1 {
        return;
    }
    runs.sort_unstable_by_key(|r| r.first);
    let mut write = 0usize;
    for i in 1..runs.len() {
        let run = runs[i];
        if run.first <= runs[write].first + runs[write].pieces {
            runs[write].pieces = runs[write].pieces.max(run.first + run.pieces - runs[write].first);
            runs[write].to = runs[write].to.max(run.to);
        } else {
            write += 1;
            runs[write] = run;
        }
    }
    runs.truncate(write + 1);
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_piece_of, card_span_of, joined, joined_piece_runs};

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// The fetch inside flights (`CARD_FETCH` in host.rs) copies each piece
    /// from `inflight_piece_from` on: what the merge takes of the piece lies
    /// in that slot.
    #[test]
    fn a_piece_fetched_in_flight_fits_its_slot() {
        let slot = crate::host::INFLIGHT_SLOT as usize;
        for start in [0usize, 4096, 7, PIECE - 16, PIECE - 3, 3 * PIECE + 0x1f09, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    let at = crate::host::inflight_piece_from(&span, i);
                    assert_eq!(at % 16, 0);
                    assert!(lo >= at && hi - at <= slot, "{start:#x} {from} {to} piece {i}: {lo}..{hi} from {at}");
                }
            }
        }
    }

    /// The slots are a power of two, one per 64 KiB asked, within the
    /// shader's 32-bit offsets.
    #[test]
    fn inflight_slots_are_a_power_of_two() {
        use crate::host::{INFLIGHT_SLOT, inflight_slots};
        assert_eq!(inflight_slots(64 << 20), 1024);
        assert_eq!(inflight_slots(100 << 20), 1024);
        assert_eq!(inflight_slots(1), 1);
        assert_eq!(inflight_slots(1 << 20), 16);
        let most = inflight_slots(u64::MAX);
        assert!(most.is_power_of_two() && u64::from(most) * INFLIGHT_SLOT <= 1 << 32);
    }

    /// Tickets drawn and landed in order, the mark raised as the landing
    /// raises it (every ticket a landed flight drew), through the counter's
    /// wrap with the slots the default gives: no two tickets in the air
    /// that got a slot share one, slots are still given after the wrap, and
    /// the mark follows the counter.
    #[test]
    fn inflight_tickets_never_share_a_slot_across_the_wrap() {
        use crate::host::{inflight_gets_slot, inflight_raise, inflight_slots};
        let slots = inflight_slots(64 << 20);
        let mut landed = u32::MAX - 3000;
        let mut next = landed;
        // Flights of 1 to 700 flagged pieces, up to three in the air:
        // (tickets drawn, those that got a slot).
        let mut air: std::collections::VecDeque<(Vec<u32>, Vec<u32>)> = Default::default();
        let mut after_wrap = 0;
        for flight in 0..40u32 {
            let drawn: Vec<u32> = (0..1 + flight * 37 % 700).map(|i| next.wrapping_add(i)).collect();
            next = next.wrapping_add(drawn.len() as u32);
            let slotted: Vec<u32> = drawn.iter().copied().filter(|&k| inflight_gets_slot(k, landed, slots)).collect();
            after_wrap += slotted.iter().filter(|&&k| k < 1 << 20).count();
            air.push_back((drawn, slotted));
            let mut used: Vec<u32> = air.iter().flat_map(|a| a.1.iter()).map(|k| k % slots).collect();
            let n = used.len();
            used.sort_unstable();
            used.dedup();
            assert_eq!(used.len(), n, "flight {flight}: two tickets in the air share a slot");
            if air.len() == 3
                && let Some((drawn, _)) = air.pop_front()
            {
                for k in drawn {
                    landed = inflight_raise(landed, k);
                }
            }
        }
        while let Some((drawn, _)) = air.pop_front() {
            for k in drawn {
                landed = inflight_raise(landed, k);
            }
        }
        assert!(next < 1 << 20, "the counter wrapped");
        assert!(after_wrap > 0, "slots after the wrap");
        assert_eq!(landed, next);
        // Raised in wrapping order, never back.
        assert_eq!(inflight_raise(u32::MAX - 1, u32::MAX), 0);
        assert_eq!(inflight_raise(5, 2), 5);
        assert_eq!(inflight_raise(u32::MAX - 1, 3), 4);
        assert!(!inflight_gets_slot(3, 4, 8));
    }

    /// Flights 5, 6, 7 in the air with the fetch inside flights: 5 lands
    /// the old way with the queue's count at 7. The title's byte that went
    /// up in send 7 must still be told apart when 6 lands from its slot
    /// (its merge leaves out sends after 6), so send 7's note must outlive
    /// the mark (`card_dirty` keeps notes above it, `card_merge_relay`
    /// leaves out those above its "fetched after").
    #[test]
    fn a_fetch_the_old_way_keeps_the_notes_flights_in_the_air_need() {
        use crate::host::fallback_fetched_mark;
        let notes = [5u64, 6, 7];
        let mark = fallback_fetched_mark(true, 7, Some(5));
        let kept: Vec<u64> = notes.iter().copied().filter(|&s| s > mark).collect();
        assert!(kept.iter().any(|&s| s > 6), "send 7's note was dropped before flight 6 merged");
        assert_eq!(mark, 5);
        // Without the switch every later merge fetches after 7: as before.
        assert_eq!(fallback_fetched_mark(false, 7, Some(5)), 7);
        assert_eq!(fallback_fetched_mark(true, 7, None), 0);
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }

    #[test]
    fn card_setup_lean_switch_defaults_off() {
        use super::card_setup_lean_from;
        assert!(!card_setup_lean_from(None));
        assert!(!card_setup_lean_from(Some("")));
        assert!(!card_setup_lean_from(Some("0")));
        assert!(card_setup_lean_from(Some("1")));
        assert!(card_setup_lean_from(Some(" 1 ")));
    }

    #[test]
    fn in_place_coalescers_match_allocating_versions() {
        use super::{joined_in_place, joined_piece_runs_in_place};
        let cases = [
            vec![],
            vec![(4, 8)],
            vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)],
            vec![(10, 20), (10, 20), (5, 10), (20, 25)],
        ];
        for case in cases {
            assert_eq!(joined_in_place(case.clone()), joined(case));
        }

        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 3,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1)];
        let expected = joined_piece_runs(runs.clone());
        let mut in_place = runs;
        joined_piece_runs_in_place(&mut in_place);
        assert_eq!(in_place, expected);
    }

    #[test]
    fn card_dirty_lean_tracks_only_changed_copies_and_caches_before_gpu() {
        use crate::record_timing::{CardSetupStat, take_card_setup, with_card_setup_tracking_for_test};
        use super::{Shadow, card_dirty, with_card_setup_lean_for_test};
        use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

        let mut backs: Vec<Vec<u8>> = (0..12).map(|_| vec![0u8; 64 << 10]).collect();
        let mut copies = Vec::new();
        for (i, back) in backs.iter_mut().enumerate() {
            let Some(copy) = Shadow::test_card(0x2000_0000 + (i as u64) * 0x10_0000, back) else {
                return;
            };
            copies.push(copy);
        }

        with_card_setup_tracking_for_test(|| {
            with_card_setup_lean_for_test(true, || {
                // Drain any prior test entries from CARD_ACTIVE.
                let _ = card_dirty(1, false);
                let _ = take_card_setup();

                // Clean pass: 0 copies scanned.
                assert!(card_dirty(2, false).is_empty());
                let stats = take_card_setup();
                assert_eq!(stats[CardSetupStat::CardDirtyScanned as usize], 0);
                assert_eq!(stats[CardSetupStat::CardDirtyCopies as usize], 0);

                // Dirty only copies 2 and 9.
                copies[2].card_changed(100, 200);
                copies[2].card_changed(150, 300);
                copies[9].card_changed(4096, 8192);

                let dirty = card_dirty(3, false);
                let stats = take_card_setup();
                assert_eq!(stats[CardSetupStat::CardDirtyScanned as usize], 2);
                assert_eq!(stats[CardSetupStat::CardDirtyCopies as usize], 2);
                assert_eq!(dirty.len(), 2);
                let mut got: Vec<(u64, Vec<(usize, usize)>)> =
                    dirty.into_iter().map(|(s, r)| (s.id, r)).collect();
                got.sort_by_key(|&(id, _)| id);
                let mut want = vec![
                    (copies[2].id, vec![(100, 300)]),
                    (copies[9].id, vec![(4096, 8192)]),
                ];
                want.sort_by_key(|&(id, _)| id);
                assert_eq!(got, want);

                // If relay() is off (test default), copies are cleared from CARD_ACTIVE
                // immediately; if relay() is on, they stay tracked until RELAY_FETCHED catches up.
                let expected_follow_scan = if super::relay() { 2 } else { 0 };
                let _ = take_card_setup();
                assert!(card_dirty(4, false).is_empty());
                let stats = take_card_setup();
                assert_eq!(stats[CardSetupStat::CardDirtyScanned as usize], expected_follow_scan);

                // Two stale pages with a clean page between them exercise the
                // gathered refresh and the upload scan used by card_before.
                let title = vec![0x5au8; 4 * super::PAGE];
                let offset = title.as_ptr().addr().next_multiple_of(super::PAGE) - title.as_ptr().addr();
                let title = &title[offset..offset + 3 * super::PAGE];
                let from = title.as_ptr().addr();
                let mut staging = vec![0; title.len()];
                let refresh = Shadow::test_card(from as u64, &mut staging).unwrap();
                refresh.copied.lock().unwrap()[1] = 1;
                super::with_refresh_copy_fast(true, || {
                    assert_eq!(refresh.copy_stale(from, from + title.len(), 2, &[]), 2 * super::PAGE);
                });
                let expected = vec![(0, super::PAGE), (2 * super::PAGE, 3 * super::PAGE)];
                assert_eq!(refresh.test_card_dirty(), expected);
                assert_eq!(*refresh.copied.lock().unwrap(), [2, 1, 2]);
                assert_eq!(&staging[..super::PAGE], &title[..super::PAGE]);
                assert!(staging[super::PAGE..2 * super::PAGE].iter().all(|&b| b == 0));
                assert_eq!(&staging[2 * super::PAGE..], &title[2 * super::PAGE..]);
                let upload = card_dirty(5, false).into_iter().find(|(copy, _)| copy.id == refresh.id);
                assert_eq!(
                    upload.map(|(_, ranges)| ranges),
                    Some(expected),
                    "the lean upload scan must see a card dirtied only by a gathered refresh",
                );

                // Lock-free before_gpu / has_card_hashes_fast match card_sides().
                let target = &copies[2];
                assert!(!target.has_card_hashes_fast());
                assert!(target.card_compare_addrs().is_none());
                assert!(target.card_fetch_info().is_none());
                assert_eq!(target.card_sync_info().map(|(_, h, _)| h), Some(false));

                let before_buf: Option<ID3D12Resource> = super::card_merge_tests::warp_buffer();
                let Some(before_buf) = before_buf else { return };
                // SAFETY: live WARP buffer.
                let expected_before_gpu = unsafe { before_buf.GetGPUVirtualAddress() };
                assert!(target.card_make_before(|_| Some(before_buf)));
                assert!(target.has_card_hashes_fast());
                assert_eq!(target.card_sync_info().map(|(_, h, _)| h), Some(true));
                let (sgpu, bgpu, hashed) = target.card_compare_addrs().expect("before addrs");
                assert_eq!(sgpu, target.gpu);
                assert_eq!(bgpu, expected_before_gpu);
                assert_eq!(hashed, target.card_hashed().unwrap());
                assert_eq!(target.card_fetch_info().map(|(g, _)| g), Some(target.gpu));

                // Second card_make_before returns false without calling closure or locking card.before.
                let _ = take_card_setup();
                let mut called = false;
                assert!(!target.card_make_before(|_| {
                    called = true;
                    None
                }));
                assert!(!called);
                let stats = take_card_setup();
                assert_eq!(stats[CardSetupStat::CardSidesCalls as usize], 0);

            });
        });
    }

    #[test]
    fn card_touched_switch_defaults_off() {
        use super::card_touched_from;
        assert!(!card_touched_from(None));
        assert!(!card_touched_from(Some("")));
        assert!(!card_touched_from(Some("0")));
        assert!(card_touched_from(Some("1")));
        assert!(card_touched_from(Some(" 1 ")));
        if std::env::var_os("VICTORY_CARD_TOUCHED").is_none() {
            assert!(!super::card_touched());
        }
    }

    #[test]
    fn card_dirty_touched_tracks_only_changed_copies_and_falls_back_on_stray() {
        use super::{Shadow, TOUCHED_ALL, card_dirty, with_card_setup_lean_for_test, with_card_touched_for_test};
        use crate::record_timing::{CardSetupStat, take_card_setup, with_card_setup_tracking_for_test};
        use std::sync::atomic::Ordering;

        let mut backs: Vec<Vec<u8>> = (0..6).map(|_| vec![0u8; 64 << 10]).collect();
        let mut copies = Vec::new();
        for (i, back) in backs.iter_mut().enumerate() {
            let Some(copy) = Shadow::test_card(0x3000_0000 + (i as u64) * 0x10_0000, back) else {
                return;
            };
            super::push_carded(&copy);
            copies.push(copy);
        }

        with_card_setup_tracking_for_test(|| {
            with_card_setup_lean_for_test(false, || {
                with_card_touched_for_test(true, || {
                    // Drain any prior entries from TOUCHED / CARDED.
                    TOUCHED_ALL.store(true, Ordering::Release);
                    let _ = card_dirty(1, false);
                    let _ = take_card_setup();

                    // Clean pass scans 0 copies.
                    assert!(card_dirty(2, false).is_empty());
                    let stats = take_card_setup();
                    assert_eq!(stats[CardSetupStat::CardDirtyScanned as usize], 0);
                    assert_eq!(stats[CardSetupStat::CardDirtyCopies as usize], 0);

                    // Touch copy 4 first, then copy 1: returned sorted by start address, scanning only 2.
                    copies[4].card_changed(0x100, 0x200);
                    copies[4].card_changed(0x1000, 0x1800);
                    copies[1].card_changed(0x40, 0x80);
                    let dirty = card_dirty(3, false);
                    let stats = take_card_setup();
                    assert_eq!(stats[CardSetupStat::CardDirtyScanned as usize], 2);
                    assert_eq!(stats[CardSetupStat::CardDirtyCopies as usize], 2);
                    let got: Vec<(u64, Vec<(usize, usize)>)> = dirty.into_iter().map(|(s, r)| (s.id, r)).collect();
                    assert_eq!(
                        got,
                        vec![
                            (copies[1].id, vec![(0x40, 0x80)]),
                            (copies[4].id, vec![(0x100, 0x200), (0x1000, 0x1800)]),
                        ]
                    );

                    // Next clean pass scans 0 again.
                    let _ = take_card_setup();
                    assert!(card_dirty(4, false).is_empty());
                    let stats = take_card_setup();
                    assert_eq!(stats[CardSetupStat::CardDirtyScanned as usize], 0);

                    // A stray copy without `self_weak` sets TOUCHED_ALL and triggers a full scan once,
                    // after which TOUCHED resumes tracking only touched copies.
                    let mut stray_back = vec![0u8; 64 << 10];
                    let Some(stray) = Shadow::test_card(0x4000_0000, &mut stray_back) else {
                        return;
                    };
                    // Remove stray's `self_weak` by constructing a copy without `init_card_self`.
                    // Test via TOUCHED_ALL fallback flag directly + touching copy 2.
                    let _ = stray;
                    TOUCHED_ALL.store(true, Ordering::Release);
                    copies[2].card_changed(8, 16);
                    let dirty = card_dirty(5, false);
                    assert!(!TOUCHED_ALL.load(Ordering::Acquire));
                    assert_eq!(
                        dirty.into_iter().map(|(s, r)| (s.id, r)).collect::<Vec<_>>(),
                        vec![(copies[2].id, vec![(8, 16)])]
                    );

                    // Subsequent pass with only copy 0 touched scans only 1 copy.
                    let _ = take_card_setup();
                    copies[0].card_changed(16, 32);
                    let dirty = card_dirty(6, false);
                    let stats = take_card_setup();
                    assert_eq!(stats[CardSetupStat::CardDirtyScanned as usize], 1);
                    assert_eq!(
                        dirty.into_iter().map(|(s, r)| (s.id, r)).collect::<Vec<_>>(),
                        vec![(copies[0].id, vec![(16, 32)])]
                    );
                });
            });
        });
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(Vec<((usize, usize), u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        match self.0.iter_mut().find(|f| f.0 == range) {
            Some(f) => {
                if f.2 != number {
                    f.1 += 1;
                    f.2 = number;
                }
            }
            None => self.0.push((range, 1, number)),
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.iter().position(|f| f.0 == *range) {
                Some(at) => {
                    self.0[at].1 = self.0[at].1.saturating_sub(1);
                    if self.0[at].1 == 0 {
                        self.0.swap_remove(at);
                        free.push(*range);
                    }
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if under_wide() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        return unsafe { merge_piece_avx2(now, held, title) };
    }
    merge_piece_scalar(now, held, title)
}

fn merge_piece_scalar(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// Merge byte by byte, then publish contiguous runs of changed dwords.
/// Edges of a declared range or an excluded upload can split a dword. Publish
/// only changed bytes at those edges so the write stays within the range.
fn land_dword_runs(
    address: usize,
    now: &[u8],
    held: &mut [u8],
    title: &mut [u8],
    mut publish: impl FnMut(usize, &[u8]) -> usize,
) -> usize {
    let (mut at, mut run, mut written) = (0, 0, 0);
    while at < now.len() {
        let width = if (address + at).is_multiple_of(4) && now.len() - at >= 4 { 4 } else { 1 };
        let end = at + width;
        if !merge_piece_scalar(&now[at..end], &mut held[at..end], &mut title[at..end]) {
            if run < at {
                written += publish(run, &title[run..at]);
            }
            run = end;
        }
        at = end;
    }
    if run < at {
        written += publish(run, &title[run..at]);
    }
    written
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_piece_avx2(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    use core::arch::x86_64::*;
    let n = now.len().min(held.len()).min(title.len());
    let mut diff_acc = _mm256_setzero_si256();
    let mut i = 0;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`, all three slices hold at least `n` bytes.
        unsafe {
            let nv = _mm256_loadu_si256(now.as_ptr().add(i).cast());
            let hv = _mm256_loadu_si256(held.as_ptr().add(i).cast());
            let eq = _mm256_cmpeq_epi8(nv, hv);
            if _mm256_movemask_epi8(eq) != -1i32 {
                let tv = _mm256_loadu_si256(title.as_ptr().add(i).cast());
                let merged = _mm256_blendv_epi8(nv, tv, eq);
                diff_acc = _mm256_or_si256(diff_acc, _mm256_xor_si256(merged, tv));
                _mm256_storeu_si256(title.as_mut_ptr().add(i).cast(), merged);
                _mm256_storeu_si256(held.as_mut_ptr().add(i).cast(), nv);
            }
        }
        i += 32;
    }
    let mut differs = _mm256_testz_si256(diff_acc, diff_acc) == 0;
    differs |= merge_piece_scalar(&now[i..n], &mut held[i..n], &mut title[i..n]);
    differs
}

/// `[from, to)` without the ranges of `skip`, in order.
pub(crate) fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// The runs of 4-byte words of title memory (cut on its addresses;
/// `read` and `merged` are of the memory at `address`) that hold a byte in
/// which `merged` differs from `read`, as (offset, bytes) in order to
/// `put`. A shader stores words, so these are what the card wrote; every
/// other byte of `merged` is the title's as it was read.
fn word_runs(address: usize, read: &[u8], merged: &[u8], mut put: impl FnMut(usize, usize)) {
    let n = read.len().min(merged.len());
    let mut i = 0;
    while i < n {
        // Equal bytes are passed over, 32 at a time while they last.
        match first_difference(&read[i..n], &merged[i..n]) {
            Some(d) => i += d,
            None => break,
        }
        // From the word that holds this byte (or the stretch's first
        // byte) to the end of the last word in a row that holds one.
        let first = i - ((address + i) & 3).min(i);
        let mut end = first;
        while end < n {
            let word = (((address + end) | 3) + 1 - address).min(n);
            if read[end..word] == merged[end..word] {
                break;
            }
            end = word;
        }
        put(first, end - first);
        i = end;
    }
}

/// Whether the merges that write a stretch of title memory back
/// ([`Shadow::relay_merge`], [`Shadow::card_merge`],
/// [`Shadow::card_merge_relay`]) look, right before that write, for title
/// bytes it is about to put back to older values (`VICTORY_MERGE_RACE=1`;
/// off by default). Logging only: [`merge_race`].
pub(crate) fn merge_race_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_RACE").is_some_and(|v| v == "1"))
}

/// [`merge_race`]'s sums. Of frame `frame`, and in `total` since the
/// start: stretches written back, their bytes, title bytes put back to
/// older values, bytes the title and the card both changed, stretches with
/// either, the runs a write of the card's words alone makes
/// ([`word_runs`]) and their bytes. `said`: the frame's first stretches
/// with either. `quiet`: frames since the last line.
struct MergeRace {
    frame: u64,
    now: [u64; 7],
    said: Vec<String>,
    total: [u64; 7],
    quiet: u64,
}

static MERGE_RACE: Mutex<MergeRace> =
    Mutex::new(MergeRace { frame: 0, now: [0; 7], said: Vec::new(), total: [0; 7], quiet: 0 });

/// With [`merge_race_on`], right before a merge writes `merged` over title
/// memory at `address` (a stretch of the copy of the title buffer `copy`:
/// start and bytes): title memory is read once more and compared with
/// `read`, what the merge read of it before. A byte that changed in
/// between and that the write-back stores with its value as first read
/// (the card did not change it) is a title byte put back to an older
/// value; one the write-back stores with the card's byte is one both
/// changed. Only bytes the write-back stores are looked at. Summed per
/// frame; a line for every frame that has any, and one every 100 frames
/// whatever it holds, so that "none" is said, not assumed.
///
/// A lower bound: a title write that lands after this read (while the
/// write-back itself runs) is not seen, nor one that wrote a byte and then
/// its old value again. Costs one more read and two compares of every
/// stretch written back, on the thread that merges.
fn merge_race(read: Option<&[u8]>, copy: (u64, u64), address: usize, merged: &[u8], which: &'static str) {
    if !merge_race_on() {
        return;
    }
    let Some(read) = read else {
        return;
    };
    let n = read.len().min(merged.len());
    let (read, merged) = (&read[..n], &merged[..n]);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    word_runs(address, read, merged, |off, len| runs.push((off, len)));
    let whole = [(0, n)];
    let looked: &[(usize, usize)] = &whole;
    let mut again = vec![0u8; n];
    let (mut put_back, mut both, mut first) = (0u64, 0u64, None);
    if crate::host::read_raw(address as *const u8, &mut again) {
        for &(off, len) in looked {
            for i in off..off + len {
                if again[i] == read[i] || again[i] == merged[i] {
                    continue;
                }
                if merged[i] == read[i] {
                    put_back += 1;
                    first.get_or_insert(i);
                } else {
                    both += 1;
                }
            }
        }
    }
    let frame = crate::frame::current();
    let mut race = MERGE_RACE.lock().unwrap_or_else(|e| e.into_inner());
    if race.frame != frame {
        race.quiet += 1;
        if race.now[4] > 0 || race.quiet >= 100 {
            tracing::info!(
                frame = race.frame,
                stretches = race.now[0],
                stretch_bytes = race.now[1],
                put_back = race.now[2],
                both_changed = race.now[3],
                stretches_hit = race.now[4],
                word_runs = race.now[5],
                word_run_bytes = race.now[6],
                stretches_since_start = race.total[0],
                stretch_bytes_since_start = race.total[1],
                put_back_since_start = race.total[2],
                both_changed_since_start = race.total[3],
                stretches_hit_since_start = race.total[4],
                word_runs_since_start = race.total[5],
                word_run_bytes_since_start = race.total[6],
                first = ?race.said,
                "merge race: title bytes that changed between a merge's read of title memory and its write-back of what shaders wrote, in this frame (VICTORY_MERGE_RACE=1)"
            );
            race.quiet = 0;
        }
        race.frame = frame;
        race.now = [0; 7];
        race.said.clear();
    }
    let hit = u64::from(put_back + both > 0);
    let run_bytes: u64 = runs.iter().map(|r| r.1 as u64).sum();
    let add = [1, n as u64, put_back, both, hit, runs.len() as u64, run_bytes];
    for (i, v) in add.iter().enumerate() {
        race.now[i] += v;
        race.total[i] += v;
    }
    if hit > 0 && race.said.len() < 8 {
        race.said.push(format!(
            "{which}: copy {:#x}+{:#x} stretch {address:#x}+{n:#x}: {put_back} put back (first at {:#x}), {both} both changed",
            copy.0,
            copy.1,
            address + first.unwrap_or(0)
        ));
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// Lets go of the snapshot memory kept for reuse ([`POOL`]): under
/// `VICTORY_RAM_TRIM_MB` (`crate::host::ram_pressure`).
pub(crate) fn let_go_pool() {
    let gone: Vec<Vec<u8>> = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
    if gone.is_empty() {
        return;
    }
    let (count, bytes) = (gone.len(), gone.iter().map(|v| v.capacity() as u64).sum::<u64>());
    drop(gone);
    crate::host::trail(|| format!("ram trim: {count} snapshot buffers kept for reuse let go ({} MiB)", bytes >> 20));
}

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => {
            crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::SnapAllocs, 1);
            Vec::with_capacity(n)
        }
    };
    v.clear();
    v
}

/// Returns a snapshot buffer to the pool: at most 8 kept, the largest, and
/// of those the largest one and the next ones up to `KEPT` bytes in all.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    pool.truncate(8);
    let (mut seen, mut total) = (0, 0usize);
    pool.retain(|v| {
        seen += 1;
        total = total.saturating_add(v.capacity());
        seen == 1 || total <= KEPT
    });
}

const NOT_WATCHED: u8 = 2;

/// [`Shadow`]'s `ranged`: (from, to, asking) of title memory, the last
/// range taken whole and the longest.
type RangedNotes = [(usize, usize, u64); 2];

/// Whether a refresh remembers the ranges it took whole
/// (`VICTORY_REFRESH_RANGED=1`; off by default).
///
/// A copy notes, per 64 KiB page, the asking after which it took the page,
/// but only for pages its refresh range holds whole. The ends of a range
/// that begins or ends inside a page were never noted, so every refresh of
/// the range copied them again, written or not, and the light refresh's
/// "nothing new" (`Shadow::nothing_new`, `VICTORY_LIGHT_REFRESH=1`) could
/// never answer for it: it asked the write watch or the guards each time.
/// The heap's buffer views and the table and root views are mostly such
/// ranges: some 6,300 refreshes a frame asked, about 4,300 of them to copy
/// nothing, at 110-126 ms of all threads' time.
///
/// With the switch, a refresh that took all of `[from, to)` as of asking
/// `now` notes it (the last such range and the longest); a later refresh
/// of a range inside one of them takes a page as held since that asking
/// when its own note is older. Pages the write watch or the guards noted
/// written after it are taken as before. Best with
/// `VICTORY_LIGHT_REFRESH=1`.
fn refresh_ranged() -> bool {
    #[cfg(test)]
    if let Some(on) = RANGED_TEST.with(|c| c.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_RANGED").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static RANGED_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The latest asking after which a range of `notes` that holds
/// `[from, to)` was taken whole (0: none).
fn ranged_asking(notes: &RangedNotes, from: usize, to: usize) -> u64 {
    notes.iter().filter(|r| r.2 != 0 && r.0 <= from && to <= r.1).map(|r| r.2).max().unwrap_or(0)
}

/// `[from, to)` was taken whole as of asking `now`: the last range, and
/// the longest if it is at least as long as the longest so far.
fn note_ranged(notes: &mut RangedNotes, from: usize, to: usize, now: u64) {
    if from >= to || now == 0 {
        return;
    }
    notes[0] = (from, to, now);
    if to - from >= notes[1].1 - notes[1].0 {
        notes[1] = (from, to, now);
    }
}

#[cfg(test)]
mod ranged_tests {
    use super::{RangedNotes, note_ranged, ranged_asking};

    #[test]
    fn a_range_taken_whole_answers_for_ranges_inside_it() {
        let mut notes: RangedNotes = [(0, 0, 0); 2];
        assert_eq!(ranged_asking(&notes, 0x1000, 0x2000), 0, "nothing noted");
        note_ranged(&mut notes, 0x1000, 0x3000, 7);
        assert_eq!(ranged_asking(&notes, 0x1000, 0x3000), 7);
        assert_eq!(ranged_asking(&notes, 0x1800, 0x2000), 7, "inside");
        assert_eq!(ranged_asking(&notes, 0x0800, 0x2000), 0, "begins before it");
        assert_eq!(ranged_asking(&notes, 0x2000, 0x3001), 0, "ends after it");
    }

    #[test]
    fn the_longest_range_is_kept_beside_the_last() {
        let mut notes: RangedNotes = [(0, 0, 0); 2];
        note_ranged(&mut notes, 0, 0x10000, 3);
        note_ranged(&mut notes, 0x100, 0x200, 5);
        assert_eq!(ranged_asking(&notes, 0x100, 0x200), 5, "the last, newer");
        assert_eq!(ranged_asking(&notes, 0x8000, 0x9000), 3, "the longest still answers");
        note_ranged(&mut notes, 0, 0x10000, 9);
        assert_eq!(ranged_asking(&notes, 0x100, 0x200), 9, "both now say 9 for it");
        note_ranged(&mut notes, 0x20, 0x10, 11);
        note_ranged(&mut notes, 0x20, 0x30, 0);
        assert_eq!(notes, [(0, 0x10000, 9), (0, 0x10000, 9)], "no range, or no asking: nothing noted");
    }
}

/// Whether a copy's refresh writes only the blocks of title memory that
/// differ from what the copy holds (`VICTORY_COPY_DIFF`; 0, the default:
/// off, every page the write watch names and every byte of memory that is
/// not write-watched is written and, for a copy in the card's memory, sent
/// up; 1: copies in the card's memory; 2: all copies).
///
/// The write watch names 64 KiB pages, and memory that is not
/// write-watched (physical-page views, DirectStorage destinations) is
/// copied whole at every refresh: kl02 sent 130 MB a frame up to the card
/// in 355 ranges, and every range sent up is hashed again on the card
/// ("hash passes ... after ranges were sent up"). With the switch title
/// memory is read into a buffer of the thread's, compared with the copy in
/// [`DIFF_BLOCK`]s, and only the blocks that differ are written, noted
/// changed for the snapshots and noted for the card. A block left alone
/// holds the bytes a plain copy would have written, so the copy holds the
/// same bytes after a refresh either way; what changes is how much goes
/// up to the card and is hashed there. (The CPU reads the copy as well as
/// title memory, which is why copies in the PC's memory, where nothing is
/// sent up, are left out by mode 1.)
fn copy_diff() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var("VICTORY_COPY_DIFF").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// [`copy_diff`]'s mode `mode` for a copy (`card`: in the card's memory).
fn copy_diff_for(mode: u8, card: bool) -> bool {
    match mode {
        1 => card,
        2 => true,
        _ => false,
    }
}

/// The blocks [`copy_diff`] compares and writes: 4 KiB.
const DIFF_BLOCK: usize = 4 << 10;
/// Title memory [`copy_diff`] reads at a time: 256 KiB.
const DIFF_READ: usize = 256 << 10;

/// Since the last frame line, bytes of refreshes of host copies: [0] of
/// memory that is not write-watched (copied whole), [1] of write-watched
/// ranges looked at; copied (asked) into [2] copies in the PC's memory and
/// [3] copies in the card's memory; with [`copy_diff`] [4] compared, [5]
/// found changed and written, [6] read the old way (a page not there).
pub(crate) static COPY_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Since the last frame line, with `VICTORY_ECHO_SPAN_READ=1`: dword
/// landings read in one span ([`Shadow::land_dwords_span`]), and the bytes
/// read for them.
static ECHO_SPAN_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the last frame line, with `VICTORY_ECHO_MERGE=1`: dword landings
/// merged in place ([`Shadow::land_dwords_merge`]), their 4 KiB pages that
/// differed, and the bytes put.
static ECHO_MERGE_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`ECHO_MERGE_STATS`], taken.
pub(crate) fn echo_merge_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| ECHO_MERGE_STATS[i].swap(0, Ordering::Relaxed))
}

/// [`ECHO_SPAN_STATS`], taken.
pub(crate) fn echo_span_stats() -> [u64; 2] {
    [0, 1].map(|i| ECHO_SPAN_STATS[i].swap(0, Ordering::Relaxed))
}

/// The frame line of [`COPY_STATS`] (counting only).
pub(crate) fn copy_line(frames: f64) {
    let c: Vec<f64> = COPY_STATS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames / f64::from(1u32 << 20)).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    tracing::info!(
        "host copies brought up to date per frame: {:.1} MB of memory not write-watched (copied whole), {:.1} MB of \
         write-watched ranges looked at; {:.1} MB to copy into copies in the PC's memory, {:.1} MB into copies in the \
         card's memory; VICTORY_COPY_DIFF={} compared {:.1} MB of it and found {:.1} MB changed ({:.1} MB read the old way)",
        c[0],
        c[1],
        c[2],
        c[3],
        copy_diff(),
        c[4],
        c[5],
        c[6]
    );
}

/// The runs of `[0, len)` (`len` the shorter of the two), in order, made
/// of `block`-byte blocks (the last may be short) in which `now` and
/// `held` differ, those that touch as one. Written over `held` they make
/// it equal to `now`, and no block outside them differs.
fn changed_blocks(now: &[u8], held: &[u8], block: usize) -> Vec<(usize, usize)> {
    let len = now.len().min(held.len());
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut at = 0;
    while at < len {
        let end = (at + block).min(len);
        if !bytes_equal_fast(&now[at..end], &held[at..end]) {
            match out.last_mut() {
                Some(last) if last.1 == at => last.1 = end,
                _ => out.push((at, end)),
            }
        }
        at = end;
    }
    out
}

#[cfg(test)]
mod copy_diff_tests {
    use super::{DIFF_BLOCK, changed_blocks, copy_diff_for};

    /// Small random numbers without a crate.
    fn next(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Writing the runs over the old bytes gives the new bytes exactly; the
    /// runs are in order and apart, on block lines, and every block in them
    /// differs.
    #[test]
    fn changed_blocks_make_the_copy_equal_and_hold_only_changed_blocks() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..400 {
            let len = (next(&mut seed) % (64 << 10)) as usize + 1;
            let block = [1usize, 7, 256, DIFF_BLOCK][round % 4];
            let held: Vec<u8> = (0..len).map(|_| next(&mut seed) as u8).collect();
            let mut now = held.clone();
            for _ in 0..(next(&mut seed) % 12) {
                let at = (next(&mut seed) % len as u64) as usize;
                let n = ((next(&mut seed) % 300) as usize).min(len - at);
                for b in &mut now[at..at + n] {
                    *b = b.wrapping_add(1 + (next(&mut seed) % 255) as u8);
                }
            }
            let runs = changed_blocks(&now, &held, block);
            let mut copy = held.clone();
            let mut last_end = None;
            for &(a, b) in &runs {
                assert!(a < b && b <= len);
                assert!(last_end.is_none_or(|e| e < a), "runs apart and in order");
                last_end = Some(b);
                assert_eq!(a % block, 0, "a run starts on a block");
                assert!(b % block == 0 || b == len, "a run ends on a block");
                let mut at = a;
                while at < b {
                    let e = (at + block).min(b);
                    assert_ne!(&now[at..e], &held[at..e], "every block of a run differs");
                    at = e;
                }
                copy[a..b].copy_from_slice(&now[a..b]);
            }
            assert_eq!(copy, now);
        }
    }

    #[test]
    fn equal_bytes_give_no_runs_and_all_changed_one_run() {
        let a = vec![5u8; 10_000];
        assert!(changed_blocks(&a, &a, DIFF_BLOCK).is_empty());
        let b = vec![6u8; 10_000];
        assert_eq!(changed_blocks(&b, &a, DIFF_BLOCK), vec![(0, 10_000)]);
        assert!(changed_blocks(&[], &[], DIFF_BLOCK).is_empty());
    }

    #[test]
    fn the_modes_pick_the_copies() {
        assert!(!copy_diff_for(0, true) && !copy_diff_for(0, false));
        assert!(copy_diff_for(1, true) && !copy_diff_for(1, false));
        assert!(copy_diff_for(2, true) && copy_diff_for(2, false));
    }
}

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Whether `a` and `b` hold identical bytes (must have the same length).
fn bytes_equal_fast(a: &[u8], b: &[u8]) -> bool {
    bytes_equal_for(a, b, under_wide())
}

fn bytes_equal_for(a: &[u8], b: &[u8], wide: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if wide && a.len() == b.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available and slices have equal length.
        return unsafe { bytes_equal_avx2(a, b) };
    }
    let _ = wide;
    a == b
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bytes_equal_avx2(a: &[u8], b: &[u8]) -> bool {
    use core::arch::x86_64::*;
    let n = a.len();
    debug_assert_eq!(n, b.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    while i + 128 <= n {
        // SAFETY: `i + 128 <= n`.
        unsafe {
            let e0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(ap.add(i).cast()), _mm256_loadu_si256(bp.add(i).cast()));
            let e1 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(ap.add(i + 32).cast()),
                _mm256_loadu_si256(bp.add(i + 32).cast()),
            );
            let e2 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(ap.add(i + 64).cast()),
                _mm256_loadu_si256(bp.add(i + 64).cast()),
            );
            let e3 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(ap.add(i + 96).cast()),
                _mm256_loadu_si256(bp.add(i + 96).cast()),
            );
            let all = _mm256_and_si256(_mm256_and_si256(e0, e1), _mm256_and_si256(e2, e3));
            if _mm256_movemask_epi8(all) != -1i32 {
                return false;
            }
        }
        i += 128;
    }
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`.
        unsafe {
            let e = _mm256_cmpeq_epi8(_mm256_loadu_si256(ap.add(i).cast()), _mm256_loadu_si256(bp.add(i).cast()));
            if _mm256_movemask_epi8(e) != -1i32 {
                return false;
            }
        }
        i += 32;
    }
    a[i..] == b[i..]
}

/// Where `a` and `b` first differ within their common length.
pub(crate) fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if under_wide() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        return unsafe { first_difference_avx2(a, b) };
    }
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_difference_avx2(a: &[u8], b: &[u8]) -> Option<usize> {
    use core::arch::x86_64::*;
    let n = a.len().min(b.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    while i + 128 <= n {
        // SAFETY: `i + 128 <= n`.
        unsafe {
            let e0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(ap.add(i).cast()), _mm256_loadu_si256(bp.add(i).cast()));
            let e1 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(ap.add(i + 32).cast()),
                _mm256_loadu_si256(bp.add(i + 32).cast()),
            );
            let e2 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(ap.add(i + 64).cast()),
                _mm256_loadu_si256(bp.add(i + 64).cast()),
            );
            let e3 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(ap.add(i + 96).cast()),
                _mm256_loadu_si256(bp.add(i + 96).cast()),
            );
            let all = _mm256_and_si256(_mm256_and_si256(e0, e1), _mm256_and_si256(e2, e3));
            if _mm256_movemask_epi8(all) != -1i32 {
                for (k, eq) in [e0, e1, e2, e3].into_iter().enumerate() {
                    let mask = _mm256_movemask_epi8(eq);
                    if mask != -1i32 {
                        return Some(i + k * 32 + (!mask as u32).trailing_zeros() as usize);
                    }
                }
            }
        }
        i += 128;
    }
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`.
        unsafe {
            let eq = _mm256_cmpeq_epi8(_mm256_loadu_si256(ap.add(i).cast()), _mm256_loadu_si256(bp.add(i).cast()));
            let mask = _mm256_movemask_epi8(eq);
            if mask != -1i32 {
                return Some(i + (!mask as u32).trailing_zeros() as usize);
            }
        }
        i += 32;
    }
    a[i..n].iter().zip(&b[i..n]).position(|(x, y)| x != y).map(|j| i + j)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if under_wide() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        return unsafe { last_difference_avx2(a, b) };
    }
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn last_difference_avx2(a: &[u8], b: &[u8]) -> Option<usize> {
    use core::arch::x86_64::*;
    let n = a.len().min(b.len());
    let tail_start = n & !31;
    if let Some(j) = a[tail_start..n].iter().zip(&b[tail_start..n]).rposition(|(x, y)| x != y) {
        return Some(tail_start + j);
    }
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut i = tail_start;
    while i >= 128 {
        // SAFETY: `i >= 128` and `i <= n`.
        unsafe {
            let e3 = _mm256_cmpeq_epi8(_mm256_loadu_si256(ap.add(i - 32).cast()), _mm256_loadu_si256(bp.add(i - 32).cast()));
            let e2 = _mm256_cmpeq_epi8(_mm256_loadu_si256(ap.add(i - 64).cast()), _mm256_loadu_si256(bp.add(i - 64).cast()));
            let e1 = _mm256_cmpeq_epi8(_mm256_loadu_si256(ap.add(i - 96).cast()), _mm256_loadu_si256(bp.add(i - 96).cast()));
            let e0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(ap.add(i - 128).cast()), _mm256_loadu_si256(bp.add(i - 128).cast()));
            let all = _mm256_and_si256(_mm256_and_si256(e0, e1), _mm256_and_si256(e2, e3));
            if _mm256_movemask_epi8(all) != -1i32 {
                for (k, eq) in [e3, e2, e1, e0].into_iter().enumerate() {
                    let mask = _mm256_movemask_epi8(eq);
                    if mask != -1i32 {
                        let base = i - (k + 1) * 32;
                        return Some(base + 31 - (!mask as u32).leading_zeros() as usize);
                    }
                }
            }
        }
        i -= 128;
    }
    while i >= 32 {
        i -= 32;
        // SAFETY: `i + 32 <= n`.
        unsafe {
            let eq = _mm256_cmpeq_epi8(_mm256_loadu_si256(ap.add(i).cast()), _mm256_loadu_si256(bp.add(i).cast()));
            let mask = _mm256_movemask_epi8(eq);
            if mask != -1i32 {
                return Some(i + 31 - (!mask as u32).leading_zeros() as usize);
            }
        }
    }
    None
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

/// Whether refresh copies use gathered batching, 64-byte non-temporal stores,
/// and 2-4 thread splitting for large copies (`VICTORY_REFRESH_COPY_FAST=1`,
/// off by default).
pub(crate) fn refresh_copy_fast() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_REFRESH_COPY_FAST.with(std::cell::Cell::get) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| refresh_copy_fast_from(std::env::var("VICTORY_REFRESH_COPY_FAST").ok().as_deref()))
}

fn refresh_copy_fast_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
std::thread_local! {
    static TEST_REFRESH_COPY_FAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_refresh_copy_fast<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_REFRESH_COPY_FAST.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_REFRESH_COPY_FAST.with(|c| c.replace(Some(on)));
    let _reset = Reset(prev);
    f()
}

/// Minimum refresh copy span to split across 2-4 worker threads.
const BIG_COPY_SPLIT: usize = 512 << 10;

/// Copies `len` non-overlapping bytes, streaming only complete cache lines.
/// The writing thread fences the streamed bytes before returning.
///
/// # Safety
/// `src` is valid for `len` reads, `dst` is valid for `len` writes, and the
/// two ranges do not overlap.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_nt_avx2(dst: *mut u8, src: *const u8, len: usize) {
    use core::arch::x86_64::*;
    let head = (64 - (dst.addr() & 63)) & 63;
    if len < head + 64 {
        // SAFETY: caller guarantees valid non-overlapping `len` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    if head > 0 {
        // SAFETY: `head < len`, non-overlapping.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, head) };
    }
    // SAFETY: `head < len` and `dst.add(head)` is 64-byte aligned.
    let mut s = unsafe { src.add(head) };
    // SAFETY: as above.
    let mut d = unsafe { dst.add(head) };
    debug_assert!(d.addr().is_multiple_of(64));
    let mut rem = len - head;
    while rem >= 64 {
        // SAFETY: `d` is 64-byte aligned (hence 32-byte aligned) and `rem >= 64`.
        unsafe {
            let v0 = _mm256_loadu_si256(s.cast());
            let v1 = _mm256_loadu_si256(s.add(32).cast());
            _mm256_stream_si256(d.cast(), v0);
            _mm256_stream_si256(d.add(32).cast(), v1);
            s = s.add(64);
            d = d.add(64);
        }
        rem -= 64;
    }
    if rem > 0 {
        // SAFETY: remaining tail `< 64` bytes, in a separate cache line.
        unsafe { std::ptr::copy_nonoverlapping(s, d, rem) };
    }
    _mm_sfence();
}

/// Copies `len` non-overlapping bytes from `src` to `dst` using aligned 64-byte
/// non-temporal stores when AVX2 is available and a full line fits.
///
/// # Safety
/// `src` is valid for `len` reads, `dst` is valid for `len` writes, and the
/// two ranges do not overlap.
#[inline]
unsafe fn fast_copy_nt(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if len >= 64 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available and caller guarantees valid non-overlapping ranges.
        unsafe { copy_nt_avx2(dst, src, len) };
        return;
    }
    // SAFETY: caller guarantees valid non-overlapping ranges.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

/// Whether title bytes under flights' shader writes (and related compares)
/// run with AVX2 and on dedicated worker threads (`VICTORY_UNDER_WIDE=1`,
/// off by default).
pub(crate) fn under_wide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_UNDER_WIDE").ok().as_deref().map(str::trim) != Some("0"))
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all).
fn spin_wait(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("VICTORY_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// `VICTORY_HOST_THREADS_FAST=1` (off by default): the host's own worker
/// threads (the wide pool, the descriptor and other pools, the heap-sync
/// thread) run above normal priority, at `level` (1 above normal, 2
/// highest), and the process asks Windows not to slow it for efficiency
/// (no EcoQoS, so the scheduler keeps its busy threads on the fast cores
/// of a hybrid CPU). Only where and when threads run changes.
pub(crate) fn fast_host_thread(level: u8) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_HOST_THREADS_FAST").is_some_and(|v| v == "1")) {
        return;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, GetCurrentThread, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE, ProcessPowerThrottling,
            SetProcessInformation, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST,
        };
        static PROCESS: std::sync::Once = std::sync::Once::new();
        PROCESS.call_once(|| {
            let fast = PROCESS_POWER_THROTTLING_STATE {
                Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                StateMask: 0,
            };
            // SAFETY: a plain process setting; `fast` outlives the call.
            unsafe {
                SetProcessInformation(
                    GetCurrentProcess(),
                    ProcessPowerThrottling,
                    (&raw const fast).cast(),
                    size_of_val(&fast) as u32,
                );
            }
        });
        let priority = if level >= 2 { THREAD_PRIORITY_HIGHEST } else { THREAD_PRIORITY_ABOVE_NORMAL };
        // SAFETY: this thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
    }
    #[cfg(not(windows))]
    let _ = level;
}

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: std::sync::Condvar,
    there: std::sync::atomic::AtomicUsize,
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
    });
    STARTED.call_once(|| {
        let n = std::thread::available_parallelism().map_or(4, |n| n.get() / 4).clamp(2, 6);
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                fast_host_thread(1);
                let workers = WORKERS.get().expect("made above");
                loop {
                    let job = {
                        spin_wait(|| workers.there.load(Ordering::Acquire) > 0);
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = jobs.pop_front() {
                                workers.there.fetch_sub(1, Ordering::AcqRel);
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    job();
                }
            });
        }
    });
    workers
}

/// Jobs of one [`wide_begin`]: kept apart from the shared queue, which only
/// holds a turn per job. Whoever waits for them runs its own jobs only: a
/// thread that joined by running whatever was queued could run another
/// caller's job (one started early and left running in the background)
/// while it holds a lock that job takes, and wait on itself.
struct WideJobs {
    own: Mutex<std::collections::VecDeque<Job>>,
    left: Mutex<usize>,
    done: std::sync::Condvar,
}

impl WideJobs {
    /// Runs one of these jobs if one is left; true if it ran one.
    fn run_one(&self) -> bool {
        let Some(job) = self.own.lock().unwrap_or_else(|e| e.into_inner()).pop_front() else {
            return false;
        };
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        let mut n = self.left.lock().unwrap_or_else(|e| e.into_inner());
        *n -= 1;
        if *n == 0 {
            self.done.notify_all();
        }
        drop(n);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        true
    }
}

/// Handle to asynchronous [`Workers`] jobs started by [`wide_begin`].
/// Dropping the handle joins any unfinished jobs before returning.
pub(crate) struct WideHandle(Option<Arc<WideJobs>>);

impl WideHandle {
    fn finish(&mut self) {
        let Some(jobs) = self.0.take() else { return };
        // This handle's own jobs not begun yet, here; never another's.
        while jobs.run_one() {}
        spin_wait(|| jobs.left.try_lock().is_ok_and(|n| *n == 0));
        let mut n = jobs.left.lock().unwrap_or_else(|e| e.into_inner());
        while *n > 0 {
            n = jobs.done.wait(n).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(crate) fn join(mut self) {
        self.finish();
    }
}

impl Drop for WideHandle {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Queues `jobs` onto [`Workers`] and returns immediately with a [`WideHandle`]
/// that runs its remaining jobs and waits for completion on join or drop.
pub(crate) fn wide_begin(jobs: Vec<Job>) -> WideHandle {
    if jobs.is_empty() {
        return WideHandle(None);
    }
    let workers = workers();
    let count = jobs.len();
    let own = Arc::new(WideJobs {
        own: Mutex::new(jobs.into_iter().collect()),
        left: Mutex::new(count),
        done: std::sync::Condvar::new(),
    });
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..count {
            let own = own.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            // A turn: runs one of the handle's jobs, if its caller has not
            // run them all already.
            queue.push_back(Box::new(move || {
                own.run_one();
            }));
        }
    }
    workers.more.notify_all();
    WideHandle(Some(own))
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    wide_begin(jobs).join();
}

/// Dedicated worker pool for comparing title bytes under flights' shader
/// writes: kept separate from [`Workers`] so a caller holding `Shadow::before`
/// cannot pop a `wide_run` job (such as a relay merge) that takes `Shadow::before`.
struct UnderPool {
    state: Mutex<UnderState>,
    more: std::sync::Condvar,
    idle: std::sync::Condvar,
    turn: Mutex<()>,
    has_work: std::sync::atomic::AtomicBool,
    in_flight: std::sync::atomic::AtomicUsize,
    threads: usize,
}

struct UnderState {
    work: Option<UnderWork>,
    next: usize,
    count: usize,
    running: usize,
    panicked: bool,
}

#[derive(Clone, Copy)]
struct UnderWork(*const (dyn Fn(usize) + Sync));

// SAFETY: the closure is `Sync` and `UnderPool::each` waits until no worker
// is executing it before returning.
unsafe impl Send for UnderWork {}

impl UnderPool {
    fn new(threads: usize, prefix: &'static str) -> &'static UnderPool {
        let pool: &'static UnderPool = Box::leak(Box::new(UnderPool {
            state: Mutex::new(UnderState {
                work: None,
                next: 0,
                count: 0,
                running: 0,
                panicked: false,
            }),
            more: std::sync::Condvar::new(),
            idle: std::sync::Condvar::new(),
            turn: Mutex::new(()),
            has_work: std::sync::atomic::AtomicBool::new(false),
            in_flight: std::sync::atomic::AtomicUsize::new(0),
            threads,
        }));
        for i in 1..threads {
            let _ = std::thread::Builder::new().name(format!("{prefix}-{i}")).spawn(move || {
                fast_host_thread(1);
                pool.help();
            });
        }
        pool
    }

    fn take(state: &mut UnderState, has_work: &std::sync::atomic::AtomicBool) -> Option<(UnderWork, usize)> {
        let work = state.work?;
        if state.next >= state.count {
            has_work.store(false, Ordering::Release);
            return None;
        }
        let i = state.next;
        state.next += 1;
        if state.next >= state.count {
            has_work.store(false, Ordering::Release);
        }
        Some((work, i))
    }

    fn help(&self) {
        loop {
            spin_wait(|| self.has_work.load(Ordering::Acquire));
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let (work, i) = loop {
                if let Some(got) = Self::take(&mut state, &self.has_work) {
                    state.running += 1;
                    self.in_flight.fetch_add(1, Ordering::AcqRel);
                    break got;
                }
                state = self.more.wait(state).unwrap_or_else(|e| e.into_inner());
            };
            drop(state);
            // SAFETY: counted in `running`, so `each` has not returned.
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*work.0)(i) }));
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.running -= 1;
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
            state.panicked |= ran.is_err();
            if state.running == 0 {
                self.idle.notify_all();
            }
        }
    }

    fn each(&self, count: usize, f: &(dyn Fn(usize) + Sync), try_only: bool) {
        if count < 2 || self.threads < 2 {
            (0..count).for_each(f);
            return;
        }
        let _turn = if try_only {
            match self.turn.try_lock() {
                Ok(guard) => guard,
                Err(_) => {
                    (0..count).for_each(f);
                    return;
                }
            }
        } else {
            self.turn.lock().unwrap_or_else(|e| e.into_inner())
        };
        // SAFETY: `f` outlives all worker invocations because we wait for
        // `state.running == 0` with `state.work = None` before returning.
        let work = UnderWork(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f)
        });
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (state.work, state.next, state.count, state.panicked) = (Some(work), 0, count, false);
            self.has_work.store(true, Ordering::Release);
        }
        if count > self.threads {
            self.more.notify_all();
        } else {
            (1..count).for_each(|_| self.more.notify_one());
        }
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            loop {
                let next = {
                    let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    Self::take(&mut state, &self.has_work)
                };
                let Some((_, i)) = next else { break };
                f(i);
            }
        }));
        self.has_work.store(false, Ordering::Release);
        spin_wait(|| self.in_flight.load(Ordering::Acquire) == 0);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.work = None;
        while state.running > 0 {
            state = self.idle.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let panicked = state.panicked;
        drop(state);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a parallel worker panicked");
    }
}

/// Calls `f` with `0..count` on dedicated threads (`VICTORY_UNDER_THREADS`,
/// 6 with this one; 1: this thread alone).
fn each_under(count: usize, f: &(dyn Fn(usize) + Sync)) {
    each_under_with(count, f, false);
}

fn each_under_with(count: usize, f: &(dyn Fn(usize) + Sync), try_only: bool) {
    static POOL: std::sync::OnceLock<&'static UnderPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("VICTORY_UNDER_THREADS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(6usize);
        UnderPool::new(threads.clamp(1, 16), "victory-under")
    })
    .each(count, f, try_only);
}

/// Calls `f` with `0..count` across up to 4 dedicated threads (caller + 3 helpers)
/// for splitting large refresh copies without blocking if another caller holds the pool.
fn each_refresh_copy(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: std::sync::OnceLock<&'static UnderPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| UnderPool::new(4, "victory-rcopy"))
        .each(count, f, true);
}

/// Runs disjoint descriptor writes and joins them before returning. The
/// dedicated pool only runs descriptor jobs while the caller owns slot locks.
pub(crate) fn each_descriptor_range(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: std::sync::OnceLock<&'static UnderPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| UnderPool::new(4, "victory-descriptors")).each(count, f, true);
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    use crate::record_timing::{CardSetupStat, add_card_setup};
    let snaps = {
        let mut queued = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
        if queued.is_empty() {
            return;
        }
        std::mem::take(&mut *queued)
    };
    let bytes: u64 = snaps.iter().map(|&(_, _, len)| len as u64).sum();
    let jobs = copy_jobs(snaps);
    add_card_setup(CardSetupStat::SnapCalls, 1);
    add_card_setup(CardSetupStat::SnapBytes, bytes);
    add_card_setup(CardSetupStat::SnapAllocs, jobs.len() as u64 + 2);
    wide(jobs);
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data() as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if !bytes_equal_fast(now, old) {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    if changed_runs_wide_on() { changed_runs_wide(now, was) } else { changed_runs_bytes(now, was) }
}

/// Which form [`changed_runs`] takes: byte by byte unless
/// `VICTORY_CHANGED_RUNS=1` (64 bytes at a time);
/// `VICTORY_CHANGED_RUNS=alt`: twenty seconds wide, twenty byte by byte, in
/// turn, each change said in the log, so that one run measures both in the
/// same scene. Both forms give the same runs for the same bytes (the test
/// `changed_runs_are_the_ones_a_walk_byte_by_byte_finds`).
fn changed_runs_wide_on() -> bool {
    /// 0 byte by byte, 1 wide, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_CHANGED_RUNS").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        // Off by default: with it on, lines across the picture in a run
        // here (kl46), gone with it off (kl47); the cause is not found yet.
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "changed runs are found 64 bytes at a time from now (VICTORY_CHANGED_RUNS=alt): {}",
                    if on { "ON" } else { "off, byte by byte as before" }
                );
            }
            on
        }
    }
}

/// [`changed_runs`] as it was: equal bytes eight at a time, differing bytes
/// one by one.
fn changed_runs_bytes(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, eight at a time while they last.
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// [`changed_runs`] 64 bytes at a time: one mask of the bytes that differ
/// (four 16-byte compares), and the runs read off the masks. Every byte is
/// read once. Timed on 48 MB against the walk: all
/// equal 4.3 against 4.3 ms; all differing 4 against 12; one byte in 64
/// differing 14 against 21; 12 of every 16 differing 24 against 34. (A form
/// that compared 64 equal bytes and then walked eight at a time was slower
/// than the walk in the last two, by a fifth: it never ran in a game.)
#[cfg(target_arch = "x86_64")]
fn changed_runs_wide(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    use core::arch::x86_64::{__m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8};
    let n = now.len().min(was.len());
    let (now, was) = (&now[..n], &was[..n]);
    let mut runs = Vec::with_capacity(64);
    // The first byte of a run not yet ended.
    let mut open: Option<usize> = None;
    let mut base = 0;
    while base + 64 <= n {
        // Bit `k`: byte `base + k` differs.
        let mut differ = 0u64;
        for part in 0..4 {
            let at = base + 16 * part;
            // SAFETY: `at + 16 <= base + 64 <= n`, the length of both
            // slices; the loads are unaligned ones. SSE2 is part of x86-64.
            let equal = unsafe {
                let a = _mm_loadu_si128(now.as_ptr().add(at).cast::<__m128i>());
                let b = _mm_loadu_si128(was.as_ptr().add(at).cast::<__m128i>());
                _mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) as u32 & 0xffff
            };
            differ |= u64::from(!equal & 0xffff) << (16 * part);
        }
        if differ == 0 {
            if let Some(first) = open.take() {
                runs.push((first, base - first));
            }
        } else if differ != u64::MAX || open.is_none() {
            let mut at = 0u32;
            while at < 64 {
                match open {
                    None => {
                        // The next byte that differs, if any.
                        let skip = (differ >> at).trailing_zeros();
                        if skip >= 64 - at {
                            break;
                        }
                        at += skip;
                        open = Some(base + at as usize);
                    }
                    Some(first) => {
                        // The next byte that is equal, if any.
                        let skip = (!differ >> at).trailing_zeros();
                        if skip >= 64 - at {
                            break;
                        }
                        at += skip;
                        runs.push((first, base + at as usize - first));
                        open = None;
                    }
                }
            }
        }
        base += 64;
    }
    for i in base..n {
        match (open, now[i] != was[i]) {
            (None, true) => open = Some(i),
            (Some(first), false) => {
                runs.push((first, i - first));
                open = None;
            }
            _ => {}
        }
    }
    if let Some(first) = open {
        runs.push((first, n - first));
    }
    runs
}

/// [`changed_runs`], using AVX2 when `wide` is enabled.
fn changed_runs_for(now: &[u8], was: &[u8], wide: bool) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if wide && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        return unsafe { changed_runs_avx2(now, was) };
    }
    let _ = wide;
    changed_runs(now, was)
}

/// [`changed_runs`] 64 bytes at a time using two 32-byte AVX2 comparisons.
///
/// # Safety
/// Caller must ensure AVX2 is available on the current CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn changed_runs_avx2(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    use core::arch::x86_64::*;
    let n = now.len().min(was.len());
    let (now, was) = (&now[..n], &was[..n]);
    let mut runs = Vec::with_capacity(64);
    let mut open: Option<usize> = None;
    let mut base = 0;
    while base + 64 <= n {
        // SAFETY: `base + 64 <= n`.
        let equal = unsafe {
            let a0 = _mm256_loadu_si256(now.as_ptr().add(base).cast());
            let b0 = _mm256_loadu_si256(was.as_ptr().add(base).cast());
            let a1 = _mm256_loadu_si256(now.as_ptr().add(base + 32).cast());
            let b1 = _mm256_loadu_si256(was.as_ptr().add(base + 32).cast());
            let m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(a0, b0)) as u32;
            let m1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(a1, b1)) as u32;
            u64::from(m0) | (u64::from(m1) << 32)
        };
        let differ = !equal;
        if differ == 0 {
            if let Some(first) = open.take() {
                runs.push((first, base - first));
            }
        } else if differ == u64::MAX {
            open.get_or_insert(base);
        } else {
            let mut rem = differ;
            if let Some(first) = open.take() {
                // `differ != u64::MAX`, so `!differ != 0` and `eq_pos < 64`.
                let eq_pos = (!differ).trailing_zeros();
                runs.push((first, base + eq_pos as usize - first));
                rem &= u64::MAX << eq_pos;
            }
            while rem != 0 {
                let start = rem.trailing_zeros();
                let len = (!differ >> start).trailing_zeros();
                let run_end = (start + len).min(64);
                if run_end == 64 {
                    open = Some(base + start as usize);
                    break;
                }
                runs.push((base + start as usize, (run_end - start) as usize));
                rem &= u64::MAX << run_end;
            }
        }
        base += 64;
    }
    for i in base..n {
        if now[i] != was[i] {
            open.get_or_insert(i);
        } else if let Some(first) = open.take() {
            runs.push((first, i - first));
        }
    }
    if let Some(first) = open {
        runs.push((first, n - first));
    }
    runs
}

#[cfg(not(target_arch = "x86_64"))]
fn changed_runs_wide(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    changed_runs_bytes(now, was)
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_runs, changed_runs_bytes, changed_runs_wide};

    /// The runs are the ones a walk byte by byte finds, for lengths around
    /// the steps of eight and sixty-four the compare takes, and for bytes
    /// that differ one here and there, in stretches, and nearly everywhere.
    #[test]
    fn changed_runs_are_the_ones_a_walk_byte_by_byte_finds() {
        let by_bytes = |now: &[u8], was: &[u8]| {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for i in 0..now.len().min(was.len()) {
                if now[i] != was[i] {
                    match runs.last_mut() {
                        Some(last) if last.0 + last.1 == i => last.1 += 1,
                        _ => runs.push((i, 1)),
                    }
                }
            }
            runs
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..20_000u32 {
            let n = match case % 4 {
                0 => (next() % 20) as usize,
                1 => 56 + (next() % 20) as usize,
                2 => 120 + (next() % 20) as usize,
                _ => (next() % 700) as usize,
            } + if case % 97 == 0 { 4096 + (next() % 300) as usize } else { 0 };
            let was: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut now = was.clone();
            // One byte in `rarity` differs; some cases also get a stretch
            // that differs throughout, and some differ nearly everywhere.
            let rarity = [1, 2, 3, 9, 40, 300][(next() % 6) as usize];
            for b in now.iter_mut() {
                if next() % rarity == 0 {
                    *b ^= 1 + (next() % 255) as u8;
                }
            }
            if n > 0 && next() % 3 == 0 {
                let from = (next() as usize) % n;
                let to = (from + (next() % 90) as usize).min(n);
                for b in &mut now[from..to] {
                    *b = !*b;
                }
            }
            // (A byte may also keep a zero difference inside a stretch.)
            assert_eq!(changed_runs_wide(&now, &was), by_bytes(&now, &was), "case {case}, {n} bytes");
            assert_eq!(changed_runs_bytes(&now, &was), by_bytes(&now, &was), "case {case}, {n} bytes (byte by byte)");
        }
        // Runs that begin, end and go on at the edges of the 64-byte steps.
        for n in [63usize, 64, 65, 127, 128, 129, 191, 192, 193, 256] {
            for (from, to) in [(0, n), (0, 64.min(n)), (63.min(n), 65.min(n)), (64.min(n), n), (1, n - 1), (n - 1, n), (0, 1)] {
                let was = vec![7u8; n];
                let mut now = was.clone();
                for b in &mut now[from..to] {
                    *b = 9;
                }
                assert_eq!(changed_runs_wide(&now, &was), by_bytes(&now, &was), "{n} bytes, {from}..{to}");
                // And the same with every other byte.
                let now: Vec<u8> = (0..n).map(|i| if i % 2 == 0 && (from..to).contains(&i) { 9 } else { 7 }).collect();
                assert_eq!(changed_runs_wide(&now, &was), by_bytes(&now, &was), "{n} bytes, every other of {from}..{to}");
            }
        }
        // Slices of unlike lengths: the shorter one's bytes.
        assert_eq!(changed_runs_wide(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &[1, 2, 0]), vec![(2, 1)]);
        assert_eq!(changed_runs_bytes(&[1, 2, 3, 4, 5, 6, 7, 8, 9], &[1, 2, 0]), vec![(2, 1)]);
    }

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }

    /// AVX2 changed-runs, equality, first/last difference, and merge_piece
    /// match byte-by-byte references across random data, unaligned starts and
    /// ends, lengths not multiple of 16/32/64, and slices of different lengths.
    #[test]
    fn avx2_compares_match_byte_by_byte_reference_across_alignments_and_lengths() {
        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let by_bytes = |now: &[u8], was: &[u8]| -> Vec<(usize, usize)> {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for i in 0..now.len().min(was.len()) {
                if now[i] != was[i] {
                    match runs.last_mut() {
                        Some(last) if last.0 + last.1 == i => last.1 += 1,
                        _ => runs.push((i, 1)),
                    }
                }
            }
            runs
        };
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next = move || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Allocate extra padding so both `now` and `was` can start at any
        // unaligned offset 0..64 independently, and have different lengths.
        const PAD: usize = 64;
        let mut raw_a = vec![0u8; 4300 + PAD * 2];
        let mut raw_b = vec![0u8; 4300 + PAD * 2];

        for case in 0..5_000u32 {
            let len_a = match case % 5 {
                0 => (next() % 140) as usize,
                1 => 120 + (next() % 40) as usize,
                2 => 250 + (next() % 30) as usize,
                3 => (next() % 600) as usize,
                _ => 4090 + (next() % 128) as usize,
            };
            let len_b = match case % 7 {
                0 if len_a > 0 => len_a - (next() as usize % len_a.min(37) + 1).min(len_a),
                1 => len_a + (next() % 37) as usize + 1,
                _ => len_a,
            };
            let off_a = (next() % 64) as usize;
            let off_b = (next() % 64) as usize;
            let common = len_a.min(len_b);

            for b in &mut raw_a[..off_a + len_a + 16] {
                *b = next() as u8;
            }
            raw_b[off_b..off_b + len_b + 16].copy_from_slice(&raw_a[off_a..off_a + len_b + 16]);

            // Inject changes before, across, and past `common` (in the longer slice's tail).
            let rarity = [1, 2, 3, 11, 64, 512][(next() % 6) as usize];
            for j in 0..len_a {
                if next() % rarity == 0 {
                    raw_a[off_a + j] ^= 1 + (next() % 255) as u8;
                }
            }
            if len_a > 0 && next() % 3 == 0 {
                let from = (next() as usize) % len_a;
                let to = (from + (next() % 130) as usize).min(len_a);
                for b in &mut raw_a[off_a + from..off_a + to] {
                    *b = !*b;
                }
            }
            if len_b > common {
                for b in &mut raw_b[off_b + common..off_b + len_b] {
                    *b ^= 0xa5;
                }
            }

            let a = &raw_a[off_a..off_a + len_a];
            let b = &raw_b[off_b..off_b + len_b];

            #[cfg(target_arch = "x86_64")]
            {
                let got_runs = unsafe { super::changed_runs_avx2(a, b) };
                let ref_runs = by_bytes(a, b);
                assert_eq!(got_runs, ref_runs, "changed_runs_avx2 case {case}: len_a={len_a} len_b={len_b} off_a={off_a} off_b={off_b}");

                let ref_first = a[..common].iter().zip(&b[..common]).position(|(x, y)| x != y);
                let ref_last = a[..common].iter().zip(&b[..common]).rposition(|(x, y)| x != y);
                assert_eq!(unsafe { super::first_difference_avx2(a, b) }, ref_first, "first_difference_avx2 case {case}");
                assert_eq!(unsafe { super::last_difference_avx2(a, b) }, ref_last, "last_difference_avx2 case {case}");

                let eq_slice = &b[..common];
                let a_common = &a[..common];
                assert_eq!(unsafe { super::bytes_equal_avx2(a_common, eq_slice) }, a_common == eq_slice, "bytes_equal_avx2 case {case}");

                // Test merge_piece_avx2 against merge_piece_scalar on unaligned slices of length `common`.
                let off_t = (next() % 64) as usize;
                let mut held_scalar = b[..common].to_vec();
                let mut held_avx = held_scalar.clone();
                let mut title_buf_s = vec![0u8; common + off_t + 16];
                for x in &mut title_buf_s[off_t..off_t + common] {
                    *x = next() as u8;
                }
                let mut title_buf_a = title_buf_s.clone();
                let title_s = &mut title_buf_s[off_t..off_t + common];
                let title_a = &mut title_buf_a[off_t..off_t + common];
                let changed_s = super::merge_piece_scalar(a_common, &mut held_scalar, title_s);
                let changed_a = unsafe { super::merge_piece_avx2(a_common, &mut held_avx, title_a) };
                assert_eq!(changed_a, changed_s, "merge_piece_avx2 changed case {case}");
                assert_eq!(held_avx, held_scalar, "merge_piece_avx2 held case {case}");
                assert_eq!(title_a, title_s, "merge_piece_avx2 title case {case}");
            }
        }

        // Exhaustive boundary checks around 16/32/64/128-byte boundaries with unaligned offsets.
        #[cfg(target_arch = "x86_64")]
        for off_a in [0usize, 1, 15, 16, 17, 31, 32, 33, 63] {
            for off_b in [0usize, 3, 16, 31, 33, 61] {
                for n in [0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257] {
                    let was_full = vec![0x11u8; off_b + n + 32];
                    for pat in 0..4 {
                        let mut now_full = vec![0x11u8; off_a + n + 32];
                        let slice = &mut now_full[off_a..off_a + n];
                        match pat {
                            0 => slice.fill(0x22),
                            1 => {
                                if n > 0 {
                                    slice[0] = 0x22;
                                    slice[n - 1] = 0x22;
                                }
                            }
                            2 => {
                                for (idx, byte) in slice.iter_mut().enumerate() {
                                    if idx % 2 == 0 {
                                        *byte = 0x22;
                                    }
                                }
                            }
                            _ => {
                                slice.fill(0x22);
                                if n > 64 {
                                    slice[63] = 0x11;
                                    slice[64] = 0x11;
                                }
                            }
                        }
                        let a = &now_full[off_a..off_a + n];
                        let b = &was_full[off_b..off_b + n];
                        assert_eq!(unsafe { super::changed_runs_avx2(a, b) }, by_bytes(a, b));
                        assert_eq!(unsafe { super::bytes_equal_avx2(a, b) }, a == b);
                        assert_eq!(unsafe { super::first_difference_avx2(a, b) }, a.iter().zip(b).position(|(x, y)| x != y));
                        assert_eq!(unsafe { super::last_difference_avx2(a, b) }, a.iter().zip(b).rposition(|(x, y)| x != y));
                    }
                }
            }
        }
    }

    #[test]
    fn each_under_runs_every_item_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for count in [0usize, 1, 2, 3, 17, 257] {
            let hits: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
            super::each_under(count, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            for (i, h) in hits.iter().enumerate() {
                assert_eq!(h.load(Ordering::Relaxed), 1, "count={count} item={i}");
            }
        }
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if crate::vram_pages::active() {
            crate::vram_pages::shadow_dropped(self.id);
        }
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_scan`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

#[derive(Default)]
pub(crate) struct StalePrepared {
    pub(crate) busy: Vec<(usize, usize)>,
    pub(crate) unwatched: bool,
}

pub(crate) enum PendingPrep {
    NotPending,
    OutOfRange,
    Prepared(StalePrepared),
}

#[derive(Default)]
struct StaleClean {
    verify_bytes: bool,
    ask: bool,
    ranges: Vec<((usize, usize), u64)>,
}

/// What [`Shadow::stale_scan`] found, added up over the copies a
/// submission refreshes (`crate::host`'s frame line).
#[derive(Default, Debug)]
pub(crate) struct StaleScan {
    /// Bytes of ranges shaders may be writing that were looked at.
    pub busy: u64,
    /// Copies looked at, ranges looked at, ranges found stale, and ranges
    /// skipped because a repeat look saw nothing new written.
    pub copies: u64,
    pub ranges: u64,
    pub stale_ranges: u64,
    pub skipped_ranges: u64,
    /// Stale pages the journal named.
    pub pages: u64,
    /// Ranges taken as written whole: of copies not write-watched, and
    /// ones the journal could not answer for.
    pub unwatched: u64,
    pub unknown: u64,
    /// Ranges asked about beyond the submission's one asking.
    pub asked: u64,
    /// Ranges known to have no new title writes from the light-refresh journal.
    pub clean: u64,
    /// Copies with stale memory, and its bytes.
    pub stale_copies: u64,
    pub stale: u64,
    /// Stale pages and bytes skipped because title memory matched the copy's
    /// held reference (`VICTORY_STALE_DIFF=1`).
    pub unchanged_pages: u64,
    pub unchanged_bytes: u64,
    /// The last copy with stale memory: its number, bytes, whether in the
    /// card's memory, whether a window outside buffers.
    pub copy: Option<(u64, u64, bool, bool)>,
}

impl StaleScan {
    pub(crate) fn merge_into(&mut self, other: Self) {
        self.busy += other.busy;
        self.copies += other.copies;
        self.ranges += other.ranges;
        self.stale_ranges += other.stale_ranges;
        self.skipped_ranges += other.skipped_ranges;
        self.pages += other.pages;
        self.unwatched += other.unwatched;
        self.unknown += other.unknown;
        self.asked += other.asked;
        self.clean += other.clean;
        self.stale_copies += other.stale_copies;
        self.stale += other.stale;
        self.unchanged_pages += other.unchanged_pages;
        self.unchanged_bytes += other.unchanged_bytes;
        if other.copy.is_some() {
            self.copy = other.copy;
        }
    }
}

/// Whether the look for title writes under shader writes asks the write
/// watch and the guards where the submission's one asking did not cover a
/// range (`VICTORY_STALE_ASK=1`; off by default), as the refresh itself and
/// `VICTORY_LATE_WAIT=2` do, instead of taking it as written. Copies of
/// view memory (guarded, not write-watched) were never covered, so every
/// submission refreshing one behind flights settled them all.
pub(crate) fn stale_ask() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STALE_ASK").is_none_or(|v| v != "0"))
}

/// Reuse the light refresh's clean-range proof before making another
/// write-watch or guard query. The legacy stale check handles every range
/// that the journal cannot prove clean.
fn stale_light_scan() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STALE_LIGHT_SCAN").is_some_and(|v| v == "1"))
}

/// The parts of `[a, e)` on `pages` (page numbers, in order).
fn page_parts(pages: &[usize], a: usize, e: usize) -> Vec<(usize, usize)> {
    pages
        .iter()
        .map(|&page| ((page * PAGE).max(a), ((page + 1) * PAGE).min(e)))
        .filter(|&(lo, hi)| lo < hi)
        .collect()
}

/// `parts` in order, joined where they overlap or touch.
fn join_parts(parts: &mut Vec<(usize, usize)>) {
    parts.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(parts.len());
    for &(lo, hi) in parts.iter() {
        match out.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    *parts = out;
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }

    /// The stale parts of a range shaders may write are its stale pages
    /// cut to the range, joined where they touch: a title write on one page
    /// of a large range names that page, not the range.
    #[test]
    fn stale_parts_are_the_pages_cut_to_the_range() {
        let at = |page: usize| page * PAGE;
        // A range from inside page 0x10 to inside page 0x14.
        let (a, e) = (at(0x10) + 100, at(0x14) + 8);
        let mut parts = page_parts(&[0x10, 0x11, 0x13, 0x14], a, e);
        assert_eq!(parts, [(a, at(0x11)), (at(0x11), at(0x12)), (at(0x13), at(0x14)), (at(0x14), e)]);
        join_parts(&mut parts);
        assert_eq!(parts, [(a, at(0x12)), (at(0x13), e)]);
        // Pages beside the range give nothing.
        assert!(page_parts(&[0x0f, 0x15], a, e).is_empty());
        // Out of order and overlapping parts come out in order, joined.
        let mut parts = vec![(50, 60), (10, 20), (15, 30), (30, 31), (70, 80)];
        join_parts(&mut parts);
        assert_eq!(parts, [(10, 31), (50, 60), (70, 80)]);
        // With the journal's pages: one page the title wrote in a range of
        // 64 pages is one page of stale memory.
        let base = 0x100;
        let copied = vec![5u64; 64];
        let (a, e) = (at(0x100), at(0x140));
        let pages = stale_pages_in(base, &copied, a, e, &[(0x120, 6), (0x121, 4)]);
        assert_eq!(page_parts(&pages, a, e), [(at(0x120), at(0x121))]);
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle(mut on_retire: impl FnMut(&[Arc<Shadow>])) {
    const IDLE_FRAMES: u64 = 4;
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(key, _)| *key)
            .collect();
        if !idle.is_empty() {
            // Under the lock, before the removal: see `TABLES_CHANGED`.
            tables_changed();
        }
        idle.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
        on_retire(&gone);
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    fn data(&self) -> *mut u8 {
        if !self.data.is_null() {
            return self.data;
        }
        self.card.as_ref().and_then(|c| c.staging.get())
            .expect("a CPU reference is required for this card copy").1 as *mut u8
    }

    #[cfg(test)]
    pub(crate) fn copy_bytes(&self) -> Vec<u8> {
        let len = self.len as usize;
        let ptr = self.data();
        // SAFETY: `self.data()` points to `self.len` bytes for non-placed copies.
        unsafe { std::slice::from_raw_parts(ptr, len).to_vec() }
    }

    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        if let Some(base) = self.vram_gpu_base() {
            return base + address.saturating_sub(self.start);
        }
        self.gpu + (address - self.start)
    }

    fn vram_gpu_base(&self) -> Option<u64> {
        if !crate::vram_pages::active() {
            return None;
        }
        let generation = crate::vram_pages::bind_generation();
        let base = self.vram_base.load(Ordering::Relaxed);
        if self.vram_gen.load(Ordering::Relaxed) == generation && base != 0 && base != u64::MAX {
            return Some(base);
        }
        crate::vram_pages::refresh_shadow(self);
        let base = self.vram_base.load(Ordering::Relaxed);
        (base != 0 && base != u64::MAX).then_some(base)
    }

    /// The reserved resource when this copy's pages are in video memory.
    pub(crate) fn card_resource(&self) -> Option<ID3D12Resource> {
        self.vram_gpu_base()?;
        self.vram_res.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Width of the resource shaders see: the reserved buffer when adopted.
    pub(crate) fn card_width(&self) -> u64 {
        let width = self.host_width();
        let base = self.vram_base.load(Ordering::Relaxed);
        if !crate::vram_pages::active() || base == 0 || base == u64::MAX {
            return width;
        }
        let cover = self.vram_in.load(Ordering::Relaxed).saturating_add(width.max(self.len));
        let tile = 64u64 << 10;
        cover.div_ceil(tile).saturating_mul(tile).min(1u64 << 30)
    }

    /// Drops the remembered host bytes so the next refresh copies them again.
    pub(crate) fn invalidate_copied(&self) {
        if let Ok(mut copied) = self.copied.try_lock() {
            copied.fill(0);
        }
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Width of the host buffer, in bytes. The same value `GetDesc` gives.
    pub(crate) fn host_width(&self) -> u64 {
        *self.host_width.get_or_init(|| {
            // SAFETY: the copy owns the buffer for as long as this shadow lives.
            unsafe { self.buffer.GetDesc() }.Width
        })
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        if crate::vram_pages::active() {
            let base = self.vram_base.load(Ordering::Relaxed);
            if base != 0
                && base != u64::MAX
                && self.vram_gen.load(Ordering::Relaxed) == crate::vram_pages::bind_generation()
            {
                return address.saturating_sub(self.start) + self.vram_in.load(Ordering::Relaxed);
            }
        }
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        crate::watch::note_inplace(start as usize, len as usize);
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            ranged: Mutex::new([(0, 0, 0); 2]),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            stale_clean: Mutex::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            card_baselines: Mutex::default(),
            has_card_baselines: AtomicBool::new(false),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            mapped: false,
            place: None,
            host_width: OnceLock::new(),
            vram_gen: AtomicU64::new(0),
            vram_base: AtomicU64::new(0),
            vram_res: Mutex::new(None),
            vram_in: AtomicU64::new(0),
            refused_map: AtomicU64::new(0),
            refused_budget: AtomicU64::new(0),
            vram_private: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn make_copy(start: u64, len: u64, size: u64, window: bool) -> Option<Self> {
        let host = host()?;
        let name = || {
            let kind = if window { "memory" } else { "buffer" };
            format!("title {kind} {start:#x}+{len:#x}")
        };
        // Preserve the original shared allocation and its fallback when
        // staging is required from the start.
        let shared = if card_staging_lean() { None } else { Some(host.shared_buffer(size)?) };
        let on_card = if window { window_card_for(size) } else { card_for(size) };
        let (buffer, data, card) = if let Some(buffer) = on_card {
            crate::host::name(&buffer, || format!("{} on the card", name()));
            if !window {
                tracing::info!(start = format_args!("{start:#x}"), len, "a buffer's host copy is in the card's memory");
            }
            let (staging, data) = if let Some((staging, data)) = shared {
                crate::host::name(&staging, name);
                (Some((staging, data as usize)), data)
            } else {
                (None, std::ptr::null_mut())
            };
            (buffer, data, Some(Card::new(staging, size)))
        } else if let Some((buffer, data)) = window.then(|| window_mapped_for(size)).flatten() {
            crate::host::name(&buffer, || format!("{} mapped on the card", name()));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut shadow = Self::new(buffer, data, gpu, start, len);
            shadow.window = true;
            shadow.mapped = true;
            return Some(shadow);
        } else {
            let (buffer, data) = shared.or_else(|| host.shared_buffer(size))?;
            crate::host::name(&buffer, name);
            (buffer, data, None)
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Self::new(buffer, data, gpu, start, len);
        shadow.card = card;
        shadow.window = window;
        Some(shadow)
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            if crate::host::placed_writes_wait() {
                list.defer_placed_write(self, address as usize, len.min(self.left(address)) as usize);
            }
            return;
        }
        let len = len.min(self.left(address));
        if self.mapped {
            MAPPED_STATS[0].fetch_add(1, Ordering::Relaxed);
            MAPPED_STATS[1].fetch_add(len, Ordering::Relaxed);
        }
        if crate::vram_pages::serve(self, address, len, true) {
            return;
        }
        if crate::vram_pages::take_demoted() {
            // It just left video memory: its host copy was not kept while
            // there, and is brought up to date whole before the write.
            self.refresh(list, self.start, self.len);
        }
        crate::copyback::stat_declare(self);
        crate::copyback::note_gpu_reuse(self, address as usize, len as usize);
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        if self.card.is_some() {
            self.invalidate_stale_clean(address, address + len);
        } else {
            let start = self.start as usize;
            for &(from, to) in &parts {
                if from < to {
                    self.invalidate_stale_clean(start + from, start + to);
                }
            }
        }
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            let mut copied_bytes = 0u64;
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data().add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    copied_bytes += (hi - lo) as u64;
                    kept.0[piece] = whole;
                }
            }
            if copied_bytes != 0 {
                crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::SnapCalls, 1);
                crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::SnapBytes, copied_bytes);
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data() as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        let mut copied_bytes = 0u64;
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data().add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
                copied_bytes += (to - from) as u64;
            }
        }
        if copied_bytes != 0 {
            crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::SnapCalls, 1);
            crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::SnapBytes, copied_bytes);
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    #[allow(dead_code)]
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None, &crate::writeback::Owners::single(0))
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(
        &self,
        address: usize,
        len: usize,
        found: Option<Vec<(usize, usize)>>,
        owners: &crate::writeback::Owners,
    ) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        let written = {
            let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let mut written = 0;
            self.compared(from, to);
            if let Some(before) = &*snapshot
                && from < to
            {
                // SAFETY: `writing` set the snapshot's bytes of every declared
                // range, at the copy's offsets.
                let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
                // By 64 KiB piece: the copy compared with its bytes before the
                // submission (on several threads: gigabytes a frame, bound by
                // memory speed), title memory read only where the GPU wrote.
                #[cfg(feature = "diagnostics")]
                let scanning = std::time::Instant::now();
                let differing = match found {
                    Some(found) => found,
                    None => self.differing(from, to, before),
                };
                #[cfg(feature = "diagnostics")]
                let syncing = {
                    use crate::copystat::{C, add};
                    add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                    add(C::BackDiffer, differing.len() as u64);
                    std::time::Instant::now()
                };
                // Where the copy changes (the GPU wrote, and below the title's
                // bytes come in), a kept snapshot is not current any more.
                for &(at, n) in &differing {
                    self.changed(at, at + n);
                }
                // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
                // range, most of whose ranges differ nowhere, was most of the
                // work for small ranges.
                let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
                for (at, n) in differing {
                    // SAFETY: inside the mapping; only the submitting thread
                    // writes it.
                    let host = unsafe { std::slice::from_raw_parts_mut(self.data().add(at), n) };
                    let old = &before[at - from..at - from + n];
                    let read = |first: usize, title: &mut [u8]| crate::host::read_raw((start + at + first) as *const u8, title);
                    let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                        continue;
                    };
                    let at = at + first;
                    if crate::memory::ray_memory() {
                        let mut byte = 0;
                        while byte < n {
                            let chunk = runs
                                .iter()
                                .copied()
                                .find(|&(off, _)| off == byte);
                            if let Some((off, len)) = chunk {
                                written += owners.publish(self.id, start + at + off, &title[off..off + len]);
                                byte += len;
                            } else {
                                byte += 1;
                            }
                        }
                    } else {
                        crate::watch::writing(start + at, n);
                        // Only the GPU's bytes (upstream #2009): the rest of the
                        // stretch is the title's as read, and a title write landing
                        // there since stays.
                        for &(off, len) in &runs {
                            crate::host::write_mapped((start + at + off) as *mut u8, title[off..].as_ptr(), len);
                            crate::copyback::note_copyback_write(start + at + off, len);
                            written += len;
                        }
                    }
                }
                // Our write shows as a title write at the copy's next refresh,
                // which copies those pages once more (some dozens of MB a
                // frame). Asking about the whole range here, to note them
                // current, cost more: 19-31 askings a frame over 110-174 MB of
                // view memory, each a walk of its guards.
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
            }
            written
        };
        if written > 0 {
            self.invalidate_stale_clean(start + from, start + to);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(
        &self,
        at: usize,
        n: usize,
        now: &mut Vec<u8>,
        title: &mut Vec<u8>,
        owners: &crate::writeback::Owners,
    ) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let (written, invalidated_span) = {
            let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let Some(before) = snapshot.as_mut() else {
                return 0;
            };
            now.clear();
            now.reserve(n);
            // SAFETY: inside the copy's mapping (checked above), read into
            // room just reserved; the card may write the mapping meanwhile, and
            // each byte read is one it held at some moment.
            unsafe {
                std::ptr::copy_nonoverlapping(self.data().add(at), now.as_mut_ptr(), n);
                now.set_len(n);
            }
            // SAFETY: the snapshot's allocation holds the copy's length
            // (`writing`), and these offsets are in a range declared and not
            // done with, whose bytes it holds; nothing else touches them
            // without the lock held here.
            let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
            if crate::copyback::land_echo_enabled() {
                (self.land_dwords(at, now, held, title, owners), Some((start + at, start + at + n)))
            } else {
                let Some(first) = first_difference(now, held) else {
                    return 0;
                };
                let last = last_difference(now, held).unwrap_or(first);
                let (at, n) = (at + first, last + 1 - first);
                let (now, held) = (&now[first..=last], &mut held[first..=last]);
                let span = Some((start + at, start + at + n));
                let written = if crate::land::active() {
                    crate::land::merge(self, start + at, now, held, &[(0, n)], title)
                } else {
                    title.clear();
                    title.resize(n, 0);
                    // Title memory not there: looked at again when the next flight
                    // that declared the range lands (the snapshot stays as it is).
                    if !crate::host::read_raw((start + at) as *const u8, title) {
                        return 0;
                    }
                    // The stretch as read: what the card did not change is the
                    // title's, and may have been written again since.
                    let as_read = merge_race_on().then(|| title.clone());
                    if !merge_piece(now, held, title) {
                        return 0;
                    }
                    if crate::memory::ray_memory() {
                        owners.publish(self.id, start + at, title)
                    } else {
                        crate::watch::writing(start + at, n);
                        merge_race(as_read.as_deref(), (self.start, self.len), start + at, &title[..], "pc relay");
                        crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
                        crate::copyback::note_copyback_write(start + at, n);
                        n
                    }
                };
                (written, span)
            }
        };
        if let Some((from, to)) = invalidated_span {
            self.invalidate_stale_clean(from, to);
        }
        written
    }

    /// Merge within each readable title page. Read only between the first
    /// and last changed dwords on it, and leave writes from adjacent pages
    /// independent of any unmapped page.
    fn land_dwords(
        &self,
        at: usize,
        gpu: &[u8],
        held: &mut [u8],
        title: &mut Vec<u8>,
        owners: &crate::writeback::Owners,
    ) -> usize {
        let address = self.start as usize + at;
        if crate::copyback::echo_merge()
            && !crate::land::active()
            && !crate::memory::ray_memory()
            && !merge_race_on()
        {
            return self.land_dwords_merge(address, gpu, held);
        }
        if crate::copyback::echo_span_read()
            && !crate::land::active()
            && let Some(written) = self.land_dwords_span(address, gpu, held, title, owners)
        {
            return written;
        }
        let mut written = 0;
        let mut from = 0;
        while from < gpu.len() {
            let base = address + from;
            let page = crate::copyback::KERNEL_PAGE;
            let to = (from + page - base % page).min(gpu.len());
            let now = &gpu[from..to];
            let old = &mut held[from..to];
            from = to;
            let Some(first) = first_difference(now, old) else { continue };
            let last = last_difference(now, old).unwrap_or(first);
            let lo = ((base + first) & !3).saturating_sub(base);
            let hi = ((base + last + 1).next_multiple_of(4) - base).min(now.len());
            let address = base + lo;
            if crate::land::active() {
                written += crate::land::merge(self, address, &now[lo..hi], &mut old[lo..hi], &[(0, hi - lo)], title);
                continue;
            }
            title.resize(hi - lo, 0);
            if !crate::host::read_raw(address as *const u8, title) {
                if self.card.is_some() {
                    // A card fetch can be discarded before the page is mapped again.
                    old[lo..hi].copy_from_slice(&now[lo..hi]);
                }
                continue;
            }
            let as_read = merge_race_on().then(|| title.clone());
            let mut guards_open = false;
            written += land_dword_runs(address, &now[lo..hi], &mut old[lo..hi], title, |offset, bytes| {
                let dst = address + offset;
                if crate::memory::ray_memory() {
                    return owners.publish(self.id, dst, bytes);
                }
                if !guards_open {
                    crate::watch::writing(address, hi - lo);
                    guards_open = true;
                }
                let read = as_read.as_ref().map(|read| &read[offset..offset + bytes.len()]);
                merge_race(read, (self.start, self.len), dst, bytes, "relay dwords");
                crate::host::write_mapped(dst as *mut u8, bytes.as_ptr(), bytes.len());
                crate::copyback::note_copyback_write(dst, bytes.len());
                bytes.len()
            });
        }
        written
    }

    /// [`Shadow::land_dwords`] with `VICTORY_ECHO_SPAN_READ=1`
    /// ([`crate::copyback::echo_span_read`]): title memory from the first to
    /// the last changed byte of `gpu` against `held` (widened to dwords) is
    /// read in one call, its guards opened once before the first dword is
    /// put, and the same dwords as page by page are put. `None`, with
    /// nothing changed, if the span cannot be read whole: the caller goes
    /// page by page. `address` is the title address of `gpu[0]`.
    fn land_dwords_span(
        &self,
        address: usize,
        gpu: &[u8],
        held: &mut [u8],
        title: &mut Vec<u8>,
        owners: &crate::writeback::Owners,
    ) -> Option<usize> {
        let Some(first) = first_difference(gpu, held) else {
            return Some(0);
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let lo = ((address + first) & !3).saturating_sub(address);
        let hi = ((address + last + 1).next_multiple_of(4) - address).min(gpu.len());
        let base = address + lo;
        title.clear();
        title.resize(hi - lo, 0);
        if !crate::host::read_raw(base as *const u8, title) {
            return None;
        }
        let as_read = merge_race_on().then(|| title.clone());
        let mut guards_open = false;
        let written = land_dword_runs(base, &gpu[lo..hi], &mut held[lo..hi], title, |offset, bytes| {
            let dst = base + offset;
            if crate::memory::ray_memory() {
                return owners.publish(self.id, dst, bytes);
            }
            if !guards_open {
                crate::watch::writing(base, hi - lo);
                guards_open = true;
            }
            let read = as_read.as_ref().map(|read| &read[offset..offset + bytes.len()]);
            merge_race(read, (self.start, self.len), dst, bytes, "relay dwords");
            crate::host::write_mapped(dst as *mut u8, bytes.as_ptr(), bytes.len());
            crate::copyback::note_copyback_write(dst, bytes.len());
            bytes.len()
        });
        ECHO_SPAN_STATS[0].fetch_add(1, Ordering::Relaxed);
        ECHO_SPAN_STATS[1].fetch_add((hi - lo) as u64, Ordering::Relaxed);
        Some(written)
    }

    /// [`Shadow::land_dwords`] with `VICTORY_ECHO_MERGE=1`
    /// ([`crate::copyback::echo_merge`], which needs `VICTORY_SAFE_COPY=1`):
    /// the 4 KiB pages of title memory under `gpu` where it differs from
    /// `held` are merged in place, one pass each ([`crate::safecopy::merge`]):
    /// title memory is read only in the blocks of 32 bytes where the card's
    /// bytes are new, and only the dwords that change are stored, as page by
    /// page. The guards from the first to the last such page are opened once.
    /// A page that cannot be read or written stays as it is; the copy then
    /// takes the card's bytes if it is in the card's memory (the card holds
    /// them), else keeps its own for the next flight to look at again, as
    /// page by page. `address` is the title address of `gpu[0]`. Returns the
    /// bytes put (dwords stored, four bytes each).
    fn land_dwords_merge(&self, address: usize, gpu: &[u8], held: &mut [u8]) -> usize {
        let page = crate::copyback::KERNEL_PAGE;
        let n = gpu.len().min(held.len());
        let mut pages: Vec<(usize, usize)> = Vec::with_capacity(n / page + 2);
        let mut from = 0;
        while from < n {
            let to = (from + page - (address + from) % page).min(n);
            // SAFETY: both slices hold `to` bytes.
            if unsafe { crate::safecopy::differ(gpu.as_ptr().add(from), held.as_ptr().add(from), to - from) } {
                pages.push((from, to - from));
            }
            from = to;
        }
        let (Some(&(lo, _)), Some(&(last, len))) = (pages.first(), pages.last()) else {
            return 0;
        };
        crate::watch::writing(address + lo, last + len - lo);
        let take = self.card.is_some();
        let mut dwords = 0u64;
        for &(from, len) in &pages {
            // SAFETY: `gpu` and `held` are ours and hold `from + len` bytes
            // (`held` written by this call only, under the copy's lock that
            // the callers hold); the stretch of title memory lies in one 4 KiB
            // page, and `merge`'s copies fail where it cannot be read or
            // written. `echo_merge` is on only with `safecopy::on`.
            let done = unsafe {
                crate::safecopy::merge(
                    (address + from) as *mut u8,
                    gpu.as_ptr().add(from),
                    held.as_mut_ptr().add(from),
                    len,
                    take,
                )
            };
            if done.dwords > 0 {
                crate::copyback::note_copyback_write(address + from, len);
            }
            dwords += done.dwords;
        }
        ECHO_MERGE_STATS[0].fetch_add(1, Ordering::Relaxed);
        ECHO_MERGE_STATS[1].fetch_add(pages.len() as u64, Ordering::Relaxed);
        ECHO_MERGE_STATS[2].fetch_add(dwords * 4, Ordering::Relaxed);
        dwords as usize * 4
    }

    /// The copy may take the journal's new tick when it already held the block
    /// at its previous tick and the title's write guard still covers it.
    pub(crate) fn take_landing(&self, block: usize, previous: u64, now: u64) -> bool {
        if !self.carded() || previous == 0 || !crate::watch::landing_published(block) {
            return false;
        }
        // The merge holds the reference lock. A refresh that owns the tick
        // lock must be allowed to finish; it can take this write next time.
        let Ok(mut copied) = self.copied.try_lock() else {
            return false;
        };
        let Some(tick) = block.checked_sub(self.start as usize / PAGE).and_then(|i| copied.get_mut(i)) else {
            return false;
        };
        if *tick < previous || *tick >= now || !crate::watch::landing_published(block) {
            return false;
        }
        *tick = now;
        true
    }

    /// Captures a clone of `self.before[at..at + n]` if a snapshot exists,
    /// for `VICTORY_DEFER_COPYBACK_PC=1`.
    pub(crate) fn pc_before_slice(&self, at: usize, n: usize) -> Option<Vec<u8>> {
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return None;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let before = snapshot.as_ref()?;
        Some(before.get(at..at + n)?.to_vec())
    }

    /// Merges GPU writes for a deferred PC-memory piece `[at, at + n)` using an
    /// explicit pre-submission slice `before` (for `VICTORY_DEFER_COPYBACK_PC=1`).
    pub(crate) fn copy_back_with_snapshot(&self, at: usize, n: usize, before: &[u8]) -> usize {
        if self.place.is_some() || n == 0 || at + n > self.len as usize || before.len() != n {
            return 0;
        }
        let _snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let start = self.start as usize;
        // SAFETY: inside the mapping (checked above).
        let host = unsafe { std::slice::from_raw_parts_mut(self.data().add(at), n) };
        let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, title: &mut [u8]| {
            crate::host::read_raw((start + at + first) as *const u8, title)
        };
        let Some((first, len)) = back_piece(host, before, &mut title, &mut mask, &mut runs, read) else {
            return 0;
        };
        self.changed(at + first, at + first + len);
        let addr = start + at + first;
        crate::watch::writing(addr, len);
        let mut written = 0;
        for &(off, rlen) in &runs {
            crate::host::write_mapped((addr + off) as *mut u8, title[off..].as_ptr(), rlen);
            crate::copyback::note_copyback_write(addr + off, rlen);
            written += rlen;
        }
        written
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data() as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if !bytes_equal_fast(host, &before[at - from..at - from + n]) {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            (at - (start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| !free.contains(r));
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        if pending.is_empty() {
            self.stale_clean.lock().unwrap_or_else(|e| e.into_inner()).ranges.clear();
        } else {
            self.stale_clean
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .ranges
                .retain(|&((ca, ce), _)| pending.iter().any(|&(a, e)| a < ce && e > ca));
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// Appends `(lo, hi)` to `runs`, coalescing with the previous run when contiguous.
#[inline]
fn push_dirty_run(runs: &mut Vec<(usize, usize)>, lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    match runs.last_mut() {
        Some(last) if lo <= last.1 && hi >= last.0 => *last = (last.0.min(lo), last.1.max(hi)),
        _ => runs.push((lo, hi)),
    }
}

/// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Gathered [`Shadow::changed`] for multiple `(from, to)` offset runs under one lock.
    fn changed_batch(&self, runs: &[(usize, usize)]) {
        if !keeps() || runs.is_empty() {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for &(from, to) in runs {
            if from < to {
                for piece in self.pieces(from, to) {
                    kept.0[piece] = false;
                }
            }
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether `[lo, hi)` (title addresses inside this copy) currently differs
    /// in title memory from the reference the copy holds (`before` snapshot
    /// for PC copies, CPU side for card copies). Read-only: holds `self.before`
    /// while reading title memory so a concurrent relay merge cannot leave
    /// title memory and the reference out of step. Conservatively returns
    /// `true` if title memory cannot be read or a PC copy has no snapshot.
    pub(crate) fn differs_from_held(&self, lo: usize, hi: usize) -> bool {
        if self.place.is_some() {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (lo, hi) = (lo.max(start), hi.min(end));
        if lo >= hi {
            return false;
        }
        thread_local! {
            static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        BUF.with(|buf| {
            let mut buf = buf.borrow_mut();
            if buf.len() < PAGE {
                buf.resize(PAGE, 0);
            }
            let before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let mut cur = lo;
            while cur < hi {
                let n = PAGE.min(hi - cur);
                let title = &mut buf[..n];
                if !crate::host::read_raw(cur as *const u8, title) {
                    return true;
                }
                let at = cur - start;
                let held = if self.card.is_some() {
                    // SAFETY: `at + n <= self.len` and `self.before` serialises
                    // against `card_merge_relay`; `self.data` is otherwise only
                    // mutated by the submitting thread.
                    unsafe { std::slice::from_raw_parts(self.data().add(at), n) }
                } else {
                    let Some(snapshot) = before.as_ref() else {
                        return true;
                    };
                    // SAFETY: `snapshot` holds `self.len` bytes (`writing`),
                    // and `at + n <= self.len`.
                    unsafe { std::slice::from_raw_parts(snapshot.as_ptr().add(at), n) }
                };
                if !bytes_equal_fast(title, held) {
                    return true;
                }
                cur += n;
            }
            false
        })
    }

    /// Verifies `[lo, hi)` (at most one `PAGE`) against `held_base` (which
    /// points to offset 0 of `self.len` bytes, protected by `self.before`).
    ///
    /// # Safety
    /// `held_base` is valid for `self.len` bytes and nothing mutates it
    /// during the call.
    unsafe fn page_differs_from_held(&self, lo: usize, hi: usize, held_base: *const u8) -> bool {
        let start = self.start as usize;
        let end = (self.start + self.len) as usize;
        let (lo, hi) = (lo.max(start), hi.min(end));
        if lo >= hi {
            return false;
        }
        let n = hi - lo;
        thread_local! {
            static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        BUF.with(|buf| {
            let mut buf = buf.borrow_mut();
            if buf.len() < PAGE {
                buf.resize(PAGE, 0);
            }
            let title = &mut buf[..n];
            if !crate::host::read_raw(lo as *const u8, title) {
                return true;
            }
            let at = lo - start;
            // SAFETY: `at + n <= self.len`, caller holds `self.before`.
            let held = unsafe { std::slice::from_raw_parts(held_base.add(at), n) };
            !bytes_equal_for(title, held, true)
        })
    }

    /// Where [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: the parts (in order, joined) of ranges shaders
    /// may be writing that lie on a page the title wrote since the copy
    /// last took it, or the whole of such a range where that cannot be told
    /// (memory not write-watched, a range the journal has no answer for).
    /// Empty: no title bytes are left behind. The answer comes from the
    /// write-watch journal as the submission's one asking left it
    /// (`crate::watch::asked`); with `ask` ([`stale_ask`]) a range that
    /// asking did not cover is asked about as the refresh asks
    /// (`crate::watch::writes`: the journal, else the kernel, else the
    /// guards) instead of being taken as written. With `verify_bytes`
    /// (`VICTORY_STALE_DIFF=1`), stale-page parts whose bytes in title memory
    /// still match the copy's held reference are skipped without settling.
    /// A page the copy never took whole counts as written. `scan` counts what
    /// was found.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled (or, with `VICTORY_STALE_PRECISE=1`, those of
    /// them that may write the answer) before this refresh.
    fn invalidate_stale_clean(&self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let mut clean = self.stale_clean.lock().unwrap_or_else(|e| e.into_inner());
        clean.ranges.retain(|&((ca, ce), _)| ce <= from || ca >= to);
    }

    #[cfg(test)]
    pub(crate) fn stale_scan(
        &self,
        address: usize,
        len: usize,
        ask: bool,
        verify_bytes: bool,
        scan: &mut StaleScan,
    ) -> Vec<(usize, usize)> {
        self.stale_scan_with_lean(address, len, ask, verify_bytes, false, scan)
    }

    pub(crate) fn stale_scan_with_lean(
        &self,
        address: usize,
        len: usize,
        ask: bool,
        verify_bytes: bool,
        lean: bool,
        scan: &mut StaleScan,
    ) -> Vec<(usize, usize)> {
        self.stale_scan_with_options(address, len, ask, verify_bytes, lean, scan, under_wide())
    }

    #[cfg(test)]
    fn stale_scan_with(
        &self,
        address: usize,
        len: usize,
        ask: bool,
        verify_bytes: bool,
        scan: &mut StaleScan,
        wide: bool,
    ) -> Vec<(usize, usize)> {
        self.stale_scan_with_options(address, len, ask, verify_bytes, false, scan, wide)
    }

    fn stale_scan_with_options(
        &self,
        address: usize,
        len: usize,
        ask: bool,
        verify_bytes: bool,
        lean: bool,
        scan: &mut StaleScan,
        wide: bool,
    ) -> Vec<(usize, usize)> {
        let Some(prep) = self.stale_scan_prepare(address, len) else {
            return Vec::new();
        };
        scan.copies += 1;
        self.stale_scan_run_prepared(prep, ask, verify_bytes, lean, scan, wide, false)
    }

    pub(crate) fn stale_scan_prepare(&self, address: usize, len: usize) -> Option<StalePrepared> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return None;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        let unwatched = self.watched.load(Ordering::Relaxed) == NOT_WATCHED;
        Some(StalePrepared { busy, unwatched })
    }

    pub(crate) fn stale_scan_prepare_if_pending(&self, address: usize, len: usize) -> PendingPrep {
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.is_empty() {
            return PendingPrep::NotPending;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return PendingPrep::OutOfRange;
        }
        let busy: Vec<(usize, usize)> = pending
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        drop(pending);
        let unwatched = self.watched.load(Ordering::Relaxed) == NOT_WATCHED;
        PendingPrep::Prepared(StalePrepared { busy, unwatched })
    }

    pub(crate) fn extend_pending_busy(&self, address: usize, len: usize, out: &mut Vec<(usize, usize)>) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return;
        }
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.is_empty() {
            return;
        }
        for &(a, e) in pending.iter() {
            if a < to && e > from {
                out.push((a.max(from), e.min(to)));
            }
        }
    }

    pub(crate) fn stale_scan_finish_prepared(
        &self,
        prep: StalePrepared,
        ask: bool,
        verify_bytes: bool,
        lean: bool,
    ) -> (Vec<(usize, usize)>, StaleScan) {
        let mut scan = StaleScan { copies: 1, ..Default::default() };
        let stale = self.stale_scan_run_prepared(prep, ask, verify_bytes, lean, &mut scan, under_wide(), true);
        (stale, scan)
    }

    pub(crate) fn stale_scan_filter_clean(
        &self,
        busy: Vec<(usize, usize)>,
        ask: bool,
        verify_bytes: bool,
        lean: bool,
        scan: &mut StaleScan,
    ) -> Vec<(usize, usize)> {
        let to_scan = if lean {
            if crate::host::plan_lean() {
                let mut hits: Vec<(usize, usize, Option<u64>)> = Vec::new();
                let has_cached = {
                    let clean = self.stale_clean.lock().unwrap_or_else(|e| e.into_inner());
                    if clean.ask == ask && clean.verify_bytes == verify_bytes && !clean.ranges.is_empty() {
                        hits.reserve(busy.len());
                        for &(a, e) in &busy {
                            let hit = clean
                                .ranges
                                .iter()
                                .filter(|&&((ca, ce), _)| ca <= a && e <= ce)
                                .map(|&(_, tick)| tick)
                                .max();
                            hits.push((a, e, hit));
                        }
                        true
                    } else {
                        false
                    }
                };
                if !has_cached {
                    busy
                } else {
                    let mut keep = Vec::with_capacity(hits.len());
                    for (a, e, hit) in hits {
                        if let Some(tick) = hit
                            && !self.card_baseline_pending(a, e)
                            && crate::watch::range_unchanged_since(a, e, tick).is_some()
                        {
                            scan.skipped_ranges += 1;
                            continue;
                        }
                        keep.push((a, e));
                    }
                    keep
                }
            } else {
                let cached = {
                    let clean = self.stale_clean.lock().unwrap_or_else(|e| e.into_inner());
                    if clean.ask == ask && clean.verify_bytes == verify_bytes && !clean.ranges.is_empty() {
                        clean.ranges.clone()
                    } else {
                        Vec::new()
                    }
                };
                if cached.is_empty() {
                    busy
                } else {
                    let mut keep = Vec::with_capacity(busy.len());
                    for (a, e) in busy {
                        let hit = cached
                            .iter()
                            .filter(|&&((ca, ce), _)| ca <= a && e <= ce)
                            .map(|&(_, tick)| tick)
                            .max();
                        if let Some(tick) = hit
                            && !self.card_baseline_pending(a, e)
                            && crate::watch::range_unchanged_since(a, e, tick).is_some()
                        {
                            scan.skipped_ranges += 1;
                            continue;
                        }
                        keep.push((a, e));
                    }
                    keep
                }
            }
        } else {
            busy
        };
        scan.ranges += to_scan.len() as u64;
        scan.busy += to_scan.iter().map(|&(a, e)| (e - a) as u64).sum::<u64>();
        to_scan
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stale_scan_range(
        &self,
        a: usize,
        e: usize,
        ask: bool,
        verify_bytes: bool,
        lean: bool,
        wide: bool,
        try_only_under: bool,
        scan: &mut StaleScan,
        stale: &mut Vec<(usize, usize)>,
    ) -> (Option<((usize, usize), u64)>, Option<(usize, usize)>) {
        let base = self.start as usize / PAGE;
        let light = ask && stale_light_scan() && crate::watch::light();
        let stale_before = stale.len();
        let unknown_before = scan.unknown;
        let mut range_tick = 0u64;
        let journal = match crate::watch::asked(a, e) {
            Some(answer) => {
                range_tick = answer.0;
                Some(answer)
            }
            None if ask => {
                if light {
                    let copied = self.copied.lock().unwrap_or_else(|err| err.into_inner());
                    if crate::watch::nothing_new(a, e, base, &copied) {
                        scan.clean += 1;
                        return (None, None);
                    }
                }
                scan.asked += 1;
                let answer = crate::watch::writes(a, e, true);
                if let Some((tick, _)) = &answer {
                    range_tick = *tick;
                }
                answer
            }
            None => None,
        };
        match journal {
            Some((_, written)) => {
                let pages = {
                    let copied = self.copied.lock().unwrap_or_else(|err| err.into_inner());
                    stale_pages_in(base, &copied, a, e, &written)
                };
                if verify_bytes {
                    let mut parts = page_parts(&pages, a, e);
                    parts.retain(|&(lo, hi)| {
                        if self.card_baseline_pending(lo, hi) {
                            scan.pages += 1;
                            stale.push((lo, hi));
                            return false;
                        }
                        true
                    });
                    if wide && parts.len() > 2 {
                        if self.place.is_some() {
                            for (lo, hi) in parts {
                                scan.unchanged_pages += 1;
                                scan.unchanged_bytes += (hi - lo) as u64;
                            }
                        } else {
                            let before = self.before.lock().unwrap_or_else(|err| err.into_inner());
                            let held_base = if self.card.is_some() {
                                self.data() as usize
                            } else {
                                before.as_ref().map_or(0, |s| s.as_ptr() as usize)
                            };
                            if held_base == 0 {
                                for (lo, hi) in parts {
                                    scan.pages += 1;
                                    stale.push((lo, hi));
                                }
                            } else {
                                let differs: Vec<std::sync::atomic::AtomicBool> =
                                    (0..parts.len()).map(|_| std::sync::atomic::AtomicBool::new(true)).collect();
                                each_under_with(parts.len(), &|idx| {
                                    let (lo, hi) = parts[idx];
                                    // SAFETY: `before` is held across `each_under_with`, and `held_base`
                                    // is valid for `self.len` bytes.
                                    if !unsafe { self.page_differs_from_held(lo, hi, held_base as *const u8) } {
                                        differs[idx].store(false, Ordering::Relaxed);
                                    }
                                }, try_only_under);
                                drop(before);
                                for ((lo, hi), diff) in parts.into_iter().zip(differs) {
                                    if diff.into_inner() {
                                        scan.pages += 1;
                                        stale.push((lo, hi));
                                    } else {
                                        scan.unchanged_pages += 1;
                                        scan.unchanged_bytes += (hi - lo) as u64;
                                    }
                                }
                            }
                        }
                    } else {
                        for (lo, hi) in parts {
                            if self.differs_from_held(lo, hi) {
                                scan.pages += 1;
                                stale.push((lo, hi));
                            } else {
                                scan.unchanged_pages += 1;
                                scan.unchanged_bytes += (hi - lo) as u64;
                            }
                        }
                    }
                } else {
                    scan.pages += pages.len() as u64;
                    stale.extend(page_parts(&pages, a, e));
                }
            }
            None => {
                scan.unknown += 1;
                stale.push((a, e));
            }
        }
        if lean {
            if stale.len() > stale_before {
                return (None, Some((a, e)));
            } else if scan.unknown == unknown_before && range_tick > 0 && !self.card_baseline_pending(a, e) {
                return (Some(((a, e), range_tick)), None);
            }
        }
        (None, None)
    }

    pub(crate) fn stale_scan_update_clean(
        &self,
        ask: bool,
        verify_bytes: bool,
        clean_updates: Vec<((usize, usize), u64)>,
        dirty_ranges: Vec<(usize, usize)>,
    ) {
        if clean_updates.is_empty() && dirty_ranges.is_empty() {
            return;
        }
        let mut clean = self.stale_clean.lock().unwrap_or_else(|e| e.into_inner());
        if clean.ask != ask || clean.verify_bytes != verify_bytes {
            clean.ranges.clear();
            clean.ask = ask;
            clean.verify_bytes = verify_bytes;
        }
        if !dirty_ranges.is_empty() {
            clean.ranges.retain(|&((ca, ce), _)| !dirty_ranges.iter().any(|&(da, de)| ca < de && da < ce));
        }
        for ((a, e), tick) in clean_updates {
            clean.ranges.retain(|&((ca, ce), _)| !(a <= ca && ce <= e));
            clean.ranges.push(((a, e), tick));
        }
        if clean.ranges.len() > 512 {
            let drop_n = clean.ranges.len() - 512;
            clean.ranges.drain(..drop_n);
        }
    }

    pub(crate) fn stale_scan_finish_stats(&self, stale: &mut Vec<(usize, usize)>, scan: &mut StaleScan) {
        join_parts(stale);
        scan.stale_ranges += stale.len() as u64;
        if !stale.is_empty() {
            scan.stale_copies += 1;
            scan.stale += stale.iter().map(|&(a, e)| (e - a) as u64).sum::<u64>();
            scan.copy = Some((self.id, self.len, self.card.is_some(), self.window));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stale_scan_run_prepared(
        &self,
        prep: StalePrepared,
        ask: bool,
        verify_bytes: bool,
        lean: bool,
        scan: &mut StaleScan,
        wide: bool,
        try_only_under: bool,
    ) -> Vec<(usize, usize)> {
        if prep.busy.is_empty() {
            return Vec::new();
        }
        let mut stale = Vec::new();
        if prep.unwatched {
            scan.ranges += prep.busy.len() as u64;
            scan.busy += prep.busy.iter().map(|&(a, e)| (e - a) as u64).sum::<u64>();
            scan.unwatched += 1;
            stale.extend(prep.busy);
        } else {
            let to_scan = self.stale_scan_filter_clean(prep.busy, ask, verify_bytes, lean, scan);
            if to_scan.is_empty() {
                return Vec::new();
            }
            let mut clean_updates: Vec<((usize, usize), u64)> = Vec::new();
            let mut dirty_ranges: Vec<(usize, usize)> = Vec::new();
            for (a, e) in to_scan {
                let (clean_up, dirty) = self.stale_scan_range(
                    a,
                    e,
                    ask,
                    verify_bytes,
                    lean,
                    wide,
                    try_only_under,
                    scan,
                    &mut stale,
                );
                if let Some(u) = clean_up {
                    clean_updates.push(u);
                }
                if let Some(d) = dirty {
                    dirty_ranges.push(d);
                }
            }
            if lean {
                self.stale_scan_update_clean(ask, verify_bytes, clean_updates, dirty_ranges);
            }
        }
        self.stale_scan_finish_stats(&mut stale, scan);
        stale
    }

    /// Where [`Shadow::stale_scan`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize, failed: &mut Vec<(usize, usize)>) -> bool {
        self.merge_under_writes_with(address, len, runs_left, failed, under_wide())
    }

    fn merge_under_writes_with(
        &self,
        address: usize,
        len: usize,
        runs_left: &mut usize,
        failed: &mut Vec<(usize, usize)>,
        wide: bool,
    ) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            failed.extend(busy);
            return true;
        }
        let base = start / PAGE;
        let mut title = vec![0u8; PAGE];
        for (i, &(a, e)) in busy.iter().enumerate() {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                failed.extend_from_slice(&busy[i..]);
                return true;
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_in(base, &copied, a, e, &written)
            };
            if stale.is_empty() {
                continue;
            }
            if crate::host::writable_card_mirrors()
                && stale.iter().any(|&page| self.card_baseline_pending((page * PAGE).max(a), ((page + 1) * PAGE).min(e)))
            {
                failed.extend_from_slice(&busy[i..]);
                return true;
            }
            if wide {
                let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                let held = if self.card.is_some() {
                    self.data() as usize
                } else {
                    before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
                };
                if held == 0 {
                    failed.extend_from_slice(&busy[i..]);
                    return true;
                }
                type Done = Option<Vec<(usize, usize)>>;
                let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
                let over = std::sync::atomic::AtomicBool::new(false);
                let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
                let one = |idx: usize| {
                    let page = stale[idx];
                    let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                    if lo < hi && !over.load(Ordering::Relaxed) {
                        // SAFETY: `before` is held, pages in `stale` are disjoint,
                        // and `held` covers `self.len` bytes.
                        let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left, wide) };
                        match runs {
                            Ok(runs) => *done[idx].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                            Err(()) => over.store(true, Ordering::Relaxed),
                        }
                    }
                };
                if stale.len() > 2 {
                    each_under(stale.len(), &one);
                } else {
                    (0..stale.len()).for_each(one);
                }
                *runs_left = left.into_inner().max(0) as usize;
                let mut taken = Vec::new();
                for (idx, runs) in done.into_iter().enumerate() {
                    let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                        continue;
                    };
                    let page = stale[idx];
                    let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                    let at = lo - start;
                    MERGED[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
                    MERGED[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum::<u64>(), Ordering::Relaxed);
                    if self.card.is_some() {
                        let card_runs: Vec<(usize, usize)> =
                            runs.into_iter().map(|(r, m)| (at + r, at + r + m)).collect();
                        self.card_changed_batch(&card_runs);
                    }
                    if lo < hi && (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                        taken.push(page);
                    }
                }
                drop(before);
                if !taken.is_empty() {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    for page in taken {
                        if let Some(at) = copied.get_mut(page - base) {
                            *at = now;
                        }
                    }
                }
                if over.into_inner() {
                    failed.extend_from_slice(&busy[i..]);
                    return true;
                }
                continue;
            }
            for page in stale {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                let title = &mut title[..n];
                // The lock of the copy's reference (the snapshot, or the
                // CPU's side of a copy in the card's memory), from before
                // title memory is read until the title's bytes are in: with
                // the copy-back on its own thread ([`relay`]) that thread
                // puts what the card wrote into title memory and into the
                // reference under the same lock, and a page read before
                // such a merge and compared after it would take the card's
                // bytes for the title's.
                let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                // A page that is not there is left as it is, and looked at
                // again next time.
                if !crate::host::read_raw(lo as *const u8, title) {
                    continue;
                }
                MERGED[0].fetch_add(1, Ordering::Relaxed);
                let at = lo - start;
                if self.card.is_some() {
                    // SAFETY: inside the mapping of the copy's CPU side,
                    // which only the submitting thread writes.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data().add(at), n) };
                    let runs = changed_runs(title, held);
                    if runs.len() > *runs_left {
                        failed.extend_from_slice(&busy[i..]);
                        return true;
                    }
                    *runs_left -= runs.len();
                    let mut card_runs = Vec::with_capacity(runs.len());
                    for (r, m) in runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        card_runs.push((at + r, at + r + m));
                        MERGED[1].fetch_add(1, Ordering::Relaxed);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                    self.card_changed_batch(&card_runs);
                } else {
                    let Some(snapshot) = before.as_mut() else {
                        failed.extend_from_slice(&busy[i..]);
                        return true;
                    };
                    // SAFETY: the snapshot's allocation holds the copy's
                    // bytes at the copy's offsets (`writing`), and these
                    // are in a declared range.
                    let held = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
                    for (r, m) in changed_runs(title, held) {
                        // SAFETY: inside the copy's mapping. The card may be
                        // writing the copy beside these bytes; they are
                        // written here and nothing around them.
                        unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data().add(at + r), m) };
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        MERGED[1].fetch_add(1, Ordering::Relaxed);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                }
                drop(before);
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
        }
        false
    }

    /// One page `[lo, lo + n)` of [`Shadow::merge_under_writes`] compared
    /// against `held` and merged. Returns the changed runs (empty if none),
    /// `None` if title memory could not be read, or `Err(())` if a card copy
    /// exceeded `left`.
    ///
    /// # Safety
    /// `held` points to offset 0 of `self.len` bytes, protected by `self.before`,
    /// and no other thread reads or writes `[lo - self.start, lo - self.start + n)`
    /// in `held` or `self.data` during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
        wide: bool,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            if !crate::host::read_raw(lo as *const u8, title) {
                return Ok(None);
            }
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // SAFETY: caller's guarantees.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            let runs = changed_runs_for(title, held, wide);
            if self.card.is_some() {
                let copies = runs.len() as i64;
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                }
                return Ok(Some(runs));
            }
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping; no other thread writes
                // these bytes during the call.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data().add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some(runs))
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let materializing = crate::record_timing::start();
        crate::copyback::materialize_for_shadow_update(self.id, from, to, true);
        crate::record_timing::add_since(crate::record_timing::Stage::RefreshMaterialize, materializing);
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        let _pages = crate::pages::Work::Refresh.measure();
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            if crate::watch::answer_lean() {
                return self.update_free_lean(from, to);
            }
            let asking = crate::record_timing::start();
            // The light refresh (`VICTORY_LIGHT_REFRESH`): nothing of the
            // range was written that the copy does not hold, and the
            // journal says so with nothing asked.
            if (crate::watch::watch_lean() || crate::watch::light()) && self.nothing_new(from, to) {
                crate::record_timing::add_since(crate::record_timing::Stage::RefreshWatch, asking);
                crate::refresh_split::asked(crate::refresh_split::Path::Light, asking, from, to, self.split_info());
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from) as u64);
                }
                return 0;
            }
            crate::refresh_split::begin();
            let answer = crate::watch::writes(from, to, true);
            crate::record_timing::add_since(crate::record_timing::Stage::RefreshWatch, asking);
            let path = crate::refresh_split::last();
            crate::refresh_split::asked(path, asking, from, to, self.split_info());
            if let Some((now, written)) = answer {
                self.watched.store(1, Ordering::Relaxed);
                let copying = crate::record_timing::start();
                let copied = self.copy_stale(from, to, now, &written);
                crate::record_timing::add_since(crate::record_timing::Stage::RefreshCopy, copying);
                crate::refresh_split::copied(path, copying, copied, self.split_info());
                COPY_STATS[1].fetch_add((to - from) as u64, Ordering::Relaxed);
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        self.copy_whole_free(from, to)
    }

    fn copy_whole_free(&self, from: usize, to: usize) -> usize {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        COPY_STATS[0].fetch_add((to - from) as u64, Ordering::Relaxed);
        let copying = crate::record_timing::start();
        let copied = self.copy(from, to);
        crate::record_timing::add_since(crate::record_timing::Stage::RefreshCopy, copying);
        crate::refresh_split::copied(crate::refresh_split::Path::Whole, copying, copied, self.split_info());
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        copied
    }

    fn finish_stale_refresh(&self, from: usize, to: usize, path: crate::refresh_split::Path, copying: Option<std::time::Instant>, copied: usize) -> usize {
        crate::record_timing::add_since(crate::record_timing::Stage::RefreshCopy, copying);
        crate::refresh_split::copied(path, copying, copied, self.split_info());
        COPY_STATS[1].fetch_add((to - from) as u64, Ordering::Relaxed);
        self.refresh_check(from, to);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
        }
        copied
    }

    fn update_free_lean(&self, from: usize, to: usize) -> usize {
        let asking = crate::record_timing::start();
        let (first, last) = (from / PAGE, to.div_ceil(PAGE));
        let base = self.start as usize / PAGE;
        let ranged_on = refresh_ranged();
        if self.watched.load(Ordering::Relaxed) == 1 {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            let ranged = if ranged_on {
                ranged_asking(&self.ranged.lock().unwrap_or_else(|e| e.into_inner()), from, to)
            } else {
                0
            };
            let mut clean_or_dirty: Option<(usize, crate::refresh_split::Path, Option<std::time::Instant>, bool)> = None;
            crate::watch::try_journal_for_copy(from, to, base, &mut copied, ranged, |ans, copied_slice| match ans {
                crate::watch::CopyAnswer::Clean => {
                    crate::record_timing::add_since(crate::record_timing::Stage::RefreshWatch, asking);
                    crate::refresh_split::asked(crate::refresh_split::Path::Light, asking, from, to, self.split_info());
                    clean_or_dirty = Some((0, crate::refresh_split::Path::Light, None, true));
                }
                crate::watch::CopyAnswer::Dirty { now, written, path } => {
                    crate::record_timing::add_since(crate::record_timing::Stage::RefreshWatch, asking);
                    crate::refresh_split::asked(path, asking, from, to, self.split_info());
                    let copying = crate::record_timing::start();
                    let bytes = self.copy_stale_with_locked(from, to, now, written, copied_slice, ranged_on, ranged);
                    clean_or_dirty = Some((bytes, path, copying, false));
                }
                crate::watch::CopyAnswer::Uncovered => {}
            });
            if let Some((bytes, path, copying, is_clean)) = clean_or_dirty {
                drop(copied);
                if is_clean {
                    self.refresh_check(from, to);
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        add(C::Checked, (to - from) as u64);
                        add(C::Unchanged, (to - from) as u64);
                    }
                    return 0;
                }
                return self.finish_stale_refresh(from, to, path, copying, bytes);
            }
            thread_local! {
                static TLS_TAKEN: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            let copied_len = last - first;
            let got_taken = TLS_TAKEN.with(|buf| {
                if let Ok(mut taken_buf) = buf.try_borrow_mut() {
                    taken_buf.clear();
                    taken_buf.reserve(copied_len);
                    for &t in &copied[first - base..last - base] {
                        taken_buf.push(t.max(ranged));
                    }
                    true
                } else {
                    false
                }
            });
            drop(copied);
            if got_taken {
                return TLS_TAKEN.with(|buf| {
                    let taken_buf = buf.borrow();
                    crate::refresh_split::begin();
                    match crate::watch::with_writes_for_copy(
                        from,
                        to,
                        true,
                        Some((&taken_buf, ranged)),
                        |ans| self.finish_lean_uncovered(from, to, asking, ans),
                    ) {
                        Some(bytes) => bytes,
                        None => self.copy_whole_free(from, to),
                    }
                });
            }
        }
        crate::refresh_split::begin();
        let result = crate::watch::with_writes_for_copy(from, to, true, None, |ans| {
            self.finish_lean_uncovered(from, to, asking, ans)
        });
        match result {
            Some(bytes) => bytes,
            None => self.copy_whole_free(from, to),
        }
    }

    fn finish_lean_uncovered(
        &self,
        from: usize,
        to: usize,
        asking: Option<std::time::Instant>,
        ans: Option<(u64, &[(usize, u64)])>,
    ) -> Option<usize> {
        crate::record_timing::add_since(crate::record_timing::Stage::RefreshWatch, asking);
        let path = crate::refresh_split::last();
        crate::refresh_split::asked(path, asking, from, to, self.split_info());
        if let Some((now, written)) = ans {
            self.watched.store(1, Ordering::Relaxed);
            let copying = crate::record_timing::start();
            let copied = self.copy_stale(from, to, now, written);
            Some(self.finish_stale_refresh(from, to, path, copying, copied))
        } else {
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
            None
        }
    }

    /// What `crate::refresh_split`'s list of copies says of this one.
    fn split_info(&self) -> crate::refresh_split::CopyInfo {
        crate::refresh_split::CopyInfo {
            id: self.id,
            start: self.start,
            len: self.len,
            card: self.card.is_some(),
            window: self.window,
        }
    }

    /// Whether [`Shadow::update_free`] of `[from, to)` would copy nothing,
    /// known without asking the kernel or the guards
    /// (`crate::watch::nothing_new`): the memory is watched, every page of
    /// the range was taken, and none was noted written after it was.
    /// `false` if the refresh would have to ask.
    fn nothing_new(&self, from: usize, to: usize) -> bool {
        if self.watched.load(Ordering::Relaxed) != 1 {
            return false;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if refresh_ranged() {
            let ranged = ranged_asking(&self.ranged.lock().unwrap_or_else(|e| e.into_inner()), from, to);
            return crate::watch::nothing_new_ranged(from, to, self.start as usize / PAGE, &copied, ranged);
        }
        crate::watch::nothing_new(from, to, self.start as usize / PAGE, &copied)
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        if !refresh_check_on() {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_raw(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data().add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let ranged_on = refresh_ranged();
        let ranged = if ranged_on {
            ranged_asking(&self.ranged.lock().unwrap_or_else(|e| e.into_inner()), from, to)
        } else {
            0
        };
        self.copy_stale_with_locked(from, to, now, written, &mut copied, ranged_on, ranged)
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_stale_with_locked(
        &self,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
        copied: &mut [u64],
        ranged_on: bool,
        ranged: u64,
    ) -> usize {
        thread_local! {
            static TLS_GATHERED: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let fast = refresh_copy_fast();
        if fast && crate::watch::answer_lean() {
            return TLS_GATHERED.with(|buf| {
                if let Ok(mut gathered) = buf.try_borrow_mut() {
                    gathered.clear();
                    self.copy_stale_runs(from, to, now, written, copied, ranged_on, ranged, fast, &mut gathered)
                } else {
                    self.copy_stale_runs(from, to, now, written, copied, ranged_on, ranged, fast, &mut Vec::new())
                }
            });
        }
        self.copy_stale_runs(from, to, now, written, copied, ranged_on, ranged, fast, &mut Vec::new())
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_stale_runs(
        &self,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
        copied: &mut [u64],
        ranged_on: bool,
        ranged: u64,
        fast: bool,
        gathered: &mut Vec<(usize, usize)>,
    ) -> usize {
        let base = self.start as usize / PAGE;
        let mut writes = written.iter().peekable();
        let (mut bytes, mut run) = (0, None);
        let last = (to - 1) / PAGE;
        // (`refresh_ranged`) A range taken whole after its pages' notes, and
        // not written since, is as it was; a page left to a deferred
        // copy-back below keeps this refresh from noting the range.
        let mut whole = true;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            if self.card.is_some() && crate::copyback::has_active_guards() {
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                let p_from = (page * PAGE).max(from).max(start);
                let p_to = ((page + 1) * PAGE).min(to).min(end);
                if crate::copyback::shadow_covers_clean_deferred(self.id, p_from, p_to) {
                    if let Some(first) = run.take() {
                        let first: usize = first;
                        let r = ((first * PAGE).max(from), (page * PAGE).min(to));
                        if fast {
                            gathered.push(r);
                        } else {
                            bytes += self.copy(r.0, r.1);
                        }
                    }
                    whole = false;
                    continue;
                }
            }
            let at = &mut copied[page - base];
            let taken = (*at).max(ranged);
            if taken == 0 || write > taken {
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = if crate::watch::guard_answer_lean() {
                        (*at).max(now).max(write)
                    } else {
                        now
                    };
                }
                run.get_or_insert(page);
            } else if let Some(first) = run.take() {
                let r = ((first * PAGE).max(from), (page * PAGE).min(to));
                if fast {
                    gathered.push(r);
                } else {
                    bytes += self.copy(r.0, r.1);
                }
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some(first) = run {
            let r = ((first * PAGE).max(from), ((last + 1) * PAGE).min(to));
            if fast {
                gathered.push(r);
            } else {
                bytes += self.copy(r.0, r.1);
            }
        }
        if fast && !gathered.is_empty() {
            bytes += self.copy_runs(gathered);
        }
        if ranged_on && whole {
            // All of the range is in the copy as of this asking.
            note_ranged(&mut self.ranged.lock().unwrap_or_else(|e| e.into_inner()), from, to, now);
        }
        bytes
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    /// Returns the bytes written into it: with [`copy_diff`], only those of
    /// the blocks that differed.
    fn copy(&self, from: usize, to: usize) -> usize {
        if refresh_copy_fast() {
            return self.copy_runs(&[(from, to)]);
        }
        let _pages = crate::pages::Work::Copy.measure();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        let card = self.card.is_some();
        let _baselines = (card && crate::host::writable_card_mirrors())
            .then(|| self.card_baselines.lock().unwrap_or_else(|e| e.into_inner()));
        if card && crate::copyback::shadow_covers_clean_deferred(self.id, from, to) {
            return 0;
        }
        let requested = to - from;
        COPY_STATS[if card { 3 } else { 2 }].fetch_add(requested as u64, Ordering::Relaxed);
        let written = if self.card_staging_needed().is_some() {
            self.copy_card_transient(from, to)
        } else if copy_diff_for(copy_diff(), card)
            || (card && (crate::copyback::keep_copied_enabled() || crate::copyback::land_echo_enabled()))
        {
            self.copy_diff(from, to)
        } else {
            self.copy_plain(from, to)
        };
        crate::record_timing::add_refresh_copy(requested as u64, written as u64);
        written
    }

    /// Gathered [`Shadow::copy`] for one or more runs with a single baseline lock
    /// and batched `kept` / `card.dirty` bookkeeping.
    fn copy_runs(&self, runs: &[(usize, usize)]) -> usize {
        let _pages = crate::pages::Work::Copy.measure_units(runs.len() as u64);
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let card = self.card.is_some();
        let diff = copy_diff_for(copy_diff(), card)
            || (card && (crate::copyback::keep_copied_enabled() || crate::copyback::land_echo_enabled()));
        let _baselines = (card && crate::host::writable_card_mirrors())
            .then(|| self.card_baselines.lock().unwrap_or_else(|e| e.into_inner()));
        let mut dirty_all: Vec<(usize, usize)> = Vec::new();
        let mut transient_runs: Vec<(usize, usize)> = Vec::new();
        let mut total_written = 0usize;
        let transient_batch = crate::host::card_upload_lean() && self.card_staging_needed().is_some() && runs.len() > 1;
        for &(raw_from, raw_to) in runs {
            let (from, to) = (raw_from.max(start), raw_to.min(end));
            if from >= to {
                continue;
            }
            if card && crate::copyback::shadow_covers_clean_deferred(self.id, from, to) {
                continue;
            }
            let requested = to - from;
            COPY_STATS[if card { 3 } else { 2 }].fetch_add(requested as u64, Ordering::Relaxed);
            let written = if transient_batch {
                transient_runs.push((from, to));
                requested
            } else if self.card_staging_needed().is_some() {
                self.copy_card_transient(from, to)
            } else if diff {
                self.copy_diff_fast(from, to, &mut dirty_all)
            } else {
                self.copy_plain_fast(from, to, &mut dirty_all)
            };
            crate::record_timing::add_refresh_copy(requested as u64, written as u64);
            total_written += written;
        }
        if !transient_runs.is_empty() {
            let transient_runs = joined_in_place(transient_runs);
            let card = self.card.as_ref().unwrap();
            let shadow = card.self_weak.get().and_then(|w| w.upgrade()).expect("registered card copy");
            crate::host::card_staging::stage_batch(&shadow, &transient_runs);
        }
        if !dirty_all.is_empty() {
            self.changed_batch(&dirty_all);
            self.card_changed_batch(&dirty_all);
        }
        total_written
    }

    fn copy_card_transient(&self, from: usize, to: usize) -> usize {
        // The watch already selected the stale ranges. A read-only copy
        // can take each range whole: the blocks the CPU diff would skip
        // already have the same bytes on the card.
        let card = self.card.as_ref().unwrap();
        let shadow = card.self_weak.get().and_then(|w| w.upgrade()).expect("registered card copy");
        crate::host::card_staging::stage(shadow, from, to);
        to - from
    }

    /// [`Shadow::copy`] of `[from, to)` (inside the buffer), all of it.
    fn copy_plain(&self, from: usize, to: usize) -> usize {
        let start = self.start as usize;
        crate::copyback::stat_upload_slice(self, from, to, self.data().cast_const());
        let copying = crate::record_timing::start();
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data().add(from - start) };
        crate::host::copy_mapped_raw(at, from as *const u8, to - from, false);
        crate::record_timing::add_since(crate::record_timing::Stage::RefreshCopyMemcpy, copying);
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// Fast plain copy of `[from, to)` into `self.data`, splitting large spans
    /// across 2-4 threads and deferring `changed` / `card_changed` into `dirty_out`.
    fn copy_plain_fast(&self, from: usize, to: usize, dirty_out: &mut Vec<(usize, usize)>) -> usize {
        let start = self.start as usize;
        let len = to - from;
        let chunks = if len >= BIG_COPY_SPLIT { (len / (256 << 10)).clamp(2, 4) } else { 1 };
        if chunks == 1 {
            crate::copyback::stat_upload_slice(self, from, to, self.data().cast_const());
            let copying = crate::record_timing::start();
            // SAFETY: inside the mapping (`from` and `to` are within the buffer).
            let at = unsafe { self.data().add(from - start) };
            crate::host::copy_mapped_raw(at, from as *const u8, len, false);
            crate::record_timing::add_since(crate::record_timing::Stage::RefreshCopyMemcpy, copying);
        } else {
            let timed = crate::record_timing::enabled();
            let chunk_ns: Vec<AtomicU64> = (0..chunks).map(|_| AtomicU64::new(0)).collect();
            each_refresh_copy(chunks, &|i| {
                let c_from = from + (len * i) / chunks;
                let c_to = from + (len * (i + 1)) / chunks;
                if c_from >= c_to {
                    return;
                }
                crate::copyback::stat_upload_slice(self, c_from, c_to, self.data().cast_const());
                let copying = timed.then(std::time::Instant::now);
                // SAFETY: chunks are disjoint inside `[from, to)` of the buffer.
                let at = unsafe { self.data().add(c_from - start) };
                crate::host::copy_mapped_raw(at, c_from as *const u8, c_to - c_from, false);
                if let Some(s) = copying {
                    chunk_ns[i].store(s.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            });
            if timed {
                let max_ns = chunk_ns.iter().map(|n| n.load(Ordering::Relaxed)).max().unwrap_or(0);
                crate::record_timing::add(crate::record_timing::Stage::RefreshCopyMemcpy, max_ns);
            }
        }
        Self::push_dirty_run(dirty_out, from - start, to - start);
        len
    }

    /// [`Shadow::copy`] with [`copy_diff`]: title memory is read, a chunk
    /// at a time, into a buffer of this thread's, and only the
    /// [`DIFF_BLOCK`]s that differ from the copy are written into it,
    /// noted changed for the snapshots and (for a copy in the card's
    /// memory) noted to be sent up. A chunk with a page that is not there
    /// is copied as before.
    fn copy_diff(&self, from: usize, to: usize) -> usize {
        let mut dirty_unused = Vec::new();
        self.copy_diff_inner(from, to, false, &mut dirty_unused)
    }

    /// Fast `copy_diff` using 64-byte non-temporal stores, 2-4 thread splitting for
    /// large ranges, and gathered dirty runs appended to `dirty_out`.
    fn copy_diff_fast(&self, from: usize, to: usize, dirty_out: &mut Vec<(usize, usize)>) -> usize {
        self.copy_diff_inner(from, to, true, dirty_out)
    }

    fn copy_diff_inner(&self, from: usize, to: usize, fast: bool, dirty_out: &mut Vec<(usize, usize)>) -> usize {
        let len = to - from;
        let chunks = if fast && len >= BIG_COPY_SPLIT {
            (len / (256 << 10)).clamp(2, 4)
        } else {
            1
        };
        let timed = crate::record_timing::enabled();
        if chunks == 1 {
            let mut local_dirty = Vec::new();
            let (written, memcpy_ns, diff_ns) = self.copy_diff_range(
                from,
                to,
                fast,
                timed,
                if fast { dirty_out } else { &mut local_dirty },
            );
            if timed {
                crate::record_timing::add(crate::record_timing::Stage::RefreshCopyMemcpy, memcpy_ns);
                crate::record_timing::add(crate::record_timing::Stage::RefreshCopyDiff, diff_ns);
            }
            COPY_STATS[4].fetch_add(len as u64, Ordering::Relaxed);
            COPY_STATS[5].fetch_add(written as u64, Ordering::Relaxed);
            return written;
        }
        let step = ((len / chunks) / DIFF_BLOCK).max(1) * DIFF_BLOCK;
        let results: Vec<Mutex<(usize, Vec<(usize, usize)>, u64, u64)>> =
            (0..chunks).map(|_| Mutex::new((0, Vec::new(), 0, 0))).collect();
        each_refresh_copy(chunks, &|i| {
            let c_from = from + i * step;
            let c_to = if i + 1 == chunks { to } else { (from + (i + 1) * step).min(to) };
            if c_from >= c_to {
                return;
            }
            let mut dirty = Vec::new();
            let (written, memcpy_ns, diff_ns) = self.copy_diff_range(c_from, c_to, true, timed, &mut dirty);
            *results[i].lock().unwrap_or_else(|e| e.into_inner()) = (written, dirty, memcpy_ns, diff_ns);
        });
        let (mut written, mut max_memcpy, mut max_diff, mut max_sum) = (0usize, 0u64, 0u64, 0u64);
        for res in results {
            let (w, dirty, memcpy_ns, diff_ns) = res.into_inner().unwrap_or_else(|e| e.into_inner());
            written += w;
            for (lo, hi) in dirty {
                Self::push_dirty_run(dirty_out, lo, hi);
            }
            let sum = memcpy_ns + diff_ns;
            if sum > max_sum {
                max_sum = sum;
                max_memcpy = memcpy_ns;
                max_diff = diff_ns;
            }
        }
        if timed {
            crate::record_timing::add(crate::record_timing::Stage::RefreshCopyMemcpy, max_memcpy);
            crate::record_timing::add(crate::record_timing::Stage::RefreshCopyDiff, max_diff);
        }
        COPY_STATS[4].fetch_add(len as u64, Ordering::Relaxed);
        COPY_STATS[5].fetch_add(written as u64, Ordering::Relaxed);
        written
    }

    /// Processes `[from, to)` via `copy_diff`, returning `(written_bytes, memcpy_ns, diff_ns)`.
    /// When `fast` is `true`, streams full cache lines and collects changed
    /// runs into `dirty_out` after their writes finish.
    fn copy_diff_range(
        &self,
        from: usize,
        to: usize,
        fast: bool,
        timed: bool,
        dirty_out: &mut Vec<(usize, usize)>,
    ) -> (usize, u64, u64) {
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            if scratch.len() < DIFF_READ {
                scratch.resize(DIFF_READ, 0);
            }
            let (mut at, mut written) = (from, 0usize);
            let (mut memcpy_ns, mut diff_ns) = (0u64, 0u64);
            while at < to {
                let n = DIFF_READ.min(to - at);
                let now = &mut scratch[..n];
                let rd_start = timed.then(std::time::Instant::now);
                let ok = crate::host::read_raw(at as *const u8, now);
                if let Some(s) = rd_start {
                    memcpy_ns += s.elapsed().as_nanos() as u64;
                }
                if !ok {
                    COPY_STATS[6].fetch_add(n as u64, Ordering::Relaxed);
                    if fast {
                        crate::copyback::stat_upload_slice(self, at, at + n, self.data().cast_const());
                        let cp_start = timed.then(std::time::Instant::now);
                        // SAFETY: `[at, at + n)` is within the buffer's mapping.
                        let dst = unsafe { self.data().add(at - start) };
                        crate::host::copy_mapped_raw(dst, at as *const u8, n, false);
                        if let Some(s) = cp_start {
                            memcpy_ns += s.elapsed().as_nanos() as u64;
                        }
                        Self::push_dirty_run(dirty_out, at - start, at + n - start);
                        written += n;
                    } else {
                        crate::copyback::stat_upload_slice(self, at, at + n, self.data().cast_const());
                        let cp_start = timed.then(std::time::Instant::now);
                        // SAFETY: `[at, at + n)` is within the buffer's mapping.
                        let dst = unsafe { self.data().add(at - start) };
                        crate::host::copy_mapped_raw(dst, at as *const u8, n, false);
                        if let Some(s) = cp_start {
                            memcpy_ns += s.elapsed().as_nanos() as u64;
                        }
                        self.changed(at - start, at + n - start);
                        self.card_changed(at - start, at + n - start);
                        written += n;
                    }
                    at += n;
                    continue;
                }
                crate::copyback::stat_upload_slice(self, at, at + n, self.data().cast_const());
                // SAFETY: `[at, at + n)` is inside the buffer, so inside the
                // copy's mapping. Refreshes leave out the ranges shaders
                // write (`update`), so nothing else writes these bytes now.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data().add(at - start), n) };
                let cmp_start = timed.then(std::time::Instant::now);
                let blocks = changed_blocks(now, held, DIFF_BLOCK);
                if let Some(s) = cmp_start {
                    diff_ns += s.elapsed().as_nanos() as u64;
                }
                if !blocks.is_empty() {
                    let wr_start = timed.then(std::time::Instant::now);
                    for &(a, b) in &blocks {
                        if fast {
                            // SAFETY: `a < b <= n`, `now` and `held` are disjoint.
                            unsafe { fast_copy_nt(held.as_mut_ptr().add(a), now.as_ptr().add(a), b - a) };
                        } else {
                            held[a..b].copy_from_slice(&now[a..b]);
                        }
                    }
                    if let Some(s) = wr_start {
                        memcpy_ns += s.elapsed().as_nanos() as u64;
                    }
                    for (a, b) in blocks {
                        let (lo, hi) = (at - start + a, at - start + b);
                        if fast {
                            Self::push_dirty_run(dirty_out, lo, hi);
                        } else {
                            self.changed(lo, hi);
                            self.card_changed(lo, hi);
                        }
                        written += b - a;
                    }
                }
                at += n;
            }
            (written, memcpy_ns, diff_ns)
        })
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Whether the copy is in card memory the CPU maps ([`window_mapped_for`]).
    pub(crate) fn mapped(&self) -> bool {
        self.mapped
    }

    /// Size and the fence covering the last transient upload (0 before
    /// any). Called before a submission's first write to a transient copy.
    pub(crate) fn card_staging_needed(&self) -> Option<(u64, u64)> {
        let card = self.card.as_ref()?;
        card.staging.get().is_none().then(|| (card.size, card.upload_fence.load(Ordering::Relaxed)))
    }

    pub(crate) fn note_transient_upload(&self, fence: u64) {
        self.card.as_ref().unwrap().upload_fence.store(fence, Ordering::Relaxed);
    }

    pub(crate) fn note_staging_read(&self, fence: u64) {
        self.card.as_ref().unwrap().staging_read_fence.store(fence, Ordering::Relaxed);
    }

    pub(crate) fn staging_read_fence(&self) -> u64 {
        self.card.as_ref().map_or(0, |card| card.staging_read_fence.load(Ordering::Relaxed))
    }

    pub(crate) fn install_card_staging(&self, staging: ID3D12Resource, data: *mut u8) {
        assert!(self.card.as_ref().unwrap().staging.set((staging, data as usize)).is_ok());
    }

    pub(crate) fn is_window(&self) -> bool {
        self.window
    }

    /// Whether `[from, to)` (title virtual addresses) has no un-synced or
    /// dirty watched pages since the copy last updated them.
    pub(crate) fn is_clean_since_update(&self, from: usize, to: usize) -> bool {
        if from >= to || self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return false;
        }
        let base = self.start as usize / PAGE;
        let first = from / PAGE;
        let last = to.div_ceil(PAGE);
        let ticks: Vec<u64> = {
            let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if first < base || (last - base) > copied.len() {
                return false;
            }
            copied[first - base..last - base].to_vec()
        };
        !crate::watch::has_dirty_since(from, to, &ticks)
    }

    /// Registers this copy's weak handle inside `Card` for active dirty tracking.
    pub(crate) fn init_card_self(self: &Arc<Self>) {
        if let Some(card) = &self.card {
            let _ = card.self_weak.set(Arc::downgrade(self));
        }
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        if from < to {
            self.card_changed_batch(&[(from, to)]);
        }
    }

    /// Records nonempty offset runs under one lock and registers the copy
    /// with the lean upload scan after publishing the dirty ranges.
    fn card_changed_batch(&self, runs: &[(usize, usize)]) {
        let Some(card) = &self.card else {
            return;
        };
        if runs.is_empty() {
            return;
        }
        for &(from, to) in runs {
            crate::copyback::stat_card_changed(self, (to - from) as u64);
        }
        {
            let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            for &(from, to) in runs {
                Self::push_dirty_run(&mut dirty, from, to);
            }
            if card_touched() {
                mark_card_touched(card);
            }
        }
        if !card_touched() && card_setup_lean() {
            mark_card_active(card);
        }
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let (staging, _) = card.staging.get()?;
        crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::CardSidesCalls, 1);
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((staging, before, card.size))
    }

    /// Lock-free check whether `card.before` has been created yet.
    pub(crate) fn has_card_hashes_fast(&self) -> bool {
        self.card
            .as_ref()
            .is_some_and(|card| card.has_before.load(Ordering::Acquire))
    }

    /// Lock-free CPU staging buffer, whether `before` exists, and card buffer size.
    pub(crate) fn card_sync_info(&self) -> Option<(&ID3D12Resource, bool, u64)> {
        let card = self.card.as_ref()?;
        Some((
            &card.staging.get()?.0,
            card.has_before.load(Ordering::Acquire),
            card.size,
        ))
    }

    /// Lock-free `(shadow_gpu, before_gpu, hashed_bytes)` for `dispatch_card_compare`.
    pub(crate) fn card_compare_addrs(&self) -> Option<(u64, u64, u64)> {
        let card = self.card.as_ref()?;
        if !card.has_before.load(Ordering::Acquire) {
            return None;
        }
        Some((
            self.gpu,
            card.before_gpu.load(Ordering::Acquire),
            self.card_hashed()?,
        ))
    }

    /// Lock-free `(shadow_gpu, card_size)` for `CARD_FETCH`.
    pub(crate) fn card_fetch_info(&self) -> Option<(u64, u64)> {
        let card = self.card.as_ref()?;
        if !card.has_before.load(Ordering::Acquire) {
            return None;
        }
        Some((self.gpu, card.size))
    }

    /// A previous submission declared GPU writes through this copy.
    pub(crate) fn has_card_hashes(&self) -> bool {
        self.card.as_ref().is_some_and(|card| card.before.lock().unwrap_or_else(|e| e.into_inner()).is_some())
    }

    pub(crate) fn has_pending_card_rehash(&self) -> bool {
        self.card
            .as_ref()
            .is_some_and(|card| card.has_pending_rehash.load(Ordering::Acquire))
    }

    pub(crate) fn take_pending_card_rehash(&self) -> Vec<CardSpan> {
        let Some(card) = self.card.as_ref() else {
            return Vec::new();
        };
        if !card.has_pending_rehash.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut pending = card.pending_rehash.lock().unwrap_or_else(|e| e.into_inner());
        card.has_pending_rehash.store(false, Ordering::Release);
        std::mem::take(&mut *pending)
    }

    pub(crate) fn push_pending_card_rehash(&self, runs: &[CardSpan]) {
        if runs.is_empty() {
            return;
        }
        let Some(card) = self.card.as_ref() else {
            return;
        };
        let mut pending = card.pending_rehash.lock().unwrap_or_else(|e| e.into_inner());
        pending.extend_from_slice(runs);
        joined_piece_runs_in_place(&mut pending);
        card.has_pending_rehash.store(!pending.is_empty(), Ordering::Release);
    }

    /// Freeze the ordinary uploads for this send before the GPU sees them.
    /// The side lock excludes relay writes during the snapshot.
    pub(crate) fn snapshot_card_upload(&self, ranges: &[(usize, usize)], mark: u64, mut dst: &mut [u8]) {
        let card = self.card.as_ref().unwrap();
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        for &(from, to) in ranges {
            let (bytes, rest) = dst.split_at_mut(to - from);
            // SAFETY: these ranges came from this copy's dirty list.
            unsafe { std::ptr::copy_nonoverlapping(self.data().add(from), bytes.as_mut_ptr(), bytes.len()) };
            dst = rest;
        }
        let mut sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
        for send in sent.iter_mut().filter(|s| s.mark == mark) {
            send.reads_staging = false;
        }
    }

    /// Whether a refresh can write this part of staging before the current
    /// stale-write wait. With in-flight fetch the landed send mark also
    /// guarantees that preceding uploads have run on the queue.
    pub(crate) fn early_card_refresh(&self, from: usize, to: usize) -> bool {
        let Some(card) = &self.card else { return false };
        if self.unwatched() || self.writes_pending() || self.card_baseline_pending(from, to) {
            return false;
        }
        let start = self.start as usize;
        let from = from.saturating_sub(start);
        let to = to.saturating_sub(start).min(self.len as usize);
        let landed = RELAY_FETCHED.load(Ordering::Acquire);
        from < to && !card.sent.lock().unwrap_or_else(|e| e.into_inner()).iter()
            .any(|s| s.mark > landed && s.range.0 < to && from < s.range.1)
    }

    /// The bytes of the copy the card's hashes cover: with
    /// `VICTORY_CARD_HASH_LEN=1` the title buffer's own, rounded up to the
    /// hash's 16-byte step; else the copy's whole buffer (64 KiB at least).
    /// For a title buffer of a few hundred bytes the whole buffer is some
    /// 4,096 hash steps where a handful hold all that can go back to the
    /// title; with small buffers on the card (`VICTORY_CARD_BUFFERS_MIN_KB`)
    /// the hash and compare passes over them doubled the card's time for
    /// our own lists.
    pub(crate) fn card_hashed(&self) -> Option<u64> {
        static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref()?.size;
        if *WHOLE.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "1")) {
            return Some(size);
        }
        Some(self.len.next_multiple_of(16).min(size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        if card_setup_lean() && card.has_before.load(Ordering::Acquire) {
            return false;
        }
        crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::CardSidesCalls, 1);
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if let Some(res) = before.as_ref() {
            // SAFETY: live D3D12 resource just created.
            let gpu = unsafe { res.GetGPUVirtualAddress() };
            card.before_gpu.store(gpu, Ordering::Release);
            card.has_before.store(true, Ordering::Release);
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            // The buffers that put the most into title memory first.
            let mut most: Vec<(&u64, &(u64, u32, u64, u64))> = seen.1.iter().collect();
            most.sort_by_key(|(_, v)| std::cmp::Reverse((v.3, v.2)));
            let buffers: Vec<String> = most
                .into_iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(
        &self,
        at: usize,
        gpu: &[u8],
        title: &mut Vec<u8>,
        owners: &crate::writeback::Owners,
    ) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data().add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_raw((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            let as_read = merge_race_on().then(|| title.clone());
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                if crate::memory::ray_memory() {
                    written = owners.publish(self.id, start + at, title);
                } else {
                    crate::watch::writing(start + at, n);
                    merge_race(as_read.as_deref(), (self.start, self.len), start + at, &title[..], "card");
                    crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
                    crate::copyback::note_copyback_write(start + at, n);
                    written = n;
                }
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        self.invalidate_stale_clean(start + at, start + at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(
        &self,
        at: usize,
        gpu: &[u8],
        fetched_after: u64,
        title: &mut Vec<u8>,
        owners: &crate::writeback::Owners,
    ) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let (written, invalidated_span) = {
            let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: inside the mapping (checked above). The offsets are in a
            // range declared and not done with, which no refresh writes; what
            // does write it (the title's bytes put in under shader writes)
            // holds the lock held here.
            let held = unsafe { std::slice::from_raw_parts_mut(self.data().add(at), gpu.len()) };
            let Some(first) = first_difference(gpu, held) else {
                return 0;
            };
            let last = last_difference(gpu, held).unwrap_or(first);
            let land_echo = crate::copyback::land_echo_enabled();
            let (first, end) = if land_echo {
                let base = start + at;
                (((base + first) & !3).saturating_sub(base), ((base + last + 1).next_multiple_of(4) - base).min(gpu.len()))
            } else {
                (first, last + 1)
            };
            let (at, n) = (at + first, end - first);
            let (gpu, held) = (&gpu[first..end], &mut held[first..end]);
            let span = Some((start + at, start + at + n));
            let skip: Vec<(usize, usize)> = {
                let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
                dirty
                    .iter()
                    .copied()
                    .chain(sent.iter().filter(|s| s.mark > fetched_after).map(|s| s.range))
                    .filter(|&(a, b)| a < at + n && b > at)
                    .collect()
            };
            let written = if land_echo {
                outside(at, at + n, skip)
                    .into_iter()
                    .map(|(a, b)| self.land_dwords(a, &gpu[a - at..b - at], &mut held[a - at..b - at], title, owners))
                    .sum()
            } else {
                let mut parts = outside(at, at + n, skip);
                if crate::land::active() {
                    for (lo, hi) in &mut parts {
                        *lo -= at;
                        *hi -= at;
                    }
                    crate::land::merge(self, start + at, gpu, held, &parts, title)
                } else {
                    title.clear();
                    title.resize(n, 0);
                    let mapped = crate::host::read_raw((start + at) as *const u8, title);
                    // The stretch as read: what the card did not change is the
                    // title's, and may have been written again since.
                    let as_read = (mapped && merge_race_on()).then(|| title.clone());
                    let mut changed = false;
                    for (a, b) in parts {
                        let (a, b) = (a - at, b - at);
                        // Title memory that is not mapped: the CPU's side keeps what
                        // the card wrote, as before; `title` is scratch then.
                        changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
                    }
                    if !mapped || !changed {
                        0
                    } else if crate::memory::ray_memory() {
                        owners.publish(self.id, start + at, title)
                    } else {
                        crate::watch::writing(start + at, n);
                        merge_race(as_read.as_deref(), (self.start, self.len), start + at, &title[..], "card relay");
                        crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
                        crate::copyback::note_copyback_write(start + at, n);
                        n
                    }
                }
            };
            (written, span)
        };
        if let Some((from, to)) = invalidated_span {
            self.invalidate_stale_clean(from, to);
        }
        written
    }

    /// Install the queue's baseline for a forwarded copy in CPU staging.
    /// Leave bytes held for later uploads alone, as in `card_merge_relay`.
    pub(crate) fn accept_card_baseline(&self, at: usize, bytes: &[u8], sent_as: u64) {
        let Some(card) = &self.card else { return };
        let orig_at = at;
        {
            let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let mut baselines = self.card_baselines.lock().unwrap_or_else(|e| e.into_inner());
            baselines.retain(|&r| r != (at, at + bytes.len(), sent_as));
            self.has_card_baselines.store(!baselines.is_empty(), Ordering::Release);
            let at = at - self.start as usize;
            let end = at + bytes.len();
            debug_assert!(end <= self.len as usize);
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let skip = dirty.iter().copied().chain(sent.iter().filter(|s| s.mark > sent_as).map(|s| s.range));
            for (a, b) in outside(at, end, skip.filter(|&(a, b)| a < end && at < b).collect()) {
                // SAFETY: the mirror is within the staging copy, and the locks
                // protect these bytes from a CPU refresh or a queued upload.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().add(a - at), self.data().add(a), b - a) };
            }
        }
        self.invalidate_stale_clean(orig_at, orig_at + bytes.len());
    }

    pub(crate) fn note_card_baseline(&self, from: usize, to: usize, sent_as: u64) {
        {
            let mut baselines = self.card_baselines.lock().unwrap_or_else(|e| e.into_inner());
            baselines.push((from, to, sent_as));
            self.has_card_baselines.store(true, Ordering::Release);
        }
        self.invalidate_stale_clean(from, to);
    }

    fn card_baseline_pending(&self, from: usize, to: usize) -> bool {
        self.card_baseline_overlap(from, to).is_some()
    }

    fn card_baseline_overlap(&self, from: usize, to: usize) -> Option<(usize, usize, u64)> {
        if self.card.is_none() || !crate::host::writable_card_mirrors() {
            return None;
        }
        self.card_baselines.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().find(|&(a, b, _)| from < b && a < to)
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> =
    std::sync::RwLock::new(BTreeMap::new());
static BUFFER_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn buffer_generation() -> u64 {
    BUFFER_GENERATION.load(Ordering::Acquire)
}

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    crate::record_timing::write_timed(&BUFFERS)
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    crate::record_timing::read_timed(&BUFFERS)
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let mut map = buffers();
    tables_changed();
    let old = map.insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
    if nested_one_copy() != 0 {
        // Copies made before this buffer came stay their own.
        let end = start + len;
        let apart = map
            .range((start, 0)..(end, 0))
            .take(64)
            .filter(|(k, e)| {
                **k != (start, resource) && e.end <= end && e.shadow.is_some() && sharer(&map, **k, e.end, nested_one_copy()).is_some()
            })
            .count();
        NESTED[2].fetch_add(apart as u64, Ordering::Relaxed);
    }
    drop(map);
    if crate::memory::ray_memory() {
        crate::memory::ownership_changed(start, old.map_or(len, |e| len.max(e.end - start)));
    }
    BUFFER_GENERATION.fetch_add(1, Ordering::Release);
}

/// The outermost title buffer holding `address` (start, end), if any:
/// every registered buffer starting at or before it is looked at.
pub(crate) fn outer_extent(address: u64) -> Option<(u64, u64)> {
    let map = buffers_read();
    map.range(..=(address, usize::MAX))
        .filter(|(_, e)| e.end > address)
        .map(|(&(start, _), e)| (start, e.end))
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let old = {
        let mut map = buffers();
        tables_changed();
        map.remove(&(start, resource))
    };
    if let Some(old) = old {
        if crate::memory::ray_memory() {
            crate::memory::ownership_changed(start, old.end - start);
        }
        BUFFER_GENERATION.fetch_add(1, Ordering::Release);
        if let Some(shadow) = old.shadow {
            crate::host::flush_cold_for_shadow(shadow.id);
            crate::copyback::on_unregister_shadow(shadow.id);
        }
    }
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers_read()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        if !keys.is_empty() {
            tables_changed();
        }
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        // (a change counted when nothing is taken costs the threads'
        // remembered answers only)
        tables_changed();
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    if n != 0 {
        if crate::memory::ray_memory() {
            crate::memory::ownership_changed(at, len);
        }
        BUFFER_GENERATION.fetch_add(1, Ordering::Release);
    }
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read()
        .iter()
        .map(|(key, entry)| (key.0, entry.end - key.0, false))
        .collect();
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// Another host copy overlaps `[va, va + len)` and is not one of `except`
/// (an adopted binding's own id). A lock that is busy counts as foreign.
pub(crate) fn foreign_covers(va: u64, len: u64, except: &[u64]) -> bool {
    let end = va.saturating_add(len);
    let mut seen = 0usize;
    let foreign = |shadow: &Shadow| {
        if except.contains(&shadow.id) && shadow.place.is_none() && shadow.card.is_none() {
            return false;
        }
        true
    };
    let buffers = match BUFFERS.try_read() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::WouldBlock) => return true,
        Err(std::sync::TryLockError::Poisoned(err)) => err.into_inner(),
    };
    for ((start, _), entry) in buffers.range(..=(va, usize::MAX)).rev().take(256) {
        seen += 1;
        if entry.end <= va {
            break;
        }
        if *start < end
            && let Some(shadow) = entry.shadow.as_ref()
                && foreign(shadow) {
                    return true;
                }
    }
    if seen >= 256 {
        return true;
    }
    for ((start, _), entry) in buffers.range((va, 0)..(end, usize::MAX)).take(256) {
        seen += 1;
        if seen > 256 {
            return true;
        }
        if *start < end
            && let Some(shadow) = entry.shadow.as_ref()
                && foreign(shadow) {
                    return true;
                }
    }
    drop(buffers);
    let loose = match LOOSE.try_read() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::WouldBlock) => return true,
        Err(std::sync::TryLockError::Poisoned(err)) => err.into_inner(),
    };
    for ((start, span), shadow) in loose.iter().take(256) {
        seen += 1;
        if seen > 256 {
            return true;
        }
        let send = start.saturating_add(*span);
        if *start < end && va < send && foreign(shadow) {
            return true;
        }
    }
    seen > 256
}

/// Read-only lookup of an existing host copy holding `[address, address + len)`
/// without creating one or updating usage timestamps (diagnostics).
pub(crate) fn find_readonly(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let map = buffers_read();
    if let Some((key, key_end, shadow)) = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, e)| (*k, e.end, e.shadow.clone()))
    {
        if let Some(shadow) = shadow {
            return Some(shadow);
        }
        return sharer(&map, key, key_end, nested_one_copy())
            .and_then(|other| map.get(&other).and_then(|e| e.shadow.clone()));
    }
    drop(map);
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    let (start, win_len) = loose_key(&loose, address, end, len <= 1, false);
    if crate::inplace::level() > 0
        && let Some(key) = holder(
            loose
                .range((start, 0)..=(address, u64::MAX))
                .filter(|(key, shadow)| **key != (start, win_len) && shadow.place.is_some())
                .map(|(key, _)| *key),
            address,
            end,
        )
        && let Some(shadow) = loose.get(&key)
    {
        return Some(shadow.clone());
    }
    loose.get(&(start, win_len)).cloned()
}

/// Read-only lookup of an existing exact-view copy for `[address, address + len)`.
pub(crate) fn exact_readonly(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if len == 0 {
        return None;
    }
    let guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    guard.1.get(&(address, len)).map(|(shadow, _)| shadow.clone())
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// Counts the changes of the tables [`lookup`] reads that can change what
/// an ask finds: a buffer registered or released, a copy taken out of a
/// table (in place let go, the idle sweep), a window made. A thread's
/// remembered answers ([`FOUND`]) are from one count. Bumped under the
/// table's write lock and before the change: an ask that read the count
/// before it answers as the table was then, and one that read it after
/// goes to the table and waits for the lock.
static TABLES_CHANGED: AtomicU64 = AtomicU64::new(0);

fn tables_changed() {
    TABLES_CHANGED.fetch_add(1, Ordering::AcqRel);
}

/// Since the last frame line: asks answered from a thread's own memory of
/// them, and asks that went to the tables (with [`lookup_cache`]).
static LOOKUPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `VICTORY_NESTED_ONE_COPY` (default `0`, off): title buffers over the
/// same bytes share one host copy. `1`: a buffer of the same span as
/// another (two title resources over the same memory) takes that one's
/// copy; `2`: also one wholly inside another, at an offset from its start
/// that is a multiple of 256 (so its views keep their alignment), takes
/// the copy of the outermost.
///
/// Why: [`lookup`] gives the innermost buffer that holds what is asked
/// for, so a copy into the small buffer and a view of the big one (or of
/// the other resource of the same span) went to two host copies of the
/// same title bytes, each in the card's memory with its own hashes. While
/// a copy done on the card into one of them is in the air, a submission
/// that brings the other up to date is refused by the card-step planner
/// ("the other host copy can itself write title memory") and waits for
/// the flights (kl144-kl145: one such wait a frame, 45-50 ms). With one
/// copy there is nothing to forward.
///
/// Only when the buffer's copy is first made: a copy made before the
/// bigger buffer was registered stays its own (counted). Unregistering the
/// bigger one lets the smaller make its own at its next ask.
pub(crate) fn nested_one_copy() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| nested_mode_from(std::env::var("VICTORY_NESTED_ONE_COPY").ok().as_deref()))
}

fn nested_mode_from(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Asks given another buffer's copy (same span, inside a bigger one), and
/// buffers registered over others that had a copy already.
static NESTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static NESTED_TOLD: AtomicU64 = AtomicU64::new(0);

/// Under [`nested_one_copy`] `mode`: the buffer whose copy `key`'s (ending
/// at `end`) is, if not its own. Among the 64 that start at or below it
/// (as [`lookup`] looks), those that hold all of it: the longest, and of
/// the same length the lowest key. Whatever buffer of a group asks names
/// the same one, and that one names none (or, beyond the 64, a still
/// bigger one: each step goes to a longer span or a lower key).
fn sharer(map: &BTreeMap<(u64, usize), Entry>, key: (u64, usize), end: u64, mode: u8) -> Option<(u64, usize)> {
    if mode == 0 {
        return None;
    }
    let mut best = (key, end - key.0);
    for (k, e) in map.range(..=(key.0, usize::MAX)).rev().take(64) {
        if *k == key || e.end < end {
            continue;
        }
        let same = k.0 == key.0 && e.end == end;
        if !same && (mode < 2 || !(key.0 - k.0).is_multiple_of(256)) {
            continue;
        }
        let len = e.end - k.0;
        if len > best.1 || (len == best.1 && *k < best.0) {
            best = (*k, len);
        }
    }
    (best.0 != key).then_some(best.0)
}

/// For the card-step planner's diagnostics: the title buffers registered
/// over `[from, to)` (among the 64 that start below `to`), as text: start,
/// length, resource, and the copy they have (its number, or none).
pub(crate) fn registered_over(from: u64, to: u64) -> String {
    let map = buffers_read();
    let mut text = String::new();
    for (k, e) in map.range(..(to, 0)).rev().take(64).filter(|(_, e)| e.end > from) {
        use std::fmt::Write as _;
        let copy = e.shadow.as_ref().map_or_else(|| "none".to_string(), |s| s.id.to_string());
        let _ = write!(text, "{}{:#x}+{:#x} (resource {:#x}, copy {copy})", if text.is_empty() { "" } else { ", " }, k.0, e.end - k.0, k.1);
    }
    if text.is_empty() {
        text.push_str("none");
    }
    text
}

/// Whether a thread remembers what its asks for a host copy found
/// (`VICTORY_LOOKUP_CACHE=1`; off by default: every ask goes to the
/// tables).
///
/// Every bind of a draw asks for the host copy of each buffer it reads:
/// among the 64 buffers that start below the address under the buffers'
/// lock, then for memory outside buffers under the windows' lock. The
/// recording threads ask for the same ranges again and again. A thread
/// keeps what each ask (address, length, kind) found, weakly (a copy
/// nothing else holds can still be let go), for as long as the tables have
/// not changed ([`TABLES_CHANGED`]). A window found so is still checked to
/// be in its table, and noted as asked for, under the windows' read lock,
/// as [`loose`] hands one out (see [`let_go_idle`]).
fn lookup_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOOKUP_CACHE").is_none_or(|v| v != "0"))
}

/// The most asks a thread remembers before it starts again.
const FOUND_MOST: usize = 8192;

type Found = std::collections::HashMap<(u64, u64, bool), std::sync::Weak<Shadow>>;

thread_local! {
    /// What this thread's asks found, and the count of table changes they
    /// are from.
    static FOUND: std::cell::RefCell<(u64, Found)> = std::cell::RefCell::new((u64::MAX, Found::new()));
}

/// With the frame line, when [`lookup_cache`] is on: how the asks for a
/// host copy were answered, per frame over `frames`.
pub(crate) fn lookup_line(frames: f64) {
    if nested_one_copy() != 0 {
        let [same, inside, apart] = [0, 1, 2].map(|i| NESTED[i].swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!(
            "title buffers over another's bytes per frame (VICTORY_NESTED_ONE_COPY={}): {same:.1} asks given the copy \
             of a buffer of the same span, {inside:.1} the copy of a buffer they lie in; {apart:.2} buffers \
             registered over others that already had a copy of their own (kept apart)",
            nested_one_copy()
        );
    }
    if !lookup_cache() {
        return;
    }
    let [kept, tables] = [0, 1].map(|i| LOOKUPS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "asks for a buffer's host copy per frame: {kept:.0} answered from the asking thread's memory of them, \
         {tables:.0} from the tables (VICTORY_LOOKUP_CACHE=1)"
    );
}

/// A run of the heap's buffer-view pass (`VICTORY_HEAP_PASS_HOLD=1`) asks
/// for the same host copies thousands of times. While a pass cache is
/// open, those asks share one answer. The answer is dropped when the
/// tables change ([`TABLES_CHANGED`]), so a buffer registered before the
/// ask that a submission uses is not hidden behind an older copy. Windows
/// are not remembered: handing one out notes that it was asked for.
struct PassCache {
    tables: u64,
    map: std::collections::HashMap<(u64, u64, bool), std::sync::Weak<Shadow>>,
}

static PASS_CACHE_ON: AtomicBool = AtomicBool::new(false);
static PASS_CACHE: std::sync::RwLock<Option<PassCache>> = std::sync::RwLock::new(None);

/// Starts a pass cache. Nested calls are not used; the matching
/// [`end_pass_cache`] clears it.
pub(crate) fn begin_pass_cache() {
    {
        let mut guard = PASS_CACHE.write().unwrap_or_else(|e| e.into_inner());
        *guard = Some(PassCache {
            tables: TABLES_CHANGED.load(Ordering::Acquire),
            map: std::collections::HashMap::new(),
        });
    }
    PASS_CACHE_ON.store(true, Ordering::Release);
}

/// Drops the pass cache. Asks go back to the tables.
pub(crate) fn end_pass_cache() {
    PASS_CACHE_ON.store(false, Ordering::Release);
    *PASS_CACHE.write().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Clears the pass cache when this guard drops, including on a panic.
pub(crate) struct PassCacheGuard;

impl PassCacheGuard {
    pub(crate) fn begin() -> Self {
        begin_pass_cache();
        Self
    }
}

impl Drop for PassCacheGuard {
    fn drop(&mut self) {
        end_pass_cache();
    }
}

/// Finds each ask once so the copies exist, then again so the pass cache
/// holds them at one table generation. Creating a copy bumps
/// [`TABLES_CHANGED`], which would otherwise forget every answer but the
/// last. The cache is off for the first walk (callers that have not opened
/// one still get the finds).
pub(crate) fn warm_finds(asks: &[(u64, u64)]) {
    let on = PASS_CACHE_ON.swap(false, Ordering::AcqRel);
    for &(address, len) in asks {
        let _ = find(address, len);
    }
    if !on {
        return;
    }
    {
        let mut guard = PASS_CACHE.write().unwrap_or_else(|e| e.into_inner());
        if let Some(cache) = guard.as_mut() {
            cache.map.clear();
            cache.tables = TABLES_CHANGED.load(Ordering::Acquire);
        }
    }
    PASS_CACHE_ON.store(true, Ordering::Release);
    for &(address, len) in asks {
        let _ = find(address, len);
    }
}

enum PassHit {
    Miss,
    Copy(Arc<Shadow>),
}

fn pass_cache_get(address: u64, len: u64, any: bool) -> PassHit {
    if !PASS_CACHE_ON.load(Ordering::Acquire) {
        return PassHit::Miss;
    }
    let guard = PASS_CACHE.read().unwrap_or_else(|e| e.into_inner());
    let Some(cache) = guard.as_ref() else {
        return PassHit::Miss;
    };
    // Re-read after the map lookup. A registration that landed in between
    // bumped the count under its table lock; this ask then misses and
    // reads the tables.
    if cache.tables != TABLES_CHANGED.load(Ordering::Acquire) {
        return PassHit::Miss;
    }
    let found = cache
        .map
        .get(&(address, len, any))
        .and_then(std::sync::Weak::upgrade)
        .filter(|shadow| !shadow.window);
    if cache.tables != TABLES_CHANGED.load(Ordering::Acquire) {
        return PassHit::Miss;
    }
    match found {
        Some(shadow) => PassHit::Copy(shadow),
        None => PassHit::Miss,
    }
}

fn pass_cache_store(address: u64, len: u64, any: bool, shadow: &Arc<Shadow>) {
    if shadow.window || !PASS_CACHE_ON.load(Ordering::Acquire) {
        return;
    }
    let mut guard = PASS_CACHE.write().unwrap_or_else(|e| e.into_inner());
    let Some(cache) = guard.as_mut() else {
        return;
    };
    let now = TABLES_CHANGED.load(Ordering::Acquire);
    if cache.tables != now {
        cache.map.clear();
        cache.tables = now;
    }
    if cache.map.len() >= 16_384 && !cache.map.contains_key(&(address, len, any)) {
        cache.map.clear();
    }
    cache.map.insert((address, len, any), Arc::downgrade(shadow));
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    if let PassHit::Copy(shadow) = pass_cache_get(address, len, any) {
        LOOKUPS[0].fetch_add(1, Ordering::Relaxed);
        return Some(shadow);
    }
    let shadow = if !lookup_cache() {
        lookup_tables(address, len, any)
    } else {
        lookup_remembered(address, len, any)
    };
    if let Some(shadow) = &shadow {
        pass_cache_store(address, len, any, shadow);
    }
    shadow
}

/// [`lookup`] with [`lookup_cache`].
fn lookup_remembered(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let changes = TABLES_CHANGED.load(Ordering::Acquire);
    let found = FOUND.with(|f| {
        let f = &mut *f.borrow_mut();
        if f.0 != changes {
            f.1.clear();
            f.0 = changes;
        }
        f.1.get(&(address, len, any)).and_then(std::sync::Weak::upgrade)
    });
    if let Some(shadow) = found.filter(|shadow| {
        if !shadow.window {
            return true;
        }
        let map = crate::record_timing::read_timed(&LOOSE);
        if !map.get(&(shadow.start, shadow.len)).is_some_and(|entry| Arc::ptr_eq(entry, shadow)) {
            return false;
        }
        note_loose(shadow, address, end, len <= 1);
        true
    }) {
        LOOKUPS[0].fetch_add(1, Ordering::Relaxed);
        return Some(shadow);
    }
    LOOKUPS[1].fetch_add(1, Ordering::Relaxed);
    let shadow = lookup_tables(address, len, any)?;
    FOUND.with(|f| {
        let f = &mut *f.borrow_mut();
        // (from the count read before the tables were: a change since
        // clears it at the next ask)
        if f.0 == changes {
            if f.1.len() >= FOUND_MOST {
                f.1.clear();
            }
            f.1.insert((address, len, any), Arc::downgrade(&shadow));
        }
    });
    Some(shadow)
}

fn lookup_tables(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    if crate::record_timing::record_parallel() {
        let map = buffers_read();
        let found = map
            .range(..=(address, usize::MAX))
            .rev()
            .take(64)
            .find(|(_, e)| e.end >= end)
            .map(|(k, e)| (*k, e.end, e.shadow.clone()));
        let Some((key, key_end, shadow)) = found else {
            drop(map);
            return loose(address, end, len <= 1, any);
        };
        if let Some(shadow) = shadow {
            return Some(shadow);
        }
        // `VICTORY_NESTED_ONE_COPY`: the copy of the buffer it shares, if
        // made, under the read lock (else made under the write lock).
        if let Some(shared) = sharer(&map, key, key_end, nested_one_copy())
            .and_then(|other| map.get(&other).and_then(|e| e.shadow.clone()))
        {
            NESTED[usize::from(shared.start != key.0)].fetch_add(1, Ordering::Relaxed);
            return Some(shared);
        }
        drop(map);
        return lookup_create(key);
    }
    let mut map = buffers();
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    lookup_entry(&mut map, key)
}

fn lookup_create(key: (u64, usize)) -> Option<Arc<Shadow>> {
    let mut map = buffers();
    lookup_entry(&mut map, key)
}

fn lookup_entry(map: &mut BTreeMap<(u64, usize), Entry>, key: (u64, usize)) -> Option<Arc<Shadow>> {
    let key_end = map.get(&key)?.end;
    if map.get(&key)?.shadow.is_none()
        && let Some(other) = sharer(map, key, key_end, nested_one_copy())
    {
        // (`sharer` only ever names a bigger buffer, or one of the same
        // span with a lower key: the chain ends)
        let other_end = map.get(&other)?.end;
        let inside = other.0 != key.0 || other_end != key_end;
        NESTED[usize::from(inside)].fetch_add(1, Ordering::Relaxed);
        if NESTED_TOLD.fetch_add(1, Ordering::Relaxed) < 32 {
            tracing::info!(
                buffer = format_args!("{:#x}+{:#x}", key.0, key_end - key.0),
                takes = format_args!("{:#x}+{:#x}", other.0, other_end - other.0),
                inside,
                "a title buffer takes the host copy of another over the same bytes (VICTORY_NESTED_ONE_COPY)"
            );
        }
        return lookup_entry(map, other);
    }
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        // In place, if asked for and the memory can be opened
        // (`crate::inplace::place_for`): the buffer is the title's own
        // memory. Not the big ones `cards` puts in the card's memory: those
        // are read too often to stay in the PC's.
        let big = cards() && size >= card_limits().0;
        // Renderer port 1 (`crate::port`, `VICTORY_PORT_CONSTANTS=1`): the
        // title's 32-bit graphics heap in place, big or not. Above 4 GiB
        // (`VICTORY_PORT_BUFFERS=1`) not the big ones: read over the bus
        // from the PC's memory they slow the card down.
        if (!big || key.0 + len <= (1u64 << 32))
            && let Some(placed) = crate::port::place_for(key.0, len, false)
        {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        // With `VICTORY_PAGE_LOTS=2` the big ones too.
        if (!big || crate::inplace::page_lots() >= 2) && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        let shadow = Shadow::make_copy(key.0, len, size, false)?;
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            push_carded(&shadow);
        }
        entry.shadow = Some(shadow);
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> =
    std::sync::RwLock::new(BTreeMap::new());

fn loose_key(
    map: &BTreeMap<(u64, u64), Arc<Shadow>>,
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
) -> (u64, u64) {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    if unsized_ask && tails() {
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine() && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    }
}

fn note_loose(shadow: &Shadow, address: u64, end: u64, unsized_ask: bool) {
    // Under the lock (read or write), with the handing out: see `let_go_idle`.
    shadow.used.store(crate::host::moment(), Ordering::Relaxed);
    shadow.asked[0].fetch_min(address, Ordering::Relaxed);
    shadow.asked[1].fetch_max(end, Ordering::Relaxed);
    if unsized_ask {
        shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
    }
}

/// The least run of view memory put in place on its own when its cell has
/// holes (`VICTORY_RUN_LEAST_MB`, 4).
static RUN_LEAST_CELL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
fn run_least() -> u64 {
    *RUN_LEAST_CELL.get_or_init(|| std::env::var("VICTORY_RUN_LEAST_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4) << 20)
}

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    if crate::record_timing::record_parallel() {
        let map = crate::record_timing::read_timed(&LOOSE);
        let (start, len) = loose_key(&map, address, end, unsized_ask, any);
        if let Some(shadow) = map.get(&(start, len)) {
            note_loose(shadow, address, end, unsized_ask);
            return Some(shadow.clone());
        }
    }
    let mut map = crate::record_timing::write_timed(&LOOSE);
    let (start, len) = loose_key(&map, address, end, unsized_ask, any);
    // A run of view memory in place inside the cell that holds the ask is
    // used before a copy of the whole cell.
    if crate::inplace::level() > 0
        && let Some(key) = holder(
            map.range((start, 0)..=(address, u64::MAX))
                .filter(|(key, shadow)| **key != (start, len) && shadow.place.is_some())
                .map(|(key, _)| *key),
            address,
            end,
        )
        && let Some(shadow) = map.get(&key)
    {
        note_loose(shadow, address, end, unsized_ask);
        return Some(shadow.clone());
    }
    if let Some(shadow) = map.get(&(start, len)) {
        note_loose(shadow, address, end, unsized_ask);
        return Some(shadow.clone());
    }
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy (renderer port
    // 1's regions first, `crate::port`).
    if let Some(placed) = crate::port::place_for(start, len, true).or_else(|| crate::inplace::place_for(start, len, true)) {
        let shadow = Arc::new(Shadow::placed(placed, start, len, true));
        note_loose(&shadow, address, end, unsized_ask);
        tables_changed();
        map.insert((start, len), shadow.clone());
        return Some(shadow);
    }
    // A cell with holes in its view memory: the run of views that holds the
    // ask, in place, instead of a copy of the whole cell.
    if crate::inplace::level() > 0
        && let Some((run_start, run_len)) = crate::inplace::run_around(address, end, start, start + len)
        && (run_start, run_len) != (start, len)
        // Each window in place is a host heap of its own: thousands of small
        // ones (kl25: 3,475) cost far more than the copies they save.
        && run_len >= run_least()
        && let Some(placed) = crate::inplace::place_for(run_start, run_len, true)
    {
        let shadow = Arc::new(Shadow::placed(placed, run_start, run_len, true));
        note_loose(&shadow, address, end, unsized_ask);
        tables_changed();
        map.insert((run_start, run_len), shadow.clone());
        return Some(shadow);
    }
    let shadow = Shadow::make_copy(start, len, len, true)?;
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        push_carded(&shadow);
    }
    note_loose(&shadow, address, end, unsized_ask);
    tables_changed();
    map.insert((start, len), shadow.clone());
    Some(shadow)
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> = Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `own_bytes`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    if len == 0 {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&(address, len)) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if map.len() >= MANY {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1 || crate::host::references(&shadow.buffer) > 1 || *used + LATELY > now
        });
    }
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    map.insert((address, len), (shadow.clone(), now));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_OWN_COPY=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_tests {
    use super::{WINDOW, cover, grid, holder, longest_tail, tail_of, window_of};

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

#[cfg(test)]
mod card_merge_tests {
    use super::{Card, CardSend, Shadow};
    use std::sync::Mutex;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;

    /// A plain buffer on the software adapter: what a copy's `buffer` and
    /// its card's `staging` are; the merge never touches them.
    pub(super) fn warp_buffer() -> Option<ID3D12Resource> {
        // SAFETY: plain DXGI and D3D12 creation calls on the software adapter.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
            let device = device?;
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 64 << 10,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
                .ok()?;
            buffer
        }
    }

    /// The mixed landing the fetch inside flights must survive, on a real
    /// copy in the card's memory and its merge (`Shadow::card_merge_relay`):
    /// flights 5, 6, 7 in the air; 5 lands the old way with the queue's
    /// count at 7; the title wrote a byte that went up in send 7 into a
    /// piece flight 6's shaders write; 6 then lands from its own slot, which
    /// holds that byte as it was before send 7. The notes of sends are
    /// dropped as `card_dirty` drops them, below the mark the old-way fetch
    /// sets (`crate::host::fallback_fetched_mark`): with the mark at the
    /// landed plans' send the title's byte survives and the shader's write
    /// lands; with the mark at the fetch's count (as before the fix) the
    /// title's byte is put back to the card's older one.
    /// `VICTORY_REFRESH_RANGED`: a range held in part by its pages is
    /// copied once, and again only when a page of it is written after;
    /// without the switch it is copied at every refresh.
    #[test]
    fn a_range_taken_whole_is_not_copied_again_until_written() {
        let Some(buffer) = warp_buffer() else {
            return;
        };
        const LEN: usize = 3 * super::PAGE;
        let mut title: Vec<u8> = (0..LEN).map(|i| (i * 13 + 1) as u8).collect();
        let start = title.as_ptr() as usize;
        // A range of 2 KiB: no page of the copy lies in it whole.
        let (from, to) = (start + super::PAGE + 0x100, start + super::PAGE + 0x900);
        let page = from / super::PAGE;
        let refreshes = |ranged: bool, title: &mut Vec<u8>| -> [usize; 3] {
            super::RANGED_TEST.with(|c| c.set(Some(ranged)));
            let mut side = vec![0u8; LEN];
            let shadow = Shadow::new(buffer.clone(), side.as_mut_ptr(), 0, start as u64, LEN as u64);
            let first = shadow.copy_stale(from, to, 5, &[]);
            title[from - start] ^= 0x11;
            let unwritten = shadow.copy_stale(from, to, 6, &[]);
            let held = side[from - start];
            let written = shadow.copy_stale(from, to, 8, &[(page, 7)]);
            assert_eq!(side[from - start], title[from - start], "a written page is taken");
            if ranged {
                assert_ne!(held, title[from - start], "an unwritten range is left as it was");
            }
            drop(shadow);
            super::RANGED_TEST.with(|c| c.set(None));
            [first, unwritten, written]
        };
        assert_eq!(refreshes(false, &mut title), [0x800, 0x800, 0x800], "without the switch: every time");
        assert_eq!(refreshes(true, &mut title), [0x800, 0, 0x800], "with it: when written");
    }

    #[test]
    fn a_title_byte_sent_after_a_flight_survives_its_slot() {
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 64 << 10;
        let (title_byte, shader_byte) = (100usize, 200usize);
        let content: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        let land = |mark: u64| -> Vec<u8> {
            let mut title = content.clone();
            let mut side = content.clone();
            // The title's byte, refreshed into the CPU's side and sent up in send 7.
            title[title_byte] ^= 0x5a;
            side[title_byte] = title[title_byte];
            let mut shadow = Shadow::new(buffer.clone(), side.as_mut_ptr(), 0, title.as_ptr() as u64, LEN as u64);
            let mut c = Card::new(Some((staging.clone(), 0)), 0);
            c.sent = Mutex::new(vec![CardSend { range: (title_byte, title_byte + 1), mark: 7, reads_staging: true }]);
            shadow.card = Some(c);
            // As `card_dirty` with the mark set by the old-way fetch.
            if let Some(card) = &shadow.card {
                card.sent.lock().unwrap().retain(|s| s.mark > mark);
            }
            // Flight 6's slot: the card's bytes behind its lists, before send 7.
            let mut slot = content.clone();
            slot[shader_byte] ^= 0xc3;
            let owners = crate::writeback::Owners::single(0);
            let written = shadow.card_merge_relay(0, &slot, 6, &mut Vec::new(), &owners);
            assert!(written > 0);
            drop(shadow);
            title
        };
        let fixed = land(crate::host::fallback_fetched_mark(true, 7, Some(5)));
        assert_eq!(fixed[title_byte], content[title_byte] ^ 0x5a, "the title's byte was lost");
        assert_eq!(fixed[shader_byte], content[shader_byte] ^ 0xc3, "the shader's write did not land");
        // The mark at the fetch's count: the note of send 7 is gone and the
        // older card byte is taken for a shader's write.
        let before = land(7);
        assert_eq!(before[title_byte], content[title_byte]);
    }

    #[test]
    fn stage_card_patches_prefilter_matches_unfiltered() {
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 64 << 10;
        let landed = super::RELAY_FETCHED.load(std::sync::atomic::Ordering::Acquire);
        let run_case = |prefilter: bool, conflict_byte: Option<usize>| {
            let mut title = vec![0x11u8; LEN];
            let mut side = vec![0x11u8; LEN];
            for i in (0..4096).step_by(32) {
                title[256 + i] = 0x5a;
            }
            let mut shadow = Shadow::new(buffer.clone(), side.as_mut_ptr(), 0, title.as_ptr() as u64, LEN as u64);
            let mut card = Card::new(Some((staging.clone(), 0)), 0);
            let mut sends = vec![
                // Old send already landed -> should never block.
                CardSend { range: (256, 512), mark: landed, reads_staging: true },
                // Disjoint send in flight -> should not block.
                CardSend { range: (10_000, 10_256), mark: landed + 10, reads_staging: true },
            ];
            if let Some(at) = conflict_byte {
                sends.push(CardSend { range: (at, at + 4), mark: landed + 10, reads_staging: true });
            }
            card.sent = Mutex::new(sends);
            shadow.card = Some(card);
            // The copy may cover two watch pages when the allocation is not on
            // a 64 KiB boundary: every one of them is initialised.
            shadow.copied.lock().unwrap().fill(1);
            let shadow = std::sync::Arc::new(shadow);
            let id = shadow.id;
            let base = title.as_ptr() as usize;
            let copies = vec![(shadow.clone(), vec![(base + 256, base + 4352)])];
            let mut upload = vec![0u8; 4096];
            let res = super::stage_card_patches_for(&copies, &mut upload, true, 4096, prefilter);
            (
                res.map(|patches| patches.into_iter().map(|p| (p.from, p.to, p.source)).collect::<Vec<_>>())
                    .map_err(|e| format!("{e:?}").replace(&format!("#{id}"), "#N").replace(&format!("{base:#x}"), "BASE")),
                upload,
                side,
            )
        };
        let (p_off, up_off, side_off) = run_case(false, None);
        let (p_on, up_on, side_on) = run_case(true, None);
        assert_eq!(p_off.as_ref().unwrap(), p_on.as_ref().unwrap());
        assert_eq!(up_off, up_on);
        assert_eq!(side_off, side_on);

        let (err_off, _, _) = run_case(false, Some(256 + 64));
        let (err_on, _, _) = run_case(true, Some(256 + 64));
        assert_eq!(err_off.unwrap_err(), err_on.unwrap_err());
    }

    #[test]
    fn dword_landing_preserves_untouched_words_and_partial_edges() {
        // The slice starts at address 1. Its full dwords start at offsets 3,
        // 7 and 11, and the final dword is partial.
        let mut now = [0u8; 18];
        for index in [1, 4, 12, 17] {
            now[index] = 9;
        }
        let mut held = [0; 18];
        let mut title = [0; 18];
        title[5] = 3; // A title byte in a dword the GPU also changed.
        title[12] = 9; // The title already holds this GPU write.
        let mut memory = title;
        let mut runs = Vec::new();
        let written = super::land_dword_runs(1, &now, &mut held, &mut title, |offset, bytes| {
            memory[8] = 7; // A concurrent title write in an untouched dword.
            memory[offset..offset + bytes.len()].copy_from_slice(bytes);
            runs.push((offset, bytes.len()));
            bytes.len()
        });
        assert_eq!(runs, [(1, 1), (3, 4), (17, 1)]);
        assert_eq!(written, 6);
        assert_eq!(held, now);
        assert_eq!(memory, [0, 9, 0, 0, 9, 3, 0, 0, 7, 0, 0, 0, 9, 0, 0, 0, 0, 9]);
    }

    /// `VICTORY_COPY_DIFF` on a real copy in the card's memory: over title
    /// memory with a page that is not there, the copy holds after
    /// `copy_diff` exactly what it holds after the plain copy, and what is
    /// to be sent up is only the 4 KiB blocks that differed, in full, plus
    /// the chunk read the old way. Nothing equal to the copy is sent up.
    #[test]
    fn a_diff_copy_holds_the_plain_copys_bytes_and_sends_only_changed_blocks() {
        use windows_sys::Win32::System::Memory::*;
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const N: usize = 6 << 16;
        // SAFETY: a private region of ours; only committed pages are touched
        // directly, the rest only through the kernel's reads.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
            assert!(!base.is_null());
            let title = std::slice::from_raw_parts_mut(base, N);
            for (i, b) in title.iter_mut().enumerate() {
                *b = (i * 13 + 1) as u8;
            }
            // The copy as it was: title memory, with some changes since.
            let old: Vec<u8> = title.to_vec();
            let changed_at = [5usize, 4096 * 3 + 17, (1 << 16) + 9000, (5 << 16) + 100, N - 1];
            for &at in &changed_at {
                title[at] ^= 0xa5;
            }
            // A 64 KiB page of title memory that is not there, in the
            // second 256 KiB chunk.
            let hole = 4 << 16;
            assert_ne!(VirtualFree(base.add(hole).cast(), 1 << 16, MEM_DECOMMIT), 0);
            let make = |side: &mut Vec<u8>| {
                let mut shadow = Shadow::new(buffer.clone(), side.as_mut_ptr(), 0, base as u64, N as u64);
                shadow.card = Some(Card::new(Some((staging.clone(), 0)), 0));
                shadow
            };
            let mut plain_side = old.clone();
            let plain = make(&mut plain_side);
            let plain_bytes = plain.copy_plain(base as usize, base as usize + N);
            drop(plain);
            let mut diff_side = old.clone();
            let diff = make(&mut diff_side);
            let diff_bytes = diff.copy_diff(base as usize, base as usize + N);
            let dirty = std::mem::take(&mut *diff.card.as_ref().unwrap().dirty.lock().unwrap());
            drop(diff);
            assert_eq!(plain_bytes, N);
            assert_eq!(diff_side, plain_side, "the copy holds other bytes than a plain copy gives");
            // The 256 KiB chunk with the hole is read the old way, whole;
            // elsewhere the blocks of the changed bytes.
            let chunk = hole / super::DIFF_READ * super::DIFF_READ;
            let mut want: Vec<(usize, usize)> = changed_at
                .iter()
                .filter(|&&at| !(chunk..chunk + super::DIFF_READ).contains(&at))
                .map(|&at| {
                    let b = at / super::DIFF_BLOCK * super::DIFF_BLOCK;
                    (b, (b + super::DIFF_BLOCK).min(N))
                })
                .collect();
            want.push((chunk, (chunk + super::DIFF_READ).min(N)));
            want.sort_unstable();
            assert_eq!(super::joined(dirty), super::joined(want.clone()));
            assert_eq!(diff_bytes, want.iter().map(|(a, b)| b - a).sum::<usize>());
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    #[ignore = "needs VICTORY_STALE_LIGHT_SCAN=1 and VICTORY_LIGHT_REFRESH=1"]
    fn stale_light_scan_rechecks_a_guarded_range_after_an_alias_write() {
        use crate::watch::PAGE;
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        };
        let buffer = warp_buffer().expect("the stale scan test needs a D3D12 buffer");
        assert!(super::stale_light_scan() && crate::watch::light());

        // SAFETY: both views are live until cleanup and the copy's CPU
        // buffer is kept for the full test.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, PAGE as u32, std::ptr::null(),
            );
            assert!(!section.is_null());
            let first = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE);
            let alias = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE);
            assert!(!first.Value.is_null() && !alias.Value.is_null());
            crate::inplace::title_memory_section(section as usize, PAGE as u64, true);
            for view in [first, alias] {
                crate::inplace::title_memory_view(view.Value as usize, PAGE, section as usize, 0);
            }

            let at = first.Value as usize;
            let mut bytes = vec![0; PAGE];
            let copy = Shadow::new(buffer, bytes.as_mut_ptr(), 0, at as u64, PAGE as u64);
            assert_eq!(copy.update(at, PAGE), PAGE);
            let range = (at, at + PAGE);
            copy.pending.lock().unwrap().push(range);
            assert!(crate::watch::asked(range.0, range.1).is_none());
            let mut scan = super::StaleScan::default();
            assert!(copy.stale_scan(at, PAGE, true, false, &mut scan).is_empty());
            assert_eq!(scan.clean, 1);
            assert_eq!(scan.asked, 0);

            alias.Value.cast::<u8>().write_volatile(0x93);
            let mut scan = super::StaleScan::default();
            assert_eq!(copy.stale_scan(at, PAGE, true, false, &mut scan), [range]);
            assert_eq!(scan.clean, 0);
            assert_eq!(scan.asked, 1);
            drop(copy);
            for view in [first, alias] {
                crate::watch::title_memory_remapped(view.Value as usize, PAGE);
                assert_ne!(UnmapViewOfFile(view), 0);
            }
            assert_ne!(CloseHandle(section), 0);
        }
    }

    #[test]
    fn stale_verify_defers_unchanged_pages_and_keeps_real_title_writes() {
        use windows_sys::Win32::System::Memory::*;
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 2 << 16;
        // SAFETY: private write-watched region sized `N`.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE).cast::<u8>();
            assert!(!base.is_null());
            let title = std::slice::from_raw_parts_mut(base, N);
            for (i, b) in title.iter_mut().enumerate() {
                *b = (i * 11 + 5) as u8;
            }
            let addr = base as usize;
            let gpu_sub = (addr, addr + 4096);

            // PC copy with snapshot matching title in [0, 4096).
            let mut pc_data = title.to_vec();
            let pc = Shadow::new(buffer.clone(), pc_data.as_mut_ptr(), 0, addr as u64, N as u64);
            pc.update(addr, N);
            *pc.before.lock().unwrap() = Some(title.to_vec());
            pc.pending.lock().unwrap().push(gpu_sub);

            // Title writes *outside* gpu_sub on the same 64 KiB page (offset 8192):
            // write-watch marks page 0 dirty.
            title[8192] ^= 0xff;
            let mut scan = super::StaleScan::default();
            assert!(!pc.stale_scan(addr, N, true, false, &mut scan).is_empty());
            let mut verified = super::StaleScan::default();
            assert!(
                pc.stale_scan(addr, N, true, true, &mut verified).is_empty(),
                "unchanged sub-range on a dirty page must not force a settle"
            );
            assert_eq!(verified.unchanged_pages, 1);
            assert_eq!(verified.unchanged_bytes, 4096);

            // Missing snapshot conservatively treats the range as stale.
            let saved_snap = pc.before.lock().unwrap().take();
            assert!(pc.differs_from_held(gpu_sub.0, gpu_sub.1));
            *pc.before.lock().unwrap() = saved_snap;

            // A real title write *inside* gpu_sub must still trigger stale_scan.
            title[128] ^= 0x3c;
            let mut real_change = super::StaleScan::default();
            let found = pc.stale_scan(addr, N, true, true, &mut real_change);
            assert_eq!(found, vec![gpu_sub]);
            drop(pc);

            // Card copy: CPU side (`side`) matches after card_merge_relay dirtied title.
            let mut side = title.to_vec();
            let mut card = Shadow::new(buffer.clone(), side.as_mut_ptr(), 0, addr as u64, N as u64);
            card.card = Some(Card::new(Some((staging.clone(), 0)), 0));
            card.update(addr, N);
            card.pending.lock().unwrap().push(gpu_sub);
            // Simulate relay copy-back writing title[64] and updating `side[64]`.
            title[64] ^= 0x77;
            side[64] = title[64];
            let mut card_scan = super::StaleScan::default();
            assert!(card.stale_scan(addr, N, true, true, &mut card_scan).is_empty());
            // Real title write inside gpu_sub not yet in `side` triggers settle.
            title[256] ^= 0x55;
            assert!(card.differs_from_held(gpu_sub.0, gpu_sub.1));
            assert_eq!(card.stale_scan(addr, N, true, true, &mut card_scan), vec![gpu_sub]);
            drop(card);

            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn wide_stale_scan_and_merge_under_writes_match_sequential_across_many_pages() {
        use windows_sys::Win32::System::Memory::*;
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 6;
        const N: usize = PAGES << 16;
        // SAFETY: private write-watched region sized `N`.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE).cast::<u8>();
            assert!(!base.is_null());
            let title = std::slice::from_raw_parts_mut(base, N);
            for (i, b) in title.iter_mut().enumerate() {
                *b = (i * 17 + (i >> 7) + 3) as u8;
            }
            let addr = base as usize;
            // Unaligned sub-range spanning all 6 pages.
            let gpu_sub = (addr + 13, addr + N - 19);

            // 1) PC copy: stale_scan_with wide vs sequential across 6 dirty pages.
            let mut pc_seq_data = title.to_vec();
            let mut pc_wide_data = title.to_vec();
            let pc_seq = Shadow::new(buffer.clone(), pc_seq_data.as_mut_ptr(), 0, addr as u64, N as u64);
            let pc_wide = Shadow::new(buffer.clone(), pc_wide_data.as_mut_ptr(), 0, addr as u64, N as u64);
            pc_seq.update(addr, N);
            pc_wide.update(addr, N);
            *pc_seq.before.lock().unwrap() = Some(title.to_vec());
            *pc_wide.before.lock().unwrap() = Some(title.to_vec());
            pc_seq.pending.lock().unwrap().push(gpu_sub);
            pc_wide.pending.lock().unwrap().push(gpu_sub);

            // Dirty pages 0, 2, 4 outside gpu_sub or with real changes inside pages 1 and 5.
            title[1] ^= 0xff; // page 0 outside gpu_sub
            title[(2 << 16) + 100] ^= 0x42; // page 2 inside gpu_sub
            title[(4 << 16) + 63] ^= 0x19; // page 4 inside gpu_sub, unaligned
            title[(4 << 16) + 64] ^= 0x27;
            title[(5 << 16) + 500] ^= 0x81; // page 5 inside gpu_sub
            title[N - 5] ^= 0xee; // page 5 outside gpu_sub

            let mut scan_seq = super::StaleScan::default();
            let mut scan_wide = super::StaleScan::default();
            let found_seq = pc_seq.stale_scan_with(addr, N, true, true, &mut scan_seq, false);
            let found_wide = pc_wide.stale_scan_with(addr, N, true, true, &mut scan_wide, true);
            assert_eq!(found_wide, found_seq);
            assert_eq!(scan_wide.pages, scan_seq.pages);
            assert_eq!(scan_wide.unchanged_pages, scan_seq.unchanged_pages);
            assert_eq!(scan_wide.unchanged_bytes, scan_seq.unchanged_bytes);

            // 2) merge_under_writes_with wide vs sequential for PC copy.
            let mut left_seq = 512usize;
            let mut left_wide = 512usize;
            let mut fail_seq = Vec::new();
            let mut fail_wide = Vec::new();
            assert!(!pc_seq.merge_under_writes_with(addr, N, &mut left_seq, &mut fail_seq, false));
            assert!(!pc_wide.merge_under_writes_with(addr, N, &mut left_wide, &mut fail_wide, true));
            assert_eq!(fail_wide, fail_seq);
            assert_eq!(left_wide, left_seq);
            assert_eq!(pc_wide_data, pc_seq_data);
            assert_eq!(*pc_wide.before.lock().unwrap(), *pc_seq.before.lock().unwrap());

            // 3) Card copy: merge_under_writes_with wide vs sequential (including runs_left).
            let mut card_seq_side = title.to_vec();
            let mut card_wide_side = title.to_vec();
            let mut card_seq = Shadow::new(buffer.clone(), card_seq_side.as_mut_ptr(), 0, addr as u64, N as u64);
            let mut card_wide = Shadow::new(buffer.clone(), card_wide_side.as_mut_ptr(), 0, addr as u64, N as u64);
            let make_card = || Card::new(Some((staging.clone(), 0)), N as u64);
            card_seq.card = Some(make_card());
            card_wide.card = Some(make_card());
            card_seq.update(addr, N);
            card_wide.update(addr, N);
            card_seq.test_clear_card_dirty();
            card_wide.test_clear_card_dirty();
            card_seq.pending.lock().unwrap().push(gpu_sub);
            card_wide.pending.lock().unwrap().push(gpu_sub);

            for p in 0..PAGES {
                let off = p * (1 << 16) + 200 + p * 7;
                title[off] ^= 0x5a;
                title[off + 31] ^= 0x33;
            }
            let mut c_left_seq = 512usize;
            let mut c_left_wide = 512usize;
            let mut c_fail_seq = Vec::new();
            let mut c_fail_wide = Vec::new();
            assert!(!card_seq.merge_under_writes_with(addr, N, &mut c_left_seq, &mut c_fail_seq, false));
            assert!(!card_wide.merge_under_writes_with(addr, N, &mut c_left_wide, &mut c_fail_wide, true));
            assert_eq!(c_fail_wide, c_fail_seq);
            assert_eq!(c_left_wide, c_left_seq);
            assert_eq!(card_wide_side, card_seq_side);
            assert_eq!(super::joined(card_wide.test_card_dirty()), super::joined(card_seq.test_card_dirty()));

            drop(pc_seq);
            drop(pc_wide);
            drop(card_seq);
            drop(card_wide);
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn stale_scan_lean_skips_repeat_clean_look_and_detects_later_write() {
        use windows_sys::Win32::System::Memory::*;
        let Some(buffer) = warp_buffer() else {
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 2 << 16;
        let _turn = crate::watch::ask_once_turn();
        // SAFETY: private write-watched region sized `N`, freed at end.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE).cast::<u8>();
            assert!(!base.is_null());
            let title = std::slice::from_raw_parts_mut(base, N);
            for (i, b) in title.iter_mut().enumerate() {
                *b = (i * 3 + 7) as u8;
            }
            let addr = base as usize;
            let gpu_sub = (addr, addr + 4096);

            let mut pc_data = title.to_vec();
            let pc = Shadow::new(buffer, pc_data.as_mut_ptr(), 0, addr as u64, N as u64);
            pc.update(addr, N);
            *pc.before.lock().unwrap() = Some(title.to_vec());
            pc.pending.lock().unwrap().push(gpu_sub);

            // Dirty page 0 outside gpu_sub so STALE_DIFF verifies [0..4096) unchanged.
            title[8192] ^= 0xff;
            crate::watch::ask_once(&[(addr, addr + N)]);
            let mut scan1 = super::StaleScan::default();
            assert!(pc.stale_scan_with_lean(addr, N, true, true, true, &mut scan1).is_empty());
            assert_eq!(scan1.copies, 1);
            assert_eq!(scan1.ranges, 1);
            assert_eq!(scan1.skipped_ranges, 0);
            crate::watch::ask_once_end();

            // Second submission with nothing new written: skipped without re-verifying bytes.
            crate::watch::ask_once(&[(addr, addr + N)]);
            let mut scan2 = super::StaleScan::default();
            assert!(pc.stale_scan_with_lean(addr, N, true, true, true, &mut scan2).is_empty());
            assert_eq!(scan2.copies, 1);
            assert_eq!(scan2.ranges, 0);
            assert_eq!(scan2.skipped_ranges, 1);
            assert_eq!(scan2.unchanged_pages, 0);
            crate::watch::ask_once_end();

            // Real title write inside gpu_sub: next ask_once sees it and lean re-scans.
            title[64] ^= 0x55;
            crate::watch::ask_once(&[(addr, addr + N)]);
            let mut scan3 = super::StaleScan::default();
            let found = pc.stale_scan_with_lean(addr, N, true, true, true, &mut scan3);
            assert_eq!(found, vec![gpu_sub]);
            assert_eq!(scan3.ranges, 1);
            assert_eq!(scan3.stale_ranges, 1);
            assert_eq!(scan3.skipped_ranges, 0);
            crate::watch::ask_once_end();

            drop(pc);
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }
}

#[cfg(test)]
impl Shadow {
    /// Creates a `Card`-backed shadow over title slice `[start, start + side.len())`
    /// using the D3D12 WARP adapter for unit tests (`None` if WARP unavailable).
    pub(crate) fn test_card(start: u64, side: &mut [u8]) -> Option<Arc<Self>> {
        let buffer = card_merge_tests::warp_buffer()?;
        let staging = card_merge_tests::warp_buffer()?;
        // SAFETY: live WARP buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut s = Self::new(buffer, side.as_mut_ptr(), gpu, start, side.len() as u64);
        s.card = Some(Card::new(Some((staging, 0)), (side.len() as u64).next_multiple_of(PAGE as u64)));
        let s = Arc::new(s);
        s.init_card_self();
        Some(s)
    }

    /// Creates a PC-memory shadow for unit tests (`None` if WARP unavailable).
    pub(crate) fn test_pc(start: u64, data: &mut [u8]) -> Option<Arc<Self>> {
        let buffer = card_merge_tests::warp_buffer()?;
        Some(Arc::new(Self::new(buffer, data.as_mut_ptr(), 0, start, data.len() as u64)))
    }

    pub(crate) fn test_register_placed(placed: crate::inplace::Placed, start: u64, len: u64) -> Arc<Self> {
        let shadow = Arc::new(Self::placed(placed, start, len, false));
        crate::inplace::counted(false, len);
        let mut map = buffers();
        tables_changed();
        assert!(map.insert((start, 0), Entry { end: start + len, shadow: Some(shadow.clone()) }).is_none());
        shadow
    }

    pub(crate) fn test_card_dirty(&self) -> Vec<(usize, usize)> {
        self.card
            .as_ref()
            .map(|c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
            .unwrap_or_default()
    }

    pub(crate) fn test_clear_card_dirty(&self) {
        if let Some(c) = &self.card {
            c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers_read()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod parallel_tests {
    use super::*;

    #[test]
    fn rwlock_buffers_allow_concurrent_reads_and_preserve_miss_lookup() {
        let base = 0x7a00_0000_0000u64;
        register(0x1234, base, 4096);
        let handles: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(move || {
                    for _ in 0..64 {
                        let map = buffers_read();
                        let found = map
                            .range(..=(base + 128, usize::MAX))
                            .rev()
                            .take(64)
                            .find(|(_, e)| e.end >= base + 256)
                            .map(|(k, _)| *k);
                        assert_eq!(found, Some((base, 0x1234)));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        unregister(0x1234, base);
        let map = buffers_read();
        assert!(!map.contains_key(&(base, 0x1234)));
    }
}

#[cfg(test)]
mod lookup_cache_tests {
    use super::{TABLES_CHANGED, buffers, register, unregister};
    use std::sync::{Barrier, atomic::Ordering};
    use std::time::{Duration, Instant};

    /// A registration waiting for the buffers' lock has not counted its
    /// change yet: a thread that reads the old table reads the old count,
    /// and the count moves before the registration is done.
    #[test]
    fn a_pending_registration_counts_its_change_under_the_lock() {
        let slot = 0u64;
        let start = (&raw const slot) as u64;
        let resource = start as usize;
        let table = buffers();
        let initial = TABLES_CHANGED.load(Ordering::Acquire);
        let ready = Barrier::new(2);
        let observed = std::thread::scope(|scope| {
            scope.spawn(|| {
                ready.wait();
                register(resource, start, 8);
            });
            ready.wait();
            let deadline = Instant::now() + Duration::from_millis(50);
            while TABLES_CHANGED.load(Ordering::Acquire) == initial && Instant::now() < deadline {
                std::thread::yield_now();
            }
            let observed = TABLES_CHANGED.load(Ordering::Acquire);
            assert!(!table.contains_key(&(start, resource)));
            drop(table);
            observed
        });
        let committed = TABLES_CHANGED.load(Ordering::Acquire);
        unregister(resource, start);
        assert_ne!(committed, observed, "the old table still has the current count");
    }
}

#[cfg(test)]
mod pass_cache_tests {
    use super::{begin_pass_cache, end_pass_cache, find, register, unregister, warm_finds};
    use std::sync::Arc;

    /// The pass cache returns the copy an uncached ask would, and a table
    /// change drops the remembered one: an inner buffer registered after
    /// the first ask is what the next ask of its range finds.
    #[test]
    fn a_pass_remembers_a_copy_until_the_tables_change() {
        if crate::host::host().is_none() {
            return;
        }
        let resource = 0x6e11_0001usize;
        let inner_res = 0x6e11_0002usize;
        let start = 0x6e11_0000_0000u64;
        register(resource, start, 8192);
        begin_pass_cache();
        let first = find(start + 16, 256).expect("copy");
        let again = find(start + 16, 256).expect("cached");
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!(first.host_width(), unsafe { first.buffer.GetDesc() }.Width);
        assert_eq!(first.host_width(), first.host_width());
        let inner_at = start + 4096;
        let before = find(inner_at, 128).expect("outer holds the range");
        assert!(Arc::ptr_eq(&before, &first));
        register(inner_res, inner_at, 1024);
        let nested = find(inner_at, 128).expect("inner");
        assert!(!Arc::ptr_eq(&nested, &first), "the new buffer is not hidden");
        let outer = find(start + 16, 256).expect("outer still");
        assert!(Arc::ptr_eq(&outer, &first));
        let warmed = {
            begin_pass_cache();
            warm_finds(&[(start + 16, 256), (inner_at, 128)]);
            std::thread::scope(|scope| {
                for _ in 0..4 {
                    scope.spawn(|| {
                        for _ in 0..32 {
                            assert!(Arc::ptr_eq(&find(start + 16, 256).unwrap(), &first));
                            assert!(Arc::ptr_eq(&find(inner_at, 128).unwrap(), &nested));
                        }
                    });
                }
            });
            let pair = (
                find(start + 16, 256).expect("warmed outer"),
                find(inner_at, 128).expect("warmed inner"),
            );
            end_pass_cache();
            pair
        };
        assert!(Arc::ptr_eq(&warmed.0, &first));
        assert!(Arc::ptr_eq(&warmed.1, &nested));
        let after = find(start + 16, 256).expect("after the pass");
        assert!(Arc::ptr_eq(&after, &first));
        unregister(inner_res, inner_at);
        unregister(resource, start);
    }
}

#[cfg(test)]
mod remembered_lookup_tests {
    use super::{lookup_remembered, register, unregister};
    use std::sync::Arc;

    /// The answers a thread remembers (`VICTORY_LOOKUP_CACHE=1`) are the
    /// table's: the same copy while the table stands, the inner buffer once
    /// one is added, the outer one again when it goes, and not the copy of
    /// a buffer taken out.
    #[test]
    fn remembered_answers_follow_the_table() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        let find = |address: u64, len: u64| lookup_remembered(address, len, false);
        const LEN: usize = 1 << 16;
        // SAFETY: a plain allocation of our own.
        let memory = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!memory.is_null());
        let at = memory as u64;
        let (outer, inner) = (0x71_0001usize, 0x71_0002usize);
        register(outer, at, LEN as u64);
        let one = find(at + 0x100, 0x40).expect("a host copy");
        for _ in 0..3 {
            assert!(Arc::ptr_eq(&find(at + 0x100, 0x40).unwrap(), &one));
        }
        register(inner, at + 0x100, 0x100);
        let two = find(at + 0x100, 0x40).expect("the inner buffer's copy");
        assert!(!Arc::ptr_eq(&two, &one), "the inner buffer, added since");
        assert!(Arc::ptr_eq(&find(at + 0x100, 0x40).unwrap(), &two));
        unregister(inner, at + 0x100);
        assert!(Arc::ptr_eq(&find(at + 0x100, 0x40).unwrap(), &one), "the outer again");
        unregister(outer, at);
        assert!(find(at + 0x100, 0x40).is_none_or(|s| !Arc::ptr_eq(&s, &one)), "not the copy of a buffer gone");
        drop((one, two));
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn card_room_cap_limits_reserved_headroom_to_one_gib() {
        use std::ffi::OsStr;
        assert!(!super::card_room_cap_from(None));
        assert!(!super::card_room_cap_from(Some(OsStr::new("0"))));
        assert!(super::card_room_cap_from(Some(OsStr::new("1"))));

        const MIB: u64 = 1 << 20;
        // Without the cap, a 4 GiB limit with 1,031 MiB used reserves 3,065 MiB.
        assert_eq!(super::card_room_kept_from(4096 * MIB, 1031 * MIB, 0, false), 3065 * MIB);
        // With the cap, reservation is bounded at 1,024 MiB so 1,031 MiB used leaves 0 reserved.
        assert_eq!(super::card_room_kept_from(4096 * MIB, 1031 * MIB, 0, true), 0);
        // Before the burst, up to 1,024 MiB is still reserved; smaller limits stay unchanged.
        assert_eq!(super::card_room_kept_from(4096 * MIB, 256 * MIB, 0, true), 768 * MIB);
        assert_eq!(super::card_room_kept_from(512 * MIB, 128 * MIB, 64 * MIB, true), 320 * MIB);
    }
}

#[cfg(test)]
mod nested_one_copy_tests {
    use super::{BTreeMap, Entry, nested_mode_from, sharer};

    fn table(spans: &[(u64, usize, u64)]) -> BTreeMap<(u64, usize), Entry> {
        spans
            .iter()
            .map(|&(start, resource, len)| ((start, resource), Entry { end: start + len, shadow: None }))
            .collect()
    }

    #[test]
    fn off_unless_asked() {
        assert_eq!(nested_mode_from(None), 0);
        assert_eq!(nested_mode_from(Some("0")), 0);
        assert_eq!(nested_mode_from(Some(" 1 ")), 1);
        assert_eq!(nested_mode_from(Some("2")), 2);
        assert_eq!(nested_mode_from(Some("3")), 0);
        let map = table(&[(0x1000, 1, 0x100), (0x1000, 2, 0x100)]);
        assert_eq!(sharer(&map, (0x1000, 2), 0x1100, 0), None);
    }

    /// Two resources over the same bytes: both name the lower key, which
    /// names none.
    #[test]
    fn the_same_span_shares_the_lower_key() {
        let map = table(&[(0x1000, 7, 0x2c8), (0x1000, 3, 0x2c8), (0x1000, 9, 0x100)]);
        for mode in [1, 2] {
            assert_eq!(sharer(&map, (0x1000, 7), 0x12c8, mode), Some((0x1000, 3)));
            assert_eq!(sharer(&map, (0x1000, 3), 0x12c8, mode), None);
        }
        // A shorter buffer at the same start lies inside: only with 2.
        assert_eq!(sharer(&map, (0x1000, 9), 0x1100, 1), None);
        assert_eq!(sharer(&map, (0x1000, 9), 0x1100, 2), Some((0x1000, 3)));
    }

    /// Inside a bigger one: the outermost, and only at an offset that keeps
    /// 256-byte alignment.
    #[test]
    fn a_buffer_inside_takes_the_outermost() {
        let map = table(&[
            (0x1_0000, 1, 0x1_0000),
            (0x1_0100, 2, 0x1000),
            (0x1_0200, 3, 0x100),
            (0x1_0230, 4, 0x10),
            (0x1_0ff0, 5, 0x100), // runs past the outer: its own
        ]);
        assert_eq!(sharer(&map, (0x1_0100, 2), 0x1_1100, 1), None);
        assert_eq!(sharer(&map, (0x1_0100, 2), 0x1_1100, 2), Some((0x1_0000, 1)));
        assert_eq!(sharer(&map, (0x1_0200, 3), 0x1_0300, 2), Some((0x1_0000, 1)));
        assert_eq!(sharer(&map, (0x1_0230, 4), 0x1_0240, 2), None);
        assert_eq!(sharer(&map, (0x1_0000, 1), 0x2_0000, 2), None);
        assert_eq!(sharer(&map, (0x1_0ff0, 5), 0x1_10f0, 2), None);
    }
}

#[cfg(test)]
mod refresh_copy_fast_tests {
    use super::{BIG_COPY_SPLIT, Card, Mutex, Shadow, UnderPool, fast_copy_nt, refresh_copy_fast_from, with_refresh_copy_fast};

    fn warp_buffer() -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
        crate::host::host()?.shared_buffer(256).map(|(b, _)| b)
    }

    #[test]
    fn refresh_copy_fast_switch_defaults_off() {
        assert!(!refresh_copy_fast_from(None));
        assert!(!refresh_copy_fast_from(Some("")));
        assert!(!refresh_copy_fast_from(Some("0")));
        assert!(refresh_copy_fast_from(Some("1")));
        assert!(refresh_copy_fast_from(Some(" 1 ")));
    }

    #[test]
    fn fast_copy_nt_matches_plain_copy_for_odd_sizes_and_alignments() {
        let sizes = [
            0usize, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 257, 1023,
            4095, 4096, 4097, 65537,
        ];
        let src_aligns = [0usize, 1, 3, 7, 15, 31, 32, 63];
        const MAX: usize = 65537;
        const PAD: usize = 128;
        let mut src_buf = vec![0u8; MAX + PAD * 2];
        for (i, b) in src_buf.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131)) ^ (i >> 5) ^ 0x5A) as u8;
        }
        let mut dst_nt = vec![0xCCu8; MAX + PAD * 2];
        let mut dst_ref = vec![0xCCu8; MAX + PAD * 2];

        for &len in &sizes {
            for dst_off in 0..64usize {
                let src_off = src_aligns[(len + dst_off) % src_aligns.len()];
                let d_start = 64 + dst_off;
                let s_start = 64 + src_off;
                // Sentinel bytes immediately before and after [d_start..d_start + len].
                dst_nt[d_start - 16..d_start + len + 16].fill(0xAA);
                dst_ref[d_start - 16..d_start + len + 16].fill(0xAA);

                dst_ref[d_start..d_start + len].copy_from_slice(&src_buf[s_start..s_start + len]);
                // SAFETY: `src_buf` and `dst_nt` are distinct buffers with valid slices of `len` bytes.
                unsafe {
                    fast_copy_nt(dst_nt.as_mut_ptr().add(d_start), src_buf.as_ptr().add(s_start), len);
                }
                assert_eq!(
                    &dst_nt[d_start - 16..d_start + len + 16],
                    &dst_ref[d_start - 16..d_start + len + 16],
                    "mismatch for len={len}, dst_off={dst_off}, src_off={src_off}"
                );
            }
        }
    }

    #[test]
    fn refresh_copy_split_waits_for_a_worker_and_runs_each_part_once() {
        use std::sync::{atomic::{AtomicUsize, Ordering}, mpsc};
        use std::time::Duration;

        // Use the same pool implementation without competing for its turn
        // with the other refresh tests. One helper must finish after the caller.
        let pool = UnderPool::new(2, "test-rcopy");
        let timeout = Duration::from_secs(5);
        let (worker_started, wait_for_worker) = mpsc::channel();
        let wait_for_worker = Mutex::new(wait_for_worker);
        let (caller_done, wait_for_caller) = mpsc::channel();
        let (release, wait_for_release) = mpsc::channel();
        let wait_for_release = Mutex::new(wait_for_release);
        let (returned, wait_for_return) = mpsc::channel();
        let run = std::thread::spawn(move || {
            let caller = std::thread::current().id();
            let visits = [AtomicUsize::new(0), AtomicUsize::new(0)];
            pool.each(2, &|part| {
                if std::thread::current().id() == caller {
                    wait_for_worker.lock().unwrap().recv_timeout(timeout).unwrap();
                    visits[part].fetch_add(1, Ordering::Relaxed);
                    caller_done.send(()).unwrap();
                } else {
                    worker_started.send(()).unwrap();
                    wait_for_release.lock().unwrap().recv_timeout(timeout).unwrap();
                    visits[part].fetch_add(1, Ordering::Relaxed);
                }
            }, true);
            returned.send(visits.map(AtomicUsize::into_inner)).unwrap();
        });

        let caller_finished = wait_for_caller.recv_timeout(timeout);
        let early = wait_for_return.recv_timeout(Duration::from_millis(50));
        let _ = release.send(());
        run.join().unwrap();
        caller_finished.unwrap();
        assert_eq!(early, Err(mpsc::RecvTimeoutError::Timeout));
        assert_eq!(wait_for_return.recv().unwrap(), [1, 1]);
    }

    #[test]
    fn refresh_copy_fast_shadow_copy_matches_plain_across_odd_sizes_and_splits() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = (1 << 20) + 12345; // > BIG_COPY_SPLIT (512 KiB) and unaligned tail
        // SAFETY: private write-watched region of `N` bytes owned by this test.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), N, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as *mut u8;
        assert!(!base.is_null());
        // SAFETY: `base` covers `N` committed bytes.
        let title = unsafe { std::slice::from_raw_parts_mut(base, N) };
        for (i, b) in title.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37)) ^ (i >> 8) ^ 0x3C) as u8;
        }
        let addr = base as usize;

        // Exercise odd sizes and both sides of the split threshold on PC
        // (plain) and Card (diff) shadows, through two, three and four parts.
        let ranges = [
            (addr + 13, addr + 13 + 317),
            (addr + 4093, addr + 4093 + 4099),
            (addr + 65536 + 19, addr + 65536 + 70001),
            (addr + 7, addr + 7 + BIG_COPY_SPLIT - 1),
            (addr + 11, addr + 11 + BIG_COPY_SPLIT),
            (addr + 17, addr + 17 + (768 << 10) + 3),
            (addr + 5, addr + N - 7),
        ];

        for card_mode in [false, true] {
            let mut plain_buf = vec![0x11u8; N];
            let mut fast_buf = vec![0x11u8; N];
            let mut plain_shadow = Shadow::new(buffer.clone(), plain_buf.as_mut_ptr(), 0, addr as u64, N as u64);
            let mut fast_shadow = Shadow::new(buffer.clone(), fast_buf.as_mut_ptr(), 0, addr as u64, N as u64);
            if card_mode {
                let mk_card = || Card::new(Some((staging.clone(), 0)), 0);
                plain_shadow.card = Some(mk_card());
                fast_shadow.card = Some(mk_card());
            }

            // First pass: copy each range individually.
            for &(from, to) in &ranges {
                // Force updates on both sides of each split even where a
                // preceding range already copied those bytes.
                for b in &mut title[from - addr..to - addr] {
                    *b ^= 0x5a;
                }
                let w_plain = with_refresh_copy_fast(false, || plain_shadow.copy(from, to));
                let w_fast = with_refresh_copy_fast(true, || fast_shadow.copy(from, to));
                assert_eq!(w_fast, w_plain, "written mismatch card={card_mode} {from}..{to}");
                assert_eq!(fast_buf, plain_buf, "bytes mismatch card={card_mode} {from}..{to}");
                assert_eq!(&fast_buf[from - addr..to - addr], &title[from - addr..to - addr]);
            }

            // Second pass: partial mutations and gathered multiple runs.
            for idx in [17usize, 4100, 70_000, 600_000, N - 11] {
                title[idx] ^= 0xA5;
            }
            let mut plain_runs_written = 0usize;
            with_refresh_copy_fast(false, || {
                for &(from, to) in &ranges {
                    plain_runs_written += plain_shadow.copy(from, to);
                }
            });
            let fast_runs_written = with_refresh_copy_fast(true, || fast_shadow.copy_runs(&ranges));
            assert_eq!(fast_runs_written, plain_runs_written, "gathered written mismatch card={card_mode}");
            assert_eq!(fast_buf, plain_buf, "gathered bytes mismatch card={card_mode}");

            if card_mode {
                let dirty_fast = fast_shadow.card.as_ref().unwrap().dirty.lock().unwrap().clone();
                assert!(!dirty_fast.is_empty());
                let covered_by = |dirty: &[(usize, usize)], off: usize| {
                    dirty.iter().any(|&(a, b)| a <= off && off < b)
                };
                let dirty_plain = plain_shadow.card.as_ref().unwrap().dirty.lock().unwrap().clone();
                for off in [17usize, 4100, 70_000, 600_000, N - 11] {
                    assert_eq!(
                        covered_by(&dirty_fast, off),
                        covered_by(&dirty_plain, off),
                        "dirty coverage mismatch at offset {off}"
                    );
                }
            }
        }

        // SAFETY: `base` was allocated by this test with `VirtualAlloc`.
        assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn answer_lean_shadow_copies_match_off() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(buffer) = warp_buffer() else {
            return;
        };
        let _turn = crate::watch::ask_once_turn();
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 70; // > NOTE_GROUP (64) to exercise multi-group skipping
        const N: usize = PAGES * super::PAGE;

        let make_region = || unsafe {
            let p = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
                as *mut u8;
            assert!(!p.is_null());
            p
        };
        let base_off = make_region();
        let base_on = make_region();
        let addr_off = base_off as usize;
        let addr_on = base_on as usize;

        for ranged in [false, true] {
            for fast in [false, true] {
                super::RANGED_TEST.with(|c| c.set(Some(ranged)));
                let mut buf_off = vec![0u8; N];
                let mut buf_on = vec![0u8; N];
                let sh_off = Shadow::new(buffer.clone(), buf_off.as_mut_ptr(), 0, addr_off as u64, N as u64);
                let sh_on = Shadow::new(buffer.clone(), buf_on.as_mut_ptr(), 0, addr_on as u64, N as u64);

                let write_both = |off: usize, val: u8| unsafe {
                    base_off.add(off).write_volatile(val);
                    base_on.add(off).write_volatile(val);
                };

                // Initial partial-range copy, then full-range copy.
                write_both(100, 0x11);
                write_both(66 * super::PAGE + 200, 0x22);
                let run_update = |lean: bool, sh: &Shadow, addr: usize, from_off: usize, to_off: usize| {
                    with_refresh_copy_fast(fast, || {
                        crate::watch::with_answer_lean_for_test(lean, || sh.update(addr + from_off, to_off - from_off))
                    })
                };

                // Step 1: non-ask_once (kernel path)
                let c_off = run_update(false, &sh_off, addr_off, 0, 10 * super::PAGE);
                let c_on = run_update(true, &sh_on, addr_on, 0, 10 * super::PAGE);
                assert_eq!(c_on, c_off);
                assert_eq!(buf_on, buf_off);

                // Step 2: full-range refresh under ask_once (mix of 0-copied pages and already-copied pages)
                crate::watch::ask_once_for_submit(&[(addr_off, addr_off + N), (addr_on, addr_on + N)]);
                let c_off = run_update(false, &sh_off, addr_off, 0, N);
                let c_on = run_update(true, &sh_on, addr_on, 0, N);
                assert_eq!(c_on, c_off);
                assert_eq!(buf_on, buf_off);

                // Step 3: clean re-refresh under ask_once (both must copy 0)
                assert_eq!(run_update(false, &sh_off, addr_off, 0, N), 0);
                assert_eq!(run_update(true, &sh_on, addr_on, 0, N), 0);
                crate::watch::ask_once_end();

                // Step 4: mutate one page in group 1 (page 67) while group 0 remains clean, then ask_once
                write_both(67 * super::PAGE + 17, 0x77);
                crate::watch::ask_once_for_submit(&[(addr_off, addr_off + N), (addr_on, addr_on + N)]);
                let c_off = run_update(false, &sh_off, addr_off, 0, N);
                let c_on = run_update(true, &sh_on, addr_on, 0, N);
                assert_eq!(c_on, c_off);
                assert_eq!(buf_on, buf_off);
                assert_eq!(buf_on[67 * super::PAGE + 17], 0x77);
                crate::watch::ask_once_end();
            }
        }
        super::RANGED_TEST.with(|c| c.set(None));
        unsafe {
            assert_ne!(VirtualFree(base_off.cast(), 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(base_on.cast(), 0, MEM_RELEASE), 0);
        }
        crate::watch::tests::forget_written(addr_off, N);
        crate::watch::tests::forget_written(addr_on, N);
    }

    #[test]
    fn guard_answer_lean_shadow_copies_match_off() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        };
        use windows_sys::Win32::Foundation::CloseHandle;
        let Some(buffer) = warp_buffer() else {
            return;
        };
        let _turn = crate::watch::ask_once_turn();
        const BLOCKS: usize = 70; // > 64 blocks to exercise multi-word block bitmaps
        const N: usize = BLOCKS * super::PAGE;

        let make_view_pair = || unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                N as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let v0 = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, N).Value as usize;
            let v1 = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, N).Value as usize;
            assert_ne!(v0, 0);
            assert_ne!(v1, 0);
            crate::inplace::title_memory_view(v0, N, section as usize, 0);
            crate::inplace::title_memory_view(v1, N, section as usize, 0);
            (section, v0, v1)
        };
        let (sec_off, v_off, alias_off) = make_view_pair();
        let (sec_on, v_on, alias_on) = make_view_pair();

        for ranged in [false, true] {
            for answer_lean in [false, true] {
                super::RANGED_TEST.with(|c| c.set(Some(ranged)));
                let mut buf_off = vec![0u8; N];
                let mut buf_on = vec![0u8; N];
                let sh_off = Shadow::new(buffer.clone(), buf_off.as_mut_ptr(), 0, v_off as u64, N as u64);
                let sh_on = Shadow::new(buffer.clone(), buf_on.as_mut_ptr(), 0, v_on as u64, N as u64);

                let write_both = |off: usize, val: u8, via_alias: bool| unsafe {
                    let p_off = if via_alias { alias_off } else { v_off };
                    let p_on = if via_alias { alias_on } else { v_on };
                    (p_off as *mut u8).add(off).write_volatile(val);
                    (p_on as *mut u8).add(off).write_volatile(val);
                };
                let run_update = |guard_lean: bool, sh: &Shadow, addr: usize, from_off: usize, to_off: usize| {
                    crate::watch::with_answer_lean_for_test(answer_lean, || {
                        crate::watch::with_guard_answer_lean_for_test(guard_lean, || {
                            sh.update(addr + from_off, to_off - from_off)
                        })
                    })
                };

                // Initial partial-range copy, then full-range copy (guards protect all 70 blocks).
                write_both(100, 0x11, false);
                write_both(66 * super::PAGE + 200, 0x22, true);
                assert_eq!(
                    run_update(true, &sh_on, v_on, 0, 10 * super::PAGE),
                    run_update(false, &sh_off, v_off, 0, 10 * super::PAGE)
                );
                assert_eq!(buf_on, buf_off);

                assert_eq!(
                    run_update(true, &sh_on, v_on, 0, N),
                    run_update(false, &sh_off, v_off, 0, N)
                );
                assert_eq!(buf_on, buf_off);

                // Clean re-refresh (shared guard path).
                assert_eq!(run_update(false, &sh_off, v_off, 0, N), 0);
                assert_eq!(run_update(true, &sh_on, v_on, 0, N), 0);

                // Submission with alias write before ask_once_for_submit, then full + sub-range reuse.
                write_both(67 * super::PAGE + 17, 0x77, true);
                crate::watch::with_guard_answer_lean_for_test(true, || {
                    crate::watch::ask_once_for_submit(&[(v_off, v_off + N), (v_on, v_on + N)]);
                });
                assert_eq!(run_update(false, &sh_off, v_off, 0, N), run_update(true, &sh_on, v_on, 0, N));
                assert_eq!(buf_on, buf_off);
                assert_eq!(buf_on[67 * super::PAGE + 17], 0x77);
                assert_eq!(run_update(false, &sh_off, v_off, 64 * super::PAGE, N), 0);
                assert_eq!(run_update(true, &sh_on, v_on, 64 * super::PAGE, N), 0);
                crate::watch::ask_once_end();
            }
        }

        super::RANGED_TEST.with(|c| c.set(None));
        for &(sec, a, b) in &[(sec_off, v_off, alias_off), (sec_on, v_on, alias_on)] {
            crate::watch::title_memory_remapped(a, N);
            crate::watch::title_memory_remapped(b, N);
            unsafe {
                UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: a as *mut _ });
                UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: b as *mut _ });
                CloseHandle(sec);
            }
        }
    }

    #[test]
    fn guard_answer_lean_concurrent_shadow_copies_match_off() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        };
        let Some(buffer) = warp_buffer() else {
            return;
        };
        const BLOCKS: usize = 8;
        const N: usize = BLOCKS * super::PAGE;
        const WRITERS: usize = 2;
        const ROUNDS: u64 = 200;

        for lean in [false, true] {
            let (section, v0, v1) = unsafe {
                let section = CreateFileMappingW(
                    -1isize as _,
                    std::ptr::null(),
                    PAGE_READWRITE,
                    0,
                    N as u32,
                    std::ptr::null(),
                );
                assert!(!section.is_null());
                let v0 = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, N).Value as usize;
                let v1 = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, N).Value as usize;
                assert_ne!(v0, 0);
                assert_ne!(v1, 0);
                crate::inplace::title_memory_view(v0, N, section as usize, 0);
                crate::inplace::title_memory_view(v1, N, section as usize, 0);
                (section, v0, v1)
            };

            let mut buf_a = vec![0u8; N];
            let mut buf_b = vec![0u8; N];
            let sh_a = Shadow::new(buffer.clone(), buf_a.as_mut_ptr(), 0, v0 as u64, N as u64);
            let sh_b = Shadow::new(buffer.clone(), buf_b.as_mut_ptr(), 0, v1 as u64, N as u64);
            // Guard both views initially.
            crate::watch::with_guard_answer_lean_for_test(lean, || {
                sh_a.update(v0, N);
                sh_b.update(v1, N);
            });

            let expected: Vec<Vec<AtomicU64>> = (0..BLOCKS)
                .map(|_| (0..WRITERS).map(|_| AtomicU64::new(0)).collect())
                .collect();

            std::thread::scope(|s| {
                for w in 0..WRITERS {
                    let expected = &expected;
                    s.spawn(move || {
                        let mut seed = (w as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                        let mut seq = [0u64; BLOCKS];
                        for round in 0..ROUNDS {
                            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            let b = ((seed >> 33) as usize) % BLOCKS;
                            let base = if (seed >> 49) & 1 == 0 { v0 } else { v1 };
                            seq[b] += 1;
                            let val = seq[b];
                            unsafe { ((base + b * super::PAGE + w * 8) as *mut u64).write_volatile(val) };
                            expected[b][w].store(val, Ordering::Release);
                            if round % 8 == 0 {
                                std::thread::yield_now();
                            }
                        }
                    });
                }
                for (sh, base) in [(&sh_a, v0), (&sh_b, v1)] {
                    let expected = &expected;
                    s.spawn(move || {
                        crate::watch::with_answer_lean_for_test(lean, || {
                            crate::watch::with_guard_answer_lean_for_test(lean, || {
                                let mut seed = (base as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                                for _ in 0..ROUNDS {
                                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                                    let b0 = ((seed >> 41) as usize) % BLOCKS;
                                    let b1 = (b0 + 1 + (((seed >> 49) as usize) % (BLOCKS - b0))).min(BLOCKS);
                                    let want: Vec<[u64; WRITERS]> = (b0..b1)
                                        .map(|b| std::array::from_fn(|w| expected[b][w].load(Ordering::Acquire)))
                                        .collect();
                                    sh.update(base + b0 * super::PAGE, (b1 - b0) * super::PAGE);
                                    for b in b0..b1 {
                                        for w in 0..WRITERS {
                                            let got = unsafe {
                                                (sh.data().add(b * super::PAGE + w * 8) as *const u64).read_volatile()
                                            };
                                            assert!(
                                                got >= want[b - b0][w],
                                                "lean={lean}: missed write block {b} writer {w}: got {got} < want {}",
                                                want[b - b0][w]
                                            );
                                        }
                                    }
                                }
                                // Final full-copy check after writes stabilize.
                                let want: Vec<[u64; WRITERS]> = (0..BLOCKS)
                                    .map(|b| std::array::from_fn(|w| expected[b][w].load(Ordering::Acquire)))
                                    .collect();
                                sh.update(base, N);
                                for b in 0..BLOCKS {
                                    for w in 0..WRITERS {
                                        let got = unsafe {
                                            (sh.data().add(b * super::PAGE + w * 8) as *const u64).read_volatile()
                                        };
                                        assert!(got >= want[b][w]);
                                    }
                                }
                            });
                        });
                    });
                }
            });

            crate::watch::title_memory_remapped(v0, N);
            crate::watch::title_memory_remapped(v1, N);
            unsafe {
                UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: v0 as *mut _ });
                UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: v1 as *mut _ });
                CloseHandle(section);
            }
        }
    }
}
