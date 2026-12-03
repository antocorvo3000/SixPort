//! Compiled host pipelines kept on disk, and the title pipelines worth
//! starting early (decision 0007, "Pipeline cache").
//!
//! 1. Every host pipeline goes into the host's pipeline library, named by
//!    a hash of all that its host description holds (the translated
//!    shaders' code, which changes when a translation does, our root
//!    signature, the graphics state). The library is saved under the cache
//!    folder; the host refuses a library of another adapter or driver, and
//!    an entry whose description differs, so neither is ever used.
//! 2. The title pipelines a run drew or dispatched with are listed by a key
//!    known when the title creates them (their shader containers and
//!    graphics state); the next run hands those to the workers at
//!    creation, during loading.
//!
//! Library calls overlap: the host documents the library as safe to use
//! from several threads ("The pipeline library is thread-safe to use, and
//! will internally synchronize as necessary", `CreatePipelineLibrary`,
//! Thread Safety), with one exception kept here: two loads of the same
//! pipeline are made one after the other ([`same_name`]). Warm holds that
//! lock through creation and store as well so aliases of one host pipeline
//! all get a library hit after the first store. Under one lock of
//! ours for every call, the eight workers made pipelines one at a time:
//! 87 to 96 of 110 looks at each worker found it waiting for that lock
//! (run 49), and an earlier run's 2,300 pipelines, all in the library, were
//! still being loaded 46 s into the opening cutscene.
//! `VICTORY_LIBRARY_LOCK=1`: one call at a time, as before.
//!
//! The library's file is mapped, not read into memory ([`Blob`]): the host
//! keeps pointing into the bytes it was made from for as long as it lives,
//! and read into a buffer they were 1,352 MB of the process's own memory
//! for the whole run (run 60), all of it in physical memory. Mapped, the
//! pages are the file's: only those the host reads are in memory, and the
//! system can drop them without writing them anywhere. A save writes the
//! new library through a mapping of the new file in the same way (a buffer
//! of the library's size was made, filled and written out at each save).
//! `VICTORY_LIBRARY_MAP=0`: read and written through buffers, as before.
//!
//! The mapped file's handle stays open for as long as the mapping lives
//! ([`holds`]). A save renames the new library over the file this run has
//! mapped, and with the handle closed Windows then gives up the old file's
//! contents: every page of the mapping that is not in memory at that
//! moment, or leaves memory later (the trim below, or Windows taking pages
//! back), reads as zeros from then on. The host's library reads such pages
//! as stored pipelines; the driver, handed a pipeline of zeros, removes the
//! device with DXGI_ERROR_DRIVER_INTERNAL_ERROR (runs 72, 73 and 82, each
//! within 5 ms of the first library call after a save and a trim; and the
//! library run 77 saved from such pages was refused by run 78). Measured
//! with a 64 MB file written past the system's cache, mapped and replaced:
//! 16,352 of 16,384 pages read zeros with the handle closed, none with it
//! open (the test below). `VICTORY_LIBRARY_HANDLE=0`: closed, as before.
//!
//! A save holds the library alone while it asks the size of and writes out
//! all of it (1.3 to 1.5 GB), and a pipeline made meanwhile waited to be
//! stored before it was handed out; saves also ran on the pipeline workers.
//! `VICTORY_LIBRARY_STORE_LATER=1` hands a newly made pipeline out at once
//! and batches both storing into the library and saving on a background
//! thread (`victory-library-save`), so neither a frame nor pipeline
//! creation waits. Off by default: as before.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HSTRING, Interface, PCWSTR};

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the pipeline library and the early list in `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

pub(super) fn folder() -> Option<&'static std::path::Path> {
    DIR.get().map(PathBuf::as_path)
}

/// Host pipelines created, loaded from the library, and title pipelines
/// started at creation, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);
pub(crate) static EARLY: AtomicU64 = AtomicU64::new(0);
/// For the memory lines: the bytes of the library's file, kept in memory
/// while the library lives, and the bytes the last save wrote (a buffer of
/// that size is made, filled and written every time pipelines were added,
/// at most every 20 s).
pub(crate) static BLOB: AtomicU64 = AtomicU64::new(0);
pub(crate) static SAVED: AtomicU64 = AtomicU64::new(0);

/// Whether the library's file is mapped ([`Blob`]) and saved through a
/// mapping. On by default; `VICTORY_LIBRARY_MAP=0` uses buffers, as before.
fn mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_MAP").is_none_or(|v| v != "0"))
}

/// Whether the mapped library file's handle is kept open while it is
/// mapped (see the module's notes: without it a save in the same run turns
/// the mapping's pages into zeros as they leave memory). On by default;
/// `VICTORY_LIBRARY_HANDLE=0` closes it after mapping, as before.
fn holds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_HANDLE").is_none_or(|v| v != "0"))
}

/// A whole file mapped into memory: read-only (the library's file) or
/// writable (the file a save fills). Unmapped when dropped.
struct Mapped {
    at: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    /// The file, for a mapping made by [`Mapped::open`] ([`holds`]): open
    /// until after the view is unmapped, so that the file a rename took
    /// the name from keeps its contents for the view.
    _file: Option<std::fs::File>,
}

impl Mapped {
    /// Maps `file` (`len` bytes, not zero) for reading, or for reading and
    /// writing.
    fn map(file: &std::fs::File, len: usize, write: bool) -> Option<Mapped> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, PAGE_READONLY, PAGE_READWRITE,
        };
        if len == 0 {
            return None;
        }
        // SAFETY: a file we hold open; the view keeps the file's pages
        // after the mapping object and the file are closed.
        let at = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                if write { PAGE_READWRITE } else { PAGE_READONLY },
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return None;
            }
            let at = MapViewOfFile(mapping, if write { FILE_MAP_WRITE } else { FILE_MAP_READ }, 0, 0, 0);
            CloseHandle(mapping);
            at
        };
        (!at.Value.is_null()).then_some(Mapped { at, len, _file: None })
    }

    /// The file at `path`, mapped for reading; `None` if it is not there,
    /// is empty or cannot be mapped.
    fn open(path: &std::path::Path) -> Option<Mapped> {
        Mapped::open_holding(path, holds())
    }

    /// As [`Mapped::open`]; `hold` says whether the file stays open with
    /// the mapping.
    fn open_holding(path: &std::path::Path, hold: bool) -> Option<Mapped> {
        // Opened as the standard library opens a file to read: others may
        // read, write, rename and delete it meanwhile, so a save still
        // renames the new library over this one.
        let file = std::fs::File::open(path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        let mut mapped = Mapped::map(&file, len, false)?;
        if hold {
            mapped._file = Some(file);
        }
        Some(mapped)
    }

    /// A new file of `len` bytes at `path` (replacing what is there),
    /// mapped for writing.
    fn create(path: &std::path::Path, len: usize) -> Option<Mapped> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .ok()?;
        file.set_len(len as u64).ok()?;
        Mapped::map(&file, len, true)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the view holds `len` readable bytes until dropped.
        unsafe { std::slice::from_raw_parts(self.at.Value.cast(), self.len) }
    }

    /// Only for a view made by [`Mapped::create`].
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: a writable view of `len` bytes, ours alone.
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: our view.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.at) };
    }
}

/// The bytes a library is made from: the host reads them for as long as
/// the library lives, so they are kept beside it.
enum Blob {
    /// No file (an empty library).
    None,
    /// The file read into memory (`VICTORY_LIBRARY_MAP=0`, tests, or a file
    /// that could not be mapped).
    Held(Vec<u8>),
    /// The file itself, mapped.
    Mapped(Mapped),
}

impl Blob {
    /// The library file in `dir`: a library a save left beside it
    /// ([`NEXT_FILE`]) takes its place first.
    fn of(dir: &std::path::Path) -> Blob {
        let path = dir.join(LIBRARY_FILE);
        let next = dir.join(NEXT_FILE);
        if next.exists() && std::fs::rename(&next, &path).is_err() {
            tracing::warn!("the host pipeline library saved last could not take the old one's place");
        }
        if mapped()
            && let Some(file) = Mapped::open(&path)
        {
            return Blob::Mapped(file);
        }
        match std::fs::read(&path) {
            Ok(bytes) if !bytes.is_empty() => Blob::Held(bytes),
            _ => Blob::None,
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Blob::None => &[],
            Blob::Held(bytes) => bytes,
            Blob::Mapped(file) => file.bytes(),
        }
    }
}

/// The mapped library file's view (address, bytes; 0: not mapped), when a
/// pipeline was last loaded from the library (`crate::host::now_ms`), and
/// whether the view's pages were let go since ([`trim`]).
static VIEW: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];
static LOADED_AT: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicBool = AtomicBool::new(false);
/// The bytes of the view let go so far, for the memory line.
pub(crate) static TRIMMED_BYTES: AtomicU64 = AtomicU64::new(0);
/// When the view's pages were last let go (`crate::host::now_ms`), and how
/// often and when a save of this run last renamed a new library over the
/// mapped file: for [`removal_note`].
static TRIMMED_AT: AtomicU64 = AtomicU64::new(0);
static REPLACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The library calls running now: thread, what (load, make, store,
/// serialise), the pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// A library call of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the library calls
/// running at that moment, whether this run replaced the mapped file and
/// let its pages go, and how many pages of the mapping read as zeros now.
/// A library holds no page of zeros (the 259 MB one of run 83 has no run of
/// 2,048 zero bytes): each such page is one whose contents were lost (see
/// the module's notes), and a pipeline stored there is what the driver was
/// handed.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipeline library: ");
    {
        let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        if calls.is_empty() {
            text.push_str("no call running");
        }
        for (i, (thread, what, name, since)) in calls.iter().enumerate() {
            let _ = write!(
                text,
                "{}{what} of {name} running for {:.1} ms on thread {thread}",
                if i == 0 { "" } else { ", " },
                now.saturating_sub(*since) as f64 / 1000.0
            );
        }
    }
    let (at, len) = (VIEW[0].load(Ordering::Relaxed), VIEW[1].load(Ordering::Relaxed));
    if at == 0 {
        text.push_str("; its file is not mapped");
        return text;
    }
    let ago = |ms: u64| crate::host::now_ms().saturating_sub(ms) as f64 / 1000.0;
    let _ = write!(
        text,
        "; its file is mapped ({len} bytes), the handle {}",
        if holds() { "kept open" } else { "closed (VICTORY_LIBRARY_HANDLE=0)" }
    );
    match REPLACED[0].load(Ordering::Relaxed) {
        0 => text.push_str("; this run has not replaced the file"),
        n => {
            let _ = write!(
                text,
                "; this run replaced the file under the mapping {n} times, last {:.1} s ago",
                ago(REPLACED[1].load(Ordering::Relaxed))
            );
        }
    }
    if TRIMMED_BYTES.load(Ordering::Relaxed) > 0 {
        let _ = write!(text, "; its pages were last let go {:.1} s ago", ago(TRIMMED_AT.load(Ordering::Relaxed)));
    }
    // Within two seconds: pages not in memory come from the disk.
    let started = std::time::Instant::now();
    // SAFETY: the view lives as long as the library, which is never dropped.
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
    let (mut zero, mut looked, mut first) = (0u64, 0u64, None);
    for (n, page) in bytes.chunks(4096).enumerate() {
        if n % 4096 == 0 && started.elapsed() > std::time::Duration::from_secs(2) {
            break;
        }
        looked += 1;
        if page.iter().all(|&b| b == 0) {
            zero += 1;
            if first.is_none() {
                first = Some(n);
            }
        }
    }
    let _ = write!(text, "; {zero} of the {looked} pages looked at read as zeros now");
    if let Some(first) = first {
        let _ = write!(text, " (the first is page {first}): the library's contents were lost there");
    }
    text
}

/// Lets the mapped library file's pages go from the process's memory once
/// no pipeline has been loaded for ten seconds. The host reads nearly the
/// whole file while the early pipelines load (run 65: all 1,490 MB of it
/// were in the process's memory a minute in, and 1,300 MB still at the
/// end, on a PC with 2 GB free); after that it reads the file again only
/// when a new pipeline loads. Pages let go stay in Windows' file cache
/// while nothing else wants the memory, and come back on the next read.
/// Called once a second by the sweep; does its work on a thread of its own
/// (hundreds of thousands of pages), once after each burst of loads.
/// `VICTORY_LIBRARY_TRIM=0`: the pages stay until Windows takes them.
pub(crate) fn trim() {
    static ON: OnceLock<bool> = OnceLock::new();
    let (at, len) = (VIEW[0].load(Ordering::Relaxed), VIEW[1].load(Ordering::Relaxed));
    if at == 0
        || TRIMMED.load(Ordering::Relaxed)
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_TRIM").is_none_or(|v| v != "0"))
    {
        return;
    }
    let quiet_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    if crate::host::now_ms() < LOADED_AT.load(Ordering::Relaxed) + quiet_ms
        || TRIMMED.swap(true, Ordering::Relaxed)
    {
        return;
    }
    let work = move || {
        // SAFETY: the view lives as long as the library, which is never
        // dropped. Unlocking pages that are not locked fails, as expected,
        // and takes them out of the working set: the documented way to let
        // pages of a mapped file go.
        unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(at as *const _, len) };
        TRIMMED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        TRIMMED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        crate::host::trail(|| format!("pipeline library: the mapped file's pages let go from memory ({len} bytes)"));
    };
    if std::thread::Builder::new().name("victory-library-trim".into()).spawn(work).is_err() {
        TRIMMED.store(false, Ordering::Relaxed);
    }
}

struct Library {
    library: ID3D12PipelineLibrary1,
    /// The blob the library was made from: it must outlive the library.
    _blob: Blob,
    /// Pipelines stored since the last save.
    added: AtomicU64,
    /// Stores share it and a save takes it alone: the size the library
    /// asks for must still be its size when it is written out.
    saving: RwLock<()>,
}

// SAFETY: D3D12 objects are free-threaded, and the library synchronises
// its own calls (see the module's notes); what it does not, two loads of
// one name, is serialised by `same_name`.
unsafe impl Send for Library {}
// SAFETY: as above; the other fields are an atomic and a lock.
unsafe impl Sync for Library {}

/// Held by a load of the pipeline named `name`: loads of the same name
/// wait for each other (such a load may change that pipeline's entry).
/// Warm also uses it to keep a second compiler from trying to store the
/// same name before the first one finishes. Names share 64 locks.
fn same_name(name: &str) -> MutexGuard<'static, ()> {
    // Many locks: the warm holds one through a whole compile, and with 64
    // two threads met on a lock that was not their name's a third of their
    // time (2,000 heavy pipelines, 18 threads: 1,087 s of 3,100 waiting).
    static LOADING: [Mutex<()>; 4096] = [const { Mutex::new(()) }; 4096];
    let at = name.bytes().fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(usize::from(b)));
    LOADING[at % LOADING.len()].lock().unwrap_or_else(|e| e.into_inner())
}

/// With `VICTORY_LIBRARY_LOCK=1`: held by every library call, as before.
fn one_call() -> Option<MutexGuard<'static, ()>> {
    static ON: OnceLock<bool> = OnceLock::new();
    static CALLING: Mutex<()> = Mutex::new(());
    ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_LOCK").is_some_and(|v| v == "1"))
        .then(|| CALLING.lock().unwrap_or_else(|e| e.into_inner()))
}

const LIBRARY_FILE: &str = "host-pipelines.bin";
/// A saved library that could not replace [`LIBRARY_FILE`] while this run
/// had it mapped (a system that refuses to replace a mapped file): the next
/// start renames it over the library first ([`Blob::of`]).
const NEXT_FILE: &str = "host-pipelines.next";
const EARLY_FILE: &str = "early-pipelines.txt";
/// Title pipelines listed for an early start, at most.
const EARLY_MAX: usize = 8192;

/// The library, opened on first use (`None` inside: not opened yet).
static LIBRARY: Mutex<Option<Option<Arc<Library>>>> = Mutex::new(None);
// Warm has a single writer and reports a pipeline ready only after it can
// be found in this library or has been stored successfully.
static WARMING: AtomicBool = AtomicBool::new(false);

fn library() -> Option<Arc<Library>> {
    LIBRARY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(|| {
            let library = open_from_disk();
            if library.is_none() {
                tracing::warn!("no host pipeline library: pipelines are not kept");
            }
            library
        })
        .clone()
}

fn open_from_disk() -> Option<Arc<Library>> {
    let device = crate::host::host()?.device.cast::<ID3D12Device1>().ok()?;
    let blob = DIR.get().map_or(Blob::None, |d| Blob::of(d));
    open(&device, blob).map(Arc::new)
}

pub(super) fn begin_warming() -> std::io::Result<()> {
    if library().is_none() {
        return Err(std::io::Error::other("no host pipeline library"));
    }
    WARMING.store(true, Ordering::Relaxed);
    Ok(())
}

/// A worker saves before it reports a successful exit. In particular, it
/// leaves the title's early list alone and propagates save errors.
pub(super) fn save_warmed() -> std::io::Result<()> {
    let (Some(dir), Some(library)) = (DIR.get(), library()) else {
        return Err(std::io::Error::other("no host pipeline library on disk"));
    };
    if library.added.load(Ordering::Relaxed) == 0 {
        return Ok(());
    }
    let tmp = dir.join("host-pipelines.warm-tmp");
    // SAFETY: a plain query. This worker has finished storing pipelines.
    let size = unsafe { library.library.GetSerializedSize() };
    serialise(&library.library, &tmp, size)?;
    replace_library(dir, &tmp)
}

/// Saves the library, then opens it again from the file just written: the
/// pipelines stored into it are let go (a library holds every pipeline
/// stored into it until it is released: the pre-build's thousands). Only
/// with no library call under way that stores into it (the pre-build
/// pauses its workers).
pub(crate) fn save_and_reopen() {
    save(true);
    let mut library = LIBRARY.lock().unwrap_or_else(|e| e.into_inner());
    if matches!(&*library, Some(Some(_))) {
        // The old one first: its file mapping goes with it (and `trim`'s
        // view of it until the new one is mapped).
        VIEW[0].store(0, Ordering::Relaxed);
        *library = None;
        *library = Some(open_from_disk());
    }
}

/// The library in `blob`, or an empty one if the host rejects the blob (an
/// adapter or driver change, damage).
fn open(device: &ID3D12Device1, blob: Blob) -> Option<Library> {
    let make = |bytes: &[u8]| -> windows::core::Result<ID3D12PipelineLibrary1> {
        // SAFETY: the bytes outlive the library (kept beside it).
        unsafe {
            device.CreatePipelineLibrary::<ID3D12PipelineLibrary>(bytes)?.cast()
        }
    };
    if !blob.bytes().is_empty() {
        match make(blob.bytes()) {
            Ok(library) => {
                let bytes = blob.bytes().len();
                BLOB.store(bytes as u64, Ordering::Relaxed);
                tracing::info!(bytes, mapped = matches!(blob, Blob::Mapped(_)), "host pipeline library loaded");
                if let Blob::Mapped(file) = &blob {
                    VIEW[1].store(file.len, Ordering::Relaxed);
                    VIEW[0].store(file.at.Value as usize, Ordering::Relaxed);
                    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
                }
                return Some(Library {
                    library,
                    _blob: blob,
                    added: AtomicU64::new(0),
                    saving: RwLock::new(()),
                });
            }
            Err(e) => tracing::info!(error = %e, "host pipeline library rejected; starting an empty one"),
        }
    } else {
        tracing::info!("no host pipeline library yet; starting an empty one");
    }
    // The rejected bytes are let go (a mapped file is unmapped) before the
    // empty library is made: nothing reads them any more.
    drop(blob);
    let library = make(&[]).ok()?;
    Some(Library {
        library,
        _blob: Blob::None,
        added: AtomicU64::new(0),
        saving: RwLock::new(()),
    })
}

/// A pipeline's name in the library: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// Whether pipelines with a shader of the skip list (`VICTORY_SKIP_PIPELINES`
/// and the built-in one) are loaded from the library when they are there,
/// rather than left out (`VICTORY_SLOW_PIPELINES`, on; `=0`: left out). They
/// are never compiled in a run: on AMD RDNA 2 the driver's compile of
/// 39f0e9aeb156a61c takes about 78 s, its memory growing all the while.
/// `victory translate --cache --pipelines` with `VICTORY_MAKE_SLOW=1` compiles
/// them alone, before a run, into the library.
pub(crate) fn slow_from_library() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SLOW_PIPELINES").is_none_or(|v| v != "0"))
}

/// Whether this process compiles the skip list's pipelines
/// (`VICTORY_MAKE_SLOW=1`, a preparation of its own).
fn make_slow() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MAKE_SLOW").is_some_and(|v| v == "1"))
}

thread_local! {
    /// Set while a pipeline of [`slow_from_library`] is looked for.
    static LOAD_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While held: [`pipeline`] loads from the library and compiles nothing
/// (unless [`make_slow`]).
pub(crate) struct LoadOnly(bool);

impl LoadOnly {
    pub(crate) fn when(on: bool) -> Self {
        Self(LOAD_ONLY.with(|l| l.replace(on)))
    }
}

impl Drop for LoadOnly {
    fn drop(&mut self) {
        LOAD_ONLY.with(|l| l.set(self.0));
    }
}

pub(super) fn compile_refused() -> bool {
    LOAD_ONLY.with(std::cell::Cell::get) && !make_slow()
}

/// Microseconds this process spent, summed over threads: waiting for the
/// name's lock, loading from the library, waiting at the memory gate,
/// making, storing; then the number of pipelines made and stored.
static SPENT: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Where this process's pipeline time went, for the warm's log.
pub fn spent() -> String {
    let s: Vec<u64> = SPENT.iter().map(|v| v.load(Ordering::Relaxed)).collect();
    let ms = |v: u64| v as f64 / 1000.0;
    format!(
        "thread time: name lock {:.0} ms, library load {:.0} ms, memory gate {:.0} ms, make {:.0} ms, store {:.0} ms; {} made",
        ms(s[0]), ms(s[1]), ms(s[2]), ms(s[3]), ms(s[4]), s[5]
    )
}

/// The pipeline named `name`: loaded from the library by `load` if it is
/// there with the same description, else made by `create` and stored.
pub(crate) fn pipeline(
    name: &str,
    load: impl FnOnce(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let wide = HSTRING::from(name);
    let Some(library) = library() else {
        if compile_refused() {
            return Err(windows::Win32::Foundation::E_ABORT.into());
        }
        MADE.fetch_add(1, Ordering::Relaxed);
        let _memory = crate::offline::compile_gate().enter();
        return create();
    };
    let began = std::time::Instant::now();
    let name_lock = same_name(name);
    SPENT[0].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    let t = std::time::Instant::now();
    let loaded = {
        let _all = one_call();
        let _call = call("load", name);
        load(&library.library, PCWSTR(wide.as_ptr()))
    };
    SPENT[1].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    let warming = WARMING.load(Ordering::Relaxed);
    let _warm_name = warming.then_some(name_lock);
    // The load read the library's file (see `trim`).
    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
    TRIMMED.store(false, Ordering::Relaxed);
    let refused = match loaded {
        Ok(pso) => {
            LOADED.fetch_add(1, Ordering::Relaxed);
            crate::host::trail(|| {
                let label = LABEL.with(|l| l.borrow().clone());
                format!("pipeline library: loaded {label} in {:.1} ms", began.elapsed().as_secs_f64() * 1e3)
            });
            return Ok(pso);
        }
        Err(e) => e,
    };
    if compile_refused() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!("a pipeline of the skip list is not in the library yet: left out (made before a run with VICTORY_MAKE_SLOW=1)");
        });
        return Err(refused);
    }
    // Independent pipelines can compile together.
    let pso = {
        let t = std::time::Instant::now();
        let _memory = crate::offline::compile_gate().enter();
        SPENT[2].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        let t = std::time::Instant::now();
        let _call = call("make", name);
        let made = create();
        SPENT[3].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        made?
    };
    MADE.fetch_add(1, Ordering::Relaxed);
    crate::host::trail(|| {
        let label = LABEL.with(|l| l.borrow().clone());
        format!(
            "pipeline library: made {label} in {:.1} ms (the library did not load it: {refused})",
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    let _all = one_call();
    if !warming && stores_later() {
        drop(_all);
        defer_store(library, wide, pso.clone());
        return Ok(pso);
    }
    let t = std::time::Instant::now();
    let _stores = library.saving.read().unwrap_or_else(|e| e.into_inner());
    let _call = call("store", name);
    // SAFETY: a live pipeline; a name already stored (a description that
    // differs) is refused, which leaves the library as it was.
    let stored = unsafe { library.library.StorePipeline(PCWSTR(wide.as_ptr()), &pso) };
    SPENT[4].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    SPENT[5].fetch_add(1, Ordering::Relaxed);
    if stored.is_ok() {
        library.added.fetch_add(1, Ordering::Relaxed);
    } else if warming {
        stored?;
    }
    Ok(pso)
}

/// Whether newly made pipelines are stored and saved in batches on a
/// background thread (`VICTORY_LIBRARY_STORE_LATER=1`), so neither frames nor
/// pipeline creation wait. Off by default.
pub(super) fn stores_later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| stores_later_from(std::env::var("VICTORY_LIBRARY_STORE_LATER").ok().as_deref()))
}

fn stores_later_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

struct Later {
    library: Arc<Library>,
    wide: HSTRING,
    pso: ID3D12PipelineState,
}
// SAFETY: D3D12 objects are free-threaded; `Library` is `Send + Sync`.
unsafe impl Send for Later {}

const BATCH_SIZE: usize = 64;
const BATCH_WAIT: std::time::Duration = std::time::Duration::from_millis(50);

struct DeferredState<T> {
    queue: Vec<T>,
    save_requested: bool,
    stopped: bool,
}

/// Collects items for a background worker to process in batches without
/// blocking callers.
struct Deferred<T> {
    state: (Mutex<DeferredState<T>>, Condvar),
}

impl<T> Deferred<T> {
    const fn new() -> Self {
        Self {
            state: (
                Mutex::new(DeferredState {
                    queue: Vec::new(),
                    save_requested: false,
                    stopped: false,
                }),
                Condvar::new(),
            ),
        }
    }

    fn push(&self, item: T) {
        let mut state = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        state.queue.push(item);
        if state.queue.len() == 1 || state.queue.len() >= BATCH_SIZE {
            self.state.1.notify_one();
        }
    }

    fn request_save(&self) {
        let mut state = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        state.save_requested = true;
        self.state.1.notify_one();
    }

    fn take_all(&self) -> Vec<T> {
        let mut state = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        state.save_requested = false;
        std::mem::take(&mut state.queue)
    }

    #[cfg(test)]
    fn stop(&self) {
        let mut state = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        state.stopped = true;
        self.state.1.notify_all();
    }

    fn run_loop(&self, mut handle: impl FnMut(Vec<T>, bool)) {
        loop {
            let (batch, save_requested) = {
                let mut state = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
                while state.queue.is_empty() && !state.save_requested && !state.stopped {
                    state = self.state.1.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                if !state.save_requested && !state.stopped && state.queue.len() < BATCH_SIZE {
                    let deadline = std::time::Instant::now() + BATCH_WAIT;
                    while !state.save_requested && !state.stopped && state.queue.len() < BATCH_SIZE {
                        let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) else {
                            break;
                        };
                        if left.is_zero() {
                            break;
                        }
                        let (guard, timeout) =
                            self.state.1.wait_timeout(state, left).unwrap_or_else(|e| e.into_inner());
                        state = guard;
                        if timeout.timed_out() {
                            break;
                        }
                    }
                }
                if state.stopped && state.queue.is_empty() && !state.save_requested {
                    return;
                }
                let batch = std::mem::take(&mut state.queue);
                let save_requested = std::mem::take(&mut state.save_requested);
                (batch, save_requested)
            };
            handle(batch, save_requested);
        }
    }
}

static DEFERRED: Deferred<Later> = Deferred::new();
static SAVE_MUTEX: Mutex<()> = Mutex::new(());
static LAST_SAVE: Mutex<Option<std::time::Instant>> = Mutex::new(None);
const SAVE_EVERY: std::time::Duration = std::time::Duration::from_secs(20);

fn ensure_saver() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new()
            .name("victory-library-save".into())
            .spawn(|| {
                DEFERRED.run_loop(|batch, save_requested| {
                    let _guard = SAVE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
                    store_batch(batch);
                    if save_requested {
                        let extra = DEFERRED.take_all();
                        store_batch(extra);
                        if save_due(false) {
                            save_now();
                        }
                    }
                });
            })
        {
            tracing::warn!(error = %e, "could not start pipeline library save thread");
        }
    });
}

fn defer_store(library: Arc<Library>, wide: HSTRING, pso: ID3D12PipelineState) {
    ensure_saver();
    DEFERRED.push(Later { library, wide, pso });
}

fn store_batch(batch: Vec<Later>) {
    if batch.is_empty() {
        return;
    }
    let _all = one_call();
    let mut i = 0;
    while i < batch.len() {
        let lib_ptr = Arc::as_ptr(&batch[i].library);
        let end = batch[i + 1..]
            .iter()
            .position(|item| Arc::as_ptr(&item.library) != lib_ptr)
            .map_or(batch.len(), |off| i + 1 + off);
        let _stores = batch[i].library.saving.read().unwrap_or_else(|e| e.into_inner());
        for item in &batch[i..end] {
            let _call = call("store", &item.wide.to_string_lossy());
            // SAFETY: a live pipeline; a name already stored (a description that
            // differs) is refused, which leaves the library as it was.
            if unsafe { item.library.library.StorePipeline(PCWSTR(item.wide.as_ptr()), &item.pso) }.is_ok() {
                item.library.added.fetch_add(1, Ordering::Relaxed);
            }
        }
        i = end;
    }
}

fn save_is_due() -> bool {
    let last = LAST_SAVE.lock().unwrap_or_else(|e| e.into_inner());
    last.is_none_or(|t| t.elapsed() >= SAVE_EVERY)
}

fn save_due(now: bool) -> bool {
    let mut last = LAST_SAVE.lock().unwrap_or_else(|e| e.into_inner());
    if !now && last.is_some_and(|t| t.elapsed() < SAVE_EVERY) {
        return false;
    }
    *last = Some(std::time::Instant::now());
    true
}

/// Requests a background save if the save interval has elapsed, without
/// waiting for storing or serializing.
pub(super) fn save_background() {
    if DIR.get().is_some() && library().is_some() && save_is_due() {
        ensure_saver();
        DEFERRED.request_save();
    }
}

/// Writes the library and the early list if pipelines were added since the
/// last save and `SAVE_EVERY` has passed (or `now`).
pub(crate) fn save(now: bool) {
    if !now && stores_later() {
        save_background();
        return;
    }
    if stores_later() {
        let _guard = SAVE_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        store_batch(DEFERRED.take_all());
        let _ = save_due(true);
        save_now();
        return;
    }
    if !save_due(now) {
        return;
    }
    save_now();
}

fn save_now() {
    let (Some(dir), Some(library)) = (DIR.get(), library()) else { return };
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(error = %e, "host pipeline library not saved");
        return;
    }
    let used_changed = USED_CHANGED.swap(false, Ordering::Relaxed);
    let bytes = save_library_file(dir, &library, used_changed);
    let Some(bytes) = bytes else { return };
    // With what earlier runs listed: a run that asks for no title pipeline
    // (`victory warm`) wrote an empty list over theirs, and the next world
    // began with every pipeline still to be asked for.
    let used: Vec<String> = used().iter().flatten().cloned().collect();
    let written = write_atomically(&dir.join(EARLY_FILE), used.join("\n").as_bytes());
    match written {
        Ok(()) => tracing::info!(
            bytes,
            early = used.len(),
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipeline library saved"
        ),
        Err(e) => tracing::warn!(error = %e, "host pipeline library not saved"),
    }
}

/// Serializes `library` into `dir` if pipelines were added (`added > 0`),
/// returning the byte count written (0 if only `used_changed` was true, `None`
/// if nothing changed or serialization failed).
fn save_library_file(dir: &std::path::Path, library: &Library, used_changed: bool) -> Option<usize> {
    let tmp = dir.join(LIBRARY_FILE).with_extension("tmp");
    // The bytes of the library written to `tmp`; 0 when no pipeline was
    // added: the library on disk is then what it was, and only the early
    // list is written (a title pipeline first drawn with wrote all 1,352 MB
    // of the library again: run 60's second save).
    let bytes = {
        let _all = one_call();
        // No store between asking the size and writing; loads go on.
        let _alone = library.saving.write().unwrap_or_else(|e| e.into_inner());
        let added = library.added.load(Ordering::Relaxed);
        if !used_changed && added == 0 {
            return None;
        }
        if added == 0 {
            0
        } else {
            // SAFETY: a plain query.
            let size = unsafe { library.library.GetSerializedSize() };
            let _call = call("serialise", "the whole library");
            if let Err(e) = serialise(&library.library, &tmp, size) {
                tracing::warn!(error = %e, "host pipeline library not serialised");
                let _ = std::fs::remove_file(&tmp);
                return None;
            }
            library.added.store(0, Ordering::Relaxed);
            SAVED.store(size as u64, Ordering::Relaxed);
            size
        }
    };
    if bytes > 0 {
        if let Err(e) = replace_library(dir, &tmp) {
            tracing::warn!(error = %e, "host pipeline library not saved");
            return None;
        }
        // In place unless the system refused and the new one waits beside it.
        let in_place = !dir.join(NEXT_FILE).exists();
        if in_place && VIEW[0].load(Ordering::Relaxed) != 0 {
            REPLACED[1].store(crate::host::now_ms(), Ordering::Relaxed);
            REPLACED[0].fetch_add(1, Ordering::Relaxed);
        }
        crate::host::trail(|| {
            format!(
                "pipeline library: saved {bytes} bytes, {}",
                if in_place { "renamed over the library's file" } else { "left beside the library's file for the next start" }
            )
        });
    }
    Some(bytes)
}

/// Writes the library's `size` serialised bytes to the file `tmp`: through
/// a mapping of that file, so that the bytes are the file's pages and not
/// 1.3 GB more of the process's own memory for the seconds a save takes;
/// through a buffer where the file cannot be mapped (and with
/// `VICTORY_LIBRARY_MAP=0`).
fn serialise(library: &ID3D12PipelineLibrary1, tmp: &std::path::Path, size: usize) -> std::io::Result<()> {
    let failed = |e: windows::core::Error| std::io::Error::other(e.to_string());
    if mapped()
        && let Some(mut file) = Mapped::create(tmp, size)
    {
        // SAFETY: a buffer of the size the library asks for.
        return unsafe { library.Serialize(file.bytes_mut()) }.map_err(failed);
    }
    let mut bytes = vec![0u8; size];
    // SAFETY: a buffer of the size the library asks for.
    unsafe { library.Serialize(&mut bytes) }.map_err(failed)?;
    std::fs::write(tmp, &bytes)
}

/// Renames the written library `tmp` over the library's file in `dir`. This
/// run may have that file mapped: Windows 11 replaces a mapped file, and
/// the mapping goes on reading the old one for as long as a handle on it
/// is open ([`holds`]; with none, only the pages in memory at that moment
/// stay: the rest read as zeros). Where a system refuses, the new library
/// is left beside it as [`NEXT_FILE`] for the next start.
fn replace_library(dir: &std::path::Path, tmp: &std::path::Path) -> std::io::Result<()> {
    std::fs::rename(tmp, dir.join(LIBRARY_FILE)).or_else(|_| std::fs::rename(tmp, dir.join(NEXT_FILE)))
}

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`: a reader never sees a part.
fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

/// Title pipeline keys requested by draws or dispatches (this run and the last).
static USED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
static USED_CHANGED: AtomicBool = AtomicBool::new(false);

fn used() -> std::sync::MutexGuard<'static, Option<HashSet<String>>> {
    let mut used = USED.lock().unwrap_or_else(|e| e.into_inner());
    if used.is_none() {
        let listed = DIR
            .get()
            .and_then(|d| std::fs::read_to_string(d.join(EARLY_FILE)).ok())
            .unwrap_or_default();
        let set: HashSet<String> = listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
        tracing::info!(pipelines = set.len(), "title pipelines to start early");
        *used = Some(set);
    }
    used
}

/// Whether the host driver died making the title pipeline with `key` in
/// a pre-build (`translate --cache --pipelines` lists it in
/// `prebuild-crashed.txt`): a run skips it as `VICTORY_SKIP_PIPELINES` does
/// (it crashed in amdxc64.dll at its first bind on RX 9070 XT).
pub(crate) fn crashed(key: &str) -> bool {
    static CRASHED: OnceLock<HashSet<String>> = OnceLock::new();
    CRASHED
        .get_or_init(|| {
            let listed = DIR
                .get()
                .and_then(|d| std::fs::read_to_string(d.join("prebuild-crashed.txt")).ok())
                .unwrap_or_default();
            let set: HashSet<String> =
                listed.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect();
            tracing::info!(pipelines = set.len(), "pipelines skipped: the host driver died on them in a pre-build");
            set
        })
        .contains(key)
}

/// Whether the title pipeline with `key` was requested in this or an earlier run.
pub(crate) fn wanted_early(key: &str) -> bool {
    used().as_ref().is_some_and(|s| s.contains(key))
}

/// A draw or dispatch requested the title pipeline with `key`.
pub(crate) fn note_used(key: &str) {
    let mut used = used();
    let set = used.get_or_insert_with(HashSet::new);
    let cap = if super::make::all_early() >= 1 { usize::MAX } else { EARLY_MAX };
    if set.len() < cap && set.insert(key.to_owned()) {
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_change_with_what_goes_into_the_pipeline() {
        let a = name("graphics", b"root", &[b"vs", b"ps"], "state");
        assert_eq!(a, name("graphics", b"root", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps2"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps"], "state2"));
        assert_ne!(a, name("graphics", b"root2", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("mesh", b"root", &[b"vs", b"ps"], "state"));
        // Parts do not run into each other.
        assert_ne!(a, name("graphics", b"root", &[b"vsp", b"s"], "state"));
    }

    #[test]
    fn a_rejected_blob_gives_an_empty_library() {
        let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else {
            return; // no host GPU here
        };
        let library = open(&device, Blob::Held(b"not a pipeline library".repeat(16))).expect("an empty library");
        // SAFETY: a plain query on a live library.
        assert!(unsafe { library.library.GetSerializedSize() } > 0);
        assert!(matches!(library._blob, Blob::None));
    }

    /// A mapped file reads as the file's bytes, a file written through a
    /// mapping holds what was written, and the library's file can be
    /// replaced while it is mapped (or the new one waits as the next).
    #[test]
    fn the_library_file_is_mapped_and_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        assert!(matches!(Blob::of(dir.path()), Blob::None), "no file yet");
        std::fs::write(&path, b"").unwrap();
        assert!(matches!(Blob::of(dir.path()), Blob::None), "an empty file");
        let old: Vec<u8> = (0..200_000u32).map(|i| i as u8).collect();
        std::fs::write(&path, &old).unwrap();
        let blob = Blob::of(dir.path());
        assert!(matches!(blob, Blob::Mapped(_)) || !mapped());
        assert_eq!(blob.bytes(), &old[..]);
        // A save while the old file is mapped.
        let tmp = path.with_extension("tmp");
        let new: Vec<u8> = (0..300_000u32).map(|i| (i * 7) as u8).collect();
        {
            let mut file = Mapped::create(&tmp, new.len()).expect("a new file, mapped");
            file.bytes_mut().copy_from_slice(&new);
        }
        assert_eq!(std::fs::read(&tmp).unwrap(), new);
        replace_library(dir.path(), &tmp).unwrap();
        assert!(!tmp.exists());
        // The mapping still reads the old library.
        assert_eq!(blob.bytes(), &old[..]);
        drop(blob);
        // The next start reads the new one, wherever the save left it.
        assert_eq!(Blob::of(dir.path()).bytes(), &new[..]);
        assert!(!dir.path().join(NEXT_FILE).exists());
    }

    /// The bytes at `at` of the pattern the test below writes.
    fn pattern(at: usize, out: &mut [u8]) {
        for (i, word) in out.chunks_exact_mut(4).enumerate() {
            let v = ((at / 4 + i) as u32).wrapping_mul(2_654_435_761).wrapping_add(1);
            word.copy_from_slice(&v.to_le_bytes());
        }
    }

    /// A file of `len` bytes (whole MiB) of [`pattern`], written past the
    /// system's cache: none of its pages is in memory afterwards. False
    /// where the folder's file system does not take such writes.
    fn write_uncached(path: &std::path::Path, len: usize) -> bool {
        use std::io::Write;
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH
        const UNCACHED: u32 = 0x2000_0000 | 0x8000_0000;
        const CHUNK: usize = 1 << 20;
        let Ok(mut file) = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(UNCACHED)
            .open(path)
        else {
            return false;
        };
        // Such writes want a buffer on a sector boundary.
        let mut store = vec![0u8; CHUNK + 4096];
        let start = store.as_ptr().align_offset(4096);
        for at in (0..len).step_by(CHUNK) {
            let chunk = &mut store[start..start + CHUNK];
            pattern(at, chunk);
            if file.write_all(chunk).is_err() {
                return false;
            }
        }
        true
    }

    /// The device loss of runs 72, 73 and 82: the library's file is
    /// replaced while it is mapped, and pages of the mapping that were not
    /// in memory then are read afterwards (in the runs: pages the trim let
    /// go and Windows gave to something else). With the file's handle kept
    /// open they still read as the old file. (With it closed, as before,
    /// all but the first few read as zeros on the PC this was found on.)
    #[test]
    fn a_replaced_library_file_still_reads_from_the_disk() {
        const LEN: usize = 8 << 20;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        if !write_uncached(&path, LEN) {
            return; // no uncached writes here: nothing to show
        }
        let mapped = Mapped::open_holding(&path, true).expect("the file, mapped");
        // A save: the new library, renamed over the mapped one.
        let tmp = path.with_extension("tmp");
        {
            let mut file = Mapped::create(&tmp, LEN).expect("a new file, mapped");
            file.bytes_mut().fill(0xEE);
        }
        replace_library(dir.path(), &tmp).unwrap();
        // Every page of the old mapping, read for the first time now.
        let mut expected = vec![0u8; 4096];
        for (page, bytes) in mapped.bytes().chunks(4096).enumerate() {
            pattern(page * 4096, &mut expected);
            assert!(bytes == &expected[..], "page {page} of the replaced library no longer reads as the old file");
        }
    }

    #[test]
    fn stores_later_switch_is_off_by_default() {
        assert!(!stores_later_from(None));
        assert!(!stores_later_from(Some("0")));
        assert!(!stores_later_from(Some("false")));
        assert!(stores_later_from(Some("1")));
        assert!(stores_later_from(Some(" 1 ")));
    }

    #[test]
    fn deferred_queue_batches_and_never_blocks_or_loses_items() {
        let deferred = std::sync::Arc::new(Deferred::<usize>::new());
        let saving = std::sync::Arc::new(RwLock::new(()));
        let stored = std::sync::Arc::new(Mutex::new(Vec::<usize>::new()));
        let batches = std::sync::Arc::new(AtomicU64::new(0));
        let saves = std::sync::Arc::new(AtomicU64::new(0));

        let worker = {
            let deferred = deferred.clone();
            let saving = saving.clone();
            let stored = stored.clone();
            let batches = batches.clone();
            let saves = saves.clone();
            std::thread::spawn(move || {
                deferred.run_loop(|batch, save_requested| {
                    if !batch.is_empty() {
                        batches.fetch_add(1, Ordering::Relaxed);
                        let _guard = saving.read().unwrap();
                        stored.lock().unwrap().extend(batch);
                    }
                    if save_requested {
                        let _alone = saving.write().unwrap();
                        saves.fetch_add(1, Ordering::Relaxed);
                    }
                });
            })
        };

        // Hold the save lock exclusively while 4 threads push 200 items:
        // callers must complete promptly without waiting on `saving`.
        let save_lock = saving.write().unwrap();
        let began = std::time::Instant::now();
        std::thread::scope(|scope| {
            for t in 0..4usize {
                let deferred = &deferred;
                scope.spawn(move || {
                    for i in 0..50usize {
                        deferred.push(t * 50 + i);
                    }
                });
            }
        });
        assert!(began.elapsed() < std::time::Duration::from_secs(2), "deferred push blocked on save lock");
        drop(save_lock);

        deferred.request_save();
        deferred.stop();
        worker.join().unwrap();

        let mut got = stored.lock().unwrap().clone();
        got.sort_unstable();
        assert_eq!(got, (0..200).collect::<Vec<_>>());
        assert!(batches.load(Ordering::Relaxed) < 200, "items were not batched");
        assert_eq!(saves.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn store_later_never_loses_a_pipeline_and_saves_the_same_library_bytes() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let Ok(device) = host.device.cast::<ID3D12Device1>() else {
            return;
        };

        // Compile 8 distinct compute pipelines with D3DCompile (no external tools).
        let mut pipelines = Vec::with_capacity(8);
        for i in 0..8usize {
            let src = format!(
                r#"
                RWByteAddressBuffer out_buf : register(u0);
                [RootSignature("UAV(u0)")]
                [numthreads(1, 1, 1)]
                void main() {{ out_buf.Store(0, {i}u); }}
                "#
            );
            let code = crate::host::compile(
                &src,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
            )
            .expect("compile test shader");
            // SAFETY: valid compiled root signature blob and compute shader bytecode.
            let (root, pso) = unsafe {
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).unwrap();
                let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                };
                let pso: windows::core::Result<ID3D12PipelineState> =
                    device.CreateComputePipelineState(&desc);
                std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
                (root, pso.unwrap())
            };
            let name = format!("store_later_test_{i:02}");
            pipelines.push((name, root, code, pso));
        }

        // Reference path: synchronous StorePipeline + save.
        let ref_dir = tempfile::tempdir().unwrap();
        let ref_lib = open(&device, Blob::None).expect("ref library");
        for (name, _root, _code, pso) in &pipelines {
            let wide = HSTRING::from(name.as_str());
            // SAFETY: live pipeline and unique name.
            unsafe { ref_lib.library.StorePipeline(PCWSTR(wide.as_ptr()), pso) }.unwrap();
            ref_lib.added.fetch_add(1, Ordering::Relaxed);
        }
        let ref_written = save_library_file(ref_dir.path(), &ref_lib, false).expect("ref saved");
        let ref_bytes = std::fs::read(ref_dir.path().join(LIBRARY_FILE)).unwrap();
        assert_eq!(ref_bytes.len(), ref_written);

        // Store-later path: deferred batching on a background thread while a
        // save lock is briefly held, then flushed and saved.
        let later_dir = tempfile::tempdir().unwrap();
        let later_lib = Arc::new(open(&device, Blob::None).expect("later library"));
        let deferred = Arc::new(Deferred::<Later>::new());
        let worker = {
            let deferred = deferred.clone();
            std::thread::spawn(move || {
                deferred.run_loop(|batch, _| {
                    store_batch(batch);
                });
            })
        };

        // Hold `saving.write()` while pushing the first 4 pipelines: callers must not block.
        let held = later_lib.saving.write().unwrap();
        for (name, _root, _code, pso) in &pipelines[..4] {
            deferred.push(Later {
                library: later_lib.clone(),
                wide: HSTRING::from(name.as_str()),
                pso: pso.clone(),
            });
        }
        drop(held);

        // Push the remaining 4 pipelines after a brief pause so multiple batches run.
        std::thread::sleep(std::time::Duration::from_millis(70));
        for (name, _root, _code, pso) in &pipelines[4..] {
            deferred.push(Later {
                library: later_lib.clone(),
                wide: HSTRING::from(name.as_str()),
                pso: pso.clone(),
            });
        }

        deferred.stop();
        worker.join().unwrap();
        store_batch(deferred.take_all());

        assert_eq!(later_lib.added.load(Ordering::Relaxed), 8);
        let later_written = save_library_file(later_dir.path(), &later_lib, false).expect("later saved");
        let later_bytes = std::fs::read(later_dir.path().join(LIBRARY_FILE)).unwrap();
        assert_eq!(later_bytes.len(), later_written);
        assert_eq!(later_bytes, ref_bytes, "store-later must save identical library bytes");

        // Reopen from the saved bytes and verify every single pipeline loads back.
        let reopened = open(&device, Blob::Held(later_bytes)).expect("reopened library");
        for (name, root, code, _pso) in &pipelines {
            let wide = HSTRING::from(name.as_str());
            // SAFETY: matches the stored compute pipeline description.
            let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            };
            let loaded: windows::core::Result<ID3D12PipelineState> = unsafe {
                reopened
                    .library
                    .LoadComputePipeline(PCWSTR(wide.as_ptr()), &desc)
            };
            // SAFETY: `pRootSignature` is dropped after `LoadComputePipeline` completes.
            unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature) };
            assert!(loaded.is_ok(), "pipeline {name} missing from saved library: {loaded:?}");
        }
    }
}
