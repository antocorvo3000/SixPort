//! List calls that only write down their arguments (`VICTORY_THIN=1`, off by
//! default); what they mean is worked out by threads of ours, beside the
//! title's (`VICTORY_THIN_THREADS`, 8).
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame, and each was
//! translated inside the call, on the title's recording threads. On the
//! console such a call writes a few words into the list's memory and the card
//! reads them when the list runs. So it is here: a call appends its arguments
//! (and copies of what they point at) to a stream of words; threads of ours
//! run the stream, call by call and in order, through the list methods there
//! were before, on a list of ours ([`Recording::back`]) that the title never
//! sees. They begin while the title still records (every [`CHUNK`] words are
//! handed over), several lists at a time. A submission goes into the line of
//! submissions (`crate::queue::behind`) by the recordings' names; the thread
//! that serves the line goes on with it when they are translated, and then it
//! is what it was before: its lists are cut at their waits, joined, prepared
//! and sent as without this.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments, the memory port 1 clamps in
//! place) must stay as it is until the list has run, and no fence behind the
//! list is set before. What D3D12 reads at the call is copied at the call: the
//! arrays and structures passed, the barrier groups and their barriers, and
//! the render target and depth views, whose slots may be written again right
//! after. Objects named (pipelines, resources) must live until the list has
//! run; a recording the title resets or releases without submitting it is not
//! run any further.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads.
const CHUNK: usize = 1024;

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, `VICTORY_ASYNC_SUBMIT`, on by default).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !wanted() {
            return false;
        }
        if crate::host::host().is_none() || !crate::queue::line_on() {
            tracing::warn!("VICTORY_THIN=1 needs the host and the line of submissions (VICTORY_ASYNC_SUBMIT): off");
            return false;
        }
        start();
        true
    })
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch(std::env::var_os("VICTORY_THIN").as_deref()))
}

/// `VICTORY_THIN`'s value: on only with `1`.
fn switch(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// `VICTORY_THIN_THREADS`'s value: 8 by default, 1 to 32.
fn threads(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(8usize).clamp(1, 32)
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
            // Upload blocks the words not handed over name.
            free_uploads(&self.words);
        }
        self.words.clear();
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        CHUNKS.fetch_add(1, Relaxed);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            held(&READY).push_back(recording.clone());
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate.
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();
/// Lists of ours nobody uses, closed.
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    profile_sample: u64,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands name places in them until the end: the
    /// view records a draw state keeps).
    kept: Vec<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            profile_sample: if crate::host::card_clock::profile_on() {
                crate::host::card_clock::passes_sampling()
            } else {
                0
            },
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
        }
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Translates what there is.
    fn run(&self) {
        crate::host::card_clock::with_recording_sample(self.profile_sample, || self.run_chunks());
    }

    fn run_chunks(&self) {
        loop {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = inner.chunks.pop_front() else {
                    inner.scheduled = false;
                    // (One waiting for it in `for_host_work`.)
                    self.moved.notify_all();
                    return;
                };
                if inner.back == 0 {
                    inner.back = back_list(self.kind) as usize;
                }
                (chunk, inner.back as This)
            };
            let began = std::time::Instant::now();
            let (calls, closed) = translate(back, &chunk, || self.abandoned.load(Acquire));
            STATS[0].fetch_add(calls, Relaxed);
            STATS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            let mut inner = held(&self.inner);
            inner.kept.push(chunk);
            if closed {
                inner.closed = true;
                let kept = std::mem::take(&mut inner.kept);
                self.done.store(true, Release);
                self.moved.notify_all();
                drop(inner);
                give_back(kept);
                STATS[2].fetch_add(1, Relaxed);
                crate::queue::line_moved();
            }
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        // Upload blocks named by words never translated.
        inner.chunks.iter().for_each(|c| free_uploads(c));
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS[3].fetch_add(1, Relaxed);
                super::close(inner.back as This);
            }
            held(&BACKS).push(inner.back);
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// Frees the upload blocks a stream names (it is not translated).
fn free_uploads(stream: &[u64]) {
    for (op, w) in ops(stream) {
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once, never taken.
            drop(unsafe { Box::from_raw(w[0] as *mut Vec<u8>) });
        }
    }
}

/// A list of ours, closed.
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    list
}

fn start() {
    let threads = threads(std::env::var("VICTORY_THIN_THREADS").ok().as_deref());
    for i in 0..threads {
        let worker = move || {
            // Waits for the line from here would wait for this thread.
            crate::queue::no_drain_here();
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        match ready.pop_front() {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, "list calls are written down and translated by threads of ours (VICTORY_THIN=1)");
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out).
pub(crate) fn submitted(lists: &[This]) -> Arc<[Arc<Recording>]> {
    lists
        .iter()
        .filter(|l| !l.is_null())
        .filter_map(|&l| {
            let front = front(l);
            front.close();
            front.submitted = true;
            front.recording.clone()
        })
        .collect()
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces; left in the middle {:.2}",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[3]
    );
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// The list host work of ours records into at the title's place in list
/// `this` (an upscaler's): `this` itself, or with its calls written down the
/// list of ours they go to, once what was written so far is translated. The
/// caller is the title's thread that records `this`, inside a call of it.
/// Null if there is none.
pub(crate) fn for_host_work(this: This) -> This {
    if this.is_null() || !on() {
        return this;
    }
    // SAFETY: the title passes one of our lists.
    if unsafe { (*this.cast::<List>()).host.is_some() } {
        return this;
    }
    let front = front(this);
    if front.closed {
        return std::ptr::null();
    }
    front.hand_over();
    let Some(recording) = front.recording.as_ref() else {
        return std::ptr::null();
    };
    let inner = held(&recording.inner);
    let inner = recording.moved.wait_while(inner, |i| i.scheduled).unwrap_or_else(|e| e.into_inner());
    inner.back as This
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u64);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);

/// The calls of a stream: each one's operation and its words.
fn ops(stream: &[u64]) -> impl Iterator<Item = (u64, &[u64])> {
    let mut i = 0;
    std::iter::from_fn(move || {
        let head = *stream.get(i)?;
        let (op, len) = (head & 0xffff, (head >> 16) as usize);
        let w = stream.get(i + 1..i + 1 + len)?;
        i += 1 + len;
        Some((op, w))
    })
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
/// As [`super::allocate_upload`]; the block goes to the list of ours with
/// the call's place in the stream, and is kept there until it is reset.
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let mut block = Box::new(vec![0u8; len]);
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    // (Moving the vector later keeps its heap block where it is.)
    front.put(UPLOAD, &[Box::into_raw(block) as u64]);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
/// The groups `(type, count, barriers)` with their barriers copied after
/// them: `(count, readable)`, then per group `type | count << 32` and its
/// barriers. Groups [`crate::barriers::read`] could not read (a null, an
/// unknown type) are written as unreadable, which reads as none, as before.
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let mut readable = !groups.is_null();
    let mut words: Vec<u64> = Vec::new();
    for g in 0..if readable { count as usize } else { 0 } {
        // SAFETY: the title passes `count` groups of 16 bytes.
        let (kind, n, barriers) = unsafe {
            let at = groups.add(g * 16);
            (
                at.cast::<u32>().read_unaligned(),
                at.add(4).cast::<u32>().read_unaligned() as usize,
                at.add(8).cast::<*const u8>().read_unaligned(),
            )
        };
        let Some(size) = crate::barriers::barrier_bytes(kind) else {
            readable = false;
            break;
        };
        if n > 0 && barriers.is_null() {
            readable = false;
            break;
        }
        words.push(u64::from(kind) | (n as u64) << 32);
        let bytes = bytes_of(barriers, n * size);
        let from = words.len();
        words.resize(from + bytes.len().div_ceil(8), 0);
        // SAFETY: the words just made hold the bytes; plain data.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().add(from).cast(), bytes.len()) };
    }
    if !readable {
        words.clear();
    }
    front(this).put_with(
        BARRIER_GROUPS,
        &[u64::from(count), u64::from(readable)],
        &[bytes_of(words.as_ptr(), words.len())],
    );
}
/// The groups of a [`barrier_groups`] stream again: 16 bytes each, their
/// barriers in the stream. None if they were not readable.
fn groups_of(w: &[u64]) -> Option<Vec<[u64; 2]>> {
    if w.get(1).copied() != Some(1) {
        return None;
    }
    let (count, mut i) = (w[0] as usize, 2);
    let mut groups = Vec::with_capacity(count);
    for _ in 0..count {
        let head = *w.get(i)?;
        let (kind, n) = (head as u32, (head >> 32) as usize);
        let size = crate::barriers::barrier_bytes(kind)?;
        let words = (n * size).div_ceil(8);
        let barriers = if n == 0 { 0 } else { w.get(i + 1..i + 1 + words)?.as_ptr() as u64 };
        groups.push([head, barriers]);
        i += 1 + words;
    }
    Some(groups)
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    let count = count.min(32);
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut calls, mut closed) = (0, false);
    let mut skip = left();
    for (op, w) in ops(stream) {
        calls += 1;
        if calls % 64 == 0 {
            skip = left();
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let block = *unsafe { Box::from_raw(w[0] as *mut Vec<u8>) };
            // SAFETY: a list of ours.
            let uploads = unsafe { &(*list.cast::<List>()).uploads };
            held(uploads).push(block);
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        closed |= op == CLOSE;
        run(op, list, w);
    }
    (calls, closed)
}

/// Makes one call of a stream on `list`.
fn run(op: u64, list: This, w: &[u64]) {
    if run_plain(op, list, w) {
        return;
    }
    let n = w.first().map_or(0, |&n| n as usize);
    match op {
        RESET => {
            // (Only whether there is an allocator is looked at.)
            let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
            super::reset(list, allocator, w[0] as This);
        }
        CLOSE => {
            super::close(list);
        }
        BARRIER => {
            super::barrier(list, n as u32, at_or(w, 1));
        }
        BARRIER_GROUPS => {
            let groups = groups_of(w);
            let place = groups.as_ref().map_or(std::ptr::null(), |g| g.as_ptr().cast::<u8>());
            super::barrier_groups(list, n as u32, place);
        }
        VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
        SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
        BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
        HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
        COMPUTE_CONSTANTS => {
            state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
        }
        GRAPHICS_CONSTANTS => {
            state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
        }
        INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
        VERTEX_BUFFERS => {
            let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
            state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
        }
        TARGETS => {
            let (handles, depth) = targets_of(w);
            state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
        }
        CLEAR_RTV => {
            super::clear_rtv(list, w[1..].as_ptr() as u64, at_or(w, 1 + RECORD), n as u32, at(w, 1 + RECORD + 2, n));
        }
        CLEAR_DSV => {
            super::clear_dsv(
                list,
                w[3..].as_ptr() as u64,
                w[1] as u32,
                Word::unword(w[2]),
                (w[1] >> 32) as u8,
                n as u32,
                at(w, 3 + RECORD, n),
            );
        }
        COPY_TEXTURE => {
            let step = size_of::<CopyLocation>().div_ceil(8);
            let boxed = (w[1] >> 32) as usize;
            super::copy_texture_region(
                list,
                at_or(w, 2),
                w[0] as u32,
                (w[0] >> 32) as u32,
                w[1] as u32,
                at_or(w, 2 + step),
                at(w, 2 + 2 * step, boxed),
            );
        }
        _ => {}
    }
}

/// The handles of a [`targets`] call: the places of the views' copies in
/// the stream (0 where the title passed none), and the depth view's.
fn targets_of(w: &[u64]) -> ([u64; 8], u64) {
    let n = (w[0] as usize).min(8);
    let mut handles = [0u64; 8];
    let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
    for (k, h) in handles.iter_mut().enumerate().take(n) {
        if w[1] >> k & 1 != 0 {
            *h = place(k);
        }
    }
    let depth = if w[2] != 0 { place(n) } else { 0 };
    (handles, depth)
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 50] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// A title list whose calls are written down (newer layout), begun.
    fn thin_list() -> This {
        let list: This = Box::into_raw(boxed(0, std::ptr::null(), true)).cast_const().cast();
        front(list).begin(0, 0x1234 as This);
        list
    }

    /// Everything the list's recording holds so far, in order.
    fn stream(list: This) -> Vec<u64> {
        let f = front(list);
        let recording = f.recording.clone().unwrap();
        let inner = held(&recording.inner);
        let mut all: Vec<u64> = inner.chunks.iter().flatten().copied().collect();
        all.extend_from_slice(&f.words);
        all
    }

    fn free(list: This) {
        // SAFETY: made by `thin_list`.
        drop(unsafe { Box::from_raw(list.cast_mut().cast::<List>()) });
    }

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
        // The newer-only ones that record are replaced too.
        let t = table(true);
        assert_eq!(t[146], barrier_groups as *const ());
        assert_eq!(t[148], allocate_upload as *const ());
    }

    /// A list recorded through the methods comes out as the same calls, in the
    /// same order, with the same arguments, across the streams it was handed
    /// over in.
    #[test]
    fn a_recorded_list_replays_to_the_same_calls_in_order() {
        let list = thin_list();
        let viewport = D3D12_VIEWPORT { TopLeftX: 1.0, TopLeftY: 2.0, Width: 3.0, Height: 4.0, MinDepth: 0.0, MaxDepth: 1.0 };
        viewports(list, 1, &viewport);
        let mut expected = vec![RESET, VIEWPORTS];
        // Enough calls for several streams.
        for i in 0..700u32 {
            graphics_table(list, 2, 0x1000 + u64::from(i));
            compute_constants(list, 4, 3, [i, i + 1, i + 2].as_ptr(), 2);
            draw_indexed(list, 3, 1, i, -7, 5);
            expected.extend([Plain::GRAPHICS_TABLE as u64, COMPUTE_CONSTANTS, Plain::DRAW_INDEXED as u64]);
        }
        assert!(held(&front(list).recording.clone().unwrap().inner).chunks.len() >= 2, "handed over in pieces");
        assert_eq!(list_close(list), S_OK);
        expected.push(CLOSE);
        let s = stream(list);
        let calls: Vec<(u64, Vec<u64>)> = ops(&s).map(|(op, w)| (op, w.to_vec())).collect();
        assert_eq!(calls.iter().map(|c| c.0).collect::<Vec<_>>(), expected);
        assert_eq!(calls[0].1, [0x1234]);
        // SAFETY: what was written.
        let v = unsafe { *at::<D3D12_VIEWPORT>(&calls[1].1, 1, 1) };
        assert_eq!((v.TopLeftX, v.Width, v.MaxDepth), (1.0, 3.0, 1.0));
        for (i, c) in calls[2..calls.len() - 1].chunks(3).enumerate() {
            let i = i as u32;
            assert_eq!(c[0].1, [2, 0x1000 + u64::from(i)]);
            assert_eq!((c[1].1[0], c[1].1[1]), (4 | 2 << 32, 3));
            // SAFETY: as above.
            assert_eq!(unsafe { *at::<[u32; 3]>(&c[1].1, 2, 3) }, [i, i + 1, i + 2]);
            let draw = &c[2].1;
            assert_eq!((draw[0], draw[1], draw[2], <i32 as Word>::unword(draw[3]), draw[4]), (3, 1, u64::from(i), -7, 5));
        }
        // Nothing is written after the close.
        draw_indexed(list, 3, 1, 0, 0, 0);
        assert_eq!(stream(list).len(), s.len());
        free(list);
    }

    /// Barrier groups come out of a stream as the title passed them, and read
    /// the same.
    #[test]
    fn barrier_groups_are_copied_with_their_barriers() {
        let list = thin_list();
        let textures = [[7u64; 8], [9u64; 8]];
        let buffer = [5u64; 5];
        let group = |kind: u32, n: u32, at: *const u8| {
            let mut g = [0u64; 2];
            g[0] = u64::from(kind) | u64::from(n) << 32;
            g[1] = at as u64;
            g
        };
        let groups = [
            group(crate::barriers::TEXTURE, 2, textures.as_ptr().cast()),
            group(crate::barriers::BUFFER, 1, buffer.as_ptr().cast()),
            group(crate::barriers::GLOBAL, 0, std::ptr::null()),
        ];
        barrier_groups(list, 3, groups.as_ptr().cast());
        // An unknown type: unreadable, as before.
        barrier_groups(list, 1, [group(9, 1, buffer.as_ptr().cast())].as_ptr().cast());
        let s = stream(list);
        let calls: Vec<(u64, &[u64])> = ops(&s).collect();
        assert_eq!(calls[1].0, BARRIER_GROUPS);
        let copied = groups_of(calls[1].1).unwrap();
        // SAFETY: both are three groups with their barriers.
        let (a, b) = unsafe {
            (crate::barriers::read(3, groups.as_ptr().cast()), crate::barriers::read(3, copied.as_ptr().cast()))
        };
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
        assert_ne!(copied[0][1], groups[0][1], "the copy is in the stream");
        assert!(groups_of(calls[2].1).is_none());
        free(list);
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        slot[1] = 99;
        assert_eq!(slot[1], 99);
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
        let list = thin_list();
        let handles = [slot.as_ptr() as u64, 0];
        targets(list, 2, handles.as_ptr(), 0, &(slot.as_ptr() as u64));
        let s = stream(list);
        let (op, w) = ops(&s).nth(1).unwrap();
        assert_eq!(op, TARGETS);
        let (places, depth) = targets_of(w);
        assert_eq!(places[1], 0);
        // SAFETY: places in the stream holding records.
        assert_eq!(unsafe { *(places[0] as *const u64).add(1) }, 99);
        assert_eq!(unsafe { *(depth as *const u64) }, slot[0]);
        free(list);
    }

    /// Upload memory handed out stays where it is and goes with the
    /// recording.
    #[test]
    fn upload_memory_is_kept_with_the_recording() {
        let list = thin_list();
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        // Reset without a submission: the block is let go of.
        front(list).begin(0, std::ptr::null());
        free(list);
    }

    #[test]
    fn the_switch_is_off_by_default_and_the_threads_eight() {
        assert!(!switch(None));
        assert!(!switch(Some("0".as_ref())));
        assert!(!switch(Some("true".as_ref())));
        assert!(switch(Some("1".as_ref())));
        assert_eq!(threads(None), 8);
        assert_eq!(threads(Some(" 3 ")), 3);
        assert_eq!(threads(Some("0")), 1);
        assert_eq!(threads(Some("99")), 32);
        assert_eq!(threads(Some("x")), 8);
    }
}
