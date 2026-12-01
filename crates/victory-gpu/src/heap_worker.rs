//! The pass that uploads textures picked by index, on a thread of its own
//! (on by default, `VICTORY_HEAP_WORKER=0` turns it off; needs `VICTORY_LATE_WAIT`).
//!
//! [`crate::draw::State::heap_textures`] runs on whichever thread of the
//! title records the frame's first shader that picks textures by index: it
//! asks what of each due texture is mapped, makes the host texture, makes a
//! staging buffer and records the copy, up to 250 ms of every frame while a
//! backlog waits, and the threads waiting for that list wait with it. The
//! detiling of what it recorded then runs on the thread that submits. With
//! the switch the pass runs here, and the recording thread only wakes it.
//!
//! What keeps the picture as it was:
//! - the uploads are recorded into host lists of ours ([`Batch`]), which the
//!   next submission of the title's runs ahead of its own lists
//!   ([`take_ready`]): texture states are settled by submission order, as
//!   between any two lists;
//! - a texture's host slot is given its view at that submission, not before
//!   ([`Publish`]): until then shaders see what the slot showed, never a
//!   texture without its contents. (A host texture may be placed in memory
//!   another texture had: `crate::placed`.) A slot the title wrote again
//!   meanwhile is left to the write's own turn in the queue;
//! - the textures are detiled at submission, as any texture's are;
//! - a title texture the pass works on is held ([`crate::resource::hold`]),
//!   and so is the title's heap;
//! - the uploads before the title's decoration bake, which must be there
//!   for that draw, still run on the recording thread; the worker makes way
//!   for them ([`urgent`]).
// shortcut: what a submission shows for a texture is up to a frame later
// than when the recording thread did it all; with a backlog it is earlier,
// since the pass has the whole frame instead of a slice of it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use crate::descriptor::Heap;
use crate::host::HostList;
use crate::object::This;

/// Whether the pass runs on its own thread now.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_WORKER").is_none_or(|v| v != "0")) && crate::host::late()
}

/// For the frame line, since the last one: nanoseconds the worker was at
/// work, of them detiling, lists given to submissions, textures published,
/// slots the title had written again, and textures in those lists whose
/// detiling was not done here.
pub(crate) static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// One upload list holds at most this much texture memory, or this many
/// milliseconds of work, so that its textures show soon.
const LIST_BYTES: u64 = 48 << 20;
const LIST_MS: u128 = 40;

/// A view to give a host slot once its texture's upload is in the queue:
/// the title's heap, the slot, the record's handle, and the record's key as
/// it was when the upload was recorded.
pub(crate) struct Publish {
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
}

/// Holds a reference to a title heap.
struct HeldHeap(This);
// SAFETY: a reference counted title object, of which only the count and the
// parts behind locks are touched.
unsafe impl Send for HeldHeap {}

impl HeldHeap {
    fn new(heap: &Heap) -> Self {
        let this = std::ptr::from_ref(heap).cast();
        crate::object::add_ref(this);
        HeldHeap(this)
    }

    fn heap(&self) -> &Heap {
        crate::descriptor::heap(self.0)
    }
}

impl Drop for HeldHeap {
    fn drop(&mut self) {
        crate::object::release_boxed::<Heap>(self.0);
    }
}

/// A closed upload list, and what is published when it is submitted.
struct Ready {
    list: HostList,
    publish: Vec<Publish>,
    _heap: HeldHeap,
}
// SAFETY: D3D12 objects are free-threaded; the list is closed and touched
// by nobody until it is taken out.
unsafe impl Send for Ready {}

static READY: Mutex<Vec<Ready>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a pass on the worker's thread records into: one upload list after
/// the other, made when first needed.
pub(crate) struct Batch {
    heap: This,
    list: Option<HostList>,
    publish: Vec<Publish>,
    bytes: u64,
    began: std::time::Instant,
}

impl Batch {
    fn new(heap: &Heap) -> Self {
        Batch {
            heap: std::ptr::from_ref(heap).cast(),
            list: None,
            publish: Vec::new(),
            bytes: 0,
            began: std::time::Instant::now(),
        }
    }

    /// The open upload list.
    pub(crate) fn list(&mut self) -> Option<&HostList> {
        if self.list.is_none() {
            self.list = crate::list::fresh_list();
            if let Some(list) = &self.list {
                list.set_clock_kind(crate::host::card_clock::Kind::Other);
            }
            self.began = std::time::Instant::now();
        }
        self.list.as_ref()
    }

    /// Slot `index` (its record at `handle`, then with `key`) shows its
    /// texture when the open list is submitted. `bytes` were uploaded.
    pub(crate) fn publish(&mut self, index: u32, handle: u64, key: u64) {
        self.publish.push(Publish { heap: self.heap as usize, index, handle, key });
    }

    /// `bytes` more of texture memory in the open list, which is closed
    /// and handed over when it holds enough.
    pub(crate) fn uploaded(&mut self, bytes: u64) {
        self.bytes += bytes;
        if batch_ready(self.bytes, self.began.elapsed().as_millis(), crate::texture::at_once()) {
            self.flush();
        }
    }

    /// Detiles what the open list uploads, closes it and hands it to the
    /// next submission.
    fn flush(&mut self) {
        self.bytes = 0;
        let publish = std::mem::take(&mut self.publish);
        let Some(list) = self.list.take() else {
            return;
        };
        let started = std::time::Instant::now();
        // The textures it uploads are detiled at submission, as any
        // texture's are (no detiling ahead here).
        STATS[1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        list.close();
        let heap = HeldHeap::new(crate::descriptor::heap(self.heap));
        lock(&READY).push(Ready { list, publish, _heap: heap });
    }
}

fn batch_ready(bytes: u64, ms: u128, immediate: bool) -> bool {
    let max_ms = if immediate { 12 } else { LIST_MS };
    bytes >= LIST_BYTES || ms >= max_ms
}

impl Drop for Batch {
    fn drop(&mut self) {
        self.flush();
    }
}

/// The upload lists ready now, for the submission about to be made, which
/// runs them ahead of its own lists; their host slots are given their views.
/// Called by the thread that submits.
pub(crate) fn take_ready() -> Vec<HostList> {
    // (Asked without the lock by every submission of a run without it.)
    if JOB.get().is_none() {
        return Vec::new();
    }
    let ready = std::mem::take(&mut *lock(&READY));
    STATS[2].fetch_add(ready.len() as u64, Relaxed);
    ready
        .into_iter()
        .map(|r| {
            for p in &r.publish {
                let Some(host) = crate::descriptor::heap(p.heap as This).host() else {
                    continue;
                };
                let shown = host.publish(p.index, p.handle, p.key);
                STATS[if shown { 3 } else { 4 }].fetch_add(1, Relaxed);
            }
            r.list
        })
        .collect()
}

/// The heap the next pass is over, and what wakes the worker.
struct Job {
    heap: Mutex<Option<HeldHeap>>,
    wake: Condvar,
}

static JOB: OnceLock<Job> = OnceLock::new();
/// Held by whoever runs the pass.
static PASS: Mutex<()> = Mutex::new(());
/// A recording thread waits for [`PASS`].
static URGENT: AtomicBool = AtomicBool::new(false);

/// A pass over `heap` is due (once a frame). False if there is no worker:
/// the caller runs the pass itself.
pub(crate) fn kick(heap: &Heap) -> bool {
    if !on() {
        return false;
    }
    static STARTED: OnceLock<bool> = OnceLock::new();
    let started = *STARTED.get_or_init(|| {
        JOB.get_or_init(|| Job { heap: Mutex::new(None), wake: Condvar::new() });
        match std::thread::Builder::new().name("victory-heap".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!("textures picked by index are uploaded by a thread of their own (VICTORY_HEAP_WORKER)");
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread for textures picked by index");
                false
            }
        }
    });
    let Some(job) = JOB.get().filter(|_| started) else {
        return false;
    };
    *lock(&job.heap) = Some(HeldHeap::new(heap));
    job.wake.notify_one();
    true
}

/// Let work that arrived after the first draw of the frame race the next
/// submission. Coalesce wakes during recording and skip them on quiet heaps.
pub(crate) fn kick_on_use(heap: &Heap) {
    const WAKE_MS: u64 = 12;
    static SEEN: AtomicU64 = AtomicU64::new(0);
    static WAKE: AtomicU64 = AtomicU64::new(0);
    let epoch = crate::descriptor::host::TEXTURE_READY_EPOCH.load(Relaxed);
    if epoch == SEEN.load(Relaxed) || !on() {
        return;
    }
    let now = crate::host::now_ms() + WAKE_MS;
    let last = WAKE.load(Relaxed);
    if now.saturating_sub(last) >= WAKE_MS
        && WAKE.compare_exchange(last, now, Relaxed, Relaxed).is_ok()
        && kick(heap)
    {
        SEEN.fetch_max(epoch, Relaxed);
    }
}

#[test]
fn at_once_closes_texture_upload_lists_earlier() {
    assert!(!batch_ready(0, 11, true));
    assert!(batch_ready(0, 12, true));
    assert!(!batch_ready(0, 12, false));
    assert!(batch_ready(0, LIST_MS, false));
    assert!(batch_ready(LIST_BYTES, 0, true));
    assert!(batch_ready(LIST_BYTES, 0, false));
}

/// Takes the pass from the worker for the caller, which cannot wait for a
/// later submission: what the worker has recorded so far is handed over
/// first, so the caller's list runs behind it.
pub(crate) fn urgent() -> MutexGuard<'static, ()> {
    if let Ok(pass) = PASS.try_lock() {
        return pass;
    }
    URGENT.store(true, Relaxed);
    let pass = lock(&PASS);
    URGENT.store(false, Relaxed);
    pass
}

/// Whether the worker is to stop where it is ([`urgent`]).
pub(crate) fn make_way() -> bool {
    URGENT.load(Relaxed)
}

/// The most passes the worker runs a wake-up (`VICTORY_HEAP_WORKER_PASSES`,
/// 8 by default; 1: one pass a wake-up).
fn passes_a_wake() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_HEAP_WORKER_PASSES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).clamp(1, 64)
    })
}

fn worker() {
    let Some(job) = JOB.get() else {
        return;
    };
    loop {
        let heap = {
            let mut next = lock(&job.heap);
            loop {
                match next.take() {
                    Some(heap) => break heap,
                    None => next = job.wake.wait(next).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        let started = std::time::Instant::now();
        {
            let _pass = lock(&PASS);
            let heap = heap.heap();
            if let Some(host) = heap.host() {
                // Passes one after another while slots are due and each
                // uploads something: on the recording threads the early
                // passes of a frame did several, and one pass a wake-up
                // uploaded a third fewer textures a second (kl60 against
                // kl56). Up to `PASSES_A_WAKE`, making way when asked.
                // With a budget per second, keep passing while that second
                // still has bytes and slots are due. Off, stop after
                // `passes_a_wake` as before. Two passes that stage nothing
                // end the wake, so a slot that counts as uploaded without
                // bytes cannot spin. `make_way` still yields the pass.
                let mut passes = 0usize;
                let mut empty = 0u32;
                loop {
                    let before = crate::draw::HEAP_TEXTURES.load(Relaxed);
                    let before_bytes = crate::draw::HEAP_TEXTURE_BYTES.load(Relaxed);
                    {
                        let mut batch = Batch::new(heap);
                        crate::draw::State::heap_textures(crate::draw::Into::Ahead(&mut batch), heap, host);
                    }
                    passes += 1;
                    let uploaded = crate::draw::HEAP_TEXTURES.load(Relaxed) > before;
                    let gained = crate::draw::HEAP_TEXTURE_BYTES.load(Relaxed).wrapping_sub(before_bytes);
                    let due = crate::draw::HEAP_TEXTURES_QUEUE[1].load(Relaxed) > 0;
                    let seconds = crate::texture::rate::on();
                    if seconds && gained == 0 {
                        empty += 1;
                    } else {
                        empty = 0;
                    }
                    let window_full = seconds
                        && crate::texture::rate::window_spent(crate::host::now_ms())
                            >= crate::texture::rate::limit_bytes();
                    if !uploaded
                        || !due
                        || make_way()
                        || empty >= 2
                        || !crate::texture::rate::keep_passing(seconds, window_full, passes, passes_a_wake())
                    {
                        break;
                    }
                }
            }
        }
        STATS[0].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        // Whoever wants the pass now has it first.
        while make_way() {
            std::thread::yield_now();
        }
    }
}
