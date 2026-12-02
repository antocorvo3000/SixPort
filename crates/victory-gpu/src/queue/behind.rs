//! Submissions prepared and sent by a thread of ours, in order, instead of
//! by the thread of the title that submits them (`VICTORY_ASYNC_SUBMIT=1`).
//!
//! One line holds everything the title gives its queues, in the order of the
//! calls: submissions, fence waits and signals, presents.  A thread of ours
//! takes from it whatever is free to run, the oldest first; within a queue
//! the order is the title's, always.  What tells the title that work is done
//! (fence values, bottom-of-pipe writes) is told by the flights as before,
//! when the card has run them: later than the title's call by more than
//! before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached; no fence behind them is reached before the lists have run
//!   ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread
//!   looks at what it stands at again ([`wake`], and every millisecond).
//! - Ask for something that has to see earlier submissions done (a
//!   read-back, a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what
//!   is in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in
//! the line.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether a following submission should wait in the lane while this one goes.
    fn send_before(&self, _next: &Self) -> bool {
        false
    }
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    /// The work a folded one stands for, in order.
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
    /// Renderer port #7: a mark taken when an entry is put in the line (by
    /// the caller, before the line's lock): the heap-sync round begun after
    /// that. `0`: none.
    fn mark_now() -> u64 {
        0
    }
    /// A mark taken when a wait goes or is taken along on the lane: a
    /// heap-sync round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written only
    /// just before the wait was met by the CPU. A wait met by a bottom-of-pipe
    /// write of a flight or of the submission it is taken along with reflects
    /// GPU ordering, not CPU writes.
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
}

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (it is no longer in `items`;
    /// what that queue is given stays behind it all the same).
    running: Option<usize>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past:
    /// what is behind a wait may have been written only before the wait was
    /// met, not before it was put in the line.
    floors: Vec<(usize, u64)>,
}

impl<W> State<W> {
    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(mark),
            None => self.floors.push((queue, mark)),
        }
    }
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                floors: Vec::new(),
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W, mark: u64) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        state.items.push_back(Entry { number, queue, what, mark });
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what, mark);
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always || state.running == Some(queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what, 0);
        } else {
            now();
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        // What stands for work not known yet becomes known first.
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_none() {
            return;
        }
        state.asked += 1;
        let ticket = state.asked;
        self.work.notify_one();
        while state.served < ticket {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` presents are in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        while state.presents > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        while state.runs > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    if state.items.is_empty() {
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                    } else {
                        // It stands at something the CPU may write without
                        // a call of ours.
                        let (back, out) =
                            self.work.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                        state = back;
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                (state.asked, state.next)
            };
            self.look(limit);
            let mut state = self.lock();
            state.served = state.served.max(asked);
            drop(state);
            self.moved.notify_all();
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    pub(super) fn look(&self, limit: u64) {
        while self.step(limit) {}
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(&self, limit: u64) -> bool {
        // Each queue's first entry, oldest first.
        let mut heads: Vec<(u64, usize, Option<W::Ask>, bool)> = Vec::new();
        // Whether one of them stands for work not known yet.
        let mut folded = false;
        {
            let state = self.lock();
            for e in state.items.iter().take_while(|e| e.number < limit) {
                if !heads.iter().any(|h| h.1 == e.queue) {
                    heads.push((e.number, e.queue, e.what.ask(), e.what.shows()));
                    folded |= e.what.folded();
                }
            }
        }
        let Some(&(first, ..)) = heads.first() else {
            return false;
        };
        let ready = heads.iter().find(|(number, _, ask, shows)| match ask {
            Some(ask) => W::met(ask),
            // A present comes behind everything given before it.
            None => !shows || *number == first || !super::forces(),
        });
        let (number, forced) = match ready {
            Some(head) => (head.0, false),
            None => {
                // Nothing is free to run. With a present in the line the
                // oldest goes on regardless: a wait is not kept across
                // frames (`super::present`). (Not while there is work not
                // known yet: it may be what is waited for.)
                if folded {
                    return false;
                }
                let state = self.lock();
                if !super::forces() || !state.items.iter().any(|e| e.number < limit && e.what.shows()) {
                    return false;
                }
                (first, true)
            }
        };
        let (taken_at, mut entry) = {
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return false;
            };
            let Some(entry) = state.items.remove(at) else {
                return false;
            };
            state.running = Some(entry.queue);
            (at, entry)
        };
        if entry.what.folded() {
            // What it stands for takes its place, with its number and mark:
            // behind everything before it, before everything after it.
            // (Only this thread takes entries out; what comes in goes to the
            // end.)
            let Entry { number, queue, what, mark } = entry;
            let runs = usize::from(what.runs());
            let parts = what.unfold();
            let mut state = self.lock();
            state.running = None;
            state.runs -= runs;
            state.runs += parts.iter().filter(|p| p.runs()).count();
            state.presents += parts.iter().filter(|p| p.shows()).count();
            for (i, what) in parts.into_iter().enumerate() {
                state.items.insert(taken_at + i, Entry { number, queue, what, mark });
            }
            drop(state);
            self.moved.notify_all();
            return true;
        }
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        let mut mark = entry.mark;
        if entry.what.ask().is_some() && entry.what.raises() {
            // A wait that goes: what its queue has behind it was written
            // before it was met, which is now at the latest.
            let later = W::mark_later();
            self.lock().raise(entry.queue, later);
        }
        // What follows it in its queue, if that can go with it. (Nobody else
        // takes anything out, and what comes in goes to the end.)
        while runs > 0 && !forced {
            let next = {
                let mut state = self.lock();
                let at = state.items.iter().position(|e| e.queue == entry.queue && e.number < limit);
                at.and_then(|at| state.items.remove(at).map(|e| (at, e)))
            };
            let Some((at, Entry { number, queue, what, mark: theirs })) = next else {
                break;
            };
            let waits = what.ask().is_some() && what.raises();
            let taken = if entry.what.send_before(&what) {
                Err(what)
            } else {
                entry.what.take_along(what)
            };
            match taken {
                Ok(run) => {
                    runs += usize::from(run);
                    mark = mark.max(theirs);
                    if waits {
                        let later = W::mark_later();
                        self.lock().raise(queue, later);
                    }
                }
                Err(what) => {
                    // Back where it was (entries may share a number: the
                    // parts of a folded one).
                    let mut state = self.lock();
                    let at = at.min(state.items.len());
                    state.items.insert(at, Entry { number, queue, what, mark: theirs });
                    break;
                }
            }
        }
        if runs > 0 {
            let floor = self.lock().floor(entry.queue);
            entry.what.marked(mark.max(floor));
        }
        entry.what.go(forced);
        {
            let mut state = self.lock();
            state.running = None;
            state.presents -= usize::from(shows);
            state.runs -= runs;
        }
        self.moved.notify_all();
        true
    }
}

/// One layer of a deferred present, holding its host texture alive until shown.
pub(super) struct PresentLayer {
    #[cfg(feature = "diagnostics")]
    pub(super) resource: usize,
    pub(super) texture: std::sync::Arc<crate::resource::HostTexture>,
    pub(super) state: u32,
    pub(super) source: Option<[i32; 4]>,
    pub(super) place: Option<[f32; 4]>,
}

#[derive(Clone, Copy)]
struct SubmissionQueue {
    address: usize,
    ring: super::Ring,
}

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A part of a submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(SubmissionQueue, Vec<crate::list::Detached>, Vec<usize>, crate::pages::Snapshot),
    /// Parts taken along with a submission (`crate::host::joins`): where they
    /// begin in the order, and the signals given behind them.
    Joined(
        SubmissionQueue,
        Vec<crate::list::Detached>,
        Vec<usize>,
        Vec<usize>,
        Vec<(usize, u64)>,
        crate::pages::Snapshot,
    ),
    /// A submission whose lists are being translated (`crate::list::thin`):
    /// what it is is known when they are.
    Lists(SubmissionQueue, Recordings, crate::pages::Snapshot),
    /// A signal of the queue's.
    Signal(usize, u64),
    /// A frame is shown: its layers and frame number.
    Present(Vec<PresentLayer>, u64, u64),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put
// it in the line and then, once it is taken out, by our thread alone (the
// flights it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Wait(usize, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings),
}

/// The recordings of a submission's lists, in order.
type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            &Job::Wait(fence, value) => Some(Ask::Wait(fence, value)),
            Job::Value(wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, lists, _) => Some(Ask::Lists(lists.clone())),
            _ => None,
        }
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, recordings, pages) = self else {
            return vec![self];
        };
        let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
        let jobs = jobs_of(queue, &lists, &pages);
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        QUEUED.fetch_sub(1, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn mark_now() -> u64 {
        if crate::port_journal::on() {
            crate::descriptor::round_after_now()
        } else {
            0
        }
    }

    fn mark_later() -> u64 {
        if crate::port_journal::on() {
            crate::descriptor::round_after_now()
        } else {
            0
        }
    }

    fn raises(&self) -> bool {
        if !crate::port_journal::on() {
            return true;
        }
        match self {
            Job::Value(wait) => wait.met(),
            _ => true,
        }
    }

    fn marked(&mut self, mark: u64) {
        crate::port_journal::set_mark(mark);
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            &Ask::Wait(fence, value) => crate::fence::completed(fence as This) >= value,
            Ask::Value(wait) => super::value_met(wait),
            Ask::Lists(recordings) => recordings.iter().all(|r| r.done()),
        }
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn send_before(&self, next: &Job) -> bool {
        let feed = overlap_feed();
        let early = early_submit();
        let joins = crate::host::joins().0;
        if !matches!(next, Job::Run(..)) || !(early || feed) || joins < 2 {
            return false;
        }
        // Off, this is the empty-queue check alone. On, depth 1 still sends.
        let depth = crate::host::host().and_then(|host| {
            if feed {
                host.submission_queue_depth()
            } else {
                host.submission_queue_empty().then_some(0)
            }
        });
        let send = send_current_first(true, joins, depth, early, feed);
        if send {
            EARLY_SENDS.fetch_add(1, Relaxed);
        }
        send
    }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        let (most, most_lists) = crate::host::joins();
        self.join_next(next, most, most_lists, signal_boundaries())
    }

    fn go(self, forced: bool) {
        self.run(forced);
    }
}

impl Job {
    // Return the same job to the lane without allocating when it must run alone.
    #[allow(clippy::result_large_err)]
    fn join_next(
        &mut self,
        next: Job,
        most: usize,
        most_lists: usize,
        signal_boundaries: bool,
    ) -> Result<bool, Job> {
        if most < 2 {
            return Err(next);
        }
        // Nothing but waits and signals that a submission may follow.
        let (count, lists, signals, pages) = match self {
            Job::Run(_, lists, order, pages) => (1, (&*lists, &*order), &[][..], pages),
            Job::Joined(_, lists, order, parts, signals, pages) => {
                (1 + parts.len(), (&*lists, &*order), &signals[..], pages)
            }
            _ => return Err(next),
        };
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(wait) => {
                let met = wait.met()
                    || crate::host::late_met_known(wait) == Some(true)
                    || crate::host::will_meet(hosts(), wait);
                if !met {
                    return Err(next);
                }
            }
            &Job::Wait(fence, value) => {
                if crate::fence::completed(fence as This) < value
                    && !signals.iter().any(|&(f, v)| f == fence && v >= value)
                {
                    return Err(next);
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, more, order, next_pages) => {
                // Hand off the preceding flight and its signals before
                // preparing the next part. Keep taking along queue waits
                // already satisfied by those signals in GPU order.
                if (signal_boundaries && !signals.is_empty()) || !pages.same(next_pages) {
                    return Err(next);
                }
                let runs: Vec<&crate::host::HostList> =
                    order.iter().map(|&i| more[i].host()).collect();
                if count >= most
                    || lists.1.len() + runs.len() > most_lists
                    || !crate::host::joinable(hosts(), &runs)
                {
                    return Err(next);
                }
            }
            Job::Joined(..) | Job::Present(..) | Job::Lists(..) => return Err(next),
        }
        let taken = std::mem::replace(self, Job::Wait(0, 0));
        let (queue, mut lists, mut order, mut parts, mut signals, pages) = match taken {
            Job::Run(queue, lists, order, pages) => (queue, lists, order, Vec::new(), Vec::new(), pages),
            Job::Joined(queue, lists, order, parts, signals, pages) => {
                (queue, lists, order, parts, signals, pages)
            }
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then, _) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals, pages);
        Ok(run)
    }

    fn run(self, forced: bool) {
        let began = Instant::now();
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(..) | Job::Value(..) | Job::Lists(..) => {}
            Job::Run(queue, lists, order, pages) => {
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue.address, || format!("RUN submission of {} lists (its thread's)", order.len()));
                match crate::host::host() {
                    Some(host) => host.execute_ring_parts(lists, order, &[], Some(queue.ring), &pages),
                    None => drop(lists),
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, lists, order, parts, signals, pages) => {
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue.address, || {
                    format!(
                        "RUN {} parts of submissions in one, {} lists (its thread's)",
                        1 + parts.len(),
                        order.len()
                    )
                });
                match crate::host::host() {
                    Some(host) => host.execute_ring_parts(lists, order, &parts, Some(queue.ring), &pages),
                    None => drop(lists),
                }
                QUEUED.fetch_sub(1 + parts.len() as u64, Relaxed);
                for (fence, value) in signals {
                    if !crate::host::late_signal(fence, value) {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
            Job::Signal(fence, value) => {
                if !crate::host::late_signal(fence, value) {
                    crate::fence::set(fence as This, value);
                }
            }
            Job::Present(mut layers, frame, mapping_ns) => {
                crate::pages::frame(frame, mapping_ns);
                for layer in &mut layers {
                    // (Its lists were not translated when the title
                    // presented: the state they left it in.)
                    if layer.state == u32::MAX {
                        layer.state = layer.texture.state.load(Relaxed);
                    }
                }
                if !layers.is_empty() || crate::host::card_clock::passes_on() {
                    super::show(&layers, frame);
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
        }
        crate::port_journal::set_mark(0);
        STATS[BUSY].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

static LANE: Lane<Job> = Lane::new();

/// Submissions and presents in the line that have not been given to the
/// host yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);
static EARLY_SENDS: AtomicU64 = AtomicU64::new(0);

/// Give an empty GPU queue the first part before the next part's preparation.
/// Each part keeps its existing list group and goes through the normal flight
/// and copy-back path. Joining still saves CPU work while the GPU has a backlog.
fn early_submit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_EARLY").is_some_and(|v| v == "1"))
}

/// Send the current part before preparing the next one while the card is
/// holding at most the part already in flight (`VICTORY_OVERLAP_FEED=1`).
/// Off, only [`early_submit`] on an empty queue does that.
fn overlap_feed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OVERLAP_FEED").is_some_and(|v| v == "1"))
}

/// Whether the part in hand goes to the card before the next run is prepared.
/// `depth` is how many host submissions the card has not finished, or `None`
/// when that is not known (the lock is busy, or the device was removed).
/// `feed` sends at depth 0 or 1. Without it, only an empty queue sends, and
/// only when `early` is set.
fn send_current_first(next_is_run: bool, joins: usize, depth: Option<u64>, early: bool, feed: bool) -> bool {
    if !next_is_run || joins < 2 {
        return false;
    }
    let Some(depth) = depth else {
        return false;
    };
    if feed { depth <= 1 } else { early && depth == 0 }
}

fn signal_boundaries() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !std::env::var_os("VICTORY_OVERLAP_SIGNAL_BOUNDARIES").is_some_and(|v| v == "1") {
            return false;
        }
        let allowed = crate::host::full_fence_writeback();
        if !allowed {
            tracing::info!("VICTORY_OVERLAP_SIGNAL_BOUNDARIES needs full write-back before fence publication");
        }
        allowed
    })
}

/// Since the last frame-rate line: submissions put in the line, presents,
/// the times they found things in it (the sum of their numbers) and the
/// most; what threads of the title waited, in microseconds, for room in
/// the line, at a present, and for a drain, and the drains; what our
/// thread worked; waits not met at a present; parts prepared together with
/// the one before them.
static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
const JOINED: usize = 10;

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`; 1: the frame before is sent, this one may
/// not be; 0: both are).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_FRAMES").unwrap_or(1))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights with the present sent ahead,
/// as the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // On by default since the wait before port 1's ordered clamps (no
        // stripes and no hair lost, kl106); `=0`: off.
        if std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "0") {
            return false;
        }
        if !crate::host::late_free_present() || !super::cuts() {
            tracing::warn!(
                "VICTORY_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: \
                 submissions are prepared by the thread that makes them"
            );
            return false;
        }
        let worker = || {
            #[cfg(windows)]
            {
                use windows_sys::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                };
                // SAFETY: this thread's own priority.
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            }
            crate::shadow::fast_host_thread(2);
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!(
                    "the thread that prepares and sends submissions ended"
                ));
            }
        };
        match std::thread::Builder::new().name("victory-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, \
                     not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "no thread to prepare submissions: the threads that make them do"
                );
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Relaxed)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
}

/// This thread does work the line waits for: it does not wait for the line.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This], pages: crate::pages::Snapshot) {
    let queue = SubmissionQueue { address: this as usize, ring: super::queue(this).ring };
    if crate::list::thin_on() {
        let recordings = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        let before = QUEUED.fetch_add(1, Relaxed);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        LANE.push(queue.address, [Job::Lists(queue, recordings, pages)]);
        room(before + 1);
        return;
    }
    let jobs = jobs_of(queue, lists, &pages);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue.address, jobs);
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// What a submission of `lists` to queue `this` is in the line.
fn jobs_of(queue: SubmissionQueue, lists: &[This], pages: &crate::pages::Snapshot) -> Vec<Job> {
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = super::first_cut(lists);
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue.address, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            queue.ring.kind
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        if order.is_empty() {
            crate::list::recycle(taken, &order);
        } else {
            jobs.push(Job::Run(queue, taken, order, pages.clone()));
        }
    }
    if first < lists.len() {
        for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
            jobs.extend(waits.into_iter().map(Job::Value));
            if order.is_empty() {
                crate::list::recycle(taken, &order);
            } else {
                jobs.push(Job::Run(queue, taken, order, pages.clone()));
            }
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let fence = fence as usize;
    LANE.push_behind(this as usize, false, Job::Signal(fence, value), || {
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence as This, value);
        }
    });
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line
/// and the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind(this as usize, always, Job::Wait(fence as usize, value), || {});
}

/// A present on queue `this` of `layers`, each in the state the lists
/// recorded so far leave it in.
pub(super) fn present(this: This, layers: Vec<PresentLayer>, frame: u64, mapping_ns: u64) {
    QUEUED.fetch_add(1, Relaxed);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    LANE.push(this as usize, [Job::Present(layers, frame, mapping_ns)]);
    let began = Instant::now();
    LANE.wait_presents(frames_most());
    STATS[AT_PRESENT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (VICTORY_ASYNC_SUBMIT): \
         {:.1} in {:.1} presents, {:.1} in the line when one was added (at most {:.0}); \
         that thread worked {:.1} ms; threads of the title waited {:.1} ms for room in \
         the line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a \
         present {:.2}; {:.1} of the submissions were prepared together with the one \
         before them (VICTORY_JOIN_PARTS)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames
    );
    if overlap_feed() {
        let early = EARLY_SENDS.swap(0, Relaxed) as f64 / frames;
        tracing::info!(
            "submission parts sent before preparing the next part: {early:.1} per frame \
             (VICTORY_OVERLAP_FEED=1, while at most one submission is still on the card)"
        );
    } else if early_submit() {
        let early = EARLY_SENDS.swap(0, Relaxed) as f64 / frames;
        tracing::info!("submission parts sent before preparing the next part: {early:.1} per frame (VICTORY_SUBMIT_EARLY=1)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn overlap_signal_boundary_keeps_later_work_behind_the_fence() {
        let queue = SubmissionQueue {
            address: 1,
            ring: super::super::Ring { kind: 0, console: None },
        };
        let make_run = || Job::Run(queue, Vec::new(), Vec::new(), crate::pages::Snapshot::default());
        for preserve in [false, true] {
            let fence = fence();
            let this = fence as This;
            let mut first = make_run();
            assert!(matches!(first.join_next(Job::Signal(fence, 1), 4, 48, preserve), Ok(false)));
            assert!(matches!(first.join_next(Job::Wait(fence, 1), 4, 48, preserve), Ok(false)));
            let later = first.join_next(make_run(), 4, 48, preserve);
            assert!(matches!(later, Err(Job::Run(..)) if preserve) || matches!(later, Ok(true) if !preserve));
            let Job::Joined(_, _, _, parts, signals, _) = first else {
                panic!("the first flight must carry its signal");
            };
            assert_eq!(parts.len(), usize::from(!preserve));
            assert_eq!(signals, [(fence, 1)]);
            assert_eq!(value(fence), 0);
            for (f, v) in signals {
                crate::fence::set(f as This, v);
            }
            assert_eq!(value(fence), 1);
            crate::object::slot::<extern "system" fn(This) -> u32>(this, 0x10)(this);
        }
    }

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
        /// Stands for the jobs, which are known once the fence has the value
        /// (a submission whose lists are being translated).
        Folded(usize, u64, Vec<T>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) | &T::Folded(fence, value, _) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn folded(&self) -> bool {
            matches!(self, T::Folded(..))
        }
        fn unfold(self) -> Vec<T> {
            match self {
                T::Folded(_, _, jobs) => jobs,
                other => vec![other],
            }
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..) | T::Folded(..))
        }
        fn send_before(&self, next: &T) -> bool {
            let named = matches!((self, next), (T::Group(names, ..), T::Group(..)) if names == &["early"]);
            let asked = SPLIT.with(|s| s.get()) && matches!((self, next), (T::Group(..), T::Group(..)));
            named || asked
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v)
                    if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) =>
                {
                    Ok(false)
                }
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
                T::Folded(..) => unreachable!("a folded job is unfolded"),
            }
        }
        fn mark_now() -> u64 {
            NOW.get()
        }
        fn mark_later() -> u64 {
            LATER.get()
        }
        fn marked(&mut self, mark: u64) {
            let name = match self {
                T::Run(name, _) | T::Slow(name, ..) => name.to_string(),
                T::Group(names, ..) => names.join("+"),
                _ => "?".into(),
            };
            MARKS.with(|m| m.borrow_mut().push((name, mark)));
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static MARKS: std::cell::RefCell<Vec<(String, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
        static SPLIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    struct ResetSplit;
    impl Drop for ResetSplit {
        fn drop(&mut self) {
            SPLIT.with(|s| s.set(false));
        }
    }

    #[test]
    fn overlap_feed_sends_only_while_the_card_queue_is_thin() {
        for depth in [Some(2u64), Some(3), Some(8)] {
            assert!(!send_current_first(true, 4, depth, true, false));
            assert!(!send_current_first(true, 4, depth, false, false));
            assert!(!send_current_first(true, 4, depth, true, true));
            assert!(!send_current_first(true, 4, depth, false, true));
        }
        assert!(send_current_first(true, 2, Some(0), true, false));
        assert!(!send_current_first(true, 2, Some(0), false, false));
        assert!(send_current_first(true, 2, Some(0), false, true));
        assert!(send_current_first(true, 2, Some(0), true, true));
        assert!(!send_current_first(true, 2, Some(1), true, false));
        assert!(!send_current_first(true, 2, Some(1), false, false));
        assert!(send_current_first(true, 2, Some(1), true, true));
        assert!(send_current_first(true, 2, Some(1), false, true));
        assert!(!send_current_first(true, 4, None, true, true));
        assert!(!send_current_first(true, 4, None, true, false));
        assert!(!send_current_first(true, 1, Some(0), true, true));
        assert!(!send_current_first(true, 0, Some(0), true, false));
        assert!(!send_current_first(false, 4, Some(0), true, true));
    }

    /// Sending the current part before the next one changes the groups, not
    /// the order of the runs or the fence they leave behind.
    #[test]
    fn feed_changes_grouping_and_keeps_run_and_signal_order() {
        let run = |split| {
            let _reset = ResetSplit;
            SPLIT.with(|s| s.set(split));
            let lane = Lane::new();
            let log: Log = Default::default();
            let f = fence();
            let part = |name| T::Group(vec![name], log.clone(), Vec::new());
            lane.push(1, [part("a"), T::Signal(f, 1, log.clone()), part("b"), part("c")]);
            look(&lane);
            let grouped = log.lock().unwrap().clone();
            let flat: Vec<String> = grouped.iter().flat_map(|s| s.split('+').map(|p| p.to_string())).collect();
            (grouped, flat, value(f))
        };
        let off = run(false);
        let on = run(true);
        assert_eq!(off.1, ["a", "b", "c"]);
        assert_eq!(on.1, off.1);
        assert_eq!(off.2, 1);
        assert_eq!(on.2, 1);
        assert_eq!(off.0, ["a+b+c"]);
        assert_eq!(on.0, ["a", "b", "c"]);
    }

    #[test]
    fn an_early_part_goes_before_the_next_group_and_keeps_its_signal() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("early"), T::Signal(f, 1, log.clone()), part("next"), part("later")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["early", "next+later"]);
        assert_eq!(crate::fence::completed(f as This), 1);
    }

    /// Renderer port #7: a submission is done with the mark taken when it
    /// was put in the line, or, behind a wait of its queue, at least the one
    /// taken when that wait went; one taken along with others uses the
    /// highest mark of all.
    #[test]
    fn a_submission_needs_what_was_written_before_it_and_its_queues_waits() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        NOW.set(5);
        lane.push(1, [run("a")]);
        NOW.set(6);
        lane.push(1, [T::Wait(f, 1), run("b")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("a".to_string(), 5)], "b stands at its wait");
        LATER.set(9);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(MARKS.take(), [("b".to_string(), 9)]);
        NOW.set(7);
        lane.push(2, [run("c")]);
        NOW.set(3);
        lane.push(1, [run("d")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("c".to_string(), 7), ("d".to_string(), 9)]);
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(10);
        LATER.set(12);
        lane.push(3, [part("x"), T::Wait(f, 1), part("y")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("x+y".to_string(), 12)]);
        lane.push(3, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(MARKS.take().is_empty());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "x+y", "present"]);
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f),
            super::super::S_OK
        );
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    /// A queue's order is kept, a wait for another queue's signal holds
    /// only what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || {
            panic!("the queue is not empty")
        });
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A submission whose parts are not known yet holds its queue, and a
    /// present behind it is not forced past it; once known, its parts take
    /// its place, in order, and are taken along as any others; the counts
    /// come out even.
    #[test]
    fn a_folded_submission_holds_its_place_until_its_parts_are_known() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [run("before")]);
        lane.push(1, [T::Folded(f, 1, vec![part("a"), part("b"), run("x")])]);
        lane.push(1, [run("c")]);
        lane.push(2, [T::Present("present", log.clone())]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["before"], "nothing is forced past it");
        assert_eq!(lane.lock().runs, 2);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["before", "a+b", "x", "c", "present"]);
        assert_eq!(FORCED_HERE.get(), 0);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// With the thread: a fence behind a submission is not reached before
    /// the submission has been done, presents hold the title back a frame
    /// later, and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || {
            panic!("behind the submission")
        });
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }
}
