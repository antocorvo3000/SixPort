//! Hot title pages in video memory, behind `VICTORY_SHADER_PAGES_VRAM=1`
//! (needs `VICTORY_SHADER_PAGES=1`; off by default, and nothing here is
//! allocated or asked while it is off).
//!
//! The card reads the title's sections (system memory) across the bus, some
//! 3.6 GB/s on the RX 6800 XT, and its own memory at some 170 GB/s. Pages
//! the card reads and neither the CPU nor the card writes are copied into
//! buffers in video memory, and the page table the shaders read points at
//! the copy: the entry names a section slot and a page index as always, the
//! slot is one of the last [`VRAM_SLOTS`] (the shader does not change).
//!
//! Which pages:
//! - read: the buffer views the title makes (constant buffers, buffer
//!   shader resource views, [`note_view`]) and the root views of paged
//!   programs that do not store ([`note_root`]), noted by title address
//!   range; their pages are taken in as they are noted, a capped number
//!   per submission ([`admit_pages`]).
//! - never: pages the card may write. Every unordered access view's whole
//!   buffer and counter, every root view of a paged program that stores (the
//!   outermost title buffer holding it, else 16 MiB from it), and title
//!   memory the legacy path placed a host buffer over (`inplace`, `port`).
//!   These title ranges are kept for good; the physical page each shows,
//!   then and at every later mapping into them, is kept too (a write through
//!   one view of a page changes every view of it).
//! - the CPU's writes: each cached page is watched (`crate::watch::writes`,
//!   guarded): a write to it after it was copied is found at the next
//!   submission. A page found written is copied up again, once; written
//!   again in the next frame it goes back to its section and stays there
//!   for [`COOLDOWN`] frames (a page the CPU streams is read from where the
//!   CPU puts it). Runtime notices of writes and every mapping change over
//!   a cached page count as writes.
//!
//! Ordering (a submission never reads a copy older than the CPU's last write
//! before it): [`plan`] runs at the host submission (`prepare_submission`,
//! under the host submission lock), which is after the title's
//! `ExecuteCommandLists` for the same lists. For every cached page it asks
//! the watch then, so a CPU write finished before that asking is in the
//! answer (a write to a guarded page faults and is noted before it is
//! made; a write the runtime makes is told, [`cpu_wrote`], before the title
//! can see it complete). A written page gets a copy from its section, or
//! its section entry back, in the list the table changes are in, which the
//! same queue runs before the title's lists. The copy reads the section when
//! the card runs it, at or after the asking. A write after the asking
//! faults again (the asking guarded the page anew) and is found by the next
//! submission's asking, as the console's card would see it no earlier than
//! that submission either. Pages the card may write are never copied, so
//! there is nothing to bring back; a range noted writable is checked at the
//! next submission, and the views and root views of a submission's lists
//! are all noted while its lists are recorded, before it is submitted.

use super::{BLOCK_WORDS, Directory, PAGE, SECTION_SLOTS, UNSUPPORTED, lock};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Section slots, the last of the table's, whose buffers are in video memory.
pub(super) const VRAM_SLOTS: u32 = 2;
/// The first of them; title sections take the slots before it.
pub(super) const FIRST_SLOT: u32 = SECTION_SLOTS - VRAM_SLOTS;
/// Pages of one video memory slot (1 GiB, below the 2 GiB of a raw view).
pub(super) const SLOT_PAGES: u32 = 16_384;
/// Frames a page found written twice in a row stays in its section.
const COOLDOWN: u64 = 300;
/// Frames a read range goes unnoted before its pages give way to others.
const IDLE: u64 = 120;
/// Frames before a noted read range is looked through again for pages not
/// taken in (not mapped then, or no room).
const RESCAN: u64 = 60;
/// Bytes from a root view that may be written when no title buffer holds it.
const UNKNOWN_WRITE: u64 = 16 << 20;
/// Bytes read from a root view when no title buffer holds it.
const UNKNOWN_READ: u64 = PAGE as u64;

/// Whether the switch is on (and shader pages with it).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_SHADER_PAGES_VRAM").is_some_and(|v| v == "1");
        let on = asked && super::enabled();
        if asked && !on {
            tracing::warn!("VICTORY_SHADER_PAGES_VRAM=1 requires VICTORY_SHADER_PAGES=1");
        }
        on
    })
}

fn env_mb(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Video memory pages for the cache: `VICTORY_SHADER_PAGES_VRAM_MB`
/// (default 1024, at most 2048).
pub(super) fn budget_pages() -> u32 {
    let pages = env_mb("VICTORY_SHADER_PAGES_VRAM_MB", 1024).saturating_mul(16);
    pages.clamp(1, u64::from(VRAM_SLOTS * SLOT_PAGES)) as u32
}

/// Pages taken in per submission at most: `VICTORY_SHADER_PAGES_VRAM_ADMIT_MB`
/// (default 64).
fn admit_pages() -> usize {
    env_mb("VICTORY_SHADER_PAGES_VRAM_ADMIT_MB", 64)
        .saturating_mul(16)
        .clamp(1, u64::from(VRAM_SLOTS * SLOT_PAGES)) as usize
}

/// The page table entry of video memory page `vram`.
pub(super) fn entry_of(vram: u32) -> u32 {
    let slot = FIRST_SLOT + vram / SLOT_PAGES;
    ((slot + 1) << 27) | (vram % SLOT_PAGES)
}

fn lookup(dir: &Directory, page: u64) -> u32 {
    let window = (page / BLOCK_WORDS as u64) as u32;
    dir.get(&window)
        .map_or(0, |b| b.words[(page % BLOCK_WORDS as u64) as usize])
}

/// An entry naming a page of a title section (not a cached copy).
fn is_section(entry: u32) -> bool {
    entry != UNSUPPORTED && (entry >> 27) != 0 && (entry >> 27) - 1 < FIRST_SLOT
}

fn page_span(at: u64, len: u64) -> (u64, u64) {
    let page = PAGE as u64;
    (at / page, at.saturating_add(len).div_ceil(page))
}

/// Merged page ranges `[first, last)`.
#[derive(Default)]
struct Spans(BTreeMap<u64, u64>);

impl Spans {
    fn covers(&self, page: u64) -> bool {
        self.0
            .range(..=page)
            .next_back()
            .is_some_and(|(_, &end)| page < end)
    }

    fn holds(&self, first: u64, last: u64) -> bool {
        self.0
            .range(..=first)
            .next_back()
            .is_some_and(|(_, &end)| last <= end)
    }

    fn insert(&mut self, mut first: u64, mut last: u64) {
        if let Some((&s, &e)) = self.0.range(..=first).next_back()
            && e >= first
        {
            first = s;
            last = last.max(e);
        }
        let over: Vec<u64> = self.0.range(first..=last).map(|(&s, _)| s).collect();
        for s in over {
            last = last.max(self.0.remove(&s).unwrap_or(s));
        }
        self.0.insert(first, last);
    }
}

struct Read {
    end: u64,
    last: u64,
    cursor: u64,
    scanned: u64,
    queued: bool,
}

struct Entry {
    /// The section entry the copy was taken from.
    phys: u32,
    vram: u32,
    /// The watch's asking the copy is newer than.
    asking: u64,
    /// The read range it was taken in by.
    read: u64,
    /// The frame it was last found written (0: never).
    dirty: u64,
    /// Written by the runtime's word or remapped: copy it again.
    forced: bool,
}

/// One page copy from a section to video memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PageCopy {
    pub(super) slot: u32,
    pub(super) page: u32,
    pub(super) vram: u32,
}

/// What became of the cache in one submission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Counts {
    pub(super) admitted: u64,
    pub(super) recopied: u64,
    pub(super) evicted_cpu: u64,
    pub(super) evicted_card: u64,
    pub(super) evicted_remap: u64,
    pub(super) evicted_idle: u64,
}

pub(super) struct Cache {
    capacity: u32,
    admit: usize,
    writable: Spans,
    excluded: HashSet<u32>,
    reads: BTreeMap<u64, Read>,
    hot: VecDeque<u64>,
    entries: BTreeMap<u64, Entry>,
    free: Vec<u32>,
    next: u32,
    cooling: HashMap<u64, u64>,
    generation: u64,
    overlay: Option<(Arc<Directory>, u64, Arc<Directory>)>,
    idle: u64,
}

/// Pages to ask the watch about, and pages to take in.
pub(super) struct Gather {
    check: Vec<u64>,
    admit: Vec<(u64, u32, u64)>,
}

impl Gather {
    /// Page runs `[first, last)` to ask the watch about.
    pub(super) fn runs(&self) -> Vec<(u64, u64)> {
        let mut pages: Vec<u64> = self
            .check
            .iter()
            .copied()
            .chain(self.admit.iter().map(|a| a.0))
            .collect();
        pages.sort_unstable();
        pages.dedup();
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for page in pages {
            match runs.last_mut() {
                Some(run) if run.1 == page => run.1 += 1,
                _ => runs.push((page, page + 1)),
            }
        }
        runs
    }
}

/// The watch's answer for one page: its asking number, and the asking that
/// last found it written (if one did). `None`: the page is not watched.
pub(super) type Answer = Option<(u64, Option<u64>)>;

impl Cache {
    pub(super) fn new(capacity: u32, admit: usize) -> Self {
        Self {
            capacity,
            admit,
            writable: Spans::default(),
            excluded: HashSet::new(),
            reads: BTreeMap::new(),
            hot: VecDeque::new(),
            entries: BTreeMap::new(),
            free: Vec::new(),
            next: 0,
            cooling: HashMap::new(),
            generation: 0,
            overlay: None,
            idle: IDLE,
        }
    }

    pub(super) fn cached(&self) -> usize {
        self.entries.len()
    }

    /// The title reads `[first, last)` (pages) in `frame`.
    pub(super) fn note_read(&mut self, first: u64, last: u64, frame: u64) {
        if first >= last {
            return;
        }
        let r = self.reads.entry(first).or_insert(Read {
            end: last,
            last: frame,
            cursor: first,
            scanned: 0,
            queued: false,
        });
        r.end = r.end.max(last);
        r.last = frame;
        if !r.queued && (r.scanned == 0 || frame >= r.scanned + RESCAN) {
            r.queued = true;
            r.cursor = first;
            self.hot.push_back(first);
        }
    }

    /// The card may write `[first, last)` (pages); false if already known.
    pub(super) fn note_writable(&mut self, first: u64, last: u64) -> bool {
        if first >= last || self.writable.holds(first, last) {
            return false;
        }
        self.writable.insert(first, last);
        true
    }

    /// The physical pages `dir` shows in `[first, last)` are never cached.
    pub(super) fn exclude(&mut self, dir: &Directory, first: u64, last: u64) {
        for page in first..last {
            let entry = lookup(dir, page);
            if is_section(entry) {
                self.excluded.insert(entry);
            }
        }
    }

    /// `[first, first + entries.len())` was mapped to `entries` or unmapped.
    pub(super) fn remapped(&mut self, first: u64, count: u64, entry: impl Fn(u64) -> u32) {
        for page in first..first + count {
            if self.writable.covers(page) {
                let e = entry(page - first);
                if is_section(e) {
                    self.excluded.insert(e);
                }
            }
        }
        self.force(first, first + count);
    }

    /// Copy `[first, last)`'s cached pages again before the next submission.
    pub(super) fn force(&mut self, first: u64, last: u64) {
        for (_, e) in self.entries.range_mut(first..last) {
            e.forced = true;
        }
    }

    fn evict(&mut self, page: u64) {
        if let Some(e) = self.entries.remove(&page) {
            self.free.push(e.vram);
            self.generation += 1;
        }
    }

    fn room(&self) -> usize {
        self.free.len() + (self.capacity - self.next) as usize
    }

    fn take_room(&mut self) -> Option<u32> {
        if let Some(v) = self.free.pop() {
            return Some(v);
        }
        (self.next < self.capacity).then(|| {
            self.next += 1;
            self.next - 1
        })
    }

    fn last_read(&self, e: &Entry) -> u64 {
        self.reads.get(&e.read).map_or(0, |r| r.last)
    }

    pub(super) fn gather(&mut self, snap: &Directory, frame: u64, counts: &mut Counts) -> Gather {
        self.cooling.retain(|_, until| *until > frame);
        let mut want = self.admit.min(self.capacity as usize);
        if !self.hot.is_empty() && self.room() < want {
            // Pages of ranges not read lately give way, the oldest first.
            let mut idle: Vec<(u64, u64)> = self
                .entries
                .iter()
                .map(|(&page, e)| (self.last_read(e), page))
                .filter(|&(last, _)| last + self.idle < frame)
                .collect();
            idle.sort_unstable();
            for (_, page) in idle.into_iter().take(want - self.room()) {
                self.evict(page);
                counts.evicted_idle += 1;
            }
        }
        want = want.min(self.room());
        let mut admit = Vec::new();
        let mut taken = HashSet::new();
        while admit.len() < want
            && let Some(&first) = self.hot.front()
        {
            let Some(r) = self.reads.get(&first) else {
                self.hot.pop_front();
                continue;
            };
            let (mut page, end) = (r.cursor, r.end);
            while page < end && admit.len() < want {
                let entry = lookup(snap, page);
                if !self.entries.contains_key(&page)
                    && !self.cooling.contains_key(&page)
                    && !self.writable.covers(page)
                    && is_section(entry)
                    && !self.excluded.contains(&entry)
                    && taken.insert(page)
                {
                    admit.push((page, entry, first));
                }
                page += 1;
            }
            let r = self.reads.get_mut(&first).unwrap();
            r.cursor = page;
            if page >= end {
                r.queued = false;
                r.scanned = frame;
                self.hot.pop_front();
            }
        }
        Gather {
            check: self.entries.keys().copied().collect(),
            admit,
        }
    }

    pub(super) fn apply(
        &mut self,
        snap: &Arc<Directory>,
        frame: u64,
        gather: Gather,
        answer: impl Fn(u64) -> Answer,
        counts: &mut Counts,
    ) -> (Arc<Directory>, Vec<PageCopy>) {
        let copy = |phys: u32, vram: u32| PageCopy {
            slot: (phys >> 27) - 1,
            page: phys & 0x7ff_ffff,
            vram,
        };
        let mut copies = Vec::new();
        for page in gather.check {
            let Some(e) = self.entries.get(&page) else {
                continue;
            };
            let ans = answer(page);
            if lookup(snap, page) != e.phys || ans.is_none() {
                self.evict(page);
                counts.evicted_remap += 1;
                continue;
            }
            if self.excluded.contains(&e.phys) || self.writable.covers(page) {
                self.evict(page);
                counts.evicted_card += 1;
                continue;
            }
            let (now, written) = ans.unwrap();
            let e = self.entries.get_mut(&page).unwrap();
            if !e.forced && written.is_none_or(|w| w <= e.asking) {
                continue;
            }
            if e.dirty != 0 && frame <= e.dirty + 1 {
                self.evict(page);
                self.cooling.insert(page, frame + COOLDOWN);
                counts.evicted_cpu += 1;
                continue;
            }
            e.asking = now;
            e.dirty = frame;
            e.forced = false;
            copies.push(copy(e.phys, e.vram));
            counts.recopied += 1;
        }
        for (page, phys, read) in gather.admit {
            if self.entries.contains_key(&page)
                || lookup(snap, page) != phys
                || self.excluded.contains(&phys)
                || self.writable.covers(page)
            {
                continue;
            }
            let Some((now, _)) = answer(page) else {
                continue;
            };
            let Some(vram) = self.take_room() else {
                break;
            };
            self.entries.insert(
                page,
                Entry {
                    phys,
                    vram,
                    asking: now,
                    read,
                    dirty: 0,
                    forced: false,
                },
            );
            self.generation += 1;
            copies.push(copy(phys, vram));
            counts.admitted += 1;
        }
        (self.overlay(snap), copies)
    }

    /// `snap` with every cached page pointing at its copy. Every entry was
    /// checked against `snap` by [`Cache::apply`].
    fn overlay(&mut self, snap: &Arc<Directory>) -> Arc<Directory> {
        if let Some((s, generation, made)) = &self.overlay
            && Arc::ptr_eq(s, snap)
            && *generation == self.generation
        {
            return made.clone();
        }
        let mut dir = snap.clone();
        if !self.entries.is_empty() {
            let d = Arc::make_mut(&mut dir);
            for (&page, e) in &self.entries {
                let window = (page / BLOCK_WORDS as u64) as u32;
                if let Some(block) = d.get_mut(&window) {
                    Arc::make_mut(block).words[(page % BLOCK_WORDS as u64) as usize] =
                        entry_of(e.vram);
                }
            }
        }
        self.overlay = Some((snap.clone(), self.generation, dir.clone()));
        dir
    }
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

fn with_cache<R>(f: impl FnOnce(&mut Cache) -> R) -> R {
    let mut cache = lock(&CACHE);
    f(cache.get_or_insert_with(|| Cache::new(budget_pages(), admit_pages())))
}

/// Since the last frame line: pages taken in, copied again, sent back for
/// CPU writes, for card writes, for mapping changes, for room; bytes copied
/// up; nanoseconds planning; then the pages cached now.
static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

fn count(counts: &Counts, copies: usize, ns: u64, cached: usize) {
    let c = [
        counts.admitted,
        counts.recopied,
        counts.evicted_cpu,
        counts.evicted_card,
        counts.evicted_remap,
        counts.evicted_idle,
        (copies * PAGE) as u64,
        ns,
    ];
    for (stat, n) in STATS.iter().zip(c) {
        stat.fetch_add(n, Relaxed);
    }
    STATS[8].store(cached as u64, Relaxed);
}

/// The frame line's numbers, taken: (pages cached, pages taken in, copied
/// again, sent back for CPU writes, card writes, mapping changes, room,
/// bytes copied up, planning ms).
pub(super) fn take_frame() -> FrameStats {
    let t = |i: usize| STATS[i].swap(0, Relaxed);
    FrameStats {
        cached: STATS[8].load(Relaxed),
        admitted: t(0),
        recopied: t(1),
        evicted_cpu: t(2),
        evicted_card: t(3),
        evicted_remap: t(4),
        evicted_idle: t(5),
        bytes_up: t(6),
        plan_ms: t(7) as f64 / 1e6,
    }
}

#[derive(Debug, Default)]
pub(super) struct FrameStats {
    pub(super) cached: u64,
    pub(super) admitted: u64,
    pub(super) recopied: u64,
    pub(super) evicted_cpu: u64,
    pub(super) evicted_card: u64,
    pub(super) evicted_remap: u64,
    pub(super) evicted_idle: u64,
    pub(super) bytes_up: u64,
    pub(super) plan_ms: f64,
}

/// The watch's answers for the runs of `gather`, asked with no lock of
/// this module held (a write fault or notice may need it).
fn ask(gather: &Gather) -> HashMap<u64, Answer> {
    let mut answers = HashMap::new();
    for (first, last) in gather.runs() {
        let found = crate::watch::writes(first as usize * PAGE, last as usize * PAGE, true);
        for page in first..last {
            answers.insert(page, found.as_ref().map(|(now, _)| (*now, None)));
        }
        if let Some((now, pages)) = found {
            for (page, when) in pages {
                let page = page as u64;
                if (first..last).contains(&page) {
                    answers.insert(page, Some((now, Some(when))));
                }
            }
        }
    }
    answers
}

/// The table `snap` with cached pages pointing at their copies, and the
/// copies to make before the submission's lists. Called by the submission
/// path with the table's lock held.
pub(super) fn plan(snap: &Arc<Directory>) -> (Arc<Directory>, Vec<PageCopy>) {
    let began = Instant::now();
    let frame = crate::frame::current() + 1;
    let mut counts = Counts::default();
    let gather = with_cache(|c| c.gather(snap, frame, &mut counts));
    let answers = ask(&gather);
    let (dir, copies, cached) = with_cache(|c| {
        let (dir, copies) = c.apply(
            snap,
            frame,
            gather,
            |page| answers.get(&page).copied().flatten(),
            &mut counts,
        );
        (dir, copies, c.cached())
    });
    count(&counts, copies.len(), began.elapsed().as_nanos() as u64, cached);
    (dir, copies)
}

/// A view the title made: what it reads or may write.
#[cfg(windows)]
pub(crate) fn note_view(view: &crate::descriptor::View) {
    use crate::descriptor::View;
    if !on() {
        return;
    }
    let bytes = |r: usize| crate::resource::buffer_bytes(r as crate::object::This);
    match view {
        View::Unordered(resource, counter, _) => {
            for r in [*resource, *counter] {
                if r != 0
                    && let Some((at, len)) = bytes(r)
                {
                    note_written(at as u64, len);
                }
            }
        }
        View::Placed(true, ..) => {
            if let Some((at, len)) = crate::descriptor::host::buffer_extent(view) {
                note_written(at, len);
            }
        }
        View::Constant(at, len) => note_read(*at, u64::from(*len)),
        View::Shader(..) | View::Placed(false, ..) => {
            if let Some((at, len)) = crate::descriptor::host::buffer_range(view) {
                note_read(at, len);
            }
        }
        View::Sampler(_) | View::ConsoleSampler(_) => {}
    }
}

thread_local! {
    static ROOTS: RefCell<(u64, HashSet<(u64, bool)>)> = RefCell::new((u64::MAX, HashSet::new()));
}

/// A paged program is bound with a root view at `address`; `write` if
/// the program stores. Once a frame per address and thread.
pub(crate) fn note_root(address: u64, write: bool) {
    if !on() || address == 0 {
        return;
    }
    let frame = crate::frame::current();
    let fresh = ROOTS.with(|roots| {
        let mut roots = roots.borrow_mut();
        if roots.0 != frame {
            *roots = (frame, HashSet::new());
        }
        roots.1.insert((address, write))
    });
    if !fresh {
        return;
    }
    let extent = crate::shadow::outer_extent(address);
    if write {
        let (at, end) = extent.unwrap_or((address, address + UNKNOWN_WRITE));
        note_written(at, end - at);
    } else {
        let (at, end) = extent.unwrap_or((address, address + UNKNOWN_READ));
        note_read(at, end - at);
    }
}

/// The card reads title memory `[at, at + len)`.
pub(crate) fn note_read(at: u64, len: u64) {
    if on() && len != 0 {
        let (first, last) = page_span(at, len);
        let frame = crate::frame::current() + 1;
        with_cache(|c| c.note_read(first, last, frame));
    }
}

/// The card may write title memory `[at, at + len)`: never cached.
pub(crate) fn note_written(at: u64, len: u64) {
    if !on() || len == 0 {
        return;
    }
    let (first, last) = page_span(at, len);
    // The range first, then the pages mapped there now: a mapping made
    // between the two finds the range ([`remapped`]).
    if !with_cache(|c| c.note_writable(first, last)) {
        return;
    }
    let dir = super::views().clone();
    with_cache(|c| c.exclude(&dir, first, last));
}

/// The table changed over `[at, at + len)`: `entry(i)` is page `i`'s entry now.
pub(super) fn remapped(at: usize, len: usize, entry: impl Fn(u64) -> u32) {
    let (first, last) = page_span(at as u64, len as u64);
    with_cache(|c| c.remapped(first, last - first, entry));
}

/// The runtime wrote title memory `[at, at + len)` itself.
pub(crate) fn cpu_wrote(at: usize, len: usize) {
    if on() && len != 0 {
        let (first, last) = page_span(at as u64, len as u64);
        with_cache(|c| c.force(first, last));
    }
}

#[cfg(test)]
mod tests;
