//! Parallel host calls for independent physical page changes.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{LazyLock, mpsc};
use std::time::{Duration, Instant};

use super::*;

const GROUP: usize = 64;
const AUTO_THREADS: usize = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Fixed(usize),
    Auto,
}

fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("auto") => Mode::Auto,
        value => Mode::Fixed(
            value
                .and_then(|n| n.parse::<usize>().ok())
                .unwrap_or(1)
                .clamp(1, 32),
        ),
    }
}

static MODE: LazyLock<Mode> =
    LazyLock::new(|| parse(std::env::var("VICTORY_MAP_THREADS").ok().as_deref()));
static BUSY: AtomicBool = AtomicBool::new(false);

pub(super) fn enabled() -> bool {
    *MODE != Mode::Fixed(1)
}

pub(super) fn threads() -> usize {
    match *MODE {
        Mode::Fixed(n) => n,
        Mode::Auto if BUSY.load(Ordering::Relaxed) => AUTO_THREADS,
        Mode::Auto => 1,
    }
}

pub(super) struct Measure(Instant);

pub(super) fn measure() -> Option<Measure> {
    (*MODE == Mode::Auto).then(|| Measure(Instant::now()))
}

fn busy_after(was_busy: bool, spent: Duration, elapsed: Duration) -> bool {
    spent > elapsed / if was_busy { 20 } else { 4 }
}

impl Drop for Measure {
    fn drop(&mut self) {
        const WINDOW: Duration = Duration::from_millis(250);
        static WINDOW_STATE: Mutex<Option<(Instant, Duration)>> = Mutex::new(None);
        let mut state = WINDOW_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let (start, spent) = state.get_or_insert((self.0, Duration::ZERO));
        *spent += now - self.0.max(*start);
        let elapsed = now - *start;
        if elapsed >= WINDOW {
            let was_busy = BUSY.load(Ordering::Relaxed);
            let busy = busy_after(was_busy, *spent, elapsed);
            if busy != was_busy {
                BUSY.store(busy, Ordering::Relaxed);
                tracing::info!(
                    threads = if busy { AUTO_THREADS } else { 1 },
                    "automatic page-mapping width changed"
                );
            }
            *state = Some((now, Duration::ZERO));
        }
    }
}

fn page_aligned(at: usize) -> bool {
    at != 0 && at.is_multiple_of(PAGE) && at.checked_add(PAGE).is_some()
}

/// Return the previous view only when it can be replaced without touching a
/// neighbouring page. A view spanning multiple pages uses the serial path.
fn previous(physical: &Physical, at: usize) -> Option<Option<Slice>> {
    match physical.view_at(at) {
        None => Some(None),
        Some((base, PAGE, slice)) if base == at => Some(Some(slice.clone())),
        _ => None,
    }
}

enum Prepared {
    Change(Change),
    Skip,
    Serial,
}

pub(super) fn scatter(requested: &[(usize, usize)], threads: usize) -> bool {
    let _pages = victory_gpu::pages::mapping();
    grouped(
        requested.len(),
        threads,
        |physical, seen, i| {
            let (at, page) = requested[i];
            if !page_aligned(at) || seen.contains(&at) {
                return Prepared::Serial;
            }
            let next = if page == 0 {
                if physical.view_at(at).is_none() {
                    victory_gpu::title_memory_redundant(victory_gpu::MapRedundant::SamePage, 1);
                    if map_skip_same() {
                        return Prepared::Skip;
                    }
                }
                None
            } else {
                // The serial path may rearrange fresh slices of this heap.
                if port_on() && in_low_reservation(at) {
                    return Prepared::Serial;
                }
                let Some(slice) = physical.pages.get(&page).cloned() else {
                    return Prepared::Serial;
                };
                if physical.slice_at(at).is_some_and(|cur| cur.same(&slice)) {
                    victory_gpu::title_memory_redundant(victory_gpu::MapRedundant::SamePage, 1);
                    if map_skip_same() {
                        return Prepared::Skip;
                    }
                }
                Some(slice)
            };
            let Some(before) = previous(physical, at) else {
                return Prepared::Serial;
            };
            if before.is_some() && next.is_some() {
                victory_gpu::title_memory_redundant(victory_gpu::MapRedundant::UnmapThenMap, 1);
            }
            Prepared::Change(Change { at, before, next })
        },
        |i| {
            let (at, page) = requested[i];
            let page = if page == 0 {
                std::ptr::null()
            } else {
                &raw const page
            };
            !map_physical_pages(at as *mut c_void, 1, page).is_null()
        },
    )
}

fn in_low_reservation(at: usize) -> bool {
    LOW_RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(start, len)| start <= at && at + PAGE <= start + len)
}

pub(super) fn repeat(to: u64, from: u64, count: u32, threads: usize) -> bool {
    let _pages = victory_gpu::pages::mapping();
    let (to, from) = (to as usize, from as usize);
    let serial = |i| map_alias_with_threads((to + i * PAGE) as u64, from as u64, PAGE as u64, 1);
    let count = count as usize;
    if count < 2 || threads <= 1 || !page_aligned(from) || to.checked_add(count * PAGE).is_none() {
        return (0..count).all(serial);
    }
    grouped(
        count,
        threads,
        |physical, seen, i| {
            let at = to + i * PAGE;
            if !page_aligned(at) || at == from || seen.contains(&from) {
                return Prepared::Serial;
            }
            let Some(target) = physical.slice_at(from) else {
                return Prepared::Serial;
            };
            if physical.slice_at(at).is_some_and(|cur| cur.same(&target)) {
                victory_gpu::title_memory_redundant(victory_gpu::MapRedundant::SamePage, 1);
                if map_skip_same() {
                    return Prepared::Skip;
                }
            }
            let Some(before) = previous(physical, at) else {
                return Prepared::Serial;
            };
            if before.is_some() {
                victory_gpu::title_memory_redundant(victory_gpu::MapRedundant::UnmapThenMap, 1);
            }
            Prepared::Change(Change {
                at,
                before,
                next: Some(target),
            })
        },
        serial,
    )
}

/// Gather an ordered prefix of independent changes. Resolve later inputs
/// after the preceding group has published their views.
fn grouped(
    n: usize,
    threads: usize,
    prepare: impl Fn(&Physical, &HashSet<usize>, usize) -> Prepared,
    serial: impl Fn(usize) -> bool,
) -> bool {
    let mut start = 0;
    while start < n {
        let mut physical = physical();
        let mut seen = HashSet::with_capacity(GROUP);
        let mut changes = Vec::new();
        let mut consumed = 0usize;
        for i in start..n {
            match prepare(&physical, &seen, i) {
                Prepared::Change(change) => {
                    seen.insert(change.at);
                    changes.push(change);
                    consumed += 1;
                    if changes.len() >= GROUP {
                        break;
                    }
                }
                Prepared::Skip => {
                    consumed += 1;
                }
                Prepared::Serial => break,
            }
        }
        if changes.is_empty() {
            if consumed > 0 {
                start += consumed;
                continue;
            }
            drop(physical);
            if !serial(start) {
                return false;
            }
            start += 1;
        } else {
            start += consumed;
            let ranges = merged(changes.iter().map(|change| (change.at, PAGE)).collect());
            let _remapping = victory_gpu::title_memory_remapping_ranges(&ranges);
            if !apply(&mut physical, changes, threads) {
                return false;
            }
        }
    }
    true
}

fn unmap_crossing_or_multipage(physical: &mut Physical, to: usize, from: usize, len: usize) {
    let end = to + len;
    let first = physical
        .views
        .range(..=to)
        .next_back()
        .filter(|&(&at, &(size, _))| at + size > to)
        .map(|(&at, &(_, _))| at);
    let candidates: Vec<(usize, usize)> = first
        .into_iter()
        .chain(physical.views.range(to + 1..end).map(|(&at, _)| at))
        .filter_map(|at| {
            let (size, _) = physical.views.get(&at)?;
            (at < to || at + *size > end || *size != PAGE || !page_aligned(at)).then_some((at, *size))
        })
        .collect();
    for (v_at, v_size) in candidates {
        let ov_start = v_at.max(to);
        let ov_end = (v_at + v_size).min(end);
        let any_changed = (ov_start..ov_end).step_by(PAGE).any(|dst| {
            let src = from + (dst - to);
            let same = physical
                .slice_at(src)
                .is_some_and(|t| physical.slice_at(dst).is_some_and(|c| c.same(&t)));
            !same
        });
        if any_changed {
            unmap(physical, ov_start, ov_end - ov_start);
        }
    }
}

/// Parallel phase of a GPU mapping range, under the caller's range guard.
pub(super) fn alias_range(
    physical: &mut Physical,
    to: usize,
    from: usize,
    len: usize,
    threads: usize,
) -> Option<bool> {
    let end = to.checked_add(len)?;
    if len < 2 * PAGE || !page_aligned(to) || !len.is_multiple_of(PAGE) {
        return None;
    }
    if from == 0 {
        return clear_range(physical, to, len, threads);
    }
    let from_end = from.checked_add(len)?;
    if !page_aligned(from) || (from < end && to < from_end) {
        return None;
    }
    if map_skip_same() {
        unmap_crossing_or_multipage(physical, to, from, len);
        let total = len / PAGE;
        let mut changes = Vec::with_capacity(GROUP);
        for i in 0..total {
            let dst = to + i * PAGE;
            let Some(target) = physical.slice_at(from + i * PAGE) else {
                if !changes.is_empty() && !apply(physical, changes, threads) {
                    return Some(false);
                }
                return Some(false);
            };
            if physical.slice_at(dst).is_some_and(|cur| cur.same(&target)) {
                continue;
            }
            let before = match physical.view_at(dst) {
                Some((base, PAGE, slice)) if base == dst => Some(slice.clone()),
                None => None,
                Some(_) => {
                    unmap(physical, dst, PAGE);
                    None
                }
            };
            changes.push(Change {
                at: dst,
                before,
                next: Some(target),
            });
            if changes.len() == GROUP {
                let batch = std::mem::take(&mut changes);
                if !apply(physical, batch, threads) {
                    return Some(false);
                }
            }
        }
        if !changes.is_empty() && !apply(physical, changes, threads) {
            return Some(false);
        }
        return Some(true);
    }
    // A GPU range clears its entire destination before mapping its first page.
    match clear_range(physical, to, len, threads) {
        None => unmap(physical, to, len),
        Some(false) => return Some(false),
        Some(true) => {}
    }
    for start in (0..len / PAGE).step_by(GROUP) {
        let count = GROUP.min(len / PAGE - start);
        let changes: Vec<_> = (start..start + count)
            .map_while(|i| {
                Some(Change {
                    at: to + i * PAGE,
                    before: None,
                    next: Some(physical.slice_at(from + i * PAGE)?),
                })
            })
            .collect();
        let complete = changes.len() == count;
        if !apply(physical, changes, threads) || !complete {
            return Some(false);
        }
    }
    Some(true)
}

fn clear_range(physical: &mut Physical, to: usize, len: usize, threads: usize) -> Option<bool> {
    let end = to + len;
    if reach(physical, to, len) != (to, end) {
        return None;
    }
    let mut changes = Vec::new();
    for (&at, (size, slice)) in physical.views.range(to..end) {
        if *size != PAGE || !page_aligned(at) {
            return None;
        }
        changes.push(Change {
            at,
            before: Some(slice.clone()),
            next: None,
        });
    }
    Some(
        changes
            .chunks(GROUP)
            .all(|chunk| apply(physical, chunk.to_vec(), threads)),
    )
}

#[derive(Clone)]
struct Change {
    at: usize,
    before: Option<Slice>,
    next: Option<Slice>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Outcome {
    Original,
    Hole,
    Mapped,
}

impl Change {
    fn run(&self) -> Outcome {
        if self.before.is_some() && !unmap_view(self.at) {
            tracing::warn!(
                address = format_args!("{:#x}", self.at),
                "unmapping physical page failed"
            );
            return Outcome::Original;
        }
        match &self.next {
            Some(slice) if show_view(self.at, PAGE, slice) => Outcome::Mapped,
            _ => Outcome::Hole,
        }
    }

    fn succeeded(&self, outcome: Outcome) -> bool {
        outcome
            == if self.next.is_some() {
                Outcome::Mapped
            } else {
                Outcome::Hole
            }
    }

    /// An earlier change failed, so restore the view skipped by a serial call.
    fn restore(&self, outcome: Outcome) -> Outcome {
        if outcome == Outcome::Original {
            return outcome;
        }
        if outcome == Outcome::Mapped && !unmap_view(self.at) {
            tracing::warn!(
                address = format_args!("{:#x}", self.at),
                "could not undo physical page mapping"
            );
            return outcome;
        }
        match &self.before {
            Some(slice) if show_view(self.at, PAGE, slice) => Outcome::Original,
            _ => Outcome::Hole,
        }
    }

    fn publish(&self, physical: &mut Physical, outcome: Outcome, notify_on_original: bool) {
        if outcome == Outcome::Original {
            if notify_on_original
                && let Some(slice) = &self.before
            {
                note_gpu_view(self.at, PAGE, slice);
            }
            return;
        }
        if self.before.is_some() {
            forget_view(physical, self.at);
            if outcome == Outcome::Hole && !notify_on_original {
                victory_gpu::title_memory_remapped(self.at, PAGE);
            }
        }
        if outcome == Outcome::Mapped
            && let Some(slice) = &self.next
        {
            note_view(physical, self.at, PAGE, slice.clone());
        }
    }
}

fn apply(physical: &mut Physical, changes: Vec<Change>, threads: usize) -> bool {
    let skip_double_notice = map_skip_same();
    for change in &changes {
        if change.before.is_some() && (change.next.is_none() || !skip_double_notice) {
            victory_gpu::title_memory_remapped(change.at, PAGE);
        } else if change.before.is_none() && change.next.is_some() {
            // Splits sharing a placeholder must finish before the workers
            // start replacing those placeholders with section views.
            split_placeholder(change.at, PAGE);
        }
    }
    let changes: Arc<[Change]> = changes.into();
    let outcomes = execute(changes.clone(), threads);
    let mut ok = true;
    for (change, mut outcome) in changes.iter().zip(outcomes) {
        let mut restored = false;
        if !ok {
            outcome = change.restore(outcome);
            restored = true;
        } else {
            ok = change.succeeded(outcome);
        }
        let notify_on_original =
            change.before.is_some() && (change.next.is_none() || !skip_double_notice || restored);
        change.publish(physical, outcome, notify_on_original);
    }
    ok
}

struct Batch {
    changes: Arc<[Change]>,
    next: AtomicUsize,
    left: AtomicUsize,
    outcomes: Vec<AtomicU8>,
    done: mpsc::Sender<()>,
}

impl Batch {
    fn run(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(change) = self.changes.get(i) else {
                return;
            };
            self.outcomes[i].store(change.run() as u8, Ordering::Release);
            if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _ = self.done.send(());
            }
        }
    }
}

static WORKERS: Mutex<Vec<mpsc::SyncSender<Arc<Batch>>>> = Mutex::new(Vec::new());

fn execute(changes: Arc<[Change]>, threads: usize) -> Vec<Outcome> {
    if changes.len() < 3 || threads <= 1 {
        return changes.iter().map(Change::run).collect();
    }
    let extra = threads.min(changes.len()) - 1;
    let (done, completed) = mpsc::channel();
    let batch = Arc::new(Batch {
        outcomes: (0..changes.len())
            .map(|_| AtomicU8::new(Outcome::Original as u8))
            .collect(),
        left: AtomicUsize::new(changes.len()),
        changes,
        next: AtomicUsize::new(0),
        done,
    });
    {
        let mut workers = WORKERS.lock().unwrap_or_else(|e| e.into_inner());
        let had = workers.len();
        while workers.len() < extra {
            let (sender, jobs) = mpsc::sync_channel::<Arc<Batch>>(1);
            let i = workers.len() + 1;
            let worker = std::thread::Builder::new()
                .name(format!("victory-map-{i}"))
                .spawn(move || {
                    while let Ok(batch) = jobs.recv() {
                        batch.run();
                    }
                });
            if let Err(error) = worker {
                tracing::warn!(%error, "could not start page mapping worker");
                break;
            }
            workers.push(sender);
        }
        if workers.len() > had {
            tracing::info!(workers = workers.len(), "page mapping worker pool ready");
        }
        for worker in workers.iter().take(extra) {
            let _ = worker.try_send(batch.clone());
        }
    }
    batch.run();
    completed.recv().expect("all page mapping calls completed");
    batch
        .outcomes
        .iter()
        .map(|outcome| match outcome.load(Ordering::Acquire) {
            v if v == Outcome::Mapped as u8 => Outcome::Mapped,
            v if v == Outcome::Hole as u8 => Outcome::Hole,
            _ => Outcome::Original,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_mapping_is_opt_in_and_auto_has_hysteresis() {
        assert_eq!(parse(None), Mode::Fixed(1));
        for value in ["0", "1", "invalid"] {
            assert_eq!(parse(Some(value)), Mode::Fixed(1));
        }
        assert_eq!(parse(Some(" 8 ")), Mode::Fixed(8));
        assert_eq!(parse(Some("96")), Mode::Fixed(32));
        assert_eq!(parse(Some("auto")), Mode::Auto);
        let ms = Duration::from_millis;
        assert!(!busy_after(false, ms(60), ms(250)));
        assert!(busy_after(false, ms(70), ms(250)));
        assert!(busy_after(true, ms(15), ms(250)));
        assert!(!busy_after(true, ms(12), ms(250)));
    }
}
