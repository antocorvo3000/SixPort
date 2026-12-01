//! A submission's runs of upload fills shared among threads
//! (`VICTORY_FILL_WORKERS`).
//!
//! At submission a list copies the title memory its draws read into its
//! upload memory (root constant buffers off 256 bytes, expanded data), one
//! fill at a time on the submitting thread. With the switch a run of
//! consecutive fills (up to the next other step, which may write title
//! memory or read what was filled) is shared among up to that many
//! threads, at least [`FILLS_PER_JOB`] each, when the fills are
//! independent; others run in order. The submitting thread takes a share
//! and waits for the rest before the next step.

use std::sync::{Mutex, OnceLock};

/// Threads a run of upload fills is shared among at submission
/// (`VICTORY_FILL_WORKERS`, 1 to 6; 1, one at a time, by default).
pub(super) fn fill_workers() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        std::env::var("VICTORY_FILL_WORKERS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 6)
    })
}

/// A copy of title memory into a list's upload memory (`Step::Fill`).
#[derive(Clone, Copy)]
pub(super) struct Fill {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
}

impl Fill {
    fn run(self) {
        super::copy_mapped(self.dst as *mut u8, self.src as *const u8, self.len, false);
    }
}

/// Threads that take shares of fill runs, started on first use (five, the
/// most [`fill_workers`] asks for besides the submitting thread); `None`
/// if none could be started (runs are done in order then). Threads spawned
/// for each run cost more than the copies.
fn fill_pool() -> Option<&'static std::sync::mpsc::Sender<Box<dyn FnOnce() + Send>>> {
    type Job = Box<dyn FnOnce() + Send>;
    static POOL: OnceLock<Option<std::sync::mpsc::Sender<Job>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Job>();
        let receive = std::sync::Arc::new(Mutex::new(receive));
        let mut started = 0;
        for i in 0..5 {
            let receive = receive.clone();
            let spawned = std::thread::Builder::new().name(format!("victory-fills-{i}")).spawn(move || {
                loop {
                    let job = receive.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    match job {
                        // A share that panics is counted done (`ShareDone`);
                        // the thread takes the next.
                        Ok(job) => drop(std::panic::catch_unwind(std::panic::AssertUnwindSafe(job))),
                        Err(_) => return,
                    }
                }
            });
            started += usize::from(spawned.is_ok());
        }
        (started > 0).then_some(send)
    })
    .as_ref()
}

/// Shares of a fill run left, and the wake-up when none is: one fewer when
/// dropped (also while a panic in the share unwinds).
struct ShareDone(std::sync::Arc<(Mutex<usize>, std::sync::Condvar)>);

impl Drop for ShareDone {
    fn drop(&mut self) {
        let mut n = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
        *n -= 1;
        if *n == 0 {
            self.0.1.notify_all();
        }
    }
}

/// Fills a thread takes at least: fewer are not worth one.
const FILLS_PER_JOB: usize = 128;

/// Whether `fills` can run in any order: their destinations rise without
/// overlapping (the upload memory a list hands out in turn), and no source
/// reaches into the destinations' span.
fn independent_fills(fills: &[Fill]) -> bool {
    let Some(first) = fills.first() else {
        return false;
    };
    let mut end = first.dst;
    for fill in fills {
        let Some(next) = fill.dst.checked_add(fill.len) else {
            return false;
        };
        if fill.dst < end {
            return false;
        }
        end = next;
    }
    fills
        .iter()
        .all(|f| f.src.checked_add(f.len).is_some_and(|src_end| f.src >= end || src_end <= first.dst))
}

/// Runs a run of fills: shared among up to `workers` threads, at least
/// [`FILLS_PER_JOB`] each, when they are independent, else in order. All
/// are done when it returns (before the next step reads or writes title
/// memory). Returns the threads used.
pub(super) fn run_fills(fills: &[Fill], workers: usize) -> usize {
    let jobs = workers.min(fills.len() / FILLS_PER_JOB);
    if jobs > 1
        && independent_fills(fills)
        && let Some(pool) = fill_pool()
    {
        let mut chunks = fills.chunks(fills.len().div_ceil(jobs));
        let mine = chunks.next().unwrap_or_default();
        let left = std::sync::Arc::new((Mutex::new(0usize), std::sync::Condvar::new()));
        for chunk in chunks {
            *left.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            let (chunk, left) = (chunk.to_vec(), left.clone());
            let job: Box<dyn FnOnce() + Send> = Box::new(move || {
                let _done = ShareDone(left);
                chunk.into_iter().for_each(Fill::run);
            });
            if let Err(std::sync::mpsc::SendError(job)) = pool.send(job) {
                // No pool thread left: the share is done here.
                job();
            }
        }
        mine.iter().copied().for_each(Fill::run);
        let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
        while *n > 0 {
            n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
        }
        jobs
    } else {
        fills.iter().copied().for_each(Fill::run);
        1
    }
}

/// A CPU-side fill or title-memory copy (`VICTORY_PREP_REST=1`).
#[derive(Clone, Copy)]
pub(super) enum CpuOp {
    Fill { dst: usize, src: usize, len: usize },
    Copy { dst: usize, src: usize, len: usize },
}

impl CpuOp {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Fill { len, .. } | Self::Copy { len, .. } => len,
        }
    }

    pub(super) fn run(self) {
        match self {
            Self::Fill { dst, src, len } => {
                super::copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
            Self::Copy { dst, src, len } => {
                crate::port::copied(dst, src, len);
                if crate::descriptor::in_shader_heap(dst, len) {
                    crate::port_journal::prep_wrote();
                }
                super::copy_mapped(dst as *mut u8, src as *const u8, len, true);
                crate::watch::wrote(dst, len);
            }
        }
    }
}

/// Sorted disjoint interval set for `O(log N)` read/write conflict checks.
#[derive(Default)]
pub(super) struct IntervalSet {
    spans: Vec<(usize, usize)>,
}

impl IntervalSet {
    pub(super) fn clear(&mut self) {
        self.spans.clear();
    }

    pub(super) fn overlaps(&self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        let (Some(&(first, _)), Some(&(_, last))) = (self.spans.first(), self.spans.last()) else {
            return false;
        };
        if end <= first || start >= last {
            return false;
        }
        let idx = self.spans.partition_point(|&(a, _)| a < end);
        idx > 0 && self.spans[idx - 1].1 > start
    }

    pub(super) fn insert_disjoint(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        if self.spans.last().is_none_or(|&(_, b)| start >= b) {
            self.spans.push((start, end));
            return;
        }
        let idx = self.spans.partition_point(|&(a, _)| a < start);
        self.spans.insert(idx, (start, end));
    }

    pub(super) fn insert_merged(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        if let Some(last) = self.spans.last_mut() {
            if start > last.1 {
                self.spans.push((start, end));
                return;
            }
            if start >= last.0 {
                last.1 = last.1.max(end);
                return;
            }
        } else {
            self.spans.push((start, end));
            return;
        }
        let mut idx = self.spans.partition_point(|&(a, _)| a < start);
        let mut s = start;
        let mut e = end;
        if idx > 0 && self.spans[idx - 1].1 >= s {
            idx -= 1;
            s = s.min(self.spans[idx].0);
            e = e.max(self.spans[idx].1);
        }
        let mut end_idx = idx;
        while end_idx < self.spans.len() && self.spans[end_idx].0 <= e {
            e = e.max(self.spans[end_idx].1);
            end_idx += 1;
        }
        if idx < end_idx {
            self.spans[idx] = (s, e);
            if end_idx > idx + 1 {
                self.spans.drain(idx + 1..end_idx);
            }
        } else {
            self.spans.insert(idx, (s, e));
        }
    }
}

/// Checks whether a candidate `(dst, src, len)` is independent of all previously
/// tracked writes/reads in `writes` and `reads`.
pub(super) fn can_add_independent(
    writes: &mut IntervalSet,
    reads: &mut IntervalSet,
    dst: usize,
    src: usize,
    len: usize,
) -> bool {
    let Some(dst_end) = dst.checked_add(len) else {
        return false;
    };
    let Some(src_end) = src.checked_add(len) else {
        return false;
    };
    if len == 0 {
        return true;
    }
    if writes.overlaps(dst, dst_end) || reads.overlaps(dst, dst_end) || writes.overlaps(src, src_end) {
        return false;
    }
    // Also check self-overlap within the op itself when running in a parallel batch.
    if dst < src_end && src < dst_end {
        return false;
    }
    writes.insert_disjoint(dst, dst_end);
    reads.insert_merged(src, src_end);
    true
}

/// Splits `ops` into roughly equal byte-weighted chunks (at least `min_chunks`
/// items) and runs worker chunks on [`crate::shadow::wide_begin`] while the
/// caller executes the first chunk inline before joining.
pub(super) fn run_cpu_ops_parallel(ops: Vec<CpuOp>) -> usize {
    if ops.len() < 2 {
        for op in ops {
            op.run();
        }
        return 1;
    }
    let workers = fill_workers().max(4);
    let total_bytes: usize = ops.iter().map(|op| op.len()).sum();
    let has_copy = ops.iter().any(|op| matches!(op, CpuOp::Copy { .. }));
    let jobs = workers.min(ops.len());
    if jobs <= 1 || (ops.len() < 8 && total_bytes < if has_copy { 2 << 10 } else { 8 << 10 }) {
        for op in ops {
            op.run();
        }
        return 1;
    }
    let chunk_bytes = total_bytes.div_ceil(jobs).max(1);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(jobs);
    let mut start = 0;
    let mut acc_bytes = 0usize;
    for (idx, op) in ops.iter().enumerate() {
        acc_bytes += op.len().max(256);
        let remaining_ops = ops.len() - (idx + 1);
        let remaining_slots = jobs - ranges.len() - 1;
        if remaining_slots > 0 && (acc_bytes >= chunk_bytes || remaining_ops == remaining_slots) {
            ranges.push((start, idx + 1));
            start = idx + 1;
            acc_bytes = 0;
        }
    }
    if start < ops.len() {
        ranges.push((start, ops.len()));
    }
    if ranges.len() <= 1 {
        for op in ops {
            op.run();
        }
        return 1;
    }
    let count = ranges.len();
    let shared = std::sync::Arc::new(ops);
    let mine = ranges[0];
    let worker_jobs: Vec<Box<dyn FnOnce() + Send>> = ranges[1..]
        .iter()
        .map(|&(a, b)| {
            let shared = shared.clone();
            Box::new(move || {
                for op in &shared[a..b] {
                    op.run();
                }
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    let handle = crate::shadow::wide_begin(worker_jobs);
    for op in &shared[mine.0..mine.1] {
        op.run();
    }
    handle.join();
    count
}

/// Launches independent [`Fill`]s onto [`crate::shadow::wide_begin`] asynchronously
/// so the submitting thread can continue processing non-conflicting steps.
pub(super) fn begin_fills_async(fills: Vec<Fill>) -> crate::shadow::WideHandle {
    if fills.is_empty() {
        return crate::shadow::wide_begin(Vec::new());
    }
    let workers = fill_workers().max(4);
    let jobs_count = workers.min(fills.len().div_ceil(16).max(1));
    let chunk = fills.len().div_ceil(jobs_count);
    let shared = std::sync::Arc::new(fills);
    let mut jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::with_capacity(jobs_count);
    let mut at = 0;
    while at < shared.len() {
        let end = (at + chunk).min(shared.len());
        let shared = shared.clone();
        jobs.push(Box::new(move || {
            for fill in &shared[at..end] {
                fill.run();
            }
        }));
        at = end;
    }
    crate::shadow::wide_begin(jobs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fills of `bytes` each from `source` into consecutive pieces of `dst`.
    fn fills(source: &[u8], dst: &mut [u8], bytes: usize) -> Vec<Fill> {
        dst.chunks_exact_mut(bytes)
            .enumerate()
            .map(|(i, out)| Fill { dst: out.as_mut_ptr() as usize, src: source[i * bytes..].as_ptr() as usize, len: bytes })
            .collect()
    }

    /// 512 fills of 448 bytes shared among four threads copy what one does,
    /// and the source as it is when they run.
    #[test]
    fn parallel_fills_copy_what_serial_ones_do() {
        let mut input: Vec<u8> = (0..512 * 448).map(|i| (i % 251) as u8).collect();
        let mut serial = vec![0; input.len()];
        let mut parallel = vec![0; input.len()];
        let serial_fills = fills(&input, &mut serial, 448);
        let parallel_fills = fills(&input, &mut parallel, 448);
        for turn in [0x5a, 0x37] {
            for b in &mut input {
                *b ^= turn;
            }
            assert_eq!(run_fills(&serial_fills, 1), 1);
            assert_eq!(run_fills(&parallel_fills, 4), 4);
            assert_eq!(parallel, input);
            assert_eq!(parallel, serial);
        }
    }

    /// A share that panics still counts as done.
    #[test]
    fn a_panicking_share_counts_as_done() {
        let left = std::sync::Arc::new((Mutex::new(1usize), std::sync::Condvar::new()));
        let done = ShareDone(left.clone());
        let share = std::thread::spawn(move || {
            let _done = done;
            panic!("a share that fails");
        });
        assert!(share.join().is_err());
        let n = left.0.lock().unwrap();
        let (n, waited) = left.1.wait_timeout_while(n, std::time::Duration::from_secs(5), |n| *n > 0).unwrap();
        assert_eq!((*n, waited.timed_out()), (0, false));
    }

    /// Fills whose destinations overlap, or one reading another's
    /// destination, run in order.
    #[test]
    fn dependent_fills_run_in_order() {
        let source: Vec<u8> = (0..=255).collect();
        let mut output = [0; 256];
        let mut overlapping = fills(&source, &mut output, 1);
        overlapping[255].dst = overlapping[0].dst;
        assert_eq!(run_fills(&overlapping, 2), 1);
        assert_eq!(output[0], 255);
        let mut aliased = fills(&source, &mut output, 1);
        aliased[0].src = source[167..].as_ptr() as usize;
        aliased[1].src = aliased[0].dst;
        assert_eq!(run_fills(&aliased, 2), 1);
        assert_eq!(output[1], 167);
    }

    #[test]
    fn cpu_ops_conflict_detection_blocks_raw_war_waw_and_self_overlap() {
        let mut writes = IntervalSet::default();
        let mut reads = IntervalSet::default();

        // First independent op: [0x1000, 0x1100) <- [0x2000, 0x2100)
        assert!(can_add_independent(&mut writes, &mut reads, 0x1000, 0x2000, 0x100));
        // Second completely disjoint op: allowed in same parallel batch
        assert!(can_add_independent(&mut writes, &mut reads, 0x1200, 0x2200, 0x100));
        // WAW (write overlaps write) -> rejected
        assert!(!can_add_independent(&mut writes, &mut reads, 0x1080, 0x3000, 0x80));
        // RAW (read overlaps earlier write) -> rejected
        assert!(!can_add_independent(&mut writes, &mut reads, 0x4000, 0x1040, 0x80));
        // WAR (write overlaps earlier read) -> rejected
        assert!(!can_add_independent(&mut writes, &mut reads, 0x2080, 0x5000, 0x80));
        // Self-overlap within a single op -> rejected
        assert!(!can_add_independent(&mut writes, &mut reads, 0x6000, 0x6040, 0x100));
        // Shared read between two ops without writing it -> allowed
        assert!(can_add_independent(&mut writes, &mut reads, 0x7000, 0x2000, 0x80));
    }

    #[test]
    fn parallel_cpu_ops_copy_and_fill_match_sequential_across_sizes() {
        // Test Copy ops >= 2 KiB total (parallelizes even with 2 ops) and mixed Copy/Fill runs.
        let src: Vec<u8> = (0..16 * 1024).map(|i| (i * 13 + 7) as u8).collect();
        let mut seq_dst = vec![0u8; 16 * 1024];
        let mut par_dst = vec![0u8; 16 * 1024];

        let mut seq_ops = Vec::new();
        let mut par_ops = Vec::new();
        for chunk in 0..8 {
            let off = chunk * 1536;
            let len = 1024;
            if chunk % 2 == 0 {
                seq_ops.push(CpuOp::Copy {
                    dst: seq_dst[off..].as_mut_ptr() as usize,
                    src: src[off..].as_ptr() as usize,
                    len,
                });
                par_ops.push(CpuOp::Copy {
                    dst: par_dst[off..].as_mut_ptr() as usize,
                    src: src[off..].as_ptr() as usize,
                    len,
                });
            } else {
                seq_ops.push(CpuOp::Fill {
                    dst: seq_dst[off..].as_mut_ptr() as usize,
                    src: src[off..].as_ptr() as usize,
                    len,
                });
                par_ops.push(CpuOp::Fill {
                    dst: par_dst[off..].as_mut_ptr() as usize,
                    src: src[off..].as_ptr() as usize,
                    len,
                });
            }
        }

        for op in seq_ops {
            op.run();
        }
        let threads = run_cpu_ops_parallel(par_ops);
        assert!(threads >= 2);
        assert_eq!(par_dst, seq_dst);
    }
}
