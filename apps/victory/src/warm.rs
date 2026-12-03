//! Replay the pipeline book before play. One worker at a time can update
//! the host library. An invalid or failed worker leaves its batch pending.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::os::windows::{fs::OpenOptionsExt, process::CommandExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use victory_gpu::pipeline::{self, known};

use crate::progress::{Count, Progress as Report};

/// Large enough that the threads rarely wait for a batch's last, slowest
/// pipelines, and a worker's start and library save are paid seldom.
const BATCH_SIZE: usize = 2000;
const TIMEOUT: Duration = Duration::from_secs(180);
const THREADS_ENV: &str = "VICTORY_WARM_THREADS";

pub fn run(
    limit: Option<usize>,
    again: bool,
    used: bool,
    book: Option<PathBuf>,
    recipes: Option<PathBuf>,
    these: Option<String>,
    progress: &Report,
) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let shaders = cfg.cache_subdir("shaders")?;
    let dir = shaders.with_file_name("pipelines");
    if let Some(these) = these {
        let indices = these
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()
            .context("--these")?;
        return worker(&shaders, book.as_deref().unwrap_or(&dir), &indices, victory_gpu::pipeline_threads());
    }

    progress.step("reading");
    let recipe_book = if book.is_none() && !used {
        crate::recipes::warm_book(&cfg, recipes.as_deref())?
    } else {
        None
    };
    let book_dirs: Vec<_> = if let Some(book) = book.as_deref() {
        vec![book]
    } else {
        std::iter::once(dir.as_path())
            .chain(recipe_book.as_deref())
            .collect()
    };
    let books: Vec<_> = book_dirs
        .iter()
        .map(|dir| known::keys(dir))
        .collect::<io::Result<_>>()?;
    if books.iter().all(Vec::is_empty) {
        println!("No pipelines in the book at {}", book_dirs[0].display());
        return Ok(());
    }

    victory_core::ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir)?;
    let _lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .share_mode(0)
        .open(dir.join("warm.lock"))
        .context("opening the warm session lock")?;
    let exe = std::env::current_exe()?;
    let fingerprint = known::fingerprint();
    let done_fingerprint = known::warm_fingerprint();
    let done_path = dir.join("warm-done.txt");
    let bad_path = dir.join(known::WARM_BAD_FILE);
    let use_done = !again && !pipeline::refresh_requested();
    let done_text = if use_done {
        read_optional(&done_path)?
    } else {
        String::new()
    };
    let existing_size = library_size(&dir);
    let done: HashSet<_> = done_text
        .lines()
        .filter_map(|line| {
            let (fp, rest) = line.split_once(' ')?;
            let (size, key) = rest.split_once(' ')?;
            let size = size.parse::<u64>().ok()?;
            (fp == done_fingerprint && size > 0 && existing_size >= size).then_some(key)
        })
        .collect();
    let use_bad = !again && known::bad_list_enabled(true);
    let bad = if use_bad {
        known::parse_bad_keys(&read_optional(&bad_path)?, &fingerprint)
    } else {
        HashSet::new()
    };
    let early = read_optional(&dir.join("early-pipelines.txt"))?;
    let early: HashSet<_> = early.lines().collect();
    // Treat the pack list as a hint. A worker verifies every actual library
    // hit. Group likely misses to avoid repeatedly serialising the library.
    let pack = read_optional(&dir.join("prebuilt-pipelines.txt"))?;
    let pack: HashSet<_> = pack.lines().skip(1).collect();
    // Every key once, the run's own book first, then the recipes' book.
    let mut seen = HashSet::new();
    let mut unique: Vec<&String> = Vec::new();
    let mut todo = Vec::new();
    for (book, keys) in books.iter().enumerate() {
        for (n, key) in keys.iter().enumerate() {
            if !seen.insert(key.as_str()) {
                continue;
            }
            unique.push(key);
            if !done.contains(key.as_str()) && !bad.contains(key) && (!used || early.contains(key.as_str())) {
                todo.push((book, n));
            }
        }
    }
    // The game's first pipelines first, then the light before the heavy:
    // light ones compile in milliseconds, all threads together; the heavy
    // ones take seconds and gigabytes each and the memory gate lets only a
    // few run at once, so they come last, when nearly all is ready.
    let weights: Vec<Vec<u64>> = book_dirs
        .iter()
        .map(|dir| known::weights(dir).unwrap_or_default())
        .collect();
    let weight = |book: usize, n: usize| weights[book].get(n).copied().unwrap_or(u64::MAX);
    // Tiers that double in weight, each tier book by book: a worker takes
    // one book, so batches stay whole.
    let tier = |w: u64| 64 - (w / 4096).leading_zeros();
    todo.sort_by_key(|&(book, n)| {
        let key = books[book][n].as_str();
        let w = weight(book, n);
        (pack.contains(key), !early.contains(key), tier(w), book, w, n)
    });
    todo.truncate(limit.unwrap_or(usize::MAX));
    // The whole book (of the keys asked for) in the counts: what is done
    // or quarantined already counts as done.
    let asked = || unique.iter().copied().filter(|k| !used || early.contains(k.as_str()));
    let already = asked().filter(|k| done.contains(k.as_str())).count();
    let held = asked().filter(|k| !done.contains(k.as_str()) && bad.contains(*k)).count();
    let base = (already + held) as u64;
    progress.step("making");
    progress.set(Count::Total, base + todo.len() as u64);
    progress.set(Count::Already, already as u64);
    progress.set(Count::Quarantined, held as u64);
    progress.set(Count::Done, base);
    println!(
        "{} in the book, {} already warmed, {} quarantined, {} to check ({fingerprint})",
        seen.len(),
        done.len(),
        bad.len(),
        todo.len()
    );
    if todo.is_empty() {
        return Ok(());
    }

    let mut done_out = append(&done_path)?;
    let mut bad_out = append(&bad_path)?;
    let threads = victory_gpu::pipeline_threads();
    println!("Warming with up to {threads} threads");
    let started = Instant::now();
    let (mut ready, mut skipped, mut refused, mut quarantined) = (0, 0, 0, 0);
    for chunk in todo
        .chunk_by(|a, b| a.0 == b.0)
        .flat_map(|group| group.chunks(BATCH_SIZE))
    {
        let book = chunk[0].0;
        let keys = &books[book];
        let checked = ready + skipped + refused + quarantined;
        let results = check_batch(
            chunk.iter().map(|&(_, n)| n).collect(),
            threads,
            |batch, threads| {
                let child = start_worker(&exe, book_dirs[book], batch, use_bad, threads)?;
                let mut tell = |outcomes: usize, active: Option<usize>| {
                    progress.raise(Count::Done, base + (checked + outcomes) as u64);
                    if let Some(n) = active {
                        progress.item(&keys[n]);
                    }
                };
                supervise(child, batch, TIMEOUT, &mut tell)
            },
            |n, reason| {
                let key = &keys[n];
                eprintln!("pipeline {key}: {reason}");
                writeln!(
                    bad_out,
                    "{}",
                    known::format_bad_entry(key, &fingerprint, reason)
                )?;
                quarantined += 1;
                progress.set(Count::Quarantined, (held + quarantined) as u64);
                Ok(())
            },
        )?;
        let size = library_size(&dir);
        let mut lines = String::new();
        for (n, result) in results {
            match result {
                Outcome::Ready => {
                    anyhow::ensure!(
                        size > 0,
                        "warm worker did not leave a host pipeline library"
                    );
                    use std::fmt::Write as _;
                    writeln!(&mut lines, "{done_fingerprint} {size} {}", keys[n])?;
                    ready += 1;
                }
                Outcome::Skipped => skipped += 1,
                Outcome::Refused => refused += 1,
            }
        }
        done_out.write_all(lines.as_bytes())?;
        progress.set(Count::Ready, ready as u64);
        progress.set(Count::Skipped, skipped as u64);
        progress.set(Count::Refused, refused as u64);
        println!(
            "{}/{} checked in {:.1} s",
            ready + skipped + refused + quarantined,
            todo.len(),
            started.elapsed().as_secs_f64()
        );
    }
    println!(
        "{ready} in the host library, {skipped} skipped, {refused} refused or unreadable, {quarantined} quarantined"
    );
    Ok(())
}

fn read_optional(path: &Path) -> io::Result<String> {
    match std::fs::read_to_string(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(String::new()),
        result => result,
    }
}

fn append(path: &Path) -> Result<File> {
    // Begin a new line even if a prior process died partway through a write.
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(b"\n")?;
    Ok(file)
}

fn library_size(dir: &Path) -> u64 {
    // The next worker can promote the pending library if the previous
    // worker could not rename over its still-mapped input.
    ["host-pipelines.next", "host-pipelines.bin"]
        .into_iter()
        .find_map(|name| std::fs::metadata(dir.join(name)).ok().map(|m| m.len()))
        .unwrap_or(0)
}

fn start_worker(exe: &Path, book: &Path, batch: &[usize], use_bad: bool, threads: usize) -> Result<Child> {
    const IDLE_PRIORITY_CLASS: u32 = 0x40;
    let list = batch
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    Command::new(exe)
        .args(["warm", "--these", &list])
        .arg("--book")
        .arg(book)
        .env("VICTORY_WARM_BAD", if use_bad { "1" } else { "0" })
        .env(THREADS_ENV, threads.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .creation_flags(IDLE_PRIORITY_CLASS)
        .spawn()
        .context("starting the warm worker")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Ready,
    Skipped,
    Refused,
}

enum Batch {
    Saved(Vec<Outcome>),
    Interrupted { active: Vec<usize>, reason: String },
}

fn check_batch(
    mut batch: Vec<usize>,
    mut threads: usize,
    mut run: impl FnMut(&[usize], usize) -> Result<Batch>,
    mut quarantine: impl FnMut(usize, &str) -> Result<()>,
) -> Result<Vec<(usize, Outcome)>> {
    let mut out = Vec::new();
    while !batch.is_empty() {
        let threads_this_run = threads.min(batch.len());
        match run(&batch, threads_this_run)? {
            Batch::Saved(results) => {
                out.extend(batch.into_iter().zip(results));
                return Ok(out);
            }
            Batch::Interrupted { active, reason } if threads_this_run > 1 && !active.is_empty() => {
                eprintln!(
                    "parallel warm worker stopped ({reason}); the {} in flight one at a time, then the rest of the batch in parallel again",
                    active.len()
                );
                // The pipelines in flight, alone: one of them may be what
                // stopped the worker. The rest, successes included (the
                // worker did not confirm the save), run again in parallel.
                let mut flight: Vec<usize> =
                    batch.iter().copied().filter(|n| active.contains(n)).collect();
                batch.retain(|n| !active.contains(n));
                while !flight.is_empty() {
                    match run(&flight, 1)? {
                        Batch::Saved(results) => out.extend(flight.drain(..).zip(results)),
                        Batch::Interrupted { active, reason } => match active.as_slice() {
                            [n] => {
                                quarantine(*n, &reason)?;
                                flight.retain(|index| index != n);
                            }
                            [] => bail!("warm worker ended before a complete batch was saved ({reason})"),
                            _ => bail!("serial warm worker reported several active pipelines"),
                        },
                    }
                }
            }
            Batch::Interrupted { active, reason } if threads_this_run > 1 => {
                eprintln!("parallel warm worker stopped ({reason}) with nothing in flight; retrying the unsaved batch serially");
                let _ = active;
                threads = 1;
            }
            Batch::Interrupted { active, reason } => {
                match active.as_slice() {
                    [n] => {
                        quarantine(*n, &reason)?;
                        batch.retain(|index| index != n);
                    }
                    [] => bail!("warm worker ended before a complete batch was saved ({reason})"),
                    _ => bail!("serial warm worker reported several active pipelines"),
                };
            }
        }
    }
    Ok(out)
}

enum State {
    Pending,
    Active(Instant),
    Finished(Outcome),
}

struct Progress(HashMap<usize, State>);

impl Progress {
    fn new(batch: &[usize]) -> Self {
        Self(batch.iter().map(|&n| (n, State::Pending)).collect())
    }

    fn note(&mut self, line: &str, now: Instant) -> Result<()> {
        let (event, index) = line
            .trim_end()
            .split_once(' ')
            .context("invalid warm worker message")?;
        let n = index.parse().context("invalid warm worker index")?;
        let state = self.0.get_mut(&n).context("unexpected warm worker index")?;
        *state = match (event, &*state) {
            ("at", State::Pending) => State::Active(now),
            ("ready", State::Active(_)) => State::Finished(Outcome::Ready),
            ("refused", State::Pending | State::Active(_)) => State::Finished(Outcome::Refused),
            ("skipped", State::Pending) => State::Finished(Outcome::Skipped),
            _ => bail!("invalid warm worker event {event} for pipeline {n}"),
        };
        Ok(())
    }

    /// Pipelines of the batch with a result.
    fn finished(&self) -> usize {
        self.0.values().filter(|s| matches!(s, State::Finished(_))).count()
    }

    /// One pipeline being made, if any.
    fn active(&self) -> Option<usize> {
        self.0.iter().find_map(|(&n, s)| matches!(s, State::Active(_)).then_some(n))
    }

    fn deadline(&self, last: Instant, timeout: Duration) -> Instant {
        self.0.values().fold(last, |oldest, state| match state {
            State::Active(start) => oldest.min(*start),
            _ => oldest,
        }) + timeout
    }

    fn finish(self, batch: &[usize], reason: String) -> Result<Batch> {
        if reason.is_empty() {
            let results = batch.iter().map(|n| match self.0[n] {
                State::Finished(outcome) => Ok(outcome),
                _ => bail!("warm worker exited successfully without a result for pipeline {n}"),
            });
            return Ok(Batch::Saved(results.collect::<Result<_>>()?));
        }
        let active: Vec<_> = batch
            .iter()
            .copied()
            .filter(|n| matches!(self.0[n], State::Active(_)))
            .collect();
        Ok(Batch::Interrupted { active, reason })
    }
}

/// `tell` hears, after each line of the worker, how many pipelines of the batch
/// have an outcome and which one is being made.
/// Why a worker was stopped when the machine ran short of memory; its
/// pipelines in flight are made again one at a time.
const SHORT: &str = "stopped: the machine was running out of memory";

fn supervise(
    mut child: Child,
    batch: &[usize],
    timeout: Duration,
    tell: &mut dyn FnMut(usize, Option<usize>),
) -> Result<Batch> {
    let stdout = child.stdout.take().expect("warm worker has piped stdout");
    let (send, receive) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if send.send(line).is_err() {
                break;
            }
        }
    });
    let mut progress = Progress::new(batch);
    let outcome = (|| -> Result<String> {
        let mut last = Instant::now();
        loop {
            let wait = progress
                .deadline(last, timeout)
                .saturating_duration_since(Instant::now());
            match receive.recv_timeout(wait.min(Duration::from_millis(250))) {
                Ok(line) => {
                    last = Instant::now();
                    progress.note(&line?, last)?;
                    tell(progress.finished(), progress.active());
                }
                Err(RecvTimeoutError::Timeout) => {
                    if victory_gpu::memory_short() {
                        return Ok(SHORT.to_owned());
                    }
                    if Instant::now() >= progress.deadline(last, timeout) {
                        return Ok(format!("hung for {} s", timeout.as_secs()));
                    }
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        // A process can close stdout and still get stuck before exiting.
        let deadline = progress.deadline(last, timeout);
        loop {
            if let Some(status) = child.try_wait()? {
                return if status.success() {
                    Ok(String::new())
                } else {
                    Ok(status.to_string())
                };
            }
            if Instant::now() >= deadline {
                return Ok(format!("hung for {} s", timeout.as_secs()));
            }
            if victory_gpu::memory_short() {
                return Ok(SHORT.to_owned());
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    })();
    drop(receive);
    if child.try_wait()?.is_none() {
        if let Err(error) = child.kill()
            && child.try_wait()?.is_none()
        {
            return Err(error).context("terminating the warm worker");
        }
        child.wait().context("reaping the warm worker")?;
    }
    let _ = reader.join();
    progress.finish(batch, outcome?)
}

fn worker(shaders: &Path, dir: &Path, which: &[usize], threads: usize) -> Result<()> {
    let _writer = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .share_mode(0)
        .open(dir.join("warm-writer.lock"))
        .context("opening the warm writer lock")?;
    victory_hle::modules::d3d12x::use_shader_cache(PathBuf::from(shaders));
    let started = Instant::now();
    let book = known::Reader::open(dir, which)?;
    let opened = OnceLock::new();
    let next = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    let compile = || -> Result<()> {
        while !stopped.load(Relaxed)
            && let Some(&n) = which.get(next.fetch_add(1, Relaxed))
        {
            if let Err(error) = compile_pipeline(&book, &opened, n) {
                stopped.store(true, Relaxed);
                return Err(error);
            }
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = (1..threads.min(which.len()))
            .map(|_| scope.spawn(compile))
            .collect();
        let mut result = compile();
        for worker in workers {
            result = result.and(worker.join().expect("warm thread panicked"));
        }
        result
    })?;
    let saving = Instant::now();
    if opened.get().is_some() {
        pipeline::save_warmed_pipelines()?;
    }
    eprintln!(
        "warm worker: {} pipelines, {} threads, {:.1} s; {}; library save {:.1} s",
        which.len(),
        threads,
        started.elapsed().as_secs_f64(),
        victory_gpu::pipeline::library_spent(),
        saving.elapsed().as_secs_f64()
    );
    Ok(())
}

fn compile_pipeline(
    book: &known::Reader,
    opened: &OnceLock<Result<(), String>>,
    n: usize,
) -> Result<()> {
    let Some(pipeline) = book.pipeline(n) else {
        eprintln!("pipeline {n}: cannot read book entry or its shaders");
        tell("refused", n)?;
        return Ok(());
    };
    if let Some(why) = pipeline.skipped() {
        eprintln!("pipeline {}: {why}", pipeline.key());
        tell("skipped", n)?;
        return Ok(());
    }
    if let Err(error) =
        opened.get_or_init(|| pipeline::begin_warming().map_err(|e| format!("{e:#}")))
    {
        bail!("{error}");
    }
    tell("at", n)?;
    let made = pipeline.make();
    pipeline::warm_device_health()?;
    match made {
        Ok(()) => tell("ready", n)?,
        Err(why) => {
            eprintln!("pipeline {}: {why}", pipeline.key());
            tell("refused", n)?;
        }
    }
    Ok(())
}

fn tell(event: &str, n: usize) -> io::Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "{event} {n}")?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scripted_worker(script: &str) -> Child {
        Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap()
    }

    #[test]
    fn worker_death_replays_unsaved_results_and_quarantines_only_serial_failure() {
        let mut bad = Vec::new();
        let ready = check_batch(
            vec![1, 2, 3, 4],
            3,
            |batch, threads| {
                let script = match (batch, threads) {
                    ([1, 2, 3, 4], 3) => {
                        "[Console]::WriteLine('at 3'); [Console]::WriteLine('at 1'); \
                         [Console]::WriteLine('at 2'); [Console]::WriteLine('ready 1'); exit 17"
                    }
                    ([2, 3, 1, 4], 1) => "[Console]::WriteLine('at 2'); exit 17",
                    ([3, 1, 4], 1) => {
                        "[Console]::WriteLine('at 3'); [Console]::WriteLine('ready 3'); \
                         [Console]::WriteLine('at 1'); [Console]::WriteLine('ready 1'); \
                         [Console]::WriteLine('skipped 4'); exit 0"
                    }
                    _ => panic!("unexpected batch {batch:?} on {threads} threads"),
                };
                supervise(scripted_worker(script), batch, Duration::from_secs(30), &mut |_, _| {})
            },
            |n, reason| {
                assert!(reason.contains("17"), "{reason}");
                bad.push(n);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(bad, [2]);
        assert_eq!(
            ready,
            [
                (3, Outcome::Ready),
                (1, Outcome::Ready),
                (4, Outcome::Skipped)
            ]
        );
    }

    #[test]
    fn another_pipeline_finishing_does_not_extend_an_active_pipelines_deadline() {
        let mut progress = Progress::new(&[1, 2]);
        let start = Instant::now();
        let later = start + Duration::from_secs(1);
        progress.note("at 1", start).unwrap();
        progress.note("at 2", later).unwrap();
        progress.note("ready 2", later).unwrap();
        assert_eq!(progress.deadline(later, TIMEOUT), start + TIMEOUT);
        assert!(progress.note("ready 2", later).is_err());
    }

    #[test]
    fn failed_save_never_confirms_results_or_quarantines_a_pipeline() {
        let result = check_batch(
            vec![1],
            1,
            |batch, _| {
                let mut progress = Progress::new(batch);
                let now = Instant::now();
                progress.note("at 1", now)?;
                progress.note("ready 1", now)?;
                progress.finish(batch, "save failed".into())
            },
            |_, _| panic!("the worker had no active pipeline"),
        );
        assert!(result.unwrap_err().to_string().contains("save failed"));
    }
}
