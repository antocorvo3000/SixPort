//! Replay the pipeline book before play. One worker at a time can update
//! the host library. An invalid or failed worker leaves its batch pending.

use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::os::windows::{fs::OpenOptionsExt, process::CommandExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use victory_gpu::pipeline::{self, known};

const BATCH_SIZE: usize = 200;
const TIMEOUT: Duration = Duration::from_secs(180);

pub fn run(limit: Option<usize>, again: bool, used: bool, these: Option<String>) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let shaders = cfg.cache_subdir("shaders")?;
    let dir = shaders.with_file_name("pipelines");
    if let Some(these) = these {
        let indices = these
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()
            .context("--these")?;
        return worker(&shaders, &dir, &indices);
    }

    let keys = known::keys(&dir)?;
    if keys.is_empty() {
        println!("No pipelines in the book at {}", dir.display());
        return Ok(());
    }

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
    let mut todo: Vec<_> = keys
        .iter()
        .enumerate()
        .filter_map(|(n, k)| {
            (!done.contains(k.as_str())
                && !bad.contains(k)
                && (!used || early.contains(k.as_str())))
            .then_some(n)
        })
        .collect();
    todo.sort_by_key(|&n| {
        (
            pack.contains(keys[n].as_str()),
            !early.contains(keys[n].as_str()),
            n,
        )
    });
    todo.truncate(limit.unwrap_or(usize::MAX));
    println!(
        "{} in the book, {} already warmed, {} quarantined, {} to check ({fingerprint})",
        keys.len(),
        done.len(),
        bad.len(),
        todo.len()
    );
    if todo.is_empty() {
        return Ok(());
    }

    let mut done_out = append(&done_path)?;
    let mut bad_out = append(&bad_path)?;
    let started = Instant::now();
    let (mut ready, mut skipped, mut refused, mut quarantined) = (0, 0, 0, 0);
    for chunk in todo.chunks(BATCH_SIZE) {
        let mut batch = chunk.to_vec();
        while !batch.is_empty() {
            let child = start_worker(&exe, &batch, use_bad)?;
            match supervise(child, &batch, TIMEOUT)? {
                Batch::Saved(results) => {
                    let size = library_size(&dir);
                    let mut lines = String::new();
                    for (n, result) in batch.iter().zip(results) {
                        match result {
                            Outcome::Ready => {
                                anyhow::ensure!(
                                    size > 0,
                                    "warm worker did not leave a host pipeline library"
                                );
                                use std::fmt::Write as _;
                                writeln!(&mut lines, "{done_fingerprint} {size} {}", keys[*n])?;
                                ready += 1;
                            }
                            Outcome::Skipped => skipped += 1,
                            Outcome::Refused => refused += 1,
                        }
                    }
                    done_out.write_all(lines.as_bytes())?;
                    break;
                }
                Batch::Failed(n, reason) => {
                    let key = &keys[n];
                    eprintln!("pipeline {key}: {reason}");
                    writeln!(
                        bad_out,
                        "{}",
                        known::format_bad_entry(key, &fingerprint, &reason)
                    )?;
                    quarantined += 1;
                    // Any successes since the last save are replayed too.
                    batch.retain(|&index| index != n);
                }
            }
        }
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

fn start_worker(exe: &Path, batch: &[usize], use_bad: bool) -> Result<Child> {
    const IDLE_PRIORITY_CLASS: u32 = 0x40;
    let list = batch
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    Command::new(exe)
        .args(["warm", "--these", &list])
        .env("VICTORY_WARM_BAD", if use_bad { "1" } else { "0" })
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .creation_flags(IDLE_PRIORITY_CLASS)
        .spawn()
        .context("starting the warm worker")
}

enum Outcome {
    Ready,
    Skipped,
    Refused,
}

enum Batch {
    Saved(Vec<Outcome>),
    Failed(usize, String),
}

#[derive(Default)]
struct Progress {
    active: Option<usize>,
    outcomes: Vec<Outcome>,
}

impl Progress {
    fn note(&mut self, batch: &[usize], line: &str) -> Result<()> {
        let (event, index) = line
            .trim_end()
            .split_once(' ')
            .context("invalid warm worker message")?;
        let n = index.parse().context("invalid warm worker index")?;
        if batch.get(self.outcomes.len()) != Some(&n) {
            bail!("warm worker reported an unexpected pipeline {n}");
        }
        match (event, self.active) {
            ("at", None) => self.active = Some(n),
            ("ready", Some(_)) => self.outcomes.push(Outcome::Ready),
            ("refused", _) => self.outcomes.push(Outcome::Refused),
            ("skipped", None) => self.outcomes.push(Outcome::Skipped),
            _ => bail!("invalid warm worker event {event} for pipeline {n}"),
        }
        if event != "at" {
            self.active = None;
        }
        Ok(())
    }
}

fn supervise(mut child: Child, batch: &[usize], timeout: Duration) -> Result<Batch> {
    let stdout = child.stdout.take().expect("warm worker has piped stdout");
    let (send, receive) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if send.send(line).is_err() {
                break;
            }
        }
    });
    let mut progress = Progress::default();
    let outcome = (|| -> Result<String> {
        let mut last = Instant::now();
        loop {
            match receive.recv_timeout(timeout.saturating_sub(last.elapsed())) {
                Ok(line) => {
                    progress.note(batch, &line?)?;
                    last = Instant::now();
                }
                Err(RecvTimeoutError::Timeout) => {
                    return Ok(format!("hung for {} s", timeout.as_secs()));
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        // A process can close stdout and still get stuck before exiting.
        while last.elapsed() < timeout {
            if let Some(status) = child.try_wait()? {
                return if status.success() {
                    Ok(String::new())
                } else {
                    Ok(status.to_string())
                };
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        Ok(format!("hung for {} s", timeout.as_secs()))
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
    let reason = outcome?;
    if reason.is_empty() && progress.outcomes.len() == batch.len() {
        return Ok(Batch::Saved(progress.outcomes));
    }
    if let Some(n) = progress.active.filter(|_| !reason.is_empty()) {
        return Ok(Batch::Failed(n, reason));
    }
    bail!("warm worker ended before a complete batch was saved ({reason})");
}

fn worker(shaders: &Path, dir: &Path, which: &[usize]) -> Result<()> {
    victory_hle::modules::d3d12x::use_shader_cache(PathBuf::from(shaders));
    let mut book = known::Reader::open(dir, which)?;
    let mut out = io::stdout().lock();
    let mut tell = |event, n| -> io::Result<()> {
        writeln!(out, "{event} {n}")?;
        out.flush()
    };
    let mut opened = false;
    for &n in which {
        let Some(pipeline) = book.pipeline(n) else {
            eprintln!("pipeline {n}: cannot read book entry or its shaders");
            tell("refused", n)?;
            continue;
        };
        if let Some(why) = pipeline.skipped() {
            eprintln!("pipeline {}: {why}", pipeline.key());
            tell("skipped", n)?;
            continue;
        }
        if !opened {
            pipeline::begin_warming()?;
            opened = true;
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
    }
    if opened {
        pipeline::save_warmed_pipelines()?;
    }
    Ok(())
}
