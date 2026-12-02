//! `--progress <file>`: what a preparation command is doing, for a window to
//! show. One JSON object a line, appended to the file (the launcher gives
//! the three preparation commands the same file):
//!
//! ```text
//! {"t":1764694123.512,"phase":"pipelines","state":"running","step":"making",
//!  "item":"02f2b257ac5b8153","done":45200,"total":143011,"ready":44100,
//!  "already":0,"skipped":900,"refused":180,"quarantined":20,
//!  "rate":52.4,"eta":1868.2,"elapsed":2826.7}
//! ```
//!
//! - `phase`: `shaders` (`translate --cache --pipelines`), `textures`
//!   (`warm-textures`), `pipelines` (`warm`).
//! - `state`: `running`, then `done` or `failed` (with `error`). A process
//!   that dies leaves `running` as its last word.
//! - `step`: what the command is doing now; the steps of a phase are named in
//!   its command. `item`: the one it is on (a pipeline key, a file name).
//! - `done` of `total`: `done` counts what needs nothing more, `already`
//!   done before this run included; `ready` made by this run; `skipped`,
//!   `refused` and `quarantined` (the host driver died on it) are the
//!   problems, also counted in `done`.
//! - `rate` (per second) and `eta` (seconds, absent while unknown) come from
//!   the last minute of the current step only: the rate changes a lot.
//!
//! A line is written when something changed, at most four times a second,
//! and at least every two seconds while the command runs.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The span of recent progress the rate is measured over.
const WINDOW: Duration = Duration::from_secs(60);
const TICK: Duration = Duration::from_millis(250);
const HEARTBEAT: Duration = Duration::from_secs(2);

/// A counter of [`Progress`].
#[derive(Clone, Copy)]
pub enum Count {
    Done,
    Total,
    Ready,
    Already,
    Skipped,
    Refused,
    Quarantined,
}

const COUNTS: usize = 7;
const NAMES: [&str; COUNTS] = [
    "done",
    "total",
    "ready",
    "already",
    "skipped",
    "refused",
    "quarantined",
];

struct Shared {
    file: Mutex<File>,
    phase: &'static str,
    started: Instant,
    counts: [AtomicU64; COUNTS],
    text: Mutex<Text>,
    /// Something changed since the last line.
    dirty: AtomicBool,
    stop: AtomicBool,
}

#[derive(Default)]
struct Text {
    step: String,
    item: String,
    /// `(seconds since start, done)` of the current step, the last minute.
    samples: VecDeque<(f64, u64)>,
}

/// The progress of one preparation command; does nothing without a file.
#[derive(Default)]
pub struct Progress {
    shared: Option<Arc<Shared>>,
    writer: Option<JoinHandle<()>>,
}

impl Progress {
    /// Appends to `file` (created if missing); `None` reports nothing.
    pub fn open(file: Option<&Path>, phase: &'static str) -> std::io::Result<Self> {
        let Some(path) = file else {
            return Ok(Self::default());
        };
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let shared = Arc::new(Shared {
            file: Mutex::new(file),
            phase,
            started: Instant::now(),
            counts: Default::default(),
            text: Mutex::new(Text::default()),
            dirty: AtomicBool::new(true),
            stop: AtomicBool::new(false),
        });
        let writer = {
            let shared = shared.clone();
            std::thread::spawn(move || {
                let mut last = Instant::now();
                while !shared.stop.load(Ordering::Relaxed) {
                    std::thread::sleep(TICK);
                    if shared.dirty.swap(false, Ordering::Relaxed) || last.elapsed() >= HEARTBEAT {
                        shared.write("running", None);
                        last = Instant::now();
                    }
                }
            })
        };
        Ok(Self {
            shared: Some(shared),
            writer: Some(writer),
        })
    }

    pub fn set(&self, count: Count, n: u64) {
        if let Some(s) = &self.shared {
            s.counts[count as usize].store(n, Ordering::Relaxed);
            s.dirty.store(true, Ordering::Relaxed);
        }
    }

    pub fn add(&self, count: Count, n: u64) {
        if let Some(s) = &self.shared {
            s.counts[count as usize].fetch_add(n, Ordering::Relaxed);
            s.dirty.store(true, Ordering::Relaxed);
        }
    }

    /// `count` to `n` if that is more.
    pub fn raise(&self, count: Count, n: u64) {
        if let Some(s) = &self.shared
            && s.counts[count as usize].fetch_max(n, Ordering::Relaxed) < n
        {
            s.dirty.store(true, Ordering::Relaxed);
        }
    }

    /// A new step: the rate is measured afresh from here.
    pub fn step(&self, step: &str) {
        if let Some(s) = &self.shared {
            let mut text = lock(&s.text);
            text.step = step.to_owned();
            text.item.clear();
            text.samples.clear();
            s.dirty.store(true, Ordering::Relaxed);
        }
    }

    pub fn item(&self, item: &str) {
        if let Some(s) = &self.shared {
            let mut text = lock(&s.text);
            text.item.clear();
            text.item.push_str(item);
            s.dirty.store(true, Ordering::Relaxed);
        }
    }

    /// The last line: `done`, or `failed` with the reason.
    pub fn finish(mut self, error: Option<&str>) {
        if let Some(s) = self.shared.take() {
            s.stop.store(true, Ordering::Relaxed);
            if let Some(w) = self.writer.take() {
                let _ = w.join();
            }
            lock(&s.text).item.clear();
            s.write(if error.is_some() { "failed" } else { "done" }, error);
        }
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        if let Some(s) = &self.shared {
            s.stop.store(true, Ordering::Relaxed);
        }
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}

impl Shared {
    fn write(&self, state: &str, error: Option<&str>) {
        let elapsed = self.started.elapsed().as_secs_f64();
        let counts: Vec<u64> = self
            .counts
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect();
        let (done, total) = (counts[Count::Done as usize], counts[Count::Total as usize]);
        let mut line = String::with_capacity(320);
        {
            let mut text = lock(&self.text);
            let rate = rate(&mut text.samples, elapsed, done);
            let t = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0.0, |d| d.as_secs_f64());
            line.push_str(&format!(
                "{{\"t\":{t:.3},\"phase\":\"{}\",\"state\":\"{state}\",\"step\":{},\"item\":{}",
                self.phase,
                quoted(&text.step),
                quoted(&text.item)
            ));
            for (name, n) in NAMES.iter().zip(&counts) {
                line.push_str(&format!(",\"{name}\":{n}"));
            }
            line.push_str(&format!(",\"rate\":{rate:.2}"));
            if rate > 0.0 && total >= done {
                line.push_str(&format!(",\"eta\":{:.1}", (total - done) as f64 / rate));
            }
        }
        line.push_str(&format!(",\"elapsed\":{elapsed:.1}"));
        if let Some(e) = error {
            line.push_str(&format!(",\"error\":{}", quoted(e)));
        }
        line.push_str("}\n");
        let _ = lock(&self.file).write_all(line.as_bytes());
    }
}

/// Things done a second over the last [`WINDOW`] of `samples`, after adding
/// `(now, done)` to them.
fn rate(samples: &mut VecDeque<(f64, u64)>, now: f64, done: u64) -> f64 {
    samples.push_back((now, done));
    while samples.len() > 2
        && samples
            .get(1)
            .is_some_and(|&(t, _)| now - t >= WINDOW.as_secs_f64())
    {
        samples.pop_front();
    }
    let &(t0, d0) = samples.front().expect("just pushed");
    let span = now - t0;
    if span < 1.0 {
        return 0.0;
    }
    done.saturating_sub(d0) as f64 / span
}

/// `s` as a JSON string.
fn quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rate_is_the_last_minute_only() {
        let mut s = VecDeque::new();
        assert_eq!(rate(&mut s, 0.0, 0), 0.0);
        // 1,000 a second for two minutes, then 10 a second.
        for t in 1u32..=120 {
            rate(&mut s, f64::from(t), u64::from(t) * 1000);
        }
        let mut r = 0.0;
        for t in 121u32..=200 {
            r = rate(&mut s, f64::from(t), 120_000 + u64::from(t - 120) * 10);
        }
        assert!((r - 10.0).abs() < 0.5, "{r}");
    }

    #[test]
    fn strings_are_escaped() {
        assert_eq!(quoted("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\u0001\"");
    }

    #[test]
    fn lines_are_json_objects() {
        let dir = std::env::temp_dir().join(format!("victory-progress-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("p.jsonl");
        let _ = std::fs::remove_file(&path);
        let p = Progress::open(Some(&path), "textures").unwrap();
        p.step("detiling");
        p.set(Count::Total, 10);
        p.add(Count::Done, 3);
        p.item("a \"b\"");
        p.finish(Some("bad \\ thing"));
        let text = std::fs::read_to_string(&path).unwrap();
        let last = text.lines().last().unwrap();
        assert!(last.starts_with("{\"t\":"), "{last}");
        assert!(
            last.contains(
                "\"phase\":\"textures\",\"state\":\"failed\",\"step\":\"detiling\",\"item\":\"\""
            ),
            "{last}"
        );
        assert!(last.contains("\"done\":3,\"total\":10,"), "{last}");
        assert!(last.ends_with(",\"error\":\"bad \\\\ thing\"}"), "{last}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
