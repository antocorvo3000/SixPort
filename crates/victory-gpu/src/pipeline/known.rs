//! The pipeline book records the host-relevant state and original shader
//! containers of title pipelines. The files live beside the host library.
//! The writer appends shaders before any pipelines that refer to them.

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::host::GraphicsState;
use super::{Prebuild, Shader};

mod writer;

const SHADERS: &str = "known-shaders.bin";
const PIPELINES: &str = "known-pipelines.bin";
/// Compiler crashes and hangs recorded by `victory warm` and the runtime guard.
pub const WARM_BAD_FILE: &str = "warm-bad.txt";
/// Stages by their number in the files.
const STAGES: [&str; 8] = [
    "vertex",
    "pixel",
    "domain",
    "hull",
    "geometry",
    "compute",
    "amplification",
    "mesh",
];

/// `VICTORY_PIPELINE_BOOK=1`: the pipelines the title creates are kept.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_BOOK").is_some_and(|v| v == "1"))
}

struct Book {
    dir: PathBuf,
    _lock: Option<std::fs::File>,
    keys: HashSet<[u8; 16]>,
    shaders: HashSet<[u8; 32]>,
    /// Not yet written: shaders, then pipelines.
    new: [Vec<u8>; 2],
    added: usize,
}

struct Recorder {
    book: Mutex<Book>,
    writer: writer::Writer,
}

static BOOK: OnceLock<Option<Recorder>> = OnceLock::new();

fn book() -> Option<&'static Recorder> {
    BOOK.get_or_init(|| {
        let dir = super::library::folder().filter(|_| on())?;
        match open_recorder(dir) {
            Ok(book) => Some(book),
            Err(error) => {
                tracing::warn!(%error, "pipeline book recording unavailable");
                None
            }
        }
    })
    .as_ref()
}

fn open_recorder(dir: &Path) -> io::Result<Recorder> {
    std::fs::create_dir_all(dir)?;
    // Two recorders must not interleave appends or truncate each other's tails.
    let lock = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .share_mode(0)
        .open(dir.join("pipeline-book.lock"))?;
    let mut keys = HashSet::new();
    let mut shaders = HashSet::new();
    let ends = [
        walk_shaders(dir, |hash, _, _| {
            shaders.insert(hash);
        })?,
        walk_pipelines(dir, |_, bytes| {
            keys.extend(bytes.first_chunk::<16>().copied());
        })?,
    ];
    for (file, end) in [SHADERS, PIPELINES].iter().zip(ends) {
        let path = dir.join(file);
        match std::fs::metadata(&path) {
            Ok(meta) if meta.len() > end => std::fs::OpenOptions::new()
                .write(true)
                .open(&path)?
                .set_len(end)?,
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    tracing::info!(
        pipelines = keys.len(),
        shaders = shaders.len(),
        "title pipelines known from earlier runs"
    );
    Ok(Recorder {
        writer: writer::Writer::start(flush)?,
        book: Mutex::new(Book {
            dir: dir.into(),
            _lock: Some(lock),
            keys,
            shaders,
            new: Default::default(),
            added: 0,
        }),
    })
}

/// The title created a pipeline: whether the book did not have it yet (no
/// earlier run created it, so no warm has made it into the host library).
pub(super) fn note(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> bool {
    if shaders.is_empty() {
        return false;
    }
    let Some(recorder) = book() else { return false };
    let mut book = recorder.book.lock().unwrap_or_else(|e| e.into_inner());
    record(&mut book, key, shaders, graphics)
}

fn record(
    book: &mut Book,
    key: &str,
    shaders: &[Arc<Shader>],
    graphics: Option<&GraphicsState>,
) -> bool {
    let mut id = [0u8; 16];
    for (at, b) in id.iter_mut().enumerate() {
        *b = key
            .get(2 * at..2 * at + 2)
            .and_then(|x| u8::from_str_radix(x, 16).ok())
            .unwrap_or(0);
    }
    if !book.keys.insert(id) {
        return false;
    }
    let mut entry = id.to_vec();
    entry.push(shaders.len() as u8);
    for s in shaders {
        let hash = *blake3::hash(&s.container).as_bytes();
        let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u8;
        entry.push(stage);
        entry.extend(hash);
        if book.shaders.insert(hash) {
            let new = &mut book.new[0];
            new.push(stage);
            new.extend(hash);
            new.extend((s.container.len() as u32).to_le_bytes());
            new.extend(&s.container);
        }
    }
    if let Some(g) = graphics {
        let wide = g.inputs.len() > u8::MAX.into()
            || g.names.iter().any(|n| n.as_bytes().len() > u8::MAX.into());
        entry.push(if wide { 2 } else { 1 });
        g.put(&mut entry, wide);
    } else {
        entry.push(0);
    }
    book.new[1].extend((entry.len() as u32).to_le_bytes());
    book.new[1].extend(entry);
    book.added += 1;
    true
}

/// Appends pipelines noted since the last successful write, if the book is active.
pub fn flush() {
    let Some(Some(recorder)) = BOOK.get() else {
        return;
    };
    flush_book(&recorder.book);
}

/// Gives the existing writer a short chance to save after the fatal GPU report.
pub fn flush_on_gpu_failure() {
    if let Some(Some(recorder)) = BOOK.get() {
        recorder
            .writer
            .request_flush(std::time::Duration::from_millis(250));
    }
}

fn flush_book(book: &Mutex<Book>) {
    // The timer and shutdown may both flush. Keep their writes in order while
    // allowing the title to note more pipelines during disk I/O.
    static WRITER: Mutex<()> = Mutex::new(());
    let _writer = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, mut new, added) = {
        let mut book = book.lock().unwrap_or_else(|e| e.into_inner());
        if book.added == 0 {
            return;
        }
        (
            book.dir.clone(),
            std::mem::take(&mut book.new),
            std::mem::take(&mut book.added),
        )
    };
    for (file, bytes) in [SHADERS, PIPELINES].into_iter().zip(&mut new) {
        if bytes.is_empty() {
            continue;
        }
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(file))
            .and_then(|f| append_bytes(f, bytes));
        if let Err(e) = written {
            let mut book = book.lock().unwrap_or_else(|e| e.into_inner());
            for (mut older, newer) in new.into_iter().zip(&mut book.new) {
                if !older.is_empty() {
                    older.append(newer);
                    *newer = older;
                }
            }
            book.added += added;
            drop(book);
            tracing::warn!(error = %e, file, "keeping unwritten title pipelines for retry");
            return;
        }
    }
    tracing::info!(pipelines = added, "title pipelines written down");
}

/// A failed append may already have written a prefix of a record.
fn append_bytes(mut out: impl Write, bytes: &mut Vec<u8>) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    let mut written = 0;
    let result = loop {
        if written == bytes.len() {
            break Ok(());
        }
        match out.write(&bytes[written..]) {
            Ok(0) => break Err(Error::from(ErrorKind::WriteZero)),
            Ok(n) => written += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => break Err(e),
        }
    };
    bytes.drain(..written);
    result
}

/// Reads a record header, treating an incomplete final one as a torn tail.
fn read_header(file: &mut impl Read, bytes: &mut [u8]) -> io::Result<bool> {
    match file.read_exact(bytes) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

/// Visits each complete shader record in `known-shaders.bin` inside `dir`,
/// returning the byte offset after the last complete record.
fn visit_shaders(
    dir: &Path,
    mut f: impl FnMut(&mut io::BufReader<std::fs::File>, [u8; 32], u64, u32) -> io::Result<bool>,
) -> io::Result<u64> {
    let file = match std::fs::File::open(dir.join(SHADERS)) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    let len = file.metadata()?.len();
    let mut file = io::BufReader::new(file);
    let mut at = 0;
    let mut head = [0u8; 37];
    while read_header(&mut file, &mut head)? {
        let size = u32::from_le_bytes(head[33..].try_into().unwrap());
        let end = at + 37 + u64::from(size);
        if end > len {
            break;
        }
        if !f(&mut file, head[1..33].try_into().unwrap(), at + 37, size)? {
            break;
        }
        at = end;
    }
    Ok(at)
}

/// Calls `f` with each complete container's hash, offset and length.
fn walk_shaders(dir: &Path, mut f: impl FnMut([u8; 32], u64, u32)) -> io::Result<u64> {
    visit_shaders(dir, |file, hash, offset, size| {
        file.seek_relative(i64::from(size))?;
        f(hash, offset, size);
        Ok(true)
    })
}

/// Calls `f` with each complete container's BLAKE3 hash and DXBC bytes from
/// `known-shaders.bin` in `dir`.
pub fn read_shaders(dir: &Path, mut f: impl FnMut([u8; 32], Vec<u8>)) -> io::Result<()> {
    visit_shaders(dir, |file, hash, _, size| {
        let mut bytes = vec![0u8; size as usize];
        match file.read_exact(&mut bytes) {
            Ok(()) => {
                f(hash, bytes);
                Ok(true)
            }
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(e),
        }
    })?;
    Ok(())
}

/// One shader's stage and full container hash, without any shader code.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ShaderRef {
    pub stage: u8,
    pub hash: [u8; 32],
}

/// Numeric graphics state in book order, including the two float bit patterns.
pub type StateWords = [u32; 123];

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct State {
    pub words: StateWords,
    layout: Vec<u8>,
    wide: bool,
}

impl State {
    fn from_book(bytes: &[u8], wide: bool) -> Option<Self> {
        let (&bounds, bytes) = bytes.split_first()?;
        let mut words = [0; 123];
        words[0] = u32::from(bounds);
        let (fields, layout) = bytes.split_at_checked(122 * 4)?;
        for (word, raw) in words[1..].iter_mut().zip(fields.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*raw);
        }
        Some(Self {
            words,
            layout: layout.to_vec(),
            wide,
        })
    }

    fn put(&self, out: &mut Vec<u8>) {
        out.push(self.words[0] as u8);
        for word in &self.words[1..] {
            out.extend(word.to_le_bytes());
        }
        out.extend(&self.layout);
    }

    /// Input layout equality, including semantic names and input slots.
    pub fn same_layout(&self, other: &Self) -> bool {
        self.layout == other.layout && self.wide == other.wide
    }

    /// Apply the active adapter's D3D12 render-target stand-ins. Only warm
    /// calls this. The portable registry keeps adapter-independent formats.
    pub fn adapt_targets(&mut self) {
        for format in &mut self.words[112..120] {
            *format = crate::resource::target_format(*format);
        }
    }
}

/// An entry for inspection and generation without opening the D3D12 device.
pub struct Entry {
    pub key: [u8; 16],
    pub shaders: Vec<ShaderRef>,
    pub state: Option<State>,
}

pub fn read_entries(dir: &Path) -> io::Result<Vec<Entry>> {
    fn entry(bytes: &[u8]) -> Option<Entry> {
        let (key, rest) = bytes.split_first_chunk::<16>()?;
        let (&count, mut rest) = rest.split_first()?;
        let mut shaders = Vec::new();
        for _ in 0..count {
            let (shader, next) = rest.split_first_chunk::<33>()?;
            rest = next;
            STAGES.get(usize::from(shader[0]))?;
            shaders.push(ShaderRef {
                stage: shader[0],
                hash: shader[1..].try_into().ok()?,
            });
        }
        let (&kind, rest) = rest.split_first()?;
        let state = match kind {
            0 if rest.is_empty() => None,
            1 | 2 => Some(State::from_book(rest, kind == 2)?),
            _ => return None,
        };
        Some(Entry {
            key: *key,
            shaders,
            state,
        })
    }
    let mut entries = Vec::new();
    let mut bad = None;
    walk_pipelines(dir, |n, bytes| match entry(bytes) {
        Some(value) => entries.push(value),
        None => {
            bad.get_or_insert(n);
        }
    })?;
    if let Some(n) = bad {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid pipeline entry {n}"),
        ));
    }
    Ok(entries)
}

impl Prebuild {
    pub fn book_entry(&self) -> Entry {
        let shaders = self
            .shaders
            .iter()
            .map(|s| ShaderRef {
                stage: STAGES
                    .iter()
                    .position(|&stage| stage == s.stage)
                    .expect("known stage") as u8,
                hash: *blake3::hash(&s.container).as_bytes(),
            })
            .collect();
        let state = self.graphics.as_ref().map(|g| {
            let wide = g.inputs.len() > u8::MAX.into()
                || g.names.iter().any(|n| n.as_bytes().len() > u8::MAX.into());
            let mut raw = Vec::new();
            g.put(&mut raw, wide);
            State::from_book(&raw, wide).expect("encoded graphics state")
        });
        Entry {
            key: key_bytes(&self.key()),
            shaders,
            state,
        }
    }
}

fn key_bytes(key: &str) -> [u8; 16] {
    std::array::from_fn(|i| u8::from_str_radix(&key[i * 2..i * 2 + 2], 16).expect("hex key"))
}

/// Builds the entry using the same key as runtime pipeline creation.
pub fn encode_entry(
    shaders: &[ShaderRef],
    state: Option<&State>,
) -> io::Result<([u8; 16], Vec<u8>)> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid generated pipeline");
    let hashes = shaders
        .iter()
        .map(|s| {
            Some((
                *STAGES.get(usize::from(s.stage))?,
                blake3::Hash::from(s.hash).to_hex(),
            ))
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(invalid)?;
    let mut bytes = vec![0; 16];
    bytes.push(u8::try_from(shaders.len()).map_err(|_| invalid())?);
    for shader in shaders {
        bytes.push(shader.stage);
        bytes.extend(shader.hash);
    }
    let graphics = if let Some(state) = state {
        bytes.push(if state.wide { 2 } else { 1 });
        let at = bytes.len();
        state.put(&mut bytes);
        Some(GraphicsState::get(&bytes[at..], state.wide).ok_or_else(invalid)?)
    } else {
        bytes.push(0);
        None
    };
    let key = super::make::key_from_hashes(
        hashes
            .iter()
            .map(|(stage, hex)| (*stage, &hex.as_str()[..16])),
        graphics.as_ref(),
    );
    let key = key_bytes(&key);
    bytes[..16].copy_from_slice(&key);
    Ok((key, bytes))
}

/// Writes a fresh book in a separate directory. A failed write is left for
/// the caller to discard. Existing book files cannot be overwritten.
pub struct BookWriter {
    shaders: io::BufWriter<std::fs::File>,
    pipelines: io::BufWriter<std::fs::File>,
}

impl BookWriter {
    pub fn create(dir: &Path) -> io::Result<Self> {
        victory_core::ensure_outside_repo(dir).map_err(io::Error::other)?;
        std::fs::create_dir(dir)?;
        Ok(Self {
            shaders: io::BufWriter::new(std::fs::File::create_new(dir.join(SHADERS))?),
            pipelines: io::BufWriter::new(std::fs::File::create_new(dir.join(PIPELINES))?),
        })
    }

    pub fn shader(&mut self, shader: ShaderRef, bytes: &[u8]) -> io::Result<()> {
        self.shaders.write_all(&[shader.stage])?;
        self.shaders.write_all(&shader.hash)?;
        self.shaders
            .write_all(&(bytes.len() as u32).to_le_bytes())?;
        self.shaders.write_all(bytes)
    }

    pub fn pipeline(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.pipelines
            .write_all(&(bytes.len() as u32).to_le_bytes())?;
        self.pipelines.write_all(bytes)
    }

    pub fn finish(mut self) -> io::Result<()> {
        self.shaders.flush()?;
        self.pipelines.flush()
    }
}

/// Calls `f` with each complete pipeline's index and entry.
fn walk_pipelines(dir: &Path, mut f: impl FnMut(usize, &[u8])) -> io::Result<u64> {
    let bytes = match std::fs::read(dir.join(PIPELINES)) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    let (mut at, mut n) = (0, 0);
    while let Some(head) = bytes.get(at..at + 4) {
        let size = u32::from_le_bytes(head.try_into().unwrap()) as usize;
        let Some(entry) = bytes.get(at + 4..at + 4 + size) else {
            break;
        };
        if entry.len() < 18 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "short pipeline book entry",
            ));
        }
        f(n, entry);
        (at, n) = (at + 4 + size, n + 1);
    }
    Ok(at as u64)
}

/// Title pipeline keys in book order, in the same form as the early list.
pub fn keys(dir: &Path) -> io::Result<Vec<String>> {
    let mut all = Vec::new();
    walk_pipelines(dir, |_, e| all.push(entry_key(e)))?;
    Ok(all)
}

/// Each pipeline's weight in book order: the bytes of the title shaders it
/// is made of. The driver's compile time and memory grow with a program's
/// size, so the warm makes the light ones first, all together, and leaves
/// the heavy ones, which memory lets run only a few at a time, to the end.
pub fn weights(dir: &Path) -> io::Result<Vec<u64>> {
    let mut sizes = HashMap::new();
    walk_shaders(dir, |hash, _, len| {
        sizes.insert(hash, u64::from(len));
    })?;
    let mut all = Vec::new();
    walk_pipelines(dir, |_, entry| all.push(entry_weight(entry, &sizes)))?;
    Ok(all)
}

fn entry_weight(entry: &[u8], sizes: &HashMap<[u8; 32], u64>) -> u64 {
    let Some((&count, mut rest)) = entry.get(16..).and_then(<[u8]>::split_first) else {
        return u64::MAX;
    };
    let mut weight = 0u64;
    for _ in 0..count {
        let Some((head, after)) = rest.split_first_chunk::<33>() else {
            return u64::MAX;
        };
        rest = after;
        let hash: [u8; 32] = head[1..].try_into().unwrap_or([0; 32]);
        weight = weight.saturating_add(sizes.get(&hash).copied().unwrap_or(0));
    }
    weight
}

fn entry_key(entry: &[u8]) -> String {
    entry[..16].iter().map(|b| format!("{b:02x}")).collect()
}

/// What a driver's cached pipelines depend on besides the title's: the
/// translator with its settings, and the driver.
pub fn fingerprint() -> String {
    static FINGERPRINT: OnceLock<String> = OnceLock::new();
    FINGERPRINT
        .get_or_init(|| {
            crate::descriptor::host::probe_view_limit();
            let mut h = blake3::Hasher::new();
            h.update(crate::shader_cache::translation_key_hex().as_bytes());
            h.update(&[u8::from(super::host::bounded_root_srvs())]);
            if let Some(host) = crate::host::host() {
                host.pipeline_adapter_fingerprint(&mut h);
            }
            h.finalize().to_hex()[..16].to_owned()
        })
        .clone()
}

/// Completed work also depends on the host pipeline description and the
/// translator source, even when the versioned shader store reuses entries.
pub fn warm_fingerprint() -> String {
    let mut h = blake3::Hasher::new();
    h.update(fingerprint().as_bytes());
    h.update(victory_shader::SOURCE_HASH.as_bytes());
    h.update(include_bytes!("host.rs"));
    h.finalize().to_hex()[..16].to_owned()
}

/// An opt-in for runs and prebuilds, and on by default for the warm command.
/// An explicit `0` overrides book recording and the command's default.
pub fn bad_list_enabled(warm: bool) -> bool {
    static SETTING: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
    bad_list_enabled_with(
        SETTING
            .get_or_init(|| std::env::var_os("VICTORY_WARM_BAD"))
            .as_deref(),
        warm || on(),
    )
}

fn bad_list_enabled_with(value: Option<&std::ffi::OsStr>, default: bool) -> bool {
    value.map_or(default, |v| v == "1")
}

pub(crate) fn bad(key: &str) -> bool {
    static BAD: OnceLock<HashSet<String>> = OnceLock::new();
    if !bad_list_enabled(false) {
        return false;
    }
    BAD.get_or_init(|| {
        let Some(dir) = super::library::folder() else {
            return HashSet::new();
        };
        let path = dir.join(WARM_BAD_FILE);
        match std::fs::read_to_string(path) {
            Ok(text) if !text.trim().is_empty() => {
                let bad = parse_bad_keys(&text, &fingerprint());
                tracing::info!(
                    pipelines = bad.len(),
                    "pipelines quarantined by warm-bad.txt"
                );
                bad
            }
            Ok(_) => HashSet::new(),
            Err(e) => {
                if e.kind() != io::ErrorKind::NotFound {
                    tracing::warn!(error = %e, "cannot read warm-bad.txt");
                }
                HashSet::new()
            }
        }
    })
    .contains(key)
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Formats a `warm-bad.txt` entry with the pipeline key in column one (so
/// older binaries still quarantine the key) and a tagged fingerprint so
/// driver or translator updates retry it automatically.
pub fn format_bad_entry(key: &str, fingerprint: &str, reason: &str) -> String {
    if reason.is_empty() {
        format!("{key} fp={fingerprint}")
    } else {
        format!("{key} fp={fingerprint} {reason}")
    }
}

/// Pipeline keys from `warm-bad.txt` that apply to `fingerprint`.
///
/// Blank lines and `#` comments are ignored. Entries tagged with a
/// fingerprint (`<key> fp=<16-hex-fingerprint> ...`, or
/// `<16-hex-fingerprint> <32-hex-key> ...`) apply only when their
/// fingerprint matches `fingerprint`, so a driver or translator update
/// automatically retries them. Legacy or manually added bare-key lines
/// (`<key> ...`) continue to apply regardless of fingerprint.
pub fn parse_bad_keys(text: &str, fingerprint: &str) -> HashSet<String> {
    let mut keys = HashSet::new();
    for line in text.lines() {
        let line = line.trim_start();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        if let Some(second) = parts.next() {
            if let Some(fp) = second.strip_prefix("fp=")
                && is_hex(fp, 16)
            {
                if fp == fingerprint {
                    keys.insert(first.to_owned());
                }
                continue;
            }
            if is_hex(first, 16) && is_hex(second, 32) {
                if first == fingerprint {
                    keys.insert(second.to_owned());
                }
                continue;
            }
        }
        keys.insert(first.to_owned());
    }
    keys
}

/// Reads the requested entries from the book. A missing index stays absent
/// so the worker can report it before sending a pipeline to the driver.
pub struct Reader {
    places: HashMap<[u8; 32], ShaderAt>,
    shaders: Mutex<std::fs::File>,
    entries: HashMap<usize, Vec<u8>>,
}

struct ShaderAt {
    offset: u64,
    len: u32,
    stages: [OnceLock<Option<Arc<Shader>>>; STAGES.len()],
}

impl Reader {
    pub fn open(dir: &Path, which: &[usize]) -> io::Result<Self> {
        let shaders = std::fs::File::open(dir.join(SHADERS))?;
        let mut places = HashMap::new();
        walk_shaders(dir, |hash, at, len| {
            places.insert(
                hash,
                ShaderAt {
                    offset: at,
                    len,
                    stages: Default::default(),
                },
            );
        })?;
        let wanted: HashSet<_> = which.iter().copied().collect();
        let mut entries = HashMap::new();
        walk_pipelines(dir, |n, bytes| {
            if wanted.contains(&n) {
                entries.insert(n, bytes.to_vec());
            }
        })?;
        Ok(Self {
            places,
            shaders: Mutex::new(shaders),
            entries,
        })
    }

    pub fn pipeline(&self, index: usize) -> Option<Prebuild> {
        let entry = self.entries.get(&index)?;
        let pipeline = parse(entry, |stage, hash| self.shader(stage, hash))?;
        (pipeline.key() == entry_key(entry)).then_some(pipeline)
    }

    fn shader(&self, stage: usize, hash: &[u8; 32]) -> Option<Arc<Shader>> {
        let place = self.places.get(hash)?;
        let name = *STAGES.get(stage)?;
        // Records with the same shader share its lazy translations as
        // well as its source bytes for the lifetime of this batch.
        place.stages[stage]
            .get_or_init(|| {
                let mut bytes = vec![0; place.len as usize];
                {
                    let mut shaders = self.shaders.lock().unwrap_or_else(|e| e.into_inner());
                    shaders.seek(SeekFrom::Start(place.offset)).ok()?;
                    shaders.read_exact(&mut bytes).ok()?;
                }
                (blake3::hash(&bytes).as_bytes() == hash).then(|| Arc::new(Shader::new(name, &bytes)))
            })
            .clone()
    }
}

fn parse(
    entry: &[u8],
    mut shader: impl FnMut(usize, &[u8; 32]) -> Option<Arc<Shader>>,
) -> Option<Prebuild> {
    let (&count, mut rest) = entry.get(16..)?.split_first()?;
    let mut shaders = Vec::new();
    for _ in 0..count {
        let (head, after) = rest.split_first_chunk::<33>()?;
        rest = after;
        shaders.push(shader(usize::from(head[0]), head[1..].try_into().ok()?)?);
    }
    let (&graphics, rest) = rest.split_first()?;
    let graphics = match graphics {
        0 if rest.is_empty() => None,
        1 | 2 => Some(Box::new(GraphicsState::get(rest, graphics == 2)?)),
        _ => return None,
    };
    Some(Prebuild { shaders, graphics })
}

/// Calls `$f` with each number of a graphics state but its input elements',
/// as a place of 32 bits, in one order.
macro_rules! numbers {
    ($g:expr, $f:ident) => {{
        $f!($g.blend.AlphaToCoverageEnable.0);
        $f!($g.blend.IndependentBlendEnable.0);
        for t in &mut $g.blend.RenderTarget {
            $f!(t.BlendEnable.0);
            $f!(t.LogicOpEnable.0);
            $f!(t.SrcBlend.0);
            $f!(t.DestBlend.0);
            $f!(t.BlendOp.0);
            $f!(t.SrcBlendAlpha.0);
            $f!(t.DestBlendAlpha.0);
            $f!(t.BlendOpAlpha.0);
            $f!(t.LogicOp.0);
            $f!(t.RenderTargetWriteMask);
        }
        $f!($g.sample_mask);
        $f!($g.rasterizer.FillMode.0);
        $f!($g.rasterizer.CullMode.0);
        $f!($g.rasterizer.FrontCounterClockwise.0);
        $f!($g.rasterizer.DepthBias);
        $f!($g.rasterizer.DepthClipEnable.0);
        $f!($g.rasterizer.MultisampleEnable.0);
        $f!($g.rasterizer.AntialiasedLineEnable.0);
        $f!($g.rasterizer.ForcedSampleCount);
        $f!($g.rasterizer.ConservativeRaster.0);
        $f!($g.depth.DepthEnable.0);
        $f!($g.depth.DepthWriteMask.0);
        $f!($g.depth.DepthFunc.0);
        $f!($g.depth.StencilEnable.0);
        $f!($g.depth.StencilReadMask);
        $f!($g.depth.StencilWriteMask);
        for face in [&mut $g.depth.FrontFace, &mut $g.depth.BackFace] {
            $f!(face.StencilFailOp.0);
            $f!(face.StencilDepthFailOp.0);
            $f!(face.StencilPassOp.0);
            $f!(face.StencilFunc.0);
        }
        $f!($g.strip_cut.0);
        $f!($g.topology.0);
        $f!($g.targets.NumRenderTargets);
        for format in &mut $g.targets.RTFormats {
            $f!(format.0);
        }
        $f!($g.depth_format.0);
        $f!($g.samples.Count);
        $f!($g.samples.Quality);
    }};
}

impl GraphicsState {
    /// The state as bytes.
    fn put(&self, out: &mut Vec<u8>, wide: bool) {
        out.push(u8::from(self.depth_bounds));
        for f in [
            self.rasterizer.DepthBiasClamp,
            self.rasterizer.SlopeScaledDepthBias,
        ] {
            out.extend(f.to_le_bytes());
        }
        let mut plain = GraphicsState {
            blend: self.blend,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            strip_cut: self.strip_cut,
            topology: self.topology,
            targets: self.targets,
            depth_format: self.depth_format,
            samples: self.samples,
            ..Default::default()
        };
        macro_rules! write {
            ($x:expr) => {
                out.extend(($x as u32).to_le_bytes())
            };
        }
        numbers!(plain, write);
        let put_len = |out: &mut Vec<u8>, len: usize| {
            if wide {
                out.extend((len as u32).to_le_bytes());
            } else {
                out.push(len as u8);
            }
        };
        put_len(out, self.inputs.len());
        for (e, name) in self.inputs.iter().zip(&self.names) {
            let name = name.as_bytes();
            put_len(out, name.len());
            out.extend(name);
            for v in [
                e.SemanticIndex,
                e.Format.0 as u32,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0 as u32,
                e.InstanceDataStepRate,
            ] {
                out.extend(v.to_le_bytes());
            }
        }
    }

    fn get(bytes: &[u8], wide: bool) -> Option<GraphicsState> {
        let mut g = GraphicsState::default();
        let (&bounds, mut rest) = bytes.split_first()?;
        g.depth_bounds = bounds != 0;
        let mut next = || {
            let (head, after) = rest.split_first_chunk::<4>()?;
            rest = after;
            Some(u32::from_le_bytes(*head))
        };
        g.rasterizer.DepthBiasClamp = f32::from_bits(next()?);
        g.rasterizer.SlopeScaledDepthBias = f32::from_bits(next()?);
        macro_rules! read {
            ($x:expr) => {
                $x = next()? as _
            };
        }
        numbers!(g, read);
        let take_len = |rest: &mut &[u8]| {
            let (len, after) = if wide {
                let (len, after) = rest.split_first_chunk::<4>()?;
                (u32::from_le_bytes(*len) as usize, after)
            } else {
                let (&len, after) = rest.split_first()?;
                (usize::from(len), after)
            };
            *rest = after;
            Some(len)
        };
        let count = take_len(&mut rest)?;
        let mut elements = Vec::new();
        for _ in 0..count {
            let len = take_len(&mut rest)?;
            let (name, after) = rest.split_at_checked(len)?;
            let (numbers, after) = after.split_first_chunk::<24>()?;
            rest = after;
            let mut v = [0u32; 6];
            for (v, b) in v.iter_mut().zip(numbers.chunks_exact(4)) {
                *v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            elements.push((CString::new(name).ok()?, v));
        }
        if !rest.is_empty() {
            return None;
        }
        let (names, elements): (Vec<_>, Vec<_>) = elements.into_iter().unzip();
        g.names = names;
        g.inputs = g
            .names
            .iter()
            .zip(&elements)
            .map(|(name, v)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: v[0],
                Format: DXGI_FORMAT(v[1] as i32),
                InputSlot: v[2],
                AlignedByteOffset: v[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(v[4] as i32),
                InstanceDataStepRate: v[5],
            })
            .collect();
        Some(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarantine_is_opt_in_for_runs_and_can_be_disabled_explicitly() {
        use std::ffi::OsStr;
        assert!(!bad_list_enabled_with(None, false));
        assert!(bad_list_enabled_with(None, true));
        assert!(bad_list_enabled_with(Some(OsStr::new("1")), false));
        assert!(!bad_list_enabled_with(Some(OsStr::new("0")), true));
    }

    #[test]
    fn recorded_compute_and_graphics_replay_under_their_original_keys() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let recorder = open_recorder(dir).unwrap();
        assert!(
            open_recorder(dir).is_err(),
            "only one recorder may append to a book"
        );
        let cs = Arc::new(Shader::new("compute", &[1, 2, 3]));
        let vs = Arc::new(Shader::new("vertex", &[1, 2, 3]));
        let state = GraphicsState {
            sample_mask: 42,
            ..Default::default()
        };
        let compute = super::super::make::key(std::slice::from_ref(&cs), None);
        let graphics = super::super::make::key(std::slice::from_ref(&vs), Some(&state));
        {
            let mut book = recorder.book.lock().unwrap();
            record(&mut book, &compute, std::slice::from_ref(&cs), None);
            record(&mut book, &graphics, &[vs], Some(&state));
            record(&mut book, &compute, &[cs], None);
        }
        flush_book(&recorder.book);
        assert_eq!(keys(dir).unwrap(), [compute.clone(), graphics.clone()]);
        assert_eq!(std::fs::metadata(dir.join(SHADERS)).unwrap().len(), 40);
        let reader = Reader::open(dir, &[1, 0]).unwrap();
        let compute_replay = reader.pipeline(0).unwrap();
        assert_eq!(compute_replay.key(), compute);
        let repeated = reader.pipeline(0).unwrap();
        assert!(Arc::ptr_eq(&compute_replay.shaders[0], &repeated.shaders[0]));
        let replay = reader.pipeline(1).unwrap();
        assert_eq!(replay.key(), graphics);
        assert!(!Arc::ptr_eq(&compute_replay.shaders[0], &replay.shaders[0]));
        assert_eq!(replay.graphics.unwrap().sample_mask, 42);
        assert!(reader.pipeline(2).is_none());
    }

    #[test]
    fn failed_open_retries_before_later_records() {
        for blocked in [SHADERS, PIPELINES] {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path();
            let book = Mutex::new(Book {
                dir: dir.into(),
                _lock: None,
                keys: HashSet::new(),
                shaders: HashSet::new(),
                new: [vec![1], vec![11]],
                added: 1,
            });
            std::fs::create_dir(dir.join(blocked)).unwrap();
            flush_book(&book);
            std::fs::remove_dir(dir.join(blocked)).unwrap();
            {
                let mut b = book.lock().unwrap();
                assert_eq!(b.added, 1);
                b.new[0].push(2);
                b.new[1].push(12);
                b.added += 1;
            }
            flush_book(&book);
            flush_book(&book);
            assert_eq!(std::fs::read(dir.join(SHADERS)).unwrap(), [1, 2]);
            assert_eq!(std::fs::read(dir.join(PIPELINES)).unwrap(), [11, 12]);
            assert_eq!(book.lock().unwrap().added, 0);
        }
    }

    #[test]
    fn a_short_write_keeps_only_the_unwritten_suffix() {
        let mut pending = vec![1, 2, 3, 4, 5];
        let mut first = [0; 2];
        // A fixed-size output accepts the prefix, then returns Ok(0).
        let err = append_bytes(&mut first[..], &mut pending).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::WriteZero);
        assert_eq!(first, [1, 2]);
        assert_eq!(pending, [3, 4, 5]);
        let mut rest = Vec::new();
        append_bytes(&mut rest, &mut pending).unwrap();
        assert!(pending.is_empty());
        assert_eq!(rest, [3, 4, 5]);
    }

    #[test]
    fn a_state_comes_back_as_it_was() {
        let mut g = GraphicsState {
            sample_mask: 7,
            depth_bounds: true,
            ..Default::default()
        };
        g.rasterizer.DepthBias = -3;
        g.rasterizer.SlopeScaledDepthBias = 1.25;
        g.blend.RenderTarget[3].RenderTargetWriteMask = 5;
        g.depth.StencilReadMask = 9;
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.names = vec![
            CString::new("POSITION").unwrap(),
            CString::new("T").unwrap(),
        ];
        g.inputs = g
            .names
            .iter()
            .enumerate()
            .map(|(n, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: n as u32,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 2,
                AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                InstanceDataStepRate: 4,
            })
            .collect();
        let mut bytes = Vec::new();
        g.put(&mut bytes, false);
        let back = GraphicsState::get(&bytes, false).expect("whole");
        assert_eq!(back.describe(), g.describe());
        assert!(GraphicsState::get(&bytes[..bytes.len() - 1], false).is_none());
        assert!(GraphicsState::get(&bytes[..9], false).is_none());
        g.names[0] = CString::new(vec![b'X'; 300]).unwrap();
        g.inputs[0].SemanticName = PCSTR(g.names[0].as_ptr().cast());
        bytes.clear();
        g.put(&mut bytes, true);
        assert_eq!(
            GraphicsState::get(&bytes, true).unwrap().describe(),
            g.describe()
        );
    }

    #[test]
    fn generated_keys_match_the_warm_reader() {
        let parent = tempfile::tempdir().unwrap();
        let dir = parent.path().join("generated");
        let container = b"synthetic shader input";
        let reference = ShaderRef {
            stage: 0,
            hash: *blake3::hash(container).as_bytes(),
        };
        let original = Prebuild {
            shaders: vec![Arc::new(Shader::new("vertex", container))],
            graphics: Some(Box::default()),
        };
        let mut entry = original.book_entry();
        let state = entry.state.as_mut().unwrap();
        let (key, _) = encode_entry(&entry.shaders, Some(state)).unwrap();
        assert_eq!(key, entry.key);
        state.words[89] = (-3i32) as u32;
        let (modified_key, encoded) = encode_entry(&entry.shaders, Some(state)).unwrap();
        assert_ne!(modified_key, entry.key);
        let mut writer = BookWriter::create(&dir).unwrap();
        writer.shader(reference, container).unwrap();
        writer.pipeline(&encoded).unwrap();
        writer.finish().unwrap();
        assert!(Reader::open(&dir, &[0]).unwrap().pipeline(0).is_some());
        assert_eq!(read_entries(&dir).unwrap()[0].key, modified_key);
        assert!(BookWriter::create(&dir).is_err());
    }

    #[test]
    fn a_torn_end_is_not_read() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let mut bytes = Vec::new();
        for n in 0..3u8 {
            bytes.extend(20u32.to_le_bytes());
            bytes.extend([n; 20]);
        }
        std::fs::write(dir.join(PIPELINES), &bytes[..bytes.len() - 5]).unwrap();
        let keys = keys(dir).unwrap();
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[1], "01".repeat(16));
        assert_eq!(walk_pipelines(dir, |_, _| ()).unwrap(), 48);
        let mut shader = vec![5u8];
        shader.extend([9; 32]);
        shader.extend(4u32.to_le_bytes());
        shader.extend([1, 2, 3, 4]);
        let one = shader.len() as u64;
        shader.extend_from_slice(&shader.clone()[..20]);
        std::fs::write(dir.join(SHADERS), &shader).unwrap();
        let mut seen = Vec::new();
        assert_eq!(
            walk_shaders(dir, |hash, at, len| seen.push((hash[0], at, len))).unwrap(),
            one
        );
        assert_eq!(seen, [(9, 37, 4)]);
    }

    #[test]
    fn bad_keys_expire_with_fingerprint_and_skip_comments() {
        let k_stale = "a".repeat(32);
        let k_warm = "b".repeat(32);
        let k_no_reason = "c".repeat(32);
        let k_tab = "d".repeat(32);
        let k_fp_first = "e".repeat(32);
        let k_legacy = "f".repeat(32);
        let k_bare = "1".repeat(32);
        let k_bad_tag = "2".repeat(32);

        let warm_line = format_bad_entry(&k_warm, "8899aabbccddeeff", "hung for 180 s");
        assert_eq!(warm_line.split(' ').next(), Some(k_warm.as_str()));
        let stale_line = format_bad_entry(&k_stale, "0011223344556677", "exit code: 0xc0000005");
        let no_reason_line = format_bad_entry(&k_no_reason, "8899aabbccddeeff", "");
        assert_eq!(no_reason_line, format!("{k_no_reason} fp=8899aabbccddeeff"));

        let text = format!(
            "\n   \n# comment\n   # indented comment\n\
             {stale_line}\n\
             {warm_line}\n\
             {no_reason_line}\n\
             \t{k_tab}\tfp=8899aabbccddeeff\tended the compiler\n\
             8899aabbccddeeff {k_fp_first} legacy fp-first\n\
             {k_legacy} legacy crash\n\
             {k_bare}\n\
             manual-skip-key reason\n\
             {k_bad_tag} fp=nothex reason\n"
        );

        assert_eq!(
            parse_bad_keys(&text, "8899aabbccddeeff"),
            HashSet::from([
                k_warm,
                k_no_reason,
                k_tab,
                k_fp_first,
                k_legacy.clone(),
                k_bare.clone(),
                "manual-skip-key".to_owned(),
                k_bad_tag.clone(),
            ])
        );
        assert_eq!(
            parse_bad_keys(&text, "0011223344556677"),
            HashSet::from([
                k_stale,
                k_legacy.clone(),
                k_bare.clone(),
                "manual-skip-key".to_owned(),
                k_bad_tag.clone(),
            ])
        );
        assert_eq!(
            parse_bad_keys(&text, "ffffffffffffffff"),
            HashSet::from([k_legacy, k_bare, "manual-skip-key".to_owned(), k_bad_tag,])
        );
    }
}
