//! Persistent linear upload data keyed by the exact resident title bytes
//! and the console and host layouts used to convert them.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock, RwLock, mpsc};
use std::time::SystemTime;

use blake3::Hash;

const DEFAULT_MB: u64 = 16384;
const QUEUE_BYTES: u64 = 64 << 20;
const MIN_INPUT: u64 = 32 << 10;
// Bump the file prefix and key domain together when the conversion changes.
const PREFIX: &str = "vts1-";
const HEADER: u64 = 64;
const PENDING: &str = ".vts1-pending";

// A false value remembers a damaged or missing entry until the writer
// replaces it or frees its space.
type Index = RwLock<HashMap<Hash, bool>>;
static STORE: OnceLock<Option<Store>> = OnceLock::new();
static QUEUED: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static DAMAGED: AtomicU64 = AtomicU64::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);
static EVICTIONS: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_TEXTURE_STORE_COPY=1` no longer changes uploads: a miss that
/// waited for the store stalled the submitting thread (kl265). Kept for
/// the waiting load the tests still use. Was: a miss is detiled by the store and the
/// upload copies those bytes. Off, a miss returns nothing and the upload
/// detiles for itself while the store fills in the background.
#[allow(dead_code)]
pub(crate) fn copy_uploads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| copy_uploads_from(std::env::var_os("VICTORY_TEXTURE_STORE_COPY").as_deref()))
}

pub(crate) fn copy_uploads_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// `VICTORY_TEXTURE_STORE_WARM=1`: a fill the memory queue cannot take is
/// written under the store folder for [`warm_textures`] to finish before
/// the next run. The store worker also leaves the tiled bytes beside an
/// entry it has not finished, and removes them once the entry is written.
fn keep_pending() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_STORE_WARM").is_some_and(|v| v == "1"))
}

/// Configures the optional texture store before the title starts.
pub fn use_texture_store(cache_dir: &Path) {
    STORE.get_or_init(|| {
        let value = std::env::var_os("VICTORY_TEXTURE_STORE")?;
        if value.is_empty() || value == "0" {
            return None;
        }
        let folder = if value == "1" {
            cache_dir.join("textures")
        } else {
            PathBuf::from(value)
        };
        let mb = std::env::var("VICTORY_TEXTURE_STORE_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_MB);
        if mb == 0 {
            return None;
        }
        let result = victory_core::ensure_outside_repo(&folder)
            .map_err(anyhow::Error::from)
            .and_then(|()| Store::open(&folder, mb.saturating_mul(1 << 20)).map_err(anyhow::Error::from));
        match result {
            Ok(store) => {
                let entries = store.index.read().unwrap_or_else(|e| e.into_inner()).len();
                tracing::info!(folder = %folder.display(), limit_mib = mb, entries, "texture store opened");
                Some(store)
            }
            Err(error) => {
                tracing::warn!(folder = %folder.display(), %error, "could not open the texture store");
                None
            }
        }
    });
}

pub(crate) fn get() -> Option<&'static Store> {
    STORE.get().and_then(Option::as_ref)
}

pub(crate) fn log() {
    if get().is_some() {
        tracing::info!(
            hits = HITS.load(Relaxed),
            hit_mib = HIT_BYTES.load(Relaxed) >> 20,
            misses = MISSES.load(Relaxed),
            damaged = DAMAGED.load(Relaxed),
            writes = WRITES.load(Relaxed),
            evictions = EVICTIONS.load(Relaxed),
            fills_dropped = DROPPED.load(Relaxed),
            copied = COPIED.load(Relaxed),
            "texture store totals"
        );
    }
}

pub(crate) struct Store {
    folder: PathBuf,
    limit: u64,
    index: Arc<Index>,
    fill: mpsc::SyncSender<Job>,
}

impl Store {
    fn open(folder: &Path, limit: u64) -> io::Result<Self> {
        let mut disk = Disk::open(folder, limit)?;
        let folder = disk.folder.clone();
        let index = Arc::clone(&disk.index);
        let (fill, jobs) = mpsc::sync_channel::<Job>(64);
        std::thread::Builder::new()
            .name("texture store".into())
            .spawn(move || {
                for mut job in jobs {
                    let reply = job.reply.take();
                    let ready = *disk
                        .index
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&job.key)
                        .unwrap_or(&false);
                    if ready {
                        let body = reply
                            .as_ref()
                            .and_then(|_| read_entry(&disk.folder, job.key, job.linear_size).ok());
                        if let Some(reply) = reply {
                            let _ = reply.send(body);
                        }
                        continue;
                    }
                    if job.keep {
                        let _ = write_pending(&disk.folder, &job);
                    }
                    let linear = detile_job(&job);
                    let body = linear.and_then(|linear| match disk.write(job.key, &linear) {
                        Ok(()) => {
                            WRITES.fetch_add(1, Relaxed);
                            let _ = remove_file(&pending_path(&disk.folder, job.key));
                            Some(linear)
                        }
                        Err(error) => {
                            tracing::debug!(%error, "texture store fill failed");
                            None
                        }
                    });
                    if let Some(reply) = reply {
                        let _ = reply.send(body);
                    }
                }
            })?;
        Ok(Self {
            folder,
            limit,
            index,
            fill,
        })
    }

    pub(crate) fn eligible(&self, tiled: u64, linear: u64) -> bool {
        (MIN_INPUT..=QUEUE_BYTES).contains(&tiled)
            && linear <= QUEUE_BYTES
            && linear + HEADER <= self.limit
    }

    /// Returns verified upload bytes, or queues an owned snapshot to be
    /// detiled and written by the store worker.
    pub(crate) fn load_or_fill(
        &self,
        conversion: &Conversion,
        layout: &victory_formats::texture::Layout,
        tiled: &[u8],
        digest: Hash,
    ) -> Option<Vec<u8>> {
        self.load(conversion, layout, tiled, digest, false)
    }

    /// As [`Store::load_or_fill`], but waits until the store has detiled
    /// the snapshot and written the entry. The returned bytes are what was
    /// written. `None` leaves the caller to detile, so a full queue still
    /// uploads the same pixels.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn load_for_upload(
        &self,
        conversion: &Conversion,
        layout: &victory_formats::texture::Layout,
        tiled: &[u8],
        digest: Hash,
    ) -> Option<Vec<u8>> {
        self.load(conversion, layout, tiled, digest, true)
    }

    fn load(
        &self,
        conversion: &Conversion,
        layout: &victory_formats::texture::Layout,
        tiled: &[u8],
        digest: Hash,
        wait: bool,
    ) -> Option<Vec<u8>> {
        let key = conversion.entry_key(digest);
        if let Some(linear) = self.read_hit(key, conversion.linear_size) {
            if wait {
                COPIED.fetch_add(1, Relaxed);
            }
            return Some(linear);
        }
        MISSES.fetch_add(1, Relaxed);
        let size = tiled.len() as u64;
        let queued = QUEUED
            .fetch_update(Relaxed, Relaxed, |used| {
                (used + size <= QUEUE_BYTES).then_some(used + size)
            })
            .is_ok();
        if !queued {
            self.drop_fill(conversion, layout, tiled, key);
            return None;
        }
        let (reply_tx, reply_rx) = if wait {
            let (tx, rx) = mpsc::sync_channel(1);
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let job = Job {
            key,
            tiled: tiled.to_vec(),
            layout: layout.clone(),
            format: conversion.format,
            first_level: conversion.first_level,
            linear_size: conversion.linear_size,
            parts: conversion.parts.clone(),
            keep: keep_pending(),
            reply: reply_tx,
            queued: true,
        };
        let sent = if wait {
            self.fill.send(job).is_ok()
        } else {
            self.fill.try_send(job).is_ok()
        };
        if !sent {
            self.drop_fill(conversion, layout, tiled, key);
            return None;
        }
        reply_rx.and_then(|rx| rx.recv().ok().flatten())
    }

    fn read_hit(&self, key: Hash, size: usize) -> Option<Vec<u8>> {
        let known = self
            .index
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            == Some(&true);
        if !known {
            return None;
        }
        match read_entry(&self.folder, key, size) {
            Ok(linear) => {
                HITS.fetch_add(1, Relaxed);
                HIT_BYTES.fetch_add(linear.len() as u64, Relaxed);
                Some(linear)
            }
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::InvalidData | io::ErrorKind::NotFound
                ) =>
            {
                if error.kind() == io::ErrorKind::InvalidData {
                    DAMAGED.fetch_add(1, Relaxed);
                }
                if let Some(usable) = self
                    .index
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_mut(&key)
                {
                    *usable = false;
                }
                None
            }
            Err(_) => None,
        }
    }

    fn drop_fill(
        &self,
        conversion: &Conversion,
        layout: &victory_formats::texture::Layout,
        tiled: &[u8],
        key: Hash,
    ) {
        DROPPED.fetch_add(1, Relaxed);
        if keep_pending() {
            // This snapshot was not kept in `QUEUED` (the cap refused it, or
            // the send already dropped the job that had reserved the bytes).
            let job = Job {
                key,
                tiled: tiled.to_vec(),
                layout: layout.clone(),
                format: conversion.format,
                first_level: conversion.first_level,
                linear_size: conversion.linear_size,
                parts: conversion.parts.clone(),
                keep: true,
                reply: None,
                queued: false,
            };
            let _ = write_pending(&self.folder, &job);
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Part {
    pub(crate) offset: usize,
    pub(crate) pitch: usize,
    pub(crate) rows: usize,
    pub(crate) len: usize,
}

pub(crate) struct Conversion {
    key: blake3::Hasher,
    format: i32,
    first_level: u32,
    pub(crate) linear_size: usize,
    parts: Vec<Part>,
}

impl Conversion {
    fn entry_key(&self, digest: Hash) -> Hash {
        let mut key = self.key.clone();
        key.update(digest.as_bytes());
        key.finalize()
    }

    pub(crate) fn new(
        layout: &victory_formats::texture::Layout,
        format: i32,
        first_level: u32,
        tiled_size: u64,
        linear_size: usize,
        parts: Vec<Part>,
    ) -> Self {
        let desc = &layout.desc;
        let mut key = blake3::Hasher::new();
        key.update(PREFIX.as_bytes());
        // The caller limits this to single-plane, single-slice 2D textures.
        for value in [
            desc.width,
            desc.height,
            desc.mips,
            desc.element_bytes,
            desc.block,
            desc.swizzle.0,
            layout.pipes.pipes_log2,
            layout.pipes.packers_log2,
            layout.pipe_bank_xor,
            format as u32,
            first_level,
            parts.len() as u32,
        ] {
            key.update(&value.to_le_bytes());
        }
        for value in [tiled_size, linear_size as u64] {
            key.update(&value.to_le_bytes());
        }
        for part in &parts {
            for value in [part.offset, part.pitch, part.rows, part.len] {
                key.update(&(value as u64).to_le_bytes());
            }
        }
        Self {
            key,
            format,
            first_level,
            linear_size,
            parts,
        }
    }
}

struct Job {
    key: Hash,
    tiled: Vec<u8>,
    layout: victory_formats::texture::Layout,
    format: i32,
    first_level: u32,
    linear_size: usize,
    parts: Vec<Part>,
    keep: bool,
    reply: Option<mpsc::SyncSender<Option<Vec<u8>>>>,
    /// `false` for a snapshot that never reserved [`QUEUED`] (a pending file
    /// written because the queue was full, or a warm that only reads one).
    queued: bool,
}

fn detile_job(job: &Job) -> Option<Vec<u8>> {
    let mut linear = vec![0; job.linear_size];
    job.parts
        .iter()
        .enumerate()
        .try_for_each(|(i, part)| {
            job.layout.detile(
                &job.tiled,
                job.first_level + i as u32,
                0,
                &mut linear[part.offset..part.offset + part.len],
                part.pitch,
                part.pitch * part.rows,
            )
        })
        .ok()?;
    Some(linear)
}

impl Drop for Job {
    fn drop(&mut self) {
        if self.queued {
            QUEUED.fetch_sub(self.tiled.len() as u64, Relaxed);
        }
    }
}

fn entry_path(folder: &Path, key: Hash) -> PathBuf {
    folder.join(format!("{PREFIX}{}", key.to_hex()))
}

fn read_entry(folder: &Path, key: Hash, size: usize) -> io::Result<Vec<u8>> {
    let mut file = File::open(entry_path(folder, key))?;
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid texture store entry");
    if file.metadata()?.len() != HEADER + size as u64 {
        return Err(invalid());
    }
    let mut header = [0; HEADER as usize];
    file.read_exact(&mut header).map_err(|error| {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            invalid()
        } else {
            error
        }
    })?;
    if header[..32] != key.as_bytes()[..] {
        return Err(invalid());
    }
    let mut body = vec![0; size];
    file.read_exact(&mut body).map_err(|error| {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            invalid()
        } else {
            error
        }
    })?;
    if header[32..] != blake3::hash(&body).as_bytes()[..] {
        return Err(invalid());
    }
    Ok(body)
}

struct Disk {
    folder: PathBuf,
    limit: u64,
    bytes: u64,
    oldest: VecDeque<(Hash, u64)>,
    index: Arc<Index>,
    // The writer owns the directory for the process lifetime, including
    // pruning, so that two runs cannot both spend the same disk budget.
    _lock: File,
}

impl Disk {
    fn open(folder: &Path, limit: u64) -> io::Result<Self> {
        fs::create_dir_all(folder)?;
        let folder = folder.canonicalize()?;
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .share_mode(0)
            .open(folder.join(".vts1-lock"))?;
        remove_file(&folder.join(PENDING))?;
        let mut entries = Vec::new();
        for entry in fs::read_dir(&folder)? {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let name = entry.file_name();
            let Some(hex) = name.to_str().and_then(|name| name.strip_prefix(PREFIX)) else {
                continue;
            };
            let Ok(key) = Hash::from_hex(hex) else {
                continue;
            };
            // Match the canonical filename so eviction addresses this file.
            if hex != key.to_hex().as_str() {
                continue;
            }
            let metadata = entry.metadata()?;
            entries.push((
                metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                key,
                metadata.len(),
            ));
        }
        entries.sort_unstable_by_key(|&(time, key, _)| (time, *key.as_bytes()));
        let mut disk = Self {
            folder,
            limit,
            bytes: entries.iter().map(|&(_, _, size)| size).sum(),
            index: Arc::new(RwLock::new(
                entries.iter().map(|&(_, key, _)| (key, true)).collect(),
            )),
            oldest: entries
                .into_iter()
                .map(|(_, key, size)| (key, size))
                .collect(),
            _lock: lock,
        };
        disk.make_room(0)?;
        Ok(disk)
    }

    fn make_room(&mut self, size: u64) -> io::Result<()> {
        while self.bytes > self.limit - size {
            self.remove(0)?;
            EVICTIONS.fetch_add(1, Relaxed);
        }
        Ok(())
    }

    fn remove(&mut self, i: usize) -> io::Result<()> {
        let (key, size) = self.oldest[i];
        remove_file(&entry_path(&self.folder, key))?;
        self.oldest.remove(i);
        self.bytes -= size;
        self.index
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        Ok(())
    }

    fn write(&mut self, key: Hash, body: &[u8]) -> io::Result<()> {
        let size = HEADER + body.len() as u64;
        if size > self.limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "texture exceeds the store limit",
            ));
        }
        let replacing = self
            .index
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&key);
        if replacing && let Some(i) = self.oldest.iter().position(|&(entry, _)| entry == key) {
            self.remove(i)?;
        }
        self.make_room(size)?;
        let part = self.folder.join(PENDING);
        let publish = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&part)?;
            file.write_all(key.as_bytes())?;
            file.write_all(blake3::hash(body).as_bytes())?;
            file.write_all(body)?;
            drop(file);
            fs::rename(&part, entry_path(&self.folder, key))
        })();
        if publish.is_err() {
            let _ = remove_file(&part);
        }
        publish?;
        self.bytes += size;
        self.oldest.push_back((key, size));
        self.index
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, true);
        Ok(())
    }
}

fn remove_file(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

const PENDING_MAGIC: &[u8; 8] = b"vts1pend";
const PENDING_FIELDS: u64 = 68;
const MAX_PENDING_PARTS: u32 = 64;

fn pending_dir(folder: &Path) -> PathBuf {
    folder.join("pending")
}

fn pending_path(folder: &Path, key: Hash) -> PathBuf {
    pending_dir(folder).join(format!("vts1p-{}", key.to_hex()))
}

fn pending_key(path: &Path) -> Option<Hash> {
    let name = path.file_name()?.to_str()?;
    let hex = name.strip_prefix("vts1p-")?;
    Hash::from_hex(hex).ok()
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn dimension_code(dimension: victory_formats::texture::Dimension) -> u32 {
    match dimension {
        victory_formats::texture::Dimension::Tex1d => 1,
        victory_formats::texture::Dimension::Tex2d => 2,
        victory_formats::texture::Dimension::Tex3d => 3,
    }
}

fn dimension_from(code: u32) -> io::Result<victory_formats::texture::Dimension> {
    match code {
        1 => Ok(victory_formats::texture::Dimension::Tex1d),
        2 => Ok(victory_formats::texture::Dimension::Tex2d),
        3 => Ok(victory_formats::texture::Dimension::Tex3d),
        _ => Err(invalid_pending()),
    }
}

fn invalid_pending() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid texture store pending fill",
    )
}

/// Bytes after the magic and the content hash.
fn encode_pending(job: &Job) -> Vec<u8> {
    let desc = &job.layout.desc;
    let mut body =
        Vec::with_capacity(PENDING_FIELDS as usize + job.parts.len() * 32 + job.tiled.len());
    body.extend_from_slice(&job.format.to_le_bytes());
    push_u32(&mut body, job.first_level);
    push_u64(&mut body, job.linear_size as u64);
    push_u32(&mut body, job.layout.pipes.pipes_log2);
    push_u32(&mut body, job.layout.pipes.packers_log2);
    push_u32(&mut body, job.layout.pipe_bank_xor);
    push_u32(&mut body, dimension_code(desc.dimension));
    push_u32(&mut body, desc.width);
    push_u32(&mut body, desc.height);
    push_u32(&mut body, desc.depth);
    push_u32(&mut body, desc.mips);
    push_u32(&mut body, desc.element_bytes);
    push_u32(&mut body, desc.block);
    push_u32(&mut body, desc.samples);
    push_u32(&mut body, desc.swizzle.0);
    push_u32(&mut body, job.parts.len() as u32);
    for part in &job.parts {
        push_u64(&mut body, part.offset as u64);
        push_u64(&mut body, part.pitch as u64);
        push_u64(&mut body, part.rows as u64);
        push_u64(&mut body, part.len as u64);
    }
    body.extend_from_slice(&job.tiled);
    body
}

/// Writes one fill the memory queue did not take, or that the worker has
/// not published yet. The name is the entry key. A later [`warm_textures`]
/// rebuilds the layout, checks that key, and only then stores the detile.
fn write_pending(folder: &Path, job: &Job) -> io::Result<()> {
    let dir = pending_dir(folder);
    fs::create_dir_all(&dir)?;
    let path = pending_path(folder, job.key);
    if path.is_file() {
        return Ok(());
    }
    let tmp = dir.join(format!(".{}.tmp", job.key.to_hex()));
    let _ = remove_file(&tmp);
    let body = encode_pending(job);
    let hash = blake3::hash(&body);
    let publish = (|| {
        let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        file.write_all(PENDING_MAGIC)?;
        file.write_all(hash.as_bytes())?;
        file.write_all(&body)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, &path)
    })();
    if publish.is_err() {
        let _ = remove_file(&tmp);
    }
    if path.is_file() {
        return Ok(());
    }
    publish
}

struct ReadPending {
    format: i32,
    first_level: u32,
    linear_size: u64,
    pipes_log2: u32,
    packers_log2: u32,
    pipe_bank_xor: u32,
    dimension: u32,
    width: u32,
    height: u32,
    depth: u32,
    mips: u32,
    element_bytes: u32,
    block: u32,
    samples: u32,
    swizzle: u32,
    parts: Vec<Part>,
    tiled: Vec<u8>,
}

fn read_exact_n(file: &mut File, n: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0; n];
    file.read_exact(&mut buf).map_err(|error| {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            invalid_pending()
        } else {
            error
        }
    })?;
    Ok(buf)
}

fn read_pending(path: &Path) -> io::Result<ReadPending> {
    let mut file = File::open(path)?;
    let magic = read_exact_n(&mut file, 8)?;
    if magic.as_slice() != PENDING_MAGIC {
        return Err(invalid_pending());
    }
    let stored = read_exact_n(&mut file, 32)?;
    let max_body = PENDING_FIELDS + u64::from(MAX_PENDING_PARTS) * 32 + QUEUE_BYTES;
    let mut body = Vec::new();
    file.take(max_body + 1).read_to_end(&mut body)?;
    if body.len() as u64 > max_body || stored.as_slice() != blake3::hash(&body).as_bytes() {
        return Err(invalid_pending());
    }
    let mut cur = io::Cursor::new(body);
    let format_buf = read_exact_n_cursor(&mut cur, 4)?;
    let format = i32::from_le_bytes(format_buf.try_into().map_err(|_| invalid_pending())?);
    let first_level = read_u32_cursor(&mut cur)?;
    let linear_size = read_u64_cursor(&mut cur)?;
    let pipes_log2 = read_u32_cursor(&mut cur)?;
    let packers_log2 = read_u32_cursor(&mut cur)?;
    let pipe_bank_xor = read_u32_cursor(&mut cur)?;
    let dimension = read_u32_cursor(&mut cur)?;
    let width = read_u32_cursor(&mut cur)?;
    let height = read_u32_cursor(&mut cur)?;
    let depth = read_u32_cursor(&mut cur)?;
    let mips = read_u32_cursor(&mut cur)?;
    let element_bytes = read_u32_cursor(&mut cur)?;
    let block = read_u32_cursor(&mut cur)?;
    let samples = read_u32_cursor(&mut cur)?;
    let swizzle = read_u32_cursor(&mut cur)?;
    let part_count = read_u32_cursor(&mut cur)?;
    if part_count > MAX_PENDING_PARTS || linear_size > QUEUE_BYTES {
        return Err(invalid_pending());
    }
    let mut parts = Vec::with_capacity(part_count as usize);
    for _ in 0..part_count {
        let offset = usize::try_from(read_u64_cursor(&mut cur)?).map_err(|_| invalid_pending())?;
        let pitch = usize::try_from(read_u64_cursor(&mut cur)?).map_err(|_| invalid_pending())?;
        let rows = usize::try_from(read_u64_cursor(&mut cur)?).map_err(|_| invalid_pending())?;
        let len = usize::try_from(read_u64_cursor(&mut cur)?).map_err(|_| invalid_pending())?;
        let end = offset.checked_add(len).ok_or_else(invalid_pending)?;
        if end > linear_size as usize {
            return Err(invalid_pending());
        }
        parts.push(Part {
            offset,
            pitch,
            rows,
            len,
        });
    }
    let mut tiled = Vec::new();
    cur.read_to_end(&mut tiled)?;
    if tiled.is_empty() || tiled.len() as u64 > QUEUE_BYTES {
        return Err(invalid_pending());
    }
    Ok(ReadPending {
        format,
        first_level,
        linear_size,
        pipes_log2,
        packers_log2,
        pipe_bank_xor,
        dimension,
        width,
        height,
        depth,
        mips,
        element_bytes,
        block,
        samples,
        swizzle,
        parts,
        tiled,
    })
}

fn read_exact_n_cursor(cur: &mut io::Cursor<Vec<u8>>, n: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0; n];
    cur.read_exact(&mut buf).map_err(|error| {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            invalid_pending()
        } else {
            error
        }
    })?;
    Ok(buf)
}

fn read_u32_cursor(cur: &mut io::Cursor<Vec<u8>>) -> io::Result<u32> {
    let buf = read_exact_n_cursor(cur, 4)?;
    Ok(u32::from_le_bytes(
        buf.try_into().map_err(|_| invalid_pending())?,
    ))
}

fn read_u64_cursor(cur: &mut io::Cursor<Vec<u8>>) -> io::Result<u64> {
    let buf = read_exact_n_cursor(cur, 8)?;
    Ok(u64::from_le_bytes(
        buf.try_into().map_err(|_| invalid_pending())?,
    ))
}

/// How many pending fills [`warm_textures`] converted, found already stored,
/// or left in place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarmStats {
    pub converted: u64,
    pub ready: u64,
    pub failed: u64,
}

/// Detiles pending fills under `folder` into store entries.
///
/// The folder is the texture store (`cache/textures`). The caller runs this
/// before play, while the game is not holding the store lock. A fill whose
/// rebuilt layout does not hash to the name of its file is left unstored.
pub fn warm_textures(folder: &Path) -> io::Result<WarmStats> {
    warm_textures_with(folder, &mut |_, _, _, _| {})
}

/// [`warm_textures`], telling `report` how far it is before each fill and
/// once at the end: fills finished, fills found, the counts so far, and the
/// fill it is on (none at the end).
pub fn warm_textures_with(
    folder: &Path,
    report: &mut dyn FnMut(usize, usize, &WarmStats, Option<&Path>),
) -> io::Result<WarmStats> {
    let mb = std::env::var("VICTORY_TEXTURE_STORE_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_MB);
    if mb == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "texture store limit is zero",
        ));
    }
    warm_at(folder, mb.saturating_mul(1 << 20), crate::warm_threads(), report)
}

fn warm_at(
    folder: &Path,
    limit: u64,
    threads: usize,
    report: &mut dyn FnMut(usize, usize, &WarmStats, Option<&Path>),
) -> io::Result<WarmStats> {
    victory_core::ensure_outside_repo(folder).map_err(io::Error::other)?;
    let mut disk = Disk::open(folder, limit)?;
    let pending = pending_dir(&disk.folder);
    let mut stats = WarmStats::default();
    if !pending.is_dir() {
        report(0, 0, &stats, None);
        return Ok(stats);
    }
    let mut paths = Vec::new();
    for entry in fs::read_dir(&pending)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let path = entry.path();
        if pending_key(&path).is_some() {
            paths.push(path);
        }
    }
    paths.sort();
    let total = paths.len();
    let count = |stats: &mut WarmStats, result| match result {
        Ok(PendingOutcome::Converted) => stats.converted += 1,
        Ok(PendingOutcome::Ready) => stats.ready += 1,
        Ok(PendingOutcome::Failed) | Err(_) => stats.failed += 1,
    };
    let threads = threads.min(paths.len());
    let index = disk.index.clone();
    if threads <= 1 {
        for (n, path) in paths.iter().enumerate() {
            report(n, total, &stats, Some(path));
            let fill = prepare_pending(&index, path);
            count(&mut stats, finish_pending(&mut disk, path, fill));
        }
    } else {
        // Keep one result per worker and publish in path order, with the
        // same disk budget and eviction order as a serial warm.
        std::thread::scope(|scope| {
            let receivers: Vec<_> = (0..threads)
                .map(|start| {
                    let (send, receive) = mpsc::sync_channel(0);
                    let (paths, index) = (&paths, &index);
                    scope.spawn(move || {
                        for path in paths.iter().skip(start).step_by(threads) {
                            if send.send(prepare_pending(index, path)).is_err() {
                                break;
                            }
                        }
                    });
                    receive
                })
                .collect();
            for (n, path) in paths.iter().enumerate() {
                report(n, total, &stats, Some(path));
                let fill = receivers[n % threads]
                    .recv()
                    .expect("texture warm thread stopped");
                count(&mut stats, finish_pending(&mut disk, path, fill));
            }
        });
    }
    report(total, total, &stats, None);
    drop(disk);
    Ok(stats)
}

enum PendingFill {
    Stored(Job),
    Detiled(Hash, Vec<u8>),
}

enum PendingOutcome {
    Converted,
    Ready,
    Failed,
}

fn prepare_pending(index: &Index, path: &Path) -> Option<PendingFill> {
    let key = pending_key(path)?;
    let job = job_from_pending(key, read_pending(path).ok()?)?;
    if stored(index, key) {
        Some(PendingFill::Stored(job))
    } else {
        Some(PendingFill::Detiled(key, pending_linear(&job)?))
    }
}

fn stored(index: &Index, key: Hash) -> bool {
    index.read().unwrap_or_else(|e| e.into_inner()).get(&key) == Some(&true)
}

fn pending_linear(job: &Job) -> Option<Vec<u8>> {
    let linear = detile_job(job)?;
    (linear.len() == job.linear_size).then_some(linear)
}

fn finish_pending(
    disk: &mut Disk,
    path: &Path,
    fill: Option<PendingFill>,
) -> io::Result<PendingOutcome> {
    let Some(fill) = fill else {
        return Ok(PendingOutcome::Failed);
    };
    let key = match &fill {
        PendingFill::Stored(job) => job.key,
        PendingFill::Detiled(key, _) => *key,
    };
    if stored(&disk.index, key) {
        let _ = remove_file(path);
        return Ok(PendingOutcome::Ready);
    }
    let linear = match fill {
        PendingFill::Detiled(_, linear) => linear,
        // An earlier store write can evict a ready texture while this
        // fill is waiting for its turn to publish.
        PendingFill::Stored(job) => match pending_linear(&job) {
            Some(linear) => linear,
            None => return Ok(PendingOutcome::Failed),
        },
    };
    disk.write(key, &linear)?;
    let _ = remove_file(path);
    Ok(PendingOutcome::Converted)
}

fn job_from_pending(file_key: Hash, parsed: ReadPending) -> Option<Job> {
    let dimension = dimension_from(parsed.dimension).ok()?;
    let linear_size = usize::try_from(parsed.linear_size).ok()?;
    let desc = victory_formats::texture::Desc {
        dimension,
        width: parsed.width,
        height: parsed.height,
        depth: parsed.depth,
        mips: parsed.mips,
        element_bytes: parsed.element_bytes,
        block: parsed.block,
        samples: parsed.samples,
        swizzle: victory_formats::texture::Swizzle(parsed.swizzle),
    };
    let pipes = victory_formats::texture::Pipes {
        pipes_log2: parsed.pipes_log2,
        packers_log2: parsed.packers_log2,
    };
    let layout =
        victory_formats::texture::Layout::for_gpu(&desc, pipes, parsed.pipe_bank_xor).ok()?;
    let conversion = Conversion::new(
        &layout,
        parsed.format,
        parsed.first_level,
        parsed.tiled.len() as u64,
        linear_size,
        parsed.parts.clone(),
    );
    let digest = blake3::hash(&parsed.tiled);
    let key = conversion.entry_key(digest);
    if key != file_key {
        return None;
    }
    Some(Job {
        key,
        tiled: parsed.tiled,
        layout,
        format: parsed.format,
        first_level: parsed.first_level,
        linear_size,
        parts: parsed.parts,
        keep: false,
        reply: None,
        queued: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

    #[test]
    fn worker_detiles_resident_chain_and_misses_when_only_the_largest_mip_changes() {
        let folder = tempfile::tempdir().unwrap();
        let store = Store::open(folder.path(), 1 << 20).unwrap();
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 256,
            depth: 1,
            mips: 4,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        let first = 1;
        let size = crate::levels::resident_tiled_size(&layout, first);
        let mut tiled: Vec<u8> = (0..size).map(|i| (i / 7) as u8).collect();
        let mut linear_size = 0usize;
        let parts = layout.mips[first as usize..]
            .iter()
            .map(|mip| {
                let offset = linear_size.next_multiple_of(512);
                let pitch = (mip.width as usize * 4).next_multiple_of(256);
                let rows = mip.height as usize;
                let len = pitch * rows;
                linear_size = offset + len;
                Part {
                    offset,
                    pitch,
                    rows,
                    len,
                }
            })
            .collect();
        let conversion = Conversion::new(&layout, 28, first, size, linear_size, parts);
        let digest = blake3::hash(&tiled);
        assert!(store.eligible(size, linear_size as u64));
        assert!(
            store
                .load_or_fill(&conversion, &layout, &tiled, digest)
                .is_none()
        );

        let key = conversion.entry_key(digest);
        let start = std::time::Instant::now();
        while store.index.read().unwrap().get(&key) != Some(&true) {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "store worker did not publish the entry"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let linear = store
            .load_or_fill(&conversion, &layout, &tiled, digest)
            .unwrap();
        for (i, part) in conversion.parts.iter().enumerate() {
            let mut expected = vec![0; part.len];
            layout
                .detile(
                    &tiled,
                    first + i as u32,
                    0,
                    &mut expected,
                    part.pitch,
                    part.len,
                )
                .unwrap();
            assert_eq!(linear[part.offset..part.offset + part.len], expected);
        }

        let top_byte = layout.mips[first as usize].offset as usize;
        assert!(top_byte > 0);
        tiled[top_byte] ^= 1;
        let changed = blake3::hash(&tiled);
        assert!(
            store
                .load_or_fill(&conversion, &layout, &tiled, changed)
                .is_none()
        );
        drop(store);
        let start = std::time::Instant::now();
        while Disk::open(folder.path(), 1 << 20).is_err() {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "store worker did not release the directory"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        folder.close().unwrap();
    }

    #[test]
    fn stored_upload_hits_after_reopening_and_other_content_misses() {
        let folder = tempfile::tempdir().unwrap();
        let key = blake3::hash(b"title pixels");
        let body = b"linear pixels";
        {
            let mut disk = Disk::open(folder.path(), 4096).unwrap();
            assert!(Disk::open(folder.path(), 4096).is_err());
            disk.write(key, body).unwrap();
        }
        let disk = Disk::open(folder.path(), 4096).unwrap();
        assert_eq!(read_entry(&disk.folder, key, body.len()).unwrap(), body);
        let changed = blake3::hash(b"changed title pixels");
        assert_eq!(
            read_entry(&disk.folder, changed, body.len())
                .unwrap_err()
                .kind(),
            io::ErrorKind::NotFound
        );
    }

    #[test]
    fn rejects_and_replaces_damaged_entries() {
        let folder = tempfile::tempdir().unwrap();
        let mut disk = Disk::open(folder.path(), 4096).unwrap();
        let key = blake3::hash(b"title pixels");
        let other = blake3::hash(b"different title pixels");
        let body = b"linear pixels";
        disk.write(key, body).unwrap();
        let path = entry_path(&disk.folder, key);
        let mut bytes = fs::read(&path).unwrap();

        fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert_eq!(
            read_entry(&disk.folder, key, body.len())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        fs::write(entry_path(&disk.folder, other), &bytes).unwrap();
        assert_eq!(
            read_entry(&disk.folder, other, body.len())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        bytes[HEADER as usize] ^= 1;
        fs::write(&path, bytes).unwrap();
        assert_eq!(
            read_entry(&disk.folder, key, body.len())
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );

        disk.write(key, body).unwrap();
        assert_eq!(read_entry(&disk.folder, key, body.len()).unwrap(), body);
        assert_eq!(disk.bytes, HEADER + body.len() as u64);
    }

    #[test]
    fn prunes_oldest_on_write_and_when_reopened_with_a_lower_limit() {
        let folder = tempfile::tempdir().unwrap();
        let keys = (*b"123").map(|b| blake3::hash(&[b]));
        let body = b"linear pixels";
        let size = HEADER + body.len() as u64;
        let unrelated = folder.path().join("unrelated");
        fs::write(&unrelated, body).unwrap();
        {
            let mut disk = Disk::open(folder.path(), 2 * size).unwrap();
            for key in keys {
                disk.write(key, body).unwrap();
            }
            assert_eq!(disk.bytes, 2 * size);
            assert!(!entry_path(&disk.folder, keys[0]).exists());
            let older = File::options()
                .write(true)
                .open(entry_path(&disk.folder, keys[1]))
                .unwrap();
            // exFAT cannot represent the Unix epoch.
            older
                .set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(946_684_800))
                .unwrap();
            assert!(disk.write(keys[0], &vec![0; 2 * size as usize]).is_err());
        }
        fs::write(folder.path().join(PENDING), body).unwrap();
        let disk = Disk::open(folder.path(), size).unwrap();
        assert_eq!(disk.bytes, size);
        assert!(!entry_path(&disk.folder, keys[1]).exists());
        assert!(!disk.folder.join(PENDING).exists());
        assert_eq!(read_entry(&disk.folder, keys[2], body.len()).unwrap(), body);
        assert!(unrelated.exists());
    }

    fn chain() -> (Layout, Vec<u8>, Conversion, Hash) {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 512,
            height: 256,
            depth: 1,
            mips: 4,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        let first = 1u32;
        let size = crate::levels::resident_tiled_size(&layout, first);
        let tiled: Vec<u8> = (0..size).map(|i| (i / 7) as u8).collect();
        let mut linear_size = 0usize;
        let parts = layout.mips[first as usize..]
            .iter()
            .map(|mip| {
                let offset = linear_size.next_multiple_of(512);
                let pitch = (mip.width as usize * 4).next_multiple_of(256);
                let rows = mip.height as usize;
                let len = pitch * rows;
                linear_size = offset + len;
                Part {
                    offset,
                    pitch,
                    rows,
                    len,
                }
            })
            .collect();
        let conversion = Conversion::new(&layout, 28, first, size, linear_size, parts);
        let digest = blake3::hash(&tiled);
        (layout, tiled, conversion, digest)
    }

    fn job_for(layout: &Layout, tiled: &[u8], conversion: &Conversion, digest: Hash) -> Job {
        Job {
            key: conversion.entry_key(digest),
            tiled: tiled.to_vec(),
            layout: layout.clone(),
            format: conversion.format,
            first_level: conversion.first_level,
            linear_size: conversion.linear_size,
            parts: conversion.parts.clone(),
            keep: true,
            reply: None,
            queued: false,
        }
    }

    #[test]
    fn copy_uploads_is_off_unless_one() {
        use std::ffi::OsStr;
        assert!(!copy_uploads_from(None));
        assert!(!copy_uploads_from(Some(OsStr::new("0"))));
        assert!(!copy_uploads_from(Some(OsStr::new(""))));
        assert!(copy_uploads_from(Some(OsStr::new("1"))));
    }

    #[test]
    fn waited_fill_copies_the_detiled_bytes() {
        let folder = tempfile::tempdir().unwrap();
        let store = Store::open(folder.path(), 64 << 20).unwrap();
        let (layout, tiled, conversion, digest) = chain();
        let expected = detile_job(&job_for(&layout, &tiled, &conversion, digest)).unwrap();
        let got = store
            .load_for_upload(&conversion, &layout, &tiled, digest)
            .unwrap();
        assert_eq!(got, expected);
        let again = store
            .load_for_upload(&conversion, &layout, &tiled, digest)
            .unwrap();
        assert_eq!(again, expected);
        drop(store);
        let start = std::time::Instant::now();
        while Disk::open(folder.path(), 64 << 20).is_err() {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "store worker did not release the directory"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        folder.close().unwrap();
    }

    #[test]
    fn warm_pending_converts_and_skips_a_bad_key() {
        let folder = tempfile::tempdir().unwrap();
        let (layout, tiled, conversion, digest) = chain();
        let job = job_for(&layout, &tiled, &conversion, digest);
        let key = job.key;
        write_pending(folder.path(), &job).unwrap();
        let good = pending_path(folder.path(), key);
        let renamed = pending_path(folder.path(), blake3::hash(b"other name"));
        fs::copy(&good, &renamed).unwrap();
        let damaged = pending_path(folder.path(), blake3::hash(b"damaged name"));
        let mut bytes = fs::read(&good).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        fs::write(&damaged, bytes).unwrap();

        let stats = warm_at(folder.path(), 1 << 30, 2, &mut |_, _, _, _| {}).unwrap();
        assert_eq!(stats.converted, 1);
        assert_eq!(stats.ready, 0);
        assert_eq!(stats.failed, 2);
        assert!(!good.exists());
        assert!(renamed.is_file());
        assert!(damaged.is_file());

        let disk = Disk::open(folder.path(), 1 << 30).unwrap();
        let stored = read_entry(&disk.folder, key, conversion.linear_size).unwrap();
        assert_eq!(stored, detile_job(&job).unwrap());
        drop(disk);

        write_pending(folder.path(), &job).unwrap();
        let again = warm_at(folder.path(), 1 << 30, 2, &mut |_, _, _, _| {}).unwrap();
        assert_eq!(again.converted, 0);
        assert_eq!(again.ready, 1);
        assert_eq!(again.failed, 2);
        assert!(!pending_path(folder.path(), key).exists());
        folder.close().unwrap();
    }

    #[test]
    fn warm_rebuilds_an_entry_evicted_before_its_turn_to_publish() {
        let folder = tempfile::tempdir().unwrap();
        let (layout, tiled, conversion, digest) = chain();
        let job = job_for(&layout, &tiled, &conversion, digest);
        let linear = detile_job(&job).unwrap();
        let mut disk = Disk::open(folder.path(), HEADER + linear.len() as u64).unwrap();
        disk.write(job.key, &linear).unwrap();
        write_pending(folder.path(), &job).unwrap();
        let path = pending_path(folder.path(), job.key);
        let fill = prepare_pending(&disk.index, &path);
        assert!(matches!(fill, Some(PendingFill::Stored(_))));

        disk.write(blake3::hash(b"an earlier warm fill"), &linear)
            .unwrap();
        assert!(!stored(&disk.index, job.key));
        assert!(matches!(
            finish_pending(&mut disk, &path, fill).unwrap(),
            PendingOutcome::Converted
        ));
        assert!(stored(&disk.index, job.key));
        assert!(!path.exists());
    }

    #[test]
    fn warm_refuses_a_path_inside_the_repository() {
        let err = warm_textures(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains("source tree") || text.contains("refusing"),
            "{text}"
        );
    }
}
