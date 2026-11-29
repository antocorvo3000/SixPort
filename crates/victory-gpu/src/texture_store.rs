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
                for job in jobs {
                    if *disk
                        .index
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&job.key)
                        .unwrap_or(&false)
                    {
                        continue;
                    }
                    let mut linear = vec![0; job.linear_size];
                    let converted = job.parts.iter().enumerate().try_for_each(|(i, part)| {
                        job.layout.detile(
                            &job.tiled,
                            job.first_level + i as u32,
                            0,
                            &mut linear[part.offset..part.offset + part.len],
                            part.pitch,
                            part.pitch * part.rows,
                        )
                    });
                    if converted.is_ok() {
                        match disk.write(job.key, &linear) {
                            Ok(()) => {
                                WRITES.fetch_add(1, Relaxed);
                            }
                            Err(error) => tracing::debug!(%error, "texture store fill failed"),
                        }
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
        let key = conversion.entry_key(digest);
        let known = self
            .index
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            == Some(&true);
        if known {
            match read_entry(&self.folder, key, conversion.linear_size) {
                Ok(linear) => {
                    HITS.fetch_add(1, Relaxed);
                    HIT_BYTES.fetch_add(linear.len() as u64, Relaxed);
                    return Some(linear);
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
                }
                Err(_) => {}
            }
        }
        MISSES.fetch_add(1, Relaxed);
        let size = tiled.len() as u64;
        if QUEUED
            .fetch_update(Relaxed, Relaxed, |used| {
                (used + size <= QUEUE_BYTES).then_some(used + size)
            })
            .is_ok()
        {
            let job = Job {
                key,
                tiled: tiled.to_vec(),
                layout: layout.clone(),
                first_level: conversion.first_level,
                linear_size: conversion.linear_size,
                parts: conversion.parts.clone(),
            };
            if self.fill.try_send(job).is_ok() {
                return None;
            }
        }
        DROPPED.fetch_add(1, Relaxed);
        None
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
    first_level: u32,
    linear_size: usize,
    parts: Vec<Part>,
}

impl Drop for Job {
    fn drop(&mut self) {
        QUEUED.fetch_sub(self.tiled.len() as u64, Relaxed);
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
        let keys = [b'1', b'2', b'3'].map(|b| blake3::hash(&[b]));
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
            older.set_modified(SystemTime::UNIX_EPOCH).unwrap();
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
}
