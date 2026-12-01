//! Precompiled console pipeline creation (`0x1c8` graphics, `0x218` compute).
//!
//! Resolves each stage's native GFX10 program to its DXBC shader container by
//! the 24-byte `program_id` prefix, rebuilds the graphics state from metadata
//! and packet registers, and hands out the pipeline through `copy()` and
//! `hand_out_inner()` so it shares keys, book entries, early starts and warming
//! with stream pipelines.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use victory_game::{pipelines, sgd5, shaderpack};
use victory_shader::{Container, FourCC, HwStage, native_programs};

use super::host::GraphicsState;
use super::{Bytecode, Shader, copy, hand_out_inner, known, library};
use crate::object::{E_NOTIMPL, HRESULT, Iid, S_OK, This};

const MAX_BLOB_BYTES: usize = 4 << 20;
const MAX_SOURCE_FILE: u64 = 2 << 30;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Blob {
    pub(crate) ptr: *const u8,
    pub(crate) size: usize,
}

impl Blob {
    fn is_empty(self) -> bool {
        self.ptr.is_null() && self.size == 0
    }

    fn is_valid_nonempty(self, max_len: usize) -> bool {
        !self.ptr.is_null() && self.size > 0 && self.size <= max_len
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageBlobs {
    pub(crate) program: Blob,
    pub(crate) metadata: Blob,
}

/// Device method `0x1c8` (`f[57]`): precompiled graphics pipeline description.
/// Stage order matches [`shaderpack::STAGES`]: PS, VS, GS (also mesh), ES, HS, LS, fetch.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrecompiledGraphicsDesc {
    pub(crate) root: This,
    pub(crate) packet: Blob,
    pub(crate) metadata: Blob,
    pub(crate) stages: [StageBlobs; 7],
}
const _: () = assert!(size_of::<PrecompiledGraphicsDesc>() == 0x108);

/// Device method `0x218` (`f[67]`): precompiled compute pipeline description.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrecompiledComputeDesc {
    pub(crate) root: This,
    pub(crate) packet: Blob,
    pub(crate) metadata: Blob,
    pub(crate) stage: StageBlobs,
    pub(crate) extra: [*const c_void; 2],
    pub(crate) hash: u64,
}
const _: () = assert!(size_of::<PrecompiledComputeDesc>() == 0x60);

#[cfg(test)]
thread_local! {
    static ON_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with precompiled creation forced on or off for this thread.
#[cfg(test)]
fn with_precompiled_for_test<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ON_IN_TEST.with(|c| c.set(self.0));
        }
    }
    let prev = ON_IN_TEST.with(|c| c.replace(Some(enabled)));
    let _reset = Reset(prev);
    f()
}

/// Whether device methods `0x1c8` and `0x218` resolve a serialized pipeline.
/// They do. A test can turn that off for its thread.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(enabled) = ON_IN_TEST.with(|c| c.get()) {
        return enabled;
    }
    true
}

static TITLE_EXE: OnceLock<PathBuf> = OnceLock::new();

/// Records the running title executable path so the lazy program index can
/// scan containers embedded in it even when it sits outside `VICTORY_GAME_DIR`.
pub fn use_title_executable(path: PathBuf) {
    let _ = TITLE_EXE.set(path);
}

#[derive(Default)]
pub(crate) struct ProgramIndex {
    map: HashMap<[u8; 24], (HwStage, Arc<[u8]>)>,
}

impl ProgramIndex {
    fn get(&self, id: &[u8; 24]) -> Option<(HwStage, &Arc<[u8]>)> {
        self.map.get(id).map(|(s, c)| (*s, c))
    }

    fn build() -> Self {
        let started = Instant::now();
        let known_dir = library::folder();
        let sources = discover_source_files();
        let index = Self::from_sources(known_dir, &sources);
        tracing::info!(
            programs = index.map.len(),
            sources = sources.len(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "precompiled shader index ready"
        );
        index
    }

    fn from_sources(known_dir: Option<&Path>, source_files: &[PathBuf]) -> Self {
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(8);
        let mut map: HashMap<[u8; 24], (HwStage, Arc<[u8]>)> = HashMap::new();
        let mut seen_hashes: HashSet<[u8; 32]> = HashSet::new();

        // Cheaper source first: `known-shaders.bin` already holds unpacked DXBC
        // containers keyed by BLAKE3 hash.
        if let Some(dir) = known_dir {
            let mut entries = Vec::new();
            match known::read_shaders(dir, |hash, bytes| {
                seen_hashes.insert(hash);
                entries.push(bytes);
            }) {
                Ok(()) if !entries.is_empty() => {
                    index_containers(&entries, threads, &mut map);
                }
                Ok(()) => {}
                Err(error) => {
                    tracing::warn!(%error, "cannot read known-shaders.bin for precompiled index");
                }
            }
        }

        for path in source_files {
            let Ok(meta) = std::fs::metadata(path) else {
                continue;
            };
            if !meta.is_file() || meta.len() > MAX_SOURCE_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(path) else {
                continue;
            };
            index_archive_bytes(&data, &seen_hashes, threads, &mut map);
        }

        ProgramIndex { map }
    }
}

fn global_index() -> &'static ProgramIndex {
    static INDEX: OnceLock<ProgramIndex> = OnceLock::new();
    INDEX.get_or_init(ProgramIndex::build)
}

/// Extracts `(program_id, HwStage)` pairs from a DXBC container, matching
/// `apps/victory/src/prebuild.rs::program_ids`.
fn program_ids(bytes: &[u8]) -> Vec<([u8; 24], HwStage)> {
    let Ok(c) = Container::parse(bytes) else {
        return Vec::new();
    };
    let Some(part) = c.part(FourCC::DXIL) else {
        return Vec::new();
    };
    native_programs(part.data)
        .map(|programs| {
            programs
                .iter()
                .filter_map(|p| Some((shaderpack::program_id(&p.code)?, p.stage)))
                .collect()
        })
        .unwrap_or_default()
}

fn index_containers(
    containers: &[Vec<u8>],
    threads: usize,
    out: &mut HashMap<[u8; 24], (HwStage, Arc<[u8]>)>,
) {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Mutex<Vec<([u8; 24], HwStage, Arc<[u8]>)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.min(containers.len()).max(1) {
            s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(bytes) = containers.get(i) else {
                        break;
                    };
                    let ids = program_ids(bytes);
                    if !ids.is_empty() {
                        let shared: Arc<[u8]> = Arc::from(bytes.as_slice());
                        for (id, stage) in ids {
                            local.push((id, stage, Arc::clone(&shared)));
                        }
                    }
                }
                if !local.is_empty() {
                    results.lock().unwrap_or_else(|e| e.into_inner()).extend(local);
                }
            });
        }
    });
    for (id, stage, container) in results.into_inner().unwrap_or_else(|e| e.into_inner()) {
        out.entry(id).or_insert((stage, container));
    }
}

enum RawOrPacked<'a> {
    Raw(&'a [u8]),
    Packed(sgd5::Record<'a>),
}

fn index_archive_bytes(
    data: &[u8],
    seen_hashes: &HashSet<[u8; 32]>,
    threads: usize,
    out: &mut HashMap<[u8; 24], (HwStage, Arc<[u8]>)>,
) {
    let mut items: Vec<RawOrPacked<'_>> = Vec::new();
    if sgd5::is_sgd5(data) {
        items.extend(sgd5::records(data).into_iter().map(RawOrPacked::Packed));
    }
    for offset in memchr::memmem::find_iter(data, b"DXBC") {
        let slice = &data[offset..];
        if Container::parse(slice).is_ok()
            && let Some(size_bytes) = slice.get(0x18..0x1c)
        {
            let size = u32::from_le_bytes(size_bytes.try_into().unwrap()) as usize;
            if let Some(exact) = slice.get(..size) {
                items.push(RawOrPacked::Raw(exact));
            }
        }
    }
    if items.is_empty() {
        return;
    }

    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Mutex<Vec<([u8; 24], HwStage, Arc<[u8]>)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.min(items.len()).max(1) {
            s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(i) else {
                        break;
                    };
                    let owned;
                    let bytes: &[u8] = match item {
                        RawOrPacked::Raw(b) => b,
                        RawOrPacked::Packed(r) => {
                            let Some(unpacked) = r.unpack() else {
                                continue;
                            };
                            owned = unpacked;
                            &owned
                        }
                    };
                    let hash = *blake3::hash(bytes).as_bytes();
                    if seen_hashes.contains(&hash) {
                        continue;
                    }
                    let ids = program_ids(bytes);
                    if !ids.is_empty() {
                        let shared: Arc<[u8]> = Arc::from(bytes);
                        for (id, stage) in ids {
                            local.push((id, stage, Arc::clone(&shared)));
                        }
                    }
                }
                if !local.is_empty() {
                    results.lock().unwrap_or_else(|e| e.into_inner()).extend(local);
                }
            });
        }
    });
    for (id, stage, container) in results.into_inner().unwrap_or_else(|e| e.into_inner()) {
        out.entry(id).or_insert((stage, container));
    }
}

fn discover_source_files() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push_dir = |d: PathBuf| {
        if !dirs.contains(&d) {
            dirs.push(d);
        }
    };
    if let Some(v) = std::env::var_os("VICTORY_GAME_DIR").filter(|v| !v.is_empty()) {
        push_dir(PathBuf::from(v));
    }
    if let Ok(cfg) = victory_core::Config::load()
        && let Some(dir) = cfg.game_dir
    {
        push_dir(dir);
    }
    if let Some(v) = std::env::var_os("VICTORY_TITLE_DIR").filter(|v| !v.is_empty()) {
        push_dir(PathBuf::from(v));
    }
    if let Some(exe) = TITLE_EXE.get()
        && let Some(parent) = exe.parent()
    {
        push_dir(parent.to_path_buf());
    }

    let mut files: Vec<PathBuf> = Vec::new();
    let mut push_file = |p: PathBuf| {
        if p.is_file() && !files.contains(&p) {
            files.push(p);
        }
    };
    for dir in &dirs {
        push_file(dir.join("shaders.rpf"));
    }
    if let Some(exe) = TITLE_EXE.get() {
        push_file(exe.clone());
    } else {
        for dir in &dirs {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file()
                        && path
                            .extension()
                            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
                        && !path
                            .file_name()
                            .is_some_and(|n| n.eq_ignore_ascii_case("victory.exe"))
                    {
                        push_file(path);
                    }
                }
            }
        }
    }
    files
}

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FailWhy {
    BadDesc = 0,
    BadBlob = 1,
    UnsupportedStage = 2,
    NoProgramId = 3,
    ShaderNotFound = 4,
    InvalidMetadata = 5,
    InvalidPacket = 6,
    DepthState = 7,
    BlendState = 8,
    RasterizerState = 9,
    HandOut = 10,
}

impl FailWhy {
    const COUNT: usize = 11;
    const ALL: [(FailWhy, &'static str); Self::COUNT] = [
        (FailWhy::BadDesc, "bad_desc"),
        (FailWhy::BadBlob, "bad_blob"),
        (FailWhy::UnsupportedStage, "unsupported_stage"),
        (FailWhy::NoProgramId, "no_program_id"),
        (FailWhy::ShaderNotFound, "shader_not_found"),
        (FailWhy::InvalidMetadata, "invalid_metadata"),
        (FailWhy::InvalidPacket, "invalid_packet"),
        (FailWhy::DepthState, "depth_state"),
        (FailWhy::BlendState, "blend_state"),
        (FailWhy::RasterizerState, "rasterizer_state"),
        (FailWhy::HandOut, "hand_out"),
    ];
}

struct SlotStats {
    calls: AtomicU64,
    resolved: AtomicU64,
    failed: AtomicU64,
    already_known: AtomicU64,
    reasons: [AtomicU64; FailWhy::COUNT],
}

impl SlotStats {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            resolved: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            already_known: AtomicU64::new(0),
            reasons: [const { AtomicU64::new(0) }; FailWhy::COUNT],
        }
    }

    fn record_ok(&self, new_to_book: bool) {
        self.resolved.fetch_add(1, Ordering::Relaxed);
        if !new_to_book {
            self.already_known.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_fail(&self, why: FailWhy) {
        self.failed.fetch_add(1, Ordering::Relaxed);
        self.reasons[why as usize].fetch_add(1, Ordering::Relaxed);
    }

    fn format_reasons(&self) -> String {
        let mut parts = Vec::new();
        for (why, label) in FailWhy::ALL {
            let n = self.reasons[why as usize].load(Ordering::Relaxed);
            if n > 0 {
                parts.push(format!("{label}={n}"));
            }
        }
        if parts.is_empty() {
            "none".to_owned()
        } else {
            parts.join(" ")
        }
    }
}

static STATS: [SlotStats; 2] = [SlotStats::new(), SlotStats::new()];
static TOTAL_CALLS: AtomicU64 = AtomicU64::new(0);
static LAST_LOGGED: AtomicU64 = AtomicU64::new(0);

fn note_call(slot_idx: usize, result: Result<bool, FailWhy>) {
    let stats = &STATS[slot_idx];
    stats.calls.fetch_add(1, Ordering::Relaxed);
    match result {
        Ok(new_to_book) => stats.record_ok(new_to_book),
        Err(why) => stats.record_fail(why),
    }
    let total = TOTAL_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if total.is_multiple_of(1000) {
        LAST_LOGGED.store(total, Ordering::Relaxed);
        emit_stats(total);
    }
}

pub(crate) fn log_summary() {
    if !on() {
        return;
    }
    let total = TOTAL_CALLS.load(Ordering::Relaxed);
    if total > 0 && LAST_LOGGED.swap(total, Ordering::Relaxed) != total {
        emit_stats(total);
    }
}

fn emit_stats(total: u64) {
    let gfx = &STATS[0];
    let cmp = &STATS[1];
    tracing::info!(
        total,
        gfx_calls = gfx.calls.load(Ordering::Relaxed),
        gfx_resolved = gfx.resolved.load(Ordering::Relaxed),
        gfx_failed = gfx.failed.load(Ordering::Relaxed),
        gfx_already_known = gfx.already_known.load(Ordering::Relaxed),
        gfx_fail_reasons = %gfx.format_reasons(),
        cmp_calls = cmp.calls.load(Ordering::Relaxed),
        cmp_resolved = cmp.resolved.load(Ordering::Relaxed),
        cmp_failed = cmp.failed.load(Ordering::Relaxed),
        cmp_already_known = cmp.already_known.load(Ordering::Relaxed),
        cmp_fail_reasons = %cmp.format_reasons(),
        "precompiled pipeline creation stats"
    );
}

fn read_struct<T: Copy>(ptr: *const T) -> Option<T> {
    if ptr.is_null() {
        return None;
    }
    let mut buf = std::mem::MaybeUninit::<T>::uninit();
    // SAFETY: `buf` is `size_of::<T>()` writable bytes; `read_into` initializes
    // every byte when it returns true.
    let dst = unsafe {
        std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), size_of::<T>())
    };
    if crate::host::read_into(ptr.cast(), dst) {
        // SAFETY: initialized by `read_into`.
        Some(unsafe { buf.assume_init() })
    } else {
        None
    }
}

fn read_blob(blob: Blob, max_len: usize) -> Option<Vec<u8>> {
    if !blob.is_valid_nonempty(max_len) {
        return None;
    }
    let mut buf = vec![0u8; blob.size];
    crate::host::read_into(blob.ptr, &mut buf).then_some(buf)
}

fn fail_out(out: *mut This) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    E_NOTIMPL
}

fn resolve_program<'a>(
    index: &'a ProgramIndex,
    blob: Blob,
) -> Result<(HwStage, &'a Arc<[u8]>), FailWhy> {
    let bytes = read_blob(blob, MAX_BLOB_BYTES).ok_or(FailWhy::BadBlob)?;
    let id = shaderpack::program_id(&bytes).ok_or(FailWhy::NoProgramId)?;
    index.get(&id).ok_or(FailWhy::ShaderNotFound)
}

fn rebuild_graphics_state(packet: &[u8], metadata: &[u8]) -> Result<GraphicsState, FailWhy> {
    let g = shaderpack::Graphics {
        key: 0,
        shader_hash: 0,
        pipeline_hash: 0,
        depth_stencil_hash: 0,
        rasterizer_hash: 0,
        blend_hash: 0,
        packet,
        metadata,
        stages: [None; 7],
    };
    let formats = g.target_formats().ok_or(FailWhy::InvalidMetadata)?;
    let (depth_format, _rt_count, topology) =
        g.depth_targets_topology().ok_or(FailWhy::InvalidMetadata)?;
    let (sample_mask, count, quality) = g.samples().ok_or(FailWhy::InvalidMetadata)?;
    let inputs = g.input_layout().ok_or(FailWhy::InvalidMetadata)?;

    let regs = pipelines::registers(packet).ok_or(FailWhy::InvalidPacket)?;

    let mut depth_compact = None;
    pipelines::depth_from_registers(&regs, |b| {
        if depth_compact.is_none() {
            depth_compact = Some(b);
        }
    });
    let depth_compact = depth_compact.ok_or(FailWhy::DepthState)?;
    let depth_bytes = pipelines::depth_stencil_desc(&depth_compact);

    let needs_independent = (1..8).any(|i| {
        formats[i] != 0
            && (regs[6 + i] != regs[6] || ((regs[5] >> (4 * i)) & 15) != (regs[5] & 15))
    });
    let want_independent = u8::from(needs_independent);
    let mut blend_compact = None;
    pipelines::blend_from_registers(&regs, &formats, |b| {
        if blend_compact.is_none() && b[1] == want_independent {
            blend_compact = Some(b);
        }
    });
    let blend_compact = blend_compact.ok_or(FailWhy::BlendState)?;
    let blend_bytes = pipelines::blend_desc(&blend_compact);

    let raster_compact =
        pipelines::rasterizer_from_registers(packet).ok_or(FailWhy::RasterizerState)?;
    let raster_bytes = pipelines::rasterizer_desc(&raster_compact);

    GraphicsState::from_precompiled(
        &blend_bytes,
        &raster_bytes,
        &depth_bytes,
        sample_mask,
        (count, quality),
        topology,
        formats,
        depth_format,
        &inputs,
    )
    .ok_or(FailWhy::InvalidMetadata)
}

fn create_graphics_with(
    index: &ProgramIndex,
    desc: *const PrecompiledGraphicsDesc,
    iid: *const Iid,
    out: *mut This,
) -> (HRESULT, Result<bool, FailWhy>) {
    let Some(d) = read_struct(desc) else {
        return (fail_out(out), Err(FailWhy::BadDesc));
    };
    let res = (|| -> Result<(Vec<Arc<Shader>>, GraphicsState), FailWhy> {
        let packet = read_blob(d.packet, MAX_BLOB_BYTES).ok_or(FailWhy::BadBlob)?;
        let metadata = read_blob(d.metadata, MAX_BLOB_BYTES).ok_or(FailWhy::BadBlob)?;
        if d.stages[3..].iter().any(|s| !s.program.is_empty()) {
            return Err(FailWhy::UnsupportedStage);
        }
        let [ps, vs, gs, ..] = d.stages;
        let (first_stage, first_dxbc) = match (!vs.program.is_empty(), !gs.program.is_empty()) {
            (true, false) => {
                let (st, dxbc) = resolve_program(index, vs.program)?;
                if st != HwStage::Vs {
                    return Err(FailWhy::UnsupportedStage);
                }
                ("vertex", dxbc)
            }
            (false, true) => {
                let (st, dxbc) = resolve_program(index, gs.program)?;
                if st != HwStage::Ms {
                    return Err(FailWhy::UnsupportedStage);
                }
                ("mesh", dxbc)
            }
            (true, true) | (false, false) => return Err(FailWhy::UnsupportedStage),
        };
        let pixel_dxbc = if !ps.program.is_empty() {
            let (st, dxbc) = resolve_program(index, ps.program)?;
            if st != HwStage::Ps {
                return Err(FailWhy::UnsupportedStage);
            }
            Some(dxbc)
        } else {
            None
        };

        let graphics = rebuild_graphics_state(&packet, &metadata)?;
        let mut shaders = Vec::with_capacity(2);
        let first_shader = copy(
            first_stage,
            &Bytecode {
                code: first_dxbc.as_ptr(),
                size: first_dxbc.len(),
            },
        )
        .ok_or(FailWhy::ShaderNotFound)?;
        shaders.push(first_shader);
        if let Some(ps_dxbc) = pixel_dxbc {
            let ps_shader = copy(
                "pixel",
                &Bytecode {
                    code: ps_dxbc.as_ptr(),
                    size: ps_dxbc.len(),
                },
            )
            .ok_or(FailWhy::ShaderNotFound)?;
            shaders.push(ps_shader);
        }
        Ok((shaders, graphics))
    })();

    let (shaders, graphics) = match res {
        Ok(ok) => ok,
        Err(why) => return (fail_out(out), Err(why)),
    };
    let (hr, new) = hand_out_inner(shaders, Some(Box::new(graphics)), iid, out);
    if hr == S_OK {
        (hr, Ok(new))
    } else {
        (hr, Err(FailWhy::HandOut))
    }
}

fn create_compute_with(
    index: &ProgramIndex,
    desc: *const PrecompiledComputeDesc,
    iid: *const Iid,
    out: *mut This,
) -> (HRESULT, Result<bool, FailWhy>) {
    let Some(d) = read_struct(desc) else {
        return (fail_out(out), Err(FailWhy::BadDesc));
    };
    if d.stage.program.is_empty() {
        return (fail_out(out), Err(FailWhy::BadBlob));
    }
    let (stage, dxbc) = match resolve_program(index, d.stage.program) {
        Ok(found) => found,
        Err(why) => return (fail_out(out), Err(why)),
    };
    if stage != HwStage::Cs {
        return (fail_out(out), Err(FailWhy::UnsupportedStage));
    }
    let Some(shader) = copy(
        "compute",
        &Bytecode {
            code: dxbc.as_ptr(),
            size: dxbc.len(),
        },
    ) else {
        return (fail_out(out), Err(FailWhy::ShaderNotFound));
    };
    let (hr, new) = hand_out_inner(vec![shader], None, iid, out);
    if hr == S_OK {
        (hr, Ok(new))
    } else {
        (hr, Err(FailWhy::HandOut))
    }
}

/// Device method `0x1c8` (`f[57]`): precompiled graphics pipeline creation.
pub(crate) extern "system" fn create_graphics_precompiled(
    this: This,
    desc: *const PrecompiledGraphicsDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !on() {
        return crate::device::unknown_pipeline::<0x1c8>(this, desc.cast(), iid, out);
    }
    let (hr, res) = create_graphics_with(global_index(), desc, iid, out);
    note_call(0, res);
    hr
}

/// Device method `0x218` (`f[67]`): precompiled compute pipeline creation.
pub(crate) extern "system" fn create_compute_precompiled(
    this: This,
    desc: *const PrecompiledComputeDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !on() {
        return crate::device::unknown_pipeline::<0x218>(this, desc.cast(), iid, out);
    }
    let (hr, res) = create_compute_with(global_index(), desc, iid, out);
    note_call(1, res);
    hr
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, release};
    use crate::pipeline::{PIPELINE_IIDS, pipeline};

    fn words_to_bytes(words: &[u64]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(words.len() * 8);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    fn parse_compute_words(words: &[u64; 12]) -> PrecompiledComputeDesc {
        let bytes = words_to_bytes(words);
        // SAFETY: `bytes` has exact `size_of::<PrecompiledComputeDesc>()` bytes.
        unsafe { bytes.as_ptr().cast::<PrecompiledComputeDesc>().read_unaligned() }
    }

    fn parse_graphics_prefix(words: &[u64; 16]) -> PrecompiledGraphicsDesc {
        let mut bytes = words_to_bytes(words);
        bytes.resize(size_of::<PrecompiledGraphicsDesc>(), 0);
        // SAFETY: `bytes` has exact `size_of::<PrecompiledGraphicsDesc>()` bytes.
        unsafe { bytes.as_ptr().cast::<PrecompiledGraphicsDesc>().read_unaligned() }
    }

    /// Minimal `DXBC` container holding one `DXIL` part with an `XDAT` -> `XBCH` -> `FSSM`
    /// native program whose first 24 bytes are two `v_nop` (`0xD580`) hash instructions.
    fn make_dxbc(stage: HwStage, id_words: (u32, u32)) -> (Vec<u8>, Vec<u8>) {
        let mut code = Vec::new();
        for h in [id_words.0, id_words.1] {
            for w in [0xD580_0000 | (h & 0xFFFF), 0x03FF_0000, h] {
                code.extend_from_slice(&w.to_le_bytes());
            }
        }
        code.extend_from_slice(&0xBF81_0000u32.to_le_bytes()); // s_endpgm
        code.resize(code.len().next_multiple_of(0x40), 0);

        // FSSM payload: slot table (0x68 bytes) + record + stage data + code.
        const SLOT_TABLE_END: usize = 0x68;
        const RECORD_SIZE: usize = 0x54;
        let slot_off = match stage {
            HwStage::Ls => 0x08,
            HwStage::Hs => 0x10,
            HwStage::Es => 0x18,
            HwStage::Gs => 0x20,
            HwStage::Vs => 0x28,
            HwStage::Ps => 0x30,
            HwStage::Ms => 0x48,
            HwStage::Cs => 0x60,
        };
        let stage_data_len = match stage {
            HwStage::Ps => 0x14c + 8 * (4 + 10 * 10 * 4),
            HwStage::Vs => 0x18c,
            HwStage::Ms => 0x45c,
            HwStage::Cs => 0x34,
            _ => 0x200,
        };
        let mut payload = 6u64.to_le_bytes().to_vec();
        payload.resize(SLOT_TABLE_END, 0);
        for off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
            payload[off..off + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
        }
        let record_off = payload.len() as u64;
        payload[slot_off..slot_off + 8].copy_from_slice(&record_off.to_le_bytes());
        let code_off = record_off + RECORD_SIZE as u64 + stage_data_len as u64;
        payload.extend_from_slice(&code_off.to_le_bytes());
        payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
        payload.resize(record_off as usize + RECORD_SIZE + stage_data_len, 0);
        payload.extend_from_slice(&code);

        let mut fssm = b"FSSM".to_vec();
        fssm.extend_from_slice(&0x101u32.to_le_bytes());
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&payload);

        let mut compressed = vec![0u8; zlib_rs::compress_bound(fssm.len())];
        let (stream, rc) = zlib_rs::compress_slice(
            &mut compressed,
            &fssm,
            zlib_rs::DeflateConfig::new(6),
        );
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);

        let mut xbch = b"XBCH".to_vec();
        xbch.extend_from_slice(&3u32.to_le_bytes());
        xbch.extend_from_slice(&(stream.len() as u64).to_le_bytes());
        xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
        xbch.extend_from_slice(stream);

        let mut dxil = vec![0u8; 0x18];
        dxil.extend_from_slice(b"XDAT");
        dxil.extend_from_slice(&1u32.to_le_bytes());
        dxil.extend_from_slice(&0x24u32.to_le_bytes());
        let blob_off = dxil.len() + 12;
        dxil.extend_from_slice(&0x0du32.to_le_bytes());
        dxil.extend_from_slice(&(blob_off as u32).to_le_bytes());
        dxil.extend_from_slice(&(xbch.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&xbch);

        let part_off = 0x24u32;
        let total_size = part_off as usize + 8 + dxil.len();
        let mut dxbc = b"DXBC".to_vec();
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u16.to_le_bytes());
        dxbc.extend_from_slice(&0u16.to_le_bytes());
        dxbc.extend_from_slice(&(total_size as u32).to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&part_off.to_le_bytes());
        dxbc.extend_from_slice(b"DXIL");
        dxbc.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
        dxbc.extend_from_slice(&dxil);
        (dxbc, code)
    }

    fn make_packet(vs_packet: bool, independent_blend: bool) -> Vec<u8> {
        let len = if vs_packet { 0x184 } else { 0x200 };
        let mut pkt = vec![0u8; len];
        let put = |p: &mut [u8], o: usize, v: u32| p[o..o + 4].copy_from_slice(&v.to_le_bytes());
        put(&mut pkt, 4, if vs_packet { 4 } else { 6 });
        let base = if vs_packet { 0x74 } else { 0xc8 };
        // Rasterizer: solid, cull back, CCW, depth clip on.
        put(&mut pkt, base + 0x28, 0x8_0000);
        put(&mut pkt, base + 0x2c, 0x0020_1a42);
        // Depth: depth test on (LESS = 4 -> hw 3, write = 1).
        put(&mut pkt, base + 0x44, 0x36);
        // Target mask: target 0 writes RGBA (0xF); target 1 writes RG (0x3) if independent.
        put(&mut pkt, base + 0x58, if independent_blend { 0x3F } else { 0x0F });
        // Blend 0: src_alpha (4), inv_src_alpha (5), add (0), enabled (bit 30).
        put(&mut pkt, base + 0x5c, (1 << 30) | 4 | (5 << 8));
        pkt
    }

    fn make_metadata(with_inputs: bool) -> Vec<u8> {
        let mut m = vec![0u8; 0x4c];
        m[0x10..0x18].copy_from_slice(&[28, if with_inputs { 10 } else { 0 }, 0, 0, 0, 0, 0, 0]);
        m[0x1c..0x20].copy_from_slice(&u32::MAX.to_le_bytes());
        m[0x24..0x27].copy_from_slice(&[40, if with_inputs { 2 } else { 1 }, 3]);
        m[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes());
        let mut layout = Vec::new();
        if with_inputs {
            layout.extend_from_slice(&1u32.to_le_bytes());
            layout.extend_from_slice(&9u32.to_le_bytes());
            layout.extend_from_slice(b"POSITION\0");
            for w in [0u32, 6, 0, 0, 0, 0] {
                layout.extend_from_slice(&w.to_le_bytes());
            }
        } else {
            layout.extend_from_slice(&0u32.to_le_bytes());
        }
        m[0x38..0x3c].copy_from_slice(&(layout.len() as u32).to_le_bytes());
        m.extend(layout);
        m
    }

    #[test]
    fn resolves_by_default_and_the_off_path_still_refuses() {
        assert!(on());
        with_precompiled_for_test(false, || {
            assert!(!on());
            let mut out = 0x1234usize as This;
            assert_eq!(
                create_graphics_precompiled(
                    std::ptr::null(),
                    std::ptr::null(),
                    &PIPELINE_IIDS[0],
                    &mut out
                ),
                E_NOTIMPL
            );
            assert!(out.is_null());

            out = 0x5678usize as This;
            assert_eq!(
                create_compute_precompiled(
                    std::ptr::null(),
                    std::ptr::null(),
                    &PIPELINE_IIDS[0],
                    &mut out
                ),
                E_NOTIMPL
            );
            assert!(out.is_null());
        });
        assert!(on());
    }

    /// Logged 0x218 words from `gioca.err` / `load-pipex.md` (calls=1, 2, 3, 2048).
    #[test]
    fn parses_logged_compute_descriptions_from_gioca_err() {
        let cases = [
            // calls=1
            (
                [
                    0x27e46d5f170, 0xd04d4a6e0, 0x1c, 0xd04d4a6fc, 0x14, 0xd49420000, 0x180,
                    0xd04d4a710, 0x118, 0xd074d26e0, 0xd074a1de0, 0xd7e7b1a22f0c3802,
                ],
                0x180usize,
                0x118usize,
                0xd7e7b1a22f0c3802u64,
            ),
            // calls=2
            (
                [
                    0x27e46d5f170, 0xd04d4a6e0, 0x1c, 0xd04d4a828, 0x14, 0xd49420200, 0x200,
                    0xd04d4a83c, 0x158, 0xd074b7880, 0xd074cf7c0, 0x1a7e4b685297a20b,
                ],
                0x200,
                0x158,
                0x1a7e4b685297a20b,
            ),
            // calls=3
            (
                [
                    0x27e46d5f170, 0xd04d4a6e0, 0x1c, 0xd04d4a994, 0x14, 0xd49420400, 0x240,
                    0xd04d4a9a8, 0x198, 0xd03fb4820, 0xd074b03a0, 0x497efa3b2ff9e8a8,
                ],
                0x240,
                0x198,
                0x497efa3b2ff9e8a8,
            ),
            // calls=2048
            (
                [
                    0x27e74053750, 0xd04f711b4, 0x1c, 0xd05449468, 0x14, 0xd4e1cfb00, 0x1f9c0,
                    0xd0544947c, 0x1798, 0xd074c7e80, 0xd074c7d60, 0xc6a0f3729124f10a,
                ],
                0x1f9c0,
                0x1798,
                0xc6a0f3729124f10a,
            ),
        ];
        for (words, prog_size, meta_size, hash) in cases {
            let d = parse_compute_words(&words);
            assert!(!d.root.is_null());
            assert_eq!(d.packet.size, 0x1c);
            assert_eq!(d.metadata.size, 0x14);
            assert_eq!(d.stage.program.size, prog_size);
            assert_eq!(d.stage.program.ptr as usize & 0xff, 0);
            assert_eq!(d.stage.program.size % 0x40, 0);
            assert_eq!(d.stage.metadata.size, meta_size);
            assert_eq!(d.metadata.ptr as usize + 0x14, d.stage.metadata.ptr as usize);
            assert_eq!(d.hash, hash);
        }
    }

    /// Logged 0x1c8 words from `gioca.err` / `load-pipex.md` (calls=1, 3, 16384).
    #[test]
    fn parses_logged_graphics_descriptions_from_gioca_err() {
        // calls=1: PS + VS
        let c1 = parse_graphics_prefix(&[
            0x27e46bb72a0, 0xd04d4e614, 0x184, 0xd04d4e798, 0xbc, 0xd49427300, 0x200, 0xd04d4e854,
            0xd0, 0xd49427500, 0x200, 0xd04d4e924, 0xb0, 0, 0, 0,
        ]);
        assert_eq!(c1.packet.ptr as usize + c1.packet.size, c1.metadata.ptr as usize);
        assert_eq!((c1.packet.size, c1.metadata.size), (0x184, 0xbc));
        assert_eq!((c1.stages[0].program.size, c1.stages[0].metadata.size), (0x200, 0xd0));
        assert_eq!((c1.stages[1].program.size, c1.stages[1].metadata.size), (0x200, 0xb0));
        assert!(c1.stages[2].program.is_empty());

        // calls=3: VS only (PS zero)
        let c3 = parse_graphics_prefix(&[
            0x27e46bb6fa0, 0xd057be87c, 0x17c, 0xd057be9f8, 0xbc, 0, 0, 0, 0, 0xd4fddfa00, 0x140,
            0xd057beab4, 0x30, 0, 0, 0,
        ]);
        assert_eq!(c3.packet.ptr as usize + c3.packet.size, c3.metadata.ptr as usize);
        assert!(c3.stages[0].program.is_empty());
        assert_eq!((c3.stages[1].program.size, c3.stages[1].metadata.size), (0x140, 0x30));
        assert_eq!(c3.stages[1].program.ptr as usize & 0xff, 0);

        // calls=16384: PS + MS (VS zero, GS slot carries MS)
        let c16384 = parse_graphics_prefix(&[
            0x27ea893e930, 0xd066a37e0, 0x200, 0xd066a39e0, 0x50, 0xd55a40500, 0x4a40, 0xd065e8c24,
            0x5b0, 0, 0, 0, 0, 0xd55a45000, 0xd80, 0xd065e91d4,
        ]);
        assert_eq!(c16384.packet.ptr as usize + c16384.packet.size, c16384.metadata.ptr as usize);
        assert_eq!((c16384.packet.size, c16384.metadata.size), (0x200, 0x50));
        assert_eq!(c16384.stages[0].program.size, 0x4a40);
        assert!(c16384.stages[1].program.is_empty());
        assert_eq!(c16384.stages[2].program.size, 0xd80);
        assert_eq!(
            c16384.stages[0].metadata.ptr as usize + c16384.stages[0].metadata.size,
            c16384.stages[2].metadata.ptr as usize
        );
    }

    #[test]
    fn builds_index_and_resolves_compute_and_graphics_pipelines() {
        let (vs_dxbc, vs_code) = make_dxbc(HwStage::Vs, (0x1111, 0x2222));
        let (ps_dxbc, ps_code) = make_dxbc(HwStage::Ps, (0x3333, 0x4444));
        let (ms_dxbc, ms_code) = make_dxbc(HwStage::Ms, (0x5555, 0x6666));
        let (cs_dxbc, cs_code) = make_dxbc(HwStage::Cs, (0x7777, 0x8888));

        // Seed known-shaders.bin with PS + CS, and a raw archive file with VS + MS.
        let tmp = tempfile::tempdir().unwrap();
        let mut known_shaders = Vec::new();
        for (stage_id, bytes) in [(1u8, &ps_dxbc), (5u8, &cs_dxbc)] {
            known_shaders.push(stage_id);
            known_shaders.extend_from_slice(blake3::hash(bytes).as_bytes());
            known_shaders.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            known_shaders.extend_from_slice(bytes);
        }
        std::fs::write(tmp.path().join("known-shaders.bin"), &known_shaders).unwrap();

        let archive_path = tmp.path().join("archive.bin");
        let mut archive = vec![0u8; 64];
        archive.extend_from_slice(&vs_dxbc);
        archive.extend_from_slice(b"PADDING");
        archive.extend_from_slice(&ms_dxbc);
        std::fs::write(&archive_path, &archive).unwrap();

        let index = ProgramIndex::from_sources(Some(tmp.path()), &[archive_path]);
        assert_eq!(index.map.len(), 4);

        // Compute pipeline (0x218)
        let pkt_c = [0u8; 0x1c];
        let meta_c = [0u8; 0x14];
        let c_desc = PrecompiledComputeDesc {
            root: std::ptr::null(),
            packet: Blob {
                ptr: pkt_c.as_ptr(),
                size: pkt_c.len(),
            },
            metadata: Blob {
                ptr: meta_c.as_ptr(),
                size: meta_c.len(),
            },
            stage: StageBlobs {
                program: Blob {
                    ptr: cs_code.as_ptr(),
                    size: cs_code.len(),
                },
                metadata: Blob::default(),
            },
            extra: [std::ptr::null(); 2],
            hash: 0x1234,
        };
        let mut p_cmp = std::ptr::null();
        let (hr, _) = create_compute_with(&index, &c_desc, &PIPELINE_IIDS[0], &mut p_cmp);
        assert_eq!(hr, S_OK);
        assert!(!p_cmp.is_null());
        assert_eq!(pipeline(p_cmp).shaders[0].stage, "compute");
        release(p_cmp);

        // Graphics pipeline (0x1c8): VS + PS with independent blend and input layout.
        let pkt_g = make_packet(true, true);
        let meta_g = make_metadata(true);
        let mut stages = [StageBlobs::default(); 7];
        stages[0].program = Blob {
            ptr: ps_code.as_ptr(),
            size: ps_code.len(),
        };
        stages[1].program = Blob {
            ptr: vs_code.as_ptr(),
            size: vs_code.len(),
        };
        let g_desc = PrecompiledGraphicsDesc {
            root: std::ptr::null(),
            packet: Blob {
                ptr: pkt_g.as_ptr(),
                size: pkt_g.len(),
            },
            metadata: Blob {
                ptr: meta_g.as_ptr(),
                size: meta_g.len(),
            },
            stages,
        };
        let mut p_gfx = std::ptr::null();
        let (hr, _) = create_graphics_with(&index, &g_desc, &PIPELINE_IIDS[0], &mut p_gfx);
        assert_eq!(hr, S_OK);
        let p = pipeline(p_gfx);
        let stage_names: Vec<_> = p.shaders.iter().map(|s| s.stage).collect();
        assert_eq!(stage_names, ["vertex", "pixel"]);
        let gs = p.host.graphics.as_deref().unwrap();
        assert_eq!(gs.targets.NumRenderTargets, 2);
        assert_eq!((gs.targets.RTFormats[0].0, gs.targets.RTFormats[1].0), (28, 10));
        assert_eq!(gs.depth_format.0, 40);
        assert_eq!(gs.topology.0, 3);
        assert_eq!(gs.inputs.len(), 1);
        assert!(gs.blend.IndependentBlendEnable.as_bool());
        assert_eq!(gs.blend.RenderTarget[1].RenderTargetWriteMask, 3);
        release(p_gfx);

        // Graphics pipeline (0x1c8): MS + PS (VS empty, GS carries MS).
        let pkt_m = make_packet(false, false);
        let meta_m = make_metadata(false);
        let mut m_stages = [StageBlobs::default(); 7];
        m_stages[0].program = Blob {
            ptr: ps_code.as_ptr(),
            size: ps_code.len(),
        };
        m_stages[2].program = Blob {
            ptr: ms_code.as_ptr(),
            size: ms_code.len(),
        };
        let m_desc = PrecompiledGraphicsDesc {
            root: std::ptr::null(),
            packet: Blob {
                ptr: pkt_m.as_ptr(),
                size: pkt_m.len(),
            },
            metadata: Blob {
                ptr: meta_m.as_ptr(),
                size: meta_m.len(),
            },
            stages: m_stages,
        };
        let mut p_mesh = std::ptr::null();
        let (hr, _) = create_graphics_with(&index, &m_desc, &PIPELINE_IIDS[0], &mut p_mesh);
        assert_eq!(hr, S_OK);
        let stage_names: Vec<_> = pipeline(p_mesh).shaders.iter().map(|s| s.stage).collect();
        assert_eq!(stage_names, ["mesh", "pixel"]);
        release(p_mesh);

        // Failure cases: missing program id, unknown shader, extra stages, bad packet.
        let non_nop = [0xBF81_0000u32; 8];
        let mut bad_c = c_desc;
        bad_c.stage.program = Blob {
            ptr: non_nop.as_ptr().cast(),
            size: size_of_val(&non_nop),
        };
        let mut out = 0x1usize as This;
        let (hr, res) = create_compute_with(&index, &bad_c, &PIPELINE_IIDS[0], &mut out);
        assert_eq!((hr, res), (E_NOTIMPL, Err(FailWhy::NoProgramId)));
        assert!(out.is_null());

        let (unknown_id_dxbc, unknown_code) = make_dxbc(HwStage::Cs, (0x9999, 0xAAAA));
        let _ = unknown_id_dxbc;
        bad_c.stage.program = Blob {
            ptr: unknown_code.as_ptr(),
            size: unknown_code.len(),
        };
        let (hr, res) = create_compute_with(&index, &bad_c, &PIPELINE_IIDS[0], &mut out);
        assert_eq!((hr, res), (E_NOTIMPL, Err(FailWhy::ShaderNotFound)));

        let mut extra_stage = g_desc;
        extra_stage.stages[6].program = Blob {
            ptr: vs_code.as_ptr(),
            size: vs_code.len(),
        };
        let (hr, res) = create_graphics_with(&index, &extra_stage, &PIPELINE_IIDS[0], &mut out);
        assert_eq!((hr, res), (E_NOTIMPL, Err(FailWhy::UnsupportedStage)));
    }

    #[test]
    fn precompiled_matches_stream_pipeline_key_and_book_entry() {
        let (vs_dxbc, vs_code) = make_dxbc(HwStage::Vs, (0x1234, 0x5678));
        let (ps_dxbc, ps_code) = make_dxbc(HwStage::Ps, (0x9abc, 0xdef0));
        let tmp = tempfile::tempdir().unwrap();
        let archive_path = tmp.path().join("archive.bin");
        let mut archive = Vec::new();
        archive.extend_from_slice(&vs_dxbc);
        archive.extend_from_slice(&ps_dxbc);
        std::fs::write(&archive_path, &archive).unwrap();
        let index = ProgramIndex::from_sources(None, &[archive_path]);

        let pkt = make_packet(true, true);
        let meta = make_metadata(true);
        let g = shaderpack::Graphics {
            key: 0,
            shader_hash: 0,
            pipeline_hash: 0,
            depth_stencil_hash: 1,
            rasterizer_hash: 2,
            blend_hash: 3,
            packet: &pkt,
            metadata: &meta,
            stages: [None; 7],
        };
        let mut named = pipelines::Named::default();
        let mut depth = [0u8; pipelines::DEPTH];
        depth[..14].copy_from_slice(&[1, 1, 4, 0, 0xFF, 0xFF, 1, 1, 1, 8, 1, 1, 1, 8]);
        depth[22..].copy_from_slice(&[1, 1]);
        named.depth.insert(1, depth);
        named.raster.insert(2, [3, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0]);
        let mut blend = [0u8; pipelines::BLEND];
        blend[1] = 1;
        blend[4..12].copy_from_slice(&[1, 5, 6, 1, 5, 6, 1, 15]);
        blend[12..20].copy_from_slice(&[0, 2, 1, 1, 2, 1, 1, 3]);
        for i in 2..8 {
            blend[4 + 8 * i..12 + 8 * i].copy_from_slice(&[0, 2, 1, 1, 2, 1, 1, 0]);
        }
        named.blend.insert(3, blend);

        let stream = pipelines::stream(&g, &named, &vs_dxbc, false, Some(&ps_dxbc)).unwrap();
        let stream_desc = crate::pipeline::StreamDesc {
            size: stream.bytes().len(),
            stream: stream.bytes().as_ptr(),
        };
        let mut p_stream = std::ptr::null();
        assert_eq!(
            crate::pipeline::create_stream(std::ptr::null(), &stream_desc, &PIPELINE_IIDS[0], &mut p_stream),
            S_OK
        );

        let mut stages = [StageBlobs::default(); 7];
        stages[0].program = Blob {
            ptr: ps_code.as_ptr(),
            size: ps_code.len(),
        };
        stages[1].program = Blob {
            ptr: vs_code.as_ptr(),
            size: vs_code.len(),
        };
        let g_desc = PrecompiledGraphicsDesc {
            root: std::ptr::null(),
            packet: Blob {
                ptr: pkt.as_ptr(),
                size: pkt.len(),
            },
            metadata: Blob {
                ptr: meta.as_ptr(),
                size: meta.len(),
            },
            stages,
        };
        let mut p_pre = std::ptr::null();
        let (hr, _) = create_graphics_with(&index, &g_desc, &PIPELINE_IIDS[0], &mut p_pre);
        assert_eq!(hr, S_OK);

        let s_pipe = pipeline(p_stream);
        let p_pipe = pipeline(p_pre);
        assert_eq!(p_pipe.host.key, s_pipe.host.key);
        assert_eq!(
            p_pipe.host.graphics.as_deref().unwrap().describe(),
            s_pipe.host.graphics.as_deref().unwrap().describe()
        );
        release(p_stream);
        release(p_pre);
    }
}
