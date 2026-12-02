//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! that translated it. Entries go through `victory-pipeline`'s
//! content-addressed cache, which writes them atomically; an entry that does
//! not read back is translated again.
//!
//! With `VICTORY_SHADER_STORE=1` (off by default): entries use `VSH2` and are
//! keyed by [`victory_shader::TRANSLATOR_VERSION`], the entry format
//! [`FORMAT`], host facts, and output-affecting settings rather than the
//! translator's source hash. Rebuilds that leave `TRANSLATOR_VERSION`
//! unchanged reuse every cached translation. Each `VSH2` entry also records
//! [`victory_shader::SOURCE_HASH`]; `VICTORY_SHADER_FRESH=1` re-translates
//! entries from earlier builds of the same version in place and counts how
//! many changed.
//!
//! With `VICTORY_SHADER_STORE` unset or `0` (default): entries use `VSH1` and
//! are keyed by `victory_shader::emit::translation_fingerprint()` (including
//! the translator source hash) and `shader_cache.rs`.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode_body` and `decode_body` too, and [`FORMAT`]
//! bumped.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

/// The encoding version of `VSH2` entries, part of the versioned store key.
const FORMAT: u32 = 2;

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Hits on `VSH2` entries an earlier build of the translator made (served as
/// they are, or when refreshing translated again); of those translated again,
/// how many came out different.
static STALE: AtomicU64 = AtomicU64::new(0);
static REFRESHED: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);

/// Whether the versioned shader store is active (`VICTORY_SHADER_STORE=1`,
/// off by default).
pub fn store_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_STORE").is_some_and(|v| v == "1"))
}

/// Whether runs and pre-builds re-translate `VSH2` entries from an earlier
/// translator build of the same version (`VICTORY_SHADER_FRESH=1`).
pub(crate) fn refresh_in_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_FRESH").is_some_and(|v| v == "1"))
}

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Since the start: `VSH2` entries of an earlier build of the translator met,
/// those re-translated, and those that came out different.
pub fn stale_counts() -> (u64, u64, u64) {
    (
        STALE.load(Ordering::Relaxed),
        REFRESHED.load(Ordering::Relaxed),
        CHANGED.load(Ordering::Relaxed),
    )
}

/// What identifies the translation, besides the container:
/// - With `VICTORY_SHADER_STORE=1`: [`FORMAT`] and
///   `victory_shader::emit::versioned_translation_fingerprint()` (keyed by
///   `TRANSLATOR_VERSION`, host facts, and output-affecting settings).
/// - Otherwise (default): `translation_fingerprint()` (source hash + switches)
///   and `shader_cache.rs`.
///
/// `VICTORY_SHADER_CACHE_KEY=exe` additionally includes the executable's hash.
fn build() -> [u8; 32] {
    static WARNED: std::sync::Once = std::sync::Once::new();
    let limit = victory_shader::emit::loop_limit();
    if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
        WARNED.call_once(|| tracing::warn!(limit, "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"));
    }
    static EXE: OnceLock<Option<[u8; 32]>> = OnceLock::new();
    let exe = EXE.get_or_init(|| {
        if std::env::var_os("VICTORY_SHADER_CACHE_KEY").is_some_and(|v| v == "exe") {
            match std::env::current_exe().and_then(std::fs::read) {
                Ok(bytes) => Some(*blake3::hash(&bytes).as_bytes()),
                Err(e) => {
                    tracing::warn!(error = %e, "cannot read our executable; keying on the translator");
                    None
                }
            }
        } else {
            None
        }
    });
    let mut h = blake3::Hasher::new();
    if store_enabled() {
        h.update(b"victory shader store v2\0");
        if let Some(exe) = exe {
            h.update(exe);
        }
        h.update(&FORMAT.to_le_bytes());
        h.update(&victory_shader::emit::versioned_translation_fingerprint());
    } else {
        h.update(b"victory shader cache key 2\0");
        if let Some(exe) = exe {
            h.update(exe);
        }
        h.update(&victory_shader::emit::translation_fingerprint());
        h.update(include_bytes!("shader_cache.rs"));
    }
    *h.finalize().as_bytes()
}

/// Hex encoding of the current translation key ([`build`]), used to key
/// `prebuilt-pipelines.txt`.
pub fn translation_key_hex() -> String {
    blake3::Hash::from_bytes(build()).to_hex().to_string()
}

/// The offline warm-up (`victory translate --warm`): `container` is
/// translated into the cache unless it is there already. `Ok(true)`: it
/// was translated now. Needs [`use_shader_cache`] and the same host facts
/// the run will have.
pub fn warm(container: &[u8]) -> Result<bool, String> {
    let cache = CACHE.get().ok_or("no shader cache")?;
    let ran = AtomicBool::new(false);
    let translate = |c: &[u8]| {
        ran.store(true, Ordering::Relaxed);
        victory_shader::emit::translate(c).map_err(|e| e.to_string())
    };
    cached_for(
        cache,
        &build(),
        store_enabled(),
        victory_shader::SOURCE_HASH,
        container,
        translate,
        refresh_in_runs(),
    )
    .map(|_| ran.load(Ordering::Relaxed))
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| victory_shader::emit::translate(c).map_err(|e| e.to_string());
    match CACHE.get() {
        Some(cache) => cached_for(
            cache,
            &build(),
            store_enabled(),
            victory_shader::SOURCE_HASH,
            container,
            translate,
            refresh_in_runs(),
        ),
        None => translate(container),
    }
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<'a, F> {
    translate: F,
    versioned: bool,
    source: &'a str,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<'_, F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        Ok(if self.versioned {
            encode_v2(&shader, self.source)
        } else {
            encode_v1(&shader)
        })
    }
}

fn cached_for(
    cache: &Cache,
    build: &[u8; 32],
    versioned: bool,
    source: &str,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        versioned,
        source,
        ran: AtomicBool::new(false),
    };
    let mut old: Option<HostShader> = None;
    for _ in 0..3 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        let decoded = std::fs::read(&path).ok().and_then(|b| {
            if versioned {
                decode_v2(&b).map(|(s, made_by)| (s, Some(made_by)))
            } else {
                decode_v1(&b).map(|s| (s, None))
            }
        });
        if let Some((shader, made_by)) = decoded {
            let ran = converter.ran.load(Ordering::Relaxed);
            if !ran
                && let Some(made_by) = made_by
                && made_by != source.as_bytes()
            {
                STALE.fetch_add(1, Ordering::Relaxed);
                if refresh && old.is_none() {
                    tracing::debug!(path = %path.display(), "shader cache entry of an earlier translator; translating again");
                    old = Some(shader);
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::info!("shader translations of an earlier build of the translator (same version) are served; set VICTORY_SHADER_FRESH=1 to translate them again");
                }
            }
            if let Some(old) = old.take() {
                REFRESHED.fetch_add(1, Ordering::Relaxed);
                if old != shader {
                    CHANGED.fetch_add(1, Ordering::Relaxed);
                }
            }
            let (counter, what) = if ran {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC_V1: &[u8; 4] = b"VSH1";
const MAGIC_V2: &[u8; 4] = b"VSH2";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

fn encode_v1(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC_V1.to_vec();
    encode_body(&mut out, s);
    out
}

fn encode_v2(s: &HostShader, source: &str) -> Vec<u8> {
    let mut out = MAGIC_V2.to_vec();
    out.extend((source.len() as u32).to_le_bytes());
    out.extend(source.as_bytes());
    encode_body(&mut out, s);
    out
}

/// Little-endian words and length-prefixed lists.
fn encode_body(out: &mut Vec<u8>, s: &HostShader) {
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(out, stage);
    word(out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(out, v);
        }
    }
    word(out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(out, v);
        }
    }
    word(out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(out, v);
        }
    }
    for slots in [
        &s.root_cbvs,
        &s.root_srvs,
        &s.root_uavs,
        &s.written_root_uavs,
    ] {
        word(out, slots.len() as u32);
        out.extend(slots);
    }
    word(out, u32::from(s.writes_guest_memory));
    word(out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(out, value);
        }
    }
    word(out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(out, u32::from(slot));
        word(out, dword);
    }
    if s.paged {
        out.extend_from_slice(b"PAGE");
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }
    fn word(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn list(&mut self) -> Option<Vec<u8>> {
        let n = self.word()? as usize;
        Some(self.take(n)?.to_vec())
    }
}

fn decode_v1(bytes: &[u8]) -> Option<HostShader> {
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC_V1 {
        return None;
    }
    decode_body(&mut r)
}

fn decode_v2(bytes: &[u8]) -> Option<(HostShader, Vec<u8>)> {
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC_V2 {
        return None;
    }
    let made_by = r.list()?;
    let shader = decode_body(&mut r)?;
    Some((shader, made_by))
}

fn decode_body(r: &mut Reader<'_>) -> Option<HostShader> {
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let written_root_uavs = r.list()?;
    let writes_guest_memory = r.word()? != 0;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let paged = r.0 == b"PAGE";
    (paged || r.0.is_empty()).then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        written_root_uavs,
        writes_guest_memory,
        paged,
        root_indexed_views,
        half_views,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            written_root_uavs: vec![1],
            writes_guest_memory: true,
            paged: false,
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            half_views: vec![(0, 8), (4, 0)],
        }
    }

    #[test]
    fn store_defaults_off() {
        if std::env::var_os("VICTORY_SHADER_STORE").is_none() {
            assert!(!store_enabled());
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        for (versioned, magic) in [(false, b"VSH1 broken".as_slice()), (true, b"VSH2 broken".as_slice())] {
            let dir = tempfile::tempdir().unwrap();
            let cache = Cache::open(dir.path()).unwrap();
            runs.store(0, Ordering::Relaxed);
            assert_eq!(cached_for(&cache, &build, versioned, "build a", container, translate, false), Ok(shader()));
            assert_eq!(cached_for(&cache, &build, versioned, "build a", container, translate, false), Ok(shader()));
            assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

            // Another build key translates again.
            assert_eq!(cached_for(&cache, &[8; 32], versioned, "build a", container, translate, false), Ok(shader()));
            assert_eq!(runs.load(Ordering::Relaxed), 2);

            // A damaged entry is a miss, translated and stored again.
            for e in walk(dir.path()) {
                std::fs::write(e, magic).unwrap();
            }
            assert_eq!(cached_for(&cache, &build, versioned, "build a", container, translate, false), Ok(shader()));
            assert_eq!(runs.load(Ordering::Relaxed), 3);
            assert_eq!(cached_for(&cache, &build, versioned, "build a", container, translate, false), Ok(shader()));
            assert_eq!(runs.load(Ordering::Relaxed), 3);
        }

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached_for(&cache, &build, true, "build a", b"other", fail, false).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let v1 = encode_v1(&shader());
        assert_eq!(decode_v1(&v1), Some(shader()));
        assert_eq!(decode_v1(&v1[..v1.len() - 1]), None);
        assert_eq!(decode_v1(&[v1.as_slice(), &[0]].concat()), None);
        assert_eq!(decode_v1(b"VSH0"), None);
        assert_eq!(decode_v2(&v1), None);

        let v2 = encode_v2(&shader(), "made by");
        assert_eq!(decode_v2(&v2), Some((shader(), b"made by".to_vec())));
        assert_eq!(decode_v2(&v2[..v2.len() - 1]), None);
        assert_eq!(decode_v2(&[v2.as_slice(), &[0]].concat()), None);
        assert_eq!(decode_v2(b"VSH0"), None);
        assert_eq!(decode_v1(&v2), None);
    }

    /// An entry an earlier build of the translator made under the same
    /// version: served as it is by default; when refreshing, translated again
    /// in place and a different result counted.
    #[test]
    fn entries_of_an_earlier_translator_are_served_or_refreshed() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [9u8; 32];
        let container = b"a container of an earlier build".as_slice();
        let runs = AtomicU64::new(0);
        let old = || {
            let mut s = shader();
            s.dxil = b"the old translation".to_vec();
            s
        };
        let first = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(old())
        };
        assert_eq!(cached_for(&cache, &build, true, "build a", container, first, false), Ok(old()));
        let now = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        let (stale, refreshed, changed) = stale_counts();
        // The next build, same version: the old translation, not re-translated.
        assert_eq!(cached_for(&cache, &build, true, "build b", container, now, false), Ok(old()));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        // Refreshing: translated again and kept.
        assert_eq!(cached_for(&cache, &build, true, "build b", container, now, true), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // Now the entry is this build's: served even when refreshing.
        assert_eq!(cached_for(&cache, &build, true, "build b", container, now, true), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        let (s, r, c) = stale_counts();
        assert!(s >= stale + 2 && r > refreshed && c > changed, "{s} {r} {c}");
    }
}
