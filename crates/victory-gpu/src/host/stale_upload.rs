use super::*;
use crate::shadow::{CardPatch, Shadow};
use std::{collections::BTreeMap, sync::{Arc, atomic::AtomicU64}};

pub(super) type Candidates = Vec<(Arc<Shadow>, Vec<(usize, usize)>)>;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_STALE_CARD_UPLOAD").is_some_and(|v| v == "1")
            && !late_exact()
            && stale_diff()
            && relay()
            && inflight_fetch()
            && crate::inplace::level() == 0
            && !crate::port::on()
            && !crate::port::buffers_on()
            && !crate::memory::ray_memory()
            && !crate::copyback::defer_enabled()
            && !crate::copyback::defer_pc_enabled()
            && !crate::copyback::probe_enabled()
    })
}

fn private_sources() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_STALE_CARD_PRIVATE_SOURCE").is_some_and(|v| v == "1"))
}

fn aliases_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_STALE_CARD_ALIASES").is_some_and(|v| v == "1"))
}

fn patch_budget() -> usize {
    static MORE: OnceLock<bool> = OnceLock::new();
    let base = if *MORE.get_or_init(|| std::env::var_os("VICTORY_STALE_CARD_MORE_PATCHES").is_some_and(|v| v == "1")) {
        16_384
    } else {
        4096
    };
    // A larger scan finds more runs: the budget grows with it.
    base * (scan_budget() / SCAN_BUDGET).max(1)
}

/// The bytes of stale ranges a batch compares and orders on the card before
/// it settles the flights instead (`VICTORY_STALE_SCAN_MB`, default 1).
/// kl165: 0.2-0.4 settles a frame for "scan budget exceeded", 11.5 ms of
/// waiting for the card a frame in all; comparing a few MB more takes a
/// millisecond or two.
const SCAN_BUDGET: usize = 1024 * 1024;

fn scan_budget() -> usize {
    static MB: OnceLock<usize> = OnceLock::new();
    *MB.get_or_init(|| scan_budget_from(std::env::var("VICTORY_STALE_SCAN_MB").ok().as_deref()))
}

fn scan_budget_from(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&mb| (1..=64).contains(&mb))
        .map_or(SCAN_BUDGET, |mb| mb * SCAN_BUDGET)
}

/// `VICTORY_STALE_REMAP_RETRY=1` (default off): the stale ranges' title
/// memory is held still range by range, not as one span from the lowest to
/// the highest (which reaches over gigabytes between copies, so that a
/// mapping change anywhere between them settled every flight), and a range
/// whose mapping is changing is tried again for up to [`REMAP_PATIENCE`]
/// before the flights are settled. kl165: "title memory remapping during
/// stale upload" 0.44 settles a frame.
fn remap_retry() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STALE_REMAP_RETRY").is_some_and(|v| v == "1"))
}

/// How long a range under a mapping change is tried again: a settle of the
/// flights takes 10 to 20 ms.
const REMAP_PATIENCE: std::time::Duration = std::time::Duration::from_millis(2);

/// The readings of `ranges` (merged where they touch) from `now`, each tried
/// again until [`REMAP_PATIENCE`] has passed; `None` if one could not be had.
fn read_ranges<R>(ranges: &[(usize, usize)], mut now: impl FnMut(usize, usize) -> Option<R>) -> Option<Vec<R>> {
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
    for (a, b) in sorted {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let started = std::time::Instant::now();
    let mut held = Vec::with_capacity(merged.len());
    for (a, b) in merged {
        loop {
            if let Some(reading) = now(a, b - a) {
                held.push(reading);
                break;
            }
            if started.elapsed() >= REMAP_PATIENCE {
                return None;
            }
            std::thread::yield_now();
        }
    }
    Some(held)
}

/// A private mapping that stays with the card plan until its fence completes.
struct Source(Option<(ID3D12Resource, usize, u64)>);

pub(super) fn green_fix() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GREEN_FIX").is_some_and(|v| v == "1"))
}

static STAGING_WAITS: AtomicU64 = AtomicU64::new(0);

impl Host {
    /// The private upload budget can leave a copy sourcing its upload from
    /// the mutable CPU reference. A later refresh of that copy must wait
    /// even if the earlier lists only read the card copy and declare no writes.
    /// Called under the submission lock, before stale scans and refreshes.
    pub(super) fn wait_for_staging_reads(&self, runs: &[&HostList]) {
        let mut target = 0;
        for list in runs {
            for step in &list.deferred().copies {
                if let Step::Refresh(shadow, _, len) = step && *len != 0 {
                    target = target.max(shadow.staging_read_fence());
                }
            }
        }
        // SAFETY: All these fence values were signalled by prior submissions
        // on the direct queue. A null event waits for the fence on this thread.
        unsafe {
            if target != 0 && self.fence.GetCompletedValue() < target {
                STAGING_WAITS.fetch_add(1, Ordering::Relaxed);
                if let Err(e) = self.fence.SetEventOnCompletion(target, HANDLE::default()) {
                    fail(format_args!("waiting for a shared card upload source failed ({e})"));
                }
            }
        }
    }
}

impl Source {
    fn new(host: &Host, size: usize) -> Option<Self> {
        let (buffer, mapped, cap, _) = host.take_upload_counted(size as u64)?;
        Some(Self(Some((buffer, mapped as usize, cap))))
    }

    fn new_card(host: &Host, size: usize) -> Option<Self> {
        let (buffer, mapped, cap, reused) = host.take_upload_counted(size as u64)?;
        if reused {
            crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::CardUploadReused, 1);
        } else {
            crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::CardBuffersMade, 1);
            crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::CardBuffersBytes, cap);
        }
        Some(Self(Some((buffer, mapped as usize, cap))))
    }

    fn bytes(&mut self, size: usize) -> &mut [u8] {
        let (_, mapped, cap) = self.0.as_ref().unwrap();
        assert!(size as u64 <= *cap);
        // SAFETY: the mapping is owned exclusively and has at least size bytes.
        unsafe { std::slice::from_raw_parts_mut(*mapped as *mut u8, size) }
    }

    fn buffer(&self) -> &ID3D12Resource {
        &self.0.as_ref().unwrap().0
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        if let Some((buffer, mapped, cap)) = self.0.take() {
            give_upload(buffer, mapped as *mut u8, cap);
        }
    }
}

pub(super) struct Upload {
    source: Source,
    patches: BTreeMap<u64, Vec<CardPatch>>,
}

impl Upload {
    pub(super) fn destinations(&self) -> impl Iterator<Item = &Arc<Shadow>> {
        self.patches.values().map(|patches| &patches[0].shadow)
    }

    pub(super) fn ranges(&self, shadow: &Shadow) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.patches.get(&shadow.id()).into_iter().flatten().map(|p| (p.from, p.to))
    }

    /// The ordinary refresh takes precedence where it has a newer range.
    /// SAFETY: the list is recording, and the plan holds all its buffers.
    pub(super) unsafe fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        shadow: &Shadow,
        ordinary: &[(usize, usize)],
    ) -> (u64, u64) {
        let Some(patches) = self.patches.get(&shadow.id()) else {
            return (0, 0);
        };
        let lean_merge = card_upload_lean();
        let buffer = self.source.buffer();
        let mut bytes = 0;
        let mut runs = 0;
        let mut pending: Option<(u64, u64, u64)> = None;
        for patch in patches {
            let mut from = patch.from;
            let first = ordinary.partition_point(|&(_, to)| to <= from);
            for &(lo, hi) in ordinary[first..].iter().take_while(|&&(lo, _)| lo < patch.to)
                .chain(std::iter::once(&(patch.to, patch.to)))
            {
                if from < lo {
                    let n = (lo - from) as u64;
                    let src = (patch.source + from - patch.from) as u64;
                    let dst = from as u64;
                    if lean_merge {
                        if let Some((pdst, psrc, pn)) = &mut pending
                            && *pdst + *pn == dst
                            && *psrc + *pn == src
                        {
                            *pn += n;
                        } else {
                            if let Some((pdst, psrc, pn)) = pending.take() {
                                // SAFETY: the offsets are within the recorded patches.
                                unsafe { list.CopyBufferRegion(&shadow.buffer, pdst, buffer, psrc, pn) };
                                bytes += pn;
                                runs += 1;
                            }
                            pending = Some((dst, src, n));
                        }
                    } else {
                        // SAFETY: the offsets are within the recorded patch.
                        unsafe { list.CopyBufferRegion(&shadow.buffer, dst, buffer, src, n) };
                        bytes += n;
                        runs += 1;
                    }
                }
                from = from.max(hi);
            }
        }
        if let Some((pdst, psrc, pn)) = pending {
            // SAFETY: the offsets are within the recorded patches.
            unsafe { list.CopyBufferRegion(&shadow.buffer, pdst, buffer, psrc, pn) };
            bytes += pn;
            runs += 1;
        }
        (bytes, runs)
    }
}

/// Keep ordinary uploads to watched GPU-writable copies independent of
/// their mutable CPU reference as well. Pack their ranges into one source.
pub(super) struct Ordinary {
    source: Source,
    offsets: Vec<(u64, usize)>,
}

impl Ordinary {
    pub(super) fn stage(host: &Host, dirty: &Candidates, declared: &Candidates, mark: u64) -> Option<Self> {
        const LIMIT: usize = 4 << 20;
        if !private_sources() {
            return None;
        }
        let started = std::time::Instant::now();
        let mut size = 0;
        let mut offsets: Vec<(u64, usize)> = Vec::new();
        let lean = crate::shadow::card_setup_lean();
        let rest = crate::host::prep_rest();
        if rest && !dirty.is_empty() {
            offsets.reserve(dirty.len());
        }
        for (shadow, ranges) in dirty {
            if ranges.is_empty() || shadow.unwatched() {
                continue;
            }
            let has_hashes = if lean {
                shadow.has_card_hashes_fast()
            } else {
                crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::CardSidesCalls, 1);
                shadow.has_card_hashes()
            };
            if !declared.iter().any(|(target, _)| Arc::ptr_eq(shadow, target)) && !has_hashes {
                continue;
            }
            let bytes = ranges.iter().map(|&(a, b)| b - a).sum::<usize>();
            if bytes > LIMIT - size {
                ORDINARY[2].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            offsets.push((shadow.id(), size));
            size += bytes;
        }
        if size == 0 {
            return None;
        }
        if !rest {
            crate::record_timing::add_card_setup(crate::record_timing::CardSetupStat::CardAllocs, 1);
        }
        let Some(mut source) = Source::new_card(host, size) else {
            ORDINARY[3].fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let bytes = source.bytes(size);
        for (shadow, ranges) in dirty {
            let id = shadow.id();
            if let Some(&(_, offset)) = offsets.iter().find(|&&(k, _)| k == id) {
                shadow.snapshot_card_upload(ranges, mark, &mut bytes[offset..]);
            }
        }
        ORDINARY[0].fetch_add(size as u64, Ordering::Relaxed);
        ORDINARY[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(Self { source, offsets })
    }

    pub(super) fn source(&self, shadow: &Shadow) -> Option<(&ID3D12Resource, u64)> {
        let id = shadow.id();
        self.offsets
            .iter()
            .find(|&&(k, _)| k == id)
            .map(|&(_, offset)| (self.source.buffer(), offset as u64))
    }
}

struct Span {
    buffer: Option<(u64, u64)>,
    range: (usize, usize),
}

impl std::fmt::Debug for Span {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some((id, len)) = self.buffer {
            write!(f, "#{id} ({:.2} MiB) ", len as f64 / (1 << 20) as f64)?;
        }
        write!(f, "{:#x}..{:#x}", self.range.0, self.range.1)
    }
}

#[derive(Debug)]
pub(crate) struct Refusal {
    why: &'static str,
    candidate: Option<Span>,
    dependency: Option<Span>,
    send: Option<u64>,
    wait_all: bool,
}

impl Refusal {
    pub(crate) fn for_range(why: &'static str, shadow: &Shadow, range: (usize, usize)) -> Self {
        Self { candidate: Some(Span { buffer: Some((shadow.id(), shadow.len)), range }), ..why.into() }
    }

    pub(crate) fn dependency(mut self, shadow: Option<&Shadow>, range: (usize, usize)) -> Self {
        self.dependency = Some(Span { buffer: shadow.map(|s| (s.id(), s.len)), range });
        self
    }

    pub(crate) fn send(mut self, mark: u64) -> Self {
        self.send = Some(mark);
        self
    }

    fn settle_all(mut self) -> Self {
        self.wait_all = true;
        self
    }

    pub(super) fn needs_full_settle(&self) -> bool {
        self.wait_all
    }
}

impl From<&'static str> for Refusal {
    fn from(why: &'static str) -> Self {
        Self { why, candidate: None, dependency: None, send: None, wait_all: false }
    }
}

fn overlaps((a, b): (usize, usize), (c, d): (usize, usize)) -> bool {
    a < b && c < d && a < d && c < b
}

struct Alias<'a> {
    shadow: &'a Shadow,
    source: (usize, usize),
    view: (usize, usize),
}

impl Alias<'_> {
    fn refusal(&self, why: &'static str) -> Refusal {
        Refusal::for_range(why, self.shadow, self.source).dependency(None, self.view)
    }
}

fn aliases(candidates: &Candidates, allow: bool) -> Result<Vec<Alias<'_>>, Refusal> {
    let mut aliases = Vec::new();
    let page = crate::watch::PAGE;
    for (shadow, ranges) in candidates {
        for &(from, to) in ranges {
            for p in from / page..to.div_ceil(page) {
                let base = p * page;
                for at in crate::inplace::pages_of(base).into_iter().filter(|&at| at != base) {
                    // Include the whole second view: a refresh or landing
                    // at that address may touch the rest of the page.
                    let alias = Alias { shadow, source: (from.max(base), to.min(base + page)), view: (at, at + page) };
                    if !allow {
                        return Err(alias.refusal("physical page alias"));
                    }
                    if aliases.len() == 256 {
                        return Err(alias.refusal("physical alias scan budget exceeded").settle_all());
                    }
                    aliases.push(alias);
                }
            }
        }
    }
    Ok(aliases)
}

type Access = (&'static str, (usize, usize), Option<(usize, usize)>);

fn alias_access(step: &Step) -> Option<Access> {
    let span = |at: usize, len: usize| (at, at.saturating_add(len));
    Some(match step {
        Step::Copy(dst, src, len) => ("current title copy through physical alias", span(*dst, *len), Some(span(*src, *len))),
        Step::Refresh(_, at, len) => ("current refresh through physical alias", span(*at, *len), None),
        Step::GpuWrite(_, at, len) => ("current GPU write through physical alias", span(*at, *len), None),
        Step::Fill(_, at, len, _) => ("current fill through physical alias", span(*at, *len), None),
        Step::Host(_, range) => ("current host read through physical alias", *range, None),
        Step::Texture(staging, _) => {
            let (at, len) = staging.memory();
            ("current texture refresh through physical alias", span(at, len), None)
        }
        Step::TextureCheck(history) => ("current texture check through physical alias", history.span(), None),
        Step::Run(_) => return None,
    })
}

fn current_alias_conflict(step: &Step, aliases: &[Alias<'_>]) -> Option<Refusal> {
    if aliases.is_empty() {
        return None;
    }
    let (why, range, source) = alias_access(step)?;
    aliases.iter()
        .find(|alias| overlaps(alias.view, range) || source.is_some_and(|range| overlaps(alias.view, range)))
        .map(|alias| alias.refusal(why))
}

/// A later submission may use an alias before the source writer has landed.
/// In that case the title's alias contains the CPU patch, but not yet the
/// producer's other bytes.
pub(super) fn pending_alias_use(runs: &[&HostList]) -> bool {
    if !aliases_on() {
        return false;
    }
    let page = crate::watch::PAGE;
    let sources = {
        let mut line = line();
        let Line { written, stale_alias_sources, .. } = &mut *line;
        stale_alias_sources.retain(|&base| touches(written, base, base + page));
        stale_alias_sources.iter().copied().collect::<Vec<_>>()
    };
    let mut views = Vec::new();
    for base in sources {
        views.extend(crate::inplace::pages_of(base).into_iter().filter(|&at| at != base)
            .map(|at| (at, at + page)));
    }
    if views.is_empty() {
        return false;
    }
    let blocked = runs.iter().any(|list| list.deferred().copies.iter().any(|step| {
        let Some((_, range, source)) = alias_access(step) else { return true };
        views.iter().any(|&view| overlaps(view, range) || source.is_some_and(|r| overlaps(view, r)))
    }));
    if blocked {
        ALIASED[2].fetch_add(1, Ordering::Relaxed);
    }
    blocked
}

fn conflict(
    candidates: &Candidates,
    runs: &[&HostList],
    own: Option<&card_steps::Taken>,
    aliases: &[Alias<'_>],
) -> Option<Refusal> {
    {
        let line = line();
        let writers = card_steps::writers(&line.line);
        for alias in aliases {
            if let Some(writer) = writers.iter().chain(&line.landing).find(|w| overlaps(w.range(), alias.view)) {
                return Some(alias.refusal("in-flight writer through physical alias")
                    .dependency(None, writer.range()).settle_all());
            }
            if line.settling && card_steps::stage() == 0 {
                return Some(alias.refusal("physical alias landing untracked").settle_all());
            }
        }
        for (shadow, ranges) in candidates {
            for &range in ranges {
                if let Some(blocker) = writers.iter().chain(&line.landing)
                    .find_map(|w| w.stale_upload_conflict(shadow, range))
                {
                    return Some(blocker);
                }
            }
        }
    }
    for (shadow, ranges) in candidates {
        for &(from, to) in ranges {
            let range = (from, to);
            if let Some((target, dst)) = own.and_then(|own| own.stale_upload_mirror(range)) {
                return Some(Refusal::for_range("current forwarded mirror", shadow, range).dependency(Some(target), dst));
            }
        }
    }
    for alias in aliases {
        if let Some((target, dst)) = own.and_then(|own| own.stale_upload_mirror(alias.view)) {
            return Some(alias.refusal("current forwarded mirror through physical alias").dependency(Some(target), dst));
        }
    }
    for list in runs {
        for (i, step) in list.deferred().copies.iter().enumerate() {
            if let Some(refusal) = current_alias_conflict(step, aliases) {
                return Some(refusal);
            }
            let (why, other, dependency) = match step {
                Step::Run(_) => {
                    let (shadow, ranges) = &candidates[0];
                    return Some(Refusal::for_range("current title callback", shadow, ranges[0]));
                }
                Step::Copy(dst, _, len) if own.is_none_or(|own| !own.takes(list, i)) => {
                    ("current CPU copy", None, (*dst, *dst + *len))
                }
                Step::Refresh(shadow, at, len) => ("current refresh through another copy", Some(shadow), (*at, *at + *len)),
                Step::GpuWrite(shadow, at, len) => ("current GPU write through another copy", Some(shadow), (*at, *at + *len)),
                _ => continue,
            };
            for (shadow, ranges) in candidates {
                if other.is_some_and(|other| Arc::ptr_eq(other, shadow)) {
                    continue;
                }
                if let Some(&range) = ranges.iter().find(|&&r| overlaps(r, dependency)) {
                    return Some(Refusal::for_range(why, shadow, range).dependency(other.map(Arc::as_ref), dependency));
                }
            }
        }
    }
    None
}

static STAGED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
static ALIASED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
static ORDINARY: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
static FALLBACK: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());
static TRACED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn fallback(refusal: Refusal) {
    *FALLBACK.lock().unwrap_or_else(|e| e.into_inner()).entry(refusal.why).or_default() += 1;
    static TRACE: OnceLock<bool> = OnceLock::new();
    if *TRACE.get_or_init(|| std::env::var_os("VICTORY_STALE_CARD_UPLOAD_TRACE").is_some_and(|v| v == "1"))
        && TRACED.fetch_add(1, Ordering::Relaxed) < 16
    {
        tracing::info!(reason = refusal.why, candidate = ?refusal.candidate, dependency = ?refusal.dependency,
            send = ?refusal.send, "stale VRAM upload waited");
    }
}

pub(super) fn stage(
    host: &Host,
    candidates: &Candidates,
    runs: &[&HostList],
    own: Option<&card_steps::Taken>,
) -> Result<Option<Upload>, Refusal> {
    if candidates.is_empty() {
        return Err("watch or card-step baseline unavailable".into());
    }
    if let Some((shadow, ranges)) = candidates.iter().find(|(shadow, _)| !shadow.carded()) {
        return Err(Refusal::for_range("shared host copy", shadow, ranges[0]));
    }
    let size: usize = candidates.iter().flat_map(|(_, r)| r).map(|&(a, b)| b - a).sum();
    if size > scan_budget() {
        return Err("scan budget exceeded".into());
    }
    // Keep the source mappings stable while consulting the view census and
    // taking CPU bytes from them. A mapping change in progress can settle.
    let _mapping = if aliases_on() && remap_retry() {
        let ranges: Vec<(usize, usize)> = candidates.iter().flat_map(|(_, ranges)| ranges.iter().copied()).collect();
        Some(read_ranges(&ranges, crate::watch::title_memory_reading_now)
            .ok_or_else(|| Refusal::from("title memory remapping during stale upload").settle_all())?)
    } else if aliases_on() {
        let ranges = || candidates.iter().flat_map(|(_, ranges)| ranges.iter());
        let from = ranges().map(|&(from, _)| from).min().unwrap();
        let to = ranges().map(|&(_, to)| to).max().unwrap();
        Some(vec![crate::watch::title_memory_reading_now(from, to - from)
            .ok_or_else(|| Refusal::from("title memory remapping during stale upload").settle_all())?])
    } else {
        None
    };
    let aliases = aliases(candidates, aliases_on())?;
    if let Some(refusal) = conflict(candidates, runs, own, &aliases) {
        return Err(refusal);
    }
    if CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
        return Err("VRAM sync unavailable".into());
    }
    let mut source = Source::new(host, size).ok_or("upload allocation failed")?;
    let patches = crate::shadow::stage_card_patches_for(
        candidates,
        source.bytes(size),
        private_sources(),
        patch_budget(),
        prep_stale_parallel(),
    )?;
    let mut upload = Upload { source, patches: BTreeMap::new() };
    let bytes: usize = patches.iter().map(|p| p.to - p.from).sum();
    STAGED[0].fetch_add(1, Ordering::Relaxed);
    STAGED[1].fetch_add(patches.len() as u64, Ordering::Relaxed);
    STAGED[2].fetch_add(bytes as u64, Ordering::Relaxed);
    if !aliases.is_empty() && bytes != 0 {
        let page = crate::watch::PAGE;
        line().stale_alias_sources.extend(aliases.iter().map(|alias| alias.source.0 / page * page));
        ALIASED[0].fetch_add(1, Ordering::Relaxed);
        ALIASED[1].fetch_add(aliases.len() as u64, Ordering::Relaxed);
    }
    for patch in patches {
        upload.patches.entry(patch.shadow.id()).or_default().push(patch);
    }
    Ok((!upload.patches.is_empty()).then_some(upload))
}

pub(super) fn log(frames: f64) {
    if green_fix() {
        let waits = STAGING_WAITS.load(Ordering::Relaxed);
        tracing::info!(waits, "submissions held for earlier shared card uploads since the start (VICTORY_GREEN_FIX=1)");
    }
    if !on() {
        return;
    }
    let [batches, runs, bytes] = STAGED.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
    let reasons = std::mem::take(&mut *FALLBACK.lock().unwrap_or_else(|e| e.into_inner()));
    TRACED.store(0, Ordering::Relaxed);
    let waits = reasons.values().sum::<u64>() as f64 / frames;
    let reasons: Vec<_> = reasons.into_iter().map(|(why, n)| format!("{why} {:.2}", n as f64 / frames)).collect();
    tracing::info!(
        "stale VRAM writes ordered on the card per frame (VICTORY_STALE_CARD_UPLOAD=1): \
         {batches:.2} batches, {runs:.1} runs, {:.1} KB staged; {waits:.2} waits ({})",
        bytes / 1024.0,
        reasons.join(", "),
    );
    if aliases_on() {
        let [batches, views, waits] = ALIASED.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!("stale VRAM uploads with independent physical aliases per frame: {batches:.2} batches, +            {views:.2} views checked, {waits:.2} later submissions waited for the source");
    }
    if private_sources() {
        let [bytes, micros, capped, failed] = ORDINARY.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!("private sources for ordinary VRAM uploads per frame: {:.2} MiB, {:.2} ms CPU, \
            {capped:.2} copies exceeded the staging budget, {failed:.2} failed allocations",
            bytes / (1 << 20) as f64, micros / 1000.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::atomic::AtomicBool, time::{Duration, Instant}};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    #[test]
    fn stale_ranges_are_held_one_by_one_and_tried_again_briefly() {
        // Touching ranges merge; separate ones are read alone.
        let mut asked = Vec::new();
        let held = read_ranges(&[(0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x2800)], |at, len| {
            asked.push((at, len));
            Some(at)
        });
        assert_eq!(held, Some(vec![0x1000, 0x3000]));
        assert_eq!(asked, vec![(0x1000, 0x1800), (0x3000, 0x1000)]);
        // A range under a change that ends soon is had after all.
        let mut tries = 0;
        assert_eq!(read_ranges(&[(0, 16)], |_, _| { tries += 1; (tries > 3).then_some(()) }), Some(vec![()]));
        // One that stays under a change gives up.
        assert_eq!(read_ranges(&[(0, 16)], |_, _| None::<()>), None);
        assert!(!remap_retry());
    }

    #[test]
    fn the_scan_budget_defaults_to_one_megabyte_and_takes_whole_megabytes() {
        assert_eq!(scan_budget_from(None), SCAN_BUDGET);
        assert_eq!(scan_budget_from(Some("8")), 8 * SCAN_BUDGET);
        assert_eq!(scan_budget_from(Some(" 4 ")), 4 * SCAN_BUDGET);
        assert_eq!(scan_budget_from(Some("0")), SCAN_BUDGET);
        assert_eq!(scan_budget_from(Some("65")), SCAN_BUDGET);
        assert_eq!(scan_budget_from(Some("x")), SCAN_BUDGET);
    }

    #[test]
    #[ignore = "headless WARP test with relay, lean card staging and private sources enabled"]
    fn a_refresh_can_overwrite_an_earlier_shared_card_upload() {
        const LEN: usize = 5 << 20;
        const WRITE_WATCH: u32 = 0x20_0000;
        let host = host().expect("WARP device");
        assert!(host.is_software() && late() && relay() && private_sources() && crate::shadow::card_staging_lean());
        // SAFETY: private allocation kept through both submissions.
        let title = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
        assert!(!title.is_null());
        let at = title as u64;
        crate::shadow::register(1, at, LEN as u64);
        let shadow = crate::shadow::find(at, LEN as u64).unwrap();
        assert!(shadow.card_staging_needed().is_some());

        let execute = |list| host.execute_parts(vec![crate::list::Detached::ours(list)], vec![0], &[]);
        let init = host.new_list().unwrap();
        // Give this copy a permanent reference, as for a buffer previously
        // written by shaders. This submission is settled before the race.
        shadow.gpu_writes(&init, at, 4);
        init.close();
        execute(init);
        settle_now(WHY_SYNC);
        assert!(shadow.card_staging_needed().is_none());

        let (out, read) = host.shared_buffer(8).unwrap();
        let next = [0x52u8; 4];
        let reader = |offset, len, write| {
            let list = host.new_list().unwrap();
            if write {
                // A title buffer copy ordered after the first reader.
                // Submission preparation runs this step on the CPU.
                list.defer_copy(title, next.as_ptr(), next.len());
            }
            shadow.refresh(&list, at, len);
            // SAFETY: resources span both submissions and the offsets fit.
            unsafe { list.list.CopyBufferRegion(&out, offset, &shadow.buffer, 0, 4) };
            list.close();
            list
        };
        // SAFETY: all writes are inside the title allocation.
        unsafe { title.write_bytes(0x31, LEN) };
        let first = reader(0, LEN as u64, false);
        let second = reader(4, 4, true);
        // SAFETY: live queue and fence. Hold the first upload on the GPU
        // while the CPU tries to prepare the second read of the same copy.
        let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        unsafe { host.queue.Wait(&gate, 1).unwrap() };
        let capped = ORDINARY[2].load(Ordering::Relaxed);
        execute(first);

        let waits = STAGING_WAITS.load(Ordering::Relaxed);
        if green_fix() {
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let began = Instant::now();
                    while STAGING_WAITS.load(Ordering::Relaxed) == waits && began.elapsed() < Duration::from_secs(10) {
                        std::thread::yield_now();
                    }
                    // Release even on timeout so a regression cannot hang the test.
                    unsafe { gate.Signal(1).unwrap() };
                });
                execute(second);
            });
        } else {
            execute(second);
            unsafe { gate.Signal(1).unwrap() };
        }
        settle_now(WHY_SYNC);

        assert_eq!(ORDINARY[2].load(Ordering::Relaxed), capped + 1);
        // SAFETY: both readers finished, and the mapping holds eight bytes.
        let bytes = unsafe { std::slice::from_raw_parts(read, 8) };
        assert_eq!(&bytes[..4], &[if green_fix() { 0x31 } else { 0x52 }; 4]);
        assert_eq!(&bytes[4..], &[0x52; 4]);
        assert_eq!(STAGING_WAITS.load(Ordering::Relaxed), waits + u64::from(green_fix()));
        crate::shadow::unregister(1, at);
        assert_ne!(unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) }, 0);
    }

    #[test]
    #[ignore = "needs stale card uploads, relay and VRAM buffers in a process of its own"]
    fn stale_upload_orders_cpu_bytes_after_a_blocked_gpu_writer() {
        let host = host().expect("the stale upload test needs a D3D12 device");
        assert!(on() && late());
        for upload_in_flight in [false, true] {
            let title = allocate_title();
            run(host, title as usize, title as usize, upload_in_flight, 0);
            assert_ne!(unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) }, 0);
        }
    }

    #[test]
    #[ignore = "needs stale card uploads with aliases, relay and VRAM buffers"]
    fn stale_upload_orders_writes_through_an_independent_alias() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        let host = host().expect("the stale upload test needs a D3D12 device");
        assert!(aliases_on() && late());
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, PAGE as u32, std::ptr::null());
            assert!(!section.is_null());
            let first = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE);
            let second = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE);
            assert!(!first.Value.is_null() && !second.Value.is_null());
            crate::inplace::title_memory_section(section as usize, PAGE as u64, true);
            for view in [first, second] {
                crate::inplace::title_memory_view(view.Value as usize, PAGE, section as usize, 0);
            }
            let before = ALIASED[0].load(Ordering::Relaxed);
            run(host, first.Value as usize, second.Value as usize, false, 0);
            assert_eq!(ALIASED[0].load(Ordering::Relaxed) - before, 1);
            assert_eq!((second.Value.cast::<u8>().add(5)).read(), 0x83);
            assert_eq!((second.Value.cast::<u8>().add(6)).read(), 0x42);
            check_alias_writer(host, first.Value as usize, second.Value as usize);
            for view in [first, second] {
                crate::watch::title_memory_remapped(view.Value as usize, PAGE);
                assert_ne!(UnmapViewOfFile(view), 0);
            }
            assert_ne!(CloseHandle(section), 0);
        }
    }

    fn check_alias_writer(host: &Host, first: usize, second: usize) {
        crate::shadow::register(1, first as u64, PAGE as u64);
        crate::shadow::register(2, second as u64, PAGE as u64);
        let first_copy = crate::shadow::find(first as u64, PAGE as u64).unwrap();
        let second_copy = crate::shadow::find(second as u64, PAGE as u64).unwrap();
        let candidates = vec![(first_copy, vec![(first + 4, first + 8)])];
        let aliases = aliases(&candidates, true).unwrap();
        let producer = host.new_list().unwrap();
        second_copy.refresh(&producer, second as u64, PAGE as u64);
        second_copy.gpu_writes(&producer, second as u64, PAGE as u64);
        producer.close();

        let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        unsafe { host.queue.Wait(&gate, 1).unwrap() };
        host.execute_parts(vec![crate::list::Detached::ours(producer)], vec![0], &[]);
        let refusal = conflict(&candidates, &[], None, &aliases);
        unsafe { gate.Signal(1).unwrap() };
        settle_now(WHY_SYNC);
        crate::shadow::unregister(2, second as u64);
        crate::shadow::unregister(1, first as u64);
        let refusal = refusal.unwrap();
        assert!(refusal.needs_full_settle());
        assert_eq!(refusal.why, "in-flight writer through physical alias");
        assert_eq!(refusal.dependency.unwrap().range, (second, second + PAGE));
    }

    #[test]
    #[ignore = "needs stale card uploads with the larger patch budget, relay and VRAM buffers"]
    fn stale_upload_accepts_fragmented_byte_changes() {
        let host = host().expect("the stale upload test needs a D3D12 device");
        assert!(on() && late() && patch_budget() == 16_384);
        let title = allocate_title();
        run(host, title as usize, title as usize, false, 5000);
        assert_ne!(unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) }, 0);
    }

    const PAGE: usize = crate::watch::PAGE;

    fn allocate_title() -> *mut u8 {
        const WRITE_WATCH: u32 = 0x20_0000;
        let title = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
        assert!(!title.is_null());
        title
    }

    fn run(host: &Host, start: usize, edit: usize, upload_in_flight: bool, extra_runs: usize) {
        let title = start as *mut u8;
        let edit_title = edit as *mut u8;
        let at = start as u64;
        crate::shadow::register(1, at, PAGE as u64);
        let shadow = crate::shadow::find(at, PAGE as u64).unwrap();
        assert!(shadow.carded());
        let execute = |list| host.execute_parts(vec![crate::list::Detached::ours(list)], vec![0], &[]);

        let list = host.new_list().unwrap();
        list.deferred().copies.push(Step::Copy(start + 4, start + 32, 8));
        let candidates = vec![(shadow.clone(), vec![(start + 2, start + 7)])];
        let refusal = conflict(&candidates, &[&list], None, &[]).unwrap();
        assert_eq!(refusal.why, "current CPU copy");
        let candidate = refusal.candidate.unwrap();
        assert_eq!(candidate.buffer, Some((shadow.id(), shadow.len)));
        assert_eq!(candidate.range, (start + 2, start + 7));
        assert_eq!(refusal.dependency.unwrap().range, (start + 4, start + 12));
        if edit != start {
            assert!(matches!(aliases(&candidates, false), Err(why) if why.why == "physical page alias"));
            let aliases = aliases(&candidates, true).unwrap();
            assert_eq!(aliases.len(), 1);
            let list = host.new_list().unwrap();
            list.deferred().copies.push(Step::Host(Box::new(|| {}), (edit, edit + PAGE)));
            let refusal = conflict(&candidates, &[&list], None, &aliases).unwrap();
            assert_eq!(refusal.why, "current host read through physical alias");
            assert_eq!(refusal.dependency.unwrap().range, (edit, edit + PAGE));
            list.close();
        }
        list.close();

        let init = host.new_list().unwrap();
        unsafe { title.add(5).write(0x22) };
        shadow.refresh(&init, at, PAGE as u64);
        init.close();
        execute(init);
        settle_now(WHY_SYNC);

        let (upload, data) = host.upload_buffer(4).unwrap();
        let (out, read) = host.shared_buffer(PAGE as u64).unwrap();
        let producer = host.new_list().unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping([0x40, 0x41, 0x42, 0x43].as_ptr(), data, 4);
            if upload_in_flight {
                title.add(5).write(0x33);
            }
        }
        shadow.refresh(&producer, at, PAGE as u64);
        shadow.gpu_writes(&producer, at, PAGE as u64);
        // The producer must see its own upload before the consumer's
        // changes can reach the buffer. It then writes over the same byte
        // as the title and over another byte in the same dword.
        unsafe {
            producer.list.CopyBufferRegion(&out, 0, &shadow.buffer, 5, 1);
            producer.list.ResourceBarrier(&[transition(&shadow.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
            producer.list.CopyBufferRegion(&shadow.buffer, 4, &upload, 0, 4);
            producer.list.ResourceBarrier(&[transition(&shadow.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
        }
        producer.close();
        let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        unsafe { host.queue.Wait(&gate, 1).unwrap() };
        execute(producer);

        if edit != start {
            crate::watch::writing(edit, PAGE);
        }
        unsafe {
            edit_title.add(5).write(0x83);
            edit_title.add(9).write(0x9b);
            for i in 0..extra_runs {
                edit_title.add(128 + i * 2).write(0x7a);
            }
        }
        if extra_runs != 0 {
            let count = [(shadow.clone(), vec![(start, start + PAGE)])];
            let mut scratch = vec![0; PAGE];
            let refusal = crate::shadow::stage_card_patches(&count, &mut scratch, private_sources(), 4096).err().unwrap();
            assert_eq!(refusal.why, "patch budget exceeded");
        }
        let consumer = host.new_list().unwrap();
        shadow.refresh(&consumer, at, PAGE as u64);
        unsafe {
            consumer.list.CopyBufferRegion(&out, 16, &shadow.buffer, 0, 16);
            if extra_runs != 0 {
                consumer.list.CopyBufferRegion(&out, 128, &shadow.buffer, 128, (extra_runs * 2) as u64);
            }
        }
        consumer.close();

        let submitted = Arc::new(AtomicBool::new(false));
        let seen = submitted.clone();
        let count = STAGED[1].load(Ordering::Relaxed);
        let waits = || FALLBACK.lock().unwrap_or_else(|e| e.into_inner()).get("older shared-staging upload").copied().unwrap_or(0);
        let waited = waits();
        let should_wait = upload_in_flight && !private_sources();
        let repeated_patch = upload_in_flight && private_sources();
        let release = std::thread::spawn(move || {
            let started = Instant::now();
            let submitted_early = loop {
                if seen.load(Ordering::Acquire) {
                    break true;
                }
                if (should_wait && waits() > waited) || started.elapsed() >= Duration::from_secs(4) {
                    break false;
                }
                std::thread::sleep(Duration::from_millis(1));
            };
            unsafe { gate.Signal(1).unwrap() };
            submitted_early
        });
        execute(consumer);
        let followup = if edit == start {
            None
        } else {
            let list = host.new_list().unwrap();
            assert!(!pending_alias_use(&[&list]));
            list.deferred().copies.push(Step::Host(Box::new(|| {}), (edit + 6, edit + 7)));
            assert!(pending_alias_use(&[&list]));
            list.close();
            Some(list)
        };
        if repeated_patch {
            // Keep the first patch in flight while staging a newer value
            // at the same address. Each consumer must see its own value.
            unsafe { title.add(5).write(0xa3) };
            let second = host.new_list().unwrap();
            shadow.refresh(&second, at, PAGE as u64);
            unsafe { second.list.CopyBufferRegion(&out, 32, &shadow.buffer, 0, 16) };
            second.close();
            execute(second);
        }
        submitted.store(true, Ordering::Release);
        let submitted_early = release.join().unwrap();
        settle_now(WHY_SYNC);
        if let Some(list) = followup {
            assert!(!pending_alias_use(&[&list]));
        }

        assert_eq!(submitted_early, !should_wait);
        let expected_runs = if should_wait { 0 } else { 2 + extra_runs as u64 + u64::from(repeated_patch) };
        assert_eq!(STAGED[1].load(Ordering::Relaxed) - count, expected_runs);
        assert_eq!(waits() - waited, u64::from(should_wait));
        let winner = if should_wait { 0x41 } else { 0x83 };
        unsafe {
            assert_eq!(read.read(), if upload_in_flight { 0x33 } else { 0x22 });
            assert_eq!(read.add(20).read(), 0x40);
            assert_eq!(read.add(21).read(), winner);
            assert_eq!(read.add(22).read(), 0x42);
            assert_eq!(read.add(25).read(), 0x9b);
            for i in 0..extra_runs {
                assert_eq!(read.add(128 + i * 2).read(), 0x7a);
                assert_eq!(read.add(129 + i * 2).read(), 0);
            }
            if repeated_patch {
                assert_eq!(read.add(37).read(), 0xa3);
                assert_eq!(read.add(38).read(), 0x42);
            }
            assert_eq!(title.add(5).read(), if repeated_patch { 0xa3 } else { winner });
            assert_eq!(title.add(6).read(), 0x42);
        }
        crate::shadow::unregister(1, at);
    }
}
