//! Steps of a submission that read title memory flights in the air may
//! still write, done on the card in the flights' order instead of on the
//! CPU after a wait for them (`VICTORY_CARD_STEPS`, see [`stage`]).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use super::*;
use crate::shadow::Shadow;

mod pair;

/// The stage (`VICTORY_CARD_STEPS`; default `2`): `1` constant buffers
/// of descriptor tables (`Step::Fill` into a slot of their own), `2` the
/// title's buffer copies (`Step::Copy`) and fills of texture uploads too,
/// with the copies and fills of the same submission that depend on them.
/// Only with the relay's second stage (`relay_exact`).
///
/// Why: a root view has no size, so a pass that writes through one into a
/// big title heap is declared to write all that is left of it, and the
/// title's ring of constants lies in the same heap. Small constant buffers
/// and copies a frame, at a new place of the ring each time, waited for
/// nearly everything in the air: the "settles behind flights" of the frame
/// line, the submitting thread standing.
///
/// What is done: a list of ours goes to the card in front of the
/// submission's lists, in the same call. It copies the bytes read from the
/// host copy that the flights write into a buffer of ours, and from there
/// to the destination's host copy (a copy), to a texture upload's buffer,
/// or the fill's descriptor slot is pointed at that buffer (a fill; the
/// slot is the fill's alone and the list that names it has not gone to the
/// card).
///
/// Why that is the value the CPU would have read after the wait. After the
/// wait title memory holds, for every byte read, what the title wrote, or
/// what the last of the flights that wrote it wrote (the landings put it
/// there, in order). The host copy on the card holds the same when our list
/// runs: every flight that may write one of these bytes writes this same
/// host copy ([`holder`]: a write through another host copy, a read-back
/// or a value written behind a flight there, and the old wait is taken),
/// they are all ahead of our list on the queue, and the title's own bytes
/// are brought up to date by a refresh step of our list, which is prepared
/// like any other list's (also under flights' declared writes:
/// `stale_under_flights`, which settles if it cannot). Nothing of this
/// submission writes these bytes earlier than our list: the steps are done
/// in front of all its lists, and among themselves in the order they stand
/// in wherever one depends on another: [`plan`] takes every copy and fill
/// of the submission that writes what a taken one reads or writes, or reads
/// what a taken one writes. Where a page is not mapped the host copy may
/// hold other bytes than the CPU's copy would have left: refused.
///
/// For a copy's destination our list declares a shader write, exactly the
/// bytes copied, after a refresh of them: from there on it is what any
/// shader's write is. The landing compares, and puts what changed into
/// title memory before the title is told anything of this flight. Refused:
/// a step of the submission that cannot be taken (a texture, vertices
/// expanded, a fill of memory of another kind) reads the destination behind
/// the copy, or a refresh brings another host copy of it up to date. While
/// such a copy is in the air a submission that refreshes another host copy
/// of its destination, or reads it in a step that is not checked otherwise,
/// waits for it ([`copied_read`]). With mirror steps, a second host copy can
/// instead receive the pending bytes on the card before the title lists.
/// A writable copy in VRAM also needs a new copy-back baseline.
///
/// What stage 2 does not see: code of ours that reads title memory away
/// from a submission's steps (textures checked or picked by index while a
/// list is recorded). With the CPU's copy such a read of the destination
/// found the bytes at once; now it finds them when the flight has landed,
/// a submission later at most. This is why stage 2 is its own.
pub(super) fn stage() -> u32 {
    static STAGE: OnceLock<u32> = OnceLock::new();
    *STAGE.get_or_init(|| stage_from(std::env::var("VICTORY_CARD_STEPS").ok().as_deref().or(Some("2"))))
}

fn stage_from(value: Option<&str>) -> u32 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Use the actual backing resource for title memory mapped in place.
/// The exact relay must track its writes until the producing flight lands.
pub(super) fn placed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_CARD_STEPS_PLACED").is_some_and(|v| v == "1")
            && placed_writes_wait()
            && !crate::memory::ray_memory()
            && stage() != 0
            && relay_exact()
    })
}

/// Forward pending copies into a second backing (default off).
pub(super) fn mirrors_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_CARD_STEPS_MIRRORS").is_some_and(|v| v == "1")
            && stage() == 2
            && relay_exact()
            && !crate::memory::ray_memory()
    })
}

pub(crate) fn writable_mirrors() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mirrors_on() && std::env::var_os("VICTORY_CARD_STEPS_WRITABLE_MIRRORS").is_some_and(|v| v == "1")
    })
}

/// The bytes of our buffer between reading and writing: what one submission
/// may do this way (each place read once, however many fills take it).
const BETWEEN: u64 = 4 << 20;

/// Bound the extra GPU traffic if a refresh covers a broad shader write.
const MIRROR_BYTES: usize = 4 << 20;

/// The most steps of a submission done this way.
const MOST: usize = 12288;

/// Where a fill's bytes go, and whether the card can bring them instead.
pub(crate) enum FillTo {
    /// Upload memory of another kind (only the CPU fills it).
    Cpu,
    /// Scratch memory a root constant buffer view names (only the CPU).
    Root,
    /// A texture upload's buffer the card cannot write (only the CPU).
    Upload,
    /// A descriptor slot that shows the fill's memory, and nothing else
    /// does (title heap, slot, made with `constant_held`): it is made to
    /// show our buffer instead. `gpu`: the fill's own memory, which the slot
    /// is pointed back at when a later submission fills on the CPU
    /// (`moved`: it shows ours now).
    Slot { heap: usize, index: u32, held: bool, buffer: Option<ID3D12Resource>, gpu: u64, size: u32, moved: AtomicBool },
    /// A buffer the card can write, filled from its beginning.
    Buffer(ID3D12Resource),
}

/// What waited for flights, for the frame line.
#[derive(Clone, Copy)]
pub(super) enum Kind {
    Copy,
    FillTable,
    FillRoot,
    FillUpload,
    FillOther,
    Texture,
}

impl FillTo {
    pub(super) fn kind(&self) -> Kind {
        match self {
            FillTo::Cpu => Kind::FillOther,
            FillTo::Root => Kind::FillRoot,
            FillTo::Upload | FillTo::Buffer(_) => Kind::FillUpload,
            FillTo::Slot { .. } => Kind::FillTable,
        }
    }

    fn on_card(&self) -> bool {
        matches!(self, FillTo::Slot { .. } | FillTo::Buffer(_))
    }

    /// The fill is done on the CPU: a slot that shows our buffer from an
    /// earlier submission shows the fill's memory again.
    pub(super) fn on_cpu(&self) {
        if let FillTo::Slot { heap, index, held, buffer, gpu, size, moved } = self
            && moved.swap(false, Ordering::Relaxed)
        {
            crate::descriptor::constant_slot(*heap, *index, buffer.as_ref(), *gpu, *size, *held);
        }
    }
}

/// Since the last frame-rate line: the reads that made a submission wait
/// for flights, by [`Kind`]: how many, their bytes.
static BLOCKED: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

pub(super) fn blocked_read(kind: Kind, len: usize) {
    let k = kind as usize;
    BLOCKED[2 * k].fetch_add(1, Ordering::Relaxed);
    BLOCKED[2 * k + 1].fetch_add(len as u64, Ordering::Relaxed);
}

/// Title memory something in the air writes: the host copy it goes through
/// (`None`: none, the bytes reach title memory when the flight lands), from,
/// to, and whether it is the destination of a copy done here.
pub(super) struct Writer {
    shadow: Option<Arc<Shadow>>,
    from: usize,
    to: usize,
    copy: bool,
}

impl Writer {
    pub(super) fn range(&self) -> (usize, usize) {
        (self.from, self.to)
    }

    pub(super) fn stale_upload_conflict(&self, shadow: &Shadow, range: (usize, usize)) -> Option<stale_upload::Refusal> {
        if !meet(self.range(), range) {
            return None;
        }
        let other = self.shadow.as_deref();
        let why = match other {
            _ if self.copy => "in-flight card-step copy",
            None => "in-flight write to title memory",
            Some(other) if !std::ptr::eq(other, shadow) => "in-flight writer through another copy",
            _ => return None,
        };
        Some(stale_upload::Refusal::for_range(why, shadow, range).dependency(other, self.range()))
    }

    fn again(&self) -> Writer {
        Writer {
            shadow: self.shadow.clone(),
            ..*self
        }
    }
}

/// What `items` of the line write.
pub(super) fn writers(items: &[Late]) -> Vec<Writer> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Late::Run(flight) => {
                for (shadow, ranges) in &flight.back {
                    out.extend(ranges.iter().map(|&(from, to)| Writer {
                        shadow: Some(shadow.clone()),
                        from,
                        to,
                        copy: false,
                    }));
                }
                if placed() {
                    out.extend(flight.placed.iter().map(|write| Writer {
                        shadow: write.shadow.clone(),
                        from: write.range.0,
                        to: write.range.1,
                        copy: false,
                    }));
                }
                for &i in &flight.order {
                    let deferred = flight.lists[i].host().deferred();
                    for &(_, _, at, [row, rows, pitch]) in &deferred.backs {
                        out.push(Writer {
                            shadow: None,
                            from: at,
                            to: at + rows.saturating_sub(1) * pitch + row,
                            copy: false,
                        });
                    }
                    for back in &deferred.texture_backs {
                        let (at, size) = back.span();
                        out.push(Writer {
                            shadow: None,
                            from: at,
                            to: at + size,
                            copy: false,
                        });
                    }
                }
                out.extend(flight.own.iter().flat_map(Taken::copied));
            }
            Late::Write(at, _, bytes) => out.push(Writer {
                shadow: None,
                from: *at,
                to: *at + *bytes,
                copy: false,
            }),
            Late::Signal(..) => {}
        }
    }
    out
}

/// The destinations of copies done here that have not landed.
pub(super) fn copies(line: &Line) -> Vec<Writer> {
    if stage() < 2 {
        return Vec::new();
    }
    let flying = line.line.iter().filter_map(|l| match l {
        Late::Run(flight) => flight.own.as_ref(),
        _ => None,
    });
    let landing = line.landing.iter().filter(|w| w.copy).map(Writer::again);
    flying.flat_map(Taken::copied).chain(landing).collect()
}

/// Whether `runs` refresh another host copy of a destination in `copies`,
/// or read it in a step that flights are not waited for otherwise
/// (`Step::Host`): that reads title memory, where the copy is not yet.
pub(super) fn copied_read(copies: &[Writer], runs: &[&HostList], own: Option<&Taken>) -> bool {
    if copies.is_empty() {
        return false;
    }
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            Step::Refresh(shadow, at, len) => copies.iter().any(|w| {
                other_backing(w, shadow, (*at, *at + *len)).is_some_and(|(from, to)| {
                    own.is_none_or(|own| {
                        !own.mirrors.iter().any(|m| {
                            Arc::ptr_eq(&m.to, shadow) && m.range.0 <= from && to <= m.range.1
                        })
                    })
                })
            }),
            Step::Host(_, (from, to)) => copies.iter().any(|w| w.from < *to && *from < w.to),
            Step::TextureCheck(history) if mirrors_on() => {
                let span = history.span();
                copies.iter().any(|w| meet((w.from, w.to), span))
            }
            _ => false,
        })
    })
}

fn flying_shared_mirrors(line: &Line) -> impl Iterator<Item = &Mirror> {
    // The relay removes a flight from the line only after its fence has
    // completed. Once it does, the GPU is no longer writing the mirror.
    // VRAM updates use another mapping and are ordered by the queue.
    line.line
        .iter()
        .filter_map(|item| match item {
            Late::Run(flight) => flight.own.as_ref(),
            _ => None,
        })
        .flat_map(|own| &own.mirrors)
        .filter(|m| !m.to.carded())
}

pub(super) fn mirror_busy(line: &Line, runs: &[&HostList]) -> bool {
    let mirrors: Vec<_> = flying_shared_mirrors(line).collect();
    !mirrors.is_empty()
        && runs.iter().any(|list| {
            list.deferred().copies.iter().any(|step| match step {
                Step::Refresh(shadow, ..) | Step::GpuWrite(shadow, ..) => {
                    mirrors.iter().any(|m| Arc::ptr_eq(&m.to, shadow))
                }
                _ => false,
            })
        })
}

/// What a step of a submission does to title memory, as the plan sees it.
/// `asked`: flights in the air stop it from being done on the CPU now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Does {
    Copy { dst: usize, src: usize, len: usize, asked: bool },
    /// `to`: its memory can be given the bytes on the card.
    Fill { src: usize, len: usize, asked: bool, to: bool },
    /// Another read on the CPU (a texture, vertices expanded).
    Read { from: usize, to: usize, asked: bool },
    /// A refresh of a host copy (named by its address).
    Refresh { shadow: usize, from: usize, to: usize },
    /// Anything, anywhere.
    Run,
}

fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn other_backing(writer: &Writer, shadow: &Arc<Shadow>, (from, to): (usize, usize)) -> Option<(usize, usize)> {
    (meet((writer.from, writer.to), (from, to)) && writer.shadow.as_ref().is_none_or(|s| !Arc::ptr_eq(s, shadow)))
        .then_some((from.max(writer.from), to.min(writer.to)))
}

/// The bytes `d` reads and writes as a copy or a fill (empty ranges for
/// what it does not).
fn reads_writes(d: &Does) -> Option<((usize, usize), (usize, usize))> {
    match *d {
        Does::Copy { dst, src, len, .. } => Some(((src, src + len), (dst, dst + len))),
        Does::Fill { src, len, .. } => Some(((src, src + len), (0, 0))),
        _ => None,
    }
}

fn touched(ranges: &[(usize, usize)], r: (usize, usize)) -> bool {
    touches(ranges, r.0, r.1)
}

/// The steps of `does` (by place) to be done on the card, in order, each
/// with its level; or why not. All that are asked for, and every copy and
/// fill that is in the way of one that is done there: it writes what that
/// one reads or writes, or reads what it writes, whichever comes first. So
/// what is left on the CPU writes none of their bytes, and reads of them
/// only what a taken copy has not been told to write yet: bytes a step
/// ahead of it reads, in title memory as it is.
///
/// Steps of a level are done together, every read before every write; a
/// step that writes what an earlier one reads or writes, or reads what it
/// writes, is of a higher level. Our list does them level by level.
fn plan(does: &[Does], stage: u32) -> Result<Vec<(usize, u32)>, &'static str> {
    let takes = |d: &Does| match *d {
        Does::Copy { .. } if stage < 2 => Err("a buffer copy (VICTORY_CARD_STEPS=2 does it on the card)"),
        Does::Fill { to: false, .. } => Err("a fill of memory the card cannot be given the bytes of"),
        _ => Ok(()),
    };
    let mut taken = vec![false; does.len()];
    let (mut read, mut written) = (Vec::new(), Vec::new());
    let mut more = Vec::new();
    for (i, d) in does.iter().enumerate() {
        match *d {
            Does::Run => return Err("a step of ours runs"),
            Does::Read { asked: true, .. } => return Err("a CPU texture or host step reads it"),
            Does::Copy { asked: true, .. } | Does::Fill { asked: true, .. } => more.push(i),
            _ => {}
        }
    }
    while !more.is_empty() {
        // (Joined once for the round: one by one, thousands of fills a
        // frame sorted the ranges each time.)
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for i in std::mem::take(&mut more) {
            takes(&does[i])?;
            taken[i] = true;
            if let Some((r, w)) = reads_writes(&does[i]) {
                if w.0 < w.1 && meet(r, w) {
                    return Err("a copy onto itself");
                }
                reads.push(r);
                writes.push(w);
            }
        }
        join_ranges(&mut read, reads);
        if writes.iter().any(|w| w.0 < w.1) {
            join_ranges(&mut written, writes);
        }
        if taken.iter().filter(|t| **t).count() > MOST {
            return Err("too many steps depend on it");
        }
        for (i, d) in does.iter().enumerate() {
            // A fill that cannot be taken is looked at below.
            if taken[i] || matches!(d, Does::Fill { to: false, .. }) {
                continue;
            }
            if let Some((r, w)) = reads_writes(d)
                && (touched(&written, r) || touched(&written, w) || touched(&read, w))
            {
                more.push(i);
            }
        }
    }
    let order: Vec<usize> = (0..does.len()).filter(|&i| taken[i]).collect();
    // What stays on the CPU and reads what an earlier taken copy writes
    // would read it too early.
    let mut behind: Vec<(usize, usize)> = Vec::new();
    for (i, d) in does.iter().enumerate() {
        if taken[i] {
            if let Some((_, w)) = reads_writes(d)
                && w.0 < w.1
            {
                join_ranges(&mut behind, [w]);
            }
            continue;
        }
        match *d {
            Does::Read { from, to, .. } if touched(&behind, (from, to)) => {
                return Err("a texture or expanded vertices read what it writes");
            }
            Does::Fill { src, len, .. } if touched(&behind, (src, src + len)) => {
                return Err("a fill of memory the card cannot be given the bytes of reads what it writes");
            }
            _ => {}
        }
    }
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(order.len());
    // The copies among them, which alone put others behind them or have to
    // stand behind others.
    let mut copies: Vec<usize> = Vec::new();
    for &i in &order {
        let Some((r, w)) = reads_writes(&does[i]) else {
            continue;
        };
        let writes = w.0 < w.1;
        let mut level = 0;
        // Behind what writes what this reads or writes, and, if this
        // writes, behind what reads it.
        let ahead: Box<dyn Iterator<Item = usize>> =
            if writes { Box::new(0..out.len()) } else { Box::new(copies.iter().copied()) };
        for k in ahead {
            let (j, at): (usize, u32) = out[k];
            let Some((jr, jw)) = reads_writes(&does[j]) else {
                continue;
            };
            if at >= level && (meet(jw, r) || meet(jw, w) || meet(jr, w)) {
                level = at + 1;
            }
        }
        if writes {
            copies.push(out.len());
        }
        out.push((i, level));
    }
    Ok(out)
}

/// Whether a refresh of `does` brings a host copy other than `shadow` up to
/// date in `[from, to)`.
fn elsewhere(does: &[Does], shadow: usize, from: usize, to: usize) -> bool {
    unmirrored_elsewhere(does, shadow, from, to, &[])
}

fn unmirrored_elsewhere(does: &[Does], shadow: usize, from: usize, to: usize, mirrors: &[Mirror]) -> bool {
    does.iter().any(|d| match *d {
        Does::Refresh { shadow: s, from: a, to: b } => {
            s != shadow
                && meet((a, b), (from, to))
                && !mirrors.iter().any(|m| {
                    Arc::as_ptr(&m.from) as usize == shadow
                        && Arc::as_ptr(&m.to) as usize == s
                        && m.range.0 <= a.max(from)
                        && b.min(to) <= m.range.1
                })
        }
        _ => false,
    })
}

/// The host copy that holds `[from, to)` on the card once what `writers`
/// write is there: the one they all write it through, or without any the
/// one shaders would be given.
fn holder(writers: &[Writer], from: usize, to: usize) -> Result<Arc<Shadow>, &'static str> {
    holder_for(writers, from, to, false)
}

fn holder_for(writers: &[Writer], from: usize, to: usize, enclosing: bool) -> Result<Arc<Shadow>, &'static str> {
    let mut found: Option<&Arc<Shadow>> = None;
    for w in writers.iter().filter(|w| meet((w.from, w.to), (from, to))) {
        match (&w.shadow, found) {
            (None, _) => return Err("a read-back or a value behind a flight is written there"),
            (Some(s), Some(f)) if !Arc::ptr_eq(s, f) => return Err("flights write it through two host copies"),
            (Some(s), _) => found = Some(s),
        }
    }
    let shadow = match found {
        Some(s) => s.clone(),
        None => crate::shadow::find(from as u64, (to - from) as u64).ok_or("no host copy of it")?,
    };
    let (start, len) = shadow.span();
    if (from as u64) < start || to as u64 > start + len {
        return Err("the backing buffer covers only part of the range");
    }
    if (placed() || enclosing) && (shadow.in_place() || found.is_some()) {
        // An earlier flight may still hold a resource removed from the
        // title's address map. A new backing could also be a different
        // resource on the same pages.
        let current = |at, len| crate::shadow::find(at, len).is_some_and(|s| Arc::ptr_eq(&shadow, &s));
        // A narrower registered buffer may cover the read too. With a
        // mirror planned, accept the writer if its full backing is live.
        if !(current(from as u64, (to - from) as u64) || enclosing && current(start, len)) {
            return Err("the current backing differs from the flight's");
        }
    }
    if shadow.in_place() {
        if placed() {
            // The plan tracks title addresses. A second view would hide
            // dependencies between different addresses for the same bytes.
            let page = crate::watch::PAGE;
            if (from / page..to.div_ceil(page)).any(|block| crate::inplace::pages_of(block * page).len() > 1) {
                return Err("the placed range has another title mapping");
            }
        } else if !crate::port::buffers_on() {
            return Err("the backing buffer is in place");
        }
    }
    Ok(shadow)
}

/// Check the title view without reading bytes the GPU may be changing.
fn placed_accessible(from: usize, to: usize, write: bool) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };

    let mut at = from;
    while at < to {
        // SAFETY: VirtualQuery accepts an address and a writable out struct.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        let accessible = matches!(info.Protect, PAGE_READWRITE | PAGE_EXECUTE_READWRITE)
            || (!write && matches!(info.Protect, PAGE_READONLY | PAGE_EXECUTE_READ));
        if got == 0 || info.State != MEM_COMMIT || !accessible {
            return false;
        }
        at = (info.BaseAddress as usize) + info.RegionSize;
    }
    true
}

/// Whether every page of `[from, to)` can be read (through the kernel).
/// `room`: for what is read.
fn mapped(from: usize, to: usize, room: &mut Vec<u8>) -> bool {
    if room.len() < to - from {
        room.resize(to - from, 0);
    }
    read_into(from as *const u8, &mut room[..to - from])
}

/// A second backing of title memory that needs bytes from a queued copy.
/// The ordinary refresh still supplies the bytes outside `range`.
struct Mirror {
    from: Arc<Shadow>,
    to: Arc<Shadow>,
    range: (usize, usize),
    /// Offset in the readback that holds the destination's new baseline.
    baseline: Option<u64>,
}

fn plan_mirrors(runs: &[&HostList], copies: &[Writer], writers: &[Writer]) -> Result<Vec<Mirror>, &'static str> {
    let mut refreshes: HashMap<u64, (Arc<Shadow>, Vec<(usize, usize)>)> = HashMap::new();
    let mut writes = HashSet::new();
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                Step::Refresh(shadow, at, len) => {
                    let range = (*at, *at + *len);
                    if copies.iter().any(|w| other_backing(w, shadow, range).is_some()) {
                        refreshes
                            .entry(shadow.id())
                            .or_insert_with(|| (shadow.clone(), Vec::new()))
                            .1
                            .push(range);
                    }
                }
                Step::GpuWrite(shadow, ..) => {
                    writes.insert(shadow.id());
                }
                Step::Host(_, range) if copies.iter().any(|w| meet((w.from, w.to), *range)) => {
                    return Err("a CPU host step reads a pending copy");
                }
                Step::TextureCheck(history) if copies.iter().any(|w| meet((w.from, w.to), history.span())) => {
                    return Err("a CPU texture check reads a pending copy");
                }
                _ => {}
            }
        }
    }
    let mut mirrors = Vec::new();
    let mut bytes = 0;
    let mut baseline = 0;
    for (to, refreshes) in refreshes.into_values() {
        let writable = to.card_sides().is_some_and(|(_, before, _)| before.is_some())
            || writes.contains(&to.id())
            || writers
                .iter()
                .any(|w| w.shadow.as_ref().is_some_and(|s| s.buffer.as_raw() == to.buffer.as_raw()));
        if to.in_place() || (writable && !(writable_mirrors() && to.carded())) {
            tracing::debug!(target = ?to.span(), placed = to.in_place(), carded = to.carded(), writable,
                "cannot forward a queued copy to this backing");
            if writable_mirrors() && to.in_place() {
                return Err("the other host copy is mapped in place");
            }
            return Err("the other host copy can itself write title memory");
        }
        let mut ranges = Vec::new();
        let target = &to;
        join_ranges(
            &mut ranges,
            refreshes
                .into_iter()
                .flat_map(|(a, b)| writers.iter().filter(move |w| {
                    !(writable && w.shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, target)))
                }).map(move |w| (a.max(w.from), b.min(w.to)))),
        );
        for (a, b) in ranges {
            if b - a > MIRROR_BYTES - bytes || mirrors.len() == MOST {
                return Err("too much title memory in the other host copy");
            }
            bytes += b - a;
            let from = holder_for(writers, a, b, true).inspect_err(|why| {
                tracing::debug!(title = format_args!("{a:#x}"), bytes = b - a, target = ?to.span(), why,
                    "cannot resolve the source of a queued copy");
            })?;
            if writable && !from.carded() && !from.in_place() {
                // Shared-copy writes land after the VRAM merges. A shader
                // writing the mirror could otherwise land before its producer.
                return Err("the shared source lands after the writable mirror");
            }
            tracing::debug!(
                title = format_args!("{a:#x}"),
                bytes = b - a,
                source = ?from.span(),
                source_placed = from.in_place(),
                target = ?to.span(),
                target_on_card = to.carded(),
                "forwarding a queued copy to another host copy"
            );
            let baseline = writable.then(|| {
                let at = baseline;
                baseline += (b - a) as u64;
                at
            });
            mirrors.push(Mirror { from, to: to.clone(), range: (a, b), baseline });
        }
    }
    if writable_mirrors()
        && mirrors.iter().any(|m| mirrors.iter().any(|other| m.from.buffer.as_raw() == other.to.buffer.as_raw()))
    {
        return Err("a mirror source is also a destination");
    }
    Ok(mirrors)
}

/// A step done on the card.
struct Op {
    from: (Arc<Shadow>, usize),
    len: usize,
    /// Its place in the buffer between.
    at: u64,
    level: u32,
    to: To,
}

enum To {
    /// A host copy, and the title address.
    Copy(Arc<Shadow>, usize),
    /// A descriptor slot (title heap, slot, as `constant_held` made it).
    Slot(usize, u32, bool),
    /// A buffer's beginning.
    Buffer(ID3D12Resource),
}

/// Records a level of what [`stage`] describes into `list` (open): `reads`
/// are copied into `between` (source, offset in it, offset in `between`,
/// bytes), then `writes` out of it (destination, offset in it, offset in
/// `between`, bytes). `between` is left readable as constants (and must be
/// so, unless this is the `first` level), the others in the common state,
/// as the submission's lists expect them.
fn record(
    first: bool,
    list: &ID3D12GraphicsCommandList,
    between: &ID3D12Resource,
    reads: &[(&ID3D12Resource, u64, u64, u64)],
    writes: &[(&ID3D12Resource, u64, u64, u64)],
) {
    let common = D3D12_RESOURCE_STATE_COMMON;
    let (source, dest) = (D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    let mut sources: Vec<&ID3D12Resource> = Vec::new();
    let mut dests: Vec<&ID3D12Resource> = Vec::new();
    for (all, list) in [(reads, &mut sources), (writes, &mut dests)] {
        for &(buffer, ..) in all {
            if !list.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                list.push(buffer);
            }
        }
    }
    let both = |b: &ID3D12Resource| dests.iter().any(|d| d.as_raw() == b.as_raw());
    let constants = source | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    let mut barriers = vec![transition(between, dest, constants)];
    barriers.extend(sources.iter().map(|b| transition(b, source, if both(b) { dest } else { common })));
    let done: Vec<D3D12_RESOURCE_BARRIER> = dests.iter().map(|b| transition(b, dest, common)).collect();
    // SAFETY: an open list; live buffers, and the callers' ranges lie in
    // them. The buffers start in the common state (the list is the first of
    // its call) and are promoted by their first use.
    unsafe {
        if first {
            prior_uavs(list);
        } else {
            list.ResourceBarrier(&[transition(between, constants, dest)]);
        }
        for &(buffer, offset, at, len) in reads {
            list.CopyBufferRegion(between, at, buffer, offset, len);
        }
        list.ResourceBarrier(&barriers);
        for &(buffer, offset, at, len) in writes {
            list.CopyBufferRegion(buffer, offset, between, at, len);
        }
        if !done.is_empty() {
            list.ResourceBarrier(&done);
        }
    }
}

fn prior_uavs(list: &ID3D12GraphicsCommandList) {
    // SAFETY: the list is open. Order earlier shader writes before the
    // copies read them, including writes through in-place UAVs.
    unsafe {
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        }]);
    }
}

fn record_mirrors(list: &ID3D12GraphicsCommandList, mirrors: &[Mirror], baseline: Option<&ID3D12Resource>) {
    let mut seen = HashSet::new();
    let mut done = Vec::new();
    for mirror in mirrors {
        let (from, to) = (&mirror.from, &mirror.to);
        let (at, end) = mirror.range;
        // SAFETY: the list is open, the ranges lie inside live resources
        // in COMMON, and none of the destinations are also sources.
        unsafe {
            list.CopyBufferRegion(
                &to.buffer,
                to.offset(at as u64),
                &from.buffer,
                from.offset(at as u64),
                (end - at) as u64,
            );
            if let (Some(offset), Some(baseline)) = (mirror.baseline, baseline) {
                list.CopyBufferRegion(baseline, offset, &from.buffer, from.offset(at as u64), (end - at) as u64);
            }
        }
        for (resource, state) in [
            (&from.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE),
            (&to.buffer, D3D12_RESOURCE_STATE_COPY_DEST),
        ] {
            if seen.insert(resource.as_raw()) {
                done.push(transition(resource, state, D3D12_RESOURCE_STATE_COMMON));
            }
        }
    }
    if !done.is_empty() {
        // SAFETY: these are the live buffers promoted by the copies above.
        unsafe { list.ResourceBarrier(&done) };
    }
}

/// The list in front of a submission's, and its buffer ([`BETWEEN`] bytes).
struct Own {
    /// (Boxed: its address names it, [`is_own`].)
    list: Box<HostList>,
    between: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded, and the list is touched by one
// thread at a time (the submitting one until it is sent, then the one that
// lands it, then nobody until it is taken out of `POOL`).
unsafe impl Send for Own {}

/// Those that have landed: closed, their steps dropped.
static POOL: Mutex<Vec<Own>> = Mutex::new(Vec::new());

/// The addresses of every list of ours made ([`is_own`]); never freed.
static OWN_LISTS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Whether `list` is one of ours that does steps on the card.
pub(super) fn is_own(list: &HostList) -> bool {
    if stage() == 0 {
        return false;
    }
    let at = std::ptr::from_ref(list) as usize;
    OWN_LISTS.lock().unwrap_or_else(|e| e.into_inner()).contains(&at)
}

/// For `stale_under_flights`: the ranges `list` (one of ours) refreshes
/// that flights may be writing get the title's changed bytes put in beside
/// the flights' writes (`Shadow::merge_under_writes`), each range on its
/// own; what cannot be is added to `stale`, and waits as before.
///
/// At the first stage of sending ahead (`VICTORY_LATE_WAIT=1`) a byte that
/// both the title and a flight's shader wrote was the shader's, the flights
/// landed first; here it is the title's where the shader wrote it first.
/// Only for the bytes these steps read, which are the title's constants and
/// copies, never written by the passes that are declared over them whole.
pub(super) fn merge_own(list: &HostList, stale: &mut Vec<(usize, usize)>) {
    let mut runs_left = 4096;
    for step in &list.deferred().copies {
        if let Step::Refresh(shadow, address, len) = step
            && shadow.writes_pending()
        {
            let left = shadow.merge_under_writes(*address, *len, &mut runs_left, stale);
            MERGES[usize::from(left)].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Since the last frame-rate line: ranges of ours [`merge_own`] put in, and
/// those it could not.
static MERGES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the last frame-rate line: fills and copies done on the card, their
/// bytes, and submissions that waited instead, refused by a check.
static DONE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Fills reading placed memory, copies reading or writing it, and bytes.
static PLACED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static MIRRORED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static WRITABLE_MIRRORED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the last frame-rate line: why submissions were refused, how often.
static REFUSED: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);

/// What [`Host::card_steps`] took off a submission: the list that does it,
/// for the submission to run first, and the steps the CPU leaves out (their
/// list by address, their place in it).
pub(crate) struct Taken {
    own: Own,
    steps: HashSet<(usize, usize)>,
    copied: Vec<(Arc<Shadow>, usize, usize)>,
    mirrors: Vec<Mirror>,
    baseline: Option<(ID3D12Resource, u64)>,
}

impl Taken {
    pub(super) fn list(&self) -> &HostList {
        &self.own.list
    }

    /// Whether step `i` of `list` is done by this.
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        self.steps.contains(&(std::ptr::from_ref(list) as usize, i))
    }

    pub(super) fn has_mirror_baseline(&self) -> bool {
        self.baseline.is_some()
    }

    pub(super) fn stale_upload_mirror(&self, range: (usize, usize)) -> Option<(&Shadow, (usize, usize))> {
        self.mirrors.iter().find(|m| meet(m.range, range)).map(|m| (m.to.as_ref(), m.range))
    }

    pub(super) fn mirror_ranges(&self) -> impl Iterator<Item = (&Arc<Shadow>, (usize, usize))> {
        self.mirrors.iter().filter(|m| m.baseline.is_some()).map(|m| (&m.to, m.range))
    }

    pub(super) fn mirror_targets(&self) -> impl Iterator<Item = &Arc<Shadow>> {
        self.mirrors.iter().map(|m| &m.to)
    }

    pub(super) fn note_mirror_baseline(&self, sent_as: u64) {
        for (shadow, (from, to)) in self.mirror_ranges() {
            shadow.note_card_baseline(from, to, sent_as);
        }
    }

    /// The queue captured the bytes immediately before the title lists.
    /// Land them into the staging copy before merging any shader changes.
    pub(super) fn land_mirror_baseline(&self, sent_as: u64) {
        let Some((buffer, _)) = &self.baseline else { return };
        let bytes: usize = self.mirror_ranges().map(|(_, (a, b))| b - a).sum();
        let mut data = std::ptr::null_mut();
        // SAFETY: the flight's fence has completed, and the buffer is held by this flight.
        unsafe {
            let range = D3D12_RANGE { Begin: 0, End: bytes };
            if buffer.Map(0, Some(&range), Some(&mut data)).is_err() || data.is_null() {
                fail(format_args!("could not map the baseline of a forwarded title copy"));
            }
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), bytes);
            for mirror in &self.mirrors {
                if let Some(at) = mirror.baseline {
                    let at = at as usize;
                    let (from, to) = mirror.range;
                    mirror.to.accept_card_baseline(from, &bytes[at..at + to - from], sent_as);
                }
            }
            buffer.Unmap(0, Some(&D3D12_RANGE::default()));
        }
    }

    fn copied(&self) -> impl Iterator<Item = Writer> {
        self.copied.iter().map(|(shadow, from, to)| Writer {
            shadow: Some(shadow.clone()),
            from: *from,
            to: *to,
            copy: true,
        })
    }

    /// The submission has run and landed: the list and its buffer are free.
    pub(super) fn landed(self) {
        if placed() {
            for (_, from, to) in self.copied.iter().filter(|(s, ..)| s.in_place()) {
                let page = crate::watch::PAGE;
                for block in from / page..to.div_ceil(page) {
                    crate::watch::landed_beside(block, &[]);
                }
                crate::descriptor::host::remapped(*from, to - from);
            }
        }
        self.recycle();
    }

    fn recycle(self) {
        // The host copies its steps held go; its commands stay until the
        // next use resets it.
        drop(std::mem::take(&mut *self.own.list.deferred()));
        if let Some((buffer, size)) = self.baseline {
            give_read_back(buffer, size);
        }
        POOL.lock().unwrap_or_else(|e| e.into_inner()).push(self.own);
    }

    /// Not sent after all: as [`Taken::landed`].
    #[cfg(test)]
    fn dropped(self) {
        self.recycle();
    }
}

impl Host {
    /// With flights in the air: if reads of title memory keep `runs` from
    /// being prepared now, those that can be done on the card ([`stage`]),
    /// and the list that does them. `None` if nothing is in the way or the
    /// old wait is due. What is not taken is still waited for by the caller.
    /// Under the submission lock.
    pub(super) fn card_steps(&self, runs: &[&HostList]) -> Option<Taken> {
        if stage() == 0 || !relay_exact() {
            return None;
        }
        let scan_started = crate::record_timing::start();
        let (written, copies, mirror_writers) = {
            let line = line();
            if line.written.is_empty() {
                crate::record_timing::add_since(crate::record_timing::Stage::SubmitCardStepsScan, scan_started);
                return None;
            }
            let copies = copies(&line);
            let mirror_writers = (mirrors_on() && copied_read(&copies, runs, None)).then(|| {
                let mut all = writers(&line.line);
                all.extend(line.landing.iter().map(Writer::again));
                all
            });
            (line.written.clone(), copies, mirror_writers)
        };
        let rest = prep_rest();
        if mirror_writers.is_none() && !rest && blocked_by(&written, runs, false).is_none() {
            crate::record_timing::add_since(crate::record_timing::Stage::SubmitCardStepsScan, scan_started);
            return None;
        }
        let taken = if let Some(writers) = mirror_writers {
            plan_mirrors(runs, &copies, &writers)
                .inspect_err(|why| pair::refused(why, runs, &copies, &writers))
                .and_then(|mirrors| self.take_steps(&written, runs, mirrors, scan_started))
        } else if copied_read(&copies, runs, None) {
            crate::record_timing::add_since(crate::record_timing::Stage::SubmitCardStepsScan, scan_started);
            Err("a copy done on the card is read through another host copy")
        } else {
            self.take_steps(&written, runs, Vec::new(), scan_started)
        };
        match taken {
            Ok(taken) => taken,
            Err(why) => {
                DONE[3].fetch_add(1, Ordering::Relaxed);
                *REFUSED
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_or_insert_with(HashMap::new)
                    .entry(why)
                    .or_default() += 1;
                None
            }
        }
    }

    fn take_steps(
        &self,
        written: &[(usize, usize)],
        runs: &[&HostList],
        mirrors: Vec<Mirror>,
        scan_started: Option<std::time::Instant>,
    ) -> Result<Option<Taken>, &'static str> {
        let rest = prep_rest();
        let mut does = Vec::new();
        // Which step each is: `(list_idx, list_ptr, step_idx)`.
        let mut steps: Vec<(usize, usize, usize)> = Vec::new();
        let mut any_blocked = false;
        let mut blocked_reason: Option<&'static str> = None;
        for (list_idx, list) in runs.iter().enumerate() {
            let list_ptr = std::ptr::from_ref::<HostList>(list) as usize;
            for (i, step) in list.deferred().copies.iter().enumerate() {
                let d = match step {
                    &Step::Copy(dst, src, len) => {
                        let asked = copy_blocked(written, dst, src, len);
                        any_blocked |= asked;
                        Does::Copy { dst, src, len, asked }
                    }
                    Step::Fill(_, src, len, to) => {
                        let asked = read_blocked(written, *src, *len);
                        any_blocked |= asked;
                        Does::Fill {
                            src: *src,
                            len: *len,
                            asked,
                            to: to.on_card(),
                        }
                    }
                    Step::Texture(staging, _) => {
                        let (at, len) = staging.memory();
                        let asked = touches(written, at, at + len);
                        any_blocked |= asked;
                        Does::Read { from: at, to: at + len, asked }
                    }
                    &Step::Host(_, (from, to)) if placed() && from < to => {
                        let asked = touches(written, from, to);
                        any_blocked |= asked;
                        Does::Read { from, to, asked }
                    }
                    &Step::Host(_, (from, to)) if from < to => Does::Read { from, to, asked: false },
                    Step::Refresh(shadow, at, len) => Does::Refresh {
                        shadow: Arc::as_ptr(shadow) as usize,
                        from: *at,
                        to: *at + *len,
                    },
                    Step::Run(_) => {
                        blocked_reason.get_or_insert("a step of ours runs");
                        Does::Run
                    }
                    Step::GpuWrite(..) | Step::Host(..) | Step::TextureCheck(_) => continue,
                };
                does.push(d);
                steps.push((list_idx, list_ptr, i));
            }
        }
        if mirrors.is_empty() && !any_blocked {
            crate::record_timing::add_since(crate::record_timing::Stage::SubmitCardStepsScan, scan_started);
            return Ok(None);
        }
        if let Some(why) = blocked_reason {
            crate::record_timing::add_since(crate::record_timing::Stage::SubmitCardStepsScan, scan_started);
            return Err(why);
        }
        let chosen = plan(&does, stage())?;
        crate::record_timing::add_since(crate::record_timing::Stage::SubmitCardStepsScan, scan_started);
        if chosen.is_empty() && mirrors.is_empty() {
            return Ok(None);
        }
        let _rec_scope = crate::record_timing::Scope::begin(crate::record_timing::Stage::SubmitCardStepsRecord);
        let (mut writers, reserved) = {
            let line = line();
            let mut all = writers(&line.line);
            all.extend(line.landing.iter().map(Writer::again));
            let reserved: Vec<_> = if mirrors_on() {
                flying_shared_mirrors(&line).map(|m| m.to.clone()).collect()
            } else {
                Vec::new()
            };
            (all, reserved)
        };
        let reserved = |shadow: &Arc<Shadow>| reserved.iter().any(|s| Arc::ptr_eq(s, shadow));
        let mut fills: HashMap<(usize, usize), To> = HashMap::new();
        if rest {
            let mut wanted_lists: Vec<Vec<(usize, usize)>> = vec![Vec::new(); runs.len()];
            for &(i, _) in &chosen {
                if matches!(does[i], Does::Fill { .. }) {
                    let (list_idx, list_ptr, step_idx) = steps[i];
                    wanted_lists[list_idx].push((list_ptr, step_idx));
                }
            }
            for (list_idx, wanted) in wanted_lists.into_iter().enumerate() {
                if wanted.is_empty() {
                    continue;
                }
                let copies = &runs[list_idx].deferred().copies;
                for (list_ptr, step_idx) in wanted {
                    if let Step::Fill(_, _, _, to) = &copies[step_idx] {
                        let to = match to {
                            FillTo::Slot { heap, index, held, .. } => To::Slot(*heap, *index, *held),
                            FillTo::Buffer(buffer) => To::Buffer(buffer.clone()),
                            _ => continue,
                        };
                        fills.insert((list_ptr, step_idx), to);
                    }
                }
            }
        } else {
            for list in runs {
                let key = std::ptr::from_ref::<HostList>(list) as usize;
                for (i, step) in list.deferred().copies.iter().enumerate() {
                    if let Step::Fill(_, _, _, to) = step {
                        let to = match to {
                            FillTo::Slot { heap, index, held, .. } => To::Slot(*heap, *index, *held),
                            FillTo::Buffer(buffer) => To::Buffer(buffer.clone()),
                            _ => continue,
                        };
                        fills.insert((key, i), to);
                    }
                }
            }
        }
        let mut ops: Vec<Op> = Vec::with_capacity(chosen.len());
        // The places read (host copy, address, bytes, level): where in the
        // buffer between their bytes are.
        let mut places: HashMap<(usize, usize, usize, u32), u64> = HashMap::new();
        // What holds each place is looked for once, as long as no copy is
        // added to the writers.
        let mut held: HashMap<(usize, usize), Arc<Shadow>> = HashMap::new();
        let mut room = Vec::new();
        let mut end = 0u64;
        for &(i, level) in &chosen {
            let Some(((src, _), (dst, _))) = reads_writes(&does[i]) else {
                continue;
            };
            let (Does::Copy { len, .. } | Does::Fill { len, .. }) = does[i] else {
                continue;
            };
            if len == 0 {
                return Err("nothing to read");
            }
            let from = match held.get(&(src, len)) {
                Some(from) => from.clone(),
                None => {
                    let enclosing = mirrors.iter().any(|m| m.range.0 <= src && src + len <= m.range.1);
                    let from = holder_for(&writers, src, src + len, enclosing)?;
                    held.insert((src, len), from.clone());
                    from
                }
            };
            if reserved(&from) {
                return Err("a preceding card step is still writing the host copy");
            }
            if placed() && from.in_place()
                && unmirrored_elsewhere(&does, Arc::as_ptr(&from) as usize, src, src + len, &mirrors)
            {
                return Err("another host copy refreshes the placed source");
            }
            let place = (Arc::as_ptr(&from) as usize, src, len, level);
            let at = match places.get(&place) {
                Some(&at) => at,
                None => {
                    if end + len as u64 > BETWEEN {
                        return Err("too much at once");
                    }
                    let readable = if placed() && from.in_place() {
                        placed_accessible(src, src + len, false)
                    } else {
                        mapped(src, src + len, &mut room)
                    };
                    if !readable {
                        return Err("not all of what it reads is mapped");
                    }
                    let at = end;
                    end = (end + len as u64).next_multiple_of(256);
                    places.insert(place, at);
                    at
                }
            };
            let to = match does[i] {
                Does::Copy { .. } => {
                    let to = holder(&writers, dst, dst + len)?;
                    if reserved(&to) {
                        return Err("a preceding card step is still writing the host copy");
                    }
                    if placed() && crate::descriptor::in_shader_heap(dst, len) {
                        return Err("the copy writes a title descriptor heap");
                    }
                    if elsewhere(&does, Arc::as_ptr(&to) as usize, dst, dst + len) {
                        return Err("another host copy of what it writes is read");
                    }
                    if placed() && to.in_place() {
                        if !placed_accessible(dst, dst + len, true) {
                            return Err("the placed destination is not writable");
                        }
                    } else if !mapped(dst, dst + len, &mut room) {
                        return Err("not all of what it writes is mapped");
                    }
                    // What the steps behind it read of it is in that host
                    // copy, or nowhere.
                    writers.push(Writer {
                        shadow: Some(to.clone()),
                        from: dst,
                        to: dst + len,
                        copy: true,
                    });
                    held.clear();
                    To::Copy(to, dst)
                }
                _ => {
                    let (_, list_ptr, step_idx) = steps[i];
                    match fills.remove(&(list_ptr, step_idx)) {
                        Some(to) => to,
                        None => return Err("a fill lost its place"),
                    }
                }
            };
            ops.push(Op {
                from: (from, src),
                len,
                at,
                level,
                to,
            });
        }
        for mirror in &mirrors {
            let (src, to) = mirror.range;
            if reserved(&mirror.from) {
                return Err("a preceding card step is still writing the mirror source");
            }
            // Only copies from an earlier submission participate. Keep the
            // existing ordering restrictions on ordinary copies in this one.
            if ops.iter().any(|op| matches!(&op.to, To::Copy(target, dst)
                if Arc::ptr_eq(target, &mirror.to)
                    || (Arc::ptr_eq(target, &mirror.from) && meet((*dst, *dst + op.len), mirror.range)))) {
                return Err("this submission also writes a backing used by the mirror");
            }
            let readable = if mirror.from.in_place() {
                placed_accessible(src, to, false)
            } else {
                mapped(src, to, &mut room)
            };
            if !readable {
                return Err("the other host copy cannot be staged");
            }
        }
        let baseline_bytes: usize = mirrors.iter().filter(|m| m.baseline.is_some())
            .map(|m| m.range.1 - m.range.0).sum();
        let baseline = if baseline_bytes == 0 {
            None
        } else {
            Some(self.take_read_back(baseline_bytes as u64).ok_or("no writable mirror baseline buffer")?)
        };
        let Some(own) = self.own_list() else {
            if let Some((buffer, size)) = baseline {
                give_read_back(buffer, size);
            }
            return Err("no host list or buffer for it");
        };
        // First every refresh, then the writes: the bytes compared with are
        // the title's. Each range read or written on its own: where flights
        // may write it, `stale_under_flights` puts the title's bytes in
        // range by range ([`merge_own`]).
        for op in &ops {
            op.from.0.refresh(&own.list, op.from.1 as u64, op.len as u64);
            if let To::Copy(to, dst) = &op.to {
                to.refresh(&own.list, *dst as u64, op.len as u64);
            }
        }
        for mirror in &mirrors {
            let (from, to) = mirror.range;
            mirror.from.refresh(&own.list, from as u64, (to - from) as u64);
        }
        let mut copied = Vec::new();
        for op in &ops {
            if let To::Copy(to, dst) = &op.to {
                to.gpu_writes(&own.list, *dst as u64, op.len as u64);
                copied.push((to.clone(), *dst, *dst + op.len));
            }
        }
        #[cfg(feature = "diagnostics")]
        own.list.note_op(|| format!("{} copies of title memory done on the card, {end} bytes (VICTORY_CARD_STEPS)", ops.len()));
        let levels = ops.iter().map(|op| op.level).max();
        for level in levels.into_iter().flat_map(|last| 0..=last) {
            let mut reads = Vec::new();
            let mut writes = Vec::new();
            for op in ops.iter().filter(|op| op.level == level) {
                let len = op.len as u64;
                let read = (&op.from.0.buffer, op.from.0.offset(op.from.1 as u64), op.at, len);
                // (Each place once.)
                if places.remove(&(Arc::as_ptr(&op.from.0) as usize, op.from.1, op.len, level)).is_some() {
                    reads.push(read);
                }
                match &op.to {
                    To::Copy(to, dst) => writes.push((&to.buffer, to.offset(*dst as u64), op.at, len)),
                    To::Buffer(buffer) => writes.push((buffer, 0, op.at, len)),
                    To::Slot(..) => {}
                }
            }
            record(level == 0, &own.list.list, &own.between, &reads, &writes);
        }
        if !mirrors.is_empty() {
            if levels.is_none() {
                prior_uavs(&own.list.list);
            }
            record_mirrors(&own.list.list, &mirrors, baseline.as_ref().map(|(buffer, _)| buffer));
            if baseline_bytes != 0 {
                WRITABLE_MIRRORED[0].fetch_add(mirrors.iter().filter(|m| m.baseline.is_some()).count() as u64, Ordering::Relaxed);
                WRITABLE_MIRRORED[1].fetch_add(baseline_bytes as u64, Ordering::Relaxed);
            }
            MIRRORED[0].fetch_add(mirrors.len() as u64, Ordering::Relaxed);
            MIRRORED[1].fetch_add(
                mirrors.iter().map(|m| (m.range.1 - m.range.0) as u64).sum(),
                Ordering::Relaxed,
            );
        }
        own.list.close();
        // SAFETY: a live buffer.
        let gpu = unsafe { own.between.GetGPUVirtualAddress() };
        let mut slot_batch: Vec<(usize, u32, u64, u32, bool)> = if rest {
            Vec::with_capacity(ops.len())
        } else {
            Vec::new()
        };
        for op in &ops {
            DONE[2].fetch_add(op.len as u64, Ordering::Relaxed);
            if placed() {
                let copy = matches!(&op.to, To::Copy(..));
                if op.from.0.in_place() || matches!(&op.to, To::Copy(to, _) if to.in_place()) {
                    PLACED[usize::from(copy)].fetch_add(1, Ordering::Relaxed);
                    PLACED[2].fetch_add(op.len as u64, Ordering::Relaxed);
                }
            }
            match &op.to {
                To::Slot(heap, index, held) => {
                    DONE[0].fetch_add(1, Ordering::Relaxed);
                    if rest {
                        slot_batch.push((*heap, *index, gpu + op.at, op.len as u32, *held));
                    } else {
                        // (A heap that is gone: nothing can read the slot.)
                        crate::descriptor::constant_slot(*heap, *index, Some(&own.between), gpu + op.at, op.len as u32, *held);
                    }
                }
                To::Buffer(_) => {
                    DONE[0].fetch_add(1, Ordering::Relaxed);
                }
                To::Copy(..) => {
                    DONE[1].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        if rest && !slot_batch.is_empty() {
            crate::descriptor::constant_slots(Some(&own.between), &slot_batch);
        }
        // The slots moved say so, for a later submission of their list that
        // fills on the CPU.
        let taken: HashSet<(usize, usize)> = chosen
            .iter()
            .map(|&(i, _)| {
                let (_, list_ptr, step_idx) = steps[i];
                (list_ptr, step_idx)
            })
            .collect();
        if rest {
            let mut mark_lists: Vec<Vec<usize>> = vec![Vec::new(); runs.len()];
            for &(i, _) in &chosen {
                if matches!(does[i], Does::Fill { .. }) {
                    let (list_idx, _, step_idx) = steps[i];
                    mark_lists[list_idx].push(step_idx);
                }
            }
            for (list_idx, indices) in mark_lists.into_iter().enumerate() {
                if indices.is_empty() {
                    continue;
                }
                let copies = &runs[list_idx].deferred().copies;
                for step_idx in indices {
                    if let Step::Fill(_, _, _, FillTo::Slot { moved, .. }) = &copies[step_idx] {
                        moved.store(true, Ordering::Relaxed);
                    }
                }
            }
        } else {
            for list in runs {
                let key = std::ptr::from_ref::<HostList>(list) as usize;
                for (i, step) in list.deferred().copies.iter().enumerate() {
                    if let Step::Fill(_, _, _, FillTo::Slot { moved, .. }) = step
                        && taken.contains(&(key, i))
                    {
                        moved.store(true, Ordering::Relaxed);
                    }
                }
            }
        }
        Ok(Some(Taken {
            own,
            steps: taken,
            copied,
            mirrors,
            baseline,
        }))
    }

    /// A list of ours open for recording, and its buffer.
    fn own_list(&self) -> Option<Own> {
        let pooled = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(own) = pooled {
            own.list.reset();
            return Some(own);
        }
        let between = self.uav_buffer(BETWEEN)?;
        name(&between, || "copies of title memory on the card".into());
        let list = Box::new(self.new_list().ok()?);
        list.set_clock_kind(super::card_clock::Kind::CardSteps);
        let own = Own { list, between };
        OWN_LISTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(std::ptr::from_ref::<HostList>(&own.list) as usize);
        Some(own)
    }
}

/// For the frame-rate line.
pub(super) fn log(frames: f64) {
    let b: Vec<f64> = BLOCKED.iter().map(|d| d.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if b.iter().any(|&x| x > 0.0) {
        tracing::info!(
            "reads of title memory that waited for flights per frame (count, KB): buffer copies {:.2} {:.1}, fills of table \
             constants {:.2} {:.1}, fills of root constants {:.2} {:.1}, fills of texture uploads {:.2} {:.1}, other fills \
             {:.2} {:.1}, textures {:.2} {:.1}",
            b[0],
            b[1] / 1024.0,
            b[2],
            b[3] / 1024.0,
            b[4],
            b[5] / 1024.0,
            b[6],
            b[7] / 1024.0,
            b[8],
            b[9] / 1024.0,
            b[10],
            b[11] / 1024.0,
        );
    }
    if stage() == 0 {
        return;
    }
    let d: Vec<f64> = DONE.iter().map(|d| d.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let m: Vec<f64> = MERGES.iter().map(|d| d.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut refused: Vec<(&str, u64)> = refused.into_iter().collect();
    refused.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
    let refused: Vec<String> = refused.iter().take(4).map(|(why, n)| format!("{why} {:.2}", *n as f64 / frames)).collect();
    tracing::info!(
        "steps done on the card instead of waiting for flights, per frame (VICTORY_CARD_STEPS={}): {:.2} fills, {:.2} buffer \
         copies, {:.1} KB; {:.2} submissions refused and waited ({}); ranges read put in beside flights' writes {:.1},          left to wait {:.2}",
        stage(),
        d[0],
        d[1],
        d[2] / 1024.0,
        d[3],
        refused.join(", "),
        m[0],
        m[1],
    );
    if placed() {
        let placed = PLACED.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!(
            "card steps using in-place backing per frame (VICTORY_CARD_STEPS_PLACED=1): {:.2} fills, {:.2} copies, {:.1} KB",
            placed[0], placed[1], placed[2] / 1024.0,
        );
    }
    if mirrors_on() {
        let [ranges, bytes] = MIRRORED.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!(
            "pending card copies forwarded to other host copies per frame (VICTORY_CARD_STEPS_MIRRORS=1): +             {ranges:.2} ranges, {:.1} KB",
            bytes / 1024.0,
        );
    }
    if writable_mirrors() {
        let [ranges, bytes] = WRITABLE_MIRRORED.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!("pending card copies forwarded to writable VRAM per frame (VICTORY_CARD_STEPS_WRITABLE_MIRRORS=1): {ranges:.2} ranges, {:.1} KB", bytes / 1024.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(dst: usize, src: usize, len: usize, asked: bool) -> Does {
        Does::Copy { dst, src, len, asked }
    }

    fn fill(src: usize, len: usize, asked: bool) -> Does {
        Does::Fill { src, len, asked, to: true }
    }

    fn places(plan: Result<Vec<(usize, u32)>, &'static str>) -> Vec<usize> {
        plan.unwrap().into_iter().map(|(i, _)| i).collect()
    }

    #[test]
    fn the_switch_reads_one_or_two() {
        assert_eq!(stage_from(None), 0);
        assert_eq!(stage_from(Some("0")), 0);
        assert_eq!(stage_from(Some("1")), 1);
        assert_eq!(stage_from(Some(" 2 ")), 2);
        assert_eq!(stage_from(Some("3")), 0);
    }

    /// Only what is asked for is taken, and a step that stands in none of
    /// their ways changes nothing.
    #[test]
    fn steps_apart_from_one_another_are_taken() {
        let does = [
            copy(1000, 5000, 100, false),
            fill(2000, 64, true),
            Does::Refresh { shadow: 1, from: 0, to: 9000 },
            copy(3000, 6000, 100, true),
            fill(1000, 64, false),
            Does::Read { from: 3100, to: 4000, asked: false },
        ];
        assert_eq!(places(plan(&does, 2)), vec![1, 3]);
        // Two fills of the same bytes.
        assert_eq!(places(plan(&[fill(0, 64, true), fill(32, 64, true)], 1)), vec![0, 1]);
        assert_eq!(places(plan(&[fill(0, 64, false)], 1)), Vec::<usize>::new());
    }

    /// Copies and fills in the way of a taken one go with it, in levels.
    #[test]
    fn what_depends_on_a_taken_copy_goes_with_it() {
        // A copy into 1000.., a fill that reads it, a copy that reads it on.
        let does = [copy(1000, 5000, 100, true), fill(1050, 8, false), copy(7000, 1000, 100, false)];
        assert_eq!(plan(&does, 2), Ok(vec![(0, 0), (1, 1), (2, 1)]));
        // A copy that writes what a taken fill reads, after it: one level
        // up, the fill reading the bytes from before.
        let does = [fill(1000, 8, true), copy(1000, 5000, 100, false)];
        assert_eq!(plan(&does, 2), Ok(vec![(0, 0), (1, 1)]));
        // Without stage 2 a copy cannot go along.
        assert!(plan(&does, 1).is_err());
    }

    /// Everything that could make the card's order another than the CPU's
    /// refuses the lot.
    #[test]
    fn steps_in_one_anothers_way_are_refused() {
        let taken = copy(1000, 5000, 100, true);
        let refused = |other: Does| {
            assert!(plan(&[taken, other], 2).is_err(), "{other:?} after");
        };
        // A read on the CPU behind the copy of what it writes.
        refused(Does::Read { from: 900, to: 1001, asked: false });
        refused(Does::Fill { src: 1099, len: 4, asked: false, to: false });
        refused(Does::Run);
        // A texture that itself waits for flights; a fill the card cannot do.
        refused(Does::Read { from: 1, to: 2, asked: true });
        assert!(plan(&[Does::Fill { src: 1, len: 1, asked: true, to: false }], 2).is_err());
        // Into itself; copies without stage 2.
        assert!(plan(&[copy(1000, 1050, 100, true)], 2).is_err());
        assert!(plan(&[taken], 1).is_err());
        // Ahead of the copy a read on the CPU sees title memory as it is.
        assert!(plan(&[Does::Read { from: 900, to: 1001, asked: false }, taken], 2).is_ok());
        // Ends that touch are apart.
        assert_eq!(
            places(plan(&[taken, copy(900, 9000, 100, false), copy(1100, 9000, 5, false), copy(4900, 9000, 100, false)], 2)),
            vec![0]
        );
    }

    #[test]
    fn a_refresh_of_another_host_copy_is_seen() {
        let does = [Does::Refresh { shadow: 7, from: 100, to: 200 }];
        assert!(!elsewhere(&does, 7, 100, 200));
        assert!(elsewhere(&does, 8, 199, 300));
        assert!(!elsewhere(&does, 8, 200, 300));
    }

    /// A value written behind a flight, or a read-back, is in no host copy
    /// before it lands.
    #[test]
    fn what_no_host_copy_holds_is_refused() {
        let writers = [Writer { shadow: None, from: 100, to: 108, copy: false }];
        assert!(holder(&writers, 104, 120).is_err());
    }

    #[test]
    fn placed_access_checks_each_region_and_requires_a_shared_writable_destination() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
        };
        const PAGE: usize = 4096;
        // SAFETY: this test owns and then releases both pages.
        unsafe {
            let memory = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            assert!(!memory.is_null());
            let base = memory as usize;
            let mut old = 0;
            assert_ne!(VirtualProtect(memory.byte_add(PAGE), PAGE, PAGE_READONLY, &mut old), 0);
            assert!(placed_accessible(base, base + PAGE, true));
            assert!(placed_accessible(base + PAGE - 1, base + PAGE + 1, false));
            assert!(!placed_accessible(base + PAGE - 1, base + PAGE + 1, true));
            assert_ne!(VirtualFree(memory, 0, MEM_RELEASE), 0);
        }
    }

    /// The kinds the frame line tells apart.
    #[test]
    fn fills_say_whether_the_card_can_do_them() {
        assert!(!FillTo::Cpu.on_card());
        assert!(!FillTo::Root.on_card());
        assert!(!FillTo::Upload.on_card());
        let slot = FillTo::Slot { heap: 0, index: 0, held: false, buffer: None, gpu: 0, size: 256, moved: AtomicBool::new(false) };
        assert!(slot.on_card());
        assert!(matches!(slot.kind(), Kind::FillTable));
        // Not moved: nothing to point back (and no heap is looked up).
        slot.on_cpu();
    }

    /// Reads are all before writes, between two buffers and within one, and
    /// the buffers are usable in the lists that follow in the same call.
    #[test]
    fn the_card_copies_what_is_recorded() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let (a, a_data) = host.shared_buffer(1 << 16).unwrap();
        let (b, b_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: mappings of 64 KiB.
        let (a_bytes, b_bytes) =
            unsafe { (std::slice::from_raw_parts_mut(a_data, 1 << 16), std::slice::from_raw_parts_mut(b_data, 1 << 16)) };
        for (i, (x, y)) in a_bytes.iter_mut().zip(b_bytes.iter_mut()).enumerate() {
            (*x, *y) = (i as u8 ^ (i >> 8) as u8, 0xee);
        }
        let was = a_bytes.to_vec();
        let own = host.own_list().unwrap();
        // Within `a` (there and back), from `a` to `b`, and a read alone.
        record(
            true,
            &own.list.list,
            &own.between,
            &[(&a, 33, 0, 100), (&a, 2000, 256, 100), (&a, 5001, 512, 7), (&a, 9, 1024, 4)],
            &[(&a, 2000, 0, 100), (&a, 33, 256, 100), (&b, 77, 512, 7)],
        );
        // A second level, reading what the first wrote.
        record(false, &own.list.list, &own.between, &[(&b, 77, 2048, 7)], &[(&b, 1000, 2048, 7)]);
        own.list.close();
        // A list behind it that uses the buffers in other ways.
        let next = host.new_list().unwrap();
        let (out, out_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: an open list; live buffers.
        unsafe {
            next.list.CopyBufferRegion(&out, 0, &own.between, 1024, 4);
            next.list.CopyBufferRegion(&b, 4096, &a, 33, 100);
        }
        next.close();
        host.execute(&[&own.list, &next]);
        assert_eq!(a_bytes[2000..2100], was[33..133]);
        assert_eq!(a_bytes[33..133], was[2000..2100]);
        assert_eq!(b_bytes[77..84], was[5001..5008]);
        assert_eq!(b_bytes[1000..1007], was[5001..5008]);
        assert_eq!(b_bytes[4096..4196], was[2000..2100]);
        // SAFETY: a mapping of 64 KiB.
        assert_eq!(unsafe { std::slice::from_raw_parts(out_data, 4) }, &was[9..13]);
        assert!(b_bytes[..77].iter().all(|&x| x == 0xee));
        a_bytes[2000..2100].copy_from_slice(&was[2000..2100]);
        a_bytes[33..133].copy_from_slice(&was[33..133]);
        assert_eq!(a_bytes, &was[..]);
        // As the landing does: its next use records anew.
        Taken { own, steps: HashSet::new(), copied: Vec::new(), mirrors: Vec::new(), baseline: None }.dropped();
        let own = host.own_list().unwrap();
        own.list.close();
    }

    /// Run alone with VICTORY_RELAY=2 VICTORY_LATE_WAIT=1
    /// VICTORY_CARD_STEPS=2 VICTORY_CARD_STEPS_PLACED=1.
    #[test]
    #[ignore = "needs exact relay with placed card steps enabled in a process of its own"]
    fn placed_copy_and_fill_queue_behind_a_blocked_producer() {
        placed_copy_and_fill(None);
    }

    /// Also set VICTORY_CARD_STEPS_MIRRORS=1. Use the same blocked producer
    /// to keep both the placed write and the dependent title copy in flight.
    #[test]
    #[ignore = "needs exact relay, placed card steps and mirror steps in a process of its own"]
    fn a_queued_placed_copy_reaches_a_second_host_backing() {
        placed_copy_and_fill(Some(MirrorBacking::Shared));
    }

    /// Also set VICTORY_CARD_BUFFERS_MIN_KB=1 to exercise the usual VRAM
    /// upload followed by the ordered mirror copy in one submission.
    #[test]
    #[ignore = "needs exact relay, placed card steps, mirror steps and card buffers in a process of its own"]
    fn a_queued_placed_copy_reaches_a_nested_buffer_in_vram() {
        placed_copy_and_fill(Some(MirrorBacking::Device));
    }

    /// Also set VICTORY_CARD_STEPS_WRITABLE_MIRRORS=1. The VRAM copy
    /// can be read and written by the consuming submission.
    #[test]
    #[ignore = "needs writable mirror steps, placed steps and card buffers in a process of its own"]
    fn a_queued_placed_copy_reaches_a_writable_buffer_in_vram() {
        placed_copy_and_fill(Some(MirrorBacking::Writable));
    }

    #[derive(Clone, Copy)]
    enum MirrorBacking {
        Shared,
        Device,
        Writable,
    }

    fn placed_copy_and_fill(mirror_backing: Option<MirrorBacking>) {
        let Some(host) = host() else {
            return;
        };
        assert!(placed() && stage() == 2);
        assert_eq!(mirrors_on(), mirror_backing.is_some());
        let writable = matches!(mirror_backing, Some(MirrorBacking::Writable));
        assert_eq!(writable_mirrors(), writable);
        const CAP: u64 = 64 << 10;
        // A CPU-visible placed resource lets the test use the same bytes
        // from the CPU and the card, including a nonzero shadow bias.
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: CAP,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
            },
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: CAP,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut heap: Option<ID3D12Heap> = None;
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: valid descriptors and out pointers for a live device.
        let (heap, buffer, gpu) = unsafe {
            host.device.CreateHeap(&heap_desc, &mut heap).unwrap();
            let heap = heap.unwrap();
            host.device.CreatePlacedResource(&heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer).unwrap();
            let buffer = buffer.unwrap();
            buffer.Map(0, None, Some(&mut data)).unwrap();
            let gpu = buffer.GetGPUVirtualAddress();
            (heap, buffer, gpu)
        };
        const BIAS: usize = 128;
        const SRC: usize = 512;
        const DST: usize = 1024;
        // SAFETY: all test offsets are inside the live mappings.
        let title = unsafe { data.cast::<u8>().add(BIAS) };
        let start = title as usize;
        let shadow = Shadow::test_register_placed(
            crate::inplace::Placed { buffer: buffer.clone(), heap, gpu: gpu + BIAS as u64, bias: BIAS as u64 },
            start as u64,
            CAP - BIAS as u64,
        );
        let (upload, upload_data) = host.upload_buffer(CAP).unwrap();
        let (fill, fill_data) = host.shared_buffer(CAP).unwrap();
        let (out, out_data) = host.shared_buffer(CAP).unwrap();
        let expected = [0x44, 0x55, 0xa2, 0xa3, 0xa4, 0xa5, 0xaa, 0xbb];
        let producer = host.new_list().unwrap();
        shadow.gpu_writes(&producer, (start + SRC + 2) as u64, 4);
        let consumer = host.new_list().unwrap();
        let tail = host.new_list().unwrap();
        let cpu_read = host.new_list().unwrap();
        cpu_read.defer_host_read(start + DST, expected.len(), || {});
        // SAFETY: the mappings are writable and both lists are open.
        unsafe {
            std::ptr::copy_nonoverlapping(expected.as_ptr(), title.add(SRC), expected.len());
            title.add(SRC + 2).write_bytes(0, 4);
            title.add(DST - 1).write_bytes(0xcc, expected.len() + 2);
            std::ptr::copy_nonoverlapping(expected.as_ptr().add(2), upload_data, 4);
            producer.list.CopyBufferRegion(&buffer, (BIAS + SRC + 2) as u64, &upload, 0, 4);
            producer.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            consumer.defer_copy(title.add(DST), title.add(SRC), expected.len());
            consumer.defer_fill_buffer(&fill, fill_data, title.add(DST), expected.len());
            tail.list.CopyBufferRegion(&out, 0, &fill, 0, expected.len() as u64);
        }
        producer.close();
        consumer.close();
        tail.close();
        cpu_read.close();
        // Keep the producer incomplete until the submitter proves it could
        // enqueue the consumer. Release on timeout as well, so a regression
        // fails the test without hanging the process.
        let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        // SAFETY: a live test fence, signalled by the helper below.
        unsafe { host.queue.Wait(&gate, 1).unwrap() };
        let (submitted, release) = std::sync::mpsc::channel();
        let gate = std::thread::spawn(move || {
            let overlapped = release.recv_timeout(std::time::Duration::from_secs(5)).is_ok();
            // SAFETY: the fence is live and only this thread signals it.
            unsafe { gate.Signal(1).unwrap() };
            overlapped
        });
        let before = PLACED.each_ref().map(|n| n.load(Ordering::Relaxed));
        host.execute_own(&producer);
        host.execute_parts(
            vec![crate::list::Detached::ours(consumer), crate::list::Detached::ours(tail)],
            vec![0, 1],
            &[1],
        );
        let number = STARTED.load(Ordering::Acquire);
        let cpu_must_wait = late_blocked(&[&cpu_read], None) == Some(WHY_READ);
        let mirror_before = MIRRORED[0].load(Ordering::Relaxed);
        let writable_before = WRITABLE_MIRRORED[0].load(Ordering::Relaxed);
        let landed_before = COPY_BACK[1].load(Ordering::Relaxed);
        let mut mirror_waits = false;
        let mut mirror_data = None;
        const NESTED: usize = 1;
        let at = (start + DST - 1) as u64;
        if let Some(backing) = mirror_backing {
            let len = expected.len() as u64 + 2;
            let mirror = match backing {
                MirrorBacking::Shared => crate::shadow::exact(at, len).unwrap(),
                MirrorBacking::Device | MirrorBacking::Writable => {
                    // Register after starting the placed copy. The copy's
                    // writer remains the enclosing placed resource.
                    crate::shadow::register(NESTED, at, len);
                    let shadow = crate::shadow::find(at, len).unwrap();
                    assert!(shadow.carded());
                    shadow
                }
            };
            let (out, out_data) = host.shared_buffer(CAP).unwrap();
            let (fill, fill_data) = host.shared_buffer(CAP).unwrap();
            if writable {
                // Give VRAM a live hash and an earlier writer to the same
                // buffer. Its declared byte is outside the mirrored range.
                let warm = host.new_list().unwrap();
                mirror.refresh(&warm, at, 1);
                mirror.gpu_writes(&warm, at, 1);
                warm.close();
                host.execute_parts(vec![crate::list::Detached::ours(warm)], vec![0], &[]);
                assert!(mirror.card_sides().unwrap().1.is_some());
            }
            let read = host.new_list().unwrap();
            let readback = host.new_list().unwrap();
            let already_loaded = u64::from(writable);
            mirror.refresh(&read, at + already_loaded, len - already_loaded);
            let write = host.new_list().unwrap();
            mirror.gpu_writes(&write, at, len);
            // SAFETY: live mappings and buffers, with a list open to record.
            unsafe {
                read.defer_fill_buffer(&fill, fill_data, title.add(DST), expected.len());
                readback.list.CopyBufferRegion(&out, 0, &mirror.buffer, 0, len);
                readback.list.CopyBufferRegion(&out, 16, &fill, 0, expected.len() as u64);
                if writable {
                    mirror.gpu_writes(&readback, at, len);
                    readback.list.ResourceBarrier(&[transition(&mirror.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    // Change just one mirrored byte. The compare and staging
                    // baseline should attribute only this byte to the writer.
                    readback.list.CopyBufferRegion(&mirror.buffer, 3, &upload, 1, 1);
                    readback.list.ResourceBarrier(&[transition(&mirror.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
                }
            }
            read.close();
            readback.close();
            write.close();
            {
                let line = line();
                let copies = copies(&line);
                let mut writers = writers(&line.line);
                assert!(copied_read(&copies, &[&read], None));
                assert!(plan_mirrors(&[&read, &cpu_read], &copies, &writers).is_err());
                assert_eq!(plan_mirrors(&[&read, &write], &copies, &writers).is_ok(), writable);
                if writable {
                    writers.push(Writer { shadow: Some(mirror.clone()), from: start + DST, to: start + DST + 1, copy: false });
                    assert!(plan_mirrors(&[&read, &write], &copies, &writers).is_err());
                    writers.pop();
                }
                // A bottom-of-pipe write to the same bytes has no source
                // buffer to read before its flight lands.
                writers.push(Writer { shadow: None, from: start + DST, to: start + DST + 4, copy: false });
                assert!(plan_mirrors(&[&read], &copies, &writers).is_err());
            }
            host.execute_parts(
                vec![crate::list::Detached::ours(read), crate::list::Detached::ours(readback)],
                vec![0, 1],
                &[1],
            );
            let refresh = host.new_list().unwrap();
            mirror.refresh(&refresh, (start + DST) as u64, expected.len() as u64);
            mirror_waits = mirror_busy(&line(), &[&refresh]);
            mirror_data = Some((out, out_data));
        }
        let _ = submitted.send(());
        let overlapped = gate.join().unwrap();
        settle_now(WHY_SYNC);
        assert!(overlapped, "consumer waited for the producer before submitting");
        assert!(cpu_must_wait, "a CPU read must wait for the placed destination");
        assert!(FINISHED.load(Ordering::Acquire) >= number);
        assert_eq!(PLACED[0].load(Ordering::Relaxed) - before[0], 1 + u64::from(mirror_backing.is_some()));
        assert_eq!(PLACED[1].load(Ordering::Relaxed) - before[1], 1);
        // SAFETY: all GPU writes have finished and the mappings are live.
        unsafe {
            let mut final_bytes = expected;
            if writable {
                final_bytes[2] = 0xa3;
            }
            assert_eq!(std::slice::from_raw_parts(title.add(DST), expected.len()), &final_bytes);
            assert_eq!(std::slice::from_raw_parts(fill_data, expected.len()), &expected);
            assert_eq!(std::slice::from_raw_parts(out_data, expected.len()), &expected);
            assert_eq!(title.add(DST - 1).read(), 0xcc);
            assert_eq!(title.add(DST + expected.len()).read(), 0xcc);
        }
        if let Some((_out, out_data)) = mirror_data {
            assert_eq!(
                mirror_waits,
                matches!(mirror_backing, Some(MirrorBacking::Shared)),
                "only a shared mapping being written by the GPU can block a later CPU refresh"
            );
            assert_eq!(MIRRORED[0].load(Ordering::Relaxed) - mirror_before, 1);
            if writable {
                assert_eq!(WRITABLE_MIRRORED[0].load(Ordering::Relaxed) - writable_before, 1);
                assert_eq!(COPY_BACK[1].load(Ordering::Relaxed) - landed_before, 1);
            }
            // SAFETY: the queue has finished and the readback is still alive.
            unsafe {
                assert_eq!(*out_data, 0xcc);
                assert_eq!(std::slice::from_raw_parts(out_data.add(1), expected.len()), &expected);
                assert_eq!(*out_data.add(expected.len() + 1), 0xcc);
                assert_eq!(std::slice::from_raw_parts(out_data.add(16), expected.len()), &expected);
            }
        }
        if matches!(mirror_backing, Some(MirrorBacking::Device | MirrorBacking::Writable)) {
            crate::shadow::unregister(NESTED, at);
        }
        crate::shadow::unregister(0, start as u64);
    }

    /// The whole way, in a process of its own with the relay on:
    /// `VICTORY_RELAY=2 VICTORY_LATE_WAIT=1 VICTORY_CARD_STEPS=2 cargo test
    /// -p victory-gpu --lib a_copy_behind_a_flight -- --ignored
    /// --test-threads=1` (also with `VICTORY_LATE_WAIT=2`). A flight's list
    /// writes part of what the next submission's copy reads, the title wrote
    /// the rest, before the flight and while it is in the air; the copy is
    /// done on the card behind the flight, and a second one reads what the
    /// first wrote. Title memory ends as with the copies on the CPU.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_LATE_WAIT=1 VICTORY_CARD_STEPS=2 and a process of its own"]
    fn a_copy_behind_a_flight_reads_what_the_flight_wrote() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 4 << 20;
        const WRITE_WATCH: u32 = 0x20_0000;
        let Some(host) = host() else {
            return;
        };
        assert!(relay_exact() && stage() == 2, "set VICTORY_RELAY=2 VICTORY_LATE_WAIT=1 VICTORY_CARD_STEPS=2");
        // Two title buffers: in the first a copy within it, from it into the
        // second, and back.
        let (title, start) = {
            // SAFETY: memory of our own, never freed.
            let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
            assert!(!base.is_null());
            // SAFETY: `LEN` bytes just committed.
            (unsafe { std::slice::from_raw_parts_mut(base, LEN) }, base as usize)
        };
        const HALF: usize = LEN / 2;
        crate::shadow::register(0x1111, start as u64, HALF as u64);
        crate::shadow::register(0x2222, (start + HALF) as u64, HALF as u64);
        let first = crate::shadow::find(start as u64, 64).unwrap();
        let (slow_from, slow_to) = (host.uav_buffer(64 << 20).unwrap(), host.uav_buffer(64 << 20).unwrap());
        let before = DONE[1].load(Ordering::Relaxed);
        let mut lists = Vec::new();
        for round in 0..8usize {
            // The title writes; then a "shader" of a flight writes 300 bytes
            // of what the copy reads, behind some work.
            let seed = |i: usize| (i * 7 + round * 13 + i / 251) as u8;
            for (i, b) in title[4000..6000].iter_mut().enumerate() {
                *b = seed(i);
            }
            let (upload, data) = host.upload_buffer(4096).unwrap();
            for i in 0..300 {
                // SAFETY: inside the mapping.
                unsafe { data.add(i).write(0x80 | (round * 31 + i) as u8) };
            }
            let a = host.new_list().unwrap();
            first.refresh(&a, start as u64, HALF as u64);
            first.gpu_writes(&a, start as u64, HALF as u64);
            // SAFETY: an open list; live buffers.
            unsafe {
                for _ in 0..256 {
                    a.list.CopyBufferRegion(&slow_to, 0, &slow_from, 0, 64 << 20);
                }
                a.list.CopyBufferRegion(&first.buffer, 4500, &upload, 0, 300);
                a.list
                    .ResourceBarrier(&[transition(&first.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
            a.close();
            host.execute_own(&a);
            // With the flight in the air, beside what it writes.
            for (i, b) in title[5300..5400].iter_mut().enumerate() {
                *b = seed(1300 + i) ^ 0x5c;
            }
            // Into the second buffer, and within the first.
            let b = host.new_list().unwrap();
            b.defer_copy((start + HALF + 100) as *mut u8, (start + 4001) as *const u8, 1500);
            b.defer_copy((start + 900_001) as *mut u8, (start + 4400) as *const u8, 777);
            b.close();
            host.execute_own(&b);
            // What the first wrote, read by the next submission.
            let c = host.new_list().unwrap();
            c.defer_copy((start + 1_200_000) as *mut u8, (start + HALF + 100) as *const u8, 1500);
            c.close();
            let number = host.execute_own(&c);
            settle_now(WHY_SYNC);
            assert!(FINISHED.load(Ordering::Acquire) >= number);
            let wanted: Vec<u8> = (0..2000)
                .map(|i| match i {
                    500..800 => 0x80 | (round * 31 + i - 500) as u8,
                    1300..1400 => seed(i) ^ 0x5c,
                    _ => seed(i),
                })
                .collect();
            assert!(title[4000..6000] == wanted[..], "what the flight wrote, round {round}");
            assert!(title[HALF + 100..HALF + 1600] == wanted[1..1501], "the copy to the other buffer, round {round}");
            assert!(title[900_001..900_778] == wanted[400..1177], "the copy within the buffer, round {round}");
            assert!(title[1_200_000..1_201_500] == wanted[1..1501], "the copy of the copy, round {round}");
            assert!(title[HALF..HALF + 100].iter().all(|&x| x == 0));
            assert!(title[HALF + 1600..].iter().all(|&x| x == 0));
            a.keep(&upload);
            lists.extend([a, b, c]);
        }
        let done = DONE[1].load(Ordering::Relaxed) - before;
        let refused = REFUSED.lock().unwrap().clone();
        eprintln!("{done} of 24 copies were done on the card, {} submissions waited: {refused:?}", DONE[3].load(Ordering::Relaxed));
        assert!(done >= 12, "only {done} copies were done on the card");
    }

    #[test]
    fn prep_rest_card_steps_and_deferred_runs_match_default() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let run_case = |rest: bool| -> Vec<u8> {
            crate::host::with_prep_rest(rest, || {
                let (buf_a, ptr_a) = host.shared_buffer(8192).unwrap();
                let (buf_b, ptr_b) = host.shared_buffer(8192).unwrap();
                // SAFETY: 8 KiB shared mappings.
                unsafe {
                    let s_a = std::slice::from_raw_parts_mut(ptr_a, 8192);
                    let s_b = std::slice::from_raw_parts_mut(ptr_b, 8192);
                    for (i, b) in s_a.iter_mut().enumerate() {
                        *b = (i as u8).wrapping_mul(3).wrapping_add(1);
                    }
                    s_b.fill(0x55);
                }
                let l1 = host.new_list().unwrap();
                let l2 = host.new_list().unwrap();
                // Independent non-overlapping CPU fills & copies across lists.
                let fill_src: Vec<u8> = (0..4096).map(|i| (i ^ 0xA5) as u8).collect();
                l1.defer_fill(ptr_b, fill_src.as_ptr(), 1024);
                unsafe {
                    l1.list.CopyBufferRegion(&buf_b, 4096, &buf_a, 0, 1024);
                }
                l1.close();
                l2.defer_fill(unsafe { ptr_b.add(1024) }, fill_src[1024..].as_ptr(), 1024);
                unsafe {
                    l2.list.CopyBufferRegion(&buf_b, 5120, &buf_a, 1024, 1024);
                }
                l2.close();
                host.execute(&[&l1, &l2]);
                l1.keep(&buf_a);
                l2.keep(&buf_b);
                // SAFETY: 8 KiB shared mapping, GPU execution waited before returning.
                unsafe { std::slice::from_raw_parts(ptr_b, 8192).to_vec() }
            })
        };
        assert_eq!(run_case(false), run_case(true));
    }
}
