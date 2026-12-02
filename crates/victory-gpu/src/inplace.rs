//! Title memory as the card's own memory: a host heap opened on memory
//! the title already has, and a buffer placed in it, so that shaders read
//! and write the title's bytes themselves and no host copy stands between
//! (the console's one memory). This file holds the two openings Direct3D
//! has, a probe that says what this PC's driver makes of them
//! (`VICTORY_INPLACE_PROBE`), and a census of which title memory could be
//! opened.
//!
//! What the Direct3D runtime and the kernel answer, measured on this PC
//! with the software adapter (the rules are theirs, not the adapter's;
//! what the card's driver adds is what the probe is for):
//!
//! - `OpenExistingHeapFromAddress` takes the base address of a whole
//!   `VirtualAlloc` allocation and nothing inside it; every page must be
//!   committed and have one protection. Opening locks every page into the
//!   PC's memory at once (256 MiB never touched: 70 ms and 256 MB of
//!   working set).
//! - `OpenExistingHeapFromAddress1` (`ID3D12Device13`) takes any committed
//!   part of an allocation, with the same rule for its pages; parts may
//!   overlap, and the whole may be opened beside them. It also takes a
//!   committed view of a section.
//! - `OpenExistingHeapFromFileMapping` takes a section made with
//!   `SEC_COMMIT` and refuses one made with `SEC_RESERVE` (how `xmem`
//!   makes the title's page pool today). The heap is the section, not a
//!   view of it: views may be unmapped, mapped elsewhere or made
//!   read-only, and the section's handle closed, with the heap alive.
//!   Opening it locks nothing (256 MiB: 0.2 ms, no working set).
//! - The heap is a custom heap in the PC's memory (write-back pages, pool
//!   L0), shared and cross-adapter shared, 64 KiB aligned. A buffer in it
//!   must have `ALLOW_CROSS_ADAPTER`; unordered access beside it is taken.
//!   A texture must be row-major with one level. Tile mappings into such
//!   a heap are refused and REMOVE THE DEVICE: never call them.
//! - While a heap opened from an address stands, the title cannot
//!   decommit, release or protect the pages in it (`VirtualFree` and
//!   `VirtualProtect` fail with error 87), nor unmap a view in it. Pages
//!   outside the opened part are free to change.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};
use windows_sys::Win32::System::Memory as mem;

/// The unit heaps and placed buffers are cut on, and the console's page.
const K64: usize = 64 << 10;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// `VICTORY_INPLACE_PROBE`: 0 (unset) nothing; 1 the probe on memory of
/// its own at the first sweep, and the census 30 and 150 seconds later;
/// 2 also opens one part of the title's own memory for a moment at the
/// first census.
pub(crate) fn probe_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_INPLACE_PROBE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `VICTORY_INPLACE`: 0 (unset) off. 1: a window of title memory outside
/// buffers that lies in private memory committed whole is not copied: a
/// part of the title's allocation is opened as a host heap and the window
/// is a buffer placed over it ([`place_for`]). 2: title buffers too,
/// except the big ones in the card's memory.
///
/// What stage 1 covers is private memory (`XMemVirtualAlloc`'s). View
/// memory (the page pool) is turned down here: its section is made
/// reserved, which the host refuses, and what a view shows changes when
/// the title maps pages.
///
/// What it assumes, for 2: nothing reads title memory that a submission
/// not yet run writes through such a buffer. With every submission waited
/// for (the default) that holds; with `VICTORY_LATE_WAIT` it does not,
/// since the flights' rules know shader writes only by the ranges copies
/// declare. Do not combine 2 with late wait.
///
/// shortcut: while a window is in place the title cannot decommit, free
/// or protect its pages (the call fails with error 87; the probe shows
/// it). The title's heaps are allocated once and kept, and nothing of the
/// kind was seen; [`title_memory_freeing`] is there for the runtime to
/// call before such a call once it takes them over.
pub(crate) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_INPLACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// `VICTORY_PAGE_LOTS`: 0 (unset) off. 1: the title's physical page pool
/// is made committed (`SEC_COMMIT`, by the runtime, which falls back to a
/// reserved section if Windows will not commit it) and each of its
/// sections is opened whole as one host heap, once. A title buffer or a
/// window whose mapped pages lie in one such section in order (the same
/// address less offset for every view), holes allowed, is a buffer placed
/// over that heap at their offset: the card reads and writes the title's
/// own pages, with no copy, no refresh and no copy-back, whatever
/// [`level`] says for buffers. A hole's page must be shown by no other
/// view (the card's writes there reach nothing the title sees); mapping
/// pages into a hole lets the buffer go ([`title_memory_freeing`]). 2:
/// also the big buffers otherwise kept in the card's memory.
///
/// What it assumes is what [`level`] 2 assumes: not with
/// `VICTORY_LATE_WAIT`. 2 is wrong as it stands (characters' faces drawn
/// black or shiny, and slower): big buffers the card writes in place while
/// other views of the same pages keep copies.
///
/// shortcut: on this PC's AMD driver the commit of sections opened as heaps
/// is not given back when the process ends (some 6 GB a run, until Windows
/// restarts; restarting the display driver does not free it). Off by
/// default for that.
pub fn page_lots() -> u8 {
    static LOTS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LOTS.get_or_init(|| std::env::var("VICTORY_PAGE_LOTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Page lots: placed now (count, bytes), placed since the start, sections
/// opened, asks turned down (not one section in order, a hole shown
/// elsewhere, a section not committed), refused by the host.
static LOTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The heaps opened on the title's committed sections, by section handle.
struct LotHeap(usize, ID3D12Heap);
// SAFETY: a heap may be used from any thread.
unsafe impl Send for LotHeap {}

static LOT_HEAPS: Mutex<Vec<LotHeap>> = Mutex::new(Vec::new());

fn lot_heaps() -> std::sync::MutexGuard<'static, Vec<LotHeap>> {
    LOT_HEAPS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The heap on committed section `section`, opened at its first use.
fn lot_heap(device: &ID3D12Device, section: usize) -> windows::core::Result<ID3D12Heap> {
    let section = if crate::pages::enabled() {
        crate::pages::section_handle(section).unwrap_or(section)
    } else {
        section
    };
    lot_heap_by_handle(device, section)
}

pub(crate) fn lot_heap_by_handle(device: &ID3D12Device, section: usize) -> windows::core::Result<ID3D12Heap> {
    let mut heaps = lot_heaps();
    if let Some(had) = heaps.iter().find(|h| h.0 == section) {
        return Ok(had.1.clone());
    }
    let heap = open(device, From::Section(section))?;
    heaps.push(LotHeap(section, heap.clone()));
    LOTS[4].fetch_add(1, Ordering::Relaxed);
    tracing::info!(section = format_args!("{section:#x}"), "page lots: a section of the title's pages opened whole as a host heap");
    Ok(heap)
}

/// Why a stretch is no lot: its views are not one section in order, a
/// hole's page is shown elsewhere, the section is not committed.
#[derive(Debug, PartialEq, Eq)]
enum NoLot {
    Scattered,
    HoleShown,
    Reserved,
}

/// The section of the 64 KiB-aligned stretch `[at, at + bytes)` and the
/// offset of `at` in it, when every title view in the stretch shows one
/// committed section in order and the pages no view shows here are shown
/// by none elsewhere. `Ok(None)`: no view in the stretch.
fn lot_in(v: &Views, at: usize, bytes: usize) -> Result<Option<(usize, u64)>, NoLot> {
    let end = at.saturating_add(bytes);
    let first = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, view)| (*base, *view));
    let mut lot: Option<(usize, i128)> = None;
    for (base, (_, section, offset)) in first.into_iter().chain(v.views.range(at.saturating_add(1)..end).map(|(base, view)| (*base, *view))) {
        let delta = base as i128 - i128::from(offset);
        match lot {
            None => lot = Some((section, delta)),
            Some(had) if had == (section, delta) => {}
            Some(_) => return Err(NoLot::Scattered),
        }
    }
    let Some((section, delta)) = lot else {
        return Ok(None);
    };
    let Some(&(_, size, committed)) = v.sections.iter().find(|s| s.0 == section) else {
        return Err(NoLot::Reserved);
    };
    if !committed {
        return Err(NoLot::Reserved);
    }
    let Ok(offset) = u64::try_from(at as i128 - delta) else {
        return Err(NoLot::Scattered);
    };
    if offset.saturating_add(bytes as u64) > size || !offset.is_multiple_of(K64 as u64) {
        return Err(NoLot::Scattered);
    }
    // The holes: their pages of the section must be shown nowhere.
    let mut page = at;
    while page < end {
        match v.views.range(..=page).next_back() {
            Some((&base, &(n, _, _))) if base + n > page => page = base + n,
            _ => {
                if v.pages.contains_key(&(section, offset + (page - at) as u64)) {
                    return Err(NoLot::HoleShown);
                }
                page += K64;
            }
        }
    }
    Ok(Some((section, offset)))
}

/// `[start, start + len)` placed over its page lot ([`page_lots`]);
/// `None` if it is none or the host refused.
fn place_lot(start: u64, len: u64) -> Option<Placed> {
    let at = start & !(K64 as u64 - 1);
    let bytes = (start + len.max(1)).next_multiple_of(K64 as u64) - at;
    let found = lot_in(&views(), at as usize, bytes as usize);
    let (section, offset) = match found {
        Ok(Some(lot)) => lot,
        Ok(None) => return None,
        Err(why) => {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                let v = views();
                let shown: Vec<String> = v
                    .views
                    .range(..at as usize + bytes as usize)
                    .rev()
                    .take_while(|(base, view)| **base + view.0 > at as usize)
                    .take(12)
                    .map(|(base, (n, section, offset))| format!("{base:#x}+{n:#x}={section:#x}@{offset:#x}"))
                    .collect();
                tracing::info!(start = format_args!("{start:#x}"), len, ?why, views = ?shown, "page lots: no lot");
            }
            let k = match why { NoLot::Scattered => 5, NoLot::HoleShown => 6, NoLot::Reserved => 7 };
            LOTS[k].fetch_add(1, Ordering::Relaxed);
            return None;
        }
    };
    let host = crate::host::host()?;
    // The card may write the title's bytes: guards over them must not
    // take them as unchanged.
    crate::watch::writing(at as usize, bytes as usize);
    let placed = lot_heap(&host.device, section).and_then(|heap| {
        let buffer = place(&host.device, &heap, offset, bytes)?;
        Ok((heap, buffer))
    });
    match placed {
        Ok((heap, buffer)) => {
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
            LOTS[2].fetch_add(1, Ordering::Relaxed);
            LOTS[3].fetch_add(len, Ordering::Relaxed);
            let count = LOTS[2].load(Ordering::Relaxed);
            if count <= 8 || count.is_power_of_two() {
                tracing::info!(count, start = format_args!("{start:#x}"), len, offset = format_args!("{offset:#x}"), "page lots: title memory placed over its section");
            }
            Some(Placed { buffer, heap, gpu, bias: start - at })
        }
        Err(e) => {
            if STATS[5].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "page lots: the host refused a buffer over a section: a copy instead");
            }
            None
        }
    }
}

/// The most title memory in place at once, in bytes
/// (`VICTORY_INPLACE_MB`, 4096): opening locks the pages into the PC's
/// memory, also those the title never touched.
fn most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_INPLACE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4096) << 20)
}

/// In place now: windows and their bytes, title buffers and their bytes;
/// then, since the start: asks turned down because the memory is a view
/// or not private memory committed whole, because the host refused,
/// because of [`most`]; and what was let go because its memory changed.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Why title memory was turned down, as (count, bytes) pairs: view memory
/// with holes, view memory scattered over sections or places, view memory
/// of another kind, a run whose aligned stretch was not one run or could
/// not be mapped again, private memory not committed whole.
static WHY: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// A buffer placed over title memory, and its heap.
pub(crate) struct Placed {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) heap: ID3D12Heap,
    /// The host GPU address of the title memory's first byte.
    pub(crate) gpu: u64,
    /// Bytes from the buffer's first byte to the title memory's first.
    pub(crate) bias: u64,
}

/// Opens the 64 KiB pages that hold title memory `[start, start + len)`
/// as a heap of their own and places one buffer over all of them. `Err`
/// with nothing if the memory is not private memory committed whole
/// (nothing was asked of the host), with the host's error if it refused.
pub(crate) fn place_part(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, Option<windows::core::Error>> {
    let at = start & !(K64 as u64 - 1);
    let bytes = (start + len.max(1)).next_multiple_of(K64 as u64) - at;
    if !private_whole(at as usize, bytes as usize) {
        say_not_whole(at as usize, bytes as usize);
        return Err(None);
    }
    let heap = open(device, From::Part(at as usize, bytes as usize)).map_err(Some)?;
    let buffer = place(device, &heap, 0, bytes).map_err(Some)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Placed { buffer, heap, gpu, bias: start - at })
}

/// Title memory `[start, start + len)` in place, for a window outside
/// buffers or a title buffer, if [`level`] asks for it and the memory can
/// be opened; `None` leaves the caller to make a copy, as before.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    let placed = place_for_now(start, len, window);
    // The card reads and writes these bytes where they are: never a page
    // copied to video memory (`crate::pages::vram`).
    if placed.is_some() {
        crate::pages::vram::note_written(start, len);
    }
    placed
}

fn place_for_now(start: u64, len: u64, window: bool) -> Option<Placed> {
    if page_lots() > 0
        && let Some(placed) = place_lot(start, len)
    {
        let at = if window { 0 } else { 2 };
        STATS[at].fetch_add(1, Ordering::Relaxed);
        STATS[at + 1].fetch_add(len, Ordering::Relaxed);
        return Some(placed);
    }
    if level() < if window { 1 } else { 2 } {
        return None;
    }
    // View memory: known from the runtime without asking Windows.
    let run = match cover(start as usize, len as usize) {
        Cover::None => None,
        Cover::Run(section, offset) if stretch_on() => Some((section, offset)),
        other => {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            let k = match other { Cover::Holes => 0, Cover::Scattered => 1, _ => 2 };
            WHY[k * 2].fetch_add(1, Ordering::Relaxed);
            WHY[k * 2 + 1].fetch_add(len, Ordering::Relaxed);
            return None;
        }
    };
    if STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed) + len > most() {
        STATS[6].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let placed = match run {
        Some((section, offset)) => place_view_run(&host.device, start, len, section, offset),
        None => place_part(&host.device, start, len),
    };
    match placed {
        Ok(placed) => {
            let at = if window { 0 } else { 2 };
            STATS[at].fetch_add(1, Ordering::Relaxed);
            STATS[at + 1].fetch_add(len, Ordering::Relaxed);
            Some(placed)
        }
        Err(None) => {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            let k = if run.is_some() { 3 } else { 4 };
            WHY[k * 2].fetch_add(1, Ordering::Relaxed);
            WHY[k * 2 + 1].fetch_add(len, Ordering::Relaxed);
            None
        }
        Err(Some(e)) => {
            if STATS[5].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "title memory not opened in place: a copy instead");
            }
            None
        }
    }
}

/// Whether title memory the title shows through its own views (the page
/// pool: one 64 KiB view at a time, each its own allocation, which the host
/// cannot open as one heap) is put in place when the range is one run of one
/// section (`VICTORY_STRETCH=0` turns it off): the run is mapped once more,
/// whole, at an address of ours and the host heap is opened there. The same
/// pages, so nothing is copied and nothing comes back; the title's views
/// stay as they are.
/// shortcut: the view of ours is never unmapped (a heap holds it while it
/// lives, and the window may outlive the title's views); it costs address
/// space and keeps those pages of the section alive.
fn stretch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STRETCH").is_none_or(|v| v != "0"))
}

/// [`place_part`] for view memory: `[start, start + len)` is one run of
/// `section` from `offset` (the offset of `start`) on.
fn place_view_run(device: &ID3D12Device, start: u64, len: u64, section: usize, offset: u64) -> Result<Placed, Option<windows::core::Error>> {
    let at = start & !(K64 as u64 - 1);
    let bytes = (start + len.max(1)).next_multiple_of(K64 as u64) - at;
    let from = offset.checked_sub(start - at).ok_or(None)?;
    // The whole 64 KiB-aligned stretch must be the same run.
    if cover(at as usize, bytes as usize) != Cover::Run(section, from) {
        return Err(None);
    }
    // SAFETY: a section the runtime told us of (alive while the title has
    // views of it); the stretch lies inside it.
    let view = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, (from >> 32) as u32, from as u32, bytes as usize) };
    if view.Value.is_null() {
        if STATS[5].load(Ordering::Relaxed) < 8 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                start = format_args!("{start:#x}"),
                bytes,
                "a run of view memory could not be mapped again"
            );
        }
        return Err(None);
    }
    let ours = view.Value as usize;
    // Read-only guards over the title's bytes would refuse the GPU's writes.
    crate::watch::writing(at as usize, bytes as usize);
    let opened = open(device, From::Part(ours, bytes as usize)).and_then(|heap| {
        let buffer = place(device, &heap, 0, bytes)?;
        Ok((heap, buffer))
    });
    match opened {
        Ok((heap, buffer)) => {
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
            static COUNT: AtomicU64 = AtomicU64::new(0);
            let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
            if count <= 16 || count.is_power_of_two() {
                tracing::info!(count, start = format_args!("{start:#x}"), bytes, "view memory in place through a view of ours");
            }
            Ok(Placed { buffer, heap, gpu, bias: start - at })
        }
        Err(e) => {
            // SAFETY: our view, used by nothing.
            unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: view.Value }) };
            Err(Some(e))
        }
    }
}

/// Something placed elsewhere (`crate::port`) in the same form: counted as
/// [`place_for`] counts, so that [`gone`] takes it off again.
pub(crate) fn counted(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_add(1, Ordering::Relaxed);
    STATS[at + 1].fetch_add(bytes, Ordering::Relaxed);
}

/// What [`place_for`] gave is gone.
pub(crate) fn gone(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_sub(1, Ordering::Relaxed);
    STATS[at + 1].fetch_sub(bytes, Ordering::Relaxed);
}

/// Title memory `[at, at + len)` is about to show something else, or the
/// title is about to decommit, free or protect it: what is in place there
/// is let go (the tables forget it; its heap goes when the last list and
/// slot that hold it do). Called for memory the runtime maps anew; for
/// the runtime to call before the title's own `VirtualFree` once it takes
/// that call over.
pub fn title_memory_freeing(at: usize, len: usize) {
    // Renderer port 1's regions there: no longer what the title shows.
    crate::port::forget(at, len);
    if STATS[0].load(Ordering::Relaxed) + STATS[2].load(Ordering::Relaxed) == 0 {
        return;
    }
    let gone = crate::shadow::in_place_let_go(at as u64, len as u64);
    STATS[7].fetch_add(gone, Ordering::Relaxed);
}

pub(crate) fn has_copy(at: usize, len: usize) -> bool {
    crate::port::touches(at, len)
        || ((STATS[0].load(Ordering::Relaxed) + STATS[2].load(Ordering::Relaxed) != 0)
            && crate::watch::inplace_covers(at, len))
}

/// The line of what is in place, every ten seconds while [`level`] is on.
fn say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    tracing::info!(
        "title memory in place: {} windows {} MB, {} title buffers {} MB (no copy, no refresh, no copy-back); turned down: {} view memory or not private memory committed whole, \
         {} refused by the host, {} over VICTORY_INPLACE_MB; {} let go because their memory changed",
        s[0],
        s[1] >> 20,
        s[2],
        s[3] >> 20,
        s[4],
        s[5],
        s[6],
        s[7]
    );
    if page_lots() > 0 {
        let l: Vec<u64> = LOTS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        tracing::info!(
            "page lots: {} sections opened whole; {} placed since the start ({} MB asked); turned down: {} not one section in order, {} a hole shown elsewhere, {} section not committed",
            l[4],
            l[2],
            l[3] >> 20,
            l[5],
            l[6],
            l[7]
        );
    }
    let w: Vec<u64> = WHY.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    tracing::info!(
        "title memory turned down, by why (asks, MB): view memory with holes {} {}, scattered {} {}, other {} {}; a run not mappable {} {}; private not committed whole {} {}",
        w[0], w[1] >> 20, w[2], w[3] >> 20, w[4], w[5] >> 20, w[6], w[7] >> 20, w[8], w[9] >> 20
    );
}

/// What a heap is opened on.
pub(crate) enum From {
    /// A whole `VirtualAlloc` allocation, by its base address.
    Region(usize),
    /// A committed part of one: address and bytes.
    Part(usize, usize),
    /// A section made with `SEC_COMMIT`, by its handle.
    Section(usize),
}

/// Opens a heap on memory the process has.
pub(crate) fn open(device: &ID3D12Device, from: From) -> windows::core::Result<ID3D12Heap> {
    // SAFETY: the calls take an address or a handle and check both
    // themselves; a refusal is an error code.
    unsafe {
        match from {
            From::Region(at) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromAddress(at as *const c_void),
            From::Part(at, bytes) => device.cast::<ID3D12Device13>()?.OpenExistingHeapFromAddress1(at as *const c_void, bytes),
            From::Section(handle) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromFileMapping(HANDLE(handle as *mut c_void)),
        }
    }
}

pub(crate) fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// A buffer of `size` bytes at `offset` (a multiple of 64 KiB) of an
/// opened heap, which shaders may read and write, in the common state.
pub(crate) fn place(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let mut placed: Option<ID3D12Resource> = None;
    // The heap is cross-adapter shared, so the buffer must say so too.
    let flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // SAFETY: plain creation in a live heap.
    unsafe { device.CreatePlacedResource(heap, offset, &buffer_desc(size, flags), D3D12_RESOURCE_STATE_COMMON, None, &mut placed)? };
    placed.ok_or_else(windows::core::Error::empty)
}

// The title's views of its physical pages, as the runtime maps them: the
// census needs them to say which view memory is one run of a section (one
// placed buffer could show it) and which is scattered pages.

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// By section and byte offset of a 64 KiB page: the address of that
    /// page in every view that shows it. A write through one view of a
    /// page is a write of the bytes every other view shows
    /// (`crate::watch` guards them all).
    pages: BTreeMap<(usize, u64), Vec<usize>>,
    /// Sections by handle: bytes, and whether made committed.
    sections: Vec<(usize, u64, bool)>,
    /// Writable views of registered physical sections, by section handle.
    landing: BTreeMap<usize, LandingView>,
}

static VIEWS: Mutex<Views> =
    Mutex::new(Views { views: BTreeMap::new(), pages: BTreeMap::new(), sections: Vec::new(), landing: BTreeMap::new() });

fn views() -> std::sync::MutexGuard<'static, Views> {
    VIEWS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The runtime made a section of `bytes` for physical pages; `committed`
/// if with `SEC_COMMIT` (only such a section can be opened as a heap).
pub fn title_memory_section(section: usize, bytes: u64, committed: bool) {
    if crate::pages::enabled() {
        crate::pages::register_section(section, bytes, committed);
    }
    lot_heaps().retain(|h| h.0 != section);
    let mut v = views();
    v.landing.remove(&section);
    v.sections.retain(|s| s.0 != section);
    v.sections.push((section, bytes, committed));
}

/// Drops a section record and its landing view. A test that opened a real
/// section calls this before `CloseHandle`, so a reused handle value is not
/// matched later.
#[cfg(test)]
pub(crate) fn forget_title_section(section: usize) {
    lot_heaps().retain(|h| h.0 != section);
    let mut v = views();
    v.landing.remove(&section);
    v.sections.retain(|s| s.0 != section);
}

struct LandingView(usize);

impl Drop for LandingView {
    fn drop(&mut self) {
        if self.0 != 0 {
            // SAFETY: this owned view is only used while VIEWS is locked.
            unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: self.0 as _ }) };
        }
    }
}

/// Use a writable view of the physical block, beside the title's write guard.
/// The runtime removes recorded views before unmapping them and adds them after
/// committing them. Holding VIEWS pins that record and its backing even during
/// remapping. The callback only touches the alternate view and scratch memory.
pub(crate) fn with_landing_view<T>(
    address: usize,
    len: usize,
    anytime: bool,
    use_view: impl FnOnce(usize) -> Option<T>,
) -> Option<(T, Vec<usize>)> {
    let block = address / K64;
    if len > K64 - address % K64 || !crate::watch::landing_guarded(block) {
        return None;
    }
    let _reading = if anytime {
        None
    } else {
        Some(crate::watch::title_memory_reading_now(address, len)?)
    };
    let mut v = views();
    let Cover::Run(section, offset) = cover_in(&v.views, address, len) else { return None };
    let &(_, bytes, _) = v.sections.iter().find(|s| s.0 == section)?;
    if offset.checked_add(len as u64)? > bytes || offset % K64 as u64 != (address % K64) as u64 {
        return None;
    }
    let page_offset = offset - (address % K64) as u64;
    let shown = v.pages.get(&(section, page_offset))?;
    if shown.len() > crate::watch::MANY_VIEWS {
        return None;
    }
    let aliases = shown.iter().map(|at| at / K64).collect();
    let view = v.landing.entry(section).or_insert_with(|| {
        // SAFETY: the runtime holds the section handle for each recorded
        // view and commits its pages before publishing that view.
        LandingView(unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, 0, 0, bytes as usize) }.Value as usize)
    });
    if view.0 == 0 {
        return None;
    }
    Some((use_view(view.0 + offset as usize)?, aliases))
}

/// Since the start: reads of title memory done through the section's own
/// view ([`read_through_section`]), and their bytes.
pub(crate) static SECTION_READS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Copies title memory `[src, src + len)` into `dst` through a view of the
/// physical pages of our own, when the title shows all of it as one run of
/// one section: a plain copy, no kernel call. The title's own views are
/// mapped anew at every change of mapping, so a copy through them (the
/// kernel's `ReadProcessMemory`) faults each page it touches first, and the
/// faults and the kernel's copy wait for the lock of the address space the
/// title's mapping calls take: while the world loaded, run 293 copied
/// 171-361 MB a frame in 0.5-1.7 s of CPU while each mapping call took
/// 150-1900 us. The section's own view stays mapped for good, so its pages
/// fault once. False (nothing copied) for memory that is not such a run.
/// The views' lock is held through the copy: the runtime takes it to
/// record a view it maps or forget one it unmaps, so the pages read are
/// the ones the title shows at `src` for the whole copy.
pub(crate) fn read_through_section(src: usize, dst: *mut u8, len: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return false;
    }
    crate::vram_pages::ensure_cpu(src, len);
    let mut v = views();
    let Cover::Run(section, offset) = cover_in(&v.views, src, len) else {
        return false;
    };
    let Some(&(_, bytes, _)) = v.sections.iter().find(|s| s.0 == section) else {
        return false;
    };
    if offset.checked_add(len as u64).is_none_or(|end| end > bytes) {
        return false;
    }
    let view = v.landing.entry(section).or_insert_with(|| {
        // SAFETY: the runtime holds the section handle for each recorded
        // view and commits its pages before publishing that view.
        LandingView(unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, 0, 0, bytes as usize) }.Value as usize)
    });
    if view.0 == 0 {
        return false;
    }
    // A copy that fails where a page cannot be read (a page the views say
    // is shown but that is not committed) instead of faulting: the caller
    // then asks the kernel, as before.
    crate::safecopy::install();
    // SAFETY: the section's view holds all of `[offset, offset + len)` and
    // stays mapped while the views' lock is held; a page of it that cannot
    // be read fails the copy; `dst` is the caller's `len` writable bytes.
    if !unsafe { crate::safecopy::copy(dst, (view.0 + offset as usize) as *const u8, len) } {
        return false;
    }
    SECTION_READS[0].fetch_add(1, Relaxed);
    SECTION_READS[1].fetch_add(len as u64, Relaxed);
    true
}

fn landing_bytes(v: &mut Views, section: usize) -> Option<(*mut u8, u64)> {
    let &(_, bytes, _) = v.sections.iter().find(|s| s.0 == section)?;
    let view = v.landing.entry(section).or_insert_with(|| {
        LandingView(unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, 0, 0, bytes as usize) }.Value as usize)
    });
    if view.0 == 0 {
        return None;
    }
    Some((view.0 as *mut u8, bytes))
}

/// One page of section `section` at `offset`, into `dst`. Does not read GPU memory.
pub(crate) fn copy_section(section: usize, offset: u64, dst: *mut u8, len: usize) -> bool {
    if section == 0 || len == 0 || dst.is_null() {
        return false;
    }
    let mut v = views();
    let Some((base, bytes)) = landing_bytes(&mut v, section) else {
        return false;
    };
    if offset.checked_add(len as u64).is_none_or(|end| end > bytes) {
        return false;
    }
    crate::safecopy::install();
    unsafe { crate::safecopy::copy(dst, base.add(offset as usize), len) }
}

/// Writes the byte runs `runs` (offset, length) of `src` into section
/// `section` at `offset`, and no other byte, so a byte the CPU stored and the
/// card did not change keeps the CPU's value. Every view of the page sees it.
pub(crate) fn merge_section(section: usize, offset: u64, src: &[u8], runs: &[(usize, usize)]) -> bool {
    if section == 0 || src.is_empty() {
        return false;
    }
    let mut v = views();
    let Some((base, bytes)) = landing_bytes(&mut v, section) else {
        return false;
    };
    if offset.checked_add(src.len() as u64).is_none_or(|end| end > bytes) {
        return false;
    }
    crate::safecopy::install();
    // SAFETY: every run lies inside `src`, and the section view covers
    // `[offset, offset + src.len())` while the views lock is held.
    runs.iter().all(|&(at, len)| {
        at.checked_add(len).is_some_and(|end| end <= src.len())
            && unsafe { crate::safecopy::copy(base.add(offset as usize + at), src.as_ptr().add(at), len) }
    })
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    let began = std::time::Instant::now();
    struct Timed(std::time::Instant);
    impl Drop for Timed {
        fn drop(&mut self) {
            crate::watch::REMAP_NOTES[1]
                .fetch_add(self.0.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let _timed = Timed(began);
    {
        let mut v = views();
        v.views.insert(at, (len, section, offset));
        for k in 0..len.div_ceil(K64) {
            v.pages.entry((section, offset + (k * K64) as u64)).or_default().push(at + k * K64);
        }
    }
    // This view is writable from now on: a guard over the same bytes at
    // another view must look at them again, and the pages are noted written
    // there (`crate::watch`).
    crate::watch::views_mapped(at, section, offset, len);
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    let mut v = views();
    if v.views.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    let first = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, _)| *base);
    let gone: Vec<usize> = first.into_iter().chain(v.views.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
    for base in gone {
        let Some((bytes, section, offset)) = v.views.remove(&base) else {
            continue;
        };
        for k in 0..bytes.div_ceil(K64) {
            let key = (section, offset + (k * K64) as u64);
            if let Some(pages) = v.pages.get_mut(&key) {
                let page = base + k * K64;
                pages.retain(|&shown| shown != page);
                if pages.is_empty() {
                    v.pages.remove(&key);
                }
            }
        }
        if v.landing.contains_key(&section) && v.pages.range((section, 0)..=(section, u64::MAX)).next().is_none() {
            v.landing.remove(&section);
        }
    }
}

/// The title views that overlap `[start, end)`, as `(address, bytes)`.
pub(crate) fn views_between(start: usize, end: usize) -> Vec<(usize, usize)> {
    if start >= end {
        return Vec::new();
    }
    let v = views();
    let mut out = Vec::new();
    if let Some((&base, &(bytes, _, _))) = v.views.range(..=start).next_back()
        && base + bytes > start
    {
        out.push((base, bytes));
    }
    for (&base, &(bytes, _, _)) in v.views.range(start.saturating_add(1)..end) {
        out.push((base, bytes));
    }
    out
}

/// The address of the 64 KiB page shown at `page` in every title view that
/// shows it, `page`'s own address included; empty if `page` is not a view.
pub(crate) fn pages_of(page: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(bytes, section, offset))) = v.views.range(..=page).next_back() else {
        return Vec::new();
    };
    let within = page.wrapping_sub(base);
    if within >= bytes || !within.is_multiple_of(K64) {
        return Vec::new();
    }
    v.pages.get(&(section, offset + within as u64)).cloned().unwrap_or_default()
}

/// The title views that show any of the physical bytes `[offset, offset +
/// len)` of `section`, as `(address, bytes)` ranges in address order; not
/// those of a page shown in very many views (`MANY_VIEWS`).
pub(crate) fn views_of_section(section: usize, offset: u64, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let v = views();
    let end = offset.saturating_add(len as u64);
    let mut pages: Vec<usize> = Vec::new();
    let mut at = offset - offset % K64 as u64;
    while at < end {
        if let Some(shown) = v.pages.get(&(section, at))
            && shown.len() <= crate::watch::MANY_VIEWS
        {
            pages.extend(shown.iter().copied());
        }
        match at.checked_add(K64 as u64) {
            Some(next) => at = next,
            None => break,
        }
    }
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for page in pages {
        match runs.last_mut() {
            Some((first, bytes)) if *first + *bytes == page => *bytes += K64,
            _ => runs.push((page, K64)),
        }
    }
    runs
}

/// Physical backing, clipped to the virtual range being changed. A split
/// Windows view may still show the same section bytes on either side.
#[derive(Clone, Copy)]
pub(crate) struct PhysicalSpan {
    start: usize,
    end: usize,
    section: usize,
    offset: u64,
}

pub(crate) fn physical_spans(range: &std::ops::Range<usize>) -> Vec<PhysicalSpan> {
    if range.is_empty() {
        return Vec::new();
    }
    let v = views();
    let search = v
        .views
        .range(..=range.start)
        .next_back()
        .map_or(range.start, |(&at, _)| at);
    v.views
        .range(search..range.end)
        .filter_map(|(&base, &(size, section, offset))| {
            let start = range.start.max(base);
            let end = range.end.min(base.saturating_add(size));
            (start < end).then_some(PhysicalSpan {
                start,
                end,
                section,
                offset: offset + (start - base) as u64,
            })
        })
        .collect()
}

/// Walk the union of the old and new view boundaries without enumerating
/// pages. A temporary unmap followed by restoring the same backing is valid.
pub(crate) fn physical_changes(
    mut old: &[PhysicalSpan],
    mut new: &[PhysicalSpan],
    mut changed: impl FnMut(std::ops::Range<usize>),
) {
    let mut at = old
        .first()
        .into_iter()
        .chain(new.first())
        .map(|s| s.start)
        .min()
        .unwrap_or(0);
    while !old.is_empty() || !new.is_empty() {
        let interval = |list: &[PhysicalSpan]| match list.first() {
            Some(s) if s.start <= at => {
                (s.end, Some((s.section, s.offset + (at - s.start) as u64)))
            }
            Some(s) => (s.start, None),
            None => (usize::MAX, None),
        };
        let (old_end, old_bytes) = interval(old);
        let (new_end, new_bytes) = interval(new);
        let end = old_end.min(new_end);
        if old_bytes != new_bytes {
            changed(at..end);
        }
        if old.first().is_some_and(|s| s.end == end) {
            old = &old[1..];
        }
        if new.first().is_some_and(|s| s.end == end) {
            new = &new[1..];
        }
        at = end;
    }
}

#[cfg(test)]
#[test]
fn physical_replacement_keeps_the_unchanged_neighbors_of_a_split_view() {
    let span = |start, end, section, offset| PhysicalSpan {
        start,
        end,
        section,
        offset,
    };
    let old = [span(100, 400, 1, 1000)];
    let split = [
        span(100, 200, 1, 1000),
        span(200, 300, 2, 0),
        span(300, 400, 1, 1200),
    ];
    let mut changed = Vec::new();
    physical_changes(&old, &split, |r| changed.push(r));
    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0], 200..300);
    changed.clear();
    physical_changes(&split, &split, |r| changed.push(r));
    assert!(changed.is_empty());
    let shifted = [span(100, 400, 1, 2000)];
    physical_changes(&old, &shifted, |r| changed.push(r));
    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0], 100..400);
}

/// How the views cover `[at, at + len)`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Cover {
    /// No view holds its first byte.
    None,
    /// Views hold a part of it only.
    Holes,
    /// Views hold all of it, from more than one place.
    Scattered,
    /// All of it is one run of one section: the section and the offset of
    /// `at` in it.
    Run(usize, u64),
}

fn cover_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, len: usize) -> Cover {
    let end = at + len.max(1);
    let Some((&base, &(bytes, section, offset))) = views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at) else {
        return Cover::None;
    };
    let first = (section, offset + (at - base) as u64);
    let (mut reached, mut one) = (base + bytes, true);
    while reached < end {
        let Some(&(bytes, s, o)) = views.get(&reached) else {
            return Cover::Holes;
        };
        one &= s == first.0 && o == first.1 + (reached - at) as u64;
        reached += bytes;
    }
    if one { Cover::Run(first.0, first.1) } else { Cover::Scattered }
}

/// The longest run of the title's views (one after another in memory and
/// in their section alike) that holds `[at, end)`, cut to `[lo, hi)`: its
/// start and bytes. `None` if no single run holds it. For a window whose
/// cell has holes: the part of it that can be put in place.
pub(crate) fn run_around(at: u64, end: u64, lo: u64, hi: u64) -> Option<(u64, u64)> {
    let v = views();
    let (at, end, lo, hi) = (at as usize, end as usize, lo as usize, hi as usize);
    let (&first, &(n, section, offset)) = v.views.range(..=at).next_back()?;
    if first + n <= at {
        return None;
    }
    // Up from the view holding `at`.
    let (mut stop, mut next) = (first + n, offset + n as u64);
    while stop < hi {
        match v.views.get(&stop) {
            Some(&(n, s, o)) if s == section && o == next => (stop, next) = (stop + n, o + n as u64),
            _ => break,
        }
    }
    if stop < end {
        return None;
    }
    // And down from it.
    let (mut start, mut from) = (first, offset);
    while start > lo {
        match v.views.range(..start).next_back() {
            Some((&a, &(n, s, o))) if a + n == start && s == section && o + n as u64 == from => (start, from) = (a, o),
            _ => break,
        }
    }
    let (start, stop) = (start.max(lo), stop.min(hi));
    (start <= at && stop >= end).then_some((start as u64, (stop - start) as u64))
}

/// The whole stretch of views around `[at, at + len)` that follow one
/// another in memory and in one section alike, if the range is one run of a
/// section ([`Cover::Run`]): its first address, its bytes, the section and
/// the offset of its first byte in it.
pub(crate) fn stretch(at: usize, len: usize) -> Option<(usize, usize, usize, u64)> {
    stretch_in(&views().views, at, len)
}

fn stretch_in(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, len: usize) -> Option<(usize, usize, usize, u64)> {
    let Cover::Run(section, offset) = cover_in(views, at, len) else {
        return None;
    };
    // Every view of the stretch has the same address less section offset.
    let delta = at as i128 - i128::from(offset);
    let follows = |a: usize, s: usize, o: u64| s == section && a as i128 - i128::from(o) == delta;
    let (&first, &(n, _, _)) = views.range(..=at).next_back()?;
    let mut start = first;
    for (&a, &(n, s, o)) in views.range(..first).rev() {
        if a + n != start || !follows(a, s, o) {
            break;
        }
        start = a;
    }
    let mut stop = first + n;
    for (&a, &(n, s, o)) in views.range(first + 1..) {
        if a != stop || !follows(a, s, o) {
            break;
        }
        stop = a + n;
    }
    Some((start, stop - start, section, (start as i128 - delta) as u64))
}

/// [`Cover`] of `[at, at + len)` by the title's views as they are now.
pub(crate) fn cover(at: usize, len: usize) -> Cover {
    cover_in(&views().views, at, len)
}

/// Whether `[at, at + len)` is private memory, all committed and
/// read-write: what [`From::Part`] takes. One question to Windows (it
/// walks the page tables to the end of the pages that share the first
/// one's state: a millisecond in the title's big blocks, so ask when a
/// copy is made, not when it is used).
pub(crate) fn private_whole(at: usize, len: usize) -> bool {
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == mem::MEM_COMMIT
        && info.Type == mem::MEM_PRIVATE
        && info.Protect == mem::PAGE_READWRITE
        && (info.BaseAddress as usize).saturating_add(info.RegionSize) >= at.saturating_add(len)
}

/// What Windows says of memory [`private_whole`] turned down, for the first
/// 24 asks: whether it is private, committed, its protection and how far
/// the first page's state reaches.
fn say_not_whole(at: usize, len: usize) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) >= 24 {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    let views = views_between(at, at + len).len();
    tracing::info!(
        at = format_args!("{at:#x}"),
        len,
        queried = n != 0,
        state = format_args!("{:#x}", info.State),
        kind = format_args!("{:#x}", info.Type),
        protect = format_args!("{:#x}", info.Protect),
        allocation_protect = format_args!("{:#x}", info.AllocationProtect),
        region = format_args!("{:#x}+{:#x}", info.BaseAddress as usize, info.RegionSize),
        allocation = format_args!("{:#x}", info.AllocationBase as usize),
        title_views = views,
        "title memory not private memory committed whole: what Windows says"
    );
}

fn hr<T>(result: &windows::core::Result<T>) -> String {
    match result {
        Ok(_) => "ok".to_owned(),
        Err(e) => format!("REFUSED {:#010x} ({})", e.code().0, e.message().trim()),
    }
}

/// A queue, a list and a fence of the probe's own on `device`: nothing of
/// the host's submissions is touched.
pub(crate) struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    done: u64,
    event: HANDLE,
}

impl Drop for Rig {
    fn drop(&mut self) {
        // SAFETY: our event.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.event);
        }
    }
}

impl Rig {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Rig> {
        // SAFETY: plain creation of objects of our own.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Rig { device: device.clone(), queue, allocator, list, fence, done: 0, event })
        }
    }

    /// Records with `record`, runs it and waits (ten seconds at most).
    fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> windows::core::Result<()> {
        // SAFETY: our own list and queue, one run at a time.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            record(&self.list);
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.done += 1;
            self.queue.Signal(&self.fence, self.done)?;
            self.fence.SetEventOnCompletion(self.done, self.event)?;
            if WaitForSingleObject(self.event, 10_000).0 != 0 {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
            self.device.GetDeviceRemovedReason()
        }
    }

    fn committed(&self, kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(size, D3D12_RESOURCE_FLAG_NONE), state, None, &mut buffer)?
        };
        buffer.ok_or_else(windows::core::Error::empty)
    }

    /// What the GPU reads of `size` bytes of `resource` from `offset`.
    pub(crate) fn fetch(&mut self, resource: &ID3D12Resource, offset: u64, size: usize) -> windows::core::Result<Vec<u8>> {
        let back = self.committed(D3D12_HEAP_TYPE_READBACK, size as u64, D3D12_RESOURCE_STATE_COPY_DEST)?;
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(&back, 0, resource, offset, size as u64) })?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds `size` bytes until unmapped.
        unsafe {
            back.Map(0, None, Some(&mut data))?;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), size).to_vec();
            back.Unmap(0, None);
            Ok(bytes)
        }
    }

    /// The GPU writes `bytes` at `offset` of `resource` (a copy).
    pub(crate) fn store(&mut self, resource: &ID3D12Resource, offset: u64, bytes: &[u8]) -> windows::core::Result<()> {
        let up = self.committed(D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds the buffer's bytes until unmapped.
        unsafe {
            up.Map(0, None, Some(&mut data))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
            up.Unmap(0, None);
        }
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(resource, offset, &up, 0, bytes.len() as u64) })
    }

    /// A compute shader stores, through a root unordered-access view at
    /// `gpu`, the sum of the buffer's first two words in its third.
    fn shade(&mut self, gpu: u64) -> windows::core::Result<()> {
        const SOURCE: &str = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b : register(u0);\n[RootSignature(RS)]\n[numthreads(1, 1, 1)]\nvoid main() { b.Store(8, b.Load(0) + b.Load(4)); }\n";
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; then the
        // blob's own bytes, which hold the root signature too.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("inplace"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None)?;
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        // SAFETY: an open list of ours; the view names a live buffer.
        self.run(|list| unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, gpu);
            list.Dispatch(1, 1, 1);
        })
    }

    /// Milliseconds the card takes to copy `bytes` of `from` into its own
    /// memory, the best of three.
    fn copy_ms(&mut self, from: &ID3D12Resource, bytes: u64) -> windows::core::Result<f64> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut to: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON, None, &mut to)?
        };
        let to = to.ok_or_else(windows::core::Error::empty)?;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = std::time::Instant::now();
            // SAFETY: two live buffers of `bytes` bytes or more.
            self.run(|list| unsafe { list.CopyBufferRegion(&to, 0, from, 0, bytes) })?;
            best = best.min(started.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(best)
    }
}

fn fill(at: *mut u8, len: usize, seed: u8) {
    for i in 0..len {
        // SAFETY: the caller's own committed memory of `len` bytes.
        unsafe { at.add(i).write((i as u8).wrapping_mul(31).wrapping_add(seed)) };
    }
}

fn same(at: *const u8, bytes: &[u8]) -> bool {
    // SAFETY: the caller's own committed memory of that length.
    unsafe { std::slice::from_raw_parts(at, bytes.len()) == bytes }
}

/// The process's working set in MB.
fn working_set_mb() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut counters, counters.cb) };
    counters.WorkingSetSize as u64 >> 20
}

/// What the probe found. The lines are the whole account; the flags are
/// what the stages build on.
#[derive(Default)]
pub(crate) struct Probe {
    pub(crate) lines: Vec<String>,
    /// A part of private, write-watched memory opens, a buffer in it shows
    /// the memory's bytes to the GPU, also those the CPU wrote afterwards.
    pub(crate) part_reads: bool,
    /// What the GPU writes there (a copy, and a shader through unordered
    /// access) the CPU reads at the memory's address.
    pub(crate) part_writes: bool,
    /// The same two for a committed section, through a view of it.
    pub(crate) section_reads: bool,
    pub(crate) section_writes: bool,
    /// The section's heap outlives the view: the GPU's write with no view
    /// mapped shows in a view mapped afterwards.
    pub(crate) section_outlives_views: bool,
    /// A section made with `SEC_RESERVE` (as `xmem` makes the page pool)
    /// was refused.
    pub(crate) reserved_section_refused: bool,
}

/// Tries the openings on memory of the probe's own, made the way `xmem`
/// makes title memory, with a queue of its own on `device`; `memory`
/// gives the card's memory account (`Host::video_memory`) where there is
/// one. Nothing of the title's is touched. `mb` is the size of the cost
/// measurement (0 leaves it out).
pub(crate) fn probe(device: &ID3D12Device, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) -> Probe {
    let mut p = Probe::default();
    let mut rig = match Rig::new(device) {
        Ok(rig) => rig,
        Err(e) => {
            p.lines.push(format!("no queue of its own: {e}"));
            return p;
        }
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query that fills our structure.
    let _ = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) };
    p.lines.push(format!(
        "the device: ID3D12Device3 {}, ID3D12Device13 {} (parts of an allocation); cross-adapter row-major textures {}; heap tier {}",
        device.cast::<ID3D12Device3>().is_ok(),
        device.cast::<ID3D12Device13>().is_ok(),
        options.CrossAdapterRowMajorTextureSupported.as_bool(),
        options.ResourceHeapTier.0
    ));
    // SAFETY: memory of the probe's own, made and released here; every
    // address used lies inside it.
    unsafe {
        private(&mut p, &mut rig);
        section(&mut p, &mut rig);
        if mb > 0 {
            cost(&mut p, &mut rig, memory, mb);
        }
    }
    p.lines.push(format!(
        "VERDICT: private memory in place: reads {}, writes {}; the page pool's section in place: reads {}, writes {}, whatever the views do {}; \
         a reserved section is refused {} (the pool must be made committed to be opened)",
        p.part_reads, p.part_writes, p.section_reads, p.section_writes, p.section_outlives_views, p.reserved_section_refused
    ));
    p
}

fn describe(heap: &ID3D12Heap) -> String {
    // SAFETY: a plain query.
    let d = unsafe { heap.GetDesc() };
    format!(
        "heap of {} KiB: type {} (4 = custom), CPU pages {} (3 = write-back), pool {} (1 = the PC's memory), alignment {}, flags {:#x} (0x1 shared, 0x20 cross-adapter, 0x200 write watch, 0x400 shader atomics)",
        d.SizeInBytes >> 10,
        d.Properties.Type.0,
        d.Properties.CPUPageProperty.0,
        d.Properties.MemoryPoolPreference.0,
        d.Alignment,
        d.Flags.0
    )
}

/// Private memory, reserved as `xmem` reserves the title's heaps
/// (committed, read-write, write-watched): a part of it opened.
unsafe fn private(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 64 * K64;
    // SAFETY (the whole function): the allocation below, `SIZE` bytes.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if base.is_null() {
            p.lines.push("private memory: none to try with".to_owned());
            return;
        }
        // The part: 16 pages from the 16th on.
        let (at, bytes) = (base.add(16 * K64), 16 * K64);
        let whole = open(&rig.device, From::Region(base as usize));
        p.lines.push(format!("private memory, the whole allocation (OpenExistingHeapFromAddress): {}", hr(&whole)));
        drop(whole);
        let opened = open(&rig.device, From::Part(at as usize, bytes));
        p.lines.push(format!("private memory, a part of it (OpenExistingHeapFromAddress1): {}", hr(&opened)));
        if let Ok(heap) = &opened {
            p.lines.push(format!("  {}", describe(heap)));
            let placed = place(&rig.device, heap, K64 as u64, 4 * K64 as u64);
            p.lines.push(format!("  a buffer placed in it (cross-adapter, unordered access): {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = at.add(K64);
                fill(memory, 4 * K64, 1);
                let first = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                fill(memory, 4 * K64, 77);
                let second = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                p.part_reads = first && second;
                p.lines.push(format!("  the GPU reads the memory's bytes: {first}; and those the CPU wrote afterwards, with no call in between: {second}"));
                mem::ResetWriteWatch(base.cast(), SIZE);
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x5a).collect();
                let copied = rig.store(buffer, 4096, &new).is_ok() && same(memory.add(4096), &new);
                let (mut found, mut count, mut granularity) = ([0usize; 64], 64usize, 0u32);
                let watched = mem::GetWriteWatch(0, base.cast(), SIZE, found.as_mut_ptr().cast(), &mut count, &mut granularity) == 0;
                memory.cast::<[u32; 3]>().write([40, 2, 0]);
                let shaded = rig.shade(buffer.GetGPUVirtualAddress());
                let shader = shaded.is_ok() && memory.cast::<[u32; 3]>().read()[2] == 42;
                p.part_writes = copied && shader;
                p.lines.push(format!(
                    "  the CPU reads at the memory's address what the GPU wrote: by a copy {copied}; by a shader through unordered access {shader} ({}); \
                     write watching saw {} of the copy's 16 pages{}",
                    hr(&shaded),
                    if watched { count } else { 0 },
                    if watched { "" } else { " (the asking failed)" }
                ));
            }
            // What the title can still do with the pages while the heap stands.
            let mut old = 0;
            let protect_in = mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
            if protect_in {
                mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READWRITE, &mut old);
            }
            let decommit_in = mem::VirtualFree(at.add(9 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            let decommit_out = mem::VirtualFree(base.add(40 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            p.lines.push(format!(
                "  with the heap standing, the title's own calls: read-only inside the part {protect_in}, decommit inside {decommit_in}, decommit outside {decommit_out} \
                 (false inside means the heap must go before the title frees or guards those pages)"
            ));
            drop(placed);
        }
        drop(opened);
        let freed = mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0;
        p.lines.push(format!("  released after the heap went: {freed}"));
    }
}

/// A section and a view of it in a placeholder, as `xmem` maps physical
/// pages: reserved (as it is made today) and committed.
unsafe fn section(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 32 * K64;
    // SAFETY (the whole function): the sections, placeholder and views
    // made below.
    unsafe {
        let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let reserved = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_RESERVE, 0, SIZE as u32, std::ptr::null());
        if !reserved.is_null() {
            let opened = open(&rig.device, From::Section(reserved as usize));
            p.reserved_section_refused = opened.is_err();
            p.lines.push(format!("a section made reserved, as the page pool is today (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
            drop(opened);
            windows_sys::Win32::Foundation::CloseHandle(reserved);
        }
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, SIZE as u32, std::ptr::null());
        let hole = mem::VirtualAlloc2(process, std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
        if handle.is_null() || hole.is_null() {
            p.lines.push("a committed section: none to try with".to_owned());
            return;
        }
        // Pages 4..12 of the section at the placeholder's start.
        mem::VirtualFree(hole.cast(), 8 * K64, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
        let view = mem::MapViewOfFile3(handle, process, hole.cast(), (4 * K64) as u64, 8 * K64, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
        let opened = open(&rig.device, From::Section(handle as usize));
        p.lines.push(format!("a section made committed (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
        let mut unmapped = false;
        if let (Ok(heap), false) = (&opened, view.Value.is_null()) {
            p.lines.push(format!("  {}", describe(heap)));
            // The section's page 5 is the view's second page.
            let placed = place(&rig.device, heap, 5 * K64 as u64, 2 * K64 as u64);
            p.lines.push(format!("  a buffer placed at the section's offset of a view's pages: {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = hole.add(K64);
                fill(memory, 2 * K64, 3);
                p.section_reads = rig.fetch(buffer, 0, 2 * K64).is_ok_and(|got| same(memory, &got));
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x33).collect();
                p.section_writes = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The guard of `watch.rs`: the view read-only.
                let mut old = 0;
                let guarded = mem::VirtualProtect(memory.cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x44).collect();
                let through = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The view goes; the GPU writes; another view shows it.
                unmapped = mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x55).collect();
                let stored = rig.store(buffer, 0, &new).is_ok();
                let other = mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, (5 * K64) as u32, K64);
                p.section_outlives_views = unmapped && stored && !other.Value.is_null() && same(other.Value.cast(), &new);
                p.lines.push(format!(
                    "  the GPU reads the view's bytes {}; the CPU reads through the view what the GPU wrote {}; the view made read-only under the heap {guarded}, \
                     and the GPU writes it all the same {through}; the view unmapped under the heap {unmapped}, the GPU's write then shows in a view mapped afterwards {}",
                    p.section_reads, p.section_writes, p.section_outlives_views
                ));
                if !other.Value.is_null() {
                    mem::UnmapViewOfFile(other);
                }
            }
        }
        drop(opened);
        if !unmapped && !view.Value.is_null() {
            mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER);
        }
        windows_sys::Win32::Foundation::CloseHandle(handle);
        // The placeholder was split in two: each half is released.
        mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
        mem::VirtualFree(hole.add(8 * K64).cast(), 0, mem::MEM_RELEASE);
    }
}

/// What opening costs, on `mb` MB each of private memory never touched
/// and of a committed section never touched: the time, the working set,
/// the card's account of the PC's memory shared with it; and how fast the
/// card copies out of such a heap against a shared buffer of today's kind.
unsafe fn cost(p: &mut Probe, rig: &mut Rig, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) {
    let bytes = mb << 20;
    let shared = || memory().map_or(0, |m| m[3] >> 20);
    let ms = |speed: Option<f64>| speed.map_or("?".to_owned(), |ms| format!("{ms:.1}"));
    // SAFETY (the whole function): the allocation and the section below.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), bytes, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if !base.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Part(base as usize, bytes));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of private memory never touched: {}; opened in {took:.1} ms; working set {set} -> {} MB; shared with the card {account} -> {} MB; \
                 the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, (bytes as u64 >> 32) as u32, bytes as u32, std::ptr::null());
        if !handle.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Section(handle as usize));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let (set_opened, account_opened) = (working_set_mb(), shared());
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of a committed section never touched: {}; opened in {took:.1} ms; working set {set} -> {set_opened} -> after the card read all of it {} MB; \
                 shared with the card {account} -> {account_opened} -> {} MB; the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            windows_sys::Win32::Foundation::CloseHandle(handle);
        }
        // Today's kind of host copy, for the comparison.
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let made = rig.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(bytes as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        );
        if let (Ok(()), Some(buffer)) = (made, buffer) {
            let speed = rig.copy_ms(&buffer, bytes as u64).ok();
            p.lines.push(format!("cost, for comparison: the card copies {mb} MB out of a shared buffer of today's kind in {} ms", ms(speed)));
        }
    }
}

// The census: which of the title memory that has host copies today could
// be opened, and by which opening.

/// Counts and bytes by kind, in the order of [`KINDS`].
#[derive(Default, Clone, Copy)]
struct Tally([(u64, u64); 6]);

const KINDS: [&str; 6] = [
    "private, committed whole (a part can be opened)",
    "view memory, one run of a section (one placed buffer)",
    "view memory, scattered pages",
    "view memory with unmapped pages",
    "private but not committed whole, or guarded",
    "other",
];

fn kind_of(at: usize, len: usize, known: &mut Vec<(usize, usize)>) -> usize {
    match cover(at, len) {
        Cover::Run(..) => return 1,
        Cover::Scattered => return 2,
        Cover::Holes => return 3,
        Cover::None => {}
    }
    let end = at + len;
    if known.iter().any(|&(from, to)| from <= at && end <= to) {
        return 0;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    if n == 0 {
        return 5;
    }
    let reach = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    if info.Type == mem::MEM_PRIVATE && info.State == mem::MEM_COMMIT && info.Protect == mem::PAGE_READWRITE {
        known.push((info.BaseAddress as usize, reach));
        return if reach >= end { 0 } else { 4 };
    }
    match info.Type {
        mem::MEM_PRIVATE => 4,
        mem::MEM_MAPPED => 3,
        _ => 5,
    }
}

/// The census lines for `spans` (start, bytes, whether a window outside
/// buffers).
fn census_of(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let mut known = Vec::new();
    let (mut buffers, mut windows) = (Tally::default(), Tally::default());
    for &(start, len, window) in spans {
        let kind = kind_of(start as usize, len as usize, &mut known);
        let tally = if window { &mut windows } else { &mut buffers };
        tally.0[kind].0 += 1;
        tally.0[kind].1 += len;
    }
    let mut lines = Vec::new();
    for (name, tally) in [("title buffers", buffers), ("windows outside buffers", windows)] {
        let all = tally.0.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        lines.push(format!("census, {name}: {} of {} MB", all.0, all.1 >> 20));
        for (kind, &(n, bytes)) in KINDS.iter().zip(&tally.0) {
            if n > 0 {
                lines.push(format!("census,   {kind}: {n} of {} MB", bytes >> 20));
            }
        }
    }
    let v = views();
    let (count, bytes) = (v.views.len(), v.views.values().map(|view| view.0 as u64).sum::<u64>());
    let pages = v.views.values().filter(|view| view.0 == K64).count();
    let big = v.views.values().map(|view| view.0).max().unwrap_or(0);
    lines.push(format!(
        "census, the title's views of physical pages: {count} of {} MB; {pages} of them one 64 KiB page; the longest {} MB",
        bytes >> 20,
        big >> 20
    ));
    for &(_, bytes, committed) in &v.sections {
        lines.push(format!(
            "census, a section of {} MB, {}",
            bytes >> 20,
            if committed { "committed: it can be opened as one heap" } else { "reserved: refused as a heap until it is made with SEC_COMMIT" }
        ));
    }
    lines
}

/// With [`probe_level`] 2: one part of the title's own private memory
/// (the start of the biggest such title buffer, 4 MiB at most) is opened
/// for a moment, a buffer placed, 64 KiB read by the GPU and compared
/// with what the CPU reads there (the title may be writing it meanwhile:
/// the count of equal bytes is given), and all of it released. While the
/// heap stands (milliseconds) a `VirtualFree` of the title's on those
/// pages would fail.
fn real_part(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let Some(host) = crate::host::host() else {
        return Vec::new();
    };
    let mut known = Vec::new();
    let found = spans
        .iter()
        .filter(|s| !s.2 && s.1 >= 2 * K64 as u64)
        .filter(|s| kind_of(s.0 as usize, s.1 as usize, &mut known) == 0)
        .max_by_key(|s| s.1);
    let Some(&(start, len, _)) = found else {
        return vec!["the title's memory: no title buffer in private, committed memory to try".to_owned()];
    };
    let at = (start as usize).next_multiple_of(K64);
    let bytes = ((start + len) as usize).saturating_sub(at).min(4 << 20) & !(K64 - 1);
    if bytes == 0 || !private_whole(at, bytes) {
        return vec!["the title's memory: the buffer found holds no whole 64 KiB page that is still committed".to_owned()];
    }
    let mut lines = Vec::new();
    let (set, started) = (working_set_mb(), std::time::Instant::now());
    let opened = open(&host.device, From::Part(at, bytes));
    lines.push(format!(
        "the title's memory, {} KiB at {at:#x} (of the title buffer {start:#x}+{len:#x}): {}; in {:.1} ms; working set {set} -> {} MB",
        bytes >> 10,
        hr(&opened),
        started.elapsed().as_secs_f64() * 1000.0,
        working_set_mb()
    ));
    if let Ok(heap) = &opened {
        let placed = place(&host.device, heap, 0, bytes as u64);
        lines.push(format!("  a buffer placed over it: {}", hr(&placed)));
        if let (Ok(buffer), Ok(mut rig)) = (&placed, Rig::new(&host.device)) {
            let mut before = vec![0u8; K64];
            crate::host::copy_mapped(before.as_mut_ptr(), at as *const u8, K64, false);
            let got = rig.fetch(buffer, 0, K64);
            let mut after = vec![0u8; K64];
            crate::host::copy_mapped(after.as_mut_ptr(), at as *const u8, K64, false);
            match got {
                Ok(got) => {
                    let equal = (0..K64).filter(|&i| got[i] == before[i] || got[i] == after[i]).count();
                    let zeros = got.iter().filter(|&&b| b == 0).count();
                    lines.push(format!(
                        "  the GPU read 64 KiB of the title's own bytes: {equal} of {K64} equal to what the CPU read just before or just after ({zeros} of them zero)"
                    ));
                }
                Err(e) => lines.push(format!("  the GPU's read failed: {e}")),
            }
        }
    }
    lines
}

/// Called once a second by the thread that submits, before a submission
/// (`host::sweep`): with [`probe_level`], the probe at the first call, the
/// census (on a thread of its own: it asks Windows about every copy) 30
/// and 150 seconds later.
pub(crate) fn tick() {
    if level() > 0 || page_lots() > 0 {
        say();
    }
    if probe_level() == 0 {
        return;
    }
    static STARTED: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms().max(1);
    let started = match STARTED.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            let Some(host) = crate::host::host() else {
                return;
            };
            let mb = std::env::var("VICTORY_INPLACE_PROBE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64usize);
            let took = std::time::Instant::now();
            let probe = probe(&host.device, &|| host.video_memory(), mb.min(1024));
            for line in &probe.lines {
                tracing::info!("in place probe: {line}");
            }
            tracing::info!("in place probe: took {:.0} ms", took.elapsed().as_secs_f64() * 1000.0);
            now
        }
        Err(started) => started,
    };
    let due = match DONE.load(Ordering::Relaxed) {
        0 => now >= started + 30_000,
        1 => now >= started + 150_000,
        _ => false,
    };
    if due {
        let which = DONE.fetch_add(1, Ordering::Relaxed);
        std::thread::spawn(move || {
            let spans = crate::shadow::spans();
            for line in census_of(&spans) {
                tracing::info!("in place {line}");
            }
            if which == 0 && probe_level() >= 2 {
                for line in real_part(&spans) {
                    tracing::info!("in place probe: {line}");
                }
            }
        });
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The stretch around a run: views on both sides that follow in memory
    /// and in the section, up to a view from elsewhere or a gap.
    #[test]
    fn a_stretch_is_the_views_around_a_run_that_follow_in_the_section() {
        let mut views = BTreeMap::new();
        let at = 0x7_2000_0000usize;
        // From elsewhere in the section, just below.
        views.insert(at - K64, (K64, 9, 40 * K64 as u64));
        for (k, n) in [(0usize, 2usize), (2, 3), (5, 1)] {
            views.insert(at + k * K64, (n * K64, 9, ((10 + k) * K64) as u64));
        }
        // Next in memory, of another section; then a gap.
        views.insert(at + 6 * K64, (K64, 8, 16 * K64 as u64));
        views.insert(at + 8 * K64, (K64, 9, 18 * K64 as u64));
        let whole = Some((at, 6 * K64, 9, 10 * K64 as u64));
        assert_eq!(stretch_in(&views, at + 3 * K64 + 5, 10), whole);
        assert_eq!(stretch_in(&views, at, 6 * K64), whole);
        assert_eq!(stretch_in(&views, at + 5 * K64, 2 * K64), None, "into the other section");
        assert_eq!(stretch_in(&views, at + 6 * K64, K64), Some((at + 6 * K64, K64, 8, 16 * K64 as u64)));
        assert_eq!(stretch_in(&views, at + 7 * K64, K64), None, "the gap");
    }

    /// Views as the runtime tells them: a range inside one view, or over
    /// views that continue each other in one section, is one run; over
    /// views from elsewhere it is scattered; over a gap it has holes.
    #[test]
    fn views_say_what_one_placed_buffer_could_show() {
        let mut views = BTreeMap::new();
        let at = 0x7_0000_0000usize;
        views.insert(at, (4 * K64, 9, 16 * K64 as u64));
        // Continues the first in the section.
        views.insert(at + 4 * K64, (2 * K64, 9, 20 * K64 as u64));
        // Follows in address, from elsewhere in the section.
        views.insert(at + 6 * K64, (K64, 9, 3 * K64 as u64));
        // After a gap of one page.
        views.insert(at + 8 * K64, (K64, 9, 4 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 2 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 5 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at, 7 * K64), Cover::Scattered);
        assert_eq!(cover_in(&views, at + 6 * K64, 3 * K64), Cover::Holes);
        assert_eq!(cover_in(&views, at + 7 * K64, K64), Cover::None);
        assert_eq!(cover_in(&views, at - K64, 2 * K64), Cover::None);
    }

    /// What the runtime forgets when memory is mapped anew.
    #[test]
    fn the_run_around_an_ask_is_cut_to_its_cell_and_stops_at_a_gap() {
        // Fake addresses far from anything real; views of one section that
        // follow one another, then one out of order, then a hole.
        let at = 0x6d00_0000_0000usize;
        title_memory_view(at, 2 * K64, 91, 0);
        title_memory_view(at + 2 * K64, K64, 91, 2 * K64 as u64);
        title_memory_view(at + 3 * K64, K64, 91, 7 * K64 as u64);
        let cell = (at as u64, at as u64 + 16 * K64 as u64);
        // An ask in the first run: the run, three views long.
        assert_eq!(run_around(at as u64 + 100, at as u64 + 200, cell.0, cell.1), Some((at as u64, 3 * K64 as u64)));
        // Cut to the cell.
        assert_eq!(
            run_around(at as u64 + K64 as u64 + 8, at as u64 + K64 as u64 + 16, at as u64 + K64 as u64, cell.1),
            Some((at as u64 + K64 as u64, 2 * K64 as u64))
        );
        // Across the break in the section: no single run.
        assert_eq!(run_around(at as u64 + 3 * K64 as u64 - 8, at as u64 + 3 * K64 as u64 + 8, cell.0, cell.1), None);
        // In the hole after the last view.
        assert_eq!(run_around(at as u64 + 5 * K64 as u64, at as u64 + 5 * K64 as u64 + 1, cell.0, cell.1), None);
        views_gone(at, 4 * K64);
        assert_eq!(run_around(at as u64 + 100, at as u64 + 200, cell.0, cell.1), None);
    }

    #[test]
    fn remapped_memory_forgets_its_views() {
        let at = 0x7_4000_0000usize;
        title_memory_view(at, 4 * K64, 77, 0);
        title_memory_view(at + 4 * K64, K64, 77, 4 * K64 as u64);
        assert_eq!(cover(at, 5 * K64), Cover::Run(77, 0));
        // One page inside the first view goes: the whole view is forgotten
        // (the runtime maps and tells again what stays of it).
        views_gone(at + K64, K64);
        assert_eq!(cover(at, K64), Cover::None);
        assert_eq!(cover(at + 4 * K64, K64), Cover::Run(77, 4 * K64 as u64));
        views_gone(at + 4 * K64, K64);
        assert_eq!(cover(at + 4 * K64, K64), Cover::None);
    }

    /// Only private memory committed whole, read-write, is taken for a part.
    #[test]
    fn only_private_memory_committed_whole_is_a_part() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE, mem::PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert!(!private_whole(base as usize, K64), "reserved only");
            mem::VirtualAlloc(base.cast(), 4 * K64, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert!(private_whole(base as usize, 4 * K64));
            assert!(private_whole(base as usize + K64, 2 * K64));
            assert!(!private_whole(base as usize, 5 * K64), "reaches into the reserved half");
            let mut old = 0;
            mem::VirtualProtect(base.cast(), K64, mem::PAGE_READONLY, &mut old);
            assert!(!private_whole(base as usize, 2 * K64), "a guarded page");
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    pub(crate) fn warp() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: plain DXGI queries and device creation on the software
        // adapter; a card is never opened.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                return None;
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            device
        }
    }

    /// The probe, whole, on the software adapter: the same calls the card
    /// gets. The runtime's and the kernel's rules hold there; the card's
    /// driver is what a run with `VICTORY_INPLACE_PROBE=1` adds.
    #[test]
    fn warp_probe_opens_title_like_memory_and_the_gpu_sees_its_bytes() {
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            eprintln!("no ID3D12Device13 here: parts of an allocation cannot be opened");
            return;
        }
        let probe = probe(&device, &|| None, 4);
        for line in &probe.lines {
            eprintln!("in place probe: {line}");
        }
        assert!(probe.part_reads, "the GPU reads private memory in place");
        assert!(probe.part_writes, "GPU writes land in private memory");
        assert!(probe.section_reads && probe.section_writes, "a committed section in place");
        assert!(probe.section_outlives_views, "the section's heap does not depend on views");
        assert!(probe.reserved_section_refused, "a reserved section is refused");
    }

    /// Stage 1's own call on the software adapter: a title buffer that
    /// begins and ends off the 64 KiB lines is placed over its pages, the
    /// GPU reads the buffer's bytes at the offset the views use, and its
    /// write lands at the title's address. Memory that is not committed
    /// whole is turned down without asking the host.
    #[test]
    fn warp_a_title_buffer_in_place_shows_its_bytes_at_its_offset() {
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            return;
        }
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
            let (start, len) = (base as u64 + K64 as u64 + 0x1230, 2 * K64 as u64 + 5);
            let placed = place_part(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x1230);
            assert_eq!(placed.gpu, placed.buffer.GetGPUVirtualAddress() + 0x1230);
            assert_eq!(placed.buffer.GetDesc().Width, 3 * K64 as u64, "the pages that hold the buffer");
            let mut rig = Rig::new(&device).unwrap();
            fill(start as *mut u8, len as usize, 7);
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(same(start as *const u8, &got), "the GPU reads the title buffer's bytes");
            rig.store(&placed.buffer, placed.bias + 16, &[0xa5; 64]).unwrap();
            assert!(same((start + 16) as *const u8, &[0xa5; 64]), "the GPU's write is at the title's address");
            drop(placed);
            // Half of it decommitted: turned down, the host not asked.
            assert_ne!(mem::VirtualFree(base.add(2 * K64).cast(), K64, mem::MEM_DECOMMIT), 0);
            assert!(matches!(place_part(&device, start, len), Err(None)));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    /// The census names each kind of memory.
    #[test]
    fn census_tells_private_memory_from_views() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as u64;
            let view = 0x7_8000_0000u64;
            title_memory_view(view as usize, 2 * K64, 5, 0);
            title_memory_view(view as usize + 2 * K64, K64, 5, 9 * K64 as u64);
            let lines = census_of(&[(base, 2 * K64 as u64, false), (base + 4 * K64 as u64, K64 as u64, true), (view, K64 as u64, true), (view, 3 * K64 as u64, false)]);
            let text = lines.join("\n");
            assert!(text.contains("census, title buffers: 2 of"), "{text}");
            assert!(text.contains("census,   private, committed whole (a part can be opened): 1 of"), "{text}");
            assert!(text.contains("census,   view memory, scattered pages: 1 of"), "{text}");
            assert!(text.contains("census,   view memory, one run of a section (one placed buffer): 1 of"), "{text}");
            views_gone(view as usize, 3 * K64);
            mem::VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }
}

/// How big a committed section the card opens as one heap
/// (`cargo test --release -p victory-gpu lot_sizes -- --ignored --nocapture`).
#[cfg(test)]
mod lot_size_probe {
    use super::*;

    #[test]
    #[ignore = "opens big sections on the real card"]
    fn lot_sizes() {
        let Some(host) = crate::host::host() else {
            return;
        };
        for mb in [256u64, 1024, 2048, 3072, 4000, 4096, 4160, 6236] {
            let bytes = mb << 20;
            // SAFETY: plain section creation.
            let handle = unsafe {
                mem::CreateFileMappingW(windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, (bytes >> 32) as u32, bytes as u32, std::ptr::null())
            };
            if handle.is_null() {
                eprintln!("{mb} MB: no section ({})", std::io::Error::last_os_error());
                continue;
            }
            let opened = open(&host.device, From::Section(handle as usize));
            let placed = opened.as_ref().ok().map(|heap| {
                let first = place(&host.device, heap, 0, 64 << 20).map(|_| ()).map_err(|e| e.code());
                let last = place(&host.device, heap, bytes - (64 << 20), 64 << 20).map(|_| ()).map_err(|e| e.code());
                (first, last)
            });
            eprintln!("{mb} MB: open {:?}, placed first/last 64 MB {:?}", opened.as_ref().map(|_| ()).map_err(|e| e.code()), placed);
            drop(opened);
            // SAFETY: our handle.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };
        }
    }
}

/// Whether one `ByteAddressBuffer` SRV and `RWByteAddressBuffer` UAV raw view
/// over a whole `SEC_COMMIT` section work with SM 6.6 `ResourceDescriptorHeap`
/// (`VICTORY_D3D12_WARP=1 cargo test -p victory-gpu raw_view_over_whole_section -- --ignored --nocapture`).
#[cfg(test)]
mod raw_view_probe {
    use super::*;
    use std::path::{Path, PathBuf};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;

    const CS_SOURCE: &str = r#"
cbuffer Args : register(b0) {
    uint srv_idx;
    uint uav_idx;
    uint out_idx;
    uint mode;
    uint view_offset;
    uint xor_mask;
};

[numthreads(1, 1, 1)]
void main() {
    RWByteAddressBuffer out_buf = ResourceDescriptorHeap[out_idx];
    if (mode == 0) {
        ByteAddressBuffer srv = ResourceDescriptorHeap[srv_idx];
        out_buf.Store(0, srv.Load(view_offset));
    } else {
        RWByteAddressBuffer uav = ResourceDescriptorHeap[uav_idx];
        uint v = uav.Load(view_offset);
        out_buf.Store(4, v);
        uav.Store(view_offset, v ^ xor_mask);
    }
}
"#;

    fn dxc() -> Option<PathBuf> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => PathBuf::from(p),
            None => victory_shader::emit::validator::Validator::default_path()?.with_file_name("dxc.exe"),
        };
        dxc.exists().then_some(dxc)
    }

    fn compile_cs(dxc: &Path, dir: &Path, src: &str) -> Vec<u8> {
        let (hlsl, out) = (dir.join("raw_view.hlsl"), dir.join("raw_view.dxil"));
        std::fs::write(&hlsl, src).unwrap();
        let status = std::process::Command::new(dxc).args(["-nologo", "-T", "cs_6_6", "-E", "main", "-Fo"]).arg(&out).arg(&hlsl).status().unwrap();
        assert!(status.success(), "dxc failed for cs_6_6");
        std::fs::read(out).unwrap()
    }

    fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
        let param = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 8 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: 1,
                    pParameters: &param,
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
                },
            },
        };
        // SAFETY: `desc` points to `param` for the duration of serialization, then `blob` is read before release.
        unsafe {
            let mut blob: Option<ID3DBlob> = None;
            let mut error: Option<ID3DBlob> = None;
            if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
                if let Some(error) = error {
                    let text = std::slice::from_raw_parts(error.GetBufferPointer().cast::<u8>(), error.GetBufferSize());
                    eprintln!("root signature error: {}", String::from_utf8_lossy(text));
                }
                return Err(e);
            }
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            device.CreateRootSignature(0, bytes)
        }
    }

    struct MappedPage {
        view: mem::MEMORY_MAPPED_VIEW_ADDRESS,
        in_page: usize,
    }

    impl MappedPage {
        unsafe fn map(handle: windows_sys::Win32::Foundation::HANDLE, offset: u64) -> Option<Self> {
            let page = offset & !(K64 as u64 - 1);
            let in_page = (offset - page) as usize;
            // SAFETY: `handle` is a live section and `page` is 64 KiB aligned.
            let view = unsafe { mem::MapViewOfFile(handle, mem::FILE_MAP_ALL_ACCESS, (page >> 32) as u32, page as u32, K64) };
            if view.Value.is_null() {
                return None;
            }
            Some(Self { view, in_page })
        }

        unsafe fn read_u32(&self) -> u32 {
            // SAFETY: `in_page + 4 <= K64` in a 64 KiB mapped view.
            unsafe { self.view.Value.cast::<u8>().add(self.in_page).cast::<u32>().read_volatile() }
        }

        unsafe fn write_u32(&self, value: u32) {
            // SAFETY: `in_page + 4 <= K64` in a writable 64 KiB mapped view.
            unsafe { self.view.Value.cast::<u8>().add(self.in_page).cast::<u32>().write_volatile(value) };
        }
    }

    impl Drop for MappedPage {
        fn drop(&mut self) {
            // SAFETY: our own mapped view.
            unsafe { mem::UnmapViewOfFile(self.view) };
        }
    }

    fn uav_barrier(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    // SAFETY: borrowed pointer; the barrier never releases it.
                    pResource: unsafe { std::mem::transmute_copy(resource) },
                }),
            },
        }
    }

    fn dump_info_queue(device: &ID3D12Device) {
        let Ok(queue) = device.cast::<ID3D12InfoQueue>() else {
            return;
        };
        // SAFETY: reading stored D3D12 debug layer messages from our device.
        unsafe {
            let n = queue.GetNumStoredMessagesAllowedByRetrievalFilter();
            for i in 0..n {
                let mut len = 0usize;
                if queue.GetMessage(i, None, &mut len).is_ok() && len > 0 {
                    let mut buf = vec![0u8; len];
                    let msg = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if queue.GetMessage(i, Some(msg), &mut len).is_ok() {
                        let text = std::ffi::CStr::from_ptr((*msg).pDescription.cast()).to_string_lossy();
                        eprintln!("  d3d12 info [{:?}]: {text}", (*msg).Severity);
                    }
                }
            }
            queue.ClearStoredMessages();
        }
    }

    #[test]
    #[ignore = "opens a 3,900 MiB section on WARP or 256 MiB on the real card"]
    fn raw_view_over_whole_section() {
        let Some(host) = crate::host::host() else {
            eprintln!("no host device; skipped");
            return;
        };
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let warp = host.is_software();
        let mb: u64 = if warp { 3900 } else { 256 };
        let bytes = mb << 20;

        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
        // SAFETY: plain feature query on live device.
        let sm_hr = unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32) };
        let mut opts12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: plain feature query on live device.
        let o12_hr = unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut opts12).cast(), size_of_val(&opts12) as u32) };
        eprintln!(
            "raw_view_over_whole_section: adapter={}, mb={mb}, bytes={bytes} ({bytes:#x}), sm_query={:?} (highest={:#x}), o12={:?}",
            if warp { "WARP" } else { "CARD" },
            sm_hr.map_err(|e| e.code()),
            sm.HighestShaderModel.0,
            o12_hr.map_err(|e| e.code())
        );

        let dir = tempfile::tempdir().unwrap();
        let cs_bytes = compile_cs(&dxc, dir.path(), CS_SOURCE);
        let root = root_signature(&host.device).expect("root signature");
        // SAFETY: compiled DXIL bytecode and live root signature.
        let pso: ID3D12PipelineState = unsafe {
            host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs_bytes.as_ptr().cast(), BytecodeLength: cs_bytes.len() },
                ..Default::default()
            })
        }
        .expect("compute PSO");

        // SAFETY: creating a SEC_COMMIT pagefile-backed section.
        let handle = unsafe {
            mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_COMMIT,
                (bytes >> 32) as u32,
                bytes as u32,
                std::ptr::null(),
            )
        };
        assert!(!handle.is_null(), "CreateFileMappingW({mb} MiB) failed: {}", std::io::Error::last_os_error());

        let opened = open(&host.device, From::Section(handle as usize));
        eprintln!("  open(From::Section, {mb} MiB): {}", hr(&opened));
        dump_info_queue(&host.device);
        let heap = match opened {
            Ok(h) => h,
            Err(e) => {
                // SAFETY: our handle.
                unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };
                panic!("open failed: {:#010x} ({})", e.code().0, e.message());
            }
        };

        let placed = place(&host.device, &heap, 0, bytes);
        eprintln!("  place(offset=0, size={bytes}): {}", hr(&placed));
        dump_info_queue(&host.device);
        let section_buf = match placed {
            Ok(b) => b,
            Err(e) => {
                drop(heap);
                // SAFETY: our handle.
                unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };
                panic!("place failed: {:#010x} ({})", e.code().0, e.message());
            }
        };
        // SAFETY: live resource.
        eprintln!("  section_buf gpu={:#x}, width={}", unsafe { section_buf.GetGPUVirtualAddress() }, unsafe { section_buf.GetDesc() }.Width);

        let mut rig = Rig::new(&host.device).expect("rig");
        let out_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut out_opt: Option<ID3D12Resource> = None;
        // SAFETY: plain default-heap UAV buffer creation.
        unsafe {
            host.device.CreateCommittedResource(
                &out_heap,
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut out_opt,
            )
        }
        .expect("out_buf");
        let out_buf = out_opt.unwrap();
        let readback = rig.committed(D3D12_HEAP_TYPE_READBACK, 64, D3D12_RESOURCE_STATE_COPY_DEST).expect("readback");

        // SAFETY: plain shader-visible descriptor heap creation.
        let desc_heap: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .expect("descriptor heap");

        // SAFETY: live device and descriptor heap.
        let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
        // SAFETY: live descriptor heap.
        let base_cpu = unsafe { desc_heap.GetCPUDescriptorHandleForHeapStart() };
        let slot = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base_cpu.ptr + i * step };

        let make_raw_pair = |res: &ID3D12Resource, srv_slot: usize, uav_slot: usize, first_el: u64, count: u32| {
            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: first_el, NumElements: count, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
                },
            };
            let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: first_el,
                        NumElements: count,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: live resources and descriptor heap slots.
            unsafe {
                host.device.CreateShaderResourceView(res, Some(&srv_desc), slot(srv_slot));
                host.device.CreateUnorderedAccessView(res, None::<&ID3D12Resource>, Some(&uav_desc), slot(uav_slot));
            }
        };

        let num_elements = u32::try_from(bytes / 4).expect("bytes/4 fits in u32");
        make_raw_pair(&section_buf, 0, 1, 0, num_elements);
        let out_uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 16, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW },
            },
        };
        // SAFETY: live resource and descriptor slot.
        unsafe { host.device.CreateUnorderedAccessView(&out_buf, None::<&ID3D12Resource>, Some(&out_uav_desc), slot(2)) };
        dump_info_queue(&host.device);
        // SAFETY: querying device removal status after view creation.
        let removed_after_views = unsafe { host.device.GetDeviceRemovedReason() };
        eprintln!("  after SRV/UAV creation (NumElements={num_elements}): {}", hr(&removed_after_views));
        assert!(removed_after_views.is_ok(), "device removed after view creation: {:?}", removed_after_views);

        let probe_one = |rig: &mut Rig, res: &ID3D12Resource, srv_idx: u32, uav_idx: u32, section_off: u64, view_off: u32, seed: u32| -> (bool, u32, u32, u32) {
            // SAFETY: `handle` is live and `section_off + 4 <= bytes`.
            let page = unsafe { MappedPage::map(handle, section_off) }.expect("MapViewOfFile");
            // SAFETY: mapped 64 KiB view.
            unsafe { page.write_u32(seed) };
            let mask = 0xA5A5_5A5Au32;
            let res_run = rig.run(|list| {
                let heaps = [Some(desc_heap.clone())];
                // SAFETY: valid command list, descriptors, and transitions.
                unsafe {
                    list.ResourceBarrier(&[
                        crate::host::transition(res, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                        crate::host::transition(&out_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    ]);
                    list.SetDescriptorHeaps(&heaps);
                    list.SetComputeRootSignature(&root);
                    list.SetPipelineState(&pso);
                    let args0: [u32; 6] = [srv_idx, uav_idx, 2, 0, view_off, mask];
                    list.SetComputeRoot32BitConstants(0, 6, args0.as_ptr().cast(), 0);
                    list.Dispatch(1, 1, 1);

                    list.ResourceBarrier(&[
                        crate::host::transition(res, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        uav_barrier(&out_buf),
                    ]);
                    let args1: [u32; 6] = [srv_idx, uav_idx, 2, 1, view_off, mask];
                    list.SetComputeRoot32BitConstants(0, 6, args1.as_ptr().cast(), 0);
                    list.Dispatch(1, 1, 1);

                    list.ResourceBarrier(&[
                        crate::host::transition(res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
                        crate::host::transition(&out_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    ]);
                    list.CopyBufferRegion(&readback, 0, &out_buf, 0, 16);
                    list.ResourceBarrier(&[crate::host::transition(&out_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                }
            });
            dump_info_queue(&host.device);
            assert!(res_run.is_ok(), "dispatch failed at section_off={section_off:#x} view_off={view_off:#x}: {:?}", res_run);
            let mut data = std::ptr::null_mut();
            // SAFETY: reading 8 bytes from mapped readback buffer.
            let [srv_read, uav_read]: [u32; 2] = unsafe {
                readback.Map(0, None, Some(&mut data)).unwrap();
                let w = data.cast::<[u32; 2]>().read();
                readback.Unmap(0, None);
                w
            };
            // SAFETY: reading dword from mapped section view after fence completion.
            let cpu_after = unsafe { page.read_u32() };
            let ok = srv_read == seed && uav_read == seed && cpu_after == (seed ^ mask);
            (ok, srv_read, uav_read, cpu_after)
        };

        let probe_offsets: Vec<u64> = if warp {
            vec![0, 1u64 << 30, (2u64 << 30) - 16, (2u64 << 30) - 4, 2u64 << 30, (2u64 << 30) + 4, bytes - 4]
        } else {
            vec![0, (bytes / 2) + 4, bytes - 4]
        };

        let mut whole_below_2g_ok = true;
        let mut whole_above_2g_ok = true;
        for (i, &off) in probe_offsets.iter().enumerate() {
            let seed = 0x1111_0000u32 + (i as u32 + 1) * 0x0101;
            let (ok, srv_r, uav_r, cpu_a) = probe_one(&mut rig, &section_buf, 0, 1, off, off as u32, seed);
            eprintln!("  whole view off={off:#010x}: ok={ok} seed={seed:#010x} srv={srv_r:#010x} uav={uav_r:#010x} cpu_after={cpu_a:#010x}");
            if off < (2u64 << 30) {
                whole_below_2g_ok &= ok;
            } else {
                whole_above_2g_ok &= ok;
            }
        }

        let mut copy_ok = true;
        let mut upper_view_ok = true;
        let mut mid_below_2g_ok = true;
        let mut upper_placed_ok = true;
        if warp {
            // Check CopyBufferRegion across the full 3,900 MiB placed buffer.
            for &off in &[0u64, (2u64 << 30) - 4, 2u64 << 30, (2u64 << 30) + 4, bytes - 4] {
                // SAFETY: `handle` is live and `off + 4 <= bytes`.
                let page = unsafe { MappedPage::map(handle, off) }.expect("MapViewOfFile");
                // SAFETY: mapped 64 KiB view.
                unsafe { page.write_u32(0xCAFE_BABE) };
                let fetched = rig.fetch(&section_buf, off, 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
                let stored = rig.store(&section_buf, off, &0xDEAD_BEEFu32.to_le_bytes());
                // SAFETY: reading dword after fence completion.
                let cpu_after = unsafe { page.read_u32() };
                copy_ok &= fetched.as_ref().is_ok_and(|&v| v == 0xCAFE_BABE) && stored.is_ok() && cpu_after == 0xDEAD_BEEF;
                eprintln!("  CopyBufferRegion off={off:#010x}: fetch={:?} store={:?} cpu_after={cpu_after:#010x}", fetched.map(|v| format!("{v:#010x}")), hr(&stored));
            }

            // Check a second raw view on the SAME 3,900 MiB placed buffer starting at FirstElement = 2 GiB / 4.
            let half = 2u64 << 30;
            make_raw_pair(&section_buf, 3, 4, half / 4, ((bytes - half) / 4) as u32);
            dump_info_queue(&host.device);
            for (i, &off) in [half, half + 4, bytes - 4].iter().enumerate() {
                let seed = 0x2222_0000u32 + (i as u32 + 1) * 0x0101;
                let view_off = (off - half) as u32;
                let (ok, srv_r, uav_r, cpu_a) = probe_one(&mut rig, &section_buf, 3, 4, off, view_off, seed);
                upper_view_ok &= ok;
                eprintln!("  upper view (FirstElement=2GiB/4) off={off:#010x} (view_off={view_off:#010x}): ok={ok} srv={srv_r:#010x} uav={uav_r:#010x} cpu_after={cpu_a:#010x}");
            }

            // Check a view starting at FirstElement = 1 GiB / 4 with NumElements = 2900 MiB / 4
            // to distinguish a 2 GiB view-offset limit from a 2 GiB view-size clamp or resource-offset limit.
            let one_gib = 1u64 << 30;
            make_raw_pair(&section_buf, 7, 8, one_gib / 4, ((bytes - one_gib) / 4) as u32);
            dump_info_queue(&host.device);
            for (i, &off) in [(3u64 << 30) - 4, 3u64 << 30].iter().enumerate() {
                let seed = 0x4444_0000u32 + (i as u32 + 1) * 0x0101;
                let view_off = (off - one_gib) as u32;
                let (ok, srv_r, uav_r, cpu_a) = probe_one(&mut rig, &section_buf, 7, 8, off, view_off, seed);
                if view_off < 0x8000_0000 {
                    mid_below_2g_ok &= ok;
                }
                eprintln!(
                    "  mid view (FirstElement=1GiB/4, NumElements=2900MiB/4) off={off:#010x} (view_off={view_off:#010x}): ok={ok} srv={srv_r:#010x} uav={uav_r:#010x} cpu_after={cpu_a:#010x}"
                );
            }

            // Check a second placed buffer at heap offset 2 GiB of size (bytes - 2 GiB).
            let upper_buf = place(&host.device, &heap, half, bytes - half);
            eprintln!("  place upper half (offset=2GiB, size={}): {}", bytes - half, hr(&upper_buf));
            if let Ok(upper_buf) = upper_buf {
                make_raw_pair(&upper_buf, 5, 6, 0, ((bytes - half) / 4) as u32);
                dump_info_queue(&host.device);
                for (i, &off) in [half, half + 4, bytes - 4].iter().enumerate() {
                    let seed = 0x3333_0000u32 + (i as u32 + 1) * 0x0101;
                    let view_off = (off - half) as u32;
                    let (ok, srv_r, uav_r, cpu_a) = probe_one(&mut rig, &upper_buf, 5, 6, off, view_off, seed);
                    upper_placed_ok &= ok;
                    eprintln!("  upper placed buf off={off:#010x} (view_off={view_off:#010x}): ok={ok} srv={srv_r:#010x} uav={uav_r:#010x} cpu_after={cpu_a:#010x}");
                }
            } else {
                upper_placed_ok = false;
            }
            eprintln!("  summary (WARP 3900 MiB): whole<2GiB={whole_below_2g_ok} whole>=2GiB={whole_above_2g_ok} copy={copy_ok} upper_view={upper_view_ok} mid<2GiB={mid_below_2g_ok} upper_placed={upper_placed_ok}");
        }

        drop(section_buf);
        drop(heap);
        // SAFETY: our handle.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };

        assert!(whole_below_2g_ok, "offsets below 2 GiB failed through the whole-section raw view");
        if warp {
            assert!(copy_ok, "CopyBufferRegion failed across 3,900 MiB placed buffer");
            assert!(upper_view_ok, "upper-half raw view (FirstElement=2GiB/4) failed");
            assert!(mid_below_2g_ok, "mid raw view (FirstElement=1GiB/4) failed below view_off 2 GiB");
            assert!(upper_placed_ok, "upper placed buffer failed");
        }
    }
}

/// How fast a compute shader reads 256 MiB from a committed section opened as a
/// heap vs video memory (default heap), sequentially and in scattered 64 KiB
/// pages through a page table
/// (`cargo test --release -p victory-gpu section_read_bandwidth -- --ignored --nocapture`).
#[cfg(test)]
mod bandwidth_probe {
    use super::*;

    const MIB_256: usize = 256 << 20;
    const PAGES: u32 = (MIB_256 / K64) as u32;
    const RUNS: usize = 5;

    const LINEAR_HLSL: &str = "\
#define RS \"SRV(t0), UAV(u0)\"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
groupshared uint g_sum[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex) {
    uint page_base = gid.x << 16;
    uint4 acc = 0;
    uint off = page_base + (gtid << 4);
    for (uint i = 0; i < 64; ++i) {
        acc += src.Load4(off + (i << 10));
    }
    g_sum[gtid] = acc.x + acc.y + acc.z + acc.w;
    GroupMemoryBarrierWithGroupSync();
    if (gtid < 32) g_sum[gtid] += g_sum[gtid + 32];
    GroupMemoryBarrierWithGroupSync();
    if (gtid < 16) g_sum[gtid] += g_sum[gtid + 16];
    GroupMemoryBarrierWithGroupSync();
    if (gtid < 8) g_sum[gtid] += g_sum[gtid + 8];
    GroupMemoryBarrierWithGroupSync();
    if (gtid < 4) g_sum[gtid] += g_sum[gtid + 4];
    GroupMemoryBarrierWithGroupSync();
    if (gtid < 2) g_sum[gtid] += g_sum[gtid + 2];
    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0) dst.Store(gid.x << 2, g_sum[0] + g_sum[1]);
}
";

    const PAGED_HLSL: &str = "\
#define RS \"SRV(t0), SRV(t1), UAV(u0)\"
ByteAddressBuffer src : register(t0);
ByteAddressBuffer pt : register(t1);
RWByteAddressBuffer dst : register(u0);
groupshared uint g_sum[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex) {
    uint entry = pt.Load(gid.x << 2);
    if (entry == 0) {
        if (gtid == 0) dst.Store(gid.x << 2, 0);
        return;
    }
    uint page_base = (entry & 0x7FFFFFFu) << 16;
    uint4 acc = 0;
    uint off = page_base + (gtid << 4);
    for (uint i = 0; i < 64; ++i) {
        acc += src.Load4(off + (i << 10));
    }
    g_sum[gtid] = acc.x + acc.y + acc.z + acc.w;
    GroupMemoryBarrierWithGroupSync();
    if (gtid < 32) g_sum[gtid] += g_sum[gtid + 32];
    GroupMemoryBarrierWithGroupSync();
    if (gtid < 16) g_sum[gtid] += g_sum[gtid + 16];
    GroupMemoryBarrierWithGroupSync();
    if (gtid < 8) g_sum[gtid] += g_sum[gtid + 8];
    GroupMemoryBarrierWithGroupSync();
    if (gtid < 4) g_sum[gtid] += g_sum[gtid + 4];
    GroupMemoryBarrierWithGroupSync();
    if (gtid < 2) g_sum[gtid] += g_sum[gtid + 2];
    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0) dst.Store(gid.x << 2, g_sum[0] + g_sum[1]);
}
";

    fn compile_cs(device: &ID3D12Device, source: &str) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
        let bytes = crate::host::compile(source, s!("main"), s!("cs_5_1"))?;
        // SAFETY: `bytes` holds valid compiled DXBC with an embedded root signature.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &bytes)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })?;
            Ok((root, pso))
        }
    }

    fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, size: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed buffer creation.
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(size, flags), state, None, &mut res)? };
        res.ok_or_else(windows::core::Error::empty)
    }

    fn adapter_name(device: &ID3D12Device) -> String {
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: DXGI query from a live device's LUID.
        unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
                return "unknown".to_owned();
            };
            let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()) else {
                return "unknown".to_owned();
            };
            let Ok(desc) = adapter.GetDesc1() else {
                return "unknown".to_owned();
            };
            String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_owned()
        }
    }

    struct Bench {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        done: u64,
        event: HANDLE,
        stamps: ID3D12QueryHeap,
        stamp_back: ID3D12Resource,
        freq: u64,
    }

    impl Drop for Bench {
        fn drop(&mut self) {
            // SAFETY: our event handle.
            unsafe {
                let _ = windows::Win32::Foundation::CloseHandle(self.event);
            }
        }
    }

    impl Bench {
        fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
            // SAFETY: plain D3D12 objects owned by the test.
            unsafe {
                let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                let event = CreateEventW(None, false, false, None)?;
                let mut stamps: Option<ID3D12QueryHeap> = None;
                device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut stamps)?;
                let stamps = stamps.ok_or_else(windows::core::Error::empty)?;
                let stamp_back = buffer(device, D3D12_HEAP_TYPE_READBACK, 16, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)?;
                let freq = queue.GetTimestampFrequency()?.max(1);
                Ok(Self { device: device.clone(), queue, allocator, list, fence, done: 0, event, stamps, stamp_back, freq })
            }
        }

        fn submit(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> windows::core::Result<()> {
            // SAFETY: single-threaded test queue and allocator.
            unsafe {
                self.allocator.Reset()?;
                self.list.Reset(&self.allocator, None)?;
                record(&self.list);
                self.list.Close()?;
                self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
                self.done += 1;
                self.queue.Signal(&self.fence, self.done)?;
                self.fence.SetEventOnCompletion(self.done, self.event)?;
                if WaitForSingleObject(self.event, 30_000).0 != 0 {
                    return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
                }
                self.device.GetDeviceRemovedReason()
            }
        }

        fn time_dispatch(&mut self, record: impl Fn(&ID3D12GraphicsCommandList)) -> windows::core::Result<f64> {
            let stamps = self.stamps.clone();
            let stamp_back = self.stamp_back.clone();
            self.submit(|list| {
                // SAFETY: valid query heap and readback buffer.
                unsafe {
                    list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    record(list);
                    list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    list.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &stamp_back, 0);
                }
            })?;
            let mut ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: 16 };
            // SAFETY: resolved two u64 timestamps.
            let ticks = unsafe {
                self.stamp_back.Map(0, Some(&range), Some(&mut ptr))?;
                let vals = std::slice::from_raw_parts(ptr.cast::<u64>(), 2).to_vec();
                self.stamp_back.Unmap(0, None);
                vals[1].saturating_sub(vals[0])
            };
            Ok(ticks as f64 / self.freq as f64)
        }

        fn readback_u32(&mut self, src: &ID3D12Resource, state: D3D12_RESOURCE_STATES, count: usize) -> windows::core::Result<Vec<u32>> {
            let bytes = (count * 4) as u64;
            let back = buffer(&self.device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)?;
            self.submit(|list| unsafe {
                list.ResourceBarrier(&[crate::host::transition(src, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&back, 0, src, 0, bytes);
                list.ResourceBarrier(&[crate::host::transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
            })?;
            let mut ptr = std::ptr::null_mut();
            // SAFETY: mapped `count` u32s.
            unsafe {
                back.Map(0, None, Some(&mut ptr))?;
                let out = std::slice::from_raw_parts(ptr.cast::<u32>(), count).to_vec();
                back.Unmap(0, None);
                Ok(out)
            }
        }
    }

    fn report(label: &str, secs: &[f64]) {
        let mut sorted = secs.to_vec();
        sorted.sort_by(f64::total_cmp);
        let median_s = sorted[sorted.len() / 2];
        let best_s = sorted[0];
        let to_metrics = |s: f64| {
            let gb_s = (MIB_256 as f64 / 1e9) / s;
            let ms_100 = 100.0 / gb_s;
            (s * 1000.0, gb_s, ms_100)
        };
        let (med_ms, med_gbs, med_100) = to_metrics(median_s);
        let (best_ms, best_gbs, best_100) = to_metrics(best_s);
        eprintln!(
            "{label}: median {med_gbs:.2} GB/s ({med_100:.2} ms/100MB, {med_ms:.2} ms/256MiB) | best {best_gbs:.2} GB/s ({best_100:.2} ms/100MB, {best_ms:.2} ms/256MiB) | runs(ms) {:?}",
            secs.iter().map(|s| format!("{:.2}", s * 1000.0)).collect::<Vec<_>>()
        );
    }

    fn report_cpu(label: &str, secs: &[f64]) {
        let mut sorted = secs.to_vec();
        sorted.sort_by(f64::total_cmp);
        let median_s = sorted[sorted.len() / 2];
        let best_s = sorted[0];
        let mb = MIB_256 as f64 / 1e6;
        let med_mbs = mb / median_s;
        let best_mbs = mb / best_s;
        eprintln!(
            "{label}: median {med_mbs:.2} MB/s ({:.2} ms/256MiB) | best {best_mbs:.2} MB/s ({:.2} ms/256MiB) | runs(ms) {:?}",
            median_s * 1000.0,
            best_s * 1000.0,
            secs.iter().map(|s| format!("{:.2}", s * 1000.0)).collect::<Vec<_>>()
        );
    }

    /// Measures sequential CPU write and read throughput (in seconds per 256 MiB pass)
    /// across a mapped view using 64 KiB cache-resident transfers, then fills the view
    /// with the deterministic GPU checksum test pattern.
    ///
    /// # Safety
    /// `view_ptr` must point to a readable and writable `MIB_256`-byte mapping.
    unsafe fn measure_cpu_rw_and_seed(view_ptr: *mut u8) -> (Vec<f64>, Vec<f64>, Vec<u32>) {
        let mut src_tile = vec![0u32; K64 / 4];
        for (i, w) in src_tile.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(0x9e37_79b9) ^ 0xa5a5_5a5a;
        }
        let mut dst_tile = vec![0u8; K64];

        let do_write = || {
            for p in 0..PAGES as usize {
                // SAFETY: `p * K64 + K64 <= MIB_256`, non-overlapping with `src_tile`.
                unsafe { std::ptr::copy_nonoverlapping(src_tile.as_ptr().cast::<u8>(), view_ptr.add(p * K64), K64) };
            }
            std::sync::atomic::fence(Ordering::SeqCst);
        };
        let mut do_read = || {
            let mut acc = 0u64;
            for p in 0..PAGES as usize {
                // SAFETY: `p * K64 + K64 <= MIB_256`, non-overlapping with `dst_tile`.
                unsafe { std::ptr::copy_nonoverlapping(view_ptr.add(p * K64), dst_tile.as_mut_ptr(), K64) };
                std::hint::black_box(dst_tile.as_slice());
                acc = acc.wrapping_add(u64::from(dst_tile[0]));
            }
            std::hint::black_box(acc);
        };

        // Warmup faults all 64 KiB/4 KiB pages into physical RAM.
        do_write();
        let t0 = std::time::Instant::now();
        do_write();
        let first_w = t0.elapsed().as_secs_f64();
        let w_runs = if first_w > 0.5 { 2 } else { RUNS };
        let mut write_secs = vec![first_w];
        for _ in 1..w_runs {
            let t = std::time::Instant::now();
            do_write();
            write_secs.push(t.elapsed().as_secs_f64());
        }

        do_read();
        let t0 = std::time::Instant::now();
        do_read();
        let first_r = t0.elapsed().as_secs_f64();
        let r_runs = if first_r > 0.5 { 2 } else { RUNS };
        let mut read_secs = vec![first_r];
        for _ in 1..r_runs {
            let t = std::time::Instant::now();
            do_read();
            read_secs.push(t.elapsed().as_secs_f64());
        }

        // Seed unique per-page pattern so GPU checksum verification distinguishes every page.
        // SAFETY: `MIB_256 / 4` u32s live in the mapped view.
        let words = unsafe { std::slice::from_raw_parts_mut(view_ptr.cast::<u32>(), MIB_256 / 4) };
        for (i, w) in words.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(0x9e37_79b9) ^ 0xa5a5_5a5a;
        }
        std::sync::atomic::fence(Ordering::SeqCst);

        let expected: Vec<u32> = (0..PAGES as usize)
            .map(|p| {
                let base = p * (K64 / 4);
                (0..K64 / 4).fold(0u32, |sum, k| sum.wrapping_add(((base + k) as u32).wrapping_mul(0x9e37_79b9) ^ 0xa5a5_5a5a))
            })
            .collect();

        (write_secs, read_secs, expected)
    }

    struct SectionProbe {
        handle: windows_sys::Win32::Foundation::HANDLE,
        heap: Option<ID3D12Heap>,
        buf: Option<ID3D12Resource>,
        expected: Vec<u32>,
    }

    impl Drop for SectionProbe {
        fn drop(&mut self) {
            drop(self.buf.take());
            drop(self.heap.take());
            if !self.handle.is_null() {
                // SAFETY: owned section handle.
                unsafe { windows_sys::Win32::Foundation::CloseHandle(self.handle) };
            }
        }
    }

    fn open_section_probe(device: &ID3D12Device, label: &str, prot: u32, measure_cpu: bool) -> SectionProbe {
        // SAFETY: plain section creation, view mapping, and heap open of our own 256 MiB allocation.
        unsafe {
            let handle = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                prot,
                0,
                MIB_256 as u32,
                std::ptr::null(),
            );
            assert!(!handle.is_null(), "{label}: CreateFileMappingW failed: {}", std::io::Error::last_os_error());
            let view = mem::MapViewOfFile(handle, mem::FILE_MAP_ALL_ACCESS, 0, 0, MIB_256);
            assert!(!view.Value.is_null(), "{label}: MapViewOfFile failed: {}", std::io::Error::last_os_error());

            let (write_secs, read_secs, expected) = measure_cpu_rw_and_seed(view.Value.cast::<u8>());
            if measure_cpu {
                report_cpu(&format!("{label} CPU write"), &write_secs);
                report_cpu(&format!("{label} CPU read"), &read_secs);
            }
            mem::UnmapViewOfFile(view);

            let opened = open(device, From::Section(handle as usize));
            eprintln!("{label} OpenExistingHeapFromFileMapping: {}", hr(&opened));
            match opened {
                Ok(heap) => {
                    eprintln!("{label} describe: {}", describe(&heap));
                    let buf = match place(device, &heap, 0, MIB_256 as u64) {
                        Ok(b) => Some(b),
                        Err(e) => {
                            eprintln!("{label} place: {}", hr::<()>(&Err(e)));
                            None
                        }
                    };
                    SectionProbe { handle, heap: Some(heap), buf, expected }
                }
                Err(_) => SectionProbe { handle, heap: None, buf: None, expected },
            }
        }
    }

    #[test]
    #[ignore = "measures 256 MiB section read bandwidth (set VICTORY_BANDWIDTH_CASES=a,b,c,d,e; real card caps opened sections at 256 MiB per run)"]
    fn section_read_bandwidth() {
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 host device");
            return;
        };
        let device = &host.device;
        let name = adapter_name(device);
        let software = host.is_software();
        eprintln!("adapter: {name} (software={software})");

        let cases = std::env::var("VICTORY_BANDWIDTH_CASES").unwrap_or_else(|_| {
            if software {
                "abcde".to_owned()
            } else {
                eprintln!("real card default: running cases 'abc' (<=256 MiB section rule); set VICTORY_BANDWIDTH_CASES=d or e for separate runs");
                "abc".to_owned()
            }
        });
        let has = |c: char| cases.contains(c);
        let section_count = [has('a') || has('c'), has('d'), has('e')].into_iter().filter(|&x| x).count();
        assert!(
            software || section_count <= 1,
            "real card rule allows at most 256 MiB of sections per test run (requested {section_count} sections via VICTORY_BANDWIDTH_CASES={cases:?})"
        );

        let mut bench = Bench::new(device).expect("create bench");
        let (lin_root, lin_pso) = compile_cs(device, LINEAR_HLSL).expect("compile linear cs");
        let (pg_root, pg_pso) = compile_cs(device, PAGED_HLSL).expect("compile paged cs");

        let pt_bytes = (PAGES as usize * 4) as u64;
        let out_buf = buffer(device, D3D12_HEAP_TYPE_DEFAULT, pt_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS).expect("out buffer");
        // SAFETY: live buffer.
        let out_gpu = unsafe { out_buf.GetGPUVirtualAddress() };

        let run_linear = |b: &mut Bench, src_gpu: u64| -> Vec<f64> {
            let rec = |list: &ID3D12GraphicsCommandList| unsafe {
                list.SetComputeRootSignature(&lin_root);
                list.SetPipelineState(&lin_pso);
                list.SetComputeRootShaderResourceView(0, src_gpu);
                list.SetComputeRootUnorderedAccessView(1, out_gpu);
                list.Dispatch(PAGES, 1, 1);
            };
            let _ = b.time_dispatch(rec).expect("warmup linear");
            (0..RUNS).map(|_| b.time_dispatch(rec).expect("timed linear")).collect()
        };

        let mut expected_ref: Option<Vec<u32>> = None;

        // (a) / (c) SEC_COMMIT write-back section.
        let wb_probe = if has('a') || has('c') {
            let p = open_section_probe(device, "(a) SEC_COMMIT (write-back)", mem::PAGE_READWRITE | mem::SEC_COMMIT, true);
            expected_ref = Some(p.expected.clone());
            if has('a')
                && let Some(buf) = &p.buf
            {
                // SAFETY: live buffer.
                let gpu = unsafe { buf.GetGPUVirtualAddress() };
                let times_a = run_linear(&mut bench, gpu);
                let check_a = bench.readback_u32(&out_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PAGES as usize).expect("readback a");
                assert_eq!(check_a, p.expected, "(a) GPU checksum mismatch");
                report("(a) SEC_COMMIT section heap (sequential)", &times_a);
            }
            Some(p)
        } else {
            None
        };

        // (b) Default heap VRAM (sequential).
        if has('b') {
            let vram_buf = buffer(device, D3D12_HEAP_TYPE_DEFAULT, MIB_256 as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON).expect("vram buffer");
            if let Some(sec_buf) = wb_probe.as_ref().and_then(|p| p.buf.as_ref()) {
                bench
                    .submit(|list| unsafe {
                        list.CopyBufferRegion(&vram_buf, 0, sec_buf, 0, MIB_256 as u64);
                        list.ResourceBarrier(&[crate::host::transition(&vram_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                    })
                    .expect("seed vram buffer");
            }
            // SAFETY: live buffer.
            let vram_gpu = unsafe { vram_buf.GetGPUVirtualAddress() };
            let times_b = run_linear(&mut bench, vram_gpu);
            if let Some(exp) = &expected_ref {
                let check_b = bench.readback_u32(&out_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PAGES as usize).expect("readback b");
                assert_eq!(&check_b, exp, "VRAM buffer checksums must match");
            }
            report("(b) default heap VRAM (sequential)", &times_b);
        }

        // (c) Scattered 64 KiB pages via page table on SEC_COMMIT section.
        if has('c')
            && let Some(sec_buf) = wb_probe.as_ref().and_then(|p| p.buf.as_ref())
        {
            let mut perm: Vec<u32> = (0..PAGES).collect();
            let mut rng: u64 = 0x5eed_1234_5678_9abc;
            for i in (1..PAGES as usize).rev() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let j = ((rng >> 32) as usize) % (i + 1);
                perm.swap(i, j);
            }
            let pt_up = buffer(device, D3D12_HEAP_TYPE_UPLOAD, pt_bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ).expect("pt upload");
            // SAFETY: mapping upload buffer of `PAGES` u32s.
            unsafe {
                let mut ptr = std::ptr::null_mut();
                pt_up.Map(0, None, Some(&mut ptr)).unwrap();
                let dst = std::slice::from_raw_parts_mut(ptr.cast::<u32>(), PAGES as usize);
                for (i, &phys_page) in perm.iter().enumerate() {
                    dst[i] = (1u32 << 27) | phys_page;
                }
                pt_up.Unmap(0, None);
            }
            let pt_buf = buffer(device, D3D12_HEAP_TYPE_DEFAULT, pt_bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON).expect("pt default");
            bench
                .submit(|list| unsafe {
                    list.CopyBufferRegion(&pt_buf, 0, &pt_up, 0, pt_bytes);
                    list.ResourceBarrier(&[crate::host::transition(&pt_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                })
                .expect("upload page table");
            // SAFETY: live buffers.
            let (sec_gpu, pt_gpu) = unsafe { (sec_buf.GetGPUVirtualAddress(), pt_buf.GetGPUVirtualAddress()) };
            let rec = |list: &ID3D12GraphicsCommandList| unsafe {
                list.SetComputeRootSignature(&pg_root);
                list.SetPipelineState(&pg_pso);
                list.SetComputeRootShaderResourceView(0, sec_gpu);
                list.SetComputeRootShaderResourceView(1, pt_gpu);
                list.SetComputeRootUnorderedAccessView(2, out_gpu);
                list.Dispatch(PAGES, 1, 1);
            };
            let _ = bench.time_dispatch(rec).expect("warmup paged");
            let times_c: Vec<f64> = (0..RUNS).map(|_| bench.time_dispatch(rec).expect("timed paged")).collect();
            let check_c = bench.readback_u32(&out_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PAGES as usize).expect("readback c");
            if let Some(exp) = &expected_ref {
                for (i, &phys_page) in perm.iter().enumerate() {
                    assert_eq!(check_c[i], exp[phys_page as usize], "scattered page {i} -> {phys_page} mismatch");
                }
            }
            report("(c) SEC_COMMIT section heap (scattered 64 KiB via page table)", &times_c);
        }
        drop(wb_probe);

        // (d) SEC_WRITECOMBINE and (e) SEC_NOCACHE sections.
        for (key, label, prot) in [
            ('d', "(d) SEC_COMMIT | SEC_WRITECOMBINE", mem::PAGE_READWRITE | mem::SEC_COMMIT | mem::SEC_WRITECOMBINE),
            ('e', "(e) SEC_COMMIT | SEC_NOCACHE", mem::PAGE_READWRITE | mem::SEC_COMMIT | mem::SEC_NOCACHE),
        ] {
            if !has(key) {
                continue;
            }
            let sec_probe = open_section_probe(device, label, prot, true);
            if let Some(buf) = &sec_probe.buf {
                // SAFETY: live buffer.
                let gpu = unsafe { buf.GetGPUVirtualAddress() };
                let times = run_linear(&mut bench, gpu);
                let check = bench.readback_u32(&out_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PAGES as usize).expect("readback");
                assert_eq!(check, sec_probe.expected, "{label} GPU checksum mismatch");
                report(&format!("{label} section heap (sequential)"), &times);
            }
        }
    }
}


/// Cost of updating a two-level shader page table per submission by
/// (a) CopyBufferRegion per run of consecutive entries vs (b) one upload of
/// (index, value) pairs plus a compute scatter shader
/// (`VICTORY_D3D12_WARP=1 cargo test --release -p victory-gpu page_table_update_cost -- --ignored --nocapture`).
#[cfg(test)]
mod table_cost_probe {
    use super::*;

    const DIR_UINTS: usize = 262_144;
    const L2_BLOCKS: usize = 64;
    const L2_BLOCK_UINTS: usize = 16_384;
    const L2_UINTS: usize = L2_BLOCKS * L2_BLOCK_UINTS;
    const COUNTS: [usize; 4] = [16, 256, 4_096, 65_536];
    const RUNS: usize = 5;

    const SCATTER_HLSL: &str = "\
#define RS \"RootConstants(num32BitConstants=1, b0), SRV(t0), UAV(u0), UAV(u1)\"
cbuffer Params : register(b0) { uint count; };
ByteAddressBuffer updates : register(t0);
RWByteAddressBuffer dir_buf : register(u0);
RWByteAddressBuffer l2_buf : register(u1);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    uint2 pair = updates.Load2(tid.x << 3);
    if ((pair.x & 0x80000000u) != 0u) {
        dir_buf.Store((pair.x & 0x7FFFFFFFu) << 2, pair.y);
    } else {
        l2_buf.Store(pair.x << 2, pair.y);
    }
}
";

    fn compile_cs(device: &ID3D12Device, source: &str) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
        let bytes = crate::host::compile(source, s!("main"), s!("cs_5_1"))?;
        // SAFETY: `bytes` holds valid compiled DXBC with an embedded root signature.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &bytes)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })?;
            Ok((root, pso))
        }
    }

    fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, size: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed buffer creation.
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(size, flags), state, None, &mut res)? };
        res.ok_or_else(windows::core::Error::empty)
    }

    fn adapter_name(device: &ID3D12Device) -> String {
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: DXGI query from a live device's LUID.
        unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
                return "unknown".to_owned();
            };
            let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()) else {
                return "unknown".to_owned();
            };
            let Ok(desc) = adapter.GetDesc1() else {
                return "unknown".to_owned();
            };
            String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_owned()
        }
    }

    struct Bench {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        done: u64,
        event: HANDLE,
        stamps: ID3D12QueryHeap,
        stamp_back: ID3D12Resource,
        freq: u64,
    }

    impl Drop for Bench {
        fn drop(&mut self) {
            // SAFETY: our event handle.
            unsafe {
                let _ = windows::Win32::Foundation::CloseHandle(self.event);
            }
        }
    }

    impl Bench {
        fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
            // SAFETY: plain D3D12 objects owned by the test.
            unsafe {
                let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                let event = CreateEventW(None, false, false, None)?;
                let mut stamps: Option<ID3D12QueryHeap> = None;
                device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut stamps)?;
                let stamps = stamps.ok_or_else(windows::core::Error::empty)?;
                let stamp_back = buffer(device, D3D12_HEAP_TYPE_READBACK, 16, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)?;
                let freq = queue.GetTimestampFrequency()?.max(1);
                Ok(Self { device: device.clone(), queue, allocator, list, fence, done: 0, event, stamps, stamp_back, freq })
            }
        }

        fn submit(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList) -> windows::core::Result<()>) -> windows::core::Result<()> {
            // SAFETY: single-threaded test queue and allocator.
            unsafe {
                self.allocator.Reset()?;
                self.list.Reset(&self.allocator, None)?;
                record(&self.list)?;
                self.list.Close()?;
                self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
                self.done += 1;
                self.queue.Signal(&self.fence, self.done)?;
                self.fence.SetEventOnCompletion(self.done, self.event)?;
                if WaitForSingleObject(self.event, 30_000).0 != 0 {
                    return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
                }
                self.device.GetDeviceRemovedReason()
            }
        }

        fn measure(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList) -> windows::core::Result<()>) -> windows::core::Result<(f64, f64)> {
            let stamps = self.stamps.clone();
            let stamp_back = self.stamp_back.clone();
            let mut cpu_us = 0.0;
            self.submit(|list| {
                // SAFETY: valid query heap and readback buffer.
                unsafe {
                    list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    let t0 = std::time::Instant::now();
                    record(list)?;
                    cpu_us = t0.elapsed().as_secs_f64() * 1e6;
                    list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    list.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &stamp_back, 0);
                }
                Ok(())
            })?;
            let mut ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: 16 };
            // SAFETY: resolved two u64 timestamps.
            let ticks = unsafe {
                self.stamp_back.Map(0, Some(&range), Some(&mut ptr))?;
                let vals = std::slice::from_raw_parts(ptr.cast::<u64>(), 2).to_vec();
                self.stamp_back.Unmap(0, None);
                vals[1].saturating_sub(vals[0])
            };
            let card_us = ticks as f64 * 1e6 / self.freq as f64;
            Ok((card_us, cpu_us))
        }

        fn readback_u32(&mut self, src: &ID3D12Resource, state: D3D12_RESOURCE_STATES, count: usize) -> windows::core::Result<Vec<u32>> {
            let bytes = (count * 4) as u64;
            let back = buffer(&self.device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)?;
            self.submit(|list| {
                // SAFETY: valid resource transitions and copy region.
                unsafe {
                    list.ResourceBarrier(&[crate::host::transition(src, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    list.CopyBufferRegion(&back, 0, src, 0, bytes);
                    list.ResourceBarrier(&[crate::host::transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
                }
                Ok(())
            })?;
            let mut ptr = std::ptr::null_mut();
            // SAFETY: mapped `count` u32s.
            unsafe {
                back.Map(0, None, Some(&mut ptr))?;
                let out = std::slice::from_raw_parts(ptr.cast::<u32>(), count).to_vec();
                back.Unmap(0, None);
                Ok(out)
            }
        }
    }

    #[derive(Clone)]
    struct Run {
        is_dir: bool,
        start_idx: usize,
        values: Vec<u32>,
    }

    struct Submission {
        runs: Vec<Run>,
        pairs: Vec<[u32; 2]>,
    }

    #[derive(Clone, Copy)]
    enum Pattern {
        Scattered,
        RunsOf16,
    }

    impl Pattern {
        fn label(self) -> &'static str {
            match self {
                Self::Scattered => "scattered (run=1)",
                Self::RunsOf16 => "runs of 16",
            }
        }
    }

    fn build_submission(pattern: Pattern, n: usize, iter: usize) -> Submission {
        let dir_n = (n / 64).clamp(1, L2_BLOCKS);
        let l2_n = n - dir_n;
        let mut dir_entries = Vec::with_capacity(dir_n);
        let mut l2_entries = Vec::with_capacity(l2_n);
        let tag = ((iter as u32) + 1) << 20;

        match pattern {
            Pattern::Scattered => {
                for i in 0..dir_n {
                    let idx = (i * 4093 + iter * 7) % DIR_UINTS;
                    let val = 1 + ((i + iter) % L2_BLOCKS) as u32;
                    dir_entries.push((idx, val));
                }
                for i in 0..l2_n {
                    let idx = (i * 15 + iter * 3) % L2_UINTS;
                    let val = (1u32 << 27) | tag | (i as u32);
                    l2_entries.push((idx, val));
                }
            }
            Pattern::RunsOf16 => {
                for i in 0..dir_n {
                    let idx = (i * 4093 + iter * 7) % DIR_UINTS;
                    let val = 1 + ((i + iter) % L2_BLOCKS) as u32;
                    dir_entries.push((idx, val));
                }
                let mut rem = l2_n;
                let mut run_idx = 0usize;
                let mut elem = 0usize;
                while rem > 0 {
                    let len = rem.min(16);
                    let base = (run_idx * 256 + iter * 16) % L2_UINTS;
                    for j in 0..len {
                        let idx = (base + j) % L2_UINTS;
                        let val = (1u32 << 27) | tag | (elem as u32);
                        l2_entries.push((idx, val));
                        elem += 1;
                    }
                    rem -= len;
                    run_idx += 1;
                }
            }
        }

        dir_entries.sort_unstable_by_key(|e| e.0);
        l2_entries.sort_unstable_by_key(|e| e.0);

        let mut runs = Vec::new();
        let mut pairs = Vec::with_capacity(n);

        for (is_dir, list) in [(true, &dir_entries), (false, &l2_entries)] {
            let flag = if is_dir { 0x8000_0000u32 } else { 0 };
            for &(idx, val) in list {
                pairs.push([flag | (idx as u32), val]);
            }
            let mut i = 0;
            while i < list.len() {
                let start_idx = list[i].0;
                let mut values = vec![list[i].1];
                while i + 1 < list.len() && list[i + 1].0 == list[i].0 + 1 {
                    i += 1;
                    values.push(list[i].1);
                }
                runs.push(Run { is_dir, start_idx, values });
                i += 1;
            }
        }
        assert_eq!(pairs.len(), n);
        Submission { runs, pairs }
    }

    fn apply_shadow(sub: &Submission, shadow_dir: &mut [u32], shadow_l2: &mut [u32]) {
        for &[raw_idx, val] in &sub.pairs {
            if (raw_idx & 0x8000_0000) != 0 {
                shadow_dir[(raw_idx & 0x7FFF_FFFF) as usize] = val;
            } else {
                shadow_l2[raw_idx as usize] = val;
            }
        }
    }

    fn clear_tables(
        bench: &mut Bench,
        dir_buf: &ID3D12Resource,
        l2_buf: &ID3D12Resource,
        zero_up: &ID3D12Resource,
        shadow_dir: &mut [u32],
        shadow_l2: &mut [u32],
    ) {
        shadow_dir.fill(0);
        shadow_l2.fill(0);
        bench
            .submit(|list| {
                // SAFETY: zero_up is 4 MiB of zeros, valid for both dir_buf (1 MiB) and l2_buf (4 MiB).
                unsafe {
                    list.ResourceBarrier(&[
                        crate::host::transition(dir_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                        crate::host::transition(l2_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                    ]);
                    list.CopyBufferRegion(dir_buf, 0, zero_up, 0, (DIR_UINTS * 4) as u64);
                    list.CopyBufferRegion(l2_buf, 0, zero_up, 0, (L2_UINTS * 4) as u64);
                    list.ResourceBarrier(&[
                        crate::host::transition(dir_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                        crate::host::transition(l2_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    ]);
                }
                Ok(())
            })
            .expect("clear page tables");
    }

    fn median(xs: &[f64]) -> f64 {
        let mut s = xs.to_vec();
        s.sort_by(f64::total_cmp);
        s[s.len() / 2]
    }

    #[test]
    #[ignore = "measures page table update cost on WARP or real card"]
    fn page_table_update_cost() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let device = &host.device;
        let name = adapter_name(device);
        let mut bench = Bench::new(device).expect("bench");
        eprintln!("page_table_update_cost adapter: {name} (timestamp freq {} Hz)", bench.freq);

        let (scatter_root, scatter_pso) = compile_cs(device, SCATTER_HLSL).expect("compile scatter shader");

        let dir_bytes = (DIR_UINTS * 4) as u64;
        let l2_bytes = (L2_UINTS * 4) as u64;
        let dir_buf = buffer(device, D3D12_HEAP_TYPE_DEFAULT, dir_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON).expect("dir default");
        let l2_buf = buffer(device, D3D12_HEAP_TYPE_DEFAULT, l2_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON).expect("l2 default");

        let zero_up = buffer(device, D3D12_HEAP_TYPE_UPLOAD, l2_bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ).expect("zero upload");
        // SAFETY: mapping zero_up to fill with zeros once.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            zero_up.Map(0, None, Some(&mut ptr)).expect("map zero_up");
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, l2_bytes as usize);
            zero_up.Unmap(0, None);
        }

        // Initial transition from COMMON to NON_PIXEL_SHADER_RESOURCE.
        bench
            .submit(|list| {
                // SAFETY: initial transition.
                unsafe {
                    list.ResourceBarrier(&[
                        crate::host::transition(&dir_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                        crate::host::transition(&l2_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    ]);
                }
                Ok(())
            })
            .expect("init transitions");

        let max_pairs_bytes = (65_536 * 8) as u64;
        let upload_buf = buffer(device, D3D12_HEAP_TYPE_UPLOAD, max_pairs_bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ).expect("upload");
        // SAFETY: live buffers.
        let (up_gpu, dir_gpu, l2_gpu) = unsafe { (upload_buf.GetGPUVirtualAddress(), dir_buf.GetGPUVirtualAddress(), l2_buf.GetGPUVirtualAddress()) };

        let mut shadow_dir = vec![0u32; DIR_UINTS];
        let mut shadow_l2 = vec![0u32; L2_UINTS];

        for pattern in [Pattern::Scattered, Pattern::RunsOf16] {
            eprintln!("\n=== Pattern: {} ===", pattern.label());
            eprintln!("{:<28} {:>8} {:>12} {:>12} {:>8}", "method", "N", "card_us", "cpu_us", "runs");
            for &n in &COUNTS {
                let subs: Vec<Submission> = (0..=RUNS).map(|i| build_submission(pattern, n, i)).collect();
                let run_count = subs[0].runs.len();

                // (a) CopyBufferRegion per run of consecutive entries.
                clear_tables(&mut bench, &dir_buf, &l2_buf, &zero_up, &mut shadow_dir, &mut shadow_l2);
                let mut a_card = Vec::with_capacity(RUNS);
                let mut a_cpu = Vec::with_capacity(RUNS);
                for (idx, sub) in subs.iter().enumerate() {
                    let (card_us, cpu_us) = bench
                        .measure(|list| {
                            // SAFETY: upload_buf holds at least N * 4 bytes; runs target valid offsets.
                            unsafe {
                                let mut ptr = std::ptr::null_mut();
                                upload_buf.Map(0, None, Some(&mut ptr))?;
                                let mut off_u32 = 0usize;
                                let dst = ptr.cast::<u32>();
                                for run in &sub.runs {
                                    std::ptr::copy_nonoverlapping(run.values.as_ptr(), dst.add(off_u32), run.values.len());
                                    off_u32 += run.values.len();
                                }
                                upload_buf.Unmap(0, None);

                                list.ResourceBarrier(&[
                                    crate::host::transition(&dir_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                                    crate::host::transition(&l2_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                                ]);
                                let mut up_byte = 0u64;
                                for run in &sub.runs {
                                    let target = if run.is_dir { &dir_buf } else { &l2_buf };
                                    let bytes = (run.values.len() * 4) as u64;
                                    list.CopyBufferRegion(target, (run.start_idx * 4) as u64, &upload_buf, up_byte, bytes);
                                    up_byte += bytes;
                                }
                                list.ResourceBarrier(&[
                                    crate::host::transition(&dir_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                                    crate::host::transition(&l2_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                                ]);
                            }
                            Ok(())
                        })
                        .expect("measure (a)");
                    apply_shadow(sub, &mut shadow_dir, &mut shadow_l2);
                    if idx > 0 {
                        a_card.push(card_us);
                        a_cpu.push(cpu_us);
                    }
                }
                let got_dir = bench.readback_u32(&dir_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, DIR_UINTS).expect("readback dir (a)");
                let got_l2 = bench.readback_u32(&l2_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, L2_UINTS).expect("readback l2 (a)");
                assert_eq!(got_dir, shadow_dir, "dir mismatch in (a) N={n}");
                assert_eq!(got_l2, shadow_l2, "l2 mismatch in (a) N={n}");
                eprintln!("{:<28} {:>8} {:>12.2} {:>12.2} {:>8}", "(a) CopyBufferRegion/run", n, median(&a_card), median(&a_cpu), run_count);

                // (b) One upload of (index, value) pairs + compute scatter shader.
                clear_tables(&mut bench, &dir_buf, &l2_buf, &zero_up, &mut shadow_dir, &mut shadow_l2);
                let mut b_card = Vec::with_capacity(RUNS);
                let mut b_cpu = Vec::with_capacity(RUNS);
                let groups = (n as u32).div_ceil(64);
                for (idx, sub) in subs.iter().enumerate() {
                    let (card_us, cpu_us) = bench
                        .measure(|list| {
                            // SAFETY: upload_buf holds at least N * 8 bytes; compute root/UAVs are live.
                            unsafe {
                                let mut ptr = std::ptr::null_mut();
                                upload_buf.Map(0, None, Some(&mut ptr))?;
                                std::ptr::copy_nonoverlapping(sub.pairs.as_ptr(), ptr.cast::<[u32; 2]>(), sub.pairs.len());
                                upload_buf.Unmap(0, None);

                                list.ResourceBarrier(&[
                                    crate::host::transition(&dir_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                                    crate::host::transition(&l2_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                                ]);
                                list.SetComputeRootSignature(&scatter_root);
                                list.SetPipelineState(&scatter_pso);
                                list.SetComputeRoot32BitConstant(0, n as u32, 0);
                                list.SetComputeRootShaderResourceView(1, up_gpu);
                                list.SetComputeRootUnorderedAccessView(2, dir_gpu);
                                list.SetComputeRootUnorderedAccessView(3, l2_gpu);
                                list.Dispatch(groups, 1, 1);
                                list.ResourceBarrier(&[
                                    crate::host::transition(&dir_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                                    crate::host::transition(&l2_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                                ]);
                            }
                            Ok(())
                        })
                        .expect("measure (b)");
                    apply_shadow(sub, &mut shadow_dir, &mut shadow_l2);
                    if idx > 0 {
                        b_card.push(card_us);
                        b_cpu.push(cpu_us);
                    }
                }
                let got_dir = bench.readback_u32(&dir_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, DIR_UINTS).expect("readback dir (b)");
                let got_l2 = bench.readback_u32(&l2_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, L2_UINTS).expect("readback l2 (b)");
                assert_eq!(got_dir, shadow_dir, "dir mismatch in (b) N={n}");
                assert_eq!(got_l2, shadow_l2, "l2 mismatch in (b) N={n}");
                eprintln!("{:<28} {:>8} {:>12.2} {:>12.2} {:>8}", "(b) Compute scatter", n, median(&b_card), median(&b_cpu), 1);
            }
        }
    }
}

/// Checks whether opening a 64 MiB `SEC_COMMIT` section as a host heap leaks
/// system commit after process exit, and which cleanup/opening path avoids it.
///
/// Select the mode with `VICTORY_LEAK_WAY` = `a` | `b` | `c` | `d`.
#[cfg(test)]
mod leak_probe {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::*;

    const MIB_64: usize = 64 << 20;

    fn adapter_name(device: &ID3D12Device) -> String {
        // SAFETY: DXGI query from a live device's LUID.
        unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
                return "unknown".to_owned();
            };
            let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()) else {
                return "unknown".to_owned();
            };
            let Ok(desc) = adapter.GetDesc1() else {
                return "unknown".to_owned();
            };
            String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_owned()
        }
    }

    fn create_device() -> ID3D12Device {
        if std::env::var_os("VICTORY_D3D12_WARP").is_some() {
            return tests::warp().expect("WARP D3D12CreateDevice");
        }
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain D3D12 device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12CreateDevice");
        device.expect("device")
    }

    #[test]
    #[ignore = "opens one 64 MiB SEC_COMMIT section as a D3D12 heap (set VICTORY_LEAK_WAY=a|b|c|d)"]
    fn section_commit_leak() {
        let way = std::env::var("VICTORY_LEAK_WAY").unwrap_or_else(|_| "a".to_owned());
        assert!(matches!(way.as_str(), "a" | "b" | "c" | "d"), "VICTORY_LEAK_WAY must be a, b, c, or d; got {way:?}");

        let device = create_device();
        let name = adapter_name(&device);
        eprintln!("section_commit_leak way={way} adapter={name}");

        // SAFETY: creating a 64 MiB SEC_COMMIT section and mapping a 64 MiB view of it.
        let (handle, view) = unsafe {
            let handle = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_COMMIT,
                0,
                MIB_64 as u32,
                std::ptr::null(),
            );
            assert!(!handle.is_null(), "CreateFileMappingW failed: {}", std::io::Error::last_os_error());
            let view = mem::MapViewOfFile(handle, mem::FILE_MAP_ALL_ACCESS, 0, 0, MIB_64);
            assert!(!view.Value.is_null(), "MapViewOfFile failed: {}", std::io::Error::last_os_error());
            (handle, view)
        };

        let from = match way.as_str() {
            "d" => From::Part(view.Value as usize, MIB_64),
            _ => From::Section(handle as usize),
        };
        let heap = match open(&device, from) {
            Ok(h) => {
                eprintln!("  open: ok ({})", describe(&h));
                h
            }
            Err(e) => {
                eprintln!("  open: Err({:#010x}: {})", e.code().0, e.message());
                // SAFETY: cleaning up our view and handle before exiting.
                unsafe {
                    mem::UnmapViewOfFile(view);
                    windows_sys::Win32::Foundation::CloseHandle(handle);
                }
                drop(device);
                return;
            }
        };
        let buf = match place(&device, &heap, 0, MIB_64 as u64) {
            Ok(b) => {
                eprintln!("  place: ok");
                b
            }
            Err(e) => {
                eprintln!("  place: Err({:#010x}: {})", e.code().0, e.message());
                drop(heap);
                // SAFETY: cleaning up our view and handle before exiting.
                unsafe {
                    mem::UnmapViewOfFile(view);
                    windows_sys::Win32::Foundation::CloseHandle(handle);
                }
                drop(device);
                return;
            }
        };

        match way.as_str() {
            "a" => {
                // Exit with buffer, heap, view, section handle, and device still alive.
                std::mem::forget(buf);
                std::mem::forget(heap);
                std::mem::forget(device);
            }
            "b" => {
                drop(buf);
                drop(heap);
                // SAFETY: closing our section handle.
                unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };
                drop(device);
            }
            "c" => {
                // SAFETY: unmapping our view first before releasing buffer, heap, handle, device.
                let unmapped = unsafe { mem::UnmapViewOfFile(view) };
                assert_ne!(unmapped, 0, "UnmapViewOfFile failed: {}", std::io::Error::last_os_error());
                drop(buf);
                drop(heap);
                // SAFETY: closing our section handle.
                unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };
                drop(device);
            }
            "d" => {
                drop(buf);
                drop(heap);
                // SAFETY: unmapping our view and closing our section handle after the heap is released.
                unsafe {
                    let unmapped = mem::UnmapViewOfFile(view);
                    assert_ne!(unmapped, 0, "UnmapViewOfFile failed: {}", std::io::Error::last_os_error());
                    windows_sys::Win32::Foundation::CloseHandle(handle);
                }
                drop(device);
            }
            _ => unreachable!(),
        }
    }
}
