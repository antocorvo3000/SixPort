//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock, RwLockWriteGuard};
use std::time::Instant;

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

mod mapping;

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    virtual_alloc(
        base,
        size,
        kind,
        flags,
        protect,
        victory_gpu::title_memory_committed,
    )
}

fn virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
    on_commit: impl FnOnce(usize, usize),
) -> *mut c_void {
    // As the title asked (console bits too), for `VICTORY_SKIP_WC_BACK`.
    let protect_asked = protect;
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one. Its
            // protection is the piece's own (`VICTORY_SKIP_WC_PIECES`).
            victory_gpu::title_memory_piece(base as usize, size, protect_asked);
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let asked = kind;
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    let mut skip_commit_notice = false;
    if !constrained && kind & MEM_COMMIT != 0 && kind & MEM_RESERVE == 0 && !placeholder && size > 0 {
        // SAFETY: querying our own process address space.
        let mut info = MEMORY_BASIC_INFORMATION::default();
        let queried = unsafe {
            VirtualQueryEx(
                GetCurrentProcess(),
                base,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried != 0
            && info.State == MEM_COMMIT
            && (info.BaseAddress as usize) <= (base as usize)
            && (info.BaseAddress as usize).saturating_add(info.RegionSize)
                >= (base as usize).saturating_add(size)
        {
            victory_gpu::title_memory_redundant(
                victory_gpu::MapRedundant::AlreadyCommitted,
                size.div_ceil(PAGE).max(1) as u64,
            );
            let same_prot = (info.Protect & HOST_PROTECTION) == protect;
            if same_prot {
                victory_gpu::title_memory_redundant(victory_gpu::MapRedundant::SameProtect, 1);
                if map_skip_same() {
                    return ((base as usize) & !0xfff) as *mut c_void;
                }
            }
            if map_skip_same() {
                skip_commit_notice = true;
            }
        }
    }
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`victory_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                &mut parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    // Memory committed for the title: the GPU side's notes that blocks there
    // are uncommitted go (`VICTORY_ABSENT_ONCE`).
    if !at.is_null() && kind & MEM_COMMIT != 0 && !skip_commit_notice {
        // Windows rounds a fixed commit's address down to a page. The
        // caller's last byte can be in the next 64 KiB watch block.
        let start = if base.is_null() { at } else { base };
        on_commit(start as usize, size);
        // Private memory the video-memory layer may serve (it returns at
        // once while its switch is off).
        victory_gpu::note_committed(start as usize, size);
    }
    // Reservations the title asked write-combined (`VICTORY_SKIP_WC_BACK`).
    if !at.is_null() && base.is_null() {
        victory_gpu::title_memory_reserved(at as usize, size, protect_asked);
    }
    // Renderer port 1: the title's reservations for 32-bit graphics memory,
    // whose pages [`arrange`] puts in address order with the switch. (Grand Theft Auto VI
    // asks for its 32-bit heap with kind 0x42000, reserve and placeholder,
    // without the 64 KiB page bits: not `placeholder` above.)
    if !at.is_null() && constrained && asked & MEM_COMMIT == 0 && flags & ADDRESS_32BIT != 0 {
        LOW_RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).push((at as usize, size));
    }
    at
}

/// Renderer port 1 (`VICTORY_PORT_CONSTANTS=1`, off by default; the GPU
/// side's half is `victory_gpu`'s `port`): read here for xmem's part,
/// [`arrange`].
fn port_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("VICTORY_PORT_CONSTANTS").map_or(true, |v| v.trim() != "0"));
    *ON
}

/// Whether `Physical::touched` is kept: with the switch (and in tests).
fn track_touched() -> bool {
    port_on() || cfg!(test) || victory_gpu::page_lots() > 0
}

/// The title's reservations for 32-bit graphics memory without commit:
/// base and bytes (one, of 185 MB, in Grand Theft Auto VI).
static LOW_RESERVATIONS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Pages given another slice of their section so far by [`arrange`], and
/// the times it found a slice that was not fresh.
static ARRANGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Before `pages` are mapped at `base`: if `base` lies in a 32-bit
/// graphics reservation ([`LOW_RESERVATIONS`]) and the pages are all of one
/// section big enough for it, the page numbers are given the slices of that
/// section in the reservation's address order (each page the slice at its
/// offset in the reservation), so that the reservation becomes one stretch
/// of the section and the GPU side can open it as one heap.
///
/// Grand Theft Auto VI takes all the pages of its 185 MB heap in one call
/// and maps its five pieces in another order than their addresses: views of
/// one section in a scattered order, which nothing can place. Only fresh
/// slices are exchanged: never mapped, written or resolved for a write
/// (`Physical::touched`), so every one still reads as zeros and which
/// slice a number names is not observable by the title.
fn arrange(physical: &mut Physical, base: usize, pages: &[usize]) {
    let Some((first, bytes)) = LOW_RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .find(|&(at, len)| at <= base && base + pages.len() * PAGE <= at + len)
    else {
        return;
    };
    let Some(section) = pages.first().and_then(|p| physical.pages.get(p)).map(|s| s.section.clone()) else {
        return;
    };
    let reservation = bytes.div_ceil(PAGE);
    if section.pages < reservation || !pages.iter().all(|p| physical.pages.get(p).is_some_and(|s| Arc::ptr_eq(&s.section, &section))) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::warn!(
                at = format_args!("{base:#x}"),
                pages = pages.len(),
                section_pages = section.pages,
                reservation,
                "renderer port 1: pages mapped into the 32-bit heap are not of one section as big as it: left where they are"
            );
        }
        return;
    }
    let key = section.id;
    let fresh = |physical: &Physical, index: usize| !physical.touched.contains(&(key, index));
    // Which number has which slice of the section.
    let mut owner: HashMap<usize, usize> = physical
        .pages
        .iter()
        .filter(|(_, s)| Arc::ptr_eq(&s.section, &section))
        .map(|(&number, s)| (s.index, number))
        .collect();
    let mut moved = 0u64;
    for (i, number) in pages.iter().enumerate() {
        let want = (base - first) / PAGE + i;
        let Some(have) = physical.pages.get(number).map(|s| s.index) else {
            continue;
        };
        if have == want {
            continue;
        }
        if !fresh(physical, have) || !fresh(physical, want) {
            ARRANGED[1].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if let Some(other) = owner.get(&want).copied()
            && let Some(slice) = physical.pages.get_mut(&other)
        {
            slice.index = have;
            owner.insert(have, other);
            section.owners[have].store(other, Ordering::Relaxed);
        }
        if let Some(slice) = physical.pages.get_mut(number) {
            slice.index = want;
        }
        owner.insert(want, *number);
        section.owners[want].store(*number, Ordering::Relaxed);
        moved += 1;
    }
    if moved > 0 {
        let all = ARRANGED[0].fetch_add(moved, Ordering::Relaxed) + moved;
        tracing::info!(
            at = format_args!("{base:#x}"),
            pages = pages.len(),
            moved,
            all,
            not_fresh = ARRANGED[1].load(Ordering::Relaxed),
            "renderer port 1: the title's 32-bit graphics pages given their section's slices in address order"
        );
    }
}

/// Page lots: pages [`arrange_lots`] gave another slice, and the times a
/// run broke on a slice that was not fresh.
static ARRANGED_LOTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Page lots (`victory_gpu::page_lots`): before `pages` are mapped at
/// `base`, their numbers are given the slices that carry on the run of the
/// view just below `base` (with none there, of the first page's slice), so
/// that what the title maps one after another lies one after another in a
/// section and the card can place one buffer over it. Only fresh slices
/// change hands (never mapped, written or resolved for a write:
/// `Physical::touched`), which all read as zeros, so which slice a number
/// names is not observable by the title. The run stops at the first page
/// that cannot be given its slice.
fn arrange_lots(physical: &mut Physical, base: usize, pages: &[usize]) {
    let Some(first) = pages.first().and_then(|p| physical.pages.get(p)).cloned() else {
        return;
    };
    let (section, start) = match base.checked_sub(PAGE).and_then(|below| physical.slice_at(below)) {
        Some(s) if s.index + 1 < s.section.pages => (s.section.clone(), s.index + 1),
        _ => (first.section.clone(), first.index),
    };
    let fresh = |physical: &Physical, id: usize, index: usize| !physical.touched.contains(&(id, index));
    let mut moved = 0u64;
    for (i, number) in pages.iter().enumerate() {
        let want = start + i;
        if want >= section.pages {
            break;
        }
        let Some(have) = physical.pages.get(number).cloned() else {
            break;
        };
        if Arc::ptr_eq(&have.section, &section) && have.index == want {
            continue;
        }
        if !fresh(physical, have.section.id, have.index) || !fresh(physical, section.id, want) {
            ARRANGED_LOTS[1].fetch_add(1, Ordering::Relaxed);
            break;
        }
        // The number that has the wanted slice now takes this one's.
        let other = section.owners[want].load(Ordering::Relaxed);
        if other != *number
            && let Some(slice) = physical.pages.get_mut(&other)
            && Arc::ptr_eq(&slice.section, &section)
            && slice.index == want
        {
            *slice = have.clone();
            have.section.owners[have.index].store(other, Ordering::Relaxed);
        }
        physical.pages.insert(*number, Slice { section: section.clone(), index: want });
        section.owners[want].store(*number, Ordering::Relaxed);
        moved += 1;
    }
    if moved > 0 {
        let all = ARRANGED_LOTS[0].fetch_add(moved, Ordering::Relaxed) + moved;
        if all.is_power_of_two() || all < 64 {
            tracing::info!(
                at = format_args!("{base:#x}"),
                pages = pages.len(),
                moved,
                all,
                broke = ARRANGED_LOTS[1].load(Ordering::Relaxed),
                "page lots: pages given the slices that carry on their run"
            );
        }
    }
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // A view the title mapped and Windows has not been shown yet is mapped
    // for the title: shown first, so the answer says so.
    realize_range(address as usize, 1);
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            VirtualFree(address, 0, MEM_RELEASE);
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

static NEXT_SECTION: AtomicUsize = AtomicUsize::new(1);

/// A section of physical pages: its handle, unique id, number of pages, and
/// which pages have already been committed in the section.
struct Section {
    handle: HANDLE,
    id: usize,
    pages: usize,
    committed: Vec<AtomicU64>,
    /// Made committed whole (`SEC_COMMIT`): no page needs committing.
    whole: bool,
    /// By slice index, the page number last given that slice (page lots'
    /// [`arrange_lots`] keeps it; check it against `Physical::pages`).
    owners: Vec<AtomicUsize>,
    /// A view of the whole section of our own, made at its first write and
    /// kept until the section goes ([`View::map`]); 0 until then.
    window: std::sync::OnceLock<usize>,
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Section {
    fn new(handle: HANDLE, pages: usize, precommitted: bool) -> Self {
        let init = if precommitted { u64::MAX } else { 0 };
        let committed = (0..pages.div_ceil(64))
            .map(|_| AtomicU64::new(init))
            .collect();
        Self {
            handle,
            id: NEXT_SECTION.fetch_add(1, Ordering::Relaxed),
            pages,
            committed,
            whole: precommitted,
            owners: (0..pages).map(|_| AtomicUsize::new(0)).collect(),
            window: std::sync::OnceLock::new(),
        }
    }

    /// The section's own view, all of it ([`View::map`]); `None` if the host
    /// gave none.
    fn window(&self) -> Option<usize> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let at = *self.window.get_or_init(|| {
            // SAFETY: a section we own; the view stays until the section goes.
            unsafe { MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, self.pages * PAGE) }.Value as usize
        });
        (at != 0).then_some(at)
    }

    fn count_committed(&self, first: usize, count: usize) -> usize {
        let mut hits = 0usize;
        let mut idx = first;
        let end = (first + count).min(self.pages);
        while idx < end {
            let word = idx / 64;
            let until = ((word + 1) * 64).min(end);
            let mask = (u64::MAX >> (64 - (until - idx))) << (idx % 64);
            let bits = self.committed[word].load(Ordering::Acquire) & mask;
            hits += bits.count_ones() as usize;
            idx = until;
        }
        hits
    }

    fn mark_committed(&self, first: usize, count: usize) {
        let mut idx = first;
        let end = (first + count).min(self.pages);
        while idx < end {
            let word = idx / 64;
            let until = ((word + 1) * 64).min(end);
            let mask = (u64::MAX >> (64 - (until - idx))) << (idx % 64);
            self.committed[word].fetch_or(mask, Ordering::Release);
            idx = until;
        }
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        // While the handle is still open, so a GPU-dirty page can be written back.
        victory_gpu::note_section_freed(self.id);
        if let Some(&at) = self.window.get()
            && at != 0
        {
            use windows_sys::Win32::System::Memory::UnmapViewOfFile;
            // SAFETY: the section's own view, used by nothing once the
            // section goes (every user holds the section).
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }) };
        }
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.handle) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

impl Slice {
    /// The key in `Physical::shown` of the page `k` pages after this one.
    fn key(&self, k: usize) -> (usize, usize) {
        (self.section.id, self.index + k)
    }

    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.section, &other.section) && self.index == other.index
    }
}

#[derive(Default)]
struct Physical {
    next_page: usize,
    pages: HashMap<usize, Slice>,
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Where each page shows: by its section and its index there, the
    /// address of that page in every view that shows it now ([`PageRuns::written`];
    /// as upstream's c75fdba keeps it). The title maps pages where the
    /// card reads them and has them filled afterwards by DirectStorage,
    /// which writes through views of our own.
    shown: HashMap<(usize, usize), Vec<usize>>,
    /// With renderer port 1 ([`track_touched`]): the slices (as [`Slice::key`])
    /// ever mapped, or resolved for a write through a view of ours: not
    /// fresh for [`arrange`].
    touched: HashSet<(usize, usize)>,
}

static PHYSICAL: LazyLock<RwLock<Physical>> = LazyLock::new(|| {
    RwLock::new(Physical {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        ..Default::default()
    })
});

fn physical() -> RwLockWriteGuard<'static, Physical> {
    PHYSICAL.write().unwrap_or_else(|e| e.into_inner())
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    // A pagefile-backed section of `size` bytes, its pages committed when
    // first mapped or written (`commit`): the title asks for 6.1
    // GiB at once, which a busy host often cannot commit (error 1450).
    // Under Wine a committed section is a sparse file, free until touched,
    // and committing a reserved one page by page costs a wineserver request
    // each that scans every range committed so far: commit it whole there.
    // With page lots (`VICTORY_PAGE_LOTS`) committed whole too, so that the
    // card can open it as one heap, and cut in sections the card opens
    // (under 4 GiB: 4 GiB itself is refused); reserved again, in one
    // section, if Windows refuses.
    let create = |bytes: usize, whole: bool| {
        // SAFETY: plain section creation.
        unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | if whole { SEC_COMMIT } else { SEC_RESERVE },
                (bytes as u64 >> 32) as u32,
                bytes as u32,
                std::ptr::null(),
            )
        }
    };
    let lots = victory_gpu::page_lots() > 0 && !on_wine();
    let mut sections: Vec<Arc<Section>> = Vec::new();
    if lots {
        let lot_pages = if victory_gpu::pages::enabled() {
            victory_gpu::pages::SECTION_PAGES
        } else {
            LOT_PAGES
        };
        let mut left = n;
        while left > 0 {
            let take = left.min(lot_pages);
            let handle = create(take * PAGE, true);
            if handle.is_null() {
                let error = std::io::Error::last_os_error();
                tracing::warn!(n, %error, "page lots: the page pool could not be committed whole; reserved instead");
                sections.clear();
                break;
            }
            sections.push(Arc::new(Section::new(handle, take, true)));
            left -= take;
        }
    }
    if sections.is_empty() {
        let handle = create(size, on_wine());
        if handle.is_null() {
            let error = std::io::Error::last_os_error();
            tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
            // SAFETY: checked non-null.
            unsafe { count.write(0) };
            return 0;
        }
        sections.push(Arc::new(Section::new(handle, n, on_wine())));
    }
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    for section in &sections {
        // For the GPU side's in-place census: only a committed section can
        // be opened as a host heap.
        victory_gpu::title_memory_section(section.handle as usize, (section.pages * PAGE) as u64, section.whole);
    }
    if lots && sections[0].whole {
        tracing::info!(n, mb = size >> 20, sections = sections.len(), "page lots: the page pool made committed whole");
    }
    let mut physical = physical();
    let first = physical.next_page;
    physical.next_page += n * FRAMES;
    let mut k = 0;
    for section in &sections {
        for index in 0..section.pages {
            let number = first + k * FRAMES;
            section.owners[index].store(number, Ordering::Relaxed);
            physical.pages.insert(number, Slice { section: section.clone(), index });
            // SAFETY: the title passes room for `n` page numbers.
            unsafe { pages.add(k).write(number) };
            k += 1;
        }
    }
    1
}

/// Page lots without shader pages: the most pages in one section
/// (4000 MiB, under the card's 4 GiB limit for opened heaps).
const LOT_PAGES: usize = 64_000;

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let note = victory_gpu::switched_on();
    let mut freed = Vec::new();
    {
        let mut physical = physical();
        for i in 0..n {
            // SAFETY: the title passes `n` page numbers.
            let number = unsafe { *pages.add(i) };
            if note {
                if let Some(slice) = physical.pages.remove(&number) {
                    freed.push((slice.section.id, slice.index as u64 * PAGE as u64));
                }
            } else {
                physical.pages.remove(&number);
            }
        }
    }
    if note {
        victory_gpu::note_pages_freed(&freed);
    }
    1
}

/// Consecutive slices of one section, committed and writable, through the
/// section's own view ([`Section::window`]).
struct View {
    at: usize,
    len: usize,
}

impl View {
    /// `n` slices from `slice` on.
    ///
    /// Every write of DirectStorage's into physical pages (some 270,000 a
    /// run) mapped a view of its pages, committed it, faulted each 4 KiB
    /// page in and unmapped it again, each step under the process's one
    /// lock of its address space, which the title's mapping calls and the
    /// guards wait for too. One view of the whole section, kept for as long
    /// as the section lives, pays the faults once per page and no mapping
    /// call at all after the first.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        let window = slice.section.window()?;
        let at = window + slice.index * PAGE;
        let view = View { at, len: n * PAGE };
        commit_slice(at, slice, n).then_some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.len) }
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table, which the
/// title's own mapping calls share with every DirectStorage worker. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let mut physical = physical();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let slice = physical.pages.get(page)?.clone();
        if track_touched() {
            physical.touched.insert(slice.key(0));
        }
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice, 1)),
        }
    }
    Some(runs)
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page: each view
/// costs a map, a commit and an unmap (which flushes every core's TLB).
/// False if a page is unknown or the host fails.
#[cfg(test)]
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    resolve_pages(pages, offset, data.len()).is_some_and(|runs| runs.write(data))
}

/// A destination's physical pages resolved to their sections: the page
/// numbers are read once, and the sections are held, so the title may
/// change its page list or free the pages before the write without the
/// write going astray (DirectStorage resolves a request's list when the
/// title submits it).
pub(crate) struct PageRuns {
    runs: Vec<(Slice, usize)>,
    within: usize,
    len: usize,
}

thread_local! {
    static WRITTEN_PIECES: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Bytes `[offset, offset + len)` of `pages`, resolved; `None` if a page
/// is unknown.
pub(crate) fn resolve_pages(pages: &[usize], offset: usize, len: usize) -> Option<PageRuns> {
    Some(PageRuns {
        runs: runs(pages, offset, len)?,
        within: offset % PAGE,
        len,
    })
}

impl PageRuns {
    /// The bytes in place when they are one run of one section.
    pub(crate) fn window(&self) -> Option<PageWindow> {
        let [(slice, n)] = self.runs.as_slice() else {
            return None;
        };
        Some(PageWindow {
            view: View::map(slice, *n)?,
            within: self.within,
            len: self.len,
        })
    }

    /// The first `len` bytes have been written through a view of our own:
    /// the GPU side is told at every title address that shows them
    /// (`victory_gpu::title_memory_written`), for the pages as resolved (a page the title has since unmapped or freed shows
    /// nowhere and is not told).
    pub(crate) fn written(&self, len: usize) {
        if victory_gpu::page_notices_lean() {
            WRITTEN_PIECES.with_borrow_mut(|pieces| {
                self.written_ranges(len, pieces);
                victory_gpu::title_pages_written(pieces);
            });
        } else {
            let mut pieces = Vec::new();
            self.written_pieces(&physical(), len, &mut pieces);
            for (at, bytes) in merged(pieces) {
                victory_gpu::title_memory_written(at, bytes, true);
            }
        }
    }

    fn written_ranges(&self, len: usize, pieces: &mut Vec<(usize, usize)>) {
        pieces.clear();
        if len == 0 {
            return;
        }
        // Allow for one title address per page before taking the lock.
        pieces.reserve((self.within + len.min(self.len)).div_ceil(PAGE));
        self.written_pieces(&PHYSICAL.read().unwrap_or_else(|e| e.into_inner()), len, pieces);
        // Keep the same byte ranges as the old path, including its
        // handling of overlapping views of repeated physical pages.
        pieces.sort_unstable();
        pieces.dedup_by(|next, prev| {
            if prev.0 + prev.1 != next.0 {
                return false;
            }
            prev.1 += next.1;
            true
        });
    }

    /// Snapshot the addresses while mappings are stable. Sorting, merging
    /// and notifying all run after the page-table lock has been released.
    fn written_pieces(&self, physical: &Physical, len: usize, pieces: &mut Vec<(usize, usize)>) {
        let (mut within, mut left) = (self.within, len.min(self.len));
        for (slice, n) in &self.runs {
            for k in 0..*n {
                if left == 0 {
                    return;
                }
                let bytes = (PAGE - within).min(left);
                if let Some(addresses) = physical.shown.get(&slice.key(k)) {
                    pieces.extend(addresses.iter().map(|&at| (at + within, bytes)));
                }
                (within, left) = (0, left - bytes);
            }
        }
    }

    /// Copies `data` (at most `len` bytes) in. False if the host fails.
    pub(crate) fn write(&self, data: &[u8]) -> bool {
        let (mut within, mut done) = (self.within, 0);
        for (slice, n) in &self.runs {
            if done == data.len() {
                break;
            }
            let Some(mut view) = View::map(slice, *n) else {
                return false;
            };
            let k = (n * PAGE - within).min(data.len() - done);
            view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
            (within, done) = (0, done + k);
        }
        true
    }
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: View,
    within: usize,
    len: usize,
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        &mut self.view.bytes()[within..within + len]
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
#[cfg(test)]
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    resolve_pages(pages, offset, len)?.window()
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it (the GPU side's guards fault only on a write at the
/// guarded address itself). Empty if no view shows them. Byte for byte,
/// not by whole pages: the title packs several small textures into one
/// page and fills each with a request of its own.
#[cfg(test)]
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let physical = physical();
        for (i, page) in touched.iter().enumerate() {
            let Some(addresses) = physical.pages.get(page).and_then(|slice| physical.shown.get(&slice.key(0))) else {
                continue;
            };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            pieces.extend(addresses.iter().map(|&at| (at + lo, hi - lo)));
        }
    }
    merged(pieces)
}

/// `pieces` (address, bytes) sorted and joined where they touch.
fn merged(mut pieces: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct MapCounts {
    map_calls: u64,
    scatter_calls: u64,
    pages_mapped: u64,
    pages_unmapped: u64,
    alias_calls: u64,
    alias_pages: u64,
    repeat_calls: u64,
    repeat_pages: u64,
    alias_unmapped: u64,
}

impl MapCounts {
    fn since(self, prev: Self) -> Self {
        Self {
            map_calls: self.map_calls.saturating_sub(prev.map_calls),
            scatter_calls: self.scatter_calls.saturating_sub(prev.scatter_calls),
            pages_mapped: self.pages_mapped.saturating_sub(prev.pages_mapped),
            pages_unmapped: self.pages_unmapped.saturating_sub(prev.pages_unmapped),
            alias_calls: self.alias_calls.saturating_sub(prev.alias_calls),
            alias_pages: self.alias_pages.saturating_sub(prev.alias_pages),
            repeat_calls: self.repeat_calls.saturating_sub(prev.repeat_calls),
            repeat_pages: self.repeat_pages.saturating_sub(prev.repeat_pages),
            alias_unmapped: self.alias_unmapped.saturating_sub(prev.alias_unmapped),
        }
    }
}

/// Counters sizing how often and how many pages the title changes in its GPU
/// memory map through `XMemMapPhysicalPages`, `XMemMapPhysicalPagesScatter`,
/// `map_alias`, and `map_repeated_alias`.
struct MapCounters {
    map_calls: AtomicU64,
    scatter_calls: AtomicU64,
    pages_mapped: AtomicU64,
    pages_unmapped: AtomicU64,
    alias_calls: AtomicU64,
    alias_pages: AtomicU64,
    repeat_calls: AtomicU64,
    repeat_pages: AtomicU64,
    alias_unmapped: AtomicU64,
}

impl MapCounters {
    const fn new() -> Self {
        Self {
            map_calls: AtomicU64::new(0),
            scatter_calls: AtomicU64::new(0),
            pages_mapped: AtomicU64::new(0),
            pages_unmapped: AtomicU64::new(0),
            alias_calls: AtomicU64::new(0),
            alias_pages: AtomicU64::new(0),
            repeat_calls: AtomicU64::new(0),
            repeat_pages: AtomicU64::new(0),
            alias_unmapped: AtomicU64::new(0),
        }
    }

    fn record_map(&self, pages: u64, unmap: bool) {
        self.map_calls.fetch_add(1, Ordering::Relaxed);
        if pages > 0 {
            if unmap {
                self.pages_unmapped.fetch_add(pages, Ordering::Relaxed);
            } else {
                self.pages_mapped.fetch_add(pages, Ordering::Relaxed);
            }
        }
    }

    fn record_scatter(&self, mapped: u64, unmapped: u64) {
        self.scatter_calls.fetch_add(1, Ordering::Relaxed);
        if mapped > 0 {
            self.pages_mapped.fetch_add(mapped, Ordering::Relaxed);
        }
        if unmapped > 0 {
            self.pages_unmapped.fetch_add(unmapped, Ordering::Relaxed);
        }
    }

    fn record_alias(&self, pages: u64, unmap: bool) {
        self.alias_calls.fetch_add(1, Ordering::Relaxed);
        if pages > 0 {
            if unmap {
                self.pages_unmapped.fetch_add(pages, Ordering::Relaxed);
                self.alias_unmapped.fetch_add(pages, Ordering::Relaxed);
            } else {
                self.alias_pages.fetch_add(pages, Ordering::Relaxed);
            }
        }
    }

    fn record_repeat(&self, pages: u64, unmap: bool) {
        self.repeat_calls.fetch_add(1, Ordering::Relaxed);
        if pages > 0 {
            if unmap {
                self.pages_unmapped.fetch_add(pages, Ordering::Relaxed);
                self.alias_unmapped.fetch_add(pages, Ordering::Relaxed);
            } else {
                self.repeat_pages.fetch_add(pages, Ordering::Relaxed);
            }
        }
    }

    fn snapshot(&self) -> MapCounts {
        MapCounts {
            map_calls: self.map_calls.load(Ordering::Relaxed),
            scatter_calls: self.scatter_calls.load(Ordering::Relaxed),
            pages_mapped: self.pages_mapped.load(Ordering::Relaxed),
            pages_unmapped: self.pages_unmapped.load(Ordering::Relaxed),
            alias_calls: self.alias_calls.load(Ordering::Relaxed),
            alias_pages: self.alias_pages.load(Ordering::Relaxed),
            repeat_calls: self.repeat_calls.load(Ordering::Relaxed),
            repeat_pages: self.repeat_pages.load(Ordering::Relaxed),
            alias_unmapped: self.alias_unmapped.load(Ordering::Relaxed),
        }
    }
}

struct MapLogGate {
    start: OnceLock<Instant>,
    last_ms: AtomicU64,
    prev: Mutex<MapCounts>,
}

impl MapLogGate {
    const fn new() -> Self {
        Self {
            start: OnceLock::new(),
            last_ms: AtomicU64::new(0),
            prev: Mutex::new(MapCounts {
                map_calls: 0,
                scatter_calls: 0,
                pages_mapped: 0,
                pages_unmapped: 0,
                alias_calls: 0,
                alias_pages: 0,
                repeat_calls: 0,
                repeat_pages: 0,
                alias_unmapped: 0,
            }),
        }
    }

    /// Returns the elapsed window in milliseconds and the counter deltas at most
    /// once per second.
    fn take_if_due(&self, now: Instant, counters: &MapCounters) -> Option<(u64, MapCounts)> {
        let start = *self.start.get_or_init(|| now);
        let now_ms = now.saturating_duration_since(start).as_millis() as u64;
        let prev_ms = self.last_ms.load(Ordering::Relaxed);
        let elapsed_ms = now_ms.saturating_sub(prev_ms);
        if elapsed_ms < 1000 {
            return None;
        }
        if self
            .last_ms
            .compare_exchange(prev_ms, now_ms, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return None;
        }
        let mut prev = self.prev.lock().unwrap_or_else(|e| e.into_inner());
        let current = counters.snapshot();
        let delta = current.since(*prev);
        *prev = current;
        Some((elapsed_ms, delta))
    }
}

static MAP_COUNTERS: MapCounters = MapCounters::new();
static MAP_LOG_GATE: MapLogGate = MapLogGate::new();

fn maybe_log_map_counters() {
    let Some((elapsed_ms, delta)) = MAP_LOG_GATE.take_if_due(Instant::now(), &MAP_COUNTERS) else {
        return;
    };
    tracing::info!(
        elapsed_ms,
        map_calls = delta.map_calls,
        scatter_calls = delta.scatter_calls,
        pages_mapped = delta.pages_mapped,
        pages_unmapped = delta.pages_unmapped,
        alias_calls = delta.alias_calls + delta.repeat_calls,
        alias_pages = delta.alias_pages + delta.repeat_pages,
        repeat_calls = delta.repeat_calls,
        repeat_pages = delta.repeat_pages,
        alias_unmapped = delta.alias_unmapped,
        "xmem GPU memory map changes"
    );
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let _timed = mapping::measure();
    MAP_COUNTERS.record_map(n as u64, pages.is_null());
    maybe_log_map_counters();
    map_physical_pages(address, n, pages)
}

#[cfg(test)]
thread_local! {
    static MAP_SKIP_SAME_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn map_skip_same() -> bool {
    #[cfg(test)]
    if let Some(v) = MAP_SKIP_SAME_IN_TEST.with(std::cell::Cell::get) {
        return v;
    }
    victory_gpu::map_skip_same()
}

fn has_view_overlap(physical: &Physical, base: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let end = base.saturating_add(len);
    if let Some((&at, &(size, _))) = physical.views.range(..=base).next_back()
        && at + size > base
    {
        return true;
    }
    physical.views.range(base + 1..end).next().is_some()
}

fn replace_view_in_place(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    if !unmap_view(base) {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            "unmapping physical page failed"
        );
        return false;
    }
    forget_view(physical, base);
    if lazy_on() {
        note_view(physical, base, len, slice.clone());
        lazy_insert(base, len, slice);
        return true;
    }
    if !show_view(base, len, &slice) {
        victory_gpu::title_memory_remapped(base, len);
        return false;
    }
    note_view(physical, base, len, slice);
    true
}

fn map_physical_pages(address: *mut c_void, n: usize, pages: *const usize) -> *mut c_void {
    let _pages = victory_gpu::pages::mapping();
    let base = address as usize;
    let skip = map_skip_same();
    if n == 0 && skip {
        return address;
    }
    let mut physical = physical();
    if pages.is_null() {
        if !has_view_overlap(&physical, base, n * PAGE) {
            if n > 0 {
                victory_gpu::title_memory_redundant(victory_gpu::MapRedundant::SamePage, n as u64);
            }
            if skip {
                return address;
            }
        }
        let (from, to) = reach(&physical, base, n * PAGE);
        let _changing = victory_gpu::title_memory_remapping(from, to - from);
        unmap(&mut physical, base, n * PAGE);
        return address;
    }
    // SAFETY: the title passes `n` page numbers.
    let pages = unsafe { std::slice::from_raw_parts(pages, n) };
    if port_on() {
        arrange(&mut physical, base, pages);
    }
    if victory_gpu::page_lots() > 0 {
        arrange_lots(&mut physical, base, pages);
    }
    let mut same_page = 0u64;
    let mut unmap_map = 0u64;
    let mut changed = Vec::new();
    for (i, &page) in pages.iter().enumerate() {
        let at = base + i * PAGE;
        let is_same = physical
            .pages
            .get(&page)
            .is_some_and(|target| physical.slice_at(at).is_some_and(|cur| cur.same(target)));
        if is_same {
            same_page += 1;
        } else {
            if physical.view_at(at).is_some() {
                unmap_map += 1;
            }
            match changed.last_mut() {
                Some((_, end)) if *end == i => *end = i + 1,
                _ => changed.push((i, i + 1)),
            }
        }
    }
    victory_gpu::title_memory_redundant(victory_gpu::MapRedundant::SamePage, same_page);
    victory_gpu::title_memory_redundant(victory_gpu::MapRedundant::UnmapThenMap, unmap_map);
    if skip {
        if changed.is_empty() {
            return address;
        }
        let spans = merged(
            changed
                .iter()
                .map(|&(s, e)| {
                    let (from, to) = reach(&physical, base + s * PAGE, (e - s) * PAGE);
                    (from, to - from)
                })
                .collect(),
        );
        let _changing = victory_gpu::title_memory_remapping_ranges(&spans);
        for (s, e) in changed {
            let mut i = s;
            while i < e {
                let Some(first) = physical.pages.get(&pages[i]).cloned() else {
                    tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
                    return std::ptr::null_mut();
                };
                let run = 1 + pages[i + 1..e]
                    .iter()
                    .zip(1..)
                    .take_while(|&(page, k)| {
                        physical.pages.get(page).is_some_and(|s| {
                            Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                        })
                    })
                    .count();
                let run_base = base + i * PAGE;
                // Views already cut where the run's pages go (one view, one
                // per page, or the pieces of `VIEW_SPAN`): each is replaced
                // where it is, no placeholder split and nothing around it
                // mapped again.
                if let Some(tiles) = tiling_views(&physical, run_base, run_base + run * PAGE) {
                    for (view, len) in tiles {
                        let slice = Slice {
                            section: first.section.clone(),
                            index: first.index + (view - run_base) / PAGE,
                        };
                        if !replace_view_in_place(&mut physical, view, len, slice) {
                            return std::ptr::null_mut();
                        }
                    }
                } else {
                    unmap(&mut physical, run_base, run * PAGE);
                    if !map(&mut physical, run_base, run * PAGE, first) {
                        return std::ptr::null_mut();
                    }
                }
                i += run;
            }
        }
        return address;
    }
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`victory_gpu::title_memory_remapping`); reads of other
    // bytes go on.
    let (from, to) = reach(&physical, base, n * PAGE);
    let _changing = victory_gpu::title_memory_remapping(from, to - from);
    unmap(&mut physical, base, n * PAGE);
    let mut i = 0;
    while i < n {
        let Some(first) = physical.pages.get(&pages[i]).cloned() else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + pages[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(page, k)| {
                physical.pages.get(page).is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if !map(&mut physical, base + i * PAGE, run * PAGE, first) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    let _pages = victory_gpu::pages::mapping();
    let (mapped, unmapped) = if pages.is_null() {
        (0, n as u64)
    } else {
        let mut mapped = 0u64;
        let mut unmapped = 0u64;
        for i in 0..n {
            // SAFETY: the title passes `n` page numbers when `pages` is non-null.
            if unsafe { *pages.add(i) } == 0 {
                unmapped += 1;
            } else {
                mapped += 1;
            }
        }
        (mapped, unmapped)
    };
    MAP_COUNTERS.record_scatter(mapped, unmapped);
    maybe_log_map_counters();
    let threads = mapping::threads();
    if threads > 1 && n > 1 {
        let _timed = mapping::measure();
        // SAFETY: the title passes these arrays with `n` elements. Copy their
        // contents while the original mappings still exist.
        let requested: Vec<_> = (0..n)
            .map(|i| unsafe { (*addresses.add(i) as usize, if pages.is_null() { 0 } else { *pages.add(i) }) })
            .collect();
        return mapping::scatter(&requested, threads).into();
    }
    for i in 0..n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        if map_physical_pages(address, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let _timed = mapping::measure();
    MAP_COUNTERS.record_alias(len.div_ceil(PAGE as u64), from == 0);
    maybe_log_map_counters();
    map_alias_with_threads(to, from, len, mapping::threads())
}

fn map_alias_with_threads(to: u64, from: u64, len: u64, threads: usize) -> bool {
    let _pages = victory_gpu::pages::mapping();
    let (to, from, len) = (to as usize, from as usize, len as usize);
    let skip = map_skip_same();
    if len == 0 && skip {
        return true;
    }
    let mut physical = physical();
    if from == 0 {
        if !has_view_overlap(&physical, to, len) {
            if len >= PAGE {
                victory_gpu::title_memory_redundant(
                    victory_gpu::MapRedundant::SamePage,
                    (len / PAGE) as u64,
                );
            }
            if skip {
                return true;
            }
        }
        let (start, end) = reach(&physical, to, len);
        let _changing = victory_gpu::title_memory_remapping(start, end - start);
        if threads > 1 && let Some(ok) = mapping::alias_range(&mut physical, to, from, len, threads) {
            return ok;
        }
        unmap(&mut physical, to, len);
        return true;
    }
    let disjoint = to
        .checked_add(len)
        .zip(from.checked_add(len))
        .is_some_and(|(to_end, from_end)| !(from < to_end && to < from_end));
    if disjoint && len >= PAGE {
        let mut same_page = 0u64;
        let mut unmap_map = 0u64;
        let mut changed = Vec::new();
        for k in (0..len).step_by(PAGE) {
            let dst = to + k;
            let is_same = physical
                .slice_at(from + k)
                .is_some_and(|target| physical.slice_at(dst).is_some_and(|cur| cur.same(&target)));
            if is_same {
                same_page += 1;
            } else {
                if physical.view_at(dst).is_some() {
                    unmap_map += 1;
                }
                match changed.last_mut() {
                    Some((_, end)) if *end == k => *end = k + PAGE,
                    _ => changed.push((k, k + PAGE)),
                }
            }
        }
        victory_gpu::title_memory_redundant(victory_gpu::MapRedundant::SamePage, same_page);
        victory_gpu::title_memory_redundant(victory_gpu::MapRedundant::UnmapThenMap, unmap_map);
        if skip {
            if changed.is_empty() {
                return true;
            }
            let spans = merged(
                changed
                    .iter()
                    .map(|&(s, e)| {
                        let (r_start, r_end) = reach(&physical, to + s, e - s);
                        (r_start, r_end - r_start)
                    })
                    .collect(),
            );
            let _changing = victory_gpu::title_memory_remapping_ranges(&spans);
            if threads > 1 && let Some(ok) = mapping::alias_range(&mut physical, to, from, len, threads) {
                return ok;
            }
            for (s, e) in changed {
                for k in (s..e).step_by(PAGE) {
                    let Some(slice) = physical.slice_at(from + k) else {
                        return false;
                    };
                    let dst = to + k;
                    if physical.views.get(&dst).is_some_and(|&(v_len, _)| v_len == PAGE) {
                        if !replace_view_in_place(&mut physical, dst, PAGE, slice) {
                            return false;
                        }
                    } else {
                        unmap(&mut physical, dst, PAGE);
                        if !map(&mut physical, dst, PAGE, slice) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }
    }
    // As in `XMemMapPhysicalPages`: no read in place meets the gap.
    let (start, end) = reach(&physical, to, len);
    let _changing = victory_gpu::title_memory_remapping(start, end - start);
    if threads > 1 && let Some(ok) = mapping::alias_range(&mut physical, to, from, len, threads) {
        return ok;
    }
    unmap(&mut physical, to, len);
    for k in (0..len).step_by(PAGE) {
        let Some(slice) = physical.slice_at(from + k) else {
            return false;
        };
        if !map(&mut physical, to + k, PAGE, slice) {
            return false;
        }
    }
    true
}

impl Physical {
    fn view_at(&self, at: usize) -> Option<(usize, usize, &Slice)> {
        let (&base, (len, slice)) = self.views.range(..=at).next_back()?;
        (at < base + len).then_some((base, *len, slice))
    }

    fn slice_at(&self, at: usize) -> Option<Slice> {
        let (base, _, slice) = self.view_at(at)?;
        Some(Slice {
            index: slice.index + (at - base) / PAGE,
            section: slice.section.clone(),
        })
    }
}

pub(crate) fn map_repeated_alias(to: u64, from: u64, count: u32) -> bool {
    let _timed = mapping::measure();
    MAP_COUNTERS.record_repeat(u64::from(count), from == 0);
    maybe_log_map_counters();
    mapping::repeat(to, from, count, mapping::threads())
}

pub(crate) fn parallel_mapping_enabled() -> bool {
    mapping::enabled()
}

/// No view crosses a boundary of this many bytes. Changing the mapping of
/// a few pages takes away the views holding them whole and maps again what
/// stays of them (`unmap`); Windows tears down every resident page of a
/// view it unmaps, holding the process's address space while it does (the
/// guards' protections, write faults and write-watch askings of every other
/// thread wait). With views as long as the title's first mappings (hundreds
/// of MB), each change of a streamed page cost about a millisecond and a
/// half (run 282: 62 changes, 89.6 ms a frame while loading). Cut at 2 MiB,
/// a change costs at most that much around it, and the views of a large
/// mapping number one per 2 MiB.
const VIEW_SPAN: usize = 2 << 20;

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in placeholders that hold no view: one view for each piece of
/// the range between two boundaries of [`VIEW_SPAN`].
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    let end = base.saturating_add(len);
    let mut at = base;
    while at < end {
        let piece = (at / VIEW_SPAN + 1).saturating_mul(VIEW_SPAN).min(end) - at;
        let shown = Slice {
            section: slice.section.clone(),
            index: slice.index + (at - base) / PAGE,
        };
        if lazy_on() {
            note_view(physical, at, piece, shown.clone());
            lazy_insert(at, piece, shown);
            at += piece;
            continue;
        }
        one_placeholder(at, piece);
        if !show_view(at, piece, &shown) {
            return false;
        }
        note_view(physical, at, piece, shown);
        at += piece;
    }
    true
}

/// The views that tile `[base, end)` exactly, as (address, bytes): the first
/// starts at `base`, each starts where the one before ends, the last ends
/// at `end`. `None` if the range holds a gap or a view reaching out of it.
fn tiling_views(physical: &Physical, base: usize, end: usize) -> Option<Vec<(usize, usize)>> {
    let mut at = base;
    let mut tiles = Vec::new();
    for (&view, &(len, _)) in physical.views.range(base..end) {
        if view != at {
            return None;
        }
        at = view + len;
        tiles.push((view, len));
    }
    (at == end && !tiles.is_empty()).then_some(tiles)
}

/// The placeholder holding `at`, as (start, end).
fn placeholder_at(at: usize) -> Option<(usize, usize)> {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    let began = std::time::Instant::now();
    // SAFETY: a query of our own process into a sized structure.
    let n = unsafe {
        VirtualQueryEx(GetCurrentProcess(), at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
    };
    victory_gpu::title_memory_call(victory_gpu::MapCall::Query, 0, began);
    (n != 0).then(|| (info.AllocationBase as usize, info.BaseAddress as usize + info.RegionSize))
}

/// Makes `[base, base + len)`, which holds no view, exactly one placeholder,
/// as a view must replace. Mostly it lies in one placeholder, which is split
/// to size. It may also lie across several: taking views away leaves a
/// placeholder for each, so pages changed one by one in a range leave it
/// in pieces, which a later mapping of the whole range must join (Windows
/// refuses a view over two placeholders).
fn one_placeholder(base: usize, len: usize) {
    /// `VirtualFree`'s flag joining adjacent placeholders.
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    let end = base + len;
    let Some((first_start, first_end)) = placeholder_at(base) else {
        split_placeholder(base, len);
        return;
    };
    if first_end >= end {
        split_placeholder(base, len);
        return;
    }
    if first_start < base {
        split_placeholder(base, first_end - base);
    }
    if let Some((last_start, last_end)) = placeholder_at(end - 1)
        && last_end > end
    {
        split_placeholder(last_start, end - last_start);
    }
    let began = std::time::Instant::now();
    // SAFETY: placeholders only, which now start at `base` and end at `end`.
    unsafe {
        VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS);
    }
    victory_gpu::title_memory_call(victory_gpu::MapCall::Join, len, began);
}

fn split_placeholder(base: usize, len: usize) {
    let began = std::time::Instant::now();
    // SAFETY: affects placeholders only and can fail if already split.
    unsafe {
        VirtualFree(
            base as *mut c_void,
            len,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        );
    }
    victory_gpu::title_memory_call(victory_gpu::MapCall::Split, len, began);
}

/// Map a section into a placeholder that has already been split to size.
fn show_view(base: usize, len: usize, slice: &Slice) -> bool {
    let began = std::time::Instant::now();
    // SAFETY: the section and placeholder live through the call.
    let view = unsafe {
        MapViewOfFile3(
            slice.section.handle,
            GetCurrentProcess(),
            base as *const c_void,
            (slice.index * PAGE) as u64,
            len,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    victory_gpu::title_memory_call(victory_gpu::MapCall::View, len, began);
    if view.Value as usize != base {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "mapping physical pages failed (not a placeholder?)"
        );
        return false;
    }
    if !commit_slice(base, slice, len.div_ceil(PAGE)) {
        unmap_view_host(base);
        return false;
    }
    true
}

fn note_gpu_view(base: usize, len: usize, slice: &Slice) {
    // The map call itself, before the view census. The census can disagree
    // with a range that crosses several views.
    victory_gpu::note_mapped(
        base,
        len,
        slice.section.id,
        slice.section.handle as usize,
        (slice.index * PAGE) as u64,
    );
    // New contents, read-write: the GPU side's copies no longer guard it.
    victory_gpu::title_memory_mapped(base, len);
    // What the range shows now, for the GPU side's in-place census.
    victory_gpu::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64);
}

fn note_view(physical: &mut Physical, base: usize, len: usize, slice: Slice) {
    note_gpu_view(base, len, &slice);
    victory_gpu::pages::mapped(base, len, slice.section.handle as usize, slice.index);
    for k in 0..len.div_ceil(PAGE) {
        physical.shown.entry(slice.key(k)).or_default().push(base + k * PAGE);
        if track_touched() {
            physical.touched.insert(slice.key(k));
        }
    }
    physical.views.insert(base, (len, slice));
}

fn commit_slice(base: usize, slice: &Slice, pages: usize) -> bool {
    if on_wine() || slice.section.whole {
        return true; // committed whole (always under Wine)
    }
    let already = slice.section.count_committed(slice.index, pages);
    if already > 0 {
        victory_gpu::title_memory_redundant(
            victory_gpu::MapRedundant::AlreadyCommitted,
            already as u64,
        );
    }
    if already == pages && map_skip_same() {
        return true;
    }
    if !commit(base, pages * PAGE) {
        return false;
    }
    slice.section.mark_committed(slice.index, pages);
    true
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    let began = std::time::Instant::now();
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    let committed = !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null();
    victory_gpu::title_memory_call(victory_gpu::MapCall::Commit, len, began);
    if committed {
        return true;
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        victory_loader::log_crash(&commit_limit_message(len, &error, queried.then_some(&info)));
    } else {
        tracing::warn!(len, %error, "committing physical pages failed");
    }
    false
}

fn commit_limit_message(
    len: usize,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "VIctory: Windows commit limit reached while committing {len} bytes of physical pages: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Start and end of the bytes whose mapping `unmap(physical, base, len)`
/// and mapping `[base, base + len)` again change: the range, and the whole
/// of the views reaching out of it (`unmap` takes them away and maps what
/// stays of them again).
fn reach(physical: &Physical, base: usize, len: usize) -> (usize, usize) {
    let end = base.saturating_add(len);
    if len == 0 {
        return (base, end); // `unmap` changes nothing
    }
    let mut reach = (base, end);
    // As `unmap` finds them: the view holding `base`, the last starting
    // inside (views do not overlap).
    if let Some((&at, &(size, _))) = physical.views.range(..=base).next_back()
        && at + size > base
    {
        reach = (at, end.max(at + size));
    }
    if let Some((&at, &(size, _))) = physical.views.range(base + 1..end).next_back() {
        reach.1 = reach.1.max(at + size);
    }
    reach
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = forget_view(physical, at) else {
            continue;
        };
        victory_gpu::title_memory_remapped(at, size);
        unmap_view(at);
        if at < base {
            map(physical, at, base - at, slice.clone());
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice });
        }
    }
}

fn forget_view(physical: &mut Physical, at: usize) -> Option<(usize, Slice)> {
    let (size, slice) = physical.views.remove(&at)?;
    victory_gpu::pages::unmapped(at, size);
    for k in 0..size.div_ceil(PAGE) {
        let key = slice.key(k);
        if let Some(addresses) = physical.shown.get_mut(&key) {
            addresses.retain(|&a| a != at + k * PAGE);
            if addresses.is_empty() {
                physical.shown.remove(&key);
            }
        }
    }
    Some((size, slice))
}

/// Takes the view at `at` away: one never shown to Windows ([`LAZY`]) is
/// only forgotten.
fn unmap_view(at: usize) -> bool {
    if lazy_remove(at) {
        return true;
    }
    unmap_view_host(at)
}

// Views shown beside the title's thread.
//
// The title maps its physical pages one 64 KiB page at a time, at about
// 35,000 changes a run, and a world loads at the pace of its streaming
// thread, which waited in Windows' mapping calls for about half of the
// load (run 298's stacks: 15 of 35 samples of that thread inside
// `MapViewOfFile3`, `UnmapViewOfFile2` and `VirtualFree`; each call 150 us
// to 2 ms while the world loads, run 296). So a view the title maps is
// recorded at once (its pages show there for everything that asks where
// they are: DirectStorage, which writes through views of our own, the
// card's copies, and our copies, which read through the section's own
// view) and the call returns; a thread of ours asks Windows for it right
// after ([`realizer`]). Anything that touches the address before that
// shows it first: a fault there ([`lazy_fault`]), a kernel call reading or
// writing it, or a protection the guards put on it ([`realize_range`],
// called from `victory_gpu` before those). A view taken away before it was
// shown costs nothing. Until it is shown, Windows answers that the address
// holds nothing, as for a page not streamed in yet.
//
// The views not yet shown live apart from [`PHYSICAL`], under their own
// lock: a fault can come from a thread of ours reading title memory in
// place while the runtime, holding [`PHYSICAL`], waits for that very read
// to end before it changes the mapping.

/// A view the title mapped that Windows has not been asked for yet.
struct Lazy {
    len: usize,
    slice: Slice,
}

static LAZY: Mutex<BTreeMap<usize, Lazy>> = Mutex::new(BTreeMap::new());
/// The 64 KiB blocks that ever held a view recorded in [`LAZY`]: a fault
/// there may meet a view another thread was showing at that moment.
static LAZY_BLOCKS: LazyLock<RwLock<HashSet<usize>>> = LazyLock::new(Default::default);
/// Whether [`LAZY_BLOCKS`] holds anything.
static LAZY_EVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// How many entries [`LAZY`] holds: a fault elsewhere looks no further.
static LAZY_N: AtomicUsize = AtomicUsize::new(0);
/// Since the start: views recorded without Windows, views shown later on
/// demand, and views taken away before they were ever shown.
pub(crate) static LAZY_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[cfg(test)]
thread_local! {
    static LAZY_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether views are shown beside the title's thread (on unless
/// `VICTORY_MAP_ON_DEMAND=0`; in tests, only where a test asks for it:
/// most look at what Windows holds right after a mapping).
fn lazy_on() -> bool {
    #[cfg(test)]
    let on = LAZY_IN_TEST.with(std::cell::Cell::get).unwrap_or(false);
    #[cfg(not(test))]
    let on = {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_MAP_ON_DEMAND").is_none_or(|v| v != "0"))
    };
    if on {
        static START: std::sync::Once = std::sync::Once::new();
        START.call_once(|| {
            install_lazy_handler();
            victory_gpu::set_title_memory_realizer(realize_range);
            let _ = std::thread::Builder::new().name("victory-map".into()).spawn(realizer);
        });
    }
    on
}

fn lazy_insert(at: usize, len: usize, slice: Slice) {
    let mut lazy = LAZY.lock().unwrap_or_else(|e| e.into_inner());
    if lazy.insert(at, Lazy { len, slice }).is_none() {
        LAZY_N.fetch_add(1, Ordering::Release);
    }
    drop(lazy);
    {
        let mut blocks = LAZY_BLOCKS.write().unwrap_or_else(|e| e.into_inner());
        for block in at / PAGE..(at + len).div_ceil(PAGE) {
            blocks.insert(block);
        }
    }
    LAZY_EVER.store(true, Ordering::Release);
    let recorded = LAZY_COUNTS[0].fetch_add(1, Ordering::Relaxed) + 1;
    if recorded.is_power_of_two() || recorded.is_multiple_of(16_384) {
        tracing::info!(
            recorded,
            shown_after = LAZY_COUNTS[1].load(Ordering::Relaxed),
            gone_unshown = LAZY_COUNTS[2].load(Ordering::Relaxed),
            waiting = LAZY_N.load(Ordering::Relaxed),
            "views of physical pages recorded at the title's call and shown to Windows beside it (VICTORY_MAP_ON_DEMAND=0: at the call)"
        );
    }
    let (queue, wake) = &*QUEUE;
    queue.lock().unwrap_or_else(|e| e.into_inner()).push_back(at);
    wake.notify_one();
}

/// Views recorded and not yet shown, oldest first, for [`realizer`].
static QUEUE: LazyLock<(Mutex<std::collections::VecDeque<usize>>, std::sync::Condvar)> =
    LazyLock::new(|| (Mutex::new(std::collections::VecDeque::new()), std::sync::Condvar::new()));

/// Shows Windows the views recorded by the title's calls, one at a time,
/// in the order they were recorded; each, once shown, is told to the
/// textures placed there (a texture looked at before saw nothing there).
fn realizer() {
    let (queue, wake) = &*QUEUE;
    loop {
        let base = {
            let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(base) = q.pop_front() {
                    break base;
                }
                q = wake.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let mut lazy = LAZY.lock().unwrap_or_else(|e| e.into_inner());
        let len = lazy.get(&base).map(|l| l.len);
        if let Some(len) = len
            && show_lazy(&mut lazy, base)
        {
            drop(lazy);
            victory_gpu::title_memory_shown(base, len);
        }
    }
}

/// Forgets the view at `at` if it was never shown; whether it was one.
fn lazy_remove(at: usize) -> bool {
    if LAZY_N.load(Ordering::Acquire) == 0 {
        return false;
    }
    let mut lazy = LAZY.lock().unwrap_or_else(|e| e.into_inner());
    if lazy.remove(&at).is_some() {
        LAZY_N.fetch_sub(1, Ordering::Release);
        LAZY_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}

/// Shows Windows the views not yet shown that hold any of `[at, at +
/// len)`. Returns false if one could not be shown.
pub(crate) fn realize_range(at: usize, len: usize) -> bool {
    if LAZY_N.load(Ordering::Acquire) == 0 || len == 0 {
        return true;
    }
    let end = at.saturating_add(len);
    let mut lazy = LAZY.lock().unwrap_or_else(|e| e.into_inner());
    let first = lazy.range(..=at).next_back().filter(|(base, l)| **base + l.len > at).map(|(base, _)| *base);
    let hit: Vec<usize> = first.into_iter().chain(lazy.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
    let mut all = true;
    for base in hit {
        all &= show_lazy(&mut lazy, base);
    }
    all
}

/// Shows Windows the view not yet shown at `base` (the caller holds [`LAZY`]).
fn show_lazy(lazy: &mut BTreeMap<usize, Lazy>, base: usize) -> bool {
    let Some(l) = lazy.remove(&base) else {
        return true;
    };
    // Still the title's reservation, holding nothing: freed and handed to
    // something else meanwhile, the address is not ours to split (a
    // placeholder split there would release that memory).
    if !reserved_whole(base, l.len) {
        // The lazy view was noted; drop that. A map that was never noted is a no-op.
        victory_gpu::note_unmapped(base, l.len);
        LAZY_N.fetch_sub(1, Ordering::Release);
        LAZY_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    one_placeholder(base, l.len);
    if !show_view(base, l.len, &l.slice) {
        lazy.insert(base, l);
        return false;
    }
    LAZY_N.fetch_sub(1, Ordering::Release);
    LAZY_COUNTS[1].fetch_add(1, Ordering::Relaxed);
    true
}

/// Whether all of `[base, base + len)` is reserved and nothing else (no
/// page committed, nothing mapped, not free).
fn reserved_whole(base: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::MEM_RESERVE;
    let end = base.saturating_add(len);
    let mut at = base;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a query of our own process into a sized structure.
        let n = unsafe {
            VirtualQueryEx(GetCurrentProcess(), at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
        };
        if n == 0 || info.State != MEM_RESERVE || info.RegionSize == 0 {
            return false;
        }
        at = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// A fault at `at` (`write`: a write): shows the view not yet shown that
/// holds it; whether the access can go on. A view another thread showed
/// while this fault waited for the lock counts too, if its page now allows
/// the access (a write to a page a guard made read-only is the guards' own
/// fault, and goes on to their handler).
fn lazy_fault(at: usize, write: bool) -> bool {
    if !LAZY_EVER.load(Ordering::Acquire) {
        return false;
    }
    let mut lazy = LAZY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(base) = lazy.range(..=at).next_back().filter(|(base, l)| **base + l.len > at).map(|(base, _)| *base) {
        return show_lazy(&mut lazy, base);
    }
    drop(lazy);
    LAZY_BLOCKS.read().unwrap_or_else(|e| e.into_inner()).contains(&(at / PAGE)) && allows(at, write)
}

/// Whether the page at `at` is committed and allows a read (or, `write`, a
/// write) now.
fn allows(at: usize, write: bool) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: a query of our own process into a sized structure.
    let n = unsafe {
        VirtualQueryEx(GetCurrentProcess(), at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
    };
    if n == 0 || info.State != MEM_COMMIT {
        return false;
    }
    let protect = info.Protect & 0xff;
    let writable = matches!(protect, PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE);
    writable || (!write && matches!(protect, PAGE_READONLY | PAGE_EXECUTE_READ))
}

/// Registers, once, the handler that shows a view on its first touch,
/// ahead of every other (an access to a page shown on demand is not a
/// guard's nor a crash).
fn install_lazy_handler() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if lazy_fault(r.ExceptionInformation[1], r.ExceptionInformation[0] == 1) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only shows views of our own sections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_fault));
    });
}

fn unmap_view_host(at: usize) -> bool {
    let began = std::time::Instant::now();
    // SAFETY: a view we mapped; the host validates that the view still exists.
    let done = unsafe {
        UnmapViewOfFile2(
            GetCurrentProcess(),
            MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void },
            MEM_PRESERVE_PLACEHOLDER,
        ) != 0
    };
    victory_gpu::title_memory_call(victory_gpu::MapCall::Unmap, 0, began);
    done
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: counters.PagefileUsage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // What the title is told, logged at the first asking and at every
    // 1,024th: "used" is all the process has committed, the layer's own
    // memory and the card's included (27 GB in run 60's gameplay against a
    // limit of 13.5 GB). A title that budgets its streaming from these two
    // figures believes it is far over its limit.
    // shortcut: the figure is not yet the title's own memory alone (its
    // heaps and the pages it mapped); count those if this line shows the
    // title asking.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "diagnostics")]
    mod shader_pages;

    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;

    #[cfg(feature = "diagnostics")]
    #[test]
    fn warp_shader_page_table_matches_xmem_views() {
        if !victory_gpu::pages::enabled() || std::env::var_os("VICTORY_D3D12_WARP").is_none() {
            return;
        }
        let a = allocate(6);
        let b = allocate(2);
        let slot = |page| {
            let physical = physical();
            let section = physical.pages[&page].section.handle as usize;
            victory_gpu::pages::slot_for_test(section).unwrap()
        };
        assert_eq!(slot(b[0]), slot(a[0]) + 1);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 10 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        let at = |i: usize| base.wrapping_byte_add(i * PAGE);
        let addresses: Vec<_> = (0..10).map(|i| at(i) as usize).collect();
        let compare = || {
            let got = victory_gpu::pages::readback_for_test(&addresses).expect("read shader page table on WARP");
            let views = physical();
            for (&address, [directory, entry, value]) in addresses.iter().zip(got) {
                if let Some(slice) = views.slice_at(address) {
                    let slot = victory_gpu::pages::slot_for_test(slice.section.handle as usize).unwrap();
                    assert_ne!(directory, 0, "missing window for {address:#x}");
                    assert_eq!(entry, ((slot + 1) << 27) | slice.index as u32, "{address:#x}");
                    // SAFETY: xmem records a readable view of this dword.
                    assert_eq!(value, unsafe { (address as *const u32).read() }, "{address:#x}");
                } else {
                    assert_eq!(entry, 0, "{address:#x}");
                }
            }
        };
        compare();
        assert_eq!(XMemMapPhysicalPages(base, 6, a.as_ptr()), base);
        for (i, &page) in a.iter().chain(&b).enumerate() {
            assert!(write_physical(&[page], 0, &(123 + i as u32).to_le_bytes()));
        }
        compare();
        assert!(map_alias_with_threads(at(6) as u64, at(1) as u64, 2 * PAGE as u64, 1));
        assert!(mapping::repeat(at(8) as u64, at(4) as u64, 2, 4));
        compare();
        assert_eq!(XMemMapPhysicalPages(at(2), 1, std::ptr::null()), at(2));
        assert!(mapping::scatter(&[(at(0) as usize, b[0]), (at(4) as usize, b[1]), (at(7) as usize, 0)], 4));
        compare();
        let scatter = [at(2)];
        assert_eq!(XMemMapPhysicalPagesScatter(scatter.as_ptr(), 1, b.as_ptr()), 1);
        assert_eq!(XMemMapPhysicalPages(at(1), 1, a[5..].as_ptr()), at(1));
        assert!(!mapping::scatter(&[(at(8) as usize, a[0]), (at(9) as usize, 1), (at(5) as usize, b[0])], 4));
        compare();
        assert!(map_alias(base as u64, 0, 10 * PAGE as u64));
        compare();
        assert_eq!(XMemFreePhysicalPages(a.len(), a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(b.len(), b.as_ptr()), 1);
        free_placeholders(base, 10 * PAGE);
    }

    fn free_placeholders(base: *mut c_void, len: usize) {
        // SAFETY: the test owns this reservation, now entirely placeholders.
        unsafe {
            assert_ne!(VirtualFree(base, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS), 0);
            assert_ne!(VirtualFree(base, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn parallel_scatter_and_gpu_alias_ranges_keep_views_in_order() {
        // The order of every host call, redundant ones included: what a
        // failed scatter leaves behind is checked page by page below.
        MAP_SKIP_SAME_IN_TEST.with(|v| v.set(Some(false)));
        const N: usize = 70;
        let pages = allocate(N);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 3 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        let at = |i: usize| base as usize + i * PAGE;
        let read = |i| unsafe { (at(i) as *const u64).read() };
        let destinations: Vec<_> = (0..N).map(|i| at(i) as *mut c_void).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(destinations.as_ptr(), N, pages.as_ptr()), 1);
        for i in 0..N {
            // SAFETY: these one-page views are committed and owned by the test.
            unsafe { (at(i) as *mut u64).write(i as u64) };
        }
        assert!(map_alias_with_threads(at(N) as u64, at(0) as u64, (N * PAGE) as u64, 4));
        assert!(mapping::repeat(at(2 * N) as u64, at(N + 5) as u64, N as u32, 4));
        for i in 0..N {
            assert_eq!(read(N + i), i as u64);
            assert_eq!(read(2 * N + i), 5);
        }
        assert!(mapping::scatter(&[(at(0), pages[1]), (at(1), pages[2]), (at(0), pages[3])], 4));
        assert_eq!((read(0), read(1)), (3, 2));
        assert!(!mapping::scatter(&[(at(0), pages[2]), (at(1), 1), (at(2), pages[3])], 4));
        assert_eq!(read(0), 2);
        assert!(physical().view_at(at(1)).is_none());
        assert_eq!(read(2), 2);
        assert!(!mapping::repeat(at(N + 1) as u64, at(N + 2) as u64, 3, 4));
        assert_eq!(read(N + 1), 2);
        assert_eq!(read(N + 3), 3);
        assert!(map_alias_with_threads(base as u64, 0, (3 * PAGE) as u64, 4));
        // SAFETY: these three placeholders belong to this reservation.
        assert_ne!(unsafe { VirtualFree(base, 3 * PAGE, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) }, 0);
        assert_eq!(XMemMapPhysicalPages(base, 3, pages.as_ptr()), base);
        assert!(mapping::scatter(&[(at(1), pages[8]), (at(3), pages[7]), (at(4), 0)], 4));
        assert_eq!((read(0), read(1), read(2), read(3)), (0, 8, 2, 7));
        assert!(map_alias_with_threads(at(0) as u64, 0, (3 * N * PAGE) as u64, 4));
        assert!(physical().views.range(at(0)..at(3 * N)).next().is_none());
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
        free_placeholders(base, 3 * N * PAGE);
    }

    #[test]
    fn parallel_scatter_restores_later_views_after_a_host_mapping_failure() {
        let pages = allocate(4);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        let unusable = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!unusable.is_null());
        let at = |i: usize| base as usize + i * PAGE;
        assert!(mapping::scatter(&[(at(0), pages[0]), (at(1), pages[1]), (at(2), pages[2])], 4));
        assert!(!mapping::scatter(
            &[(at(0), pages[3]), (unusable as usize, pages[0]), (at(2), pages[3])],
            4,
        ));
        {
            let physical = physical();
            assert_eq!(physical.slice_at(at(0)).unwrap().key(0), physical.pages[&pages[3]].key(0));
            assert_eq!(physical.slice_at(at(2)).unwrap().key(0), physical.pages[&pages[2]].key(0));
            assert!(physical.slice_at(unusable as usize).is_none());
        }
        assert!(map_alias_with_threads(base as u64, 0, (3 * PAGE) as u64, 4));
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
        // SAFETY: owned by the test.
        assert_ne!(unsafe { VirtualFree(unusable, 0, MEM_RELEASE) }, 0);
        free_placeholders(base, 3 * PAGE);
    }

    #[test]
    fn commit_notifications_cover_both_blocks_of_an_unaligned_request() {
        let reservation = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE,
            0,
            PAGE_NOACCESS,
        );
        assert!(!reservation.is_null());
        let first = reservation as usize;
        let boundary = first + PAGE;
        let mut notified = None;
        let at = virtual_alloc(
            (boundary - 1) as _,
            2,
            MEM_COMMIT,
            0,
            PAGE_READWRITE,
            |start, size| {
                notified = Some(start..start + size);
            },
        );
        assert!(!at.is_null());
        assert!((at as usize) < boundary - 1);
        assert_eq!(query((boundary - 1) as _).host.State, MEM_COMMIT);
        assert_eq!(query(boundary as _).host.State, MEM_COMMIT);
        // SAFETY: this test owns the entire reservation.
        assert_ne!(unsafe { VirtualFree(reservation, 0, MEM_RELEASE) }, 0);
        let range = notified.expect("a successful commit notifies the GPU watch");
        assert_eq!(
            range.start / PAGE..range.end.div_ceil(PAGE),
            first / PAGE..first / PAGE + 2
        );
    }

    #[test]
    fn commit_notification_uses_the_chosen_address_for_a_null_request() {
        let mut notified = None;
        let at = virtual_alloc(
            std::ptr::null_mut(),
            PAGE,
            MEM_COMMIT,
            0,
            PAGE_READWRITE,
            |start, size| {
                notified = Some((start, size));
            },
        );
        assert!(!at.is_null());
        // SAFETY: this test owns the entire reservation.
        assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
        assert_eq!(notified, Some((at as usize, PAGE)));
    }

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(watched, 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = victory_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, &error, Some(&info));
        assert!(report.contains("4194304 bytes"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, &error, None);
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    /// As the title's 32-bit heap: a reservation of the title's kind
    /// (reserve and placeholder, no 64 KiB page bits), all of its pages
    /// from one call, mapped piece by piece in another order: the pages get
    /// the slices at their offset, one stretch of the section; slices once
    /// mapped stay.
    #[test]
    fn the_32_bit_heap_gets_its_slices_in_address_order() {
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!base.is_null() && (base as usize) < 1 << 32);
        assert!(LOW_RESERVATIONS.lock().unwrap().iter().any(|r| r.0 == base as usize), "the reservation is known");
        let pages = allocate(4);
        let index = |number: usize| physical().pages.get(&number).map(|s| s.index);
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        // The last two pages' place first, from the array's start.
        arrange(&mut physical(), at(2) as usize, &pages[..2]);
        assert_eq!(XMemMapPhysicalPages(at(2), 2, pages.as_ptr()), at(2));
        arrange(&mut physical(), base as usize, &pages[2..]);
        assert_eq!(XMemMapPhysicalPages(base, 2, pages[2..].as_ptr()), base);
        assert_eq!([index(pages[0]), index(pages[1]), index(pages[2]), index(pages[3])], [Some(2), Some(3), Some(0), Some(1)]);
        // What the views show is one run of the section, in address order.
        {
            let p = physical();
            let (_, first) = p.views.get(&(base as usize)).expect("a view at the base");
            let (_, second) = p.views.get(&(at(2) as usize)).expect("a view at the third page");
            assert!(Arc::ptr_eq(&first.section, &second.section));
            assert_eq!((first.index, second.index), (0, 2));
        }
        // Mapped already: nothing moves any more.
        arrange(&mut physical(), base as usize, &pages[..2]);
        assert_eq!(index(pages[0]), Some(2));
        // SAFETY: mapped read-write.
        unsafe { at(3).cast::<u32>().write(7) };
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// Pages outside any 32-bit reservation keep their slices.
    #[test]
    fn pages_elsewhere_keep_their_slices() {
        let pages = allocate(2);
        let before: Vec<_> = pages.iter().map(|p| physical().pages.get(p).map(|s| s.index)).collect();
        arrange(&mut physical(), 0x7_0000_0000, &[pages[1], pages[0]]);
        let after: Vec<_> = pages.iter().map(|p| physical().pages.get(p).map(|s| s.index)).collect();
        assert_eq!(before, after);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(1) };
        let first = a as usize;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading(first, 1);
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The same pages at the same address: the view goes and comes
            // back, with the same bytes.
            assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through a view of our own.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = physical().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages say where the title has them mapped, byte for byte
    /// (its runs are whole pages).
    #[test]
    fn pages_say_where_they_are_mapped() {
        let pages = allocate(3);
        let reserve = |n: usize| {
            let at = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
            assert!(!at.is_null());
            at
        };
        // `b` keeps a page unmapped at either end, so that no run at `b`
        // ever touches one at `a`, wherever the host puts the two.
        let (a, b) = (reserve(3), reserve(4));
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
        let resolved = resolve_pages(&pages, PAGE + 1, PAGE).unwrap();
        let mut written = Vec::new();
        resolved.written_ranges(PAGE, &mut written);
        assert!(written.is_empty());
        // All three at `a`; the last two at `b`, from its second page on.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let second = b.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
        let (a, second) = (a as usize, second as usize);
        let sorted = |mut runs: Vec<(usize, usize)>| {
            runs.sort_unstable();
            runs
        };
        assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
        // A request for part of a page names those bytes alone.
        assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
        // Across two pages, shown at two addresses each: one run at each.
        assert_eq!(
            shown_at(&pages, PAGE + 1, PAGE),
            sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
        );
        resolved.written_ranges(PAGE, &mut written);
        assert_eq!(written, shown_at(&pages, PAGE + 1, PAGE));
        resolved.written_ranges(256, &mut written);
        assert_eq!(written, shown_at(&pages, PAGE + 1, 256));
        // A page unmapped in the middle of a view: the rest still shows.
        let middle = (a + PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        resolved.written_ranges(PAGE, &mut written);
        assert_eq!(written, shown_at(&pages, PAGE + 1, PAGE));
        assert_eq!(
            shown_at(&pages, 0, 3 * PAGE),
            sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
        );
        // Too few pages for the bytes: nothing (the write fails too).
        assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
        for (at, n) in [(a, 3), (second, 2)] {
            let at = at as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
        }
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn sec_reserve_slice_stays_committed_across_views() {
        let pages = allocate(1);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let b = XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null() && !b.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        unsafe { a.cast::<u64>().write(0x1234_5678_9abc_def0) };
        let slice = physical().pages.get(&pages[0]).unwrap().clone();
        // Map into b WITHOUT calling VirtualAlloc(MEM_COMMIT)
        let view_b = unsafe {
            MapViewOfFile3(
                slice.section.handle,
                GetCurrentProcess(),
                b,
                (slice.index * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view_b.Value, b);
        let info_b = query(b);
        assert_eq!(info_b.host.State, MEM_COMMIT, "second view of committed SEC_RESERVE slice should already be committed");
        assert_eq!(info_b.host.Protect, PAGE_READWRITE);
        assert_eq!(unsafe { b.cast::<u64>().read() }, 0x1234_5678_9abc_def0);
        unsafe { b.cast::<u64>().write(0xfedc_ba98_7654_3210) };
        assert_eq!(unsafe { a.cast::<u64>().read() }, 0xfedc_ba98_7654_3210);
        assert!(unmap_view(b as usize));
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
        unsafe {
            assert_ne!(VirtualFree(a, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(b, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn map_skip_same_follows_the_gpu_side_in_hle() {
        if MAP_SKIP_SAME_IN_TEST.with(std::cell::Cell::get).is_none() {
            assert_eq!(map_skip_same(), victory_gpu::map_skip_same());
        }
    }

    #[test]
    fn same_page_skip_preserves_views_and_counts() {
        use victory_gpu::MapRedundant::{AlreadyCommitted, SamePage};
        let pages = allocate(4);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let b = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null() && !b.is_null());
        let at_a = |i: usize| a as usize + i * PAGE;
        let at_b = |i: usize| b as usize + i * PAGE;

        MAP_SKIP_SAME_IN_TEST.set(Some(true));
        assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
        for i in 0..4 {
            unsafe { (at_a(i) as *mut u64).write((i + 10) as u64) };
        }
        // Remap the exact same 4 pages: all 4 skipped, the views (one, or two
        // if the range crosses a boundary of `VIEW_SPAN`) stay intact.
        let views = tiling_views(&physical(), a as usize, at_a(4)).expect("the pages are mapped");
        assert_eq!(views.len(), 1 + usize::from(a as usize / VIEW_SPAN != (at_a(4) - 1) / VIEW_SPAN));
        let before = victory_gpu::title_memory_redundant_snapshot();
        assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
        let after = victory_gpu::title_memory_redundant_snapshot();
        assert!(after[SamePage as usize] >= before[SamePage as usize] + 4);
        assert_eq!(tiling_views(&physical(), a as usize, at_a(4)), Some(views));

        // Partial same-page: change only index 1 ([0, 3, 2, 3] -> index 1 changes).
        let mixed = [pages[0], pages[3], pages[2], pages[3]];
        assert_eq!(XMemMapPhysicalPages(a, 4, mixed.as_ptr()), a);
        assert_eq!(unsafe { (at_a(0) as *const u64).read() }, 10);
        assert_eq!(unsafe { (at_a(1) as *const u64).read() }, 13);
        assert_eq!(unsafe { (at_a(2) as *const u64).read() }, 12);
        assert_eq!(unsafe { (at_a(3) as *const u64).read() }, 13);

        // Scatter & alias & repeat same-page skip + already-committed count.
        assert!(map_alias_with_threads(b as u64, a as u64, (4 * PAGE) as u64, 4));
        let before = victory_gpu::title_memory_redundant_snapshot();
        assert!(map_alias_with_threads(b as u64, a as u64, (4 * PAGE) as u64, 1));
        assert!(map_alias_with_threads(b as u64, a as u64, (4 * PAGE) as u64, 4));
        assert!(mapping::scatter(&[(at_b(0), pages[0]), (at_b(2), pages[2]), (at_b(0), pages[0])], 4));
        assert!(mapping::repeat(at_b(1) as u64, at_a(1) as u64, 1, 4));
        let after = victory_gpu::title_memory_redundant_snapshot();
        assert!(after[SamePage as usize] >= before[SamePage as usize] + 10);

        // Unmap on already-unmapped holes counts SamePage too.
        assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        let before = victory_gpu::title_memory_redundant_snapshot();
        assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        assert!(map_alias_with_threads(a as u64, 0, (4 * PAGE) as u64, 1));
        let after = victory_gpu::title_memory_redundant_snapshot();
        assert!(after[SamePage as usize] >= before[SamePage as usize] + 8);
        // Sections committed whole (page lots) count no commits per page.
        if victory_gpu::page_lots() == 0 {
            assert!(after[AlreadyCommitted as usize] > 0);
        }

        MAP_SKIP_SAME_IN_TEST.set(None);
        assert!(map_alias_with_threads(b as u64, 0, (4 * PAGE) as u64, 4));
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
        free_placeholders(a, 4 * PAGE);
        free_placeholders(b, 4 * PAGE);
    }

    #[test]
    fn views_shown_beside_the_title_read_write_and_go_like_mapped_ones() {
        LAZY_IN_TEST.set(Some(true));
        let pages = allocate(3);
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, i: usize| p as usize + i * PAGE;
        // Recorded at once, shown by the thread of ours or by the first touch.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        for i in 0..3 {
            // SAFETY: mapped for the title: a touch shows it if not yet shown.
            unsafe { (at(a, i) as *mut u64).write_volatile(0x100 + i as u64) };
        }
        // The same pages at a second address: the same bytes.
        assert_eq!(XMemMapPhysicalPages(b, 3, pages.as_ptr()), b);
        for i in 0..3 {
            // SAFETY: as above.
            assert_eq!(unsafe { (at(b, i) as *const u64).read_volatile() }, 0x100 + i as u64);
        }
        // DirectStorage's writes through our own views show there.
        assert!(write_physical(&pages[1..2], 8, &[0x5a]));
        assert_eq!(unsafe { ((at(b, 1) + 8) as *const u8).read_volatile() }, 0x5a);
        // The title's own query says mapped.
        // SAFETY: plain data, filled by the call.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: our own process.
        assert_eq!(XMemVirtualQuery(unsafe { GetCurrentProcess() }, at(b, 2) as _, &mut info), 1);
        assert_eq!(info.host.State, MEM_COMMIT);
        // Unmapped and mapped again before anything touched it: nothing asked
        // of Windows for the first, the second reads right.
        assert_eq!(XMemMapPhysicalPages(b, 3, std::ptr::null()), b);
        let rev = [pages[2], pages[1], pages[0]];
        assert_eq!(XMemMapPhysicalPages(b, 3, rev.as_ptr()), b);
        assert_eq!(XMemMapPhysicalPages(b, 3, std::ptr::null()), b);
        assert_eq!(XMemMapPhysicalPages(b, 3, rev.as_ptr()), b);
        for i in 0..3 {
            // SAFETY: as above.
            assert_eq!(unsafe { (at(b, i) as *const u64).read_volatile() }, 0x100 + (2 - i) as u64);
        }
        // A freed reservation's leftover record never splits memory given to
        // something else.
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemMapPhysicalPages(b, 3, std::ptr::null()), b);
        LAZY_IN_TEST.set(None);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        for r in [a, b] {
            // SAFETY: the test's reservations, now placeholders only (one,
            // or several to join first).
            unsafe {
                VirtualFree(r, 3 * PAGE, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS);
                assert_ne!(VirtualFree(r, 0, MEM_RELEASE), 0);
            }
        }
    }

    #[test]
    fn views_stop_at_each_view_span_and_a_change_keeps_the_others() {
        const N: usize = 3 * VIEW_SPAN / PAGE;
        let pages = allocate(N);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        let base = a as usize;
        let at = |i: usize| base + i * PAGE;
        for skip in [true, false] {
            MAP_SKIP_SAME_IN_TEST.set(Some(skip));
            assert_eq!(XMemMapPhysicalPages(a, N, pages.as_ptr()), a);
            for i in 0..N {
                unsafe { (at(i) as *mut u64).write(i as u64) };
            }
            let views = tiling_views(&physical(), base, at(N)).expect("the pages are mapped");
            assert!(views.len() >= 3, "{views:x?}");
            for &(view, len) in &views {
                assert_eq!(view / VIEW_SPAN, (view + len - 1) / VIEW_SPAN, "a view crosses a boundary: {view:#x}+{len:#x}");
            }
            // One page in the middle changes: the views of other spans stay.
            let middle = N / 2;
            let mut changed = pages.clone();
            changed[middle] = pages[0];
            assert_eq!(XMemMapPhysicalPages(a, N, changed.as_ptr()), a);
            for i in 0..N {
                let want = if i == middle { 0 } else { i as u64 };
                assert_eq!(unsafe { (at(i) as *const u64).read() }, want, "page {i}");
            }
            let span = at(middle) / VIEW_SPAN;
            let now = tiling_views(&physical(), base, at(N)).expect("the pages are mapped");
            if skip {
                for view in views.iter().filter(|&&(view, _)| view / VIEW_SPAN != span) {
                    assert!(now.contains(view), "{view:x?} went though its span did not change");
                }
            }
            for &(view, len) in &now {
                assert_eq!(view / VIEW_SPAN, (view + len - 1) / VIEW_SPAN);
            }
            assert_eq!(XMemMapPhysicalPages(a, N, std::ptr::null()), a);
        }
        MAP_SKIP_SAME_IN_TEST.set(None);
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
        free_placeholders(a, N * PAGE);
    }

    #[test]
    fn unmap_followed_by_map_in_place_replaces_views_and_counts() {
        use victory_gpu::MapRedundant::{AlreadyCommitted, UnmapThenMap};
        let pages = allocate(4);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let b = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null() && !b.is_null());
        let at_a = |i: usize| a as usize + i * PAGE;
        let at_b = |i: usize| b as usize + i * PAGE;

        MAP_SKIP_SAME_IN_TEST.set(Some(true));
        assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
        for i in 0..4 {
            unsafe { (at_a(i) as *mut u64).write((100 + i) as u64) };
        }
        // Populate b as 1-page views first.
        assert!(map_alias_with_threads(b as u64, a as u64, (4 * PAGE) as u64, 4));
        for i in 0..4 {
            assert_eq!(unsafe { (at_b(i) as *const u64).read() }, (100 + i) as u64);
        }

        // Replace b in place with reversed order, both parallel (4 threads) and serial (1 thread).
        let rev = [pages[3], pages[2], pages[1], pages[0]];
        let before = victory_gpu::title_memory_redundant_snapshot();
        assert_eq!(XMemMapPhysicalPages(b, 4, rev.as_ptr()), b);
        for i in 0..4 {
            assert_eq!(unsafe { (at_b(i) as *const u64).read() }, (103 - i) as u64);
        }
        assert!(map_alias_with_threads(b as u64, a as u64, (4 * PAGE) as u64, 4));
        for i in 0..4 {
            assert_eq!(unsafe { (at_b(i) as *const u64).read() }, (100 + i) as u64);
        }
        assert!(mapping::scatter(&[(at_b(0), pages[2]), (at_b(1), pages[3])], 4));
        assert!(mapping::repeat(at_b(0) as u64, at_a(0) as u64, 4, 4));
        for i in 0..4 {
            assert_eq!(unsafe { (at_b(i) as *const u64).read() }, 100);
        }
        let after = victory_gpu::title_memory_redundant_snapshot();
        assert!(after[UnmapThenMap as usize] >= before[UnmapThenMap as usize] + 8);
        // Sections committed whole (page lots) count no commits per page.
        if victory_gpu::page_lots() == 0 {
            assert!(after[AlreadyCommitted as usize] >= before[AlreadyCommitted as usize] + 8);
        }

        MAP_SKIP_SAME_IN_TEST.set(None);
        assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        assert!(map_alias_with_threads(b as u64, 0, (4 * PAGE) as u64, 4));
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
        // SAFETY: `a` is a single unsplit placeholder; `b` was split into 1-page placeholders.
        assert_ne!(unsafe { VirtualFree(a, 0, MEM_RELEASE) }, 0);
        free_placeholders(b, 4 * PAGE);
    }

    #[test]
    fn virtual_alloc_already_committed_and_same_protect_are_counted_and_skipped() {
        use victory_gpu::MapRedundant::{AlreadyCommitted, SameProtect};
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        let base = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | MEM_COMMIT,
            0,
            PAGE_READWRITE,
        );
        assert!(!base.is_null());

        MAP_SKIP_SAME_IN_TEST.set(Some(true));
        let before = victory_gpu::title_memory_redundant_snapshot();
        let ret = XMemVirtualAlloc(base, PAGE, MEM_COMMIT, 0, PAGE_READWRITE);
        assert_eq!(ret, base);
        let after = victory_gpu::title_memory_redundant_snapshot();
        assert!(after[AlreadyCommitted as usize] > before[AlreadyCommitted as usize]);
        assert!(after[SameProtect as usize] > before[SameProtect as usize]);

        // Changing protection to PAGE_READONLY still takes effect!
        let ret = XMemVirtualAlloc(base, PAGE, MEM_COMMIT, 0, PAGE_READONLY);
        assert_eq!(ret, base);
        assert_eq!(query(base).host.Protect, PAGE_READONLY);

        MAP_SKIP_SAME_IN_TEST.set(None);
        assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn map_counters_record_exact_deltas_and_rate_limit_logging() {
        use std::time::Duration;

        let counters = MapCounters::new();
        let gate = MapLogGate::new();
        let t0 = Instant::now();
        assert_eq!(gate.take_if_due(t0, &counters), None);

        counters.record_map(4, false);
        counters.record_map(2, true);
        counters.record_scatter(3, 1);
        counters.record_alias(5, false);
        counters.record_alias(2, true);
        counters.record_repeat(3, false);

        assert_eq!(gate.take_if_due(t0 + Duration::from_millis(500), &counters), None);
        assert_eq!(gate.take_if_due(t0 + Duration::from_millis(999), &counters), None);

        let (elapsed_ms, delta) = gate
            .take_if_due(t0 + Duration::from_millis(1000), &counters)
            .expect("due at 1000 ms");
        assert_eq!(elapsed_ms, 1000);
        assert_eq!(
            delta,
            MapCounts {
                map_calls: 2,
                scatter_calls: 1,
                pages_mapped: 7,
                pages_unmapped: 5,
                alias_calls: 2,
                alias_pages: 5,
                repeat_calls: 1,
                repeat_pages: 3,
                alias_unmapped: 2,
            }
        );

        assert_eq!(gate.take_if_due(t0 + Duration::from_millis(1500), &counters), None);
        assert_eq!(gate.take_if_due(t0 + Duration::from_millis(1999), &counters), None);

        counters.record_scatter(0, 2);
        let (elapsed_ms, delta) = gate
            .take_if_due(t0 + Duration::from_millis(2000), &counters)
            .expect("due at 2000 ms");
        assert_eq!(elapsed_ms, 1000);
        assert_eq!(
            delta,
            MapCounts {
                scatter_calls: 1,
                pages_unmapped: 2,
                ..Default::default()
            }
        );
    }

    #[test]
    fn map_counters_count_real_mapping_apis() {
        let pages = allocate(3);
        let reserve = || {
            let p = XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!p.is_null());
            p
        };
        let (a, b, c) = (reserve(), reserve(), reserve());
        let at_b = |i: usize| b.wrapping_byte_add(i * PAGE);

        let b0 = MAP_COUNTERS.snapshot();
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let b1 = MAP_COUNTERS.snapshot();
        assert!(b1.map_calls > b0.map_calls);
        assert!(b1.pages_mapped >= b0.pages_mapped + 3);

        let scatter_addrs = [at_b(0), at_b(1), at_b(2)];
        let scatter_pages = [pages[0], 0, pages[2]];
        assert_eq!(
            XMemMapPhysicalPagesScatter(scatter_addrs.as_ptr(), 3, scatter_pages.as_ptr()),
            1
        );
        assert_eq!(
            XMemMapPhysicalPagesScatter(scatter_addrs.as_ptr(), 2, std::ptr::null()),
            1
        );
        let b2 = MAP_COUNTERS.snapshot();
        assert!(b2.scatter_calls >= b1.scatter_calls + 2);
        assert!(b2.pages_mapped >= b1.pages_mapped + 2);
        assert!(b2.pages_unmapped >= b1.pages_unmapped + 3);

        assert!(map_alias(b as u64, a as u64, (2 * PAGE) as u64));
        assert!(map_repeated_alias(c as u64, a as u64, 3));
        let b3 = MAP_COUNTERS.snapshot();
        assert!(b3.alias_calls > b2.alias_calls);
        assert!(b3.alias_pages >= b2.alias_pages + 2);
        assert!(b3.repeat_calls > b2.repeat_calls);
        assert!(b3.repeat_pages >= b2.repeat_pages + 3);

        assert!(map_alias(b as u64, 0, (2 * PAGE) as u64));
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert!(map_alias(c as u64, 0, (3 * PAGE) as u64));
        let b4 = MAP_COUNTERS.snapshot();
        assert!(b4.map_calls > b3.map_calls);
        assert!(b4.alias_calls >= b3.alias_calls + 2);
        assert!(b4.pages_unmapped >= b3.pages_unmapped + 8);
        assert!(b4.alias_unmapped >= b3.alias_unmapped + 5);

        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        for r in [a, b, c] {
            // SAFETY: owned by the test, now placeholders only (one, or several to join first).
            unsafe {
                VirtualFree(r, 3 * PAGE, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS);
                assert_ne!(VirtualFree(r, 0, MEM_RELEASE), 0);
            }
        }
    }
}
