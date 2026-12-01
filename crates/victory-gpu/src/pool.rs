//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once (64 MiB by default;
//! `VICTORY_TEXTURE_POOL=1`; off by default).
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another, when the upload pool had none to give: an allocation takes about
//! 310 microseconds whatever its size, on one thread. A texture here is
//! placed in a block (`CreatePlacedResource`), a staging buffer is a buffer
//! placed in a block of upload memory, mapped as before, so nothing that
//! uses either changes.
//!
//! Where blocks lie: textures in default heaps (the card's own memory),
//! staging buffers in upload heaps, as the buffers of their own were; no
//! block is a custom heap, nor read back, so nothing of this takes room in
//! the aperture segment that command buffers and write-back buffers share.
//! Empty blocks kept: [`SPARE_KEPT`] of textures while the card's memory is
//! below 85 % of its budget, else [`SPARE`]; [`STAGING_KEPT`] of staging.
//!
//! A piece comes back only when the last reference to what was placed in it
//! goes (an object of ours that the resource holds says so: a staging buffer
//! when the last list that recorded its copy was reset and its texture let
//! it go, a texture when the host copy goes), and is used again only
//! [`REST`] later, past any submission begun before that: Windows resets a
//! card that takes that long over one. So no list in flight names a piece
//! that is cut again.
//!
//! `VICTORY_TEXTURE_POOL=1` both, `=textures` or `=staging` one.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block by default (`VICTORY_POOL_BLOCK_MB`: 16, 32, 64 or 128
/// MiB); pieces of more than half of one are not pooled (with blocks made
/// ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]) by default
/// (`VICTORY_POOL_SPARE_KEPT`): 512 MiB of them at 64 MiB each.
const SPARE_KEPT: usize = 8;
/// The same of blocks of staging buffers, which are the PC's memory.
const STAGING_KEPT: usize = 2;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);
/// When the card's memory was last looked at ([`room`]), ms.
static ROOM_ASKED: AtomicU64 = AtomicU64::new(0);

/// Milliseconds until a piece given back is used again, and a block made is
/// ripe ([`Ripe`]), by default (`VICTORY_POOL_REST_MS`).
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

/// Block size in bytes (`VICTORY_POOL_BLOCK_MB`: 16, 32, 64 or 128 MiB;
/// anything else means 64).
fn parse_block_bytes(value: Option<&std::ffi::OsStr>) -> u64 {
    match value.and_then(|v| v.to_str()).and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(mb @ (16 | 32 | 64 | 128)) => mb << 20,
        _ => BLOCK,
    }
}

fn block_bytes() -> u64 {
    static BLOCK_BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BLOCK_BYTES.get_or_init(|| parse_block_bytes(std::env::var_os("VICTORY_POOL_BLOCK_MB").as_deref()))
}

/// Empty blocks kept while the card has room (`VICTORY_POOL_SPARE_KEPT`;
/// default [`SPARE_KEPT`]).
fn parse_spare_kept(value: Option<&std::ffi::OsStr>) -> usize {
    value.and_then(|v| v.to_str()).and_then(|v| v.trim().parse().ok()).unwrap_or(SPARE_KEPT)
}

fn spare_kept() -> usize {
    static KEPT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| parse_spare_kept(std::env::var_os("VICTORY_POOL_SPARE_KEPT").as_deref()))
}

/// Milliseconds a freed piece rests and a new block ripens
/// (`VICTORY_POOL_REST_MS`; default [`REST`]).
fn parse_rest_ms(value: Option<&std::ffi::OsStr>) -> u64 {
    value.and_then(|v| v.to_str()).and_then(|v| v.trim().parse().ok()).unwrap_or(REST)
}

fn rest_ms() -> u64 {
    static REST_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *REST_MS.get_or_init(|| parse_rest_ms(std::env::var_os("VICTORY_POOL_REST_MS").as_deref()))
}

/// The switch's value: bit 0 textures, bit 1 staging buffers.
fn parse(value: Option<&std::ffi::OsStr>) -> u8 {
    match value.and_then(|v| v.to_str()) {
        Some("1") => 3,
        Some("textures") => 1,
        Some("staging") => 2,
        _ => 0,
    }
}

fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var_os("VICTORY_TEXTURE_POOL").as_deref());
        if mode != 0 {
            tracing::info!(
                textures = mode & 1 != 0,
                staging = mode & 2 != 0,
                ahead = ahead(),
                block_mb = block_bytes() >> 20,
                spare_kept = spare_kept(),
                rest_ms = rest_ms(),
                "textures the title fills and their staging buffers are cut from blocks of {} MiB (VICTORY_TEXTURE_POOL)",
                block_bytes() >> 20,
            );
        }
        mode
    })
}

/// Whether textures the title fills are placed in blocks.
pub(crate) fn textures_on() -> bool {
    mode() & 1 != 0
}

/// Whether their staging buffers are placed in blocks.
pub(crate) fn staging_on() -> bool {
    mode() & 2 != 0
}

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`spare_kept`] below 85 %, else [`SPARE`]. Asked at most once a second.
fn room(host: &crate::host::Host) {
    let at = now();
    let asked = ROOM_ASKED.load(Ordering::Relaxed);
    if at < asked.saturating_add(1000) || ROOM_ASKED.compare_exchange(asked, at, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    SPARES.store(spares(host.video_memory()), Ordering::Relaxed);
}

fn spares(memory: Option<[u64; 4]>) -> usize {
    let kept = spare_kept();
    match memory {
        Some([budget, used, ..]) if u128::from(used) * 100 < u128::from(budget) * 85 => kept,
        _ => SPARE.min(kept),
    }
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 4, at
/// most the spares kept; 0: none, and new blocks are used at once).
///
/// A texture in a block made the same moment, given to a slot that lists
/// already on the card read by index, was found to fault the card in
/// another build: a block older than every submission still running
/// ([`Ripe`]) has no such lists, and pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4))
}

/// Now, and how many blocks to make ahead (0: every block is ripe at once).
/// A block is ripe [`rest_ms`] after it was made: no submission begun before
/// it runs still.
#[derive(Clone, Copy)]
struct Ripe {
    now: u64,
    ahead: usize,
    rest: u64,
}

impl Ripe {
    const ALL: Ripe = Ripe { now: 0, ahead: 0, rest: 0 };

    fn now() -> Ripe {
        // Not more than are kept: they would go and be made again.
        Ripe { now: now(), ahead: ahead().min(SPARES.load(Ordering::Relaxed)), rest: rest_ms() }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made.saturating_add(self.rest) <= self.now
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.0.iter().find_map(|(&start, &size)| {
            let at = start.checked_next_multiple_of(align)?;
            (at.checked_add(len)? <= start + size).then_some((start, size, at))
        })?;
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// When it was made (ms).
    made: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    /// Bytes of a block and ms a freed piece rests (`None`: read once from
    /// the environment).
    block: Option<u64>,
    rest: Option<u64>,
    /// No new block is asked for before this time after one was refused
    /// ([`Pool::grow`]).
    retry_growth_at: u64,
}

impl<B: Clone> Pool<B> {
    const fn from_env(most: usize) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            block: None,
            rest: None,
            retry_growth_at: 0,
        }
    }

    #[cfg(test)]
    const fn new(most: usize) -> Pool<B> {
        Pool::with(most, BLOCK, REST)
    }

    #[cfg(test)]
    const fn with(most: usize, block: u64, rest: u64) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            block: Some(block),
            rest: Some(rest),
            retry_growth_at: 0,
        }
    }

    fn block_size(&self) -> u64 {
        self.block.unwrap_or_else(block_bytes)
    }

    fn rest_ms(&self) -> u64 {
        self.rest.unwrap_or_else(rest_ms)
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        let block_size = self.block_size();
        if len == 0 || align == 0 || align > block_size || len > if ripe.ahead > 0 { block_size } else { block_size / 2 } {
            return None;
        }
        self.rested(now);
        let mut found = None;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            if let Some(block) = block
                && ripe.is(block)
                && let Some(start) = block.free.take(len, align)
            {
                found = Some((i, start));
                break;
            }
        }
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        let (i, start) = match found {
            Some(found) => found,
            None => {
                let memory = self.grow(now, &mut make)?;
                let i = self.add(memory, now);
                (i, self.blocks[i].as_mut()?.free.take(len, align)?)
            }
        };
        if ripe.ahead > 0 {
            if !ripe.is(self.blocks[i].as_ref()?) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    let rest = self.rest_ms();
                    tracing::info!("textures cut from blocks made less than {rest} ms before: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(block_size)).count();
            if empty < ripe.ahead
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.add(memory, now);
            }
        }
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    /// A new block from `make`, unless one was refused less than 500 ms ago
    /// (a refused block is not asked for again for each small texture).
    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let block_size = self.block_size();
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block { memory, free: Ranges::new(block_size), used_to: 0, made });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        let rest = self.rest_ms();
        self.resting.push_back((now.saturating_add(rest), piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past those kept.
    fn rested(&mut self, now: u64) {
        self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
    }

    /// [`Pool::rested`] with at most `limit` empty blocks kept; `sweep`: the
    /// empty blocks are looked at even if no piece came back.
    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let block_size = self.block_size();
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                any |= block.free.whole(block_size);
            }
        }
        let most = limit.min(self.most);
        if sweep || any || most < self.spare {
            self.spare = most;
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(block_size)) {
                    spare += 1;
                    if spare > most {
                        *block = None;
                    }
                }
            }
        }
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }
}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::from_env(usize::MAX));
static STAGING: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::from_env(STAGING_KEPT));

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the last line: textures and staging buffers placed, and those the
/// pool could not give (made as before).
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// With the frame line, when on: what was placed per frame over `frames`,
/// and the blocks held.
pub(crate) fn line(frames: f64) {
    if mode() == 0 {
        return;
    }
    let [textures, refused, staging, staging_refused] = [0, 1, 2, 3].map(|i| COUNT[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "textures placed in blocks per frame (VICTORY_TEXTURE_POOL): {textures:.1} ({refused:.1} made as before), staging \
         buffers {staging:.1} ({staging_refused:.1} as before); blocks held: {} of textures, {} of staging ({} MiB each); \
         textures hold {} MiB of theirs",
        lock(&TEXTURES).blocks(),
        lock(&STAGING).blocks(),
        block_bytes() >> 20,
        HELD.load(Ordering::Relaxed) >> 20,
    );
}

/// Whether the free bytes of the texture blocks count as room
/// (`VICTORY_POOL_FREE_ROOM`, on; `0`: off, as before).
fn free_room_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_FREE_ROOM").is_none_or(|v| v != "0"))
}

/// Bytes of the texture blocks that no texture holds now, the pieces
/// resting included (they are free again within [`REST`]).
///
/// The card counts a block whole for as long as it is held, and one is let
/// go only once nothing at all lies in it: letting a texture go frees no
/// card memory, it frees a piece that the next texture takes. Run 273 held
/// 96 blocks (6,144 MB) for 1.6 GB of live copies of textures; counted as
/// used, they kept the card at 98 % of its budget, the texture queue
/// refused new copies for minutes and the LRU let 43,000 copies go and made
/// them again without bringing the card down by a byte.
pub(crate) fn textures_free() -> u64 {
    if !textures_on() || !free_room_on() {
        return 0;
    }
    let blocks = lock(&TEXTURES).blocks() as u64 * block_bytes();
    blocks.saturating_sub(HELD.load(Ordering::Relaxed))
}

/// For the panel: blocks of textures and of staging buffers, in MiB.
pub(crate) fn memory() -> [u64; 2] {
    let mb = block_bytes() >> 20;
    [lock(&TEXTURES).blocks() as u64 * mb, lock(&STAGING).blocks() as u64 * mb]
}

/// A block of `kind` memory, for buffers or for textures the card neither
/// renders to nor writes.
fn block(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_HEAP_FLAGS) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: block_bytes(),
        Properties: D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
        Alignment: 0,
        Flags: flags,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        tracing::warn!(error = %e, kind = kind.0, "no block of memory for the texture pool");
    }
    // Upload blocks are not the card's local memory. A default block is:
    // every texture placed in it adds no bytes of its own.
    if kind == D3D12_HEAP_TYPE_DEFAULT
        && let Some(heap) = heap.as_ref()
    {
        crate::card_ledger::watch_heap(heap, crate::card_ledger::POOL_HEAP);
    }
    heap
}

/// `bytes` of upload memory, all zeros: a buffer placed in a block, its
/// mapping, and what to give the upload pool with it when it goes (0: let
/// it go, so that its piece comes back). `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(ID3D12Resource, *mut u8, u64)> {
    if !staging_on() {
        return None;
    }
    let len = bytes.max(1).next_multiple_of(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT));
    let device = &host.device;
    let taken = lock(&STAGING).take(len, u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT), now(), || {
        block(device, D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS)
    });
    let Some((piece, heap, again)) = taken else {
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken (the buffer holds it).
    let made = unsafe {
        device
            .CreatePlacedResource(&heap, piece.start, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut buffer)
            .and_then(|()| buffer.as_ref().ok_or_else(windows::core::Error::empty)?.Map(0, None, Some(&mut data)))
    };
    let Some(buffer) = buffer.filter(|_| made.is_ok() && !data.is_null()) else {
        lock(&STAGING).give(piece, now());
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    if again {
        // What is not detiled into it uploads zeros, as from a buffer of
        // its own.
        // SAFETY: the piece is ours alone, mapped.
        unsafe { std::ptr::write_bytes(data.cast::<u8>(), 0, len as usize) };
    }
    give_back_with(&buffer, piece, &STAGING, None);
    COUNT[2].fetch_add(1, Ordering::Relaxed);
    Some((buffer, data.cast(), 0))
}

/// An object a resource placed in a block holds and releases when it goes:
/// its piece is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    pool: &'static Mutex<Pool<ID3D12Heap>>,
    /// Of the bytes textures hold ([`HELD`]), if it is one.
    held: Option<&'static AtomicU64>,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            if let Some(held) = gone.held {
                held.fetch_sub(gone.piece.len, Ordering::Relaxed);
            }
            lock(gone.pool).give(gone.piece, now());
        }
        left
    }
}

/// The private data a placed resource holds so its piece returns to the pool.
const RECLAIM_KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);

/// Whether `resource` was placed in a pool block. Its card memory is the
/// block's heap, not an allocation of its own.
pub(crate) fn placed_in_block(resource: &ID3D12Resource) -> bool {
    crate::card_ledger::holds_interface(resource, &RECLAIM_KEY)
}

/// Makes `resource` give `piece` back to `pool` when the last reference to
/// it goes.
fn give_back_with(resource: &ID3D12Resource, piece: Piece, pool: &'static Mutex<Pool<ID3D12Heap>>, held: Option<&'static AtomicU64>) {
    let made = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece, pool, held }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the resource takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if resource.SetPrivateDataInterface(&RECLAIM_KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a resource that may be alive.
            std::mem::forget(object);
        }
    }
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !textures_on() {
        return None;
    }
    room(host);
    let device = &host.device;
    // No new block past 97 % of the card's budget by its own count: the
    // free bytes of the blocks count as room (`textures_free`), so the
    // queue may ask for more than they hold; a texture that fits in none
    // is made as before then, at its own size, not 64 MiB.
    let grow = !free_room_on()
        || host.video_memory().is_none_or(|[budget, used, ..]| used.saturating_add(block_bytes()) <= budget / 100 * 97);
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    // At multiples of 64 KiB, as every texture of its own.
    d.Alignment = 0;
    // SAFETY: plain query.
    let info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.SizeInBytes == 0 {
        return None;
    }
    let taken = lock(&TEXTURES).take_ripe(info.SizeInBytes, info.Alignment.max(1), now(), Ripe::now(), || {
        grow.then(|| block(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES)).flatten()
    });
    let Some((piece, heap, _)) = taken else {
        COUNT[1].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken (the texture holds it).
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            give_back_with(&made, piece, &TEXTURES, Some(&HELD));
            COUNT[0].fetch_add(1, Ordering::Relaxed);
            Some(made)
        }
        _ => {
            lock(&TEXTURES).give(piece, now());
            COUNT[1].fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_by_default() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("0".as_ref())), 0);
        assert_eq!(parse(Some("1".as_ref())), 3);
        assert_eq!(parse(Some("textures".as_ref())), 1);
        assert_eq!(parse(Some("staging".as_ref())), 2);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || {
            calls.set(calls.get() + 1);
            None
        };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn idle_blocks_go_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, 1, true);
        assert_eq!(pool.blocks(), 2);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0])), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0])), SPARE);
        assert_eq!(spares(None), SPARE);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARES.load(Ordering::Relaxed)));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |now| Ripe { now, ahead: 2, rest: REST };
        let take = |pool: &mut Pool<u64>, ripe: Ripe| pool.take_ripe(BLOCK / 2, 65536, ripe.now, ripe, make).unwrap().1;
        // None is ripe: the first made, and two more ahead, one a time.
        assert_eq!(take(&mut pool, at(0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0)), 1);
        assert_eq!(made.get(), 3);
        // Block 1 is full; none is ripe yet: the oldest with room.
        assert_eq!(take(&mut pool, at(REST - 1)), 2);
        assert_eq!(made.get(), 4);
        // Ripe now: block 2 (made at 0) first.
        assert_eq!(take(&mut pool, at(REST)), 2);
        assert_eq!(take(&mut pool, at(REST)), 3);
        // Block 4 was made at REST - 1: not ripe before 2 REST - 1, and
        // block 3 has room still.
        assert_eq!(take(&mut pool, at(2 * REST - 2)), 3);
        // A whole block's worth too, made ahead.
        assert!(pool.take_ripe(BLOCK, 65536, 3 * REST, at(3 * REST), make).is_some());
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert!(pool.take(BLOCK / 2, 65536, 3 * REST, make).is_some());
        assert!(made.get() <= n + 1);
        assert!(pool.take(BLOCK, 65536, 3 * REST, make).is_none());
    }

    /// A placed texture's piece comes back when its last reference goes, not
    /// before; a placed staging buffer begins as zeros, also when its piece
    /// was used before.
    #[test]
    fn a_placed_resource_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let device = &host.device;
        let resting = |pool: &'static Mutex<Pool<ID3D12Heap>>| lock(pool).resting.len();
        let Some(heap) = block(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES) else { return };
        let piece = lock(&TEXTURES).take(1 << 20, 65536, now(), || Some(heap.clone())).unwrap().0;
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a piece of our heap, a valid description.
        unsafe { device.CreatePlacedResource(&heap, piece.start, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }.unwrap();
        let t = made.unwrap();
        give_back_with(&t, piece, &TEXTURES, None);
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let before = resting(&TEXTURES);
        let other = t.clone();
        drop(t);
        assert_eq!(resting(&TEXTURES), before);
        drop(other);
        assert_eq!(resting(&TEXTURES), before + 1);
        // Staging, by hand (the switch is off in tests).
        let Some(upload) = block(device, D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS) else { return };
        let mut pool: Pool<ID3D12Heap> = Pool::new(1);
        let (first, _, again) = pool.take(65536, 65536, 0, || Some(upload.clone())).unwrap();
        assert!(!again);
        pool.give(first, 0);
        let (second, _, again) = pool.take(65536, 65536, REST, || None).unwrap();
        assert_eq!((second.start, again), (first.start, true));
        // SAFETY: plain query.
        assert!(unsafe { device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn pool_environment_variables_parse_valid_invalid_and_unset() {
        assert_eq!(parse_block_bytes(None), BLOCK);
        for mb in [16u64, 32, 64, 128] {
            let s = mb.to_string();
            assert_eq!(parse_block_bytes(Some(s.as_ref())), mb << 20);
        }
        assert_eq!(parse_block_bytes(Some(" 32 ".as_ref())), 32 << 20);
        for bad in ["", "0", "8", "24", "48", "256", "-16", "64m", "abc"] {
            assert_eq!(parse_block_bytes(Some(bad.as_ref())), BLOCK);
        }

        assert_eq!(parse_spare_kept(None), SPARE_KEPT);
        assert_eq!(parse_spare_kept(Some("0".as_ref())), 0);
        assert_eq!(parse_spare_kept(Some(" 12 ".as_ref())), 12);
        for bad in ["", "-1", "abc"] {
            assert_eq!(parse_spare_kept(Some(bad.as_ref())), SPARE_KEPT);
        }

        assert_eq!(parse_rest_ms(None), REST);
        assert_eq!(parse_rest_ms(Some("0".as_ref())), 0);
        assert_eq!(parse_rest_ms(Some(" 500 ".as_ref())), 500);
        for bad in ["", "-5", "abc"] {
            assert_eq!(parse_rest_ms(Some(bad.as_ref())), REST);
        }
    }

    #[test]
    fn smaller_blocks_and_custom_rest_and_spare_limit_work() {
        let block = 16 << 20;
        let rest = 500;
        let mut pool: Pool<u32> = Pool::with(usize::MAX, block, rest);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };

        // Without blocks ahead, more than half a block is not pooled; with
        // blocks ahead, up to a full block is, and anything larger is not.
        assert!(pool.take(block / 2 + 65536, 65536, 0, make).is_none());
        let ripe = Ripe { now: 0, ahead: 2, rest };
        assert!(pool.take_ripe(block + 65536, 65536, 0, ripe, make).is_none());
        let (full, _, _) = pool.take_ripe(block, 65536, 0, ripe, make).unwrap();
        pool.give(full, 0);

        // Freed piece stays resting until `rest` ms later, then frees the
        // whole 16 MiB block so `reclaim` can drop excess spares above `limit`.
        for _ in 0..12 {
            let n = make().unwrap();
            pool.add(n, 0);
        }
        pool.reclaim(rest - 1, 10, true);
        let before_reclaim = pool.blocks();
        assert!(before_reclaim > 10);
        pool.reclaim(rest, 10, false);
        assert_eq!(pool.blocks(), 10);
    }
}
