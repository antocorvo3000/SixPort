//! Shader page tables, scalar memory (`VICTORY_SHADER_PAGES=1`, see
//! [`super::super::shader_pages`]): scalar loads of title memory read the
//! title's own pages through the page table ([`Lower::page_load_dwords`])
//! instead of host copies and host views.
//!
//! - `s_load_dword*` by an address the code holds (`resource::MEMORY`): at
//!   that address.
//! - `s_load_dword*` from a root view's address: at the title address the
//!   title set for that root view (host words [`USER_ROOT_ADDRESS`]).
//! - `s_load_dword*` of a buffer descriptor from a descriptor table or the
//!   view heap: the console's descriptor the runtime keeps in the slot's
//!   last 16 bytes (the runtime's `descriptor::host::buffer_descriptor`), at
//!   the heap's title address (host words [`USER_HEAP_ADDRESS`]) plus the
//!   table's offset plus the load's. Its dwords are the SGPRs' values, as on
//!   the console: the vector lowering and `s_buffer_load` take base, stride
//!   and record count from them.
//! - `s_buffer_load_dword*`: from the descriptor's base, its offsets
//!   checked against the record count as the hardware does.
//!
//! Texture and sampler descriptors and the program's own constant table keep
//! the lowering they have without page tables. Whatever this path cannot
//! take fails the paged translation ([`UNPAGED`]): the program is then
//! translated as before.

use super::super::shader::{USER_HEAP_ADDRESS, USER_ROOT_ADDRESS, USER_TITLE_TABLE_OFFSET};
use super::{
    Attr, Bin, CODE, Cast, Category, Fields, Inst, Lower, MEMORY, NULL, Operand, Reg, Role, RootType,
    Site, Source, V, Why, pred,
};
use crate::resource::Address;

/// Why a paged translation gives up on a scalar load.
pub(in crate::emit) const UNPAGED: Why = "a scalar load the page table path cannot take";

/// Dwords of a scalar load by the suffix of its name.
fn dwords(suffix: &str) -> Option<u32> {
    match suffix {
        "" => Some(1),
        "x2" => Some(2),
        "x4" => Some(4),
        "x8" => Some(8),
        "x16" => Some(16),
        _ => None,
    }
}

/// Bytes of a view-heap slot, and where in it the runtime keeps a buffer's
/// console descriptor.
const SLOT: u32 = 32;
const DESCRIPTOR_AT: u32 = 16;

impl Lower<'_> {
    /// With page tables on: lowers `inst`, a scalar memory instruction at
    /// `site`, through the page table and says true; false where the
    /// lowering without page tables serves (the program's constant table,
    /// texture and sampler descriptors, anything but a load).
    pub(super) fn paged_smem(&mut self, inst: &Inst, site: Site) -> Result<bool, Why> {
        let Fields::Smem {
            data,
            base: Operand::Scalar { code: base, .. },
            offset,
            soffset,
            ..
        } = &inst.fields
        else {
            return Err(UNPAGED);
        };
        let name = inst.name();
        let (buffer, count) = if let Some(rest) = name.strip_prefix("s_buffer_load_dword") {
            (true, dwords(rest))
        } else if let Some(rest) = name.strip_prefix("s_load_dword") {
            (false, dwords(rest))
        } else {
            return Ok(false);
        };
        let count = count.ok_or(UNPAGED)?;
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err(UNPAGED);
        };
        let words = if buffer {
            // A descriptor built around the program's constant table.
            if matches!(
                self.descriptors.get(&(site, false)),
                Some(Source::Built { address, .. }) if address.param == CODE
            ) {
                return Ok(false);
            }
            self.with_census_category(Category::PageScalarBuffer, |l| {
                l.paged_buffer_load(inst, *base, *offset, soffset, count)
            })?
        } else {
            let a = self.scalar.get(&site).copied().ok_or("an untracked paged scalar load")?;
            if a.param == CODE {
                return Ok(false);
            }
            let (addr, category) = if a.param == MEMORY {
                (
                    self.paged_sgpr_address(inst, *base, *offset, soffset)?,
                    Category::PageScalar,
                )
            } else {
                let rp = *self.x.native.layout.get(a.param).ok_or(UNPAGED)?;
                match rp.root {
                    RootType::Descriptor => {
                        let off = self.paged_offset(a)?;
                        let root = self.paged_root_address(rp.slot);
                        (self.add64(root, off), Category::PageScalar)
                    }
                    RootType::Table | RootType::ResourceHeap => {
                        if !self.paged_buffer_descriptor(site, a, count, code)? {
                            return Ok(false);
                        }
                        (self.paged_descriptor_address(a, true)?, Category::PageDescriptor)
                    }
                    // The sampler handle still uses the host sampler heap.
                    // descriptor_data refuses any unsupported numeric use.
                    RootType::SamplerHeap => return Ok(false),
                    _ => return Err("a paged scalar load from an unrecognized root"),
                }
            };
            self.with_census_category(category, |l| l.page_load_dwords(addr, count, None, true))
        };
        for (k, x) in words.into_iter().enumerate() {
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        Ok(true)
    }

    /// Dword `dword` (0: low, 1: high) of the title address the title set
    /// for the root view of root parameter `slot`, as the console's user
    /// SGPRs hold it.
    pub(super) fn paged_root_word(&mut self, slot: u8, dword: u32) -> V {
        self.host_word(RootType::Other(USER_ROOT_ADDRESS + dword), slot, 0)
    }

    /// The title address of the root view of root parameter `slot` (i64).
    fn paged_root_address(&mut self, slot: u8) -> V {
        let lo = self.paged_root_word(slot, 0);
        let hi = self.paged_root_word(slot, 1);
        self.join64(lo, hi)
    }

    /// The title address of the bound view heap's first slot (i64).
    fn paged_heap_address(&mut self) -> V {
        let lo = self.host_word(RootType::Other(USER_HEAP_ADDRESS), 0, 0);
        let hi = self.host_word(RootType::Other(USER_HEAP_ADDRESS + 1), 0, 0);
        self.join64(lo, hi)
    }

    /// `addr` (i64) plus the unsigned 32-bit `off`.
    fn add64(&mut self, addr: V, off: V) -> V {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let off = self.s.m.cast(c, Cast::ZExt, off, i64t);
        self.s.m.bin(c, Bin::Add, addr, off)
    }

    /// A traced address's offset from its root parameter: the constant plus
    /// the computed term (the first lane's, where lanes hold it), modulo 2^32.
    fn paged_offset(&mut self, a: Address) -> Result<V, Why> {
        self.paged_byte_offset(a, true)
    }

    fn paged_byte_offset(&mut self, a: Address, scalar: bool) -> Result<V, Why> {
        let c = self.cur;
        let mut off = self.s.m.i32(a.offset);
        if let Some(value) = a.dynamic {
            let mut d = self.i32_of(value)?;
            let per_lane = self.def_block.get(&value).is_some_and(|&b| {
                let writes = |i: &Inst| {
                    i.writes
                        .iter()
                        .any(|w| w.1 == value && matches!(w.0, Reg::V(_)))
                };
                self.x.p.blocks[b].insts.iter().any(writes)
            });
            if scalar && per_lane {
                self.s.flags |= super::flags::WAVE_OPS;
                let i32t = self.s.t.i32;
                d = self
                    .s
                    .op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d]);
            }
            off = self.s.m.bin(c, Bin::Add, off, d);
        }
        Ok(off)
    }

    /// Title address of this slot's V#, including the original table offset
    /// for root tables. Global loads keep the offset in each lane.
    pub(super) fn paged_descriptor_address(&mut self, a: Address, scalar: bool) -> Result<V, Why> {
        let rp = *self.x.native.layout.get(a.param).ok_or(UNPAGED)?;
        let off = self.paged_byte_offset(a, scalar)?;
        let table = if rp.root == RootType::Table {
            self.host_word(RootType::Other(USER_TITLE_TABLE_OFFSET), rp.slot, 0)
        } else {
            self.s.m.i32(0)
        };
        let c = self.cur;
        let off = self.s.m.bin(c, Bin::Add, table, off);
        let k = self.s.m.i32(DESCRIPTOR_AT);
        let off = self.s.m.bin(c, Bin::Add, off, k);
        let heap = self.paged_heap_address();
        Ok(self.add64(heap, off))
    }

    /// The address of a scalar load by the SGPR pair at `base` (48 bits),
    /// plus `soffset` and the instruction's offset, on a dword (i64).
    fn paged_sgpr_address(
        &mut self,
        inst: &Inst,
        base: u8,
        offset: i32,
        soffset: &Operand,
    ) -> Result<V, Why> {
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(base + k)).ok_or(UNPAGED)?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let c = self.cur;
        let mask = self.s.m.i32(0xFFFF);
        let hi = self.s.m.bin(c, Bin::And, hi, mask);
        let mut addr = self.join64(lo, hi);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(inst, soffset)?;
            addr = self.add64(addr, so);
        }
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let k = self.s.m.int_const(i64t, i64::from(offset));
        let addr = self.s.m.bin(c, Bin::Add, addr, k);
        let dword = self.s.m.int_const(i64t, !3);
        Ok(self.s.m.bin(c, Bin::And, addr, dword))
    }

    /// `s_buffer_load_dword*` through the descriptor in the SGPRs at `base`:
    /// from its base address plus the instruction's offsets, each dword 0
    /// where the hardware's range check fails it (the byte offset against
    /// the record count, or with a stride the offset's element).
    fn paged_buffer_load(
        &mut self,
        inst: &Inst,
        base: u8,
        offset: i32,
        soffset: &Operand,
        count: u32,
    ) -> Result<Vec<V>, Why> {
        let mut v = [None; 4];
        for (k, slot) in v.iter_mut().enumerate() {
            let r = inst.read(Reg::S(base + k as u8)).ok_or(UNPAGED)?;
            *slot = Some(self.i32_of(r).map_err(|_| UNPAGED)?);
        }
        let [Some(d0), Some(d1), Some(d2), Some(_)] = v else {
            return Err(UNPAGED);
        };
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let (mask, k16, k3fff) = (k(self, 0xFFFF), k(self, 16), k(self, 0x3FFF));
        let hi = self.s.m.bin(c, Bin::And, d1, mask);
        let start = self.join64(d0, hi);
        let stride = self.s.m.bin(c, Bin::LShr, d1, k16);
        let stride = self.s.m.bin(c, Bin::And, stride, k3fff);
        let mut off = k(self, offset as u32);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(inst, soffset)?;
            off = self.s.m.bin(c, Bin::Add, off, so);
        }
        let c = self.cur;
        let align = k(self, !3);
        let off = self.s.m.bin(c, Bin::And, off, align);
        let addr = self.add64(start, off);
        let words = self.page_load_dwords(addr, count, None, true);
        let c = self.cur;
        let (zero, one) = (k(self, 0), k(self, 1));
        let raw = self.s.m.cmp(c, pred::EQ, stride, zero);
        let divisor = self.s.m.select(c, raw, one, stride);
        let mut out = Vec::with_capacity(words.len());
        for (i, x) in words.into_iter().enumerate() {
            let byte = k(self, 4 * i as u32);
            let byte = self.s.m.bin(c, Bin::Add, off, byte);
            let record = self.s.m.bin(c, Bin::UDiv, byte, divisor);
            let inside = self.s.m.cmp(c, pred::IULT, record, d2);
            out.push(self.s.m.select(c, inside, x, zero));
        }
        Ok(out)
    }

    /// Classify a descriptor by its consumers, including a separate load of
    /// the same slot and width. A program can query a descriptor's size from
    /// one load and use another copy as the resource of an instruction.
    fn paged_descriptor_kind(
        &self,
        site: Site,
        address: Address,
        reloads: bool,
    ) -> Result<Option<bool>, Why> {
        let inst = &self.x.p.blocks[site.0].insts[site.1];
        let (mut buffer, mut mirrored) = (false, false);
        for d in &self.x.res.descriptors {
            if !d.source.leaves().iter().any(|leaf| {
                let Source::Loaded { load, .. } = **leaf else {
                    return false;
                };
                load == site
                    || (reloads
                        && self.scalar.get(&load) == Some(&address)
                        && self.x.p.blocks[load.0].insts[load.1].name() == inst.name())
            }) {
                continue;
            }
            let user = &self.x.p.blocks[d.site.0].insts[d.site.1];
            match (d.role, &user.fields) {
                (Role::Sampler, _) => mirrored = true,
                (_, Fields::Image { .. }) if user.name().starts_with("image_bvh") => {
                    return Err("a paged scalar load of a BVH descriptor");
                }
                (_, Fields::Image { .. }) => mirrored = true,
                (_, Fields::Buffer { .. } | Fields::Smem { .. }) => buffer = true,
                _ => return Err("a paged scalar load used by an unrecognized instruction"),
            }
        }
        match (buffer, mirrored) {
            (true, true) => Err("a paged scalar load used as both a buffer and an image"),
            (true, false) => Ok(Some(true)),
            (false, true) => Ok(Some(false)),
            (false, false) => Ok(None),
        }
    }

    /// The scalar load must stay within the buffer words of one slot.
    fn paged_buffer_descriptor(
        &self,
        site: Site,
        address: Address,
        count: u32,
        code: u8,
    ) -> Result<bool, Why> {
        let buffer = if let Some(buffer) = self.paged_descriptor_kind(site, address, false)? {
            buffer
        } else if let Some(buffer) = self.paged_descriptor_kind(site, address, true)? {
            buffer
        } else {
            match self.used_kind(&Source::Loaded {
                load: site,
                first: 0,
            }) {
                Some(u) if u.kind == crate::native::ResourceType::Sampler || u.dwords == 8 => false,
                Some(u) if u.dwords == 4 => true,
                // The resource-heap address walker uses only the low address
                // and masked high bits of an aligned buffer slot.
                None if count == 4 && self.picked_address_words(site, code) => true,
                _ => {
                    if std::env::var_os("VICTORY_DESC_WHY").is_some() {
                        let inst = &self.x.p.blocks[site.0].insts[site.1];
                        eprintln!(
                            "PAGED-DESC-WHY {:x} {} root={:?} dynamic={} slot_offset={} lane_copied={}",
                            inst.machine.offset,
                            inst.name(),
                            self.x.native.layout[address.param].root,
                            address.dynamic.is_some(),
                            address.offset % SLOT,
                            self.x.res.lane_copied.contains(&site),
                        );
                    }
                    return Err("a paged scalar load of an unclassified heap descriptor");
                }
            }
        };
        if buffer && address.offset % SLOT + 4 * count > DESCRIPTOR_AT {
            return Err("a paged scalar descriptor load outside the buffer words");
        }
        Ok(buffer)
    }
}
