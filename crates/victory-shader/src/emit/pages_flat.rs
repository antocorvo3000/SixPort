//! Global memory instructions on the title's shared physical pages.

use super::{Bin, CODE, Category, Fields, Inst, Lower, MEMORY, NULL, Operand, Reg, Role, RootType, Site, Source, V, Why};

impl Lower<'_> {
    pub(super) fn paged_flat(&mut self, inst: &Inst, site: Site) -> Result<bool, Why> {
        const WHY: Why = "a flat access in a paged shader";
        let Fields::Flat {
            dst,
            addr: Some(Operand::Vector { reg, dwords }),
            data,
            saddr,
            offset,
            lds: false,
            ..
        } = inst.fields
        else {
            return Err(WHY);
        };
        let name = inst.name();
        let (load, op) = name
            .strip_prefix("global_load_")
            .or_else(|| name.strip_prefix("flat_load_"))
            .map(|op| (true, op))
            .or_else(|| {
                name.strip_prefix("global_store_")
                    .or_else(|| name.strip_prefix("flat_store_"))
                    .map(|op| (false, op))
            })
            .ok_or(WHY)?;
        let address = self.scalar.get(&site).copied().ok_or(WHY)?;
        if address.param == CODE && load && name.starts_with("global_") {
            return Ok(false);
        }
        let root = self.x.native.layout.get(address.param).map(|p| p.root);
        if load && name.starts_with("global_")
            && matches!(root, Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap))
        {
            if !self.paged_flat_buffer_descriptor(site)? {
                // Texture and sampler handles still use the heap index;
                // the descriptor's words cannot be read as title memory.
                return Ok(false);
            }
            if op != "dwordx4" || !address.offset.is_multiple_of(32) || root == Some(RootType::SamplerHeap) {
                return Err("a paged global load of part of a buffer descriptor");
            }
            let Some(Operand::Vector { reg, .. }) = dst else {
                return Err(WHY);
            };
            let guard = self.guard(site.0, site.1)?;
            let at = self.paged_descriptor_address(address, false)?;
            let values = self.with_census_category(Category::PageDescriptor, |l| {
                l.page_load_dwords(at, 4, guard, false)
            });
            for (k, value) in values.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), value, guard);
            }
            return Ok(true);
        }
        if root != Some(RootType::Descriptor)
            && !(address.param == MEMORY && load && name.starts_with("global_"))
        {
            return Err(WHY);
        }
        // The root SGPRs already carry the real title address. Read the
        // original operands so the high half includes all program carries.
        let address = self.paged_flat_address(inst, reg, dwords, saddr, offset)?;
        let guard = self.guard(site.0, site.1)?;
        let (count, bytes, signed) = match op {
            "dword" => (1, 4, false),
            "dwordx2" => (2, 4, false),
            "dwordx3" => (3, 4, false),
            "dwordx4" => (4, 4, false),
            "byte" | "ubyte" => (1, 1, false),
            "sbyte" => (1, 1, true),
            "short" | "ushort" => (1, 2, false),
            "sshort" => (1, 2, true),
            _ => return Err(WHY),
        };
        if load {
            let Some(Operand::Vector { reg, .. }) = dst else {
                return Err(WHY);
            };
            let values = if bytes == 4 {
                let at = self.page_align(address, 4);
                self.page_load_dwords(at, count, guard, false)
            } else {
                let valid = guard.unwrap_or_else(|| self.s.m.bool(true));
                let x = self.paged_narrow_load(address, bytes, valid, false);
                let shift = self.s.m.i32(32 - bytes * 8);
                let x = self.s.m.bin(self.cur, Bin::Shl, x, shift);
                let op = if signed { Bin::AShr } else { Bin::LShr };
                vec![self.s.m.bin(self.cur, op, x, shift)]
            };
            for (k, value) in values.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), value, guard);
            }
        } else {
            let values = self.vgprs(inst, &data.ok_or(WHY)?, count as u8)?;
            if bytes == 4 {
                let at = self.page_align(address, 4);
                self.page_store_dwords(at, &values, guard);
            } else {
                let valid = guard.unwrap_or_else(|| self.s.m.bool(true));
                self.paged_narrow_store(address, values[0], bytes * 8, valid, false);
            }
        }
        Ok(true)
    }

    fn paged_flat_buffer_descriptor(&self, site: Site) -> Result<bool, Why> {
        let (mut buffer, mut other) = (false, false);
        for descriptor in &self.x.res.descriptors {
            for leaf in descriptor.source.leaves() {
                let Source::Fetched { load, first } = *leaf else { continue };
                if load != site {
                    continue;
                }
                let inst = &self.x.p.blocks[descriptor.site.0].insts[descriptor.site.1];
                match (descriptor.role, &inst.fields) {
                    (Role::Sampler, _) | (_, Fields::Image { .. }) => other = true,
                    (_, Fields::Buffer { .. } | Fields::Smem { .. }) if first == 0 => buffer = true,
                    _ => return Err("a paged global load of an unclassified buffer descriptor"),
                }
            }
        }
        if buffer && other {
            return Err("a paged global descriptor used as both a buffer and an image");
        }
        Ok(buffer)
    }

    fn paged_flat_address(
        &mut self,
        inst: &Inst,
        reg: u8,
        dwords: u8,
        saddr: Option<Operand>,
        offset: i16,
    ) -> Result<V, Why> {
        let word = |l: &mut Self, r| l.i32_of(inst.read(r).ok_or("a paged global address word")?);
        let v = word(self, Reg::V(reg))?;
        let at = match saddr {
            None | Some(Operand::Scalar { code: NULL, .. }) if dwords == 2 => {
                let hi = word(self, Reg::V(reg + 1))?;
                self.join64(v, hi)
            }
            Some(Operand::Scalar { code, dwords: 2 }) if code != NULL && dwords == 1 => {
                let lo = word(self, Reg::S(code))?;
                let hi = word(self, Reg::S(code + 1))?;
                let at = self.join64(lo, hi);
                let v = self.page_zext(v);
                self.s.m.bin(self.cur, Bin::Add, at, v)
            }
            _ => return Err("a paged global address operand"),
        };
        Ok(self.page_add(at, i64::from(offset)))
    }
}
