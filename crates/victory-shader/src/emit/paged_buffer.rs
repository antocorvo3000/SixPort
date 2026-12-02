//! Vector buffer accesses to the title's shared physical pages.

use super::{
    Attr, Bin, Cast, Fields, HwStage, Inst, Lower, Numeric, Operand, Reg, RootType, Source, V, Why,
    buffer_format, flags, pred,
};
use crate::native::DXGI_TO_GFX10_BUFFER_FORMAT;

/// Values shared by the components of one MUBUF or MTBUF instruction.
struct BufferAddress {
    base: V,
    offset: V,
    scalar_offset: V,
    stride: V,
    index: V,
    index_bytes: V,
    records: V,
    mode: V,
    swizzle: Option<(V, V)>,
    bound: V,
    wave: bool,
}

impl Lower<'_> {
    pub(super) fn paged_buffer(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Buffer {
            data: Some(data),
            addr: Operand::Vector { reg: vaddr, .. },
            rsrc:
                Operand::Scalar {
                    code: srsrc,
                    dwords: 4,
                },
            soffset,
            offset,
            offen,
            idxen,
            format,
            lds,
            tfe,
            cache,
        } = &inst.fields
        else {
            return if inst.name().ends_with("_inv") {
                Ok(())
            } else {
                Err("a paged buffer operand")
            };
        };
        if *lds || *tfe {
            return Err("a paged buffer access to LDS or with TFE");
        }
        let Operand::Vector { reg, .. } = *data else {
            return Err("paged buffer data outside VGPRs");
        };
        let guard = self.guard(b, i)?;
        let mut words = [self.s.m.i32(0); 4];
        for (k, word) in words.iter_mut().enumerate() {
            let v = inst
                .read(Reg::S(srsrc + k as u8))
                .ok_or("a missing paged V# word")?;
            *word = self.i32_of(v)?;
        }
        let from_heap = self.descriptors.get(&((b, i), false)).is_some_and(|src| {
            src.leaves().into_iter().all(|leaf| {
                let (Source::Loaded { load, .. } | Source::Fetched { load, .. }) = *leaf else {
                    return false;
                };
                self.scalar
                    .get(&load)
                    .and_then(|a| self.x.native.layout.get(a.param))
                    .is_some_and(|p| matches!(p.root, RootType::Table | RootType::ResourceHeap))
            })
        });
        let mut index = self.s.m.i32(0);
        if *idxen {
            index = self.i32_of(inst.read(Reg::V(*vaddr)).ok_or("a paged buffer index")?)?;
        }
        let mut vector_offset = self.s.m.i32(0);
        if *offen {
            let v = inst
                .read(Reg::V(vaddr + u8::from(*idxen)))
                .ok_or("a paged vector offset")?;
            vector_offset = self.i32_of(v)?;
        }
        let scalar_offset = self.operand(inst, soffset)?;
        let aligned64 = !offen
            && offset.is_multiple_of(8)
            && self
                .const_u32(words[0])
                .is_some_and(|x| x.is_multiple_of(8))
            && self
                .const_u32(scalar_offset)
                .is_some_and(|x| x.is_multiple_of(8))
            && self
                .const_u32(words[1])
                .is_some_and(|x| x >> 31 == 0 && (!idxen || (x >> 16 & 7) == 0))
            && self.const_u32(words[3]).is_some_and(|x| x & (1 << 23) == 0);
        let mut address = self.paged_buffer_address(
            words,
            index,
            vector_offset,
            *offset,
            scalar_offset,
            from_heap,
        )?;
        address.wave &= !offen && !idxen;
        let name = inst.name();
        if let Some(op) = name.strip_prefix("buffer_atomic_") {
            return self.paged_buffer_atomic(inst, data, &address, guard, op, cache.glc, aligned64);
        }
        let (store, suffix) = [
            ("buffer_load_", false),
            ("buffer_store_", true),
            ("tbuffer_load_", false),
            ("tbuffer_store_", true),
        ]
        .into_iter()
        .find_map(|(prefix, store)| name.strip_prefix(prefix).map(|s| (store, s)))
        .ok_or(name)?;
        if let Some(suffix) = suffix.strip_prefix("format_") {
            let d16 = suffix.starts_with("d16_");
            let suffix = suffix.strip_prefix("d16_").unwrap_or(suffix);
            let count = match suffix {
                "x" => 1,
                "xy" => 2,
                "xyz" => 3,
                "xyzw" => 4,
                _ => return Err(name),
            };
            return self.paged_buffer_format(
                inst, data, &address, guard, words[3], *format, count, d16, store,
                from_heap && !offen && *offset == 0 && self.const_u32(scalar_offset) == Some(0),
                (b, i),
            );
        }
        let (count, bytes, signed) = match suffix {
            "dword" => (1, 4, false),
            "dwordx2" => (2, 4, false),
            "dwordx3" => (3, 4, false),
            "dwordx4" => (4, 4, false),
            "byte" | "ubyte" => (1, 1, false),
            "sbyte" => (1, 1, true),
            "short" | "ushort" => (1, 2, false),
            "sshort" => (1, 2, true),
            _ => return Err(name),
        };
        let values = if store {
            self.vgprs(inst, data, count)?
        } else {
            Vec::new()
        };
        if bytes == 4 {
            let words: Vec<_> = (0..count)
                .map(|k| {
                    let width = self.s.m.i32(4);
                    let (at, valid) =
                        self.paged_buffer_span(&address, u32::from(k) * 4, width, guard);
                    (self.page_align(at, 4), Some(valid))
                })
                .collect();
            if store {
                self.page_write_words(&words, &values, address.wave);
            } else {
                for (k, x) in self.page_read_words(&words, address.wave).into_iter().enumerate() {
                    self.write(inst, Reg::V(reg + k as u8), x, guard);
                }
            }
        } else {
            let width = self.s.m.i32(bytes);
            let (at, valid) = self.paged_buffer_span(&address, 0, width, guard);
            if store {
                self.paged_narrow_store(at, values[0], bytes * 8, valid, address.wave);
            } else {
                let x = self.paged_narrow_load(at, bytes, valid, address.wave);
                let shift = self.s.m.i32(32 - bytes * 8);
                let c = self.cur;
                let x = self.s.m.bin(c, Bin::Shl, x, shift);
                let x = self
                    .s
                    .m
                    .bin(c, if signed { Bin::AShr } else { Bin::LShr }, x, shift);
                self.write(inst, Reg::V(reg), x, guard);
            }
        }
        Ok(())
    }

    fn paged_buffer_address(
        &mut self,
        [lo, hi, records, meta]: [V; 4],
        mut index: V,
        vector_offset: V,
        offset: u16,
        scalar_offset: V,
        from_heap: bool,
    ) -> Result<BufferAddress, Why> {
        self.s.flags |= flags::INT64;
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let add_tid = match self.const_u32(meta) {
            Some(m) if m & (1 << 23) == 0 => None,
            Some(_) => Some(self.s.m.bool(true)),
            None if from_heap => None,
            None => {
                let bit = self.page_field(meta, 23, 1);
                Some(self.s.m.cmp(c, pred::NE, bit, zero))
            }
        };
        if let Some(add_tid) = add_tid {
            let lane = if self.x.native.stage == HwStage::Cs && !self.console_lanes {
                let flat = self.s.op(
                    c,
                    "flattenedThreadIdInGroup.i32",
                    Attr::ReadNone,
                    self.s.t.i32,
                    96,
                    &[],
                );
                let mask = self.s.m.i32(self.wave() - 1);
                self.s.m.bin(c, Bin::And, flat, mask)
            } else if matches!(self.x.native.stage, HwStage::Cs | HwStage::Ms) {
                self.s.flags |= flags::WAVE_OPS;
                self.console_lane()
            } else {
                return Err("a paged buffer with a possible graphics ADD_TID");
            };
            let tid = self.s.m.select(c, add_tid, lane, zero);
            index = self.s.m.bin(c, Bin::Add, index, tid);
        }
        let swizzle = if from_heap || self.const_u32(hi).is_some_and(|x| x >> 31 == 0) {
            None
        } else {
            let bit = self.page_field(hi, 31, 1);
            let swizzle = self.s.m.cmp(c, pred::NE, bit, zero);
            let shift = self.page_field(meta, 21, 3);
            let three = self.s.m.i32(3);
            let shift = self.s.m.bin(c, Bin::Add, shift, three);
            Some((swizzle, shift))
        };
        let vformat = self.page_field(meta, 12, 0x7f);
        let bound = self.s.m.cmp(c, pred::NE, vformat, zero);
        let mode = self.page_field(meta, 28, 3);
        let stride = self.page_field(hi, 16, 0x3fff);
        let high_address = self.page_field(hi, 0, 0xffff);
        let base = self.join64(lo, high_address);
        let stride64 = self.page_zext(stride);
        let index64 = self.page_zext(index);
        let index_bytes = self.s.m.bin(c, Bin::Mul, stride64, index64);
        let vector_offset = self.page_zext(vector_offset);
        let offset = self.page_add(vector_offset, i64::from(offset));
        let scalar_offset = self.page_zext(scalar_offset);
        Ok(BufferAddress {
            base,
            offset,
            scalar_offset,
            stride,
            index,
            index_bytes,
            records,
            mode,
            swizzle,
            bound,
            wave: add_tid.is_none(),
        })
    }

    /// The console applies the stride/index checks to the vector offset.
    /// The raw byte-range check also includes the scalar offset.
    fn paged_buffer_span(
        &mut self,
        a: &BufferAddress,
        delta: u32,
        width: V,
        guard: Option<V>,
    ) -> (V, V) {
        let c = self.cur;
        let offset = self.page_add(a.offset, i64::from(delta));
        let width = self.page_zext(width);
        let end = self.s.m.bin(c, Bin::Add, offset, width);
        let stride = self.page_zext(a.stride);
        let within_record = self.s.m.cmp(c, pred::IULE, end, stride);
        let within_index = self.s.m.cmp(c, pred::IULT, a.index, a.records);
        let structured = self.s.m.bin(c, Bin::And, within_index, within_record);
        let mut byte = self.s.m.bin(c, Bin::Add, a.index_bytes, offset);
        if let Some((swizzled, shift)) = a.swizzle {
            let ty = self.s.m.int(64);
            let shift = self.page_zext(shift);
            let one = self.s.m.int_const(ty, 1);
            let four = self.s.m.int_const(ty, 4);
            let low_two = self.s.m.int_const(ty, 3);
            let group = self.s.m.bin(c, Bin::Shl, one, shift);
            let mask = self.s.m.bin(c, Bin::Sub, group, one);
            let index = self.page_zext(a.index);
            let major = self.s.m.bin(c, Bin::LShr, index, shift);
            let major = self.s.m.bin(c, Bin::Mul, major, stride);
            let byte_in_element = self.s.m.bin(c, Bin::And, offset, low_two);
            let aligned = self.s.m.bin(c, Bin::Sub, offset, byte_in_element);
            let major = self.s.m.bin(c, Bin::Add, major, aligned);
            let major = self.s.m.bin(c, Bin::Shl, major, shift);
            let minor = self.s.m.bin(c, Bin::And, index, mask);
            let minor = self.s.m.bin(c, Bin::Mul, minor, four);
            let minor = self.s.m.bin(c, Bin::Add, minor, byte_in_element);
            let swizzle_byte = self.s.m.bin(c, Bin::Add, major, minor);
            byte = self.s.m.select(c, swizzled, swizzle_byte, byte);
        }
        let byte = self.s.m.bin(c, Bin::Add, byte, a.scalar_offset);
        let raw_end = self.s.m.bin(c, Bin::Add, byte, width);
        let records = self.page_zext(a.records);
        let mut valid = self.s.m.cmp(c, pred::IULE, raw_end, records);
        let zero = self.s.m.i32(0);
        if let Some((swizzled, _)) = a.swizzle {
            let has_stride = self.s.m.cmp(c, pred::NE, a.stride, zero);
            let structured_swizzle = self.s.m.bin(c, Bin::And, swizzled, has_stride);
            valid = self.s.m.select(c, structured_swizzle, structured, valid);
        }
        let nonempty = self.s.m.cmp(c, pred::NE, a.records, zero);
        for (mode, check) in [(0, structured), (1, within_index), (2, nonempty)] {
            let mode = self.s.m.i32(mode);
            let chosen = self.s.m.cmp(c, pred::EQ, a.mode, mode);
            valid = self.s.m.select(c, chosen, check, valid);
        }
        valid = self.s.m.bin(c, Bin::And, valid, a.bound);
        if let Some(guard) = guard {
            valid = self.s.m.bin(c, Bin::And, valid, guard);
        }
        (self.s.m.bin(c, Bin::Add, a.base, byte), valid)
    }

    fn page_field(&mut self, x: V, shift: u32, mask: u32) -> V {
        if let Some(x) = self.const_u32(x) {
            return self.s.m.i32((x >> shift) & mask);
        }
        let shift = self.s.m.i32(shift);
        let mask = self.s.m.i32(mask);
        let x = self.s.m.bin(self.cur, Bin::LShr, x, shift);
        self.s.m.bin(self.cur, Bin::And, x, mask)
    }

    pub(super) fn page_zext(&mut self, x: V) -> V {
        let ty = self.s.m.int(64);
        self.s.m.cast(self.cur, Cast::ZExt, x, ty)
    }

    pub(super) fn page_align(&mut self, address: V, alignment: i64) -> V {
        let ty = self.s.m.int(64);
        let mask = self.s.m.int_const(ty, -alignment);
        self.s.m.bin(self.cur, Bin::And, address, mask)
    }

    pub(super) fn paged_narrow_load(&mut self, address: V, bytes: u32, valid: V, wave: bool) -> V {
        let aligned = self.page_align(address, 4);
        let low_addr = self.s.m.cast(self.cur, Cast::Trunc, address, self.s.t.i32);
        let within = self.page_field(low_addr, 0, 3);
        let three = self.s.m.i32(3);
        let shift = self.s.m.bin(self.cur, Bin::Shl, within, three);
        let mut words = vec![(aligned, Some(valid))];
        if bytes > 1 {
            let last = self.s.m.cmp(self.cur, pred::EQ, within, three);
            let crossing = self.s.m.bin(self.cur, Bin::And, last, valid);
            let next = self.page_add(aligned, 4);
            words.push((next, Some(crossing)));
        }
        let loaded = self.page_read_words(&words, wave);
        let low = self.s.m.bin(self.cur, Bin::LShr, loaded[0], shift);
        let Some(&high) = loaded.get(1) else {
            return low;
        };
        let eight = self.s.m.i32(8);
        let high = self.s.m.bin(self.cur, Bin::Shl, high, eight);
        self.s.m.bin(self.cur, Bin::Or, low, high)
    }

    pub(super) fn paged_narrow_store(&mut self, address: V, x: V, bits: u32, valid: V, wave: bool) {
        let c = self.cur;
        let aligned = self.page_align(address, 4);
        let low = self.s.m.cast(c, Cast::Trunc, address, self.s.t.i32);
        let within = self.page_field(low, 0, 3);
        let three = self.s.m.i32(3);
        let shift = self.s.m.bin(c, Bin::Shl, within, three);
        let mask = self.s.m.i32((1 << bits) - 1);
        let field = self.s.m.bin(c, Bin::And, x, mask);
        let set = self.s.m.bin(c, Bin::Shl, field, shift);
        let mask = self.s.m.bin(c, Bin::Shl, mask, shift);
        let ones = self.s.m.i32(u32::MAX);
        let keep = self.s.m.bin(c, Bin::Xor, mask, ones);
        let mut words = vec![(aligned, Some(valid))];
        let mut updates = vec![(keep, set)];
        if bits == 16 {
            let c = self.cur;
            let last = self.s.m.cmp(c, pred::EQ, within, three);
            let crossing = self.s.m.bin(c, Bin::And, last, valid);
            let eight = self.s.m.i32(8);
            let high = self.s.m.bin(c, Bin::LShr, field, eight);
            let keep = self.s.m.i32(!0xff);
            let next = self.page_add(aligned, 4);
            words.push((next, Some(crossing)));
            updates.push((keep, high));
        }
        // Modify only this byte or half. Concurrent writes to other bytes of
        // the containing dword must survive.
        for (((at, valid), entry), (keep, set)) in words
            .iter()
            .copied()
            .zip(self.page_entries(&words, wave))
            .zip(updates)
        {
            self.page_access_entry(at, valid, entry, None, |l, h, byte| {
                l.page_atomic_op(h, byte, 1, keep, None, false);
                l.page_atomic_op(h, byte, 2, set, None, false);
                None
            });
        }
    }

    fn paged_buffer_atomic(
        &mut self,
        inst: &Inst,
        data: &Operand,
        address: &BufferAddress,
        guard: Option<V>,
        op: &str,
        returns: bool,
        aligned64: bool,
    ) -> Result<(), Why> {
        let wide = op.ends_with("_x2");
        if wide && (!crate::emit::shader_pages_atomic64() || !aligned64) {
            return Err("a paged 64-bit atomic without heap support or proven 8-byte alignment");
        }
        let op = op.strip_suffix("_x2").unwrap_or(op);
        let code = match op {
            "add" | "sub" => 0,
            "and" => 1,
            "or" => 2,
            "xor" => 3,
            "smin" => 4,
            "smax" => 5,
            "umin" => 6,
            "umax" => 7,
            "swap" => 8,
            "cmpswap" => u32::MAX,
            _ => return Err("an unsupported paged buffer atomic operation"),
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err("paged atomic data");
        };
        let width = 1 + u8::from(wide);
        let vals = self.vgprs(inst, data, width * (1 + u8::from(code == u32::MAX)))?;
        let mut value = if wide {
            self.join64(vals[0], vals[1])
        } else {
            vals[0]
        };
        let ty = self.s.m.type_of(value);
        let zero = self.s.m.int_const(ty, 0);
        if op == "sub" {
            value = self.s.m.bin(self.cur, Bin::Sub, zero, value);
        }
        let compare = if code == u32::MAX {
            Some(if wide {
                self.join64(vals[2], vals[3])
            } else {
                vals[1]
            })
        } else {
            None
        };
        let bytes = self.s.m.i32(u32::from(width) * 4);
        let (at, valid) = self.paged_buffer_span(address, 0, bytes, guard);
        let at = self.page_align(at, 4);
        let result =
            self.page_access(at, Some(valid), address.wave, returns.then_some(zero), |l, h, byte| {
                let old = l.page_atomic_op(h, byte, code, value, compare, wide);
                returns.then_some(old)
            });
        if let Some(old) = result {
            if wide {
                let (lo, hi) = self.split64(old);
                self.write(inst, Reg::V(reg), lo, guard);
                self.write(inst, Reg::V(reg + 1), hi, guard);
            } else {
                self.write(inst, Reg::V(reg), old, guard);
            }
        }
        Ok(())
    }

    fn page_atomic_op(
        &mut self,
        h: V,
        byte: V,
        code: u32,
        value: V,
        compare: Option<V>,
        wide: bool,
    ) -> V {
        self.s.writes_guest_memory = true;
        if wide {
            self.s.flags |= flags::INT64 | flags::ATOMIC_HEAP64;
        }
        let ty = self.s.m.type_of(value);
        let u = self.s.m.undef(self.s.t.i32);
        if let Some(compare) = compare {
            let name = if wide {
                "atomicCompareExchange.i64"
            } else {
                "atomicCompareExchange.i32"
            };
            self.s.op(
                self.cur,
                name,
                Attr::NoUnwind,
                ty,
                79,
                &[h, byte, u, u, compare, value],
            )
        } else {
            let name = if wide {
                "atomicBinOp.i64"
            } else {
                "atomicBinOp.i32"
            };
            let code = self.s.m.i32(code);
            self.s.op(
                self.cur,
                name,
                Attr::NoUnwind,
                ty,
                78,
                &[h, code, byte, u, u, value],
            )
        }
    }
}

impl Lower<'_> {
    fn paged_buffer_format(
        &mut self,
        inst: &Inst,
        data: &Operand,
        address: &BufferAddress,
        guard: Option<V>,
        meta: V,
        explicit: Option<u8>,
        count: u32,
        d16: bool,
        store: bool,
        heap_store: bool,
        site: super::Site,
    ) -> Result<(), Why> {
        let vformat = self.page_field(meta, 12, 0x7f);
        let fixed = explicit.or_else(|| self.const_u32(vformat).map(|n| n as u8));
        if store {
            if fixed.is_none() && heap_store && count == 4 {
                let source = self.descriptors[&(site, false)];
                if !source.leaves().iter().all(|leaf| matches!(leaf, Source::Loaded { first: 0, .. })) {
                    return Err("a paged typed store with dynamic format");
                }
                let values = self.vgprs(inst, data, if d16 { 2 } else { 4 })?;
                let half_alias = d16 && super::half_views_on()
                    && self.table_place(source).is_some_and(|p| self.halves_only.contains(&p));
                self.paged_dynamic_store(address, guard, vformat, &values, d16, half_alias);
                return Ok(());
            }
            let format = fixed.ok_or("a paged typed store with dynamic format")?;
            let (bits, _) = buffer_format(format).ok_or("a paged typed store format")?;
            if !bits.iter().all(|&b| b == 32)
                || d16
                || (bits.len() as u32 > count)
                || (explicit.is_none() && self.const_u32(meta).is_none_or(|m| m & 0xfff != 0xfac))
            {
                return Err("a paged typed store requiring format or swizzle conversion");
            }
            let width = self.s.m.i32(bits.len() as u32 * 4);
            let (_, valid) = self.paged_buffer_span(address, 0, width, guard);
            let vals = self.vgprs(inst, data, count as u8)?;
            let words = self.paged_format_span(address, bits.len() as u32, valid, None);
            self.page_write_words(&words, &vals[..bits.len()], address.wave);
            return Ok(());
        }
        let Operand::Vector { reg, .. } = *data else {
            return Err("paged typed load data");
        };
        let zero = self.s.m.i32(0);
        let channels = if let Some(format) = fixed {
            if format == 0 && explicit.is_none() {
                vec![zero; count as usize]
            } else {
                let (bits, numeric) = buffer_format(format).ok_or("a paged typed load format")?;
                let width = bits.iter().sum::<u32>() / 8;
                let width_value = self.s.m.i32(width);
                let (at, valid) = self.paged_buffer_span(address, 0, width_value, guard);
                let words = if width < 4 {
                    vec![self.paged_narrow_load(at, width, valid, address.wave)]
                } else {
                    let words = self.paged_format_span(address, width.div_ceil(4), valid, None);
                    self.page_read_words(&words, address.wave)
                };
                self.paged_format_channels(
                    &words,
                    bits,
                    numeric,
                    count,
                    d16,
                    explicit.is_none().then_some(meta),
                    valid,
                )
            }
        } else {
            self.paged_dynamic_format(address, vformat, guard, meta, count, d16)
        };
        if d16 {
            for (k, pair) in channels.chunks(2).enumerate() {
                let x = if let [lo, hi] = pair {
                    let shift = self.s.m.i32(16);
                    let hi = self.s.m.bin(self.cur, Bin::Shl, *hi, shift);
                    self.s.m.bin(self.cur, Bin::Or, *lo, hi)
                } else {
                    pair[0]
                };
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
        } else {
            for (k, x) in channels.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
        }
        Ok(())
    }

    fn paged_format_span(
        &mut self,
        address: &BufferAddress,
        count: u32,
        valid: V,
        width: Option<V>,
    ) -> Vec<(V, Option<V>)> {
        (0..count)
            .map(|k| {
                let four = self.s.m.i32(4);
                let (at, _) = self.paged_buffer_span(address, k * 4, four, None);
                let at = self.page_align(at, 4);
                let c = self.cur;
                let load = if let Some(width) = width {
                    let first_byte = self.s.m.i32(k * 4);
                    let present = self.s.m.cmp(c, pred::IUGT, width, first_byte);
                    self.s.m.bin(c, Bin::And, valid, present)
                } else {
                    valid
                };
                (at, Some(load))
            })
            .collect()
    }

    /// Full-element stores through V#s written by the runtime. Dispatch on
    /// the unified format, then translate the packed bytes through the page
    /// table once, after all format cases have joined.
    fn paged_dynamic_store(
        &mut self,
        address: &BufferAddress,
        guard: Option<V>,
        format: V,
        values: &[V],
        d16: bool,
        half_alias: bool,
    ) {
        let zero = self.s.m.i32(0);
        let mut packed = vec![zero; 5]; // size, then up to four dwords
        let end = self.s.m.new_block();
        let mut incoming = Vec::new();
        for &(_, code) in DXGI_TO_GFX10_BUFFER_FORMAT {
            let (bits, numeric) = buffer_format(code).expect("runtime buffer format");
            let case = self.s.m.new_block();
            let next = self.s.m.new_block();
            let code = self.s.m.i32(u32::from(code));
            let selected = self.s.m.cmp(self.cur, pred::EQ, format, code);
            self.s.m.terminate(self.cur, super::Term::CondBr(selected, case, next));
            self.cur = case;
            let size = bits.iter().sum::<u32>() / 8;
            packed.fill(zero);
            packed[0] = self.s.m.i32(size);
            let mut bit = 0;
            for (k, &width) in bits.iter().enumerate() {
                let mut x = values[if d16 { k / 2 } else { k }];
                if d16 {
                    x = self.page_field(x, 16 * (k as u32 & 1), 0xffff);
                }
                let x = self.paged_store_channel(x, width, numeric, d16, half_alias);
                let word = 1 + (bit / 32) as usize;
                let shift = self.s.m.i32(bit % 32);
                let x = self.s.m.bin(case, Bin::Shl, x, shift);
                packed[word] = self.s.m.bin(case, Bin::Or, packed[word], x);
                bit += width;
            }
            self.s.m.terminate(case, super::Term::Br(end));
            incoming.push((case, packed.clone()));
            self.cur = next;
        }
        self.s.m.terminate(self.cur, super::Term::Br(end));
        incoming.push((self.cur, vec![zero; 5])); // invalid or unbound V#
        self.cur = end;
        for (k, v) in packed.iter_mut().enumerate() {
            *v = self.s.m.phi(end, self.s.t.i32);
            self.s.m.set_phi(*v, incoming.iter().map(|(b, v)| (v[k], *b)).collect());
        }
        let width = packed[0];
        let (at, valid) = self.paged_buffer_span(address, 0, width, guard);
        let four = self.s.m.i32(4);
        let wide = self.s.m.cmp(self.cur, pred::IUGE, width, four);
        let wide = self.s.m.bin(self.cur, Bin::And, valid, wide);
        let words = self.paged_format_span(address, 4, wide, Some(width));
        self.page_write_words(&words, &packed[1..], address.wave);
        for bytes in [1, 2] {
            let size = self.s.m.i32(bytes);
            let narrow = self.s.m.cmp(self.cur, pred::EQ, width, size);
            let valid = self.s.m.bin(self.cur, Bin::And, valid, narrow);
            self.paged_narrow_store(at, packed[1], bytes * 8, valid, address.wave);
        }
    }

    fn paged_store_channel(&mut self, x: V, width: u32, numeric: Numeric, d16: bool, half_alias: bool) -> V {
        let c = self.cur;
        let mask = self.s.m.i32(u32::MAX >> (32 - width));
        let x = match numeric {
            Numeric::Uint | Numeric::Sint => {
                let signed = matches!(numeric, Numeric::Sint);
                let x = if signed && d16 {
                    let shift = self.s.m.i32(16);
                    let x = self.s.m.bin(c, Bin::Shl, x, shift);
                    self.s.m.bin(c, Bin::AShr, x, shift)
                } else if d16 {
                    x
                } else {
                    let f = self.as_float(x);
                    let f = self.nan_guard(f, false);
                    self.as_int(f)
                };
                if width == 32 {
                    return x;
                }
                if signed {
                    let end = 1u32 << (width - 1);
                    let (lo, hi) = (self.s.m.i32(end.wrapping_neg()), self.s.m.i32(end - 1));
                    let x = self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 37, &[x, lo]);
                    self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 38, &[x, hi])
                } else {
                    self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[x, mask])
                }
            }
            _ => {
                let f = if d16 {
                    if half_alias && width == 16 && matches!(numeric, Numeric::Float) {
                        return x;
                    }
                    self.s.op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[x])
                } else {
                    self.as_float(x)
                };
                let f = self.nan_guard(f, false);
                match numeric {
                    Numeric::Float if width == 32 => return self.as_int(f),
                    Numeric::Float if width == 16 => {
                        self.s.op(c, "legacyF32ToF16", Attr::ReadNone, self.s.t.i32, 130, &[f])
                    }
                    Numeric::Float => self.paged_small_float(f, width),
                    Numeric::Unorm | Numeric::Snorm => {
                        let signed = matches!(numeric, Numeric::Snorm);
                        let hi = self.s.m.f32(1.0f32.to_bits());
                        let lo = self.s.m.f32(if signed { (-1.0f32).to_bits() } else { 0 });
                        let f = self.s.op(c, "binary.f32", Attr::ReadNone, self.s.t.f32, 35, &[f, lo]);
                        let f = self.s.op(c, "binary.f32", Attr::ReadNone, self.s.t.f32, 36, &[f, hi]);
                        let max = ((1u32 << (width - u32::from(signed))) - 1) as f32;
                        let max = self.s.m.f32(max.to_bits());
                        let scaled = self.s.m.bin(c, Bin::Mul, f, max);
                        let rounded = self.s.op(c, "unary.f32", Attr::ReadNone, self.s.t.f32, 26, &[scaled]);
                        self.s.m.cast(c, Cast::FpToSi, rounded, self.s.t.i32)
                    }
                    _ => unreachable!("runtime buffer format"),
                }
            }
        };
        self.s.m.bin(c, Bin::And, x, mask)
    }

    /// Pack unsigned floating point with a five-bit exponent, directly from
    /// f32 so rounding the mantissa does not go through an intermediate half.
    fn paged_small_float(&mut self, f: V, width: u32) -> V {
        let c = self.cur;
        let x = self.as_int(f);
        let zero = self.s.m.i32(0);
        let magnitude = self.page_field(x, 0, 0x7fff_ffff);
        let exponent = self.page_field(x, 23, 255);
        let mantissa = self.page_field(x, 0, 0x7f_ffff);
        let m = width - 5;
        let normal_exponent = self.s.m.i32(113);
        let is_normal = self.s.m.cmp(c, pred::IUGE, exponent, normal_exponent);
        let normal_shift = self.s.m.i32(23 - m);
        let subnormal_bias = self.s.m.i32(136 - m);
        let subnormal_shift = self.s.m.bin(c, Bin::Sub, subnormal_bias, exponent);
        let shift = self.s.m.select(c, is_normal, normal_shift, subnormal_shift);
        let max_shift = self.s.m.i32(25);
        let shift = self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[shift, max_shift]);
        let rebias = self.s.m.i32(112 << 23);
        let normal = self.s.m.bin(c, Bin::Sub, magnitude, rebias);
        let implicit_bit = self.s.m.i32(1 << 23);
        let subnormal = self.s.m.bin(c, Bin::Or, mantissa, implicit_bit);
        let value = self.s.m.select(c, is_normal, normal, subnormal);
        let value = self.s.m.bin(c, Bin::LShr, value, shift);
        let max_finite = self.s.m.i32((31 << m) - 1);
        let value = self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[value, max_finite]);
        let float_inf = self.s.m.i32(0x7f80_0000);
        let infinity = self.s.m.i32(31 << m);
        let is_inf = self.s.m.cmp(c, pred::EQ, magnitude, float_inf);
        let value = self.s.m.select(c, is_inf, infinity, value);
        let negative = self.s.m.cmp(c, pred::SLT, x, zero);
        let value = self.s.m.select(c, negative, zero, value);
        let is_nan = self.s.m.cmp(c, pred::IUGT, magnitude, float_inf);
        let nan = self.s.m.i32((31 << m) | (1 << (m - 1)));
        self.s.m.select(c, is_nan, nan, value)
    }

    fn paged_dynamic_format(
        &mut self,
        address: &BufferAddress,
        format: V,
        guard: Option<V>,
        meta: V,
        count: u32,
        d16: bool,
    ) -> Vec<V> {
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let formats: Vec<_> = (1..=0x7f)
            .map_while(|code| buffer_format(code).map(|(bits, numeric)| (code, bits, numeric)))
            .collect();
        let mut width = zero;
        // The formats in each storage layout are consecutive. Size is needed
        // before any memory read, because a typed access is checked as a unit.
        for (code, bits, _) in &formats {
            if *code != 1 && buffer_format(code - 1).is_some_and(|(b, _)| b == *bits) {
                continue;
            }
            let first = self.s.m.i32(u32::from(*code));
            let size = self.s.m.i32(bits.iter().sum::<u32>() / 8);
            let in_range = self.s.m.cmp(c, pred::IUGE, format, first);
            width = self.s.m.select(c, in_range, size, width);
        }
        let max = self
            .s
            .m
            .i32(u32::from(formats.last().expect("buffer formats").0));
        let known = self.s.m.cmp(c, pred::IULE, format, max);
        let width = self.s.m.select(c, known, width, zero);
        let (at, valid) = self.paged_buffer_span(address, 0, width, guard);
        let c = self.cur;
        let four = self.s.m.i32(4);
        let narrow = self.s.m.cmp(c, pred::IULT, width, four);
        let wide = self.s.m.cmp(c, pred::IUGE, width, four);
        let wide = self.s.m.bin(c, Bin::And, valid, wide);
        let narrow = self.s.m.bin(c, Bin::And, valid, narrow);
        let span = self.paged_format_span(address, 4, wide, Some(width));
        let mut words = self.page_read_words(&span, address.wave);
        let subword = self.paged_narrow_load(at, 2, narrow, address.wave);
        words[0] = self.s.m.bin(self.cur, Bin::Or, words[0], subword);
        let mut out = vec![zero; count as usize];
        for (code, bits, numeric) in formats {
            let code = self.s.m.i32(u32::from(code));
            let selected = self.s.m.cmp(self.cur, pred::EQ, code, format);
            let branch = self.begin_guarded(Some(selected));
            let decoded =
                self.paged_format_channels(&words, bits, numeric, count, d16, Some(meta), valid);
            let pairs: Vec<_> = decoded.into_iter().zip(out).collect();
            out = self.end_guarded(branch, &pairs);
        }
        out
    }

    fn paged_format_channels(
        &mut self,
        words: &[V],
        bits: &[u32],
        numeric: Numeric,
        count: u32,
        d16: bool,
        swizzle: Option<V>,
        valid: V,
    ) -> Vec<V> {
        let integer = matches!(numeric, Numeric::Uint | Numeric::Sint);
        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(if integer { 1 } else { 1.0f32.to_bits() });
        let mut decoded = self.format_channels(
            words,
            bits,
            numeric,
            if swizzle.is_some() {
                bits.len() as u32
            } else {
                count
            },
        );
        if let Some(meta) = swizzle {
            let channel = |l: &mut Self, k| {
                let selector = l.page_field(meta, k * 3, 7);
                if let Some(sel) = l.const_u32(selector) {
                    return match sel {
                        1 => one,
                        4..=7 => decoded.get((sel - 4) as usize).copied().unwrap_or(zero),
                        _ => zero,
                    };
                }
                let c = l.cur;
                let mut x = zero;
                for (j, value) in std::iter::once((1, one)).chain(
                    decoded
                        .iter()
                        .copied()
                        .enumerate()
                        .map(|(j, v)| (j as u32 + 4, v)),
                ) {
                    let j = l.s.m.i32(j);
                    let use_channel = l.s.m.cmp(c, pred::EQ, selector, j);
                    x = l.s.m.select(c, use_channel, value, x);
                }
                x
            };
            decoded = (0..count).map(|k| channel(self, k)).collect();
        }
        let c = self.cur;
        decoded
            .into_iter()
            .map(|mut x| {
                x = self.s.m.select(c, valid, x, zero);
                if d16 {
                    if !integer {
                        let f = self.as_float(x);
                        x = self
                            .s
                            .op(c, "legacyF32ToF16", Attr::ReadNone, self.s.t.i32, 130, &[f]);
                    }
                    let mask = self.s.m.i32(0xffff);
                    x = self.s.m.bin(c, Bin::And, x, mask);
                }
                x
            })
            .collect()
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::super::Lowered;
    use super::super::tests::{S_ENDPGM, lower_compute, root};
    use crate::emit::host::{Dispatch, Host, Root, Stride, View};
    use crate::emit::{HostShader, with_shader_pages};
    use crate::native::{HwStage, ResourceType, RootType, UsedResource};

    fn mubuf(op: u32, data: u32, srsrc: u32, offset: u32, glc: bool) -> [u32; 2] {
        [
            0xe000_0000 | op << 18 | offset | (u32::from(glc) << 14),
            0x8000_0000 | (srsrc / 4) << 16 | data << 8,
        ]
    }

    fn program(paged: bool, dynamic_format: bool) -> HostShader {
        let mut words = Vec::new();
        let mut layout = Vec::new();
        let mut used = Vec::new();
        if paged {
            let mut r = root(RootType::Constants, 0, 0);
            r.sgprs = 8;
            layout.push(r);
        } else {
            for (reg, slot) in [(0u8, 0u8), (4, 1)] {
                layout.push(root(RootType::Table, 8 + slot, slot));
                words.extend([
                    0xbe8c_0300 | u32::from(8 + slot), // s_mov_b32 s12, input table
                    0xbe8d_0380,                       // s_mov_b32 s13, 0
                    0xf408_0006 | u32::from(reg) << 6, // s_load_dwordx4 s[reg:reg+3]
                    0xfa00_0000,
                ]);
                used.push(UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 8 + slot,
                    slot,
                });
            }
        }
        words.extend(mubuf(0x0e, 4, 0, 0, false)); // load dwordx4
        words.extend(mubuf(0x1e, 4, 4, 0, false)); // copy the result to output
        if dynamic_format && paged {
            words.extend(mubuf(0x03, 8, 0, 0, false)); // V# format
        } else {
            words.extend([0xe800_0000 | 56 << 19 | 3 << 16, 0x8000_0800]); // tbuffer R8G8B8A8 UNORM
        }
        words.extend(mubuf(0x1e, 8, 4, 16, false)); // typed result
        words.push(0x7e02_0283); // v1 = 3
        words.extend(mubuf(0x32, 1, 0, 4, true)); // atomic_add, return old value
        words.extend(mubuf(0x1c, 1, 4, 32, false));
        words.extend(mubuf(0x0c, 2, 0, 4, false)); // load the new value
        words.extend(mubuf(0x1c, 2, 4, 36, false));
        words.extend(mubuf(0x1d, 8, 0, 0, false)); // dwordx2 store across the page boundary
        words.push(S_ENDPGM);
        let lowered =
            with_shader_pages(paged, || lower_compute(&words, layout, used, false, false))
                .expect("lower the buffer program");
        test_shader(lowered, paged)
    }

    fn test_shader(lowered: Lowered, paged: bool) -> HostShader {
        let mut dxil = lowered.dxil;
        use crate::emit::validator::Validator;
        Validator::load(Validator::default_path().as_deref())
            .expect("load the DXIL validator")
            .validate(&mut dxil)
            .expect("validate the buffer program");
        HostShader {
            stage: HwStage::Cs,
            dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers: Vec::new(),
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            written_root_uavs: lowered.written_root_uavs,
            writes_guest_memory: lowered.writes_guest_memory,
            paged,
            root_indexed_views: Vec::new(),
            half_views: lowered.half_views,
        }
    }

    fn descriptor(address: u64, bytes: u32) -> [u32; 4] {
        [
            address as u32,
            (address >> 32) as u32,
            bytes,
            0x3100_0fac | (56 << 12),
        ]
    }

    #[test]
    fn warp_dynamic_typed_stores_match_legacy() {
        compare_dynamic_typed_stores(false);
    }

    #[test]
    fn warp_dynamic_d16_stores_match_legacy() {
        let previous = super::super::TEST_HALF_VIEWS.replace(Some(true));
        let result = std::panic::catch_unwind(|| compare_dynamic_typed_stores(true));
        super::super::TEST_HALF_VIEWS.set(previous);
        if let Err(failure) = result {
            std::panic::resume_unwind(failure);
        }
    }

    fn compare_dynamic_typed_stores(d16: bool) {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

        let _gpu = crate::emit::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let host = Host::new(true).expect("WARP with shader model 6.6");
        let inputs = if d16 { [
            [0; 4],
            [0x8000_0000, 0xbc00_3c00, 0, 0],
            [0x7c00_fc00, 0x7e35_7c01, 0, 0],
            [0xffff_8000, 0x0001_7fff, 0, 0],
            [0x00ff_01ff, 0xf3ff_03ff, 0, 0],
            [0x3c00_3800, 0xcc00_c000, 0, 0],
            [0x0102_0304, 0x0506_0708, 0, 0],
            [0x1000_2000, 0x3000_4000, 0, 0],
            [42; 4],
        ] } else { [
            [0; 4],
            [0x3f00_0000, 0xbf00_0000, 0x3f80_0000, 0xbf80_0000],
            [0x3b00_8080, 0xbb00_8080, 0x3f00_0080, 0xbf00_0080],
            [0x3f81_0000, 0x3f81_0001, 0x3f82_0000, 0x3f86_0000],
            [0x3800_0000, 0x3500_0000, 0x3eaa_aaab, 0x449a_5214],
            [0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x8000_0000],
            [1, 255, 0xffff, 0xffff_ffff],
            [1, 32767, 32768, 0x8000_0000],
            [42; 4], // out of bounds
        ] };
        let mut words = vec![0xbe89_0380, 0xf408_0004, 0xfa00_0000]; // s9 = 0, load s[0:3]
        for (i, input) in inputs.iter().enumerate() {
            words.extend([0x7e00_02ff, i as u32]); // v0 = index
            for (k, &value) in input.iter().enumerate() {
                words.extend([0x7e00_02ff | (k as u32 + 1) << 17, value]);
            }
            let mut store = mubuf(if d16 { 0x87 } else { 7 }, 1, 0, 0, false);
            store[0] |= 1 << 13; // idxen
            words.extend(store);
        }
        words.push(S_ENDPGM);
        let used = UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 8,
            slot: 0,
        };
        let make = |paged| {
            test_shader(with_shader_pages(paged, || {
                lower_compute(&words, vec![root(RootType::Table, 8, 0)], vec![used], false, false)
            }).unwrap(), paged)
        };
        let legacy = make(false);
        let paged = make(true);
        let (legacy_root, legacy_pso) = host.compute_pipeline(&legacy).unwrap();
        let (paged_root, paged_pso) = host.compute_pipeline(&paged).unwrap();
        const PAGE: usize = 0x1_0000 / 4;
        let mut table = vec![0; PAGE];
        table[1] = (1 << 27) | 2;
        table[2] = 1 << 27;
        table[3] = (1 << 27) | 1;

        let records = inputs.len() as u32 - 1;
        let mut mismatches = Vec::new();
        for &(dxgi, gfx10) in super::DXGI_TO_GFX10_BUFFER_FORMAT {
            let alias = match (d16, dxgi) {
                (false, _) => dxgi as i32,
                (true, 10 | 12 | 14) => 12,
                (true, 34 | 36 | 38) => 36,
                (true, 54 | 57 | 59) => 57,
                (true, 25 | 30 | 50 | 62) => dxgi as i32,
                (true, _) => continue,
            };
            let format = DXGI_FORMAT(alias);
            let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
            // SAFETY: the query points to the correctly sized output structure.
            unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(), size_of_val(&support) as u32) }.unwrap();
            if !support.Support1.contains(D3D12_FORMAT_SUPPORT1_BUFFER)
                || !support.Support2.contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
            {
                eprintln!("WARP has no typed buffer store support for DXGI {dxgi}");
                continue;
            }
            let (bits, _) = super::buffer_format(gfx10).unwrap();
            let width = bits.iter().sum::<u32>() / 8;
            let expected = host.dispatch(&legacy_root, &legacy_pso, &Dispatch {
                roots: vec![(0, Root::Constants(vec![0; legacy.user_data_dwords() as usize]))],
                views: &[View::TypedUav(format, records, width)],
                samplers: &[],
                groups: [1, 1, 1],
            }).unwrap();
            let mut section = vec![0; 3 * PAGE];
            let address = 0x1_fffc_u64;
            let start = 3 * PAGE - 1;
            let mut v = descriptor(address, records);
            v[1] |= width << 16;
            v[3] = 0x1100_0fac | u32::from(gfx10) << 12;
            section[PAGE + 4..PAGE + 8].copy_from_slice(&v);
            let mut constants = vec![0; paged.user_data_dwords() as usize];
            for u in &paged.user_data {
                if u.root == RootType::Other(crate::emit::USER_HEAP_ADDRESS) {
                    constants[u.index as usize] = 0x30000;
                }
            }
            let actual = host.dispatch(&paged_root, &paged_pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants)), (1, Root::Constants(vec![0]))],
                views: &[
                    View::Buffer { data: &[1], stride: Stride::Raw },
                    View::Buffer { data: &table, stride: Stride::Raw },
                    View::RawUavData(&section),
                ],
                samplers: &[],
                groups: [1, 1, 1],
            }).unwrap();
            let size = (records * width).div_ceil(4) as usize;
            let out: Vec<_> = actual[0][start..].iter().chain(&actual[0][..size]).take(size).copied().collect();
            if out != expected[0] {
                mismatches.push((dxgi, gfx10, out, expected[0].clone()));
            }
            assert_eq!(actual[0][size - 1], 0, "OOB write for DXGI {dxgi}");
        }
        assert!(mismatches.is_empty(), "typed-store differences (DXGI, GFX10, paged, legacy): {mismatches:x?}");
    }

    #[test]
    fn warp_vector_pages_match_legacy_and_drop_unmapped_dwords() {
        let _gpu = crate::emit::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let host = Host::new(true).expect("WARP with shader model 6.6");
        let input = [0xff00_ff00, 9, 0x1234_5678, 0x9abc_def0];
        let legacy = program(false, false);
        let (root, pipeline) = host.compute_pipeline(&legacy).expect("legacy pipeline");
        assert_eq!(legacy.root_srvs, []);
        let mut constants = vec![0; legacy.user_data_dwords().max(1) as usize];
        for u in &legacy.user_data {
            // The input and output are the first two host views.
            constants[u.index as usize] = u32::from(u.slot) * 32;
        }
        let baseline = host
            .dispatch(
                &root,
                &pipeline,
                &Dispatch {
                    roots: vec![(0, Root::Constants(constants))],
                    views: &[View::RawUavData(&input), View::RawUav(10)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("legacy dispatch");
        assert_eq!(
            baseline[1],
            [
                input[0],
                input[1],
                input[2],
                input[3],
                0,
                1.0f32.to_bits(),
                0,
                1.0f32.to_bits(),
                9,
                12
            ]
        );

        // Adjacent GPU pages in two sections, one at physical page 2 and
        // one at page 0. Keep page 1 of the first section unused.
        const WORDS: usize = 0x10000 / 4;
        const GIB: u64 = 0x1000;
        const LAST_WORD: u64 = (GIB << 30) + 0xfffc;
        let mut directory = vec![0; GIB as usize + 2];
        directory[GIB as usize] = 2;
        let mut table = vec![0; 2 * WORDS];
        table[WORDS] = (1 << 27) | 2;
        table[WORDS + 1] = 2 << 27;
        table[WORDS + 3] = 1 << 27;
        let mut section0 = vec![0; 3 * WORDS];
        section0[3 * WORDS - 1] = input[0];
        let mut section1 = vec![0; WORDS];
        section1[..3].copy_from_slice(&input[1..]);
        let dummy = [0u32];
        for (dynamic_format, mapped, populated) in [
            (false, true, true),
            (true, true, true),
            (false, false, true),
            (false, false, false),
        ] {
            table[WORDS + 1] = if mapped { 2 << 27 } else { 0 };
            let shader = program(true, dynamic_format);
            let (root, pipeline) = host.compute_pipeline(&shader).expect("paged pipeline");
            assert!(shader.root_srvs.is_empty() && shader.root_uavs.is_empty());
            let start = if populated {
                LAST_WORD
            } else {
                LAST_WORD + (1 << 30)
            };
            let mut constants = descriptor(start, 16).to_vec();
            constants.extend(descriptor((GIB << 30) + 0x3_0000, 40));
            let out = host
                .dispatch(
                    &root,
                    &pipeline,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(constants)),
                            (1, Root::Constants(vec![1])),
                        ],
                        views: &[
                            View::Buffer {
                                data: &dummy,
                                stride: Stride::Raw,
                            },
                            View::Buffer {
                                data: &directory,
                                stride: Stride::Raw,
                            },
                            View::Buffer {
                                data: &table,
                                stride: Stride::Raw,
                            },
                            View::RawUavData(&section0),
                            View::RawUavData(&section1),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .expect("paged dispatch");
            let mut expected = baseline[1].clone();
            if !mapped {
                expected[1..4].fill(0);
                expected[8..10].fill(0);
            }
            if !populated {
                expected.fill(0);
            }
            assert_eq!(
                out[0][..10],
                expected,
                "dynamic format {dynamic_format}, next page mapped {mapped}"
            );
            assert_eq!(
                out[0][3 * WORDS - 1],
                if populated { baseline[0][0] } else { input[0] }
            );
            assert_eq!(out[1][0], if mapped { baseline[0][1] } else { input[1] });
            assert_eq!(&out[1][1..3], &input[2..]);
        }
    }

    #[test]
    fn warp_vector_pages_check_index_stride_and_each_raw_component() {
        let _gpu = crate::emit::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let host = Host::new(true).expect("WARP with shader model 6.6");
        let mut r = root(RootType::Constants, 0, 0);
        r.sgprs = 8;
        let mut program = vec![0x7e02_0281]; // v1 = index 1
        let indexed = |offset| {
            let mut inst = mubuf(0x0d, 4, 0, offset, false);
            inst[0] |= 1 << 13;
            inst[1] |= 1;
            inst
        };
        program.extend(indexed(4));
        program.extend(mubuf(0x1d, 4, 4, 0, false));
        program.extend(indexed(12));
        program.extend(mubuf(0x1d, 4, 4, 8, false));
        program.push(0x7e02_0282); // v1 = index 2
        program.extend(indexed(4));
        program.extend(mubuf(0x1d, 4, 4, 16, false));
        program.push(S_ENDPGM);
        let lowered = with_shader_pages(true, || {
            lower_compute(&program, vec![r], vec![], false, false)
        })
        .unwrap();
        let shader = test_shader(lowered, true);
        let (root, pipeline) = host.compute_pipeline(&shader).unwrap();
        const WORDS: usize = 0x10000 / 4;
        let mut table = vec![0; WORDS];
        table[1] = 1 << 27;
        let mut section = vec![0; WORDS];
        section[..10].copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        for (mode, expected) in [
            (0, [5, 6, 7, 0, 0, 0]),
            (1, [5, 6, 7, 8, 0, 0]),
            (3, [5, 6, 7, 0, 0, 0]),
        ] {
            let extent = if mode == 3 { 32 } else { 2 };
            let mut v = descriptor(0x10000, extent);
            v[1] |= 16 << 16;
            v[3] = (v[3] & !(3 << 28)) | (mode << 28);
            let mut constants = v.to_vec();
            constants.extend(descriptor(0x10100, 24));
            let out = host
                .dispatch(
                    &root,
                    &pipeline,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(constants)),
                            (1, Root::Constants(vec![0])),
                        ],
                        views: &[
                            View::Buffer {
                                data: &[1],
                                stride: Stride::Raw,
                            },
                            View::Buffer {
                                data: &table,
                                stride: Stride::Raw,
                            },
                            View::RawUavData(&section),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap();
            assert_eq!(out[0][64..70], expected, "OOB_SELECT {mode}");
        }
    }

    #[test]
    fn warp_vector_pages_use_64_bit_atomic_when_supported() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_D3D12_OPTIONS11, D3D12_FEATURE_DATA_D3D12_OPTIONS11,
        };
        let _gpu = crate::emit::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let host = Host::new(true).expect("WARP with shader model 6.6");
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS11::default();
        // SAFETY: the feature query points to the correctly sized output structure.
        let supported = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS11,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok()
            && options
                .AtomicInt64OnDescriptorHeapResourceSupported
                .as_bool();
        let mut program = Vec::new();
        for (k, word) in descriptor(0x10000, 16).into_iter().enumerate() {
            program.extend([0xbe80_03ff | (k as u32) << 16, word]); // s_mov_b32 s[k], literal
        }
        program.extend([0x7e02_0281, 0x7e04_0280]); // v[1:2] = 1
        program.extend(mubuf(0x52, 1, 0, 0, true)); // atomic_add_x2
        program.extend(mubuf(0x1d, 1, 0, 8, false)); // store returned value
        program.push(S_ENDPGM);
        crate::emit::set_shader_pages_atomic64(supported);
        let lowered = with_shader_pages(true, || {
            lower_compute(&program, vec![], vec![], false, false)
        });
        crate::emit::set_shader_pages_atomic64(false);
        if !supported {
            assert!(
                matches!(lowered, Err(crate::ShaderError::Unsupported { what, .. }) if what.contains("64-bit atomic"))
            );
            eprintln!("WARP lacks 64-bit descriptor-heap atomics. Verified paged refusal.");
            return;
        }
        let shader = test_shader(lowered.unwrap(), true);
        let (root, pipeline) = host.compute_pipeline(&shader).unwrap();
        const WORDS: usize = 0x10000 / 4;
        let mut table = vec![0; WORDS];
        table[1] = 1 << 27;
        let mut section = vec![0; WORDS];
        section[0] = u32::MAX;
        let out = host
            .dispatch(
                &root,
                &pipeline,
                &Dispatch {
                    roots: vec![(1, Root::Constants(vec![0]))],
                    views: &[
                        View::Buffer {
                            data: &[1],
                            stride: Stride::Raw,
                        },
                        View::Buffer {
                            data: &table,
                            stride: Stride::Raw,
                        },
                        View::RawUavData(&section),
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap();
        assert_eq!(out[0][..4], [0, 1, u32::MAX, 0]);
    }
}
