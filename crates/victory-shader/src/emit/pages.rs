//! Accesses to the title's shared physical pages.

use super::{Attr, Bin, Cast, Lower, V, flags, pred, uav_bits};

impl Lower<'_> {
    /// Looks up a page and retains the most recent directory entry in this
    /// program block. Lanes that skip the lookup retain their previous entry.
    fn page_lookup(&mut self, page: V, guard: Option<V>, wave: bool) -> V {
        self.s.flags |= flags::INT64;
        let zero = self.s.m.i32(0);
        let invalid = self.s.m.i32(u32::MAX);
        let old = self.page_directory;
        let i64t = self.s.m.int(64);
        let limit = self.s.m.int_const(i64t, 1 << 32);
        let inside = self.s.m.cmp(self.cur, pred::IULT, page, limit);
        let active = self.page_and_guard(inside, guard);
        let active = self.begin_guarded(Some(active));

        let page = self.s.m.cast(self.cur, Cast::Trunc, page, self.s.t.i32);
        let k14 = self.s.m.i32(14);
        let gib = self.s.m.bin(self.cur, Bin::LShr, page, k14);
        let (dir, entry) = if wave {
            // SGPR-derived addresses normally agree. A host wave may still
            // contain lanes from different console paths, and helper pixels
            // cannot broadcast. Such lanes look up their own pages.
            self.s.flags |= flags::WAVE_OPS;
            let first_page = self.page_broadcast(page);
            let shares = self.s.m.cmp(self.cur, pred::EQ, page, first_page);
            let first = self.s.op(
                self.cur,
                "waveIsFirstLane",
                Attr::NoUnwind,
                self.s.t.i1,
                110,
                &[],
            );
            let shares = if self.s.pixel {
                let helper = self.s.op(
                    self.cur,
                    "isHelperLane.i1",
                    Attr::ReadOnly,
                    self.s.t.i1,
                    221,
                    &[],
                );
                let off = self.s.m.bool(false);
                self.s.m.select(self.cur, helper, off, shares)
            } else {
                shares
            };
            let on = self.s.m.bool(true);
            let own = self.s.m.select(self.cur, shares, first, on);
            let elected = self.begin_guarded(Some(own));
            let (dir, entry) = self.page_table_words(page, gib, old);
            let words = self.end_guarded(elected, &[(dir, zero), (entry, zero)]);
            let dir = self.page_broadcast(words[0]);
            let entry = self.page_broadcast(words[1]);
            (
                self.s.m.select(self.cur, shares, dir, words[0]),
                self.s.m.select(self.cur, shares, entry, words[1]),
            )
        } else {
            self.page_table_words(page, gib, old)
        };
        let (old_gib, old_dir) = old.unwrap_or((invalid, zero));
        let words = self.end_guarded(active, &[(gib, old_gib), (dir, old_dir), (entry, zero)]);
        self.page_directory = Some((words[0], words[1]));
        words[2]
    }

    fn page_table_words(&mut self, page: V, gib: V, old: Option<(V, V)>) -> (V, V) {
        let (_, directory, entries) = self.s.page_tables();
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(1);
        let k2 = self.s.m.i32(2);
        let k16 = self.s.m.i32(16);
        let miss = old.map(|(key, _)| self.s.m.cmp(c, pred::NE, gib, key));
        let reload = self.begin_guarded(miss);
        let dir_byte = self.s.m.bin(self.cur, Bin::Shl, gib, k2);
        let dir = self.page_raw_load(directory, dir_byte);
        let dir = self.end_guarded(reload, &[(dir, old.map_or(zero, |(_, dir)| dir))])[0];

        let populated = self.s.m.cmp(self.cur, pred::NE, dir, zero);
        let populated = self.begin_guarded(Some(populated));
        let c = self.cur;
        let entries_mask = self.s.m.i32(0x3fff);
        let in_gib = self.s.m.bin(c, Bin::And, page, entries_mask);
        let in_gib = self.s.m.bin(c, Bin::Shl, in_gib, k2);
        let block = self.s.m.bin(c, Bin::Sub, dir, one);
        let block = self.s.m.bin(c, Bin::Shl, block, k16);
        let entry_byte = self.s.m.bin(c, Bin::Or, block, in_gib);
        let entry = self.page_raw_load(entries, entry_byte);
        (dir, self.end_guarded(populated, &[(entry, zero)])[0])
    }

    fn page_broadcast(&mut self, x: V) -> V {
        self.s.op(
            self.cur,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            118,
            &[x],
        )
    }

    fn page_and_guard(&mut self, cond: V, guard: Option<V>) -> V {
        guard.map_or(cond, |guard| self.s.m.bin(self.cur, Bin::And, cond, guard))
    }

    fn page_number(&mut self, addr: V) -> V {
        let i64t = self.s.m.int(64);
        let k16 = self.s.m.int_const(i64t, 16);
        self.s.m.bin(self.cur, Bin::LShr, addr, k16)
    }

    /// The word addresses are in order and span less than 64 KiB, so they
    /// occupy at most the pages of the first and last dwords.
    pub(super) fn page_entries(&mut self, words: &[(V, Option<V>)], wave: bool) -> Vec<V> {
        let Some(&(first, guard)) = words.first() else {
            return Vec::new();
        };
        let first_page = self.page_number(first);
        if words.len() == 1 {
            return vec![self.page_lookup(first_page, guard, wave)];
        }
        let last = words.last().expect("nonempty span").0;
        let last_page = self.page_number(last);
        let c = self.cur;
        let crosses = self.s.m.cmp(c, pred::NE, first_page, last_page);
        let mut second: Vec<_> = words[1..words.len() - 1]
            .iter()
            .map(|&(addr, _)| {
                let page = self.page_number(addr);
                self.s.m.cmp(c, pred::NE, first_page, page)
            })
            .collect();
        second.push(crosses);

        let (first_guard, last_guard) = if words.iter().all(|&(_, g)| g == guard) {
            (guard, self.page_and_guard(crosses, guard))
        } else {
            let on = self.s.m.bool(true);
            let off = self.s.m.bool(false);
            let mut first_guard = guard.unwrap_or(on);
            let mut last_guard = off;
            for (&(_, guard), &on_second) in words[1..].iter().zip(&second) {
                let guard = guard.unwrap_or(on);
                let here = self.s.m.select(c, on_second, off, guard);
                let there = self.s.m.bin(c, Bin::And, on_second, guard);
                first_guard = self.s.m.bin(c, Bin::Or, first_guard, here);
                last_guard = self.s.m.bin(c, Bin::Or, last_guard, there);
            }
            (Some(first_guard), last_guard)
        };
        let first_entry = self.page_lookup(first_page, first_guard, wave);
        let last_entry = self.page_lookup(last_page, Some(last_guard), wave);
        let c = self.cur;
        let mut entries = vec![first_entry];
        entries.extend(
            second
                .into_iter()
                .map(|there| self.s.m.select(c, there, last_entry, first_entry)),
        );
        entries
    }

    pub(super) fn page_access(
        &mut self,
        addr: V,
        guard: Option<V>,
        wave: bool,
        skipped: Option<V>,
        operation: impl FnOnce(&mut Self, V, V) -> Option<V>,
    ) -> Option<V> {
        let page = self.page_number(addr);
        let entry = self.page_lookup(page, guard, wave);
        self.page_access_entry(addr, guard, entry, skipped, operation)
    }

    pub(super) fn page_access_entry(
        &mut self,
        addr: V,
        guard: Option<V>,
        entry: V,
        skipped: Option<V>,
        operation: impl FnOnce(&mut Self, V, V) -> Option<V>,
    ) -> Option<V> {
        let (base, _, _) = self.s.page_tables();
        let zero = self.s.m.i32(0);
        let mapped = self.s.m.cmp(self.cur, pred::NE, entry, zero);
        let mapped = self.page_and_guard(mapped, guard);
        let active = self.begin_guarded(Some(mapped));

        let c = self.cur;
        let lo = self.s.m.cast(c, Cast::Trunc, addr, self.s.t.i32);
        let k16 = self.s.m.i32(16);
        let k27 = self.s.m.i32(27);
        let one = self.s.m.i32(1);
        let slot_plus_one = self.s.m.bin(c, Bin::LShr, entry, k27);
        let first = self.s.m.bin(c, Bin::Add, base, one);
        let slot = self.s.m.bin(c, Bin::Add, first, slot_plus_one);
        let page_mask = self.s.m.i32(0x07ff_ffff);
        let page = self.s.m.bin(c, Bin::And, entry, page_mask);
        let page = self.s.m.bin(c, Bin::Shl, page, k16);
        let byte_mask = self.s.m.i32(0xffff);
        let byte = self.s.m.bin(c, Bin::And, lo, byte_mask);
        let byte = self.s.m.bin(c, Bin::Or, page, byte);
        let handle =
            self.s
                .direct_heap_handle(c, slot, false, true, (11 | uav_bits(true, true), 0));
        let pair = operation(self, handle, byte).zip(skipped);
        self.end_guarded(active, pair.as_slice()).first().copied()
    }

    fn page_raw_load(&mut self, h: V, byte: V) -> V {
        let u = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let ret = self
            .s
            .m
            .named_struct("dx.types.ResRet.i32", vec![self.s.t.i32; 5]);
        let r = self.s.op(
            self.cur,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ret,
            139,
            &[h, byte, u, mask, align],
        );
        self.s.m.extract(self.cur, r, 0)
    }

    pub(super) fn page_add(&mut self, addr: V, bytes: i64) -> V {
        if bytes == 0 {
            return addr;
        }
        let ty = self.s.m.int(64);
        let bytes = self.s.m.int_const(ty, bytes);
        self.s.m.bin(self.cur, Bin::Add, addr, bytes)
    }

    /// Loads dwords from an aligned i64 title byte address.
    pub(super) fn page_load_dwords(
        &mut self,
        addr: V,
        count: u32,
        guard: Option<V>,
        wave: bool,
    ) -> Vec<V> {
        let words: Vec<_> = (0..count)
            .map(|k| (self.page_add(addr, i64::from(k) * 4), guard))
            .collect();
        self.page_read_words(&words, wave)
    }

    /// Stores dwords to an aligned i64 title byte address.
    #[cfg(test)]
    pub(super) fn page_store_dwords(&mut self, addr: V, values: &[V], guard: Option<V>) {
        let words: Vec<_> = (0..values.len())
            .map(|k| (self.page_add(addr, k as i64 * 4), guard))
            .collect();
        self.page_write_words(&words, values, false);
    }

    pub(super) fn page_read_words(&mut self, words: &[(V, Option<V>)], wave: bool) -> Vec<V> {
        let entries = self.page_entries(words, wave);
        let zero = self.s.m.i32(0);
        words
            .iter()
            .zip(entries)
            .map(|(&(addr, guard), entry)| {
                self.page_access_entry(addr, guard, entry, Some(zero), |l, h, byte| {
                    Some(l.page_raw_load(h, byte))
                })
                .expect("a page load result")
            })
            .collect()
    }

    pub(super) fn page_write_words(&mut self, words: &[(V, Option<V>)], values: &[V], wave: bool) {
        let entries = self.page_entries(words, wave);
        for ((&(addr, guard), entry), &x) in words.iter().zip(entries).zip(values) {
            self.page_access_entry(addr, guard, entry, None, |l, h, byte| {
                let u = l.s.m.undef(l.s.t.i32);
                let mask = l.s.m.i8(1);
                let align = l.s.m.i32(4);
                l.s.op(
                    l.cur,
                    "rawBufferStore.i32",
                    Attr::NoUnwind,
                    l.s.t.void,
                    140,
                    &[h, byte, u, x, u, u, u, mask, align],
                );
                l.s.writes_guest_memory = true;
                None
            });
        }
    }
}
