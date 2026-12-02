//! End-to-end WARP tests for [`Lower::page_load_dwords`] and
//! [`Lower::page_store_dwords`] against a CPU model of the two-level page table.

use std::collections::{HashMap, HashSet};

use super::super::host::{Dispatch, Host, Root, Stride, View};
use super::super::{HostShader, validator};
use super::{Lower, Parts, Val};
use crate::emit::bitcode::{Attr, Bin, Term, V, pred};
use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

const PAGE_DWORDS: usize = 16_384;
const BLOCK_ENTRIES: usize = 16_384;
const DIR_ENTRIES: usize = 1 << 18;
const LIMIT_48: u64 = 1 << 48;
const THREADS_X: u32 = 64;
const REQ_DWORDS: usize = 8;

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 16) as u32
    }

    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

struct PageTableModel {
    dir: Vec<u32>,
    level2: Vec<u32>,
    /// `(slot, data)`: slot indices may be sparse (e.g. > 0, up to 30).
    sections: Vec<(u32, Vec<u32>)>,
    slot_to_sec: HashMap<u32, usize>,
    mapped_pages: Vec<u64>,
    populated_gibs: Vec<u32>,
}

impl PageTableModel {
    fn random(
        seed: u64,
        slot_page_counts: &[(u32, usize)],
        gibs: &[u32],
    ) -> Self {
        let mut rng = Rng(seed);
        let mut dir = vec![0u32; DIR_ENTRIES];
        let mut level2 = Vec::new();

        let mut sections = Vec::with_capacity(slot_page_counts.len());
        let mut slot_to_sec = HashMap::new();
        let mut phys_pages = Vec::new();

        for (idx, &(slot, page_count)) in slot_page_counts.iter().enumerate() {
            assert!(slot <= 30, "slot {slot} out of 5-bit range");
            let mut data = vec![0u32; page_count * PAGE_DWORDS];
            for w in &mut data {
                *w = rng.next_u32() | 1;
            }
            sections.push((slot, data));
            slot_to_sec.insert(slot, idx);
            for p in 0..page_count {
                phys_pages.push((slot, p as u32));
            }
        }

        // Shuffle physical pages so sections are scattered across virtual pages.
        for i in (1..phys_pages.len()).rev() {
            let j = rng.range(i + 1);
            phys_pages.swap(i, j);
        }

        // Allocate level-2 blocks in shuffled order for the chosen GiB windows.
        let mut block_order: Vec<usize> = (0..gibs.len()).collect();
        for i in (1..block_order.len()).rev() {
            let j = rng.range(i + 1);
            block_order.swap(i, j);
        }
        level2.resize(gibs.len() * BLOCK_ENTRIES, 0);
        for (&gib, &block_idx) in gibs.iter().zip(&block_order) {
            assert!((gib as usize) < DIR_ENTRIES);
            dir[gib as usize] = (block_idx + 1) as u32;
        }

        let mut used_vpages = HashSet::new();
        let mut mapped_pages = Vec::with_capacity(phys_pages.len());

        // Map pairs of adjacent virtual pages for some entries (including across a GiB boundary
        // when consecutive GiBs are present) to cover cross-page and cross-GiB boundaries,
        // while scattering the remaining pages randomly across GiBs and page indices.
        let mut pi = 0;
        if phys_pages.len() >= 2 && gibs.len() >= 2 {
            // Cross-GiB pair at the boundary of gibs[0] -> gibs[0] + 1 if present.
            if gibs[1] == gibs[0] + 1 {
                let va0 = (u64::from(gibs[0]) << 30) | (u64::from(16_383u32) << 16);
                let va1 = u64::from(gibs[1]) << 30;
                for va in [va0, va1] {
                    let (slot, page_idx) = phys_pages[pi];
                    pi += 1;
                    Self::map_page(&dir, &mut level2, va, slot, page_idx);
                    used_vpages.insert(va);
                    mapped_pages.push(va);
                }
            }
        }
        if pi + 1 < phys_pages.len() {
            // Adjacent 64 KiB pages within one GiB, pointing to scattered physical pages.
            let gib = gibs[rng.range(gibs.len())];
            let p_in_gib = 100 + rng.range(16_000) as u32;
            for delta in 0..2u32 {
                let va = (u64::from(gib) << 30) | (u64::from(p_in_gib + delta) << 16);
                if used_vpages.insert(va) {
                    let (slot, page_idx) = phys_pages[pi];
                    pi += 1;
                    Self::map_page(&dir, &mut level2, va, slot, page_idx);
                    mapped_pages.push(va);
                }
            }
        }
        // If max 48-bit GiB (262143) is populated, map its last page so boundary 1<<48 can be tested.
        if gibs.contains(&262_143) && pi < phys_pages.len() {
            let va = (262_143u64 << 30) | (16_383u64 << 16);
            if used_vpages.insert(va) {
                let (slot, page_idx) = phys_pages[pi];
                pi += 1;
                Self::map_page(&dir, &mut level2, va, slot, page_idx);
                mapped_pages.push(va);
            }
        }

        while pi < phys_pages.len() {
            let gib = gibs[rng.range(gibs.len())];
            let p_in_gib = rng.range(BLOCK_ENTRIES) as u32;
            let va = (u64::from(gib) << 30) | (u64::from(p_in_gib) << 16);
            if !used_vpages.insert(va) {
                continue;
            }
            let (slot, page_idx) = phys_pages[pi];
            pi += 1;
            Self::map_page(&dir, &mut level2, va, slot, page_idx);
            mapped_pages.push(va);
        }

        Self {
            dir,
            level2,
            sections,
            slot_to_sec,
            mapped_pages,
            populated_gibs: gibs.to_vec(),
        }
    }

    fn map_page(dir: &[u32], level2: &mut [u32], va: u64, slot: u32, page_idx: u32) {
        let gib = (va >> 30) as usize;
        let block = (dir[gib] - 1) as usize;
        let p_in_gib = ((va >> 16) & 0x3fff) as usize;
        level2[block * BLOCK_ENTRIES + p_in_gib] = ((slot + 1) << 27) | page_idx;
    }

    fn translate(&self, addr: u64) -> Option<(usize, usize)> {
        if addr >= LIMIT_48 {
            return None;
        }
        let gib = (addr >> 30) as usize;
        let d = *self.dir.get(gib)?;
        if d == 0 {
            return None;
        }
        let block = (d - 1) as usize;
        let page_in_gib = ((addr >> 16) & 0x3fff) as usize;
        let entry = self.level2[block * BLOCK_ENTRIES + page_in_gib];
        if entry == 0 {
            return None;
        }
        let slot = (entry >> 27) - 1;
        let page_index = (entry & 0x07ff_ffff) as usize;
        let sec_idx = *self.slot_to_sec.get(&slot)?;
        let byte_offset = (page_index << 16) | ((addr & 0xffff) as usize);
        Some((sec_idx, byte_offset))
    }

    fn cpu_load_dwords(&self, addr: u64, count: u32, guard: bool) -> Vec<u32> {
        (0..count)
            .map(|k| {
                if !guard {
                    return 0;
                }
                let a = addr.wrapping_add(u64::from(k) * 4);
                match self.translate(a) {
                    Some((sec_idx, byte_off)) => self.sections[sec_idx].1[byte_off / 4],
                    None => 0,
                }
            })
            .collect()
    }

    fn cpu_store_dwords(&mut self, addr: u64, values: &[u32], guard: bool) {
        if !guard {
            return;
        }
        for (k, &val) in values.iter().enumerate() {
            let a = addr.wrapping_add(k as u64 * 4);
            if let Some((sec_idx, byte_off)) = self.translate(a) {
                self.sections[sec_idx].1[byte_off / 4] = val;
            }
        }
    }

    fn max_slot(&self) -> u32 {
        self.sections.iter().map(|&(s, _)| s).max().unwrap_or(0)
    }

    fn build_views<'a>(
        &'a self,
        requests: &'a [u32],
        out_dwords: u32,
        pages_base: usize,
        dummy_slots: &'a [u32],
    ) -> Vec<View<'a>> {
        assert!(pages_base >= 2);
        let mut views = Vec::new();
        views.push(View::Buffer {
            data: requests,
            stride: Stride::Raw,
        });
        views.push(View::RawUav(out_dwords));
        while views.len() < pages_base {
            views.push(View::Buffer {
                data: dummy_slots,
                stride: Stride::Raw,
            });
        }
        views.push(View::Buffer {
            data: &self.dir,
            stride: Stride::Raw,
        });
        views.push(View::Buffer {
            data: &self.level2,
            stride: Stride::Raw,
        });
        for slot in 0..=self.max_slot() {
            if let Some(&sec_idx) = self.slot_to_sec.get(&slot) {
                views.push(View::RawUavData(&self.sections[sec_idx].1));
            } else {
                views.push(View::RawUav(1));
            }
        }
        views
    }
}

#[derive(Clone, Copy)]
enum TestOp {
    Load(u32),
    WaveLoad(u32),
    Store(u32),
    StoreThenLoad(u32),
}

fn raw_load_i32(l: &mut Lower<'_>, h: V, byte: V) -> V {
    let u = l.s.m.undef(l.s.t.i32);
    let mask = l.s.m.i8(1);
    let align = l.s.m.i32(4);
    let r = l.s.op(
        l.cur,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        l.s.t.res_ret,
        139,
        &[h, byte, u, mask, align],
    );
    let x = l.s.m.extract(l.cur, r, 0);
    l.as_int(x)
}

fn raw_store_i32(l: &mut Lower<'_>, h: V, byte: V, val: V) {
    let u = l.s.m.undef(l.s.t.i32);
    let mask = l.s.m.i8(1);
    let align = l.s.m.i32(4);
    l.s.op(
        l.cur,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        l.s.t.void,
        140,
        &[h, byte, u, val, u, u, u, mask, align],
    );
}

fn build_test_shader(op: TestOp, use_guard: bool) -> HostShader {
    let s_endpgm = 0xBF81_0000u32;
    let code = s_endpgm.to_le_bytes().to_vec();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [THREADS_X, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    };
    let bad = HashMap::new();
    let mut l = Lower::new(&parts, &bad, false);

    let Val::I32(group) = l.compute_id("groupId.i32", 94, 0) else {
        unreachable!()
    };
    let Val::I32(thread) = l.thread_id(0) else {
        unreachable!()
    };
    let k_threads = l.s.m.i32(THREADS_X);
    let base_tid = l.s.m.bin(l.cur, Bin::Mul, group, k_threads);
    let tid = l.s.m.bin(l.cur, Bin::Add, base_tid, thread);

    let req_idx = l.s.m.i32(0);
    let req_h = l.s.direct_heap_handle(l.cur, req_idx, false, false, (11, 0));
    let out_idx = l.s.m.i32(1);
    let out_h = l.s.direct_heap_handle(l.cur, out_idx, false, false, (11 | super::uav_bits(true, false), 0));

    let k_req_stride = l.s.m.i32((REQ_DWORDS * 4) as u32);
    let req_base = l.s.m.bin(l.cur, Bin::Mul, tid, k_req_stride);

    let off0 = req_base;
    let k4 = l.s.m.i32(4);
    let off1 = l.s.m.bin(l.cur, Bin::Add, req_base, k4);
    let k8 = l.s.m.i32(8);
    let off2 = l.s.m.bin(l.cur, Bin::Add, req_base, k8);

    let addr_lo = raw_load_i32(&mut l, req_h, off0);
    let addr_hi = raw_load_i32(&mut l, req_h, off1);
    let guard_word = raw_load_i32(&mut l, req_h, off2);

    let addr = l.join64(addr_lo, addr_hi);
    let zero = l.s.m.i32(0);
    let guard = if use_guard {
        Some(l.s.m.cmp(l.cur, pred::NE, guard_word, zero))
    } else {
        None
    };

    let load_vals = |l: &mut Lower<'_>, count: u32| -> Vec<V> {
        (0..count)
            .map(|k| {
                let off = l.s.m.i32(16 + k * 4);
                let byte = l.s.m.bin(l.cur, Bin::Add, req_base, off);
                raw_load_i32(l, req_h, byte)
            })
            .collect()
    };

    let write_out = |l: &mut Lower<'_>, vals: &[V]| {
        let k16 = l.s.m.i32(16);
        let out_base = l.s.m.bin(l.cur, Bin::Mul, tid, k16);
        for (k, &v) in vals.iter().enumerate() {
            let off = l.s.m.i32((k * 4) as u32);
            let byte = l.s.m.bin(l.cur, Bin::Add, out_base, off);
            raw_store_i32(l, out_h, byte, v);
        }
    };

    match op {
        TestOp::Load(count) | TestOp::WaveLoad(count) => {
            let wave = matches!(op, TestOp::WaveLoad(_));
            let loaded = l.page_load_dwords(addr, count, guard, wave);
            write_out(&mut l, &loaded);
        }
        TestOp::Store(count) => {
            let vals = load_vals(&mut l, count);
            l.page_store_dwords(addr, &vals, guard);
        }
        TestOp::StoreThenLoad(count) => {
            let vals = load_vals(&mut l, count);
            l.page_store_dwords(addr, &vals, guard);
            let loaded = l.page_load_dwords(addr, count, guard, false);
            write_out(&mut l, &loaded);
        }
    }

    l.s.m.terminate(l.cur, Term::Ret);
    let writes_guest_memory = l.s.writes_guest_memory;
    let mut dxil = l.s.finish();
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut dxil).expect("DXIL validation failed");
    }
    HostShader {
        stage: HwStage::Cs,
        dxil,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        written_root_uavs: Vec::new(),
        writes_guest_memory,
        paged: true,
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
    }
}

fn generate_addresses(
    pt: &PageTableModel,
    rng: &mut Rng,
    count: usize,
    total_threads: usize,
    allow_alias: bool,
    use_guard: bool,
) -> Vec<(u64, bool)> {
    let mut out = Vec::with_capacity(total_threads);
    let mut used_phys = HashSet::new();

    let mut try_push = |out: &mut Vec<(u64, bool)>, addr: u64, guard: bool| -> bool {
        let effective_guard = !use_guard || guard;
        if !allow_alias && effective_guard {
            let mut targets = Vec::with_capacity(count);
            for k in 0..count {
                let a = addr.wrapping_add((k * 4) as u64);
                if let Some((sec, off)) = pt.translate(a) {
                    if !used_phys.insert((sec, off)) {
                        for prev in targets {
                            used_phys.remove(&prev);
                        }
                        return false;
                    }
                    targets.push((sec, off));
                }
            }
        }
        out.push((addr, guard));
        true
    };

    // Deterministic edge cases first:
    let mut edge_cases: Vec<(u64, bool)> = Vec::new();
    if let Some(&va) = pt.mapped_pages.first() {
        // Last dword of a 64 KiB page (and page boundary crossing when count > 1).
        edge_cases.push((va + 0xFFFC, true));
        edge_cases.push((va + 0xFFF8, true));
        edge_cases.push((va + 0xFFF4, true));
        edge_cases.push((va, true));
        // Guarded-off access pointing directly at a mapped page!
        edge_cases.push((va + 0x0100, false));
        edge_cases.push((va + 0xFFFC, false));
    }
    // Cross-GiB boundary if gibs[0] + 1 == gibs[1].
    if pt.populated_gibs.len() >= 2 && pt.populated_gibs[1] == pt.populated_gibs[0] + 1 {
        let boundary = (u64::from(pt.populated_gibs[0]) << 30) | 0x3FFF_FFFC;
        edge_cases.push((boundary, true));
        edge_cases.push((boundary - 4, true));
    }
    // Unmapped page inside each populated GiB window.
    for &gib in &pt.populated_gibs {
        for probe in 0..100u32 {
            let va = (u64::from(gib) << 30) | (u64::from(probe) << 16);
            if pt.translate(va).is_none() {
                edge_cases.push((va + 0xFFFC, true));
                edge_cases.push((va + 0x1234, true));
                break;
            }
        }
    }
    // Unpopulated GiB window.
    for probe_gib in [2u32, 777, 131_071, 262_142] {
        if pt.dir[probe_gib as usize] == 0 {
            edge_cases.push(((u64::from(probe_gib) << 30) | 0xFFFC, true));
            edge_cases.push(((u64::from(probe_gib) << 30) | 0x0040, true));
            break;
        }
    }
    // At and above 2^48 limit (and crossing 2^48 from the last mapped page if present).
    edge_cases.push((LIMIT_48, true));
    edge_cases.push((LIMIT_48 + 0x1_0000, true));
    edge_cases.push((u64::MAX - 15, true));
    let last_48_page = (262_143u64 << 30) | (16_383u64 << 16);
    if pt.translate(last_48_page).is_some() {
        edge_cases.push((last_48_page + 0xFFFC, true));
    }

    for (addr, guard) in edge_cases {
        if out.len() >= total_threads {
            break;
        }
        let _ = try_push(&mut out, addr, guard);
    }

    // Fill the remainder with random addresses across mapped pages, unmapped pages,
    // different GiB windows, page ends, and >= 2^48.
    let mut attempts = 0;
    while out.len() < total_threads {
        attempts += 1;
        assert!(attempts < total_threads * 50, "could not find enough disjoint addresses");
        let guard = rng.range(5) != 0; // ~80% true, ~20% false
        let addr = match rng.range(10) {
            // 0..=4: random mapped page, random dword offset
            0..=4 => {
                let va = pt.mapped_pages[rng.range(pt.mapped_pages.len())];
                let dword_off = rng.range(PAGE_DWORDS) as u64 * 4;
                va + dword_off
            }
            // 5..=6: last 1..4 dwords of a random mapped 64 KiB page (tests boundary & crossing)
            5..=6 => {
                let va = pt.mapped_pages[rng.range(pt.mapped_pages.len())];
                let tail = [0xFFF0u64, 0xFFF4, 0xFFF8, 0xFFFC][rng.range(4)];
                va + tail
            }
            // 7: random page in a populated GiB (mostly unmapped)
            7 => {
                let gib = pt.populated_gibs[rng.range(pt.populated_gibs.len())];
                let p = rng.range(BLOCK_ENTRIES) as u64;
                let off = rng.range(PAGE_DWORDS) as u64 * 4;
                (u64::from(gib) << 30) | (p << 16) | off
            }
            // 8: random unpopulated GiB
            8 => {
                let gib = rng.range(DIR_ENTRIES) as u64;
                let p = rng.range(BLOCK_ENTRIES) as u64;
                let off = rng.range(PAGE_DWORDS) as u64 * 4;
                (gib << 30) | (p << 16) | off
            }
            // 9: >= 1 << 48
            _ => (1u64 << 48) + ((rng.next_u64() & 0xFFFF_FFFF_FFFF) & !3u64),
        };
        let _ = try_push(&mut out, addr, guard);
    }
    out
}

fn pack_requests(
    addrs: &[(u64, bool)],
    rng: &mut Rng,
) -> (Vec<u32>, Vec<[u32; 4]>) {
    let mut requests = Vec::with_capacity(addrs.len() * REQ_DWORDS);
    let mut values = Vec::with_capacity(addrs.len());
    for &(addr, guard) in addrs {
        let vals = [rng.next_u32(), rng.next_u32(), rng.next_u32(), rng.next_u32()];
        requests.extend_from_slice(&[
            addr as u32,
            (addr >> 32) as u32,
            u32::from(guard),
            0,
            vals[0],
            vals[1],
            vals[2],
            vals[3],
        ]);
        values.push(vals);
    }
    (requests, values)
}

fn run_warp(
    host: &Host,
    shader: &HostShader,
    pt: &PageTableModel,
    requests: &[u32],
    pages_base: u32,
    groups: u32,
) -> Vec<Vec<u32>> {
    let (root, pso) = host.compute_pipeline(shader).unwrap();
    let dummy = [0u32; 4];
    let views = pt.build_views(
        requests,
        groups * THREADS_X * 4,
        pages_base as usize,
        &dummy,
    );
    host.dispatch(
        &root,
        &pso,
        &Dispatch {
            roots: vec![(0, Root::Constants(vec![0])), (1, Root::Constants(vec![pages_base]))],
            views: &views,
            samplers: &[],
            groups: [groups, 1, 1],
        },
    )
    .unwrap()
}

fn verify_sections(pt: &PageTableModel, outputs: &[Vec<u32>], label: &str) {
    // outputs[0] is our output RawUav; outputs[1..] correspond to slots 0..=max_slot().
    let max_slot = pt.max_slot();
    assert_eq!(outputs.len(), 1 + (max_slot as usize + 1));
    for slot in 0..=max_slot {
        if let Some(&sec_idx) = pt.slot_to_sec.get(&slot) {
            let gpu_sec = &outputs[1 + slot as usize];
            let cpu_sec = &pt.sections[sec_idx].1;
            assert_eq!(gpu_sec.len(), cpu_sec.len(), "{label}: section slot {slot} length");
            for (dw, (&g, &c)) in gpu_sec.iter().zip(cpu_sec.iter()).enumerate() {
                if g != c {
                    panic!(
                        "{label}: section slot {slot} dword {dw:#x} (byte {:#x}) mismatch: gpu={g:#010x} cpu={c:#010x}",
                        dw * 4
                    );
                }
            }
        }
    }
}

#[test]
fn random_page_loads_match_cpu_model() {
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = Host::new(true).expect("WARP adapter is required");
    let groups = 4u32;
    let total_threads = (groups * THREADS_X) as usize;

    let configs: &[(u64, u32, &[(u32, usize)], &[u32])] = &[
        // 2 small scattered sections at slots 0 and 1, consecutive + distant GiB windows
        (0x1111_2222_3333_4444, 2, &[(0, 4), (1, 5)], &[0, 1, 500, 262_143]),
        // 3 small scattered sections at slots 0, 1, 2 with higher pages_base
        (0x9E37_79B9_7F4A_7C15, 5, &[(0, 3), (1, 4), (2, 3)], &[3, 4, 4096, 100_000]),
        // Sparse slots strictly above 0 (slots 1, 4, 30)
        (0xDEAD_BEEF_CAFE_BABE, 3, &[(1, 3), (4, 3), (30, 3)], &[0, 1, 2048, 262_143]),
    ];

    for count in 1..=4u32 {
        for use_guard in [false, true] {
            let shader = build_test_shader(TestOp::Load(count), use_guard);
            for (cfg_idx, &(seed, pages_base, slots, gibs)) in configs.iter().enumerate() {
                let pt = PageTableModel::random(seed ^ u64::from(count), slots, gibs);
                let mut rng = Rng(seed.wrapping_add(u64::from(count) * 17 + u64::from(use_guard)));
                let addrs =
                    generate_addresses(&pt, &mut rng, count as usize, total_threads, true, use_guard);
                let (requests, _) = pack_requests(&addrs, &mut rng);
                let outputs = run_warp(&host, &shader, &pt, &requests, pages_base, groups);
                let gpu_out = &outputs[0];

                for (t, &(addr, guard)) in addrs.iter().enumerate() {
                    let effective_guard = !use_guard || guard;
                    let expected = pt.cpu_load_dwords(addr, count, effective_guard);
                    for k in 0..count as usize {
                        let got = gpu_out[t * 4 + k];
                        if got != expected[k] {
                            panic!(
                                "load mismatch cfg={cfg_idx} count={count} use_guard={use_guard} thread={t} addr={addr:#014x} guard={guard} dword={k}: gpu={got:#010x} cpu={:#010x}",
                                expected[k]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn wave_page_lookup_preserves_guards_and_different_pages() {
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = Host::new(true).expect("WARP adapter is required");
    let pt = PageTableModel::random(17, &[(0, 4), (1, 5)], &[0, 1, 262_143]);
    let first = pt.mapped_pages[0] + 0xfffc;
    let other = pt.mapped_pages[1];
    let addrs: Vec<_> = (0..2 * THREADS_X)
        .map(|lane| match lane % 8 {
            0 => (first, false),
            1 if lane >= THREADS_X => (other, true),
            2 if lane >= THREADS_X => (1 << 48, true),
            _ => (first, true),
        })
        .collect();
    let (requests, _) = pack_requests(&addrs, &mut Rng(19));
    let shader = build_test_shader(TestOp::WaveLoad(4), true);
    let outputs = run_warp(&host, &shader, &pt, &requests, 4, 2);
    for (row, &(addr, guard)) in outputs[0].chunks_exact(4).zip(&addrs) {
        assert_eq!(row, pt.cpu_load_dwords(addr, 4, guard));
    }
}

#[test]
fn random_page_stores_match_cpu_model() {
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = Host::new(true).expect("WARP adapter is required");
    let groups = 4u32;
    let total_threads = (groups * THREADS_X) as usize;

    let configs: &[(u64, u32, &[(u32, usize)], &[u32])] = &[
        (0x243F_6A88_85A3_08D3, 2, &[(0, 4), (1, 5)], &[0, 1, 777, 262_143]),
        (0x1319_8A2E_0370_7344, 6, &[(0, 3), (1, 4), (2, 4)], &[12, 13, 8192, 200_000]),
        (0xA409_3822_299F_31D0, 3, &[(2, 4), (7, 3), (30, 3)], &[0, 1, 65_535, 262_143]),
    ];

    for count in 1..=4u32 {
        for use_guard in [false, true] {
            let shader = build_test_shader(TestOp::Store(count), use_guard);
            for (cfg_idx, &(seed, pages_base, slots, gibs)) in configs.iter().enumerate() {
                let mut pt = PageTableModel::random(seed ^ (u64::from(count) << 8), slots, gibs);
                let mut rng = Rng(seed.wrapping_add(u64::from(count) * 31 + u64::from(use_guard)));
                let addrs = generate_addresses(
                    &pt,
                    &mut rng,
                    count as usize,
                    total_threads,
                    false,
                    use_guard,
                );
                let (requests, vals) = pack_requests(&addrs, &mut rng);
                let outputs = run_warp(&host, &shader, &pt, &requests, pages_base, groups);

                for (&(addr, guard), val) in addrs.iter().zip(&vals) {
                    let effective_guard = !use_guard || guard;
                    pt.cpu_store_dwords(addr, &val[..count as usize], effective_guard);
                }
                verify_sections(
                    &pt,
                    &outputs,
                    &format!("store cfg={cfg_idx} count={count} use_guard={use_guard}"),
                );
            }
        }
    }
}

#[test]
fn store_then_load_round_trip_matches_cpu_model() {
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let host = Host::new(true).expect("WARP adapter is required");
    let groups = 4u32;
    let total_threads = (groups * THREADS_X) as usize;

    for count in [1u32, 4] {
        for use_guard in [false, true] {
            let shader = build_test_shader(TestOp::StoreThenLoad(count), use_guard);
            let mut pt = PageTableModel::random(
                0x517C_C1B7_2722_0A95 ^ u64::from(count),
                &[(0, 4), (2, 4), (5, 4)],
                &[0, 1, 50_000, 262_143],
            );
            let mut rng = Rng(0x7654_3210_FEDC_BA98 + u64::from(count) + u64::from(use_guard));
            let addrs =
                generate_addresses(&pt, &mut rng, count as usize, total_threads, false, use_guard);
            let (requests, vals) = pack_requests(&addrs, &mut rng);
            let outputs = run_warp(&host, &shader, &pt, &requests, 4, groups);
            let gpu_out = &outputs[0];

            for (t, (&(addr, guard), val)) in addrs.iter().zip(&vals).enumerate() {
                let effective_guard = !use_guard || guard;
                pt.cpu_store_dwords(addr, &val[..count as usize], effective_guard);
                let expected = pt.cpu_load_dwords(addr, count, effective_guard);
                for k in 0..count as usize {
                    let got = gpu_out[t * 4 + k];
                    assert_eq!(
                        got, expected[k],
                        "round-trip mismatch count={count} use_guard={use_guard} thread={t} addr={addr:#014x} dword={k}"
                    );
                }
            }
            verify_sections(&pt, &outputs, &format!("round-trip count={count} use_guard={use_guard}"));
        }
    }
}
