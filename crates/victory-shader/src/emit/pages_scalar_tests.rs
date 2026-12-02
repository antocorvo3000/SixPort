//! Shader page tables, scalar memory, on WARP: programs whose scalar loads
//! read constants and buffer descriptors run once as before (host views
//! over the bytes) and once through a synthetic two-level page table whose
//! 64 KiB pages lie scattered over two sections, and give the same results.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::{HostShader, USER_HEAP_ADDRESS, USER_ROOT_ADDRESS, USER_TITLE_TABLE_OFFSET, lower, validator, with_shader_pages};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const WAIT_SCALAR: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)
/// SMEM `soffset` operand for none.
const NONE: u8 = 125;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov(sdst: u8, src0: u8) -> u32 {
    0xBE80_0300 | (sdst as u32) << 16 | src0 as u32
}

/// SMEM `op sdata, s[sbase:sbase+1] (or +3), soffset, offset`.
const fn smem(op: u32, sdata: u8, sbase: u8, soffset: u8, offset: u32) -> [u32; 2] {
    [
        0xF400_0000 | op << 18 | (sdata as u32) << 6 | (sbase as u32 >> 1),
        (soffset as u32) << 25 | (offset & 0x1F_FFFF),
    ]
}
const S_LOAD_X4: u32 = 2;
const S_BUFFER_LOAD: u32 = 8;
const S_BUFFER_LOAD_X2: u32 = 9;
const S_BUFFER_LOAD_X4: u32 = 10;

/// VOP1 `v_mov_b32 vdst, s<src>`.
const fn v_mov_s(vdst: u8, src: u8) -> u32 {
    0x7E00_0200 | (vdst as u32) << 17 | src as u32
}

/// MUBUF `buffer_store_dword v<vdata>, off, s[rsrc:rsrc+3], 0 offset:<offset>`.
const fn store(vdata: u8, rsrc: u8, offset: u32) -> [u32; 2] {
    [0xE070_0000 | (offset & 0xFFF), 0x8000_0000 | (rsrc as u32 / 4) << 16 | (vdata as u32) << 8]
}

fn param(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: if root == RootType::Descriptor { 2 } else { 1 },
        base_register: 0,
        user_data,
        slot,
    }
}

fn used(kind: ResourceType, root: RootType, user_data: u8, slot: u8) -> UsedResource {
    UsedResource {
        kind,
        root,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: if root == RootType::Table { 4 } else { 0 },
        user_data,
        slot,
    }
}

/// `words` as one thread's compute program, translated with or without
/// page tables.
fn build(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    paged: bool,
) -> Result<HostShader, String> {
    let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2: sgprs.max(1) << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).map_err(|e| e.to_string())?;
    let st = structure::structure(&p).map_err(|e| e.to_string())?;
    let res = with_shader_pages(paged, || resource::track(&p, &native.layout, native.stage, Some(&st)))
        .map_err(|e| e.to_string())?;
    let io = io::raise(&p, &native).map_err(|e| e.to_string())?;
    let lowered = with_shader_pages(paged, || {
        lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
    })
    .map_err(|e| e.to_string())?;
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = lowered.dxil.clone();
        v.validate(&mut copy).map_err(|e| format!("DXIL validation failed: {e}"))?;
    }
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        written_root_uavs: lowered.written_root_uavs,
        writes_guest_memory: lowered.writes_guest_memory,
        paged,
        root_indexed_views: res.root_indexed_views,
        half_views: lowered.half_views,
    })
}

const PAGE: u64 = 1 << 16;

/// A synthetic page table in the design's layout: the directory (a dword
/// per GiB), level-2 blocks (a dword per 64 KiB page of a GiB), and the
/// sections the entries point into.
struct Pages {
    directory: Vec<u32>,
    level2: Vec<u32>,
    sections: Vec<Vec<u32>>,
}

impl Pages {
    /// Sections of these many 64 KiB pages, filled with a pattern no test
    /// reads as a result.
    fn new(sections: &[u32]) -> Self {
        Pages {
            directory: vec![0; 1 << 18],
            level2: Vec::new(),
            sections: sections
                .iter()
                .enumerate()
                .map(|(s, &pages)| {
                    (0..pages * (PAGE as u32 / 4)).map(|k| 0xBAD0_0000 ^ (s as u32) << 24 ^ k).collect()
                })
                .collect(),
        }
    }

    /// Shows page `page` of section `slot` at the 64 KiB page of `address`.
    fn map(&mut self, address: u64, slot: u32, page: u32) {
        let gib = (address >> 30) as usize;
        if self.directory[gib] == 0 {
            self.level2.resize(self.level2.len() + 16384, 0);
            self.directory[gib] = (self.level2.len() / 16384) as u32;
        }
        let block = (self.directory[gib] - 1) as usize;
        self.level2[block * 16384 + ((address >> 16) & 16383) as usize] = (slot + 1) << 27 | page;
    }

    /// Where the dword at `address` lies: section and dword index.
    fn find(&self, address: u64) -> Option<(usize, usize)> {
        let d = self.directory[(address >> 30) as usize];
        if d == 0 {
            return None;
        }
        let e = self.level2[(d as usize - 1) * 16384 + ((address >> 16) & 16383) as usize];
        if e == 0 {
            return None;
        }
        let byte = u64::from(e & 0x7FF_FFFF) << 16 | (address & 0xFFFF);
        Some(((e >> 27) as usize - 1, (byte / 4) as usize))
    }

    /// Writes `words` at `address` (mapped) through the table.
    fn write(&mut self, address: u64, words: &[u32]) {
        for (k, &w) in words.iter().enumerate() {
            let (s, at) = self.find(address + 4 * k as u64).expect("a mapped page");
            self.sections[s][at] = w;
        }
    }

    /// `n` dwords at `address` read through the table out of `sections`.
    fn read(&self, sections: &[&Vec<u32>], address: u64, n: usize) -> Vec<u32> {
        (0..n)
            .map(|k| {
                let (s, at) = self.find(address + 4 * k as u64).expect("a mapped page");
                sections[s][at]
            })
            .collect()
    }

    /// The views of the table at `base` of a heap: directory, level-2
    /// blocks, sections.
    fn views(&self) -> Vec<View<'_>> {
        let mut v = vec![
            View::Buffer {
                data: &self.directory,
                stride: Stride::Raw,
            },
            View::Buffer {
                data: &self.level2,
                stride: Stride::Raw,
            },
        ];
        v.extend(self.sections.iter().map(|s| View::RawUavData(s)));
        v
    }
}

/// The console's buffer descriptor of `bytes` raw bytes at `address`, as
/// the runtime writes it in a view slot (32_FLOAT, raw bounds).
fn raw_descriptor(address: u64, bytes: u32) -> [u32; 4] {
    [address as u32, (address >> 32) as u32, bytes, 0xFAC | 22 << 12 | 1 << 24 | 3 << 28]
}

/// User data for `shader`: tables at 32 bytes per root parameter slot,
/// constants, and the host words `host` gives.
fn user_data(shader: &HostShader, constant: u32, host: impl Fn(u32, u8) -> u32) -> Vec<u32> {
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        ud[u.index as usize] = match u.root {
            RootType::Table | RootType::Other(USER_TITLE_TABLE_OFFSET) => 32 * u32::from(u.slot),
            RootType::Constants => constant,
            RootType::Other(code) => host(code, u.slot),
            _ => 0,
        };
    }
    ud
}

/// Runs `shader` on WARP with `roots` after the user data.
fn run(shader: &HostShader, ud: Vec<u32>, mut roots: Vec<(u32, Root)>, views: &[View]) -> Option<Vec<Vec<u32>>> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else {
        eprintln!("no SM 6.6 WARP device; skipped");
        return None;
    };
    let (root, pso) = host.compute_pipeline(shader).expect("compute pipeline");
    roots.insert(0, (0, Root::Constants(ud)));
    let d = Dispatch {
        roots,
        views,
        samplers: &[],
        groups: [1, 1, 1],
    };
    Some(host.dispatch(&root, &pso, &d).expect("dispatch"))
}

/// The output dwords of a paged run: in the title's memory through the
/// table (the vector lowering stores through it); the host view the
/// legacy path would store to (`out[0]`) stays untouched.
fn paged_output(pages: &Pages, out: &[Vec<u32>], at: u64, n: usize) -> Vec<u32> {
    assert!(out[0].iter().all(|&w| w == 0), "a paged store reached the host view");
    let sections: Vec<&Vec<u32>> = out[1..].iter().collect();
    pages.read(&sections, at, n)
}

#[test]
fn warp_global_loads_match_legacy_across_scattered_pages() {
    let mut setup = vec![s_mov(4, 2), s_mov(5, 128)];
    setup.extend(smem(S_LOAD_X4, 8, 4, NONE, 0));
    setup.push(WAIT_SCALAR);
    let mut body = vec![
        v_mov_s(0, 132), // v0 = 4
        0xDC3B_8FFC, 0x0400_0000, // global_load_dwordx4 v[4:7], v0, s[0:1], offset:-4
        v_mov_s(1, 0), v_mov_s(2, 1), // v[1:2] = s[0:1]
        0xDC28_8002, 0x087D_0001, // global_load_ushort v8, v[1:2], off, offset:2
        0xBF8C_0F70, // s_waitcnt vmcnt(0)
    ];
    for k in 0..5 {
        body.extend(store(4 + k, 8, u32::from(k) * 4));
    }
    body.push(S_ENDPGM);
    let words = [setup.as_slice(), body.as_slice()].concat();
    let layout = vec![param(RootType::Descriptor, 0, 0), param(RootType::Table, 2, 1)];
    let usage = vec![
        used(ResourceType::Srv, RootType::Descriptor, 0, 0),
        used(ResourceType::Uav, RootType::Table, 2, 1),
    ];
    let input = [0xABCD_0123, 0xFEED_CAFE, 0x1234_5678, 0x8877_6655];
    let legacy = build(&words, layout.clone(), usage.clone(), false).unwrap();
    let views = [View::Cbv(&[0; 64]), View::RawUav(8)];
    let before = run(
        &legacy,
        user_data(&legacy, 0, |_, _| 0),
        vec![(1, Root::View { srv: true, data: input.to_vec() })],
        &views,
    ).expect("legacy WARP");
    assert_eq!(before[0][..5], [input[0], input[1], input[2], input[3], 0xABCD]);

    let (heap, addr, output) = (0x4_1000_u64 << 16, 0x4_FFFF_FFFC, 0x5_1234_0000);
    let mut pages = Pages::new(&[2, 2]);
    for (a, section, page) in [(heap, 0, 0), (addr, 1, 1), (addr + 4, 0, 1), (output, 1, 0)] {
        pages.map(a, section, page);
    }
    pages.write(heap + 32 + 16, &raw_descriptor(output, 32));
    pages.write(addr, &input);
    let views_paged: Vec<_> = views.into_iter().chain(pages.views()).collect();
    let title_words = |kind, _| match kind {
        USER_HEAP_ADDRESS => heap as u32,
        x if x == USER_HEAP_ADDRESS + 1 => (heap >> 32) as u32,
        USER_ROOT_ADDRESS => addr as u32,
        x if x == USER_ROOT_ADDRESS + 1 => (addr >> 32) as u32,
        _ => 0,
    };
    let eval = |w: &[u32]| {
        let shader = build(w, layout.clone(), usage.clone(), true).unwrap();
        assert!(shader.root_srvs.is_empty());
        run(&shader, user_data(&shader, 0, title_words), vec![(1, Root::Constants(vec![2]))], &views_paged)
            .expect("paged WARP")
    };
    let after = eval(&words);
    assert_eq!(paged_output(&pages, &after, output, 5), before[0][..5]);

    // FLAT has the same address for a proven root view. Compare its loads
    // and dword stores with the ordinary global loads and buffer stores.
    body[5] = 0xDC28_0002; // flat_load_ushort v8, v[1:2], offset:2
    let flat = [setup.as_slice(), body.as_slice()].concat();
    let after = eval(&flat);
    assert_eq!(paged_output(&pages, &after, output, 5), before[0][..5]);
    let mut with_store = flat;
    with_store.pop();
    with_store.extend([0xDC74_0000, 0x007D_0501, S_ENDPGM]); // flat_store_dwordx2 v[1:2], v[5:6]
    let after = eval(&with_store);
    let sections = after[1..].iter().collect::<Vec<_>>();
    assert_eq!(pages.read(&sections, addr, 4), [input[1], input[2], input[2], input[3]]);
}

#[test]
fn warp_global_buffer_descriptor_fetch_matches_legacy() {
    let mut words = vec![
        s_mov(4, 0), s_mov(5, 128),
        v_mov_s(1, 128),
        0xDC38_8000, 0x0404_0001, // global_load_dwordx4 v[4:7], v1, s[4:5]
        0xBF8C_0F70,
        0xBE94_037E, // s20 = exec_lo
        0x7E18_0504, 0x7E1A_0505, 0x7E1C_0506, 0x7E1E_0507, // v_readfirstlane into s[12:15]
        0xD4E2_0015, 0x0002_080C, // v_cmp_eq_u64 s21, s[12:13], v[4:5]
        0xD4E2_0016, 0x0002_0C0E, // v_cmp_eq_u64 s22, s[14:15], v[6:7]
        0x8715_1615, 0xBE95_3C15, // intersect comparisons and restrict exec_lo
        0xE030_0000, 0x8003_0C00, // buffer_load_dword v12, off, s[12:15], 0
        0xBF8C_3F70, 0x897E_157E, 0xBF89_FFF1, // wait and loop on remaining lanes
        0xBEFE_0314, // exec_lo = s20
        s_mov(6, 1), s_mov(7, 128),
    ];
    words.extend(smem(S_LOAD_X4, 16, 6, NONE, 0));
    words.push(0xBF8C_0070);
    words.extend(store(12, 16, 0));
    words.push(S_ENDPGM);
    let layout = vec![param(RootType::Table, 0, 0), param(RootType::Table, 1, 1)];
    let usage = vec![
        used(ResourceType::Srv, RootType::Table, 0, 0),
        used(ResourceType::Uav, RootType::Table, 1, 1),
    ];
    let input = [0xCAFE_BABE];
    let legacy = build(&words, layout.clone(), usage.clone(), false).unwrap();
    let views = [View::Buffer { data: &input, stride: Stride::Raw }, View::RawUav(1)];
    let before = run(&legacy, user_data(&legacy, 0, |_, _| 0), vec![], &views).expect("legacy WARP");
    assert_eq!(before[0], input);
    let paged = build(&words, layout, usage, true).unwrap();
    let (heap, addr, output) = (0x4_1000_u64 << 16, 0x4_FFFF_FFFC, 0x5_1234_0000);
    let mut pages = Pages::new(&[2, 1]);
    for (a, section, page) in [(heap, 0, 0), (addr, 1, 0), (output, 0, 1)] {
        pages.map(a, section, page);
    }
    pages.write(heap + 16, &raw_descriptor(addr, 4));
    pages.write(heap + 48, &raw_descriptor(output, 4));
    pages.write(addr, &input);
    let views_paged: Vec<_> = views.into_iter().chain(pages.views()).collect();
    let ud = user_data(&paged, 0, |code, _| match code {
        USER_HEAP_ADDRESS => heap as u32,
        x if x == USER_HEAP_ADDRESS + 1 => (heap >> 32) as u32,
        _ => 0,
    });
    let after = run(&paged, ud, vec![(1, Root::Constants(vec![2]))], &views_paged).expect("paged WARP");
    assert_eq!(paged_output(&pages, &after, output, 1), before[0]);
}

/// Constants through a buffer descriptor loaded from a table: whole
/// dwords across a 64 KiB page edge (two scattered pages of two sections),
/// a load that ends past the record count (zeros, not the bytes that follow
/// in the title's memory), and an offset from a register.
#[test]
fn constants_from_a_table_descriptor_match_through_scattered_pages() {
    let mut w = vec![
        s_mov(4, 0),   // s_mov_b32 s4, s0
        s_mov(5, 128), // s_mov_b32 s5, 0
    ];
    w.extend(smem(S_LOAD_X4, 8, 4, NONE, 0)); // s_load_dwordx4 s[8:11], s[4:5], 0x0
    w.extend([s_mov(6, 1), s_mov(7, 128)]);
    w.extend(smem(S_LOAD_X4, 16, 6, NONE, 0)); // s_load_dwordx4 s[16:19], s[6:7], 0x0
    w.push(WAIT_SCALAR);
    w.extend(smem(S_BUFFER_LOAD_X4, 20, 8, NONE, 0)); // s[20:23] = cb[0x0..0x10]
    w.extend(smem(S_BUFFER_LOAD_X4, 24, 8, NONE, 0x20)); // s[24:27] = cb[0x20..0x30]
    w.extend(smem(S_BUFFER_LOAD, 28, 8, 2, 0)); // s28 = cb[s2]
    w.extend(smem(S_BUFFER_LOAD_X2, 30, 8, 2, 4)); // s[30:31] = cb[s2 + 4..]
    w.push(WAIT_SCALAR);
    // s20 to s28, s30, s31 (s29 is not loaded).
    for (k, s) in (20..29u8).chain([30, 31]).enumerate() {
        let k = k as u8;
        w.push(v_mov_s(1 + k, s));
        w.extend(store(1 + k, 16, 4 * u32::from(k)));
    }
    w.push(S_ENDPGM);
    let layout = vec![
        param(RootType::Table, 0, 0),
        param(RootType::Table, 1, 1),
        param(RootType::Constants, 2, 2),
    ];
    let usage = vec![
        used(ResourceType::Cbv, RootType::Table, 0, 0),
        used(ResourceType::Uav, RootType::Table, 1, 1),
    ];
    // Nine dwords of constants (36 bytes); register offset 0x14.
    let cb: Vec<u32> = (0..9).map(|k| 0x1000_0001 * (k + 1)).collect();
    let soffset = 0x14;
    let mut expected: Vec<u32> = cb[..4].to_vec();
    expected.extend([cb[8], 0, 0, 0, cb[5], cb[6], cb[7]]);
    // Today: a constant buffer view and an output view in the heap.
    let before = build(&w, layout.clone(), usage.clone(), false).expect("translate as before");
    let mut padded = cb.clone();
    padded.resize(64, 0);
    let views = [View::Cbv(&padded), View::RawUav(16)];
    let ud = user_data(&before, soffset, |_, _| 0);
    let Some(out) = run(&before, ud, Vec::new(), &views) else {
        return;
    };
    let today = out[0][..11].to_vec();
    assert_eq!(today, expected, "as before");
    // Paged: the heap's slots at a title address, their descriptors in the
    // slots' last 16 bytes, the constants across a page edge.
    let paged = build(&w, layout, usage, true).expect("translate with page tables");
    assert!(paged.user_data.iter().any(|u| u.root == RootType::Other(USER_HEAP_ADDRESS)));
    let heap = 0x12_3450_0000u64;
    let constants = 0x7_0001_FFF8u64;
    let output = 0x7_0002_1000u64;
    let mut pages = Pages::new(&[8, 4]);
    pages.map(heap, 0, 1);
    pages.map(constants, 1, 3);
    pages.map(constants + 8, 0, 5);
    pages.write(heap + 16, &raw_descriptor(constants, 36));
    pages.write(heap + 32 + 16, &raw_descriptor(output, 64));
    pages.write(constants, &cb);
    let ud = user_data(&paged, soffset, |code, _| match code {
        c if c == USER_HEAP_ADDRESS => heap as u32,
        c if c == USER_HEAP_ADDRESS + 1 => (heap >> 32) as u32,
        _ => 0,
    });
    let views_paged: Vec<View> = [View::Cbv(&[0; 64]), View::RawUav(16)]
        .into_iter()
        .chain(pages.views())
        .collect();
    let base = 2u32;
    let Some(out) = run(&paged, ud, vec![(1, Root::Constants(vec![base]))], &views_paged) else {
        return;
    };
    assert_eq!(paged_output(&pages, &out, output, 11), today, "paged as before");
}

/// Constants through a descriptor the code builds around a root view's
/// address, and a descriptor loaded by a scalar load at that address plus
/// an offset: the root view's title address reaches the user SGPRs.
#[test]
fn constants_from_a_root_view_match_through_scattered_pages() {
    let mut w = vec![
        s_mov(8, 0),       // s_mov_b32 s8, s0
        s_mov(9, 1),       // s_mov_b32 s9, s1
        s_mov(10, 0xC1),   // s_mov_b32 s10, -1
        s_mov(11, 0xFF),   // s_mov_b32 s11, 0x11014fac
        0x1101_4FAC,
        s_mov(4, 2),       // s_mov_b32 s4, s2
        s_mov(5, 128),     // s_mov_b32 s5, 0
    ];
    w.extend(smem(S_LOAD_X4, 16, 4, NONE, 0)); // output descriptor
    w.extend(smem(S_BUFFER_LOAD_X4, 20, 8, NONE, 0x8)); // s[20:23] = root[0x8..0x18]
    w.extend(smem(S_BUFFER_LOAD_X2, 24, 8, NONE, 0x30)); // s[24:25] = root[0x30..0x38]
    w.push(WAIT_SCALAR);
    for k in 0..6u8 {
        w.push(v_mov_s(1 + k, 20 + k));
        w.extend(store(1 + k, 16, 4 * u32::from(k)));
    }
    w.push(S_ENDPGM);
    let layout = vec![param(RootType::Descriptor, 0, 0), param(RootType::Table, 2, 1)];
    let usage = vec![
        used(ResourceType::Cbv, RootType::Descriptor, 0, 0),
        used(ResourceType::Uav, RootType::Table, 2, 1),
    ];
    let root: Vec<u32> = (0..16u32).map(|k| 0x0200_0003u32.wrapping_mul(k + 1)).collect();
    let expected = [root[2], root[3], root[4], root[5], root[12], root[13]];
    let before = build(&w, layout.clone(), usage.clone(), false).expect("translate as before");
    assert_eq!(before.root_cbvs, [0], "the root view as a root CBV");
    let ud = user_data(&before, 0, |_, _| 0);
    let views = [View::Cbv(&[0; 64]), View::RawUav(8)];
    let Some(out) = run(
        &before,
        ud,
        vec![(1, Root::View { srv: false, data: root.clone() })],
        &views,
    ) else {
        return;
    };
    let today = out[0][..6].to_vec();
    assert_eq!(today, expected, "as before");
    let paged = build(&w, layout, usage, true).expect("translate with page tables");
    assert!(paged.root_cbvs.is_empty(), "no root view: the address is a host word");
    let heap = 0x3_0000_0000u64;
    // The root view ends 0x10 bytes into the next page.
    let address = 0x5_0000_FFD0u64;
    let output = 0x5_1234_0000u64;
    let mut pages = Pages::new(&[2, 8]);
    pages.map(heap, 1, 7);
    pages.map(address, 1, 2);
    pages.map(address + 0x30, 0, 1);
    pages.map(output, 0, 0);
    pages.write(heap + 32 + 16, &raw_descriptor(output, 32));
    pages.write(address, &root);
    let ud = user_data(&paged, 0, |code, slot| match code {
        c if c == USER_HEAP_ADDRESS => heap as u32,
        c if c == USER_HEAP_ADDRESS + 1 => (heap >> 32) as u32,
        c if c == USER_ROOT_ADDRESS && slot == 0 => address as u32,
        c if c == USER_ROOT_ADDRESS + 1 && slot == 0 => (address >> 32) as u32,
        _ => 0,
    });
    let views_paged: Vec<View> = [View::Cbv(&[0; 64]), View::RawUav(8)]
        .into_iter()
        .chain(pages.views())
        .collect();
    let Some(out) = run(&paged, ud, vec![(1, Root::Constants(vec![2]))], &views_paged) else {
        return;
    };
    assert_eq!(paged_output(&pages, &out, output, 6), today, "paged as before");
}

/// A buffer descriptor the program loads from a table and passes on: its
/// dwords are the ones in the title's slot, read through the table (the
/// vector lowering takes base, stride and record count from them), here
/// stored as numbers; an unmapped page reads zeros.
#[test]
fn table_descriptors_reach_the_program_as_their_dwords() {
    let mut w = vec![s_mov(4, 0), s_mov(5, 128)];
    w.extend(smem(S_LOAD_X4, 8, 4, NONE, 0x20)); // slot 1's descriptor
    w.extend(smem(S_LOAD_X4, 16, 4, NONE, 0)); // slot 0: the output
    w.push(WAIT_SCALAR);
    w.extend(smem(S_BUFFER_LOAD, 12, 8, NONE, 0)); // s12 = first dword of slot 1's buffer (unmapped)
    w.push(WAIT_SCALAR);
    for k in 0..5u8 {
        w.push(v_mov_s(1 + k, 8 + k));
        w.extend(store(1 + k, 16, 4 * u32::from(k)));
    }
    w.push(S_ENDPGM);
    let layout = vec![param(RootType::Table, 0, 0)];
    let usage = vec![UsedResource {
        dwords: 4,
        ..used(ResourceType::Uav, RootType::Table, 0, 0)
    }];
    let paged = build(&w, layout, usage, true).expect("translate with page tables");
    let heap = 0x9_0000_0000u64;
    let output = 0x9_0004_0000u64;
    let unmapped = 0x6_0000_0000u64;
    let mut pages = Pages::new(&[2]);
    pages.map(heap, 0, 1);
    pages.map(output, 0, 0);
    let slot1 = [unmapped as u32, (unmapped >> 32) as u32 | 12 << 16, 7, 0xFAC | 22 << 12 | 1 << 24 | 1 << 28];
    pages.write(heap + 16, &raw_descriptor(output, 32));
    pages.write(heap + 32 + 16, &slot1);
    let ud = user_data(&paged, 0, |code, _| match code {
        c if c == USER_HEAP_ADDRESS => heap as u32,
        c if c == USER_HEAP_ADDRESS + 1 => (heap >> 32) as u32,
        _ => 0,
    });
    let views: Vec<View> = [View::RawUav(8)].into_iter().chain(pages.views()).collect();
    let Some(out) = run(&paged, ud, vec![(1, Root::Constants(vec![1]))], &views) else {
        return;
    };
    let mut expected = slot1.to_vec();
    expected.push(0);
    assert_eq!(paged_output(&pages, &out, output, 5), expected);
}

/// Without page tables nothing changes: the same program translates to the
/// same bytes whatever the switch says outside a paged translation.
#[test]
fn without_page_tables_the_translation_is_unchanged() {
    let mut w = vec![s_mov(4, 0), s_mov(5, 128)];
    w.extend(smem(S_LOAD_X4, 8, 4, NONE, 0));
    w.push(WAIT_SCALAR);
    w.extend(smem(S_BUFFER_LOAD_X4, 20, 8, NONE, 0));
    w.push(WAIT_SCALAR);
    w.push(v_mov_s(1, 20));
    w.extend(smem(S_LOAD_X4, 16, 4, NONE, 0x20));
    w.push(WAIT_SCALAR);
    w.extend(store(1, 16, 0));
    w.push(S_ENDPGM);
    let layout = vec![param(RootType::Table, 0, 0)];
    let usage = vec![used(ResourceType::Cbv, RootType::Table, 0, 0)];
    let a = build(&w, layout.clone(), usage.clone(), false).expect("translate");
    let b = build(&w, layout, usage, false).expect("translate");
    assert_eq!(a.dxil, b.dxil);
    assert!(!a.user_data.iter().any(|u| matches!(u.root, RootType::Other(c) if c == USER_HEAP_ADDRESS || c == USER_ROOT_ADDRESS)));
}

/// Scalar loads of title memory by an address in root constants (the
/// program's own pointer) and at a root view's address plus an offset:
/// across a page edge, and from an unmapped page (zeros).
#[test]
fn scalar_loads_by_address_read_the_title_pages() {
    let mut w = Vec::new();
    w.extend(smem(S_LOAD_X4, 8, 0, NONE, 0x8)); // s[8:11] = [s0:s1 + 8], across the edge
    w.extend(smem(S_LOAD_X4, 12, 2, NONE, 0x10)); // s[12:15] = root view + 0x10
    w.extend(smem(S_LOAD_X4, 20, 0, NONE, 0x10_0000)); // unmapped
    w.extend([s_mov(4, 4), s_mov(5, 128)]);
    w.extend(smem(S_LOAD_X4, 16, 4, NONE, 0)); // the output
    w.push(WAIT_SCALAR);
    for (k, s) in (8..16u8).chain([20]).enumerate() {
        let k = k as u8;
        w.push(v_mov_s(1 + k, s));
        w.extend(store(1 + k, 16, 4 * u32::from(k)));
    }
    w.push(S_ENDPGM);
    let constants = RootParam {
        sgprs: 2,
        ..param(RootType::Constants, 0, 0)
    };
    let layout = vec![constants, param(RootType::Descriptor, 2, 1), param(RootType::Table, 4, 2)];
    let usage = vec![
        used(ResourceType::Srv, RootType::Descriptor, 2, 1),
        used(ResourceType::Uav, RootType::Table, 4, 2),
    ];
    let paged = build(&w, layout, usage, true).expect("translate with page tables");
    let heap = 0xA_0000_0000u64;
    let pointer = 0xB_0003_FFF0u64;
    let view = 0xB_7000_0040u64;
    let output = 0xA_0001_0000u64;
    let mut pages = Pages::new(&[4, 4]);
    pages.map(heap, 1, 0);
    pages.map(output, 0, 3);
    pages.map(pointer, 1, 2);
    pages.map(pointer + 0x10, 0, 2);
    pages.map(view, 0, 1);
    let data: Vec<u32> = (0..8).map(|k| 0x0300_0005 + k).collect();
    pages.write(pointer, &data);
    let viewed: Vec<u32> = (0..8).map(|k| 0x0400_0007 + k).collect();
    pages.write(view, &viewed);
    pages.write(heap + 2 * 32 + 16, &raw_descriptor(output, 64));
    // The pointer in root constants, user-data dwords 0 and 1.
    let mut ud = user_data(&paged, 0, |code, slot| match code {
        c if c == USER_HEAP_ADDRESS => heap as u32,
        c if c == USER_HEAP_ADDRESS + 1 => (heap >> 32) as u32,
        c if c == USER_ROOT_ADDRESS && slot == 1 => view as u32,
        c if c == USER_ROOT_ADDRESS + 1 && slot == 1 => (view >> 32) as u32,
        _ => 0,
    });
    for u in &paged.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = (pointer >> (32 * u.dword)) as u32;
        }
    }
    let views: Vec<View> = [View::RawUav(1), View::RawUav(1), View::RawUav(16)]
        .into_iter()
        .chain(pages.views())
        .collect();
    let Some(out) = run(&paged, ud, vec![(1, Root::Constants(vec![3]))], &views) else {
        return;
    };
    let mut expected = data[2..6].to_vec();
    expected.extend(&viewed[4..8]);
    expected.push(0);
    let got = paged_output(&pages, &out[2..], output, 9);
    assert_eq!(got, expected);
}

/// What the page table path cannot take fails the paged translation (the
/// program is then translated as before): a load of eight dwords at a
/// buffer descriptor's slot, which reaches past the descriptor's 16 bytes.
#[test]
fn a_load_past_a_buffer_descriptor_refuses_page_tables() {
    let mut w = vec![s_mov(4, 0), s_mov(5, 128)];
    w.extend(smem(3, 8, 4, NONE, 0)); // s_load_dwordx8 s[8:15], s[4:5], 0x0
    w.push(WAIT_SCALAR);
    w.extend(smem(S_BUFFER_LOAD, 20, 8, NONE, 0));
    w.push(WAIT_SCALAR);
    w.push(v_mov_s(1, 20));
    w.extend(store(1, 8, 0));
    w.push(S_ENDPGM);
    let layout = vec![param(RootType::Table, 0, 0)];
    let usage = vec![UsedResource {
        dwords: 4,
        ..used(ResourceType::Uav, RootType::Table, 0, 0)
    }];
    let paged = build(&w, layout, usage, true);
    assert!(
        paged.as_ref().is_err_and(|e| e.contains("outside the buffer words")),
        "{:?}",
        paged.map(|_| ())
    );
}
