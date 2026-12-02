//! Small GFX10 fixtures packaged as the console's native DXIL parts.

const END: u32 = 0xbf81_0000;
const WAIT_SCALAR: u32 = 0xbf8c_c07f;
const WAIT_VECTOR: u32 = 0xbf8c_0f70;

fn s_mov(dst: u32, src: u32) -> u32 {
    0xbe80_0300 | dst << 16 | src
}

fn v_mov(dst: u32, src: u32) -> u32 {
    0x7e00_0200 | dst << 17 | src
}

fn smem(op: u32, dst: u32, base: u32, offset: u32) -> [u32; 2] {
    [
        0xf400_0000 | op << 18 | dst << 6 | (base / 2),
        0xfa00_0000 | offset,
    ]
}

fn mubuf(op: u32, data: u32, vnum: u32, constant: u32) -> [u32; 2] {
    [
        0xe000_0000 | op << 18 | constant,
        0x8000_0000 | (vnum / 4) << 16 | data << 8,
    ]
}

fn buffer_accesses() -> Vec<u32> {
    let mut code = vec![s_mov(7, 128)];
    for (user, sgpr) in [(2, 8), (3, 12), (4, 16), (5, 20)] {
        code.push(s_mov(6, user));
        code.extend(smem(2, sgpr, 6, 0)); // s_load_dwordx4 of a V#
    }
    // Build a descriptor around the root CBV's two user SGPRs.
    code.extend([
        s_mov(24, 0),
        s_mov(25, 1),
        s_mov(26, 193),
        s_mov(27, 255),
        0x1101_4fac,
    ]);
    code.push(WAIT_SCALAR);
    code.extend(smem(10, 32, 8, 248)); // four CBV words straddling a page
    code.extend(smem(8, 36, 24, 0)); // one root CBV word
    code.push(v_mov(0, 129)); // element 1
    code.extend(mubuf(0x0c, 6, 12, 1 << 13 | 4)); // structured dword, member at byte 4
    // tbuffer_load_format_xyzw v[8:11], off, s[16:19], 0 offset:4, R8G8B8A8_UNORM.
    code.extend([0xe800_0000 | 56 << 19 | 3 << 16 | 4, 0x8004_0800]);
    code.extend([WAIT_SCALAR, WAIT_VECTOR]);
    for k in 0..4 {
        code.push(v_mov(1 + k, 32 + k));
    }
    code.push(v_mov(5, 36));
    code.extend(mubuf(0x1e, 1, 20, 8)); // raw UAV dwordx4, across the page boundary
    code.extend(mubuf(0x1d, 5, 20, 24));
    code.extend(mubuf(0x1e, 8, 20, 32));
    code.push(v_mov(12, 135)); // add seven
    code.extend(mubuf(0x32, 12, 20, 1 << 14 | 52)); // atomic_add, return old counter
    code.push(WAIT_VECTOR);
    code.extend(mubuf(0x1c, 12, 20, 48));
    code.push(END);
    code
}

pub(super) fn compute() -> Vec<u8> {
    let mut stage = vec![0; 0x34];
    put32(&mut stage, 0x24, 6 << 1); // six user SGPRs
    for i in 0..3 {
        put32(&mut stage, 0x28 + 4 * i, 1); // one thread
    }
    container(0x60, 5, &stage, &buffer_accesses(), true)
}

pub(super) fn pixel() -> Vec<u8> {
    let mut stage = vec![0; 0x14c + 8 * 404];
    for mrt in 0..8 {
        put32(&mut stage, 0x14c + mrt * 404, u32::MAX); // no color export patches
    }
    container(0x30, 0, &stage, &buffer_accesses(), true)
}

pub(super) fn vertex() -> Vec<u8> {
    let words = [
        v_mov(0, 128),
        v_mov(1, 128),
        v_mov(2, 128),
        v_mov(3, 242),
        0xf800_08cf,
        0x0302_0100, // exp pos0, 0, 0, 0, 1
        END,
    ];
    container(0x28, 1, &[0; 0x18c], &words, false)
}

fn put32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn container(slot: usize, kind: u32, stage: &[u8], words: &[u32], buffers: bool) -> Vec<u8> {
    const RECORD: usize = 0x68;
    let mut payload = vec![0; RECORD + 0x54];
    put64(&mut payload, 0, 6);
    for at in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        let value = if at == slot {
            RECORD as u64
        } else {
            0xdead_beef_dead_beef
        };
        put64(&mut payload, at, value);
    }
    put32(&mut payload, RECORD + 0x14, 1 << 5); // wave32
    put32(&mut payload, RECORD + 0x50, 16); // VGPRs
    payload.extend_from_slice(stage);
    if buffers {
        let layout = payload.len();
        put64(&mut payload, RECORD + 0x28, layout as u64);
        put32(&mut payload, RECORD + 0x38, 5);
        for root in 0..5u8 {
            let (kind, sgprs, user) = if root == 0 {
                (1u32, 2u32, 0)
            } else {
                (3, 1, root + 1)
            };
            for value in [kind, 0, sgprs, 0] {
                payload.extend(value.to_le_bytes());
            }
            payload.extend([user, root, 0, 0]);
        }
        let used = payload.len();
        put64(&mut payload, RECORD + 0x30, used as u64);
        put32(&mut payload, RECORD + 0x3c, 5);
        for (root, kind, stride) in [(0, 2, 0u32), (1, 2, 0), (2, 0, 8), (3, 0, 0), (4, 3, 0)] {
            let (root_type, dwords, user) = if root == 0 {
                (1, 0, 0)
            } else {
                (3, 4, root + 1)
            };
            payload.extend([kind, root_type, 0, 0]);
            payload.extend([0; 8]); // table offset, lower bound
            payload.extend(stride.to_le_bytes());
            payload.extend([dwords, user, root, 0]);
        }
    }
    let code = payload.len();
    put64(&mut payload, RECORD, code as u64);
    put64(&mut payload, RECORD + 8, size_of_val(words) as u64);
    payload.extend(words.iter().flat_map(|w| w.to_le_bytes()));

    let mut fssm = b"FSSM".to_vec();
    fssm.extend(0x101u32.to_le_bytes());
    fssm.extend((payload.len() as u64).to_le_bytes());
    fssm.extend(payload);
    let mut deflate = zlib_rs::Deflate::new(1, true, 15);
    let mut compressed = vec![0; fssm.len() + 64];
    assert!(matches!(
        deflate
            .compress(&fssm, &mut compressed, zlib_rs::DeflateFlush::Finish)
            .unwrap(),
        zlib_rs::Status::StreamEnd
    ));
    compressed.truncate(deflate.total_out() as usize);

    let mut dxil = vec![0; 0x30];
    put32(&mut dxil, 0, kind << 16 | 0x66);
    dxil[0x18..0x1c].copy_from_slice(b"XDAT");
    put32(&mut dxil, 0x1c, 1);
    put32(&mut dxil, 0x20, 0x24);
    put32(&mut dxil, 0x24, 0x0d);
    put32(&mut dxil, 0x28, 0x30);
    put32(&mut dxil, 0x2c, 24 + compressed.len() as u32);
    dxil.extend(b"XBCH");
    dxil.extend(3u32.to_le_bytes());
    dxil.extend((compressed.len() as u64).to_le_bytes());
    dxil.extend((fssm.len() as u64).to_le_bytes());
    dxil.extend(compressed);

    let mut position = vec![0; 40];
    for (at, value) in [(0, 1), (4, 8), (12, 40), (20, 1), (24, 3), (32, 15)] {
        put32(&mut position, at, value);
    }
    position.extend(b"SV_Position\0");
    let mut parts = vec![(b"DXIL", dxil)];
    if kind == 1 {
        parts.push((b"OSG1", position));
    }
    let mut dxbc = vec![0; 32 + 4 * parts.len()];
    dxbc[..4].copy_from_slice(b"DXBC");
    put32(&mut dxbc, 0x14, 1);
    put32(&mut dxbc, 0x1c, parts.len() as u32);
    for (i, (tag, data)) in parts.into_iter().enumerate() {
        let offset = dxbc.len();
        put32(&mut dxbc, 32 + i * 4, offset as u32);
        dxbc.extend(tag);
        dxbc.extend((data.len() as u32).to_le_bytes());
        dxbc.extend(data);
        dxbc.resize(dxbc.len().next_multiple_of(4), 0);
    }
    let len = dxbc.len();
    put32(&mut dxbc, 0x18, len as u32);
    dxbc
}
