use super::*;
use crate::{descriptor, pages, pipeline, shadow, watch};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory as mem;

const PAGE: usize = 1 << 16;
const BYTES: usize = 4 * PAGE;

struct TitleMemory {
    section: HANDLE,
    view: mem::MEMORY_MAPPED_VIEW_ADDRESS,
}

impl TitleMemory {
    fn new() -> Self {
        // SAFETY: the paging file backs the new section and both calls use
        // a size that covers the test's three buffers and its view heap.
        unsafe {
            let section = mem::CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_COMMIT,
                0,
                BYTES as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = mem::MapViewOfFile(section, mem::FILE_MAP_ALL_ACCESS, 0, 0, BYTES);
            assert!(!view.Value.is_null());
            let memory = Self { section, view };
            watch::title_memory_mapped(memory.at(0) as usize, BYTES);
            // Register in the page table directly so the legacy path must
            // use actual copies of these ranges, as it does for scattering.
            pages::register_section(section as usize, BYTES as u64, true);
            pages::mapped(memory.at(0) as usize, BYTES, section as usize, 0);
            for i in 0..3 {
                let at = memory.at(i);
                shadow::register(at as usize, at, PAGE as u64);
            }
            memory
        }
    }

    fn at(&self, page: usize) -> u64 {
        self.view.Value as u64 + (page * PAGE) as u64
    }

    fn write(&self, page: usize, value: u32) {
        let at = self.at(page) as usize;
        watch::writing(at, 4);
        // SAFETY: the memory is live and accessible to the CPU.
        unsafe { (at as *mut u32).write_volatile(value) };
    }

    fn read(&self, page: usize) -> u32 {
        // SAFETY: the live page is mapped and its dispatch has finished.
        unsafe { (self.at(page) as *const u32).read_volatile() }
    }
}

impl Drop for TitleMemory {
    fn drop(&mut self) {
        for i in 0..3 {
            let at = self.at(i);
            shadow::unregister(at as usize, at);
        }
        pages::unmapped(self.at(0) as usize, BYTES);
        watch::title_memory_remapped(self.at(0) as usize, BYTES);
        // SAFETY: both objects were obtained in TitleMemory::new.
        unsafe {
            mem::UnmapViewOfFile(self.view);
            CloseHandle(self.section);
        }
    }
}

/// One native thread loads a dword from a root CBV and stores it in the
/// raw UAV in a root table. Both bindings name memory owned by the title.
fn copy_shader() -> Vec<u8> {
    let words: [u32; 15] = [
        0xBE88_0300,
        0xBE89_0301,
        0xBE8A_03C1, // s[8:10] = root address and record count
        0xBE8B_03FF,
        0x1101_4FAC, // s11 = buffer descriptor flags
        0xBE84_0302,
        0xBE85_0380, // s_mov_b32 s4, s2; s_mov_b32 s5, 0
        0xF408_0402,
        0xFA00_0000, // s_load_dwordx4 s[16:19], s[4:5], 0
        0xF420_0504,
        0xFA00_0000, // s_buffer_load_dword s20, s[8:11], 0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E02_0214, // v_mov_b32 v1, s20
        0xE070_0000,
        0x8004_0100, // buffer_store_dword v1, off, s[16:19], 0
    ];
    let code: Vec<u8> = words
        .into_iter()
        .chain([0xBF81_0000])
        .flat_map(u32::to_le_bytes)
        .collect();
    const RECORD: usize = 0x68;
    const STAGE: usize = RECORD + 0x54;
    const LAYOUT: usize = STAGE + 0x34;
    const USED: usize = LAYOUT + 40;
    const CODE: usize = USED + 40;
    let mut payload = vec![0; CODE];
    let put64 = |b: &mut [u8], at: usize, n: u64| b[at..at + 8].copy_from_slice(&n.to_le_bytes());
    let put32 = |b: &mut [u8], at: usize, n: u32| b[at..at + 4].copy_from_slice(&n.to_le_bytes());
    put64(&mut payload, 0, 6);
    for slot in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
        put64(&mut payload, slot, 0xDEAD_BEEF_DEAD_BEEF);
    }
    put64(&mut payload, 0x60, RECORD as u64);
    put64(&mut payload, RECORD, CODE as u64);
    put64(&mut payload, RECORD + 8, code.len() as u64);
    put32(&mut payload, RECORD + 0x14, 1 << 5); // wave32
    put64(&mut payload, RECORD + 0x28, LAYOUT as u64);
    put64(&mut payload, RECORD + 0x30, USED as u64);
    put32(&mut payload, RECORD + 0x38, 2);
    put32(&mut payload, RECORD + 0x3c, 2);
    put32(&mut payload, RECORD + 0x50, 32);
    for (i, n) in [6, 1, 1, 1].into_iter().enumerate() {
        put32(&mut payload, STAGE + 0x24 + i * 4, n);
    }
    for (i, (kind, root, sgprs, user, slot, dwords)) in [(2, 1, 2, 0, 0, 0), (3, 3, 1, 2, 1, 4)]
        .into_iter()
        .enumerate()
    {
        put32(&mut payload, LAYOUT + i * 20, u32::from(root));
        put32(&mut payload, LAYOUT + i * 20 + 8, sgprs);
        payload[LAYOUT + i * 20 + 16..][..2].copy_from_slice(&[user, slot]);
        payload[USED + i * 20..][..2].copy_from_slice(&[kind, root]);
        payload[USED + i * 20 + 16..][..3].copy_from_slice(&[dwords, user, slot]);
    }
    payload.extend_from_slice(&code);

    let mut fssm = b"FSSM".to_vec();
    fssm.extend_from_slice(&0x101u32.to_le_bytes());
    fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    fssm.extend_from_slice(&payload);
    let mut compressed = vec![0; zlib_rs::compress_bound(fssm.len())];
    let (stream, status) =
        zlib_rs::compress_slice(&mut compressed, &fssm, zlib_rs::DeflateConfig::new(1));
    assert_eq!(status, zlib_rs::ReturnCode::Ok);
    let mut xbch = b"XBCH".to_vec();
    xbch.extend_from_slice(&3u32.to_le_bytes());
    xbch.extend_from_slice(&(stream.len() as u64).to_le_bytes());
    xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    xbch.extend_from_slice(stream);
    let mut dxil = vec![0; 0x30];
    dxil[0x18..0x1c].copy_from_slice(b"XDAT");
    for (at, word) in [
        (0x1c, 1),
        (0x20, 0x24),
        (0x24, 0x0d),
        (0x28, 0x30),
        (0x2c, xbch.len() as u32),
    ] {
        put32(&mut dxil, at, word);
    }
    dxil.extend_from_slice(&xbch);
    let mut container = vec![0; 44];
    container[..4].copy_from_slice(b"DXBC");
    container[36..40].copy_from_slice(b"DXIL");
    let total = (container.len() + dxil.len()) as u32;
    for (at, word) in [
        (20, 1),
        (24, total),
        (28, 1),
        (32, 36),
        (40, dxil.len() as u32),
    ] {
        put32(&mut container, at, word);
    }
    container.extend_from_slice(&dxil);
    container
}

#[test]
#[ignore = "requires VICTORY_D3D12_WARP=1, VICTORY_PAGE_LOTS=1 and VICTORY_SHADER_PAGES=1"]
fn paged_and_legacy_share_title_buffer() {
    let host = crate::host::host().expect("WARP device");
    assert!(host.is_software() && pages::enabled());
    let queue = crate::queue::page_test_queue();
    let execute = crate::object::slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50);
    let memory = TitleMemory::new();
    let heap = descriptor::page_test_heap(memory.at(3), 4);
    let slot = |page: usize| memory.at(3) + ((page + 1) * 32) as u64;
    let resource = [1, 0, 0, 0, PAGE as u32, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
    for page in 0..3 {
        let at = memory.at(page);
        let mut uav = [0; 16];
        uav[0] = 39; // R32_TYPELESS
        uav[1] = 1; // buffer
        uav[4] = PAGE as u32 / 4;
        uav[8] = 1; // raw
        uav[10] = at as u32;
        uav[11] = (at >> 32) as u32;
        descriptor::create_placed_uav(std::ptr::null(), &resource, &uav, slot(page));
    }
    let code = copy_shader();
    let legacy = pipeline::page_test_pipeline(&code, true);
    let paged = pipeline::page_test_pipeline(&code, false);
    let record = |commands: &[(This, usize, usize)],
                  wait: Option<&std::sync::atomic::AtomicU32>| {
        let mut list = boxed(0, std::ptr::null(), false);
        let this: This = std::ptr::from_mut(&mut *list).cast();
        if let Some(wait) = wait {
            wait_for(this, std::ptr::from_ref(wait) as u64, 7, 1, false);
        }
        state::heaps(this, 1, &heap);
        for &(pipeline, from, to) in commands {
            set_pipeline(this, pipeline);
            state::compute_view(this, 0, memory.at(from));
            state::compute_table(this, 1, slot(to));
            state::dispatch(this, 1, 1, 1);
        }
        assert_eq!(close(this), S_OK);
        list
    };
    let send = |commands: &[(This, usize, usize)], expected_parts: usize| {
        let mut list = record(commands, None);
        assert_eq!(list.earlier.len() + 1, expected_parts);
        let this: This = std::ptr::from_mut(&mut *list).cast();
        execute(queue, 1, &this);
    };
    let submit = |commands: &[(This, usize, usize)], expected_parts: usize| {
        send(commands, expected_parts);
        crate::queue::before_sync();
        crate::host::settle_for_fence();
        [memory.read(0), memory.read(1), memory.read(2)]
    };
    let seed = |value| {
        memory.write(0, value);
        memory.write(1, 5);
        memory.write(2, 6);
    };
    seed(23);
    assert_eq!(submit(&[(paged, 0, 1)], 1), [23, 23, 6]);
    for i in [0, 1] {
        assert!(shadow::exact_readonly(memory.at(i), PAGE as u64).is_none());
    }
    assert_eq!(submit(&[(legacy, 1, 2)], 1), [23, 23, 23]);
    let check = |first, second| {
        let order = if first == paged {
            "paged then legacy"
        } else {
            "legacy then paged"
        };
        seed(71);
        let today = submit(&[(legacy, 0, 1), (legacy, 1, 2)], 1);
        assert_eq!(today, [71, 71, 71]);
        seed(71);
        assert_eq!(
            submit(&[(first, 0, 1), (second, 1, 2)], 2),
            today,
            "{order} in one title list"
        );
        seed(71);
        send(&[(first, 0, 1)], 1);
        assert_eq!(
            submit(&[(second, 1, 2)], 1),
            today,
            "{order} in successive submissions"
        );
    };
    check(paged, legacy);
    check(legacy, paged);

    // Keep an old legacy shadow of B, then write B through the page table
    // across paged-only frames. B's first later legacy refresh must see it.
    for n in 100..103 {
        crate::frame::wait(
            std::ptr::null(),
            0,
            0,
            std::ptr::null(),
            2,
            std::ptr::null_mut(),
        );
        memory.write(0, n);
        assert_eq!(submit(&[(paged, 0, 1)], 1)[1], n);
    }
    assert_eq!(submit(&[(legacy, 1, 2)], 1), [102, 102, 102]);

    // Both backing changes must stay behind a title wait, including when
    // the configured wait policy holds a whole list or submission.
    if std::env::var_os("VICTORY_QUEUE_WAIT").is_none_or(|v| v != "0") {
        seed(131);
        let gate = std::sync::atomic::AtomicU32::new(0);
        let mut list = record(&[(paged, 0, 1), (legacy, 1, 2)], Some(&gate));
        let this: This = std::ptr::from_mut(&mut *list).cast();
        execute(queue, 1, &this);
        assert_eq!(memory.read(1), 5);
        gate.store(1, std::sync::atomic::Ordering::Release);
        crate::queue::release_held(false);
        crate::queue::before_sync();
        crate::host::settle_for_fence();
        assert_eq!(memory.read(2), 131);
    }

    for object in [legacy, paged, heap, queue] {
        crate::object::slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
    }
}
