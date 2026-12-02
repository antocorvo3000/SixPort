//! Console API to WARP, with the production translator and queue.

use super::{MEM_RESERVE, PAGE_READWRITE, PAGES_64K, XMemFreePhysicalPages};
use super::{
    PAGE, XMemMapPhysicalPages, XMemVirtualAlloc, allocate, free_placeholders, map_alias,
    write_physical,
};
use std::ffi::c_void;
use std::ptr::null;
use victory_gpu::object::{HRESULT, Iid, Object, S_OK, guid};

mod program;

type This = *const Object;

// The same interface IDs and vtable calls the title uses.
const QUEUE: Iid = guid(
    0x0ec870a6,
    0x5d7e,
    0x4c22,
    [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
);
const ALLOCATOR: Iid = guid(
    0x6102dee4,
    0xaf59,
    0x4b09,
    [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
);
const LIST: Iid = guid(
    0x5b160d0f,
    0xac1b,
    0x4185,
    [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
);
const FENCE: Iid = guid(
    0x0a753dcf,
    0xc4d8,
    0x4b91,
    [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
);
const PIPELINE: Iid = guid(
    0x765a30f3,
    0xf624,
    0x4c6f,
    [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
);
const HEAP: Iid = guid(
    0x8efb471d,
    0x616c,
    0x4f49,
    [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
);
const RESOURCE: Iid = guid(
    0x696442be,
    0xa72e,
    0x4059,
    [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
);

fn slot<F: Copy>(object: This, offset: usize) -> F {
    assert!(!object.is_null());
    // SAFETY: every caller names a method and its ABI on a live console object.
    unsafe {
        let entry = *(*object.cast::<*const *const ()>()).add(offset / 8);
        std::mem::transmute_copy(&entry)
    }
}

macro_rules! call {
    ($this:expr, $offset:expr, ($($ty:ty),*) $(-> $ret:ty)?; $($arg:expr),*) => {
        slot::<extern "system" fn(This, $($ty),*) $(-> $ret)?>($this, $offset)($this, $($arg),*)
    };
}

fn create(iid: &Iid, f: impl FnOnce(*const Iid, *mut This) -> HRESULT) -> This {
    let mut object = null();
    assert_eq!(
        f(iid, &mut object),
        S_OK,
        "create {}",
        victory_gpu::object::guid_text(iid)
    );
    assert!(!object.is_null());
    object
}

fn release(object: This) {
    call!(object, 0x10, () -> u32;);
}

#[repr(C)]
struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
    address: u64,
    size: u64,
}

#[repr(C)]
struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

#[repr(C)]
struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

#[repr(C)]
struct Bytecode {
    code: *const u8,
    size: usize,
}

impl From<&[u8]> for Bytecode {
    fn from(bytes: &[u8]) -> Self {
        Self {
            code: bytes.as_ptr(),
            size: bytes.len(),
        }
    }
}

#[repr(C)]
struct ComputeDesc {
    root: This,
    shader: Bytecode,
}

#[repr(C)]
struct StreamDesc {
    size: usize,
    stream: *const u64,
}

const CHILD: &str = "VICTORY_TEST_SHADER_PAGES_CHILD";
const RESULT: &str = "SHADER_PAGES_RESULT ";

#[test]
#[ignore = "requires VICTORY_PAGE_LOTS=1, VICTORY_SHADER_PAGES=1 and VICTORY_SHADER_CENSUS=1"]
fn shader_pages_fixture_census() {
    use victory_shader::emit::{census, shader_pages_enabled, translate};

    assert!(shader_pages_enabled() && census::enabled());
    for (stage, source) in [
        ("compute", program::compute()),
        ("vertex", program::vertex()),
        ("pixel", program::pixel()),
    ] {
        let shader = translate(&source).expect("translate fixture");
        let c = census::take(&shader.dxil).expect("census for fixture DXIL");
        println!("{stage}: paged={}", shader.paged);
        for (kind, [directory, entries, data]) in census::PAGE_ACCESS_KINDS.iter().zip(c.page_ops) {
            if data > 0 {
                println!("  {kind}: directory={directory} level2={entries} data={data}");
            }
        }
    }
}

#[test]
fn warp_runtime_shader_pages_dispatch_matches_legacy() {
    compare_modes("warp_runtime_shader_pages_dispatch_matches_legacy", false);
}

#[test]
fn warp_runtime_shader_pages_draw_matches_legacy() {
    compare_modes("warp_runtime_shader_pages_draw_matches_legacy", true);
}

fn compare_modes(test: &str, graphics: bool) {
    if let Some(mode) = std::env::var_os(CHILD) {
        victory_core::logging::init("warn");
        let result = run(mode == "1", graphics);
        println!("{RESULT}{result:?}");
        return;
    }

    // The switches and the host device are process-wide OnceLocks.
    let (_, module) = module_path!().split_once("::").unwrap(); // libtest omits the crate name
    let test = format!("{module}::{test}");
    let run_mode = |mode: &str| {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &test, "--nocapture"])
            .env(CHILD, mode)
            .env("VICTORY_PAGE_LOTS", "1")
            .env("VICTORY_SHADER_PAGES", mode)
            .env("VICTORY_D3D12_WARP", "1")
            .env("VICTORY_PIPELINE_HOLD", "1")
            .output()
            .expect("start WARP test");
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            result.status.success(),
            "shader pages {mode}: {stdout}\n{stderr}"
        );
        stdout
            .lines()
            .find_map(|line| line.strip_prefix(RESULT))
            .expect("child returned GPU results")
            .to_owned()
    };
    assert_eq!(run_mode("1"), run_mode("0"));
}

fn run(paged: bool, graphics: bool) -> [u32; 16] {
    use crate::{HleResolver, HostPolicy};
    use victory_loader::{ImportResolver, Resolution};
    use victory_pe::ImportSymbol;

    assert_eq!(victory_gpu::page_lots(), 1);
    assert_eq!(victory_gpu::pages::enabled(), paged);
    let resolver = HleResolver::new(HostPolicy::none());
    let symbol = ImportSymbol::Name {
        hint: 0,
        name: "D3D12XboxCreateDevice".into(),
    };
    let Resolution::Found { address, .. } = resolver.resolve("d3d12_xs.dll", &symbol) else {
        panic!("D3D12XboxCreateDevice");
    };
    // SAFETY: the HLE export has the console device creation signature.
    let create_device: extern "system" fn(
        *const c_void,
        *const u32,
        *const Iid,
        *mut This,
    ) -> HRESULT = unsafe { std::mem::transmute(address) };
    let device = create(&victory_gpu::device::IID, |iid, out| {
        create_device(null(), &victory_gpu::device::CHECKED_VERSION, iid, out)
    });
    let queue = create(
        &QUEUE,
        |iid, out| call!(device, 0x40, (*const [u32; 4], *const Iid, *mut This) -> HRESULT; &[0; 4], iid, out),
    );
    let allocator = create(
        &ALLOCATOR,
        |iid, out| call!(device, 0x48, (u32, *const Iid, *mut This) -> HRESULT; 0, iid, out),
    );
    let fence = create(
        &FENCE,
        |iid, out| call!(device, 0x120, (u64, u32, *const Iid, *mut This) -> HRESULT; 0, 0, iid, out),
    );

    let a = allocate(4);
    let b = allocate(4);
    let scattered = [a[0], b[2], a[3], b[0], a[1], b[1]];
    // Once written, these pages keep their slices when xmem arranges the lot.
    for (index, page) in scattered.iter().enumerate() {
        assert!(write_physical(
            &[*page],
            0,
            &(index as u32 + 1).to_le_bytes()
        ));
    }
    let bytes = scattered.len() * PAGE;
    let reserve = || {
        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            bytes,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!at.is_null());
        at
    };
    let pool = reserve();
    let alias = reserve();
    assert_eq!(
        XMemMapPhysicalPages(pool, scattered.len(), scattered.as_ptr()),
        pool
    );
    let ranges = [PageRange {
        kind: 0,
        start: 0,
        count: scattered.len() as u32,
    }];
    let batch = PageBatch {
        destination: alias as u64,
        count: 1,
        ranges: ranges.as_ptr(),
    };
    assert_eq!(
        call!(queue, 0xe8, (u32, *const PageBatch, u64, u32, u32) -> HRESULT;
            1, &batch, pool as u64, scattered.len() as u32, 0),
        S_OK
    );

    let address = alias as u64;
    for (index, _) in scattered.iter().enumerate() {
        let at = alias.wrapping_byte_add(index * PAGE).cast::<u32>();
        // SAFETY: the title queue mapped each alias page from the pool.
        assert_eq!(unsafe { at.read() }, index as u32 + 1);
    }
    let cbv = address + (2 * PAGE - 256) as u64;
    let root_cbv = address + (2 * PAGE + 256) as u64;
    let structured = address + (3 * PAGE - 8) as u64;
    let typed = address + (3 * PAGE + 256) as u64;
    let output = address + (5 * PAGE - 16) as u64;
    let root_buffer = create(&RESOURCE, |iid, out| {
        call!(device, 0x428, (u64, *const BufferDesc, u32, *const c_void, *const Iid, *mut This) -> HRESULT;
            root_cbv, &buffer_desc(256), 0, null(), iid, out)
    });

    // Slot 0 is unused so both root table offsets and heap addresses matter.
    let heap_desc = HeapDesc {
        kind: 0,
        count: 5,
        flags: 1,
        nodes: 0,
        address,
        size: 5 * 32,
    };
    let heap = create(
        &HEAP,
        |iid, out| call!(device, 0x70, (*const HeapDesc, *const Iid, *mut This) -> HRESULT; &heap_desc, iid, out),
    );
    let sampler_desc = HeapDesc {
        kind: 1,
        count: 1,
        flags: 1,
        nodes: 0,
        address: 0,
        size: 0,
    };
    let sampler_heap = create(
        &HEAP,
        |iid, out| call!(device, 0x70, (*const HeapDesc, *const Iid, *mut This) -> HRESULT; &sampler_desc, iid, out),
    );
    let heaps = [heap, sampler_heap];
    let start = call!(heap, 0x50, () -> u64;);
    assert_eq!(start, address);
    let cbv_desc = [cbv as u32, (cbv >> 32) as u32, 512, 0];
    call!(device, 0x88, (*const [u32; 4], u64); &cbv_desc, start + 32);
    for (index, backing, width, mut view) in [
        (
            2,
            structured,
            16,
            [0, 1, 0x1688, 0, 0, 0, 2, 8, 0, 0, 0, 0, 0, 0, 0, 0],
        ),
        (
            3,
            typed,
            8,
            [28, 1, 0x1688, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ),
        (
            4,
            output,
            64,
            [39, 1, 0, 0, 16, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        ),
    ] {
        (view[10], view[11]) = (backing as u32, (backing >> 32) as u32);
        let method = if index == 4 { 0x238 } else { 0x230 };
        call!(device, method, (*const BufferDesc, *const [u32; 16], u64);
            &buffer_desc(width), &view, start + 32 * index);
    }
    for index in 1..=4 {
        // SAFETY: xmem mapped the heap's backing in both views.
        let format = unsafe { ((pool as u64 + 32 * index + 28) as *const u32).read() };
        assert_eq!(
            format != 0,
            paged,
            "console buffer descriptor in slot {index}"
        );
    }

    let write = |at, values: &[u32]| {
        let data: Vec<_> = values.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert!(write_physical(&scattered, (at - address) as usize, &data));
    };
    write(structured, &[31, 32, 41, 42]);
    write(typed, &[0x00ff_00ff, 0xff00_ff00]);

    write(cbv + 248, &[11, 12, 13, 14]);
    write(root_cbv, &[23]);
    let mut initial = [0xfeed_beef; 16];
    initial[13] = 19;
    write(output, &initial);

    let pipeline = create_pipeline(device, graphics);
    let list = create(&LIST, |iid, out| {
        call!(device, 0x60, (u32, u32, This, This, *const Iid, *mut This) -> HRESULT;
            0, 0, allocator, pipeline, iid, out)
    });
    call!(list, 0x100, (u32, *const This); heaps.len() as u32, heaps.as_ptr());
    let table_method = if graphics { 0x120 } else { 0x118 };
    for root_slot in 1..=4 {
        call!(list, table_method, (u32, u64); root_slot, start + 32 * u64::from(root_slot));
    }
    let root_method = if graphics { 0x150 } else { 0x148 };
    call!(list, root_method, (u32, u64); 0, root_cbv);
    let binds = victory_gpu::pages::bind_counts_for_test();
    if graphics {
        call!(list, 0xa0, (u32); 1);
        call!(list, 0xa8, (u32, *const [f32; 6]); 1, &[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        call!(list, 0xb0, (u32, *const [i32; 4]); 1, &[0, 0, 1, 1]);
        call!(list, 0x60, (u32, u32, u32, u32); 1, 1, 0, 0);
    } else {
        call!(list, 0x70, (u32, u32, u32); 1, 1, 1);
    }
    assert_eq!(call!(list, 0x48, () -> HRESULT;), S_OK);
    call!(queue, 0x50, (u32, *const This); 1, &list);
    assert_eq!(call!(queue, 0x70, (This, u64) -> HRESULT; fence, 1), S_OK);
    assert_eq!(
        call!(fence, 0x48, (u64, *mut c_void) -> HRESULT; 1, std::ptr::null_mut()),
        S_OK,
    );
    assert_eq!(call!(fence, 0x40, () -> u64;), 1);
    if paged {
        assert_eq!(
            victory_gpu::pages::bind_counts_for_test(),
            [binds[0] + 1, binds[1]],
            "the title command must use the paged pipeline"
        );
    }
    // SAFETY: the fence completed; read GPU results through the pool's other alias.
    let result = unsafe { ((pool as u64 + output - address) as *const [u32; 16]).read() };
    let mut expected = initial;
    expected[2..14].copy_from_slice(&[
        11,
        12,
        13,
        14,
        23,
        42,
        0,
        1.0f32.to_bits(),
        0,
        1.0f32.to_bits(),
        19,
        26,
    ]);
    assert_eq!(result, expected, "graphics={graphics}, paging={paged}");

    for object in [
        list,
        pipeline,
        root_buffer,
        sampler_heap,
        heap,
        fence,
        allocator,
        queue,
        device,
    ] {
        release(object);
    }
    for base in [alias, pool] {
        assert!(map_alias(base as u64, 0, bytes as u64));
        free_placeholders(base, bytes);
    }
    assert_eq!(XMemFreePhysicalPages(a.len(), a.as_ptr()), 1);
    assert_eq!(XMemFreePhysicalPages(b.len(), b.as_ptr()), 1);
    result
}

fn create_pipeline(device: This, graphics: bool) -> This {
    if !graphics {
        let cs = program::compute();
        let desc = ComputeDesc {
            root: null(),
            shader: cs.as_slice().into(),
        };
        return create(
            &PIPELINE,
            |iid, out| call!(device, 0x58, (*const ComputeDesc, *const Iid, *mut This) -> HRESULT; &desc, iid, out),
        );
    }
    let vs = program::vertex();
    let ps = program::pixel();
    // The pixel shader writes to its UAV. The pipeline has no depth or color target.
    let stream = [
        1,
        vs.as_ptr() as u64,
        vs.len() as u64,
        2,
        ps.as_ptr() as u64,
        ps.len() as u64,
        14 | 1 << 32, // point topology
        11,
        8 << 32,
        0xffff << 32, // depth off, comparison ALWAYS, stencil masks
        1 | 1 << 32,
        1 | 8 << 32,
        1 | 1 << 32,
        1 | 8 << 32, // KEEP / ALWAYS
    ];
    let desc = StreamDesc {
        size: size_of_val(&stream),
        stream: stream.as_ptr(),
    };
    create(
        &PIPELINE,
        |iid, out| call!(device, 0x2b0, (*const StreamDesc, *const Iid, *mut This) -> HRESULT; &desc, iid, out),
    )
}

// The resource description contains 64-bit alignment and width fields.
#[repr(C, align(8))]
struct BufferDesc([u32; 14]);

fn buffer_desc(width: u32) -> BufferDesc {
    BufferDesc([1, 0, 0, 0, width, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0])
}
