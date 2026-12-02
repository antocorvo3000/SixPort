use super::super::{Descriptors, Gpu, SLOTS, buffer, change_views};
use super::*;
use std::os::windows::io::{FromRawHandle, OwnedHandle};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, Result};

const P: u64 = PAGE as u64;

fn section_entry(page: u32) -> u32 {
    (1 << 27) | page
}

fn table(pages: &[(u64, u32)]) -> Arc<Directory> {
    let mut dir = Arc::new(Directory::new());
    for &(page, entry) in pages {
        change_views(Arc::make_mut(&mut dir), (page * P) as usize, PAGE, |_| entry);
    }
    dir
}

/// One submission's plan with the watch's answers given by `answer`.
fn step(
    cache: &mut Cache,
    snap: &Arc<Directory>,
    frame: u64,
    answer: impl Fn(u64) -> Answer,
) -> (Arc<Directory>, Vec<PageCopy>, Counts) {
    let mut counts = Counts::default();
    let gather = cache.gather(snap, frame, &mut counts);
    let (dir, copies) = cache.apply(snap, frame, gather, answer, &mut counts);
    (dir, copies, counts)
}

#[test]
fn spans_merge_and_cover() {
    let mut s = Spans::default();
    s.insert(10, 20);
    s.insert(30, 40);
    s.insert(18, 31);
    assert_eq!(s.0.len(), 1);
    assert!(s.covers(10) && s.covers(39) && !s.covers(40) && !s.covers(9));
    assert!(s.holds(12, 40) && !s.holds(12, 41));
    s.insert(40, 41);
    assert!(s.covers(40));
}

#[test]
fn a_page_written_once_is_copied_again_and_twice_in_a_row_goes_back() {
    let page = 0x1234_0000u64 / P;
    let snap = table(&[(page, section_entry(7))]);
    let mut cache = Cache::new(4, 4);
    cache.note_read(page, page + 1, 1);
    // Taken in: one copy, the table points at video memory page 0.
    let (dir, copies, counts) = step(&mut cache, &snap, 1, |_| Some((5, None)));
    assert_eq!(counts.admitted, 1);
    assert_eq!(copies, [PageCopy { slot: 0, page: 7, vram: 0 }]);
    assert_eq!(lookup(&dir, page), entry_of(0));
    assert_eq!(entry_of(0) >> 27, FIRST_SLOT + 1);
    // Not written: nothing copied, the same table.
    let (again, copies, _) = step(&mut cache, &snap, 2, |_| Some((6, Some(5))));
    assert!(copies.is_empty());
    assert!(Arc::ptr_eq(&dir, &again));
    // Written after the copy's asking: copied again.
    let (_, copies, counts) = step(&mut cache, &snap, 3, |_| Some((7, Some(6))));
    assert_eq!((counts.recopied, copies.len()), (1, 1));
    // Written again in the next frame: back to its section, kept there.
    let (dir, copies, counts) = step(&mut cache, &snap, 4, |_| Some((8, Some(8))));
    assert_eq!(counts.evicted_cpu, 1);
    assert!(copies.is_empty());
    assert_eq!(lookup(&dir, page), section_entry(7));
    cache.note_read(page, page + 1, 4 + RESCAN);
    let (dir, _, counts) = step(&mut cache, &snap, 4 + RESCAN, |_| Some((9, None)));
    assert_eq!(counts.admitted, 0);
    assert_eq!(lookup(&dir, page), section_entry(7));
    // After the cool-down it may come back.
    cache.note_read(page, page + 1, 5 + COOLDOWN + RESCAN);
    let (dir, _, counts) = step(&mut cache, &snap, 5 + COOLDOWN + RESCAN, |_| Some((10, None)));
    assert_eq!(counts.admitted, 1);
    assert_ne!(lookup(&dir, page), section_entry(7));
}

#[test]
fn a_runtime_write_or_a_remap_is_a_write() {
    let page = 0x40_0000u64 / P;
    let snap = table(&[(page, section_entry(3))]);
    let mut cache = Cache::new(4, 4);
    cache.note_read(page, page + 1, 1);
    step(&mut cache, &snap, 1, |_| Some((1, None)));
    cache.force(page, page + 1);
    let (_, copies, counts) = step(&mut cache, &snap, 5, |_| Some((2, None)));
    assert_eq!((counts.recopied, copies.len()), (1, 1));
    // Remapped to another page: the copy is dropped.
    let moved = table(&[(page, section_entry(4))]);
    cache.remapped(page, 1, |_| section_entry(4));
    let (dir, copies, counts) = step(&mut cache, &moved, 9, |_| Some((3, None)));
    assert_eq!(counts.evicted_remap, 1);
    assert!(copies.is_empty() || copies.iter().all(|c| c.page == 4));
    assert_ne!(lookup(&dir, page), entry_of(0));
    // Not watched: never cached.
    let other = page + 10;
    let snap = table(&[(other, section_entry(9))]);
    cache.note_read(other, other + 1, 10);
    let (dir, copies, _) = step(&mut cache, &snap, 10, |_| None);
    assert!(copies.is_empty());
    assert_eq!(lookup(&dir, other), section_entry(9));
}

#[test]
fn pages_the_card_may_write_are_never_cached() {
    let (read, uav, alias) = (0x10_0000u64 / P, 0x20_0000u64 / P, 0x30_0000u64 / P);
    // `alias` shows the same physical page as `read`.
    let snap = table(&[
        (read, section_entry(1)),
        (uav, section_entry(2)),
        (alias, section_entry(1)),
    ]);
    let mut cache = Cache::new(8, 8);
    assert!(cache.note_writable(uav, uav + 1));
    assert!(!cache.note_writable(uav, uav + 1));
    cache.exclude(&snap, uav, uav + 1);
    cache.note_read(read, read + 1, 1);
    cache.note_read(uav, uav + 1, 1);
    let (dir, copies, _) = step(&mut cache, &snap, 1, |_| Some((1, None)));
    assert_eq!(copies.len(), 1);
    assert_eq!(lookup(&dir, uav), section_entry(2));
    assert_eq!(lookup(&dir, read), entry_of(0));
    // The card may write the same page through another address: the copy
    // goes back to its section before that submission.
    assert!(cache.note_writable(alias, alias + 1));
    cache.exclude(&snap, alias, alias + 1);
    let (dir, copies, counts) = step(&mut cache, &snap, 2, |_| Some((2, None)));
    assert_eq!(counts.evicted_card, 1);
    assert!(copies.is_empty());
    assert_eq!(lookup(&dir, read), section_entry(1));
    // A page mapped later into a writable range is excluded at its mapping.
    let late = uav + 1;
    cache.note_writable(late, late + 4);
    cache.remapped(late, 1, |_| section_entry(5));
    let other = 0x50_0000u64 / P;
    let snap = table(&[(other, section_entry(5)), (late, section_entry(5))]);
    cache.note_read(other, other + 1, 3);
    let (dir, copies, _) = step(&mut cache, &snap, 3, |_| Some((3, None)));
    assert!(copies.is_empty());
    assert_eq!(lookup(&dir, other), section_entry(5));
}

#[test]
fn full_cache_gives_idle_pages_way() {
    let mut cache = Cache::new(2, 2);
    let pages: Vec<u64> = (0..4).map(|i| 0x100 + i * 3).collect();
    let snap = table(&pages.iter().map(|&p| (p, section_entry(p as u32))).collect::<Vec<_>>());
    cache.note_read(pages[0], pages[0] + 1, 1);
    cache.note_read(pages[1], pages[1] + 1, 1);
    let (_, copies, _) = step(&mut cache, &snap, 1, |_| Some((1, None)));
    assert_eq!(copies.len(), 2);
    // Room is full and the old pages were read lately: none taken in.
    cache.note_read(pages[2], pages[2] + 1, 2);
    let (_, copies, _) = step(&mut cache, &snap, 2, |_| Some((2, None)));
    assert!(copies.is_empty());
    // Much later the old ones are idle and give way.
    let late = 3 + IDLE + RESCAN;
    cache.note_read(pages[3], pages[3] + 1, late);
    let (dir, copies, counts) = step(&mut cache, &snap, late, |_| Some((3, None)));
    assert_eq!(counts.evicted_idle, 2);
    assert_eq!(copies.len(), 2);
    assert!(is_section(lookup(&dir, pages[0])));
    assert!(!is_section(lookup(&dir, pages[3])));
}

#[test]
fn frame_line_counts() {
    let counts = Counts {
        admitted: 3,
        recopied: 1,
        evicted_cpu: 1,
        ..Counts::default()
    };
    count(&counts, 4, 2_000_000, 7);
    let f = take_frame();
    assert_eq!(
        (f.cached, f.admitted, f.recopied, f.evicted_cpu, f.bytes_up),
        (7, 3, 1, 1, 4 * P)
    );
    assert!(f.plan_ms >= 2.0);
    let f = take_frame();
    assert_eq!((f.cached, f.admitted, f.bytes_up), (7, 0, 0));
}

// WARP: the table, the copies and a shader reading through them.

struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    gpu: Gpu,
    heap: ID3D12DescriptorHeap,
    base: u32,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    output: ID3D12Resource,
    read: ID3D12Resource,
    allocator: ID3D12CommandAllocator,
    fence: ID3D12Fence,
    done: u64,
    _descriptors: Arc<Descriptors>,
}

fn dxc() -> Option<std::path::PathBuf> {
    std::env::var_os("VICTORY_PC_DXC")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            victory_shader::emit::validator::Validator::default_path()
                .map(|p| p.with_file_name("dxc.exe"))
        })
        .filter(|p| p.is_file())
}

impl Rig {
    /// A device, a table with `section` (`bytes`) in slot 0 and `vram`
    /// pages of video memory, and a shader that reads one dword through
    /// the table and, if told, stores it plus one.
    fn new(section: usize, bytes: u64, vram: u32) -> Result<Option<Self>> {
        let Some(dxc) = dxc() else {
            eprintln!("no dxc.exe; video memory page test skipped");
            return Ok(None);
        };
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("read.hlsl");
        let output = temp.path().join("read.dxil");
        std::fs::write(&source, r#"
#define ROOT "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=4, b0), UAV(u0)"
cbuffer Inputs : register(b0) { uint base, lo, hi, store; }
RWByteAddressBuffer output : register(u0);
[RootSignature(ROOT)]
[numthreads(1,1,1)]
void main() {
    uint64_t address = (uint64_t(hi) << 32) | lo;
    ByteAddressBuffer dir = ResourceDescriptorHeap[base];
    ByteAddressBuffer blocks = ResourceDescriptorHeap[base + 1];
    uint d = dir.Load(uint(address >> 30) * 4);
    uint e = blocks.Load((d - 1) * 65536 + (uint(address >> 16) & 16383) * 4);
    RWByteAddressBuffer section = ResourceDescriptorHeap[base + 2 + (e >> 27) - 1];
    uint offset = ((e & 0x7ffffff) << 16) | (lo & 65535);
    uint value = section.Load(offset);
    output.Store4(0, uint4(d, e, offset, value));
    if (store != 0) {
        section.Store(offset, value + 1);
    }
}
"#).unwrap();
        let compiled = std::process::Command::new(dxc)
            .args(["-T", "cs_6_6", "-E", "main", "-Fo"])
            .arg(&output)
            .arg(&source)
            .output()
            .unwrap();
        assert!(compiled.status.success(), "{}", String::from_utf8_lossy(&compiled.stderr));
        let shader = std::fs::read(output).unwrap();
        let device = crate::inplace::tests::warp().expect("WARP device");
        // SAFETY: objects of this test's own device.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let mut gpu = Gpu::with_vram(&device, vram)?;
            let heap: ID3D12DescriptorHeap =
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 7 + SLOTS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let descriptors = Arc::new(Descriptors {
                _heap: heap.clone(),
                first: heap.GetCPUDescriptorHandleForHeapStart().ptr + 7 * step as usize,
                step,
                base: 7,
            });
            gpu.publish_descriptors(&device, &[(section, bytes)], vec![Arc::downgrade(&descriptors)])?;
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &shader)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: shader.as_ptr().cast(),
                        BytecodeLength: shader.len(),
                    },
                    ..Default::default()
                })?;
            let mut out: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &crate::inplace::buffer_desc(16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut out,
            )?;
            let read = buffer(&device, 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE)?;
            let allocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok(Some(Self {
                device,
                queue,
                gpu,
                heap,
                base: descriptors.base,
                root,
                pso,
                output: out.unwrap(),
                read,
                allocator,
                fence,
                done: 0,
                _descriptors: descriptors,
            }))
        }
    }

    /// One submission: the table and copies of `plan`, then the shader at
    /// `address`. Its output: directory word, entry, offset, value read.
    fn submit(&mut self, dir: &Arc<Directory>, copies: &[PageCopy], address: usize, store: bool) -> Result<[u32; 4]> {
        self.gpu.prepare_with(&self.device, &self.queue, dir, copies)?;
        // SAFETY: objects of this rig; the queue is idle after each wait.
        unsafe {
            self.allocator.Reset()?;
            let list: ID3D12GraphicsCommandList =
                self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &self.allocator, &self.pso)?;
            let words = [self.base, address as u32, (address >> 32) as u32, u32::from(store)];
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetComputeRoot32BitConstants(0, 4, words.as_ptr().cast(), 0);
            list.SetComputeRootUnorderedAccessView(1, self.output.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            let copy: ID3D12GraphicsCommandList =
                self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &self.allocator, None)?;
            copy.CopyBufferRegion(&self.read, 0, &self.output, 0, 16);
            copy.Close()?;
            self.queue.ExecuteCommandLists(&[Some(copy.cast()?)]);
            self.done += 1;
            self.queue.Signal(&self.fence, self.done)?;
            let event = CreateEventW(None, false, false, None)?;
            let handle = OwnedHandle::from_raw_handle(event.0);
            self.fence.SetEventOnCompletion(self.done, event)?;
            assert_eq!(WaitForSingleObject(event, 10_000), windows::Win32::Foundation::WAIT_OBJECT_0);
            drop(handle);
            self.device.GetDeviceRemovedReason()?;
            let mut data = std::ptr::null_mut();
            self.read.Map(0, None, Some(&mut data))?;
            let out = data.cast::<[u32; 4]>().read();
            self.read.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            Ok(out)
        }
    }
}

/// One submission's plan with the real watch.
fn plan_now(cache: &mut Cache, snap: &Arc<Directory>, frame: u64) -> (Arc<Directory>, Vec<PageCopy>, Counts) {
    let mut counts = Counts::default();
    let gather = cache.gather(snap, frame, &mut counts);
    let answers = ask(&gather);
    let (dir, copies) = cache.apply(snap, frame, gather, |p| answers.get(&p).copied().flatten(), &mut counts);
    (dir, copies, counts)
}

/// Title memory: a section of two pages shown at two addresses, known to
/// the watch as title views (a write to either faults once guarded).
fn title_pages() -> (usize, usize, usize) {
    crate::watch::install_veh();
    let (section, one, two) = crate::watch::tests::two_views(2 * PAGE);
    crate::inplace::title_memory_section(section, 2 * P, true);
    (section, one, two)
}

fn drop_title_pages(section: usize, one: usize, two: usize) {
    crate::inplace::forget_title_section(section);
    crate::watch::tests::drop_views(section, &[one, two], 2 * PAGE);
}

#[test]
fn warp_cached_page_shows_the_cpu_write_at_the_next_submission() -> Result<()> {
    let (section, one, two) = title_pages();
    let Some(mut rig) = Rig::new(section, 2 * P, 4)? else {
        drop_title_pages(section, one, two);
        return Ok(());
    };
    let dword = |base: usize| (base + 124) as *mut u32;
    // SAFETY: the views are mapped until the end of the test.
    unsafe { dword(one).write_volatile(111) };
    let page = (one / PAGE) as u64;
    let snap = table(&[(page, section_entry(0)), (page + 1, section_entry(1))]);
    let mut cache = Cache::new(4, 4);
    cache.note_read(page, page + 1, 1);

    // Taken in: the shader reads the copy in video memory.
    let (dir, copies, counts) = plan_now(&mut cache, &snap, 1);
    assert_eq!((counts.admitted, copies.len()), (1, 1), "the page is watched and taken in");
    let out = rig.submit(&dir, &copies, one + 124, false)?;
    assert_eq!(out[1], entry_of(0));
    assert_eq!(out[3], 111);

    // Nothing written: no copy, the same answer.
    let (dir, copies, _) = plan_now(&mut cache, &snap, 2);
    assert!(copies.is_empty());
    assert_eq!(rig.submit(&dir, &copies, one + 124, false)?[3], 111);

    // The CPU writes the page (a fault on the guarded page): the next
    // submission copies it again and reads the new bytes from the copy.
    // SAFETY: as above.
    unsafe { dword(one).write_volatile(222) };
    let (dir, copies, counts) = plan_now(&mut cache, &snap, 5);
    assert_eq!(counts.recopied, 1);
    let out = rig.submit(&dir, &copies, one + 124, false)?;
    assert_eq!((out[1], out[3]), (entry_of(0), 222));

    // Written again in the next frame, through the other view of the same
    // page: back to its section, which holds the new bytes.
    // SAFETY: as above.
    unsafe { dword(two).write_volatile(333) };
    let (dir, copies, counts) = plan_now(&mut cache, &snap, 6);
    assert_eq!(counts.evicted_cpu, 1);
    let out = rig.submit(&dir, &copies, one + 124, false)?;
    assert_eq!((out[1], out[3]), (section_entry(0), 333));
    assert_eq!(cache.cached(), 0);

    drop(rig);
    drop_title_pages(section, one, two);
    Ok(())
}

#[test]
fn warp_page_the_card_writes_is_never_cached() -> Result<()> {
    let (section, one, two) = title_pages();
    let Some(mut rig) = Rig::new(section, 2 * P, 4)? else {
        drop_title_pages(section, one, two);
        return Ok(());
    };
    let page = (one / PAGE) as u64;
    // The second page is the target of an unordered access view.
    let snap = table(&[(page, section_entry(0)), (page + 1, section_entry(1))]);
    let mut cache = Cache::new(4, 4);
    cache.note_writable(page + 1, page + 2);
    cache.exclude(&snap, page + 1, page + 2);
    cache.note_read(page, page + 2, 1);
    let (dir, copies, _) = plan_now(&mut cache, &snap, 1);
    assert_eq!(copies.len(), 1, "only the read page is taken in");
    // The shader stores through the table: the bytes land in the title's page.
    // SAFETY: the views are mapped until the end of the test.
    unsafe { ((one + PAGE + 8) as *mut u32).write_volatile(41) };
    let (dir2, copies2, _) = plan_now(&mut cache, &snap, 2);
    assert!(copies2.is_empty() && Arc::ptr_eq(&dir, &dir2));
    let out = rig.submit(&dir, &copies, one + PAGE + 8, true)?;
    assert_eq!((out[1], out[3]), (section_entry(1), 41));
    // SAFETY: the card has finished; as above.
    assert_eq!(unsafe { ((two + PAGE + 8) as *const u32).read_volatile() }, 42);
    // The read page is the copy.
    let out = rig.submit(&dir, &[], one, false)?;
    assert_eq!(out[1], entry_of(0));

    drop(rig);
    drop_title_pages(section, one, two);
    Ok(())
}
