use super::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

#[test]
fn warp_shader_page_lookup_uses_the_reserved_descriptors() -> Result<()> {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE, SEC_COMMIT,
        UnmapViewOfFile,
    };

    let dxc = std::env::var_os("VICTORY_PC_DXC")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            victory_shader::emit::validator::Validator::default_path()
                .map(|p| p.with_file_name("dxc.exe"))
        });
    let Some(dxc) = dxc.filter(|p| p.is_file()) else {
        eprintln!("no dxc.exe; SM 6.6 page lookup test skipped");
        return Ok(());
    };
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("lookup.hlsl");
    let output = temp.path().join("lookup.dxil");
    std::fs::write(&source, r#"
#define ROOT "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=3, b0), UAV(u0)"
cbuffer Inputs : register(b0) { uint base, lo, hi; }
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
    section.Store(offset, value + 1);
}
"#).unwrap();
    let compiled = std::process::Command::new(dxc)
        .args(["-T", "cs_6_6", "-E", "main", "-Fo"])
        .arg(&output)
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "{}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let shader = std::fs::read(output).unwrap();

    let device = crate::inplace::tests::warp().expect("WARP device");
    // SAFETY: the test alone owns the section, its view, and all objects on this queue.
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let size = 2 * PAGE;
        let handle = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE | SEC_COMMIT,
            0,
            size as u32,
            std::ptr::null(),
        );
        assert!(!handle.is_null());
        let section = OwnedHandle::from_raw_handle(handle);
        let view = MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, size);
        assert!(!view.Value.is_null());
        let dword = view.Value.cast::<u8>().add(PAGE + 124).cast::<u32>();
        dword.write(123_456);
        let mut gpu = Gpu::new(&device)?;
        let heap: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 7 + SLOTS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
        let descriptors = Arc::new(Descriptors {
            _heap: heap.clone(),
            first: heap.GetCPUDescriptorHandleForHeapStart().ptr
                + 7 * device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize,
            step: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
            base: 7,
        });
        gpu.publish_descriptors(
            &device,
            &[(section.as_raw_handle() as usize, size as u64)],
            vec![Arc::downgrade(&descriptors)],
        )?;
        let address = 0x7890_abcd_0000usize;
        let mut snapshot = Arc::new(Directory::new());
        let entry = (1 << 27) | 1;
        change_views(Arc::make_mut(&mut snapshot), address, PAGE, |_| entry);
        gpu.prepare(&device, &queue, &snapshot)?;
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

        let mut output: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &crate::inplace::buffer_desc(16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut output,
        )?;
        let output = output.unwrap();
        let read = buffer(
            &device,
            16,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pso)?;
        let words = [
            descriptors.base,
            (address + 124) as u32,
            (address >> 32) as u32,
        ];
        list.SetDescriptorHeaps(&[Some(heap)]);
        list.SetComputeRootSignature(&root);
        list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.Close()?;
        queue.ExecuteCommandLists(&[Some(list.cast()?)]);
        let copy: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
        copy.CopyBufferRegion(&read, 0, &output, 0, 16);
        copy.Close()?;
        queue.ExecuteCommandLists(&[Some(copy.cast()?)]);
        let done: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        queue.Signal(&done, 1)?;
        wait(&done)?;
        device.GetDeviceRemovedReason()?;
        let mut data = std::ptr::null_mut();
        read.Map(0, None, Some(&mut data))?;
        assert_eq!(
            std::slice::from_raw_parts(data.cast::<u32>(), 4),
            &[1, entry, PAGE as u32 + 124, 123_456]
        );
        read.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        assert_eq!(dword.read_volatile(), 123_457);
        assert_ne!(UnmapViewOfFile(view), 0);
        crate::inplace::forget_title_section(handle as usize);
    }
    Ok(())
}

#[test]
fn warp_page_table_orders_snapshots_around_submissions() -> Result<()> {
    let device = crate::inplace::tests::warp().expect("WARP device");
    // SAFETY: all objects belong to the same test device and direct queue.
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let done: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;

        let mut gpu = Gpu::new(&device)?;
        eprintln!(
            "WARP level 2 has {} blocks (tiled: {})",
            gpu.max_blocks, gpu.tiled_blocks
        );
        let read = buffer(
            &device,
            36,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let window = 0x3_ffff;
        let address = (window << 30) + 35 * PAGE;
        let mut first = Arc::new(Directory::new());
        change_views(Arc::make_mut(&mut first), address, PAGE, |_| (1 << 27) | 4);
        let mut second = first.clone();
        change_views(Arc::make_mut(&mut second), address, PAGE, |_| {
            (2 << 27) | 789
        });
        let mut moved = Arc::new(Directory::new());
        change_views(Arc::make_mut(&mut moved), address - (1 << 30), PAGE, |_| {
            (1 << 27) | 19
        });
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let mut lists = Vec::new();
        for i in 0..3 {
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.CopyBufferRegion(&read, i * 8, &gpu.dir, window as u64 * 4, 4);
            list.CopyBufferRegion(&read, i * 8 + 4, &gpu.blocks, 35 * 4, 4);
            list.Close()?;
            lists.push(Some(list.cast()?));
        }
        let reused: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
        reused.CopyBufferRegion(&read, 24, &gpu.dir, window as u64 * 4, 4);
        reused.CopyBufferRegion(&read, 28, &gpu.dir, (window - 1) as u64 * 4, 4);
        reused.CopyBufferRegion(&read, 32, &gpu.blocks, 35 * 4, 4);
        reused.Close()?;

        queue.Wait(&gate, 1)?;
        assert_eq!(
            gpu.prepare(&device, &queue, &first)?,
            (1, (DIR_WORDS * 4 + PAGE) as u64)
        );
        queue.ExecuteCommandLists(&lists[0..1]);
        assert_eq!(gpu.prepare(&device, &queue, &second)?, (1, 4));
        queue.ExecuteCommandLists(&lists[1..2]);
        // A held submission can run after a queue with newer mappings.
        assert_eq!(gpu.prepare(&device, &queue, &first)?, (1, 4));
        queue.ExecuteCommandLists(&lists[2..3]);
        assert_eq!(gpu.prepare(&device, &queue, &first)?, (0, 0));
        assert_eq!(
            gpu.prepare(&device, &queue, &moved)?,
            (2, (PAGE + 8) as u64)
        );
        queue.ExecuteCommandLists(&[Some(reused.cast()?)]);
        queue.Signal(&done, 1)?;
        gate.Signal(1)?;
        wait(&done)?;
        device.GetDeviceRemovedReason()?;
        let mut data = std::ptr::null_mut();
        read.Map(0, None, Some(&mut data))?;
        assert_eq!(
            std::slice::from_raw_parts(data.cast::<u32>(), 9),
            &[
                1,
                (1 << 27) | 4,
                1,
                (2 << 27) | 789,
                1,
                (1 << 27) | 4,
                0,
                1,
                (1 << 27) | 19
            ]
        );
        read.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
    }
    Ok(())
}

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    fn range(&mut self, bound: usize) -> usize {
        self.next_u32() as usize % bound
    }
}

fn readback_tables(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    gpu: &Gpu,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let block_words = gpu.slots.next as usize * BLOCK_WORDS;
    let total_words = DIR_WORDS + block_words;
    let read = buffer(
        device,
        total_words as u64 * 4,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_FLAG_NONE,
    )?;
    // SAFETY: `gpu.dir` and `gpu.blocks` (through `slots.next`) are in COMMON
    // and their backing tiles are mapped; `read` stays alive until `done`.
    unsafe {
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
        list.CopyBufferRegion(&read, 0, &gpu.dir, 0, DIR_WORDS as u64 * 4);
        if block_words != 0 {
            list.CopyBufferRegion(
                &read,
                DIR_WORDS as u64 * 4,
                &gpu.blocks,
                0,
                block_words as u64 * 4,
            );
        }
        list.Close()?;
        queue.ExecuteCommandLists(&[Some(list.cast()?)]);
        let done: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        queue.Signal(&done, 1)?;
        wait(&done)?;
        device.GetDeviceRemovedReason()?;
        let mut data = std::ptr::null_mut();
        read.Map(0, None, Some(&mut data))?;
        let slice = std::slice::from_raw_parts(data.cast::<u32>(), total_words);
        let dir = slice[..DIR_WORDS].to_vec();
        let blocks = slice[DIR_WORDS..].to_vec();
        read.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        Ok((dir, blocks))
    }
}

fn assert_tables_match_model(
    gpu: &Gpu,
    wanted: &Directory,
    dir: &[u32],
    blocks: &[u32],
    rng: &mut Rng,
) {
    assert_eq!(dir.len(), DIR_WORDS);
    for (window, &got) in dir.iter().enumerate() {
        let expected = gpu.slots.indices.get(&(window as u32)).map_or(0, |b| b + 1);
        assert_eq!(got, expected, "directory mismatch at window {window:#x}");
    }
    for (&window, block) in wanted {
        let slot = gpu.slots.indices[&window] as usize;
        let got = &blocks[slot * BLOCK_WORDS..(slot + 1) * BLOCK_WORDS];
        assert_eq!(got, &*block.words, "block mismatch for window {window:#x}");
    }
    // Verify two-level lookup for random addresses across mapped and unmapped windows.
    let windows: Vec<u32> = wanted.keys().copied().collect();
    for i in 0..256 {
        let window = if !windows.is_empty() && i % 2 == 0 {
            windows[rng.range(windows.len())]
        } else {
            (rng.next_u32() as usize % DIR_WORDS) as u32
        };
        let page = rng.range(BLOCK_WORDS);
        let d = dir[window as usize];
        let gpu_entry = if d == 0 {
            0
        } else {
            blocks[(d as usize - 1) * BLOCK_WORDS + page]
        };
        let cpu_entry = wanted.get(&window).map_or(0, |b| b.words[page]);
        assert_eq!(
            gpu_entry, cpu_entry,
            "two-level lookup mismatch at window {window:#x} page {page}"
        );
    }
}

#[test]
fn warp_random_copy_and_scatter_batches_match_cpu_model() -> Result<()> {
    let debug = std::env::var_os("VICTORY_PAGES_TEST_DEBUG").is_some_and(|v| v == "1");
    if debug {
        let mut layer: Option<ID3D12Debug> = None;
        // SAFETY: debug layer must be enabled before creating the device.
        unsafe {
            D3D12GetDebugInterface(&mut layer)?;
            layer.unwrap().EnableDebugLayer();
        }
    }
    let device = crate::inplace::tests::warp().expect("WARP device");
    let info_queue = debug.then(|| device.cast::<ID3D12InfoQueue>().expect("D3D12 info queue"));
    // SAFETY: all objects belong to this test's WARP device and queue.
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?
    };

    let mut gpu = Gpu::new(&device)?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut current = Arc::new(Directory::new());
    let entry = |rng: &mut Rng| -> u32 {
        let slot = (rng.range(SECTION_SLOTS as usize) as u32) + 1;
        let page = rng.range(SECTION_PAGES) as u32;
        (slot << 27) | page
    };

    // 1. Initial upload (copy path): 1 window, 1 entry.
    let base_window = 0x1_2345usize;
    change_views(Arc::make_mut(&mut current), base_window << 30, PAGE, |_| {
        (1 << 27) | 17
    });
    let (_, _, kind) = gpu.prepare_counted(&device, &queue, &current, &[])?;
    assert_eq!(kind, UploadKind::Copy);
    let (dir, blocks) = readback_tables(&device, &queue, &gpu)?;
    assert_tables_match_model(&gpu, &current, &dir, &blocks, &mut rng);

    // 2. Boundary check: exactly 64 non-adjacent runs stays on the copy path.
    let mut next = current.clone();
    for k in 0..64 {
        let addr = (base_window << 30) + k * 2 * PAGE;
        let val = entry(&mut rng);
        change_views(Arc::make_mut(&mut next), addr, PAGE, |_| val);
    }
    let (_, _, kind) = gpu.prepare_counted(&device, &queue, &next, &[])?;
    assert_eq!(kind, UploadKind::Copy);
    current = next;
    let (dir, blocks) = readback_tables(&device, &queue, &gpu)?;
    assert_tables_match_model(&gpu, &current, &dir, &blocks, &mut rng);

    // 3. Boundary check: 65 non-adjacent runs switches to the scatter path.
    let mut next = current.clone();
    for k in 0..65 {
        let addr = (base_window << 30) + (k * 2 + 1) * PAGE;
        let val = entry(&mut rng);
        change_views(Arc::make_mut(&mut next), addr, PAGE, |_| val);
    }
    let (_, _, kind) = gpu.prepare_counted(&device, &queue, &next, &[])?;
    assert_eq!(kind, UploadKind::Scatter);
    current = next;
    let (dir, blocks) = readback_tables(&device, &queue, &gpu)?;
    assert_tables_match_model(&gpu, &current, &dir, &blocks, &mut rng);

    // 4. Random rounds alternating few-run copy batches and many-run scatter batches.
    let candidate_windows: [usize; 10] = [
        0,
        1,
        7,
        64,
        1023,
        0x1_2345,
        0x2_0000,
        0x2_8001,
        DIR_WORDS - 2,
        DIR_WORDS - 1,
    ];
    let mut copy_batches = 0u32;
    let mut scatter_batches = 0u32;
    for round in 0..16 {
        let want_scatter = round % 2 == 1;
        let mut next = current.clone();
        if want_scatter {
            // Ensure > 64 disjoint runs on existing windows, plus optional window add/drop.
            let old_windows: Vec<u32> = current.keys().copied().collect();
            let drop_w = (old_windows.len() > 2 && rng.range(3) == 0)
                .then(|| old_windows[rng.range(old_windows.len())]);
            if let Some(dw) = drop_w {
                change_views(
                    Arc::make_mut(&mut next),
                    (dw as usize) << 30,
                    BLOCK_WORDS * PAGE,
                    |_| 0,
                );
            }
            let remaining: Vec<u32> = old_windows
                .into_iter()
                .filter(|w| Some(*w) != drop_w)
                .collect();
            let target_w = remaining[rng.range(remaining.len())] as usize;
            let stride = 3 + rng.range(7);
            let offset = rng.range(stride);
            let num_updates = 70 + rng.range(100);
            for k in 0..num_updates {
                let page = (offset + k * stride) % BLOCK_WORDS;
                let addr = (target_w << 30) + page * PAGE;
                if rng.range(5) == 0 && current[&(target_w as u32)].words[page] != 0 {
                    change_views(Arc::make_mut(&mut next), addr, PAGE, |_| 0);
                } else {
                    let val = entry(&mut rng);
                    change_views(Arc::make_mut(&mut next), addr, PAGE, |_| val);
                }
            }
            // Add up to 2 new windows and scatter into another existing window if present.
            for _ in 0..2 {
                let w = candidate_windows[rng.range(candidate_windows.len())];
                if !next.contains_key(&(w as u32)) {
                    let count = 1 + rng.range(32);
                    let start = rng.range(BLOCK_WORDS - count);
                    let val_base = entry(&mut rng);
                    change_views(
                        Arc::make_mut(&mut next),
                        (w << 30) + start * PAGE,
                        count * PAGE,
                        |i| (val_base & !0x7ff_ffff) | ((val_base + i as u32) & 0x7ff_ffff),
                    );
                }
            }
            if remaining.len() > 1 {
                let second_w = remaining[rng.range(remaining.len())] as usize;
                for _ in 0..20 {
                    let page = rng.range(BLOCK_WORDS);
                    let val = entry(&mut rng);
                    change_views(
                        Arc::make_mut(&mut next),
                        (second_w << 30) + page * PAGE,
                        PAGE,
                        |_| val,
                    );
                }
            }
        } else {
            // Few runs (<= 64): mix small scattered edits, contiguous runs, and window changes.
            if next.len() > 1 && rng.range(2) == 0 {
                let existing: Vec<u32> = next.keys().copied().collect();
                let drop_w = existing[rng.range(existing.len())];
                change_views(
                    Arc::make_mut(&mut next),
                    (drop_w as usize) << 30,
                    BLOCK_WORDS * PAGE,
                    |_| 0,
                );
            }
            let w = candidate_windows[rng.range(candidate_windows.len())];
            let edits = 1 + rng.range(16);
            for _ in 0..edits {
                let len_pages = 1 + rng.range(8);
                let start = rng.range(BLOCK_WORDS - len_pages);
                let val = entry(&mut rng);
                change_views(
                    Arc::make_mut(&mut next),
                    (w << 30) + start * PAGE,
                    len_pages * PAGE,
                    |i| (val & !0x7ff_ffff) | ((val + i as u32) & 0x7ff_ffff),
                );
            }
        }
        let (_, _, kind) = gpu.prepare_counted(&device, &queue, &next, &[])?;
        match kind {
            UploadKind::Copy => copy_batches += 1,
            UploadKind::Scatter => scatter_batches += 1,
            UploadKind::None => {}
        }
        if want_scatter {
            assert_eq!(kind, UploadKind::Scatter, "round {round} expected scatter");
        }
        current = next;
        let (dir, blocks) = readback_tables(&device, &queue, &gpu)?;
        assert_tables_match_model(&gpu, &current, &dir, &blocks, &mut rng);
    }
    assert!(copy_batches > 0 && scatter_batches > 0);

    // 5. Directory-only scatter (unmapping 65 non-adjacent windows) + slot-reuse scatter.
    let mut fresh = Gpu::new(&device)?;
    let mut many = Arc::new(Directory::new());
    for w in 0..130usize {
        let val = entry(&mut rng);
        let page = rng.range(BLOCK_WORDS);
        change_views(
            Arc::make_mut(&mut many),
            (w << 30) + page * PAGE,
            PAGE,
            |_| val,
        );
    }
    let (_, _, kind) = fresh.prepare_counted(&device, &queue, &many, &[])?;
    assert_eq!(kind, UploadKind::Copy);
    let (dir, blocks) = readback_tables(&device, &queue, &fresh)?;
    assert_tables_match_model(&fresh, &many, &dir, &blocks, &mut rng);

    // Drop 65 odd windows -> 65 disjoint directory runs (dir-only scatter).
    let mut dropped = many.clone();
    for k in 0..65usize {
        let w = k * 2 + 1;
        change_views(
            Arc::make_mut(&mut dropped),
            w << 30,
            BLOCK_WORDS * PAGE,
            |_| 0,
        );
    }
    let (_, _, kind) = fresh.prepare_counted(&device, &queue, &dropped, &[])?;
    assert_eq!(kind, UploadKind::Scatter);
    let (dir, blocks) = readback_tables(&device, &queue, &fresh)?;
    assert_tables_match_model(&fresh, &dropped, &dir, &blocks, &mut rng);

    // Re-add 65 new windows into the freed non-adjacent slots -> > 64 block runs.
    let mut refilled = dropped.clone();
    for k in 0..65usize {
        let w = 200 + k * 2;
        let val = entry(&mut rng);
        let page = rng.range(BLOCK_WORDS);
        change_views(
            Arc::make_mut(&mut refilled),
            (w << 30) + page * PAGE,
            PAGE,
            |_| val,
        );
    }
    let (_, _, kind) = fresh.prepare_counted(&device, &queue, &refilled, &[])?;
    assert_eq!(kind, UploadKind::Scatter);
    let (dir, blocks) = readback_tables(&device, &queue, &fresh)?;
    assert_tables_match_model(&fresh, &refilled, &dir, &blocks, &mut rng);

    if let Some(iq) = info_queue {
        // SAFETY: check D3D12 debug layer emitted zero errors/warnings.
        unsafe {
            let count = iq.GetNumStoredMessagesAllowedByRetrievalFilter();
            assert_eq!(count, 0, "D3D12 debug layer reported {count} messages");
        }
    }
    Ok(())
}

#[test]
fn warp_scatter_orders_around_submissions() -> Result<()> {
    let device = crate::inplace::tests::warp().expect("WARP device");
    // SAFETY: all objects belong to the same test device and direct queue.
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let done: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let mut gpu = Gpu::new(&device)?;
        let read = buffer(
            &device,
            24,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        )?;

        let window = 0x2_0000usize;
        let mut s1 = Arc::new(Directory::new());
        for k in 0..70 {
            change_views(
                Arc::make_mut(&mut s1),
                (window << 30) + k * 2 * PAGE,
                PAGE,
                |_| (1 << 27) | (k as u32 + 10),
            );
        }
        let mut s2 = s1.clone();
        change_views(Arc::make_mut(&mut s2), window << 30, PAGE, |_| {
            (2 << 27) | 999
        });
        let mut s3 = s2.clone();
        for k in 0..70 {
            change_views(
                Arc::make_mut(&mut s3),
                (window << 30) + (k * 2 + 1) * PAGE,
                PAGE,
                |_| (3 << 27) | (k as u32 + 500),
            );
        }

        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let mut lists = Vec::new();
        for i in 0..3 {
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.CopyBufferRegion(&read, i * 8, &gpu.blocks, 0, 4);
            list.CopyBufferRegion(&read, i * 8 + 4, &gpu.blocks, 4, 4);
            list.Close()?;
            lists.push(Some(list.cast()?));
        }

        queue.Wait(&gate, 1)?;
        // First prepare: 1 dir + 1 block = 2 runs (Copy). Let's pre-warm with empty block then scatter!
        let mut base = Arc::new(Directory::new());
        change_views(Arc::make_mut(&mut base), (window << 30) + 1000 * PAGE, PAGE, |_| (1 << 27) | 1);
        assert_eq!(gpu.prepare_counted(&device, &queue, &base, &[])?.2, UploadKind::Copy);

        // Now s1 has 70 scattered changes in block 0 -> Scatter!
        assert_eq!(gpu.prepare_counted(&device, &queue, &s1, &[])?.2, UploadKind::Scatter);
        queue.ExecuteCommandLists(&lists[0..1]);
        // s2 has 1 change -> Copy!
        assert_eq!(gpu.prepare_counted(&device, &queue, &s2, &[])?.2, UploadKind::Copy);
        queue.ExecuteCommandLists(&lists[1..2]);
        // s3 has 70 scattered changes -> Scatter!
        assert_eq!(gpu.prepare_counted(&device, &queue, &s3, &[])?.2, UploadKind::Scatter);
        queue.ExecuteCommandLists(&lists[2..3]);

        queue.Signal(&done, 1)?;
        gate.Signal(1)?;
        wait(&done)?;
        device.GetDeviceRemovedReason()?;

        let mut data = std::ptr::null_mut();
        read.Map(0, None, Some(&mut data))?;
        assert_eq!(
            std::slice::from_raw_parts(data.cast::<u32>(), 6),
            &[
                (1 << 27) | 10,
                0,
                (2 << 27) | 999,
                0,
                (2 << 27) | 999,
                (3 << 27) | 500,
            ]
        );
        read.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
    }
    Ok(())
}

fn wait(done: &ID3D12Fence) -> Result<()> {
    // SAFETY: an event of this test, closed after the queue signals its fence.
    unsafe {
        let event = CreateEventW(None, false, false, None)?;
        let handle = OwnedHandle::from_raw_handle(event.0);
        done.SetEventOnCompletion(1, event)?;
        assert_eq!(
            WaitForSingleObject(event, 10_000),
            windows::Win32::Foundation::WAIT_OBJECT_0
        );
        drop(handle);
    }
    Ok(())
}
