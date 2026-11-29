//! Uploads for card copies that do not yet need a CPU reference.

use super::*;
use crate::shadow::Shadow;
use std::collections::BTreeMap;

const BLOCK: usize = 1 << 20;

struct Block {
    buffer: ID3D12Resource,
    mapped: usize,
    cap: u64,
    used: usize,
}

#[derive(Clone, Copy)]
struct Patch {
    to: usize,
    block: usize,
    source: usize,
}

#[derive(Default)]
struct Ranges(BTreeMap<usize, Patch>);

impl Ranges {
    /// Keep the last refresh of each byte, as with a single shared mapping.
    fn insert(&mut self, from: usize, patch: Patch) {
        while let Some((&old_from, &old)) = self.0.range(..patch.to).next_back() {
            if old.to <= from {
                break;
            }
            self.0.remove(&old_from);
            if old.to > patch.to {
                self.0.insert(
                    patch.to,
                    Patch {
                        source: old.source + patch.to - old_from,
                        ..old
                    },
                );
            }
            if old_from < from {
                self.0.insert(old_from, Patch { to: from, ..old });
                break;
            }
        }
        self.0.insert(from, patch);
    }
}

struct Destination {
    shadow: Arc<Shadow>,
    ranges: Ranges,
}

/// One submission's upload sources. Kept by its card plan through the fence.
#[derive(Default)]
pub(super) struct Upload {
    blocks: Vec<Block>,
    destinations: BTreeMap<u64, Destination>,
}

// Only the submission holding Host::submitted refreshes shadows, and it
// joins all its refresh workers before taking their uploads.
static PENDING: Mutex<Option<Upload>> = Mutex::new(None);

pub(crate) fn stage(shadow: Arc<Shadow>, from: usize, to: usize) {
    let len = to - from;
    let offset = from - shadow.start as usize;
    let mapped = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let upload = pending.get_or_insert_with(Upload::default);
        reserve_slice(upload, &shadow, offset, len)
    };
    // This worker owns the slice and the submission waits for the copy.
    // Read here, while the refresh's title memory is still current.
    copy_mapped_raw(mapped, from as *const u8, len, false);
}

pub(crate) fn stage_batch(shadow: &Arc<Shadow>, ranges: &[(usize, usize)]) {
    if ranges.is_empty() {
        return;
    }
    let start = shadow.start as usize;
    let mut copies: Vec<(*mut u8, *const u8, usize)> = Vec::with_capacity(ranges.len());
    {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let upload = pending.get_or_insert_with(Upload::default);
        for &(from, to) in ranges {
            if from >= to {
                continue;
            }
            let len = to - from;
            let mapped = reserve_slice(upload, shadow, from - start, len);
            copies.push((mapped, from as *const u8, len));
        }
    }
    for (mapped, src, len) in copies {
        copy_mapped_raw(mapped, src, len, false);
    }
}

fn reserve_slice(upload: &mut Upload, shadow: &Arc<Shadow>, offset: usize, len: usize) -> *mut u8 {
    if upload
        .blocks
        .last()
        .is_none_or(|b| len as u64 > b.cap - b.used as u64)
    {
        let (buffer, data, cap) = host()
            .and_then(|h| h.take_upload(len.max(BLOCK) as u64))
            .unwrap_or_else(|| {
                fail(format_args!(
                    "no transient upload buffer for {len} bytes of a title copy"
                ))
            });
        upload.blocks.push(Block {
            buffer,
            mapped: data as usize,
            cap,
            used: 0,
        });
    }
    let block = upload.blocks.len() - 1;
    let b = &mut upload.blocks[block];
    let source = b.used;
    b.used += len;
    let mapped = (b.mapped + source) as *mut u8;
    upload
        .destinations
        .entry(shadow.id())
        .or_insert_with(|| Destination {
            shadow: shadow.clone(),
            ranges: Ranges::default(),
        })
        .ranges
        .insert(
            offset,
            Patch {
                to: offset + len,
                block,
                source,
            },
        );
    mapped
}

pub(super) fn take() -> Option<Upload> {
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).take()
}

impl Upload {
    pub(super) fn destinations(&self) -> impl Iterator<Item = &Arc<Shadow>> {
        self.destinations.values().map(|d| &d.shadow)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.destinations.values().all(|d| d.ranges.0.is_empty())
    }

    pub(super) fn note_sent(&self, fence: u64) {
        for target in self.destinations.values() {
            target.shadow.note_transient_upload(fence);
        }
    }

    /// SAFETY: the list is recording and this upload lives through its fence.
    pub(super) unsafe fn record(&self, list: &ID3D12GraphicsCommandList) -> u64 {
        use crate::shadow::CARD_STATS;
        let lean_merge = card_upload_lean();
        let mut bytes = 0;
        let mut runs = 0;
        let mut raw_runs = 0u64;
        for target in self.destinations.values() {
            if lean_merge {
                let mut pending_copy: Option<(usize, usize, u64, u64)> = None;
                for (&from, patch) in &target.ranges.0 {
                    let len = (patch.to - from) as u64;
                    raw_runs += 1;
                    if let Some((b, s, d, l)) = &mut pending_copy
                        && patch.block == *b
                        && patch.source == *s + *l as usize
                        && from as u64 == *d + *l
                    {
                        *l += len;
                        continue;
                    }
                    if let Some((b, s, d, l)) = pending_copy.take() {
                        // SAFETY: the source and destination slices were bounded at refresh.
                        unsafe {
                            list.CopyBufferRegion(
                                &target.shadow.buffer,
                                d,
                                &self.blocks[b].buffer,
                                s as u64,
                                l,
                            );
                        }
                        bytes += l;
                        runs += 1;
                    }
                    pending_copy = Some((patch.block, patch.source, from as u64, len));
                }
                if let Some((b, s, d, l)) = pending_copy {
                    // SAFETY: the source and destination slices were bounded at refresh.
                    unsafe {
                        list.CopyBufferRegion(
                            &target.shadow.buffer,
                            d,
                            &self.blocks[b].buffer,
                            s as u64,
                            l,
                        );
                    }
                    bytes += l;
                    runs += 1;
                }
            } else {
                for (&from, patch) in &target.ranges.0 {
                    let len = (patch.to - from) as u64;
                    // SAFETY: the source and destination slices were bounded at refresh.
                    unsafe {
                        list.CopyBufferRegion(
                            &target.shadow.buffer,
                            from as u64,
                            &self.blocks[patch.block].buffer,
                            patch.source as u64,
                            len,
                        );
                    }
                    bytes += len;
                    runs += 1;
                }
            }
        }
        if lean_merge && raw_runs > runs {
            note_transient_patch_merge(raw_runs, runs);
        }
        CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
        CARD_STATS[1].fetch_add(runs, Ordering::Relaxed);
        bytes
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        for Block {
            buffer,
            mapped,
            cap,
            ..
        } in self.blocks.drain(..)
        {
            give_upload(buffer, mapped as *mut u8, cap);
        }
    }
}

impl Host {
    /// Before any refresh or stale scan in this submission, establish the
    /// CPU reference for a copy's first possible GPU write. A forwarding
    /// destination also needs it: its card bytes can diverge from the last
    /// bytes copied on the CPU even if there is no shader write this time.
    pub(super) fn prepare_card_staging(&self, runs: &[&HostList], own: Option<&card_steps::Taken>) {
        let mut targets = BTreeMap::new();
        for list in runs {
            for step in &list.deferred().copies {
                if let Step::GpuWrite(shadow, ..) = step
                    && shadow.card_staging_needed().is_some()
                {
                    targets.entry(shadow.id()).or_insert_with(|| shadow.clone());
                }
            }
        }
        if let Some(own) = own {
            for to in own.mirror_targets() {
                if to.card_staging_needed().is_some() {
                    targets.entry(to.id()).or_insert_with(|| to.clone());
                }
            }
        }
        let mut copies = Vec::new();
        let mut wait_for = 0;
        for shadow in targets.into_values() {
            let (size, uploaded) = shadow.card_staging_needed().unwrap();
            let (buffer, data) = self.shared_buffer(size).unwrap_or_else(|| {
                fail(format_args!(
                    "no CPU reference for writable card copy #{}",
                    shadow.id()
                ))
            });
            name(&buffer, || {
                format!("title copy #{}, CPU reference", shadow.id())
            });
            if uploaded > 0 {
                wait_for = wait_for.max(uploaded);
                copies.push((shadow, buffer, data, size));
            } else {
                shadow.install_card_staging(buffer, data);
            }
        }
        if copies.is_empty() {
            return;
        }
        // Refreshes can be partial, and title memory may have changed since
        // the last refresh. Recover the card's bytes on a copy queue after
        // the transfers that produced them. Later direct work can only
        // read these buffers, so a wait ahead of that work is irrelevant.
        // SAFETY: live buffers and a fresh COPY list. The upload fence
        // orders the previous writes, which decay to COMMON. The held
        // submission lock prevents any new writes until the copy is done.
        let copied = unsafe {
            (|| -> windows::core::Result<()> {
                let ((allocator, list), copy) = RelayCopyQueue::new(&self.device)?;
                let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                list.Reset(&allocator, None)?;
                for (shadow, buffer, _, size) in &copies {
                    list.CopyBufferRegion(buffer, 0, &shadow.buffer, 0, *size);
                }
                list.Close()?;
                copy.queue.Wait(&self.fence, wait_for)?;
                copy.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                copy.queue.Signal(&fence, 1)?;
                fence.SetEventOnCompletion(1, HANDLE::default())?;
                self.device.GetDeviceRemovedReason()
            })()
        };
        if let Err(e) = copied {
            fail(format_args!(
                "could not recover writable card copies' CPU references ({e})"
            ));
        }
        for (shadow, buffer, data, _) in copies {
            shadow.install_card_staging(buffer, data);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn card_refresh_ranges_keep_the_most_recent_source_for_each_byte() {
        let mut ranges = Ranges::default();
        ranges.insert(
            10,
            Patch {
                to: 30,
                block: 0,
                source: 40,
            },
        );
        ranges.insert(
            13,
            Patch {
                to: 17,
                block: 1,
                source: 0,
            },
        );
        ranges.insert(
            15,
            Patch {
                to: 22,
                block: 2,
                source: 8,
            },
        );
        ranges.insert(
            5,
            Patch {
                to: 11,
                block: 3,
                source: 4,
            },
        );
        let actual: Vec<_> = ranges
            .0
            .iter()
            .map(|(&from, p)| (from, p.to, p.block, p.source))
            .collect();
        assert_eq!(
            actual,
            [
                (5, 11, 3, 4),
                (11, 13, 0, 41),
                (13, 15, 1, 0),
                (15, 22, 2, 8),
                (22, 30, 0, 52),
            ]
        );
    }

    #[test]
    #[ignore = "headless WARP test with card buffers and windows enabled"]
    fn card_refresh_and_first_write_preserve_bytes() {
        const CELL: usize = 4 << 20;
        const LEN: usize = 2 << 20;
        const WRITE_WATCH: u32 = 0x20_0000;
        let host = host().expect("WARP device");
        assert!(host.is_software());
        let lean = crate::shadow::card_staging_lean();
        // Two separate title cells, both kept alive through the submissions.
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                3 * CELL,
                MEM_RESERVE | MEM_COMMIT | WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(memory, 0);
        let start = memory.next_multiple_of(CELL);
        let window = start + CELL;
        crate::shadow::register(1, start as u64, LEN as u64);
        let buffer = crate::shadow::find(start as u64, LEN as u64).unwrap();
        let loose = crate::shadow::find(window as u64, 16).unwrap();
        assert!(buffer.carded() && loose.carded() && loose.is_window());
        assert_eq!(
            buffer.card_staging_needed(),
            lean.then_some((LEN as u64, 0))
        );
        assert_eq!(
            loose.card_staging_needed(),
            lean.then_some((CELL as u64, 0))
        );

        let (out, read) = host.shared_buffer(64).unwrap();
        let init = host.new_list().unwrap();
        for (shadow, title) in [(&buffer, start), (&loose, window)] {
            // SAFETY: these bytes are in the private title allocation.
            unsafe { (title as *mut u8).add(4).write_bytes(0x31, 12) };
            shadow.refresh(&init, (title + 4) as u64, 12);
            init.defer(move || {
                // `defer` flushes earlier refreshes. Only bytes in the
                // later refresh should reach the card with this value.
                unsafe { (title as *mut u8).add(7).write_bytes(0x52, 8) };
            });
            shadow.refresh(&init, (title + 7) as u64, 3);
        }
        // SAFETY: the resources are kept through execution, with disjoint
        // copy destinations.
        unsafe {
            init.list.CopyBufferRegion(&out, 0, &buffer.buffer, 0, 16);
            init.list.CopyBufferRegion(&out, 16, &loose.buffer, 0, 16);
        }
        init.close();
        host.execute(&[&init]);
        let expected = [
            0, 0, 0, 0, 0x31, 0x31, 0x31, 0x52, 0x52, 0x52, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31,
        ];
        assert_eq!(unsafe { std::slice::from_raw_parts(read, 16) }, expected);
        assert_eq!(
            unsafe { std::slice::from_raw_parts(read.add(16), 16) },
            expected
        );
        assert_eq!(
            buffer
                .card_staging_needed()
                .is_some_and(|(size, fence)| size == LEN as u64 && fence > 0),
            lean
        );

        if lean {
            // A clean watched page needs no upload, and writes on one
            // page leave the neighbouring page out of the next upload.
            let refresh_pages = || {
                let list = host.new_list().unwrap();
                let page = crate::watch::PAGE;
                loose.refresh(&list, (window + page) as u64, (2 * page) as u64);
                list.close();
                let counter = &crate::shadow::CARD_STATS[0];
                let before = counter.load(Ordering::Relaxed);
                host.execute(&[&list]);
                (counter.load(Ordering::Relaxed) - before) as usize
            };
            let page = crate::watch::PAGE;
            // Fault the pages in before taking the initial watch reading.
            unsafe { ((window + page) as *mut u8).write_bytes(0x68, 2 * page) };
            assert_eq!(refresh_pages(), 2 * page);
            assert!(loose.is_clean_since_update(window + page, window + 3 * page));
            assert_eq!(refresh_pages(), 0);
            unsafe { ((window + page) as *mut u8).write(0x94) };
            assert_eq!(refresh_pages(), page);
        }

        let (source, data) = host.upload_buffer(1).unwrap();
        let writer = host.new_list().unwrap();
        buffer.gpu_writes(&writer, (start + 4) as u64, 12);
        // SAFETY: one byte in the upload and in the declared write range.
        unsafe {
            data.write(0x73);
            writer
                .list
                .CopyBufferRegion(&buffer.buffer, 8, &source, 0, 1);
        }
        writer.close();
        host.execute(&[&writer]);
        assert!(buffer.card_staging_needed().is_none());
        assert_eq!(
            loose
                .card_staging_needed()
                .is_some_and(|(size, fence)| size == CELL as u64 && fence > 0),
            lean
        );
        // The CPU's edit outside the later refresh survives shader writeback.
        assert_eq!(unsafe { ((start + 8) as *const u8).read() }, 0x73);
        assert_eq!(unsafe { ((start + 12) as *const u8).read() }, 0x52);

        crate::shadow::unregister(1, start as u64);
        crate::watch::title_memory_remapped(memory, 3 * CELL);
        assert_ne!(unsafe { VirtualFree(memory as *mut _, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    #[ignore = "headless WARP test with lean card staging, late wait and relay"]
    fn card_refreshes_keep_distinct_sources_while_the_queue_is_blocked() {
        let host = host().expect("WARP device");
        assert!(host.is_software() && late() && relay() && crate::shadow::card_staging_lean());
        assert!(upload_pool_on());
        let mut title = vec![0u8; 2 << 20];
        let start = title.as_mut_ptr() as u64;
        crate::shadow::register(1, start, title.len() as u64);
        let shadow = crate::shadow::find(start, title.len() as u64).unwrap();
        assert!(shadow.card_staging_needed().is_some());
        let (out, read) = host.shared_buffer(2).unwrap();
        // SAFETY: a new queue gate, signalled by the helper below.
        let gate: ID3D12Fence =
            unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        unsafe { host.queue.Wait(&gate, 1).unwrap() };
        let (sent, pending) = std::sync::mpsc::channel();
        let release = std::thread::spawn(move || {
            let both_queued = pending
                .recv_timeout(std::time::Duration::from_secs(5))
                .is_ok();
            unsafe { gate.Signal(1).unwrap() };
            both_queued
        });

        for (i, value) in [0x16, 0xb9].into_iter().enumerate() {
            title[3] = value;
            let list = host.new_list().unwrap();
            shadow.refresh(&list, start + 3, 1);
            // SAFETY: live buffers and a distinct destination for each flight.
            unsafe {
                list.list
                    .CopyBufferRegion(&out, i as u64, &shadow.buffer, 3, 1)
            };
            list.close();
            host.execute_parts(vec![crate::list::Detached::ours(list)], vec![0], &[]);
        }
        let _ = sent.send(());
        let both_queued = release.join().unwrap();
        settle_now(WHY_SYNC);
        assert!(both_queued);
        assert_eq!(unsafe { std::slice::from_raw_parts(read, 2) }, [0x16, 0xb9]);
        let (buffer, data, cap, reused) = host.take_upload_counted(BLOCK as u64).unwrap();
        assert!(reused);
        give_upload(buffer, data, cap);
        crate::shadow::unregister(1, start);
    }

    #[test]
    fn card_staging_batch_merges_contiguous_patches_with_upload_lean() {
        let Some(host) = host() else { return };
        if !crate::shadow::cards() {
            return;
        }
        let mut title = vec![0u8; 4 * crate::watch::PAGE];
        let start = title.as_mut_ptr() as u64;
        for (i, b) in title.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37) ^ 0x5c) as u8;
        }
        crate::shadow::register(9201, start, title.len() as u64);
        let shadow = crate::shadow::find(start, title.len() as u64).unwrap();
        let ranges = [
            (start as usize, start as usize + 64),
            (start as usize + 64, start as usize + 192),
            (start as usize + 192, start as usize + 512),
            (start as usize + 1024, start as usize + 1280),
        ];

        let run_one = |lean: bool| {
            with_card_upload_lean_for_test(lean, || {
                crate::shadow::CARD_STATS[1].store(0, Ordering::Relaxed);
                stage_batch(&shadow, &ranges);
                let upload = take().expect("staged upload");
                let list = host.new_list().unwrap();
                // SAFETY: list is recording and upload lives until after execute.
                let bytes = unsafe { upload.record(&list.list) };
                assert_eq!(bytes, 512 + 256);
                let copies = crate::shadow::CARD_STATS[1].load(Ordering::Relaxed);
                list.close();
                host.execute(&[&list]);
                drop(upload);
                copies
            })
        };

        let off_copies = run_one(false);
        let on_copies = run_one(true);
        assert_eq!(off_copies, 4);
        assert_eq!(on_copies, 2, "three contiguous patches in same block must merge into 1 copy");
        crate::shadow::unregister(9201, start);
    }
}
