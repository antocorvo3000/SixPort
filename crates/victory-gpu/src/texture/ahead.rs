//! First uploads of indexed textures by the heap worker's COPY queue.

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

use super::{HistoryInner, Last, Staging, staging_inner, with_read};
use crate::object::This;
use crate::resource::HostTexture;

pub(super) const MAX_BYTES: u64 = 16 << 20;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    static WITH_DETILE: OnceLock<bool> = OnceLock::new();
    let requested = *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_AHEAD").is_some_and(|v| v != "0"));
    requested
        && crate::heap_worker::on()
        && crate::draw::heap_textures_on()
        && supports_detile(crate::detile::on(), *WITH_DETILE.get_or_init(|| {
            std::env::var_os("VICTORY_UPLOAD_AHEAD_WITH_DETILE").is_some_and(|v| v == "1")
        }))
}

/// The COPY queue's private staging uses CPU detiling. Direct uploads may
/// still use the GPU detiler when this combination is explicitly requested.
fn supports_detile(card_detile: bool, with_detile: bool) -> bool {
    !card_detile || with_detile
}

#[test]
fn card_detile_needs_an_explicit_copy_queue_opt_in() {
    assert!(supports_detile(false, false));
    assert!(!supports_detile(true, false));
    assert!(supports_detile(true, true));
}

const FRESH: u8 = 0;
const DIRECT: u8 = 1;
const COPYING: u8 = 2;

/// Claim a host generation before the first descriptor or direct command
/// can use it. A direct recorder only waits while a claimed copy is running.
#[derive(Default)]
pub(crate) struct FirstUse {
    state: AtomicU8,
    transfer: Mutex<()>,
}

impl FirstUse {
    fn fresh(&self) -> bool {
        self.state.load(Ordering::Acquire) == FRESH
    }

    pub(crate) fn hold_descriptor(&self, passive: bool) -> bool {
        if passive {
            return self.state.load(Ordering::Acquire) != DIRECT;
        }
        self.state
            .compare_exchange(FRESH, DIRECT, Ordering::AcqRel, Ordering::Acquire)
            == Err(COPYING)
    }

    pub(crate) fn is_held_readonly(&self, passive: bool) -> bool {
        let state = self.state.load(Ordering::Acquire);
        if passive {
            state != DIRECT
        } else {
            state == COPYING
        }
    }

    pub(crate) fn direct(&self) {
        if self.hold_descriptor(false) {
            drop(self.transfer.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }

    fn claim(&self) -> Option<CopyClaim<'_>> {
        let transfer = self.transfer.lock().unwrap_or_else(|e| e.into_inner());
        self.state
            .compare_exchange(FRESH, COPYING, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        Some(CopyClaim {
            first: self,
            _transfer: transfer,
        })
    }
}

struct CopyClaim<'a> {
    first: &'a FirstUse,
    _transfer: MutexGuard<'a, ()>,
}

impl Drop for CopyClaim<'_> {
    fn drop(&mut self) {
        self.first.state.store(DIRECT, Ordering::Release);
    }
}

/// Shapes that may be claimed for a first upload. The copy begins and
/// ends in COMMON through D3D12 promotion and decay.
pub(crate) fn eligible(copy: &HostTexture) -> bool {
    copy.state.load(Ordering::Relaxed) == 0
        && copy.tiled.is_none()
        // SAFETY: a live resource.
        && unsafe { copy.texture.GetDesc() }.Flags == D3D12_RESOURCE_FLAG_NONE
}

pub(crate) struct Uploaded {
    pub(crate) bytes: u64,
    pub(crate) recheck: Option<(u64, u64, u64)>,
}

/// Uses the same resident mip layout as a direct upload, with CPU detiling
/// into private staging. A competing direct recorder can claim the texture
/// while the worker is reading title memory.
pub(crate) fn upload(resource: This, slot: (u64, u64), recheck: bool) -> Option<Uploaded> {
    on().then(|| upload_first(resource, Some(slot), recheck))
        .flatten()
}

fn upload_first(resource: This, slot: Option<(u64, u64)>, recheck: bool) -> Option<Uploaded> {
    let copy = crate::resource::host_copy(resource)?;
    if !copy.first_use.fresh()
        || !eligible(&copy)
        || super::host_wrote(resource as usize)
        || crate::resource::alias_of(resource).is_some()
    {
        return None;
    }
    static QUEUE: OnceLock<Mutex<Option<CopyQueue>>> = OnceLock::new();
    let host = crate::host::host()?;
    let mut queue =
        QUEUE
            .get_or_init(|| {
                Mutex::new(CopyQueue::new(&host.device).inspect_err(|error| {
                tracing::warn!(%error, "could not create the texture upload COPY queue");
            }).ok())
            })
            .lock()
            .unwrap_or_else(|e| e.into_inner());
    let copy_queue = queue.as_mut()?;
    let staging = staging_inner(
        resource,
        &copy.texture,
        copy.id,
        Some(copy.first_level),
        true,
        true,
    )?;
    let size = staging.resident_size as usize;
    let (hash, print) = with_read(size, |bytes| {
        if !crate::host::try_texture_snapshot(staging.memory, bytes) {
            return None;
        }
        let mut hash = None;
        let hit = staging
            .store
            .as_ref()
            .zip(crate::texture_store::get())
            .is_some_and(|(conversion, store)| {
                let digest = blake3::hash(bytes);
                hash = Some(digest);
                staging.load_stored(store, conversion, bytes, digest)
            });
        if !hit && !staging.detile_with_judgement(bytes, &mut [0; 2]).1 {
            return None;
        }
        let print = recheck.then(|| {
            super::fingerprint_ranges(size, |from, len, hash| {
                hash.update(&bytes[from..from + len]);
            })
        });
        Some((hash.unwrap_or_else(|| blake3::hash(bytes)), print))
    })?;

    let _claim = copy.first_use.claim()?;
    if !crate::resource::is_host_current(resource, copy.id) {
        return None;
    }
    if let Err(error) = copy_queue.copy(&staging, &copy.texture) {
        tracing::warn!(%error, "could not record an upload on the texture COPY queue");
        *queue = None;
        return None;
    }
    if super::keep_hash_on() && crate::resource::is_host_current(resource, copy.id) {
        let history = super::history_for(resource as usize);
        let mut inner = history.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.host_id <= copy.id {
            *inner = HistoryInner {
                last: Last {
                    hash: Some(hash),
                    ..Last::default()
                },
                uploaded_hash: super::texture_same().then_some(hash),
                host_id: copy.id,
                uploaded_once: true,
                memory: staging.memory as usize,
                size,
                detiled: u32::MAX,
                ..HistoryInner::default()
            };
        }
    }
    crate::descriptor::uploaded_texture(&copy, slot);
    static COPIED: AtomicU64 = AtomicU64::new(0);
    let copies = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copies == 1 || copies.is_multiple_of(2048) {
        tracing::info!(
            copies,
            "indexed texture uploads completed on the COPY queue (VICTORY_UPLOAD_AHEAD=1)"
        );
    }
    Some(Uploaded {
        bytes: staging.resident_size,
        recheck: print.map(|print| (staging.memory as u64, size as u64, print)),
    })
}

struct CopyQueue {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    event: OwnedHandle,
    value: u64,
}

impl CopyQueue {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        // SAFETY: creates independent D3D12 objects and an unnamed event.
        unsafe {
            let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let allocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = OwnedHandle::from_raw_handle(CreateEventW(None, false, false, None)?.0);
            Ok(Self {
                queue,
                allocator,
                list,
                fence,
                event,
                value: 0,
            })
        }
    }

    fn copy(&mut self, staging: &Staging, texture: &ID3D12Resource) -> windows::core::Result<()> {
        // SAFETY: the previous list has completed. Both resources remain
        // alive until this list completes, including on a device failure.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            for (i, footprint) in staging.footprints.iter().enumerate() {
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: i as u32,
                    },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&*staging.buffer),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: *footprint,
                    },
                };
                self.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            }
            self.list.Close()?;
            let list = self.list.cast::<ID3D12CommandList>()?;
            let event = HANDLE(self.event.as_raw_handle());
            self.value += 1;
            self.queue.ExecuteCommandLists(&[Some(list)]);
            self.queue
                .Signal(&self.fence, self.value)
                .and_then(|()| self.fence.SetEventOnCompletion(self.value, event))
                .unwrap_or_else(|error| {
                    crate::host::fail(format_args!("texture COPY queue fence failed ({error})"))
                });
            if WaitForSingleObject(event, 10_000) != WAIT_OBJECT_0
                || self.fence.GetCompletedValue() == u64::MAX
            {
                crate::host::fail(format_args!("texture COPY queue did not complete"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
    };

    #[test]
    fn direct_and_copy_claims_exclude_each_other() {
        let direct = FirstUse::default();
        assert!(direct.hold_descriptor(true));
        assert!(!direct.hold_descriptor(false));
        assert!(direct.claim().is_none());

        let copied = FirstUse::default();
        let claim = copied.claim().unwrap();
        assert!(copied.hold_descriptor(true));
        assert!(copied.hold_descriptor(false));
        drop(claim);
        assert!(!copied.hold_descriptor(true));
        assert!(copied.claim().is_none());
    }

    #[test]
    fn copy_queue_uploads_and_preserves_the_resident_mip_offsets() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let desc = [
            3,
            0,
            0,
            0,
            256,
            0,
            256,
            0x6_0001,
            28,
            1,
            0,
            0x100 | 25,
            0,
            0,
        ];
        let size = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // The placed resource registry retains the address for this process.
        // SAFETY: a private reservation is committed below before any access.
        let memory = unsafe {
            VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>()
        };
        assert!(!memory.is_null());
        let resource = crate::resource::texture_at(memory as u64, &desc).unwrap();
        let (_, title_desc) = crate::resource::texture_memory(resource).unwrap();
        let layout = &crate::resource::texture_layout(&title_desc).unwrap().planes[0].layout;
        assert_eq!(layout.first_tail_mip, 2);
        let tail_size = layout.mips[1].offset as usize;
        // SAFETY: this is the tail of the private reservation.
        let tail = unsafe {
            assert_eq!(
                VirtualAlloc(memory.cast(), tail_size, MEM_COMMIT, PAGE_READWRITE),
                memory.cast()
            );
            std::slice::from_raw_parts_mut(memory, tail_size)
        };
        for mip in 2..6 {
            let row = 4 * (256 >> mip) as usize;
            let linear = vec![0xa0 + mip as u8; row * row / 4];
            layout
                .tile(tail, mip, 0, &linear, row, linear.len())
                .unwrap();
        }
        let copy = crate::levels::FORCE.with(|force| {
            force.set(true);
            let copy = crate::resource::host_copy(resource).unwrap();
            force.set(false);
            copy
        });
        assert_eq!(copy.first_level, 2);
        assert!(!copy.upload_visibility.ready());
        let started = std::time::Instant::now();
        let uploaded = loop {
            if let Some(uploaded) = upload_first(resource, None, true) {
                break uploaded;
            }
            // Other GPU tests can own the submission lock briefly.
            assert!(started.elapsed().as_secs() < 5);
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        assert_eq!(uploaded.bytes, tail_size as u64);
        assert_eq!(
            uploaded.recheck,
            Some((
                memory as u64,
                tail_size as u64,
                super::super::fingerprint(memory as u64, tail_size as u64)
            ))
        );
        assert!(copy.upload_visibility.ready());
        assert_eq!(copy.state.load(Ordering::Relaxed), 0);
        assert!(upload_first(resource, None, false).is_none());

        // Read the results on the direct queue, with host subresource 0
        // corresponding to title mip 2.
        let mut footprints = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 4];
        let mut bytes = 0;
        // SAFETY: a live texture and four output footprints.
        unsafe {
            host.device.GetCopyableFootprints(
                &copy.texture.GetDesc(),
                0,
                4,
                0,
                Some(footprints.as_mut_ptr()),
                None,
                None,
                Some(&mut bytes),
            );
        }
        let back = host.read_back_buffer(bytes).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        crate::list::ensure_state_copy(
            &list,
            resource,
            &copy,
            D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32,
        );
        for (index, footprint) in footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer, held through execution.
                pResource: unsafe { std::mem::transmute_copy(&back) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: *footprint,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer, held through execution.
                pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: index as u32,
                },
            };
            // SAFETY: an open list and matching subresources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
        list.close();
        host.execute(&[&list]);
        // SAFETY: the direct queue completed and the readback covers the footprints.
        unsafe {
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let data = std::slice::from_raw_parts(data.cast::<u8>(), bytes as usize);
            for (index, footprint) in footprints.iter().enumerate() {
                let f = footprint.Footprint;
                for row in 0..f.Height {
                    let start = footprint.Offset as usize + (row * f.RowPitch) as usize;
                    assert!(
                        data[start..start + f.Width as usize * 4]
                            .iter()
                            .all(|&byte| byte == 0xa2 + index as u8)
                    );
                }
            }
            back.Unmap(0, None);
        }
    }
}
