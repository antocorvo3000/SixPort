//! Dword copy-back on the flight relay. The relay owns publication order,
//! including the read-backs and signals that follow shader writes.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::shadow::Shadow;
use crate::watch::PAGE;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND").is_some_and(|v| v == "1"))
}

fn beside() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_BESIDE").is_none_or(|v| v != "0"))
}

fn taken() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_TAKEN").is_none_or(|v| v != "0"))
}

fn anytime() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_ANYTIME").is_none_or(|v| v != "0"))
}

/// Preserve the publication path for deferred/probed pages and tracked ray
/// memory, and preserve the full spans used by merge-race diagnostics.
pub(crate) fn active() -> bool {
    enabled()
        && !crate::memory::ray_memory()
        && !crate::copyback::has_active_guards()
        && !crate::copyback::defer_enabled()
        && !crate::copyback::defer_pc_enabled()
        && !crate::copyback::probe_enabled()
        && !crate::shadow::merge_race_on()
}

static BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static TAKEN: AtomicU64 = AtomicU64::new(0);

pub(crate) fn log(frames: f64) {
    if !enabled() || !crate::host::relay() {
        return;
    }
    let [direct, beside] = [0, 1].map(|i| BYTES[i].swap(0, Relaxed) as f64 / (1e6 * frames));
    let taken = TAKEN.swap(0, Relaxed) as f64 / frames;
    tracing::info!(
        "dword copy-back per frame (VICTORY_LAND=1): {beside:.2} MB beside the guards, {direct:.2} MB through title addresses, {taken:.1} card blocks kept current"
    );
}

/// Merge the same readable stretch the relay would read as one unit.
/// `parts` are the offsets the caller may take after excluding uploads.
pub(crate) fn merge(
    shadow: &Shadow,
    address: usize,
    gpu: &[u8],
    held: &mut [u8],
    parts: &[(usize, usize)],
    title: &mut Vec<u8>,
) -> usize {
    if parts.is_empty() {
        return 0;
    }
    title.resize(gpu.len(), 0);
    if beside()
        && let Some(((written, failed), aliases)) =
            crate::inplace::with_landing_view(address, gpu.len(), anytime(), |view| {
                if !crate::plaincopy::copy_landing(
                    title.as_mut_ptr(),
                    view as *const u8,
                    title.len(),
                ) {
                    return None;
                }
                let mut written = 0;
                let mut failed = Vec::new();
                merge_parts(address, gpu, held, parts, title, |offset, bytes| {
                    let complete = crate::plaincopy::copy_landing(
                        (view + offset) as *mut u8,
                        bytes.as_ptr(),
                        bytes.len(),
                    );
                    crate::copyback::note_copyback_write(address + offset, bytes.len());
                    if complete {
                        written += bytes.len();
                    } else {
                        failed.push((offset, bytes.len()));
                    }
                });
                Some((written, failed))
            })
    {
        if written == 0 && failed.is_empty() {
            return 0;
        }
        let block = address / PAGE;
        let (previous, now) = crate::watch::landed_beside(block, &aliases);
        let mut repaired = 0;
        if failed.is_empty() {
            crate::descriptor::host::remapped(address, gpu.len());
            crate::watch::tell_aliases(address, gpu.len(), crate::descriptor::host::remapped);
            if taken() && aliases.as_slice() == [block] && shadow.take_landing(block, previous, now)
            {
                TAKEN.fetch_add(1, Relaxed);
            }
        } else {
            // A fault contained by the alternate view copy may have left a
            // partial store. Retry its entire run through the title address.
            crate::watch::writing(address, gpu.len());
            for (offset, len) in failed {
                let bytes = &title[offset..offset + len];
                crate::host::write_mapped((address + offset) as *mut u8, bytes.as_ptr(), len);
                repaired += len;
            }
        }
        BYTES[0].fetch_add(repaired as u64, Relaxed);
        BYTES[1].fetch_add(written as u64, Relaxed);
        return written + repaired;
    }

    if !crate::host::read_raw(address as *const u8, title) {
        // A discarded card fetch still advances its CPU reference. A PC
        // shadow retains its snapshot for the next flight to look at again.
        if shadow.carded() {
            for &(lo, hi) in parts {
                held[lo..hi].copy_from_slice(&gpu[lo..hi]);
            }
        }
        return 0;
    }
    let mut written = 0;
    merge_parts(address, gpu, held, parts, title, |offset, bytes| {
        if written == 0 {
            crate::watch::writing(address, gpu.len());
        }
        let dst = address + offset;
        crate::host::write_mapped(dst as *mut u8, bytes.as_ptr(), bytes.len());
        crate::copyback::note_copyback_write(dst, bytes.len());
        written += bytes.len();
    });
    BYTES[0].fetch_add(written as u64, Relaxed);
    written
}

fn merge_parts(
    address: usize,
    gpu: &[u8],
    held: &mut [u8],
    parts: &[(usize, usize)],
    title: &mut [u8],
    mut publish: impl FnMut(usize, &[u8]),
) {
    for &(lo, hi) in parts {
        dword_runs(
            address + lo,
            &gpu[lo..hi],
            &mut held[lo..hi],
            &mut title[lo..hi],
            |offset, bytes| {
                publish(lo + offset, bytes);
            },
        );
    }
}

/// Publish contiguous changed dwords. At a range boundary the run is
/// clipped to the caller's span. A dword takes GPU bytes only where those
/// bytes differ from the reference, preserving the title's other bytes.
fn dword_runs(
    address: usize,
    gpu: &[u8],
    held: &mut [u8],
    title: &mut [u8],
    mut publish: impl FnMut(usize, &[u8]),
) {
    let mut at = 0;
    while let Some(diff) = crate::shadow::first_difference(&gpu[at..], &held[at..]) {
        at += diff;
        let within_word = (address + at) % 4;
        if within_word <= at && gpu.len() - (at - within_word) >= 4 {
            at -= within_word;
        }
        let run = at;
        while at < gpu.len() {
            let width = if (address + at).is_multiple_of(4) && gpu.len() - at >= 4 {
                4
            } else {
                1
            };
            let end = at + width;
            let mut changed = false;
            for i in at..end {
                if gpu[i] != held[i] {
                    held[i] = gpu[i];
                    changed |= title[i] != gpu[i];
                    title[i] = gpu[i];
                }
            }
            if !changed {
                if run < at {
                    publish(run, &title[run..at]);
                }
                at = end;
                break;
            }
            at = end;
            if at == gpu.len() {
                publish(run, &title[run..at]);
            }
        }
    }
}

#[cfg(test)]
mod tests;
