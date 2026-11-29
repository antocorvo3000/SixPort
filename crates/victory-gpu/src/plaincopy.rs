//! What shaders wrote, put back into title memory in place, with a way
//! back when a page cannot be written (`VICTORY_COPY_PLAIN=1`; off by
//! default).
//!
//! Every write of host memory into title memory (`crate::host::write_mapped`,
//! what shaders wrote put back after a submission) goes through the kernel
//! (`NtWriteVirtualMemory` on our own process): the title unmaps and remaps
//! its memory, and a write in place of a page that is gone is an access
//! violation where the kernel's write fails instead. It costs what a system
//! call that locks and probes every page costs.
//!
//! Here the write is one `rep movsb` in a function of ours that uses no
//! stack. An exception handler, first in the line, looks at every fault:
//! one that happened at exactly that instruction (a page not there, closed
//! to writes, a write watch guard of ours, a copy-back page not brought in)
//! continues at the function's other exit, which returns 0, and the caller
//! writes through the kernel as before. So no other handler of ours ever
//! sees these writes: a guarded block is not taken for the title's write,
//! a copy-back page is not brought in by them. The callers open the guards
//! of what they write first (`crate::watch::writing`), as for the kernel.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    ".globl victory_write_guarded",
    ".globl victory_write_guarded_at",
    ".globl victory_write_guarded_fault",
    "victory_write_guarded:",
    // rcx: to, rdx: from, r8: bytes. rsi and rdi are the caller's: kept in
    // r9 and r10, which are ours to use, so nothing is on the stack.
    "    mov r9, rsi",
    "    mov r10, rdi",
    "    mov rdi, rcx",
    "    mov rsi, rdx",
    "    mov rcx, r8",
    "victory_write_guarded_at:",
    "    rep movsb",
    "    mov rsi, r9",
    "    mov rdi, r10",
    "    mov eax, 1",
    "    ret",
    "victory_write_guarded_fault:",
    "    mov rsi, r9",
    "    mov rdi, r10",
    "    xor eax, eax",
    "    ret",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn victory_write_guarded(to: *mut u8, from: *const u8, len: usize) -> u32;
    static victory_write_guarded_at: u8;
    static victory_write_guarded_fault: u8;
}

/// Whether writes into title memory are made in place
/// (`VICTORY_COPY_PLAIN=1`; off by default).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(target_arch = "x86_64") && std::env::var_os("VICTORY_COPY_PLAIN").is_none_or(|v| v != "0");
        if on {
            install();
            tracing::info!(
                "what shaders wrote is put back into title memory in place, with the kernel's write behind it for a \
                 page that cannot be written (VICTORY_COPY_PLAIN=1)"
            );
        }
        on
    })
}

/// Writes made in place, their bytes, and the writes that met a page they
/// could not write (and went to the kernel's write), since the last line.
static COUNT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The handler that turns a fault inside [`guarded_write`] into its return
/// of false; put first in the line, once, after our write watch's handler
/// (so it comes before it).
#[cfg(target_arch = "x86_64")]
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_GUARD_PAGE, EXCEPTION_IN_PAGE_ERROR};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and the
        // context it will continue with.
        let (r, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
        if context.Rip != (&raw const victory_write_guarded_at) as u64 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
            || r.ExceptionCode == EXCEPTION_IN_PAGE_ERROR
            || r.ExceptionCode == EXCEPTION_GUARD_PAGE
        {
            context.Rip = (&raw const victory_write_guarded_fault) as u64;
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        EXCEPTION_CONTINUE_SEARCH
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // The write watch's handler first, so that this one, added after
        // it, is called before it.
        crate::watch::install_veh();
        // SAFETY: a handler that reads the record it is given and moves
        // only its own instruction's context.
        unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
    });
}

#[cfg(not(target_arch = "x86_64"))]
fn install() {}

/// Writes `len` bytes of host memory `from` into title memory `to` in
/// place; false if a page of the destination could not be written (then
/// some of `to` may have been written).
#[cfg(target_arch = "x86_64")]
fn guarded_write(to: *mut u8, from: *const u8, len: usize) -> bool {
    install();
    // SAFETY: `from` is the caller's readable host memory of `len` bytes; a
    // destination page that cannot be written ends the write with 0
    // instead of a fault ([`install`]).
    unsafe { victory_write_guarded(to, from, len) != 0 }
}

#[cfg(not(target_arch = "x86_64"))]
fn guarded_write(_: *mut u8, _: *const u8, _: usize) -> bool {
    false
}

/// Fault-contained transfer between relay scratch memory and a section view.
/// The caller keeps the view alive. On failure the destination may be partial.
pub(crate) fn copy_landing(to: *mut u8, from: *const u8, len: usize) -> bool {
    guarded_write(to, from, len)
}

/// With [`on`]: writes host memory at `from` into title memory at `to` in
/// place; false if it is off or a destination page could not be written
/// (the caller then writes through the kernel, as before: what was written
/// here is written again).
pub(crate) fn write(to: *mut u8, from: *const u8, len: usize) -> bool {
    if !on() {
        return false;
    }
    let whole = guarded_write(to, from, len);
    if whole {
        COUNT[0].fetch_add(1, Relaxed);
        COUNT[1].fetch_add(len as u64, Relaxed);
    } else {
        COUNT[2].fetch_add(1, Relaxed);
    }
    whole
}

/// With the frame line, when [`on`]: the writes in place per frame over
/// `frames`.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let [writes, bytes, gone] = [0, 1, 2].map(|i| COUNT[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "writes of what shaders wrote into title memory made in place per frame (VICTORY_COPY_PLAIN=1): {writes:.0}, \
         {:.1} MB; {gone:.1} met a page they could not write and went through the kernel's write",
        bytes / 1e6
    );
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    const PAGE: usize = 4096;

    /// Page 0 writable, page 1 not committed, page 2 read-only: a write in
    /// page 0 is whole; one that runs into page 1, or one into page 2, ends
    /// with false and the thread goes on.
    #[test]
    fn a_readonly_or_unmapped_destination_ends_the_write_without_a_fault() {
        // SAFETY: memory of the test's own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as *mut u8;
        assert!(!base.is_null());
        // SAFETY: pages of that reservation.
        assert!(!unsafe { VirtualAlloc(base.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        assert!(!unsafe { VirtualAlloc(base.wrapping_add(2 * PAGE).cast(), PAGE, MEM_COMMIT, PAGE_READONLY) }.is_null());
        let src = vec![0x5Au8; 2 * PAGE];
        assert!(guarded_write(base, src.as_ptr(), PAGE));
        // SAFETY: committed and readable.
        assert!(unsafe { std::slice::from_raw_parts(base, PAGE) }.iter().all(|&b| b == 0x5A));
        assert!(!guarded_write(base.wrapping_add(PAGE / 2), src.as_ptr(), PAGE));
        assert!(!guarded_write(base.wrapping_add(2 * PAGE), src.as_ptr(), 16));
        // The registers the caller owns came back: this still works.
        assert!(guarded_write(base, src.as_ptr(), PAGE));
        assert!(guarded_write(base, src.as_ptr(), 0));
        // SAFETY: the test's reservation.
        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    }
}
