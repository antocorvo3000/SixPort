//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
pub mod descriptor;
#[cfg(windows)]
mod detile;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
#[cfg(windows)]
pub mod ffx;
pub mod fence;
pub mod frame;
#[cfg(windows)]
pub mod signal_wait;
#[cfg(windows)]
mod heap_worker;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod offline;
#[cfg(windows)]
pub use offline::{MemoryGate, compile_gate, memory_short, pipeline_threads, warm_threads};
mod copyback;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
pub mod pages;
#[cfg(windows)]
mod land;
#[cfg(windows)]
mod plaincopy;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod pool;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod port_cbv;
#[cfg(windows)]
pub mod port_descriptors;
#[cfg(windows)]
mod port_journal;
#[cfg(windows)]
mod levels;
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(windows)]
mod record_timing;
pub mod resource;
mod follow;
#[cfg(windows)]
mod card_ledger;
pub mod root;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod tiles;
#[cfg(windows)]
mod vram_pages;
pub mod signature;
#[cfg(windows)]
mod texture;
#[cfg(windows)]
mod texture_store;
#[cfg(windows)]
pub use texture_store::{WarmStats, use_texture_store, warm_textures, warm_textures_with};
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod refresh_split;
#[cfg(windows)]
mod writeback;
#[cfg(windows)]
mod wcskip; // VICTORY_SKIP_WC_BACK=1 (off), VICTORY_SKIP_WC_MIN_KB=1024
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::on_failure;
#[cfg(windows)]
pub use wcskip::{title_memory_piece, title_memory_reserved};
#[cfg(windows)]
pub use inplace::{page_lots, title_memory_freeing, title_memory_section, title_memory_view};
#[cfg(windows)]
pub use vram_pages::{
    cpu_wrote, ensure_cpu, note_committed, note_mapped, note_pages_freed, note_section_freed, note_unmapped, switched_on,
};
#[cfg(windows)]
pub use watch::{
    MapCall, MapRedundant, map_skip_same, page_notices_lean, set_title_memory_realizer, title_memory_call, title_memory_committed, title_memory_reading, title_memory_shown,
    title_memory_mapped, title_memory_redundant, title_memory_redundant_snapshot, title_memory_remapped,
    title_memory_remapping, title_memory_remapping_ranges, title_memory_written, title_pages_written,
    writing as kernel_will_write,
};
#[cfg(windows)]
mod ambient;
mod barriers;
