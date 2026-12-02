//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A
//!   descriptor table is the byte offset of its first descriptor in its
//!   heap: the descriptor index times 32 for CBV/SRV/UAV tables, times 16
//!   for sampler tables (the console's descriptor sizes; the code adds
//!   offsets in those units). The heap bases of dynamic resources are 0
//!   and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`, at the index the console address gives, so
//!   the host heaps keep the title's descriptor order. The root signature
//!   needs `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and
//!   `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling (added 2026-11-23): an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch** (added 2026-11-23). The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.

mod bitcode;
mod container;
#[cfg(all(test, windows))]
mod diff_tests;
#[cfg(all(test, windows))]
mod intersect_tests;
#[cfg(all(windows, any(test, feature = "host")))]
pub mod host;
mod lower;
mod own_bits;
mod rect;
mod sampler;
mod shader;
mod threading;
#[cfg(windows)]
pub mod validator;
#[cfg(all(test, windows))]
mod valu_tests;
#[cfg(all(test, windows))]
mod pages_scalar_tests;
#[cfg(all(test, windows))]
mod waterfall_tests;
#[cfg(all(test, windows))]
mod wave64_tests;
mod wave;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use bitcode::census;
pub use sampler::StaticSampler;
pub use lower::{set_host_max_wave, set_host_pixel_wave};
pub use rect::{rect_list_gs, right_angle};
pub use shader::{
    MEMORY_FAULTS, MEMORY_PAGES, PAGES_BASE_SPACE, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS,
    SLOT_MEMORY, SLOT_STRIDES,
    SLOT_STRIDES_COUNT, SLOT_TABLE_STRIDES, SLOT_VIEW_ADDRESSES, USER_DATA_SPACE, USER_DISPATCH_THREADS_X,
    USER_GROUP_BASE, USER_HEAP_ADDRESS, USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_TITLE_TABLE_OFFSET, USER_VIEW_ADDRESS,
    USER_VIEW_BIAS, VIEW_INTEGER,
    VIEW_SIGNED, VIEW_STRIDE_BITS, constants_raw, d16_int_views_on, set_view_heap_limit,
    view_heap_limit,
};
pub use lower::table_strides_on;

thread_local! {
    static SHADER_PAGES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether translation can emit shaders that use the shared page table.
pub fn shader_pages_enabled() -> bool {
    std::env::var_os("VICTORY_SHADER_PAGES").is_some_and(|v| v == "1")
        && std::env::var_os("VICTORY_PAGE_LOTS").is_some_and(|v| v == "1")
}

static SHADER_PAGES_ATOMIC64: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Records the host device's AtomicInt64OnDescriptorHeapResourceSupported bit.
pub fn set_shader_pages_atomic64(supported: bool) {
    SHADER_PAGES_ATOMIC64.store(supported, std::sync::atomic::Ordering::Relaxed);
}

fn shader_pages_atomic64() -> bool {
    SHADER_PAGES_ATOMIC64.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn shader_pages() -> bool {
    SHADER_PAGES.get()
}

pub(crate) fn with_shader_pages<T>(paged: bool, work: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            SHADER_PAGES.set(self.0);
        }
    }
    let _reset = Reset(SHADER_PAGES.replace(paged));
    work()
}

/// Optional diagnostic for ray traversal kernels. Eight u32s follow the
/// normal page fault entries in [`SLOT_FAULTS`].
pub const RAY_PROBE_HASH: &str = "f22a76fcb967ee59";
pub const RAY_PROBE_DWORDS: u32 = 8;

pub fn ray_probe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(feature = "diagnostics")
        && *ENABLED.get_or_init(|| {
            std::env::var("VICTORY_CAPTURE_RAY_INTERSECTIONS").as_deref() == Ok(RAY_PROBE_HASH)
        })
}

thread_local! {
    static RAY_PROBE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEST_RAY_SHADERS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn with_ray_probe<T>(work: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            RAY_PROBE.set(self.0);
        }
    }
    let _restore = Reset(RAY_PROBE.replace(true));
    work()
}

#[cfg(test)]
pub(crate) fn with_ray_shaders<T>(on: bool, work: impl FnOnce() -> T) -> T {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_RAY_SHADERS.set(self.0);
        }
    }
    let _restore = Reset(TEST_RAY_SHADERS.replace(Some(on)));
    work()
}

/// Whether ray-tracing shader fixes (coherent and ordered structure builders,
/// residency checks, partial thread-group masking, and dynamic descriptor
/// address tables) are active: `VICTORY_RAY_SHADERS=1` or `VICTORY_RAYS=1`
/// (default `0`).
pub fn ray_shaders() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(v) = TEST_RAY_SHADERS.get() {
        return v;
    }
    *ON.get_or_init(|| {
        fn flag(name: &str) -> Option<bool> {
            let v = std::env::var(name).ok()?;
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => Some(true),
                "0" | "false" | "off" | "no" => Some(false),
                _ => None,
            }
        }
        flag("VICTORY_RAY_SHADERS")
            .or_else(|| flag("VICTORY_RAYS"))
            .unwrap_or(false)
    })
}

/// The caller matches the diagnostic container hash before using this entry.
pub fn translate_ray_probe(container: &[u8]) -> Result<HostShader, ShaderError> {
    if ray_probe_enabled() {
        let _restore = std::mem::replace(&mut RAY_PROBE.get(), true);
        {
            struct Reset(bool);
            impl Drop for Reset {
                fn drop(&mut self) {
                    RAY_PROBE.set(self.0);
                }
            }
            let _reset = Reset(_restore);
            translate(container)
        }
    } else {
        translate(container)
    }
}

/// The loop limit without an override: 2^20.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `VICTORY_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass still runs for seconds (2^20 times a
/// 4K screen is about 10^13 iterations); a much lower limit shows whether
/// such loops are what makes a frame slow. The value is part of the
/// translation, so the shader cache must key on it (`victory-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("VICTORY_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// Which of a translated program's group barriers wait for the whole
/// group (`GroupMemoryBarrierWithGroupSync`); the others keep their memory
/// fence and lose the wait. A wait that some thread of the group never
/// reaches is undefined on the host, and NVIDIA's wait is for every
/// thread: the group stands until Windows resets the card. (The console's
/// barrier is the wave's, whatever lanes are live, and a wave that ended
/// is not waited for.) `VICTORY_GROUP_SYNC`:
/// - unset or `2`: every barrier waits, as before.
/// - `1`: the title's `s_barrier` waits only in a block every lane runs,
///   in a program no lane can be cut out of at the iteration limit.
/// - `0`: no barrier waits, neither the title's nor the ones the
///   translation adds (wave64 programs in two host waves exchange through
///   them, so such programs compute wrong values). For one run that tells
///   whether a barrier is what stops the card: with it no run can stand in
///   a barrier.
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn group_sync() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_GROUP_SYNC").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    })
}

/// The clean-up passes that run over a translated program before it is
/// written (`bitcode::opt`): a set of that module's pass bits. Every pass
/// is exact, so the switch is for telling a translator fault from a
/// clean-up fault, and for measuring what the clean-up is worth.
/// `VICTORY_SHADER_OPT`:
/// - unset: every pass.
/// - `0`: none (the module as the lowering made it).
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one).
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| parse_shader_opt(std::env::var("VICTORY_SHADER_OPT").ok().as_deref()))
}

/// Extra opt-in DXIL optimizer passes (`VICTORY_SHADER_OPT_EXTRA`):
/// - unset or `0`: none (output byte-identical to baseline).
/// - a number (decimal or `0x` hex), or `all`/`on`: bitmask of
///   `1` (`EXT_FOLD`), `2` (`MEM_FWD`), `4` (`BARRIERS`), `8` (`FAST`).
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn shader_opt_extra() -> u32 {
    #[cfg(test)]
    if let Some(passes) = TEST_SHADER_OPT_EXTRA.with(std::cell::Cell::get) {
        return passes & bitcode::opt::EXTRA_ALL;
    }
    static EXTRA: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *EXTRA.get_or_init(|| {
        parse_shader_opt_extra(std::env::var("VICTORY_SHADER_OPT_EXTRA").ok().as_deref())
    })
}

#[cfg(test)]
thread_local! {
    static TEST_SHADER_OPT_EXTRA: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
}

/// Runs `f` with `shader_opt_extra()` overridden to `passes` on the current
/// thread (tests only; restores the previous override on unwind).
#[cfg(test)]
pub(crate) fn with_shader_opt_extra<R>(passes: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_SHADER_OPT_EXTRA.set(self.0);
        }
    }
    let _reset = Reset(TEST_SHADER_OPT_EXTRA.replace(Some(passes)));
    f()
}

/// Everything a translation depends on besides the container: the
/// translator's own source (hashed at build time), the value of every
/// `VICTORY_*` switch it reads, the host facts the device hands it (widest
/// wave, view heap limit) and the settings above. The shader cache keys on
/// this instead of on the whole executable, so a rebuild that leaves the
/// translator alone keeps its translations. Call it after the device is made.
pub fn translation_fingerprint() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(env!("VICTORY_SHADER_SOURCE_HASH").as_bytes());
    out.push(u8::from(cfg!(feature = "diagnostics")));
    out.push(u8::from(cfg!(debug_assertions)));
    for name in env!("VICTORY_SHADER_SWITCHES").split(',').filter(|n| !n.is_empty()) {
        out.extend_from_slice(name.as_bytes());
        out.push(b'=');
        if let Some(value) = std::env::var_os(name) {
            out.extend_from_slice(value.as_encoded_bytes());
        }
        out.push(0);
    }
    out.extend_from_slice(&lower::host_max_wave().to_le_bytes());
    out.extend_from_slice(&shader::view_heap_limit().to_le_bytes());
    out.extend_from_slice(&loop_limit().to_le_bytes());
    out.push(group_sync());
    out.extend_from_slice(&shader_opt().to_le_bytes());
    out.extend_from_slice(&shader_opt_extra().to_le_bytes());
    let opt_flags = u16::from(smem_vector_load_on())
        | (u16::from(opt_host_tables_pure_on()) << 1)
        | (u16::from(opt_licm_on()) << 2)
        | (u16::from(opt_narrow64_bits_on()) << 3)
        | (u16::from(opt_exact_lower_on()) << 4)
        | (u16::from(opt_dead_lds_barriers_on()) << 5)
        | (u16::from(opt_readonly_loads_on()) << 6)
        | (u16::from(opt_legacy_mul_fast_on()) << 7)
        | (u16::from(opt_max_min_fast_on()) << 8)

        | (u16::from(opt_mesh_uniform_on()) << 9)
        | (u16::from(opt_mesh_exchange_on()) << 10)
        | (u16::from(opt_mesh_counts_on()) << 11);
    out.extend_from_slice(&opt_flags.to_le_bytes());
    if shader_pages_enabled() {
        out.push(u8::from(shader_pages_atomic64()));
    }
    out
}

/// Switches scanned from `victory-shader/src` that do not affect `translate()`
/// output, or whose canonical parsed value is hashed explicitly below.
fn skip_in_versioned_switches(name: &str) -> bool {
    matches!(
        name,
        "VICTORY_SHADER_CENSUS"
            | "VICTORY_WAVE_WHY"
            | "VICTORY_DESC_WHY"
            | "VICTORY_DXIL"
            | "VICTORY_WARP"
            | "VICTORY_D3D12_DEBUG"
            | "VICTORY_CONSOLE_DXC"
            | "VICTORY_PC_DXC"
            | "VICTORY_DIFF_ONLY"
            | "VICTORY_EMIT_DUMP"
            | "VICTORY_REF_PS"
            | "VICTORY_REF_VS"
            | "VICTORY_CAPTURE_RAY_INTERSECTIONS"
            | "VICTORY_SHADER_LOOP_LIMIT"
            | "VICTORY_GROUP_SYNC"
            | "VICTORY_SHADER_OPT"
            | "VICTORY_SHADER_OPT_EXTRA"
            | "VICTORY_SMEM_VECTOR_LOAD"
            | "VICTORY_OPT_HOST_TABLES_PURE"
            | "VICTORY_OPT_LICM"
            | "VICTORY_OPT_NARROW64_BITS"
            | "VICTORY_OPT_EXACT_LOWER"
            | "VICTORY_OPT_DEAD_LDS_BARRIERS"
            | "VICTORY_OPT_READONLY_LOADS"
            | "VICTORY_OPT_LEGACY_MUL_FAST"
            | "VICTORY_OPT_MAX_MIN_FAST"
            | "VICTORY_OPT_MESH_UNIFORM"
            | "VICTORY_OPT_MESH_EXCHANGE"
            | "VICTORY_OPT_MESH_COUNTS"
            | "VICTORY_RAY_SHADERS"
            | "VICTORY_RAYS"
            | "VICTORY_PORT_CBV"
            | "VICTORY_MESH_EXCHANGE_SLOTS"
            | "VICTORY_SHADER_PAGES"
            | "VICTORY_PAGE_LOTS"
    )
}

#[allow(clippy::too_many_arguments)]
fn build_versioned_fingerprint(
    translator_version: u32,
    switches_csv: &str,
    env_lookup: impl Fn(&str) -> Option<Vec<u8>>,
    host_max_wave: u32,
    view_heap_limit: u32,
    loop_limit: u32,
    group_sync: u8,
    shader_opt: u32,
    shader_opt_extra: u32,
    bool_flags: u32,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"victory-shader-versioned-1\0");
    out.extend_from_slice(&translator_version.to_le_bytes());
    for name in switches_csv.split(',').filter(|n| !n.is_empty()) {
        if skip_in_versioned_switches(name) {
            continue;
        }
        out.extend_from_slice(name.as_bytes());
        out.push(b'=');
        if let Some(value) = env_lookup(name) {
            out.extend_from_slice(&value);
        }
        out.push(0);
    }
    out.extend_from_slice(&host_max_wave.to_le_bytes());
    out.extend_from_slice(&view_heap_limit.to_le_bytes());
    out.extend_from_slice(&loop_limit.to_le_bytes());
    out.push(group_sync);
    out.extend_from_slice(&shader_opt.to_le_bytes());
    out.extend_from_slice(&shader_opt_extra.to_le_bytes());
    out.push(bool_flags as u8);
    if bool_flags >> 8 != 0 {
        out.extend_from_slice(&(bool_flags >> 8).to_le_bytes());
    }
    out
}

/// Key for the versioned shader store (`VICTORY_SHADER_STORE=1`): depends
/// only on [`crate::TRANSLATOR_VERSION`], host facts, and switches that affect
/// `translate()` output, so builds that do not change output reuse cached
/// translations.
pub fn versioned_translation_fingerprint() -> Vec<u8> {
    let bool_flags = u32::from(smem_vector_load_on())
        | (u32::from(opt_host_tables_pure_on()) << 1)
        | (u32::from(opt_licm_on()) << 2)
        | (u32::from(opt_narrow64_bits_on()) << 3)
        | (u32::from(ray_shaders()) << 4)
        | (u32::from(shader::constants_raw()) << 5)
        | (u32::from(lower::mesh_exchange_slots_on()) << 6)
        | (u32::from(opt_exact_lower_on()) << 7)
        | (u32::from(opt_dead_lds_barriers_on()) << 8)
        | (u32::from(opt_readonly_loads_on()) << 9)
        | (u32::from(opt_legacy_mul_fast_on()) << 10)
        | (u32::from(opt_max_min_fast_on()) << 11)

        | (u32::from(opt_mesh_uniform_on()) << 12)
        | (u32::from(opt_mesh_exchange_on()) << 13)
        | (u32::from(opt_mesh_counts_on()) << 14)
        | (u32::from(shader_pages_enabled()) << 15)
        | (u32::from(shader_pages_enabled() && shader_pages_atomic64()) << 16)
        // Paged table reads use a separate word for the title's table offset.
        | (u32::from(shader_pages_enabled()) << 17)
        // Paged translations now cover more memory instructions. Refresh
        // stored legacy fallbacks without changing the nonpaged key.
        | (u32::from(shader_pages_enabled()) << 18);
    build_versioned_fingerprint(
        crate::TRANSLATOR_VERSION,
        env!("VICTORY_SHADER_SWITCHES"),
        |name| std::env::var_os(name).map(|v| v.as_encoded_bytes().to_vec()),
        lower::host_max_wave(),
        shader::view_heap_limit(),
        loop_limit(),
        group_sync(),
        shader_opt(),
        shader_opt_extra(),
        bool_flags,
    )
}

#[cfg(test)]
thread_local! {
    pub(in crate::emit) static TEST_SMEM_VECTOR_LOAD: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_HOST_TABLES_PURE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_LICM: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_NARROW64_BITS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_EXACT_LOWER: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_DEAD_LDS_BARRIERS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_READONLY_LOADS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_LEGACY_MUL_FAST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_MAX_MIN_FAST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_CBV_DYNAMIC_ROWS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_EXEC_SELECTS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_NORM_FIRST_BIT: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_MESH_UNIFORM: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_MESH_EXCHANGE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    pub(in crate::emit) static TEST_OPT_MESH_COUNTS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

fn switch_on(
    name: &'static str,
    cache: &'static std::sync::OnceLock<bool>,
    #[cfg(test)] tls: &'static std::thread::LocalKey<std::cell::Cell<Option<bool>>>,
) -> bool {
    #[cfg(test)]
    if let Some(on) = tls.get() {
        return on;
    }
    *cache.get_or_init(|| std::env::var_os(name).is_some_and(|v| v == "1"))
}

#[cfg(test)]
pub(in crate::emit) fn with_bool_switch<R>(
    tls: &'static std::thread::LocalKey<std::cell::Cell<Option<bool>>>,
    on: Option<bool>,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset(
        &'static std::thread::LocalKey<std::cell::Cell<Option<bool>>>,
        Option<bool>,
    );
    impl Drop for Reset {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    let _reset = Reset(tls, tls.replace(on));
    f()
}

/// `VICTORY_SMEM_VECTOR_LOAD=1`: vectorizes multi-dword `s_buffer_load_dwordx*`
/// on SRVs/UAVs and picked heap buffers into up to 4-dword `rawBufferLoad`s.
pub(in crate::emit) fn smem_vector_load_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_SMEM_VECTOR_LOAD", &ON, &TEST_SMEM_VECTOR_LOAD);
    #[cfg(not(test))]
    switch_on("VICTORY_SMEM_VECTOR_LOAD", &ON)
}

/// `VICTORY_OPT_HOST_TABLES_PURE=1`: marks `rawBufferLoad` on immutable host
/// root-SRV metadata tables (`SLOT_STRIDES`, `SLOT_VIEW_ADDRESSES`, `SLOT_MEMORY`)
/// as pure for cross-block CSE and reuse across UAV writes.
pub(in crate::emit) fn opt_host_tables_pure_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_HOST_TABLES_PURE", &ON, &TEST_OPT_HOST_TABLES_PURE);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_HOST_TABLES_PURE", &ON)
}

/// `VICTORY_OPT_LICM=1`: hoists loop-invariant pure expressions and
/// must-execute loop-invariant handles/table reads out of natural loops.
pub(in crate::emit) fn opt_licm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_LICM", &ON, &TEST_OPT_LICM);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_LICM", &ON)
}

/// `VICTORY_OPT_NARROW64_BITS=1`: decomposes constant 64-bit shifts into 32-bit
/// ops, narrows single-direction 64->32 truncations, and elides bounds clamps/masks
/// proven redundant by known bits.
pub(in crate::emit) fn opt_narrow64_bits_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_NARROW64_BITS", &ON, &TEST_OPT_NARROW64_BITS);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_NARROW64_BITS", &ON)
}

/// `VICTORY_OPT_EXACT_LOWER=1`: specializes constant `ds_swizzle_b32` quad
/// patterns, simplifies constant-mask `v_mbcnt`, elides self-operand
/// `legacy_mul`/`max_min` guards, folds redundant known-bits shift pairs,
/// collapses Wave32 ballot-first reads, and removes empty jump blocks.
pub(in crate::emit) fn opt_exact_lower_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_EXACT_LOWER", &ON, &TEST_OPT_EXACT_LOWER);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_EXACT_LOWER", &ON)
}

/// `VICTORY_OPT_DEAD_LDS_BARRIERS=1`: marks group-uniform mesh inputs so
/// `v_readfirstlane` avoids LDS exchange, removes dead non-escaping LDS stores,
/// and eliminates orphaned TGSM-only barriers.
pub(in crate::emit) fn opt_dead_lds_barriers_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_DEAD_LDS_BARRIERS", &ON, &TEST_OPT_DEAD_LDS_BARRIERS);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_DEAD_LDS_BARRIERS", &ON)
}

/// `VICTORY_OPT_READONLY_LOADS=1`: treats buffer and texture loads as pure
/// when the shader performs no writes to that resource class.
pub(in crate::emit) fn opt_readonly_loads_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_READONLY_LOADS", &ON, &TEST_OPT_READONLY_LOADS);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_READONLY_LOADS", &ON)
}

/// `VICTORY_OPT_LEGACY_MUL_FAST=1`: lowers `v_mul_legacy_f32` directly to
/// IEEE `fmul` without the `0 * Inf/NaN = 0` compare/select guard.
pub(in crate::emit) fn opt_legacy_mul_fast_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_LEGACY_MUL_FAST", &ON, &TEST_OPT_LEGACY_MUL_FAST);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_LEGACY_MUL_FAST", &ON)
}

/// `VICTORY_OPT_MAX_MIN_FAST=1`: lowers `v_max_*`/`v_min_*` directly to DXIL
/// `FMax`/`FMin` without the `-0 < +0` integer bitcast tie-breaker.
pub(in crate::emit) fn opt_max_min_fast_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_MAX_MIN_FAST", &ON, &TEST_OPT_MAX_MIN_FAST);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_MAX_MIN_FAST", &ON)
}

fn opt_cbv_dynamic_rows_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_CBV_DYNAMIC_ROWS", &ON, &TEST_OPT_CBV_DYNAMIC_ROWS);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_CBV_DYNAMIC_ROWS", &ON)
}

fn opt_exec_selects_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_EXEC_SELECTS", &ON, &TEST_OPT_EXEC_SELECTS);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_EXEC_SELECTS", &ON)
}

fn opt_norm_first_bit_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_NORM_FIRST_BIT", &ON, &TEST_OPT_NORM_FIRST_BIT);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_NORM_FIRST_BIT", &ON)
}

/// `VICTORY_OPT_MESH_UNIFORM=1`: seeds group-uniform `MeshGroup` inputs,
/// uniform scalar masks, and unguarded uniform SRV buffer loads in wave64
/// mesh shaders so redundant `v_readfirstlane_b32` LDS exchanges drop out.
pub(in crate::emit) fn opt_mesh_uniform_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_MESH_UNIFORM", &ON, &TEST_OPT_MESH_UNIFORM);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_MESH_UNIFORM", &ON)
}

/// `VICTORY_OPT_MESH_EXCHANGE=1`: batches `v_readfirstlane_b32` active flags,
/// coalesces adjacent same-guard `v_readfirstlane_b32`s in a block, and uses
/// private LDS exchange slots in acyclic mesh shaders without guest LDS.
pub(in crate::emit) fn opt_mesh_exchange_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_MESH_EXCHANGE", &ON, &TEST_OPT_MESH_EXCHANGE);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_MESH_EXCHANGE", &ON)
}

/// `VICTORY_OPT_MESH_COUNTS=1`: emits `SetMeshOutputCounts` with the console
/// program's actual vertex/primitive counts (0, 0 when empty/culled) at the
/// `GS_ALLOC_REQ` dominator and drops redundant prologue `emitIndices` writes.
pub(in crate::emit) fn opt_mesh_counts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    return switch_on("VICTORY_OPT_MESH_COUNTS", &ON, &TEST_OPT_MESH_COUNTS);
    #[cfg(not(test))]
    switch_on("VICTORY_OPT_MESH_COUNTS", &ON)
}

/// `VICTORY_SHADER_OPT`'s value; every pass when it is unset or
/// unreadable. Pure, for testing.
fn parse_shader_opt(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    parsed.map_or(bitcode::opt::ALL, |n| n & bitcode::opt::ALL)
}

/// `VICTORY_SHADER_OPT_EXTRA`'s value; `0` (none) when unset or unreadable.
/// Pure, for testing.
fn parse_shader_opt_extra(value: Option<&str>) -> u32 {
    let Some(v) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return 0;
    };
    if v.eq_ignore_ascii_case("all") || v.eq_ignore_ascii_case("on") {
        return bitcode::opt::EXTRA_ALL;
    }
    let parsed = match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => v.parse().ok(),
    };
    parsed.map_or(0, |n| n & bitcode::opt::EXTRA_ALL)
}

/// `VICTORY_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0. Pure, for testing.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Subset of root UAV slots through which this shader may write.
    pub written_root_uavs: Vec<u8>,
    /// A translated store or atomic can write through the guest page directory.
    pub writes_guest_memory: bool,
    /// The shader can run using the shared title page table for its buffers.
    pub paged: bool,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// Table descriptors (root parameter, dword offset in the table) whose
    /// buffer the shader reads or writes sixteen bits a channel
    /// (`buffer_load_format_d16_*`, `buffer_store_format_d16_*`), in
    /// order. On the console each channel's 16 bits move as they are
    /// through a 16-bit float view and through a 16-bit integer one alike
    /// (the title keeps half floats, and indices beside them, in
    /// `R16G16B16A16_UINT` and `R16_UINT` buffers). The DXIL moves them as
    /// unsigned integers, which an unsigned 16-bit view carries unchanged;
    /// the host shows the shader a 16-bit float or signed buffer view at
    /// these places as the unsigned format of the same layout.
    /// shortcut: a view in a normalised 16-bit format, whose values the
    /// console would convert to halves, is read as its integers; a
    /// descriptor picked at run time keeps the float path (its slot, and so
    /// its format, is known only then).
    pub half_views: Vec<(u8, u32)>,
}

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container.
///
/// A program refused because the first half of an interpolation is read as
/// data is translated once more with first halves evaluated as the pair
/// they start (`lower::with_first_half_pairs`), and only such a program:
/// with that on for every program, 8,551 pixel programs of the title that
/// already translated came out changed (an extra evaluation in each), for
/// the sake of 9 that did not translate.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    translate_with_refusal(container).0
}

/// Translates as [`translate`], returning both the translation result and any
/// paged-mode refusal reason when `shader_pages_enabled()` fell back to
/// [`translate_legacy`].
pub fn translate_with_refusal(
    container: &[u8],
) -> (Result<HostShader, ShaderError>, Option<ShaderError>) {
    if shader_pages_enabled() {
        match with_shader_pages(true, || translate_mode(container)) {
            Ok(shader) => return (Ok(shader), None),
            Err(why) => return (translate_legacy(container), Some(why)),
        }
    }
    (translate_legacy(container), None)
}

/// Translates with the host's mirrored buffer bindings.
pub fn translate_legacy(container: &[u8]) -> Result<HostShader, ShaderError> {
    with_shader_pages(false, || translate_mode(container))
}

fn translate_mode(container: &[u8]) -> Result<HostShader, ShaderError> {
    match translate_plain(container) {
        Err(ShaderError::Unsupported { what, .. }) if what == lower::FIRST_HALF => {
            lower::with_first_half_pairs(|| translate_plain(container))
        }
        other => other,
    }
}

fn translate_plain(container: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let native = crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })?;
    let p = crate::spill::build(&native)?;
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, &native)?;
    let st = st?;
    emit(&c, &native, &p, &st, &io, &res)
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let emit = || emit_with_wave_retries(c, native, p, st, io, res);
    match emit() {
        Err(ShaderError::Unsupported {
            what: lower::DESCRIPTOR_DATA,
            ..
        }) if native.stage == HwStage::Cs && lower::heap_view_address_on() && !ray_shaders() => {
            lower::with_picked_addresses(emit)
        }
        other => other,
    }
}

fn emit_with_wave_retries(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    // (what an earlier program's lowering on this thread left behind)
    lower::take_needs();
    let original = emit_program(c, native, p, st, io, res);
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => *wave == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own)
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE);
    let cs_half = native.stage == HwStage::Cs && native.wave64 && lower::host_max_wave() == 32;
    let ms_half = native.stage == HwStage::Ms && native.wave64 && lower::ms_exchange_on();
    if stuck && (cs_half || ms_half) {
        let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
        let report = |what: &str, r: &Result<(HostShader, Option<u32>), ShaderError>| {
            if why {
                match r {
                    Ok((_, wave)) => eprintln!("WAVE64-RETRY {what}: wave {wave:?}"),
                    Err(e) => eprintln!("WAVE64-RETRY {what}: {e}"),
                }
            }
        };
        let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs.
        let local_on = std::env::var_os("VICTORY_WAVE_LOCAL").is_none_or(|v| v != "0");
        // Where the wave operations are the allocation idiom
        // ([`lower::wave_local`]) that is exact. Other programs are taken
        // the same way last of all, each half-wave giving its own results
        // (approximate: a tile-wide result becomes two half-tile ones);
        // `VICTORY_WAVE_LOCAL=idiom` refuses those instead.
        let strict = std::env::var_os("VICTORY_WAVE_LOCAL").is_some_and(|v| v == "idiom");
        let idiom = |p: &ir::Program, st: &structure::Structured| match lower::wave_local(p, st) {
            Ok(()) => true,
            Err((offset, what)) => {
                if why {
                    eprintln!("WAVE64-RETRY local waves: not the allocation idiom at {offset:#x}: {what}");
                }
                false
            }
        };
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        let form = |p: Option<ir::Program>| {
            p.and_then(|p| {
                let st = structure::structure(&p).ok()?;
                let io = io::raise(&p, native).ok()?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        let forms = [
            ("without early-outs", form(ir::without_early_outs(p))),
            ("without skips", form(ir::without_skips(p, false))),
        ];
        for (name, f) in &forms {
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, native, p, st, io, res);
                report(name, &again);
                if done(&again) {
                    return again.map(|(shader, _)| shader);
                }
            }
        }
        // Off unless asked for (`VICTORY_WAVE_WIDE=1`), for a console wave run as two host
        // waves: this form puts group barriers inside branches and loops, and runs 121-124
        // lost the card in a submission of two programs that had just moved to it
        // (`ptfx_CS_lightAtlas_Sprite` and `_Trail`). The 32-lane programs' form below, which
        // has no barrier, stays on.
        let wide_on = std::env::var_os("VICTORY_WAVE_WIDE").is_some_and(|v| v == "1");
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        for exact in [true, false] {
            if !exact {
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                // (`VICTORY_WAVE_DEEP_SKIPS=0` and `VICTORY_WAVE_WIDE=0` turn the two off.)
                let deep_on = std::env::var_os("VICTORY_WAVE_DEEP_SKIPS").is_none_or(|v| v != "0");
                let deep = if deep_on { form(ir::without_skips(p, true)) } else { None };
                if let Some((p, st, io, res)) = &deep {
                    let again = emit_program(c, native, p, st, io, res);
                    report("without skips, scalars followed", &again);
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
                // Still stopped where not every lane runs: the per-lane branches around
                // those places taken as the console takes them, by the whole wave at once
                // ([`widen`]), at two group barriers per such branch.
                if wide_on {
                    let bases = [
                        deep.as_ref().map(|f| &f.0),
                        forms[1].1.as_ref().map(|f| &f.0),
                        forms[0].1.as_ref().map(|f| &f.0),
                        Some(p),
                    ];
                    if let Some(base) = bases.into_iter().flatten().next() {
                        let again = widen(c, native, base, why);
                        report("wave-wide branches", &again);
                        if done(&again) {
                            return again.map(|(shader, _)| shader);
                        }
                    }
                }
                if strict {
                    break;
                }
            }
            if !local_on || exact_only {
                continue;
            }
            for (name, f) in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                    report(&format!("local waves ({}), {name}", if exact { "idiom" } else { "APPROXIMATE" }), &local);
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                report(if exact { "local waves (idiom)" } else { "local waves (APPROXIMATE)" }, &local);
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
        }
        if local_on && !exact_only {
            // Last: every mask and lane read per host wave.
            if !strict {
                for (name, f) in &forms {
                    if let Some((p, st, io, res)) = f {
                        let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                        report(&format!("local waves (APPROXIMATE, any mask), {name}"), &local);
                        if done(&local) {
                            return local.map(|(shader, _)| shader);
                        }
                    }
                }
                let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                report("local waves (APPROXIMATE, any mask)", &local);
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
        }
    }
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs): right once the wave takes that skip together ([`widen`]; the
    // lowering has named the skipped blocks).
    let original = match original {
        Err(ShaderError::Unsupported { what, .. })
            if native.stage == HwStage::Cs
                && what == lower::LANE_MASK
                && std::env::var_os("VICTORY_WAVE_WIDE").is_none_or(|v| v != "0") =>
        {
            let again = widen(c, native, p, std::env::var_os("VICTORY_WAVE_WHY").is_some());
            match again {
                Ok(_) => again,
                Err(_) => emit_program(c, native, p, st, io, res),
            }
        }
        other => other,
    };
    let original = original.map(|(shader, _)| shader);
    // Retry unsupported programs only. Threading can separate an unknown
    // register value from its apparent use on a mutually exclusive path.
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return original;
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return original;
    }
    let p = ir::thread_edges(p, &edges)?;
    let st = structure::structure(&p)?;
    let io = io::raise(&p, native)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    emit_program(c, native, &p, &st, &io, &res).map(|(shader, _)| shader)
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come.
fn widen(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    why: bool,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && lower::host_max_wave() == 32) => {}
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => {}
        crate::native::StageIo::Cs(cs) => {
            if why {
                eprintln!("WAVE64-WIDE not tried: thread groups of {:?}", cs.threads);
            }
            return Err(NOT);
        }
        _ => return Err(NOT),
    }
    let mut wide = std::collections::HashSet::new();
    loop {
        let st = structure::structure_wide(p, &wide)?;
        let io = io::raise(p, native)?;
        let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
        lower::take_needs();
        let r = emit_program(c, native, p, &st, &io, &res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK && !needs.is_empty())
            || matches!(&r, Ok((_, Some(64)))) && !needs.is_empty();
        if !stuck {
            if why {
                eprintln!("WAVE64-WIDE {} branches taken wave-wide", wide.len());
            }
            return r;
        }
        let more: Vec<usize> = lower::branches_around(&st, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            if why {
                eprintln!("WAVE64-WIDE stopped with {} branches wave-wide: a branch around it cannot be", wide.len());
            }
            return r;
        }
        wide.extend(more);
    }
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as DXC declares it by default; pixel inputs that are
    // read get the mode their barycentrics say.
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            e.interp = 5;
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let parts = lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
    };
    // Box32/16 rehydration kernels encode one header per active thread of the
    // group, whose last group can be short.
    let box_rehydration = ray_shaders()
        && matches!(
            u128::from_be_bytes(c.digest),
            0xba30_5538_e28d_414c_af39_a51a_4bc2_f308
                | 0xd635_3bf6_df15_ff8e_c4aa_aec1_0dbf_3974
        )
        && matches!(native.io, crate::native::StageIo::Cs(cs) if cs.threads == [64, 1, 1]);
    let l = lower::lower_with_thread_limit(&parts, box_rehydration)?;
    let wave_size = l.wave_size;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        written_root_uavs: l.written_root_uavs,
        writes_guest_memory: l.writes_guest_memory,
        paged: shader_pages(),
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: l.half_views,
    };
    Ok((shader, wave_size))
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::bitcode::Attr;
    use super::lower::LOOP_LIMIT;
    use super::parse_loop_limit;

    #[test]
    fn the_clean_up_switch_parses_or_runs_every_pass() {
        let all = super::bitcode::opt::ALL;
        assert_eq!(parse_shader_opt(None), all);
        assert_eq!(parse_shader_opt(Some("0")), 0);
        assert_eq!(parse_shader_opt(Some(" 1 ")), 1);
        assert_eq!(parse_shader_opt(Some("0x1")), 1);
        assert_eq!(parse_shader_opt(Some("0xffffffff")), all);
        assert_eq!(parse_shader_opt(Some("on")), all);
    }

    #[test]
    fn the_extra_opt_switch_defaults_to_none_and_parses_bits() {
        let all = super::bitcode::opt::EXTRA_ALL;
        assert_eq!(parse_shader_opt_extra(None), 0);
        assert_eq!(parse_shader_opt_extra(Some("")), 0);
        assert_eq!(parse_shader_opt_extra(Some("0")), 0);
        assert_eq!(parse_shader_opt_extra(Some(" 1 ")), 1);
        assert_eq!(parse_shader_opt_extra(Some("0x5")), 5);
        assert_eq!(parse_shader_opt_extra(Some("0xffffffff")), all);
        assert_eq!(parse_shader_opt_extra(Some("all")), all);
        assert_eq!(parse_shader_opt_extra(Some("on")), all);
        assert_eq!(parse_shader_opt_extra(Some("bogus")), 0);
    }

    #[test]
    fn the_loop_limit_switch_parses_or_falls_back() {
        assert_eq!(parse_loop_limit(None), LOOP_LIMIT);
        assert_eq!(parse_loop_limit(Some("4096")), 4096);
        assert_eq!(parse_loop_limit(Some(" 0x1000 ")), 4096);
        assert_eq!(parse_loop_limit(Some("1")), 1);
        for bad in ["", "0", "-5", "lots", "0x", "4294967296"] {
            assert_eq!(parse_loop_limit(Some(bad)), LOOP_LIMIT, "{bad:?}");
        }
    }
    use super::container::SigElement;
    use super::shader::Shader;
    use super::*;
    use crate::native::{ComputeIo, StageIo};

    /// A pixel shader writing SV_StencilRef (channel y of `exp mrtz`).
    /// DXC sets ShaderFlags.StencilRef (bit 11) for a pixel shader whose
    /// output signature has SV_StencilRef, and the feature bit
    /// D3D_SHADER_FEATURE_STENCIL_REF (0x200) in SFI0; the validator checks
    /// both against the module.
    #[test]
    fn a_stencil_export_declares_the_stencil_ref_feature() {
        let words = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_0285,    // v_mov_b32 v1, 5
            0xF800_1883,
            0x0000_0100, // exp mrtz v0, v1, off, off done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let el = |name: &str, kind, comp| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let osg1 =
            container::signature(&[el("SV_Depth", 17, 9), el("SV_StencilRef", 20, 5)], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
        // dxil.dll, where there is one, checks the flags against the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        let host = Container::parse(&out.dxil).unwrap();
        let sfi0 = host.part(FourCC::SFI0).unwrap().data;
        let features = u64::from_le_bytes(sfi0.try_into().unwrap());
        assert_ne!(features & 0x200, 0, "SFI0 {features:#x}: no StencilRef");
    }

    /// A wave64 compute program that writes only EXEC's high dword
    /// (`s_mov_b32 exec_hi, 0`) before a vector instruction. The new mask was
    /// opaque and keyed by the unchanged low dword, so building its lane bit
    /// needed the mask's own value: lowering recursed until the stack
    /// overflowed, which takes the whole process down (found by
    /// random-input testing). Now that low dword, seen with two high
    /// dwords, has no mask, and the instruction fails like any other that
    /// cannot be expressed: its result is missing, and only a side effect
    /// that uses it would stop the translation.
    #[test]
    fn an_exec_high_write_does_not_overflow_the_stack() {
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, v0; s_endpgm
        let words = [0xBEFF_0380u32, 0x7E02_0300, 0xBF81_0000];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        if let Err(e) = emit(&c, &native, &p, &st, &io, &res) {
            assert!(e.to_string().contains("its own value"), "{e}");
        }
    }

    /// A wave64 compute program: `body`, then a store of v1 to a UAV.
    fn stores_v1(body: &[u32]) -> Result<(), ShaderError> {
        use crate::native::RootParam;
        use crate::{ResourceType, RootType, UsedResource};
        // s_mov_b32 s1, 0; s_load_dwordx4 s[8:11], s[0:1], 0
        let mut words = vec![0xBE81_0380, 0xF408_0200, 0xFA00_0000];
        words.extend_from_slice(body);
        // v_lshlrev_b32 v3, 2, v0; buffer_store_dword v1, v3, s[8:11], 0 offen;
        // s_endpgm
        words.extend_from_slice(&[0x3406_0082, 0xE070_1000, 0x8002_0103, 0xBF81_0000]);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        emit(&c, &native, &p, &st, &io, &res).map(|_| ())
    }

    /// The high dword of a wave64 mask rewritten alone (`s_mov_b32 vcc_hi`
    /// or `exec_hi`): lanes 32-63 took the mask the low dword was first
    /// written with (the compare's, EXEC's on entry). Now the store refuses;
    /// without the write it translates.
    #[test]
    fn a_mask_whose_high_dword_is_rewritten_is_refused() {
        // v_cmp_eq_u32 vcc, 0, v0; v_mov_b32 v2, 11; v_cndmask_b32 v1, 0, v2, vcc
        let select = [0x7D84_0080, 0x7E04_028B, 0x0202_0480];
        // The same with v_add_co_ci_u32 v1, vcc, 0, v2, vcc.
        let carry = [0x7D84_0080, 0x7E04_028B, 0x5002_0480];
        // v_mov_b32 v1, 7
        let mov = [0x7E02_0287];
        for body in [&select[..], &carry, &mov] {
            stores_v1(body).unwrap();
        }
        // s_mov_b32 vcc_hi, 0 after the compare.
        let select_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x0202_0480];
        let carry_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x5002_0480];
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, 7, then the same after
        // s_mov_b64 s[2:3], exec.
        let exec_hi = [0xBEFF_0380, 0x7E02_0287];
        let exec_hi_saved = [0xBE82_047E, 0xBEFF_0380, 0x7E02_0287];
        for body in [&select_hi[..], &carry_hi, &exec_hi, &exec_hi_saved] {
            assert!(stores_v1(body).is_err(), "{body:x?}");
        }
    }

    /// `ds_bpermute_b32` stores nothing: each lane reads the lane its address
    /// names. It stopped as "LDS the program does not allocate" (sticky lips)
    /// or "an LDS operation" (the checkerboard shadow masks).
    #[test]
    fn a_backward_permute_reads_the_lane_its_address_names() {
        // v_mov_b32 v2, 11; ds_bpermute_b32 v1, v0, v2
        stores_v1(&[0x7E04_028B, 0xDACC_0000, 0x0100_0200]).unwrap();
    }

    /// A carry-in reading a join of compares after a divergent branch. A
    /// lane that skipped the inner compare has VCC clear there (VOPC clears
    /// inactive lanes), not the first compare's bit, so the join is no
    /// per-lane phi: lowering refuses it.
    #[test]
    fn a_carry_in_from_a_divergent_join_is_refused() {
        let body = [
            0x7E04_028B, // v_mov_b32 v2, 11
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE82_376A, // s_andn1_saveexec_b64 s[2:3], vcc
            0xBF88_0001, // s_cbranch_execz 1
            0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
            0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
            0x5002_0480, // v_add_co_ci_u32 v1, vcc, 0, v2, vcc
        ];
        let e = stores_v1(&body).unwrap_err().to_string();
        assert!(e.contains("a carry-in from an untracked mask"), "{e}");
    }

    /// A pixel shader writing a constant colour.
    #[cfg(windows)]
    fn constant_color() -> Vec<u8> {
        let mut s = Shader::new(true);
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        let b = s.entry;
        for (c, v) in [1.0f32, 0.5, 0.25, 1.0].into_iter().enumerate() {
            let args = [
                s.m.i32(0),
                s.m.i32(0),
                s.m.i8(c as u8),
                s.m.f32(v.to_bits()),
            ];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, super::bitcode::Term::Ret);
        s.finish()
    }

    #[test]
    #[cfg(windows)]
    fn stub_pipeline_is_created() {
        let Ok(host) = super::host::Host::new(false) else {
            eprintln!("no SM 6.6 device; skipped");
            return;
        };
        let ps = super::HostShader {
            stage: crate::HwStage::Ps,
            dxil: constant_color(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            written_root_uavs: Vec::new(),
            writes_guest_memory: false,
            paged: false,
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
        };
        let file = |var: &str, stage| {
            std::env::var(var).ok().map(|p| super::HostShader {
                stage,
                dxil: std::fs::read(p).unwrap(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                written_root_uavs: Vec::new(),
                writes_guest_memory: false,
                paged: false,
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
            })
        };
        let ps = file("VICTORY_REF_PS", crate::HwStage::Ps).unwrap_or(ps);
        let vs = file("VICTORY_REF_VS", crate::HwStage::Vs)
            .unwrap_or_else(|| super::host::stub_vs(&ps).unwrap());
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut vs.dxil.clone()).unwrap();
        }
        host.pipeline(&vs, &ps).unwrap();
        // The runtime checks the container hash: no hash or a wrong one is
        // refused. (Recent runtimes also take sixteen 0x01 bytes, a bypass
        // value; ours works with older ones too.)
        let mut wrong = ps.dxil[4..20].to_vec();
        wrong[0] ^= 1;
        for digest in [&[0u8; 16][..], &wrong] {
            let mut other = ps.clone();
            other.dxil[4..20].copy_from_slice(digest);
            assert!(
                host.pipeline(&vs, &other).is_err(),
                "digest {digest:02x?} accepted"
            );
        }
    }

    #[test]
    #[cfg(windows)]
    fn constant_color_validates() {
        let mut c = constant_color();
        let path = super::validator::Validator::default_path();
        let Ok(mut v) = super::validator::Validator::load(path.as_deref()) else {
            eprintln!("no dxil.dll; skipped");
            return;
        };
        let ours = c[4..20].to_vec();
        v.validate(&mut c).unwrap();
        assert_eq!(c[4..20], ours[..], "our hash differs from the validator's");
    }

    /// A pixel shader interpolating at sample positions (PERSP_SAMPLE
    /// barycentrics, `SPI_PS_INPUT_ADDR` bit 0) runs at sample frequency:
    /// DXC's PSV0 says so in PSInfo.SampleFrequency (runtime info byte 1)
    /// whenever an input is interpolated per sample.
    #[test]
    fn sample_interpolated_inputs_set_psv_sample_frequency() {
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let psv_of = |input_addr: u32| {
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: false,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half: false,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res =
                crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            let out = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
            // dxil.dll, where there is one, checks PSV0 against the module.
            #[cfg(windows)]
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut out.dxil.clone()).unwrap();
            }
            let host = super::Container::parse(&out.dxil).unwrap();
            host.part(super::FourCC::PSV0).unwrap().data.to_vec()
        };
        // Runtime info starts after its size; PSInfo is {DepthOutput, SampleFrequency}.
        let center = psv_of(1 << 1);
        assert_eq!(center[4 + 1], 0, "center interpolation is per pixel");
        let sample = psv_of(1 << 0);
        assert_eq!(sample[4 + 1], 1, "PSInfo.SampleFrequency");
    }

    /// The LLVM text `dxc -dumpbin` prints for a DXIL container, when dxc
    /// is installed.
    #[cfg(windows)]
    fn dump_dxil(container: &[u8]) -> Option<String> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => std::path::PathBuf::from(p),
            None => super::validator::Validator::default_path()?.with_file_name("dxc.exe"),
        };
        if !dxc.exists() {
            return None;
        }
        let file = std::env::temp_dir().join(format!("victory-interp-{}.dxil", std::process::id()));
        std::fs::write(&file, container).ok()?;
        let out = std::process::Command::new(dxc)
            .arg("-dumpbin")
            .arg(&file)
            .output()
            .ok()?;
        let _ = std::fs::remove_file(&file);
        assert!(
            out.status.success(),
            "dxc -dumpbin failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    #[cfg(windows)]
    #[test]
    fn interpolated_f16_writes_the_op_sel_half_with_modifiers() {
        // p1_f32 v2, v0, attr0.x; then a p2_f16 completing it into v2.
        let p2 = |dst_high: bool, omod: u32, clamp: bool| {
            let vgpr = |n: u32| 256 + n;
            let mut w0 = 0x35u32 << 26 | 0x35au32 << 16 | 2;
            if dst_high {
                w0 |= 1 << 14; // op_sel[3]: the high destination half.
            }
            if clamp {
                w0 |= 1 << 15;
            }
            let w1 = vgpr(1) << 9 | vgpr(2) << 18;
            [w0, w1 | omod << 27]
        };
        let dump = |dst_high: bool, omod: u32, clamp: bool| {
            let [w0, w1] = p2(dst_high, omod, clamp);
            let words = [
                0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
                w0,
                w1, // v_interp_p2_f16 v2, attr0, v1, v0
                0xF800_180F,
                0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
                0xBF81_0000,
            ];
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: true,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr: 2,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage, half| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0, true)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15, false)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            super::emit(&c, &native, &p, &st, &io, &res).unwrap().dxil
        };
        let (Some(low), Some(high)) = (
            dump_dxil(&dump(false, 0, false)),
            dump_dxil(&dump(true, 1, true)),
        ) else {
            eprintln!("no dxc.exe; DXIL check skipped");
            return;
        };
        // The low-half write stays in the low half (this tree reads the
        // destination's old value as zero here, so no -65536 mask shows).
        assert!(!low.contains("shl i32"), "a low write is not shifted");
        // The high-half write shifts the result up by 16.
        assert!(high.contains("shl i32"), "op_sel[3] writes the high half");
        // omod mul:2 and clamp (dx.op.unary.f32, opcode 7) are applied.
        assert!(high.contains("2.000000e+00"), "omod multiplies by two");
        assert!(
            high.contains("dx.op.unary.f32(i32 7"),
            "clamp saturates the result"
        );
        assert!(!low.contains("dx.op.unary.f32(i32 7"));
    }

    #[test]
    fn reading_a_packed_input_padding_half_yields_zero() {
        // v_interp_p1ll_f16 v4, v0, attr0.y high
        // v_interp_p2_f16 v4, v1, attr0.y, v4 high
        // exp mrt0, v4, v4, v4, v4 done compr vm
        // s_endpgm
        let words = [
            0xD742_0004u32,
            0x0002_0140,
            0xD75A_0004,
            0x0412_0340,
            0xF800_180F,
            0x0404_0404,
            0xBF81_0000,
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 5,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b0011,
                    attr: 0,
                    flat: false,
                    fp16: true,
                    pack2: true,
                    row2: 0,
                }],
                input_addr: 2,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let tex = SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 3,
            usage: 0b0111,
            half: true,
        };
        let mrt = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[tex], true);
        let osg1 = super::container::signature(&[mrt], false);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let out = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
    }

    /// A pixel shader reading channel z of an input whose element starts at
    /// w. Looking the channel up subtracted the element's first channel
    /// before checking the channel lies in it, so in a build with overflow
    /// checks (tests, debug) any read below an element that starts at z or
    /// w panicked, whichever row it was in (found by random-input testing).
    #[test]
    fn reading_a_channel_below_an_input_element_does_not_underflow() {
        // v_interp_mov_f32 v3, p0, attr0.z; s_endpgm
        let words = [0xC80E_0202u32, 0xBF81_0000];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b1000,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let w_only = SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 3,
            cols: 1,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[w_only], true);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        // Translated or refused with a reason; it must not panic.
        let _ = super::emit(&c, &native, &p, &st, &io, &res);
    }

    #[test]
    fn valu_div_f32_sequence_executes_on_gpu() {
        let words: &[u32] = &[
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
            0x340E_0083, // v_lshlrev_b32 v7, 3, v0
            0xE034_1000,
            0x8002_0107, // buffer_load_dwordx2 v[1:2], v7, s[8:11], 0 offen
            0xD56D_6A03,
            0x0406_0502, // v_div_scale_f32 v3, vcc_lo, v2, v2, v1
            0xD56D_1008,
            0x0406_0501, // v_div_scale_f32 v8, s16, v1, v2, v1
            0x7E08_5503, // v_rcp_f32 v4, v3
            0xD54B_0005,
            0x23CA_0903, // v_fma_f32 v5, -v3, v4, 1.0
            0xD54B_0004,
            0x0412_0905, // v_fma_f32 v4, v5, v4, v4
            0x100A_0908, // v_mul_f32 v5, v8, v4
            0xD54B_0006,
            0x2422_0B03, // v_fma_f32 v6, -v3, v5, v8
            0xD56F_0004,
            0x0416_0906, // v_div_fmas_f32 v4, v6, v4, v5
            0xD55F_0001,
            0x0406_0504, // v_div_fixup_f32 v1, v4, v2, v1
            0x340E_0082, // v_lshlrev_b32 v7, 2, v0
            0xE070_1000,
            0x8003_0107, // buffer_store_dword v1, v7, s[12:15], 0 offen
            0xBF81_0000, // s_endpgm
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Cs,
            wave64: false,
            vgprs: 9,
            layout: vec![
                crate::RootParam {
                    root: crate::RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                crate::RootParam {
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![
                crate::UsedResource {
                    kind: crate::ResourceType::Srv,
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                crate::UsedResource {
                    kind: crate::ResourceType::Uav,
                    root: crate::RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: crate::native::StageIo::Cs(crate::native::ComputeIo {
                rsrc2: 5 << 1,
                threads: [7, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let l = super::lower::lower(&super::lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .unwrap();
        let mut dxil = l.dxil;
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut dxil).unwrap();
        }
        #[cfg(windows)]
        if let Ok(host) = super::host::Host::new(false) {
            let cs = super::HostShader {
                stage: super::HwStage::Cs,
                dxil,
                user_data: l.user_data,
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: l.root_cbvs,
                root_srvs: l.root_srvs,
                root_uavs: l.root_uavs,
                written_root_uavs: l.written_root_uavs,
                writes_guest_memory: l.writes_guest_memory,
                paged: false,
                root_indexed_views: Vec::new(),
                half_views: l.half_views,
            };
            let (root, pso) = host.compute_pipeline(&cs).unwrap();
            let inputs: Vec<u32> = [
                7.0f32, 3.0, -1.0, 1e-40, 1.0, 1e35, 1e-35, 1e-36, 0.0, 0.0, -1.0, 0.0, -1e35, 1e35,
            ]
            .into_iter()
            .map(f32::to_bits)
            .collect();
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &super::host::Dispatch {
                        roots: vec![(0, super::host::Root::Constants(vec![0, 0, 0, 0, 0]))],
                        views: &[
                            super::host::View::Buffer {
                                data: &inputs,
                                stride: super::host::Stride::Raw,
                            },
                            super::host::View::RawUav(64),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap();
            let got: Vec<f32> = out[0][..7].iter().copied().map(f32::from_bits).collect();
            assert!((got[0] - (7.0f32 / 3.0)).abs() < 1e-6, "got {:?}", got);
            assert_eq!(out[0][1], (-1.0f32 / 1e-40).to_bits());
            assert!(
                (got[2] - 1e-35).abs() <= 1e-40,
                "lane 2 got {:?} ({:#x})",
                got[2],
                out[0][2]
            );
            assert!(
                (got[3] - 10.0).abs() < 1e-5,
                "lane 3 got {:?} ({:#x})",
                got[3],
                out[0][3]
            );
            assert_eq!(out[0][4], 0xFFC0_0000);
            assert_eq!(out[0][5], (-1.0f32 / 0.0).to_bits());
            assert!(
                (got[6] - (-1.0)).abs() < 1e-6,
                "lane 6 got {:?} ({:#x})",
                got[6],
                out[0][6]
            );
        }
    }
}

#[cfg(test)]
mod atomic_tests {
    use super::*;
    use crate::native::{ComputeIo, RootParam, StageIo};

    #[test]
    fn heap_texture_atomic_widths() {
        // A synthetic compute shader loads a 2D UAV from a root table,
        // compares or adds at (0, 0), then uses the returned register(s).
        for (opcode, mask, wide) in [
            (16u32, 3, false),
            (16, 15, true),
            (17, 1, false),
            (17, 3, true),
        ] {
            let words = [
                0xBE81_0380, // s_mov_b32 s1, 0 (table address high)
                0xF40C_0200,
                0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
                0x7E00_0280,
                0x7E02_0280, // v0, v1 = coordinates
                0x7E04_0281,
                0x7E06_0282,
                0x7E08_0283,
                0x7E0A_0284, // v2..v5 = 1..4
                0xF000_2008 | opcode << 18 | mask << 8,
                0x0002_0200,
                // Use the old value in a second atomic at the same location.
                0xF044_0008 | (if wide { 3 } else { 1 }) << 8,
                0x0002_0200,
                0xBF81_0000,
            ];
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 6,
                layout: vec![RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 2,
                    threads: [32, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, false, native.vgprs).unwrap();
            let bytes = crate::dxbc::build(&[]);
            let shader = emit(
                &Container::parse(&bytes).unwrap(),
                &native,
                &p,
                &structure::structure(&p).unwrap(),
                &io::raise(&p, &native).unwrap(),
                &resource::track(&p, &native.layout, native.stage, None).unwrap(),
            )
            .unwrap();
            let container = Container::parse(&shader.dxil).unwrap();
            let features = u64::from_le_bytes(
                container
                    .part(FourCC::SFI0)
                    .unwrap()
                    .data
                    .try_into()
                    .unwrap(),
            );
            let required = 0x1040_8000; // heap atomics, typed atomics, Int64Ops
            assert_eq!(features & required, if wide { required } else { 0 });
            #[cfg(windows)]
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                v.validate(&mut shader.dxil.clone()).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod barycentric_tests {
    use super::container::SigElement;
    use super::*;
    use crate::native::{PsInput, StageIo, Usage};

    /// `SPI_PS_INPUT_ADDR` bits: PERSP_CENTER, LINEAR_CENTER.
    const PERSP_CENTER: u32 = 1 << 1;
    const LINEAR_CENTER: u32 = 1 << 5;

    /// `exp mrt0, v<r>, v<r>, v<r>, v<r> done vm`.
    fn exp_mrt0(r: u32) -> [u32; 2] {
        [0xF800_180F, r * 0x0101_0101]
    }

    /// VOP2 `v_add_f32 v<dst>, v<a>, v<b>`.
    fn v_add_f32(dst: u32, a: u32, b: u32) -> u32 {
        3 << 25 | dst << 17 | b << 9 | (256 + a)
    }

    fn element(name: &str, kind: u8, row: u32) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        }
    }

    /// Translates a pixel program with the input VGPRs `input_addr`
    /// enables and one float4 TEXCOORD0 attribute (attr 0, row 0).
    fn pixel(words: &[u32], input_addr: u32) -> Result<HostShader, ShaderError> {
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![PsInput {
                    usage: Usage::Generic,
                    row: 0,
                    mask: 0b1111,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut target = element("SV_Target", 16, 0);
        target.usage = 15;
        let isg1 = container::signature(&[element("TEXCOORD", 0, 0)], true);
        let osg1 = container::signature(&[target], false);
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let res = resource::track(&p, &native.layout, native.stage, None)?;
        let io = io::raise(&p, &native)?;
        let st = structure::structure(&p)?;
        emit(&c, &native, &p, &st, &io, &res)
    }

    /// The translation's `SFI0` features and `ISG1` rows.
    fn parts(shader: &HostShader) -> (u64, Vec<SigElement>) {
        let c = Container::parse(&shader.dxil).unwrap();
        let sfi0 = c.part(FourCC::SFI0).unwrap().data.try_into().unwrap();
        (
            u64::from_le_bytes(sfi0),
            signature(c.part(FourCC::ISG1).unwrap().data).unwrap(),
        )
    }

    fn validate(shader: &HostShader) {
        #[cfg(windows)]
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut shader.dxil.clone()).unwrap();
        }
        let _ = shader;
    }

    /// A wave32 pixel program counting the lanes of a compare (`s_bcnt1` of VCC): on a host
    /// that may run it in waves of 64 the count is of this lane's half (a different, valid
    /// translation), elsewhere of the host wave as before.
    #[test]
    fn a_wave32_pixel_ballot_on_a_64_lane_host_is_taken_per_half() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x7C08_00F0, // v_cmp_gt_f32 vcc, 0.5, v0
            0xBE80_0F6A, // s_bcnt1_i32_b32 s0, vcc_lo
            0x7E04_0200, // v_mov_b32 v2, s0
            e0,
            e1,
            0xBF81_0000,
        ];
        let plain = pixel(&words, PERSP_CENTER).unwrap();
        // (a global: pixel tests running meanwhile may get the per-half form, also valid)
        lower::set_host_pixel_wave(64);
        let halves = pixel(&words, PERSP_CENTER);
        lower::set_host_pixel_wave(0);
        let halves = halves.unwrap();
        validate(&plain);
        validate(&halves);
        assert_ne!(plain.dxil, halves.dxil, "no per-half ballot");
    }

    /// Custom interpolation reads I and J (v0, v1 with PERSP_CENTER) as
    /// plain floats: they are channels y and z of `SV_Barycentrics`, the
    /// weights of vertices 1 and 2.
    #[test]
    fn barycentrics_read_as_values_are_sv_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [v_add_f32(2, 0, 1), e0, e1, 0xBF81_0000];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        let bary: Vec<_> = inputs.iter().filter(|e| e.kind == 28).collect();
        assert_eq!(bary.len(), 1, "{inputs:?}");
        assert_eq!((bary[0].index, bary[0].col, bary[0].cols), (0, 0, 3));
        // Not packed: the validator wants packing location -1.
        assert_eq!(bary[0].row, None);
        // Only y and z (I and J) are read.
        let isg1 = Container::parse(&shader.dxil).unwrap();
        let isg1 = isg1.part(FourCC::ISG1).unwrap().data;
        let rw: Vec<u8> = (0..2).map(|k| isg1[8 + 32 * k + 25]).collect();
        assert!(rw.contains(&0b110), "{rw:?}");
        validate(&shader);
    }

    /// Two kinds of barycentrics read directly: one element per mode.
    #[test]
    fn two_barycentric_modes_get_two_elements() {
        // v0-v1 perspective i, j; v2-v3 linear i, j.
        let [e0, e1] = exp_mrt0(4);
        let words = [v_add_f32(4, 0, 3), e0, e1, 0xBF81_0000];
        let shader = pixel(&words, PERSP_CENTER | LINEAR_CENTER).unwrap();
        let (_, inputs) = parts(&shader);
        let mut indices: Vec<u32> = inputs
            .iter()
            .filter(|e| e.kind == 28)
            .map(|e| e.index)
            .collect();
        indices.sort();
        assert_eq!(indices, [0, 1], "{inputs:?}");
        validate(&shader);
    }

    /// I and J only fed to `v_interp_*` stay host interpolation: no
    /// barycentrics are declared.
    #[test]
    fn interpolation_alone_declares_no_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            e0,
            e1,
            0xBF81_0000,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_eq!(features & 0x2_0000, 0);
        assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
        validate(&shader);
    }

    /// Both: the attribute is interpolated and J is used as a value.
    #[test]
    fn interpolation_and_a_barycentric_value_together() {
        let [e0, e1] = exp_mrt0(3);
        let words = [
            0xC808_0000,        // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,        // v_interp_p2_f32 v2, v1, attr0.x
            v_add_f32(3, 2, 1), // v3 = attribute + j
            e0,
            e1,
            0xBF81_0000,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0);
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        validate(&shader);
    }
    /// The `PSV0` interpolation mode of TEXCOORD0 (row 0, x-w, float).
    fn texcoord_mode(shader: &HostShader) -> u8 {
        let c = Container::parse(&shader.dxil).unwrap();
        let psv = c.part(FourCC::PSV0).unwrap().data;
        let row = [1, 0, 0x44, 0, 3];
        let at = psv.windows(5).position(|w| w == row).unwrap();
        psv[at + 5]
    }

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// An interpolation whose i is computed (`v_mul_f32 v3, 0.5, v0`) reads
    /// the attribute's vertices: TEXCOORD0 becomes constant, read with
    /// `attributeAtVertex`; i and j are `SV_Barycentrics` values.
    #[test]
    fn computed_barycentrics_read_the_vertices() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x1006_00F0, // v_mul_f32 v3, 0.5, v0
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// Weights from constants alone: the vertices, no `SV_Barycentrics`.
    #[test]
    fn constant_weights_need_no_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x7E06_02F0, // v_mov_b32 v3, 0.5
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// The same attribute interpolated with the loaded i and j and with a
    /// computed j: both from its vertices, the first weighed with
    /// `SV_Barycentrics`.
    #[test]
    fn computed_and_loaded_barycentrics_on_one_attribute() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC810_0100, // v_interp_p1_f32 v4, v0, attr0.y
            0xC811_0101, // v_interp_p2_f32 v4, v1, attr0.y
            0x1006_02F0, // v_mul_f32 v3, 0.5, v1
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
            v_add_f32(2, 2, 4),
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (_, inputs) = parts(&shader);
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// P10 of an attribute the program interpolates is P1 - P0.
    #[test]
    fn p10_of_an_interpolated_attribute() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            0xC812_0000, // v_interp_mov_f32 v4, p10, attr0.x
            v_add_f32(2, 2, 4),
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
        // Alone, what the hardware holds is not known.
        let [e0, e1] = exp_mrt0(4);
        let words = [0xC812_0000, e0, e1, S_ENDPGM];
        assert!(pixel(&words, PERSP_CENTER).is_err());
    }
}

#[cfg(all(test, windows))]
mod port_cbv_tests {
    use super::*;

    /// Renderer port 5 (`VICTORY_PORT_CBV=1`):
    /// - Off by default, and setting the TLS override to `false` produces byte-identical DXIL.
    /// - `VICTORY_PORT_CBV` is listed in `VICTORY_SHADER_SWITCHES` (included in `translation_fingerprint`).
    /// - Table CBVs (constant offset, dynamic offset, and per-lane indexed read) and root CBVs
    ///   read as raw bytes equal the CBV reads on WARP and the card, including the last bytes
    ///   of a buffer and a view shorter than 16 bytes (< 16 bytes).
    #[test]
    fn constant_buffers_read_as_raw_bytes_equal_cbv_reads() {
        assert!(!constants_raw(), "VICTORY_PORT_CBV must default to off");
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_PORT_CBV"),
            "VICTORY_PORT_CBV missing from VICTORY_SHADER_SWITCHES"
        );
        // Program:
        //   root 0: Constants (1 dword: s0 = dynamic offset in bytes)
        //   root 1: Table (entry 0 = CBV at s[8:11], entry 8 = UAV at s[12:15])
        //   root 2: Root CBV Descriptor (s[2:3])
        // Reads:
        //   - s_buffer_load_dwordx4 s[16:19], s[8:11], 0x0 (constant offset 0)
        //   - s_buffer_load_dword s20, s[8:11], s0 (dynamic offset: tail / OOB)
        //   - s_buffer_load_dwordx4 s[24:27], s[8:11], s0 (4-dword read at dynamic offset: tail / <16B)
        //   - buffer_load_dword v2, v0, s[8:11], 0 idxen (per-lane CBV read, 16-byte stride)
        //   - s_buffer_load_dword s21, s[28:31], 0x4 (from root CBV built from s[2:3])
        #[rustfmt::skip]
        let mut words: Vec<u32> = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            // Copy root constant s0 -> s22, table base s1 -> s4, root CBV s[2:3] -> s[28:29]
            0xBE96_0300, // s_mov_b32 s22, s0
            0xBE84_0301, // s_mov_b32 s4, s1
            0xBE9C_0302, // s_mov_b32 s28, s2
            0xBE9D_0303, // s_mov_b32 s29, s3
            0xBE9E_03C1, // s_mov_b32 s30, -1
            0xBE9F_03FF,
            0x1101_4FAC, // s_mov_b32 s31, 0x11014fac
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (table CBV)
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (table UAV)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF428_0404,
            0xFA00_0000, // s_buffer_load_dwordx4 s[16:19], s[8:11], 0x0
            0xF420_0504,
            0x0000_0016, // s_buffer_load_dword s20, s[8:11], s22
            0xF428_0604,
            0x0000_0016, // s_buffer_load_dwordx4 s[24:27], s[8:11], s22
            0xF422_054E,
            0xFA00_0004, // s_buffer_load_dword s21, s[28:31], 0x4
            0x7E00_0281, // v_mov_b32 v0, 1 (row 1 = byte 16)
            0xE030_2000,
            0x8002_0200, // buffer_load_dword v2, v0, s[8:11], 0 idxen
            0xBF8C_0000, // s_waitcnt vmcnt(0) lgkmcnt(0)
        ];
        // Store 10 dwords: s16..19, s20, s24..27, s21, and v2 (11 dwords total)
        let scalar_out = [16u32, 17, 18, 19, 20, 24, 25, 26, 27, 21];
        for (out, s) in scalar_out.iter().enumerate() {
            words.push(0x7E02_0200 | s); // v_mov_b32 v1, s<s>
            words.push(0x38 << 26 | 0x1C << 18 | (4 * out as u32));
            words.push(0x80 << 24 | (12 >> 2) << 16 | 1 << 8);
        }
        // Store v2 at byte 4 * 10 = 40
        words.push(0x38 << 26 | 0x1C << 18 | (4 * scalar_out.len() as u32));
        words.push(0x80 << 24 | (12 >> 2) << 16 | 2 << 8);
        words.push(0xBF81_0000); // s_endpgm

        let table = |kind, at| crate::UsedResource {
            kind,
            root: crate::RootType::Table,
            table_offset_dwords: at,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 1,
            slot: 1,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![
                crate::RootParam {
                    root: crate::RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                crate::RootParam {
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 1,
                    slot: 1,
                },
                crate::RootParam {
                    root: crate::RootType::Descriptor,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 2,
                    slot: 2,
                },
            ],
            used: vec![
                table(crate::ResourceType::Cbv, 0),
                table(crate::ResourceType::Uav, 8),
                crate::UsedResource {
                    kind: crate::ResourceType::Cbv,
                    root: crate::RootType::Descriptor,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 0,
                    user_data: 2,
                    slot: 2,
                },
            ],
            io: crate::native::StageIo::Cs(crate::native::ComputeIo {
                rsrc2: 5 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let lowered = |raw: Option<bool>| {
            shader::CONSTANTS_RAW_HERE.set(raw);
            let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let st = structure::structure(&p).unwrap();
            let l = lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            })
            .unwrap();
            shader::CONSTANTS_RAW_HERE.set(None);
            l
        };
        let default_off = lowered(None);
        let explicit_off = lowered(Some(false));
        assert_eq!(default_off.dxil, explicit_off.dxil, "off switch must be byte-identical to default");
        assert_eq!(default_off.root_cbvs, [2]);
        assert!(default_off.root_srvs.is_empty());

        let raw_on = lowered(Some(true));
        assert_ne!(explicit_off.dxil, raw_on.dxil, "switch must change DXIL");
        assert!(raw_on.root_cbvs.is_empty());
        assert_eq!(raw_on.root_srvs, [2]);

        let build_ud = |l: &lower::Lowered, dyn_off: u32| {
            let mut ud = vec![0u32; l.user_data.len().max(1)];
            for u in &l.user_data {
                ud[u.index as usize] = match u.root {
                    crate::RootType::Constants => dyn_off,
                    crate::RootType::Table => 0,
                    _ => 0,
                };
            }
            ud
        };
        let _one = valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let root_data: Vec<u32> = vec![0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888];
        let full_buf: Vec<u32> = (0..16u32)
            .map(|i| 0x0101_0101u32.wrapping_mul(i + 3) ^ 0x4000_0000)
            .collect();
        let short_buf: Vec<u32> = vec![0xAAAA_BBBB, 0xCCCC_DDDD]; // 8 bytes (< 16 bytes)

        for warp in [true, false] {
            let Ok(host) = host::Host::new(warp) else {
                continue;
            };
            let run_case = |l: &lower::Lowered, raw: bool, buf: &[u32], dyn_off: u32| -> Vec<u32> {
                let mut dxil = l.dxil.clone();
                if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                    v.validate(&mut dxil).unwrap();
                }
                let cs = HostShader {
                    stage: HwStage::Cs,
                    dxil,
                    user_data: l.user_data.clone(),
                    samplers: Vec::new(),
                    static_samplers: Vec::new(),
                    root_cbvs: l.root_cbvs.clone(),
                    root_srvs: l.root_srvs.clone(),
                    root_uavs: l.root_uavs.clone(),
                    written_root_uavs: l.written_root_uavs.clone(),
                    writes_guest_memory: l.writes_guest_memory,
                    paged: false,
                    root_indexed_views: Vec::new(),
                    half_views: l.half_views.clone(),
                };
                let (root, pso) = host.compute_pipeline(&cs).unwrap();
                let ud = build_ud(l, dyn_off);
                let views: Vec<host::View> = if raw {
                    vec![
                        host::View::Buffer {
                            data: buf,
                            stride: host::Stride::Raw,
                        },
                        host::View::RawUav(16),
                    ]
                } else {
                    vec![host::View::Cbv(buf), host::View::RawUav(16)]
                };
                let mut roots = vec![(0, host::Root::Constants(ud))];
                // Find the root view parameter index in root_signature_for order:
                // param 0 is user data; root views follow sorted by (slot, kind).
                roots.push((
                    1,
                    host::Root::View {
                        srv: raw,
                        data: root_data.clone(),
                    },
                ));
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &host::Dispatch {
                            roots,
                            views: &views,
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap();
                out[0][..11].to_vec()
            };

            // 1) Normal offset + last bytes of the 64-byte buffer (offset 48, 56, 60).
            for dyn_off in [8u32, 48, 56, 60] {
                let want = run_case(&explicit_off, false, &full_buf, dyn_off);
                let got = run_case(&raw_on, true, &full_buf, dyn_off);
                assert_eq!(got, want, "warp={warp} full_buf dyn_off={dyn_off}");
                assert_eq!(&got[..4], &full_buf[..4]);
                assert_eq!(got[9], root_data[1]);
                assert_eq!(got[10], full_buf[4]);
            }
            // 2) View shorter than 16 bytes (8 bytes = 2 dwords), read at offset 0 and 4.
            for dyn_off in [0u32, 4] {
                let want = run_case(&explicit_off, false, &short_buf, dyn_off);
                let got = run_case(&raw_on, true, &short_buf, dyn_off);
                assert_eq!(got, want, "warp={warp} short_buf dyn_off={dyn_off}");
                assert_eq!(&got[..4], &[short_buf[0], short_buf[1], 0, 0]);
                assert_eq!(got[9], root_data[1]);
                assert_eq!(got[10], 0);
            }
        }
    }

    #[test]
    fn versioned_fingerprint_ignores_diagnostics_and_tracks_output_settings() {
        let switches = "VICTORY_SHADER_CENSUS,VICTORY_WAVE_WHY,VICTORY_DXIL,VICTORY_PORT_CBV,VICTORY_DENORM,VICTORY_SHADER_OPT,VICTORY_SHADER_OPT_EXTRA";
        let env_none = |_: &str| None;
        let base = build_versioned_fingerprint(1, switches, env_none, 64, 1_000_000, 1 << 20, 2, 0x3f, 0, 0);

        // Diagnostic switches and already-canonicalized raw strings do not change the key.
        let diag_env = |name: &str| match name {
            "VICTORY_SHADER_CENSUS" | "VICTORY_WAVE_WHY" | "VICTORY_DXIL" => Some(b"1".to_vec()),
            "VICTORY_PORT_CBV" | "VICTORY_SHADER_OPT" | "VICTORY_SHADER_OPT_EXTRA" => Some(b"0".to_vec()),
            _ => None,
        };
        assert_eq!(
            build_versioned_fingerprint(1, switches, diag_env, 64, 1_000_000, 1 << 20, 2, 0x3f, 0, 0),
            base
        );

        // Bumping TRANSLATOR_VERSION, changing host facts, canonical flags, or output switches changes the key.
        assert_ne!(
            build_versioned_fingerprint(2, switches, env_none, 64, 1_000_000, 1 << 20, 2, 0x3f, 0, 0),
            base
        );
        assert_ne!(
            build_versioned_fingerprint(1, switches, env_none, 32, 1_000_000, 1 << 20, 2, 0x3f, 0, 0),
            base
        );
        assert_ne!(
            build_versioned_fingerprint(1, switches, env_none, 64, 2_000_000, 1 << 20, 2, 0x3f, 0, 0),
            base
        );
        assert_ne!(
            build_versioned_fingerprint(1, switches, env_none, 64, 1_000_000, 1 << 20, 2, 0x3f, 1, 0),
            base
        );
        assert_ne!(
            build_versioned_fingerprint(1, switches, env_none, 64, 1_000_000, 1 << 20, 2, 0x3f, 0, 1 << 5),
            base
        );
        let denorm_env = |name: &str| (name == "VICTORY_DENORM").then(|| b"preserve".to_vec());
        assert_ne!(
            build_versioned_fingerprint(1, switches, denorm_env, 64, 1_000_000, 1 << 20, 2, 0x3f, 0, 0),
            base
        );
    }

    #[test]
    fn shader_cost_switches_participate_in_both_cache_keys() {
        let legacy = translation_fingerprint();
        let versioned = versioned_translation_fingerprint();
        let switches = env!("VICTORY_SHADER_SWITCHES");
        let fingerprint = |enabled: &str| {
            build_versioned_fingerprint(
                crate::TRANSLATOR_VERSION,
                switches,
                |name| (name == enabled).then(|| b"1".to_vec()),
                64, 2_097_151, DEFAULT_LOOP_LIMIT, 2, 0x3f, 0, 0,
            )
        };
        let defaults = fingerprint("");
        for name in [
            "VICTORY_MESH_EXCHANGE_BATCH",
            "VICTORY_SMEM_CBV_ROWS",
            "VICTORY_SHADER_FAST_BITS",
            "VICTORY_OPT_CBV_DYNAMIC_ROWS",
            "VICTORY_OPT_EXEC_SELECTS",
            "VICTORY_OPT_NORM_FIRST_BIT",
        ] {
            for key in [&legacy, &versioned] {
                assert!(key.windows(name.len() + 1).any(|w| w.ends_with(b"=") && &w[..name.len()] == name.as_bytes()));
            }
            assert_ne!(fingerprint(name), defaults, "{name}");
        }
        for (idx, name) in [
            "VICTORY_OPT_EXACT_LOWER",
            "VICTORY_OPT_DEAD_LDS_BARRIERS",
            "VICTORY_OPT_READONLY_LOADS",
            "VICTORY_OPT_LEGACY_MUL_FAST",
            "VICTORY_OPT_MAX_MIN_FAST",
        ]
        .iter()
        .enumerate()
        {
            assert!(
                legacy
                    .windows(name.len() + 1)
                    .any(|w| w.ends_with(b"=") && &w[..name.len()] == name.as_bytes()),
                "{name} missing from legacy key"
            );
            let with_bit = build_versioned_fingerprint(
                crate::TRANSLATOR_VERSION,
                switches,
                |_| None,
                64,
                2_097_151,
                DEFAULT_LOOP_LIMIT,
                2,
                0x3f,
                0,
                1 << (7 + idx),
            );
            assert_ne!(with_bit, defaults, "{name}");
        }
        for tls in [
            &TEST_OPT_EXACT_LOWER,
            &TEST_OPT_DEAD_LDS_BARRIERS,
            &TEST_OPT_READONLY_LOADS,
            &TEST_OPT_LEGACY_MUL_FAST,
            &TEST_OPT_MAX_MIN_FAST,
        ] {
            let off_fp = with_bool_switch(tls, Some(false), translation_fingerprint);
            let on_fp = with_bool_switch(tls, Some(true), translation_fingerprint);
            assert_ne!(on_fp, off_fp);
            let off_ver = with_bool_switch(tls, Some(false), versioned_translation_fingerprint);
            let on_ver = with_bool_switch(tls, Some(true), versioned_translation_fingerprint);
            assert_ne!(on_ver, off_ver);
        }
        assert!(legacy.windows("VICTORY_SHADER_OPT_EXTRA=".len()).any(|w| w == b"VICTORY_SHADER_OPT_EXTRA="));
        let base_ver = build_versioned_fingerprint(
            crate::TRANSLATOR_VERSION,
            switches,
            |_| None,
            64, 2_097_151, DEFAULT_LOOP_LIMIT, 2, 0x3f, 0, 0,
        );
        for bit in [
            super::bitcode::opt::EXTRA_EXT_FOLD,
            super::bitcode::opt::EXTRA_MEM_FWD,
            super::bitcode::opt::EXTRA_BARRIERS,
            super::bitcode::opt::EXTRA_FAST,
            super::bitcode::opt::EXTRA_ALL,
        ] {
            let with_bit = build_versioned_fingerprint(
                crate::TRANSLATOR_VERSION,
                switches,
                |_| None,
                64, 2_097_151, DEFAULT_LOOP_LIMIT, 2, 0x3f, bit, 0,
            );
            assert_ne!(with_bit, base_ver, "bit {bit}");
        }
        let fp0 = with_shader_opt_extra(0, translation_fingerprint);
        let ver0 = with_shader_opt_extra(0, versioned_translation_fingerprint);
        for bit in [
            super::bitcode::opt::EXTRA_EXT_FOLD,
            super::bitcode::opt::EXTRA_MEM_FWD,
            super::bitcode::opt::EXTRA_BARRIERS,
            super::bitcode::opt::EXTRA_FAST,
        ] {
            assert_ne!(with_shader_opt_extra(bit, translation_fingerprint), fp0);
            assert_ne!(with_shader_opt_extra(bit, versioned_translation_fingerprint), ver0);
        }
        for tls in [&TEST_OPT_MESH_UNIFORM, &TEST_OPT_MESH_EXCHANGE, &TEST_OPT_MESH_COUNTS] {
            let prev = tls.replace(Some(false));
            let base_fp = translation_fingerprint();
            let base_v = versioned_translation_fingerprint();
            tls.set(Some(true));
            assert_ne!(translation_fingerprint(), base_fp);
            assert_ne!(versioned_translation_fingerprint(), base_v);
            tls.set(prev);
        }
    }
}

#[cfg(all(test, windows))]
mod extra_opt_parity_tests {
    use super::bitcode::opt::{
        EXTRA_ALL, EXTRA_BARRIERS, EXTRA_EXT_FOLD, EXTRA_FAST, EXTRA_MEM_FWD,
    };
    use super::with_shader_opt_extra;

    #[test]
    fn each_extra_opt_pass_preserves_gpu_and_warp_parity_fixtures() {
        for pass in [
            EXTRA_EXT_FOLD,
            EXTRA_MEM_FWD,
            EXTRA_BARRIERS,
            EXTRA_FAST,
            EXTRA_ALL,
        ] {
            with_shader_opt_extra(pass, || {
                super::valu_tests::v_med3_f32_matches_rdna2_with_nan();
                super::valu_tests::v_sin_and_v_cos_f32_reduce_large_turns();
                super::valu_tests::glc_heap_uav_loads_stores_and_atomics_execute_on_gpu();
                super::valu_tests::smem_vector_load_matches_scalar_on_gpu_and_warp();
                super::valu_tests::narrow64_const_shift_matches_64bit_on_gpu_and_warp();
                super::intersect_tests::the_64_bit_node_test_in_a_host_buffer_matches_the_reference_on_the_card();
                super::wave64_tests::a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit();
            });
        }
    }
}
