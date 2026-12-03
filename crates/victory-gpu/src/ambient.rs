//! A least amount of indirect light.
//!
//! Grand Theft Auto VI's indirect diffuse light comes from probes it fills
//! by tracing rays, which do not run here yet: its program that resolves
//! them (`CS_ScreenProbes_TemporalResolve_*`) leaves next to nothing, and
//! whatever the sun does not reach directly is black. Right after that
//! program, its output is replaced by a constant (it used to be a floor
//! under what the program wrote, but that is garbage: see the shader). The
//! constant is the same everywhere: the light in these images does not go with the title's exposure
//! (well-lit surfaces hold about the same in a shot at -5.5 EV and in one at
//! -9.75). The title's own lighting then applies it with the surfaces'
//! colors. Raised, not added: the result is the next frame's history.
//!
//! `VICTORY_AMBIENT=<level>` sets it (0.6 by default, 0 for none); `off`
//! keeps the title's own output. When unset and ray tracing is active, the
//! stand-in steps aside automatically (`VICTORY_AMBIENT=off` behavior) so the
//! title's resolve output is used.
//! shortcut: the same light everywhere, from everywhere; gone once rays run.
//!
//! `VICTORY_AMBIENT_AIR` and `VICTORY_AMBIENT_ALPHA` cap the fog and
//! translucent lighting volumes at a multiple of captured surface radiance.
//! Each bound is disabled when its setting is unset or zero.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{PCSTR, s};

use crate::host::{HostList, host};
use crate::object::This;

/// The programs it follows, by the start of their name.
pub(crate) const PROGRAM: &[u8] = b"CS_ScreenProbes_TemporalResolve";
/// The program that caches visible surface radiance for the next frame.
pub(crate) const RADIANCE_PROGRAM: &[u8] = b"CS_CacheScreenSpaceRadiance";
/// Where they write the indirect diffuse light (R9G9B9E5 as 32-bit
/// integers): root parameter and place in its table.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
/// Where visible surface radiance is written (`CS_CacheScreenSpaceRadiance`).
pub(crate) const RADIANCE: (u8, u32) = (1, 16);

/// The last writers of the two RGB lighting volumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Volume {
    Air,
    Alpha,
}

impl Volume {
    pub(crate) fn from_container(bytes: &[u8]) -> Option<Self> {
        [
            (b"CS_AccumulateLocalLightInscatteringVolume".as_slice(), Self::Air),
            (b"CS_SpatialFilterAlpha".as_slice(), Self::Alpha),
        ]
        .into_iter()
        .find_map(|(name, role)| memchr::memmem::find(bytes, name).map(|_| role))
    }

    /// Root table slot and offset in DWORDs. The alpha direction has its own UAV.
    pub(crate) fn output(self) -> (u8, u32) {
        match self {
            Self::Air => (1, 32),
            Self::Alpha => (1, 24),
        }
    }

    fn switch(self) -> &'static str {
        match self {
            Self::Air => "VICTORY_AMBIENT_AIR",
            Self::Alpha => "VICTORY_AMBIENT_ALPHA",
        }
    }

    pub(crate) fn multiple(self) -> Option<f32> {
        static AIR: OnceLock<Option<f32>> = OnceLock::new();
        static ALPHA: OnceLock<Option<f32>> = OnceLock::new();
        let setting = match self {
            Self::Air => &AIR,
            Self::Alpha => &ALPHA,
        };
        *setting.get_or_init(|| parse_multiple(std::env::var(self.switch()).ok().as_deref()))
    }
}

fn parse_multiple(value: Option<&str>) -> Option<f32> {
    value?.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0)
}

pub(crate) fn volumes_on() -> bool {
    Volume::Air.multiple().is_some() || Volume::Alpha.multiple().is_some()
}

fn gi_enabled_from(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// Whether the tiled screen-space SH ambient GI pass is enabled
/// (`VICTORY_AMBIENT_GI=1`, off by default; constant ambient stays default).
pub(crate) fn gi_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("VICTORY_AMBIENT_GI").ok();
        gi_enabled_from(value.as_deref())
    })
}

fn once_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_ONCE").is_some_and(|v| v == "1"))
}

/// 0.6 looked balanced in run a2. `VICTORY_AMBIENT=off` leaves what the
/// title's resolve wrote; 0 is no indirect diffuse light at all.
const DEFAULT: f32 = 0.6;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Setting {
    Auto,
    Explicit(Option<f32>),
}

fn parse_setting(value: Option<&str>) -> Setting {
    let Some(raw) = value else {
        return Setting::Auto;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Setting::Auto;
    }
    if trimmed.eq_ignore_ascii_case("off") {
        return Setting::Explicit(None);
    }
    match trimmed
        .parse::<f32>()
        .ok()
        .filter(|l| l.is_finite() && *l >= 0.0)
    {
        Some(level) => Setting::Explicit(Some(level)),
        None => Setting::Auto,
    }
}

fn level_for(setting: Setting, rays: bool) -> Option<f32> {
    match setting {
        Setting::Explicit(level) => level,
        Setting::Auto => (!rays).then_some(DEFAULT),
    }
}

/// The floor; `None` if off or stepped aside for active ray tracing.
pub(crate) fn level() -> Option<f32> {
    static SETTING: OnceLock<Setting> = OnceLock::new();
    let setting = *SETTING.get_or_init(|| {
        let value = std::env::var("VICTORY_AMBIENT").ok();
        parse_setting(value.as_deref())
    });
    level_for(setting, crate::pipeline::rays_running())
}

/// The light's colour: warm white, or what `VICTORY_AMBIENT_TINT=r,g,b`
/// gives. With `VICTORY_AMBIENT_FILE=<file>` (diagnostics builds) the file's
/// `level r g b` is read again twice a second, to tune both by eye in a
/// running game.
fn tint() -> [f32; 3] {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, tint)) = *live {
        return tint;
    }
    static SET: OnceLock<[f32; 3]> = OnceLock::new();
    *SET.get_or_init(|| {
        let set: Vec<f32> = std::env::var("VICTORY_AMBIENT_TINT")
            .unwrap_or_default()
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        match set[..] {
            [r, g, b] => [r, g, b],
            _ => [1.0, 0.98, 0.94],
        }
    })
}

/// The level and colour last read from `VICTORY_AMBIENT_FILE`, if any.
static LIVE: std::sync::Mutex<Option<(f32, [f32; 3])>> = std::sync::Mutex::new(None);

/// The program that writes the title's reflections for the last time in a
/// frame, by the start of its name, and where it writes them (R9G9B9E5 as
/// 32-bit integers): root parameter and place in its table. The lighting
/// programs read that image next.
///
/// Without rays the reflections are the sky's, unoccluded, wherever a
/// surface is glossy: indoors a wooden floor, a counter and glass tops wore
/// a white glaze five to ten times brighter than anything in the room (run
/// ciel1, 2026-11-25; it did not move with the ambient level). They are held
/// to a part of the light around ([`keep_cap`]).
pub(crate) const REFLECTED: &[u8] = b"CS_UpdateHistory";
pub(crate) const REFLECTIONS: (u8, u32) = (1, 40);

/// The most a reflection may hold, as a part of the ambient light's level:
/// `VICTORY_AMBIENT_REFLECT=<part>` (0.5 by default; 0 leaves the title's
/// reflections alone); a ninth number in the file sets it in a running game.
/// shortcut: stands in for what the title's traced reflections would see.
static KEEP: std::sync::Mutex<Option<f32>> = std::sync::Mutex::new(None);

fn keep_cap() -> f32 {
    if let Some(live) = *KEEP.lock().unwrap_or_else(|e| e.into_inner()) {
        return live;
    }
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var("VICTORY_AMBIENT_REFLECT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|k: &f32| k.is_finite() && *k >= 0.0)
            .unwrap_or(0.5)
    })
}

/// The program that draws the sky as the title reflects it, by the start of
/// its name: a small image of the whole sky, in the light's own units.
pub(crate) const SKY: &[u8] = b"ps_sky_paraboloid_reflection";

/// The image that program last drew into.
static SKY_IMAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn sky_drawn(image: usize) {
    SKY_IMAGE.store(image, Ordering::Relaxed);
}

/// The light follows the sky: its level and colour are the sky image's mean
/// times a gain, over a least bluish level. Hand-set levels that looked
/// right were 0.07 at night, 0.3 at dusk and 1.4 at noon (runs lum1, pr1,
/// av1, 2026-11-25), with sky means of 0.001 at night and 0.65 at dawn; one
/// level for all hours either drowned the title's own shadows or left what
/// the sun does not reach black. `VICTORY_AMBIENT_SKY=gain,least` turns it
/// on (unfinished: see [`follow`]); a file of two numbers, or six with the
/// shading's, does so in a running game.
/// shortcut: the sky's mean stands in for the light the title's traced
/// probes would gather; indoors it is the sky's too.
static FOLLOW: std::sync::Mutex<Option<Option<[f32; 2]>>> = std::sync::Mutex::new(None);

fn follow() -> Option<[f32; 2]> {
    if let Some(live) = *FOLLOW.lock().unwrap_or_else(|e| e.into_inner()) {
        return live;
    }
    static SET: OnceLock<Option<[f32; 2]>> = OnceLock::new();
    *SET.get_or_init(|| {
        // Off unless asked for: it does not work yet. The image the sky
        // program draws into is not the one expected here, and the sky is in
        // the scene's units while the light is exposed already, so the
        // title's exposure is needed too.
        let Ok(set) = std::env::var("VICTORY_AMBIENT_SKY") else {
            return None;
        };
        if set.trim() == "off" {
            return None;
        }
        let mut follow = [0.5, 0.05];
        for (to, v) in follow.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        Some(follow)
    })
}

/// Where the resolve reads the scene's depth (reversed, D32 with stencil):
/// root parameter and place in its table.
pub(crate) const DEPTH: (u8, u32) = (0, 464);

/// How much less of the light reaches creases and corners, worked out from
/// the depth image alone: strength (0 for none), the radius looked at in
/// metres, the near plane's distance, and the tangent of half the vertical
/// field of view (the last two are guesses the picture is not sensitive
/// to). `VICTORY_AMBIENT_SHADE=s,r,n,t` sets them; the file's values after
/// its first four replace them.
/// shortcut: stands in for the occlusion the title's traced probes carry.
static SHADE: std::sync::Mutex<Option<[f32; 4]>> = std::sync::Mutex::new(None);

fn shade() -> [f32; 4] {
    if let Some(live) = *SHADE.lock().unwrap_or_else(|e| e.into_inner()) {
        return live;
    }
    static SET: OnceLock<[f32; 4]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6, 0.1, 0.45];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

/// The level from `VICTORY_AMBIENT_FILE`, if it gave one; starts the thread
/// that reads the file.
fn live_level() -> Option<f32> {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if !cfg!(feature = "diagnostics") {
            return;
        }
        let Some(file) = std::env::var_os("VICTORY_AMBIENT_FILE") else { return };
        let _ = std::thread::Builder::new().name("victory-ambient".into()).spawn(move || {
            loop {
                let read: Vec<f32> = std::fs::read_to_string(&file)
                    .unwrap_or_default()
                    .split_whitespace()
                    .filter_map(|v| v.parse().ok())
                    .collect();
                if let [gain, least, ref rest @ ..] = read[..]
                    && matches!(rest.len(), 0 | 4)
                {
                    if let [s, r, n, t] = rest[..] {
                        *SHADE.lock().unwrap_or_else(|e| e.into_inner()) = Some([s, r, n, t]);
                    }
                    let new = Some(Some([gain, least]));
                    let mut follow = FOLLOW.lock().unwrap_or_else(|e| e.into_inner());
                    if *follow != new {
                        tracing::info!(gain, least, "ambient light follows the sky, set from the file");
                        *follow = new;
                    }
                } else if let [level, r, g, b, ref rest @ ..] = read[..] {
                    *FOLLOW.lock().unwrap_or_else(|e| e.into_inner()) = Some(None);
                    if let [s, r, n, t, ref last @ ..] = rest[..] {
                        *SHADE.lock().unwrap_or_else(|e| e.into_inner()) = Some([s, r, n, t]);
                        if let [k] = last[..] {
                            *KEEP.lock().unwrap_or_else(|e| e.into_inner()) = Some(k.max(0.0));
                        }
                    }
                    let new = Some((level.max(0.0), [r, g, b]));
                    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
                    if *live != new {
                        tracing::info!(level, r, g, b, "ambient light set from the file");
                        *live = new;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        });
    });
    LIVE.lock().unwrap_or_else(|e| e.into_inner()).map(|(level, _)| level)
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=11, b0), DescriptorTable(UAV(u0), SRV(t0), SRV(t1))"
cbuffer Floor : register(b0) {
    float level; float3 tint;
    float strength; float radius; float near; float tan_y;
    float gain; float least;
    float held;
};
Texture2D<float3> sky : register(t1);
// The light, from the sky's mean when it follows the sky (gain above 0).
float3 from_around() {
    if (gain <= 0.0) return tint * level;
    uint sw, sh;
    sky.GetDimensions(sw, sh);
    float3 sum = 0.0;
    const int N = 6;
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
            // The sun's own texels are held down: it lights by itself.
            sum += min(sky.Load(int3((x * 2 + 1) * sw / (N * 2), (y * 2 + 1) * sh / (N * 2), 0)), 8.0);
    return sum / (N * N) * gain + float3(0.6, 0.75, 1.0) * least;
}
RWTexture2D<uint> light : register(u0);
Texture2D<float> depth : register(t0);
// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = near / max(d, 1e-7);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}
// How much of the light from around reaches the texel: 1 in the open.
float open_to_light(int2 p, float2 size) {
    float3 c = seen(p, size);
    if (c.z > 400.0) return 1.0;
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx));
    if (dot(n, c) > 0.0) n = -n;
    float px = radius * size.y / (2.0 * tan_y * c.z);
    if (px < 1.5) return 1.0;
    px = min(px, 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    float sum = 0.0;
    const int N = 16;
    for (int i = 0; i < N; i++) {
        float a = i * 2.399963 + noise * 6.2831853;
        float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
        float3 v = seen(p + int2(round(o)), size) - c;
        float vv = dot(v, v);
        float over = dot(v, n) - 0.004 * c.z - 0.005;
        sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
    }
    return saturate(1.0 - strength * 2.0 * sum / N);
}
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float most = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(most, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (most * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    light.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    // What the resolve left is not kept: without rays its inputs are never
    // written and it holds whatever their memory did (bright magenta on
    // translucent surfaces, blocks of colours indoors: run v6, 2026-11-25).
    if (held > 0.0) {
        // Reflections: no brighter than a part of the light around.
        const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
        float3 seen_there = unpack(light[at.xy]);
        float most = dot(from_around(), LUMA) * held;
        float has = dot(seen_there, LUMA);
        if (has > most) light[at.xy] = pack(seen_there * (most / has));
        return;
    }
    float open = strength > 0.0 ? open_to_light(int2(at.xy), float2(w, h)) : 1.0;
    light[at.xy] = pack(from_around() * open);
}
"#;

/// Views, used in turn: more than the passes of every list in flight.
const SLOTS: u32 = 1024;

const GI_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=13, b0), DescriptorTable(UAV(u0), SRV(t0)), UAV(u1), UAV(u2)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
cbuffer Set : register(b0) {
    float level;
#ifdef VOLUME
    uint volume_depth;
#else
    float has_depth;
#endif
    float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float volume_cap; float reflect_cap;
    float once;
};
Texture2D<float> depth : register(t0);
#define SHARES (2 * CELLS + 1)
RWStructuredBuffer<float4> cells : register(u1);
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any((asuint(c) & 0x7f800000u) == 0x7f800000u) ? 0.0 : c;
        c /= max(1.0, dot(c, LUMA) / 20.0);
        float4 share = cells[SHARES + (at.y * CX + at.x) * 25 + y * 5 + x];
        sum += once > 0.0 && share.y > 0.0 ? c * saturate(share.x) : c;
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
groupshared float3 g_mean[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void mean(uint gi : SV_GroupIndex) {
    float3 sum = 0;
    for (uint i = gi; i < CELLS; i += 64) sum += cells[i].rgb;
    g_mean[gi] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32; s > 0; s >>= 1) {
        if (gi < s) g_mean[gi] += g_mean[gi + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0) {
        float4 was = cells[CELLS];
        float3 now = g_mean[0] / CELLS;
        cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, follow) : now, 1.0);
    }
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
groupshared float4 g_pos[128];
groupshared float4 g_col[128];
[RootSignature(RS)]
[numthreads(16, 8, 1)]
void gather(uint3 at : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    bool valid = (at.x < PX && at.y < PY);
    float2 size = float2(width, height);
    float3 p = valid ? seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size) : float3(0.0, 0.0, 1.0);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float r2_q = 0.25 * r2;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    // CELLS = 64 * 36 = 2304 = 18 * 128 exact tiles; 128x less global bandwidth.
    for (uint base = 0; base < CELLS; base += 128) {
        g_pos[gi] = cells[CELLS + 1 + base + gi];
        g_col[gi] = cells[base + gi];
        GroupMemoryBarrierWithGroupSync();
        if (valid) {
            [loop]
            for (uint j = 0; j < 128; j += 8) {
                [unroll]
                for (uint k = 0; k < 8; k++) {
                    float4 c = g_pos[j + k];
                    float3 L = g_col[j + k].rgb;
                    float3 d = c.xyz - p;
                    float dd = dot(d, d);
                    float w = c.w / (dd + r2);
                    float3 wdir = d * (w * rsqrt(dd + r2_q));
                    whole += w;
                    toward += wdir;
                    light += w * L;
                    red += L.r * wdir;
                    green += L.g * wdir;
                    blue += L.b * wdir;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (!valid) return;
    float inv_whole = 1.0 / max(whole, 1e-6);
    light *= inv_whole;
    toward *= inv_whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red * inv_whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green * inv_whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue * inv_whole - light.b * toward, light.b);
    if (at0 == 0) points[PX * PY * 3] = has_depth;
}
#endif

#ifdef VOLUME
RWTexture3D<float3> volume : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void bound_volume(uint3 at : SV_DispatchThreadID) {
    if (any(at >= uint3(width, height, volume_depth))) return;

    float3 rgb = volume[at];
    if (any((asuint(rgb) & 0x7f800000u) == 0x7f800000u)) {
        volume[at] = 0.0;
        return;
    }
    float4 mean = cells[CELLS];
    if (mean.a <= 0.0) return;
    float2 uv = (float2(at.xy) + 0.5) / float2(width, height);
    uint2 tile = min(uint2(uv * float2(CX, CY)), uint2(CX - 1, CY - 1));
    float3 local = cells[tile.y * CX + tile.x].rgb;
    if (points[PX * PY * 3].w > 0.0) {
        uint2 q = min(uint2(uv * float2(PX, PY)), uint2(PX - 1, PY - 1));
        uint p = (q.y * PX + q.x) * 3;
        local = float3(points[p].w, points[p + 1].w, points[p + 2].w);
    }
    // Near the eye use the running mean. Farther away give more weight to
    // radiance along the view ray, so bright outdoor views can stay bright.
    float cap = volume_cap * lerp(dot(mean.rgb, LUMA), dot(local, LUMA), float(at.z) / float(volume_depth));
    float luminance = dot(rgb, LUMA);
    if (luminance > cap) volume[at] = rgb * (cap / luminance);
}
#endif

#if defined(RAISE) || defined(REFLECT)
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
#endif

#ifdef REFLECT
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void hold_reflections(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(width, height) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 local_l = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float3 around = lerp(local_l, cells[CELLS].rgb, 0.25) * level;
    float3 seen_there = unpack(light[p]);
    float cap = max(dot(around, LUMA) * reflect_cap, 1e-6);
    float has = dot(seen_there, LUMA);
    if (has > cap) {
        light[p] = pack(seen_there * (cap / has));
    }
}
#endif

#ifdef RAISE
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        float inv_r2 = 1.0 / max(radius * radius, 1e-6);
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float sa, ca;
            sincos(a, sa, ca);
            float2 o = float2(ca, sa) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) * rsqrt(vv + 1e-6) * saturate(1.0 - vv * inv_r2);
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
    }
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / max(c.z, 1e-6));
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    float3 found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level * open;
    float3 was = unpack(light[p]);
    if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
    if (was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    float top = max(dot(found, LUMA) * most, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    float3 now = max(was, found);
    light[p] = pack(now);
    if (once > 0.0) {
        float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
        uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
        uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
        if (q.x == uint(p.x) && q.y == uint(p.y)) {
            float share = dot(was, LUMA) / max(dot(now, LUMA), 1e-6);
            cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(share, 1.0, 0.0, 0.0);
        }
    }
}
#endif
"#;

const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS) * 16;
// Three float4s per point plus a GPU-written flag that the gather has run.
const POINT_BYTES: u64 = (160 * 90 * 3 + 1) * 16;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

struct GiPass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    reflect: ID3D12PipelineState,
    volume: OnceLock<Option<ID3D12PipelineState>>,
    cells: ID3D12Resource,
    points: ID3D12Resource,
    views: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
    kept: AtomicBool,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for GiPass {}
// SAFETY: as above.
unsafe impl Sync for GiPass {}

fn compile_shader(source: &str, name: PCSTR, entry: PCSTR) -> windows::core::Result<Vec<u8>> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            name,
            None,
            None,
            entry,
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    let text = |b: &ID3DBlob| {
        // SAFETY: the blob's own bytes.
        unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) }
            .to_vec()
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            tracing::warn!("ambient light: {}", String::from_utf8_lossy(&text(&errors)));
        }
        return Err(e);
    }
    Ok(text(&code.ok_or_else(windows::core::Error::empty)?))
}

fn create_compute_pso(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    code: &[u8],
) -> windows::core::Result<ID3D12PipelineState> {
    // SAFETY: `root` is live and `code` is valid DXBC bytecode.
    unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })
    }
}

fn create_descriptor_heap(
    device: &ID3D12Device,
    count: u32,
) -> windows::core::Result<(ID3D12DescriptorHeap, u32)> {
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // SAFETY: plain shader-visible descriptor heap creation.
    unsafe {
        let heap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: count,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        crate::card_ledger::watch_views(&heap);
        Ok((heap, device.GetDescriptorHandleIncrementSize(kind)))
    }
}

fn uav_buffer_on(device: &ID3D12Device, size: u64) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain committed UAV buffer creation.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )?;
    }
    let buffer = buffer.ok_or_else(windows::core::Error::empty)?;
    crate::card_ledger::watch_committed(&buffer, crate::card_ledger::AMBIENT);
    Ok(buffer)
}

fn make(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let code = compile_shader(SOURCE, s!("ambient"), s!("main"))?;
    // SAFETY: the root signature is inside the shader; plain creations.
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &code)? };
    let pso = create_compute_pso(device, &root, &code)?;
    let (views, step) = create_descriptor_heap(device, SLOTS * 3)?;
    Ok(Pass {
        root,
        pso,
        views,
        step,
        next: AtomicU32::new(0),
    })
}

fn make_gi(device: &ID3D12Device) -> windows::core::Result<GiPass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry: PCSTR| -> windows::core::Result<ID3D12PipelineState> {
        let code = compile_shader(&format!("#define {part}\n{GI_SOURCE}"), s!("ambient_gi"), entry)?;
        if root.is_none() {
            // SAFETY: the root signature is embedded in the shader bytecode.
            root = Some(unsafe { device.CreateRootSignature(0, &code)? });
        }
        create_compute_pso(
            device,
            root.as_ref().ok_or_else(windows::core::Error::empty)?,
            &code,
        )
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let reflect = pipeline("REFLECT", s!("hold_reflections"))?;
    let (views, step) = create_descriptor_heap(device, SLOTS * 2)?;
    Ok(GiPass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        reflect,
        volume: OnceLock::new(),
        cells: uav_buffer_on(device, CELL_BYTES)?,
        points: uav_buffer_on(device, POINT_BYTES)?,
        views,
        step,
        next: AtomicU32::new(0),
        kept: AtomicBool::new(false),
    })
}

fn gi_pass() -> Option<&'static GiPass> {
    static PASS: OnceLock<Option<GiPass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make_gi(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "no ambient GI pass"))
            .ok()
    })
    .as_ref()
}

fn uav_barrier_desc() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    }
}

fn uav_barrier(list: &HostList) {
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.barriers(&[uav_barrier_desc()]) };
}

fn light_format_ok(format: DXGI_FORMAT, typeless: bool) -> bool {
    format == DXGI_FORMAT_R32_UINT || (typeless && format == DXGI_FORMAT_R32_TYPELESS)
}

fn depth_srv_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R32G8X24_TYPELESS => Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS),
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => Some(DXGI_FORMAT_R32_FLOAT),
        _ => None,
    }
}

fn radiance_uav_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R11G11B10_FLOAT
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R32G32B32A32_FLOAT => Some(format),
        DXGI_FORMAT_R16G16B16A16_TYPELESS => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        DXGI_FORMAT_R32G32B32A32_TYPELESS => Some(DXGI_FORMAT_R32G32B32A32_FLOAT),
        _ => None,
    }
}

fn gi_constants(
    level: f32,
    width: u32,
    height: u32,
    shade: [f32; 4],
    reflect_cap: f32,
    once: bool,
) -> [u32; 13] {
    let [strength, radius, near, tan_y] = shade;
    [
        level.to_bits(),
        0.0f32.to_bits(),
        strength.to_bits(),
        radius.to_bits(),
        near.to_bits(),
        tan_y.to_bits(),
        width,
        height,
        0.04f32.to_bits(),
        4.0f32.to_bits(),
        0.0f32.to_bits(),
        reflect_cap.to_bits(),
        if once { 1.0f32 } else { 0.0f32 }.to_bits(),
    ]
}

impl GiPass {
    fn bind_slot(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        uav: &ID3D12Resource,
        uav_format: DXGI_FORMAT,
        depth: Option<(&ID3D12Resource, DXGI_FORMAT)>,
        constants: &[u32; 13],
    ) {
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: uav_format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        self.bind_views(device, list, uav, &desc, depth, constants);
    }

    fn bind_views(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        uav: &ID3D12Resource,
        desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC,
        depth: Option<(&ID3D12Resource, DXGI_FORMAT)>,
        constants: &[u32; 13],
    ) {
        let slot = self.next.fetch_add(1, Ordering::Relaxed) % SLOTS * 2;
        // SAFETY: `self.views` is shader-visible and holds `SLOTS * 2` descriptors;
        // `uav`, `depth`, `self.cells`, and `self.points` are kept live by the caller.
        unsafe {
            let cpu = self.views.GetCPUDescriptorHandleForHeapStart();
            let gpu = self.views.GetGPUDescriptorHandleForHeapStart();
            let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu.ptr + (slot * self.step) as usize,
            };
            device.CreateUnorderedAccessView(uav, None::<&ID3D12Resource>, Some(desc), at);

            let (depth_res, depth_fmt) = match depth {
                Some((res, fmt)) => (Some(res), fmt),
                None => (None, DXGI_FORMAT_R32_FLOAT),
            };
            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: depth_fmt,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            };
            let beside = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: at.ptr + self.step as usize,
            };
            device.CreateShaderResourceView(depth_res, Some(&srv_desc), beside);

            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetComputeRoot32BitConstants(0, 13, constants.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: gpu.ptr + u64::from(slot * self.step),
                },
            );
            list.SetComputeRootUnorderedAccessView(2, self.cells.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, self.points.GetGPUVirtualAddress());
        }
    }

    fn record_keep(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        radiance: &ID3D12Resource,
        format: DXGI_FORMAT,
        once: bool,
        mut barrier: impl FnMut(),
    ) -> bool {
        // SAFETY: `radiance` is a live resource.
        let d = unsafe { radiance.GetDesc() };
        let Some(uav_format) = radiance_uav_format(format) else {
            return false;
        };
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
            || d.Width == 0
            || d.Height == 0
        {
            return false;
        }
        let constants = gi_constants(1.0, d.Width as u32, d.Height, [0.0; 4], 0.0, once);
        barrier();
        self.bind_slot(device, list, radiance, uav_format, None, &constants);
        // SAFETY: open compute list with valid root signature, heaps, and resources.
        unsafe {
            list.SetPipelineState(&self.keep);
            list.Dispatch(8, 9, 1);
            barrier();
            list.SetPipelineState(&self.mean);
            list.Dispatch(1, 1, 1);
        }
        barrier();
        self.kept.store(true, Ordering::Relaxed);
        true
    }

    fn record_resolve(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        light: &ID3D12Resource,
        depth: Option<&ID3D12Resource>,
        level: f32,
        mut shade_params: [f32; 4],
        typeless: bool,
        once: bool,
        mut barrier: impl FnMut(),
    ) -> bool {
        // SAFETY: `light` is a live resource.
        let d = unsafe { light.GetDesc() };
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
            || d.Width == 0
            || d.Height == 0
            || !light_format_ok(d.Format, typeless)
        {
            return false;
        }
        let depth_view = depth.and_then(|t| {
            // SAFETY: `t` is a live resource.
            let td = unsafe { t.GetDesc() };
            let fmt = depth_srv_format(td.Format)?;
            ((td.Width, td.Height) == (d.Width, d.Height)).then_some((t, fmt))
        });
        if depth_view.is_none() {
            shade_params[0] = 0.0;
        }
        let w = d.Width as u32;
        let h = d.Height;
        let mut constants = gi_constants(level, w, h, shade_params, 0.0, once);
        constants[1] = if depth_view.is_some() { 1.0f32 } else { 0.0 }.to_bits();
        barrier();
        self.bind_slot(device, list, light, DXGI_FORMAT_R32_UINT, depth_view, &constants);
        // SAFETY: open compute list with valid root signature, heaps, and resources.
        unsafe {
            list.SetPipelineState(&self.place);
            list.Dispatch(8, 9, 1);
            barrier();
            list.SetPipelineState(&self.gather);
            list.Dispatch(10, 12, 1);
            barrier();
            list.SetPipelineState(&self.raise);
            list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
        }
        barrier();
        true
    }

    fn record_reflect(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        image: &ID3D12Resource,
        level: f32,
        held: f32,
        typeless: bool,
        mut barrier: impl FnMut(),
    ) -> bool {
        // SAFETY: `image` is a live resource.
        let d = unsafe { image.GetDesc() };
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
            || d.Width == 0
            || d.Height == 0
            || !light_format_ok(d.Format, typeless)
        {
            return false;
        }
        let w = d.Width as u32;
        let h = d.Height;
        let constants = gi_constants(level, w, h, [0.0; 4], held, false);
        barrier();
        self.bind_slot(device, list, image, DXGI_FORMAT_R32_UINT, None, &constants);
        // SAFETY: open compute list with valid root signature, heaps, and resources.
        unsafe {
            list.SetPipelineState(&self.reflect);
            list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
        }
        barrier();
        true
    }
}

/// Captures visible surface radiance for ambient GI and the volume bounds.
pub(crate) fn keep(list: &HostList, radiance: This) -> bool {
    let gi_enabled = gi_on();
    if !(gi_enabled && level().is_some() || volumes_on()) {
        return false;
    }
    let (Some(host), Some(gi)) = (host(), gi_pass()) else {
        return false;
    };
    let Some(radiance) = crate::resource::host_resource(radiance) else {
        return false;
    };
    // SAFETY: a live resource.
    let d = unsafe { radiance.GetDesc() };
    let Some(uav_format) = radiance_uav_format(d.Format) else {
        return false;
    };
    list.clock_span(crate::host::card_clock::Kind::Ambient, || {
        list.keep(radiance);
        list.keep(&gi.cells);
        list.keep(&gi.points);
        let ran = gi.record_keep(&host.device, &list.list, radiance, uav_format, gi_enabled && once_on(), || {
            uav_barrier(list);
        });
        if ran {
            static KEPT_ONCE: std::sync::Once = std::sync::Once::new();
            KEPT_ONCE.call_once(|| {
                tracing::info!(
                    width = d.Width,
                    height = d.Height,
                    format = d.Format.0,
                    "ambient light: captured surface radiance"
                );
            });
        }
        ran
    })
}

fn volume_view(
    resource: &D3D12_RESOURCE_DESC,
    view: Option<D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<(D3D12_UNORDERED_ACCESS_VIEW_DESC, [u32; 3])> {
    if resource.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D
        || resource.Format != DXGI_FORMAT_R11G11B10_FLOAT
        || !resource.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    {
        return None;
    }
    let view = view.unwrap_or(D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: resource.Format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture3D: D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            },
        },
    });
    if view.ViewDimension != D3D12_UAV_DIMENSION_TEXTURE3D || view.Format != resource.Format {
        return None;
    }
    // SAFETY: the dimension selects this union member.
    let slice = unsafe { view.Anonymous.Texture3D };
    if slice.MipSlice >= u32::from(resource.MipLevels) {
        return None;
    }
    let width = ((resource.Width as u32) >> slice.MipSlice).max(1);
    let height = (resource.Height >> slice.MipSlice).max(1);
    let depth = (u32::from(resource.DepthOrArraySize) >> slice.MipSlice).max(1);
    let remaining = depth.checked_sub(slice.FirstWSlice)?;
    let count = if slice.WSize == u32::MAX { remaining } else { slice.WSize };
    (count != 0 && count <= remaining).then_some((view, [width, height, count]))
}

fn volume_groups([width, height, depth]: [u32; 3]) -> [u32; 3] {
    [width.div_ceil(8), height.div_ceil(8), depth.div_ceil(2)]
}

fn volume_constants(multiple: f32, [width, height, depth]: [u32; 3]) -> [u32; 13] {
    let mut constants = [0; 13];
    constants[1] = depth;
    constants[6] = width;
    constants[7] = height;
    constants[10] = multiple.to_bits();
    constants
}

fn compile_volume() -> windows::core::Result<Vec<u8>> {
    compile_shader(&format!("#define VOLUME\n{GI_SOURCE}"), s!("ambient_volume"), s!("bound_volume"))
}

/// Clamp the RGB UAV the title just wrote, using the local radiance estimate.
pub(crate) fn bound_volume(
    list: &HostList,
    role: Volume,
    image: This,
    view: Option<&[u32; 10]>,
    multiple: f32,
) -> bool {
    let (Some(host), Some(image)) = (host(), crate::resource::host_resource(image)) else {
        return false;
    };
    // SAFETY: a live resource.
    let desc = unsafe { image.GetDesc() };
    let Some((view, size)) = volume_view(&desc, view.map(crate::descriptor::host::uav_desc)) else {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(?role, format = desc.Format.0, "no ambient volume bound: expected an RGB 3D UAV");
        });
        return false;
    };
    let Some(gi) = gi_pass() else { return false };
    let Some(pso) = gi.volume.get_or_init(|| {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: DXGI_FORMAT_R11G11B10_FLOAT,
            ..Default::default()
        };
        // SAFETY: the feature selector matches the supplied structure.
        unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }.ok()?;
        let needed = D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
        if !support.Support2.contains(needed) {
            tracing::warn!("no ambient volume bound: RGB UAV needs typed loads and stores");
            return None;
        }
        compile_volume()
            .and_then(|code| create_compute_pso(&host.device, &gi.root, &code))
            .inspect_err(|e| tracing::warn!(error = %e, "no ambient volume bound"))
            .ok()
    }) else {
        return false;
    };
    static AIR: std::sync::Once = std::sync::Once::new();
    static ALPHA: std::sync::Once = std::sync::Once::new();
    let first = match role {
        Volume::Air => &AIR,
        Volume::Alpha => &ALPHA,
    };
    first.call_once(|| tracing::info!(?role, ?size, multiple, "ambient volume bound"));
    list.clock_span(crate::host::card_clock::Kind::Ambient, || {
        list.keep(image);
        list.keep(&gi.cells);
        list.keep(&gi.points);
        uav_barrier(list);
        gi.bind_views(&host.device, &list.list, image, &view, None, &volume_constants(multiple, size));
        let [x, y, z] = volume_groups(size);
        // SAFETY: open compute list with the writer's UAV and the radiance buffers bound.
        unsafe {
            list.list.SetPipelineState(pso);
            list.list.Dispatch(x, y, z);
        }
        uav_barrier(list);
    });
    true
}

/// Raises what `light` holds to the floor, in `list`, after the program that
/// wrote it as an image. Whether it recorded anything (the list's bindings
/// are then ours).
pub(crate) fn raise(list: &HostList, light: This, depth: Option<This>) -> bool {
    if gi_on()
        && let (Some(level), Some(host), Some(gi)) = (level(), host(), gi_pass())
        && gi.kept.load(Ordering::Relaxed)
        && let Some(light_res) = crate::resource::host_resource(light)
    {
        // SAFETY: a live resource.
        let d = unsafe { light_res.GetDesc() };
        static OTHER_GI: std::sync::Once = std::sync::Once::new();
        if !light_format_ok(d.Format, typeless_light()) {
            OTHER_GI.call_once(|| tracing::warn!(format = d.Format.0, "no ambient GI: another format"));
            return false;
        }
        let level = live_level().unwrap_or(level);
        static ONCE_GI: std::sync::Once = std::sync::Once::new();
        ONCE_GI.call_once(|| {
            tracing::info!(level, width = d.Width, height = d.Height, "ambient GI light");
        });
        return list.clock_span(crate::host::card_clock::Kind::Ambient, || {
            list.keep(light_res);
            list.keep(&gi.cells);
            list.keep(&gi.points);
            let depth_res = depth.and_then(crate::resource::host_resource).filter(|t| {
                // SAFETY: a live resource.
                let td = unsafe { t.GetDesc() };
                depth_srv_format(td.Format).is_some() && (td.Width, td.Height) == (d.Width, d.Height)
            });
            if let Some(depth_res) = depth_res {
                list.keep(depth_res);
            }
            gi.record_resolve(
                &host.device,
                &list.list,
                light_res,
                depth_res,
                level,
                shade(),
                typeless_light(),
                once_on(),
                || uav_barrier(list),
            )
        });
    }
    list.clock_span(crate::host::card_clock::Kind::Ambient, || record(list, light, depth, 0.0))
}

/// Holds the reflections in `image` to a part of the ambient light, in
/// `list`, after the program that wrote them last. Whether it recorded
/// anything (the list's bindings are then ours).
pub(crate) fn hold(list: &HostList, image: This) -> bool {
    let held = keep_cap();
    if held <= 0.0 {
        return false;
    }
    let ran = if gi_on()
        && let (Some(level), Some(host), Some(gi)) = (level(), host(), gi_pass())
        && gi.kept.load(Ordering::Relaxed)
        && let Some(image_res) = crate::resource::host_resource(image)
    {
        // SAFETY: a live resource.
        let d = unsafe { image_res.GetDesc() };
        if !light_format_ok(d.Format, typeless_light()) {
            return false;
        }
        let level = live_level().unwrap_or(level);
        list.clock_span(crate::host::card_clock::Kind::Ambient, || {
            list.keep(image_res);
            list.keep(&gi.cells);
            list.keep(&gi.points);
            gi.record_reflect(&host.device, &list.list, image_res, level, held, typeless_light(), || {
                uav_barrier(list);
            })
        })
    } else {
        list.clock_span(crate::host::card_clock::Kind::Ambient, || record(list, image, None, held))
    };
    if !ran {
        return false;
    }
    static HELD: std::sync::Once = std::sync::Once::new();
    HELD.call_once(|| tracing::info!(held, "reflections held to the ambient light"));
    true
}

/// Whether a typeless 32-bit light texture gets the light too
/// (`VICTORY_AMBIENT_TYPELESS=1`, off by default).
fn typeless_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_TYPELESS").is_some_and(|v| v == "1"))
}

fn record(list: &HostList, light: This, depth: Option<This>, held: f32) -> bool {
    let (Some(level), Some(host)) = (level(), host()) else {
        return false;
    };
    let Some(light) = crate::resource::host_resource(light) else {
        return false;
    };
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    let Some(pass) = PASS
        .get_or_init(|| {
            make(&host.device)
                .inspect_err(|e| tracing::warn!(error = %e, "no ambient light"))
                .ok()
        })
        .as_ref()
    else {
        return false;
    };
    // SAFETY: a live resource.
    let d = unsafe { light.GetDesc() };
    // The view below is R32_UINT, which a typeless 32-bit texture takes too:
    // the light's host copy is made typeless when the title also reads it
    // through a view of another format (shared exponent), and the light was
    // then left out whole, shadows black.
    static OTHER: std::sync::Once = std::sync::Once::new();
    if !light_format_ok(d.Format, typeless_light()) {
        OTHER.call_once(|| tracing::warn!(format = d.Format.0, "no ambient light: another format"));
        return false;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(level, width = d.Width, height = d.Height, "ambient light");
    });
    let slot = pass.next.fetch_add(1, Ordering::Relaxed) % SLOTS * 3;
    // The sky image, if the light follows it and the title has drawn it.
    let sky_image = SKY_IMAGE.load(Ordering::Relaxed) as This;
    let sky = follow().and_then(|f| {
        let t = crate::resource::host_resource(sky_image)?;
        // SAFETY: a live resource.
        let d = unsafe { t.GetDesc() };
        (d.Format == DXGI_FORMAT_R11G11B10_FLOAT && d.DepthOrArraySize == 1).then_some((t, f))
    });
    static FOLLOWS: std::sync::Once = std::sync::Once::new();
    if let Some((t, f)) = sky {
        FOLLOWS.call_once(|| tracing::info!(gain = f[0], least = f[1], "ambient light follows the sky"));
        list.keep(t);
        crate::list::ensure_state(
            list,
            sky_image,
            (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0) as u32,
        );
    }
    list.keep(light);
    // The depth the resolve just read, in the state it read it in; of the
    // light's size, or the shading is left out.
    let depth = depth.and_then(crate::resource::host_resource).filter(|t| {
        // SAFETY: a live resource.
        let t = unsafe { t.GetDesc() };
        depth_srv_format(t.Format).is_some() && (t.Width, t.Height) == (d.Width, d.Height)
    });
    if let Some(depth) = depth {
        list.keep(depth);
    }
    uav_barrier(list);
    let l = &list.list;
    // SAFETY: an open list; a live texture the list keeps, in the
    // unordered-access state as the program before left it; a view in a slot
    // no list in flight reads.
    unsafe {
        let cpu = pass.views.GetCPUDescriptorHandleForHeapStart();
        let gpu = pass.views.GetGPUDescriptorHandleForHeapStart();
        let at = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu.ptr + (slot * pass.step) as usize,
        };
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        host.device
            .CreateUnorderedAccessView(light, None::<&ID3D12Resource>, Some(&view), at);
        let depth_fmt = depth
            .and_then(|t| depth_srv_format(t.GetDesc().Format))
            .unwrap_or(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS);
        let seen = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: depth_fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        let beside = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at.ptr + pass.step as usize };
        host.device.CreateShaderResourceView(depth, Some(&seen), beside);
        let around = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R11G11B10_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        let third = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at.ptr + 2 * pass.step as usize };
        host.device.CreateShaderResourceView(sky.map(|(t, _)| t), Some(&around), third);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pso);
        let [r, g, b] = tint();
        let level = live_level().unwrap_or(level);
        let [strength, radius, near, tan_y] = shade();
        let strength = if depth.is_some() { strength } else { 0.0 };
        let [gain, least] = sky.map_or([0.0, 0.0], |(_, f)| f);
        let constants = [level, r, g, b, strength, radius, near, tan_y, gain, least, held];
        l.SetComputeRoot32BitConstants(0, 11, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu.ptr + u64::from(slot * pass.step),
            },
        );
        l.Dispatch((d.Width as u32).div_ceil(8), d.Height.div_ceil(8), 1);
    }
    uav_barrier(list);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

    /// The pass compiles with the system's compiler and the host takes it.
    #[test]
    fn ambient_pass_builds() {
        let Some(host) = crate::host::host() else {
            return;
        };
        super::make(&host.device).expect("the ambient pass");
    }

    #[test]
    fn ambient_steps_aside_when_rays_run_unless_explicitly_set() {
        use super::{DEFAULT, Setting, level_for, parse_setting};

        assert_eq!(parse_setting(None), Setting::Auto);
        assert_eq!(parse_setting(Some("  ")), Setting::Auto);
        assert_eq!(parse_setting(Some("off")), Setting::Explicit(None));
        assert_eq!(parse_setting(Some("0.25")), Setting::Explicit(Some(0.25)));

        assert_eq!(level_for(Setting::Auto, false), Some(DEFAULT));
        assert_eq!(level_for(Setting::Auto, true), None);
        assert_eq!(level_for(Setting::Explicit(None), false), None);
        assert_eq!(level_for(Setting::Explicit(Some(0.25)), true), Some(0.25));
    }

    #[test]
    fn gi_switch_defaults_off() {
        assert!(!gi_enabled_from(None));
        assert!(!gi_enabled_from(Some("")));
        assert!(!gi_enabled_from(Some("0")));
        assert!(!gi_enabled_from(Some("off")));
        assert!(gi_enabled_from(Some("1")));
        assert!(gi_enabled_from(Some(" 1 ")));
    }

    #[test]
    fn volume_roles_follow_only_the_last_writers() {
        assert_eq!(
            Volume::from_container(b"_CS_AccumulateLocalLightInscatteringVolume_Wrapped"),
            Some(Volume::Air),
        );
        assert_eq!(
            Volume::from_container(b"..CS_SpatialFilterAlpha_Wrapped.."),
            Some(Volume::Alpha),
        );
        for other in [
            b"CS_GatherAlphaVBuffer".as_slice(),
            b"CS_ShadeAlpha".as_slice(),
            b"CS_VarianceFilterAlpha".as_slice(),
            RADIANCE_PROGRAM,
            PROGRAM,
        ] {
            assert_eq!(Volume::from_container(other), None);
        }
        assert_eq!(Volume::Air.output(), (1, 32));
        assert_eq!(Volume::Alpha.output(), (1, 24));
    }

    #[test]
    fn volume_bound_parameters() {
        assert_eq!(Volume::Air.switch(), "VICTORY_AMBIENT_AIR");
        assert_eq!(Volume::Alpha.switch(), "VICTORY_AMBIENT_ALPHA");
        assert_eq!(parse_multiple(Some(" 1.5 ")), Some(1.5));
        assert_eq!(parse_multiple(Some("4")), Some(4.0));
        for disabled in [None, Some(""), Some("0"), Some("-1"), Some("NaN"), Some("inf"), Some("off")] {
            assert_eq!(parse_multiple(disabled), None);
        }
        let resource = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            Format: DXGI_FORMAT_R11G11B10_FLOAT,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            Width: 37,
            Height: 19,
            DepthOrArraySize: 31,
            MipLevels: 2,
            ..Default::default()
        };
        let (mut view, size) = volume_view(&resource, None).unwrap();
        assert_eq!(size, [37, 19, 31]);
        assert_eq!(volume_groups(size), [5, 3, 16]);
        assert_eq!(volume_constants(1.5, size)[10], 1.5f32.to_bits());
        view.Anonymous.Texture3D = D3D12_TEX3D_UAV {
            MipSlice: 1,
            FirstWSlice: 10,
            WSize: 5,
        };
        let (view, size) = volume_view(&resource, Some(view)).unwrap();
        assert_eq!(size, [18, 9, 5]);
        assert_eq!(volume_groups(size), [3, 2, 3]);
        let constants = volume_constants(4.0, size);
        assert_eq!(constants[10], 4.0f32.to_bits());
        assert_eq!([constants[6], constants[7], constants[1]], size);
        // SAFETY: this is the 3D view returned above.
        assert_eq!(unsafe { view.Anonymous.Texture3D.FirstWSlice }, 10);
        assert!(volume_view(&D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R32_UINT, ..resource }, None).is_none());
    }

    #[test]
    fn volume_bound_builds() {
        let code = compile_volume().expect("the volume bound shader");
        assert!(!code.is_empty());
        if let Some(device) = crate::inplace::tests::warp() {
            let gi = make_gi(&device).expect("the ambient GI root signature");
            create_compute_pso(&device, &gi.root, &code).expect("the volume bound pipeline");
        }
    }

    fn unpack_rgb9e5(v: u32) -> [f32; 3] {
        let scale = 2.0_f32.powi((v >> 27) as i32 - 24);
        [
            (v & 511) as f32 * scale,
            ((v >> 9) & 511) as f32 * scale,
            ((v >> 18) & 511) as f32 * scale,
        ]
    }

    fn pack_rgb9e5(c: [f32; 3]) -> u32 {
        let c = c.map(|v| v.clamp(0.0, 65408.0));
        let top = c[0].max(c[1]).max(c[2]);
        let mut e = (top.max(1e-9).log2().floor() as i32 + 16).clamp(0, 31);
        let mut scale = 2.0_f32.powi(24 - e);
        if top * scale >= 511.5 {
            e = (e + 1).min(31);
            scale = 2.0_f32.powi(24 - e);
        }
        let r = ((c[0] * scale + 0.5) as u32).min(511);
        let g = ((c[1] * scale + 0.5) as u32).min(511);
        let b = ((c[2] * scale + 0.5) as u32).min(511);
        r | (g << 9) | (b << 18) | ((e as u32) << 27)
    }

    fn pack_r11g11b10(c: [f32; 3]) -> u32 {
        let f11 = |v: f32| -> u32 {
            if v <= 0.0 {
                return 0;
            }
            let bits = v.to_bits();
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            if exp <= 0 {
                return 0;
            }
            let mant = (bits >> 17) & 0x3f;
            ((exp as u32).min(30) << 6) | mant
        };
        let f10 = |v: f32| -> u32 {
            if v <= 0.0 {
                return 0;
            }
            let bits = v.to_bits();
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            if exp <= 0 {
                return 0;
            }
            let mant = (bits >> 18) & 0x1f;
            ((exp as u32).min(30) << 5) | mant
        };
        f11(c[0]) | (f11(c[1]) << 11) | (f10(c[2]) << 22)
    }

    struct WarpRig {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        event: HANDLE,
        submitted: u64,
    }

    impl Drop for WarpRig {
        fn drop(&mut self) {
            // SAFETY: `self.event` is an owned Win32 event handle.
            unsafe { let _ = CloseHandle(self.event); }
        }
    }

    impl WarpRig {
        fn new() -> Option<Self> {
            let device = crate::inplace::tests::warp()?;
            // SAFETY: plain queue, allocator, list, fence, and event creation on WARP.
            unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Self {
                    device,
                    queue,
                    allocator,
                    list,
                    fence,
                    event,
                    submitted: 0,
                })
            }
        }

        fn flush(&mut self) {
            self.submitted += 1;
            // SAFETY: open list submitted to our own queue, waited until completion.
            unsafe {
                self.list.Close().unwrap();
                self.queue.ExecuteCommandLists(&[Some(self.list.clone().into())]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                if self.fence.GetCompletedValue() < self.submitted {
                    self.fence.SetEventOnCompletion(self.submitted, self.event).unwrap();
                    WaitForSingleObject(self.event, INFINITE);
                }
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }

        fn buffer(&self, heap: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain committed buffer creation.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut res,
                    )
                    .unwrap();
            }
            res.unwrap()
        }

        fn tex2d(
            &self,
            width: u32,
            height: u32,
            format: DXGI_FORMAT,
            flags: D3D12_RESOURCE_FLAGS,
            state: D3D12_RESOURCE_STATES,
        ) -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(width),
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain committed texture creation.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut res,
                    )
                    .unwrap();
            }
            res.unwrap()
        }

        fn upload_tex2d(
            &self,
            tex: &ID3D12Resource,
            width: u32,
            height: u32,
            format: DXGI_FORMAT,
            bytes_per_pixel: u32,
            data: &[u8],
            after_state: D3D12_RESOURCE_STATES,
        ) -> ID3D12Resource {
            let row_pitch = (width * bytes_per_pixel).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let total = u64::from(row_pitch) * u64::from(height);
            let upload = self.buffer(D3D12_HEAP_TYPE_UPLOAD, total, D3D12_RESOURCE_STATE_GENERIC_READ);
            // SAFETY: mapped upload buffer written within `total` bytes and copied to `tex`.
            unsafe {
                let mut ptr = std::ptr::null_mut();
                upload.Map(0, None, Some(&mut ptr)).unwrap();
                let dst = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), total as usize);
                let src_row = (width * bytes_per_pixel) as usize;
                for y in 0..height as usize {
                    let s = y * src_row;
                    let d = y * row_pitch as usize;
                    dst[d..d + src_row].copy_from_slice(&data[s..s + src_row]);
                }
                upload.Unmap(0, None);

                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: format,
                                Width: width,
                                Height: height,
                                Depth: 1,
                                RowPitch: row_pitch,
                            },
                        },
                    },
                };
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                self.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                let barrier = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::transmute_copy(tex),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                            StateAfter: after_state,
                        }),
                    },
                    ..Default::default()
                };
                self.list.ResourceBarrier(&[barrier]);
            }
            upload
        }

        fn readback_u32(&mut self, tex: &ID3D12Resource, width: u32, height: u32, before_state: D3D12_RESOURCE_STATES) -> Vec<u32> {
            let row_pitch = (width * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let total = u64::from(row_pitch) * u64::from(height);
            let readback = self.buffer(D3D12_HEAP_TYPE_READBACK, total, D3D12_RESOURCE_STATE_COPY_DEST);
            // SAFETY: valid transition and copy from `tex` into readback buffer.
            unsafe {
                let to_copy = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::transmute_copy(tex),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: before_state,
                            StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        }),
                    },
                    ..Default::default()
                };
                self.list.ResourceBarrier(&[to_copy]);
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R32_UINT,
                                Width: width,
                                Height: height,
                                Depth: 1,
                                RowPitch: row_pitch,
                            },
                        },
                    },
                };
                self.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            }
            self.flush();
            let mut out = Vec::with_capacity((width * height) as usize);
            // SAFETY: `flush` waited on GPU completion; readback is mapped CPU-readable.
            unsafe {
                let mut ptr = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut ptr)).unwrap();
                let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), total as usize);
                for y in 0..height as usize {
                    let row = &bytes[y * row_pitch as usize..];
                    for x in 0..width as usize {
                        let off = x * 4;
                        out.push(u32::from_le_bytes(row[off..off + 4].try_into().unwrap()));
                    }
                }
                readback.Unmap(0, None);
            }
            out
        }
    }

    #[test]
    fn warp_gi_pass_runs_on_u32_and_typeless_within_level_range() {
        let Some(mut rig) = WarpRig::new() else {
            return;
        };
        let gi = make_gi(&rig.device).expect("GI pass builds on WARP");
        let (w, h) = (128u32, 72u32);

        // Non-uniform screen radiance: warm left half, cool right half (all in [0.2, 0.8]).
        let mut rad_bytes = Vec::with_capacity((w * h * 4) as usize);
        for _y in 0..h {
            for x in 0..w {
                let c = if x < w / 2 { [0.8, 0.5, 0.3] } else { [0.2, 0.4, 0.7] };
                rad_bytes.extend_from_slice(&pack_r11g11b10(c).to_le_bytes());
            }
        }
        let radiance = rig.tex2d(
            w,
            h,
            DXGI_FORMAT_R11G11B10_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let _u1 = rig.upload_tex2d(
            &radiance,
            w,
            h,
            DXGI_FORMAT_R11G11B10_FLOAT,
            4,
            &rad_bytes,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );

        // Reversed depth (R32_TYPELESS -> R32_FLOAT view) with a corner step to test crease AO.
        let mut depth_bytes = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let d: f32 = if x > w / 2 && y > h / 2 { 0.04 } else { 0.02 };
                depth_bytes.extend_from_slice(&d.to_le_bytes());
            }
        }
        let depth = rig.tex2d(
            w,
            h,
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let _u2 = rig.upload_tex2d(
            &depth,
            w,
            h,
            DXGI_FORMAT_R32_FLOAT,
            4,
            &depth_bytes,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );

        // Initialize light textures with zeros and magenta probe garbage.
        let magenta = pack_rgb9e5([4.0, 0.0, 4.0]);
        let mut light_bytes = Vec::with_capacity((w * h * 4) as usize);
        for i in 0..(w * h) {
            let v = if i % 2 == 0 { 0u32 } else { magenta };
            light_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let light_u32 = rig.tex2d(
            w,
            h,
            DXGI_FORMAT_R32_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let _u3 = rig.upload_tex2d(
            &light_u32,
            w,
            h,
            DXGI_FORMAT_R32_UINT,
            4,
            &light_bytes,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let light_typeless = rig.tex2d(
            w,
            h,
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let _u4 = rig.upload_tex2d(
            &light_typeless,
            w,
            h,
            DXGI_FORMAT_R32_UINT,
            4,
            &light_bytes,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );

        // Reflections textures initialized with bright unoccluded glare.
        let glare = pack_rgb9e5([10.0, 10.0, 10.0]);
        let glare_bytes: Vec<u8> = std::iter::repeat_n(glare.to_le_bytes(), (w * h) as usize)
            .flatten()
            .collect();
        let reflect_u32 = rig.tex2d(
            w,
            h,
            DXGI_FORMAT_R32_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let _u5 = rig.upload_tex2d(
            &reflect_u32,
            w,
            h,
            DXGI_FORMAT_R32_UINT,
            4,
            &glare_bytes,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let reflect_typeless = rig.tex2d(
            w,
            h,
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let _u6 = rig.upload_tex2d(
            &reflect_typeless,
            w,
            h,
            DXGI_FORMAT_R32_UINT,
            4,
            &glare_bytes,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );

        let barrier = |list: &ID3D12GraphicsCommandList| {
            // SAFETY: open command list; resource-less UAV barrier.
            unsafe { list.ResourceBarrier(&[uav_barrier_desc()]) };
        };

        assert!(gi.record_keep(
            &rig.device,
            &rig.list,
            &radiance,
            DXGI_FORMAT_R11G11B10_FLOAT,
            false,
            || barrier(&rig.list),
        ));

        let level = 0.6;
        let shade_params = [1.0, 0.6, 0.1, 0.45];
        // Typeless must be rejected when `typeless = false`.
        assert!(!gi.record_resolve(
            &rig.device,
            &rig.list,
            &light_typeless,
            Some(&depth),
            level,
            shade_params,
            false,
            false,
            || barrier(&rig.list),
        ));
        assert!(gi.record_resolve(
            &rig.device,
            &rig.list,
            &light_u32,
            Some(&depth),
            level,
            shade_params,
            false,
            false,
            || barrier(&rig.list),
        ));
        assert!(gi.record_resolve(
            &rig.device,
            &rig.list,
            &light_typeless,
            Some(&depth),
            level,
            shade_params,
            true,
            false,
            || barrier(&rig.list),
        ));
        assert!(gi.record_reflect(
            &rig.device,
            &rig.list,
            &reflect_u32,
            level,
            0.5,
            false,
            || barrier(&rig.list),
        ));
        assert!(gi.record_reflect(
            &rig.device,
            &rig.list,
            &reflect_typeless,
            level,
            0.5,
            true,
            || barrier(&rig.list),
        ));

        let out_u32 = rig.readback_u32(&light_u32, w, h, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let out_typeless = rig.readback_u32(&light_typeless, w, h, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        assert_eq!(out_u32, out_typeless, "R32_UINT and R32_TYPELESS outputs must match");

        let max_expected = 2.5 * 0.8 * level + 1e-2;
        let mut min_luma = f32::MAX;
        let mut max_luma = 0.0_f32;
        for (idx, &raw) in out_u32.iter().enumerate() {
            let rgb = unpack_rgb9e5(raw);
            for c in rgb {
                assert!(c.is_finite() && c >= 0.0 && c <= max_expected, "pixel {idx} out of range: {rgb:?}");
            }
            let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            assert!(luma > 0.01, "pixel {idx} unexpectedly dark: {rgb:?}");
            min_luma = min_luma.min(luma);
            max_luma = max_luma.max(luma);
        }
        assert!(
            max_luma > min_luma,
            "expected spatial/AO variation across screen: min={min_luma} max={max_luma} tl={:?} tr={:?} bl={:?} br={:?}",
            unpack_rgb9e5(out_u32[0]),
            unpack_rgb9e5(out_u32[(w - 1) as usize]),
            unpack_rgb9e5(out_u32[((h - 1) * w) as usize]),
            unpack_rgb9e5(out_u32[((h - 1) * w + w - 1) as usize]),
        );
        // Left side is warm-lit (r > b), right side is cool-lit (b > r).
        let tl = unpack_rgb9e5(out_u32[0]);
        let tr = unpack_rgb9e5(out_u32[(w - 1) as usize]);
        assert!(tl[0] > tl[2], "expected warm bounce on left: {tl:?}");
        assert!(tr[2] > tr[0], "expected cool bounce on right: {tr:?}");

        let ref_u32 = rig.readback_u32(&reflect_u32, w, h, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let ref_typeless = rig.readback_u32(&reflect_typeless, w, h, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        assert_eq!(ref_u32, ref_typeless);
        for (idx, &raw) in ref_u32.iter().enumerate() {
            let rgb = unpack_rgb9e5(raw);
            let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            assert!(luma.is_finite() && luma > 0.0 && luma <= 0.5 * level * 0.8 + 1e-2, "reflect {idx}: {rgb:?}");
        }

        // Also verify the title's `R32G8X24_TYPELESS` depth format works through
        // `R32_FLOAT_X8X24_TYPELESS` SRV on both light formats.
        let dsv_depth = rig.tex2d(
            w,
            h,
            DXGI_FORMAT_R32G8X24_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        );
        // SAFETY: plain 1-descriptor DSV heap and depth clear on WARP.
        unsafe {
            let dsv_heap: ID3D12DescriptorHeap = rig
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            let dsv_cpu = dsv_heap.GetCPUDescriptorHandleForHeapStart();
            rig.device
                .CreateDepthStencilView(&dsv_depth, Some(&dsv_desc), dsv_cpu);
            rig.list
                .ClearDepthStencilView(dsv_cpu, D3D12_CLEAR_FLAG_DEPTH, 0.02, 0, None);
            let to_srv = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&dsv_depth),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_DEPTH_WRITE,
                        StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    }),
                },
                ..Default::default()
            };
            rig.list.ResourceBarrier(&[to_srv]);
        }
        assert!(gi.record_resolve(
            &rig.device,
            &rig.list,
            &light_u32,
            Some(&dsv_depth),
            level,
            shade_params,
            false,
            false,
            || barrier(&rig.list),
        ));
        let dsv_out = rig.readback_u32(&light_u32, w, h, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        for (idx, &raw) in dsv_out.iter().enumerate() {
            let rgb = unpack_rgb9e5(raw);
            assert!(
                rgb.iter().all(|&c| c.is_finite() && c >= 0.0 && c <= max_expected),
                "R32G8X24_TYPELESS depth pixel {idx} out of range: {rgb:?}"
            );
        }

        // Level 0.0 scales output down to ~0.
        // SAFETY: transition `light_u32` back to UAV after `readback_u32` left it in COPY_SOURCE.
        unsafe {
            let back = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&light_u32),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
                ..Default::default()
            };
            rig.list.ResourceBarrier(&[back]);
        }
        assert!(gi.record_resolve(
            &rig.device,
            &rig.list,
            &light_u32,
            Some(&depth),
            0.0,
            shade_params,
            false,
            false,
            || barrier(&rig.list),
        ));
        let zero_u32 = rig.readback_u32(&light_u32, w, h, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        for (idx, &raw) in zero_u32.iter().enumerate() {
            let rgb = unpack_rgb9e5(raw);
            assert!(rgb.iter().all(|&c| c.is_finite() && c <= 1e-4), "level=0 pixel {idx} non-zero: {rgb:?}");
        }
    }
}
