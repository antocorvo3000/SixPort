<p align="center">
  <img src="docs/logo.png" alt="SixPort logo" width="320">
</p>

# SixPort

## Download

1. Get **VIPort.exe** from the [latest release](https://github.com/antocorvo3000/SixPort/releases/tag/latest) (built
   from every commit to `main`; `VIPort.exe.sha256` next to it).
2. Put it in the game's folder, the one with `shaders.rpf` and the game's executable.
3. Double-click it. The first start prepares shaders, textures and pipelines (a window shows the progress; this
   takes a while once, later starts skip what is ready), then the game starts. The gear opens the Settings (game
   folder, resolution, desktop shortcut).

Windows may warn that the program is not signed (More info, Run anyway). Every command below works with it as
well (`VIPort.exe run ...`, `VIPort.exe translate ...`).

## What it is

A Windows x64 compatibility layer that runs the Xbox Series build of Grand Theft Auto VI (1.0.2.1) on a PC. The
console's own code runs natively; SixPort provides the console's system services and translates its GPU work
(GFX10 / RDNA2 shaders to DXIL) for Direct3D 12.

**You need your own legally obtained copy of the game**, already readable on disk. Nothing here decrypts anything or
works around any protection, and no game files, shaders or caches are included or shared
(see [docs/asset-policy.md](docs/asset-policy.md)).

## Status (1 Dec 2026, AMD Radeon RX 6800 XT, i7-12700K, 32 GB, Windows 11)

| | Result |
|---|---|
| Boot, intro video, start screen, menus | work |
| Loading into the world | works, no failed DirectStorage reads |
| The world (prologue) | drawn and lit, characters and hair complete, picture complete once loaded |
| Output | Series X mode, 3840x2160 output; the scene drawn at 1920x1080 and brought up by the title's own upscaler, menus and text at 4K (the launcher offers 4K, 1440p and Full HD) |
| Speed in the world | **about 9.5-10 fps** with about 4,900 draws a frame (was 5-8 fps on 26 Nov) |
| GPU time of the title's own work | about 53 ms a frame (was 60-63, and 110 before the optimizer work) |
| Stability | long sessions in the world without a crash or device removal |

Still open: the submitting thread (about 87 ms of work a frame) is now the limit, not the card; rare short green
streaks can still appear on a few objects; the title's ray-traced light is experimental (`VICTORY_RAYS=1`), a
constant ambient light stands in for it; streaming is paced by frames, so the first seconds of the first shots of a
scene can still miss buildings far away while loading frames take 200-500 ms.

## Improvements

Internal names (the `victory` executable, the `victory-*` crates and the `VICTORY_*` switches) are kept so that
caches and scripts stay valid. Every new path sits behind a switch; `=1` turns it on, `=0` off. The figures are
per frame, measured in the same scene.

### Preparing the title's submissions on several threads

The thread that turns each of the title's submissions into Direct3D 12 work was the bottleneck. With the switches
below its preparation went from **64 to 41 ms** a frame.

- **Write-watch askings in parallel** (`VICTORY_PREP_WATCH_PARALLEL`): the kernel is asked which pages the title
  wrote in parallel groups, and refresh flushes of two or more entries run on the worker pool.
- **Stale scan and front refresh in parallel** (`VICTORY_PREP_STALE_PARALLEL`).
- **The rest of the preparation in parallel and overlapped** (`VICTORY_PREP_REST`): deferred steps, preludes and
  card inputs run beside the list assembly.
- **Lean refresh paths:** joined refresh flushes (`VICTORY_FLUSH_JOIN`), one kernel asking per range per submission
  (`VICTORY_ASK_ONCE_LEAN`), guarded views answered without scans (`VICTORY_GUARD_ANSWER_FAST`), faster refresh
  copies (`VICTORY_REFRESH_COPY_FAST`), lighter card setup and stale scan (`VICTORY_CARD_SETUP_LEAN`,
  `VICTORY_STALE_SCAN_LEAN`), batched DirectStorage page notices (`VICTORY_PAGE_NOTICES_LEAN`).
- **Worker pool:** a caller waiting for its own jobs runs only its own jobs, never another caller's (this removed a
  freeze at world load when all of the above were on).
- **Descriptor sync before preparation** (`VICTORY_HEAP_SYNC_EARLY`, being measured): the heap round asked at the
  title's submit is awaited before anything of that submission is prepared, so preparation never reads heap slots
  the round is still changing.

### Fewer copies to the card

Our own work on the card went from **14 to 6 ms** a frame.

- **Upload runs merged and sent on a copy queue** (`VICTORY_CARD_UPLOAD_LEAN`), redundant rehashes skipped.
- **Read-only card copies staged through pooled upload buffers** (`VICTORY_CARD_STAGING_LEAN`), no permanent
  staging twin.
- **Only the 4 KiB blocks that changed are sent** (`VICTORY_COPY_DIFF`); what the card wrote and was copied back is
  not sent up again (`VICTORY_COPYBACK_KEEP_COPIED`).
- **Title buffers over the same bytes share one host copy** (`VICTORY_NESTED_ONE_COPY=2`); pending card copies are
  forwarded to overlapping and writable views.
- **Stale title writes queued on the card behind their GPU writers** instead of waiting for the whole flight.
- **Indirect draws and dispatches clamped in batches** (`VICTORY_INDIRECT_BATCH=2`, `VICTORY_INDIRECT_PARTS_BATCH`):
  about 3,000 clamps a frame down to about 160.

### Placed descriptor heap mirror

- **Spans compared directly** (`VICTORY_MIRROR_LEAN`), then **joined apply** (`VICTORY_MIRROR_APPLY_JOINED`): each
  distinct slot run planned once, made shards taken without blocking, buffer-change notices under their own short
  lock, kept-resource pins removed in constant time. Per-slot work went from about 1.0 to 0.4 us.
- `VICTORY_MIRROR_APPLY_PROFILE=1` prints where the apply phase spends its wall time.

### Shader translation (all exact: same results bit for bit)

The title's GPU time went from 60-63 to **about 53 ms** a frame; one compute pass went from 3.4 to 1.05 ms.

- Loop-invariant code motion (`VICTORY_OPT_LICM`), 64-bit operations narrowed when only 32 bits are used
  (`VICTORY_OPT_NARROW64_BITS`), exact lowering of common patterns (`VICTORY_OPT_EXACT_LOWER`).
- Barriers around dead shared-memory accesses removed (`VICTORY_OPT_DEAD_LDS_BARRIERS`), read-only loads marked
  (`VICTORY_OPT_READONLY_LOADS`), constant rows read dynamically (`VICTORY_OPT_CBV_DYNAMIC_ROWS`), lane masks as
  selects (`VICTORY_OPT_EXEC_SELECTS`), simpler first-bit searches (`VICTORY_OPT_NORM_FIRST_BIT`).
- Mesh shaders: uniform values kept scalar, lighter lane exchanges, output counts written once
  (`VICTORY_OPT_MESH_UNIFORM`, `VICTORY_OPT_MESH_EXCHANGE`, `VICTORY_OPT_MESH_COUNTS`).
- Extra DXIL optimizer passes (`VICTORY_SHADER_OPT_EXTRA=all`), scalar constant loads row by row
  (`VICTORY_SMEM_CBV_ROWS`).
- `victory shader-dump --hash <hex>` dumps a shader's GFX10 instructions, the emitted DXIL and a summary, for
  finding where the translation adds work.
- Fixes: pixel quad reads reach helper lanes (no more lines along triangles on skin, glass and car paint),
  normalized buffer conversions, rectangles completed opposite their right angle, descriptors joined through nested
  control flow, wave64 mesh shaders exchange first-lane reads across their two halves.

### Loading: the title's memory mapping out of the way

The title maps its physical pages one at a time, hundreds of thousands of times while a scene loads, and its
streaming thread waited in those calls for about half of the load.

- **Views shown beside the title** (on by default, `VICTORY_MAP_ON_DEMAND=0` turns it off): a view the title maps
  is recorded at once and shown to Windows by a thread of ours right after; a touch before that shows it on the
  spot. A mapping call went from **250-500 us to 2-8 us**, and the title read **12.2 GB of its packages in the first
  120 s instead of 7.0**: the opening scenes are complete from their first shots.
- **Host copies read title memory through the physical section's own view**, not through the kernel, when the
  range is one run of one section: no first-touch faults on the title's view, no address space lock.
- **DirectStorage writes into physical pages through one kept view of each section**, instead of mapping,
  committing and unmapping a view for each of some 270,000 writes a run.
- **The process runs above normal priority and out of Windows 11's efficiency mode**: with other programs busy, the
  title's streaming thread (which runs below normal) lost its cores, and the same build loaded about half as fast.
- Stack dumps of every thread at chosen seconds (`VICTORY_STACKS=<seconds>,...`), in every build, for finding where a load waits.

### Pipelines and loading

- **Pipelines prepared once ahead of play** and warmed from a pipeline library; new pipelines start compiling when
  the title creates them (`VICTORY_PIPELINE_ALL_EARLY`), precompiled pipelines created from the
  serialized descriptions, library stored later off the hot path (`VICTORY_LIBRARY_STORE_LATER`).
- **DirectStorage:** parallel file handles and sorted batches (`VICTORY_DSTORAGE_IO=handles`,
  `VICTORY_DSTORAGE_SORT`).
- **Textures:** memory only for mapped mip levels, up to 95% of the card's budget, LRU eviction only when over the
  target, textures refreshed when DirectStorage writes their pages after an upload, torn uploads avoided
  (`VICTORY_TEXTURE_TORN_GUARD`), indexed textures prepared at first use.
- Startup uploads spread over the first frames (`VICTORY_START_SMOOTH`).

### Title patches for 1.0.2.1 (in memory, the file is never touched)

The title's hang detector, which ended the game after about 9 minutes of slow frames, and an audio lock after about
2 minutes. `VICTORY_PATCH_SKIP=<n>,...` drops them.

### Light

Where the ray-traced light does not run, the title's indirect diffuse output is replaced by a constant ambient light
(`VICTORY_AMBIENT=<level>`, tint and contact shade adjustable); typeless light textures get it too
(`VICTORY_AMBIENT_TYPELESS`). Ray tracing itself is described in [docs/ray-tracing.md](docs/ray-tracing.md).

### Measuring

`VICTORY_RECORD_TIMING=1` prints, about every second, the frame rate, draws, and a wall-time split of the
submitting thread (preparation, descriptor sync, copies, waits). `VICTORY_CARD_CLOCK=1` and `VICTORY_CARD_PASSES=1`
measure the card's time per pipeline.

## Build and run

Requirements: Windows 10/11 x64, an AVX2 CPU, a Direct3D 12 GPU with shader model 6.6 and mesh shaders, Rust.

```powershell
cargo build --release -p victory
```

The easiest way to play is the launcher (`victory.exe` started with no arguments opens it), which prepares the
shaders when the build changes, warms the pipelines and starts the game:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\launcher.ps1
```

By hand: pre-build the shaders and pipelines once, with the same switches you will play with (a change to the
translator or to a `VICTORY_OPT_*` switch needs a new pre-build):

```powershell
$env:VICTORY_SKIP_PIPELINES = (Get-Content docs\skip-amd.txt -Raw).Trim()
target\release\victory.exe translate --cache --pipelines --jobs 8 <game dir>\shaders.rpf
target\release\victory.exe warm
target\release\victory.exe run <game dir>\<the title's exe> --execute
```

`docs\skip-amd.txt` names the one shader that hangs the AMD driver's compiler; it is skipped. Press A on the start
screen. Stay windowed.

Warm also builds the [pipeline recipe registry](docs/pipeline-recipes.md) from the local shader pack
when the pack matches the recipes shipped in the build.

## License

GPL-3.0, see [LICENSE](LICENSE). SixPort is derived from earlier GPL-licensed code and has been extensively
modified; notices that the licences require are kept in the files concerned. Product names are only used to say
what this works with; they belong to their owners. This project is not affiliated with them.
