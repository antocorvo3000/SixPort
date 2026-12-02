# Pipeline recipes

On Windows, `victory warm` combines the locally recorded pipeline book with
the embedded registry for the configured shader pack. It resolves shader
containers and input layouts from the local files, builds a separate replay
book under the configured cache, then warms the host library with the usual
worker crash handling. The shader pack identity has to match. The adapter,
driver and translation settings determine the host library entries. Warm
using the settings you will play with.

The embedded registry contains pack baselines, exact variants that could be
rebuilt from the initial recording, and predictions from observed changes.
The predictions cover additional candidates for passes outside the recording.
The runtime book can keep recording new keys with `VICTORY_PIPELINE_BOOK=1`.

## Commands

With `VICTORY_GAME_DIR` or `[paths].game_dir` configured, the recipe commands
use the local `shaders.rpf` and top-level title executables. Use repeated
`--shaders` arguments to select specific sources. Output paths below are new
paths outside the source tree. The book source is the directory containing
`known-pipelines.bin` and `known-shaders.bin`.

```powershell
victory pipeline-recipes generate --source <recorded-book> --recipes <new-registry> --book <new-book> --mapping <new-tsv>
victory pipeline-recipes rebuild --recipes <registry> --book <new-book>
victory warm --recipes <registry>
victory warm --book <book>
victory pipeline-recipes export --source <recorded-book> --recipes <new-exports>
victory pipeline-recipes merge --from <registry> --from <exports> --recipes <merged-registry>
```

Generate, rebuild, export and merge run without a graphics device. Rebuild uses
the embedded registry when `--recipes` is omitted. Warm with `--recipes`
applies the active adapter's render-target substitutions while materializing
the book. Use `--book` to replay an existing book by itself. Use `--used`
to replay recorded draw and dispatch keys from the local early-use list.

Export compares rebuilt keys with the embedded registry. Pass `--against`
to compare with an explicit registry for the same pack. Export reports
entries it cannot tie to a reconstructible record and writes the new exact
recipes it can reconstruct. For publication, merge the exported shards with
the existing registry and review the resulting text with `cargo xtask policy`.

## Registry format

Each text shard begins with `victory-recipes-v1 <pack-blake3>`. Record IDs
are zero-based ordinals in the identified pack, in graphics-table order
followed by compute-table order. The record supplies the shader program
identities and input layout. Optional alternate shader references select a
different container for the same native program from the user's local files.

- `p <pattern-id> [<field-index>=<hex-word> ...]` defines state assignments.
- `r <record-id> <pattern-id> ...` places one recipe per pattern on a record.
- `a <record-id> <pattern-id> <stage-position>=<container-blake3> ...`
  places a recipe that uses alternate local containers.
- Empty lines and lines beginning with `#` after the header are ignored.

The field order is the pipeline book's numeric D3D12 state order. Indices
0–4 are the depth-bounds flag, the two bias float bit patterns, alpha to
coverage and independent blend. Indices 5–84 are the eight ten-field
render-target blend descriptions. Index 85 is the sample mask, 86–94 is
rasterization, 95–108 is depth and stencil, 109 is strip cut and 110 is
topology. Indices 111–122 contain the target count, eight render-target
formats, depth format, sample count and sample quality. Fields omitted from a
pattern come from the record baseline. Recipes contain field assignments,
hashes and references. All shader containers, layouts and driver output are
reconstructed locally.
