# Physika for Python and Blender

Bake cloth, liquids and rigid bodies. Smoke and fire are in Preview.

Use `import physika as pk` and `scene = pk.Scene()` to simulate without Blender.
The base wheel includes Alembic export with `take.export("shot.abc")`.
Install the USD extra with `pip install "physika[usd]"` for stage export.
See the [plain Python guide](https://github.com/voyager-so/physika/blob/main/docs/standalone.md)
for detailed fracture, forces, joint limits and checkpoint resume.
For [game playback](https://github.com/voyager-so/physika/blob/main/docs/game-engines.md)
the base wheel also writes GLB and vertex animation textures.

The `physika` command runs `physika_cli`. Inside Blender, import `physika` for the simulation API.

For the commands below use a saved scene with a camera and an active dynamic rigid body through frame 120.
Run it from PyPI with `uvx physika`, or install it once with `uv tool install physika` and drop the `uvx`.

```sh
uvx physika install-blender
uvx physika doctor --json
uvx physika help smoke --json
uvx physika help force --json
uvx physika help cloth --json
uvx physika inspect scene.blend --json
uvx physika export-vdb shot.vsim -o volumes --json
uvx physika bake scene.blend -o result.blend --json
uvx physika preview result.blend --frames 1,60,120 -o stills --json
```

Help reads the bundled module schema without launching Blender. For declaration and bake errors, inspect
`code`, `message`, `fix` and optional `path` and `estimate`. All commands accept `--json`. Blender commands accept `--blender PATH`. Check exit status and `ok`.
Install persists enablement in Blender’s user_default repository. Set `BLENDER_USER_RESOURCES` before
install to isolate a profile. Doctor exits nonzero until ready.

Use `physika inspect project.json --json` or `physika_cli.inspect(manifest)` in plain Python
to check object references and effect records without Blender. The input is a JSON object with
`physika` set to 2, an `objects` list with unique string keys in `key`, and an `intent` list of named
records as returned by `v.intent()`. Inspection leaves size-dependent resolution unset without geometry.
Use `physika_cli.help("smoke")` for the schema
and catch `physika_cli.Error` to read its `report`.

Use `physika help fire --json` for [Blender fire controls](../docs/smoke-fire.md).
For existing gas setups run the [domain operator](../docs/bake-with-physika.md#run-headlessly).
Check `gas_skipped` and warnings before exporting. [Pre-warm GPU workers](../docs/standalone.md#pre-warm-gpu-workers)
with the installed driver and the worker account.

Use `physika export-vdb shot.vsim -o volumes` or `pk.Take("shot.vsim").export_vdb("volumes")`
to copy a completed engine take’s VDB cache into a fresh directory without Blender. Each
`dust.N` or `fire.N` directory starts at `0000001.vdb`. Fire publishes density in inverse
metres, temperature in kelvin, flame, and velocity in metres per second. Imported Mantaflow
playback uses thousands of kelvin to match the original material’s 1000× multiplier.
Simulation fields remain in kelvin. The engine maps
cell centres to world coordinates and stores the grids at half precision. Older takes
without a `vdb/` directory need a new bake.

Use `physika inspect shot.vsim --json` for a packed scene or take. The inspector reads indexes
without loading the solver or simulation arrays. A cancelled take retains its committed ticks.

```python
import physika_vsim as vsim

take = vsim.Reader("shot.vsim")
for tick in take.ticks():
    positions = take.column(tick, "pieces", "P")  # little-endian f32 triples
    print(tick, take.index(tick)["event_counts"], len(positions) // 12)
```

`Reader` snapshots the published indexes when opened. Use `field(tick, grid, "keys")` for
tile origins and `field(tick, grid, name)` for x-fastest values. `asset(hash)` returns verified
bytes. `write(path, manifest, tables, assets, tracks)` takes a v2 manifest with complete schemas,
table and column dictionaries of packed buffers, assets keyed by `digest(buffer)`, and an iterable
of `(tick, fraction, table, columns)` samples. The destination must be new or empty.

Bake disables script auto-execution and uses the saved active scene. Pass `--overwrite` to replace an existing output.
Only `--in-place` can replace the input. Its directory must be writable for temporary frames.
See [reports and Python API](../skills/physika/SKILL.md) and [coverage](../blender/README.md#coverage).

## Build from source

Build on the target platform with the [extension's build requirements](../blender/README.md#build-from-source).
The wheel build includes a fresh extension ZIP. Linux needs readelf for the glibc tag.

```sh
uv build --wheel python --out-dir dist
uv tool install dist/physika-*.whl
physika install-blender
```

Test a built wheel from the repository root with
`uv run --isolated --no-project --with dist/physika-*.whl python python/test_cli.py`.

## Export glTF for Godot

Export a standalone bake to a fresh binary glTF 2.0 file with no extra packages or Blender.

```sh
physika export shot.vsim --gltf shot.glb
```

In Python use `take.export("shot.glb")`. Copy the GLB into your Godot project and play
`Physika` on its AnimationPlayer. For frame-accurate sampling set the import animation FPS
to the bake rate. The [Godot 4 example](https://github.com/voyager-so/physika/tree/main/examples/godot)
loads the file directly and checks playback headlessly.

The exporter treats XYZ as Z-up metres and writes (X, Z, −Y) in Y-up metres.
Rigid GLB and VAT meshes include area-weighted normals. The take stores triangles
without shading flags, so the exporters split vertices at creases of 30° or more
and at non-manifold edges. In a rigid VAT shader rotate each normal by the same
quaternion as its vertex before lighting.

Tick zero is time zero. Rigid bodies and shards share identical geometry where possible.
Moving pieces and chips have sampled transforms. Stepped scale hides pieces outside
their lifetime. Smoke and fire volumes are omitted.

Batches of 16 or more identical chips that stay still for the entire take use
`EXT_mesh_gpu_instancing`. Godot 4.4.1, 4.6.1 and 4.7 reject files requiring this
extension without an importer plugin. Chips born during playback or moving independently
use ordinary nodes because the extension cannot animate individual instances.

## Vertex animation textures for game engines

Run `physika export shot.vsim --vat shot.vat` or `take.export("shot.vat")` with a fresh
destination. Rigid pieces, impact shards and debris share one static mesh and two textures.
For fixed-topology cloth, sample the baked Blender object first (one Blender unit per metre).

```sh
blender -b --disable-autoexec cloth.blend --python-exit-code 1 -P examples/vat/cloth.py -- Cloth cloth.npz
physika export cloth.npz --vat cloth.vat
```

The NPZ contains world-space float `positions[frames,vertices,3]`, integer triangle
`faces[triangles,3]` and scalar `fps`. Preserve vertex order throughout. The exporter
computes area-weighted normals. Changing topology and volumes are unsupported.

The resulting directory contains `mesh.glb` in the same Y-up metres as glTF, `vat.json`
with timing and animated bounds, and two uncompressed RGBA32F EXRs. Use linear data,
point sampling and full precision throughout. UV0 identifies the piece or cloth vertex.
Each frame occupies R = ceil(count / 8192) rows of W = ceil(count / R) pixels.
For slot i, the stored UV is ((i % W + 0.5) / W, (floor(i / W) + 0.5) / R).
Frame k starts at row k × R, top down. The rigid pivot is the sampled translation.
Position RGB is absolute XYZ and alpha is visibility. Direction holds an XYZW quaternion
or a cloth normal in RGB. The combined rest mesh stores scaled offsets in each piece’s
local coordinates. Pieces overlap until the shader rotates these offsets and adds the pivots.
The examples step at bake FPS and collapse hidden triangles.

Both dimensions are capped at 8192, so 20,181 slots allow 2,730 frames per clip.
Budget 32 bytes per texel pair plus mesh and upload memory. See the
[Godot, Unity and Unreal examples](https://github.com/voyager-so/physika/tree/main/examples/vat)
for engine limits, the tower bake and measured accuracy.
