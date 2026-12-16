# Physika for Python and Blender

Use `import physika as pk` and `scene = pk.Scene()` to simulate without Blender.
Install the USD extra with `pip install "physika[usd]"` for stage export.
See the [plain Python guide](https://github.com/voyager-so/physika/blob/main/docs/standalone.md)
for scene construction, Alembic setup and checkpoint resume.

The `physika` command runs `physika_cli`. Inside Blender, import `physika` for the simulation API.

Run it from PyPI with `uvx physika`, or install it once with `uv tool install physika` and drop the `uvx`.

```sh
uvx physika install-blender
uvx physika doctor --json
uvx physika help smoke --json
uvx physika inspect scene.blend --json
uvx physika bake scene.blend -o result.blend --json
uvx physika preview result.blend --frames 1,60,120 -o stills --json
```

Help reads the bundled module schema without launching Blender. For declaration and bake errors, inspect
`code`, `message`, `fix` and optional `path` and `estimate`. All commands accept `--blender PATH` and `--json`. Check exit status and `ok`.
Install persists enablement in Blender’s user_default repository. Set `BLENDER_USER_RESOURCES` before
install to isolate a profile. Doctor exits nonzero until ready.

Use `physika inspect project.json --json` or `physika_cli.inspect(manifest)` in plain Python
to check object references and effect records without Blender. The input is a JSON object with
`physika` set to 2, an `objects` list with unique string keys in `key`, and an `intent` list of named
records as returned by `v.intent()`. Inspection leaves size-dependent resolution unset without geometry.
Use `physika_cli.help("smoke")` for the schema
and catch `physika_cli.Error` to read its `report`.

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
uv tool install dist/physika-0.2.0-*.whl
physika install-blender
```

Test a built wheel from the repository root with
`uv run --isolated --no-project --with dist/physika-0.2.0-*.whl python python/test_cli.py`.
