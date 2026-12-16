# Physika CLI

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
`physika` set to 1, an `objects` list with unique string keys in `key`, and an `intent` list of named
records as returned by `v.intent()`. Inspection leaves size-dependent resolution unset without geometry.
Only saved Blender projects can be baked in 0.1. Use `physika_cli.help("smoke")` for the schema
and catch `physika_cli.Error` to read its `report`.

Bake disables script auto-execution and uses the saved active scene. Pass `--overwrite` to replace an existing output.
Only `--in-place` can replace the input. Its directory must be writable for temporary frames.
See [reports and Python API](../skills/physika/SKILL.md) and [coverage](../blender/README.md#coverage).

## Build from source

Build on the target platform with the [extension's build requirements](../blender/README.md#build-from-source).
The wheel build includes a fresh extension ZIP. Linux needs readelf for the glibc tag.

```sh
uv build --wheel python --out-dir dist
uv tool install dist/physika-0.1.0-*.whl
physika install-blender
```

Test a built wheel from the repository root with
`uv run --isolated --no-project --with dist/physika-0.1.0-*.whl python python/test_cli.py`.
