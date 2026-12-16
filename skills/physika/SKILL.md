---
name: physika
description: Fracture meshes, declare effects, bake Blender rigid bodies and preview the result.
---

Install Physika once per Blender 4.5+ profile with `uvx physika install-blender`, then run
`uvx physika doctor --json` and fix anything it reports. Run scripts in that profile with
`blender -b scene.blend --python-exit-code 1 -P script.py`. With a wheel built from source, install it
with `uv tool install` and run `physika` in place of `uvx physika`.

Use Object Mode in the active scene. Blender bakes start from the beginning. Only standalone takes support checkpoint resume. Save before baking and save again to keep the cache.
Use a fresh output path. Clear a previous bake with `v.clear()` before rebaking. Clear keeps declarations.

```python
import bpy, physika as v
wall = bpy.data.objects["Wall"]
v.fracture(wall, material="concrete", count=200, seed=1)
v.debris(wall)
v.smoke(wall)
bpy.ops.wm.save_mainfile()
report = v.bake()
bpy.ops.wm.save_mainfile()
v.preview([1, 24], "stills")
```

Leave the mesh without a rigid body to use material density. An existing active body’s
total mass, even the default 1 kg, is divided among the pieces.

- For bonded pieces, use `count` as above. The default `mode="precut"` cuts immediately.
  For close-ups, try `v.fracture(wall, material="stone", count=64, detail=4, relief=1.2)`.
  These render controls apply only to precut meshes. Use `detail=0` for flat cuts.
- For local damage, use `v.fracture(wall, mode="impact", material="concrete", min_size=0.05)`.
  Omit `count`. The mesh starts intact and can break at contact during the bake.
  `min_size` is in metres and sets the minimum piece volume to `min_size ** 3`.
  Declare chips and dust on the original mesh to include later breaks.

`v.debris` and `v.smoke` accept `(targets, name=None, material=PRESET, **overrides)` and record one mesh or a list.
The first mesh supplies the default name. Repeating the kind and name replaces the record, even after a rename.
Use distinct names for multiple effects. Read records with `v.intent()`, check outputs with `v.inspect()`, delete with `v.remove(kind, name)`.
Use fractured sources or rigid roots joined by enabled breakable Fixed bonds with a dynamic endpoint.
Ask `v.help("smoke")` or `uvx physika help smoke --json` for parameters and presets.

- Rigid bodies use Blender’s world, bodies, constraints and cache range.
- `v.debris(wall)` emits chips from breaks and impacts. Keep the external PC2 cache folder beside the project.
- `v.smoke(wall)` simulates dust on the CPU and writes an external OpenVDB sequence. Keep it beside the project.

Bake a saved scene with `uvx physika bake scene.blend -o result.blend --json`. It refuses an existing
output unless you pass `--overwrite`.
On failure read `v.Error.report` or CLI JSON for `ok=false`, `code` (`module.reason`), `message`, `fix`
and any `path` or `estimate`.
