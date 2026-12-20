---
name: physika
description: Bake rigid bodies, fracture, cloth, liquid and forces in Python or Blender, simulate smoke and fire (Preview), import Blender Fluid domains and Cloth modifiers, inspect takes and export animation.
---

Choose by deliverable. For standalone exports, install `physika` or the wheel
path into a fresh Python environment with dependencies. Ask `pk.help("bake")`
and `pk.help("export")` after `import physika as pk`. Skip Blender setup.
Use `take.export("shot.abc")` for Alembic or install `physika[usd]` for USD.
For campfire smoke put `scene.fire(wick, material="campfire", voxel=.05)`
on a small exposed rigid origin. Check `take.inspect()["report"].get("gas_skipped")`
before `take.export_vdb("volumes")`. Look beyond the initial empty frame.

For Blender projects, install Physika once per Blender 4.5+ profile with `uvx physika install-blender`, then run
`uvx physika doctor --json` and fix anything it reports. Run scripts in that profile with
`blender -b --disable-autoexec scene.blend --python-exit-code 1 -P script.py`. With a wheel built from source, install it
with `uv tool install` and run `physika` in place of `uvx physika`.

Export a standalone rigid bake for Godot with `physika export shot.vsim --gltf shot.glb` and play the `Physika` animation.
For smoke, fire or dust keep the take's VDBs and run `physika export shot.vsim --flipbook atlas --grid 8x8 --size 2048 --json` with Blender and Cycles Metal or CUDA. Use a fresh path. Select ticks with `--start`, `--frames` and `--stride`. For a steady fire `--crossfade 8` needs eight extra samples. Read `flipbook.json` for fps and motion scale. Keep the linear RGBA premultiplied. See [playback](../../examples/flipbook).
For large destruction takes use `physika export shot.vsim --vat shot.vat`. For standalone cloth export the take directly with `--vat`. For Blender PC2 caches sample with `examples/vat/cloth.py` first.

For a single short animated flag GLB, [sample cloth as morph targets](../../docs/game-engines.md#short-cloth-clips-in-one-glb).
For an existing Cloth modifier run `physika bake scene.blend --cloth "Flag" --json`.
For a new shot delete unwanted startup objects without resetting the Blender profile.

Start with a saved scene containing a Wall mesh, a camera and frames 1–24.
Use Object Mode in the active scene. Save before baking and save again to keep the cache.
Use a fresh output path. Clear a previous bake with `v.clear()` before rebaking. Clear keeps declarations.
With baked cloth, the first call removes cloth playback. Call it again to free rigid and gas playback.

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

`v.fire`, `v.debris` and `v.smoke` accept `(targets, name=None, material=PRESET, **overrides)` and record one mesh or a list.
The first mesh supplies the default name. Repeating the kind and name replaces the record, even after a rename.
Use distinct names for multiple effects. Read records with `v.intent()`, check outputs with `v.inspect()`, delete with `v.remove(kind, name)`.
For debris and smoke, use fractured sources or rigid roots joined by enabled breakable Fixed bonds with a dynamic endpoint.
Ask `v.help("smoke")` or `uvx physika help smoke --json` for parameters and presets.

- `v.fire(wick, material="wood", voxel=.025, wind_x=1)` feeds burning gas at a rigid origin.
  Keep the outlet exposed. A small kinematic mesh works. Ask `v.help("fire")` for presets.
  Start and duration use seconds from the take start. Zero duration sustains the source.
  Baking needs Metal or Vulkan. Keep the VDB folder beside the blend. An explosion may leave bonds intact. Check the break count.
- For the [fire script](../../docs/smoke-fire.md), check `physika help fire --json`,
  then run `blender -b --disable-autoexec wick.blend --python-exit-code 1 -P fire.py`.
  Check `gas_skipped` and warnings even on success. For a standalone gas take,
  run `physika export-vdb live.vsim -o live --json` in a fresh destination.
  [Pre-warm](../../docs/standalone.md#pre-warm-gpu-workers) before queueing jobs.
- For an existing Mantaflow gas or liquid domain use `v.help("mantaflow")`.
  Make the domain active and call `bpy.ops.physika.bake_gas()` for either type. Use the [domain script](../../docs/bake-with-physika.md#run-headlessly)
  and run `blender -b --disable-autoexec domain.blend --python-exit-code 1 -P bake-domain.py`.
  Read `translation.json` at the printed path and fix each `blockers` entry by object and property.
  The regular CLI bake does not invoke this importer.
- Rigid bodies use Blender’s world, bodies, constraints and cache range.
- `v.debris(wall)` emits chips from breaks and impacts. Keep the external PC2 cache folder beside the project.
- `v.smoke(wall)` emits `concrete_dust` into an external Volume sequence. Keep it beside the project.
  Use `wood_dust`, `glass_dust` or `debris_dust` for other materials. Adjust `amount`, `voxel` (m)
  and `turbulence` (m/s). Without Metal or Vulkan, the bake skips smoke, dust and fire with a warning. Increase voxel width if the grid exceeds capacity. Re-export old density-only inputs.

Bake a saved scene with `uvx physika bake scene.blend -o result.blend --json`. It refuses an existing
output unless you pass `--overwrite`.
On failure read `v.Error.report` or CLI JSON for `ok=false`, `code` (`module.reason`), `message`, `fix`
and any `path` or `estimate`.

## Validate inputs without launching Blender

Save this as `project.json` and run `physika inspect project.json --json`.
It checks the declaration and references. Baking still needs geometry.
To test recovery, replace the target `Ball` with `Missing`. Expect a nonzero
exit, `code` of `force.bad_target` and `path` of `targets`. Resolve the key
against `objects` before retrying.

```json
{"physika":2,"objects":[{"key":"Ball"}],"intent":[
  {"kind":"force","name":"brake","targets":["Ball"],"inputs":{"k":2},
   "bodies":{},"force":"-inputs.k * p.velocity","torque":"float3(0)"}
]}
```

## Run a standalone shot

Install the wheel in the active Python environment. Save as `shot.py` and run
`python shot.py` in a fresh directory. This drops a welded pair, applies drag
every substep and prints the impulse on the second body of each pair at each contact onset.

```python
import physika as pk

scene = pk.Scene()
scene.box("Floor", (10, 10, .2), static=True, position=(0, 0, -.1))
a = scene.box("A", position=(0, 0, 3))
b = scene.box("B", position=(1, 0, 3))
scene.joint("Seam", a, b, break_force=200, break_torque=20)
scene.force(b, "-inputs.k * p.velocity", inputs={"k": 2}, name="brake")
take = scene.bake("shot.vsim", frames=48, checkpoint_every=12)
for tick in take.ticks():
    hit = take.array(tick, "events", "kind", "<u4") == 1
    if hit.any():
        ids = take.array(tick, "events", "b", "<u8")
        impulses = take.array(tick, "events", "linear_impulse", width=3)
        for body, impulse in zip(ids[hit], impulses[hit]):
            print(tick, int(body), impulse.tolist())
```

Run `physika inspect shot.vsim --json`, then export with the commands above.
For [resume, USD, Alembic and detailed cuts](../../docs/standalone.md), keep
the whole take. For Blender drag use `v.force(ball, "-inputs.k * p.velocity", inputs={"k": 2})`.
Read `physika help force --json` before composing expressions. Sleep is automatic.
Initially touching pairs stay silent until separation and recontact.

## Engine-only joints and loads

From a source checkout, put the built `physika_engine` on PATH. Use these
packed fixtures as templates for [the engine columns](../../engine/README.md#joint-frames-limits-and-contact-rules).
For distance use type 10 with min/max lengths, for cone-twist type 11 with
swing and twist limits, and for spring targets type 6. Supply both local
frames when omitting world anchors. The loads fixture demonstrates force
grids and tracks. For world contact mixing, set `rigid.friction_combine`
or `rigid.restitution_combine` to `min`, `max` or `product` in the manifest.
Friction also accepts `geometric_mean` and restitution accepts `average`.
These fields require the engine format. `Scene.joint`
accepts FIXED, POINT, HINGE, SLIDER and PISTON.

```sh
physika_engine engine/tests/joints.vsim joints-out.vsim
physika_engine engine/tests/loads.vsim loads-out.vsim
physika_engine inspect joints-out.vsim --json
```

## Bake liquid in Python

Use a stationary scene box with `scene.liquid(pool, material="water", voxel=.05)`.
Add static obstacles and call `scene.float_box(boat, density=500)` on an active
box for two-way coupling. To mix geometry, inflows and outflows in one
domain, pass `flows=[dict(source=tap, behavior="inflow", velocity=(0,0,-2)), ...]`.
Use `take.liquid_points(k)` for takes with spray and foam. Inspect `pk.help("liquid")`. Export the
[take](../../docs/standalone.md#bake-liquid) as USD or Alembic.

## Bake cloth separately

In [plain Python](../../docs/standalone.md#bake-cloth), call
`scene.cloth(mesh, material="cotton", pins=[0, 1], wind=(5, 0, 0))`.
Use zero-based vertex indices and world m/s. Inspect `pk.help("cloth")`.
Bake once, then use `take.surfaces(tick)` or export .abc, .usdc or .vat.

Run `physika help cloth --json`. In a saved project with a selected grid and
a Hem vertex group, run [the cloth script](../../docs/cloth.md) with Blender's
`-P` command above. Save after baking and keep each PC2. Use Metal or Vulkan.
For [cloth VAT](../../python/README.md#vertex-animation-textures-for-game-engines)
sample the evaluated mesh with fixed topology.
