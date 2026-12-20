# Play a bake in a game engine

For smoke, fire or dust, [render a flipbook](#smoke-fire-and-dust).
Choose **glTF** to inspect individual rigid objects in Godot. Choose **vertex animation
textures (VAT)** when thousands of animated nodes would be expensive or when the
vertices themselves move, as in cloth. Both play recorded motion. Neither carries
a physics solver, interactive collisions or volume grids.

## Start with a standalone take

Run the [wall example](standalone.md) in a new directory. With the same wheel
installed, export either or both formats there.

```sh
physika export wall.vsim --gltf wall.glb --json
physika export wall.vsim --vat wall.vat --json
```

Check for exit status zero and `"ok": true`. Each destination must be new.
The first tick plays at time zero. Both writers map Z-up metres to Y-up metres
as (X, Z, −Y). If you baked in Blender, use [Blender scene export](../blender/README.md#send-a-rigid-bake-to-godot-4)
for rigid transforms or [sample evaluated cloth](../python/README.md#vertex-animation-textures-for-game-engines).
A Blender rigid cache alone lacks the render geometry of a standalone take.

## Godot 4

- **GLB** — Copy the file into your project, set animation import FPS to the
  bake FPS, instantiate the scene and play `Physika` on the AnimationPlayer.
  Scale keys control births and retirements. The [wall project](../examples/godot)
  loads the file directly and compares sampled poses in headless mode.
  If import rejects `EXT_mesh_gpu_instancing`, check for batches of at least
  16 identical chips stationary for the whole take. Use a compatible importer
  or VAT. Independently moving chips are ordinary animated nodes.
- **VAT** — Run the [Godot player](../examples/vat#godot-4) with the absolute
  path to the VAT directory. Keep `mesh.glb`, both EXRs and `vat.json` together.
  The shader rotates each piece around its sampled pivot and applies visibility.
  Cloth reads absolute positions and normals. The bare rest mesh can look
  collapsed until the shader runs.

Godot 4.4.1 on Linux ran the glTF pose checks and the VAT shader test.
The Linux shader test used Mesa llvmpipe with a display server. On macOS,
the wall pose check and a tiny tower shader run also passed. Godot’s dummy headless
renderer skips shader execution.

## Short cloth clips in one GLB

Physika's direct GLB writer animates rigid transforms. A flag changes
shape. For a long shot use `take.export("flag.vat")` and keep all the
files together. The GLB in that folder needs the VAT shader for motion.

For a short clip you can put morph targets and their animation into one
GLB with Blender's exporter. Start with a saved [scripted cloth bake](cloth.md#script-a-cloth-setup)
named Flag, with a stationary object transform, no shape keys and only
the PC2 playback modifier. Keep the scene range aligned with the bake.
Run in Object Mode on a disposable copy with a fresh output path. This
samples up to twelve frames from the bake and starts the exported clip at frame 1.
It removes the modifier in memory. Close without saving after export.

```python
import bpy

scene = bpy.context.scene
flag = bpy.data.objects["Flag"]
frames = range(scene.frame_start, min(scene.frame_end + 1, scene.frame_start + 12))
poses = []
for frame in frames:
    scene.frame_set(frame)
    mesh = flag.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    poses.append([vertex.co.copy() for vertex in mesh.vertices])

flag.modifiers.clear()
scene.frame_start = 1
scene.frame_end = len(poses)
frames = range(1, len(poses) + 1)
for vertex, point in zip(flag.data.vertices, poses[0]):
    vertex.co = point
flag.shape_key_add(name="Basis")
for frame, pose in zip(frames[1:], poses[1:]):
    key = flag.shape_key_add(name=f"Wind_{frame}", from_mix=False)
    for vertex, point in zip(key.data, pose):
        vertex.co = point
    for tick in frames:
        key.value = float(tick == frame)
        key.keyframe_insert(data_path="value", frame=tick)

scene.frame_set(frames[0])
bpy.ops.object.select_all(action="DESELECT")
flag.select_set(True)
bpy.context.view_layer.objects.active = flag
bpy.ops.export_scene.gltf(filepath=bpy.path.abspath("//flag.glb"), use_selection=True,
                          export_format="GLB", export_morph=True, export_animations=True,
                          export_force_sampling=True)
```

Check the glTF animation for a weights channel. In Godot check the pinned
edge and a free corner at the beginning, middle and end of the clip.

## Unity and Unreal

These are **untested setup examples**. Start with a short asymmetric shot
and verify orientation, scale and the first and last frames before a large export.

- [Unity URP](../examples/vat#unity-urp-shader-graph-setup-only-untested) uses
  glTFast and a Shader Graph Custom Function. The sample expects mirrored X
  and flipped V. Connect Position and Normal to the vertex stage.
- [Unreal Engine 5](../examples/vat#unreal-engine-5-material-function-setup-only-untested)
  uses a Custom expression and World Position Offset. Check the assumed
  (−Z, X, Y) conversion and centimetres. Enable full precision UVs.

For either, set FPS and frame count from the manifest and Soft to 1 for cloth,
0 for rigid pieces. Preserve UV0 and linear RGBA32F with alpha, point sampling,
no mipmaps, compression or resizing. Scrambled pieces often mean the importer
changed the UVs or texture dimensions. If playback disappears at some angles,
expand the mesh bounds to the animated bounds in engine coordinates.

## Smoke, fire and dust

Use a standalone take with gas and its original `vdb/` directory. With Blender
4.5 or later and a Cycles Metal or CUDA GPU, run

```sh
physika export shot.vsim --flipbook atlas --frames 64 --grid 8x8 --size 2048 --json
physika export fire.vsim --flipbook loop --start 12 --frames 32 --grid 8x4 --crossfade 8 --temperature --depth
```

Use `--blender PATH` to select Blender. In Blender open the Physika scene panel,
choose **Export Flipbook**, then select the saved take directory and a new
output directory. The operator runs synchronously in a separate render process.
A Blender playback cache on its own lacks the take's grid data.

The default 2048 px sheet holds up to 64 square 256 px frames. Size is the
longer side and must divide evenly by the larger grid dimension. The exporter
fills rows from the upper left, leaving any unused cells at the end. With no
frame count it takes as many samples as fit. Start is zero-based. Stride N
takes every Nth tick and divides playback fps by N. Hold the final frame
unless `--loop` is set. `--crossfade K` implies looping and consumes K extra
samples. The second command reads ticks 12–51, starts at 20 and blends 44–51
with 12–19 at increasing weights 1/9 through 8/9. Choose a steady burn after
ignition. The camera looks along +Y with Z up and fits all selected volumes
once. No rigid geometry appears.

### Texture conventions

All sheets are **linear 8-bit PNGs**. Read `flipbook.json` for dimensions,
timing, camera, units and decode scales. Use the [playback examples](../examples/flipbook)
for import settings and shaders.

- **beauty** stores premultiplied Cycles RGBA with fire emission. The
  shader boosts blackbody light 100× before quantization, leaving opacity
  and scattered light unchanged. Composite
  with One, OneMinusSrcAlpha. Emissive RGB can exceed alpha. Values above
  1 clip in this low dynamic range format.
- **normal** encodes the slope of projected opacity computed from grid density
  and the native reaction front where present. Decode RGB × 2 − 1 and normalize. Axes point right, up and toward
  the viewer. Use this approximate surface normal to modulate the baked lighting.
- **motion** uses the common two-channel signed flow convention with a midpoint
  bias. Red points right and green points up. For normalized samples decode
  `v = (rg * 255 - 128) / 127 * motion_scale` in tile UVs per frame. This is
  the projected, extinction-weighted gas velocity, not optical flow. Byte 128
  is exactly stationary. Scale and green direction vary between tools. Negate
  green for downward V. At fraction t sample the current tile at UV − t v₀
  and the next at UV + (1 − t) v₁, then lerp premultiplied RGBA by t. Clamp
  each lookup half a texel inside its own tile.
- **depth** and **temperature** are optional grayscale extinction-weighted
  means. Interpolate between `depth_y_m` endpoints for world Y in metres and
  `temperature_K` endpoints for kelvin (293–4000, clipped). Dust contributes
  ambient temperature. Ignore data where beauty is transparent.
