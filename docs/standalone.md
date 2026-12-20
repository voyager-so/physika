# Simulate in Python without Blender

Install with `python -m pip install physika` in a Python 3.10+ environment.
For a local build pass the wheel path in place of `physika`. Keep its dependencies installed.
Use `pk.help("rigid")`, `pk.help("bake")` and `pk.help("export")` in that
interpreter. The CLI's cloth and liquid help describes Blender inputs. The base install brings NumPy and
the engine. The USD extra adds OpenUSD's Python bindings. From this checkout,
build and install with `python -m pip install "./python[usd]"` using the
[build prerequisites](../blender/README.md). With an installed platform wheel
you don't need Blender, a display, or a compiler to simulate or write Alembic or USD.

```python
import physika as pk

scene = pk.Scene(fps=24)
scene.box("Floor", (16, 16, .5), static=True, position=(0, 0, -.25))
scene.sphere("Weight", .625, mass=1200, position=(.25, .125, 5))
wall = scene.box("Wall", (4, .375, 2), position=(0, 0, 1), mass=3000)
scene.fracture(wall, material="concrete", count=24, seed=7)
scene.debris(wall, amount=.3)
take = scene.bake("wall.vsim", frames=72, checkpoint_every=12)
print(take.inspect()["report"]["broken"])
take.export("wall.abc")
take.export("wall.usdc")
```

The [dominoes](../examples/standalone/dominoes.py), [breaking wall](../examples/standalone/wall.py)
and [avalanche](../examples/standalone/avalanche.py) scripts each write a take
and a stage in the current directory. Run each script in a directory with fresh
output names. Open a stage with `usdview wall.usdc` or Blender's USD importer.

## Build the scene

Each `Scene` owns its bodies and declarations. Use metres, kilograms and seconds,
with Z up. Defaults are 24 fps, gravity (0, 0, −9.81), 10 substeps and 10 solver
iterations. Pass `fps`, `gravity`, `substeps` and `iterations` to the constructor.
Use a positive frame rate, three finite gravity components and integer substep and
iteration counts from 1 to 32767. Invalid settings raise `pk.Error` at construction.
Use unique names. Initial IDs and solver order follow the Blender adapter's name order.

- `scene.box(name, size)` takes full XYZ dimensions. `scene.sphere(name, radius)` uses
  a round collider and a triangulated render mesh.
- `scene.mesh(name, vertices, triangles)` takes local XYZ points and zero-based index
  triples. Use outward winding. The default collider is the convex hull.
  Set `convex=False, static=True` for triangle terrain.
- All three take `position`, unit quaternion `orient=(x,y,z,w)`, `mass` (default 1 kg),
  `velocity`, `angular_velocity` (rad/s), collision `margin` and `material`. Use
  `static=True` for a fixed collider. Contact properties come from
  `pk.Material(friction=.5, restitution=0, linear_damping=.04, angular_damping=.1)`.
- `scene.joint("Door hinge", frame, door, kind="HINGE", position=(0,0,1))`
  places a world-space anchor. The default position is the midpoint. The anchor
  also takes `orient`. Choose FIXED (default), POINT, HINGE, SLIDER or PISTON.
  Use `break_force` in newtons and `break_torque` in N·m independently.
  Setting any torque limit selects independent force and torque limits
  across the table. Unspecified torque limits then mean infinity. Eligible
  fixed links with matching anchors and collisions disabled weld their bodies
  into one rigid compound until failure.
  Connected bodies ignore
  each other unless `disable_collisions=False`.

## Declare effects

Call `scene.fracture` on a closed, dynamic solid before adding joints.
Precut replaces it with bonded pieces and divides its mass by volume. Keep the
original handle to target all its pieces. Stone uses the concrete chip profile.
Precut uses the same detailed render meshes as Blender. Set `detail` from 0 (flat)
to 6, or omit it for automatic subdivision. Each extra level roughly quadruples
cut triangles. Set `relief` from 0 to 2 to scale displacement. Both settings leave
the collision hulls unchanged. Exports include the complete glass interfaces.
Blender hides joined glass faces at render time until the shards separate.

For impact fracture use
`scene.fracture(wall, mode="impact", min_size=.15)` and omit count. The wall must
start at rest and have no joints. Give the striker velocity instead.

**Smoke and fire (Preview).** Check the plume and flame motion over a short range. Fireballs can split or fade early.

`scene.debris(wall)` and `scene.smoke(wall, voxel=.1)` target a fractured source or
bodies with breakable fixed joints. A list targets several bodies. Repeating the
same kind and name replaces that record. Inspect the resolved declarations with
`scene.intent()` and delete one with `scene.remove("smoke", "Wall")`. Fracture
changes the bodies themselves. Rebuild the scene to undo it.

Use `pk.help("fracture")`, `pk.help("debris")` and `pk.help("smoke")` for the shared
schema. Catch `pk.Error` and inspect `exc.report` for the code, message and fix.
`scene.smoke(wall)` defaults to `concrete_dust`. The other presets are `wood_dust`,
`glass_dust`, `debris_dust`, `demolition_dust` and `steam`.

Use `scene.fire(wick, material="campfire", voxel=.05)` on a rigid body to emit
fuel from its origin. It needs no fracture or joint. See `pk.help("fire")`
for presets and controls.

For a campfire, the fuel already produces smoke density. The separate
`scene.smoke()` effect needs breakable sources. Run this in a fresh directory.

```python
import physika as pk

scene = pk.Scene()
wick = scene.box("Wick", (.04, .04, .02), static=True)
scene.fire(wick, material="campfire", voxel=.05)
take = scene.bake("fire.vsim", frames=8)
report = take.inspect()["report"]
if report.get("gas_skipped"):
    raise RuntimeError(report["warnings"])
take.export_vdb("volumes")
```

Check a frame after the first in `volumes/fire.0/`. The initial grid can
be empty. To export an existing standalone take use
`physika export-vdb fire.vsim -o another-folder --json`.

Without a usable Metal or Vulkan GPU, the bake warns,
skips gas and leaves empty grids. Rigid bodies, fracture and debris still run. Re-export old density-only inputs before baking and start a
new take when changing device or engine version. Each grid also publishes `vel`
as three float32 components per cell in m/s.

Smoke produces sparse density tiles in the take. Read `take.field(k, "dust.0", "keys")`
as little-endian int32 XYZ origins and `take.field(k, "dust.0", "density")` as
float32 tiles of shape (8, 8, 8) in ZYX order. The geometry exporters omit volumes.

## Bake liquid

Use a stationary, axis-aligned box for the initial volume. Other scene
bodies participate in the rigid solve. Static bodies act as obstacles.
Active bodies displace liquid and receive pressure and viscous shear. `float_box`
sets mass from density in kg/m³ and the box volume. The source box defines
the fill. The example lets it spread on the floor. Add static side walls
for a tank. The last line needs the USD extra.

```python
import physika as pk

scene = pk.Scene(substeps=2)
pool = scene.box("Pool", (.5, .5, .5), position=(0, 0, .5))
scene.liquid(pool, material="water", voxel=.125)
scene.box("Floor", (2, 2, 2), position=(0, 0, -1), static=True)
boat = scene.box("Boat", (.25, .25, .25), position=(0, 0, .75))
scene.float_box(boat, density=500)
take = scene.bake("water.vsim", frames=24)
take.export("water.abc")
take.export("water.usdc")  # optional
```

Inspect `pk.help("liquid")` for materials and ranges. Set `voxel` in
metres. For a continuous inlet use `inflow=1, velocity=(0, 0, -2)` or any
nonzero velocity in world m/s. The first inlet frame is empty. Baking
requires Metal or Vulkan. Read marker positions and velocities with
`take.array(k, "liquid.0", "P", width=3)` and the corresponding `"v"`
column. Tables follow liquid declaration order. `take.surfaces(k)` yields
names, world vertices and triangle indices. Topology can change every
frame, so use USD or Alembic. The installed-host test compares the first
four frames of this floating box scene with Blender on the same device
to an absolute tolerance of 1e-6 m per surface coordinate.

For interacting flows, pass a box as the open domain and put each flow
in a separate box. The solver clips sources to the domain, replenishes
inflows and removes markers that enter outflows or leave the domain.
Add static bodies for solid walls. Domain inflows start with their clipped
volume. Omit the velocity to replenish vacancies. Supplying a velocity
sets the requested mass rate in kg/s to density times the sum of exposed inlet face
areas times their respective inward normal speeds. A supplied zero vector
adds no more water. Shared faces inside the inlet contribute no flux.
A blocked or already full inlet can deliver less than requested.
Open domains share a world-aligned pressure grid with the Blender importer.
An offset open-domain geometry test compares three frames at 1e-6 m
absolute tolerance per coordinate. When matching imported inflows, use
the effective velocity from the importer’s translation report.

```python
scene = pk.Scene(substeps=2)
domain = scene.box("Tank", (2, 2, 2), position=(0, 0, 1))
water = scene.box("Water", (.5, .5, .5), position=(0, 0, .5))
tap = scene.box("Tap", (.25, .25, .25), position=(0, 0, 1.5))
drain = scene.box("Drain", (.75, .75, .25), position=(0, 0, .375))
scene.liquid(domain, voxel=.125, flows=[
    dict(source=water, behavior="geometry"),
    dict(source=tap, behavior="inflow", velocity=(0, 0, -2)),
    dict(source=drain, behavior="outflow"),
])
take = scene.bake("tank.vsim", frames=24)
```

For takes with the solver’s `liquid.phase` column, `take.liquid_points(k)`
yields the source name, phase (`spray`, `foam`, `bubbles`), positions,
velocities, radii in metres and 64-bit IDs. USD and Alembic store these
layers as animated points with diameters. Only bulk markers contribute
to the surface. Takes without phase data yield no particle layers.

## Bake cloth

Use a Metal or Vulkan GPU. Give each sheet its own triangle mesh. Pin vertices by
zero-based index and specify world wind in metres per second. The six material
profiles and component options (`wind_x`, `wind_y`, `wind_z`) come from the
[Blender cloth API](cloth.md). Use either components or a three-vector.

```python
import physika as pk

scene = pk.Scene(fps=24)
sheet = scene.mesh("Banner", [(0, 0, 1), (.2, 0, 1), (0, .2, 1), (.2, .2, 1)],
                   [(0, 1, 2), (1, 3, 2)])
scene.cloth(sheet, material="cotton", pins=[0, 1], wind=(1, 2, 3))
scene.bake("banner.vsim", frames=5)
take = pk.Take("banner.vsim")
for name, xyz, triangles in take.surfaces(4):
    print(name, xyz[2])
take.export("banner.abc")
take.export("banner.usdc")
take.export("banner.vat")
```

Bake sheets together in a separate scene from rigid dynamics, joints and other
effects. Add static boxes, spheres or triangle meshes as colliders. Cloth uses
scene gravity. Pins stay at their initial world coordinates by default. Checkpoint resume
is for rigid takes. The `cloth` table stores world `P` and `v` in declaration
order. `take.cloth_faces()` indexes that combined array. Alembic and USD keep
the sheets separate. VAT packs them into one fixed-topology mesh with animated
positions and normals. All three read the take directly. For a single GLB
see [cloth morph targets](game-engines.md#short-cloth-clips-in-one-glb).

For moving anchors, pass `pin_targets[frame][pin][xyz]` in world metres.
Include the initial sample and keep the order of `pins`. A positive
`pin_springs` value in N/m makes an anchor elastic. Zero fixes it exactly.
Supply one value or one per pin. For a deforming collision surface, pin every
vertex of a separate sheet and prescribe its motion the same way.

- `shrink` reduces rest lengths by a fraction. `stretch_scale` and `bend_scale`
  multiply stiffness. Each accepts a scalar or one value per vertex.
- `seams=[(i, j), ...]` joins pairs with zero-rest-length constraints.
  `pressure` applies constant normal pressure in Pa. Check face winding.
- Set `thickness` and `self_distance` in metres. Zero self distance disables
  self-contact. Set `friction`, `self_friction` and `backface_cull` per sheet.
  `damping` controls velocity diffusion, `air_drag` controls isotropic drag
  and `entrainment` sets how much sheet velocity enters the wind calculation.
- `fields=[dict(kind="FORCE", origin=(0, 0, 0), strength=1)]` adds a field
  to the whole batch. Declare each field once. Other kinds are VORTEX, MAGNET,
  HARMONIC, DRAG and TURBULENCE. Use POINT, LINE or PLANE for `shape`, a
  nonzero direction for `axis` and SPHERE, TUBE or CONE for `falloff`.

The installed-wheel test compares the example above with Blender's evaluated
cloth and re-imported Alembic on the same device, allowing 1e-6 m per coordinate
for float32 rounding. Use identical triangle order, frame rate and world positions
when comparing hosts.

## Apply forces

Use `scene.force` for loads that depend on simulation state. In Blender the
same declaration is available as `v.force` after `import physika as v`.
For example, pull one box toward another and damp its motion.

```python
import physika as pk

scene = pk.Scene(gravity=(0, 0, 0))
box = scene.box("box")
anchor = scene.box("anchor", position=(4, 0, 0), static=True)
scene.force(box, "inputs.k * (bodies.end.position - p.position) - p.velocity",
            bodies={"end": anchor}, inputs={"k": 5}, name="pull")
scene.force(box, "float3(0)", torque="float3(0, 0, 0.25)", name="spin")
take = scene.bake("pull.vsim", frames=48)
```

Each name identifies one declaration. Reuse a name to replace it, or call
`scene.remove("force", "spin")`. The default name is `force`. Targets can
also be a list. Force acts at COM in world newtons. Torque is a world
couple in N·m and defaults to zero. Expressions sample the same read-only
state at each substep. See `pk.help("force")` and the
[expression reference](../engine/README.md#declared-forces).

## Read and resume

```python
import physika as pk

take = pk.Take("wall.vsim")
print(take.poses(17))  # piece ID to (position, XYZW rotation)
continued = pk.resume(take.path, "continued.vsim", tick=24, threads=4)
continued.export("continued.usda")
```

Tick 0 is the initial pose, exported at frame 1. `frames` includes that pose.
`take.ticks()` iterates published ticks. `take.index(k)` returns the table index and
`take.column(k, "pieces", "v")` returns raw bytes. `take.frames()` yields tick,
new meshes, visible poses and chips keyed by persistent ID. A chip retains its
last pose after it settles.

Keep the whole take directory. Choose a saved tick from `checkpoints/` and a new
output directory. Resume copies the published prefix and continues through the
original end frame. Use only trusted checkpoints on the same machine with the
same engine build. The original script and Blender are unnecessary.

## Interchange

USD files (`.usd`, `.usda`, `.usdc`) contain local meshes with time-sampled
translation and orientation. Impact births and retirements animate visibility.
Chips use a point instancer with IDs, per-material prototypes, rotations and scales.

The platform wheel includes an Ogawa writer. With just `pip install physika`, run
`take.export("wall.abc")`. No SDK or PATH changes are needed.
The helper converts Z up to Y up, writes animated mesh transforms and visibility,
and emits chips as points with IDs and widths. Use USD when chip orientation matters.

## How the imports coexist

The platform wheel keeps a single engine inside its bundled extension ZIP.
The Python host extracts that executable into a temporary directory for a job.
The Blender extension still installs its own tiny `physika` import shim. If the
platform wheel appears first on Blender's search path while the extension is
registered, it delegates to the same shim. This preserves the active Blender
scene and extension repository across reloads. In ordinary Python, importing
`physika` never loads `bpy`. Keep Blender's NumPy on its own Python path when
Python versions differ.

## Pre-warm GPU workers

After installing the wheel and GPU driver, run one tiny bake during image build
on the target GPU model, under the worker account. Run it at worker startup
if the image builder has no GPU. Keep the cache across jobs.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import physika as pk

with TemporaryDirectory() as scratch:
    scene = pk.Scene(fps=24, substeps=2)
    block = scene.box("Block", (1, 1, 1), position=(0, 0, 2))
    scene.fracture(block, count=8, seed=7)
    scene.smoke(block, voxel=.2)
    output = Path(scratch) / "warm.vsim"
    scene.bake(output, frames=2)
    if json.loads((output / "report.json").read_text()).get("gas_skipped"):
        raise RuntimeError("No usable GPU on this worker")
```

Vulkan uses `$XDG_CACHE_HOME/physika/vulkan` (default `$HOME/.cache/physika/vulkan`)
on Linux and `%LOCALAPPDATA%\physika\vulkan` on Windows. Preserve that directory
in the image or mount a persistent volume there. Device, driver, pipeline
cache UUID and kernel changes select new entries. Missing, damaged or
unwritable caches allow the bake to continue. Metal manages its own device
cache. The wheel includes compiled Metal libraries. Repeat the warm-up after
driver or engine upgrades. The bake warms the shared gas kernels. For imported
flows or cloth, use a small representative bake of that module instead.
