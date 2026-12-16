# Simulate in Python without Blender

Install the wheel in a Python 3.10+ environment. The base install brings NumPy and
the engine. The USD extra adds OpenUSD's Python bindings. From this checkout,
build and install with `python -m pip install "./python[usd]"` using the
[build prerequisites](../blender/README.md). With an installed platform wheel
you don't need Blender, a display, or a compiler to simulate or write USD.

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
  Use `break_force` in newtons for a breakable joint. Connected bodies ignore
  each other unless `disable_collisions=False`.

## Declare effects

Call `scene.fracture` on a closed, dynamic solid before adding joints.
Precut replaces it with bonded pieces and divides its mass by volume. Keep the
original handle to target all its pieces. Stone uses the concrete chip profile.
Standalone meshes have flat cuts. Nonzero render detail requires Blender Geometry Nodes. For impact fracture use
`scene.fracture(wall, mode="impact", min_size=.15)` and omit count. The wall must
start at rest and have no joints. Give the striker velocity instead.

`scene.debris(wall)` and `scene.smoke(wall, voxel=.1)` target a fractured source or
bodies with breakable fixed joints. A list targets several bodies. Repeating the
same kind and name replaces that record. Inspect the resolved declarations with
`scene.intent()` and delete one with `scene.remove("smoke", "Wall")`. Fracture
changes the bodies themselves. Rebuild the scene to undo it.

Use `pk.help("fracture")`, `pk.help("debris")` and `pk.help("smoke")` for the shared
schema. Catch `pk.Error` and inspect `exc.report` for the code, message and fix.
Smoke produces sparse density tiles in the take. Read `take.field(k, "dust.0", "keys")`
as little-endian int32 XYZ origins and `take.field(k, "dust.0", "density")` as
float32 tiles of shape (8, 8, 8) in ZYX order. The geometry exporters omit volumes.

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

Alembic requires the Alembic C++ SDK with Ogawa, Imath and CMake. Build the helper
from the installed wheel once and put the build directory on PATH. On a shell
with a single-configuration CMake generator, run

```sh
src=$(python -c 'import physika, pathlib; print(pathlib.Path(physika.__file__).parent / "alembic")')
cmake -S "$src" -B abc-build -DCMAKE_BUILD_TYPE=Release
cmake --build abc-build --config Release
export PATH="$PWD/abc-build:$PATH"
python -c 'import physika; physika.Take("wall.vsim").export("wall.abc")'
```

For a nonstandard SDK prefix pass `-DCMAKE_PREFIX_PATH=/path/to/prefix`.
On Windows put the directory containing `physika-abc.exe` and the SDK DLLs on PATH.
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
