# Liquid study

For an existing Mantaflow setup, use [Bake with Physika](bake-with-physika.md#liquid).
The declaration below is for adding liquid to a rigid world.

Use a saved, metre-scale Blender scene with a rigid world, a passive floor
and a stationary box mesh named Water. Leave the source out of the rigid
world. A box emitter uses its world bounds at export. Keep it unparented,
unanimated and aligned with the axes.

```python
import bpy
import physika as v

pool = bpy.data.objects["Water"]
v.liquid(pool, material="water", voxel=.09)
v.bake()
```

To fill a glass, replace the declaration with
`v.liquid(pool, voxel=.09, inflow=1, vz=-2.16)`. Use any nonzero
velocity in world m/s. Each exposed face with inward velocity supplies
its area times the inward normal speed in m³/s. The first inlet frame is
empty. A finite release starts with the box volume. Both modes carry the
full velocity vector.

The world uses its gravity, rigid trajectories and shape assets. Marker
positions, velocities and volume weights are published as `liquid.N`
tables and saved by the regular engine checkpoint mechanism. For a disk
take, use `physika_engine INPUT TAKE --checkpoint-every 8`, then
`physika_engine TAKE NEW_TAKE --resume 8` with the same engine and device.
Blender's interactive bake uses temporary files. Save the blend for native
mesh playback. Clear the bake before editing the source. Each frame stores
a separate smooth mesh using the source material.

Water, honey and mud specify density in kg/m³ and kinematic viscosity in
m²/s. Mud has no yield stress. For floating debris, add an active rigid body with a BOX collision shape
and call `v.float_box(crate, density=550)` before `v.bake()`. This sets mass
from the box dimensions in metres and density in kg/m³. The world computes
motion from gravity, contacts, pressure and viscous shear. The helper
no longer keys a vertical track or takes a rest level, speed or record name.
All liquid records interact with the same rigid world.

Use intervals up to 0.1 s. Each record supports up to 2,097,152 markers
and 4096 tiles including support. The host mesher samples at a third of the
voxel width and limits its dense raster to 32 million samples. The mesher fits the density contour to the marker volume and checks signed
polygon volume. Isolated sub-sample drops use volume-equivalent octahedra.
Thin sheets can still disappear or merge between samples.

The separate `v.bake_liquid` study harness uses the same solver with explicit
translating box tracks for controlled measurements. Its output collections
are independent of the world bake and must be removed manually.

## Whitewater

Each baked frame stores the surface and loose whitewater vertices together.
Geometry Nodes turns those vertices into Cycles points with radius in metres
and a velocity vector in m/s. The point attribute `liquid.foam` measures
surface coverage. Use its Fac output to mix the source shader with pale
diffuse reflection. Spray takes volume from the mesh and returns it when
it rejoins the water. Bubbles and foam represent air and add no water.

The default Cycles surface uses a Principled BSDF with IOR 1.333,
roughness 0.06 and transmission weight 0.89. The foam mix is already
connected when the source has no material. For an existing water shader,
add an Attribute node named `liquid.foam` and connect Fac to a Mix Shader
with water first and white Diffuse BSDF second.

Edit **Whitewater → Set Material** in Geometry Nodes to replace the
shared point material. A shader Attribute node named `liquid.phase`
selects spray (1), foam (2) or bubbles (3). The default passes light through
spray and scatters it at air points. Use `liquid.age` in seconds and
`liquid.radius` in metres for size and fade ramps. A legacy Particle Info
node needs to be replaced with named attributes for these point clouds.

Native bakes enable all three phases. Imported domains follow the Blender
checkboxes. Spray returns to the bulk on contact or expiry. Air rides the
flow, rises and becomes foam near the surface. It loses half its projected
area every 0.65 s and can vent or disappear before its sampled lifetime.

To export a frame, pass the original baked object to
`v.export_liquid(obj, "/tmp/splash-0012.npz")`. Choose a new file name.
The archive contains `vertices`, `triangles` and vertex `foam` for the
surface, plus particle `P`, `v`, `radius`, `age` in seconds and `phase`
(1 spray, 2 foam, 3 bubble). World bakes include persistent uint64
particle `id` when particles are present. Coordinates use bake space.

World tables include all particles. Filter `liquid.phase == 0` for the
bulk. Sum `liquid.weight` across all phases for the water budget.
`liquid.area` is projected air area in m². The new schema requires a
fresh bake. Air and spray count toward the marker limit.
