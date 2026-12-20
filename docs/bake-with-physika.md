# Bake with Physika

Select a saved **Fluid → Domain** and click **Bake with Physika** in
Physics Properties. Gas produces a VDB sequence. Liquid produces animated
meshes. Both use the domain's active material.

**Smoke and fire (Preview).** Check brightness, flame height, flicker and smoke rise on
a short range. Fireballs may separate or fade early. You can still bake the
original domain with Mantaflow. See [known differences](smoke-fire.md#smoke-and-fire-preview).

## Mantaflow support table

**Supported** means a corresponding feature uses the setting. **Mapped**
means the bake runs with the difference shown. **Rejected** means change
the setting or keep the Mantaflow bake. Settings outside their applicable
mode have no effect. The report records the first frame and any blockers.

We checked the importer on Blender 4.5.18 and 5.2.1 with short bakes of
nine domains from eight files. Start with a short cache range and check
these four differences before committing to a full bake.

| Setting | What to check |
| --- | --- |
| Strong magnetic fields | Deflection can reverse direction. Compare the path with the field enabled and disabled. |
| Moving mesh guides | Fluid follows the guide velocity. In a moving-cube test the center shifted slightly against the guide in Mantaflow. |
| Splashes | In the comparison scenes the dam break rose lower and the obstacle splash rose higher in Physika. Check the crest before framing the shot. |
| Surface tension | Active capillary forces block import. Set tension to zero only if the shot can do without it. |

### Force fields on gas and liquid

Physika evaluates object fields on the grid before pressure projection.
It samples transforms, settings and domain weights each frame. It applies
Blender's 0.2 factor and per-axis limit of one world unit per frame to
the summed response, spreading the impulse over its own substeps.
Travel can differ, especially with adaptive stepping and strong damping.

| Control | Status | Behavior |
| --- | --- | --- |
| Wind | Supported | Along local Z. Rotate the object to steer the plume. Flow damps motion up to a full stop in one substep. |
| Force | Supported | Positive pushes outward, negative attracts. Gravity Falloff adds inverse square attenuation. |
| Vortex | Supported | Point swirls about local Z. Non-point shapes also draw fluid toward the axis. |
| Turbulence | Mapped | Three noise octaves with Size and global or object coordinates. The random sequence differs from Blender's. |
| Harmonic, Magnetic, Drag | Mapped | Spring and damping, transverse velocity force, linear and quadratic resistance. They use grid velocities. Strong magnetic fields and damped springs can change the direction of travel compared with Mantaflow. |
| Curve Guide | Mapped | Blender's general fluid response to displacement from the object. Particle path, clump and kink settings do not steer fluid along a spline. For directed motion, use a moving Guide effector. |
| Charge, Lennard-Jones | Mapped | Physika treats the grid as neutral and uses zero particle radius. Only Flow damping contributes. Blender Charge can move fluid in scenes where this mapping has no effect. |
| Fluid Flow, Boid | Mapped | Ignored. Blender disables fluid feedback on fluid domains and only boids use Boid fields. |
| Texture field, Absorption | Rejected | Fluid cells cannot query Blender textures or trace absorption rays. Exclude the field, zero its weight or disable Absorption. Flow emission textures are separate. |
| Shape, falloff, weights | Supported | Point, line, plane, mesh vertices and nearest surface. Sphere, tube and cone, Z direction, minimum, maximum, radial limits and powers. Both All and the type weight apply. Collection filters and Affect Location are honored. |
| Rotation, particle-system fields | Mapped | Ignored. Fluid cells have no rotation channel. Only object fields drive these bakes. |

### Domains and cache

| Control | Status | Behavior |
| --- | --- | --- |
| Gas or Liquid, Resolution Divisions, six border switches, time scale, flow and effector collections | Supported | Use a fixed, axis-aligned domain. Voxel width must be 0.01–1 m. Keep one side open for combustion. |
| Gravity and gravity weight | Supported | Scene gravity when enabled, otherwise the domain vector. Domain gravity weight scales either. |
| Adaptive domain, margin, threshold, additional resolution | Mapped | Sparse tiles follow activity inside the cage. Padding controls do not extend it. |
| Adaptive timesteps, CFL, min and max steps | Mapped | The solver chooses subdivisions from transport, collision and stability limits. |
| Noise, upres, strength, scale, time, high-resolution sampling | Mapped | Multiply base resolution on all axes and smoke emission density by upres. No synthetic wavelet pass, pattern or animation controls. Doubling resolution can require eight times as many cells. |
| Gas buoyancy density and heat, vorticity, dissolve speed and logarithmic mode | Mapped | Lift uses the longest domain side. Confinement and smoke and heat loss use Blender 5.2 frame units. Results can differ with substeps and Blender 4.5. |
| Burn rate, smoke yield, flame vorticity, ignition and maximum temperature | Mapped | Fire (Preview) uses a constant fuel consumption rate, fuel-dependent smoke yield and the authored flame temperature range. |
| Smoke color and flame smoke color | Supported | Smoke carries linear RGB and mixes by density. Quick Smoke playback reads the `color` vector grid through Principled Volume. Existing color links and named attributes take precedence. |
| Delete in Obstacle | Rejected | Disable deletion to use collision boundaries. |
| Guiding from Effectors | Mapped | Relax toward moving mesh velocities before projection. Alpha controls relaxation time, Beta the influence band in base cells, and Velocity Factor the target speed. Mantaflow uses a blurred pressure solve. In a moving-cube test, the fluid center moved with the guide in Physika and slightly against it in Mantaflow. |
| Guiding from Domain | Mapped | Use another baked fixed-size Modular or All domain covering the range. Physika samples the base velocity grid, with a 16 MiB field payload limit per frame. Match cage proportions and orientation. Beta does not filter the parent cache. |
| Missing, adaptive or Replay guide parent | Rejected | Bake a fixed parent first, or choose Effector guides. |
| Cache start, end and offset | Supported | Bake the original interval and shift playback by the offset. Liquid needs at least two frames. |
| Replay, Modular, All, resumable, cache path, data, particle, mesh and noise formats, compression, depth, script export | Mapped | Always a separate complete Physika bake. Blender cache files, pause frames and bake flags stay untouched. |
| Slices, gridlines, vector and color displays, clipping, interpolation, thickness, velocity display scale | Mapped | Viewport settings stay on the domain. Playback uses its own Volume or mesh display. |

### Sources and effectors

| Control | Status | Behavior |
| --- | --- | --- |
| Gas type, Inflow, Geometry, Outflow, Use Flow, Absolute | Supported | Mesh or live parent particles. Use Flow can be animated. Geometry deposits only at the start. |
| Gas density, fuel, temperature, surface distance, volume density | Mapped | Calibrated rates, soft surface band and interior fraction. Fuel starts at ignition. Smoke temperature differences below −2 are rejected. |
| Particle system, size and size switch | Mapped | Bin live parents at the particle radius with a one-voxel minimum. Child particles are rejected. |
| Vertex group, emission texture, UV layer, mapping, offset and size | Mapped | Sample the evaluated triangle corners. Missing masks or textures block the bake. |
| Gas initial velocity, source motion, normal and XYZ velocity | Mapped | Moving meshes and inherited particle motion. Continuous mesh inlet XYZ uses a calibrated speed. |
| Liquid Geometry, Inflow, Outflow, Use Flow and XYZ velocity | Mapped | Stationary closed volumes, fixed enable state and box drains. Coordinate velocity only. See below. |
| Liquid particle source, surface emission band, normal or random initial velocity | Rejected | Use closed meshes, zero band and coordinate velocity. |
| Collision, Use Effector | Supported | Rigid translation and rotation with fixed enable state. Apply scale and deformation. |
| Guide effector, velocity factor, surface distance and guide mode | Mapped | A guide steers without blocking. Fixed triangle topology, two-sided surface band, averaged, override, minimum or maximum target velocities. Inactive guides do nothing. |
| Planar sources or collisions, sampling substeps, random gas velocity, non-default collision thickness or velocity factor | Rejected | Use closed geometry, zero sampling substeps and thickness, velocity factor one and no random velocity. |

### Liquid solver and output

| Control | Status | Behavior |
| --- | --- | --- |
| FLIP, APIC | Supported | FLIP transfers velocity changes. APIC carries an affine velocity field on each water marker. Splash heights can differ substantially. In our tests the dam break rose lower and the obstacle splash rose higher than in Mantaflow. |
| FLIP ratio, particle number, minimum, maximum, system limit, radius, randomness, band width and display particles | Mapped | Solver-controlled blending and volume-weighted markers with a limit of 2,097,152 markers including secondary particles. No Blender particle system is created. |
| Diffusion base and exponent, high viscosity | Mapped | Combined implicit grid diffusion up to 1 m²/s. The two Mantaflow operators are approximated by a single velocity diffusion solve. |
| Fractions, threshold and distance | Mapped | Fractional collision coverage is always computed from the surface. The two tuning controls are ignored. |
| Active surface tension, tracers | Rejected | Set tension to zero and disable tracers. The solver has no capillary force or tracer export. |
| Mesh, upres, generator, radius, smoothing, concavity, speed vectors | Mapped | Always reconstruct a mesh. Radius and smoothing affect filtering. Generator, concavity and motion-vector export do not transfer. |
| Spray, foam, bubbles, potentials, sampling, lifetime, buoyancy, drag | Mapped | See below. Secondary resolution, neighborhood radii, boundary mode and combined export use Physika's own representation. |

## Liquid

Start with a short cache range. The domain must be a stationary axis-aligned
box. A 3 m domain at 60 divisions gives 0.05 m voxels. Physika takes the
longest world side divided by Resolution Divisions, from 0.01 to 1 m. Use
metre-scale scenes, FLIP or APIC and a positive time scale. The pressure grid starts at the domain corner. Each closed face reserves
one cell for a collision wall. Markers leaving the domain are removed during transport.

| Blender setup | Translation |
| --- | --- |
| Geometry | Fill a stationary closed mesh once. Boxes use exact dimensions. Other meshes are sampled in vertical columns at half-cell spacing. |
| Inflow | Replenish missing water volume after each solver substep. New markers take the specified coordinate velocity in m/s. The delivered flow depends on how quickly water leaves the source. |
| Outflow | Remove markers whose paths intersect a stationary axis-aligned drain during transport. |
| Collision | Mesh obstacles can translate and rotate. Apply scale and deformation first. Use zero surface thickness and default velocity factor. |
| Diffusion | Kinematic viscosity is Base × 10⁻ᴱˣᵖᵒⁿᵉⁿᵗ m²/s, up to 1 m²/s. High viscosity adds its value times the square of the longest domain dimension in metres. Surface tension requires Mantaflow. |
| Mesh | Always produce a smooth mesh sequence. Upres Factor sets the samples per cell with a minimum of three. Particle Radius and positive and negative smoothing control density filtering before volume fitting. |
| Particles | Enable Spray, Foam and Bubbles independently. With all three off the import generates only bulk water. Secondary points use the [whitewater material](liquid-study.md#whitewater). |
| Potentials | Min and Max clamp the response to converging velocities, convex wave crests and kinetic energy. The two sampling values weight trapped air and crests. Zero disables that contribution. The solver limits emission by local flux and available energy. |
| Lifetime and forces | Divide Lifetime Min and Max by 2.5 for simulation seconds. Buoyancy accelerates bubbles against gravity. Drag controls how quickly bubbles follow the liquid. |

These controls are approximate. Physika estimates potentials on the FLIP grid
at marker positions. It uses its own stencil, marker count and FLIP blend.
Mantaflow particle display settings, combined systems, search radii and
legacy particle-system modifiers do not transfer.

The report lives in `physika_liquid_*/translation.json` beside the blend.
Review its blockers before changing a setup. Keep sources stationary, with
no emission band, and use the domain's collections to exclude unrelated
flows. All sources feed the same pressure solve. The domain is hidden on
success. The original Fluid modifier and cache remain available. Save the
blend to retain the mesh sequence. Rebaking replaces that domain's sequence.
Scene Properties → Clear restores the domain and clears other Physika
playback too. See [liquid limits](liquid-study.md).

## Gas

Use an existing gas setup, including Quick Smoke.
Physika reads the settings and runs its own simulation. Expect differences in
motion and density. Keep a copy of the original project for comparison.

1. Save the file. Select the gas domain in Object Mode. Check the domain cache
   range and give the output directory room for a VDB sequence.
2. In Physics Properties, open **Fluid** and click **Bake with Physika**.
   Start with a short range. The ordinary Scene Properties bake handles
   Physika declarations and rigid bodies.
3. Follow the report path in Blender's message. On success the domain is
   hidden and a Volume plays the sequence with the domain's active material.
   Scrub the cache range and save again. Keep the sibling `physika_gas_*`
   folder with the project. The Volume starts with an absolute path. Before
   moving the project, make that path relative and save, or relink the
   sequence at the destination.

**Clear** in Scene Properties restores the hidden domain and also clears
rigid and debris playback. If the scene has cloth playback, the first Clear
removes only cloth. Use Clear again for the gas domain.

## What transfers

| Blender setup | Translation |
| --- | --- |
| Stationary axis-aligned gas box | World bounds, open or closed faces, cache start and end, positive time scale. Voxel width is the longest side divided by Resolution Divisions and, with Noise, by the upres factor. Keep it between 0.01 and 1 metre. |
| Smoke, Fire, Fire + Smoke | Mesh or live parent particle sources. Inflow feeds continuously while enabled, Geometry deposits once at the start, Outflow removes gas. |
| Moving sources | Evaluated motion, keyed inflow, initial world and inherited velocities, mesh normal velocity. Vertex groups and textures mask emission at mesh triangle corners. |
| Collision effectors | Evaluated geometry and motion. Use zero surface distance, velocity factor one, no subframes and no planar initialization. |
| Gas and flame settings | Density and thermal buoyancy, vorticity, dissolve, burn rate, ignition, heat release and soot yield. Smoke and fire use the same heat scale in mixed domains. |

**Noise** raises the simulation resolution. Noise strength, pattern and
animation settings don't generate a second noise pass. Sparse tiles replace
adaptive padding and thresholds. Physika chooses its own time subdivisions.
Review these differences before committing to a high upres factor.

## Read the report

Open `translation.json` next to the VDBs, including when Blender reports a
translation failure. Look at `blockers` first. For example, this entry came
from Quick Smoke with guiding enabled.

```json
{"object":"Smoke Domain","property":"guide_source","remedy":"Choose a separate baked, fixed-size Modular or All domain as parent, or use Effector guides."}
```

Fix the named property on that object and check **all** other blockers.
If they are empty, check for `engine_error` and read Blender's message.
A domain bake needs a usable Metal or Vulkan GPU to create playback.

- `domain`, `flows`, `forces` and `effectors` show which objects and settings were
  sampled. Check collection filters if a source is missing.
- Each `properties` entry shows the original value. `status: read` means
  the importer inspected it. Check `target` for substitutions or ignored
  controls. `blocked` marks a setting that prevents translation.
- When present, `intent` holds the resolved solver input. Check the domain
  voxel width and flow timing before changing the material.

Common gas blockers include liquid flows, unbaked guide parents, Delete in
Obstacle, texture force fields, child particles, random
initial velocity, flow subframes and planar sources.
Open at least one face for combustion. Apply domain rotation and geometry
modifiers first. Match the Fluid viewport and render toggles. Keep collection
membership and domain settings fixed throughout the bake. If a required effect
cannot translate, keep the Mantaflow bake.

## Run headlessly

Use the same operator for **gas and liquid**. The regular `physika bake`
command does not import Fluid domains. Check `physika help mantaflow --json`.
Save this as `bake-domain.py`. Use a saved working copy named `domain.blend`
and replace the object name below with your domain's name. Run `blender -b --disable-autoexec domain.blend --python-exit-code 1 -P bake-domain.py`.
The operator reports errors through Blender. Read the JSON file at the path
it prints. This script saves the copy on success.

```python
import bpy
domain = bpy.context.view_layer.objects["Smoke Domain"]
bpy.context.view_layer.objects.active = domain
if 'FINISHED' not in bpy.ops.physika.bake_gas():
    raise RuntimeError('Fluid domain bake cancelled')
bpy.ops.wm.save_mainfile()
```

Reopen the project and check several frames. A domain import fails if it
cannot produce playback. Check the report for blockers and engine errors.
`gas_skipped` belongs to combined rigid and gas bakes.

For a new emitter or destruction dust see [Smoke and fire](smoke-fire.md).
