# Physika for Blender

[Install](../README.md#install) · [CLI](../python/README.md) · [Agent API](../skills/physika/SKILL.md) · [Engine format](../engine/README.md)

Blender 4.5+. Extension GPL-3.0-or-later. Engine MIT OR Apache-2.0 with Jolt 5.7.0 (MIT) and Manifold 3.5.5 (Apache-2.0).

## Build from source

Most users [install from PyPI](../README.md#install). To build the extension yourself, use Python 3.10+ (install `tomli==2.2.1` on 3.10), CMake, Ninja and C++17. Set `BLENDER` if Blender is outside Applications on macOS or off PATH elsewhere.
On macOS install Xcode's Metal Toolchain and verify `xcrun -f metal` and `xcrun -f metallib`.
The build embeds each compiled library in the engine carried by both the extension and the wheel.
On Windows use an x64 Visual Studio developer shell. Run `python3 blender/build.py` from the repository root.
It fetches dependencies and packages the host engine in `dist/physika-*.zip`.
Select the ZIP in Preferences → Add-ons → menu → Install from Disk and enable Physika.

## Use

See [cloth](../docs/cloth.md) for pinned meshes and [game engines](../docs/game-engines.md) for export.
To apply a force at every substep, call `v.force(ball, "-inputs.k * p.velocity", inputs={"k": 2})`
on an active rigid body before baking. See [force programs](../docs/standalone.md#apply-forces).

Save the scene. In Object Mode, enable the rigid body world, free any bake, set the cache range and choose
Scene Properties → Physika → **Bake**. Esc cancels simulation. Export and import run synchronously.
One rigid bake can run at a time across Blender windows in the same process.
Undo or redo during simulation cancels that bake. Wait for completion before saving
to embed the new native cache. The world and authored actions stay intact.

Allow write access to `blendcache_<name>/` beside the input even with a separate CLI destination.
Temporary frames use about 28 bytes per world slot per frame plus engine output. Keep Windows paths short.
Link or append the whole scene for playback. After switching scenes from Python,
call `bpy.context.view_layer.update()` before `scene.frame_set(f)` and reading `matrix_world`.
Blender uses the authored start pose then cached integer frames. Prefer frame 1 or later because Blender
uses zero as a missing-frame sentinel. An outdated label can clear after playing from the start.

**Clear** frees the cache, including Blender bakes, and restores parents. To prevent dependency cycles,
Physika uses an animated Empty per affected parent, preserving child animation and parent inverses.
These children need editable object parenting in one scene. Blender’s Free Bake leaves helpers until Clear or rebake.
Avoid toggling the unnamed cache from Python. Blender can crash.

### Fracture

Select a standalone closed, connected, outward-facing mesh with applied modifiers, no animation or joints.
Choose **Fracture Active Mesh** or call `bpy.ops.physika.fracture(material="glass", count=128, strength=0.7, seed=4)`.
Fracture hides the original and joins visible shards with breakable Fixed bonds. Undo changes the cut.
Clear frees motion and keeps shards editable.

Concrete and stone use irregular cells, wood follows the longest local axis and glass cuts through the shortest with
central clustering. Strength scales bond force by shared area. Shards divide active mass by volume or use preset
density. Each disconnected part of a cell becomes a separate shard, so the shard count can exceed the
site count. Shards below Blender’s mass minimum receive the minimum from the other shards in proportion to
their mass above that limit. The total mass must cover all minima. Exteriors retain materials and UVs.
Cuts use the active material without UV unwrap. Convex collision hulls can bridge gaps. Unmatched detailed
cut boundaries are rejected. Large cuts run synchronously.

For a close-up, try `v.fracture(wall, material="stone", count=64, detail=5, relief=1.2)`.
Concrete has fine chips, stone has broader ridges, wood pulls bundles of fibres along
the longest local axis and glass has curved ridges with fine hackle marks radiating
from the pane centre. The outer skin stays fixed. Keep the hidden original mesh unchanged. The render
modifier uses it to taper relief near the outside surface. Stone inherits concrete debris. Inspect the preset
values with `v.help("fracture")`.

- `detail` sets subdivision levels from 0 to 6. The default chooses 1–5 by total triangle
  count. Each extra level roughly quadruples render geometry. Use 0 for flat cuts.
- `relief` multiplies displacement from 0 to 2, default 1. Reduce it for thin walls or
  slivers where displaced faces can fold through one another.

The saved blend renders with native Geometry Nodes even without Physika. The viewport and
collision hulls use coarse geometry. Enable the Fracture surface modifier in the viewport
to inspect detail. The modifier references the detailed mesh generated at fracture time.
Collision ignores render relief, so small protrusions can overlap on contact.

Glass hides joined internal faces to avoid refraction before separation. Each rigid
shard has a Glass surface child that shares its mesh and renders the cut. Keep them
together. Use the rigid parent for debris and smoke. To inspect the detail, show the child in the viewport and hide the coarse
mesh from view without disabling the parent transform.
Move a piece away from its neighbours to inspect its cuts. Hiding neighbours alone
keeps their interfaces closed. Use surface transmission for glass. A volume shader
can give incorrect absorption where a ray enters one shard and leaves another.

Intact groups can crack under their own weight, on bearings or during impact.
Place Fixed joints at the shared faces. A longer span or thinner section
increases bending stress. Join columns to floors explicitly where they should
carry moments. Check a few frames under gravity before adding a driver.
Starting gaps can cause sharp impacts as the structure settles.

### Breaking on impact

Use the same agent call with `mode="impact"` for an initially intact object.
For example, drop a closed mesh onto a passive floor in a saved scene.

```python
import bpy, physika as v
slab = bpy.data.objects["Slab"]
v.fracture(slab, mode="impact", material="concrete", min_size=0.12, seed=7)
v.debris(slab, material="concrete")
v.smoke(slab, voxel=0.06)
report = v.bake()
```

The call marks the mesh and sets a convex hull with zero added margin. An
existing active body's mass is preserved, including Blender's default 1 kg.
For preset density, start with a mesh without a rigid body. Apply modifiers
and use a visible standalone mesh without animation, locks or joints.

`mode` selects **when** to cut. The default `"precut"` uses `count` and
builds the fixed bonds described above. Render detail and relief apply to precut
meshes. Stone uses concrete’s fracture work and chip profile. In impact mode the collision sets
the number of sites. Set `min_size` in metres (default 0.05). A piece must
have volume at least `min_size ** 3`, so thin edges can be smaller.
The material supplies nominal stress and fracture work. Lower `strength`
to reduce both thresholds. Later impacts can split a child again. A single
bake can also contain separate pre-cut structures.

The strongest solved contact pair sets the crater center. Its impulse,
energy and the material set the failure threshold and cut radius. A shallow
hit can chip the surface. A deeper one can open a hole. Connected material
outside the crater stays together. Very energetic hits can consume the
whole body. The rim is faceted and the model does not grow hairline cracks.
The remnant uses mesh collision decomposition. Excavated pieces use convex
hulls, which can bridge small cavities. The solver reserves up to 65,536
additional body slots, including retired shards.

Declare debris and smoke on the original mesh to include later generations.
Omit either declaration to skip that effect. Save the project before baking
and keep its generated debris and volume files beside it.

Save the baked file. Authored rigid motion uses the native cache. New meshes
have native visibility and transform keys and play without the extension.
Inspect `physika_parent`, `physika_birth` (frame) and `physika_mass` (kg)
on a shard. `v.clear()` removes generated shards and restores the source.
The impact declaration remains for the next bake.

## Agent API

In an enabled Blender profile use the original mesh even after fracture hides it.

```python
import bpy, physika as v
wall = bpy.data.objects["Wall"]
v.fracture(wall, material="wood", count=64)
v.debris(wall)
v.smoke(wall, material="wood_dust")
print(v.intent())
bpy.ops.wm.save_mainfile()
print(v.bake())
bpy.ops.wm.save_mainfile()
```

Each call to `v.fire`, `v.debris` or `v.smoke` takes a mesh or iterable of meshes, optional name, material and
keyword overrides. Calls store expanded JSON on the scene. The first mesh supplies the default name.
Source keys survive renames. An omitted name stays bound to the first source. If another record already
uses that name, the new record gets a suffix such as `.001`. An explicit kind and name replaces its entire record. For another plume
give a different name. `v.remove("smoke", "Wall")` deletes one declaration. Clear keeps declarations.
At bake each event contributes once per matching record, including when both endpoints are targets.
For smoke and debris use a fractured source or the rigid meshes joined by breakable Fixed constraints.
Bake checks each target against impact sources and exported bonds before starting the solver. Compound children need
a declaration on the bonded root. The stored `profile` contains the preset’s physical values.
Debris length is a half-length, width and thickness are relative to it, and launch scales event speed.
Smoke area is optical cross section per break, fall is settling speed at 1 g, and life is the density decay time.

`v.inspect()` reads intent, bake state and named outputs without simulation. Both inspection and bake
return `outputs` with kind, record name and Blender object name. Debris records can share playback objects.
A large record can also span several objects. Each PC2 file groups chips of one material with similar birth
and settling times. Blender holds their last pose after the file ends. Keep the entire debris folder beside the project.
Bake also reports counts in `modules`, timings and warnings. The rigid Blender bake reports `resumable=false`
and `take=null`. Read `peak_bytes` when available. For checkpointed takes use [plain Python](../docs/standalone.md#read-and-resume).
A failed bake publishes no partial result.

Catch `v.Error` and inspect `exc.report` for `ok`, `code`, `module`, `message`, `fix`, and optional
`path` and `estimate`. For example, `smoke.unknown_key` suggests a spelling and lists valid keys.
Use `v.help("debris")` or `physika help debris --json` for the schema.

**Smoke and fire (Preview)** require a Metal or Vulkan GPU. Fireballs can split or fade early. Attach a small rigid emitter at the wick or fuel surface.
A kinematic target can burn without breaking. The fuel outlet follows the piece origin. A large
solid can enclose the outlet and block it. Use several exposed emitters for a larger fire.
`v.fire(wick, material="wood", start=.5, duration=2, wind_x=1.5)` ignites half a second
into the take for two seconds. Zero duration sustains the feed. Wind uses world axes.
For long shots, pass `bounds=((-2, -2, 0), (2, 2, 7))` to `v.fire` to keep gas
inside a world-space box in metres. The lower corner is inclusive and the upper
corner exclusive. Gas can leave through all six faces. Bake with Physika uses
the Mantaflow domain box and closes the faces selected under Border Collisions.
Use `v.fire(log, material="campfire", ignition=650, swirl_size=.35, shredding=2)` to set
ignition in kelvin, eddy size in metres and flame breakup in m/s². Turbulence sets the
eddy velocity. Disturbance acts along smoke and flame edges, sharpening increases contrast in
cool smoke, and vorticity strengthens existing swirls. Zero disables each effect.
The steam preset represents visible condensed mist.
The area parameter in a fire profile gives fuel flow in m³/s per outlet at
amount 1 and unit concentration (1 kg/m³) at 293 K. Hot volatiles displace more volume at the same mass flow.
Premixed charges enter at ambient density. The profile burn rate describes still air.
Turbulence accelerates mixing of unpremixed fuel at the voxel scale. Fuel above
ignition retains its energy until it burns or leaves the domain. Below ignition,
unburned fuel decays with the profile lifetime. Inlet flow and
thermal expansion drive pressure in the gas. Pressure differences across exposed
surfaces push dynamic bodies on the next simulation tick. Obstacles shield surfaces,
and uneven pressure can break bonds. The solver does not model acoustic wave travel.
Bake writes density, temperature in kelvin and flame to each OpenVDB frame and installs
a Principled Volume material. Save the blend beside its volume folders for native playback.

For a structural hit, use `v.fire(outlets, material="explosion", blast_strength=16000, blast_speed=24)`.
Each active outlet launches one front at `start`. Strength scales the impulse per outlet.
Set it to zero to keep just the gas push. Speed controls the apparent travel time in
metres per second. The front samples shielding and surface orientation once at launch.
Exposed pieces receive the hit at the rigid boundary following arrival. Changing these
controls leaves fuel, heat and the fireball settings alone.

<!-- Generated by blender/physika/schema.py -->
### fire

`v.fire(log, material="wood", voxel=.025)`

Use rigid mesh origins as fuel outlets. Place the origin near an exposed surface.

One native OpenVDB sequence with density, temperature and flame per record.

Presets include wood, gasoline, explosion, campfire, torch, house_fire, candle. The default is wood. Voxel width is the first target’s longest dimension divided by 16, clamped to the voxel range.

| Preset | area (m³/s) | fall (m/s) | life (s) | speed (m/s) | burn (1/s) | heat (K) | cooling (s) | soot (1/m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wood | 0.004 | 0 | 4.0 | 0.5 | 5.0 | 2000.0 | 0.8 | 1.2 |
| gasoline | 0.012 | 0 | 6.0 | 1.0 | 10.0 | 2200.0 | 0.55 | 28.0 |
| explosion | 1.0 | 0 | 8.0 | 12.0 | 15.0 | 2300.0 | 0.4 | 3.0 |
| campfire | 0.007 | 0 | 5.0 | 0.65 | 5.0 | 1950.0 | 0.9 | 1.6 |
| torch | 0.003 | 0 | 2.0 | 1.6 | 8.0 | 2100.0 | 0.6 | 0.65 |
| house_fire | 0.04 | 0 | 10.0 | 1.0 | 4.0 | 2050.0 | 1.2 | 3.2 |
| candle | 3.5e-06 | 0 | 1.0 | 0.1 | 8.0 | 1750.0 | 0.3 | 0.02 |

| Override | Unit | Range | Defaults in preset order |
| --- | --- | --- | --- |
| swirl_size | m | 0.001–1000 | 0.35, 0.35, 0.35, 0.35, 0.12, 1.0, 0.04 |
| disturbance | m/s² | 0–100 | 0.8, 12.0, 0.8, 0.8, 8.0, 0.8, 0.1 |
| sharpening | 1/s | 0–100 | 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6 |
| vorticity | 1/s | 0–100 | 1.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0 |
| amount | multiplier | 0–100 | 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 |
| voxel | m | 0.005–1 | size, size, size, size, size, size, size |
| blast_strength | impulse scale per outlet | 0–1000000 | 0.0, 0.0, 16000.0, 0.0, 0.0, 0.0, 0.0 |
| blast_speed | m/s | 0.01–10000 | 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0 |
| premixed | mass fraction | 0–1 | 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0 |
| turbulence | m/s | 0–10 | 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.02 |
| ignition | K | 293–4000 | 650.0, 550.0, 650.0, 650.0, 650.0, 650.0, 650.0 |
| shredding | m/s² | 0–100 | 2.0, 16.0, 2.0, 2.0, 10.0, 2.0, 2.0 |
| start | s | 0–86400 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 |
| duration | s | 0–86400 | 0.0, 0.0, 0.12, 0.0, 0.0, 0.0, 0.0 |
| wind_x | m/s | -100–100 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 |
| wind_y | m/s | -100–100 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 |
| wind_z | m/s | -100–100 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 |

### debris

`v.debris(wall, material="wood", amount=2)`

Use a fractured source or rigid roots joined by enabled breakable Fixed constraints with a dynamic endpoint. Use the root for compound bodies.

Each chip has a persistent ID in the take. Blender plays the chips from per-material PC2 mesh caches.

Presets include concrete, wood, glass. First target’s fracture material, otherwise concrete.

| Preset | length (m) | width (ratio) | thickness (ratio) | count (chips) | launch (ratio) | restitution (ratio) | friction (ratio) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| concrete | 0.038 | 0.74 | 0.49 | 12 | 0.43 | 0.31 | 0.58 |
| wood | 0.068 | 0.16 | 0.09 | 8 | 0.55 | 0.24 | 0.52 |
| glass | 0.043 | 0.59 | 0.065 | 17 | 0.63 | 0.39 | 0.38 |

| Override | Unit | Range | Defaults in preset order |
| --- | --- | --- | --- |
| amount | multiplier | 0–100 | 1.0, 1.0, 1.0 |

### smoke

`v.smoke(wall, material="glass_dust", voxel=0.05)`

Use a fractured source or rigid roots joined by enabled breakable Fixed constraints with a dynamic endpoint. Use the root for compound bodies.

Without a usable Metal or Vulkan GPU, the bake skips smoke, dust and fire with a warning. Rigid bodies, fracture and debris still run. Each record produces a density grid for OpenVDB playback.

Presets include concrete_dust, wood_dust, glass_dust, debris_dust, demolition_dust, steam. The default is concrete_dust. Voxel width is the first target’s longest dimension divided by 20, clamped to the voxel range.

| Preset | area (m²) | fall (m/s) | life (s) |
| --- | --- | --- | --- |
| concrete_dust | 0.18 | 0.16 | 2.6 |
| wood_dust | 0.065 | 0.28 | 1.7 |
| glass_dust | 0.018 | 0.55 | 0.85 |
| debris_dust | 0.11 | 0.24 | 2.0 |
| demolition_dust | 0.3 | 0.22 | 6.0 |
| steam | 0.08 | 0.0 | 0.65 |

| Override | Unit | Range | Defaults in preset order |
| --- | --- | --- | --- |
| swirl_size | m | 0.001–1000 | 0.35, 0.35, 0.35, 0.35, 0.35, 0.15 |
| disturbance | m/s² | 0–100 | 0.8, 0.8, 0.8, 0.8, 0.8, 0.8 |
| sharpening | 1/s | 0–100 | 0.6, 0.6, 0.6, 0.6, 0.6, 0.0 |
| vorticity | 1/s | 0–100 | 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 |
| amount | multiplier | 0–100 | 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 |
| voxel | m | 0.01–1 | size, size, size, size, size, size |
| turbulence | m/s | 0–10 | 0.68, 0.68, 0.68, 0.68, 0.68, 0.1 |

### liquid

`v.liquid(pool, material="water", voxel=0.05)`

One stationary axis-aligned box without a rigid body. Set inflow=1 and a nonzero velocity for a continuous inlet.

Native animated meshes from the world bake. Liquid pressure and viscous shear act on dynamic rigid bodies, whose motion displaces the liquid.

Presets include water, honey, mud. Water, with 24 voxels along the longest dimension.

| Preset | density (kg/m³) | viscosity (m²/s) |
| --- | --- | --- |
| water | 1000 | 1e-06 |
| honey | 1420 | 0.007 |
| mud | 1650 | 0.025 |

| Override | Unit | Range | Defaults in preset order |
| --- | --- | --- | --- |
| voxel | m | 0.01–1 | size, size, size |
| inflow | 0 or 1 | 0–1 | 0, 0, 0 |
| vx | m/s | -100–100 | 0, 0, 0 |
| vy | m/s | -100–100 | 0, 0, 0 |
| vz | m/s | -100–100 | 0, 0, 0 |

### cloth

`v.cloth(banner, material="cotton", pins="Hem", wind_x=5)`

One triangle or polygon mesh. Pins follow a named vertex group.

Bake cloth records to native PC2 Mesh Caches beside the saved blend.

Presets include cotton, silk, denim, leather, rubber_sheet, sail. Cotton unless specified.

| Preset | density (kg/m²) | stretch (m/N) | bend (1/(N·m)) | friction (ratio) | shell (m) |
| --- | --- | --- | --- | --- | --- |
| cotton | 0.18 | 8e-05 | 0.08 | 0.45 | 0.006 |
| silk | 0.065 | 0.00015 | 0.3 | 0.22 | 0.004 |
| denim | 0.42 | 3e-05 | 0.012 | 0.55 | 0.008 |
| leather | 0.8 | 6e-05 | 0.004 | 0.62 | 0.009 |
| rubber_sheet | 1.1 | 0.003 | 0.05 | 0.85 | 0.006 |
| sail | 0.25 | 1.2e-05 | 0.02 | 0.3 | 0.006 |

| Override | Unit | Range | Defaults in preset order |
| --- | --- | --- | --- |
| pins | vertex group | name | unpinned |
| wind_x | m/s | -100–100 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 |
| wind_y | m/s | -100–100 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 |
| wind_z | m/s | -100–100 | 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 |


### Chip playback

Amount multiplies chip count.
Breakable Fixed bonds emit chips at rupture and mark fragments for hard impacts.
New fractures remember their material. Wood produces splinters and glass produces thin shards.
Concrete and untagged fragments, including hand-built brickwork, produce crushed aggregate.

Chips inherit motion, tumble under scene gravity and bounce off rigid collision shapes.
After each rigid tick, debris sweeps each point along the recorded substeps. Increase substeps for fast rotation.
Chip edges can overlap surfaces.
Chips do not push bodies or each other. Settled chips on static surfaces stay put.
Blender streams native Mesh Cache files into Geometry Nodes instances. Each chip keeps
the same instance as it moves and settles. Blender interpolates position and rotation
between frames for motion blur. Playback and rendering work without Physika.

Keep the `physika_debris_*/` folder beside the output .blend. Each material has one
PC2 file using 24 bytes per emitted chip per frame from that material’s first emission
to the end, including slots for future and resting chips. For example, one million
chips over 200 frames use 4.8 GB. Allow space for both the temporary engine output and
the PC2 files during baking. The engine supports up to 4,194,304 moving chips at once.
Clear and rebake leave published caches on disk so older saves and backups still play.
Use Remap Relative on Save As and archive referenced folders with the project.

### Volume playback

For existing gas and liquid domains, see the [Mantaflow support table](../docs/bake-with-physika.md#mantaflow-support-table).
Use **Bake with Physika** on the domain to write a separate playback sequence.
The translation report lists force fields, guide sources and any blockers.
For new emitters, GPU requirements and exposure see [Smoke and fire](../docs/smoke-fire.md).

`v.smoke(wall)` uses `concrete_dust`. Change the material for wood, glass or mixed debris.
Breaks and impacts feed a sparse smoke grid. `amount` scales emitted optical area,
`turbulence` controls air motion and `voxel` sets the cell width in metres. Smaller cells
resolve thinner walls and increase bake time, memory and disk use. Each record produces
a separate Volume sequence. Native grids support up to 58,254 active tiles. GPU buffer
limits can reduce that ceiling to 32,768 or 16,384. Imported flows use extra sampling
buffers and support at most 16,384 tiles. Available memory can lower these limits.
If a plume runs out of tiles, increase `voxel`.

Saved declarations from 0.1 and 0.2 use smoke on rebake. Re-export density-only engine
inputs with the current writer. Old checkpoints cannot be resumed with a new engine.

Each bake writes a new `physika_dust_*/` folder beside the output. Clear and rebake leave completed
sequences on disk, even after a failed save. Save As with Remap Relative keeps referencing the original files.
Archive the referenced folders with the .blend. Delete a folder only when no project or backup needs it.

## Coverage

- One Blender unit equals one metre regardless of display scale. Active and passive bodies support parents,
  world-axis location and rotation locks, collision collections, custom sleep thresholds and start deactivated. Keyframe Animated for release, throws
  or recapture. Turning off Dynamic holds the simulated pose.
- All eight joint types support their limits, motors, springs and breaking. Keys, drivers and NLA sample
  mass, friction, bounce, damping, body modes, joint settings, gravity, speed, substeps and iterations.
  Anchors and compound offsets stay fixed. Incomplete and out-of-scene constraints are skipped.
- Boxes, spheres, local-Z capsules and cylinders use evaluated bounds. Round shapes stay round under
  nonuniform scale. Hulls and meshes honor Base, Deform and Final at the start frame. Active Mesh uses convex
  pieces from a closed, consistently wound solid. Open or non-manifold surfaces keep their triangles
  and use vertex-based inertia. Convex Hull and cones
  use a single hull. Passive meshes can move and are two-sided. Flat static boxes use finite rectangles.
  Blender reuses the decomposition during the session until geometry or scale changes.
  Gaps below about 1% of the longest dimension may close. Active meshes use discrete contacts.
  Increase substeps for thin links or fast motion. Static passive colliders accept negative scale.
  Passive Mesh Deforming updates the original triangles with Deform vertices
  when vertex counts match. Hulls retain their initial vertices. Flat hulls,
  segments and points keep their collision geometry.
- Object constraints set the starting pose and Animated transforms. The native
  cache supplies subsequent dynamic position and rotation. Collision scale follows
  evaluated scale, interpolating over substeps while Animated.
- Boxes without a margin keep sharper corners and sink less into floors. Dense box piles can take about 20% longer to bake.
- Collision margins add outer shells after scale. Allow room for both. Static mesh margins cost memory per triangle.
  Continuous sweeps cover translation. Compounds with zero-radius leaves use discrete contacts.
  Static thin-surface recovery preserves spin and tangential speed but cannot reconstruct a bounce.
  Increase substeps for rotation, moving colliders and compressed stacks.
- Force fields use the world collection and weights at each dynamic centre of mass. Field owners ignore fields.
  Object and particle fields sample settings per frame. Surface queries use the closest triangle or edge.
  Guide applies rigid force only. Boid has no rigid effect. Charge and Lennard-Jones contribute flow only
  because rigid bodies lack defined particle charge and radius.
- Texture and Fluid Flow sample current positions each substep. Bake gas first. For Smoke Density use
  OpenVDB data caches for base density under Noise and enable Resumable before baking fire to retain fuel.
  Other caches expose only Blender’s display density.
- Unsupported setups include active deforming triangle meshes, rescaling compounds,
  singular round primitives, dynamic bodies shared between scenes and time remapping.

## Differences from Blender's built-in simulation

- Meshes contact the true surface without Blender’s implicit 4 cm margin unless you set a custom margin.
- Blender stores a breaking impulse in N·s per Bullet substep. At cut time Physika writes
  `strength × material stress (Pa) × bonded area (m²) × step seconds`, where step seconds is
  `time_scale × fps_base / (fps × substeps_per_frame)`. A paused clock uses unit time scale for authoring.
  New precuts store that duration on each bond as `physika_bond_step`. Physika uses it to recover
  newtons on export, so leave Breaking Threshold unchanged when changing the clock. Editing the threshold
  still changes bond strength proportionally.
  Blender joints and older cuts without this property use the evaluated step duration. To preserve their
  strength after a clock change, multiply their thresholds by new duration / old duration.
  For cuts made at the old 240 Hz reference, multiply by 240 × new step seconds.
  Bullet and Physika distribute loads differently, so individual breaks can differ.

Motor Max Impulse applies per substep. Jolt springs have numerical damping
and swing-twist limits can differ from Euler limits. Split impulse and per-joint iteration overrides are ignored.
Solver iterations set velocity iterations, with at least 20 for thin-body islands. Moving hulls request six
position iterations. Bounce starts at 1 m/s. Speed limits are 1e9 m/s and 1e9 rad/s.
Like Blender, very heavy bodies resting on much lighter ones sink: about 2 cm at 1,000:1 and 16 cm at 10,000:1
for 0.9 m cubes. Keep resting mass ratios under about 1,000:1.

## Test the installed zip

Use a fresh profile because the POSIX test changes executable permissions. From the repository root run

```sh
export BLENDER_USER_RESOURCES="$(mktemp -d)"
"$BLENDER" --command extension install-file -r user_default -e "$PWD"/dist/physika-*.zip
"$BLENDER" -b --python-exit-code 1 --python blender/test_headless.py
```

In PowerShell set `$env:BLENDER_USER_RESOURCES = Join-Path $env:TEMP ([guid]::NewGuid().ToString())`
and invoke the same commands with `& $env:BLENDER`.

## Send a rigid bake to Godot 4

After baking, select the rigid mesh objects, including any animated drivers. Export
glTF 2.0 as GLB with Selected Objects and +Y Up. In Animation choose **Scene**,
disable **Split Animation by Object**, enable **Set All glTF Animation Starting at 0**, sample every frame and
turn off animation size optimization. This keeps the baked motion in one clip
starting at time zero. In Godot use the scene frame rate for animation import
and play the clip named after your Blender scene (usually `Scene`).

The equivalent Blender 5.2 Python settings are

```python
import bpy
bpy.ops.export_scene.gltf(
    filepath=bpy.path.abspath("//shot.glb"), use_selection=True,
    export_animation_mode="SCENE", export_anim_scene_split_object=False,
    export_anim_slide_to_zero=True, export_frame_range=True,
    export_force_sampling=True, export_frame_step=1,
    export_optimize_animation_size=False,
)
```

This samples object transforms. Debris driven by PC2 and Geometry Nodes and
cache-deformed shards don't have individual object transform tracks. Use a
[standalone bake and GLB export](../python/README.md#export-gltf-for-godot)
for animated chips. glTF does not carry smoke or fire volumes.

On the full tower, Blender 5.2.1 on Linux can crash on shutdown after completing
export. Check the output separately before using it.
