# Physika 0.2.0

[Install](../README.md#install) · [CLI](../python/README.md) · [Agent API](../skills/physika/SKILL.md) · [Engine format](../engine/README.md)

Blender 4.5+. Extension GPL-3.0-or-later. Engine MIT OR Apache-2.0 with Jolt 5.7.0 (MIT) and Manifold 3.5.5 (Apache-2.0).

## Build from source

Most users [install from PyPI](../README.md#install). To build the extension yourself, use Python 3.10+ (install `tomli==2.2.1` on 3.10), CMake, Ninja and C++17. Set `BLENDER` if Blender is outside Applications on macOS or off PATH elsewhere.
On Windows use an x64 Visual Studio developer shell. Run `python3 blender/build.py` from the repository root.
It fetches dependencies and packages the host engine in `dist/physika-0.2.0.zip`.
Select the ZIP in Preferences → Add-ons → menu → Install from Disk and enable Physika.

## Use

Save the scene. In Object Mode, enable the rigid body world, free any bake, set the cache range and choose
Scene Properties → Physika → **Bake**. Esc cancels simulation. Export and import run synchronously.
Save again to embed the native cache. The world and authored actions stay intact.

Allow write access to `blendcache_<name>/` beside the input even with a separate CLI destination.
Temporary frames use about 28 bytes per world slot per frame plus engine output. Keep Windows paths short.
Link or append the whole scene for playback. Read `matrix_world` after `scene.frame_set(f)`.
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
density. Exteriors retain materials and UVs. Cuts use the active material without UV unwrap. Convex collision
hulls can bridge gaps. Disconnected cells and unmatched detailed cut boundaries are rejected. Large cuts run synchronously.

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
to inspect detail. Keep the node group shared across the cut so opposite faces agree.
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
v.smoke(slab, material="concrete_dust", voxel=0.06)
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

Each call to `v.debris` or `v.smoke` takes a mesh or iterable of meshes, optional name, material and
keyword overrides. Calls store expanded JSON on the scene. The first mesh supplies the default name.
Source keys survive renames. An omitted name stays bound to the first source. If another record already
uses that name, the new record gets a suffix such as `.001`. An explicit kind and name replaces its entire record. For another plume
give a different name. `v.remove("smoke", "Wall")` deletes one declaration. Clear keeps declarations.
At bake each event contributes once per matching record, including when both endpoints are targets.
Use a fractured source or the rigid meshes joined by breakable Fixed constraints.
Bake checks each target against impact sources and exported bonds before starting the solver. Compound children need
a declaration on the bonded root. The stored `profile` contains the preset’s physical values.
Debris length is a half-length, width and thickness are relative to it, and launch scales event speed.
Smoke area is optical cross section per break, fall is settling speed at 1 g, and life is the density decay time.

`v.inspect()` reads intent, bake state and named outputs without simulation. Both inspection and bake
return `outputs` with kind, record name and Blender object name. Debris records can share playback objects.
Bake also reports counts in `modules`, timings and warnings. The Blender bake returns
`resumable=false`, `take=null` and the engine’s `peak_bytes` when available.
Use [standalone Python](../docs/standalone.md#read-and-resume) to resume a checkpoint.
A failed bake publishes no partial result.

Catch `v.Error` and inspect `exc.report` for `ok`, `code`, `module`, `message`, `fix`, and optional
`path` and `estimate`. For example, `smoke.unknown_key` suggests a spelling and lists valid keys.
Use `v.help("debris")` or `physika help debris --json` for the schema.

<!-- Generated by blender/physika/schema.py -->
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

CPU dust emits at breaks and impacts. Each record produces a density grid for OpenVDB playback.

Presets include concrete_dust, wood_dust, glass_dust. concrete_dust. Voxel width is the first target’s longest dimension divided by 20, clamped to the voxel range.

| Preset | area (m²) | fall (m/s) | life (s) |
| --- | --- | --- | --- |
| concrete_dust | 0.18 | 0.16 | 2.6 |
| wood_dust | 0.065 | 0.28 | 1.7 |
| glass_dust | 0.018 | 0.55 | 0.85 |

| Override | Unit | Range | Defaults in preset order |
| --- | --- | --- | --- |
| amount | multiplier | 0–100 | 1.0, 1.0, 1.0 |
| voxel | m | 0.01–1 | size, size, size |
| turbulence | m/s | 0–10 | 0.68, 0.68, 0.68 |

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

Smoke uses the CPU dust solver. Amount multiplies optical density and turbulence scales air speed.
Each record produces a separate native Volume sequence. Bake refuses more than 1,048,576 live particles
per plume (`smoke.particles`) or a combined cloud and estimated volume budget above 512 MiB
(`smoke.memory`). The error names the record that crossed the limit.

Breakable Fixed bonds mark fragments even after rupture. Breaks, impacts and sliding emit dust.
Particles slide and settle against rigid collision shapes, including animated bodies and moving fragments.
Fast rotation between frames can miss contacts. Density extends up to two voxels around particles, so use
finer voxels for thin walls. Increase voxel width or shorten the bake to fit free space and the 16 GiB budget.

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
- Joint breaking uses a 240 Hz reference impulse so the threshold stays independent of substep count.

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
"$BLENDER" --command extension install-file -r user_default -e "$PWD/dist/physika-0.2.0.zip"
"$BLENDER" -b --python-exit-code 1 --python blender/test_headless.py
```

In PowerShell set `$env:BLENDER_USER_RESOURCES = Join-Path $env:TEMP ([guid]::NewGuid().ToString())`
and invoke the same commands with `& $env:BLENDER`.
