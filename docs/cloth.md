# Cloth in Blender

## Bake an existing Blender Cloth modifier

Save the project. In Object Mode select the cloth mesh, open **Physics
Properties → Cloth** and click **Bake with Physika**. The bake uses
the Cloth point cache's start and end frames. Save the blend again
to keep the playback mesh.

Blender Cloth **Mass** is kg per vertex. Subdividing at fixed Mass makes
cloth heavier in both solvers. Set Mass to **kg/m² × rest area in m² ÷
vertex count**. For a 1.5 × 0.9 m flag at 0.15 kg/m² with 589 vertices,
enter 0.000344 kg. The translation report warns below 0.01 or above
2 kg/m² and preserves your setting.

With the extension installed, the CLI writes a separate blend by default.

```sh
physika bake curtain.blend --cloth "Curtain" -o curtain-baked.blend --json
```

The object name is exact. Keep the generated `physika_cloth_…` directory
beside the output. It contains `cloth.pc2` and `translation.json`. The CLI
returns both paths. The report records each setting's value, section and
translation target. A status of `read` means sampled. Check `blockers` for
unsupported properties and remedies. Rejected settings leave the current
playback in place.

The original object is hidden for playback. Its Cloth modifier, settings and
native bake stay on it. The new mesh shares the original mesh data and keeps
modifiers after Cloth, such as Subdivision Surface. Use **Clear** to restore
the source before editing it. Older PC2 files remain on disk for saved copies.

### Pressure support table

For a pillow, leave a gap between the panels so the closed shell encloses
a nonzero volume, even when using Custom Volume. Weld the seams,
recalculate normals and enable **Pressure** on the Cloth modifier.
Start with Custom Volume off. Increase the uniform pressure to inflate
the shell beyond its rest volume.

| Blender setting | Support | Effect |
|---|---|---|
| Pressure (`use_pressure`) | Mapped | Each closed, consistently wound shell forms a separate chamber. Loose sewing edges cannot seal holes. |
| `uniform_pressure_force` | Mapped | Adds a uniform offset to the volume correction. |
| Custom Volume (`use_pressure_volume`, `target_volume`) | Mapped | Replaces each shell’s rest volume with the same reference in m³. At or below 1 cm³, volume feedback stops. Fluid Density still applies. |
| Pressure Scale (`pressure_factor`) | Mapped | Scales both terms in kPa. At zero, only Fluid Density can still exert pressure. |
| Fluid Density (`fluid_density`) | Mapped | Positive values add the weight of the contents. Negative values model external buoyancy. |
| Pressure vertex group | Unsupported | Clear the group to apply pressure across the entire shell. |
| Internal springs | Unsupported | Disable internal springs before baking. |

For constant pressure on an open sheet, enable Custom Volume, set its
target to zero and leave Fluid Density at zero. The load follows the
face normals. Volume feedback and fluid contents need a closed shell.

Older Physika bakes could treat the uniform offset as Pa even at zero
scale. Rebaking now follows Blender. To apply 4 Pa without feedback,
use a uniform offset of 4 and Pressure Scale of 0.001 kPa with the
constant-pressure setup above.

The target is a reference volume. The final shape also depends on stretch,
bending and external loads. The standalone Python `pressure` argument
applies a constant normal load in Pa.

For a visible inflation test, start with a 0.65 m radius icosphere
(4 subdivisions), the Rubber preset and gravity off. Set Tension and
Compression to 0.06 and Bending to 0.001. Enable Pressure and Custom Volume,
set the volume to 1.5 m³, uniform pressure to zero and Pressure Scale to
20 kPa. Leave Fluid Density at zero. Expect the volume to rise from
1.14 to about 1.38 m³ in Physika. Pressure falls as the shell expands.
The same sliders give different stretch in Blender because its spring
stiffness depends on the average edge length.

### How the importer chooses a device

Small imports run the cloth kernels on CPU with up to eight workers. This
avoids GPU startup and the wait for each frame’s positions and velocities.
The limit is 2,048 vertices and 4,096 triangles in total, including Blender
Collision surfaces. Uniform Wind, gravity, pins, self-contact and moving
colliders work on this path. Larger imports and scenes with active analytic
fields such as Force or Vortex require Metal or Vulkan. The importer selects
the device automatically. Both builds use the same Slang equations. Floating
point differences can change individual folds.

Quality Steps sets the minimum number of swept collision intervals per
frame. Physika increases this for fast boundary motion, stiff cloth and
fast folds. Travel predicted from the last frame limits how many elastic
steps are combined in a sweep.
Each sweep joins its start and end positions with a straight segment.
Up to five material steps resolve stretch, bending and forces inside it.
Pressure can subdivide those steps further to follow the changing surface.
During those steps a vertex can keep its last mesh contact until it
separates or slides out of the contact region. For fast motion against
a mesh, the cloth thickness also limits how many steps share a contact.
Each frame starts with a fresh collision search.
If a fold changes direction quickly near a collider, raise Quality Steps
to shorten the sweep. Scripted cloth keeps its own step schedule.

### What carries over

- Pins follow the evaluated mesh before Cloth, including parent, Armature,
  Hook, Lattice, Cast, Displace and Simple Deform animation. Unit weights
  follow the target exactly. Partial weights use a spring scaled by pin
  stiffness. Keep the vertex order and topology fixed.
- Blender Collision meshes are sampled every frame, including deformation.
  The collision collection filters them. Object clearance combines cloth
  distance and collider outer thickness. Self-contact has its own switch,
  distance and friction. At a mesh rim, each corner moves only as far as
  the contact plane requires. Friction opposes sliding over the swept
  interval, including contacts between edges. Begin with separated surfaces.
- The import clock follows Blender Cloth free fall. One frame advances
  Time Scale divided by √1000 seconds, independent of render fps. Air
  viscosity damps velocity in all directions. The scripted API below
  continues to use the scene clock.
- Mass applies equally to each vertex, including the hem. Tension and
  compression set the structural edge stiffness. On quads, shear acts on
  both diagonals. Triangles and triangulated n-gons have structural edges
  only. Bend acts across shared structural edges.
  Stiffness groups interpolate toward the corresponding maximum. Damping
  controls relative velocity smoothing independently of air viscosity.
- Gravity and uniform Wind use the scene and field weights. For Wind use
  zero noise and falloff, both directions and no distance limits. Force,
  Vortex, Magnetic, Harmonic, Drag and Turbulence use point, line or plane
  shapes. Their transforms and strengths are sampled every frame. Turn
  off absorption.
- Shrink changes stretch and bend rest lengths gradually from the initial
  mesh. The ramp starts and ends at zero speed and takes the square root
  of the absolute fractional length change in simulation seconds (0.4 s
  for 16%). Full pins keep their prescribed positions throughout.
- Sewing gradually reduces the rest length of loose edges to zero.
  Max Sewing Force limits each stitch in newtons. Zero means unlimited.
  A low limit or high fabric tension can leave a seam open. With
  self-collision enabled, faces linked by a stitch retain a thin contact
  barrier (at most 0.1 mm). Nearby faces on the partner panel limit
  clearance to the space available at the stitch. Separate panels keep
  their usual clearance.
- On a pressurized quad mesh, both diagonals contribute equally to the
  load. The solver samples bending at both ends of a shared edge and
  uses the harmonic mean of the panel widths. This keeps a wide panel
  from making a narrow seam too flexible.

These are approximations. Check a short range before committing to a long
bake. Internal springs, pressure vertex groups, collision exclusion
groups, animated material settings, cloth shape keys, dynamic rest meshes,
external caches and other force fields require changes to the setup.
Use one mesh per import. For mutually interacting sheets use the scripted
batch below.

### Comparing mesh resolutions

Keep the total mass fixed when subdividing a Blender Cloth mesh. For
example, doubling the number of vertices requires halving Mass. Keep
the physical dimensions, pin locations and Time Scale fixed as well.
Air viscosity uses the time to fall a distance proportional to the
square root of the cloth area.

Structural edges represent strips of material. An edge of rest length
L representing area A has spring compliance equal to the membrane
compliance times L²/A. At Blender's default tension and compression
settings the membrane compliance is 4 × 10⁻⁷ m/N. The solver limits
extension when it projects each strip. Other constraints and contacts
can still stretch the strip later in the step.

Shared edges resist changes in curvature. The importer maps bending
stiffness to plate rigidity using a curve fitted to projected drape
area on a circular support. The fit covers cotton, denim and silk and
is approximate. Changing the mass also changes the drape.

## Script a cloth setup

Use a Metal or Vulkan GPU. Create a grid with a vertex group named Hem along
one edge. Select the grid in Object Mode and save a working copy as
`cloth.blend`. Paste the script into Blender's Python console or save it as
`cloth.py` and run `blender -b --disable-autoexec cloth.blend --python-exit-code 1 -P cloth.py`.
The last line saves the bake to that copy.

```python
import bpy, physika as v
banner = bpy.context.object
v.cloth(banner, material="cotton", pins="Hem", wind_x=6, wind_y=4)
v.help("cloth")
v.bake()
bpy.ops.wm.save_mainfile()
```

Omit `pins` for a free sheet. Positive weights
fix vertices to the object's animated transform. The solver reads the base mesh
in vertex order and triangulates polygons using Blender's loop triangles.
Use metres, Z up and 9.81 m/s² gravity. Wind components are world metres per second.

Choose `cotton`, `silk`, `denim`, `leather`, `rubber_sheet` or `sail`.
The material table in `v.help("cloth")` gives the areal mass, membrane
compliance, inverse plate rigidity, friction and contact offset.
These are initial estimates.
Physika stores the declaration on the scene. Disable any Blender Cloth
modifier to avoid applying a second simulation to the cached positions.

Call `v.cloth` once per mesh before `v.bake()`. Each sheet has its own
material, pin group and wind. All sheets collide in one solve. Use a distinct
object per record and scene. The bake report lists one file per sheet under
`caches`, in declaration order. `cache` gives the first path.

## Plan a large bake

Test a short range that includes the first fold or impact. Dense folds
and self-contact can cost more than the same sheet hanging flat. Test at final density before planning the full bake. Start with a coarser mesh to check
the pins and collider paths before increasing vertex count.

Give other objects rigid body box, sphere or mesh shapes. The bake samples
rigid transforms on the scene clock, so arrange their motion first. Cloth
cannot push the objects back. Use centered primitives, constant scale and
fixed topology. Mesh colliders use the original mesh. Open meshes act as
two-sided shells. Keep the starting surfaces apart. Prescribed pins can force
an intersection. The solver sweeps cloth edges and triangles against one
another and against box and mesh faces. Spheres use their moving centers and radii.
Large collision meshes increase the cost per cloth triangle.

Bake cloth separately from fire, smoke and debris. The cloth executable runs the
shared world's checkpointed cloth module with prescribed motion. After an
interruption, run `v.bake()` again with the same inputs, build and GPU.
Every 24 frames the solver saves a checkpoint alongside the positions in a
hidden `.physika-cloth-…` directory beside the project. A successful bake
cleans up its restart files. If an interrupted shot changes, the new inputs
use a different directory. You can remove the obsolete directory when idle.

## Play back and export

For game playback, [sample the baked cloth for VAT](../python/README.md#vertex-animation-textures-for-game-engines).

Save after baking. Keep the sibling `.pc2` file with the project. Blender's
Mesh Cache modifier reads it without Physika. When moving a project, update
the modifier's file path or make paths relative before saving. Rebake after
changing the frame range, rest mesh, pin group, material or collider motion.
Each bake writes a new file. Clear removes the cloth modifier and preserves the
PC2 for other saved projects. Existing rigid and fire playback stays attached. Clear again to remove it.
