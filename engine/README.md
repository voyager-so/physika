# Physika engine

Build with CMake from this directory. The executable takes
`physika_engine SCENE OUTPUT [--threads N]`. Use the same scene version
in the exporter and executable. Build and run the `test_capi` target to check the C API.
The black-box engine tests in `tests/check_engine.py` run as part of
[the add-on test](../blender/README.md#test-the-installed-zip).

The following wire format and streams are private to one engine build and may change.
Use the [agent API](../skills/physika/SKILL.md) and [CLI](../python/README.md) for scripts.

## Scene version 1

UTF-8 text, one whitespace-delimited record per line. Blank lines are ignored.
IDs are single tokens, unique within each kind. Numbers are decimal with a dot
for the fractional part. Flags are 0 or 1. Use right-handed Z-up coordinates,
metres, seconds, kilograms and radians. A transform is world translation XYZ,
unit quaternion XYZW and positive scale XYZ, in that order. Blender exports
one unit as one metre regardless of display scale. It folds box scale
into the half extents. Direct clients may supply scale.

Start with these two records, then declare bodies before referring to them.

```
physika 1
world gx gy gz fps substeps iterations time_scale first last split
```

Gravity is acceleration. The frame range is inclusive. One substep lasts
`time_scale / fps / substeps` seconds. The split impulse flag is reserved.

```
body id type mode enabled shape mass friction restitution linear_damping angular_damping sleep start_asleep use_margin margin mask linear_sleep angular_sleep transform geometry
locks body_id mask
child id shape margin transform geometry
track id count samples
follow id simulated_ancestor_id relative_samples
constraint id type body_a body_b enabled suppress_collision breakable threshold transform parameters
dust material voxel amount turbulence [body_id ...]
chips material amount body_id ...
debris amount
chip_material body_id WOOD|GLASS
environment frame gx gy gz time_scale
field frame index owner type [shape falloff side inverse_square global fps weight strength damping flow size origin axis distance radial extras]
stepping frame substeps iterations
material frame body_id mass friction restitution linear_damping angular_damping
resize frame body_id sx sy sz
deform frame body_id triangle_vertices
joint_sample frame constraint_id enabled suppress_collision breakable threshold parameters
```

* A body is ACTIVE (enabled must be 1) or PASSIVE (enabled is reserved). Damping is the fraction lost per second.
  The mask has 20 collision bits. Sleep thresholds are linear and angular speeds.
  Mode 0 has no track. Mode 1 is kinematic. Mode 2 switches between kinematic
  and dynamic and requires ACTIVE. Modes 1 and 2 require one track with one
  transform per frame, starting at the initial pose. In mode 2 each transform
  is followed by 0 for dynamic, 1 for kinematic or 2 for a frozen pose. Track scale stays constant.
  For an Animated child of a simulated ancestor, follow gives one transform
  per frame relative to that ancestor's unscaled rigid frame. The solver
  composes it with the live ancestor pose during Animated intervals.
  Write follow after track. For passive followers each relative transform
  is followed by 1 for Animated or 2 to hold the last world pose.
* A resize sample replaces the collision scale on a non-compound body.
  Animated bodies interpolate it over substeps. Other bodies change at frame
  boundaries. Hulls and meshes allow zero components. A deform sample
  replaces the local triangles of a passive MESH, keeping the triangle count.
  Material friction is nonnegative. Contact friction is the product capped at 10.
* Geometry is local, before scale. BOX takes three half extents, SPHERE a
  radius, CAPSULE and CYLINDER a radius and total half height along Z.
  CONVEX_HULL takes a vertex count and XYZ triples. MESH takes triangle
  triples of XYZ vertices to end of line. Passive and always-Animated meshes are two-sided.
  For open active surfaces the triangles remain distinct convex leaves with
  equal point masses. Blender supplies optional `moments x2 y2 z2` before the
  triangles, the mean squared local coordinates of the original vertices.
  Without this record each triangle corner counts as a vertex.
  Separate closed solids may touch at corners but must have disjoint interiors.
  For closed, consistently wound solids the solver integrates
  uniform-density mass properties from the scaled triangles and scales them
  to the requested mass. Collision uses a compound of approximate convex
  pieces. The split criterion samples surface recesses at 1% of the longest
  bounding-box dimension. Smaller gaps and thin walls can be lost. Active
  mesh compounds use discrete contacts, so allow enough substeps for the
  fastest part to travel less than the wall thickness per step.
  EMPTY is a collision-free passive anchor. COMPOUND has no inline geometry.
  Its child records reference the parent ID and give leaf shapes relative to
  the unscaled parent frame, with inherited scale folded into the leaves.
* FIXED and POINT take no parameters. MOTOR takes two triples of enabled,
  target velocity and maximum impulse, linear then angular. HINGE, SLIDER,
  PISTON, GENERIC and GENERIC_SPRING take six groups of lower limit, upper
  limit, stiffness and damping, linear XYZ then angular XYZ. Lower greater
  than upper means free. Breaking threshold is an impulse at 240 Hz.

* A field index is a nonnegative integer. Each sample replaces the previous
  one. The owner is a body ID or `-`. Bodies carrying fields ignore all fields.
  Type NONE disables the field and ends the line. The other types are FORCE,
  WIND, VORTEX, MAGNET, HARMONIC, CHARGE, LENNARDJ, TURBULENCE, DRAG,
  GUIDE, TEXTURE and FLUID_FLOW. Supply the host's integer render FPS for velocity
  conversion, the combined world and type weight, and base strength and damping.
  Size is the rest length for HARMONIC.
* Origin and unit axis are world XYZ triples. Use POINT, LINE, PLANE
  or one of the geometry shapes below. Falloff is SPHERE, TUBE or CONE. Side is -1 for
  negative Z, 0 for both, 1 for positive Z. Distance and radial each take a
  minimum, maximum (-1 for unlimited) and power. Cone angles use degrees.
  The global flag selects world coordinates for turbulence and in-plane
  force for texture. TURBULENCE appends 256 permutation bytes as decimal
  integers. Geometry shapes append a vector count and world XYZ triples.
  POINTS, PARTICLE_POINT, PARTICLE_LINE and PARTICLE_PLANE alternate positions
  and normals. SURFACE and CURVE
  take triangles, EDGES and CURVE_EDGES take endpoint pairs. Curve shapes
  measure falloff relative to the closest source.
  Append `noise amplitude seed` to physical fields with noise, or `project`
  to 2D textures evaluated in world space.
* TEXTURE and FLUID_FLOW require a host sampler. The executable writes a
  flushed `SAMPLE frame index x y z ...` line with the contributing sample
  positions in body and source order. Projected textures use the local
  surface normal. Reply on stdin with four floats per sample in order,
  texture force and 1 or fluid velocity and influence, before strength and
  falloff. The request names the destination frame. Blender samples the
  preceding fluid grid.
  Physical fields run entirely in the engine.

Changes use absolute destination frames after the start frame and persist until
changed. Joint samples retain the initial local anchors. A broken joint remains
broken. An environment sample with zero time scale pauses integration.

For example, a falling box over three frames uses this complete scene.

```
physika 1
world 0 0 -9.81 24 10 10 1 1 3 0
body box ACTIVE 0 1 BOX 1 .5 0 0 0 0 0 0 0 1 .4 .5 0 0 2 0 0 0 1 1 1 1 .5 .5 .5
```

Optional `locks` records follow the corresponding simulated body. Bits 0–2
lock object-origin translation along world XYZ and bits 3–5 lock rotation
about XYZ. Each release from animation establishes a new reference pose.

## Simulation and results

World captures the initial frame and every completed frame in order. Each callback
borrows scene indices and poses for that call. The transform stream contains
two little-endian int32 counts (frames, bodies) then seven float32 values
(XYZ, XYZW) per pose, frame first. Membership stays fixed in declaration
order for ACTIVE bodies in modes 0 and 2.

## Debris output

Each `chips` record names a material (CONCRETE, WOOD or GLASS), a count multiplier and
one or more previously declared bodies. A `dust` record can end with the same body list.
An event matches once per record if either fragment belongs to that list. Without a list,
dust receives all events. Use either scoped `chips` records or global `debris`.

Optional `debris` (count multiplier 0–100) uses the same new output directory as dust.
A `chip_material` record follows its body declaration. Untagged fragments use concrete.
The directory contains rigid `motion`, `tiles` (empty without dust) and, when chips
emit, `chips`. Each chip sample is twelve little-endian float32 values in order.
Position XYZ in metres, Euler XYZ in radians, half-size XYZ in metres, first and last
frame inclusive, material index (0 concrete, 1 wood, 2 glass). A stationary sample
can span multiple frames. At most 2^20 chips can be live. Each saved sample
uses 48 bytes on disk.

## Dust output

One or more `dust` records make the output path a fresh directory
containing `motion` and `tiles`. The latter is the density stream. Use
CONCRETE, WOOD or GLASS, voxel width in metres (0.01–1), optical density
multiplier (0–100) and turbulent speed scale in m/s (0–10). Each frame contains one grid per record in declaration order. Each grid
starts with a little-endian uint64 tile count, then that many int32 XYZ
origins in voxel coordinates, each immediately followed by its 8×8×8
float32 densities in inverse metres, Z fastest. The origin voxel is centred
at origin times voxel width. Missing tiles have zero density.

The engine stages motion, debris and density as each frame completes.
Only moving surfaces need intermediate poses within a frame.
Per frame limits are 262,144 events and 512 MiB for retained clouds
and estimated OpenVDB memory across all smoke records. Disk budget including Blender staging is 16 GiB
with 64 MiB left free. A directory rename publishes all completed files.

Each cloud refuses a new particle above 1,048,576 live particles.
Particles sweep against the original rigid shapes in their moving local frames.
Moving shapes use rigid substep poses, with at most 15 degrees of rotation
between angular samples. Dust responds to the velocity of the surface
during the substep it hits. Contact cancels inward relative velocity
and preserves sliding. Fines trapped after four contacts leave the cloud.
A normalized quartic kernel deposits density within two voxels per axis.
The engine writes tiles in lexicographic XYZ order.
Blender writes the OpenVDB files.

## Fracture design

Cut before baking. Each piece keeps its cache slot. Connected breakable Fixed
bonds with collision suppression share one body per component. Mixed mechanisms,
animated endpoints, differing masks, variable steps and contributing fields
require separate bodies. Components use representative damping and sleep thresholds.

Each intact group moves rigidly. For internal loads, each member has a virtual
translation and rotation. At each Fixed joint the relative motion at the
authored anchor stretches a spring and the relative rotation twists it.
Stiffness scales with the force limit as a proxy for bonded area. Rotational
stiffness also scales with the mean squared radius along a coordinate axis,
using the smaller of the two members. Only stiffness ratios matter. The
equilibrium solve balances forces and moments simultaneously. It condenses
branches from the tips and caches a sparse block factorization for loops.

Loads come from gravity and the solved normal and friction impulses at the
contact points. Sweeps use the resolved impulse at the time of impact.
When multiple fixed bearings under a free group have non-unique reactions,
the load calculation redistributes support impulses to reduce bending at
the members’ joint centroids. It preserves the total impulse and torque.
The iterative solve projects onto Coulomb friction cones and the six rigid
balance equations for up to 128 iterations. As with the rigid contact solve,
individual friction limits are approximate. This changes only internal
loads until a bond breaks. Unloaded contacts beyond the manifold
tolerance cannot supply new reactions. The projection shares each patch’s
friction in proportion to normal impulse, leaving the residual couple
and spin in the original member load.
Two prescribed bodies have no velocity solve and use an impact estimate.
Free groups subtract the rigid acceleration, including rotation. Uniform
free fall creates no load. The failure calculation uses impulse units, with
capacity equal to the force limit times the substep duration.

Place joint origins on the interface. Section normals follow the line of
centres, or the line to a fixed anchor. Bending contributes an equivalent
tensile force 6M/h, using a rectangular section of depth h inferred from
member inertia in the bending plane. Compression offsets tension. Squared
tensile and shear demands add, with torsion estimated from an equivalent
circular section. At a central pin without a section direction, the full
resultant force and moment count. Separate components inherit motion at
their new centres, plus an estimate of the non-rebounding impulse on release
from a pin.

This is a brittle approximation. There is no visible elastic sag, crushing,
reinforcement model, fatigue or plastic hinge. Contact impulses can be
sensitive to gaps, bearing alignment and substep duration. Dense networks
with many loops cost more to factor than chains or thin panels.

`physika_engine --fracture` reads style (CONCRETE, WOOD or GLASS), site
count, seed, vertex count, triangle count, XYZ vertices and zero-based
triangle indices on stdin. Coordinates include scale. It writes one line per
cell (`piece id volume vertex_count`, XYZ vertices, then source triangle and
three indices per face, with -1 for cut faces) and adjacency (`bond a b area`).
IDs can have gaps when a Voronoi region misses the source. Construct cell
bounds on an enclosing box in increasing site distance.
Intersect the source hierarchically with padded bounds of cell groups,
then intersect each local solid with its cell. Exclude original surface
triangles from the shared area. Shared area times nominal stress divided
by 240 gives the Blender threshold.
