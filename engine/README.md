# Physika engine

Build with CMake from this directory and run CTest in the build directory.
For checked test builds (never shipped), configure a separate Clang Debug
directory with `-DPHYSIKA_TEST_ASAN=ON` (address and undefined behavior) or
`-DPHYSIKA_TEST_TSAN=ON` (threads).
The engine and scene writer must agree on the private format. The directory
container is version 1. Its manifest declares Physika intent 2.
Without `--threads`, the engine uses the available CPU count up to 256,
respecting process affinity and Linux cgroup v2 CPU quotas.
On Linux, small rigid pools can keep their workers on the allowed CPUs
that share the calling CPU's cache. The caller keeps its original affinity.

```sh
physika_engine INPUT.vsim OUTPUT.vsim [--threads N] [--checkpoint-every N]
physika_engine OUTPUT.vsim CONTINUED.vsim --resume TICK [--threads N]
physika_engine inspect OUTPUT.vsim --json
```

Use a fresh output path. The CLI budgets packs, checkpoints and VDBs together
against the space available after copying the input scene pack. This does
not reserve space against other writers. The engine stages the resolved manifest, scene
index and input blocks there. Each completed tick becomes visible when its
index appears in `ticks/`. The command prints `PROGRESS done total` after
publication and ends with `DONE` followed by the contents of `report.json`.
Tick zero is the initial sample. Host fields use `SAMPLE tick index` followed
by XYZ positions and expect four floats per position on stdin. Failures
write `ERROR` and a diagnostic to stderr. Exit codes are 0 for success,
1 for errors and 2 for cancellation. Finished ticks survive cancellation.
Inspection reads indexes without creating a world.

The world saves a checkpoint at the final committed tick, including on a clean
cancellation. Use `--checkpoint-every 120` to save intermediate ticks too.
Choose a saved tick from `checkpoints/`. Resume copies the published prefix
into a fresh directory, restores solver state and starts at the next tick.
Keep the original take and scene blocks together. Checkpoints are native
solver data for trusted, same-build use on the same machine. A changed
build or input prefix requires a rebake. Thread counts may change.

Rigid publishes contact and fracture events alongside substep pose knots.
The emitters read the source velocity from `rigid.source_v` and reserve
`v` for relative velocity. The `rigid.emit` byte is 0 for report-only
events and 1 for unrestricted emission. Values 2 and 3 keep mesh impact
smoke on the side along or against the event normal respectively. Values
4–6 repeat those three shapes with a powder jet into B, and 7–9 with a
jet into A. The jet adds half the normal closing speed toward that body.
All nonzero values enable chip emission. Chips retain the original source
velocity. Fresh cut sites carry the child's point velocity in `event_sites.v`.
On runtime cuts (negative `rigid.closing`, no link), the magnitude of
`rigid.closing` is twice the dissipated work per unit impulse before
sharing by `rigid.yield`. Zero work has zero yield.
Smoke uses `event_sites` to spread emissions over the contact rim. Debris
uses Philox draws keyed by scene seed and named emitter. Rebuild old inputs
with the matching writer before baking.

Each smoke grid publishes density and velocity and checkpoints both fields.
Without usable Metal or hardware Vulkan, the world reports a warning,
sets gas_skipped in diagnostics and publishes empty gas grids. Native buffer leases require a GPU. Compare checkpoints
within one build and device environment.

The debris table holds persistent 64-bit IDs, positions, Euler XYZ angles, half-sizes, inclusive
tick intervals and material indices. A settled chip uses
`INT64_MAX` as its final tick and stays visible through the end of the take.
Within a tick, continuing chips keep their relative order and precede
new chips. Each emission records a lineage span with its parent link
or impacted piece and authored root. Blender uses this ordering to assign stable mesh cache slots.

## Embedding

Link the CMake target `physika_capi` and include `physika.h`. See
[the C host test](tests/capi.c) for a complete call sequence using
[the fixed joint fixture](tests/break.vsim). Its two boxes start at
(0, 0, 2). The 1 kg active box breaks away from a passive support under
10 m/s² gravity with a 9.6 N threshold at 10 Hz and two substeps per tick.

Call `vs_open` with ABI 2, 1–256 threads and a null device. Supply the two
JSON buffers and synchronous block reader to `vs_load`. Pass a reader
again to `vs_advance` for streamed inputs. The target tick is inclusive.
Keep the same output store across advances. With no writer, indexes
describe logical blocks only. A nonzero sample or progress return cancels.
Nonzero reader, writer and host field returns signal errors.

Only lease and release may reenter during a sample. Copy descriptors and
strings before returning. A lease pins the column bytes until release
with CPU wait zero. After closing the world, only release calls for outstanding
leases are valid. Their data and the world remain alive until the last release.
Between advances, call `vs_save` with a block writer and copy the returned
index before the next save or close. Use `vs_restore` on a freshly loaded
world. The reader supplies both checkpoint blocks and scene input tracks.
Advance to a later tick to receive new samples. The host retains prior
samples separately. No callbacks for earlier samples or fields are replayed.

### Impact events

From 0.3.0, select `events.kind == 1` in each sample. Each row reports
one onset for an unordered pair of piece or shard IDs (`a`, `b`, u64).
No effect setup is required. Declare `linear_impulse` as f32x3, unit
`N*s`, role 1, as in the [C fixture](tests/events.vsim/manifest.json).

* `linear_impulse` sums the world impulses on **b** across the pair's
  contact patches in the first solver substep, including sliding friction.
  The impulse on a is its negative. `impulse` is the length of this sum.
  `angular_impulse` and `link` are zero.
* `P` is the world contact point in metres, `N` the unit normal from a
  toward b, and `v` incoming point velocity of a minus b in m/s.
  For discrete contacts project the midpoint of the patch centroids
  along N onto the static body's contact plane, or a's if neither is static.
  The earliest patch supplies the geometry, with ties ordered by point,
  normal, impulse and velocity.
* For ending tick k = `tick`, time is T[k−1] + `frac` × (T[k] − T[k−1]).
  Discrete contacts use the start of the detecting substep. A resolved
  continuous cast includes its hit fraction within that substep.
  Thin-surface recoveries use the crossing fraction and report the
  impulse from removing closing velocity. All impulses exclude changes
  from the solver's global speed cap.

A discrete patch counts when touching or loaded. A separated, unloaded
speculative constraint cannot start an episode. An active substep without
a touching or loaded patch, resolved cast or recovery impulse ends the episode. For an
existing episode, the closest point counts as touching within penetration slop.
Sleeping pairs retain their episode. The solver checkpoints this state.
A pair can produce multiple rows in a tick after intervening separation.
Tick zero has no impacts. Pairs already touching at initialization or load
start inside an episode and stay silent until they separate and return.
There is no closing-speed threshold. Restore preserves ongoing episodes.

Kind 0 remains fracture. Kind 4 carries contact emission samples for
debris and dust from solved crushing impacts. A sustained slide by itself
does not produce airborne powder. Use `rigid.emit` to select emission sources, including breaks.
A failed weld remains report-only when surviving welds still hold both
endpoints together after all failures in that substep. Such a failure
updates `links.broken` without releasing dust or debris.

Powder mass combines newly exposed fracture area and dissipated normal
work. Each side clears its damaged layer over the first 0.5 mm beyond
contact tolerance. Reclosing a crack does not refill it. The discrete
source distributes airborne mass over accessible cells. Fully sealed
sources remain trapped. Transport, settling and shading follow deposition.

Explosion strength sets an authored radial impulse per outlet. Each rigid
substep advances the shell through moving colliders, consuming solid angle
at first interception. Projected normal loading uses a one metre soft
radius, with factor r²/(r² + 1 m²). The next rigid tick applies the
accumulated impulse and moment alongside the gas feedback.

### Rigid columns and force inputs

The following extensions ship after 0.2.0 with the same ABI 2 structs. See the
[loaded compound fixture](tests/loads.vsim/manifest.json) for a complete schema.
Use little-endian packed columns. World points are relative to the scene origin.
Pass the block reader to both `vs_load` and `vs_advance`. Check `table`, `name`,
`type`, `lanes` and `count` in each `vs_sample` before reading arrays.

* Initialize dynamic bodies with world `pieces.v` (f32x3 m/s at COM) and
  `pieces.w` (f32x3 rad/s). Read them by `pieces.id` at tick zero and each
  subsequent tick. `pieces.P` remains the object origin. Interior `knots` use
  the same convention. In 0.2.0, output v is measured at P.
  For live impact shards read COM velocity and spin on `impact.poses`
  and on `impact.motion` for interior samples, using the same v and w columns.
* For independent limits declare `links.break_torque` (f32, unit `N*m`, role 1)
  alongside `break_force` (f32, `N`). Supply nonnegative values or binary
  positive infinity to disable either channel. Torque is constant per link.
  A joint breaks when either impulse magnitude divided by substep seconds
  reaches its limit. For fixed links with this column, coincident frames
  and collision suppression, eligible welds share a rigid compound.
  The impulses balance each member's applied and contact loads against
  its rigid motion. Break limits do not weight redundant load sharing.
  Cast impulses enter the next substep. Without this column eligible
  fixed bonds use the material stress law below.
* Declare `events.linear_impulse` (f32x3, `N*s`) and `events.angular_impulse`
  (f32x3, `N*m*s`) with role 1. For kind 0 with a nonzero `link`, join to
  `links.id`. Read `tick` and `frac` as the transition's ending tick and
  the fraction elapsed from the preceding tick. `P` is the world anchor.
  Vectors are the world impulse and pure couple on `events.b`. `N` is
  the unit linear impulse direction, or the angular axis for a pure couple,
  or zero for an unloaded break. Scalar `impulse` is the linear magnitude.
  `links.broken` persists the break tick. For contacts see [impact events](#impact-events).
* Use `rigid.load` tracks at (k, 1) for the interval ending at k > 0.
  All columns have role 0. Supply strictly increasing piece `id` (u64),
  `force` and `end_force` (f32x3, `N`), `torque` and `end_torque`
  (f32x3, `N*m`). Each substep samples the linear ramp at its midpoint.
  Equal endpoints give a constant load. The force acts at COM and the
  torque is a world couple. Missing rows mean zero for that interval.
  Only live dynamic bodies receive loads.
* Use `rigid.field` rows ordered by `index` at (0, 0) or (k, 1). Each index
  holds its latest value until replaced. Type 0 disables it. Wind (2),
  vortex (3), turbulence (8) and drag (9) use the built-in field evaluator.
  For a force grid use type 13, shape 0, owner 0, positive `size` in metres
  and `origin` at node (0,0,0). Set `fps` to the host rate (at least 1),
  `weight` and `strength` to 1 and unused fields to zero. Put the 16 raw
  asset hash bytes in `payload` (u32x4). The asset starts with three f32
  integers nx, ny, nz (each 1 through 2²⁴), then nx × ny × nz f32x3
  world forces in N, x fastest. Total bytes must fit u32. At each substep
  the engine trilinearly interpolates at COM inside the closed node bounds,
  multiplies by weight and strength, and returns zero outside. No
  `host_field` callback is needed.

### Joint frames, limits and contact rules

ABI 2 hosts can use the [joint scene](tests/joints.vsim/manifest.json) as a
schema example. In the feature release after 0.2.0, omit both
`rigid.anchor_P` and `rigid.anchor_orient` to author two independent frames.
Supply all four role 1 columns on the initial `links` table. Each position
is in metres from the corresponding piece's origin along its local axes,
after scaling. Each orientation is a unit XYZW quaternion in that piece's
coordinates. Use zero translations and identity rotations for origin frames.
Existing Blender files with a world anchor pair keep that pair as the source
and publish the derived local frames. This choice applies to the whole table.

| Column | Type | Meaning |
| --- | --- | --- |
| `frame_a_P`, `frame_b_P` | f32x3 | Local translations in m |
| `frame_a_orient`, `frame_b_orient` | f32x4 | Local rotations |
| `distance_limits` | f32x2 | Required for type 10, ordered nonnegative min and max in m |
| `swing_limits` | f32x2 | Type 11 half-angles about Y and Z in rad, each in [0, π], default [π, π] |
| `twist_limits` | f32x2 | Type 11 lower and upper about X in rad, ordered within [−π, π], default [−π, π] |
| `linear_target` | f32x3 | Type 6 equilibrium displacement in m, default zero |
| `angular_target` | f32x3 | Type 6 equilibrium XYZ Euler rotation in rad, default zero |

Use role 1 for the limits and targets too. Keep the existing six
`rigid.limit0` through `rigid.limit5` columns and motor columns. Settings
specific to another type are ignored. Distance constrains only anchor
separation. Use [0, L] for a rope, [L, L] for a rod and [0, 0] for a point pin. Cone-twist holds
the anchors together and applies Jolt's elliptical swing cone in quaternion
space and its twist limit. Break events report the point on A for separated
anchors. Noncoincident fixed frames remain individual constraints.

For generic springs the target describes B relative to A. Each limit tuple
is (lower, upper, stiffness, damping) in linear XYZ then angular XYZ order.
Lower greater than upper leaves the axis free, equal bounds lock it. A
spring acts on unlocked axes with nonzero stiffness or damping. Hard stops
still apply. Blender uses the shared initial frame as equilibrium.

The manifest's `rigid` object accepts `friction_combine` and
`restitution_combine`. Both default to Blender's `product` and accept
`min` and `max`. Friction also accepts `geometric_mean` and restitution
accepts `average`. Friction inputs are finite and nonnegative. Only the
Bullet product rule caps the combined friction at 10. Restitution inputs
are in [0, 1]. Rules apply to individual pieces and compound contacts.

### Declared forces

A manifest can include an ordered `forces` array. Each entry declares two
expressions in a restricted Slang subset. This example applies drag and
a spring toward a second body. IDs are decimal strings from `pieces.id`.

```json
{
  "forces": [{
    "targets": ["844424930131968"],
    "bodies": {"anchor": "844424930131969"},
    "inputs": {"k": 4, "drag": 0.5},
    "force": "inputs.k * (bodies.anchor.position - p.position) - inputs.drag * p.velocity",
    "torque": "float3(0)"
  }]
}
```

Both outputs must be float3, in world N and N·m about COM. Each target
occurs once per declaration. Each substep takes a snapshot before integration.
The engine adds results in manifest order, with one writer per target within a
program. Different targets can run in parallel. Static and animated bodies
can serve as references and have zero inverse mass. Only dynamic bodies
receive the resulting loads. Declare explicit piece IDs present at admission.
Do not bind a future shard ID.

* `p.position`, `p.velocity` and `p.inverseMass` read COM position, linear
  velocity and inverse mass. `p.time` and `p.dt` are the substep start time
  and duration in seconds. They are f32 values.
* `bodies.anchor` exposes the same three mechanical properties. Compare
  identity with `p.id == bodies.anchor.id`. Resolution uses the full u64 ID.
  `inputs` holds finite scalars and three-element vectors. Choose ASCII
  identifiers for both dictionaries.
* Expressions support decimal numbers, parentheses, unary minus, `+ - * /`,
  scalar broadcast, `.x .y .z`, scalar condition `?:`, `float3`, `dot`,
  `cross`, `length`, `normalize`, `min`, `max`, `abs`, `sqrt`, `sin` and
  `cos`. Both arms of a conditional are evaluated. Keep intermediate values
  finite and guard normalization with a positive minimum length.
* At `vs_load` the engine compiles each pair to at most 64 straight-line
  instructions, with at most 32 levels of nesting and 4096 bytes per
  expression. Only these instructions reach the shared Slang evaluator.
  There are no loops, assignments, imports or arbitrary memory access.
  Invalid expressions return `VS_INVALID` and a `rigid.program` diagnostic.
  Non-finite outputs stop the advance.

## Fracture design

Cut before baking. Each piece keeps its cache slot. Connected breakable Fixed
bonds with collision suppression share one body per component. Mixed mechanisms,
animated endpoints, sampled properties, locks and differing masks require
separate bodies. Material stiffness ratios stay fixed across step changes.
Each substep compares member impulses with the force capacity multiplied
by that substep’s duration. Programs, fields and load tracks apply to the
individual members of a compound. Components use representative damping and sleep thresholds.

Each intact group moves rigidly. For material loads, each member has a virtual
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
the members’ joint centroids. At a planar bearing or moving material interface, it instead
minimizes the area integral of squared traction over the contact patches.
Each opposing dynamic or kinematic body retains its own total impulse
and torque. Only static supports share the ground frame. Infeasible
redistributions leave the solved reactions intact.
The bending solve projects onto Coulomb friction cones and the six rigid
balance equations for up to 4096 iterations. Distributed traction uses
a six-variable dual solve with up to 128 cone projections, including line
searches. It keeps the feasible iterate with the lowest squared traction
integral. Both solves check the cones and the resultant before applying
changes. Individual friction limits are approximate. This changes only internal
loads until a bond breaks. Unloaded contacts beyond the manifold
tolerance cannot supply new reactions. The projection shares each patch’s
friction in proportion to normal impulse. For distributed traction,
spin and in-plane friction moments enter the constrained solve.
On tilted patches the moment due to the height difference between
the friction centroid and the centre of pressure stays on the original
bearing. This preserves the total moment without requiring tensile support.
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
connected shard (`piece id volume vertex_count`, XYZ vertices, then source triangle and
three indices per face, with -1 for cut faces) and adjacency (`bond a b area x y z`).
IDs can have gaps when a Voronoi region misses the source. Construct cell
bounds on an enclosing box in increasing site distance.
Intersect the source hierarchically with padded bounds of cell groups,
then intersect each local solid with its cell. Exclude original surface
triangles from the shared area. Disconnected components after clipping get
separate IDs, with additional IDs starting at the site count. The area-weighted
centroid (x, y, z) of the shared triangles locates each bond. Shared area
times scaled material stress gives force in newtons. Multiply by simulated
seconds per substep to obtain Blender’s impulse threshold in N·s.

For precut render meshes the shared Python adapter first matches triangulation
and winding on opposite sides of every bond. It sends those patches and the
source skin to `physika_engine --surface` in a private binary stream. The first
split samples each cut triangle at its centre and edge midpoints. Later splits
quarter each triangle. Exterior faces only split to follow adjoining cut edges.
Displacement uses the common rest frame and tapers with distance to the closest
source triangle. The original cells still determine mass, bonds and collisions.

### Live scene export

The host can start `physika_engine export MODULE OUTPUT.vsim` before it builds
the scene. Choose `gas` for gas, `flows` for imported gas flows or `liquid` for
liquids. The engine opens the GPU and prepares the module during export.
After closing all scene files, send the input directory on stdin (native
path bytes on POSIX, UTF-8 on Windows) followed by one zero byte and flush.
Subsequent host sampling uses the usual protocol. Ordinary path
inputs select kernels from their loaded declarations. See the
[worker pre-warm instructions](../docs/standalone.md#pre-warm-gpu-workers).

### Blender session worker

An enabled extension owns one private `physika_engine --worker-v1` child.
The idle timer requests low-priority device and pipeline preparation after
startup. Battery and memory pressure can suppress preparation. Compilation
uses the same fixed kernels as an on-demand bake and submits no simulation.
A bake can start the worker directly, including in a background script
that never yields to Blender's timer loop.

The `warm` command starts preparation asynchronously. Sending `ready`
waits for preparation to finish and replies `READY`, including when
preparation was suppressed. A foreground request stops further speculative
groups. A CPU bake can run while the current group completes.

Bake requests are serial. Commands and arguments use the same zero-terminated
encoding as live paths. Send `bake INPUT OUTPUT` or `export MODULE OUTPUT`
followed by the live path. SAMPLE replies and PROGRESS messages keep
their ordinary format. DONE contains the report. Wait for a separate
`END` line after world destruction and device retirement before installing
or sending another request. EOF before END invalidates the request.
The worker retains device resources and a bounded buffer pool. Every bake
creates a fresh world, and peak process memory covers the worker lifetime.
Cancellation discards the child. A subsequent bake starts a fresh one.

### Fluid field inputs

The Blender importer writes a complete `fluid.field` snapshot for each
destination tick. An absent snapshot means no field. Rows have the
`rigid.field` layout with owner zero and three additional columns.
`grid_origin` (f32x3, m) converts grid locations to world coordinates,
`velocity_scale` (f32) converts m/s to normalized solver velocity, and
`impulse_rate` (f32) is the scene frame rate. These values are shared by
all rows. Fluid fields do not call the host. Combined payloads must fit
16 MiB. A surface guide uses type 10 and shape 7 with triples of world
vertices alternating with triples of vertex velocities. Type 13 supplies
a target velocity grid in m/s. Guide weight is a relaxation rate in 1/s.

Liquid records may specify a transfer method of FLIP or APIC. APIC
adds three f32x3 state columns liquid.Cx, liquid.Cy and liquid.Cz for
the rows of the velocity gradient in grid coordinates. They follow each
water marker through compaction and checkpoint restore.
