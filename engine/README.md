# Physika engine

Build with CMake from this directory and run CTest in the build directory.
The engine and scene writer must agree on the private format. The directory
container is version 1. Its manifest declares Physika intent 2.
Without `--threads`, the engine uses the available CPU count up to 256,
respecting process affinity and Linux cgroup v2 CPU quotas.

```sh
physika_engine INPUT.vsim OUTPUT.vsim [--threads N] [--checkpoint-every N]
physika_engine OUTPUT.vsim CONTINUED.vsim --resume TICK [--threads N]
physika_engine inspect OUTPUT.vsim --json
```

Use a fresh output path. The engine stages the resolved manifest, scene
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
`v` for relative velocity. Events with `rigid.emit` clear are report-only.
Dust uses `event_sites` to spread emissions over the contact rim.
Both modules use Philox draws keyed by scene seed and named emitter.
Changing an emitter name changes placement. Rebuild old inputs with
the matching writer before baking.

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
with CPU wait zero. Release all leases before closing the world.
Between advances, call `vs_save` with a block writer and copy the returned
index before the next save or close. Use `vs_restore` on a freshly loaded
world. The reader supplies both checkpoint blocks and scene input tracks.
Advance to a later tick to receive new samples. The host retains prior
samples separately. No callbacks for earlier samples or fields are replayed.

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
