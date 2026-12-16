# Blender rigid-body benchmarks

Across eight scenes with completed full bakes on both sides, Physika was **2.4× to 21.9× faster** than Blender’s built-in rigid body bake. The range excludes the extrapolated million-domino comparison and the stopped Galton run.

These benchmarks are separate from the filmed bakes. Times cover the bake operator, including Physika’s scene export, simulation and installation of the Blender point cache. They exclude opening the file, saving it, reading back poses and rendering.

## Bake times

All times are seconds. Each cache starts at frame 1. The last two settings are substeps per frame and solver iterations. A single completed Blender time means the first run exceeded ten minutes.

| Scene | Frames at fps | Steps / iterations | Physika trials | Physika median | Blender trials | Blender time | Speedup |
|---|---:|---:|---|---:|---|---:|---:|
| Avalanche | 168 at 24 | 3 / 6 | 307.820, 310.144, 312.677 | 310.144 | 3212.750 | 3212.750 | 10.36× |
| Domino field | 80 at 24 | 12 / 10 | 131.812, 134.299, 137.657 | 134.299 | 2943.862 | 2943.862 | 21.92× |
| Supermarket | 192 at 48 | 6 / 24 | 12.321, 10.928, 10.862 | 10.928 | 65.793, 65.381, 65.251 | 65.381 | 5.98× |
| Strengthened tower | 144 at 24 | 10 / 15 | 103.514, 116.417, 106.121 | 106.121 | 442.494, 449.924, 451.401 | 449.924 | 4.24× |
| Bowling | 577 at 96 | 4 / 10 | 61.750, 61.524, 61.700 | 61.700 | 347.048, 347.834, 345.182 | 347.048 | 5.62× |
| Earlier bowling field | 161 at 48 | 5 / 10 | 361.087, 365.072, 361.451 | 361.451 | 915.648 | 915.648 | 2.53× |
| Glass vase, rigid only | 768 at 480 | 4 / 12 | 20.876, 20.833, 21.030 | 20.876 | 251.692, 249.953, 250.595 | 250.595 | 12.00× |
| Earthquake | 144 at 24 | 10 / 30 | 12.495, 12.493, 12.381 | 12.493 | 29.433, 29.346, 29.511 | 29.433 | 2.36× |
| Galton board | 673 at 96 | 4 / 8 | 148.138, 150.682, 149.538 | 149.538 | stopped | — | — |
| Million dominoes, full (0.2.0 exporter) | 150 at 48 | 6 / 10 | 867.512, 901.207, 901.866 | 901.207 | — | ~14,402 (est.) | ~16.0× (est.) |
| Million dominoes, full (0.1.0 baseline) | 150 at 48 | 6 / 10 | 3445.745, 3504.069, 3706.770 | 3504.069 | — | ~14,402 (est.) | ~4.1× (est.) |
| Million dominoes, Blender sample | 150 at 48 | 6 / 10 | — | — | 151.420, 151.879, 151.513 | 151.513 | — |

## Test conditions

We used Blender 5.2.1 LTS (`9e2066aef7ef`) on a shared Linux AMD EPYC 9B14 host. We retimed the avalanche, domino field and million dominoes with the 0.2.0 export changes and the same Linux x64 engine as the original 0.1.0 benchmarks. The engine in these tests sized its worker pool from the whole host. Current builds account for CPU affinity and Linux cgroup quotas.

We passed `-t 16` to Blender. The original completed runs used 16 logical CPUs each. For the new timings, we pinned Blender and its engine to CPUs 286–299 (14 logical CPUs), except for the first million-domino trial on CPUs 270–285 (16 logical CPUs). We timed Blender’s bakes separately and reused them across Physika builds. Other jobs ran on the machine at the same time, so the timings include some shared load and different CPU assignments. Counts give Physika first and Blender second.

Each trial started with an unbaked scene in background Blender. For the new million-domino trials we reused loaded scenes, clearing the cache and returning to frame 1 outside the timer. We report the median of three calls per solver, except when the first Blender Bake All took over ten minutes. In that case we kept the one run. Speedup is Blender seconds divided by Physika seconds before rounding. The solvers can produce different motion at identical settings. These scene-specific checks measure selected outcomes, not general physical accuracy.

## Avalanche

[Build, bake and render this scene](../examples/avalanche/).

**0 of 100,000 vs 11,619** fell below the cutoff at the final frame. The lowest Physika center was at −0.006 m.

100,000 active convex rocks fall onto a passive triangle mesh. At frame 168, count world-space centers with Z below −1 m. The entire valley collider is at or above zero. This catches deep escapes and misses shallow crossings and intersections higher on the slope. Three substeps and six iterations are below Blender defaults. More substeps could change the result.

<a id="dominoes"></a>

## Domino field

[Build, bake and render this scene](../examples/dominoes/).

**145,408 vs 145,380** tiles tilted at least 64° at frame 70. Both reached 145,408 at frame 80.

Sixteen rosettes each start with 32 leaning tiles. Each tile is a 60 × 30 × 11 mm box weighing 14 g. Measure the angle between each tile’s local up axis and world up at frames 70 and 80, including starters.

## Supermarket

[Build, bake and render this scene](../examples/supermarket/).

**0 of 2,376 vs 178** dropped over 20 cm before impact. The largest Physika drop was 3.64 mm.

The cart advances 69 mm per frame. At frame 19 its front is still short of the first upright. Count product centers whose world Z has decreased by more than 0.20 m since frame 1. Exclude the shelf parts and cart. This test measures early movement. A product can drop with its shelf.

<a id="demolition"></a>

## Strengthened tower

[Build, bake and render this scene](../examples/tower-split/).

**0 of 20,175 vs 7,174** dropped over a meter before impact. Physika recorded 17,716 breaks over the full bake.

The hero clip shows separate filmed bakes of 1 min 52 s for Physika and 9 min 7 s for Blender, each on 14 logical CPUs. The table above uses fresh benchmark medians.

Both solvers used the same strengthened seven-storey tower. The original design can fail under its own weight in Physika. We multiplied the original 30,809 fixed-joint thresholds by ten for decks and piers and five for walls. Each of 195 pier ends gained fixed ties to its six nearest slab pieces, with a breaking threshold of 2,000. That makes 31,979 joints. These are authored strengths, without material calibration.

Five driven spheres strike the ground floor. At frame 20, before impact, count concrete centers more than 1 m below their frame 1 heights. Include all 20,175 fragments and exclude the spheres. Connected pairs disable collisions, including feet joined to ground. Joint failure depends on how each solver interprets the thresholds.

## Bowling

[Build, bake and render this scene](../examples/bowling/).

Seventeen 1.1 m balls roll at 10 m/s into 101 rows. In this shot, **5,150 of 5,151 vs 5,126** were down at frame 577. At frame 568 the counts were 5,150 vs 5,129.

The earlier field has no public generator. It had **4,060 of 100,128 vs 4,233** down at frame 161. Blender knocked down more pins in this layout.

Count pins whose local up axis is more than 60° from world up. These are snapshots during motion, so a pin that tipped earlier can be standing again. Both shots use oversized balls.

## Glass vase

There is no public generator for this scene. The vase has 682 moving glass fragments, two passive bodies and 1,012 breakable bonds. The **rigid-only** run recorded 604 breaks in Physika. Both solvers used the same file without dust.

With the filmed glass dust settings on all 682 bodies and a 0.035 m voxel width, Physika refused the bake because its combined cache estimate exceeded 16 GiB. We have no completed time for that configuration.

## Million dominoes

[Build, bake and render this scene](../examples/million-dominoes/).

The full bake of 994,098 dominoes took **15 min 1 s** (901.207 s median). In the median trial, export took 35.656 s, simulation 843.201 s and cache installation 20.826 s. The remaining 1.524 s was operator overhead. The [logo shot](../examples/dominoes-logo/) uses the same layout.

Before the export changes, the median was **58 min 24 s** (3,504.069 s). Both medians come from three full bakes on the same host with different CPU sets. The last two baseline trials ran concurrently on separate cores. All three new exports matched the original engine input byte for byte.

Each tile measures 60 × 30 × 11 mm and weighs 14 g. The full layout has 994,098 tiles, including 13,619 tilted starters across 23 rings. We expanded the subset generator to all lanes, using the same 70 × 40 m floor, 26 mm pitch and 0.48 radian starting tilt. In all three original 0.1.0 runs, all **994,098** tiles were more than 45° from upright at frames 129 and 150.

**Blender estimate only.** A 45° sector of the central branching pattern plus about 1% of the lanes in each outer annulus preserves complete chains. All 10,458 subset tiles ended past 45° in each Blender run. Multiplying the median by the tile-count ratio gives 151.513139 × 994,098 / 10,458 = **14,402 s (about 4 hours)**. Full-scene memory pressure, fixed costs, boundary contacts and collision detection can change the cost per tile. The estimated Blender time is **about 16×** the new Physika median. We did not time a full Blender bake.

## Galton board

[Build, bake and render this scene](../examples/galton/).

Physika baked 20,032 steel balls through 748 pins into 33 bins in **149.538 s**. We sampled Blender’s resident memory once per second from Linux `/proc`. The process reached **84,913,000 KiB (80.98 GiB)** at 2,072.56 s from launch. We stopped the job on the first sample at or above 80 GiB, the memory limit we set for the run. Blender did not report an out-of-memory error. This gives no completion time, minimum memory requirement or speedup. The process had five logical CPUs and Blender’s thread setting remained 16.

## Earthquake

[Build, bake and render this scene](../examples/earthquake/).

**Pier height was 1.350 m vs −1.157 m** at frame 20. Physika recorded 4,517 breaks over the bake with 1,784 objects configured as dust emitters.

A synthetic three-axis motion drives the foundation under 1,837 dynamic bodies. Check the world Z of the object named `pier` at frame 20, before the first jolt. Physika includes dust at 0.15 m voxel width. Blender’s native rigid-body bake produces no dust.

## Reproduce a run

The [examples](../examples/) build fresh versions of eight of these scenes: all but the glass vase and the earlier bowling field. Run from the repository root with the extension installed. Use a new output directory for each trial and full scenes for timings. For the Blender sample of the million-domino scene, replace `avalanche blender` with `million-dominoes blender --subset`. The examples call the Python API and report `seconds` with each scene’s check. Regenerated files can differ from the ones we timed.

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- avalanche physika --output trial1
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- avalanche blender --output trial1
```

For timing, use the CPU assignments and Blender thread setting under [Test conditions](#test-conditions).
