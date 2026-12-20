# Physika 0.3.0 bake comparisons

The inflatable, fire and rigid measurements below use the 0.3.0 candidate.
The other Blender 5.2.1 measurements come from earlier development builds. Each table
compares the same shot on the same host. Times exclude rendering. A ratio of
2× means Physika took half the native bake time. Start with the
[short scenes](#default-scenes) to see how startup affects a first bake.

## Liquid against Mantaflow

At 12 cm spacing the three shots ran **1.9–2.4× as fast as Mantaflow**.
Each time is the median of three runs with alternating solver order. The
ratio divides Mantaflow's median by Physika's. All 18 pairs completed.

| Host | Shot | Physika (s) | Mantaflow (s) | Ratio |
| --- | --- | ---: | ---: | ---: |
| Apple M2 Pro | Dam break | 1.608 | 3.333 | 2.07× |
| Apple M2 Pro | Crate splash | 4.892 | 9.753 | 1.99× |
| Apple M2 Pro | Pour | 3.019 | 5.870 | 1.94× |
| NVIDIA L4 | Dam break | 2.784 | 6.594 | 2.37× |
| NVIDIA L4 | Crate splash | 7.650 | 18.559 | 2.43× |
| NVIDIA L4 | Pour | 4.912 | 11.591 | 2.36× |

We timed simulation and surface meshing. Both solvers followed prescribed
collider motion. [Two-way coupling](standalone.md#bake-liquid), where water
pushes a floating body, adds work outside this comparison. The Mac used six
threads and Linux used the available CPU count. Changing spacing can change
both the cost and the splash. Spray, foam and bubble counts differ between solvers.

## Default scenes

These small bakes run from a saved scene to playable output, including
liquid meshing. Each row covers 20 frames with six Blender threads.
The dam and Quick Smoke use 32 divisions. The dam uses mesh scale 3.
Cloth uses a 24 × 24 grid. Small imported sheets can run on CPU.

| Host | Shot | Blender (ms) | Physika immediately after install | After idle warm-up | Reopened and warmed | Second scene |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M2 Pro | Dam | 769.0 | 977.2 | 429.0 | 420.8 | 386.3 |
| M2 Pro | Smoke | 311.1 | 786.3 | 290.0 | 220.6 | 200.1 |
| M2 Pro | Cloth | 55.5 | 299.2 | 36.5 | 33.6 | 29.7 |
| L4 | Dam | 1374.1 | 1465.7 | 511.8 | 501.9 | 508.8 |
| L4 | Smoke | 458.8 | 1507.6 | 274.2 | 271.5 | 270.9 |
| L4 | Cloth | 82.8 | 76.9 | 75.0 | 75.3 | 68.7 |

All columns are milliseconds, medians of two trials per condition. Blender
used Mantaflow or Blender Cloth. The immediate run started without preparation.
For the idle column a separate fresh install prepared the worker before timing.
We reopened that profile in a new Blender session, warmed it again and baked
two scenes in succession. System caches stayed intact.

Physika can prepare the worker while Blender is idle. The headless test
explicitly waited for readiness outside the timer. A blocking script that
never yields to Blender's timers can pay startup on its first bake.
For the L4 smoke shot that distinction changes which solver finishes first.

## Quick Smoke against Mantaflow (Preview)

For a longer plume we baked an imported Quick Smoke domain over 72 frames
with Mantaflow noise off. Each cell count is the resolution along the
longest side. These are single bakes with an archived native baseline.
The Physika plume stayed lower and more compact in the L4 256-cell comparison.

| Host | Cells | Physika (s) | Mantaflow (s) |
| --- | ---: | ---: | ---: |
| M2 Pro | 128 | 5.79 | 20.30 |
| M2 Pro | 256 | 19.23 | 241.68 |
| L4 | 128 | 3.91 | 42.22 |
| L4 | 256 | 10.22 | 550.85 |

A separate 128-cell test of a later Physika build measured 70.55 ms/frame on
M2 Pro and 37.10 ms/frame on L4, including output. It alternated two Physika
builds over four runs and did not remeasure Mantaflow.

## Cloth against Blender

[Bake with Physika](cloth.md) reads a Cloth modifier and writes a separate
playback mesh. Here are individual bakes for six 120-frame shots. The
rolling ball took nearly the same time in both, and Blender finished the
flag first. Folds and sliding differ. On the table, the visible surface's
peak speed over the last second was 0.0322 m/s in Physika and 0.1830 m/s
in Blender, sampled at 24 fps.

| Shot | Physika (s) | Blender Cloth (s) |
| --- | ---: | ---: |
| Tablecloth | 1.348 | 1.807 |
| Curtain | 1.394 | 1.740 |
| Flag | 2.042 | 1.915 |
| Torso drape | 1.270 | 1.650 |
| Rolling ball | 1.984 | 1.975 |
| Skirt | 1.963 | 2.807 |

A separate flag test varied mesh density on an L4 host with eight CPU
threads. Each entry is the median of five alternating pairs. The importer
[chooses the device](cloth.md#how-the-importer-chooses-a-device) using the
total mesh size and fields. The switch to Vulkan explains the drop at 64 × 48.

| Flag cells | Physika device | Physika (s) | Blender Cloth (s) |
| --- | --- | ---: | ---: |
| 32 × 24 | CPU | 1.282 | 1.862 |
| 48 × 36 | CPU | 3.790 | 4.346 |
| 64 × 48 | L4 | 2.065 | 8.855 |
| 96 × 72 | L4 | 4.248 | 23.610 |

## Inflatable cloth

On Apple M2 Pro, we opened each saved scene in Blender 5.2.1 with eight threads.
We timed the Cloth bake, including import and playback setup for Physika. Each
row gives the median of three bakes in seconds per solver. Blender ran first,
then Physika first, then Blender first. The sampled vertex positions repeated
exactly for each solver across its three runs. Other meshes can be slower or clip.

| Pressure scene | Physika 0.3.0 | Blender Cloth |
| --- | ---: | ---: |
| Pillow | 0.985 | 1.546 |
| Air mattress | 1.671 | 3.211 |
| Balloon | 0.476 | 0.561 |
| Jacket | 1.278 | 1.650 |

## Fire (Preview)

We baked the same saved Quick Fire setup on Apple M2 Pro in Blender 5.2.1.
A sphere emitted fuel for 48 frames at 24 fps with a base resolution of
128 divisions and noise off. Three alternating pairs started with Mantaflow.
Bake times in seconds include cache writes and exclude scene setup and rendering.

| Solver | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| Physika 0.3.0 | 3.124 | 2.661 | 2.642 | 2.661 |
| Mantaflow | 20.346 | 20.366 | 20.333 | 20.346 |

We inspected frames 12, 24 and 48 from the third pair in Cycles. The Physika
plume spread wider near the top at frame 12. At frame 48 its flame was wider
near the source and the smoke ended slightly lower. This steady emitter does
not test explosive fire. Fireballs can split or fade early.

## Rigid bodies

We ran the [example scenes](../examples/) with Blender 5.2.1 on the same 14 Linux
CPUs, starting with Physika 0.2.1 and reversing order each pair. Each column
shows the median bake time in seconds, including export and cache writes.
We ran extra pairs when measurements disagreed. The Dominoes medians
differed by about 1%.

| Scene | Frames | Pairs | Physika 0.3.0 | Physika 0.2.1 |
| --- | ---: | ---: | ---: | ---: |
| Tower Split, 20,175 bodies | 144 | 2 | 73.571 | 100.385 |
| Avalanche, 100,000 rocks | 168 | 2 | 231.364 | 247.300 |
| Supermarket, 2,376 products checked | 192 | 4 | 8.564 | 10.786 |
| Bowling, 5,151 pins | 577 | 2 | 43.807 | 45.403 |
| Dominoes, 9,088 tiles (one group) | 80 | 2 | 5.274 | 5.331 |
| Earthquake, rigid only | 144 | 2 | 6.970 | 7.797 |

## Reproduce a run

For the rigid [examples](../examples/), run both solvers from the project
root with the extension installed. Use fresh output paths. Compare the
reported seconds and the physical checks at the same frames.

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- avalanche physika --output trial1
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- avalanche blender --output trial2
```

### Avalanche

[Check how many of the 100,000 rocks pass below the terrain.](../examples/avalanche/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#avalanche)

### Domino field

[Check the tilt of the 145,408 tiles.](../examples/dominoes/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#domino-field)

### Supermarket

[Count products that drop before contact.](../examples/supermarket/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#supermarket)

### Strengthened tower

[Compare the pieces that move before the wrecking balls strike.](../examples/tower-split/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#strengthened-tower)

### Bowling

[Count fallen pins at the end of the shot.](../examples/bowling/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#bowling)

### Million dominoes

[Run the branching pattern or its smaller subset.](../examples/million-dominoes/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#million-dominoes)

### Galton board

[Follow 20,032 balls through the pins and into the bins.](../examples/galton/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#galton-board)

### Earthquake

[Check the pier height before the foundation starts moving.](../examples/earthquake/)
[Archived benchmark settings](https://github.com/voyager-so/physika/blob/v0.2.1/docs/benchmarks.md#earthquake)
