# Strengthened tower

Five driven iron balls strike a seven-storey building. Watch the roofline before the first hit.

![Strengthened tower](../../docs/images/hero.webp)

At frame 20, **0 of 20,175** pieces had dropped more than a metre in Physika and **7,174** in Blender. The first ball arrives around frame 22. The filmed bakes took **1 min 52 s** and **9 min 7 s** (111.727 and 546.664 seconds). Both ran concurrently on 14 logical CPUs each.

Benchmarked with a pre-release build of 0.1.0 on Blender 5.2.1, AMD EPYC 9B14, shared Linux x64 host. Physika took **106.1 s** vs **449.9 s** for Blender (4.2×). [Benchmark and settings](../../docs/benchmarks.md#strengthened-tower).

Each deck consists of eight panels. The base joints are reinforced, then the builder adds 1,170 pier ties for 31,979 breakable fixed joints. These strengths are artistic choices. The split uses the central 1,280 pixels of each camera and reads both bake times from the JSON files.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- tower-split physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/tower-split/physika
```

After baking both engines at full size and rendering the Physika view, make the comparison with Blender on the left.

```sh
python3 examples/film.py renders/tower-split/blender
python3 examples/split.py renders/tower-split
```
