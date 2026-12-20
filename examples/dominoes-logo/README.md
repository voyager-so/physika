# Dominoes logo

Painted faces reveal the spiral as the tiles fall.

All **994,098** tiles tilted more than 45° by frame 150. The first full bake took 57 min 26 s in Physika, including 42 min 50 s of export. Blender’s estimated 4 h 0 min comes from a 151.513 s median for 10,458 tiles. That gives an estimated 4.2× speedup for the first bake and 4.1× for the three-run median of 58 min 24 s.

Benchmarked with a pre-release build of 0.1.0 on Blender 5.2.1, AMD EPYC 9B14, shared Linux x64 host. [Benchmark and settings](../../docs/benchmarks.md#million-dominoes).

This is the art direction for [Million dominoes](../million-dominoes/). Either folder’s full bake works for both shots. The wide view pulls back to show the pattern. The macro follows the inside lanes.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- dominoes-logo physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/dominoes-logo/physika
```
