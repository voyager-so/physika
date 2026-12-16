# Dominoes logo

Painted faces reveal the spiral as the tiles fall.

With the 0.2.0 exporter, the median full bake for **994,098** tiles took **15 min 1 s**.
In the 0.1.0 baseline runs, all tiles tilted more than 45° by frame 150. Blender’s estimated
four hours comes from a 10,458-tile sample. [Benchmark and settings](../../docs/benchmarks.md#million-dominoes).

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
