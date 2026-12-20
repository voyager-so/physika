# Earthquake

A moving foundation shakes brick, stone, timber and concrete structures.

![Earthquake](../../docs/images/gallery/earthquake.webp)

Physika broke **4,517 joints**. Before the shaking, the first concrete pier was at Z = 1.350 m in Physika and −1.157 m in Blender at frame 20.

Benchmarked with a pre-release build of 0.1.0 on Blender 5.2.1, AMD EPYC 9B14, shared Linux x64 host. Physika took **12.5 s with dust** vs **29.4 s without dust** for Blender (2.4×). [Benchmark and settings](../../docs/benchmarks.md#earthquake).

The timing above predates the switch to smoke. The example now uses the mixed rubble preset. The input is a synthetic waveform. The different joint behaviour and dust pass limit speed comparisons. Try the macro view for the window frame.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- earthquake physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/earthquake/physika
```

After baking both engines at full size and rendering the Physika view, make the comparison with Blender on the left.

```sh
python3 examples/film.py renders/earthquake/blender
python3 examples/split.py renders/earthquake
```
