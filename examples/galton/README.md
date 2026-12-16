# Galton board

20,032 steel bearings pass through 748 pins into 33 bins.

![Galton board](../../docs/images/gallery/galton.webp)

Physika baked the board in **2 min 30 s**.

Benchmarked with a pre-release build of 0.1.0 on Blender 5.2.1, AMD EPYC 9B14, shared Linux x64 host. [Benchmark and settings](../../docs/benchmarks.md#galton-board).

The native trial was stopped above 80 GiB of resident memory. There is no native completion time. Use the tiny command first. Try the macro view to follow the leading bearings.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- galton physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/galton/physika
```
