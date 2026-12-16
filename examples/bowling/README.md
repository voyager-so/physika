# Bowling

Seventeen oversized balls roll into 101 rows of pins.

![Bowling](../../docs/images/gallery/bowling.webp)

At frame 577, **5,150 of 5,151** pins were down in Physika and **5,126** in Blender.

Benchmarked with a pre-release build of 0.1.0 on Blender 5.2.1, AMD EPYC 9B14, shared Linux x64 host. Physika took **61.7 s** vs **347.0 s** for Blender (5.6×). [Benchmark and settings](../../docs/benchmarks.md#bowling).

Down means the pin’s axis is more than 60° from vertical. The snapshot catches pins still in motion. The balls are driven through frame 12. Try the track and macro views.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- bowling physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/bowling/physika
```
