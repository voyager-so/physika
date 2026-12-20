# Avalanche

100,000 rocks race down a gully and over an eight-metre road.

![Avalanche](../../docs/images/gallery/avalanche.webp)

At frame 168, **0** rock centres in Physika and **11,619** in Blender were below Z = −1 m.

Benchmarked with a pre-release build of 0.1.0 on Blender 5.2.1, AMD EPYC 9B14, shared Linux x64 host. Physika took **5 min 28 s** vs **53 min 33 s** for Blender (9.8×). [Benchmark and settings](../../docs/benchmarks.md#avalanche).

Three substeps and six iterations are below Blender defaults. This test catches deep escapes. The five collision hulls come from Poly Haven’s CC0 rock_07, rock_09, moon_rock_01, moon_rock_04 and moon_rock_06 scans. Only rendering fetches the detailed scans.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- avalanche physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/avalanche/physika
```

After baking both engines at full size and rendering the Physika view, make the comparison with Blender on the left.

```sh
python3 examples/film.py renders/avalanche/blender
python3 examples/split.py renders/avalanche
```
