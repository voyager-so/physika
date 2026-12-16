# Supermarket

A powered trolley knocks the supports out from under six stocked bays.

![Supermarket](../../docs/images/gallery/supermarket.webp)

At frame 19, before first contact, **0 of 2,376** products in Physika and **178** in Blender had dropped more than 20 cm.

Benchmarked with a pre-release build of 0.1.0 on Blender 5.2.1, AMD EPYC 9B14, shared Linux x64 host. Physika took **10.9 s** vs **65.4 s** for Blender (6.0×). [Benchmark and settings](../../docs/benchmarks.md#supermarket).

The measurement excludes posts and shelves. The trolley keeps moving through impact. The 48 Hz bake plays at half speed. Rendering needs DejaVu Sans Bold and Serif Bold installed for the packaging.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- supermarket physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/supermarket/physika
```

After baking both engines at full size and rendering the Physika view, make the comparison with Blender on the left.

```sh
python3 examples/film.py renders/supermarket/blender
python3 examples/split.py renders/supermarket
```
