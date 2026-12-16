# Million dominoes

13,619 leaning starters send branching waves through seven rosettes.

![Million dominoes](../../docs/images/gallery/million-dominoes.webp)

All **994,098** tiles tilted more than 45° by frame 150. The first full bake took 57 min 26 s in Physika, including 42 min 50 s of export. Blender’s estimated 4 h 0 min comes from a 151.513 s median for 10,458 tiles. That gives an estimated 4.2× speedup for the first bake and 4.1× for the three-run median of 58 min 24 s.

Benchmarked with a pre-release build of 0.1.0 on Blender 5.2.1, AMD EPYC 9B14, shared Linux x64 host. [Benchmark and settings](../../docs/benchmarks.md#million-dominoes).

The command measures the whole extension bake. Append `--subset` instead of `--tiny` for the measured sector and outer lanes. Full scale needs a large-memory machine and tens of GB of free scratch space.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- million-dominoes physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/million-dominoes/physika
```
