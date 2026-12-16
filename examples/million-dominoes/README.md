# Million dominoes

13,619 leaning starters send branching waves through seven rosettes.

![Million dominoes](../../docs/images/gallery/million-dominoes.webp)

The 0.2.0 exporter brought the median bake for **994,098** tiles down to **15 min 1 s**
from 58 min 24 s on the 0.1.0 baseline. All tiles tilted more than 45° by frame 150
in the baseline runs. Blender’s estimated four hours comes from timing a 10,458-tile sample.

We timed the bake on Blender 5.2.1 on a shared Linux AMD EPYC 9B14 host. Building,
opening and saving the scene can each take substantial additional time at this scale.
[Benchmark and settings](../../docs/benchmarks.md#million-dominoes).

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
