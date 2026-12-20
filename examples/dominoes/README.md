# Domino field

Sixteen rosettes branch from 512 starters into 145,408 falling tiles.

![Domino field](../../docs/images/gallery/dominoes.webp)

At frame 70, **145,408** tiles in Physika and **145,380** in Blender had tilted at least 64°. Both reached 145,408 at frame 80.

Benchmarked with a pre-release build of 0.1.0 on Blender 5.2.1, AMD EPYC 9B14, shared Linux x64 host. Physika took **3 min 18 s** vs **49 min 4 s** for Blender (14.9×). [Benchmark and settings](../../docs/benchmarks.md#domino-field).

The filmed run used an earlier development build that ignored the authored zero margins. 0.1.0 honors them. The macro, rising and overhead passes replay different parts of the same 80-frame cache.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- dominoes physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/dominoes/physika
```
