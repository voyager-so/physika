# Implosion

A 20-storey concrete frame collapses under its own weight. Watch the glazing break as the decks buckle.

![Implosion](../../docs/images/gallery/implosion.webp)

The highest deck fragment centre fell from 64.88 m to **6.68 m** by frame 139. Physika broke 15,156 bonds in 149.54 s with dust and debris. Blender took 138.60 s without those passes.

The filmed bake used a global dust pass. This version emits dust from the concrete supports in five-storey sections to fit the current particle limits. Chip density is reduced to fit the debris cache. Dust coverage and timings will differ. On the same host on 15 December 2026, this version reached 6.73 m at frame 139 and broke 15,193 bonds in a single 99.41 s verification run.

Filmed on 15 December 2026, AMD EPYC 9B14, shared Linux x64 host, Blender 5.2.1.

The 7,448 pieces include 608 glass panes cut into six shards each. Both concrete and glass use the public fracture API. Native baking uses the same generated fragments and constraints. Try the street and pier views.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- implosion physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/implosion/physika
```
