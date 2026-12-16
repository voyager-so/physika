# Rube Goldberg

Twelve dominoes pull seven links, turn two gears and release a ball.

![Rube Goldberg](../../docs/images/gallery/rube-goldberg.webp)

At frame 1,081, **22** blocks had moved over 50 mm. Physika took 1.796 s and Blender took 1.915 s.

Filmed on 15 December 2026, AMD EPYC 9B14, shared Linux x64 host, Blender 4.5.18.

The filmed run used an earlier development build. A pre-release build of 0.1.0 with Blender 5.2.1 counted 21 blocks in the same check. Gravity starts the machine. The teeth, links and cup use compound colliders. Try the chain and mesh views for the two inserts.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- rube-goldberg physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/rube-goldberg/physika
```
