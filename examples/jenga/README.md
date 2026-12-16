# Jenga

Three extractions hold. The fourth tips the stack of 54 blocks.

By frame 961, **28** block centres had dropped over 10 cm. Physika took 2.610 s and Blender took 2.217 s.

Filmed on 15 December 2026, AMD EPYC 9B14, shared Linux x64 host, Blender 5.2.1.

The rod follows a prescribed path. The wide shot skips through the 192 Hz cache, slowing as the stack falls. The macro shows the first extraction.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- jenga physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/jenga/physika
```
