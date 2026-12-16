# Agent demo

A brass ball hits a tower of 108 painted blocks built from one prompt.

The bottom centre block was at **Z = 0.009986 m** on frame 25. The recorded CLI bake took 2.139 s including startup. Blender took 1.249 s inside the operator.

Filmed on 15 December 2026, AMD EPYC 9B14, shared Linux x64 host, Blender 5.2.1.

A pre-release build of 0.1.0 measured 0.009987 m at the same frame. This preserves the generated scene, including the visible 5 cm gap between the floor mesh and its collider. The macro follows the collapse. The terminal recording is separate from the scene.

## Run from the repository root

```sh
blender -b --disable-autoexec --python-exit-code 1 -P examples/run.py -- agent-demo physika --tiny
```

Remove `--tiny` for the full shot. Replace `physika` with `blender` to bake with Blender.
Use a fresh `--output` directory for repeat runs. [Setup and rendering](../README.md) · [Scene code](scene.py)

```sh
python3 examples/film.py renders/agent-demo/physika
```
