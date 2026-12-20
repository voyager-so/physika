# Play a Physika wall in Godot 4

See the [game engine guide](../../docs/game-engines.md) for format limits and tested players.

Install the Physika Python wheel and put Godot 4 on your PATH as `godot`.
From this directory, run the bake once, then open the project or use the CLI.

```sh
python bake.py
godot --path .
godot --headless --path . -- --check
```

The ball strikes a precut wall. The project reads `wall.glb` through Godot's
`GLTFDocument` and plays the embedded `Physika` clip at its original speed.
The headless run seeks all 72 frames and compares every rigid body with
`poses.json` from the bake. It exits nonzero above 1 mm or 0.001 radians.
No editor import or Blender installation is needed.

Keep the generated files together. To rebake, move `wall.vsim`, `wall.glb`
and `poses.json` out of this directory first.
