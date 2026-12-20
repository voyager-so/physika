# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import physika as pk

here = Path(__file__).resolve().parent
scene = pk.Scene(fps=24)
scene.box("Floor", (16, 16, 0.5), position=(0, 0, -0.25), static=True)
scene.sphere("Ball", radius=0.5, mass=500, position=(0.3, -4, 1.6), velocity=(0, 12, 0))
wall = scene.box("Wall", (4, 0.375, 2), position=(0, 0, 1), mass=1200)
scene.fracture(wall, material="concrete", count=24, strength=0.01, seed=7)
scene.debris(wall, amount=0.3)
take = scene.bake(here / "wall.vsim", frames=72)
take.export(here / "wall.glb")
names = {i: f"{name}_{i}" for i, (name, _, _) in take.meshes()}
frames = [
    {names[i]: p.tolist() + q.tolist() for i, (p, q) in take.poses(k).items()}
    for k in take.ticks()
]
(here / "poses.json").write_text(json.dumps(frames))
