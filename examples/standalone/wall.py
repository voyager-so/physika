# SPDX-License-Identifier: MIT
import physika as pk


def build():
    scene = pk.Scene()
    scene.box("Floor", (16, 16, 0.5), position=(0, 0, -0.25), static=True)
    scene.sphere("Weight", radius=0.625, mass=1200, position=(0.25, 0.125, 5))
    wall = scene.box("Wall", (4, 0.375, 2), position=(0, 0, 1), mass=3000)
    scene.fracture(wall, material="concrete", count=24, seed=7)
    scene.debris(wall, amount=0.3)
    return scene


if __name__ == "__main__":
    build().bake("wall.vsim", frames=72).export("wall.usdc")
