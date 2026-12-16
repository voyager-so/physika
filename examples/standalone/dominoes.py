# SPDX-License-Identifier: MIT
import physika as pk


def build():
    scene = pk.Scene()
    scene.box("Floor", (12, 3, 0.25), position=(0, 0, -0.125), static=True)
    # A falling ball clips the first tile's top left edge.
    scene.sphere("Starter", 0.25, position=(-4.72, 0, 1.75), mass=2)
    for i in range(24):
        scene.box(
            f"Tile{i:02}",
            (0.125, 0.5, 1),
            position=(i * 0.375 - 4.5, 0, 0.5),
            material=pk.Material(friction=0.8),
        )
    return scene


if __name__ == "__main__":
    build().bake("dominoes.vsim", frames=120, checkpoint_every=30).export("dominoes.usdc")
