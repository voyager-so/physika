# SPDX-License-Identifier: MIT
import physika as pk


def build():
    scene = pk.Scene()
    scene.box("Basin", (40, 16, 0.5), position=(0, 0, -0.25), static=True)
    # Static triangular ramp descending to the right.
    scene.mesh(
        "Ramp",
        [(-8, -4, 0), (0, -4, 0), (-8, -4, 4), (-8, 4, 0), (0, 4, 0), (-8, 4, 4)],
        [(0, 1, 2), (3, 5, 4), (0, 3, 4), (0, 4, 1), (1, 4, 5), (1, 5, 2), (2, 5, 3), (2, 3, 0)],
        static=True,
        convex=False,
    )
    for i in range(96):
        x = -7 + (i % 4) * 0.625
        y = ((i // 4) % 6 - 2.5) * 0.625
        scene.sphere(f"Rock{i:03}", 0.25, position=(x, y, 4 + (i // 24) * 0.625))
    return scene


if __name__ == "__main__":
    build().bake("avalanche.vsim", frames=96).export("avalanche.usdc")
