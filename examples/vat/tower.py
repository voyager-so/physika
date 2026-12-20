# SPDX-License-Identifier: MIT
"""Sample the baked tower in Blender, then pack it with the installed Python wheel."""
from pathlib import Path
import sys

import numpy as np


def sample():
    import bpy

    scene = bpy.context.scene
    world = scene.rigidbody_world
    if not bpy.app.background or not world or not world.point_cache.is_baked:
        raise ValueError("Run in background on the saved tower bake")
    bodies = list(world.collection.all_objects)
    # Playback needs only the cached matrices. Detach joints in this disposable
    # session before evaluation to avoid Blender freeing live Bullet constraints.
    world.constraints = None
    scene.frame_set(scene.frame_start)
    points, triangles, sizes = [], [], []
    for obj in bodies:
        mesh = obj.data
        points.extend(np.array([v.co[:] for v in mesh.vertices]) * obj.scale[:])
        triangles.extend(t.vertices[:] for t in mesh.loop_triangles)
        sizes.append((len(mesh.vertices), len(mesh.loop_triangles)))
    poses = np.empty((scene.frame_end - scene.frame_start + 1, len(bodies), 7), "f")
    refs = Path("tower-probes")
    refs.mkdir()
    for k, frame in enumerate(poses):
        scene.frame_set(scene.frame_start + k)
        check = k in (0, len(poses) // 2, len(poses) - 1)
        expected = np.zeros((65536, 4), "f")
        for i, obj in enumerate(bodies):
            world = obj.matrix_world
            q = world.to_quaternion()
            frame[i] = (*world.translation, q.x, q.y, q.z, q.w)
            if check:
                # Rigid export splits shading fans in triangle-corner order.
                first = obj.data.loop_triangles[0].vertices[0]
                x, y, z = world @ obj.data.vertices[first].co
                expected[i, :3] = (x, z, -y)
        if check:
            expected.tofile(refs / f"{k}.bin")
    with open("tower.npz", "xb") as stream:
        np.savez(stream, points=np.asarray(points, "f"), triangles=np.asarray(triangles, "I"),
                 sizes=sizes, poses=poses, fps=scene.render.fps / scene.render.fps_base)
    scene.frame_set(scene.frame_start)
    bpy.ops.rigidbody.world_remove()


class Tower:
    def __init__(self):
        with np.load("tower.npz") as data:
            self.poses = data["poses"]
            self.fps = float(data["fps"])
            vertices, faces = data["points"], data["triangles"]
            self.meshes = {}
            for i, (n, m) in enumerate(data["sizes"]):
                self.meshes[i] = ("Tower", vertices[:n], faces[:m])
                vertices, faces = vertices[n:], faces[m:]

    def frames(self):
        for k, frame in enumerate(self.poses):
            poses = {i: (row[:3], row[3:]) for i, row in enumerate(frame)}
            yield k, self.meshes if not k else {}, poses, {}


if __name__ == "__main__":
    if "bpy" in sys.modules:
        sample()
    else:
        from physika.vat import write

        write(Tower(), Path("tower.vat"))
