# SPDX-License-Identifier: MIT
"""Blender background script. Pass the object name and output .npz after --."""
import sys

import bpy
import numpy as np

name, path = sys.argv[sys.argv.index("--") + 1:]
scene = bpy.context.scene
obj = scene.objects[name]
frames = []
for frame in range(scene.frame_start, scene.frame_end + 1):
    scene.frame_set(frame)
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.data
    # Blender may flip a quad diagonal as it bends. Freeze the first triangulation.
    topology = [tuple(p.vertices) for p in mesh.polygons]
    if not frames:
        original = topology
        faces = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype=np.int32)
    elif topology != original or len(mesh.vertices) != len(frames[0]):
        raise ValueError("VAT requires fixed topology and stable vertex order")
    frames.append(np.array([evaluated.matrix_world @ v.co for v in mesh.vertices], dtype=np.float32))
with open(path, "xb") as stream:
    np.savez(stream, positions=np.asarray(frames), faces=faces, fps=scene.render.fps / scene.render.fps_base)
