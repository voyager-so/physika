# SPDX-License-Identifier: MIT
import bpy as b
import random
import math

s = b.context.scene
s = b.context.scene
s.render.fps = 192
s.frame_end = 1020
r = random.Random(439).uniform
blocks = []


def box(name, p, d, mode="ACTIVE", yaw=0):
    b.ops.mesh.primitive_cube_add(size=1, location=p)
    o = b.context.object
    o.name = name
    o.dimensions = d
    b.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.rotation_euler.z = yaw
    b.ops.rigidbody.object_add(type=mode)
    a = o.rigid_body
    a.collision_shape = "BOX"
    a.use_margin = True
    a.collision_margin = 0
    a.mass = math.prod(d) * 620
    a.friction = 0.36 if mode == "ACTIVE" else 0.62
    a.restitution = 0.21
    a.linear_damping = 0.04
    a.angular_damping = 0.08
    return o


box("desk", (0, 0, -0.025), (2, 1.6, 0.05), "PASSIVE")
z = 0
for i in range(18):
    heights = []
    for j in range(-1, 2):
        h = 0.015 + r(-0.00009, 0.00009)
        if i == 13:
            h = [0.01532, 0.015, 0.01499][j + 1]
        heights.append(h)
        x = j * 0.02542 + r(-0.00012, 0.00012)
        y = r(-0.00033, 0.00033)
        blocks.append(
            box(
                "piece%02d" % len(blocks),
                (*((x, y) if i % 2 else (y, x)), z + h / 2),
                (0.075 + r(-0.00025, 0.00025), 0.025 + r(-0.0001, 0.0001), h),
                yaw=i % 2 * math.pi / 2 + r(-0.002, 0.002),
            )
        )
    z += max(heights) + 0.000012
rod = box("prod", (0, 0.24, 0.20), (0.007, 0.85, 0.007), "PASSIVE")
rod.rigid_body.kinematic = True
for t, i, j in [(48, 13, -1), (159, 9, 0), (268, 5, 0), (377, 5, -1)]:
    for f, y in [(-25, 0.095), (-7, 0.046), (0, 0.0375), (17, -0.042), (21, -0.043), (40, 0.093)]:
        rod.location = (j * 0.02542, y + 0.425, (i + 0.5) * 0.0151)
        rod.keyframe_insert("location", frame=2 * (t + f))
w = s.rigidbody_world
w.substeps_per_frame = 3
w.solver_iterations = 45
w.point_cache.frame_end = s.frame_end
s.frame_set(1)
