# SPDX-License-Identifier: MIT
from settings import tiny, subset
import bpy as b
from math import cos, floor, sin, tau

n = 1 if tiny or subset else 16
s = b.context.scene
s.frame_end = 80


def box(d, kind):
    b.ops.mesh.primitive_cube_add(size=1)
    o = b.context.object
    o.scale = d
    b.ops.object.transform_apply(location=False, rotation=False, scale=True)
    b.ops.rigidbody.object_add(type=kind)
    r = o.rigid_body
    r.collision_shape = "BOX"
    r.use_margin = True
    r.collision_margin = 0
    r.friction = 0.65
    r.restitution = 0.04
    r.mass = 0.014
    return o


floor = box((32, 24, 0.2), "PASSIVE")
floor.location.z = -0.1
base = box((0.011, 0.03, 0.06), "ACTIVE")
w = s.rigidbody_world
w.point_cache.frame_end = s.frame_end
w.substeps_per_frame = 12
j = 0
for k in range(n):
    x = (k % 4 - 1.5) * 4.45 + (k // 4 % 2) * 2.225
    y = (k // 4 - 1.5) * 3.86
    for i in range(3 if tiny else 74):
        R = 0.25 + 0.026 * i
        count = 32 * 2 ** sum(i >= a for a in (8, 26, 62))
        for h in range(count):
            t = tau * (h + 0.5) / count + k * 0.17
            o = base if not j else base.copy()
            if j:
                s.collection.objects.link(o)
            o.name = f"d{j:06}"
            o.rotation_euler = (0, 0.48 if not i else 0, t)
            o.location = x + R * cos(t), y + R * sin(t), 0.03003 if i else 0.02921
            o.rigid_body.use_start_deactivated = bool(i)
            j += 1
print("COUNT", j, flush=True)
