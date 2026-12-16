# SPDX-License-Identifier: MIT
from settings import tiny
import bpy as b
from math import cos, floor, sin, tau
from settings import subset

s = b.context.scene
s.frame_end = 150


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


floor = box((70, 40, 0.2), "PASSIVE")
floor.location.z = -0.1
base = box((0.011, 0.03, 0.06), "ACTIVE")
w = s.rigidbody_world
w.point_cache.frame_end = s.frame_end
w.substeps_per_frame = 6
import time
from layout import rows

s.render.fps = 48
j = 0
for g, cx, cy, k, i, r, n in rows(tiny):
    if tiny and i >= 3:
        break
    lanes = n
    if subset:
        lanes = n // 8 if k == 0 and g == 0 else (0 if k == 0 else round(n / 100))
    for h in range(lanes):
        t = tau * (h + 0.5) / n
        o = base if not j else base.copy()
        if j:
            s.collection.objects.link(o)
        if j % 50000 == 0:
            base = o
            base.name = f"batch{j // 50000:03}_"
        o.rotation_euler = (0, 0.48 if not i else 0, t)
        o.location = cx + r * cos(t), cy + r * sin(t), 0.03003 if i else 0.02915
        rb = o.rigid_body
        rb.use_deactivation = True
        rb.use_start_deactivated = bool(i)
        rb.linear_damping = 0.04
        rb.angular_damping = 0.1
        rb.deactivate_linear_velocity = 0.4
        rb.deactivate_angular_velocity = 0.5
        j += 1
        if j % 50000 == 0:
            print(j, time.time(), flush=True)
print("COUNT", j, flush=True)
