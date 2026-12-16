# SPDX-License-Identifier: MIT
from settings import tiny
import bpy as b
import random
from mathutils import Vector

random.seed(712)
s = b.context.scene
s.render.fps = 48
b.ops.rigidbody.world_add()
w = s.rigidbody_world
w.substeps_per_frame = 6
w.solver_iterations = 24
w.point_cache.frame_end = s.frame_end = 192
templates = {}


def body(n, p, d, m=0, c="BOX"):
    if d not in templates:
        b.ops.mesh.primitive_cube_add()
        o = b.context.object
        for v in o.data.vertices:
            v.co = Vector([a * h / 2 for a, h in zip(v.co, d)])
        b.ops.rigidbody.object_add()
        templates[d] = o
    else:
        o = templates[d].copy()
        s.collection.objects.link(o)
    o.name = n
    o.location = p
    r = o.rigid_body
    r.type = "ACTIVE" if m else "PASSIVE"
    r.mass = m or 1
    r.collision_shape = c
    r.friction = 0.55
    r.restitution = 0.13
    r.use_margin = True
    r.collision_margin = 0.0003
    return o


body("floor", (0, 4, -0.1), (40, 40, 0.2))
body("opposite", (2.75, 5, 1.12), (0.6, 18, 2.24))
cart = body("truck", (0.37, -2.5, 0.84), (0.81, 1.1, 1.66), 480)
cart.rigid_body.kinematic = True
for f in range(1, 193):
    cart.location.y = -2.5 + (f - 1) * 0.069
    cart.keyframe_insert("location", frame=f)
# Independent removable front stanchions supporting shelf ends via narrow brackets.
sizes = [
    (0.084, 0.084, 0.142, 0.51),
    (0.094, 0.094, 0.257, 0.92),
    (0.193, 0.072, 0.251, 0.39),
    (0.098, 0.098, 0.15, 0.62),
    (0.13, 0.105, 0.208, 0.45),
]
for i in range(1 if tiny else 6):
    y = i * 1.45
    body("back", (-0.594, y, 1.16), (0.04, 1.44, 2.32))
    for j in [-1, 1]:
        post = body("post", (-0.012, y + j * 0.674, 1.157), (0.088, 0.061, 2.312), 6)
    for k in range(2 if tiny else 7):
        z = 0.158 + k * 0.311
        # decks rest on rear rail and attach to posts with breakable clips
        body("rail", (-0.537, y, z - 0.032), (0.07, 1.42, 0.036))
        deck = body("deck", (-0.318, y, z), (0.504, 1.429, 0.026), 5)
        for j in [-1, 1]:
            post = min(
                (o for o in w.collection.objects if o.name.startswith("post")),
                key=lambda o: abs(o.location.y - y - j * 0.674),
            )
            b.ops.object.empty_add(location=(-0.061, y + j * 0.674, z))
            e = b.context.object
            b.ops.rigidbody.constraint_add()
            a = e.rigid_body_constraint
            a.type = "FIXED"
            a.object1 = post
            a.object2 = deck
            a.use_breaking = True
            a.breaking_threshold = 5.6
        t = [0, 3, 1, 2, 4, 0, 1][(k + 2 * i) % 7]
        l, h, d, m = sizes[t]
        rows = int(0.49 / (h + 0.005))
        cols = int(1.405 / (l + 0.006))
        for u in range(rows):
            for v in range(cols):
                x = -0.318 + (u - (rows - 1) / 2) * (h + 0.005)
                yy = y + (v - (cols - 1) / 2) * (l + 0.006)
                o = body(
                    "p%d%d" % (t, (i * 7 + k + v // 4) % 8),
                    (x, yy, z + 0.015 + d / 2),
                    (h, l, d),
                    m * random.uniform(0.94, 1.06),
                    "CYLINDER" if t in (0, 1, 3) else "BOX",
                )
                o.rotation_euler.z = (
                    random.uniform(-0.02, 0.02) if t in (2, 4) else random.uniform(-0.6, 0.6)
                )
s.frame_set(1)
print("COUNT", len(w.collection.objects))
