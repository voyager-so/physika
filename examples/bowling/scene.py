# SPDX-License-Identifier: MIT
from settings import tiny
import bpy as b
from math import sin, cos, pi

s = b.context.scene
n = 4 if tiny else 101
r = 0.55
s.render.fps = 96
s.frame_end = 577


def lathe(name, p, k):
    m = b.data.meshes.new(name)
    v = [(a * cos(2 * pi * i / k), a * sin(2 * pi * i / k), z) for z, a in p for i in range(k)]
    f = [
        (j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i)
        for j in range(len(p) - 1)
        for i in range(k)
    ]
    m.from_pydata(v, [], [tuple(reversed(range(k)))] + f + [tuple(range(len(v) - k, len(v)))])
    return m


def obj(name, m, pos):
    o = b.data.objects.new(name, m)
    s.collection.objects.link(o)
    o.location = pos
    return o


m = lathe(
    "Pin",
    [
        (z * 0.001 - 0.15, a * 0.001)
        for z, a in [
            (0, 26),
            (35, 42),
            (85, 59),
            (115, 60),
            (145, 56),
            (318, 32),
            (343, 32),
            (367, 26),
            (381, 8),
        ]
    ],
    16,
)
for j in range(n):
    for i in range(j + 1):
        obj("P%06d" % (j * (j + 1) // 2 + i), m, ((i - j * 0.5) * 0.228, j * 0.228 * 0.8660254, 0.1502))
b.ops.object.select_all(action="SELECT")
b.context.view_layer.objects.active = s.objects[0]
b.ops.rigidbody.objects_add(type="ACTIVE")
for o in s.objects:
    a = o.rigid_body
    a.mass = 1.55
    a.collision_shape = "CONVEX_HULL"
    a.use_margin = True
    a.collision_margin = 0
    a.use_start_deactivated = True
    a.friction = 0.32
    a.restitution = 0.48


def body(o, t, shape):
    b.context.view_layer.objects.active = o
    b.ops.rigidbody.object_add(type=t)
    a = o.rigid_body
    a.collision_shape = shape
    a.use_margin = True
    a.collision_margin = 0
    return a


b.ops.mesh.primitive_cube_add(location=(0, 55, -0.5))
floor = b.context.object
floor.scale = (80, 85, 0.5)
a = body(floor, "PASSIVE", "BOX")
a.friction = 0.24
a.restitution = 0.26
for h in [0] + [i * j for i in range(1, 9) for j in [-1, 1]]:
    b.ops.mesh.primitive_uv_sphere_add(radius=r)
    o = b.context.object
    o.name = "Ball%02d" % (0 if not h else 2 * abs(h) - (h < 0))
    a = body(o, "ACTIVE", "SPHERE")
    a.mass = 7.2 * (r / 0.108) ** 3
    a.friction = 0.28
    a.restitution = 0.52
    a.linear_damping = 0.005
    a.angular_damping = 0.01
    for f in range(1, 13):
        o.location = (h * 1.28 + 0.034, (f - 145) * 10 / 96 - 0.5 - 0.22 * abs(h), r + 0.0002)
        o.rotation_euler.x = -10 * f / 96 / r
        for k in ["location", "rotation_euler"]:
            o.keyframe_insert(k, frame=f)
    for f in [1, 12, 13]:
        a.kinematic = f < 13
        o.keyframe_insert("rigid_body.kinematic", frame=f)
w = s.rigidbody_world
w.point_cache.frame_end = s.frame_end
w.substeps_per_frame = 4
w.solver_iterations = 10
s.frame_set(1)
