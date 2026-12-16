# SPDX-License-Identifier: MIT
import bpy as b
from math import cos, pi, sin
from mathutils import Vector

s = b.context.scene
s.render.fps = 288
s.frame_end = 1441


def part(name, x, z, w, h, d, m=0, a=0, y=0, p=None, shape="BOX", roll=0):
    if shape == "SPHERE":
        b.ops.mesh.primitive_uv_sphere_add(radius=w / 2, segments=64, ring_count=32)
    elif shape == "CYLINDER":
        b.ops.mesh.primitive_cylinder_add(vertices=80, radius=w / 2, depth=d)
        roll = pi / 2
    else:
        b.ops.mesh.primitive_cube_add(size=1)
        o = b.context.object
        for u in o.data.vertices:
            u.co = Vector((u.co.x * w, u.co.y * d, u.co.z * h))
    o = b.context.object
    o.name = name
    o.parent = p
    o.location = x, y, z
    o.rotation_euler = roll, a, 0
    b.ops.rigidbody.object_add(type="ACTIVE" if m or p else "PASSIVE")
    r = o.rigid_body
    r.mass = m or 0.01
    r.collision_shape = shape
    r.use_margin = True
    r.collision_margin = 0
    r.friction = 0.52
    r.restitution = 0.04
    if shape == "COMPOUND":
        o.hide_render = True
    return o


def axle(n, x, z, m, y=0):
    o = part(n, x, z, 0.01, 0.01, 0.01, m, y=y, shape="COMPOUND")
    stand = part("Post", x, z / 2, 0.032, z, 0.036, y=y + 0.185)
    b.ops.object.empty_add(location=(x, y, z), rotation=(pi / 2, 0, 0))
    b.ops.rigidbody.constraint_add()
    c = b.context.object.rigid_body_constraint
    c.type = "HINGE"
    c.object1 = stand
    c.object2 = o
    return o


def ball(x, z, m, y=0):
    return part("Ruby", x, z, 0.068, 0, 0, m, y=y, shape="SPHERE")


part("Bench", 0.2, -0.046, 3.8, 0.092, 1.3)
part("Bridge", -0.48, 0.196, 0.88, 0.032, 0.14)
part("Run", -1.15, 0.33, 0.60, 0.024, 0.11, a=0.21)
one = ball(-1.40, 0.449, 0.41)
ds = [part("Tile", -0.831 + i * 0.064, 0.2972, 0.021, 0.17, 0.082, 0.089) for i in range(12)]
H = axle("Hammer", 0, 0.16, 0.25)
part("Handle", 0, 0.086, 0.026, 0.175, 0.038, p=H)
part("Mallet", -0.031, 0.178, 0.089, 0.064, 0.068, p=H)
part("Arm", 0.072, 0, 0.145, 0.010, 0.03, p=H)
part("Rest", -0.022, 0.193, 0.017, 0.018, 0.04)


# 7 vertical links, inner length .048, bar .008, pin diameter .012
def pin(o, x):
    part("Pin", x, 0, 0.012, 0, 0.136, y=-0.065, p=o, shape="CYLINDER")
    part("Cap", x, 0, 0.028, 0, 0.008, y=-0.131, p=o, shape="CYLINDER")


pin(H, 0.14)
links = []
for i in range(7):
    L = part("Link", 0.14, 0.178 + i * 0.048, 0.01, 0.01, 0.01, 0.002, y=-0.097, shape="COMPOUND")
    links.append(L)
    if i % 2:
        L.rotation_euler.z = pi / 2
    for j in [-1, 1]:
        part("Rod", 0.018 * j, 0, 0.008, 0.052, 0.008, p=L)
        part("End", 0, 0.028 * j, 0.044, 0.008, 0.008, p=L)
gears = []
for k in range(2):
    G = axle("Wheel", 0.30 + 0.202 * k, 0.484, 0.092)
    gears.append(G)
    part("Drum", 0, 0, 0.176, 0, 0.032, p=G, shape="CYLINDER")
    for i in range(16):
        t = (i + k * 0.5) * pi / 8
        part(
            "Tooth", 0.097 * cos(t), 0.097 * sin(t), 0.023, 0.015, 0.031, a=-t, p=G
        ).rigid_body.friction = 0.12
A, B = gears
part("Lever", -0.08, 0, 0.18, 0.021, 0.016, p=A, y=-0.032)
pin(A, -0.16)
# Offset gate lifts as the output gear turns clockwise.
part("Stop", 0.468, 0.35, 0.026, 0.032, 0.024, y=0.045)
part("Latch", -0.059, -0.076, 0.018, 0.155, 0.02, p=B, y=0.045)
part("Bar", -0.059, -0.151, 0.018, 0.024, 0.083, p=B, y=0.093)
part("Chute", 0.446, 0.29, 0.38, 0.018, 0.088, y=0.097, a=0.11)
two = ball(0.399, 0.339, 0.36, 0.097)
S = axle("Balance", 0.827, 0.145, 0.14, 0.097)
part("Plank", 0, 0, 0.422, 0.022, 0.113, p=S)
part("Foot", 0.99, 0.067, 0.044, 0.134, 0.105, y=0.097)
for j in [-1, 1]:
    part("Cup", -0.148 + j * 0.059, 0.055, 0.009, 0.09, 0.113, p=S)
    part("Lip", -0.148, 0.036, 0.114, 0.05, 0.008, p=S, y=0.052 * j)
part("Weight", 0.127, 0.052, 0.084, 0.082, 0.08, p=S)
part("Shelf", 1.251, 0.078, 0.418, 0.156, 0.15, y=0.097)
for j in [-1, 1]:
    part("Rail", 0.446, 0.303, 0.38, 0.023, 0.007, y=0.097 + j * 0.042, a=0.11)
tower = []
for j in range(8):
    for i in range(4 - j % 2):
        tower.append(
            part(
                "Brick",
                1.016 + 0.060 * (i + 0.5 * (j % 2)),
                0.184 + j * 0.0541,
                0.059,
                0.054,
                0.069,
                0.024,
                y=0.097,
            )
        )
w = s.rigidbody_world
w.substeps_per_frame = 3
w.solver_iterations = 30
w.point_cache.frame_end = s.frame_end
