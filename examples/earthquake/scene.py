# SPDX-License-Identifier: MIT
from settings import tiny, subset
import bpy as b
import random
import numpy as np
from math import exp, pi, sin

random.seed(32)
s = b.context.scene
b.ops.object.select_all(action="SELECT")
b.ops.object.delete()
s.frame_end = 144
proto = link = None
b.ops.mesh.primitive_cube_add()
cube = b.context.object
b.ops.rigidbody.object_add()
cube.rigid_body.collision_shape = "BOX"
cube.rigid_body.use_margin = True
cube.rigid_body.collision_margin = 0
cube.rigid_body.friction = 0.8


def box(n, x, y, z, w, d, h, rho=1750):
    o = cube.copy()
    s.collection.objects.link(o)
    o.name = n
    o.scale = (w / 2, d / 2, h / 2)
    o.location = (x, y, z)
    o.rigid_body.mass = w * d * h * rho
    return o


def joint(a, c, p, force=0, angle=0):
    global link
    o = link.copy() if link else b.data.objects.new("pin", None)
    s.collection.objects.link(o)
    if not link:
        link = o
        b.context.view_layer.objects.active = o
        b.ops.rigidbody.constraint_add()
    o.location = p
    j = o.rigid_body_constraint
    j.object1 = a
    j.object2 = c
    j.disable_collisions = True
    j.use_breaking = bool(force)
    j.breaking_threshold = force / 240
    j.type = "HINGE" if angle else "FIXED"
    if angle:
        o.rotation_euler.x = pi / 2
        j.use_limit_ang_z = True
        j.limit_ang_z_lower = -angle
        j.limit_ang_z_upper = angle
    else:
        o.rotation_euler.x = 0


g = box("street", 0, 0, -0.5, 100, 100, 1)
g.rigid_body.kinematic = True


def trace(t):
    t = max(0, t - 0.85)
    env = (1 - exp(-4 * t)) * (
        0.42 * exp(-(((t - 0.57) / 0.42) ** 2))
        + exp(-(((t - 1.65) / 0.76) ** 2))
        + 0.44 * exp(-(((t - 3) / 0.85) ** 2))
    )
    return (
        np.array(
            [
                0.163 * sin(6.8 * t) + 0.036 * sin(11 * t) + 0.006 * sin(22 * t),
                0.113 * sin(8.5 * t + 0.6) + 0.022 * sin(14 * t),
                0.012 * sin(16 * t) + 0.003 * sin(27 * t),
            ]
        )
        * env
    )


a = np.array([trace(i / 24) for i in range(144)])
print("PGA", np.abs(np.diff(a, 2, axis=0) * 576 / 9.81).max(axis=0))
for f, p in enumerate(a, 1):
    g.location = p + [0, 0, -0.5]
    g.keyframe_insert("location", frame=f)
g.location = (0, 0, -0.5)
for name, X, Y, N, H, W, D, F in [
    ("brick", -3, 0, 24, 0.15, 0.36, 0.24, 2600),
    ("stone", 3.6, 2, 20, 0.3, 0.6, 0.36, 12500),
]:
    L = round(5.6 / W)
    wide = L * W
    depth = 4.2
    rows = []
    for side in range(4):
        front = side < 2
        span = wide if front else depth
        prev = []
        for k in range(2 if tiny else N):
            row = []
            z = (k + 0.5) * H
            edges = (
                [0]
                + [
                    W * (i + 0.5 * (k % 2))
                    for i in range(round(span / W))
                    if 0 < W * (i + 0.5 * (k % 2)) < span - 0.01
                ]
                + [span]
            )
            openings = []
            if front:
                if name == "brick" and 6 <= k < 18:
                    openings = [(-2.16, -0.72), (0.72, 2.16)]
                if name == "stone" and 3 <= k % 10 < 8:
                    openings = [(-2.1, -0.9), (0.9, 2.1)]
                if k * H < 2.1 - 0.01:
                    openings.append((-0.54, 0.54) if name == "brick" else (-0.6, 0.6))
            for l, r in openings:
                edges = [i for i in edges if not l < i - span / 2 < r] + [l + span / 2, r + span / 2]
            edges = sorted(set(round(i, 4) for i in edges))

            def pos(u, z):
                return (
                    (X + u, Y + side * (depth + D), z)
                    if front
                    else (X + (side - 2.5) * (wide - D), Y + D / 2 + depth / 2 + u, z)
                )

            for l, r in zip(edges, edges[1:]):
                l -= span / 2
                r -= span / 2
                m = (l + r) / 2
                if any(i < m < j for i, j in openings):
                    continue
                o = box(name, *pos(m, z), *([r - l, D, H] if front else [D, r - l, H]))
                if not k:
                    joint(g, o, pos(m, 0), F * 4)
                for i, j, q in prev:
                    overlap = min(r, j) - max(i, l)
                    if overlap > 0.001:
                        joint(
                            q,
                            o,
                            pos((min(r, j) + max(i, l)) / 2, k * H),
                            F * random.uniform(0.5, 1.5) * overlap / W,
                        )
                if row and abs(row[-1][1] - l) < 0.001:
                    joint(row[-1][-1], o, pos(l, z), F * 0.75)
                row.append((l, r, o))
            prev = row
            if front and name == "brick" and k == 5:
                for u in [-1.44, 1.44]:
                    sill = box("sill", *pos(u, 0.955), 1.42, 0.27, 0.11, 620)
                    top = box("sash", *pos(u, 2.645), 1.42, 0.22, 0.11, 620)
                    for i, j, q in row:
                        if i <= u < j:
                            joint(q, sill, pos(u, 0.9), 5000)
                    for du in [-0.64, 0, 0.64]:
                        post = box("jamb", *pos(u + du, 1.8), 0.10, 0.18, 1.58, 620)
                        for obj, h in [(sill, 1.01), (top, 2.59)]:
                            joint(obj, post, pos(u + du, h), 0, 0.42)
    for i in range(12):
        box(
            "tile",
            X + (i - 5.5) * wide / 12,
            Y + (depth + D) / 2,
            N * H + 0.08,
            wide / 12,
            depth + 2 * D + 0.34,
            0.16,
            630,
        )
for X, Y, wood in [(-9.6, 2, True), (10, -0.7, False)]:
    base = g
    for k in range(2 if wood else 3):
        z = k * 2.92
        slab = box("deck" if wood else "cement", X, Y + 2, z + 2.81, 5.65, 4.8, 0.22, 530 if wood else 2200)
        for dx in [-2.4, 0, 2.4]:
            for dy in [0, 4]:
                x = X + dx
                y = Y + dy
                r = 0.22 if wood else 0.39
                p = box("oak" if wood else "pier", x, y, z + 1.35, r, r, 2.7, 650 if wood else 2350)
                for obj, h in [(base, z), (slab, z + 2.7)]:
                    joint(
                        obj, p, (x, y, h), 0 if wood else random.uniform(65000, 185000), 0.24 if wood else 0
                    )
        base = slab
from mathutils import Matrix

meshes = {}
for obj in list(s.objects):
    if obj == cube or not obj.rigid_body:
        continue
    k = tuple(obj.scale)
    if k not in meshes:
        me = cube.data.copy()
        me.transform(Matrix.Diagonal((*k, 1)))
        meshes[k] = me
    obj.data = meshes[k]
    obj.scale = (1, 1, 1)
b.data.objects.remove(cube, do_unlink=True)
w = s.rigidbody_world
w.point_cache.frame_end = 144
w.substeps_per_frame = 10
w.solver_iterations = 30
s.frame_set(1)

import physika as v

sources = {
    o
    for link in w.constraints.all_objects
    if (j := link.rigid_body_constraint) and j.type == "FIXED" and j.use_breaking
    for o in (j.object1, j.object2)
    if not o.rigid_body.kinematic
}
# The CPU comparison exercises the rigid workload on both engines.
if not subset:
    v.smoke(sorted(sources, key=lambda o: o.name), material="debris_dust", voxel=0.15, amount=0.5)
