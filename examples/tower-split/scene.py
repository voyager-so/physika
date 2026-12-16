# SPDX-License-Identifier: MIT
from settings import tiny
import bpy as b
import random
import math
from mathutils import Vector

random.seed(712)
s = b.context.scene
s.frame_end = 144
b.ops.mesh.primitive_cube_add()
floor = b.context.object
floor.name = "ground"
floor.scale = (100, 100, 0.5)
floor.location.z = -0.5
b.ops.rigidbody.object_add(type="PASSIVE")
floor.rigid_body.collision_shape = "BOX"
floor.rigid_body.friction = 0.8
b.ops.mesh.primitive_uv_sphere_add(radius=0.84)
ball = b.context.object
ball.name = "iron"
b.ops.rigidbody.object_add()
r = ball.rigid_body
r.kinematic = True
r.mass = 17400
r.collision_shape = "SPHERE"
r.friction = 0.5
for i, x in enumerate([-9.7, -5, 0, 5, 9.7]):
    driver = ball if i == 0 else ball.copy()
    if i:
        driver.animation_data_clear()
        s.collection.objects.link(driver)
    driver.name = "iron" + str(i)
    for f in range(1, 145):
        t = (f - 22 - i * 1.5) / 24
        y = -5.84 + 12 * t
        if y > 8:
            y = 8 + 6 * (1 - math.exp(-(y - 8) / 6))
        driver.location = (x, y, 0.84)
        driver.keyframe_insert(data_path="location", frame=f)
s.frame_set(1)
b.ops.object.empty_add()
joint = b.context.object
b.ops.rigidbody.constraint_add()
w = s.rigidbody_world
w.substeps_per_frame = 10
w.solver_iterations = 15
w.point_cache.frame_end = 144
count = links = 0


def connect(o, p, k):
    global links
    j = joint if not links else joint.copy()
    if links:
        s.collection.objects.link(j)
    links += 1
    j.location = (o.location + p.location) * 0.5 if p != floor else (o.location.x, o.location.y, 0)
    c = j.rigid_body_constraint
    c.type = "FIXED"
    c.object1 = o
    c.object2 = p
    c.use_breaking = True
    c.breaking_threshold = k * random.uniform(0.88, 1.12)
    c.disable_collisions = True


def piece(kind, poly, axis, h, d):
    global count
    verts = [
        Vector((x, y, z) if axis == 2 else (x, z, y) if axis == 1 else (z, x, y))
        for z in [h, h + d]
        for x, y in poly
    ]
    m = len(poly)
    center = sum(verts, Vector()) / len(verts)
    faces = [list(reversed(range(m))), list(range(m, 2 * m))] + [
        (i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)
    ]
    if axis == 1:
        faces = [list(reversed(f)) for f in faces]
    mesh = b.data.meshes.new(kind)
    mesh.from_pydata([(v - center) * 0.996 for v in verts], [], faces)
    o = ball.copy()
    o.animation_data_clear()
    o.data = mesh
    o.location = center
    o.name = kind + str(count)
    s.collection.objects.link(o)
    count += 1
    r = o.rigid_body
    r.kinematic = False
    r.collision_shape = "CONVEX_HULL"
    r.use_deactivation = True
    r.use_start_deactivated = False
    r.use_margin = False
    r.collision_margin = 0
    r.friction = 0.77
    r.restitution = 0.055
    r.mass = (
        2350
        * d
        * abs(sum(x * poly[(i + 1) % m][1] - y * poly[(i + 1) % m][0] for i, (x, y) in enumerate(poly)))
        / 2
    )
    return o


def panel(kind, axis, h, d, x, y, width, height, n, m, k, tri=False):
    pts = {
        (i, j): (
            x + width * (i + (random.uniform(-0.18, 0.18) if 0 < i < n else 0)) / n,
            y + height * (j + (random.uniform(-0.18, 0.18) if 0 < j < m else 0)) / m,
        )
        for i in range(n + 1)
        for j in range(m + 1)
    }
    cells = {}
    for i in range(n):
        for j in range(m):
            q = [pts[i, j], pts[i + 1, j], pts[i + 1, j + 1], pts[i, j + 1]]
            if tri:
                flip = random.randrange(2)
                q = q[flip:] + q[:flip]
                a = piece(kind, q[:3], axis, h, d)
                z = piece(kind, [q[0], q[2], q[3]], axis, h, d)
                connect(a, z, k * 1.35)
                L, R, B, T = (z, a, z, a) if flip else (z, a, a, z)
            else:
                L = R = B = T = piece(kind, q, axis, h, d)
            if i and (not tri or i % 12):
                connect(L, cells[i - 1, j][1], k)
            if j and (not tri or j != 12):
                connect(B, cells[i, j - 1][3], k)
            cells[i, j] = (L, R, B, T)
    return cells


levels = 1 if tiny else 7
prev = None
for level in range(levels):
    z = level * 3
    slab = panel(
        "deck", 2, z + 2.74, 0.26, -10, -5, 20, 10, 6 if tiny else 48, 4 if tiny else 25, 105, True
    )

    def tie(o, grid, k):
        if grid is None:
            connect(o, floor, k)
            return
        i = int((o.location.x + 10) * 2.4)
        j = int((o.location.y + 5) * 2.5)
        for p in sorted(set(grid[i, j]), key=lambda a: a.name):
            connect(o, p, k)

    for x in [-9.7, -5, 0, 5, 9.7]:
        for y in [-4.7, 0, 4.7]:
            col = panel("pier", 1, y - 0.28, 0.56, x - 0.28, z, 0.56, 2.74, 1, 7, 230)
            if level == 0:
                tie(col[0, 0][0], prev, 1100)
    for axis, coord, ends in [
        (1, -4.96, [-9.7, -5, 0, 5, 9.7]),
        (1, 4.78, [-9.7, -5, 0, 5, 9.7]),
        (0, -9.96, [-4.7, 0, 4.7]),
        (0, 9.78, [-4.7, 0, 4.7]),
    ]:
        for idx, (l, u) in enumerate(zip(ends, ends[1:])):
            full = axis == 0 and idx == 1
            if level == 0:
                continue
            for start, H, m in [(0, 2.74, 7)] if full else [(0, 0.89, 2), (2.36, 0.38, 1)]:
                wall = panel("wall", axis, coord, 0.18, l + 0.28, z + start, u - l - 0.56, H, 10, m, 135)
                for i in range(10):
                    if start == 0:
                        tie(wall[i, 0][0], prev, 400)
                    if start:
                        tie(wall[i, m - 1][0], slab, 400)
    prev = slab
    print(level, count, links, flush=True)
s.frame_set(1)
import numpy as np

scene = s
world = scene.rigidbody_world
objects = sorted(world.collection.all_objects, key=lambda o: o.name)
columns = [o for o in objects if o.name.startswith("pier")]
decks = [o for o in objects if o.name.startswith("deck")]
joints = [o for o in world.constraints.all_objects if o.rigid_body_constraint]
if not tiny:
    assert (len(columns), len(decks), len(joints)) == (735, 16800, 30809)
assert not world.point_cache.is_baked

# Effective section capacities for this sensitivity study. The solver
# itself has no knowledge of storeys, rebar or these multipliers.
for obj in joints:
    joint = obj.rigid_body_constraint
    # The filmed base building already reinforced non-foundation joints.
    if joint.object2.name != "ground":
        joint.breaking_threshold *= (
            9
            if joint.object1.name.startswith("deck")
            else 6
            if joint.object1.name.startswith("pier")
            else 4
        )
    joint.breaking_threshold *= 5 if joint.object1.name.startswith("wall") else 10

column_xyz = np.array([o.location[:] for o in columns])
deck_xyz = np.array([o.location[:] for o in decks])
count = 0
for column, (x, y, z) in zip(columns, column_xyz):
    if z % 3 < 2.5:
        continue
    floor = round(z / 3) * 3
    ends = [column]
    if floor < levels * 3:
        above = np.linalg.norm(column_xyz - [x, y, floor + 0.19], axis=1).argmin()
        ends.append(columns[above])
    distance = np.linalg.norm(deck_xyz - [x, y, floor - 0.13], axis=1)
    for end in ends:
        for idx in np.argsort(distance)[:6]:
            tie = joints[0].copy()
            tie.name = f"Tie{count:04}"
            scene.collection.objects.link(tie)
            tie.location = (end.location + decks[idx].location) / 2
            joint = tie.rigid_body_constraint
            joint.object1, joint.object2 = end, decks[idx]
            joint.breaking_threshold = 2000
            count += 1

b.context.view_layer.update()
if not tiny:
    assert count == 1170
if not tiny:
    assert sum(o.rigid_body_constraint is not None for o in world.constraints.all_objects) == 31979
