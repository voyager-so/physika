# SPDX-License-Identifier: MIT
import bpy as b
import random
from mathutils import Vector
from settings import tiny
import physika as v

s = b.context.scene
b.ops.object.select_all(action="SELECT")
b.ops.object.delete()
s.frame_end = 144
random.seed(31)


def mat(n, c, m=0, r=0.56):
    a = b.data.materials.new(n)
    a.use_nodes = True
    p = a.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*c, 1)
    p.inputs["Metallic"].default_value = m
    p.inputs["Roughness"].default_value = r
    return a


stone = mat("Cast", (0.35, 0.31, 0.26))
glass = [
    mat("Bronze", (0.04 + i * 0.01, 0.09 + i * 0.015, 0.115 + i * 0.015), 0.78, 0.14) for i in range(4)
]


def box(n, p, d, a, kind="ACTIVE"):
    b.ops.mesh.primitive_cube_add(size=1, location=p)
    o = b.context.object
    o.name = n
    for vert in o.data.vertices:
        for j in range(3):
            vert.co[j] *= d[j]
    o.data.materials.append(a)
    if kind:
        b.ops.rigidbody.object_add(type=kind)
        q = o.rigid_body
        q.collision_shape = "BOX"
        q.mass = 2350 * d[0] * d[1] * d[2]
        q.friction = 0.55
        q.use_margin = True
        q.collision_margin = 0.001
    return o


box("Road", (0, 0, -0.5), (300, 300, 1), mat("Tar", (0.058, 0.054, 0.05)), "PASSIVE")
for x in [-34, 0, 34]:
    for y in [-34, 0, 34]:
        if (not x and not y) or (x == 34 and y == -34):
            continue
        h = random.choice([10, 14, 18, 24]) if y <= 0 else random.choice([31, 42, 50])
        box("Block", (x, y, h / 2), (20, 20, h), stone, "PASSIVE")
sources = []
templates = {}


def part(n, p, d, k, a=stone):
    if n not in templates:
        o = box(n, p, d, a, None)
        before = set(s.objects)
        sources.append(o)
        v.fracture(
            o, count=k, seed=19 + len(templates), material="glass" if n.startswith("Pane") else "concrete"
        )
        group = set(s.objects) - before
        templates[n] = (Vector(p), sorted(group, key=lambda x: x.name))
        return
    origin, group = templates[n]
    copies = {}
    for o in group:
        a = o.copy()
        s.collection.objects.link(a)
        a.location += Vector(p) - origin
        copies[o] = a
    for a in copies.values():
        j = a.rigid_body_constraint
        if j:
            j.object1, j.object2 = copies[j.object1], copies[j.object2]


for level in range(2 if tiny else 20):
    z = level * 3.25
    for x in [-8, 0, 8]:
        for y in [-8, 0, 8]:
            if x or y:
                part("Pier", (x, y, z + 1.475), (0.78, 0.78, 2.95), 12)
    part("Deck", (0, 0, z + 3.10), (18, 18, 0.30), 58)
    for sign in [-1, 1]:
        part("Core", (sign * 1.5, 0, z + 1.475), (0.32, 3.6, 2.95), 18)
        for i in range(8):
            u = (i - 3.5) * 2.25
            for flip in range(2):
                if level == 0:
                    continue
                p, d = ((u, sign * 8.83, z + 1.475), (2.22, 0.032, 2.93))
                if flip:
                    p, d = (p[1], p[0], p[2]), (d[1], d[0], d[2])
                shade = (i + level // 4) % 2
                part("Pane%d%d" % (flip, shade), p, d, 6, glass[shade])
    print("LEVEL", level, flush=True)

w = s.rigidbody_world
w.substeps_per_frame = 4
w.solver_iterations = 15
w.point_cache.frame_end = s.frame_end
for source in sources:
    v.debris(source, amount=0.025)

# Dust from the concrete supports. Keep each five-storey section separate
# for compositing. Decks and glass contribute rigid fragments and chips.
sections = {}
for obj in w.constraints.all_objects:
    joint = obj.rigid_body_constraint
    if joint and joint.use_breaking:
        for piece in (joint.object1, joint.object2):
            if piece.name.startswith(("Core", "Pier")):
                sections.setdefault(int(piece.location.z / (5 * 3.25)), set()).add(piece)
for section, pieces in sorted(sections.items()):
    v.smoke(
        sorted(pieces, key=lambda o: o.name),
        name=f"Supports {section + 1}",
        voxel=0.48,
        amount=8,
        turbulence=6,
    )
