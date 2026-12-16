# SPDX-License-Identifier: MIT
import bpy as b
import math
import os
import random
from mathutils import Vector, Matrix

R = random.Random(292)
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
kit = {}
for key, names in [
    ("modular_factory_facade", ["window_tall_large_01", "window_centered_double_01"]),
    (
        "modular_urban_apartments_facade",
        ["window_centered_double_01", "window_centered_large_03", "door_centered_large_01"],
    ),
    ("street_lamp_01", ["street_lamp_01"]),
    ("jacaranda_tree", ["jacaranda_tree_LOD0"]),
]:
    b.ops.import_scene.gltf(filepath=os.path.abspath("art/" + key + "_1k.gltf"))
    for i, name in enumerate(names):
        o = b.data.objects[name]
        m = o.data
        c = sum(map(Vector, o.bound_box), Vector()) / 8
        if len(names) == 1:
            c.z = min(v[2] for v in o.bound_box)
        m.transform(Matrix.Translation(-c))
        kit[key.split("_")[1] + str(i)] = m
    for o in list(s.objects):
        b.data.objects.remove(o, do_unlink=True)


def place(key, p, rot=0, scale=1):
    o = b.data.objects.new(key, kit[key])
    s.collection.objects.link(o)
    o.location = p
    o.rotation_euler.z = rot
    o.scale = (scale,) * 3


def mat(name, rgb, metal=0, rough=0.54, tex=None):
    a = b.data.materials.new(name)
    a.use_nodes = True
    nt = a.node_tree
    p = nt.nodes.get("Principled BSDF")
    p.inputs[0].default_value = (*rgb, 1)
    p.inputs["Metallic"].default_value = metal
    p.inputs["Roughness"].default_value = rough
    if tex:
        im = nt.nodes.new("ShaderNodeTexImage")
        im.image = b.data.images.load(os.path.abspath(tex), check_existing=True)
        im.projection = "BOX"
        scale = nt.nodes.new("ShaderNodeVectorMath")
        scale.operation = "SCALE"
        scale.inputs[3].default_value = 0.22
        nt.links.new(nt.nodes.new("ShaderNodeTexCoord").outputs["Object"], scale.inputs[0])
        nt.links.new(scale.outputs[0], im.inputs[0])
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1
        mix.inputs[1].default_value = (*rgb, 1)
        nt.links.new(im.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], p.inputs[0])
    return a


steel = mat("Zinc", (0.14, 0.135, 0.13), 0.65)
tar = mat("Roof", (0.13, 0.125, 0.11))
white = mat("Paint", (0.59, 0.56, 0.47))
yellow = mat("Ochre", (0.78, 0.38, 0.064))
pave = mat("Pavers", (0.67, 0.65, 0.61), tex="art/concrete_pavement.jpg")
walls = [
    mat("Plaster", c, tex="cast.jpg")
    for c in [(1, 0.94, 0.78), (0.62, 0.55, 0.47), (0.7, 0.29, 0.15), (0.36, 0.37, 0.37), (1.3, 1.29, 1.22)]
]
glass = [
    mat("Tint", (0.035 + i * 0.018, 0.064 + i * 0.018, 0.085 + i * 0.016), 0.74, 0.19) for i in range(5)
]
verts = []
faces = []
ids = []
mats = []


def block(x, y, z, w, d, h, a):
    if a not in mats:
        mats.append(a)
    k = len(verts)
    verts.extend(
        (x + i * w / 2, y + j * d / 2, z + l * h / 2)
        for l in [-1, 1]
        for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    )
    for f in [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]:
        faces.append(tuple(k + i for i in f))
        ids.append(mats.index(a))


rng = random.Random(31)
heights = {
    (x, y): rng.choice([10, 14, 18, 24] if y <= 0 else [31, 42, 50])
    for x in (-34, 0, 34)
    for y in (-34, 0, 34)
    if (x, y) not in [(0, 0), (34, -34)]
}
for x in range(-238, 171, 34):
    for y in range(-102, 239, 34):
        if (x == y == 0) or (x > 0 and y < 0):
            continue
        near = max(abs(x), abs(y)) <= 34
        if near:
            # Matches the passive shells in sim.py
            h = heights[x, y]
        else:
            h = R.randint(3, 22) * 3
        w = 20 if near else R.uniform(16, 24)
        a = R.choice(walls)
        style = R.randrange(5)
        block(x, y, h / 2, w + 0.02, w + 0.02, h, a)
        block(x, y, 0.09, w + 4, w + 4, 0.18, pave)
        block(x, y, h, w + 0.32, w + 0.32, 0.22, tar)
        for i in range(R.randint(2, 6)):
            u = x + R.uniform(-6, 6)
            v = y + R.uniform(-6, 6)
            d = R.uniform(1.2, 3.5)
            block(u, v, h + d * 0.45, d, 2, d * 0.9, steel)
            block(u, v, h + d * 0.9, d + 0.1, 2.1, 0.09, white)
            for j in range(4):
                block(u, v - 1.01, h + 0.32 + j * 0.15, d * 0.76, 0.04, 0.08, tar)
        for side in range(4):
            ang = side * math.pi / 2

            def pos(u, z, off=0):
                return (
                    x + u * math.cos(ang) + (w / 2 + off) * math.sin(ang),
                    y + u * math.sin(ang) - (w / 2 + off) * math.cos(ang),
                    z,
                )

            def detail(u, z, off, l, d, t, m):
                block(*pos(u, z, off), *((d, l) if side % 2 else (l, d)), t, m)

            detail(0, h + 0.28, 0, w + 0.32, 0.25, 0.54, a)
            if near:
                for u in (-8, 7):
                    place("lamp0", pos(u, 0.18, 1.7), ang, 1.24)
                if side != 3 or x != 34:
                    place("tree0", pos(R.uniform(-5, 4), 0.18, 1.3), R.random() * 6, R.uniform(0.29, 0.45))
            n = R.choice([6, 7, 8]) if not near else 6
            for z in range(2, int(h), 3):
                if z + 1 > h:
                    continue
                if style in (0, 3):
                    detail(0, z - 1.36, 0.07, w + 0.3, 0.28, 0.23, walls[0])
                for j in range(n):
                    u = w * ((j + 0.5) / n - 0.5)
                    if near:
                        key = ["factory0", "urban1", "urban0", "factory1", "urban0"][style]
                        if z == 2 and j == 2:
                            key = "urban2"
                        place(key, pos(u, z if key != "urban2" else 1.4, 0.14), ang)
                        detail(u, z - 1.15, 0.16, 2.74, 0.38, 0.105, walls[0])
                        if style in (1, 4) and j % 3 == 1 and z > 2:
                            detail(u, z - 1.3, 0.46, 3, 0.96, 0.17, walls[1])
                            for q in range(10):
                                detail(u - 1.35 + 0.3 * q, z - 0.78, 0.91, 0.036, 0.04, 1, steel)
                            detail(u, z - 0.28, 0.91, 3, 0.06, 0.07, steel)
                    else:
                        detail(
                            u,
                            z,
                            0.04,
                            w / n * (0.94 if style < 2 else 0.64),
                            0.09,
                            2.16 if style < 3 else 1.64,
                            R.choice(glass),
                        )
for j in (-51, -17, 17, 51):
    for i in range(-130, 150, 5):
        if abs((i + 17) % 34 - 17) > 11:
            continue
        for off in (-0.11, 0.11):
            block(i, j + off, 0.009, 4.96, 0.083, 0.01, yellow)
            block(j + off, i, 0.009, 0.083, 4.96, 0.01, yellow)
    for k in (-34, 0, 34):
        for sign in (-1, 1):
            for t in range(-5, 6):
                block(k + sign * 10, j + t * 0.8, 0.014, 2, 0.38, 0.012, white)
                block(j + t * 0.8, k + sign * 10, 0.014, 0.38, 2, 0.012, white)
mesh = b.data.meshes.new("District")
mesh.from_pydata(verts, [], faces)
for a in mats:
    mesh.materials.append(a)
mesh.polygons.foreach_set("material_index", ids)
s.collection.objects.link(b.data.objects.new("District", mesh))
rubber = mat("Rubber", (0.012, 0.011, 0.01))
red = mat("Rear", (0.43, 0.008, 0.002), 0.32)


def car(x, y, ang, paint):
    base = Matrix.Translation((x, y, 0)) @ Matrix.Rotation(ang, 4, "Z")
    for lower, upper, color in [
        ((0.24, 1.8, 0.72), (0.5, 2.23, 0.91), paint),
        ((0.5, 2.23, 0.91), (0.91, 2.12, 0.86), paint),
        ((0.91, 1.52, 0.84), (1.43, 0.88, 0.68), glass[0]),
        ((1.43, 0.88, 0.68), (1.48, 0.84, 0.63), paint),
    ]:
        vs = []
        for z, l, d in (lower, upper):
            vs.extend(
                [
                    (i * l, j * d, z)
                    for i, j in [
                        (-1, -0.8),
                        (-0.91, -1),
                        (0.91, -1),
                        (1, -0.8),
                        (1, 0.8),
                        (0.91, 1),
                        (-0.91, 1),
                        (-1, 0.8),
                    ]
                ]
            )
        m = b.data.meshes.new("Body")
        m.from_pydata(
            vs,
            [],
            [tuple(reversed(range(8))), tuple(range(8, 16))]
            + [(i, (i + 1) % 8, (i + 1) % 8 + 8, i + 8) for i in range(8)],
        )
        o = b.data.objects.new("Body", m)
        s.collection.objects.link(o)
        o.matrix_world = base
        m.materials.append(color)
        mod = o.modifiers.new("Edge", "BEVEL")
        mod.width = 0.048
        mod.segments = 3
    for i in [-1, 1]:
        for j in [-1, 1]:
            for d, r, a in [(0.83, 0.34, rubber), (0.94, 0.214, steel)]:
                b.ops.mesh.primitive_cylinder_add(vertices=24, radius=r, depth=0.2 if d < 0.9 else 0.035)
                o = b.context.object
                o.matrix_world = (
                    base
                    @ Matrix.Translation((i * 1.42, j * d, 0.35))
                    @ Matrix.Rotation(math.pi / 2, 4, "X")
                )
                o.data.materials.append(a)
            b.ops.mesh.primitive_cube_add(size=1)
            o = b.context.object
            o.matrix_world = base @ Matrix.Translation((i * 2.18, j * 0.51, 0.72))
            o.scale = (0.08, 0.37, 0.13)
            o.data.materials.append(red if i < 0 else white)


for x, y, ang in [
    (21, -36, 1.57),
    (21, -29, 1.57),
    (-13, -33, -1.57),
    (-13, -40, -1.57),
    (-34, -13, 0),
    (32, 13, 3.14),
    (37, 13, 3.14),
    (21, 32, 1.57),
    (-13, 35, 1.57),
]:
    car(
        x,
        y,
        ang,
        mat(
            "Enamel",
            R.choice([(0.48, 0.47, 0.43), (0.15, 0.2, 0.24), (0.034, 0.035, 0.04), (0.38, 0.062, 0.03)]),
            0.55,
            0.24,
        ),
    )
b.ops.file.pack_all()
b.ops.wm.save_as_mainfile(filepath=os.path.abspath("district.blend"), compress=True)
