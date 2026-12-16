# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy as b
import os
import time
import random
from mathutils import Vector
from math import cos, dist, pi, sin

random.seed(18)

s = b.context.scene


def tex(tree, n):
    return tree.nodes.new("ShaderNode" + n)


def mat(n, c, m=0, r=0.34, wood=False):
    a = b.data.materials.new(n)
    a.use_nodes = True
    t = a.node_tree
    bs = t.nodes.get("Principled BSDF")
    l = t.links.new
    bs.inputs["Base Color"].default_value = (*c, 1)
    bs.inputs["Metallic"].default_value = m
    uv = tex(t, "TexCoord")
    v = uv.outputs["Object"]
    if wood:
        vec = tex(t, "VectorMath")
        vec.operation = "SCALE"
        vec.inputs[3].default_value = 1 if n == "Oak" else 3
        l(v, vec.inputs[0])
        for k in ["diff", "rough", "nor_gl"]:
            im = tex(t, "TexImage")
            im.image = b.data.images.load(os.path.abspath(k + ".jpg"), check_existing=True)
            im.projection = "BOX"
            im.projection_blend = 0.2
            l(vec.outputs[0], im.inputs[0])
            if k != "diff":
                im.image.colorspace_settings.name = "Non-Color"
            if k == "diff":
                l(im.outputs[0], bs.inputs[0])
            elif k == "rough":
                l(im.outputs[0], bs.inputs["Roughness"])
            else:
                nm = tex(t, "NormalMap")
                nm.inputs[0].default_value = 0.32
                l(im.outputs[0], nm.inputs[1])
                l(nm.outputs[0], bs.inputs["Normal"])
    else:
        no = tex(t, "TexNoise")
        no.inputs["Scale"].default_value = 70
        no.inputs["Detail"].default_value = 3
        l(v, no.inputs[0])
        rg = tex(t, "MapRange")
        rg.inputs[3].default_value = r - 0.075
        rg.inputs[4].default_value = r + 0.075
        l(no.outputs[0], rg.inputs[0])
        l(rg.outputs[0], bs.inputs["Roughness"])
        bu = tex(t, "Bump")
        bu.inputs["Distance"].default_value = 0.000045
        bu.inputs["Strength"].default_value = 0.28
        l(no.outputs[0], bu.inputs["Height"])
        l(bu.outputs[0], bs.inputs["Normal"])
    return a


oak = mat("Oak", (1, 1, 1), wood=True)
ash = mat("Ash", (1, 1, 1), wood=True)
gold = mat("Honey", (0.78, 0.39, 0.093), 0.88, 0.28)
steel = mat("Nickel", (0.4, 0.48, 0.56), 0.94, 0.25)
dark = mat("Gunmetal", (0.032, 0.051, 0.067), 0.69)
enamel = mat("Petrol", (0.012, 0.16, 0.17), 0.31)
red = mat("Vermilion", (0.61, 0.032, 0.009), 0.25, 0.23)
pearl = mat("Bone", (0.86, 0.65, 0.37), 0.07)
ruby = mat("Candy", (0.65, 0.008, 0.002), 0.52, 0.16)
ruby.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.75


def finish(o, m, w=0.001):
    o.data.materials.append(m)
    if w:
        md = o.modifiers.new("Chamfer", "BEVEL")
        md.width = w
        md.segments = 4
        md.harden_normals = True
        o.modifiers.new("Normals", "WEIGHTED_NORMAL")
    return o


def detail(p, xyz, d, m, r=0, w=0.001):
    if len(d) == 3:
        b.ops.mesh.primitive_cube_add(size=1)
        o = b.context.object
        for v in o.data.vertices:
            v.co = Vector([a * k for a, k in zip(v.co, d)])
        o.rotation_euler.y = r
    else:
        b.ops.mesh.primitive_cylinder_add(vertices=64, radius=d[0], depth=d[1])
        o = b.context.object
        o.rotation_euler.x = pi / 2
    o.parent = p
    o.location = xyz
    return finish(o, m, w)


def screw(p, x, y, z, r=0.006):
    detail(p, (x, y, z), (r, 0.003), steel, w=0.00045)
    detail(p, (x, y - 0.0015, z), (r * 1.5, 0.0006, r * 0.25), dark, random.random() * pi, 0.00015)


for o in list(s.objects):
    if o.type != "MESH" or o.hide_render:
        continue
    n = o.name.split(".")[0]
    m = dict(
        Bench=oak,
        Bridge=ash,
        Run=ash,
        Chute=ash,
        Post=enamel,
        Mallet=gold,
        Arm=red,
        Lever=red,
        Pin=steel,
        Cap=gold,
        End=steel,
        Rod=steel,
        Drum=gold,
        Tooth=gold,
        Weight=gold,
        Cup=red,
        Lip=red,
        Plank=enamel,
        Shelf=ash,
        Handle=ash,
        Bar=red,
        Rail=gold,
        Foot=dark,
    ).get(n, dark)
    if n == "Ruby":
        finish(o, ruby, 0)
        for f in o.data.polygons:
            f.use_smooth = True
        continue
    if n == "Tile":
        m = red if int(round((o.location.x + 0.831) / 0.064)) % 4 == 3 else pearl
        for j in [-1, 1]:
            detail(o, (0, -0.041, j * 0.062), (0.020, 0.0008, 0.004), gold, w=0.0002)
    if n == "Brick":
        m = random.choice([pearl, red, enamel, ash, ash])
    if n == "Drum":
        p = o.parent
        detail(p, (0, -0.017, 0), (0.078, 0.003), dark)
        detail(p, (0, -0.019, 0), (0.074, 0.004), gold)
        for i in range(8):
            a = i * pi / 4
            x = 0.053 * cos(a)
            z = 0.053 * sin(a)
            detail(p, (x, -0.021, z), (0.015, 0.002), dark)
            detail(p, (x, -0.022, z), (0.012, 0.001), enamel, w=0.0003)
            screw(p, 0.032 * cos(a), -0.022, 0.032 * sin(a), 0.0038)
    if n in ["End", "Rod"]:
        w = 0.0034
    elif n in ["Tile", "Brick", "Mallet", "Bridge", "Shelf", "Bench"]:
        w = 0.003
    else:
        w = 0.001
    finish(o, m, w)
for o in list(s.objects):
    if o.name.split(".")[0] in ["Hammer", "Wheel", "Balance"]:
        detail(None, tuple(o.location + Vector((0, 0.065, 0))), (0.011, 0.233), steel)
        detail(o, (0, -0.036, 0), (0.026, 0.023), dark)
        detail(o, (0, -0.047, 0), (0.019, 0.006), gold)
        screw(o, 0, -0.052, 0, 0.010)
        x, y, z = o.location
        detail(None, (x, y + 0.185, 0.012), (0.105, 0.089, 0.024), dark)
        if x > 0.49 and x < 0.51:
            detail(o, (-0.059, 0.027, -0.027), (0.012, 0.025), steel)
for x, z in [
    (-1.387, 0.380),
    (-0.98, 0.290),
    (-0.808, 0.18),
    (-0.093, 0.18),
    (0.31, 0.300),
    (0.591, 0.268),
]:
    y = 0.097 if x > 0 else 0
    detail(None, (x, y, z / 2), (0.046, 0.076, z), enamel)
    detail(None, (x, y, 0.012), (0.099, 0.114, 0.024), dark)
    screw(None, x, y - 0.039, z - 0.03)
for j in [-1, 1]:
    detail(None, (-1.15, j * 0.051, 0.35), (0.60, 0.007, 0.021), gold, 0.21)
detail(None, (-0.022, 0.091, 0.193), (0.016, 0.202, 0.016), dark)
detail(None, (0.468, 0.034, 0.322), (0.018, 0.014, 0.077), dark)
detail(None, (-0.013, 0.185, 0.192), (0.05, 0.036, 0.082), enamel)
detail(None, (0.468, 0.05, 0.282), (0.019, 0.045, 0.016), dark)
# workshop wall, drawers and bobbins
detail(None, (0, 0.867, 0.43), (5, 0.09, 1.9), dark)
for i in range(17):
    x = -2 + i * 0.26
    for j in range(5):
        z = 0.09 + j * 0.187
        detail(None, (x, 0.75, z), (0.251, 0.168, 0.18), ash, w=0.005)
        detail(None, (x, 0.653, z), (0.079, 0.023, 0.034), dark)
        detail(None, (x, 0.635, z), (0.014, 0.024), gold)
for i in range(26):
    x = random.uniform(-1.6, 1.7)
    y = random.uniform(0.41, 0.56)
    h = random.uniform(0.065, 0.235)
    for z, r, d, m in [
        (h / 2, 0.041, h, random.choice([enamel, steel, red, dark])),
        (0.009, 0.053, 0.018, ash),
        (h, 0.053, 0.018, ash),
    ]:
        o = detail(None, (x, y, z), (r, d), m)
        o.rotation_euler.x = 0
s.world = b.data.worlds.new("Studio")
s.world.use_nodes = True
t = s.world.node_tree
im = tex(t, "TexEnvironment")
im.image = b.data.images.load(os.path.abspath("room.hdr"))
t.links.new(im.outputs[0], t.nodes["Background"].inputs[0])
t.nodes["Background"].inputs[1].default_value = 0.41
for xyz, power, col in [((-0.5, -0.85, 1.7), 82, (1, 0.79, 0.58)), ((0.3, 0.48, 1.2), 55, (0.65, 0.84, 1))]:
    b.ops.object.light_add(type="AREA", location=xyz)
    o = b.context.object
    o.data.energy = power
    o.data.color = col
    o.data.shape = "RECTANGLE"
    o.data.size = 3
    o.data.size_y = 0.43
    o.rotation_euler = (-o.location).to_track_quat("-Z", "Y").to_euler()
b.ops.object.camera_add()
cam = b.context.object
s.camera = cam
cam.data.lens = 52
dof = cam.data.dof
dof.use_dof = True
s.render.engine = "CYCLES"
s.cycles.max_bounces = 4
s.cycles.use_denoising = True
s.cycles.use_adaptive_sampling = False
s.view_settings.view_transform = "AgX"
s.view_settings.look = "AgX - Medium High Contrast"
s.render.resolution_x = 1920
s.render.resolution_y = 1080
s.render.use_persistent_data = True
clip = shot
scale = 100
samples = 20
s.render.use_motion_blur = False
s.render.motion_blur_shutter = 0.65

s.render.resolution_percentage = int(scale)
s.cycles.samples = int(samples)


def pose(t):
    if clip == "chain":
        return (0.14 + 0.016 * t, -0.096, 0.317 - 0.083 * t, 0.67, -0.16 + 0.16 * t, 0.09)
    if clip == "mesh":
        return (0.399, 0.0, 0.484, 0.385, 0.093 - 0.155 * t, 0.06)
    keys = [
        (0, -1.24, 0, 0.401, 0.91, 0.25, 0.28),
        (40, -0.89, 0, 0.307, 1, 0.18, 0.31),
        (68, -0.04, -0.04, 0.304, 1.32, 0.08, 0.38),
        (84, 0.262, -0.05, 0.33, 1.50, -0.08, 0.27),
        (112, 0.447, 0.082, 0.365, 1.29, -0.2, 0.235),
        (139, 0.692, 0.09, 0.257, 1.11, -0.19, 0.34),
        (159, 0.976, 0.1, 0.306, 1.68, -0.28, 0.45),
        (185, 1.266, 0.1, 0.298, 1.83, -0.39, 0.57),
        (209, 1.287, 0.1, 0.246, 1.9, -0.45, 0.61),
    ]
    u = 209 * t
    k = next((i for i in range(len(keys) - 1) if keys[i + 1][0] >= u), len(keys) - 2)
    a, c, e, g = [Vector(keys[min(len(keys) - 1, max(0, i))]) for i in (k - 1, k, k + 1, k + 2)]
    h = (u - c[0]) / (e[0] - c[0])
    return (
        c
        + (e - c) * (3 * h * h - 2 * h**3)
        + (e - a) * h * (1 - h) ** 2 * 0.5
        - (g - c) * h * h * (1 - h) * 0.5
    )[1:]


for i in frames:
    f = 1 + 6 * i if clip == "follow" else 392 + i if clip == "chain" else 422 + i
    s.frame_set(f)
    x, y, z, dist, dx, dz = pose(i / (209 if clip == "follow" else 143))
    v = Vector((dx, -dist, dz))
    cam.location = Vector((x, y, z)) + v
    cam.rotation_euler = (-v).to_track_quat("-Z", "Y").to_euler()
    dof.focus_distance = v.length
    dof.aperture_fstop = 2.3 if clip == "follow" else 5.6

    start = time.time()
    render()
    print("DONE", i, time.time() - start, flush=True)
