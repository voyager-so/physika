# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy as b
import numpy as np
import random
import os
import time
from math import cos, floor, pi, sin
from mathutils import Vector, Quaternion

random.seed(77)
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
r = s.render
r.engine = "CYCLES"
r.resolution_x = 1920
r.resolution_y = 1080
r.resolution_percentage = 100
r.fps = 24
r.use_persistent_data = True
r.use_motion_blur = True
r.motion_blur_shutter = 0.34
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGB"
r.image_settings.compression = 15
c = s.cycles
c.samples = 6
c.use_denoising = True
c.max_bounces = 3
c.diffuse_bounces = 1
c.glossy_bounces = 2
c.sample_clamp_indirect = 3
s.view_settings.look = "AgX - Medium High Contrast"
s.world = b.data.worlds.new("sky")
s.world.color = (0.33, 0.42, 0.5)


def mat(name, col, met=0, rough=0.4, img=None, glow=0):
    m = b.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes.get("Principled BSDF")
    q = p.inputs
    q["Base Color"].default_value = (*col, 1)
    q["Metallic"].default_value = met
    q["Roughness"].default_value = rough
    if img:
        a = nt.nodes.new("ShaderNodeTexImage")
        a.image = b.data.images.load(os.path.abspath(img + ".png" if "." not in img else img))
        nt.links.new(a.outputs[0], q["Base Color"])
        if img.startswith("p") and len(img) == 3:
            h = nt.nodes.new("ShaderNodeHueSaturation")
            o = nt.nodes.new("ShaderNodeObjectInfo")
            g = nt.nodes.new("ShaderNodeMath")
            g.operation = "MULTIPLY_ADD"
            g.inputs[1].default_value = 0.24
            g.inputs[2].default_value = 0.85
            nt.links.new(o.outputs["Random"], g.inputs[0])
            nt.links.new(g.outputs[0], h.inputs["Value"])
            nt.links.new(a.outputs[0], h.inputs["Color"])
            nt.links.new(h.outputs[0], q["Base Color"])
    if glow:
        q["Emission Color"].default_value = (*col, 1)
        q["Emission Strength"].default_value = glow
    return m


tin = mat("aluminium", (0.66, 0.66, 0.63), 0.86, 0.235)
iv = mat("porcelain", (0.7, 0.685, 0.605), 0.21)
dark = mat("rubber", (0.019, 0.021, 0.024))
steel = mat("steel", (0.14, 0.16, 0.17), 0.64)
red = mat("safety", (0.79, 0.054, 0.009), 0.23)
gold = mat("zinc", (0.62, 0.33, 0.05), 0.66)
tag = mat("ticket", (1, 1, 1), img="price")
tile = mat("terrazzo", (1, 1, 1), rough=0.24, img="tile.jpg")
nt = tile.node_tree
h = nt.nodes.new("ShaderNodeHueSaturation")
h.inputs["Saturation"].default_value = 0.23
nt.links.new(nt.nodes.get("Image Texture").outputs[0], h.inputs["Color"])
nt.links.new(h.outputs[0], nt.nodes.get("Principled BSDF").inputs["Base Color"])
light = mat("tube", (1, 0.98, 0.91), glow=8)


def reset():
    global vs, fs, uv, ms, smooth
    vs = []
    fs = []
    uv = []
    ms = []
    smooth = []


def quad(v, m, u=0, U=1, l=0, h=1, sm=False):
    n = len(vs)
    vs.extend(v)
    fs.append((n, n + 1, n + 2, n + 3))
    uv.extend([(u, l), (U, l), (U, h), (u, h)])
    ms.append(m)
    smooth.append(sm)


def box(p, d, m, front=None, scale=1):
    x, y, z = p
    a, h, k = [i / 2 for i in d]
    bot = [(x + a, y - h, z - k), (x + a, y + h, z - k), (x - a, y + h, z - k), (x - a, y - h, z - k)]
    top = [(i, j, z + k) for i, j, _ in bot]
    for j in range(4):
        t = (j + 1) % 4
        quad([bot[j], bot[t], top[t], top[j]], front if front and j % 2 == 0 else m)
    quad(top, m, 0, scale, 0, scale)
    quad(bot[::-1], m)


def lathe(profile, n=24, x=0, y=0):
    for (a, z, _), (h, k, m) in zip(profile, profile[1:]):

        def point(j, r, l):
            t = (j / n - 0.5) * 2 * pi
            return x + r * cos(t), y + r * sin(t), l

        for j in range(n):
            quad(
                [point(j, a, z), point(j + 1, a, z), point(j + 1, h, k), point(j, h, k)],
                m,
                j / n,
                (j + 1) / n,
                sm=h == a,
            )


def mesh(name, bevel=0):
    import bmesh

    me = b.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    mats = list(dict.fromkeys(ms))
    for m in mats:
        me.materials.append(m)
    for f, m, sm in zip(me.polygons, ms, smooth):
        f.material_index = mats.index(m)
        f.use_smooth = sm
    me.uv_layers.new().data.foreach_set("uv", np.array(uv, dtype="f").ravel())
    if bevel:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=0.00001)
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
        bm.to_mesh(me)
        bm.free()
    reset()
    return me


def add(me, p=(0, 0, 0), rot=0):
    o = b.data.objects.new(me.name, me)
    s.collection.objects.link(o)
    o.location = p
    o.rotation_euler.z = rot
    return o


reset()
lib = {}
juice = [
    mat("syrup", col, 0, 0.185)
    for col in [
        (0.63, 0.079, 0.006),
        (0.04, 0.232, 0.036),
        (0.92, 0.36, 0.022),
        (0.137, 0.013, 0.025),
        (0.035, 0.009, 0.003),
    ]
]
for t in range(5):
    for i in range(8):
        name = "p%d%d" % (t, i)
        label = mat(name, (1, 1, 1), rough=0.31, img=name)
        j = juice[i % 5]
        if t == 0:
            lathe(
                [
                    (0, -0.071, tin),
                    (0.042, -0.071, tin),
                    (0.042, -0.067, tin),
                    (0.04, -0.066, tin),
                    (0.04, 0.065, label),
                    (0.042, 0.066, tin),
                    (0.042, 0.071, tin),
                    (0.039, 0.071, tin),
                    (0.038, 0.068, tin),
                    (0.033, 0.068, tin),
                    (0.032, 0.067, tin),
                    (0, 0.067, tin),
                ]
            )
        elif t == 1:
            lathe(
                [
                    (0, -0.128, j),
                    (0.042, -0.128, j),
                    (0.047, -0.12, j),
                    (0.047, -0.096, j),
                    (0.045, -0.092, j),
                    (0.045, 0.035, label),
                    (0.047, 0.041, j),
                    (0.047, 0.056, j),
                    (0.043, 0.071, j),
                    (0.022, 0.098, j),
                    (0.018, 0.105, j),
                    (0.02, 0.106, iv),
                    (0.02, 0.11, iv),
                    (0.019, 0.11, [iv, red, gold, steel][i % 4]),
                    (0.019, 0.128, [iv, red, gold, steel][i % 4]),
                    (0, 0.128, [iv, red, gold, steel][i % 4]),
                ]
            )
        elif t == 3:
            lathe(
                [
                    (0, -0.075, j),
                    (0.044, -0.075, j),
                    (0.049, -0.069, j),
                    (0.049, -0.056, j),
                    (0.049, 0.046, label),
                    (0.048, 0.052, j),
                    (0.04, 0.061, j),
                    (0.046, 0.062, gold),
                    (0.046, 0.075, gold),
                    (0, 0.075, gold),
                ]
            )
        else:
            box((0, 0, 0), (0.072, 0.169, 0.251) if t == 2 else (0.105, 0.13, 0.208), label, label)
        lib[name] = mesh(name, 0.0013 if t in (2, 4) else 0)
box((0, 0, 0), (0.504, 1.429, 0.026), iv)
box((0.251, 0, -0.008), (0.009, 1.428, 0.043), steel)
for i in range(5):
    box((0.257, -0.56 + i * 0.28, -0.008), (0.004, 0.168, 0.038), tag)
lib["deck"] = mesh("deck", 0.0012)
box((0, 0, 0), (0.088, 0.061, 2.312), iv)
for i in range(54):
    box((0.044, 0, -1.1 + i * 0.041), (0.001, 0.011, 0.022), dark)
lib["post"] = mesh("post", 0.0004)
for n, d, m in [
    ("back", (0.04, 1.44, 2.32), iv),
    ("rail", (0.07, 1.42, 0.036), steel),
    ("floor", (40, 40, 0.2), tile),
]:
    box((0, 0, 0), d, m, scale=16)
    lib[n] = mesh(n)
card = [mat("kraft", (a, a * 0.57, a * 0.29)) for a in [0.32, 0.42, 0.49, 0.37]]
tape = mat("tape", (0.64, 0.42, 0.19), 0, 0.28)
box((0, 0, -0.62), (0.81, 1.1, 0.16), red)
for x in [-0.363, 0.363]:
    for y in [-0.485, 0.485]:
        box((x, y, -0.761), (0.078, 0.105, 0.134), dark)
        box((x, y, 0.133), (0.033, 0.033, 1.39), tin)
    for k in range(9):
        box((x, 0, k * 0.151 - 0.427), (0.016, 1, 0.013), tin)
    for k in range(11):
        box((x, -0.43 + 0.086 * k, 0.142), (0.012, 0.012, 1.34), tin)
for y in (-0.495, 0.495):
    for k in range(9):
        box((0, y, k * 0.151 - 0.427), (0.74, 0.018, 0.014), tin)
    for k in range(9):
        box((-0.32 + 0.08 * k, y, 0.142), (0.012, 0.013, 1.34), tin)
    box((0, y, 0.81), (0.753, 0.042, 0.04), red)
for z in range(5):
    for y in [-0.23, 0.23]:
        for x in [-0.17, 0.17]:
            p = z * 0.268 - 0.405
            box((x, y, p), (0.333, 0.452, 0.266), random.choice(card))
            box((x, y, p), (0.056, 0.454, 0.267), tape)
            box((x + 0.091, y - 0.227, p + 0.035), (0.096, 0.002, 0.059), iv)
            for i in range(14):
                box((x + 0.055 + i * 0.005, y - 0.229, p + 0.036), (0.002, 0.002, 0.029), dark)
lib["truck"] = mesh("truck", 0.0008)

a = data
moving = []
for n, name in enumerate(names):
    key = name.split(".")[0]
    if key == "opposite":
        continue
    o = add(lib[key], a[0, n, :3])
    if key not in ["floor", "rail", "back"]:
        o.rotation_mode = "QUATERNION"
        moving.append((o, n))
for i in range(-3, 11):
    y = i * 1.45
    add(lib["back"], (2.99, y, 1.16))
    add(lib["post"], (2.5, y + 0.68, 1.157))
    for k in range(7):
        z = 0.158 + k * 0.311
        add(lib["deck"], (2.71, y, z), pi)
        for j in range(12):
            t = (i + k) % 4
            if t == 2:
                t = 1
            add(
                lib["p%d%d" % (t, (i + k + j // 3) % 8)],
                (2.513, y - 0.612 + j * 0.11, z + [0.084, 0.141, 0, 0.088][t]),
                pi + random.uniform(-0.22, 0.22),
            )
    box((2.78, y, 1.14), (0.29, 1.449, 2.28), steel)
box((0, 16, 2), (36, 0.2, 6), iv)
box((-2, 5, 2), (0.1, 32, 6), iv)
box((0, 4, 4.4), (28, 32, 0.1), iv)
for i in range(-5, 15):
    box((0, i, 4.26), (16, 0.075, 0.15), steel)
for x in [-1.8, 1.25, 4.3]:
    for y in range(-4, 16, 3):
        box((x, y, 3.89), (0.36, 2.91, 0.12), iv)
        for j in [-1, 1]:
            box((x + j * 0.084, y, 3.82), (0.108, 2.82, 0.034), light)
            box((x, y + j, 4.08), (0.015, 0.015, 0.34), steel)
        if x == 1.25:
            l = b.data.lights.new("strip", "AREA")
            l.energy = 163
            l.shape = "RECTANGLE"
            l.size = 0.37
            l.size_y = 2.85
            l.color = (0.93, 1, 0.963)
            add(l, (x, y, 3.79))
# freezer bank across far cross aisle
cyan = mat("cooler", (0.035, 0.115, 0.123), 0.36, 0.22)
white = mat("frost", (0.72, 0.91, 1), glow=3)
for i in range(-7, 8):
    x = i * 1.08
    box((x, 12.78, 1.38), (1.079, 0.78, 2.76), cyan)
    box((x, 12.345, 1.28), (1.07, 0.09, 2.27), dark)
    box((x, 12.29, 1.28), (0.966, 0.03, 2.13), steel)
    box((x - 0.44, 12.256, 1.28), (0.036, 0.02, 2.07), white)
    for j in range(6):
        box((x, 12.18, 0.283 + j * 0.336), (0.9, 0.23, 0.04), iv)
        for k in range(7):
            box(
                (x - 0.356 + k * 0.116, 12.18, 0.419 + j * 0.336),
                (0.105, 0.14, 0.215),
                lib["p2%d" % ((i + j + k // 3) % 8)].materials[0],
            )
    box((x + 0.45, 12.014, 1.22), (0.04, 0.044, 0.76), tin)
    box((x, 12.298, 2.57), (1.077, 0.19, 0.26), iv)
    box((x, 12.19, 2.49), (1.07, 0.025, 0.034), red)
for x in range(-5, 8):
    box((x * 0.762, 4, 0.0001), (0.003, 28, 0.0002), steel)
for y in range(-10, 20):
    box((0, y * 0.762, 0.0001), (16, 0.003, 0.0002), steel)

setobj = add(mesh("shop"))
cam = add(b.data.cameras.new("handheld"))
s.camera = cam
cam.data.lens = 23
cam.data.dof.use_dof = True
cam.data.dof.aperture_fstop = 6.3
cam.data.dof.focus_distance = 3.4


def pose(sc, *_):
    f = sc.frame_current_final - 1
    i = max(0, min(190, floor(f)))
    u = min(1, max(0, f - i))
    for o, n in moving:
        v = a[i, n]
        w = a[i + 1, n]
        o.location = v[:3] * (1 - u) + w[:3] * u
        o.rotation_quaternion = Quaternion(v[3:]).slerp(Quaternion(w[3:]), u)
    y = -5.45 + f * 0.054
    cam.location = (2.226 + 0.054 * sin(f * 0.061), y, 1.4 - 0.0046 * f + 0.018 * sin(f * 0.14))
    cam.rotation_euler = (
        (Vector((0.05, y + 3.99, 1.12 - 0.0038 * f)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    )


b.app.handlers.frame_change_pre.append(pose)
s.frame_end = 192
for f in frames:
    s.frame_set(f)
    t = time.time()
    render()
    print("DONE", f, time.time() - t, flush=True)
