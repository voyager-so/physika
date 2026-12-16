# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy as b
import numpy as np
import random
import os
import time
from mathutils import Vector
from math import sin, cos, pi

random.seed(34)
U = random.uniform
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
s.render.engine = "CYCLES"
s.cycles.device = "CPU"
s.cycles.seed = 84
s.cycles.samples = 7
s.cycles.max_bounces = 3
s.cycles.diffuse_bounces = 1
s.cycles.glossy_bounces = 2
s.cycles.use_denoising = True
s.render.resolution_x = 1920
s.render.resolution_y = s.render.resolution_x * 9 // 16
s.render.resolution_percentage = 100
s.render.film_transparent = False
s.view_settings.view_transform = "AgX"
s.view_settings.look = "AgX - Medium High Contrast"
s.render.image_settings.file_format = "PNG"
s.render.image_settings.compression = 15
s.world = b.data.worlds.new("Works")
s.world.use_nodes = True


def node(t, k, *inputs):
    n = t.nodes.new("ShaderNode" + k)
    for i, v in enumerate(inputs):
        if v is None:
            continue
        plug(t, n.inputs[i], v)
    return n


def plug(t, sock, v):
    if hasattr(v, "node"):
        t.links.new(v, sock)
    else:
        sock.default_value = v


def img(fn):
    return b.data.images.load(os.path.abspath(fn), check_existing=True)


t = s.world.node_tree
env = node(t, "TexEnvironment")
env.image = img("quarry_01_4k.hdr")
bg = t.nodes.get("Background")
plug(t, bg.inputs[0], env.outputs[0])
bg.inputs[1].default_value = 0.82
mats = []


def material(name, color, rough=0.78, metal=0, tex=None, scale=1):
    m = b.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    p = t.nodes.get("Principled BSDF")
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if tex:
        v = node(t, "Attribute")
        v.attribute_name = "rest"
        v = node(t, "VectorMath", v.outputs[1], (scale,) * 3)
        v.operation = "MULTIPLY"

        def pic(k):
            a = node(t, "TexImage", v.outputs[0])
            a.image = img(tex + "_" + k + "_2k.jpg")
            a.projection = "BOX"
            a.projection_blend = 0.18
            return a.outputs[0]

        mix = node(t, "MixRGB", 1, pic("diff"), (*color, 1))
        mix.blend_type = "MULTIPLY"
        plug(t, p.inputs[0], mix.outputs[0])
        if name in ["Formwork", "Limewash", "Oxide", "Hardstand", "Aggregate"]:
            stretch = node(
                t, "VectorMath", v.outputs[0], (2.5, 2.5, 0.24) if name != "Hardstand" else (0.56, 0.71, 1)
            )
            stretch.operation = "MULTIPLY"
            noise = node(t, "TexNoise", stretch.outputs[0])
            noise.inputs["Scale"].default_value = 4
            ramp = node(t, "ValToRGB", noise.outputs[0])
            lo, hi = ramp.color_ramp.elements
            lo.position = 0.305
            lo.color = (0.09, 0.081, 0.07, 1)
            hi.position = 0.585
            hi.color = (1.15, 1.15, 1.15, 1)
            grime = node(t, "MixRGB", 0.65, mix.outputs[0], ramp.outputs[0])
            grime.blend_type = "MULTIPLY"
            plug(t, p.inputs[0], grime.outputs[0])
        bump = node(t, "Bump")
        bump.inputs["Strength"].default_value = 0.55
        bump.inputs["Distance"].default_value = 0.035
        plug(t, bump.inputs["Height"], pic("disp"))
        plug(t, p.inputs["Normal"], bump.outputs[0])
    else:
        p.inputs[0].default_value = (*color, 1)
    mats.append(m)
    return len(mats) - 1


C = "concrete_wall_004"
con = material("Formwork", (0.83, 0.875, 0.94), tex=C, scale=0.15)
edge = material("Aggregate", (0.61, 0.58, 0.55), tex=C, scale=0.81)
paint = material("Oxide", (0.85, 0.215, 0.07), tex=C, scale=0.32)
white = material("Limewash", (1.55, 1.58, 1.61), tex=C, scale=0.13)
road = material("Hardstand", (0.45, 0.52, 0.58), tex="gravelly_sand", scale=0.38)
rust = material("Rod", (0.14, 0.061, 0.028), 0.64, 0.56)
steel = material("Anodised", (0.12, 0.16, 0.17), 0.32, 0.8)
yellow = material("Safety", (1, 0.43, 0.018), 0.45)
black = material("Rubber", (0.02, 0.018, 0.016))
iron = material("Cast iron", (0.16, 0.134, 0.12), 0.39, 0.82, tex=C, scale=0.57)
verts = []
faces = []
indices = []
owners = []


def add(v, f, k, o=-1):
    n = len(verts)
    verts.extend(v)
    owners.extend([o] * len(v))
    faces.extend([tuple(x + n for x in face) for face in f])
    indices.extend(k if type(k) == list else [k] * len(f))


cube = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def box(x, y, z, a, d, h, k, o=-1):
    add(
        [
            (x + i * a / 2, y + j * d / 2, z + l * h / 2)
            for l in (-1, 1)
            for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ],
        cube,
        k,
        o,
    )


def rod(a, d, r, k, o=-1, n=6):
    a = Vector(a)
    d = Vector(d)
    q = (d - a).to_track_quat("Z", "Y")
    add(
        [
            p + q @ Vector((r * cos(i * 2 * pi / n), r * sin(i * 2 * pi / n), 0))
            for p in (a, d)
            for i in range(n)
        ],
        [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)],
        k,
        o,
    )


def mesh(name):
    m = b.data.meshes.new(name)
    m.from_pydata(verts, [], faces)
    ob = b.data.objects.new(name, m)
    s.collection.objects.link(ob)
    for mat in mats:
        m.materials.append(mat)
    m.polygons.foreach_set("material_index", np.array(indices, np.int32))
    m.attributes.new("rest", "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", np.array(verts, np.float32).ravel()
    )
    verts.clear()
    faces.clear()
    indices.clear()
    owners.clear()
    return ob


drivers = {}
poses = np.tile(np.eye(4), (len(geo), 1, 1))
for i, (name, pos, v, f) in enumerate(geo):
    poses[i, :3, 3] = pos
    if name == "ground":
        continue
    if name.startswith("iron"):
        drivers[i] = None
        continue
    x, y, z = pos
    pts = np.array(v) / 0.996 + pos
    k = white if name.startswith("wall") else con
    if name.startswith("wall") and z % 3 > 2.36 and int(z // 3) in (1, 5):
        k = paint
    add(pts.tolist(), f, [k, k] + [edge] * (len(f) - 2), i)
    if name.startswith("deck") and (abs(y) > 4.83 or abs(x) > 9.82):
        if U(0, 1) < 0.45:
            rod((x, y, z), (x + U(-0.17, 0.17), y + U(-0.19, 0.19), z + U(0.12, 0.44)), 0.011, rust, i)
    if name.startswith("wall") and y < -4.8 and 0.46 < z % 3 < 0.9:
        top = int(z // 3) * 3 + 0.89
        a, u = pts[:, 0].min(), pts[:, 0].max()
        box(x, -4.88, top + 0.035, u - a, 0.24, 0.07, steel, i)
        if U(0, 1) < 0.34:
            box(x, -4.85, top + 0.74, 0.055, 0.094, 1.47, steel, i)
local = np.array(verts, np.float32)
ids = np.array(owners)
local -= poses[ids, :3, 3]
building = mesh("South works")
box(0, 0, -0.11, 180, 180, 0.21, road)
for i in range(-12, 13):
    if abs(i) < 6:
        continue
    x = i * 2.45
    y = -17 + U(-0.1, 0.1)
    box(x, y, 0.2, 2.39, 0.68, 0.4, con)
    box(x, y, 0.61, 2.39, 0.29, 0.46, con)
    for j in range(6):
        box(x - 1 + j * 0.4, y - 0.15, 0.69, 0.2, 0.02, 0.2, yellow if j % 2 else black)
for i in range(1800):
    x = U(-23, 21)
    y = U(-17, -6)
    a = 0.19 * random.random() ** 3 + 0.018
    add(
        [(x + a * U(-1, 1), y + a * U(-1, 1), a * U(0, 0.92)) for j in range(4)],
        [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)],
        edge,
    )
# Background corrugated works fence and temporary site cabins
for j in range(-36, 26):
    x = j * 2.4
    box(x, 32, 1.31, 2.395, 0.12, 2.6, steel)
    for i in range(12):
        box(x - 1.1 + i * 0.2, 31.92, 1.32, 0.082, 0.065, 2.52, steel)
    box(x + 1.16, 31.87, 1.4, 0.095, 0.12, 2.8, rust)
for x, y, k in [(-32, 13, paint), (-25, 13, steel), (17, 9, white), (25, 9, paint), (-33, 13, white)]:
    z = 3.94 if x == -33 else 1.32
    box(x, y, z, 6.05, 2.44, 2.58, k)
    for j in range(37):
        box(x + j * 0.16 - 2.88, y - 1.23, z, 0.08, 0.08, 2.38, k)
    for h in [-1.21, 1.21]:
        box(x, y - 1.27, z + h, 6.05, 0.11, 0.13, k)
    for a in [-2.97, 2.97]:
        box(x + a, y - 1.26, z, 0.13, 0.14, 2.59, k)
for x in [-35, 19]:
    y = 17
    rod((x, y, 0), (x, y, 12), 0.102, steel)
    for level in (11, 11.7):
        box(x, y, level, 2, 0.18, 0.1, steel)
        for j in [-0.69, 0, 0.69]:
            box(x + j, y, level, 0.58, 0.28, 0.52, black)
            box(x + j, y - 0.155, level, 0.51, 0.028, 0.44, white)
for j in range(2000):
    x = U(-36, 24)
    y = U(18, 26)
    a = U(0.12, 0.87)
    z = max(0, 1.3 + 0.8 * sin(x * 0.62) + 0.4 * cos(x * 1.3) - abs(y - 22) * 0.6)
    add(
        [(x + a * U(-1, 1), y + a * U(-1, 1), z + a * U(-0.6, 1)) for n in range(4)],
        [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)],
        edge,
    )
yard = mesh("Gravel and barricades")
for i in drivers:
    b.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=64, radius=0.84)
    ball = drivers[i] = b.context.object
    for k in (iron, yellow, steel):
        ball.data.materials.append(mats[k])
    for p in ball.data.polygons:
        p.use_smooth = True
        h = abs(p.center.z)
        p.material_index = 1 if 0.23 < h < 0.36 else 2 if h < 0.06 else 0
    ball.data.attributes.new("rest", "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", np.array([v.co for v in ball.data.vertices], np.float32).ravel()
    )
b.ops.object.light_add(type="SUN", location=(-29, -12, 17))
sun = b.context.object
sun.rotation_euler = (-sun.location).to_track_quat("-Z", "Y").to_euler()
sun.data.energy = 4.4
sun.data.angle = 0.035
sun.data.color = (1, 0.95, 0.89)
b.ops.object.camera_add()
cam = s.camera = b.context.object
cam.data.lens = 33
cam.data.dof.use_dof = True
cam.data.dof.focus_distance = 48
cam.data.dof.aperture_fstop = 5.6
s.render.use_motion_blur = True
s.render.motion_blur_shutter = 0.385
s.render.use_persistent_data = False
building.cycles.use_deform_motion = True
basis = building.shape_key_add(name="Basis")
sweep = building.shape_key_add(name="Shutter")
for t in (1, 3):
    sweep.value = (t - 1) / 2
    sweep.keyframe_insert(data_path="value", frame=t)
for fc in sweep.id_data.animation_data.action.layers[0].strips[0].channelbags[0].fcurves:
    for key in fc.keyframe_points:
        key.interpolation = "LINEAR"


def xyz(a):
    m = a[ids]
    return (np.einsum("ijk,ik->ij", m[:, :3, :3], local) + m[:, :3, 3]).astype("f")


for f in frames:
    start = time.time()
    a = data[f - 1]
    before = data[max(0, f - 2)]
    after = data[min(len(data) - 1, f)]
    center = xyz(a)
    velocity = (xyz(after) - xyz(before)) * 0.5
    basis.data.foreach_set("co", (center - velocity).ravel())
    sweep.data.foreach_set("co", (center + velocity).ravel())
    building.data.update()
    for i, ball in drivers.items():
        ball.animation_data_clear()
        for j, pose in enumerate([before, a, after], 1):
            ball.location = pose[i, :3, 3]
            ball.rotation_euler.x = -ball.location.y / 0.84 + i
            ball.keyframe_insert(data_path="location", frame=j)
            ball.keyframe_insert(data_path="rotation_euler", frame=j)
    s.frame_set(2)
    u = f / 144
    pan = min(1, max(0, (f - 14) / 54))
    pan = pan * pan * (3 - 2 * pan)
    tilt = min(1, max(0, (f - 57) / 55))
    tilt = tilt * tilt * (3 - 2 * tilt)
    cam.location = (20 - 3.5 * u, -43 + 2 * u, 5.2 - 0.6 * u)
    cam.data.lens = 28.5 + 4 * pan + 3 * tilt
    cam.rotation_euler = (
        (Vector((0.6 - 0.6 * pan, 0, 9.2 + 1.3 * pan - 7.0 * tilt)) - cam.location)
        .to_track_quat("-Z", "Y")
        .to_euler()
    )

    render()
    print("frame", f, time.time() - start, flush=True)
