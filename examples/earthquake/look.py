# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy as b
import bmesh
import os
import random
import time
from math import cos, pi
from mathutils import Vector

random.seed(102)
R = random.uniform
s = b.context.scene
s.frame_set(1)
mode = shot
percent = 100
samples = 16
r = s.render
r.engine = "CYCLES"
r.resolution_x = 1920
r.resolution_y = 1080
r.resolution_percentage = int(percent)
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGB"
s.cycles.samples = int(samples)
s.cycles.use_denoising = True
s.cycles.max_bounces = 2
s.cycles.volume_bounces = 0
s.cycles.volume_step_rate = 2
r.use_persistent_data = True
s.view_settings.view_transform = "AgX"
s.view_settings.look = "AgX - Medium High Contrast"
r.use_motion_blur = True
r.motion_blur_shutter = 0.36


def mat(n, col, tex=None, sz=1, rough=0.75):
    m = b.data.materials.new(n)
    m.use_nodes = True
    t = m.node_tree
    new = t.nodes.new
    L = t.links.new
    p = t.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*col, 1)
    p.inputs["Roughness"].default_value = rough
    if tex:
        xyz = new("ShaderNodeTexCoord")
        v = new("ShaderNodeVectorMath")
        v.operation = "SCALE"
        v.inputs["Scale"].default_value = 1 / sz
        L(xyz.outputs["Object"], v.inputs[0])
        off = new("ShaderNodeVectorMath")
        off.operation = "ADD"
        L(v.outputs[0], off.inputs[0])
        L(new("ShaderNodeObjectInfo").outputs["Random"], off.inputs[1])
        for k in ["Diffuse", "nor_gl"]:
            im = new("ShaderNodeTexImage")
            im.image = b.data.images.load(os.path.abspath(tex + k + ".jpg"), check_existing=True)
            im.projection = "BOX"
            L(off.outputs[0], im.inputs[0])
            if k == "Diffuse":
                mul = new("ShaderNodeMixRGB")
                mul.blend_type = "MULTIPLY"
                mul.inputs[0].default_value = 1
                mul.inputs[2].default_value = (*col, 1)
                L(im.outputs[0], mul.inputs[1])
                L(mul.outputs[0], p.inputs[0])
            else:
                im.image.colorspace_settings.name = "Non-Color"
                nm = new("ShaderNodeNormalMap")
                nm.inputs["Strength"].default_value = 0.62
                L(im.outputs[0], nm.inputs[1])
                L(nm.outputs[0], p.inputs["Normal"])
    return m


def M(c, tex=None, sz=1):
    return mat("finish", c, tex, sz)


brick = [
    M((q * 0.98, q * 0.67, q * 0.54), "red_plaster_weathered", 0.68) for q in [0.62, 0.83, 1, 1.18, 1.36]
]
stone = [M((q, q * 0.91, q * 0.74), "rough_concrete", 1.3) for q in [1.05, 1.38, 1.65]]
teal = M((0.24, 1.36, 1.19), "wood_planks_grey", 0.45)
oak = M((1.17, 0.64, 0.31), "wood_planks_grey", 1.7)
rc = M((1.2, 1.17, 1.04), "rough_concrete", 3)
roof = M((1.15, 0.88, 0.72), "clay_roof_tiles", 2.7)
road = M((0.78, 0.8, 0.85), "asphalt_02", 6)
pave = M((1.25, 1.13, 0.92), "cobblestone_floor_02", 4)
black = M((0.016, 0.019, 0.021))
glass = mat("glass", (0.023, 0.058, 0.081), rough=0.16)
ivory = M((0.8, 0.68, 0.46))
iron = M((0.046, 0.075, 0.064))
cache = {}


def mesh(d, m, bevel=0.012, roundness=0):
    key = tuple(round(x, 4) for x in d) + (m.name, bevel, roundness)
    if key in cache:
        return cache[key]
    a = bmesh.new()
    if roundness == 1:
        bmesh.ops.create_icosphere(a, subdivisions=2, radius=1)
    elif roundness == 2:
        bmesh.ops.create_cone(a, cap_ends=True, segments=24, radius1=1, radius2=1, depth=2)
    else:
        bmesh.ops.create_cube(a, size=2)
    bmesh.ops.scale(a, vec=Vector(d) * 0.5, verts=a.verts[:])
    if bevel and roundness != 1:
        bmesh.ops.bevel(a, geom=a.edges[:], offset=min(bevel, min(d) * 0.3), segments=2, affect="EDGES")
    me = b.data.meshes.new("detail")
    a.to_mesh(me)
    a.free()
    me.materials.append(m)
    cache[key] = me
    return me


G = b.data.objects["street"]


def add(p, d, m, parent=G, bev=0.012, shape=0, rot=(0, 0, 0)):
    o = b.data.objects.new("detail", mesh(d, m, bev, shape))
    s.collection.objects.link(o)
    o.parent = parent
    o.location = Vector(p) + Vector((0, 0, 0.5 if parent == G else 0))
    o.rotation_euler = rot
    return o


for o in list(s.objects):
    if not o.rigid_body:
        continue
    n = o.name.split(".")[0]
    d = o.dimensions.copy()
    m = {
        "street": road,
        "stone": random.choice(stone),
        "brick": random.choice(brick),
        "sill": teal,
        "sash": teal,
        "jamb": teal,
        "tile": roof,
        "oak": oak,
        "deck": oak,
    }.get(n, rc)
    o.data = mesh(d, m, 0.005 if n in ["brick", "sill", "jamb", "sash"] else 0.014)
    o.scale = (1, 1, 1)
    if n == "brick":
        add((0, 0, 0), (d.x - 0.006, d.y - 0.012, d.z - 0.005), rc, o, 0.001)
    if n in ["jamb", "sash", "sill"]:
        add((0, -d.y / 2, 0), (d.x * 0.74, 0.03, d.z * 0.8), teal, o, 0.004)
        if n == "jamb":
            for h in [-0.69, 0.69]:
                add((0, -0.109, h), (0.025, 0.014, 0.025), iron, o, 0.003, 2, (pi / 2, 0, 0))
    if n == "deck":
        for i in range(17):
            add(((i - 8) * 0.33, 0, 0.146), (0.318, 4.95, 0.07), roof if o.location.z > 4 else oak, o)
        for y in [-2.29, 2.29]:
            for i in range(19):
                add(((i - 9) * 0.29, y, 0.64), (0.065, 0.065, 0.98), oak, o)
            add((0, y, 1.15), (5.6, 0.11, 0.11), oak, o)
    if n == "oak":
        for h in [-1.21, 1.21]:
            add((0, 0, h), (0.24, 0.24, 0.105), iron, o)
    if n == "cement":
        for y in [-2.36, 2.36]:
            add((0, y, -0.2), (5.6, 0.085, 0.19), rc, o)

add((0, -2.1, -0.002), (65, 2, 0.012), pave)
add((0, -9, -0.002), (65, 3, 0.012), pave)
for i in range(-21, 22):
    for y in [-3.15, -7.43]:
        add((i, y, 0.036), (0.987, 0.18, 0.09), rc)
    if i % 3 == 0:
        add((i, -5.34, 0.005), (1.25, 0.084, 0.009), ivory)
for x, y, c in [
    (-10, -6.42, (0.61, 0.08, 0.03)),
    (8, -6.42, (0.6, 0.63, 0.52)),
    (15, -4.2, (0.04, 0.19, 0.23)),
    (-16, -4.2, (0.16, 0.2, 0.24)),
]:
    paint = mat("paint", c, rough=0.27)

    def car(dx, dy, z, w, d, h, m, bb=0.04):
        add((x + dx, y + dy, z), (w, d, h), m, bev=bb)

    car(0, 0, 0.58, 3.86, 1.61, 0.68, paint, 0.21)
    car(-0.24, 0, 1, 2.48, 1.49, 0.9, paint, 0.26)
    car(-0.24, 0, 1.12, 2.41, 1.51, 0.51, glass, 0.16)
    car(-0.15, 0, 1.13, 0.09, 1.53, 0.55, paint)
    car(0.85, 0, 1.12, 0.5, 1.32, 0.48, glass, 0.14)
    for side in [-1, 1]:
        car(1.91, 0.53 * side, 0.67, 0.06, 0.36, 0.16, ivory)
        car(0.68, 0.81 * side, 1, 0.22, 0.19, 0.14, paint)
        for dx in [-1.24, 1.24]:
            for radius, dy, m in [(0.31, 0.76, black), (0.196, 0.79, rc), (0.095, 0.8, iron)]:
                add(
                    (x + dx, y + side * dy, 0.32),
                    (2 * radius, 2 * radius, 0.217),
                    m,
                    shape=2,
                    rot=(pi / 2, 0, 0),
                )
plasters = [
    M(c, "yellow_plaster", 4)
    for c in [(1.3, 1.6, 1.9), (1.1, 0.69, 0.48), (0.64, 1.04, 1.42), (1.3, 1.25, 1)]
]
for i in range(-5, 6):
    x = i * 6.6
    y = R(11, 14)
    levels = random.randint(2, 4)
    h = levels * 2.8
    add((x, y + 3, h / 2), (6.5, 6, h), random.choice(plasters))
    for side in [-1, 1]:
        add((x, y + 3 + 1.64 * side, h + 0.52), (6.78, 3.55, 0.21), roof, rot=(-side * 0.31, 0, 0))
    add((x + 1.8, y + 3, h + 1.53), (0.55, 0.6, 1.55), rc)
    for k in range(levels):
        for j in [-2, 0, 2]:
            z = k * 2.8 + 1.42
            add((x + j, y - 0.04, z), (1.02, 0.13, 1.67), glass)
            add((x + j, y - 0.13, z - 0.84), (1.31, 0.31, 0.12), rc)
            for side in [-1, 1]:
                add((x + j + side * 0.69, y - 0.09, z), (0.36, 0.13, 1.68), teal)
b.ops.import_scene.gltf(filepath=os.path.abspath("tree/tree.gltf"))
tree = b.context.object
print("TREE", tree.name, tree.dimensions, flush=True)
tree.data["height"] = tree.dimensions.z
for i in range(12):
    ob = tree.copy() if i else tree
    if i:
        s.collection.objects.link(ob)
    ob.parent = G
    ob.location = (-26 + i * 4.7, R(8.5, 10.4), 0.48)
    ob.rotation_euler.z = R(-pi, pi)
    ob.scale = (1, 1, 1)
    ob.scale = Vector((1, 1, 1)) * (R(5, 9) / tree.data.get("height", 10))

for x in [-14, -6.9, 6.74, 14]:
    y = -2.72
    for z, d, h, m in [
        (1.85, 0.086, 3.7, iron),
        (0.36, 0.23, 0.72, iron),
        (3.62, 0.42, 0.12, iron),
        (3.95, 0.36, 0.59, ivory),
        (4.27, 0.53, 0.12, iron),
        (4.42, 0.14, 0.22, iron),
    ]:
        add((x, y, z), (d, d, h), m, shape=2)
    for dx in [-0.132, 0.132]:
        for dy in [-0.132, 0.132]:
            add((x + dx, y + dy, 3.95), (0.036, 0.036, 0.61), iron)
for ob in list(s.objects):
    n = ob.name.split(".")[0]
    if n == "tile":
        for x in [-0.125, 0.115]:
            add((x, 0, 0.072), (0.083, 0.088, ob.dimensions.y), roof, ob, 0.01, 2, (pi / 2, 0, 0))
    if n == "cement":
        if ob.location.z > 8:
            for x in [-2.4, 0, 2.4]:
                for y in [-2, 2]:
                    for dx in [-0.12, 0.12]:
                        for dy in [-0.12, 0.12]:
                            add((x + dx, y + dy, 0.48), (0.024, 0.024, 0.79), iron, ob)
        for x in [-2.74, 2.74]:
            add((x, 0, -0.19), (0.17, 4.67, 0.19), rc, ob)
    if n == "oak":
        for k in range(12):
            add(
                (0.56, 0, (k - 5.5) * 0.2), (0.89, 0.066, 0.192), oak, ob, 0.005
            ) if ob.location.x < -11 and ob.location.y > 5 else None
    if n == "deck":
        for side in [-1, 1]:
            for k in range(15):
                add((side * 2.69, (k - 7) * 0.31, 0.64), (0.066, 0.066, 0.98), oak, ob)
            add((side * 2.69, 0, 1.15), (0.12, 4.68, 0.11), oak, ob)
for i in range(-7, 8):
    add((i * 6, 22, 4.6), (6, 6, R(9, 15)), random.choice(plasters))


sun = b.data.lights.new("afternoon", "SUN")
sun.energy = 5
sun.color = (1, 0.76, 0.51)
sun.angle = 0.09
light = b.data.objects.new("key", sun)
s.collection.objects.link(light)
light.rotation_euler = Vector((0.83, 0.52, -0.8)).to_track_quat("-Z", "Y").to_euler()
s.world.use_nodes = True
bg = s.world.node_tree.nodes.get("Background")
bg.inputs[0].default_value = (0.56, 0.72, 1, 1)
bg.inputs[1].default_value = 0.86
cam = b.data.cameras.new("cinema")
o = b.data.objects.new("rig", cam)
s.collection.objects.link(o)
s.camera = o
cam.dof.use_dof = True
for f in range(1, 145):
    u = 0.5 - 0.5 * cos(pi * (f - 1) / 143)
    if mode == "wide":
        eye = (-11 + 15 * u, -30, 18 - 5 * u)
        target = (0, 1, 2.6)
        cam.lens = 37
        cam.dof.aperture_fstop = 6
    else:
        drop = 0.5 - 0.5 * cos(pi * min(1, max(0, (f - 87) / 39)))
        eye = (-6.25 + 2 * u, -4.9 - u, 2.36 + 0.35 * u)
        target = (-4.52, 0, 1.81 - 1.18 * drop)
        cam.lens = 51
        cam.dof.aperture_fstop = 2.2
    o.location = eye
    v = Vector(target) - Vector(eye)
    o.rotation_euler = v.to_track_quat("-Z", "Y").to_euler()
    cam.dof.focus_distance = v.length
    for k in ["location", "rotation_euler"]:
        o.keyframe_insert(k, frame=f)
    cam.dof.keyframe_insert("focus_distance", frame=f)
for f in frames:
    t = time.monotonic()
    s.frame_set(f)
    render()
    print("DONE", f, time.monotonic() - t, flush=True)
