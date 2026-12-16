# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy
from slope import ground
import numpy as np
import random
import os
from math import floor, pi
from mathutils import Vector, Matrix

D = bpy.data
C = bpy.context
s = C.scene


def asset(n):
    with D.libraries.load(os.path.abspath(n + ".blend")) as (a, b):
        b.objects = [x for x in a.objects if x.endswith("LOD0") or x == n]
    return b.objects[0]


names = ["rock_07", "rock_09", "moon_rock_01", "moon_rock_04", "moon_rock_06"]


def rock(i):
    o = asset(names[i])
    m = o.data
    a = np.array([v.co[:] for v in m.vertices])
    a -= a.mean(0)
    a *= np.maximum(1, 0.52 * np.ptp(a, 0).max() / np.ptp(a, 0))
    a /= np.linalg.norm(a, axis=1).max()
    m.vertices.foreach_set("co", a.astype("f").ravel())
    m.update()
    return m, a


def mesh(n, v, f):
    m = D.meshes.new(n)
    m.from_pydata(v, [], f)
    m.update()
    return m


def obj(n, m):
    o = D.objects.new(n, m)
    s.collection.objects.link(o)
    return o


bpy.ops.wm.read_factory_settings(use_empty=True)
s = C.scene
random.seed(43)
U = random.uniform


def nodes(tree):
    def new(kind, **args):
        n = tree.nodes.new(kind)
        for k, v in args.items():
            setattr(n, k, v)
        return n

    return new, tree.links.new


def mat(name, rgb):
    m = D.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes.get("Principled BSDF")
    p.inputs[0].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = 0.73
    return m


def photo(n, tint, scale=1, box=False):
    m = mat(n, tint)
    tree = m.node_tree
    N, L = nodes(tree)
    p = tree.nodes.get("Principled BSDF")
    uv = N("ShaderNodeTexCoord")
    v = N("ShaderNodeVectorMath", operation="SCALE")
    v.inputs["Scale"].default_value = scale
    L(uv.outputs["Object" if box else "UV"], v.inputs[0])

    def tex(path):
        t = N(
            "ShaderNodeTexImage",
            image=D.images.load(os.path.abspath("textures/" + path), check_existing=True),
        )
        if box:
            t.projection = "BOX"
            t.projection_blend = 0.24
        L(v.outputs[0], t.inputs[0])
        return t

    import glob

    c = tex(
        os.path.basename((glob.glob("textures/" + n + "_diff*") or glob.glob("textures/" + n + "_col*"))[0])
    )
    mult = N("ShaderNodeMixRGB", blend_type="MULTIPLY")
    mult.inputs[0].default_value = 1
    mult.inputs[2].default_value = (*tint, 1)
    L(c.outputs[0], mult.inputs[1])
    L(mult.outputs[0], p.inputs[0])
    if box:
        noise = N("ShaderNodeTexNoise")
        L(uv.outputs["Object"], noise.inputs[0])
        noise.inputs["Scale"].default_value = 0.11 if n != "asphalt_02" else 0.65
        noise.inputs["Detail"].default_value = 6
        ramp = N("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.28
        ramp.color_ramp.elements[0].color = (0.16, 0.19, 0.2, 1)
        ramp.color_ramp.elements[1].position = 0.68
        L(noise.outputs[0], ramp.inputs[0])
        var = N("ShaderNodeMixRGB", blend_type="MULTIPLY")
        var.inputs[0].default_value = 0.78
        L(mult.outputs[0], var.inputs[1])
        L(ramp.outputs[0], var.inputs[2])
        L(var.outputs[0], p.inputs[0])
        warp = N("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
        L(noise.outputs[1], warp.inputs[0])
        warp.inputs[1].default_value = (0.36, 0.36, 0.36) if n != "asphalt_02" else (0.02, 0.02, 0.02)
        L(v.outputs[0], warp.inputs[2])
        L(warp.outputs[0], c.inputs[0])
        b = N("ShaderNodeBump")
        b.inputs["Strength"].default_value = 0.6
        b.inputs["Distance"].default_value = 0.035 if n == "asphalt_02" else 0.3
        L(c.outputs[0], b.inputs["Height"])
        L(b.outputs[0], p.inputs["Normal"])
    else:
        t = tex(n + "_nor_gl_1k.exr")
        t.image.colorspace_settings.name = "Non-Color"
        b = N("ShaderNodeNormalMap")
        L(t.outputs[0], b.inputs["Color"])
        L(b.outputs[0], p.inputs["Normal"])
        ran = N("ShaderNodeMapRange")
        ran.inputs[3].default_value = 0.55
        ran.inputs[4].default_value = 1.35
        L(N("ShaderNodeObjectInfo").outputs["Random"], ran.inputs[0])
        mul = N("ShaderNodeVectorMath", operation="SCALE")
        L(mult.outputs[0], mul.inputs[0])
        L(ran.outputs[0], mul.inputs["Scale"])
        L(mul.outputs[0], p.inputs[0])
    return m


def setmat(m, ma):
    m.materials.clear()
    m.materials.append(ma)
    return m


def put(m, loc, scale, rot=(0, 0, 0)):
    o = obj(m.name, m)
    o.location = loc
    o.scale = scale
    o.rotation_euler = rot
    return o


stone = photo("rocks_ground_02", (0.38, 0.41, 0.44), 0.18, True)
grit = photo("rocks_ground_02", (0.47, 0.48, 0.49), 0.34, True)
land = mesh("Slope", *land_geometry)
land.materials.append(stone)
land.materials.append(grit)
for p in land.polygons:
    p.use_smooth = True
    p.material_index = int(p.center.y < 1)
obj("Slope", land)
cliffs = [setmat(rock(i)[0], stone) for i in [0, 2, 4]]
for j in range(380):
    x = random.choice([-1, 1]) * U(47, 110)
    y = U(4, 110)
    r = U(0.7, 5)
    put(
        random.choice(cliffs), (x, y, ground(x, y) - r), (r * 2, r * 2, r * U(3, 6)), (U(-1, 1), 0, U(0, 6))
    )
for j in range(85):
    x = U(-90, 90)
    y = U(75, 100)
    r = U(2, 7)
    put(random.choice(cliffs), (x, y, ground(x, y)), (r * 2, r * 2, r * 4), (U(-1, 1), 0, U(0, 6)))
with D.libraries.load(os.path.abspath("pine_tree_01.blend")) as (a, b):
    b.objects = ["pine_tree_01_b_LOD2"]
pine = b.objects[0].data
for j in range(320):
    x = random.choice([-1, 1]) * U(59, 120)
    y = U(-40, 46)
    if -12 < y < 3:
        continue
    r = U(0.25, 0.92)
    put(pine, (x, y, ground(x, y) - 0.6), (r, r, r), (U(-0.09, 0.09), U(-0.09, 0.09), U(0, 6)))
for j in range(145):
    x = U(-88, 88)
    y = U(-52, -24)
    r = U(0.28, 0.84)
    put(pine, (x, y, -0.38), (r, r, r), (U(-0.075, 0.075), 0, U(0, 6)))
road = photo("asphalt_02", (0.42, 0.45, 0.49), 0.23, True)
white = mat("Chalk", (0.47, 0.47, 0.44))
gold = mat("Ochre", (0.76, 0.38, 0.029))
black = mat("Rubber", (0.013, 0.012, 0.009))
red = mat("Reflector", (0.85, 0.055, 0.009))


def cube(loc, dims, ma, bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = C.object
    o.data.transform(Matrix.Diagonal((*dims, 1)))
    o.data.materials.append(ma)
    if bevel:
        mod = o.modifiers.new("Edges", "BEVEL")
        mod.width = bevel
        mod.segments = 3
    return o


cube((0, -6, -0.052), (380, 8, 0.12), road, 0.03)
for y in [-9.68, -2.32, -6.1, -5.9]:
    cube((0, y, 0.009), (378, 0.115, 0.002), gold if abs(y + 6) < 1 else white)
for x in range(-150, 151, 10):
    if abs(x) < 55:
        continue
    for y in (-10.6, -1.5):
        cube((x, y, 0.49), (0.1, 0.16, 1), white, 0.022)
        cube((x, y, 0.81), (0.103, 0.164, 0.2), black, 0.01)
        cube((x, y, 0.81), (0.109, 0.066, 0.126), red, 0.008)
rocks = []
for i, n in enumerate(names):
    m, _ = rock(i)
    setmat(
        m,
        photo(
            n,
            [
                (0.77, 0.76, 0.73),
                (0.74, 0.73, 0.71),
                (0.96, 0.91, 0.84),
                (0.87, 0.82, 0.74),
                (0.88, 0.82, 0.76),
            ][i],
        ),
    )
    rocks.append(m)
for j in range(1800):
    x = U(-75, 75)
    y = U(0.2, 58)
    r = 0.04 + random.random() ** 4 * 0.39
    put(random.choice(rocks), (x, y, ground(x, y) - r * 0.23), (r, r, r), (U(-2, 2), U(-2, 2), U(0, 6)))
for i in range(1800):
    x = U(-90, 90)
    y = random.choice([U(-19, -10), U(-2, 0.2)])
    r = 0.018 + random.random() ** 5 * 0.19
    put(random.choice(rocks), (x, y, r * 0.12), (r, r, r), (U(-1, 1), U(-1, 1), U(0, 6)))
s.world = D.worlds.new("Pass")
s.world.use_nodes = True
tree = s.world.node_tree
N, L = nodes(tree)
env = N("ShaderNodeTexEnvironment", image=D.images.load(os.path.abspath("alps_field.exr")))
bg = tree.nodes.get("Background")
L(env.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = 0.82
sun = D.lights.new("Late sun", "SUN")
sun.energy = 4
sun.angle = 0.055
sun.color = (1, 0.86, 0.69)
obj("Sun", sun).rotation_euler = Vector((-0.86, 0.38, -0.58)).to_track_quat("-Z", "Y").to_euler()
cam = obj("Camera", D.cameras.new("Camera"))
s.camera = cam
cam.data.clip_end = 1500
s.render.engine = "CYCLES"
s.cycles.device = "CPU"
s.cycles.max_bounces = 2
s.cycles.transparent_max_bounces = 6
s.cycles.use_denoising = True
s.cycles.samples = 6
s.render.resolution_percentage = 100
s.render.fps = 24
s.frame_end = 168
s.view_settings.view_transform = "AgX"
s.view_settings.look = "AgX - Medium High Contrast"
cam = s.camera


def camera(f):
    if out.endswith("wide"):
        eye = Vector((78 - f * 0.15, -74, 39 - f * 0.18))
        target = Vector((0, 13, 31 - f * 0.215))
        cam.data.lens = 32
    elif out.endswith("end"):
        eye = Vector((66 - (f - 140) * 0.2, -95, 54))
        target = Vector((0, 3, 8))
        cam.data.lens = 34
    else:
        eye = Vector((36 + (f - 90) * 0.11, -9.7, 0.85))
        target = eye + Vector((-17, 9, 4 - (f - 90) * 0.057))
        cam.data.lens = 23
    cam.location = eye
    cam.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler()


s.render.resolution_x = 1920
s.render.resolution_y = 1080
s.render.use_persistent_data = True
poses = data
groups = []
for i, name in enumerate(names):
    rockmesh = rocks[i]
    ids = np.where(meta[:, 0] == i)[0]
    m = mesh("Points", np.zeros((len(ids), 3)), [])
    p = obj("Points", m)
    m.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", meta[ids, 1].astype("f"))
    m.attributes.new("spin", "FLOAT_VECTOR", "POINT")
    groups.append((ids, m))
    g = D.node_groups.new("Debris", "GeometryNodeTree")
    g.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = nodes(g)
    inst = N("GeometryNodeInstanceOnPoints")
    source = N("GeometryNodeObjectInfo")
    source.inputs["Object"].default_value = D.objects.new("Scan", rockmesh)
    L(source.outputs["Geometry"], inst.inputs["Instance"])
    L(N("NodeGroupInput").outputs[0], inst.inputs["Points"])
    L(inst.outputs[0], N("NodeGroupOutput").inputs[0])
    for key, t, sock in [("spin", "FLOAT_VECTOR", "Rotation"), ("radius", "FLOAT", "Scale")]:
        attr = N("GeometryNodeInputNamedAttribute", data_type=t)
        attr.inputs["Name"].default_value = key
        L(attr.outputs[0], inst.inputs[sock])
    p.modifiers.new("Instances", "NODES").node_group = g


def apply(scene, *args):
    f = scene.frame_current_final
    lo = max(0, min(len(poses) - 2, floor(f) - 1))
    a = poses[lo]
    b = poses[lo + 1]
    t = f - 1 - lo
    delta = b - a
    delta[:, 3:] = (delta[:, 3:] + pi) % (2 * pi) - pi
    data = a + t * delta
    for ids, m in groups:
        m.vertices.foreach_set("co", data[ids, :3].ravel())
        m.attributes["spin"].data.foreach_set("vector", data[ids, 3:].ravel())
        m.update()


bpy.app.handlers.frame_change_pre.append(apply)
s.render.use_motion_blur = True
s.render.motion_blur_shutter = 0.36

for i in frames:
    out, f = ("wide", 48 + i) if i < 54 else ("road", 79 + i - 54) if i < 96 else ("end", 121 + i - 96)
    s.cycles.samples = 9 if out == "road" else 6
    s.frame_set(f)
    camera(f)
    render()
