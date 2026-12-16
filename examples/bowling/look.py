# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy as b
import os
import time
from math import cos, pi, sin, sqrt
from mathutils import Vector

pct = 100
samples = 24
A = data
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
R = s.render
R.engine = "CYCLES"
C = s.cycles
C.samples = int(samples)
C.use_denoising = True
C.max_bounces = 3
C.diffuse_bounces = 1
C.glossy_bounces = 2
C.sample_clamp_indirect = 3
C.use_adaptive_sampling = True
C.adaptive_threshold = 0.09
C.adaptive_min_samples = 5
R.resolution_x = 1920
R.resolution_y = 1080
R.resolution_percentage = int(pct)
R.fps = 24
R.use_motion_blur = True
R.motion_blur_shutter = 0.25
R.use_persistent_data = True
s.view_settings.view_transform = "AgX"
s.view_settings.look = "AgX - Medium High Contrast"


def new(t, x):
    return t.nodes.new(x)


def link(t, a, out, d, inp):
    t.links.new(a.outputs[out], d.inputs[inp])


def mat(name, col, rough, coat=0):
    m = b.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    p = t.nodes.get("Principled BSDF")
    for k, v in [
        ("Base Color", (*col, 1)),
        ("Roughness", rough),
        ("Coat Weight", coat),
        ("Coat Roughness", 0.105),
    ]:
        p.inputs[k].default_value = v
    return m, t, p


def noise(t, sc, dist=0):
    n = new(t, "ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = sc
    n.inputs["Detail"].default_value = 4
    n.inputs["Distortion"].default_value = dist
    return n


def ramp(t, n, cols):
    a = new(t, "ShaderNodeValToRGB")
    r = a.color_ramp
    r.elements.remove(r.elements[1])
    for i, (pos, col) in enumerate(cols):
        e = r.elements.new(pos) if i else r.elements[0]
        e.position = pos
        e.color = (*col, 1)
    link(t, n, 0, a, 0)
    return a


def cube(pos, size, m):
    b.ops.mesh.primitive_cube_add(location=pos)
    o = b.context.object
    o.dimensions = size
    o.data.materials.append(m)
    return o


world = s.world = b.data.worlds.new("Warehouse")
world.use_nodes = True
t = world.node_tree
h = new(t, "ShaderNodeTexEnvironment")
h.image = b.data.images.load(os.path.abspath("hall.hdr"))
bg = t.nodes.get("Background")
link(t, h, 0, bg, 0)
bg.inputs[1].default_value = 0.32
wood, t, p = mat("Varnished oak", (1, 1, 1), 0.19, 0.62)
uv = new(t, "ShaderNodeTexCoord")
scale = new(t, "ShaderNodeVectorMath")
scale.operation = "MULTIPLY"
scale.inputs[1].default_value = (115, 42, 1)
link(t, uv, "Generated", scale, 0)
tex = new(t, "ShaderNodeTexImage")
tex.image = b.data.images.load(os.path.abspath("wood_floor.jpg"))
link(t, scale, 0, tex, 0)
gain = new(t, "ShaderNodeVectorMath")
gain.operation = "MULTIPLY"
gain.inputs[1].default_value = (1.48, 1.26, 1.05)
link(t, tex, 0, gain, 0)
link(t, gain, 0, p, 0)
bump = new(t, "ShaderNodeBump")
bump.inputs["Distance"].default_value = 0.00016
link(t, tex, 0, bump, "Height")
link(t, bump, 0, p, "Normal")
cube((0, 55, -0.5), (160, 170, 1), wood)
wall = mat("Slate", (0.009, 0.012, 0.022), 0.38)[0]
led, t, p = mat("Strip", (0.2, 0.2, 0.2), 0.4)
p.inputs["Emission Color"].default_value = (0.53, 0.8, 1, 1)
p.inputs["Emission Strength"].default_value = 3
cube((0, 55, -1.55), (600, 600, 1), wall)
for x in [-79, 79]:
    cube((x, 55, 35), (1, 170, 70), wall)
    for z in [0.75, 1.2, 5, 5.3, 12, 12.3]:
        cube((x * 0.991, 55, z), (0.1, 170, 0.16), led)
cube((0, 139, 35), (160, 1, 70), wall)
for z in [0.75, 1.2, 5, 5.3, 12, 12.3]:
    cube((0, 138.3, z), (160, 0.1, 0.16), led)
dark = mat("Walnut", (0.055, 0.021, 0.013), 0.22)[0]
for x in [1.28 * i + 0.64 for i in range(-9, 9)]:
    cube((x, -15.4, 0.0001), (0.018, 30, 0.0002), dark)
for i in range(-3, 4):
    b.ops.mesh.primitive_cylinder_add(
        vertices=32, radius=0.013, depth=0.0003, location=(i * 0.1524, -2, 0.00015)
    )
    b.context.object.data.materials.append(dark)
white, t, p = mat("Enamel", (0.84, 0.86, 0.87), 0.235, 0.42)
random = new(t, "ShaderNodeObjectInfo")
v = new(t, "ShaderNodeMapRange")
v.inputs[3].default_value = 0.15
v.inputs[4].default_value = 0.32
link(t, random, "Random", v, 0)
link(t, v, 0, p, "Roughness")
red = mat("Vermilion", (0.69, 0.006, 0.012), 0.24, 0.35)[0]
profile = [
    (0, 25),
    (2, 27),
    (12, 31),
    (35, 42),
    (58, 52),
    (80, 58),
    (98, 60.5),
    (114, 60),
    (132, 58),
    (150, 54),
    (175, 44),
    (195, 35),
    (216, 28),
    (230, 25),
    (239, 24),
    (254, 23),
    (265, 23),
    (280, 24),
    (295, 27),
    (310, 31),
    (325, 32.6),
    (339, 32),
    (351, 29),
    (362, 24),
    (371, 18),
    (378, 11),
    (381, 3),
]
k = 32
verts = [
    (0.001 * a * cos(2 * pi * i / k), 0.001 * a * sin(2 * pi * i / k), 0.001 * z - 0.15)
    for z, a in profile
    for i in range(k)
]
faces = [
    (j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i)
    for j in range(len(profile) - 1)
    for i in range(k)
]
m = b.data.meshes.new("Turned maple")
m.from_pydata(verts, [], faces + [tuple(reversed(range(k))), tuple(range(len(verts) - k, len(verts)))])
m.materials.append(white)
m.materials.append(red)
for f in m.polygons:
    f.use_smooth = True
    f.material_index = int(f.index // k in (14, 16))
pin = b.data.objects.new("Pin", m)
s.collection.objects.link(pin)
pin.hide_render = True
points = b.data.meshes.new("Centres")
points.vertices.add(len(A[0]) - 17)
points.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
rot = points.attributes.new("rot", "FLOAT_VECTOR", "POINT")
cloud = b.data.objects.new("Rack", points)
s.collection.objects.link(cloud)
t = b.data.node_groups.new("Pins", "GeometryNodeTree")
for io in ["INPUT", "OUTPUT"]:
    t.interface.new_socket(name="Geometry", in_out=io, socket_type="NodeSocketGeometry")
ins = new(t, "GeometryNodeInstanceOnPoints")
info = new(t, "GeometryNodeObjectInfo")
info.inputs["Object"].default_value = pin
attr = new(t, "GeometryNodeInputNamedAttribute")
attr.data_type = "FLOAT_VECTOR"
attr.inputs[0].default_value = "rot"
offset = new(t, "GeometryNodeSetPosition")
motion = new(t, "GeometryNodeInputNamedAttribute")
motion.data_type = "FLOAT_VECTOR"
motion.inputs[0].default_value = "velocity"
factor = new(t, "ShaderNodeMath")
factor.operation = "SUBTRACT"
link(t, new(t, "GeometryNodeInputSceneTime"), "Frame", factor, 0)
velocity = new(t, "ShaderNodeVectorMath")
velocity.operation = "SCALE"
link(t, motion, 0, velocity, 0)
link(t, factor, 0, velocity, "Scale")
link(t, velocity, 0, offset, "Offset")
link(t, new(t, "NodeGroupInput"), 0, offset, "Geometry")
link(t, offset, 0, ins, "Points")
link(t, info, "Geometry", ins, "Instance")
link(t, attr, 0, ins, "Rotation")
link(t, ins, 0, new(t, "NodeGroupOutput"), 0)
cloud.modifiers.new("Rack", "NODES").node_group = t
ballmat, t, p = mat("Petrol pearl", (0.01, 0.025, 0.1), 0.19, 0.65)
n = noise(t, 2.8, 2.6)
a = ramp(
    t,
    n,
    [
        (0.25, (0.003, 0.004, 0.022)),
        (0.46, (0.009, 0.012, 0.055)),
        (0.55, (0.012, 0.08, 0.25)),
        (0.62, (0.045, 0.36, 0.46)),
        (0.69, (0.015, 0.04, 0.12)),
    ],
)
link(t, a, 0, p, 0)
p.inputs["Metallic"].default_value = 0.35
b.ops.mesh.primitive_uv_sphere_add(segments=160, ring_count=96, radius=2)
ball = b.context.object
ball.data.materials.append(ballmat)
for x, z, r in [(-0.26, 0.41, 0.19), (0.26, 0.41, 0.19), (0, -0.53, 0.235)]:
    d = Vector((x, -1.9, z)).normalized()
    b.ops.mesh.primitive_cylinder_add(
        vertices=48, radius=r, depth=1.45, location=d * 1.68, rotation=d.to_track_quat("Z", "Y").to_euler()
    )
    tool = b.context.object
    mod = ball.modifiers.new("Drill", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.object = tool
    b.context.view_layer.objects.active = ball
    b.ops.object.modifier_apply(modifier=mod.name)
    b.data.objects.remove(tool, do_unlink=True)
for f in ball.data.polygons:
    f.use_smooth = True
bevel = ball.modifiers.new("Lip", "BEVEL")
bevel.width = 0.018
bevel.segments = 3
b.ops.object.light_add(type="SUN", rotation=(0.38, -0.24, -0.12))
sun = b.context.object
sun.data.energy = 2.65
sun.data.angle = 0.13
sun.data.color = (1, 0.83, 0.7)


def area(pos, target, w, h, power, col):
    b.ops.object.light_add(type="AREA", location=pos)
    o = b.context.object
    o.rotation_euler = (Vector(target) - o.location).to_track_quat("-Z", "Y").to_euler()
    l = o.data
    l.shape = "RECTANGLE"
    l.size = w
    l.size_y = h
    l.energy = power
    l.color = col


area((-4, 3, 6), (0, 0, 1), 8, 1, 850, (0.68, 0.83, 1))
area((4, -4, 7), (0, 0, 1), 1, 12, 1100, (1, 0.92, 0.82))
b.ops.object.camera_add()
cam = s.camera = b.context.object
cam.data.clip_end = 450
cam.data.dof.use_dof = True
cam.data.dof.aperture_fstop = 6.3
balls = [ball]
ball.scale = (0.275,) * 3
for i in range(16):
    o = ball.copy()
    s.collection.objects.link(o)
    balls.append(o)
for x in range(-27, 28, 3):
    cube((x, 50, 4), (0.16, 0.5, 8), wall)
cube((0, 51, 5), (80, 0.6, 10), wall)
for z in [1, 1.17, 4.8]:
    cube((0, 49.6, z), (70, 0.1, 0.065), led)
for x in [-26, 26]:
    cube((x, 12, 3), (0.4, 82, 6), wall)
    for z in [0.5, 0.75, 3.8]:
        cube((x * 0.990, 12, z), (0.08, 82, 0.07), led)
for i in range(-8, 9):
    for j in range(-2, 3):
        b.ops.mesh.primitive_cylinder_add(
            vertices=20,
            radius=0.016,
            depth=0.0002,
            location=(i * 1.28 + j * 0.16, -8 - abs(j) * 0.16, 0.0001),
        )
        b.context.object.data.materials.append(dark)
cam.data.clip_start = 0.01
start, stride = {"wide": (139, 3), "macro": (126, 1), "track": (5, 2)}[shot]


def view(f):
    u = (f - 1) / 143
    e = u * u * (3 - 2 * u)
    if shot == "wide":
        return (3 - 5 * e, -15 + 14 * e, 18 + 3 * e), (0, 7 + 10 * e, 0), 30
    if shot == "macro":
        d = f - 20
        advance = (d + sqrt(d * d + 36)) * 0.5
        y = 0.103 * advance - 0.000103 * advance**2
        return (
            (0.78 + 0.75 * u, 0.045 + y + 0.6 * u, 0.33 + 1.42 * u),
            (0.02, -0.20 + y, 0.24 + 0.09 * u),
            38,
        )
    y = -15.1 + 29.7 * u
    lift = max(0, u - 0.29) ** 2
    return (
        (0.74 + 4 * lift, y - 2.9 - 12 * lift, 1.6 + 1.5 * u + 18 * lift),
        (0, y + 1.55 - 7 * lift, 0.46),
        27,
    )


cam.data.dof.aperture_fstop = 4 if shot == "macro" else 8
from mathutils import Euler

for f in range(0, 146):
    j = max(0, min(len(A) - 1, start - 1 + (f - 1) * stride))
    pos, target, lens = view(f)
    cam.location = pos
    axis = Vector(target) - cam.location
    cam.rotation_euler = axis.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.dof.focus_distance = axis.length
    cam.data.dof.keyframe_insert("focus_distance", frame=f)
    for i, o in enumerate(balls):
        o.location = A[j, i, :3]
        rot = Euler(A[j, i, 3:].tolist())
        if f:
            rot.make_compatible(o.rotation_euler)
        o.rotation_euler = rot
    for ob in balls + [cam]:
        for k in ["location", "rotation_euler"]:
            ob.keyframe_insert(k, frame=f)
for f in frames:
    t0 = time.time()
    j = start - 1 + (f - 1) * stride
    factor.inputs[1].default_value = f
    points.attributes["velocity"].data.foreach_set(
        "vector", ((A[j + 1, 17:, :3] - A[j - 1, 17:, :3]) * (stride * 0.5)).ravel()
    )
    s.frame_set(f)
    points.vertices.foreach_set("co", A[j, 17:, :3].copy().ravel())
    rotattr = points.attributes["rot"]
    rotattr.data.foreach_set("vector", A[j, 17:, 3:].copy().ravel())
    points.update()
    render()
    print("FRAME", f, time.time() - t0, flush=True)
