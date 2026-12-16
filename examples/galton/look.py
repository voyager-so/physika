# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy
import os
import math
import time
import numpy as np
from mathutils import Vector
from board import D, W, walls, pins

view = shot
scale = 100
samples = 32 if shot == "macro" else 8
macro = view == "macro"
b = bpy.ops
b.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.render.use_motion_blur = True
s.render.motion_blur_shutter = 0.16 if macro else 0.06
s.render.fps = 24
s.cycles.samples = int(samples)
s.cycles.use_denoising = True
s.cycles.max_bounces = 3
s.cycles.glossy_bounces = 2
s.cycles.diffuse_bounces = 1
s.cycles.sample_clamp_indirect = 4
s.render.resolution_percentage = int(scale)
s.render.resolution_x = 1920
s.render.resolution_y = 1080
s.render.use_persistent_data = True
s.view_settings.look = "AgX - Medium High Contrast"
s.world = bpy.data.worlds.new("Gallery")
s.world.use_nodes = True
t = s.world.node_tree
env = t.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(os.path.abspath("studio.hdr"))
t.links.new(env.outputs[0], t.nodes["Background"].inputs[0])
t.nodes["Background"].inputs[1].default_value = 0.30


def mat(name, c, m, r, wear=False):
    a = bpy.data.materials.new(name)
    a.use_nodes = True
    t = a.node_tree
    q = t.nodes.get("Principled BSDF").inputs
    q["Base Color"].default_value = (*c, 1)
    q["Metallic"].default_value = m
    q["Roughness"].default_value = r
    if wear:
        tex = t.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(os.path.abspath("rough.jpg"), check_existing=True)
        tex.image.colorspace_settings.name = "Non-Color"
        tex.projection = "BOX"
        t.links.new(t.nodes.new("ShaderNodeTexCoord").outputs["Object"], tex.inputs[0])
        op = t.nodes.new("ShaderNodeMath")
        op.operation = "MULTIPLY_ADD"
        op.inputs[1].default_value = 0.38
        op.inputs[2].default_value = r - 0.16
        t.links.new(tex.outputs[0], op.inputs[0])
        t.links.new(op.outputs[0], q["Roughness"])
    return a


brass = mat("Satin brass", (0.78, 0.415, 0.125), 0.94, 0.3, True)
gold = mat("Bright cut", (0.95, 0.59, 0.23), 1, 0.19)
blue = mat("Petrol", (0.009, 0.048, 0.055), 0.45, 0.38, True)
steel = mat("Hardened steel", (0.21, 0.225, 0.25), 0.94, 0.32, True)
ball = mat("Bearing", (0.73, 0.79, 0.83), 1, 0.135)
black = mat("Gasket", (0.006, 0.009, 0.011), 0.12, 0.4)
glass = mat("Low iron", (0.92, 0.99, 1), 1, 0.045)
t = glass.node_tree
mix = t.nodes.new("ShaderNodeMixShader")
mix.inputs[0].default_value = 0.009
t.links.new(t.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
t.links.new(t.nodes["Principled BSDF"].outputs[0], mix.inputs[2])
t.links.new(mix.outputs[0], t.nodes["Material Output"].inputs[0])


def finish(m, bev):
    o = bpy.context.object
    o.data.materials.append(m)
    if bev:
        mod = o.modifiers.new("Radius", "BEVEL")
        mod.width = bev
        mod.segments = 3
        mod.harden_normals = True
        o.modifiers.new("Normals", "WEIGHTED_NORMAL")
    return o


def box(loc, d, m, bev=0.001):
    b.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.object
    for v in o.data.vertices:
        for j in range(3):
            v.co[j] *= d[j]
    return finish(m, bev)


def cyl(loc, r, l, m, bev):
    b.mesh.primitive_cylinder_add(
        vertices=48, radius=r, depth=l, location=loc, rotation=(math.pi / 2, 0, 0)
    )
    return finish(m, bev)


def copy(o, loc):
    a = o.copy()
    s.collection.objects.link(a)
    a.location = loc


for loc, d in walls:
    box(loc, d, glass if loc[1] < 0 else blue if loc[1] > 0 else brass, min(0.0006, min(d) * 0.24))
pin_start = True
for j, (x, z) in enumerate(pins):
    if not j:
        pin = cyl((x, 0, z), 0.006, D, steel, 0.00055)
        end = cyl((x, -D / 2, z), 0.0049, 0.00012, blue, 0.00005)
        dot = cyl((x, -D / 2 - 0.00007, z), 0.0013, 0.00005, gold, 0)
    else:
        for o in (pin, end, dot):
            copy(o, (x, o.location.y, z))


def trim(loc, *args):
    return box((loc[0], loc[1] - 0.027, loc[2]), *args)


for side in (-1, 1):
    for x, w, y, m in [
        (W + 0.021, 0.045, -0.042, brass),
        (W + 0.004, 0.006, -0.064, gold),
        (W + 0.034, 0.002, -0.063, black),
        (W + 0.046, 0.006, -0.054, blue),
    ]:
        trim((side * x, y, 0.88), (w, 0.04 if m == brass else 0.005, 1.82), m, min(0.002, w / 4))
    for z in np.linspace(0.022, 1.73, 14):
        x = side * (W + 0.021)
        cyl((x, -0.09, z), 0.007, 0.004, steel, 0.00065)
        trim((x, -0.065, z), (0.009, 0.0003, 0.0015), black, 0.0001).rotation_euler.y = z * 13
trim((0, -0.032, -0.016), (1.09, 0.076, 0.034), brass, 0.004)
trim((0, -0.071, -0.006), (1.07, 0.003, 0.002), gold, 0.0006)
box((0, 0, -0.062), (9, 9, 0.055), black, 0.002)
box((0, 0.34, 0.8), (8, 0.04, 6), blue)


def aim(o, p):
    o.rotation_euler = (Vector(p) - o.location).to_track_quat("-Z", "Y").to_euler()


def light(loc, d, power, c):
    b.object.light_add(type="AREA", location=loc)
    o = bpy.context.object
    aim(o, (0, 0, 0.61))
    o.data.shape = "RECTANGLE"
    o.data.size, o.data.size_y = d
    o.data.energy = power
    o.data.color = c


light((-0.89, -0.68, 1.43), (0.22, 1.46), 29, (1, 0.81, 0.58))
light((0.94, -0.49, 0.91), (0.13, 1.65), 24, (0.55, 0.8, 1))
light((0, -0.26, 1.99), (1.3, 0.17), 23, (1, 0.93, 0.8))
b.object.camera_add()
cam = s.camera = bpy.context.object
cam.data.lens = 85 if macro else 58
cam.data.dof.use_dof = macro
cam.data.dof.aperture_fstop = 10
cam.data.clip_start = 0.005
a = data
me = bpy.data.meshes.new("Balls")
me.from_pydata(a[0], [], [])
vel = me.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
o = bpy.data.objects.new("Shot", me)
s.collection.objects.link(o)
g = bpy.data.node_groups.new("Bearings", "GeometryNodeTree")
for io in ["INPUT", "OUTPUT"]:
    g.interface.new_socket(name="Geometry", in_out=io, socket_type="NodeSocketGeometry")
n = g.nodes.new("GeometryNodeMeshToPoints")
n.inputs["Radius"].default_value = 0.004
g.links.new(g.nodes.new("NodeGroupInput").outputs[0], n.inputs[0])
m = g.nodes.new("GeometryNodeSetMaterial")
m.inputs["Material"].default_value = ball
g.links.new(n.outputs[0], m.inputs[0])
g.links.new(m.outputs[0], g.nodes.new("NodeGroupOutput").inputs[0])
o.modifiers.new("Balls", "NODES").node_group = g

for i in frames:
    t = time.time()
    u = i / 143
    v = u * u * (3 - 2 * u)
    if macro:
        p = Vector((-0.042 + 0.17 * v, -0.063, 1.036 - 0.48 * v))
        cam.location = p + Vector((0.083, -0.335, 0.035))
        cam.data.dof.focus_distance = (cam.location - p).length
        aim(cam, p)
        f = 24 + i
    else:
        cam.location = (0, -4.05 + 1.51 * v, 0.632 - 0.246 * v)
        aim(cam, (0, 0, cam.location.z))
        f = int(i * 4)
    vel.data.foreach_set(
        "vector",
        ((a[min(f + 1, len(a) - 1)] - a[max(0, min(f - 1, len(a) - 1))]) * (12 if macro else 48)).ravel(),
    )
    me.vertices.foreach_set("co", a[min(f, len(a) - 1)].ravel())
    me.update()

    render()
    print("FRAME", i, time.time() - t, flush=True)
