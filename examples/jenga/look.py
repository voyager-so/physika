# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy as b
import math
import os
import time
import random
from mathutils import Matrix, Vector

s = b.context.scene
obs = [b.data.objects["piece%02d" % i] for i in range(54)] + [b.data.objects["prod"]]
for o in obs:
    o.animation_data_clear()
    o.rotation_mode = "QUATERNION"
poses = data
r = random.Random(245).uniform


def material(o, c, rough=0.42, metal=0, wood=None):
    m = b.data.materials.new(o.name)
    m.use_nodes = True
    o.data.materials.append(m)
    n = m.node_tree.nodes
    link = m.node_tree.links.new
    p = n.get("Principled BSDF")
    p.inputs[0].default_value = (*c, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if wood:
        a = n.new("ShaderNodeTexCoord")
        v = n.new("ShaderNodeMapping")
        link(a.outputs["Object"], v.inputs[0])
        v.inputs[1].default_value = (r(0, 1), r(0, 1), r(0, 1))
        v.inputs[2].default_value = (0, 0, r(-0.055, 0.055))
        v.inputs[3].default_value = (1.55, 2.75, 0.83) if wood == "kitchen_wood" else (0.58, 0.58, 0.58)
        tex = n.new("ShaderNodeTexImage")
        tex.image = b.data.images.load(os.path.abspath(wood + ".jpg"), check_existing=True)
        tex.projection = "BOX"
        tex.projection_blend = 0.12
        link(v.outputs[0], tex.inputs[0])
        if wood == "kitchen_wood":
            xyz = n.new("ShaderNodeSeparateXYZ")
            link(v.outputs[0], xyz.inputs[0])
            uv = n.new("ShaderNodeCombineXYZ")
            for i, (a1, a2) in enumerate([(1, 2), (0, 2)]):
                add = n.new("ShaderNodeMath")
                link(xyz.outputs[a1], add.inputs[0])
                link(xyz.outputs[a2], add.inputs[1])
                link(add.outputs[0], uv.inputs[i])
            tex.projection = "FLAT"
            link(uv.outputs[0], tex.inputs[0])
        mix = n.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1
        mix.inputs[2].default_value = (*c, 1)
        link(tex.outputs[0], mix.inputs[1])
        link(mix.outputs[0], p.inputs[0])
        if wood == "kitchen_wood":
            blend = n.new("ShaderNodeMixRGB")
            blend.inputs[0].default_value = 0.44
            blend.inputs[2].default_value = (0.59, 0.353, 0.173, 1)
            link(mix.outputs[0], blend.inputs[1])
            link(blend.outputs[0], p.inputs[0])
        bump = n.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.13
        bump.inputs["Distance"].default_value = 0.00032
        link(tex.outputs[0], bump.inputs["Height"])
        link(bump.outputs[0], p.inputs["Normal"])


def bevel(o, w):
    m = o.modifiers.new("Roundover", "BEVEL")
    m.width = w
    m.segments = 5
    m.harden_normals = True
    o.modifiers.new("Normals", "WEIGHTED_NORMAL")


for o in obs[:-1]:
    t = r(0.82, 1.12)
    material(o, (3.75 * t, 3.65 * t, 3.32 * t), r(0.32, 0.52), 0, "kitchen_wood")
    bevel(o, r(0.00056, 0.00092))
material(obs[-1], (0.76, 0.38, 0.115), 0.23, 0.87)
bevel(obs[-1], 0.0028)
material(b.data.objects["desk"], (0.37, 0.38, 0.42), 0.32, 0, "dark_wood")


def prop(p, d, c):
    b.ops.mesh.primitive_cube_add(size=1, location=p)
    o = b.context.object
    o.dimensions = d
    b.ops.object.transform_apply(location=False, rotation=False, scale=True)
    material(o, c)
    bevel(o, 0.004)


prop((0, 0.795, 0.146), (0.155, 0.2, 0.292), (0.031, 0.043, 0.048))
prop((0, 0.692, 0.146), (0.119, 0.009, 0.247), (0.008, 0.011, 0.013))
for x in [-0.066, 0.066]:
    prop((x, 0.688, 0.146), (0.009, 0.016, 0.26), (0.24, 0.15, 0.067))
prop((0, 1.48, 0.4), (6, 0.08, 3), (0.022, 0.084, 0.087))
for i in range(-22, 23):
    prop((i * 0.105, 1.42, 0.5), (0.098, 0.05, 2), (0.016, 0.059, 0.066))
s.world = b.data.worlds.new("loft")
s.world.use_nodes = True
w = s.world.node_tree
env = w.nodes.new("ShaderNodeTexEnvironment")
env.image = b.data.images.load(os.path.abspath("studio.hdr"))
bg = w.nodes.get("Background")
w.links.new(env.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = 0.48


def aim(o, q):
    o.rotation_euler = (Vector(q) - o.location).to_track_quat("-Z", "Y").to_euler()


def light(p, power, size, col, q=(0, 0, 0.13)):
    b.ops.object.light_add(type="AREA", location=p)
    a = b.context.object
    aim(a, q)
    a.data.energy = power
    a.data.color = col
    a.data.size = size


light((-0.44, -0.29, 0.57), 8, 0.4, (1, 0.86, 0.71))
light((0.28, 0.4, 0.49), 15, 0.23, (1, 0.74, 0.43))
light((-0.38, 0.85, 0.65), 12, 0.45, (0.45, 0.8, 1), (-0.6, 1.4, 0.27))
b.ops.object.camera_add()
cam = s.camera = b.context.object
d = cam.data
d.clip_start = 0.003
d.dof.use_dof = True
s.render.engine = "CYCLES"
s.cycles.samples = 32
s.cycles.max_bounces = 3
s.cycles.use_denoising = True
s.view_settings.look = "AgX - Medium High Contrast"
R = s.render
R.resolution_percentage = 100
R.use_motion_blur = True
R.image_settings.color_mode = "RGB"
R.image_settings.compression = 15


def ease(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


def frame(mode, k):
    start = time.monotonic()
    macro = mode == "m"
    t = k / 143
    src = 55 + k if macro else 292 + 7 * min(k, 60) + 3 * max(k - 60, 0)
    for f in [-1, 0, 1]:
        for o, mat in zip(obs, poses[src - 1 + f * (1 if macro else 7 if k < 60 else 3)]):
            m = Matrix(mat)
            o.location = m.translation
            q = m.to_quaternion()
            if q.dot(o.rotation_quaternion) < 0:
                q.negate()
            o.rotation_quaternion = q
            for attr in ["location", "rotation_quaternion"]:
                o.keyframe_insert(attr, frame=10 + f)
        u = (k + f) / 143
        if macro:
            cam.location = (-0.204 + 0.036 * u, -0.169 - 0.05 * u, 0.231 - 0.034 * u)
            target = (-0.023, -0.034 - 0.023 * ease((u - 0.21) * 3), 0.209 - 0.004 * ease((u - 0.34) * 5))
            focus = (-0.031, -0.037 - 0.026 * math.sin(math.pi * ease((u - 0.27) * 3)), 0.204)
            d.lens = 61
            d.dof.aperture_fstop = 16
        else:
            drop = ease((u - 0.69) * 3.9)
            cam.location = (-0.49 + 0.26 * u, -0.84 + 0.09 * u, 0.25 + 0.11 * u)
            target = (-0.018 - 0.166 * drop, -0.006, 0.126 - 0.073 * drop)
            focus = target
            d.lens = 48
            d.dof.aperture_fstop = 6
        aim(cam, target)
        d.dof.focus_distance = (cam.location - Vector(focus)).length
        for attr in ["location", "rotation_euler"]:
            cam.keyframe_insert(attr, frame=10 + f)
        d.dof.keyframe_insert("focus_distance", frame=10 + f)
    s.frame_set(10)
    R.motion_blur_shutter = 0.34

    render()
    print("FRAME", mode, k, src, time.monotonic() - start, flush=True)


for k in frames:
    frame(shot[0], k)
