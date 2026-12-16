# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy as b
import numpy as np
import os
import time
from mathutils import Vector
from math import pi, tau
from layout import rows

macro = shot == "macro"
pct = 100
spp = 12 if macro else 10
A = data[:, :8064] if macro else data
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
r = s.render
r.engine = "CYCLES"
r.resolution_x = 1920
r.resolution_y = 1080
r.resolution_percentage = int(pct)
s.cycles.samples = int(spp)
s.cycles.use_denoising = True
s.cycles.max_bounces = 2
s.cycles.sample_clamp_indirect = 3
s.view_settings.look = "AgX - Medium High Contrast"
s.world = b.data.worlds.new("Skylights")
s.world.use_nodes = True
T = s.world.node_tree
env = T.nodes.new("ShaderNodeTexEnvironment")
env.image = b.data.images.load(os.path.abspath("light.hdr"))
T.links.new(env.outputs[0], T.nodes["Background"].inputs[0])
T.nodes["Background"].inputs[1].default_value = 1.15
b.ops.object.light_add(type="SUN", rotation=(0.64, -0.72, -0.34))
sun = b.context.object.data
sun.energy = 3.3
sun.angle = 0.09
sun.color = (1, 0.86, 0.71)


def mat(n, col, rough=0.32):
    m = b.data.materials.new(n)
    m.use_nodes = True
    t = m.node_tree
    p = t.nodes.get("Principled BSDF")
    p.inputs[0].default_value = (*col, 1)
    p.inputs["Roughness"].default_value = rough
    return m, t, p


b.ops.mesh.primitive_plane_add(size=90)
m, t, p = mat("Oak", (0.3, 0.2, 0.1), 0.39)
b.context.object.data.materials.append(m)
uv = t.nodes.new("ShaderNodeTexCoord")
scale = t.nodes.new("ShaderNodeVectorMath")
scale.operation = "SCALE"
scale.inputs["Scale"].default_value = 30
t.links.new(uv.outputs["UV"], scale.inputs[0])
for i, file in enumerate(["floor.jpg", "normal.jpg"]):
    tex = t.nodes.new("ShaderNodeTexImage")
    tex.image = b.data.images.load(os.path.abspath(file))
    t.links.new(scale.outputs[0], tex.inputs[0])
    if i:
        tex.image.colorspace_settings.name = "Non-Color"
        nm = t.nodes.new("ShaderNodeNormalMap")
        nm.inputs[0].default_value = 0.45
        t.links.new(tex.outputs[0], nm.inputs[1])
        t.links.new(nm.outputs[0], p.inputs["Normal"])
    else:
        hue = t.nodes.new("ShaderNodeHueSaturation")
        hue.inputs["Saturation"].default_value = 0.56
        hue.inputs["Value"].default_value = 0.37
        t.links.new(tex.outputs[0], hue.inputs["Color"])
        t.links.new(hue.outputs[0], p.inputs[0])
b.ops.object.camera_add()
cam = s.camera = b.context.object
cam.data.clip_start = 0.005
cam.data.dof.use_dof = True
col = b.data.collections.new("Enamel")
pal = [
    (0.006, 0.026, 0.044),
    (0.007, 0.23, 0.235),
    (0.86, 0.65, 0.38),
    (0.78, 0.062, 0.019),
    (0.97, 0.38, 0.035),
    (0.79, 0.79, 0.66),
]
ink = mat("Ivory", (0.94, 0.88, 0.68))[0]
dark = mat("Graphite", (0.008, 0.009, 0.01))[0]
pal = [
    (0.004, 0.014, 0.042),
    (0.003, 0.125, 0.22),
    (0.002, 0.59, 0.57),
    (0.98, 0.82, 0.59),
    (0.97, 0.35, 0.022),
    (0.89, 0.054, 0.026),
    (0.36, 0.009, 0.04),
    (0.022, 0.037, 0.08),
]
for j, c in enumerate(pal):
    c = tuple(x * 0.79 for x in c) if j % 2 else c
    m, t, p = mat("Lacquer", c, 0.245)
    tint = t.nodes.new("ShaderNodeMixRGB")
    tint.inputs[1].default_value = (*c, 1)
    tint.inputs[2].default_value = (*(v * 0.81 for v in c), 1)
    t.links.new(t.nodes.new("ShaderNodeObjectInfo").outputs["Random"], tint.inputs[0])
    t.links.new(tint.outputs[0], p.inputs[0])
    p.inputs["Coat Weight"].default_value = 0.24
    noise = t.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 55
    bump = t.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.000018
    bump.inputs["Strength"].default_value = 0.22
    t.links.new(noise.outputs[0], bump.inputs["Height"])
    t.links.new(bump.outputs[0], p.inputs["Normal"])
    b.ops.mesh.primitive_cube_add(size=1)
    o = b.context.object
    o.scale = (0.011, 0.03, 0.06)
    b.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(m)
    o.data.materials.append(ink)
    o.data.materials.append(dark)
    for poly in o.data.polygons:
        if poly.normal.z > 0.9:
            poly.material_index = 2
        elif abs(poly.normal.x) < 0.9 or (not macro and poly.normal.x > 0):
            poly.material_index = 2
    mod = o.modifiers.new("Roundover", "BEVEL")
    mod.width = 0.0012 if macro else 0.00013
    mod.segments = 5 if macro else 1
    mod.harden_normals = True
    b.ops.object.modifier_apply(modifier=mod.name)
    dots = ink if j in [0, 1, 5, 6, 7] else dark
    for side in [-1, 1] if macro else []:
        b.ops.mesh.primitive_cube_add(size=1, location=(side * 0.0055, 0, 0))
        line = b.context.object
        line.scale = (0.00008, 0.026, 0.00055)
        line.data.materials.append(dots)
        for h in [-1, 1]:
            count = 1 + (j + (2 if h == 1 else 0)) % 6
            coords = [(0, 0)] if count % 2 else []
            if count >= 2:
                coords.extend([(1, 1), (-1, -1)])
            if count >= 4:
                coords.extend([(1, -1), (-1, 1)])
            if count == 6:
                coords.extend([(1, 0), (-1, 0)])
            for y, z in coords:
                b.ops.mesh.primitive_cylinder_add(
                    vertices=16,
                    radius=0.00212,
                    depth=0.00007,
                    location=(side * 0.0055, y * 0.007, h * 0.0145 + z * 0.007),
                    rotation=(0, pi / 2, 0),
                )
                b.context.object.data.materials.append(dots)
    b.ops.object.select_all(action="DESELECT")
    for obj in list(s.objects):
        if obj.type == "MESH" and obj.name != "Plane":
            obj.select_set(True)
    b.context.view_layer.objects.active = o
    if macro:
        b.ops.object.join()
    o.name = str(j)
    col.objects.link(o)
    s.collection.objects.unlink(o)
me = b.data.meshes.new("Poses")
me.vertices.add(A.shape[1])
me.attributes.new("spin", "FLOAT_VECTOR", "POINT")
me.attributes.new("tone", "INT", "POINT")
field = b.data.objects.new("Field", me)
s.collection.objects.link(field)
ng = b.data.node_groups.new("Dominoes", "GeometryNodeTree")
for d in ("INPUT", "OUTPUT"):
    ng.interface.new_socket(name="Geometry", in_out=d, socket_type="NodeSocketGeometry")
new = ng.nodes.new
link = ng.links.new
i = new("NodeGroupInput")
out = new("NodeGroupOutput")
ins = new("GeometryNodeInstanceOnPoints")
src = new("GeometryNodeCollectionInfo")
src.inputs[0].default_value = col
src.inputs["Separate Children"].default_value = True
ins.inputs["Pick Instance"].default_value = True
link(i.outputs[0], ins.inputs[0])
link(src.outputs[0], ins.inputs["Instance"])
link(ins.outputs[0], out.inputs[0])
for attr, typ, slot in [("spin", "FLOAT_VECTOR", "Rotation"), ("tone", "INT", "Instance Index")]:
    a = new("GeometryNodeInputNamedAttribute")
    a.data_type = typ
    a.inputs["Name"].default_value = attr
    link(a.outputs[0], ins.inputs[slot])
field.modifiers.new("Field", "NODES").node_group = ng
tones = []
for g, cx, cy, k, i, R, n in rows(macro):
    a = (np.arange(n) + 0.5) * tau / n
    q = R / [13.55, 7.85, 7.85, 4.02, 4.02, 4.02, 4.02][g]
    a = a * (-1 if g in [1, 2] else 1)
    z = (a + 2.25 * q + 0.065 * np.sin(8 * pi * q)) * (16 if not g else 10 if g <= 2 else 7) / tau
    phase = z % 1
    hue = np.array([0, 1, 1, 2, 2, 3, 0, 6, 5, 5, 5, 4, 4, 3, 7, 0])[np.floor(16 * phase).astype(int)]
    arc = (q * 4 + 0.072 * np.cos(z * tau)) % 1
    hue = np.where(arc < 0.053, 3, np.where(arc < 0.115, 0, hue))
    if i in [0, 1, 68, 69]:
        hue[:] = 3 if i in [1, 68] else 0
    if g == 0 and k == 0:
        hue = np.array([1, 2, 3, 4, 5, 5, 6, 0])[(np.arange(n) * 32 // n + i // 9) % 8]
    tones.extend(hue)
me.attributes["tone"].data.foreach_set("value", np.array(tones, "i"))


def expose(scene, *args):
    t = max(0, min(len(A) - 1, scene.frame_current_final - 1))
    i = int(t)
    a = t - i
    v = A[i]
    if a and i < len(A) - 1:
        w = A[i + 1]
        v = v * (1 - a) + w * a
        v[:, 3:] /= np.linalg.norm(v[:, 3:], axis=1)[:, None]
    x, y, z, w = v[:, 3:].T
    ang = np.stack(
        [
            np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
            np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ],
        axis=1,
    )
    me.vertices.foreach_set("co", v[:, :3].flatten())
    me.attributes["spin"].data.foreach_set("vector", ang.flatten())
    me.update()


b.app.handlers.frame_change_pre.append(expose)
r.use_motion_blur = macro
r.motion_blur_shutter = 0.32


def shoot(u):
    t = u / 143
    if macro:
        R = 0.246 + 0.0129 * u + 0.000020 * u * u
        aim = Vector((R, 0, 0.046))
        eye = Vector((R + 0.15, -0.082, 0.12))
        lens = 35
        ap = 9
    else:
        ease = t * t * (3 - 2 * t)
        aim = Vector((0, 0, 0))
        eye = Vector((0, -0.38 - 0.75 * ease, 5 + 47 * ease))
        lens = 31
        ap = 8
    cam.location = eye
    cam.rotation_euler = (aim - eye).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.dof.focus_distance = (aim - eye).length
    cam.data.dof.aperture_fstop = ap


for u in frames:
    start = time.time()
    f = u * 0.86 + 6 if macro else u + 4
    shoot(f - 4)
    s.frame_set(int(f) + 1, subframe=f - int(f))
    render()
    print("TIME", u, time.time() - start, flush=True)
