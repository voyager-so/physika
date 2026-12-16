# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy as b
import numpy as np
import os
import time
from mathutils import Vector
from math import pi

pct = 100
spp = 8
A = data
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
T.nodes["Background"].inputs[1].default_value = 0.55
b.ops.object.light_add(type="SUN", rotation=(0.64, -0.72, -0.34))
sun = b.context.object.data
sun.energy = 4
sun.angle = 0.09
sun.color = (1, 0.83, 0.66)


def mat(n, col, rough=0.32):
    m = b.data.materials.new(n)
    m.use_nodes = True
    t = m.node_tree
    p = t.nodes.get("Principled BSDF")
    p.inputs[0].default_value = (*col, 1)
    p.inputs["Roughness"].default_value = rough
    return m, t, p


b.ops.mesh.primitive_plane_add(size=60)
m, t, p = mat("Oak", (0.3, 0.2, 0.1), 0.39)
b.context.object.data.materials.append(m)
uv = t.nodes.new("ShaderNodeTexCoord")
scale = t.nodes.new("ShaderNodeVectorMath")
scale.operation = "SCALE"
scale.inputs["Scale"].default_value = 21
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
        hue.inputs["Value"].default_value = 0.78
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
for j, c in enumerate(pal):
    m, t, p = mat("Lacquer", c)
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
        elif poly.normal.x > -0.9:
            poly.material_index = 2
    mod = o.modifiers.new("Roundover", "BEVEL")
    mod.width = 0.0012
    mod.segments = 3
    mod.harden_normals = True
    b.ops.object.modifier_apply(modifier=mod.name)
    dots = ink if j in [0, 1, 3] else dark
    for side in [-1, 1]:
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
for k in range(len(A[0]) // 9088):
    for l in range(74):
        N = 32 * 2 ** sum(l >= a for a in (8, 26, 62))
        for h in range(N):
            x = int(8 * 12 * (h + 0.5) / N + l * 0.37) % 12
            tones.append([0, 0, 1, 1, 1, 5, 3, 3, 3, 4, 2, 0][x] if l % 18 not in [0, 1] else 5)
me.attributes["tone"].data.foreach_set("value", np.array(tones, "i"))


def pose(f):
    v = A[f]
    me.vertices.foreach_set("co", v[:, :3].flatten())
    me.attributes["spin"].data.foreach_set("vector", v[:, 3:].flatten())
    me.update()


def shoot(u):
    if u < 36:
        f = 3 + u
        rad = np.interp(f, [4, 10, 16, 22, 28, 34, 40], [0.258, 0.399, 0.554, 0.739, 0.921, 1.101, 1.308])
        aim = Vector((-6.675 + rad, -5.79, 0.035))
        eye = aim + Vector((-0.13, -0.39, 0.225))
        lens = 53
        ap = 6
    elif u < 76:
        f = u - 46 + 20
        aim = Vector((-6.675, -5.79, 0))
        eye = aim + Vector((0.12, -1.5, 3.65)) * (0.54 + (u - 36) * 0.023)
        lens = 37
        ap = 7
    else:
        f = u - 76 + 8
        aim = Vector((1.11, 0, 0))
        eye = aim + Vector((0.05, -4, 24)) * (0.98 + (u - 76) * 0.0012)
        lens = 27
        ap = 8
    cam.location = eye
    cam.rotation_euler = (aim - eye).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.dof.focus_distance = (aim - eye).length
    cam.data.dof.aperture_fstop = ap
    return f


def expose(scene, *args):
    t = max(0, min(79, scene.frame_current_final - 1))
    i = int(t)
    a = t - i
    if a == 0:
        pose(i)
        return
    x = A[i]
    y = A[i + 1]
    d = y - x
    d[:, 3:] = (d[:, 3:] + pi) % (2 * pi) - pi
    v = x + d * a
    me.vertices.foreach_set("co", v[:, :3].flatten())
    me.attributes["spin"].data.foreach_set("vector", v[:, 3:].flatten())
    me.update()


b.app.handlers.frame_change_pre.append(expose)
r.use_motion_blur = True
r.motion_blur_shutter = 0.18
for u in frames:
    start = time.time()
    f = shoot(u)
    pose(f)
    s.frame_set(f + 1)
    render()
    print("TIME", u, time.time() - start, flush=True)
