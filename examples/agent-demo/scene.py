# SPDX-License-Identifier: MIT
import bpy
import bmesh
import math
import colorsys
import random
from mathutils import Vector

random.seed(7)
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
s = bpy.context.scene
s.unit_settings.system = "METRIC"
s.unit_settings.scale_length = 1.0
s.render.fps = 96
s.render.fps_base = 1.0
s.frame_start, s.frame_end = 1, 144


# ---------- materials ----------
def mat_wood():
    m = bpy.data.materials.new("LacqueredWood")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    n.clear()
    out = n.new("ShaderNodeOutputMaterial")
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    tc = n.new("ShaderNodeTexCoord")
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1, 1, 1)
    oi = n.new("ShaderNodeObjectInfo")
    # grain: stretched wave + noise, random offset per object
    off = n.new("ShaderNodeVectorMath")
    off.operation = "ADD"
    sc = n.new("ShaderNodeVectorMath")
    sc.operation = "MULTIPLY"
    sc.inputs[1].default_value = (60, 6, 6)
    nz = n.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 40
    nz.inputs["Detail"].default_value = 8
    nz.noise_dimensions = "3D"
    wv = n.new("ShaderNodeTexWave")
    wv.wave_type = "BANDS"
    wv.bands_direction = "Y"
    wv.inputs["Scale"].default_value = 90
    wv.inputs["Distortion"].default_value = 6
    wv.inputs["Detail"].default_value = 3
    rnd = n.new("ShaderNodeVectorMath")
    rnd.operation = "SCALE"
    rnd.inputs["Scale"].default_value = 20
    l.new(tc.outputs["Object"], off.inputs[0])
    l.new(oi.outputs["Random"], rnd.inputs[0] if False else rnd.inputs[3])
    rv = n.new("ShaderNodeCombineXYZ")
    l.new(oi.outputs["Random"], rv.inputs["X"])
    l.new(oi.outputs["Random"], rv.inputs["Z"])
    rv.inputs["Y"].default_value = 0
    sc2 = n.new("ShaderNodeVectorMath")
    sc2.operation = "SCALE"
    sc2.inputs["Scale"].default_value = 30
    l.new(rv.outputs[0], sc2.inputs[0])
    l.new(sc2.outputs[0], off.inputs[1])
    l.new(off.outputs[0], wv.inputs["Vector"])
    l.new(off.outputs[0], nz.inputs["Vector"])
    mixg = n.new("ShaderNodeMath")
    mixg.operation = "MULTIPLY_ADD"
    l.new(wv.outputs["Fac"], mixg.inputs[0])
    mixg.inputs[1].default_value = 0.5
    l.new(nz.outputs["Fac"], mixg.inputs[2])
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[1].position = 0.9
    ramp.color_ramp.elements[0].color = (0.55, 0.55, 0.55, 1)
    ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    l.new(mixg.outputs[0], ramp.inputs[0])
    mul = n.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1
    l.new(oi.outputs["Color"], mul.inputs["A"])
    l.new(ramp.outputs["Color"], mul.inputs["B"])
    l.new(mul.outputs["Result"], bsdf.inputs["Base Color"])
    # varied finish per object: matte / satin / lacquer
    rr = n.new("ShaderNodeMapRange")
    rr.inputs["From Min"].default_value = 0
    rr.inputs["From Max"].default_value = 1
    rr.inputs["To Min"].default_value = 0.18
    rr.inputs["To Max"].default_value = 0.6
    l.new(oi.outputs["Random"], rr.inputs["Value"])
    rg = n.new("ShaderNodeMath")
    rg.operation = "MULTIPLY"
    rg.inputs[1].default_value = 0.35
    l.new(rr.outputs["Result"], bsdf.inputs["Roughness"])
    cw = n.new("ShaderNodeMapRange")
    cw.inputs["To Min"].default_value = 0.0
    cw.inputs["To Max"].default_value = 1.0
    cw.inputs["From Min"].default_value = 0.4
    cw.inputs["From Max"].default_value = 0.6
    cw.clamp = True
    l.new(oi.outputs["Random"], cw.inputs["Value"])
    l.new(cw.outputs["Result"], bsdf.inputs["Coat Weight"])
    bsdf.inputs["Coat Roughness"].default_value = 0.08
    # bump from grain + edge bevel normal
    bp = n.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.25
    bp.inputs["Distance"].default_value = 0.0005
    l.new(mixg.outputs[0], bp.inputs["Height"])
    bv = n.new("ShaderNodeBevel")
    bv.inputs["Radius"].default_value = 0.0006
    bv.samples = 4
    l.new(bv.outputs["Normal"], bp.inputs["Normal"])
    l.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Specular IOR Level"].default_value = 0.5
    l.new(bsdf.outputs[0], out.inputs[0])
    return m


def mat_brass():
    m = bpy.data.materials.new("Brass")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (0.93, 0.66, 0.27, 1)
    b.inputs["Metallic"].default_value = 1.0
    nz = n.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 300
    nz.inputs["Detail"].default_value = 10
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.12, 0.12, 0.12, 1)
    ramp.color_ramp.elements[1].color = (0.3, 0.3, 0.3, 1)
    l.new(nz.outputs["Fac"], ramp.inputs[0])
    l.new(ramp.outputs[0], b.inputs["Roughness"])
    bp = n.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.05
    bp.inputs["Distance"].default_value = 0.0002
    l.new(nz.outputs["Fac"], bp.inputs["Height"])
    l.new(bp.outputs[0], b.inputs["Normal"])
    return m


def mat_floor():
    m = bpy.data.materials.new("Floor")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (0.012, 0.04, 0.06, 1)
    b.inputs["Roughness"].default_value = 0.35
    nz = n.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 900
    nz.inputs["Detail"].default_value = 6
    bp = n.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.15
    bp.inputs["Distance"].default_value = 0.0003
    l.new(nz.outputs["Fac"], bp.inputs["Height"])
    l.new(bp.outputs[0], b.inputs["Normal"])
    nz2 = n.new("ShaderNodeTexNoise")
    nz2.inputs["Scale"].default_value = 3
    nz2.inputs["Detail"].default_value = 3
    r2 = n.new("ShaderNodeMapRange")
    r2.inputs["To Min"].default_value = 0.25
    r2.inputs["To Max"].default_value = 0.5
    l.new(nz2.outputs["Fac"], r2.inputs["Value"])
    l.new(r2.outputs[0], b.inputs["Roughness"])
    return m


wood, brass, floor_m = mat_wood(), mat_brass(), mat_floor()

# ---------- floor + cyclorama backdrop ----------
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.05))
fl = bpy.context.object
fl.name = "Floor"
fl.scale = (30, 8, 0.1)
bpy.ops.object.transform_apply(scale=True)
fl.location = (0, -1.8, -0.05)
fl.data.materials.append(floor_m)
bpy.ops.rigidbody.object_add(type="PASSIVE")
fl.rigid_body.collision_shape = "BOX"
fl.rigid_body.friction = 0.6
fl.rigid_body.restitution = 0.1

bm = bmesh.new()
prof = []
yb, R, H = 2.2, 0.9, 3.5
prof.append((yb - 0.0, 0.0))
for i in range(0, 17):
    a = i / 16 * math.pi / 2
    prof.append((yb + R * math.sin(a), R - R * math.cos(a)))
prof.append((yb + R, H))
rows = []
for y, z in prof:
    rows.append([bm.verts.new((x, y, z)) for x in (-15, 15)])
for a, b in zip(rows[:-1], rows[1:]):
    bm.faces.new((a[0], a[1], b[1], b[0]))
me = bpy.data.meshes.new("Cyc")
bm.to_mesh(me)
bm.free()
cyc = bpy.data.objects.new("Backdrop", me)
s.collection.objects.link(cyc)
for p in me.polygons:
    p.use_smooth = True
cm = bpy.data.materials.new("BackdropMat")
cm.use_nodes = True
cb = cm.node_tree.nodes["Principled BSDF"]
cb.inputs["Base Color"].default_value = (0.02, 0.05, 0.08, 1)
cb.inputs["Roughness"].default_value = 0.6
cyc.data.materials.append(cm)

# ---------- blocks ----------
BL, BW, BH = 0.075, 0.025, 0.02
LAYERS, STEP = 36, math.radians(17)
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0)
for v in bm.verts:
    v.co.x *= BL
    v.co.y *= BW
    v.co.z *= BH
bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.0012, segments=3, profile=0.6, affect="EDGES")
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
bme = bpy.data.meshes.new("Block")
bm.to_mesh(bme)
bm.free()
for p in bme.polygons:
    p.use_smooth = True
bme.materials.append(wood)
first = None
for i in range(LAYERS):
    hue = (i / LAYERS * 0.92 + 0.02) % 1
    for j in range(3):
        o = bpy.data.objects.new(f"Block_{i:02d}_{j}", bme)
        s.collection.objects.link(o)
        off = (j - 1) * (BW + 0.001)
        ang = i * STEP
        o.location = (-math.sin(ang) * off, math.cos(ang) * off, BH / 2 + 0.0001 + i * (BH + 0.0001))
        o.rotation_euler = (0, 0, ang)
        h = (hue + random.uniform(-0.025, 0.025)) % 1
        r, g, b = colorsys.hsv_to_rgb(h, random.uniform(0.8, 1.0), random.uniform(0.6, 0.9))
        o.color = (r**2.6, g**2.6, b**2.6, 1)
        if first is None:
            first = o
            bpy.context.view_layer.objects.active = o
            o.select_set(True)
            bpy.ops.rigidbody.object_add(type="ACTIVE")
            o.select_set(False)
            rb = o.rigid_body
            rb.collision_shape = "BOX"
            rb.mass = 0.026
            rb.friction = 0.55
            rb.restitution = 0.08
            rb.collision_margin = 0.0
            rb.use_margin = True
        else:
            bpy.context.view_layer.objects.active = o
            o.select_set(True)
            bpy.ops.rigidbody.object_add(type="ACTIVE")
            o.select_set(False)
            rb = o.rigid_body
            rb.collision_shape = "BOX"
            rb.mass = 0.026
            rb.friction = 0.55
            rb.restitution = 0.08
            rb.collision_margin = 0.0
            rb.use_margin = True
top = LAYERS * (BH + 0.0001)

# ---------- brass ball ----------
BR = 0.04
bpy.ops.mesh.primitive_uv_sphere_add(
    radius=BR, segments=96, ring_count=48, location=(0.010, 0.006, top + BR + 0.42)
)
ball = bpy.context.object
ball.name = "BrassBall"
bpy.ops.object.shade_smooth()
ball.data.materials.append(brass)
bpy.ops.rigidbody.object_add(type="ACTIVE")
rb = ball.rigid_body
rb.collision_shape = "SPHERE"
rb.mass = 8500 * 4 / 3 * math.pi * BR**3
rb.friction = 0.35
rb.restitution = 0.05
rb.collision_margin = 0.0
rw = s.rigidbody_world
rw.substeps_per_frame = 10
rw.solver_iterations = 30
rw.point_cache.frame_start, rw.point_cache.frame_end = 1, 144
s.gravity = (0, 0, -9.81)

# ---------- lights / world ----------
w = bpy.data.worlds.new("Studio")
s.world = w
w.use_nodes = True
wn = w.node_tree.nodes
wl = w.node_tree.links
bg = wn["Background"]
bg.inputs["Strength"].default_value = 1.0
tcw = wn.new("ShaderNodeTexCoord")
sep = wn.new("ShaderNodeSeparateXYZ")
rp = wn.new("ShaderNodeValToRGB")
rp.color_ramp.elements[0].position = 0.35
rp.color_ramp.elements[1].position = 0.75
rp.color_ramp.elements[0].color = (0.004, 0.005, 0.008, 1)
rp.color_ramp.elements[1].color = (0.05, 0.06, 0.08, 1)
wl.new(tcw.outputs["Generated"], sep.inputs[0])
wl.new(sep.outputs["Z"], rp.inputs[0])
wl.new(rp.outputs[0], bg.inputs["Color"])


def area(name, loc, target, size, power, color, shape="RECTANGLE", sy=None):
    d = bpy.data.lights.new(name, "AREA")
    d.shape = shape
    d.size = size
    if sy:
        d.size_y = sy
    d.energy = power
    d.color = color
    o = bpy.data.objects.new(name, d)
    s.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return o


c = (0, 0, 0.4)
area("Key", (1.6, -1.4, 2.0), c, 1.4, 180, (1.0, 0.93, 0.84))
area("Rim", (-1.6, 1.2, 1.5), c, 0.4, 220, (0.7, 0.85, 1.0), sy=1.6)
area("Fill", (-1.8, -1.6, 0.8), c, 1.2, 40, (0.9, 0.95, 1.0))
area("Top", (0.0, 0.0, 2.4), (0, 0, 0.4), 0.9, 120, (1.0, 0.98, 0.95))
area("Kick", (1.6, 1.4, 0.5), (0, 0, 0.3), 0.3, 80, (1.0, 0.7, 0.45), sy=1.2)


# ---------- cameras ----------
def cam(name, lens, fstop):
    d = bpy.data.cameras.new(name)
    d.lens = lens
    d.sensor_width = 36
    d.dof.use_dof = True
    d.dof.aperture_fstop = fstop
    d.clip_start = 0.02
    d.clip_end = 30
    o = bpy.data.objects.new(name, d)
    s.collection.objects.link(o)
    o.rotation_mode = "QUATERNION"
    return o


def key(o, f, loc, tgt):
    o.location = loc
    o.rotation_quaternion = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y")
    o.data.dof.focus_distance = (Vector(tgt) - Vector(loc)).length
    o.keyframe_insert("location", frame=f)
    o.keyframe_insert("rotation_quaternion", frame=f)
    o.data.dof.keyframe_insert("focus_distance", frame=f)


wide = cam("Wide", 40, 5.6)
mac = cam("Macro", 85, 4.0)
key(wide, 1, (1.3, -2.1, 0.5), (0, 0, 0.42))
key(wide, 70, (1.0, -2.2, 0.42), (0, 0, 0.3))
key(wide, 144, (0.5, -2.4, 0.4), (0.1, 0, 0.18))
key(mac, 1, (0.36, -0.55, 1.08), (0, 0, 1.15))
key(mac, 29, (0.34, -0.5, 0.74), (0, 0, 0.73))
key(mac, 60, (0.32, -0.55, 0.6), (0, 0, 0.55))
key(mac, 100, (0.28, -0.6, 0.2), (0.05, 0, 0.12))
key(mac, 144, (0.22, -0.65, 0.16), (0.1, 0, 0.06))
for o in (wide, mac):
    for fc in o.animation_data.action.fcurves if hasattr(o.animation_data.action, "fcurves") else []:
        for k in fc.keyframe_points:
            k.interpolation = "BEZIER"
s.camera = wide

# ---------- render ----------
r = s.render
r.engine = "CYCLES"
r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 1080, 100
r.use_motion_blur = True
r.motion_blur_shutter = 0.5
s.view_settings.view_transform = "AgX"
s.view_settings.look = "AgX - Medium High Contrast"
s.cycles.samples = 16
s.cycles.use_denoising = True
s.cycles.max_bounces = 3
bpy.ops.object.select_all(action="DESELECT")
