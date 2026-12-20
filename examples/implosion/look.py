# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy as b
import os
import random
import time
from mathutils import Vector

s = b.context.scene
random.seed(17)
r = s.render
r.engine = "CYCLES"
r.resolution_x = 1920
r.resolution_y = 1080
scale = 100
samples = 48
r.resolution_percentage = int(scale)
s.cycles.samples = int(samples)
s.cycles.use_denoising = True
s.cycles.use_adaptive_sampling = True
s.cycles.adaptive_threshold = 0.022
s.cycles.adaptive_min_samples = 12 if int(scale) == 100 else 0
s.cycles.max_bounces = 3
s.cycles.volume_bounces = 0
s.cycles.volume_step_rate = 2
r.use_motion_blur = int(scale) > 40
r.motion_blur_shutter = 0.36
# Reusing Cycles data across shutter samples makes stationary faces flash black.
r.use_persistent_data = False
s.view_settings.view_transform = "AgX"
s.view_settings.look = "AgX - Medium High Contrast"
s.world.use_nodes = True
nt = s.world.node_tree
sky = nt.nodes.new("ShaderNodeTexEnvironment")
sky.image = b.data.images.load(os.path.abspath("art/sky.hdr"))
bg = nt.nodes.get("Background")
nt.links.new(sky.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = 1.3
mix = nt.nodes.new("ShaderNodeMixRGB")
nt.links.new(nt.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], mix.inputs[0])
nt.links.new(sky.outputs[0], mix.inputs[1])
mix.inputs[2].default_value = (0.85, 1.02, 1.28, 1)
nt.links.new(mix.outputs[0], bg.inputs[0])
s.view_settings.exposure = 0.54
# Long sightlines through the street plume need more contrast against
# the sunlit rubble. Use the generated material's optical-depth control.
for obj in s.objects:
    if obj.type == "VOLUME" and obj.get("physika_kind") == "smoke":
        for node in obj.data.materials[0].node_tree.nodes:
            if node.type == "GROUP" and node.node_tree.get("physika_volume"):
                node.inputs["Extinction"].default_value = 4
if shot == "pier":
    b.ops.object.light_add(type="AREA", location=(9.7, -11, 2.7))
    light = b.context.object
    light.data.energy = 72
    light.data.size = 2.3
    light.data.color = (1, 0.81, 0.61)
    light.rotation_euler = Vector((-1.7, 3, -1.5)).to_track_quat("-Z", "Y").to_euler()
b.ops.object.light_add(type="SUN")
sun = b.context.object
sun.data.energy = 6
sun.data.angle = 0.025
sun.data.color = (1, 0.68, 0.4)
sun.rotation_euler = Vector((-0.85, 0.39, -0.48)).to_track_quat("-Z", "Y").to_euler()


def material(n, c, m=0):
    a = b.data.materials.new(n)
    a.use_nodes = True
    p = a.node_tree.nodes.get("Principled BSDF")
    p.inputs[0].default_value = (*c, 1)
    p.inputs["Metallic"].default_value = m
    return a


def texture(a, size):
    nt = a.node_tree
    p = nt.nodes.get("Principled BSDF")
    im = nt.nodes.new("ShaderNodeTexImage")
    im.image = b.data.images.load(
        os.path.abspath("cast.jpg" if a.name == "Cast" else "art/asphalt_02.jpg"), check_existing=True
    )
    im.projection = "BOX"
    mul = nt.nodes.new("ShaderNodeVectorMath")
    mul.operation = "SCALE"
    mul.inputs["Scale"].default_value = size
    nt.links.new(nt.nodes.new("ShaderNodeTexCoord").outputs["Object"], mul.inputs[0])
    nt.links.new(mul.outputs[0], im.inputs[0])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.045
    nt.links.new(im.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], p.inputs["Normal"])
    if a.name in ("Cast", "Tar"):
        nt.links.new(im.outputs[0], p.inputs[0])


texture(b.data.materials["Cast"], 0.67)
texture(b.data.materials["Tar"], 0.23)
# Slight variations between curtain-wall coatings, constant across each pane.
tints = []
for c in [
    (0.018, 0.052, 0.063),
    (0.042, 0.1, 0.122),
    (0.083, 0.14, 0.155),
    (0.021, 0.044, 0.055),
    (0.13, 0.17, 0.18),
]:
    a = material("Coating", c, 0.72)
    p = a.node_tree.nodes.get("Principled BSDF")
    p.inputs["Roughness"].default_value = 0.115
    tints.append(a)
for o in s.objects:
    if o.name.startswith("Pane") and o.type == "MESH" and o.rigid_body:
        x, y, z = o.location
        u = x if abs(y) > 8.75 else y
        rng = random.Random(40 * int(z / 3.25) + int((u + 9) / 2.25))
        slot = o.material_slots[0]
        slot.link = "OBJECT"
        slot.material = rng.choices(tints, [2, 8, 3, 1, 1])[0]
# Add fine aggregate texture to freshly exposed concrete faces.
nt = b.data.materials["Cast"].node_tree
p = nt.nodes.get("Principled BSDF")
noise = nt.nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 97
noise.inputs["Detail"].default_value = 5
nt.links.new(nt.nodes.new("ShaderNodeTexCoord").outputs["Object"], noise.inputs[0])
grain = nt.nodes.new("ShaderNodeBump")
grain.inputs["Distance"].default_value = 0.006
nt.links.new(noise.outputs[0], grain.inputs["Height"])
nt.links.new(p.inputs["Normal"].links[0].from_socket, grain.inputs["Normal"])
nt.links.new(grain.outputs[0], p.inputs["Normal"])
mix = nt.nodes.new("ShaderNodeMixRGB")
mix.blend_type = "MULTIPLY"
mix.inputs[0].default_value = 0.86
nt.links.new(p.inputs[0].links[0].from_socket, mix.inputs[1])
nt.links.new(noise.outputs[0], mix.inputs[2])
nt.links.new(mix.outputs[0], p.inputs[0])
for o in s.objects:
    if o.name.startswith("Block"):
        o.hide_render = True
with b.data.libraries.load(os.path.abspath("district.blend"), link=True) as (src, dst):
    dst.objects = src.objects
for o in dst.objects:
    if o:
        s.collection.objects.link(o)
# Atmospheric attenuation over the skyline
b.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 60))
fog = b.context.object
fog.scale = (275, 275, 120)
fog.display_type = "WIRE"
a = material("Air", (0.7, 0.75, 0.8))
nt = a.node_tree
out = nt.nodes.get("Material Output")
nt.links.remove(out.inputs[0].links[0])
scatter = nt.nodes.new("ShaderNodeVolumeScatter")
scatter.inputs[0].default_value = (0.68, 0.79, 0.98, 1)
scatter.inputs[1].default_value = 0.00085
scatter.inputs[2].default_value = 0.25
nt.links.new(scatter.outputs[0], out.inputs["Volume"])
fog.data.materials.append(a)
b.ops.object.camera_add()
cam = s.camera = b.context.object
cam.data.clip_end = 800
for f, t in [(1, 0), (37, 0.07), (101, 0.87), (173, 1)]:
    if shot == "wide":
        pos = (91 - 12 * t, -91 + 8 * t, 45)
        target = (0, 0, 31 - 21 * t)
        lens = 30
    elif shot == "pier":
        pos = (10.45, -11.6, 1.05)
        target = (8, -8, 1.41 - 0.85 * t)
        lens = 59
    else:
        pos = (13.4, -34 - 2 * t, 1.27)
        target = (10, -12, 3.55)
        lens = 28
    cam.location = pos
    cam.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    for k in ("location", "rotation_euler"):
        cam.keyframe_insert(k, frame=f)
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = (Vector(target) - Vector(pos)).length
    cam.data.dof.aperture_fstop = 3.2 if shot == "pier" else 6
    cam.data.dof.keyframe_insert("focus_distance", frame=f)
start = time.time()
for f in frames:
    if shot == "pier":
        s.frame_set(1 + (f - 1) // 4, subframe=((f - 1) % 4) / 4)
    else:
        s.frame_set(f)
    render()
    print("TIME", f, time.time() - start, flush=True)
