# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolated Cycles process. Never change the artist's scene or preferences."""
import json
from math import pi
from pathlib import Path
import runpy
import sys

import bpy
import numpy as np

job = Path(sys.argv[sys.argv.index("--") + 1])
spec = json.loads(job.read_text())
shader = runpy.run_path(str(Path(__file__).with_name("volume.py")))["shader"]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = 'METAL' if sys.platform == "darwin" else 'CUDA'
prefs.refresh_devices()
for device in prefs.devices:
    device.use = device.type == prefs.compute_device_type
if not any(d.use for d in prefs.devices):
    raise RuntimeError("Cycles needs a Metal or CUDA device")
scene.cycles.device = 'GPU'
scene.cycles.samples = 32
scene.cycles.use_denoising = True
scene.cycles.volume_bounces = 1
scene.render.film_transparent = True
side = spec["side"]
scene.render.resolution_x = scene.render.resolution_y = side
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'OPEN_EXR'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.image_settings.color_depth = '32'
scene.render.filepath = str(job.with_suffix(".exr"))
x, y, z = spec["center"]
distance = spec["length"] + spec["span"]
bpy.ops.object.camera_add(location=(x, y-distance, z), rotation=(pi/2, 0, 0))
scene.camera = bpy.context.object
cam = scene.camera.data
cam.type = 'ORTHO'
cam.ortho_scale = spec["span"]
cam.clip_start = distance * .001
cam.clip_end = distance * 2
for rotation, energy in [((.8, -.5, -.3), 6), ((-.6, .7, 0), 2)]:
    bpy.ops.object.light_add(type='SUN', rotation=rotation)
    bpy.context.object.data.energy = energy
materials = {}
for k, sources in spec["sources"].items():
    objects = []
    for name, path in sources.items():
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        if name not in materials:
            fire = name.startswith("fire.")
            mat = materials[name] = bpy.data.materials.new(name)
            group = shader(mat, (.08, .065, .05) if fire else (.61, .53, .44), fire, spec["spacing"][name])
            if fire:
                # Expose blackbody light for an 8-bit sprite. Leave extinction
                # and the sun-lit scattering unchanged throughout the shot.
                group.inputs["Emission"].default_value = 100
        data = bpy.data.volumes.new(name)
        data.filepath = path
        data.materials.append(materials[name])
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        objects.append(obj)
    pixels = np.zeros((side, side, 4), np.float32)
    if objects:
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath, check_existing=False)
        image.pixels.foreach_get(pixels.ravel())
        bpy.data.images.remove(image)
    np.save(job.parent / f"{k}.npy", pixels[::-1])
    for obj in objects:
        volume = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.volumes.remove(volume)
