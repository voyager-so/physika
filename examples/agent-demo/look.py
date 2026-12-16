# SPDX-License-Identifier: MIT
"""Production camera and shading. The shared render.py supplies the shot, frames, cached poses and render callback."""

import bpy

scene = bpy.context.scene
scene.camera = scene.objects[shot.title()]
for i in frames:
    scene.frame_set(i)
    render()
