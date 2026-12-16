# SPDX-License-Identifier: GPL-3.0-or-later
"""Installed by Blender as the physika wheel, outside any repository."""
import sys

import bpy

__physika_api__ = True


def __getattr__(name):
    # Follow the registered class even across extension reloads and repo renames.
    addon = sys.modules[bpy.types.PHYSIKA_PT_scene.__module__]
    if name == "_addon":
        return addon
    if name in {"cloth", "liquid", "soft", "grains", "collider"}:
        addon.help(name)
    return getattr(addon, name)
