# SPDX-License-Identifier: MIT OR Apache-2.0
"""Physika's plain Python host. Respect Blender's registered extension."""

from functools import cache
import sys


@cache
def _standalone():
    import physika_vsim
    from physika_cli import schema

    sys.modules[__name__ + ".schema"] = schema
    sys.modules[__name__ + ".physika_vsim"] = physika_vsim
    from .scene import Material, Scene
    from .take import Take, resume

    return dict(
        Material=Material, Scene=Scene, Take=Take, resume=resume, Error=schema.Error, help=schema.help
    )


if "bpy" in sys.modules:
    # In Python with bpy installed the extension can register after import.
    # Follow the current registration without importing NumPy during startup.
    __physika_api__ = True

    def __getattr__(name):
        if hasattr(getattr(sys.modules.get("bpy"), "types", None), "PHYSIKA_PT_scene"):
            from .api import __getattr__ as extension

            return extension(name)
        if name in {"Material", "Scene", "Take", "resume", "Error", "help"}:
            return _standalone()[name]
        raise AttributeError(name)
else:
    globals().update(_standalone())
