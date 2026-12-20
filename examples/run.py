# SPDX-License-Identifier: MIT
"""Build, bake and audit one independent scene in a fresh Blender process."""

from pathlib import Path
import json
import math
import runpy
import sys
import time
import bpy
import physika as v

sys.path.insert(0, str(Path(__file__).resolve().parent))
from settings import args, root, tiny, out


def measure(scene, objects, start):
    name = args.scene
    frame = min(
        scene.frame_end,
        {
            "supermarket": 19,
            "tower-split": 20,
            "earthquake": 20,
            "dominoes": 70,
            "jenga": 961,
            "rube-goldberg": 1081,
            "agent-demo": 25,
            "implosion": 139,
        }.get(name, scene.frame_end),
    )
    scene.frame_set(frame)

    def height(o):
        return o.matrix_world[2][3]

    def up(o):
        return o.matrix_world.to_quaternion().to_matrix()[2][2]

    if not objects or not all(math.isfinite(height(o)) for o in objects):
        raise ValueError("Invalid playback")
    result = dict(frame=frame, dynamic=len(objects))
    if name in ("tower-split", "supermarket"):
        threshold = 1 if name == "tower-split" else 0.2
        result["dropped"] = sum(z - height(o) > threshold for o, z in start.items())
        result["tested"] = len(start)
        if name == "tower-split":
            scene.frame_set(scene.frame_end)
            drops = [z - height(o) for o, z in start.items()]
            if not all(map(math.isfinite, drops)):
                raise ValueError("Nonfinite final tower pose")
            result["late_dropped"] = sum(d > threshold for d in drops)
    elif name == "earthquake":
        result["pier_z"] = height(scene.objects["pier"])
    elif name == "avalanche":
        result["below_minus_one"] = sum(height(o) < -1 for o in objects)
    elif name == "bowling":
        result["pins_down"] = sum(up(o) < 0.5 for o in objects if o.name.startswith("P"))
    elif name == "galton":
        result["in_bins"] = sum(height(o) < 0.3 and abs(o.matrix_world[0][3]) <= 0.495 for o in objects)
    elif name == "implosion":
        result["highest_deck_z"] = max(height(o) for o in objects if o.name.startswith("Deck"))
    elif name == "agent-demo":
        result["bottom_z"] = height(scene.objects["Block_00_1"])
    elif name == "jenga":
        result["dropped_10cm"] = sum(z - height(o) > 0.1 for o, z in start.items())
    elif name == "rube-goldberg":
        result["tiles_past_45"] = sum(
            up(o) < math.cos(math.pi / 4) for o in objects if o.name.startswith("Tile")
        )
        result["bricks_moved_5cm"] = sum(
            (o.matrix_world.translation - p).length > 0.05 for o, p in start.items()
        )
    else:
        result["past_45"] = sum(o.matrix_world[2][2] < math.cos(math.pi / 4) for o in objects)
        if name == "dominoes":
            result["at_least_64"] = sum(o.matrix_world[2][2] <= math.cos(math.radians(64)) for o in objects)
    return result


out.mkdir(parents=True, exist_ok=False)
bpy.ops.wm.read_homefile(use_empty=True)
# Set the time base even if the startup file was saved with custom render settings.
bpy.context.scene.render.fps = 24
bpy.context.scene.render.fps_base = 1
bpy.context.scene.frame_start = 1
sys.path.insert(0, str(root / args.scene))
runpy.run_path(str(root / args.scene / "scene.py"))
scene = bpy.context.scene
world = scene.rigidbody_world
if tiny:
    scene.frame_end = world.point_cache.frame_end = 4
scene.frame_set(1)
path = str(out / "scene.blend")
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=path)
objects = [
    o for o in world.collection.all_objects if o.rigid_body.type == "ACTIVE" and not o.rigid_body.kinematic
]
start = {}
if args.scene in ("tower-split", "supermarket"):
    start = {
        o: o.matrix_world[2][3]
        for o in objects
        if args.scene == "tower-split" or o.name[0] == "p" and o.name[1].isdigit()
    }
if args.scene == "jenga":
    start = {o: o.matrix_world[2][3] for o in objects}
if args.scene == "rube-goldberg":
    start = {o: o.matrix_world.translation.copy() for o in objects if o.name.startswith("Brick")}
t = time.perf_counter()
if args.engine == "physika":
    report = v.bake()
else:
    bpy.ops.ptcache.bake_all(bake=True)
elapsed = time.perf_counter() - t
if not world.point_cache.is_baked:
    raise RuntimeError("No baked cache")
result = dict(
    tiny=tiny,
    subset=args.subset,
    scene=args.scene,
    engine=args.engine,
    seconds=elapsed,
    **measure(scene, objects, start),
)
if args.engine == "physika":
    if any(m["records"] for k, m in report["modules"].items() if k in ("smoke", "fire")):
        result["gas"] = "skipped (requires Metal or Vulkan)" if report["gas_skipped"] else "baked"
    result["breaks"] = report["breaks"]
    result["engine_seconds"] = report["timings"]["engine"]
print(json.dumps(result), flush=True)
(out / "result.json").write_text(json.dumps(result, indent=2))
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=path)
# Release Bullet constraints before Blender frees the objects they reference.
bpy.ops.rigidbody.world_remove()
