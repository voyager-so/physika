# SPDX-License-Identifier: MIT
"""Read the actual baked world matrices, then dress and photograph the scene."""

import sys
import runpy
from pathlib import Path
import bpy
import numpy as np

root = Path(__file__).resolve().parent
name, shot, first, last, folder = sys.argv[sys.argv.index("--") + 1 :]
sys.path[:0] = [str(root), str(root / name)]
scene = bpy.context.scene
world = scene.rigidbody_world
if not world.point_cache.is_baked:
    raise RuntimeError("Expected a saved bake")
# A baked cache supplies every pose. Keep Bullet from rebuilding live joints
# that can outlast their bodies when the photographic set replaces the scene.
world.constraints = None
scene.frame_set(1)
frames = range(int(first), int(last) + 1)
indices = iter(frames)


def render():
    s = bpy.context.scene
    s.render.image_settings.file_format = "PNG"
    s.render.filepath = str(Path(folder) / f"{next(indices):04d}.png")
    bpy.ops.render.render(write_still=True)


def geometry(mesh):
    return [v.co[:] for v in mesh.vertices], [p.vertices[:] for p in mesh.polygons]


def sample(objects, shape, pose):
    # Keep the million-tile pose array on disk.
    data = np.lib.format.open_memmap("poses.npy", "w+", np.float32, (scene.frame_end, len(objects), *shape))
    for i in range(scene.frame_end):
        scene.frame_set(i + 1)
        data[i] = [pose(o.matrix_world) for o in objects]
    scene.frame_set(1)
    return data


context = dict(render=render, frames=frames, shot=shot)
objects = sorted(world.collection.all_objects, key=lambda o: o.name)
if name in ("tower-split", "jenga"):
    if name == "tower-split":
        context["geo"] = [(o.name, o.location[:], *geometry(o.data)) for o in objects]
    else:
        objects = [o for o in objects if o.name.startswith("piece") or o.name == "prod"]
    context["data"] = sample(objects, (4, 4), lambda m: tuple(map(tuple, m)))
elif name == "galton":
    context["data"] = sample(
        [o for o in objects if o.rigid_body.type == "ACTIVE"], (3,), lambda m: m.translation[:]
    )
elif name in ("avalanche", "bowling", "dominoes"):
    if name == "avalanche":
        context["land_geometry"] = geometry(scene.objects["Pass"].data)
        objects = [o for o in objects if o.name.startswith("R")]
        context["meta"] = np.array([(int(o.data.name), o.scale.x) for o in objects])
    else:
        objects = [o for o in objects if o.rigid_body.type == "ACTIVE"]
    context["data"] = sample(objects, (6,), lambda m: (*m.translation, *m.to_euler()))
elif name == "supermarket":
    context["names"] = [o.name for o in objects]
    context["data"] = sample(objects, (7,), lambda m: (*m.translation, *m.to_quaternion()))
elif name == "dominoes-logo":

    def tile_order(o):
        batch, _, index = o.name.partition(".")
        return batch, int(index or 0)

    def pose(m):
        w, x, y, z = m.to_quaternion()
        return (*m.translation, x, y, z, w)

    tiles = sorted((o for o in objects if o.rigid_body.type == "ACTIVE"), key=tile_order)
    context["data"] = sample(tiles, (7,), pose)
if "data" in context:
    # The look rebuilds geometry from sampled poses and discards the source scene.
    bpy.ops.rigidbody.world_remove()
if scene.world is None:
    scene.world = bpy.data.worlds.new("Sky")
runpy.run_path(str(root / name / "look.py"), init_globals=context)
if next(indices, None) is not None:
    raise RuntimeError("Incomplete frame range")
