# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake-local impact meshes and native Blender playback."""
from array import array
from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Vector, Quaternion
from bpy_extras.anim_utils import action_get_channelbag_for_slot

from .cache import key_transforms
from .export import bake_sizes, check_disk, check_memory, root_slot
from .fracture import geometry, surface
from .intent_v2 import impact_samples as samples

CACHE = "physika_impact_playback"


def impact_geometry(obj):
    if obj.animation_data or obj.hide_viewport or obj.hide_render or obj.parent or obj.children:
        raise ValueError(f"{obj.name}: use a visible standalone unanimated impact mesh")
    _, points = geometry(obj)
    return points, [tuple(t.vertices) for t in obj.data.loop_triangles]


def clear(scene):
    if CACHE not in scene:
        return
    for entry in scene[CACHE].values():
        obj = entry["object"]
        if not obj:
            continue
        action = obj.animation_data and obj.animation_data.action
        if entry["root"]:
            ad = obj.animation_data
            generated = entry.get("visibility")
            # A generated action may now live on an NLA strip. Find its
            # original slot independently of the currently active action.
            if generated:
                handle = entry.get("slot")
                slot = next((s for s in generated.slots if handle is None or s.handle == handle), None)
                bag = action_get_channelbag_for_slot(generated, slot) if slot else None
                if bag:
                    for curve in list(bag.fcurves):
                        if curve.data_path in {"hide_render", "hide_viewport"}:
                            bag.fcurves.remove(curve)
                    if (not bag.fcurves and action == generated and ad.action_slot == slot
                            and not ad.drivers and not ad.nla_tracks):
                        obj.animation_data_clear()
                del entry["visibility"]
                action = generated
            obj.hide_render = obj.hide_viewport = False
        else:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
        if action and not action.users:
            bpy.data.actions.remove(action)
    del scene[CACHE]


def visibility(obj, frame, hidden):
    for path in ("hide_render", "hide_viewport"):
        setattr(obj, path, not hidden)
        obj.keyframe_insert(path, frame=frame - 1)
        setattr(obj, path, hidden)
        obj.keyframe_insert(path, frame=frame)


@contextmanager
def install(scene, reader, first, path, recorded):
    if "impact.births" not in reader.manifest["schemas"]:
        yield
        return
    local = {scene.collection, *scene.collection.children_recursive}
    rigid = scene.rigidbody_world.collection
    display = local.difference({rigid, *rigid.children_recursive})
    extra_slots = False
    scene[CACHE] = {}
    roots, objects, retired, previous = {}, {}, set(), {}
    tracks = {}
    try:
        names = {int(o["piece"]): o["name"] for o in reader.manifest["objects"] if o["piece"] != "0"}
        for i, frame, birth, pose in samples(reader, first):
            if pose:
                x, y, z, a, b, c, w = pose
                obj = objects[i]
                q = Quaternion((w, a, b, c))
                if i in previous and q.dot(previous[i]) < 0:
                    q.negate()
                previous[i] = q
                track = tracks[i]
                if frame != obj["physika_birth"] + len(track) // 7:
                    raise ValueError("Nonconsecutive impact poses")
                track.extend((x, y, z, *q))
                continue
            parent, mass, vertices, faces = birth
            if parent not in objects:
                src = objects[parent] = scene.objects[names[parent]]
                # A view layer can exclude an ordinary collection and
                # show only a scene-linked rigid collection, or vice versa.
                collections = [c for c in src.users_collection if c in local]
                extra_slots |= any(c not in display for c in collections)
                roots[parent] = src, geometry(src)[1], collections
                scene[CACHE][str(parent)] = dict(object=src, root=True)
            if parent not in retired:
                if objects[parent].get("physika_birth") == frame:
                    # A whole generation can pass between adjacent samples.
                    unused = objects[parent].animation_data.action
                    objects[parent].animation_data_clear()
                    if not unused.users:
                        bpy.data.actions.remove(unused)
                    objects[parent].hide_render = objects[parent].hide_viewport = True
                else:
                    visibility(objects[parent], frame, True)
                    if parent in names:
                        ad = objects[parent].animation_data
                        entry = scene[CACHE][str(parent)]
                        entry["slot"] = ad.action_slot.handle
                        entry["visibility"] = ad.action
                retired.add(parent)
            src, positions, collections = roots[i] = roots[parent]
            mesh = bpy.data.meshes.new(src.name + " fragment")
            obj = objects[i] = bpy.data.objects.new(mesh.name, mesh)
            scene[CACHE][str(i)] = dict(object=obj, root=False)
            mesh.from_pydata(vertices, [], [f[1:] for f in faces])
            surface(src, mesh, Vector(), faces, positions)
            for collection in collections:
                collection.objects.link(obj)
            obj.rotation_mode = 'QUATERNION'
            obj["physika_mass"] = mass
            obj["physika_parent"] = objects[parent]
            obj["physika_birth"] = frame
            tracks[i] = array("f")
            visibility(obj, frame, False)
        if extra_slots:
            point = scene.rigidbody_world.point_cache
            _, cache_bytes, ram = bake_sizes(point.frame_end - point.frame_start + 1,
                                             sum(map(root_slot, rigid.all_objects)), recorded)
            # Motion already occupies its bytes on the temporary drive.
            check_disk(path, 0, cache_bytes)
            check_memory(ram)
        for i, track in tracks.items():
            if track:
                obj = objects[i]
                key_transforms(obj, obj["physika_birth"], np.frombuffer(track, dtype=np.float32).reshape(-1, 7),
                               {"location": 0, "rotation_quaternion": 3})
        # RNA keeps the last values written during insertion until time
        # advances. Evaluate just our curves to preserve unrelated edits.
        for obj in objects.values():
            ad = obj.animation_data
            if not ad or not ad.action:
                continue
            bag = action_get_channelbag_for_slot(ad.action, ad.action_slot)
            for curve in bag.fcurves:
                value = curve.evaluate(scene.frame_current_final)
                if curve.data_path in {"hide_render", "hide_viewport"}:
                    setattr(obj, curve.data_path, bool(value))
                else:
                    getattr(obj, curve.data_path)[curve.array_index] = value
        scene.update_tag()
        bpy.context.view_layer.update()
        yield
    except BaseException:
        clear(scene)
        raise
