# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage BPHYSICS frames, then let Blender convert them to its embedded cache."""
from contextlib import contextmanager, suppress
from pathlib import Path
import re
import struct
import tempfile
from secrets import token_hex

import bpy
import numpy as np
from bpy_extras.anim_utils import action_get_channelbag_for_slot
from mathutils import Matrix, Quaternion
from .export import action_bindings, action_curves, root_slot


def populate(directory, first, count, indices, poses, animated):
    # PTCACHE_TYPE_RIGIDBODY | TYPEFLAG_COMPRESS selects separate channels.
    # Each has a COMPRESS_NO byte and raw floats. No rigid body info file.
    header = struct.pack("<8sIII", b"BPHYSICS", 6 | (1 << 16), count, (1 << 1) | (1 << 3))
    positions = np.zeros((count, 3), dtype="<f4")
    rotations = np.zeros((count, 4), dtype="<f4")
    for i, rows in enumerate(poses):
        positions[indices] = rows[:, :3]
        rotations[indices, 0] = rows[:, 6]
        rotations[indices, 1:] = rows[:, 3:6]
        for index, track in animated:
            pose = track[i]
            positions[index] = pose[:3]
            rotations[index] = pose[6], *pose[3:6]
        with (directory / str(first + i)).open("xb") as output:
            output.write(header + b"\0")
            output.write(positions)
            output.write(b"\0")
            output.write(rotations)


PARENTS = "_physika_playback_parents"
SYNC = "_physika_mesh_sync"
SYNC_PATH = f'["{SYNC}"].constraints['


def scene_action_targets(scene):
    if scene.animation_data:
        for binding in action_bindings(scene.animation_data):
            if binding.action and binding.action_slot:
                for fc in action_curves(binding.action, binding.action_slot):
                    with suppress(ValueError):  # An unrelated curve may have a missing target.
                        prop = scene.path_resolve(fc.data_path, False)
                        yield getattr(prop, "id_data", None)


def sync_meshes(scene):
    # Even a baked world rebuilds Bullet at start + 1. Blender orders
    # evaluated geometry before SIM, but REBUILD also reads mesh bounds.
    # A field's transform precedes REBUILD. Its Shrinkwrap targets give
    # us the missing geometry -> transform edges, even at zero influence.
    world = scene.rigidbody_world
    targets = [o for o in world.collection.all_objects
               if o.rigid_body and o.rigid_body.type == 'PASSIVE' and o.type == 'MESH'
               and (o.modifiers or o.data.shape_keys or o.data.animation_data)]
    if not targets:
        return
    group = world.effector_weights.collection
    if group:
        # A filtered world only builds dependency edges for fields in
        # that collection. Even an Empty would occupy a rigid cache slot.
        if not group.is_editable:
            raise ValueError(f"{group.name}: make the rigid effector collection local before baking")
        for other in bpy.data.scenes:
            rigid = other.rigidbody_world and other.rigidbody_world.collection
            if other != scene and rigid and (group == rigid or group in rigid.children_recursive):
                raise ValueError(f"{group.name}: use an effector collection outside other rigid worlds")
    helper = bpy.data.objects.new("Physika Mesh Sync", None)
    helper[SYNC] = "Physika Mesh Sync"
    scene[SYNC] = helper
    scene.collection.objects.link(helper)
    helper.hide_select = True
    helper.empty_display_size = .001
    with bpy.context.temp_override(object=helper, active_object=helper):
        bpy.ops.object.forcefield_toggle()
    helper.field.strength = 0
    helper.field.apply_to_location = False
    animated = set(scene_action_targets(scene))
    for obj in targets:
        constraint = helper.constraints.new('SHRINKWRAP')
        constraint.influence = 0
        constraint.target = obj
        if obj in animated:
            # A driver reading a modifier waits for the object's parameters,
            # but Blender can animate that modifier from a different ID.
            # Scene drivers follow scene animation. Build just that edge
            # from our private path to the target's parameters, without
            # depending on other scene drivers (which may read the target).
            # Muted channels still build relations. Object.type is read-only.
            path = f'["{SYNC}"].{constraint.path_from_id()}.target.type'
            edge = scene.animation_data.drivers.new(path)
            edge.mute = True
            edge.driver.type = 'AVERAGE'
    if group and helper.name not in group.all_objects:
        group.objects.link(helper)
    bpy.context.view_layer.update()


def sync_helper(obj):
    return isinstance(obj, bpy.types.Object) and obj.type == 'EMPTY' and obj.get(SYNC) == "Physika Mesh Sync"


def orphan_sync(scene):
    # Deleting the last baked scene bypasses Clear. Its shared field
    # filter can still hold the helper even after the scene ID is gone.
    world = scene.rigidbody_world
    group = world and world.effector_weights.collection
    owners = {other.get(SYNC) for other in bpy.data.scenes if sync_helper(other.get(SYNC))}
    # The old filter may still be linked to this scene even if the user
    # changed filters. A current filter can also be outside the scene.
    for obj in scene.objects:
        if obj.type == 'EMPTY' and sync_helper(obj) and obj.is_editable and obj not in owners:
            yield obj
    if group:
        for obj in group.objects:
            if sync_helper(obj) and obj.is_editable and obj not in owners and obj.name not in scene.objects:
                yield obj


def sync_owner(scene):
    helper = scene.get(SYNC)
    if helper is not None and not sync_helper(helper):
        raise ValueError(f"Scene property {SYNC} is already in use")
    return helper


def clear_sync(scene):
    helper = sync_owner(scene)
    # The scene property can be deleted independently of its channels.
    if scene.animation_data:
        drivers = scene.animation_data.drivers
        for edge in list(drivers):
            if edge.data_path.startswith(SYNC_PATH) and edge.data_path.endswith("].target.type"):
                drivers.remove(edge)
    if SYNC in scene:
        del scene[SYNC]
        if helper:
            if helper.name in scene.collection.objects:
                scene.collection.objects.unlink(helper)
            # A shared filter must retain the field while any copy uses it.
            if not any(other.get(SYNC) == helper for other in bpy.data.scenes):
                bpy.data.objects.remove(helper, do_unlink=True)
    for helper in list(orphan_sync(scene)):
        bpy.data.objects.remove(helper, do_unlink=True)


def reparent(child, parent):
    inverse = child.matrix_parent_inverse.copy()
    child.parent = parent
    child.matrix_parent_inverse = inverse


def restore_parents(scene):
    if PARENTS not in scene:
        return
    for entry in scene[PARENTS].values():
        helper = entry["helper"]
        if helper:
            for child in helper.children:
                reparent(child, entry["parent"])
            action = helper.animation_data.action if helper.animation_data else None
            bpy.data.objects.remove(helper, do_unlink=True)
            if action and not action.users:
                bpy.data.actions.remove(action)
    del scene[PARENTS]


def key_transforms(helper, first, samples, offsets):
    # Bulk fill the action so long bakes don't recalculate handles per key.
    for path in offsets:
        helper.keyframe_insert(path, frame=first)
    ad = helper.animation_data
    bag = action_get_channelbag_for_slot(ad.action, ad.action_slot)
    frames = np.arange(first, first + len(samples), dtype=np.float32)
    for curve in bag.fcurves:
        if curve.data_path not in offsets:
            continue
        values = samples[:, offsets[curve.data_path] + curve.array_index]
        curve.keyframe_points.add(len(samples) - 1)
        curve.keyframe_points.foreach_set("co", np.column_stack((frames, values)).ravel())
        for key in curve.keyframe_points:
            key.interpolation = 'LINEAR'
        curve.update()


def playback_parents(scene, parents, objects, poses, first):
    # Feed the pre-simulation transform from native animation, independent
    # of post-simulation rigid-body sync. Share one Empty per parent.
    motion = {obj: poses[:, i] for i, obj in enumerate(objects)}
    scene[PARENTS] = {}
    for index, (parent, (children, matrices, ancestor, anchor)) in enumerate(parents.items()):
        helper = bpy.data.objects.new("Physika • " + parent.name, None)
        scene[PARENTS][str(index)] = {"helper": helper, "parent": parent}
        scene.collection.objects.link(helper)
        helper.hide_select = True
        helper.empty_display_size = .001
        helper.rotation_mode = 'QUATERNION'
        samples = np.empty((len(poses), 10), dtype=np.float32)
        previous = None
        for i, matrix in enumerate(matrices):
            if ancestor:
                # Replace only the simulated ancestor's rigid frame. Keep
                # inherited scale and animated intermediate parent offsets.
                loc, rot, _ = anchor[i].decompose()
                row = motion[ancestor][i]
                world = Matrix.LocRotScale(row[:3], Quaternion((row[6], *row[3:6])), None)
                matrix = world @ Matrix.LocRotScale(loc, rot, None).inverted() @ matrix
            loc, rot, scale = matrix.decompose()
            if previous and previous.dot(rot) < 0:
                rot.negate()
            previous = rot
            samples[i] = (*loc, *rot, *scale)
        key_transforms(helper, first, samples, {"location": 0, "rotation_quaternion": 3, "scale": 7})
        for child in children:
            reparent(child, helper)
    bpy.context.view_layer.update()


def roots(scene):
    # Recursive collection order includes passive slots and excludes children
    # of compounds. The same order must drive validation and cache installation.
    return [o for o in scene.rigidbody_world.collection.all_objects if root_slot(o)]


@contextmanager
def install(scene, objects, poses, animated, first, parents=None, ordered=None):
    try:
        if parents:
            playback_parents(scene, parents, objects, poses, first)
        sync_meshes(scene)
        if SYNC in scene or parents or ordered is None:
            ordered = roots(scene)
        install_frames(scene, objects, poses, animated, first, ordered)
        yield
    except BaseException:
        point = scene.rigidbody_world.point_cache
        if point.is_baked:
            with bpy.context.temp_override(point_cache=point):
                if 'FINISHED' not in bpy.ops.ptcache.free_bake():
                    raise RuntimeError("Could not roll back rigid bake")
        clear_sync(scene)
        if parents:
            restore_parents(scene)
        raise


def frame_count(point):
    # Blender reports the count before memory size. Translations can
    # put words first and Blender groups thousands with commas.
    match = re.search(r"[0-9]+(?:,[0-9]{3})*", point.info)
    return int(match[0].replace(",", "")) if match else None


def install_frames(scene, objects, poses, animated, first, ordered):
    world = scene.rigidbody_world
    point = world.point_cache
    last = first + len(poses) - 1
    if (point.is_baked or point.is_baking or point.use_disk_cache or point.use_external
            or (point.frame_start, point.frame_end, point.frame_step) != (first, last, 1)):
        raise RuntimeError("Unexpected rigid body cache settings")
    slots = {obj: i for i, obj in enumerate(ordered)}
    indices = np.array([slots[obj] for obj in objects], dtype=np.intp)
    tracks = [(slots[obj], track) for obj, track in animated.items()]
    if not bpy.data.filepath:
        raise RuntimeError("Save the .blend file before baking")
    source = Path(bpy.data.filepath)
    folder = source.with_name("blendcache_" + source.stem)
    try:
        folder.mkdir()
        created = True
    except FileExistsError:
        if not folder.is_dir():
            raise
        created = False
    # Leave room for the frame suffix on Windows while isolating each bake.
    name = "Physika" + token_hex(8)
    paths = [folder / f"{name}_{frame:06d}_00.bphys" for frame in range(first, last + 1)]
    old_name, old_index = point.name, point.index
    try:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            populate(Path(tmp), first, len(slots), indices, poses, tracks)
            # Scene caches have no object owner. Never let Blender derive a
            # name, allocate an object index, or delete a nonzero index.
            point.name = name
            point.index = 0
            if point.name != name or point.index != 0:
                raise RuntimeError("Could not set rigid body cache filename")
            point.use_disk_cache = True
            if not point.use_disk_cache:
                raise RuntimeError("Could not enable disk cache")
            # Enabling may have exported previous unbaked preview frames.
            try:
                for frame, path in enumerate(paths, first):
                    (Path(tmp) / str(frame)).replace(path)
            except OSError:
                # Never import a partially published sequence on rollback.
                for path in paths:
                    path.unlink(missing_ok=True)
                raise
            point.use_disk_cache = False
            if point.use_disk_cache or any(path.exists() for path in paths):
                raise RuntimeError("Blender did not consume the rigid body files")
    finally:
        if point.use_disk_cache:
            point.use_disk_cache = False
        point.index = old_index
        point.name = old_name
        for path in paths:
            path.unlink(missing_ok=True)
        if created:
            with suppress(OSError):
                folder.rmdir()
    with bpy.context.temp_override(point_cache=point):
        if 'FINISHED' not in bpy.ops.ptcache.bake_from_cache() or not point.is_baked:
            raise RuntimeError("Blender could not mark the rigid body cache baked")
    if frame_count(point) != len(poses):
        raise RuntimeError(f"Incomplete rigid cache import. Expected {len(poses)} frames, got {point.info}")
    # Refresh the viewport without frame_set, which loses unkeyed edits.
    if last > first and scene.frame_current_final > first:
        scene.update_tag()
        bpy.context.view_layer.update()
