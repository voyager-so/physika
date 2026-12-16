"""Run after isolated installation, as described in README.md."""
from decimal import Decimal
import errno
from fractions import Fraction
import hashlib
from importlib import import_module
import json
import struct
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import Mock, patch

import bpy
from mathutils import Vector
import numpy as np
from physika import _addon as addon

assert sys.modules.get("physika") is not addon, "Blender flags top-level extension aliases"

generator = Path(__file__).resolve().parents[1] / "engine/tests/make_scenes.py"


def rigid_cube(location=(0, 0, 0), size=2, kind='ACTIVE'):
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    bpy.ops.rigidbody.object_add(type=kind)
    return bpy.context.object


def box(location, size, kind='ACTIVE'):
    obj = rigid_cube(location, size, kind)
    obj.rigid_body.collision_shape = 'BOX'
    return obj


def panel_checks():
    from types import SimpleNamespace
    from unittest.mock import Mock

    bpy.ops.wm.read_homefile(use_empty=True)
    rigid_cube()
    scene = bpy.context.scene
    point = scene.rigidbody_world.point_cache
    point.frame_start, point.frame_end = 5, 120
    for frame in range(5, 21):
        scene.frame_set(frame)
    with bpy.context.temp_override(point_cache=point):
        assert bpy.ops.ptcache.bake_from_cache() == {'FINISHED'}
    assert point.is_baked and addon._bake_label(point) == "Baked · 5–20", point.info
    translated = SimpleNamespace(info="Bellekte 1,234 çerçeve (2 MiB)", frame_start=5, frame_step=1,
                                 use_external=False, is_frame_skip=False, use_disk_cache=False)
    assert addon._bake_label(translated) == "Baked · 5–1238"
    translated.frame_start = 0
    assert addon._bake_label(translated) == "Baked · 1234 frames"
    translated.frame_start = 5
    translated.is_frame_skip = True
    assert addon._bake_label(translated) == "Baked · 1234 frames"
    addon.clear()
    panel = Mock()
    job = SimpleNamespace(scene=scene, first=5, last=120, completed=29, timer=True, window=object())
    with patch.object(addon, "active_bake", job):
        for window, text in [(job.window, "Baking · Esc to cancel"), (object(), "Baking")]:
            addon.PHYSIKA_PT_scene.draw(panel, SimpleNamespace(scene=scene, window=window))
            panel.layout.box().progress.assert_called_with(factor=.25, text=text)
    print("PASS partial bake and window-specific Esc hint")


def floor_test():
    bpy.ops.wm.read_homefile(use_empty=True)
    # Two ledges with a gap over a catch floor. A hull would bridge the gap.
    me = bpy.data.meshes.new("ledges")
    verts = [(x, y, 2) for a, b in [(-6, -1), (1, 6)] for x, y in [(a,-4),(b,-4),(b,4),(a,4)]]
    me.from_pydata(verts, [], [(0,1,2,3), (4,5,6,7)])
    floor = bpy.data.objects.new("upper floor", me)
    bpy.context.scene.collection.objects.link(floor)
    bpy.context.view_layer.objects.active = floor
    bpy.ops.rigidbody.object_add(type='PASSIVE')
    floor.rigid_body.collision_shape = 'MESH'
    bpy.ops.mesh.primitive_cube_add(location=(0,0,-0.5))
    bpy.context.object.dimensions = (20,20,1)
    bpy.ops.rigidbody.object_add(type='PASSIVE')
    bpy.context.object.rigid_body.collision_shape = 'BOX'
    for x, shape in enumerate(['CAPSULE','SPHERE','CYLINDER']):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.25, location=((x-1)*3,0,4))
        o = bpy.context.object
        o.name = shape + " test"
        if x != 1:
            o.scale.z = 3
        bpy.ops.rigidbody.object_add()
        o.rigid_body.collision_shape = shape
    o.rotation_mode = 'ZYX'
    o.keyframe_insert("location", frame=1)
    bpy.context.scene.rigidbody_world.point_cache.frame_end = 96


def snapshot(sc):
    result = {}
    for o in sc.objects:
        ad = o.animation_data
        animation = None
        if ad:
            animation = (ad.action.name if ad.action else None, ad.action_slot_handle, ad.last_slot_identifier,
                         ad.action_extrapolation, ad.action_blend_type, ad.action_influence)
        result[o.name] = (o.rotation_mode, o.location[:], o.rotation_euler[:], o.rotation_quaternion[:],
                          o.rotation_axis_angle[:], o.scale[:], animation)
    return result


def refused(message):
    try:
        bpy.ops.physika.bake()
    except RuntimeError as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(f"Expected refusal: {message}")
    assert addon.active_bake is None


def scene_checks(root):
    print("TEST scene restoration, failure and exporter validation", flush=True)
    floor_test()
    refused("Save the .blend")
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "scene.blend"))
    bpy.ops.mesh.primitive_cube_add()
    empty = bpy.context.object
    empty.name = "Missing collider"
    empty.data.clear_geometry()
    bpy.ops.rigidbody.object_add()
    empty.rigid_body.collision_shape = 'CONVEX_HULL'
    empty.rigid_body.mesh_source = "DEFORM"
    empty.modifiers.new("Duplicate", "ARRAY")
    refused("Missing collider: convex hull has no vertices")
    bpy.data.objects.remove(empty, do_unlink=True)
    sc = bpy.context.scene
    world = sc.rigidbody_world
    for call in (lambda: addon.bake(""), lambda: addon.preview([1], root, False)):
        try:
            call()
        except (RuntimeError, ValueError) as exc:
            assert "active" in str(exc)
        else:
            raise AssertionError("Invalid scene accepted")
    world.point_cache.frame_end = world.point_cache.frame_start = 1
    cube = sc.objects["CYLINDER test"]
    cube.animation_data.last_slot_identifier = "OB original slot"
    cube.animation_data.action_slot = None
    cube.animation_data.last_slot_identifier = "OB unassigned slot"
    cube.animation_data.action_blend_type = 'ADD'
    cube.animation_data.action_influence = 0.4
    capsule = sc.objects["CAPSULE test"]
    capsule.rotation_mode = 'AXIS_ANGLE'
    capsule.rotation_axis_angle = (0.6, 0.0, 1.0, 0.0)
    capsule.rotation_euler = (0.1, 0.2, 0.3)
    capsule.rotation_quaternion = (0.9, 0.1, 0.2, 0.3)
    capsule.keyframe_insert("location", frame=1)
    sc.objects["SPHERE test"].animation_data_create().last_slot_identifier = "OB empty animation"
    camera = bpy.data.objects.new("Animated camera", bpy.data.cameras.new("Animated camera"))
    sc.collection.objects.link(camera)
    camera.data.keyframe_insert("lens", frame=1)
    sc.frame_set(2, subframe=0.25)
    actions = set(bpy.data.actions.keys())
    assert cube.animation_data.action and not cube.animation_data.action_slot

    sc.render.frame_map_new += 1
    refused("time remapping")
    sc.render.frame_map_new = sc.render.frame_map_old
    control = capsule.constraints.new('LIMIT_DISTANCE')
    control.target = camera
    addon.export(sc, root / "input", lambda _: None)
    control.mute = True
    addon.export(sc, root / "input", lambda _: None)
    world.point_cache.frame_end = 3
    for prop in ("enabled", "mute"):
        for frame, muted in [(1, True), (3, False)]:
            control.mute = muted
            control.keyframe_insert(prop, frame=frame)
        control.mute = True
        # Both aliases may change after release. The simulated pose
        # takes precedence over the transform constraint at those frames.
        dynamic, _, end, animated, *_ = addon.export(sc, root / "input", lambda _: None)
        assert capsule in dynamic and capsule not in animated and end == 3
        for frame in (1, 3):
            control.keyframe_delete(prop, frame=frame)
    world.point_cache.frame_end = 1
    capsule.constraints.remove(control)
    capsule.scale.x = 0
    refused("zero body scale")
    capsule.scale.x = 1
    physical = [o for o in sc.objects if o.rigid_body and o.rigid_body.type == 'ACTIVE']
    for o in physical:
        o.rigid_body.kinematic = True
    refused("without dynamic bodies")
    for o in physical:
        o.rigid_body.kinematic = False
    other_scene = bpy.data.scenes.new("Other scene")
    other_scene.collection.objects.link(capsule)
    refused("shared with another scene")
    bpy.data.scenes.remove(other_scene)

    # A topology-changing modifier belongs to Final, while Base must use the original mesh.
    floor = sc.objects["upper floor"]
    collision = floor.modifiers.new("Collision", 'COLLISION')
    displace = floor.modifiers.new("Raise floor", 'DISPLACE')
    displace.direction = 'Z'
    displace.strength = 2
    modifier = floor.modifiers.new("Duplicate floor", 'ARRAY')
    modifier.count = 2
    path = root / "input"
    for source, triangles in [('BASE', 4), ('FINAL', 8), ('DEFORM', 4)]:
        floor.rigid_body.mesh_source = source
        addon.export(sc, path, lambda _: None)
        data = next(line.split() for line in path.read_text().splitlines() if "PASSIVE 0 1 MESH" in line)
        assert len(data[28:]) == 9 * triangles
        assert np.allclose(np.array(data[30::3], dtype=float), 2 if source == 'BASE' else 3)
    world.point_cache.frame_end = 2
    ball = sc.objects["SPHERE test"]
    for vertex in ball.data.vertices:
        vertex.co.x *= 2
    for frame, y in [(1, 1), (2, 2)]:
        ball.scale = (1, y, 1)
        ball.keyframe_insert("scale", frame=frame)
    floor.rigid_body.use_deform = True
    displace.keyframe_insert("strength", frame=1)
    displace.strength = 4
    displace.keyframe_insert("strength", frame=2)
    addon.export(sc, path, lambda _: None)
    update = next(line.split() for line in path.read_text().splitlines() if line.startswith("deform 2 "))
    assert np.allclose(np.array(update[5::3], dtype=float), 4)
    rows = [line.split() for line in path.read_text().splitlines()]
    sphere = next(row for row in rows if row[0] == "body" and row[5] == "SPHERE")
    resize = next(row for row in rows if row[:3] == ["resize", "2", sphere[1]])
    assert np.allclose(np.array(sphere[25:29], float), [1, .5, .5, .5])
    assert np.allclose(np.array(resize[3:], float), [1, 1, .5])
    for vertex in ball.data.vertices:
        vertex.co.x /= 2
    bpy.data.actions.remove(ball.animation_data.action)
    ball.scale = (1, 1, 1)
    bpy.data.actions.remove(floor.animation_data.action)
    floor.animation_data_clear()
    # Scene F-curves can address an off-scene member through the world.
    # Its evaluated modifier prefix must follow the same animation.
    from bpy_extras.anim_utils import action_get_channelbag_for_slot
    sc.collection.objects.unlink(floor)
    for frame in (1, 2):
        sc.gravity.x = frame * 2
        sc.keyframe_insert("gravity", index=0, frame=frame)
    ad = sc.animation_data
    curve = action_get_channelbag_for_slot(ad.action, ad.action_slot).fcurves[0]
    curve.data_path = 'rigidbody_world.collection.objects["upper floor"].modifiers["Raise floor"].strength'
    sc.gravity.x = 0
    prior = displace.driver_add("strength")
    prior.mute = True
    sampled_frames = []

    def observe_frame(scene, *_):
        sampled_frames.append(scene.frame_current)

    bpy.app.handlers.frame_change_post.append(observe_frame)
    try:
        addon.export(sc, path, lambda _: None)
    finally:
        bpy.app.handlers.frame_change_post.remove(observe_frame)
    assert sampled_frames.count(2) == 1, sampled_frames
    assert prior.mute
    displace.driver_remove("strength")
    update = next(line.split() for line in path.read_text().splitlines() if line.startswith("deform 2 "))
    assert np.allclose(np.array(update[5::3], dtype=float), 4)
    assert floor.name not in sc.objects and displace.strength == 4
    bpy.data.actions.remove(ad.action)
    sc.animation_data_clear()
    world.point_cache.frame_end = 1
    floor.rigid_body.use_deform = False
    # A world-only collider still has a slot, and a collapsed local axis
    # must neither thicken its hull nor change membership in the live scene.
    floor.rigid_body.collision_shape = 'CONVEX_HULL'
    floor.scale.z = 0
    addon.export(sc, path, lambda _: None)
    assert floor.name not in sc.objects
    hull = next(line.split() for line in path.read_text().splitlines() if "PASSIVE 0 1 CONVEX_HULL" in line)
    assert float(hull[27]) == 0
    sc.collection.objects.link(floor)
    floor.scale.z = 1
    floor.rigid_body.collision_shape = 'MESH'
    floor.modifiers.remove(modifier)
    floor.modifiers.remove(displace)
    floor.modifiers.remove(collision)
    floor.rigid_body.mesh_source = 'BASE'
    assert world.enabled and (sc.frame_current, sc.frame_subframe) == (2, 0.25)
    bpy.context.view_layer.update()
    capsule.location.y = 9
    camera.data.lens = 33
    before = snapshot(sc)
    addon.export(sc, path, lambda _: None)
    after = snapshot(sc)
    assert after == before and camera.data.lens == 33, (
        {key: (before[key], after[key]) for key in before if before[key] != after[key]}, camera.data.lens)

    original_engine, original_export, original_populate = addon.ENGINE, addon.export, addon.cache.populate
    fake_engine = root / "fake-engine"
    directories = []

    def track_export(scene, path, warn, rows):
        directories.append(path.parent)
        return original_export(scene, path, warn, rows)

    addon.export = track_export
    try:
        addon.ENGINE = fake_engine
        refused("engine missing")
        if os.name == "posix":
            fake_engine.write_text('#!/bin/sh\nprintf "PROGRESS 1 1\\n"\nkill -9 "$$"\n')
            fake_engine.chmod(0o700)
            refused("signal 9")
            fake_engine.write_text('#!/bin/sh\nprintf "ERROR broken engine\\n"\nexit 1\n')
            refused("ERROR broken engine")
            names = original_export(sc, path, lambda _: None)[4]
            fake_engine.write_text('#!/bin/sh\nprintf "ERROR 0: dynamic collision shape needs volume\\n"\nexit 1\n')
            refused(f"{names[0]}: dynamic collision shape needs volume")
            fake_engine.write_text('#!/bin/sh\nexit 0\n')
            refused("Missing engine summary")
            summary = json.dumps(dict(broken=0, outside=[], moving=[], capped=[], fast=[]))
            fake_engine.write_text('#!/bin/sh\nprintf "\\001\\000\\000\\000\\003\\000\\000\\000" > "$2"\n'
                                   f"echo '{'DONE ' + summary}'\n")
            refused("output size")
        addon.ENGINE = original_engine

        def fail_during_write(*args):
            original_populate(*args)
            raise RuntimeError("injected cache write failure")

        addon.cache.populate = fail_during_write
        refused("injected cache write failure")
        assert not world.point_cache.is_baked
        with patch.object(addon.cache, "populate", side_effect=OSError(errno.ENOSPC, "injected disk full")):
            refused("Out of disk space")
        with patch.object(addon.cache, "populate", side_effect=MemoryError):
            refused("Out of memory")
        assert not world.point_cache.is_baked
    finally:
        addon.ENGINE, addon.export, addon.cache.populate = original_engine, original_export, original_populate
    assert directories and all(not directory.exists() for directory in directories)
    assert world.enabled
    assert set(bpy.data.actions.keys()) == actions and snapshot(sc) == before and camera.data.lens == 33

    for attempt in range(2):
        assert bpy.ops.physika.bake() == {'FINISHED'}
        assert world.enabled and world.point_cache.is_baked and not bpy.ops.physika.bake.poll()
        assert sc.objects["Animated camera"].data.lens == 33
        if attempt == 0:
            try:
                addon.clear(False)
            except RuntimeError:
                assert world.point_cache.is_baked
            else:
                raise AssertionError("Invalid scene cleared the active bake")
            assert snapshot(sc) == before
            saved = str(root / "state.blend")
            bpy.ops.wm.save_as_mainfile(filepath=saved)
            bpy.ops.wm.open_mainfile(filepath=saved)
            sc = bpy.context.scene
            world = sc.rigidbody_world
            sc.objects["Animated camera"].data.lens = 33
            # Reopening evaluates authored curves, including the unkeyed edits.
            sc.objects["CAPSULE test"].location.y = 9
        # Clear must find an object even after it leaves the scene.
        obj = sc.objects["CYLINDER test"]
        collections = list(obj.users_collection)
        for collection in collections:
            collection.objects.unlink(obj)
        assert bpy.ops.physika.clear() == {'FINISHED'}
        for collection in collections:
            collection.objects.link(obj)
        assert world.enabled and set(bpy.data.actions.keys()) == actions
        assert (sc.frame_current, sc.frame_subframe) == (2, 0.25)
        assert snapshot(sc) == before and sc.objects["Animated camera"].data.lens == 33
    assert bpy.ops.physika.bake() == {'FINISHED'}
    bpy.data.objects.remove(sc.objects["SPHERE test"], do_unlink=True)
    assert bpy.ops.physika.clear() == {'FINISHED'}
    assert set(bpy.data.actions.keys()) == actions
    print("PASS scene restoration, failure and exporter validation", flush=True)


def format_check(root):
    # Identical engine-format floats on every platform, independent of Jolt math.
    bpy.ops.wm.read_homefile(use_empty=True)
    obj = rigid_cube()
    scene = bpy.context.scene
    point = scene.rigidbody_world.point_cache
    point.frame_start, point.frame_end = 1, 4
    point.name, point.index = "Original", 3
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "format.blend"))
    folder = root / "blendcache_format"
    folder.mkdir()
    other = folder / "Original_000002_03.bphys"
    other.write_bytes(b"other cache")
    motion = root / "fixed.bin"
    motion.write_bytes(struct.pack("<ii", 4, 1) + b"".join(
        struct.pack("<7f", i, 0.5, -i, 0, 0, 0, (-1)**i) for i in range(4)))
    populate = addon.cache.populate
    digest = hashlib.sha256()

    def capture(directory, first, *args):
        populate(directory, first, *args)
        for f in range(1, 5):
            digest.update((directory / str(f)).read_bytes())

    # Simulate a lost file after staging. Blender removes the rest and
    # accepts Bake From Cache even when a frame was absent at import.
    replace = Path.replace

    def drop_second(path, destination):
        if path.name != "2":
            return replace(path, destination)

    with patch.object(Path, "replace", drop_second):
        try:
            with addon.cache.install(scene, [obj], addon.read_motion([obj], 1, 4, motion), {}, 1):
                raise AssertionError("Published a cache with a missing frame")
        except RuntimeError as exc:
            assert "Incomplete rigid cache import" in str(exc), exc
    assert not point.is_baked and not point.use_disk_cache

    with patch.object(addon.cache, "populate", capture):
        with addon.cache.install(scene, [obj], addon.read_motion([obj], 1, 4, motion), {}, 1):
            pass
    assert point.is_baked and not point.use_disk_cache
    assert (point.name, point.index) == ("Original", 3)
    assert list(folder.iterdir()) == [other] and other.read_bytes() == b"other cache"
    for f in (4, 2, 3):
        scene.frame_set(f)
        assert tuple(obj.matrix_world.translation) == (f-1, 0.5, 1-f)
    assert digest.hexdigest() == "1eb01666ba754b53e0af7bab2e8439437e25e328cf3258042bb925cad8116c29"
    print("PASS BPHYSICS fixed", digest.hexdigest(), flush=True)


def library_checks(root):
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    obj = rigid_cube()
    world = scene.rigidbody_world
    nested = bpy.data.collections.new("Nested")
    world.collection.children.link(nested)
    nested.objects.link(obj)
    world.collection.objects.unlink(obj)
    point = world.point_cache
    point.frame_start, point.frame_end = 7, 25
    scene.frame_step = 3
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "nested.blend"))
    scene.frame_set(17)
    assert bpy.ops.physika.bake() == {'FINISHED'}
    assert point.is_baked and point.frame_step == 1
    assert addon._bake_label(point) == "Baked · 7–25", point.info
    assert obj.matrix_world.translation.z < -0.8
    # A mid-range dependency update can mark even a baked world outdated.
    # Blender clears that flag when playback initializes the world.
    scene.frame_set(7)
    scene.frame_set(8)
    assert not point.is_outdated
    scene.frame_set(25)
    z = obj.matrix_world.translation.z
    assert z < -2
    name, key = scene.name, obj.name
    path = str(root / "library.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    for link in (True, False):
        bpy.ops.wm.read_homefile(use_empty=True)
        with bpy.data.libraries.load(path, link=link) as (_, target):
            target.scenes = [name]
        loaded = target.scenes[0]
        assert loaded.rigidbody_world.point_cache.is_baked
        for f, expected in [(7, 0), (25, z)]:
            loaded.frame_set(f)
            graph = loaded.view_layers[0].depsgraph
            assert abs(loaded.objects[key].evaluated_get(graph).matrix_world.translation.z - expected) < 1e-5
    print("PASS cache range, nested collection, link and append", flush=True)


def concave_checks(root):
    print("TEST interlocking active meshes, convex control and rebake", flush=True)
    from math import cos, sin, pi
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene

    def solid(name, rings, location, kind='MESH'):
        # Closed sweep with end caps, oriented in ring order.
        n = len(rings[0])
        verts = [p for row in rings for p in row]
        faces = [tuple(reversed(range(n))), tuple(range(len(verts)-n, len(verts)))]
        for row in range(len(rings)-1):
            for i in range(n):
                a, b = row*n+i, row*n+(i+1) % n
                faces.append((a, b, b+n, a+n))
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new(name, me)
        sc.collection.objects.link(obj)
        obj.location = location
        bpy.context.view_layer.objects.active = obj
        bpy.ops.rigidbody.object_add()
        obj.rigid_body.collision_shape = kind
        obj.rigid_body.use_margin = False
        return obj

    def pin(o):
        o.lock_location = (True,)*3
        o.lock_rotation = (True,)*3

    # An open hook in the XZ plane, supporting three alternating links.
    hook = solid("hook", [[((1+.15*cos(t))*cos(a), .15*sin(t), (1+.15*cos(t))*sin(a))
                          for t in np.arange(8)*pi/4] for a in np.linspace(.8, 2*pi-.2, 25)], (0, 0, 6))
    pin(hook)
    for i in range(3):
        bpy.ops.mesh.primitive_torus_add(major_segments=24, minor_segments=8, minor_radius=.15,
                                         location=(0, 0, 6-1.45*(i+1)), rotation=(pi/2, 0, (i+1)*pi/2))
        o = bpy.context.object
        o.name = f"link{i}"
        bpy.ops.rigidbody.object_add()
        o.rigid_body.collision_shape = 'MESH'
        o.rigid_body.use_margin = False

    for x, kind in [(6, 'MESH'), (10, 'CONVEX_HULL')]:
        cup = solid(kind, [[(r*cos(t), r*sin(t), z) for t in np.arange(24)*pi/12]
                           for r, z in [(1, 0), (1, 2), (.8, 2), (.8, .2)]], (x, 0, 0), kind)
        pin(cup)
        for j in [-1, 1]:
            bpy.ops.mesh.primitive_uv_sphere_add(radius=.2, location=(x+j*.32, 0, 3))
            bpy.context.object.name = f"ball{x}_{j}"
            bpy.ops.rigidbody.object_add()
            bpy.context.object.rigid_body.collision_shape = 'SPHERE'

    # No joint or friction couples the shafts. Only the teeth can drive the second gear.
    profile = [(r*cos(t), r*sin(t)) for i in range(12)
               for offset, r in [(-.125, .86), (-.07, 1.1), (.07, 1.1), (.125, .86)]
               for t in [i*pi/6+offset]]
    for i in range(2):
        gear = solid(f"gear{i}", [[(x, y, z) for x, y in profile] for z in [-.2, .2]], (15+2*i, 0, 0))
        gear.rigid_body.friction = 0
        if i:
            gear.lock_location = (True,)*3
            gear.lock_rotation = (True, True, False)
            gear.rotation_euler.z = pi/12
        else:
            gear.rigid_body.kinematic = True
            gear.keyframe_insert("rotation_euler", frame=1)
            gear.rotation_euler.z = pi/2
            gear.keyframe_insert("rotation_euler", frame=60)
    sc.rigidbody_world.point_cache.frame_end = 60
    sc.frame_set(1)
    source, motion = root / "interlock", root / "interlock.bin"
    objects, first, last, *_ = addon.export(sc, source, print)
    folder = root / "mesh-cache"
    folder.mkdir()

    def interlock():
        result = subprocess.run([addon.executable(), source, motion, "--threads", "1"], capture_output=True,
                                env=dict(os.environ, PHYSIKA_MESH_CACHE=str(folder)), timeout=30)
        assert result.returncode == 0, result.stderr
        stamps = {f.name: f.stat().st_mtime_ns for f in folder.iterdir()}
        assert stamps
        return stamps, motion.read_bytes()

    assert interlock() == interlock(), "Warm mesh cache changed files or motion"
    poses = addon.read_motion(objects, first, last, motion)
    tracks = {obj.name: poses[:, i] for i, obj in enumerate(objects)}
    for i in range(3):
        z = tracks[f"link{i}"][:, 2]
        assert z.min() > 6-1.8*(i+1) and z[-1] < z[0]-.1, z
    for j in [-1, 1]:
        assert abs(tracks[f"ball6_{j}"][-1, 2]-.4) < .05, tracks[f"ball6_{j}"][-1]
        assert abs(tracks[f"ball10_{j}"][-1, 2]-2.2) < .05
    angles = np.unwrap(2*np.arctan2(tracks['gear1'][:, 5], tracks['gear1'][:, 6]))
    assert abs(angles[-1]-angles[0]+pi/2) < .2, angles
    assert np.abs(tracks["gear1"][:, 0]-17).max() < .01
    print("PASS interlocking meshes", flush=True)


def surface_checks(root):
    # The same finite face must catch bodies from either side. Start high
    # enough to travel many diameters per step, including across a mesh seam.
    for side in (1, -1):
        bpy.ops.wm.read_homefile(use_empty=True)
        sc = bpy.context.scene
        sc.gravity.z = -side * 10
        expected = {}
        for i, (floor, moving, skin) in enumerate([
                ('MESH', 'SPHERE', 0), ('CONVEX_HULL', 'SPHERE', 0),
                ('BOX', 'SPHERE', 0), ('BOX', 'SPHERE', .025),
                ('MESH', 'SPHERE', .025), ('CONVEX_HULL', 'SPHERE', .025),
                ('BOX', 'BOX', .025), ('BOX', 'CONVEX_HULL', .025),
                ('BOX', 'CAPSULE', .025), ('BOX', 'CYLINDER', .025)]):
            x = i * 5
            thin = floor == 'BOX' and skin
            if thin:
                bpy.ops.mesh.primitive_cube_add(size=2, location=(x, 0, 0))
                bpy.context.object.scale.z = .0005
            else:
                bpy.ops.mesh.primitive_plane_add(size=2, location=(x, 0, 0))
            bpy.ops.rigidbody.object_add(type='PASSIVE')
            rb = bpy.context.object.rigid_body
            rb.collision_shape = floor
            rb.collision_margin = skin or .3
            rb.use_margin = bool(skin)
            bpy.ops.mesh.primitive_cube_add(size=.1, location=(x, 0, side * (60 if moving == 'SPHERE' else 1)))
            o = bpy.context.object
            bpy.ops.rigidbody.object_add()
            rb = o.rigid_body
            rb.collision_shape = moving
            rb.collision_margin = .015 if skin else .3
            rb.use_margin = bool(skin)
            expected[o] = .05 + (.0005 if thin else 0) + (skin + .015 if skin else 0)
        bpy.ops.mesh.primitive_cube_add(size=.1, location=(0, 2, side * 2))
        miss = bpy.context.object
        bpy.ops.rigidbody.object_add()
        miss.rigid_body.collision_shape = 'SPHERE'
        sc.rigidbody_world.substeps_per_frame = 2
        sc.rigidbody_world.point_cache.frame_end = 144
        bpy.ops.wm.save_as_mainfile(filepath=str(root / f"surfaces{side}.blend"))
        assert bpy.ops.physika.bake() == {'FINISHED'}
        for f in range(2, 145):
            sc.frame_set(f)
            for obj, height in expected.items():
                z = side * obj.matrix_world.translation.z
                assert z > 0, (side, obj.name, f, z)
                if f == 144:
                    assert abs(z - height) < .002, (side, obj.name, z, height)
        assert side * miss.matrix_world.translation.z < -1
    # Only the displaced sheet crosses the finite floor. Its object
    # origin misses, and the sheet travels through in a single step.
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=2)
    bpy.ops.rigidbody.object_add(type='PASSIVE')
    bpy.context.object.rigid_body.collision_shape = 'MESH'
    bpy.ops.mesh.primitive_plane_add(size=.5, location=(4, 0, .1))
    sheet = bpy.context.object
    for vertex in sheet.data.vertices:
        vertex.co.x -= 4
    bpy.ops.rigidbody.object_add()
    sheet.rigid_body.collision_shape = 'MESH'
    sc.render.fps = 4
    sc.rigidbody_world.substeps_per_frame = 1
    sc.rigidbody_world.point_cache.frame_end = 2
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "sheet.blend"))
    assert bpy.ops.physika.bake() == {'FINISHED'}
    sc.frame_set(2)
    assert abs(sheet.matrix_world.translation.z) < .001, sheet.matrix_world
    # Drop a box along its body diagonal, away from the mesh seam.
    # A 50 mm inset core can hide 36.6 mm of the unpadded corner.
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=8)
    bpy.ops.rigidbody.object_add(type='PASSIVE')
    bpy.context.object.rigid_body.collision_shape = 'MESH'
    bpy.ops.mesh.primitive_cube_add(size=.5, location=(1, 0, .45))
    box = bpy.context.object
    box.rotation_mode = 'QUATERNION'
    box.rotation_quaternion = Vector((1, 1, 1)).rotation_difference(Vector((0, 0, 1)))
    bpy.ops.rigidbody.object_add()
    box.rigid_body.collision_shape = 'BOX'
    box.rigid_body.use_margin = False
    sc.render.fps = 240
    sc.rigidbody_world.substeps_per_frame = 1
    sc.rigidbody_world.point_cache.frame_end = 40
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "corner.blend"))
    assert bpy.ops.physika.bake() == {'FINISHED'}
    for f in range(20, 41):
        sc.frame_set(f)
        low = min((box.matrix_world @ v.co).z for v in box.data.vertices)
        assert abs(low) < .001, (f, low)
    print("PASS two-sided surfaces and margins", flush=True)


def feature_checks(root):
    from math import pi

    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = 60
    sc.gravity = (0, 0, -10)

    def body(name, x, z=0, passive=False):
        o = box((x, 0, z), .5, 'PASSIVE' if passive else 'ACTIVE')
        o.name = name
        r = o.rigid_body
        r.linear_damping = r.angular_damping = 0
        return o

    def joint(kind, x, angle=0, offset=0, name=None):
        anchor = body(kind + " anchor", x, 2, True)
        obj = body(name or kind, x + offset)
        bpy.ops.object.empty_add(location=(x, 0, 0))
        e = bpy.context.object
        e.rotation_euler.y = angle
        bpy.ops.rigidbody.constraint_add()
        c = e.rigid_body_constraint
        c.type, c.object1, c.object2 = kind, anchor, obj
        c.disable_collisions = True
        return c

    def limit(c, axis, low, high):
        setattr(c, 'use_limit_' + axis, True)
        setattr(c, 'limit_' + axis + '_lower', low)
        setattr(c, 'limit_' + axis + '_upper', high)

    for x, name in [(0, 'sleep'), (5, 'filtered')]:
        r = body(name, x).rigid_body
        r.use_deactivation = r.use_start_deactivated = True
        hit = body(name + ' striker', x, 2)
        if x:
            hit.rigid_body.collision_collections = [False, True] + [False]*18
    sleeper = body('trigger', -5).rigid_body
    sleeper.use_deactivation = sleeper.use_start_deactivated = True
    sleeper.collision_collections = [True] + [False]*18 + [True]
    striker = body('Animated striker', -5, 2, True)
    striker.rigid_body.kinematic = True
    striker.rigid_body.collision_collections = [False]*19 + [True]
    striker.keyframe_insert('location', frame=1)
    striker.location.z = -2
    striker.keyframe_insert('location', frame=61)
    awake = body('disabled sleep', -10).rigid_body
    awake.use_deactivation = False
    awake.use_start_deactivated = True
    door = joint('HINGE', 10, offset=1)
    door.id_data.rotation_euler = (-pi/2, 0, 0)
    limit(door, 'ang_z', -0.25, 0.6)
    limit(joint('SLIDER', 15, pi/4), 'lin_x', -0.2, 1)
    piston = joint('PISTON', 20, pi/2)
    limit(piston, 'lin_x', -0.2, 0.8)
    limit(piston, 'ang_x', -0.3, 0.4)
    limit(joint('GENERIC', 25), 'lin_z', -0.7, 0.2)
    for x, kind in [(30, 'SPRING2'), (35, 'SPRING1')]:
        c = joint('GENERIC_SPRING', x, name=kind)
        c.spring_type = kind
        c.use_spring_z = True
        c.spring_stiffness_z = 4*pi*pi
        c.spring_damping_z = 0
    c = joint('MOTOR', 40)
    c.use_motor_lin = c.use_motor_ang = True
    c.motor_lin_target_velocity = 2
    c.motor_ang_target_velocity = 3
    c.motor_lin_max_impulse = c.motor_ang_max_impulse = 100
    capped = joint('MOTOR', 65, name='capped')
    capped.use_motor_lin = True
    capped.motor_lin_target_velocity = 5
    capped.motor_lin_max_impulse = .002
    for i, kind in enumerate(['GENERIC', 'GENERIC_SPRING', 'PISTON']):
        c = joint(kind, 70 + i*5, name=kind+' twist')
        c.object2.location.y += 1
        for axis in 'xyz':
            limit(c, 'lin_'+axis, 0, 0)
        limit(c, 'ang_x', -.25, .6)
    locked = joint('GENERIC', 90, name='locked')
    for axis in 'xyz':
        limit(locked, 'lin_'+axis, 0, 0)
        limit(locked, 'ang_'+axis, 0, 0)
    limit(locked, 'ang_y', .2, .2)
    c = joint('GENERIC_SPRING', 85, name='torsion')
    c.object2.location.y += 1
    for axis in 'xyz':
        limit(c, 'lin_'+axis, 0, 0)
    c.spring_type = 'SPRING2'
    c.use_spring_ang_x = True
    c.spring_stiffness_ang_x = 100
    c.spring_damping_ang_x = 15
    ball = body('throw', 50)
    for f, animated in [(1, True), (11, False), (41, True)]:
        ball.rigid_body.kinematic = animated
        ball.keyframe_insert('rigid_body.kinematic', frame=f)
    for f in range(1, 11):
        ball.location.x = 50 + (f-1)/10
        ball.rotation_euler.z = (f-1)/30
        ball.keyframe_insert('location', frame=f)
        ball.keyframe_insert('rotation_euler', frame=f)
    world = sc.rigidbody_world
    world.substeps_per_frame = 10
    world.point_cache.frame_end = 121
    sc.frame_set(1)

    def measure():
        names = ['sleep','filtered','filtered striker','HINGE','SLIDER','PISTON','GENERIC',
                 'SPRING2','SPRING1','MOTOR','throw','trigger','disabled sleep','capped',
                 'locked','GENERIC twist','GENERIC_SPRING twist','PISTON twist','torsion']
        samples = {name: [] for name in names}
        for f in range(1, 122):
            sc.frame_set(f)
            for name in names:
                m = sc.objects[name].matrix_world
                samples[name].append((*m.translation, *m.to_euler()))
        a = {n: np.array(rows) for n, rows in samples.items()}
        motor = (a['MOTOR'][30] - a['MOTOR'][29])*60
        speed = (a['throw'][20] - a['throw'][19])*60
        print('sleep', a['sleep'][[25,45],2], 'filtered', a['filtered'][-1,2],
              a['filtered striker'][-1,2], 'hinge', a['HINGE'][-1,4], 'slider', a['SLIDER'][-1,:3],
              'piston', a['PISTON'][-1,2], 'generic', a['GENERIC'][-1,2],
              'motor', motor[[0,3]], 'throw', speed[[0,5]], a['throw'][40,:3], flush=True)
        twists = [a[n][-1,3] for n in names[-4:]]
        print('trigger', a['trigger'][[10,45],2], 'disabled sleep', a['disabled sleep'][-1,2],
              'limited motor dx', a['capped'][60,0]-65, 'twists', twists, flush=True)
        for name in ['SPRING1','SPRING2']:
            z = a[name][:,2]
            period = (np.argmin(z[60:])+60-np.argmin(z[:60]))/60
            print(name, period, z[[30,60,90]], flush=True)
            assert abs(period-1) < .04 and abs(z[30]+.507) < .02
        assert a['trigger'][10,2] == 0 and a['trigger'][45,2] < -.1
        assert a['disabled sleep'][-1,2] < -10
        assert abs(a['capped'][60,0]-65+.601) < .005
        assert abs(a['locked'][-1,4]+.2) < .01
        assert np.allclose(twists, [-.6,-.6,-.25,-.1], atol=.01)
        assert a['sleep'][25,2] == 0 and a['sleep'][45,2] < -.1
        assert a['filtered'][-1,2] == 0 and a['filtered striker'][-1,2] < -10
        assert np.allclose(a['SLIDER'][-1,:3], [15+2**-.5,0,-2**-.5], atol=.01)
        assert np.allclose(a['SLIDER'][:,0] + a['SLIDER'][:,2], 15, atol=.001)
        assert abs(a['PISTON'][-1,2]+.8) < .01 and abs(a['GENERIC'][-1,2]+.7) < .01
        assert abs(a['HINGE'][-1,4]-.25) < .01
        assert np.allclose(motor[[0,3]], [-2,-3], atol=.01)
        assert np.allclose(speed[[0,5]], [6,2], atol=.02)
        assert np.allclose(a['throw'][40,:3], [50.9,0,0], atol=.001)

    bpy.ops.wm.save_as_mainfile(filepath=str(root / "features.blend"))
    sc.frame_set(20)  # Export from the dynamic part of the action.
    action = ball.animation_data.action
    assert bpy.ops.physika.bake() == {'FINISHED'}
    measure()
    assert bpy.ops.physika.clear() == {'FINISHED'}
    assert ball.animation_data.action == action
    sc.frame_set(1)
    assert ball.rigid_body.kinematic
    sc.frame_set(11)
    assert not ball.rigid_body.kinematic
    print('PASS feature comparisons', flush=True)


def fracture_geometry_checks():
    def prism(points, cap, count, height=0):
        n = len(points)
        faces = [(c, b, a) for a, b, c in cap] + [(a+n, b+n, c+n) for a, b, c in cap]
        for i in range(n):
            j = (i+1) % n
            faces.extend([(i, j, j+n), (i, j+n, i+n)])
        lines = [f"GLASS {count} 21 {2*n} {len(faces)}"]
        lines.extend(f"{x} {y} {z}" for z in (height, height+.1) for x, y in points)
        lines.extend(f"{a} {b} {c}" for a, b, c in faces)
        result = subprocess.run([addon.ENGINE, "--fracture"], input="\n".join(lines), capture_output=True,
                                text=True, timeout=15)
        assert result.returncode == 0, result.stderr
        return [line.split(maxsplit=4) for line in result.stdout.splitlines()]

    # Moving the pane along its zero-weight metric axis must not change
    # which neighbours clip each cell.
    def pane(height):
        rows = prism([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)], 16, height)
        volumes = [float(r[2]) for r in rows if r[0] == "piece"]
        assert len(volumes) == 16 and np.isclose(sum(volumes), .1), sum(volumes)
        return volumes

    assert np.allclose(pane(0), pane(100))

    # Recreate the two glass sites from the engine's raw MT19937 draws.
    # Only the bottom tenth crosses the bisector. The rest is an exterior wall.
    u = (np.random.RandomState(21).randint(2**32, size=(2, 3), dtype=np.uint32).astype(float)+.5)/2**32
    angle = np.arange(2)*2.399963229728653 + .4*u[:, 0]
    radius = .49*((np.arange(2)+u[:, 1])/2)**1.4
    sites = np.column_stack((np.cos(angle), np.sin(angle)))*radius[:, None]
    normal = sites[0]-sites[1]

    def edge(y):
        return (sites.mean(axis=0) @ normal - normal[1]*y)/normal[0], y

    points = [(-.5, -.5), (.5, -.5), (.5, .5), edge(.5), edge(-.4), (-.5, -.4)]
    rows = prism(points, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (0, 4, 5)], 2)
    area, = [float(r[3]) for r in rows if r[0] == "bond"]
    assert np.isclose(area, .1*np.linalg.norm(np.subtract(edge(-.5), edge(-.4)))), area

    # Dense cylinder with balanced cap triangulations. Local source windows
    # must still tile the solid and preserve all of its curved boundary.
    n = 20000
    a = np.arange(n)*(2*np.pi/n)

    def cap(lo, hi):
        if hi-lo < 2:
            return []
        mid = (hi+lo)//2
        return [(lo, mid, hi)] + cap(lo, mid) + cap(mid, hi)

    rows = prism(list(zip(np.cos(a), np.sin(a))), cap(0, n-1), 450)
    volumes = [float(r[2]) for r in rows if r[0] == "piece"]
    assert len(volumes) == 450 and np.isclose(sum(volumes), np.pi*.1), (len(volumes), sum(volumes))


def intent_checks(root):
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_cube_add(size=4)
    wall = bpy.context.object
    wall.name = "Wall"
    for call in (addon.clear, lambda: addon.preview([], root), lambda: addon.fracture(material="WOOD"),
                 lambda: addon.remove("smoke", None), lambda: addon.debris()):
        try:
            call()
            raise AssertionError(call)
        except addon.Error as exc:
            assert not exc.report["ok"] and "error" not in exc.report
            assert exc.report["message"] and exc.report["fix"] and exc.code.startswith(exc.report["module"] + ".")
    addon.fracture(wall, material="concrete", count=200, seed=1)
    addon.debris(wall)
    row = addon.smoke(wall, material="concrete_dust")
    assert row["voxel"] == .2 and row["profile"]["area"] == .18
    assert "implicit" not in row and "implicit" not in scene["physika_intent"]
    assert addon.help("fracture")["presets"]["wood"]["density"] == 650
    job = addon._Bake()
    job.process = Mock(returncode=1)
    job.scene = scene
    job.dust = [row, dict(row, name="Second")]
    job.error = "ERROR budget smoke.memory 600000000 1 Combined smoke allocation exceeds 512 MiB."
    try:
        job.finish()
        raise AssertionError("Accepted a smoke memory refusal")
    except addon.Error as exc:
        assert exc.report["record"] == "Second" and exc.report["target"] == "Wall"
        assert exc.report["estimate"]["bytes"] == 600000000
    stored = addon.intent()
    del stored[1]["profile"], stored[1]["turbulence"]
    scene["physika_intent"] = json.dumps(stored)
    assert addon.intent()[1] == row
    wall.name = "North"
    bpy.ops.mesh.primitive_cube_add()
    new = bpy.context.object
    new.name = "Wall"
    second = addon.smoke(new)
    assert second["name"] != "Wall" and addon.smoke(wall) == row
    assert addon.remove("smoke", second["name"])
    addon.smoke(wall, name="Reserved")
    new.name = "Reserved"
    second = addon.smoke(new)
    assert second["name"] != "Reserved"
    assert addon.remove("smoke", "Reserved")
    bpy.ops.rigidbody.object_add()
    scene.rigidbody_world.point_cache.frame_end = 2
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "intent.blend"))
    for kind in ("smoke", "debris"):
        getattr(addon, kind)(new)
        try:
            addon.bake()
            raise AssertionError("Accepted an unbonded mesh")
        except addon.Error as exc:
            assert exc.code == kind + ".bad_target" and "Fixed" in exc.report["fix"], exc.report
        assert addon.remove(kind, next(r["name"] for r in addon.intent() if r["targets"] == second["targets"]))
    # A compound child has geometry but no independent rigid event stream.
    child = new.copy()
    scene.collection.objects.link(child)
    child.parent = new
    new.rigid_body.collision_shape = "COMPOUND"
    child_row = addon.smoke(child)
    try:
        addon.bake()
        raise AssertionError("Accepted a compound child")
    except addon.Error as exc:
        assert exc.code == "smoke.bad_target" and "root" in exc.report["fix"], exc.report
    assert addon.remove("smoke", child_row["name"])
    bpy.data.objects.remove(child, do_unlink=True)
    bpy.data.objects.remove(new, do_unlink=True)
    library = str(root / "copies.blend")
    bpy.data.libraries.write(library, {scene})
    for link in (True, False):
        with bpy.data.libraries.load(library, link=link) as (data, dest):
            dest.scenes = [scene.name]
        other, = dest.scenes
        with bpy.context.temp_override(scene=other):
            assert addon.intent()[1] == row
            if link:
                try:
                    addon.remove("smoke", "Wall")
                    raise AssertionError("Changed a linked scene")
                except addon.Error as exc:
                    assert exc.code == "intent.read_only"
                continue
            copy = other["physika_sources"][row["targets"][0]]
            assert copy != wall and addon.smoke(copy)["targets"] == row["targets"]
        scene.collection.objects.link(copy)
        mixed = addon.smoke([wall, copy], name="Both")
        assert len(set(mixed["targets"])) == 2 and addon.smoke(copy)["targets"] == mixed["targets"][1:]
        shard = next(iter(scene.rigidbody_world.collection.all_objects))
        copied = next(iter(other.rigidbody_world.collection.all_objects))
        assert shard["physika_origin"] == wall and copied["physika_origin"] == copy
        ids = {shard: 0, copied: 1}
        lines = addon.records.lower(scene, ids, [row, addon.smoke(copy)], {0, 1})
        assert [line.split()[5:] for line in lines] == [["0"], ["1"]], lines
        bpy.data.objects.remove(copy, do_unlink=True)
        try:
            addon.records.lower(scene, ids, [mixed], {0, 1})
            raise AssertionError("Lost target")
        except addon.Error as exc:
            assert exc.report["target"] == "Both"
    print("PASS API records, append, lineage, read-only scene and eligibility", flush=True)


def fracture_checks(root):
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_plane_add()
    plane = bpy.context.object
    for kwargs, message in [({"obj": plane.name}, "mesh object"), ({"material": "WOOD"}, "WOOD"),
                            ({"count": True}, "count"), ({"strength": "1"}, "strength"),
                            ({"strength": Fraction(-1, 10**1000)}, "strength"),
                            ({"strength": 10**1000}, "strength"), ({"seed": -1}, "seed"),
                            ({"strength": np.float32(.5)}, "closed mesh"), ({"strength": np.array(.5)}, "closed mesh"),
                            ({"strength": Decimal("NaN")}, "strength"),
                            ({}, "closed mesh")]:
        try:
            addon.fracture(**kwargs)
        except addon.Error as exc:
            assert message in str(exc), exc
        else:
            raise AssertionError(kwargs)
    assert not plane.hide_render and not bpy.context.scene.rigidbody_world

    bpy.ops.mesh.primitive_cube_add(size=2000)
    huge = bpy.context.object
    try:
        addon.fracture(huge, count=4)
    except addon.Error as exc:
        assert "Fragment mass" in str(exc), exc
        assert exc.code == "fracture.mass" and "Increase count" in exc.report["fix"]
    else:
        raise AssertionError("Created fragments too heavy for the engine")
    assert not huge.hide_render and not bpy.context.scene.rigidbody_world

    bpy.ops.mesh.primitive_cube_add()
    light = bpy.context.object
    bpy.ops.rigidbody.object_add()
    light.rigid_body.mass = 0.001
    try:
        addon.fracture(light, count=4)
    except addon.Error as exc:
        assert exc.code == "fracture.mass" and "Increase" in exc.report["fix"]
        assert "remove the rigid body" in exc.report["fix"]
    else:
        raise AssertionError("Created fragments below Blender's minimum mass")
    assert light.rigid_body and not light.hide_render

    for material in ('CONCRETE', 'WOOD', 'GLASS'):
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.ops.mesh.primitive_cube_add(location=(0, 0, 3))
        src = bpy.context.object
        src.data.materials.append(bpy.data.materials.new("Outer"))
        src.data.materials.append(bpy.data.materials.new("Side"))
        src.data.polygons[0].material_index = 1
        render_uv = src.data.uv_layers.new(name="RenderUV")
        for loop in render_uv.data:
            loop.uv = (2.5, 3.5)
        render_uv.active_render = True
        src.data.uv_layers.active_index = 0
        src.scale = (1, .25, .75)
        src.rotation_euler.z = .3
        src.rotation_euler.x = .47
        src.rotation_euler.y = .65
        bpy.context.view_layer.update()
        if material == 'WOOD':
            bpy.ops.rigidbody.object_add()
            src.rigid_body.mass = 40
            scene = bpy.context.scene
            src.hide_viewport = True
            before = set(scene.objects)
            try:
                addon.fracture(src, count=4)
            except addon.Error as exc:
                assert "viewport" in str(exc), exc
            else:
                raise AssertionError("Fractured a disabled rigid body")
            assert set(scene.objects) == before and src.rigid_body and not src.hide_render
            src.hide_viewport = False
            # Only the Empty links this collection to the scene.
            group = bpy.data.collections.new("Instanced")
            group.objects.link(src)
            instance = bpy.data.objects.new("Copy", None)
            instance.instance_type = 'COLLECTION'
            instance.instance_collection = group
            scene.collection.objects.link(instance)
            particles = bpy.data.particles.new("Scatter")
            particles.effector_weights.collection = group  # an effector group alone isn't an instance
            for user in (instance, particles):
                try:
                    addon.fracture(src, count=4)
                except addon.Error as exc:
                    assert "instances, particles" in str(exc)
                else:
                    raise AssertionError("Fracture hid an instanced source")
                assert not src.hide_render and src.rigid_body
                if user is instance:
                    bpy.data.objects.remove(instance, do_unlink=True)
                    assert group not in addon.shared_collections(scene)[1]
                    particles.instance_collection = group  # now only particle settings instance the group
            bpy.data.particles.remove(particles)
            bpy.data.collections.remove(group)
        assert bpy.ops.physika.fracture(material=material.lower(), count=12, seed=21, strength=.001) == {'FINISHED'}
        sc = bpy.context.scene
        w = sc.rigidbody_world
        pieces = list(w.collection.all_objects)
        assert len(pieces) == 12 and src.hide_render and src.hide_viewport
        assert len(w.constraints.all_objects) >= 11
        assert all(o.data.uv_layers.active for o in pieces)
        assert any(poly.material_index == 1 for o in pieces for poly in o.data.polygons)
        for o in pieces:
            uv = o.data.uv_layers["RenderUV"]
            assert uv.active_render and o.data.uv_layers.active_index == 0
            assert any(loop.uv.length == 0 for loop in uv.data)
        assert any(np.allclose(loop.uv, (2.5, 3.5)) for o in pieces for loop in o.data.uv_layers["RenderUV"].data)
        mass = sum(o.rigid_body.mass for o in pieces)
        assert np.isclose(mass, {'CONCRETE': 3525, 'WOOD': 40, 'GLASS': 3750}[material]), mass
        bpy.ops.mesh.primitive_cube_add(location=(0, 0, -.5))
        bpy.context.object.scale = (10, 10, .5)
        bpy.ops.rigidbody.object_add(type='PASSIVE')
        bpy.context.object.rigid_body.collision_shape = 'BOX'
        w.point_cache.frame_end = 36
        assert not hasattr(sc, "physika_dust") and not hasattr(sc, "physika_debris")
        addon.debris(src)
        addon.smoke(src, voxel=.2)
        src.name += " renamed"
        addon.smoke(src, material=material.lower() + "_dust")
        chips_row, smoke_row = addon.intent()
        assert chips_row["targets"] == smoke_row["targets"] and smoke_row["voxel"] == .1
        assert chips_row["material"] == material.lower()
        copy = src.copy()
        other = bpy.data.scenes.new("Shared source")
        other.collection.objects.link(copy)
        other.collection.objects.link(src)
        with bpy.context.temp_override(scene=other):
            duplicate = addon.smoke(copy)
            assert addon.smoke(src)["targets"] == smoke_row["targets"]
            assert duplicate["targets"] != smoke_row["targets"]
        sc.collection.objects.link(copy)
        bpy.data.scenes.remove(other)
        duplicate = addon.smoke(copy)
        assert duplicate["targets"] != smoke_row["targets"] and len(addon.intent()) == 3
        assert addon.remove("smoke", duplicate["name"])
        bpy.data.objects.remove(copy, do_unlink=True)
        if material == "WOOD":
            # Cross the stream chunk boundary and preserve per-material order.
            stream = root / "mixed.chips"
            mixed = np.zeros((65539, 12), np.float32)
            mixed[:, 0] = np.arange(len(mixed))
            mixed[::20, 11] = 2
            mixed.tofile(stream)
            with patch.object(addon.chips, "INSTALL_LIMIT", 1):
                try:
                    with addon.chips.install(sc, stream, len(mixed)):
                        raise AssertionError("Accepted over-budget debris")
                except RuntimeError as error:
                    assert error.code == "debris.memory" and error.report["estimate"]["bytes"] > 1
            assert not list(addon.chips.generated(sc))
            with addon.chips.install(sc, stream, len(mixed)):
                pass
            aggregate, glass = sorted(addon.chips.generated(sc), key=lambda obj: obj.name)
            assert len(aggregate.data.vertices) + len(glass.data.vertices) == len(mixed)
            assert glass.data.vertices[-1].co.x == 65520
            assert aggregate.data.vertices[-1].co.x == 65538
            other = bpy.data.scenes.new("Linked debris")
            other.collection.objects.link(aggregate)
            shared_mesh = aggregate.data.name
            orphan = glass.data.name
            bpy.data.objects.remove(glass, do_unlink=True)
            try:
                with addon.chips.install(sc, root / "missing.chips", 0):
                    assert addon.chips.CACHE in other
                    raise OSError("save failed")
            except OSError:
                assert addon.chips.CACHE not in other and addon.chips.CACHE in sc
            with addon.chips.install(sc, root / "missing.chips", 0):
                assert addon.chips.CACHE in other
            assert orphan not in bpy.data.meshes and shared_mesh in bpy.data.meshes
            bpy.data.objects.remove(aggregate, do_unlink=True)
            with addon.chips.detached(other, []):
                pass
            assert shared_mesh not in bpy.data.meshes
            bpy.data.scenes.remove(other)
        addon.debris(src, name="Silent", amount=0)
        path = str(root / (material + ".blend"))
        bpy.ops.wm.save_as_mainfile(filepath=path)
        assert bpy.ops.physika.bake() == {'FINISHED'}
        report = addon.last_report
        assert report["outputs"] == addon.inspect()["outputs"]
        assert report["modules"]["debris"]["count"] > 0
        assert all(o["name"] != "Silent" for o in report["outputs"])
        assert addon.remove("debris", "Silent")
        assert {o["kind"] for o in report["outputs"]} == {"smoke", "debris"}
        assert report["modules"]["smoke"]["records"] == 1 and not report["resumable"]
        chips, = addon.chips.generated(sc)
        assert chips.name == "Physika " + dict(CONCRETE="Aggregate", WOOD="Splinters", GLASS="Glass")[material]
        assert chips.modifiers["Debris"].node_group and len(chips.data.vertices) > 0
        def centers(f):
            sc.frame_set(f)
            return np.array([o.matrix_world.translation[:] for o in pieces])
        def distances(f):
            p = centers(f)
            return np.linalg.norm(p[:, None] - p, axis=2)
        initial = distances(1)
        assert np.allclose(distances(8), initial, atol=1e-5)
        assert np.max(abs(distances(36) - initial)) > .01
        final = centers(36)
        if material == "WOOD":
            archive = root / "archive"
            archive.mkdir()
            old = next(o.data for o in sc.objects if o.type == 'VOLUME')
            original = Path(bpy.path.abspath(old.filepath)).parent
            bpy.ops.wm.save_as_mainfile(filepath=str(archive / "copy.blend"), copy=True, relative_remap=True)
            assert Path(bpy.path.abspath(old.filepath)).parent == original
            path = str(archive / "saved.blend")
            bpy.ops.wm.save_as_mainfile(filepath=path, relative_remap=True)
            bpy.ops.wm.open_mainfile(filepath=path)
            sc = bpy.context.scene
            pieces = [o for o in sc.rigidbody_world.collection.all_objects if o.rigid_body.type == 'ACTIVE']
            assert sc.rigidbody_world.point_cache.is_baked and np.allclose(centers(36), final)
        import openvdb
        obj, = [o for o in sc.objects if o.type == 'VOLUME']
        volume = obj.data
        if material == "WOOD":
            assert Path(bpy.path.abspath(volume.filepath)).parent.resolve() == original.resolve()
            assert volume.is_sequence and volume.frame_duration == 36 and volume.filepath.startswith("//")
        folder = Path(bpy.path.abspath(volume.filepath)).parent
        def density(frame):
            return openvdb.read(str(folder / f"dust_{frame:07}.vdb"), "density")
        assert not density(1).activeVoxelCount()
        assert density(36).activeVoxelCount() > 100
        if material == "WOOD":
            assert len(list(folder.glob("*.vdb"))) == 36
            child = bpy.data.collections.new("Effects")
            sc.collection.children.link(child)
            child.objects.link(obj)
            sc.collection.objects.unlink(obj)
            instance = bpy.data.objects.new("Effects instance", None)
            instance.instance_type = 'COLLECTION'
            instance.instance_collection = child
            sc.collection.objects.link(instance)
            try:
                addon.clear(sc)
            except RuntimeError as exc:
                assert "shared collection" in str(exc)
            else:
                raise AssertionError("Clear removed instanced dust")
            assert sc.rigidbody_world.point_cache.is_baked
            bpy.data.objects.remove(instance, do_unlink=True)
            group = bpy.data.node_groups.new("Dust instances", "GeometryNodeTree")
            node = group.nodes.new("GeometryNodeCollectionInfo")
            node.inputs["Collection"].default_value = child
            try:
                addon.clear(sc)
            except RuntimeError as exc:
                assert "shared collection" in str(exc)
            else:
                raise AssertionError("Clear erased Geometry Nodes dust")
            assert obj.name in child.objects and folder.exists()
            bpy.data.node_groups.remove(group)
        with bpy.context.temp_override(point_cache=sc.rigidbody_world.point_cache):
            assert bpy.ops.ptcache.free_bake() == {'FINISHED'}
        if material == 'WOOD':
            # Failure restores the previous Volume without retiring any
            # complete sequence that a saved project could reference.
            with tempfile.TemporaryDirectory(dir=folder.parent) as stage:
                output = Path(stage)
                (output / "tiles").write_bytes(bytes(8))
                settings = [smoke_row]
                # OpenVDB can return normally after a failed flush. Exercise
                # both a missing header and an intact header with a short body.
                project = Path(bpy.data.filepath).parent
                existing = set(project.glob("physika_dust_*"))
                write = openvdb.write
                for length in (0, -1):
                    def short_write(path, grids):
                        write(path, grids=grids)
                        with open(path, "r+b") as file:
                            file.truncate(0 if length == 0 else Path(path).stat().st_size - 1)

                    with patch.object(openvdb, "write", short_write):
                        try:
                            with addon.dust.install(settings, output, sc, 1, 1):
                                raise AssertionError("Published a truncated dust sequence")
                        except OSError as exc:
                            assert "disk space" in str(exc), exc
                    assert set(project.glob("physika_dust_*")) == existing
                    assert list(addon.dust.generated(sc)) == [obj] and density(36).activeVoxelCount()
                try:
                    with addon.dust.install(settings, output, sc, 1, 1):
                        raise RuntimeError("rigid import failed")
                except RuntimeError as exc:
                    assert str(exc) == "rigid import failed"
                assert set(project.glob("physika_dust_*")) == existing
                # An interrupted publisher can already have replaced the blend.
                try:
                    with addon.dust.install(settings, output, sc, 1, 1) as commit:
                        commit()
                        raise InterruptedError
                except InterruptedError:
                    pass
                published, = set(project.glob("physika_dust_*")) - existing
                assert (published / "dust_0000001.vdb").is_file()
                existing.add(published)
                assert folder.is_dir()
                assert list(addon.dust.generated(sc)) == [obj] and density(36).activeVoxelCount()
            old_chips, = addon.chips.generated(sc)

            def failed_save(report, commit_dust):
                new_chips, = addon.chips.generated(sc)
                assert new_chips != old_chips
                assert sc[addon.chips.CACHE]["Splinters"]["mesh"] == new_chips.data
                assert sc.rigidbody_world.point_cache.is_baked
                assert obj not in list(addon.dust.generated(sc))
                raise OSError(errno.ENOSPC, "save failed")

            original = Path(path).read_bytes()
            try:
                addon.bake_project(sc, Path(path), failed_save)
                raise AssertionError("Ignored save failure")
            except RuntimeError as exc:
                assert exc.code == "bake.disk" and exc.report["estimate"]["bytes"] > 0
            assert not sc.rigidbody_world.point_cache.is_baked
            assert list(addon.chips.generated(sc)) == [old_chips]
            assert sc[addon.chips.CACHE]["Splinters"]["mesh"] == old_chips.data
            assert Path(path).read_bytes() == original
            assert set(project.glob("physika_dust_*")) == existing
            assert folder.is_dir()
            assert list(addon.dust.generated(sc)) == [obj] and density(36).activeVoxelCount()
        if material != 'GLASS':
            if material != "WOOD":
                assert addon.remove("smoke", smoke_row["name"])
            assert bpy.ops.physika.bake() == {'FINISHED'}
            assert sum(o.type == 'VOLUME' for o in sc.objects) == int(material == "WOOD")
            assert density(36).activeVoxelCount()
            if material == "WOOD":
                folder = Path(bpy.path.abspath(next(addon.dust.generated(sc)).data.filepath)).parent
                assert folder.is_dir()
        chips, = addon.chips.generated(sc)
        group_name = chips.modifiers["Debris"].node_group.name
        chips.modifiers["Debris"].name = "Renamed"
        replacement = bpy.data.materials.new("Replacement")
        mesh_name = chips.data.name
        mat_name = chips.data.materials[0].name
        if material == "CONCRETE":
            # Simulate a pre-scene-registry bake.
            del sc[addon.chips.CACHE]
        chips.data.materials[0] = replacement
        if material == "WOOD":
            bpy.data.objects.remove(chips, do_unlink=True)
        assert bpy.ops.physika.clear() == {'FINISHED'}
        assert not list(addon.chips.generated(sc))
        assert replacement.name in bpy.data.materials and not replacement.users
        assert group_name not in bpy.data.node_groups
        assert mesh_name not in bpy.data.meshes and mat_name not in bpy.data.materials
        assert not any(o.type == 'VOLUME' for o in sc.objects)
        assert density(36).activeVoxelCount()
    print("PASS fracture materials, impact and playback", flush=True)


def field_checks(root):
    # Contact-free endpoints at frame 13, in metres.
    expected = {
        'FORCE': (1.25, .5, 1.617801), 'WIND': (1.25, .5, 1.783829),
        'VORTEX': (.061032, -.030521, 1.415272), 'MAGNET': (1.41467, .565868, 1.441777),
        'HARMONIC': (.927651, .37106, 1.023356), 'CHARGE': (1.25, .5, 1.452974),
        'LENNARDJ': (1.25, .5, 1.369792), 'TURBULENCE': (1.249421, .59858, 1.354214),
        'DRAG': (1.25, .5, 1.435798), 'BOID': (1.25, .5, 1.369792),
        'POINTS': (3.534216, 1.410923, 4.498772), 'SURFACE': (1.237326, .487326, 1.75),
        'TEX_POINTS': (1.182408, .432408, 1.75),
    }
    for case in (*expected, 'TEXTURE', 'FLUID_FLOW', 'GUIDE', 'VORONOI', 'TRIS', 'PARTICLES', 'MIXED'):
        kind = {'POINTS': 'FORCE', 'TRIS': 'FORCE', 'MIXED': 'FLUID_FLOW', 'VORONOI': 'TEXTURE',
                'SURFACE': 'TEXTURE', 'TEX_POINTS': 'TEXTURE'}.get(case, case)
        bpy.ops.wm.read_homefile(use_empty=True)
        sc = bpy.context.scene
        sc.frame_end = 13
        location = (1.25, .5, 1.75)
        if kind == 'FLUID_FLOW':
            bpy.ops.mesh.primitive_cube_add(size=.6)
            bpy.ops.object.quick_smoke()
            domain = bpy.context.object
            settings = next(m.domain_settings for m in domain.modifiers if m.type == 'FLUID')
            settings.resolution_max = 16
            settings.cache_directory = str(root / (case + '-cache'))
            settings.cache_frame_end = 13
            settings.cache_type = 'MODULAR'
            settings.use_adaptive_domain = case == 'MIXED'
            bpy.ops.wm.save_as_mainfile(filepath=str(root / 'smoke.blend'))
            assert bpy.ops.fluid.bake_data() == {'FINISHED'}
            sc.frame_set(1)
            location = (.05, 0, .3)
        else:
            sc.gravity = (0, 0, -3)
        body = rigid_cube(location, .2)
        body.rigid_body.linear_damping = 0
        body.rigid_body.mass = 1.25
        world = sc.rigidbody_world
        world.substeps_per_frame = 6
        point = world.point_cache
        point.frame_end = 13
        if case == 'PARTICLES':
            bpy.ops.mesh.primitive_plane_add(size=.2)
            bpy.ops.object.particle_system_add()
            settings = bpy.context.object.particle_systems[0].settings
            settings.count = 2
            settings.frame_start = settings.frame_end = 1
            settings.normal_factor = 0
            settings.effector_weights.gravity = 0
            for slot in (settings.force_field_1, settings.force_field_2):
                slot.type, slot.strength = 'FORCE', 24
            settings.force_field_2.type = 'VORTEX'
            settings.force_field_2.shape = 'PLANE'
        elif case in {'POINTS', 'SURFACE', 'TEX_POINTS', 'TRIS'}:
            bpy.ops.mesh.primitive_cube_add(size=1)
            bpy.ops.object.forcefield_toggle()
            bpy.context.object.field.type = kind
            bpy.context.object.field.shape = 'POINTS' if case in {'POINTS', 'TEX_POINTS'} else 'SURFACE'
            if case == 'TRIS':
                bpy.context.object.modifiers.new('After surface', 'DISPLACE').strength = 2
        else:
            bpy.ops.object.effector_add(type='FLUID' if kind == 'FLUID_FLOW' else kind)
        source = bpy.context.object
        field = settings.force_field_1 if case == 'PARTICLES' else source.field
        field.strength = 120
        field.flow = 0
        if kind == 'FLUID_FLOW':
            field.source_object = domain
            field.use_smoke_density = case == 'MIXED'
            if case == 'MIXED':
                bpy.ops.object.effector_add(type='TEXTURE')
                ramp = bpy.context.object.field
                ramp.texture = bpy.data.textures.new('Smoke ramp', type='BLEND')
                ramp.texture_mode, ramp.texture_nabla, ramp.strength = 'GRADIENT', .05, .001
        if kind == 'CHARGE':
            # Blender leaves EffectedPoint.charge uninitialized for rigid bodies.
            # Compare its deterministic velocity term and check neutrality separately.
            field.strength = 0
            field.flow = 2
        if kind == 'TEXTURE':
            field.texture = bpy.data.textures.new('Ramp', type='BLEND')
            field.texture_mode = 'GRADIENT'
            field.texture_nabla = .05
            field.strength = 4
            source.location.x = 1
            field.use_object_coords = True
        if case == 'VORONOI':
            field.texture = bpy.data.textures.new('Intensity', type='VORONOI')
            field.texture_mode = 'RGB'
            source.location = (1, .3, 1.6)
        if kind == 'MAGNET':
            field.strength = 4
        if kind == 'DRAG':
            field.linear_drag = .08
            field.quadratic_drag = .3
        if kind == 'HARMONIC':
            field.rest_length = .6
            field.harmonic_damping = .1
        if kind == 'WIND':
            field.seed = 42
            field.noise = 8
            field.flow = .6
            field.keyframe_insert('strength', frame=1)
            field.strength = 250
            field.keyframe_insert('strength', frame=13)
            world.effector_weights.wind = .75
            world.effector_weights.all = .8
            selected = bpy.data.collections.new("Included")
            sc.collection.children.link(selected)
            selected.objects.link(source)
            world.effector_weights.collection = selected
            world.effector_weights.keyframe_insert('wind', frame=1)
            world.effector_weights.wind = .4
            world.effector_weights.keyframe_insert('wind', frame=13)
            bpy.ops.object.effector_add(type='WIND')
            bpy.context.object.field.strength = 1000
        if case == 'BOID':
            bpy.ops.object.effector_add(type='WIND')
            hidden = bpy.context.object
            hidden.hide_viewport = True
            hidden.field.strength = 1000
            bpy.ops.object.empty_add()
            bpy.context.object.constraints.new('COPY_LOCATION').target = hidden
        if case == 'POINTS':
            field.noise = 10
            field.seed = 42
        if case in {'SURFACE', 'TEX_POINTS'}:
            field.use_2d_force = True
            field.use_object_coords = False
            sc.use_gravity = False
            field.texture.progression = 'DIAGONAL'
            field.strength = .5
            source.location = (0, .5, 1.75)
        if case == 'FORCE':
            field.shape = 'PLANE'
            field.falloff_type = 'TUBE'
            field.falloff_power = .5
            field.radial_falloff = .25
        sc.frame_set(1)
        bpy.ops.wm.save_as_mainfile(filepath=str(root / (case + '.blend')))

        def path():
            positions = []
            for frame in range(1, 14):
                sc.frame_set(frame)
                positions.append(tuple(body.matrix_world.translation))
            sc.frame_set(1)
            return np.array(positions)

        if case == 'TEXTURE':
            fields = import_module(".fields", addon.__name__)
            with patch.object(fields.HostSampler, 'reply', side_effect=MemoryError):
                refused("Out of memory")
            assert not sc.rigidbody_world.point_cache.is_baked
        assert bpy.ops.physika.bake() == {'FINISHED'}
        actual = path()
        assert np.isfinite(actual).all()
        if case in {'TRIS', 'PARTICLES', 'GUIDE', 'VORONOI'}:
            assert actual[-1, 0] != actual[0, 0], (case, actual[-1])
        elif case == 'TEXTURE':
            assert abs(actual[-1, 0] - actual[0, 0]) > .05
        elif kind == 'FLUID_FLOW':
            assert np.max(abs(actual[:, 0] - actual[0, 0])) > .0002
            if case == 'MIXED':
                # The ramp alone moves X less than 0.1 mm. Removing it from the
                # same fluid bake must still produce a measurable change.
                addon.clear()
                ramp.strength = 0
                addon.bake()
                assert path()[-1, 0] - actual[-1, 0] > 1e-5
        else:
            assert np.allclose(actual[-1], expected[case], atol=.0001, rtol=0), (case, actual[-1])


def sampling_structure_checks(root):
    # Collection order includes a non-body and differs from engine ID order.
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    last = rigid_cube()
    last.name = "Z"
    last.lock_location[0] = True
    last.lock_rotation[2] = True
    bpy.ops.object.empty_add()
    sc.rigidbody_world.collection.objects.link(bpy.context.object)
    first = rigid_cube()
    first.name = "A"
    first.lock_location[1] = True
    sc.frame_set(1)
    first.location.z = 7
    path = root / "rest"
    exporter = import_module(".export", addon.__name__)
    with patch.object(exporter, "sampling_scene", side_effect=AssertionError("Rebuilt static graph")):
        addon.export(sc, path, print)
    original = path.read_bytes()
    assert [row for row in original.splitlines() if row.startswith(b"locks ")] == [b"locks 0 2", b"locks 1 33"]

    # Evaluating a pending edit on the live graph would fire this handler
    # before the exporter could read the authored pose.
    def move_on_update(scene, graph):
        if scene == sc:
            first.location.z = 18

    bpy.app.handlers.depsgraph_update_post.append(move_on_update)
    try:
        first.location.z = 7
        addon.export(sc, path, print)
        assert path.read_bytes() == original and first.location.z == 7
    finally:
        bpy.app.handlers.depsgraph_update_post.remove(move_on_update)
    sc.frame_set(2)
    addon.export(sc, path, print)
    assert path.read_bytes() == original

    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    bodies = []
    for name in ("A", "B", "C"):
        obj = rigid_cube()
        obj.name = name
        obj.rigid_body.kinematic = bool(bodies)
        if bodies:
            obj.parent = bodies[-1]
            obj.location.x = 3
        bodies.append(obj)
    sc.rigidbody_world.point_cache.frame_end = 40
    path = root / "structure"
    a, b, c = bodies
    for frame, angle in [(1, 0), (2, 1.5707963)]:
        b.rotation_euler.z = angle
        b.keyframe_insert("rotation_euler", frame=frame)
    addon.export(sc, path, print)
    original = path.read_bytes()
    assert b"follow 2 0 " in original
    bpy.ops.object.light_add()
    light = bpy.context.object.data
    light.keyframe_insert("energy", frame=1)
    result = addon.export(sc, path, print)
    assert path.read_bytes() == original
    assert len(result[3][c]) == 40
    assert result[6][b][2] == a
    assert exporter.physical_memory() > 0
    with patch.object(exporter, "physical_memory", return_value=28 * 40 * 4):
        addon.export(sc, path, print)
    with patch.object(exporter, "physical_memory", return_value=28 * 40 * 4 - 1):
        try:
            addon.export(sc, path, print)
        except RuntimeError as exc:
            assert "Insufficient memory" in str(exc)
        else:
            raise AssertionError("Accepted a cache larger than physical memory")

    # A constrained passive box must see its target's scale regardless
    # of whether unrelated animation forces full scene sampling.
    bpy.ops.object.empty_add()
    target = bpy.context.object
    for frame, scale in ((1, 1), (2, 0)):
        target.scale.x = scale
        target.keyframe_insert("scale", frame=frame)
    bpy.ops.mesh.primitive_cube_add()
    bpy.ops.rigidbody.object_add(type='PASSIVE')
    box = bpy.context.object
    box.rigid_body.collision_shape = 'BOX'
    box.constraints.new("COPY_SCALE").target = target
    for full in (True, False):
        if not full:
            light.animation_data_clear()
        addon.export(sc, path, print)
        assert "resize 2 3 0.0 1.0 1.0" in path.read_text()
    bpy.data.objects.remove(box, do_unlink=True)
    bpy.data.objects.remove(target, do_unlink=True)

    # A Scene curve walking objects[] must only update the evaluated ID.
    from bpy_extras.anim_utils import action_get_channelbag_for_slot
    bpy.ops.object.effector_add(type='WIND')
    wind = bpy.context.object
    wind["gust"] = 42.0
    driver = wind.driver_add("field.strength").driver
    variable = driver.variables.new()
    variable.targets[0].id = wind
    variable.targets[0].data_path = '["gust"]'
    driver.expression = variable.name
    for frame in (1, 40):
        sc.gravity.x = frame
        sc.keyframe_insert("gravity", index=0, frame=frame)
    ad = sc.animation_data
    bag = action_get_channelbag_for_slot(ad.action, ad.action_slot)
    bag.fcurves[0].data_path = f'objects["{wind.name}"]["gust"]'
    addon.export(sc, path, print)
    assert wind["gust"] == 42
    field = next(line for line in path.read_text().splitlines() if line.startswith("field 40 "))
    assert float(field.split()[12]) == 40, field


def sampling_checks(root):
    sampling_structure_checks(root)
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    rigid_cube()
    sc.rigidbody_world.point_cache.frame_end = 9
    bpy.ops.mesh.primitive_cube_add(location=(3, 0, 0))
    bpy.ops.rigidbody.object_add()
    held = bpy.context.object
    held.rigid_body.kinematic = True
    bpy.ops.object.effector_add(type='WIND')
    wind = bpy.context.object
    path = root / "sampling"
    fields = import_module(".fields", addon.__name__)
    tracks = addon.export(sc, path, print)[3]
    assert len(tracks[held]) == 9 and tracks[held][0] == tracks[held][-1]
    records = [line for line in path.read_text().splitlines() if line.startswith('field ')]
    assert len(records) == 1 and records[0].startswith('field 2 0 '), records

    def compare():
        rows = addon.export(sc, path, print)[3][held]
        data = path.read_bytes()
        # A frame handler requires evaluating the complete scene.
        def observe(*args):
            pass
        bpy.app.handlers.frame_change_post.append(observe)
        try:
            addon.export(sc, path, print)
            assert data == path.read_bytes()
        finally:
            bpy.app.handlers.frame_change_post.remove(observe)
        return rows

    for frame in (1, 9):
        held.location.x = frame
        held.keyframe_insert('location', frame=frame)
    rows = compare()
    assert rows[0][0] == 1 and rows[-1][0] == 9
    held.animation_data_clear()
    # A Scene action can target another ID, even alongside its own action.
    from bpy_extras.anim_utils import action_get_channelbag_for_slot
    wind.field.type = "TEXTURE"
    wind.field.texture = bpy.data.textures.new("sampling", type='CLOUDS')
    wind.field.type = "WIND"
    for frame in (1, 9):
        sc.gravity.x = frame
        sc.keyframe_insert("gravity", frame=frame)
        held.rotation_euler.z = frame / 10
        held.keyframe_insert("rotation_euler", frame=frame)
    ad = sc.animation_data
    bag = action_get_channelbag_for_slot(ad.action, ad.action_slot)
    targets = [f'objects["{held.name}"].location', f'objects["{wind.name}"].field.strength',
               f'objects["{wind.name}"].field.type']
    for fc, target in zip(bag.fcurves, targets):
        fc.data_path = target
        fc.array_index = 0
        for key in fc.keyframe_points:
            key.interpolation = "LINEAR"
            key.co.y = (wind.field.bl_rna.properties['type'].enum_items['TEXTURE'].value
                        if target.endswith('.type') else key.co.x)
    before = held.location.copy(), wind.field.strength, wind.field.type
    actions = set(bpy.data.actions)
    result = addon.export(sc, path, print)
    assert [row[0] for row in result[3][held]][::8] == [1, 9]
    assert set(result[5]) == set(range(2, 10)), result[5]
    host = fields.HostSampler(sc, result[5])
    try:
        for frame in range(2, 10):
            host.prepare(frame)
            assert 0 in host.samplers
    finally:
        host.close()
    assert before == (held.location, wind.field.strength, wind.field.type)
    assert set(bpy.data.actions) == actions and [fc.data_path for fc in bag.fcurves] == targets
    sc.animation_data_clear()
    held.animation_data_clear()
    driver = sc.driver_add("gravity", 0)
    driver.data_path = targets[0]
    driver.driver.expression = "frame * 2"
    rows = addon.export(sc, path, print)[3][held]
    assert rows[-1][0] == 18 and held.location == before[0]
    sc.animation_data_clear()
    falling = next(o for o in sc.objects if o.rigid_body and o != held)
    wind.parent = falling
    sc.keyframe_insert('rigidbody_world.enabled', frame=1)
    for frame in (1, 9):
        sc.rigidbody_world.effector_weights.wind = frame / 10
        sc.keyframe_insert('rigidbody_world.effector_weights.wind', frame=frame)
    addon.export(sc, path, print)
    records = [line.split() for line in path.read_text().splitlines() if line.startswith('field ')]
    assert [int(row[1]) for row in records] == list(range(2, 10)), records
    assert np.isclose(float(records[-1][11]), .9)
    wind.parent = None
    sc.animation_data_clear()

    bpy.ops.object.empty_add()
    joint = bpy.context.object
    bpy.ops.rigidbody.constraint_add()
    c = joint.rigid_body_constraint
    c.type, c.object1, c.object2 = 'HINGE', held, falling

    def change(scene, graph):
        if scene != sc and graph:
            graph.scene_eval.gravity.z = -scene.frame_current
            joint.evaluated_get(graph).rigid_body_constraint.enabled = scene.frame_current < 4

    bpy.app.handlers.frame_change_post.append(change)
    try:
        addon.export(sc, path, print)
        assert 'joint_sample 4 0 0 ' in path.read_text()
        assert 'environment 9 9.0 0.0 -9.0 ' in path.read_text()
    finally:
        bpy.app.handlers.frame_change_post.remove(change)
    bpy.ops.object.empty_add()
    parent = bpy.context.object
    held.parent = parent
    parent.driver_add('location', 1).driver.expression = 'frame * 2'
    wind.parent = parent
    rows = compare()
    assert rows[-1][1] == 18 and 'field 9 0 ' in path.read_text()
    # A keyed collider inherited from a linked collection must stay indirect.
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    bpy.ops.rigidbody.object_add(type='PASSIVE')
    collider = bpy.context.object
    collider.rigid_body.kinematic = True
    collider.name = "Linked collider"
    collider.keyframe_insert("location", frame=1)
    collider.location.x = 8
    collider.keyframe_insert("location", frame=3)
    group = bpy.data.collections.new("Colliders")
    group.objects.link(collider)
    library = str(root / "colliders.blend")
    bpy.data.libraries.write(library, {group})
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    rigid_cube()
    sc.rigidbody_world.point_cache.frame_end = 3
    with bpy.data.libraries.load(library, link=True) as (_, data):
        data.collections = ["Colliders"]
    group = data.collections[0]
    sc.collection.children.link(group)
    sc.rigidbody_world.collection.children.link(group)
    collider = group.objects[0]
    assert collider.is_library_indirect
    users = collider.users
    addon.export(sc, path, print)
    assert collider.is_library_indirect and collider.users == users
    assert 'track 1 3 ' in path.read_text()
    print("PASS selective sampling")


def animated_settings_checks(root):
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = 24

    def cube(x, passive=False):
        obj = box((x, 0, 5), .25, 'PASSIVE' if passive else 'ACTIVE')
        obj.rigid_body.linear_damping = 0
        return obj

    roller = cube(-2)
    roller.rigid_body.collision_shape = 'CONVEX_HULL'
    for vertex in roller.data.vertices:
        vertex.co.z += .015  # Keep the pivot distinct from the centre of mass.
    roller.lock_location = (True, True, True)
    roller.lock_rotation = (True, False, True)
    # An off-centre strike must turn the roller without knocking it off its axle.
    striker = cube(-1.82)
    striker.location.z = 5.45
    frozen, held, free, anchor = cube(0), cube(2), cube(4), cube(6, True)
    bpy.ops.object.empty_add(location=(2, 0, 5))
    joint = bpy.context.object
    bpy.ops.rigidbody.constraint_add()
    c = joint.rigid_body_constraint
    joint.scale = (-2, -2, -2)
    c.type, c.object1, c.object2 = 'FIXED', anchor, held
    w = sc.rigidbody_world
    sc.collection.objects.unlink(anchor)
    sc.collection.objects.unlink(joint)
    for x, initial in [(12, 0), (14, 1)]:
        platform = cube(x, True)
        for frame, z in [(1, initial), (13, initial), (14, 1 - initial), (15, initial)]:
            platform.scale.z = z
            platform.keyframe_insert("scale", frame=frame)
    w.point_cache.frame_end = 37
    for frame, on in [(1, False), (13, True), (25, False)]:
        frozen.rigid_body.enabled = on
        frozen.keyframe_insert('rigid_body.enabled', frame=frame)
    for frame, on in [(1, True), (25, False)]:
        c.enabled = on
        joint.keyframe_insert('rigid_body_constraint.enabled', frame=frame)
    for f, speed, gravity in [(1, 0, 0), (12, 0, 0), (13, .5, -8), (37, .5, -8)]:
        w.time_scale = speed
        sc.keyframe_insert('rigidbody_world.time_scale', frame=f)
        sc.gravity.z = gravity
        sc.keyframe_insert('gravity', frame=f)
        for key in ('friction', 'restitution', 'angular_damping'):
            setattr(free.rigid_body, key, f / 40)
            free.keyframe_insert('rigid_body.' + key, frame=f)
    anchor.driver_add('rigid_body.friction').driver.expression = 'frame / 100'
    free.driver_add('rigid_body.mass').driver.expression = 'frame + 1'
    sc.frame_set(8)
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'settings.blend'))
    path = root / "sampled"
    addon.export(sc, path, lambda _: None)
    lines = path.read_text().splitlines()
    assert any('PASSIVE 0 1 BOX' in line for line in lines)
    assert any(line.startswith('environment 13 0.0 0.0 -8.0 0.5') for line in lines), lines[:12]
    assert any(line.startswith('material 13 ') and line.split()[3] == '14.0' for line in lines)
    assert anchor.name not in sc.objects and joint.name not in sc.objects
    assert sum(line.startswith("resize ") for line in lines) == 4
    assert any(line.startswith('joint_sample 25 0 0 ') for line in lines)
    assert bpy.ops.physika.bake() == {'FINISHED'}
    sc.frame_set(37)
    assert (roller.matrix_world.translation - Vector((-2, 0, 5))).length < 1e-4
    turn = roller.matrix_world.to_quaternion()
    assert abs(turn.y) > .01 and abs(turn.x) + abs(turn.z) < 1e-4, turn
    for obj, height in [(frozen, 4.75), (held, 5 - 4 * (13 / 48)**2), (free, 5 - 4 * (25 / 48)**2)]:
        assert abs(obj.matrix_world.translation.z - height) < .02, (obj.name, obj.matrix_world.translation, height)
    bpy.ops.physika.clear()
    # This Fixed bond first becomes breakable during playback.
    for frame, state in [(1, False), (17, True)]:
        c.use_breaking = state
        joint.keyframe_insert("rigid_body_constraint.use_breaking", frame=frame)
    addon.export(sc, path, lambda _: None, [addon.debris(held)])
    assert any(line.startswith("chips ") for line in path.read_text().splitlines())
    print("PASS animated settings")


def follower_checks(root):
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    carrier = box((5, 0, 4), 1)
    tray = box((-5, 0, 0), 1, 'PASSIVE')
    tray.parent = carrier
    tray.rigid_body.kinematic = True
    tray.rigid_body.mesh_source = 'BASE'
    tray.modifiers.new("Extend", 'ARRAY').count = 2
    # Accepted sub-micrometre drift on a small Animated object must
    # survive the direct reader's stricter relative scale check.
    small = box((20, 0, 0), 1, 'PASSIVE')
    small.rigid_body.kinematic = True
    for frame, scale in [(1, .01), (25, .0100005)]:
        small.scale.x = scale
        small.keyframe_insert("scale", frame=frame)
    ball = box((0, 0, 5.2), 1)
    stop = box((-10, 0, 0), 1, 'PASSIVE')
    stop.parent = carrier
    for frame, animated in [(1, True), (2, False)]:
        stop.rigid_body.kinematic = animated
        stop.keyframe_insert('rigid_body.kinematic', frame=frame)
    supported = box((-5, 0, 5.2), 1)
    switch = box((3, 0, 1), 1)
    switch.name = 'A child before carrier'
    switch.parent = carrier
    for frame, animated in [(1, True), (25, False)]:
        switch.rigid_body.kinematic = animated
        switch.keyframe_insert('rigid_body.kinematic', frame=frame)
    w = sc.rigidbody_world
    w.point_cache.frame_end = 25
    for f, steps, passes in [(1, 2, 3), (25, 20, 21)]:
        w.substeps_per_frame, w.solver_iterations = steps, passes
        for key in ('substeps_per_frame', 'solver_iterations'):
            sc.keyframe_insert('rigidbody_world.' + key, frame=f)
    path = root / 'followers'
    for f in (1, 25):
        sc.frame_set(f)
        objects, first, last, *_ = addon.export(sc, path, lambda _: None)
        if f == 1:
            initial = path.read_bytes()
        else:
            assert path.read_bytes() == initial
        lines = path.read_text().splitlines()
        assert lines[1].split()[5:7] == ['2', '3'] and 'stepping 25 20 21' in lines, lines[:8]
        primitive = next(line for line in lines if 'PASSIVE 1 1 BOX' in line and line.split()[18] == '0.0')
        assert np.allclose(np.array(primitive.split()[-3:], float), [1, .5, .5]), primitive
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'followers.blend'))
    actions = set(bpy.data.actions.keys())
    baked = root / 'followers.bin'
    read_motion = addon.read_motion

    def capture(bodies, start, end, output):
        shutil.copyfile(output, baked)
        return read_motion(bodies, start, end, output)

    with patch.object(addon, 'read_motion', capture):
        assert bpy.ops.physika.bake() == {'FINISHED'}
    replay = root / 'followers-replay.bin'
    for threads in (1, 4):
        subprocess.run([addon.ENGINE, path, replay, '--threads', str(threads)], check=True, timeout=10)
        assert replay.read_bytes() == baked.read_bytes(), threads
    motion = read_motion(objects, first, last, baked)
    z = motion[-1, :, 2]
    assert abs(z[objects.index(switch)] - z[objects.index(carrier)] - 1) < .02

    for frame in (25, 1, 12, 24, 25):
        sc.frame_set(frame)
        for obj in (carrier, switch):
            actual = obj.matrix_world.translation
            expected = motion[frame - first, objects.index(obj), :3]
            assert np.allclose(actual, expected, atol=.02), (frame, obj.name, actual, expected)
    assert abs(switch.matrix_world.translation.z - carrier.matrix_world.translation.z - 1) < .02
    assert abs(tray.matrix_world.translation.z - carrier.matrix_world.translation.z) < .001
    assert abs(supported.matrix_world.translation.z - 5) < .02
    assert abs(ball.matrix_world.translation.z - tray.matrix_world.translation.z - 1.2) < .02
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "followers-baked.blend"))
    bpy.ops.physika.clear()
    assert switch.parent == tray.parent == stop.parent == carrier
    assert set(bpy.data.actions.keys()) == actions


def follower_reopen(root):
    # Factory settings and an empty extension directory, as on a render node.
    script = """
import bpy
assert not hasattr(bpy.types.Scene, 'physika_dust')
sc = bpy.context.scene
assert sc.rigidbody_world.point_cache.is_baked
for frame in (1, 25, 12, 24, 25):
    sc.frame_set(frame)
    child = sc.objects['A child before carrier']
    carrier = sc.objects['Cube']
    assert abs(child.matrix_world.translation.z - carrier.matrix_world.translation.z - 1) < .02
"""
    subprocess.run([bpy.app.binary_path, "-b", "-t", "4", "--factory-startup", "--disable-autoexec",
                    root / "followers-baked.blend", "--python-exit-code", "1", "--python-expr", script],
                   check=True, env=dict(os.environ, BLENDER_USER_RESOURCES=str(root / "clean-profile")))


def hierarchy_checks(root):
    floor_test()
    sc = bpy.context.scene
    floor = sc.objects['upper floor']
    floor.rigid_body.kinematic = True
    for frame, z in [(1, 0), (96, 1)]:
        floor.location.z = z
        floor.keyframe_insert('location', frame=frame)
    bpy.ops.object.empty_add(location=(3, 0, 0))
    parent = bpy.context.object
    ball = sc.objects['SPHERE test']
    ball.parent = parent
    ball.location.x = -3
    parent.keyframe_insert('location', frame=1)
    parent.location.x = 10
    parent.keyframe_insert('location', frame=96)
    # Two feet support the root above the floor, with no central hull.
    assembly = box((0, 2, 6), 0.5)
    assembly.rigid_body.collision_shape = 'COMPOUND'
    feet = [box((x, 2, -1), 0.5) for x in (-2, 2)]
    for foot in feet:
        foot.parent = assembly
        foot.location.y = 0
    bpy.ops.mesh.primitive_plane_add(size=.5, location=(0, 0, 0))
    sheet = bpy.context.object
    sheet.parent = assembly
    bpy.ops.rigidbody.object_add(type='PASSIVE')
    sheet.rigid_body.collision_shape = 'BOX'
    sheet.rigid_body.use_margin = False
    # Blender keeps a slot for an empty in the world collection.
    sc.rigidbody_world.collection.objects.link(parent)
    trailing = box((5, 2, 6), 0.5)
    sc.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'hierarchy.blend'))
    assert bpy.ops.physika.bake() == {'FINISHED'}
    sc.frame_set(96)
    print('Checking parent, compound, cache ordering and moving mesh')
    assert np.allclose(ball.matrix_world.translation, (0, 0, .25), atol=.02)
    assert abs(trailing.matrix_world.translation.z - 3.25) < .03
    assert abs(assembly.matrix_world.translation.z - 4.25) < .03
    for foot in feet:
        assert abs(foot.matrix_world.translation.z - 3.25) < .03
    assert abs(sc.objects['CYLINDER test'].matrix_world.translation.z - 3.75) < .03
    bpy.ops.physika.clear()


def check(name, root):
    print("TEST", name, flush=True)
    if name == "mesh":
        floor_test()
        # Reflect local Z=2 back onto world Z=2. Dropping the sign
        # would put the ledges at Z=6 above the falling objects.
        floor = bpy.context.scene.objects["upper floor"]
        floor.scale.z = -1
        floor.location.z = 4
        floor.rigid_body.mesh_source = 'DEFORM'
        floor.modifiers.new("Particle collision", 'COLLISION')
        bpy.ops.wm.save_as_mainfile(filepath=str(root / "mesh.blend"))
    else:
        shutil.copyfile(scenes / (name + ".blend"), root / (name + ".blend"))
        bpy.ops.wm.open_mainfile(filepath=str(root / (name + ".blend")))
    sc = bpy.context.scene
    w = sc.rigidbody_world
    first, last = w.point_cache.frame_start, w.point_cache.frame_end
    sc.frame_set(first)
    before = snapshot(sc)
    actions = set(bpy.data.actions.keys())
    bodies = sorted((o for o in w.collection.all_objects if o.rigid_body.type == 'ACTIVE'
                     and not o.rigid_body.kinematic), key=lambda o: o.name)
    if name == "bridge-500":
        joint = next(o for o in w.constraints.all_objects if o.rigid_body_constraint)
        joint.rigid_body_constraint.object2 = None
        parent = bpy.data.objects.new("parent", None)
        sc.collection.objects.link(parent)
        bodies[0].parent = parent
        messages = []
        addon.export(sc, root / "incomplete", messages.append)
        assert any("1 incomplete constraints ignored" in m for m in messages)
        assert w.enabled and set(bpy.data.actions.keys()) == actions
        # Reload to discard edits to the hinge settings.
        bpy.ops.wm.open_mainfile(filepath=str(root / (name + ".blend")))
        sc = bpy.context.scene
        w = sc.rigidbody_world
        bodies = [sc.objects[key] for key in sorted(before) if sc.objects[key].rigid_body
                  and sc.objects[key].rigid_body.type == 'ACTIVE']
    populate = addon.cache.populate

    ref = None

    def capture_files(directory, start, *args):
        nonlocal ref
        ref = args[2].copy()
        populate(directory, start, *args)
        digest = hashlib.sha256()
        for f in range(first, last + 1):
            data = (directory / str(f)).read_bytes()
            digest.update(data)
            (root / f"frame{f}").write_bytes(data)
        print("BPHYSICS", name, digest.hexdigest(), flush=True)

    with patch.object(addon.cache, "populate", capture_files):
        assert bpy.ops.physika.bake() == {'FINISHED'}
    assert w.enabled and w.point_cache.is_baked and not w.point_cache.use_disk_cache
    assert snapshot(sc) == before
    assert np.isfinite(ref).all()
    slots = {o: i for i, o in enumerate(w.collection.all_objects)}
    indices = [slots[o] for o in bodies]
    previous = None
    count = len(slots)
    for f, expected in enumerate(ref, first):
        data = (root / f"frame{f}").read_bytes()
        assert struct.unpack_from("<8sIII", data) == (b"BPHYSICS", 65542, count, 10)
        assert data[20] == data[21+12*count] == 0
        pos = np.frombuffer(data, "<f4", count*3, 21).reshape(count, 3)
        rot = np.frombuffer(data, "<f4", offset=22+12*count).reshape(count, 4)
        assert np.array_equal(pos[indices], expected[:, :3])
        q = rot[indices]
        assert np.allclose(abs(np.sum(q * expected[:, [6,3,4,5]], axis=1)), 1, atol=1e-5)
        if previous is not None:
            assert (np.sum(previous * q, axis=1) >= -1e-6).all()
        previous = q
        sc.frame_set(f)
        if f != first:
            matrices = [obj.matrix_world for obj in bodies]
            xyz = np.array([m.translation[:] for m in matrices])
            rotations = np.array([m.to_quaternion()[:] for m in matrices])
            distance = np.linalg.norm(xyz - expected[:, :3], axis=1)
            dots = np.sum(rotations * expected[:, [6, 3, 4, 5]], axis=1)
            assert distance.max() < 1e-4, (bodies[distance.argmax()].name, f)
            error = abs(abs(dots) - 1)
            assert error.max() < 1e-5, (bodies[error.argmax()].name, f)
    for o in bodies:
        assert o.matrix_world.translation.z >= -0.001, (o.name, o.location[:])
        if name == "mesh":
            expected = .25 if o.name.startswith("SPHERE") else 2.75
            assert abs(o.matrix_world.translation.z - expected) < .02, (o.name, o.location[:])
    print("min z", ref[-1,:,2].min(), flush=True)
    if name in {"mesh", "dominoes-1k"}:
        names = [o.name for o in bodies]
        saved = root / f"{name}.baked.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(saved), compress=False)
        if name == "dominoes-1k":
            assert saved.stat().st_size < (scenes / (name + ".blend")).stat().st_size + ref.nbytes + 500_000
        assert not (root / ("blendcache_" + saved.stem)).exists()
        bpy.ops.wm.open_mainfile(filepath=str(saved))
        sc = bpy.context.scene
        point = sc.rigidbody_world.point_cache
        assert sc.rigidbody_world.enabled and point.is_baked and not point.use_disk_cache
        for f in (last, first + 5, last - 1):
            sc.frame_set(f)
            for i, key in enumerate(names):
                mat = sc.objects[key].matrix_world
                assert np.allclose(mat.translation, ref[f-first,i,:3], atol=1e-5)
                assert np.isclose(abs(np.dot(mat.to_quaternion(), ref[f-first,i,[6,3,4,5]])), 1, atol=1e-5)
        with bpy.context.temp_override(point_cache=point):
            assert bpy.ops.ptcache.free_bake() == {'FINISHED'}
        assert not point.is_baked and bpy.ops.physika.bake.poll()
        assert bpy.ops.physika.bake() == {'FINISHED'} and point.is_baked
    assert bpy.ops.physika.clear() == {'FINISHED'}
    assert sc.rigidbody_world.enabled
    sc.frame_set(first)
    assert set(bpy.data.actions.keys()) == actions, bpy.data.actions.keys()[:5]
    assert snapshot(sc) == before
    print("PASS", name, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(generator.parent))
    from check_engine import engine_checks

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        scenes = root / "scenes"
        cases = ["dominoes-1k", "glued-1k", "bridge-500", "wall-2k", "pile-10k"]
        subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", generator, "--", scenes, *cases], check=True)
        if os.name == "posix":
            addon.ENGINE.chmod(0o644)
        panel_checks()
        intent_checks(root)
        fracture_checks(root)
        fracture_geometry_checks()
        if os.name == "posix":  # Bake also restores execute permission independently.
            addon.ENGINE.chmod(0o644)
        follower_checks(root)
        follower_reopen(root)
        hierarchy_checks(root)
        sampling_checks(root)
        animated_settings_checks(root)
        field_checks(root)
        scene_checks(root)
        engine_checks(root)
        format_check(root)
        library_checks(root)
        concave_checks(root)
        surface_checks(root)
        feature_checks(root)
        for case in ["mesh", *cases]:
            check(case, root)
