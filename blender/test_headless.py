"""Run after isolated installation, as described in README.md."""
from contextlib import contextmanager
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


Reader = import_module(".physika_vsim", addon.__name__).Reader


def export_scene(scene, path, warn, rows=()):
    # Each export owns its fresh scratch directory under the test root.
    if path.is_dir():
        shutil.rmtree(path)
    return addon.export(scene, path, warn, rows)


def packed(path):
    return tuple((p.relative_to(path), p.read_bytes()) for p in sorted(path.rglob("*")) if p.is_file())


def samples(path, name):
    reader = Reader(path)
    return {r["tick"]: r for r in reader.scene["tracks"] if r["table"] == "rigid." + name}


def column(path, name, dtype="<f4", track=None, frame=None):
    reader = Reader(path)
    source = samples(path, track)[frame-1] if track else reader.scene["tables"]["pieces"]
    return np.frombuffer(reader._read(source["columns"][name], -1), dtype)


def piece_row(path, obj):
    return next(int(item["piece"]) & ((1 << 48) - 1) for item in Reader(path).manifest["objects"]
                if item["key"] == obj["physika_source"])


def shape_data(path, obj):
    reader = Reader(path)
    proto = column(path, "proto", "<u4")[piece_row(path, obj)]
    return np.frombuffer(reader.asset(reader.manifest["prototypes"][proto]["collision"]), "<f4", offset=40)


def read_poses(scene, objects, first, last, path):
    # Replay indexes the authored take, including passive colliders.
    collection = scene.rigidbody_world.collection
    roots = [o for o in collection.all_objects if addon.root_slot(o)]
    return addon.take.motion(Reader(path), scene, roots, objects, last-first+1)


def rigid_cube(location=(0, 0, 0), size=2, kind='ACTIVE'):
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    bpy.ops.rigidbody.object_add(type=kind)
    return bpy.context.object


def box(location, size, kind='ACTIVE'):
    obj = rigid_cube(location, size, kind)
    obj.rigid_body.collision_shape = 'BOX'
    return obj


def cloth_stress_checks(root):
    import math

    def bake(obj, pins, shrink, gap, sewing=None):
        mod = obj.modifiers.new("Cloth", "CLOTH")
        mod.point_cache.frame_end = 120
        if pins:
            obj.vertex_groups.new(name="Hem").add(pins, 1., "REPLACE")
            mod.settings.vertex_group_mass = "Hem"
        if sewing is not None:
            mod.settings.use_sewing_springs = True
            mod.settings.sewing_force_max = sewing
        mod.settings.shrink_min = shrink
        mod.collision_settings.distance_min = gap
        mod.collision_settings.use_self_collision = True
        mod.collision_settings.self_distance_min = .009
        bpy.ops.wm.save_as_mainfile(filepath=str(root / f"cloth-{shrink}.blend"))
        result = addon.cloth_import.bake_modifier(bpy.context, obj, addon.ENGINE)
        # PC2 uses object-local coordinates, so the moving parent cancels.
        p = np.fromfile(result["cache"], "<f4", offset=32).reshape(120, len(obj.data.vertices), 3)
        assert np.isfinite(p).all()
        if pins:
            assert np.allclose(p[:, pins], [obj.data.vertices[i].co[:] for i in pins], atol=1e-6)
        return p

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=48, y_subdivisions=36)
    flag = bpy.context.object
    for v in flag.data.vertices:
        x, y, _ = v.co
        v.co = (1.25*x, .015*math.sin(7*(x+1)), 3.55+y)
    center = (-1.26, -math.sqrt(.034**2 - .01**2))
    bpy.ops.mesh.primitive_cylinder_add(radius=.027, depth=4.8, location=(*center, 2.4))
    rod = bpy.context.object
    flag.parent = rod
    flag.matrix_parent_inverse = rod.matrix_world.inverted()
    rod.modifiers.new("Contact", "COLLISION")
    rod.collision.thickness_outer = .003
    for frame, height in [(1, 2.4), (18, 2.44), (36, 2.4)]:
        rod.location.z = height
        rod.keyframe_insert("location", frame=frame)
    bpy.context.scene.frame_set(1)
    bpy.ops.object.effector_add(type="WIND", rotation=(-math.pi/2, 0, -.55))
    bpy.context.object.field.strength = 180
    p = bake(flag, [v.index for v in flag.data.vertices if v.co.x < -1.24], 0., .004)
    assert p[-1, :, 2].min() < 1.8
    # Measure the edges spanning the pole, including triangles with all
    # three corners outside it. The polygonal pole is inscribed.
    edges = np.array([e.vertices[:] for e in flag.data.edges])
    a, b = p[:, edges.T, :2].transpose(1, 0, 2, 3) - center
    d = b - a
    t = np.clip(-(a*d).sum(2) / np.maximum((d*d).sum(2), 1e-20), 0, 1)
    assert np.linalg.norm(a + d*t[:, :, None], axis=2).min() > .033

    bpy.ops.wm.read_homefile(use_empty=True)
    n = 40
    vertices, faces = [], []
    for j in range(23):
        for i in range(n):
            angle = i*2*math.pi/n
            r = .49 + j*.019 + .035*math.cos(8*angle)*j/22
            vertices.append((r*math.cos(angle), r*math.sin(angle), 2.15-j*.07))
            if j:
                k, h = j*n+i, j*n+(i+1)%n
                faces.append((k, h, h-n, k-n))
    mesh = bpy.data.meshes.new("Skirt")
    mesh.from_pydata(vertices, [], faces)
    skirt = bpy.data.objects.new("Skirt", mesh)
    bpy.context.scene.collection.objects.link(skirt)
    bpy.ops.mesh.primitive_uv_sphere_add(location=(0, 0, 1.65))
    body = bpy.context.object
    for v in body.data.vertices:
        v.co.x *= .55
        v.co.y *= .49
        v.co.z *= .85
    body.modifiers.new("Contact", "COLLISION")
    p = bake(skirt, list(range(n)), .16, .015)
    hem = p[:, -n:, 2].mean(axis=1)
    assert abs(hem[1]-hem[0]) < .05 and hem.max() < 1.3
    assert .8 < hem[-1] < 1.1
    # A weak stitch cannot overcome the two outside attachments. The
    # same loose edges with unlimited force should close inside the shell.
    for force in (.001, 0):
        bpy.ops.wm.read_homefile(use_empty=True)
        mesh = bpy.data.meshes.new("Panels")
        mesh.from_pydata([(x, 0, z) for x in (-1, -.05, .05, 1) for z in (0, 1)],
                         [(2, 4), (3, 5)], [(0, 2, 3, 1), (4, 6, 7, 5)])
        panels = bpy.data.objects.new("Panels", mesh)
        bpy.context.scene.collection.objects.link(panels)
        p = bake(panels, [0, 1, 6, 7], 0., .015, sewing=force)
        gaps = np.linalg.norm(p[-1, 2:4] - p[-1, 4:6], axis=1)
        if force:
            assert gaps.min() > .09, gaps
        else:
            assert gaps.max() < .001, gaps
    # A symmetric drop should not favour the tessellation diagonal.
    # Measure the unfiltered simulation cage, including the free tips.
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=32, y_subdivisions=24)
    sheet = bpy.context.object
    for v in sheet.data.vertices:
        x, y, _ = v.co
        v.co = (1.68*x, 1.43*y, 2.35)
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, 1.53), scale=(.94, .72, .11))
    bpy.context.object.modifiers.new("Contact", "COLLISION")
    p = bake(sheet, [], 0., .015)
    tips = np.abs(p[23, [0, 32, -33, -1], :2])
    assert np.ptp(tips, axis=0).max() < .15, tips
    assert p[-24:, :, 2].max() < 1.70
    speed = 24*np.linalg.norm(np.diff(p[-25:], axis=0), axis=2)
    assert speed.max() < .1 and speed.mean() < .01, (speed.max(), speed.mean())
    print("PASS cloth stress", flush=True)


def cloth_modifier_checks(root):
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_plane_add()
    obj = bpy.context.object
    mod = obj.modifiers.new("Keep", "CLOTH")
    mod.point_cache.frame_end = 3
    group = obj.vertex_groups.new(name="Hem")
    group.add([0], 1., 'REPLACE')
    group.add([1], .5, 'REPLACE')
    mod.settings.vertex_group_mass = group.name
    mod.settings.use_internal_springs = True
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "import.blend"))
    importer = addon.cloth_import
    faces = [(2, 0, 1), (0, 2, 3)]
    for order in (faces, faces[::-1]):
        emitted = []
        importer.write_collider_faces(lambda *tri: emitted.append(tri), 4, order)
        assert emitted == [(4, 6, 7), (6, 4, 5)]
    try:
        importer.bake_modifier(bpy.context, obj, addon.ENGINE)
    except ValueError as exc:
        path = Path(str(exc).split("See ")[-1])
        report = json.loads(path.read_text())
        assert any(p["property"] == "use_internal_springs" and p["status"] == "blocked"
                   for p in report["properties"])
    else:
        raise AssertionError("Internal springs require a translation blocker")
    mod.settings.use_internal_springs = False
    for key in ("mass", "tension_stiffness"):
        original = getattr(mod.settings, key)
        setattr(mod.settings, key, float("nan"))
        try:
            importer.bake_modifier(bpy.context, obj, addon.ENGINE)
        except ValueError as exc:
            report = json.loads(Path(str(exc).split("See ")[-1]).read_text())
            assert any(b["property"] == key and "finite" in b["remedy"] for b in report["blockers"])
        else:
            raise AssertionError(f"Accepted nonfinite {key}")
        finally:
            setattr(mod.settings, key, original)
    parent = bpy.data.objects.new("Rod", None)
    bpy.context.scene.collection.objects.link(parent)
    obj.parent = parent
    parent.keyframe_insert("location", frame=1)
    parent.location.x = .25
    parent.keyframe_insert("location", frame=3)
    bpy.context.scene.frame_set(2)
    bpy.ops.mesh.primitive_plane_add(location=(0, 0, -1))
    collider = bpy.context.object
    collider.modifiers.new("Contact", "COLLISION")
    collider.modifiers.new("After contact", "SOLIDIFY")
    collider.shape_key_add(name="Basis")
    pose = collider.shape_key_add(name="Moving corner")
    pose.data[0].co.z = .25
    pose.keyframe_insert("value", frame=1)
    pose.value = 1.
    pose.keyframe_insert("value", frame=3)
    bpy.ops.mesh.primitive_cube_add()
    off = bpy.context.object.modifiers.new("Off", "COLLISION")
    bpy.context.object.collision.use = False
    off.keyframe_insert("show_viewport", frame=1)
    off.show_viewport = False
    off.keyframe_insert("show_viewport", frame=3)
    bpy.context.view_layer.objects.active = obj
    bpy.context.scene.frame_set(2)
    samples = list(importer.nodes(obj, mod.settings))
    assert samples[0][0] and not samples[1][0] and samples[1][1] > 0

    @contextmanager
    def solve(engine, source, frames):
        # Exercise Blender I/O on CPU-only check hosts.
        lines = source.read_text().splitlines()
        assert frames == 3 and lines[0].startswith("0 0 2 8 0 0 4 3 ")
        assert abs(float(lines[0].split()[-2]) - 1000**.5) < 1e-5
        assert int(lines[0].split()[-1]) == mod.settings.quality
        assert abs(float(lines[-6].split()[0]) + .75) < 1e-6
        assert abs(float(lines[-4].split()[2]) + .75) < 1e-6
        raw = root / "raw"
        raw.write_bytes(bytes(12 * frames * 8))
        yield raw

    with patch.object(importer.fabric, "solve", solve):
        # Four vertices over four square metres. Exercise both warning bounds and rebake.
        for mass in (.15, 3., .005):
            mod.settings.mass = mass
            result = importer.bake_modifier(bpy.context, obj, addon.ENGINE)
            report = json.loads(Path(result["translation"]).read_text())
            assert np.isclose(report["intent"]["density"], mass)
            assert bool(report["warnings"]) == (mass != .15)
            output, = importer.playback(bpy.context.scene)
            assert output.modifiers[0].filepath == result["cache"]
            assert obj.hide_get() and obj.hide_render and obj.hide_viewport
            assert not output.hide_get() and not output.hide_render and not output.hide_viewport
            assert bpy.context.scene.frame_current == 2
            assert obj.modifiers["Keep"] == mod and mod.show_viewport and mod.show_render
    addon.clear()
    assert not obj.hide_get() and not obj.hide_render and not obj.hide_viewport and not list(importer.playback(bpy.context.scene))
    contact = collider.modifiers["Contact"]
    contact.keyframe_insert("show_viewport", frame=1)
    contact.show_viewport = False
    contact.keyframe_insert("show_viewport", frame=3)
    for frame in (1, 3):
        bpy.context.scene.frame_set(frame)
        try:
            importer.bake_modifier(bpy.context, obj, addon.ENGINE)
        except ValueError as exc:
            assert "show_viewport" in str(exc), exc
            report = json.loads(Path(str(exc).split("See ")[-1]).read_text())
            blocked = [p["property"] for p in report["properties"] if p["status"] == "blocked"]
            assert blocked == ["active_collision_index"], blocked
        else:
            raise AssertionError("Changing collider membership must block import.")
        assert bpy.context.scene.frame_current == frame and not obj.hide_get()
    print("PASS Cloth import, partial pins, parent motion, refusal, rebake and clear")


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


def scene_checks(root, driver_frames=(1, 2) * 30):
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
    export_scene(sc, root / "input", lambda _: None)
    control.mute = True
    export_scene(sc, root / "input", lambda _: None)
    world.point_cache.frame_end = 3
    for prop in ("enabled", "mute"):
        for frame, muted in [(1, True), (3, False)]:
            control.mute = muted
            control.keyframe_insert(prop, frame=frame)
        control.mute = True
        # Both aliases may change after release. The simulated pose
        # takes precedence over the transform constraint at those frames.
        dynamic, _, end, animated, *_ = export_scene(sc, root / "input", lambda _: None)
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
        export_scene(sc, path, lambda _: None)
        data = shape_data(path, floor)
        assert len(data) == 9 * triangles
        assert np.allclose(data[2::3], 2 if source == 'BASE' else 3)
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
    export_scene(sc, path, lambda _: None)
    def check_deform():
        key = column(path, "shape", "<u4", "deform", 2).tobytes().hex()
        assert np.allclose(np.frombuffer(Reader(path).asset(key), "<f4", offset=40)[2::3], 4)

    check_deform()
    assert np.allclose(column(path, "scale").reshape(-1, 3)[piece_row(path, ball)], [1, .5, .5])
    assert np.allclose(shape_data(path, ball), [.5])
    assert np.allclose(column(path, "scale", "<f4", "resize", 2), [1, 1, .5])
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
        export_scene(sc, path, lambda _: None)
    finally:
        bpy.app.handlers.frame_change_post.remove(observe_frame)
    assert sampled_frames.count(2) == 1, sampled_frames
    assert prior.mute
    displace.driver_remove("strength")
    check_deform()
    assert floor.name not in sc.objects and displace.strength == 4
    sc.collection.objects.link(floor)
    # A field helper must not change another world's slot order.
    group = bpy.data.collections.new("Field filter")
    other = bpy.data.scenes.new("Other rigid world")
    with bpy.context.temp_override(scene=other):
        bpy.ops.rigidbody.world_add()
    other.rigidbody_world.collection = group
    world.effector_weights.collection = group
    try:
        try:
            addon.cache.sync_meshes(sc)
            raise AssertionError("Added a field to another rigid cache")
        except ValueError as exc:
            assert "other rigid worlds" in str(exc)
        assert not group.objects and addon.cache.SYNC not in sc
    finally:
        bpy.data.scenes.remove(other)
    sc.collection.children.link(group)
    assert bpy.ops.physika.bake() == {'FINISHED'}
    helper = sc[addon.cache.SYNC]
    marker = helper[addon.cache.SYNC]
    del helper[addon.cache.SYNC]
    try:
        try:
            bpy.ops.physika.clear()
            raise AssertionError("Cleared an unrecognized helper")
        except RuntimeError as exc:
            assert "already in use" in str(exc)
        assert world.point_cache.is_baked
    finally:
        helper[addon.cache.SYNC] = marker
    other = sc.copy()
    try:
        assert bpy.ops.physika.clear() == {'FINISHED'}
        assert helper.name not in sc.collection.objects and addon.cache.SYNC not in sc
        assert other[addon.cache.SYNC] == helper and helper.name in group.objects
        assert not list(addon.cache.orphan_sync(sc))
    finally:
        bpy.data.scenes.remove(other)
    world.effector_weights.collection = None
    assert list(addon.cache.orphan_sync(sc)) == [helper]
    assert bpy.ops.physika.clear() == {'FINISHED'}
    assert not group.objects
    bpy.data.collections.remove(group)
    original = ad.action
    collection = world.collection
    collection["gain"] = 6.0
    gain_path = 'rigidbody_world.collection["gain"]'
    shared = camera.data.driver_add("shift_x").driver
    shared.type = 'AVERAGE'
    variable = shared.variables.new()
    variable.type = 'CONTEXT_PROP'
    active = variable.targets[0]
    active.context_property = 'ACTIVE_SCENE'
    active.data_path = gain_path
    modifier_path = curve.data_path
    time = sc.frame_current, sc.frame_subframe
    # A driver on the scene itself must not acquire a dependency cycle.
    gravity = sc.driver_add("gravity", 2)
    gravity.driver.type = 'AVERAGE'
    read = gravity.driver.variables.new().targets[0]
    read.id_type = 'SCENE'
    read.id = sc
    read.data_path = modifier_path
    for prop in ("lens", "ortho_scale"):
        camera_driver = camera.data.driver_add(prop).driver
        camera_driver.type = 'AVERAGE'
        source = camera_driver.variables.new().targets[0]
        source.id_type = 'SCENE'
        source.id = sc
        source.data_path = curve.data_path
        context_var = camera_driver.variables.new()
        context_var.type = 'CONTEXT_PROP'
        context_source = context_var.targets[0]
        context_source.context_property = 'ACTIVE_SCENE'
        context_source.data_path = curve.data_path
        gain = camera_driver.variables.new().targets[0]
        gain.id_type = 'SCENE'
        gain.id = sc
        gain.data_path = gain_path
        assert bpy.ops.physika.bake() == {'FINISHED'}
        assert world.collection == collection and ad.action == original
        helper = sc[addon.cache.SYNC]
        assert helper.constraints[0].target == floor
        edge = ad.drivers[-1]
        assert edge.mute and sc.path_resolve(edge.data_path) == floor.type
        other = sc.copy()
        try:
            addon.cache.clear_sync(other)
            assert context_source.data_path == source.data_path == modifier_path
            assert active.data_path == gain.data_path == gain_path and sc.path_resolve(active.data_path) == 6
            for frame in driver_frames:
                sc.frame_set(frame)
                assert displace.strength == frame * 2
                assert sc.path_resolve(context_source.data_path) == displace.strength
                assert sc.gravity.z == displace.strength
                expected = (2 * displace.strength + 6) / 3
                evaluated = camera.evaluated_get(bpy.context.evaluated_depsgraph_get())
                for data in (camera.data, evaluated.data):
                    assert data.shift_x == 6
                    assert np.isclose(getattr(data, prop), expected), (prop, frame, getattr(data, prop), expected)
            print("PASS playback driver", prop, len(driver_frames), "original + evaluated", flush=True)
            sc.keyframe_insert("gravity", index=1, frame=7)
            assert bpy.ops.physika.clear() == {'FINISHED'}
            curves = action_get_channelbag_for_slot(ad.action, ad.action_slot).fcurves
            assert ad.action == original and curves.find("gravity", index=1).keyframe_points[0].co.x == 7
            assert curve.data_path == modifier_path and context_source.data_path == modifier_path
            assert list(ad.drivers) == [gravity] and read.data_path == modifier_path
        finally:
            bpy.data.scenes.remove(other)
            camera.data.driver_remove(prop)
    # Losing the generated scene pointer must not strand its channel.
    addon.cache.sync_meshes(sc)
    del sc[addon.cache.SYNC]
    addon.cache.clear_sync(sc)
    assert list(ad.drivers) == [gravity] and not list(addon.cache.orphan_sync(sc))
    addon.cache.sync_meshes(sc)
    addon.cache.clear_sync(sc)
    sc.driver_remove("gravity", 2)
    sc.gravity.z = -9.81
    sc.frame_set(time[0], subframe=time[1])
    sc.collection.objects.unlink(floor)
    camera.data.driver_remove("shift_x")
    del collection["gain"]
    bpy.data.actions.remove(ad.action)
    sc.animation_data_clear()
    world.point_cache.frame_end = 1
    floor.rigid_body.use_deform = False
    # A world-only collider still has a slot, and a collapsed local axis
    # must neither thicken its hull nor change membership in the live scene.
    floor.rigid_body.collision_shape = 'CONVEX_HULL'
    floor.scale.z = 0
    export_scene(sc, path, lambda _: None)
    assert floor.name not in sc.objects
    assert column(path, "scale").reshape(-1, 3)[piece_row(path, floor), 2] == 0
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
    export_scene(sc, path, lambda _: None)
    after = snapshot(sc)
    assert after == before and camera.data.lens == 33, (
        {key: (before[key], after[key]) for key in before if before[key] != after[key]}, camera.data.lens)

    # Streaming playback must surface a late solver error with its remedy.
    liquid_progress = import_module(".liquid", addon.__name__).liquid_progress
    class FailedPour(list):
        returncode = 1
    detail = dict(code="liquid.support", message="Liquid left the grid", fix="Reduce the frame interval.")
    stream = liquid_progress(FailedPour([b"PROGRESS 1 64", b"ERROR " + json.dumps(detail).encode()]))
    assert next(stream) == 0
    try:
        next(stream)
    except ValueError as exc:
        assert all(value in str(exc) for value in detail.values()), exc
    else:
        raise AssertionError("Missing liquid failure")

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
            names = original_export(sc, root / "diagnostics.vsim", lambda _: None)[4]
            fake_engine.write_text('#!/bin/sh\nprintf "ERROR 0: dynamic collision shape needs volume\\n"\nexit 1\n')
            refused(f"{names[0]}: dynamic collision shape needs volume")
            fake_engine.write_text('#!/bin/sh\nexit 0\n')
            refused("Missing worker completion")
            summary = json.dumps(dict(broken=0, outside=[], moving=[], capped=[], fast=[]))
            fake_engine.write_text(
                '#!/usr/bin/env python3\nimport shutil, sys\n'
                'def field(): return bytes(iter(lambda: sys.stdin.buffer.read(1)[0], 0))\n'
                'assert field() == b"bake"\nshutil.copytree(field(), field())\n'
                f"print('DONE {summary}')\nprint('END')\n")
            refused("Incomplete rigid take")
        addon.ENGINE = original_engine

        def fail_during_write(*args):
            original_populate(*args)
            raise RuntimeError("injected cache write failure")

        with patch.object(addon.cache, "populate", fail_during_write):
            refused("injected cache write failure")
        child = addon.worker._child
        assert child and child.poll() is None
        assert not world.point_cache.is_baked

        def denied_output(report, commit):
            with addon.bake_resources(sc, report["bodies"], saving=True):
                raise PermissionError(errno.EACCES, "output denied")

        try:
            addon.bake_project(sc, root / "denied.blend", denied_output)
        except addon.Error as exc:
            assert exc.code == "bake.output_path" and "output" in exc.report["fix"]
            assert "output denied" in str(exc)
        else:
            raise AssertionError("Published to an inaccessible output")
        assert not world.point_cache.is_baked and addon.active_bake is None
        for code in (errno.EACCES, errno.EROFS, errno.EIO, errno.ENAMETOOLONG):
            with patch.object(addon.cache, "populate", side_effect=OSError(code, "cache unavailable")):
                try:
                    addon.bake()
                except addon.Error as exc:
                    assert exc.code == "bake.path" and "writable" in exc.report["fix"]
                    assert "cache unavailable" in str(exc) and "writable" in str(exc)
                else:
                    raise AssertionError("Baked into an inaccessible cache")
                assert not world.point_cache.is_baked and addon.active_bake is None
        with patch.object(addon.cache, "populate", side_effect=OSError(errno.ENOSPC, "injected disk full")):
            refused("Out of disk space")
        assert addon.worker._child is child
        child.kill()
        child.wait(timeout=10)
        with patch.object(addon.cache, "populate", side_effect=MemoryError):
            refused("Out of memory")
        assert addon.worker._child is not child
        assert not world.point_cache.is_baked
    finally:
        addon.ENGINE, addon.export, addon.cache.populate = original_engine, original_export, original_populate
    assert directories and all(not directory.exists() for directory in directories)
    assert world.enabled
    assert set(bpy.data.actions.keys()) == actions and snapshot(sc) == before and camera.data.lens == 33

    # Abandon a live export with the worker blocked on the unpublished path.
    with addon.worker.Request(original_engine, "export", "gas", root / "cancel.vsim") as pending:
        cancelled = pending.child
    assert cancelled.poll() is not None and not (root / "cancel.vsim").exists()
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
    path = root / "fixed.vsim"
    export_scene(scene, path, print)
    reader = Reader(path)
    identifier = column(path, "id", "<u8")

    def sample(k, table, name):
        assert table == "pieces"
        return {"id": identifier, "P": np.array([k, .5, -k], "<f4"),
                "orient": np.array([0, 0, 0, (-1)**k], "<f4")}[name]

    with patch.object(reader, "ticks", return_value=range(4)), patch.object(reader, "column", sample):
        poses = addon.take.motion(reader, scene, [obj], [obj], 4)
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
            with addon.cache.install(scene, [obj], poses, {}, 1):
                raise AssertionError("Published a cache with a missing frame")
        except RuntimeError as exc:
            assert "Incomplete rigid cache import" in str(exc), exc
    assert not point.is_baked and not point.use_disk_cache

    with patch.object(addon.cache, "populate", capture):
        with addon.cache.install(scene, [obj], poses, {}, 1):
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
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    plate = bpy.context.object
    plate.name = "Broken plate"
    plate.data.clear_geometry()
    plate.data.from_pydata([(0, 0, 0), (1, 0, 0), (2, 0, 0)], [], [(0, 1, 2)])
    bpy.ops.rigidbody.object_add()
    plate.rigid_body.collision_shape = 'MESH'
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "collinear.blend"))
    refused("Broken plate: active mesh has no usable triangles")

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
    source = root / "interlock"
    objects, first, last, *_ = export_scene(sc, source, print)
    folder = root / "mesh-cache"
    folder.mkdir()

    def interlock(output):
        result = subprocess.run([addon.executable(), source, output, "--threads", "1"], capture_output=True,
                                env=dict(os.environ, PHYSIKA_MESH_CACHE=str(folder)), timeout=30)
        assert result.returncode == 0, result.stderr
        stamps = {f.name: f.stat().st_mtime_ns for f in folder.iterdir()}
        assert stamps
        return stamps, read_poses(sc, objects, first, last, output)

    stamps, poses = interlock(root / "cold.vsim")
    warm, replay = interlock(root / "warm.vsim")
    assert stamps == warm and replay.tobytes() == poses.tobytes(), "Warm mesh cache changed files or motion"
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


def drum_scene():
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.render.fps_base = 1.001
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, -.5))
    bpy.context.object.scale = (4, 4, .5)
    bpy.ops.rigidbody.object_add(type='PASSIVE')
    bpy.context.object.rigid_body.collision_shape = 'BOX'
    world = scene.rigidbody_world
    world.substeps_per_frame = 4
    world.time_scale = .75
    world.point_cache.frame_end = 24
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=1, depth=1, location=(0, 0, .5))
    src = bpy.context.object
    for v in src.data.vertices:
        if round(np.arctan2(v.co.y, v.co.x)*24/np.pi) % 2:
            v.co.x *= .80
            v.co.y *= .80
    src.data.update()
    return scene, src


def explosion_checks(root):
    # Hero Kiln. Fracture precedes the shot's change from ten to three
    # substeps. The last sample before the 0.24 s charge is frame 6.
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24

    def box(position, half, body=None):
        bpy.ops.mesh.primitive_cube_add(location=position)
        obj = bpy.context.object
        obj.scale = half
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        if body:
            bpy.ops.rigidbody.object_add(type=body)
            obj.rigid_body.collision_shape = "BOX"
        return obj

    box((0, 0, -.1), (3.12, 3.12, .1), "PASSIVE")
    wall = box((0, 0, 1.001), (1.75, .09, 1))
    addon.fracture(wall, count=30, seed=52, strength=.04)
    addon.debris(wall, amount=.35)
    addon.smoke(wall, material="concrete_dust", voxel=6.24/64, amount=.65)
    outlets = [box(p, (.006,)*3, "ACTIVE") for p in
               [(-.32, -.36, .78), (-.1, -.4, .85), (.1, -.36, .65)]]
    for obj in outlets:
        obj.rigid_body.kinematic = True
    addon.fire(outlets, material="explosion", amount=2, start=.24, duration=.12, voxel=6.24/64)
    world = scene.rigidbody_world
    world.substeps_per_frame = 3
    scene.frame_end = world.point_cache.frame_end = 6
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "kiln.blend"))
    report = addon.bake()
    assert report["frames"] == 6 and report["breaks"] == 0, report
    if not report["gas_skipped"]:
        import openvdb
        volumes = [o.data for o in scene.objects if o.type == "VOLUME"]
        assert len(volumes) == 2
        for volume in volumes:
            folder = Path(bpy.path.abspath(volume.filepath)).parent
            for frame in range(1, 7):
                grids, _ = openvdb.readAll(str(folder / f"dust_{frame:07}.vdb"))
                assert any(g.name == "density" for g in grids)
                for grid in grids:
                    assert not grid.activeVoxelCount(), (frame, grid.name)
                    if grid.name in {"density", "flame"}:
                        assert grid.background == 0, (frame, grid.name)
    print("PASS pre-ignition Kiln", "rigid only" if report["gas_skipped"] else "rigid and gas", flush=True)


def fluted_drum(root):
    scene, src = drum_scene()
    world = scene.rigidbody_world
    cells = import_module(".cut", addon.__package__).cells
    src.data.calc_loop_triangles()
    args = ('CONCRETE', 128, 21, [v.co[:] for v in src.data.vertices],
            [t.vertices[:] for t in src.data.loop_triangles])
    pieces, bonds, *_ = cells(addon.ENGINE, *args)
    repeat, again, *_ = cells(addon.ENGINE, *args)
    assert len(pieces) > 128 and pieces.keys() == repeat.keys() and bonds == again
    for key, (volume, _, xyz, faces) in pieces.items():
        assert volume > 0 and np.array_equal(xyz, repeat[key][2]) and faces == repeat[key][3]
    # Every cut triangle must contribute its area exactly once per side.
    areas = {key: 0. for key in pieces}
    for a, b, area, _ in bonds:
        assert a != b and area > 0
        areas[a] += area
        areas[b] += area
    for key, (_, _, xyz, faces) in pieces.items():
        u, v, w = xyz[[f[1:] for f in faces if f[0] < 0]].transpose(1, 0, 2)
        assert np.isclose(areas[key], np.linalg.norm(np.cross(v-u, w-u), axis=1).sum()/2)
    result = addon.fracture(src, material="stone", count=128, seed=21, detail=0)
    assert result == dict(pieces=len(pieces), bonds=len(bonds))
    mass = sum(o.rigid_body.mass for o in world.collection.all_objects if o.rigid_body.type == 'ACTIVE')
    assert np.isclose(mass, 2700 * 24 * .8 * np.sin(np.pi/24))
    impulses = sorted(o.rigid_body_constraint.breaking_threshold for o in world.constraints.all_objects)
    forces = np.sort([4e6 * area for _, _, area, _ in bonds])
    np.testing.assert_allclose(impulses, forces * (.75 * 1.001 / 120), rtol=1e-5)
    # The force of a generated bond survives a later clock edit.
    world.substeps_per_frame += 1
    path, out = root / "drum", root / "drum-take"
    export_scene(scene, path, print)
    reader = Reader(path)
    column = reader.scene["tables"]["links"]["columns"]["break_force"]
    np.testing.assert_allclose(np.sort(np.frombuffer(reader._read(column, -1), "<f4")), forces, rtol=1e-5)
    # A free stack loads tiny flute tips through the shared plane.
    # The original point reactions tore a shard off the bottom drum.
    scene, src = drum_scene()
    drums = [src]
    for i in range(1, 3):
        obj = src.copy()
        obj.data = src.data.copy()
        scene.collection.objects.link(obj)
        obj.location.z += i
        drums.append(obj)
    for seed, obj in enumerate(drums, 1):
        addon.fracture(obj, material="stone", count=128, seed=seed, detail=0)
    path = root / "column"
    export_scene(scene, path, print)
    proc = subprocess.run([addon.ENGINE, path, out, "--threads", "1"], capture_output=True,
                          text=True, check=True, timeout=30)
    assert json.loads(proc.stdout.splitlines()[-1][5:])["broken"] == 0
    take = Reader(out)
    poses = np.array([np.frombuffer(take.column(k, "pieces", "P"), "<f4").reshape(-1, 3)
                      for k in take.ticks()])
    assert len(poses) == 24 and np.max(np.linalg.norm(poses - poses[0], axis=2)) < .01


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
        # Independent clipping must emit identical coordinates even before
        # rounding to Blender floats. Each through-cut has at least four.
        corners = {}
        for tag, index, _, count, data in (r for r in rows if r[0] == "piece"):
            coords = iter(map(float, data.split()[:3 * int(count)]))
            corners[index] = set(zip(coords, coords, coords))
            assert len(corners[index]) == int(count)
        for tag, a, b, _, center in (r for r in rows if r[0] == "bond"):
            common = corners[a] & corners[b]
            assert len(common) >= 4, (a, b)
            patch = np.array(list(common))
            assert np.allclose(list(map(float, center.split())), (patch.min(0) + patch.max(0)) / 2)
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
    future = json.dumps([dict(kind="future_module", name="shot", targets=["wall"])])
    scene["physika_intent"] = future
    try:
        addon.intent()
    except addon.Error as exc:
        assert exc.code == "intent.unsupported" and "future_module" in str(exc)
        assert "newer version" in exc.report["fix"]
    else:
        raise AssertionError("Read unknown records as current intent")
    assert scene["physika_intent"] == future
    del scene["physika_intent"]
    from importlib import import_module
    identity = import_module(".identity", addon.__package__)
    registry = {}
    assert identity.streams(registry, [dict(kind="debris", name="Wall")])["4"] == "debris:Wall/debris"
    streams = identity.streams(registry, [dict(kind="debris", name="Arch")])
    assert streams["4"] == "debris:Wall/debris" and streams["5"] == "debris:Arch/debris"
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
    explicit = addon.smoke(wall, material="concrete_dust")
    assert addon.intent()[-1] == explicit
    row = addon.smoke(wall)
    assert row == explicit and "solver" not in row and row["material"] == "concrete_dust"
    assert row["voxel"] == .2 and row["profile"]["area"] == .18
    # Playback materials must cover every advertised preset, even on CPU hosts.
    assert addon.dust.COLORS.keys() == addon.help("smoke")["presets"].keys()
    assert "implicit" not in row and "implicit" not in scene["physika_intent"]
    assert addon.help("fracture")["presets"]["wood"]["density"] == 650
    job = addon._Bake()
    job.process = Mock(returncode=1)
    job.scene = scene
    job.dust = [row, dict(row, name="Second")]
    detail = dict(code="smoke.capacity", module="smoke", message="Insufficient smoke capacity",
                  fix="Increase voxel spacing", path="dust.1")
    job.error = "ERROR " + json.dumps(detail)
    try:
        job.finish()
        raise AssertionError("Accepted a smoke capacity refusal")
    except addon.Error as exc:
        assert exc.report == detail
    stored = addon.intent()
    stored[1]["solver"] = "smoke"  # 0.2 explicit declaration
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
        for i, record in enumerate([row, addon.smoke(copy)]):
            addon.records.validate_targets(scene, ids, [record], {i})
        bpy.data.objects.remove(copy, do_unlink=True)
        try:
            addon.records.validate_targets(scene, ids, [mixed], {0, 1})
            raise AssertionError("Lost target")
        except addon.Error as exc:
            assert exc.report["target"] == "Both"
    print("PASS API records, append, lineage, read-only scene and eligibility", flush=True)


def fracture_surface_checks():
    from mathutils.kdtree import KDTree
    for material in ("concrete", "wood", "stone", "glass"):
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.ops.mesh.primitive_cube_add()
        src = bpy.context.object
        src.scale = (1.5, 1., .5)
        bpy.context.view_layer.update()
        if material in ("glass", "wood"):
            src.data.vertices.add(1)
            src.data.vertices[-1].co.z = 50
            src.data.update()
        suffix = "_" if material == "stone" else ""
        if suffix:
            src.data.uv_layers.new(name="physika_rest")
            src.data.uv_layers.new(name="physika_skin")
        addon.fracture(src, material=material, count=12, seed=17, detail=3)
        if material == "stone":
            assert addon.debris(src)["material"] == "concrete"
        pieces = list(bpy.context.scene.rigidbody_world.collection.all_objects)
        if material == "glass":
            camera = bpy.data.objects.new("Preview", bpy.data.cameras.new("Preview"))
            bpy.context.scene.collection.objects.link(camera)
            import_module(addon.__name__ + ".preview")._frame(bpy.context.scene, [1], camera)
            assert camera.data.ortho_scale > 2
        surfaces = {}
        for o in pieces:
            assert o.rigid_body.mesh_source == 'BASE' and o.rigid_body.collision_shape == 'CONVEX_HULL'
            if material == "glass":
                surface, = o.children
                assert o.hide_render and not o.modifiers and surface.data == o.data
                assert surface.hide_select and surface.hide_viewport and not surface.hide_render
                surface.hide_viewport = False
            else:
                surface = o
                assert not surface.modifiers[0].show_viewport
                surface.modifiers[0].show_viewport = True
            assert surface.modifiers[0].show_render
            surfaces[o] = surface
        assert len({s.modifiers[0].node_group for s in surfaces.values()}) == 1
        graph = bpy.context.evaluated_depsgraph_get()
        centres = {o: o.location.copy() for o in pieces}
        if material == "glass":
            for o in pieces:
                mesh = surfaces[o].evaluated_get(graph).data
                assert mesh.polygons and all(f.value for f in mesh.attributes["physika_skin"].data)
            # Rotate one piece in place. Its own cuts and the matching
            # faces on its neighbours must open together.
            from mathutils import Quaternion
            pieces[0].rotation_quaternion = Quaternion((0, 0, 1), .003)
            graph = bpy.context.evaluated_depsgraph_get()
            count = [sum(not f.value for f in surfaces[o].evaluated_get(graph).data.attributes["physika_skin"].data)
                     for o in pieces]
            assert count[0] and count[0] == sum(count[1:])
            pieces[0].rotation_quaternion = Quaternion()
            for i, o in enumerate(pieces):
                o.location.x += .05 * i
            graph = bpy.context.evaluated_depsgraph_get()
        triangles = []
        peak = 0
        axial = transverse = 0.
        for o in pieces:
            mesh = surfaces[o].evaluated_get(graph).data
            assert len(mesh.vertices) > len(o.data.vertices)
            rest = mesh.attributes["physika_rest" + suffix].data
            skin = mesh.attributes["physika_skin" + suffix].data
            points = [v.co + centres[o] for v in mesh.vertices]
            for t in mesh.loop_triangles:
                if skin[t.polygon_index].value:
                    for j in t.vertices:
                        assert (points[j] - rest[j].vector).length < 2e-6
                else:
                    triangles.append((o, centres[o] + t.center, [points[j] for j in t.vertices]))
            for p, r in zip(points, rest):
                # Even a cut just below the skin must stay inside the unbroken block.
                assert all(abs(x) <= half + 2e-6 for x, half in zip(p, (1.5, 1., .5))), (material, p)
                delta = p - r.vector
                peak = max(peak, delta.length)
                axial += delta.x ** 2
                transverse += delta.y ** 2 + delta.z ** 2
        if material == "wood":
            assert axial > 4 * transverse, (axial, transverse)
        if material == "glass":
            assert peak > .005, peak
        assert peak > 1e-5 and triangles
        tree = KDTree(len(triangles))
        for i, (_, center, _) in enumerate(triangles):
            tree.insert(center, i)
        tree.balance()
        for o, center, points in triangles:
            # Check all three corners and winding, independent of starting loop.
            assert any(other != o and all((p - q[(start-j) % 3]).length < 4e-6
                                          for j, p in enumerate(points))
                       for _, i, _ in tree.find_range(center, 4e-6)
                       for other, _, q in [triangles[i]] for start in range(3)), (material, center)
    print("PASS fracture render surfaces", flush=True)


def impact_scene():
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    box((0, 0, -5), 10, 'PASSIVE')
    src = rigid_cube((0, 0, 2), 1)
    src.rigid_body.mass = 1000
    src.name = "Impact test"
    rest = rigid_cube((3, 0, .5), 1)
    rest.rigid_body.mass = 1000
    help_info = addon.help("fracture")
    assert set(help_info["modes"]) == set(help_info["parameters"]["mode"]["choices"])
    result = addon.fracture(rest, mode="impact", material="stone", strength=.01,
                            min_size=help_info["parameters"]["min_size"]["default"])
    assert result["pieces"] == 1 and result["bonds"] == 0
    addon.fracture(src, mode="impact", strength=.25, min_size=.18)
    addon.debris(src)
    addon.smoke(src, voxel=.1)
    sc.rigidbody_world.point_cache.frame_end = 28
    sc.frame_set(3, subframe=.25)
    return sc, src


def impact_checks(root):
    sc, src = impact_scene()
    # Resume before the first split and again with live children and a retired parent.
    scene = root / "impact.vsim"
    export_scene(sc, scene, print)
    # A native host can also request state for a variable-length output.
    manifest = scene / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data["schemas"]["impact.poses"][1]["roles"] = 3
    manifest.write_text(json.dumps(data), encoding="utf8")
    path = root / "impact.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    report = addon.bake()
    assert report["breaks"] > 0
    assert report["modules"]["debris"]["count"] > 0
    assert {row["kind"] for row in report["outputs"]} == ({"debris"} if report["gas_skipped"] else {"debris", "smoke"})
    assert sc.frame_current_final == 3.25
    assert sc.rigidbody_world.point_cache.is_baked
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    bpy.ops.wm.open_mainfile(filepath=str(path))
    sc = bpy.context.scene
    src = sc.objects["Impact test"]
    pieces = [o for o in sc.objects if "physika_birth" in o]
    assert len(pieces) >= 2
    assert all(o["physika_parent"] == src or o["physika_parent"] in pieces for o in pieces)
    assert all(o["physika_mass"] >= 1000 * .18**3 - .001 for o in pieces)
    # One connected remnant retains the entire face opposite the hit.
    remnant = max((o for o in pieces if o["physika_parent"] == src), key=lambda o: o["physika_mass"])
    assert remnant["physika_mass"] > 500
    assert sum(v.co.z > .499 for v in remnant.data.vertices) >= 4
    first = min(o["physika_birth"] for o in pieces)
    assert 7 < first - 1 <= 21
    full = root / "shards.vsim"
    subprocess.run([addon.ENGINE, scene, full, "--threads", "1", "--checkpoint-every", "7"], check=True)
    compare_resume(full, 7)
    compare_resume(full, 21)
    for frame in (28, first - 1, first):
        sc.frame_set(frame)
        assert src.hide_render == src.hide_viewport == (frame >= first)
        assert all(o.hide_render == o.hide_viewport for o in pieces)
        live = sum(o["physika_mass"] for o in pieces if not o.hide_render)
        assert abs(live - (1000 if frame >= first else 0)) < .02
    addon.clear()
    assert not src.animation_data and not src.hide_render and not src.hide_viewport
    assert not any("physika_birth" in o for o in sc.objects)
    # The first impact declaration stored its preset inline. This glass
    # cut nearly consumes the cube, leaving corners below the size floor.
    del src["physika_fracture_material"]
    src["physika_impact"]["material"] = "glass"
    assert addon.bake()["breaks"] > 0
    assert any(o.get("physika_parent") == src for o in sc.objects)
    addon.clear()
    print("PASS impact fracture native playback and mass", flush=True)


def fracture_checks(root):
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_plane_add()
    plane = bpy.context.object
    for kwargs, message in [({"obj": plane.name}, "mesh object"), ({"material": "WOOD"}, "WOOD"),
                            ({"mode": "impact", "detail": 3}, "precut"),
                            ({"mode": "impact", "relief": .5}, "precut"),
                            ({"detail": 7}, "detail"), ({"relief": float("nan")}, "relief"),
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
        addon.smoke(src, material=None if material == "CONCRETE" else material.lower() + "_dust")
        chips_row, smoke_row = addon.intent()
        assert chips_row["targets"] == smoke_row["targets"] and smoke_row["voxel"] == .1
        assert chips_row["material"] == material.lower()
        # Test cache delivery over the full shot at a coarse resolution.
        smoke_row = addon.smoke(src, material=smoke_row["material"], voxel=.3)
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
            class DebrisTake:
                manifest = dict(intent=[dict(kind="debris", name=name) for name in ("Early", "Late/2")],
                                streams={"4": "debris:Early/debris", "7": "debris:Late%2F2/debris"})

                def __init__(self, data):
                    self.data = data

                def index(self, k):
                    return {"tables": {"debris": {"count": int(np.sum(self.data[:, 9] == k + 7))}}}

                def column(self, k, table, name):
                    part = self.data[self.data[:, 9] == k + 7]
                    if name == "id":
                        return np.arange(len(part), dtype="<u8") + ((7 if k >= 3 else 4) << 48)
                    if name == "material":
                        return part[:, 11].astype("<u4")
                    if name in ("rigid.first", "rigid.last"):
                        return part[:, 9 if name == "rigid.first" else 10].astype("<i8") - 7
                    start = {"P": 0, "rigid.euler": 3, "scale": 6}[name]
                    return part[:, start:start+3].copy()

            mixed = np.zeros((65539, 12), np.float32)
            mixed[:, 0] = np.arange(len(mixed))
            mixed[::20, 11] = 2
            mixed[:, 9:11] = 7
            stream = DebrisTake(mixed)
            destination = root / "mixed" / "mixed.blend"
            destination.parent.mkdir()
            bpy.ops.wm.save_as_mainfile(filepath=str(destination))
            with addon.chips.install(sc, stream, len(mixed), 7, 7, destination):
                pass
            aggregate, glass = sorted(addon.chips.generated(sc), key=lambda obj: obj.name)
            assert len(aggregate.data.vertices) + len(glass.data.vertices) == 2 * len(mixed)
            for obj, expected in ((glass, 65520), (aggregate, 65538)):
                cache = obj.modifiers[0]
                assert cache.type == 'MESH_CACHE' and cache.frame_start == 7
                path = Path(bpy.path.abspath(cache.filepath))
                points = np.fromfile(path, '<f4', offset=32).reshape(2, -1, 3)
                assert points[0, -1, 0] == expected
            other = bpy.data.scenes.new("Linked debris")
            other.collection.objects.link(aggregate)
            shared_mesh = aggregate.data.name
            orphan = glass.data.name
            bpy.data.objects.remove(glass, do_unlink=True)
            try:
                with addon.chips.install(sc, None, 0, 1, 36):
                    assert addon.chips.CACHE in other
                    raise OSError("save failed")
            except OSError:
                assert addon.chips.CACHE not in other and addon.chips.CACHE in sc
            with addon.chips.install(sc, None, 0, 1, 36):
                assert addon.chips.CACHE in other
            assert orphan not in bpy.data.meshes and shared_mesh in bpy.data.meshes
            bpy.data.objects.remove(aggregate, do_unlink=True)
            with addon.chips.detached(other, []):
                pass
            assert shared_mesh not in bpy.data.meshes
            bpy.data.scenes.remove(other)
            # Two bursts of the same material. Only the moving frames belong
            # on disk. An early PC2 must clamp after its last sample even
            # when another batch starts and when seeking backwards.
            burst = np.zeros((32770, 12), np.float32)
            burst[:, 0] = 17
            burst[:, 6:9] = 1
            burst[:, 9:11] = [7, 12]
            burst[-2:, 0] = [3, 5]
            burst[-2:, 9:11] = [[10, 10], [11, 12]]
            with addon.chips.install(sc, DebrisTake(burst), len(burst), 7, 12):
                early, late = sorted(addon.chips.generated(sc), key=lambda o: o.modifiers[0].frame_start)
                assert json.loads(early["physika_records"]) == ["Early"]
                assert json.loads(late["physika_records"]) == ["Late/2"]
                for o, size in ((early, 32768), (late, 2)):
                    path = Path(bpy.path.abspath(o.modifiers[0].filepath))
                    assert path.stat().st_size == 32 + 24 * size
                for frame, x in ((12, 5), (9, None), (10, 4)):
                    sc.frame_set(frame, subframe=.5)
                    positions = [o.matrix_world.translation.x
                                 for o in bpy.context.evaluated_depsgraph_get().object_instances if o.is_instance]
                    assert positions.count(17) == 32768
                    assert [p for p in positions if p != 17] == ([] if x is None else [x])
            with addon.chips.install(sc, None, 0, 7, 12):
                pass
            # A survivor moves into the retired chip's row in the sparse
            # stream. Its instance must keep its identity across the shutter.
            rows = np.zeros((6, 12), np.float32)
            rows[:, 0] = [10, 1, 11, 3, 5, 20]
            # Four radians of real spin must not interpolate backwards.
            rows[:, 5] = [0, 0, 0, 1, 5, 0]
            rows[:, 6:9] = [1, 2, 3]
            rows[:, 9] = [7, 7, 8, 8, 9, 9]
            rows[:, 10] = [7, 7, 9, 8, 9, 9]
            stream = DebrisTake(rows)
            with addon.chips.install(sc, stream, len(rows), 7, 9):
                def transforms(frame, subframe=0):
                    sc.frame_set(frame, subframe=subframe)
                    return [(o.matrix_world.translation.x, o.matrix_world.to_euler().z)
                            for o in bpy.context.evaluated_depsgraph_get().object_instances if o.is_instance]
                assert not transforms(6) and not transforms(10)
                assert np.allclose(transforms(8, .5), [(11, 0), (4, 3)])
                assert np.allclose(transforms(9), [(11, 0), (5, 5 - 2 * np.pi), (20, 0)])
                assert np.allclose(transforms(7, .5), [(10.5, 0), (2, .5)])
            with addon.chips.install(sc, stream, 0, 7, 9):
                pass
            sc.frame_set(1)
        addon.debris(src, name="Silent", amount=0)
        path = str(root / (material + ".blend"))
        bpy.ops.wm.save_as_mainfile(filepath=path)
        assert bpy.ops.physika.bake() == {'FINISHED'}
        report = addon.last_report
        assert report["outputs"] == addon.inspect()["outputs"]
        assert report["modules"]["debris"]["count"] > 0
        assert all(o["name"] != "Silent" for o in report["outputs"])
        assert addon.remove("debris", "Silent")
        assert {o["kind"] for o in report["outputs"]} == ({"debris"} if report["gas_skipped"] else {"smoke", "debris"})
        assert report["modules"]["smoke"]["records"] == 1 and not report["resumable"]
        chips, = addon.chips.generated(sc)
        assert chips.name == "Physika " + dict(CONCRETE="Aggregate", WOOD="Splinters", GLASS="Glass")[material]
        assert chips.modifiers["Debris"].node_group
        assert len(chips.data.vertices) == 2 * report["modules"]["debris"]["count"]
        motion = Path(bpy.path.abspath(chips.modifiers[0].filepath)).resolve()
        assert motion.is_file()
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
        if report["gas_skipped"]:
            assert any("Metal or Vulkan GPU" in w for w in report["warnings"])
            assert not list(addon.dust.generated(sc))
        else:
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
                playback, = addon.chips.generated(sc)
                assert Path(bpy.path.abspath(playback.modifiers[0].filepath)).resolve() == motion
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
                output = Mock()
                settings = [smoke_row]
                project = Path(bpy.data.filepath).parent
                output.path = project / "mock-take"
                grid = output.path / "vdb/dust.0"
                grid.mkdir(parents=True)
                copy = shutil.copyfile
                copy(folder / "dust_0000001.vdb", grid / "000000.vdb")
                existing = set(project.glob("physika_dust_*"))
                for length in (0, -1):
                    def short_write(src, path):
                        copy(src, path)
                        with open(path, "r+b") as file:
                            file.truncate(0 if length == 0 else Path(path).stat().st_size - 1)
                    with patch.object(shutil, "copyfile", short_write):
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
                chip_dirs = set(project.glob("physika_debris_*"))
                try:
                    addon.bake_project(sc, Path(path), failed_save)
                    raise AssertionError("Ignored save failure")
                except RuntimeError as exc:
                    assert exc.code == "bake.disk" and exc.report["estimate"]["bytes"] > 0
                assert not sc.rigidbody_world.point_cache.is_baked
                assert set(project.glob("physika_debris_*")) == chip_dirs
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
        if not report["gas_skipped"]:
            assert density(36).activeVoxelCount()
    print("PASS fracture materials, impact and playback", flush=True)


def program_checks(root):
    bpy.ops.wm.read_homefile(use_empty=True)
    sc = bpy.context.scene
    sc.gravity = (0, 0, 0)
    sc.frame_end = 6
    body = rigid_cube()
    anchor = rigid_cube((5, 0, 0), kind='PASSIVE')
    sc.rigidbody_world.point_cache.frame_end = 6
    assert addon.help("force")["ok"]
    addon.force(body, "inputs.k * (bodies.anchor.position - p.position)",
                bodies={"anchor": anchor}, inputs={"k": 2}, name="pull")
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "program.blend"))
    addon.bake()
    sc.frame_set(6)
    assert body.matrix_world.translation.x > .1
    assert addon.remove("force", "pull")
    print("PASS declared force program", flush=True)


def gas_visibility_checks(root):
    from contextlib import contextmanager
    import openvdb

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    bpy.ops.object.quick_smoke()
    scene, domain = bpy.context.scene, bpy.context.object
    other = scene.view_layers.new("Hidden")
    domain.hide_set(True, view_layer=other)
    grid = openvdb.FloatGrid()
    grid.name = "density"
    grid.fill((0, 0, 0), (1, 1, 1), 1)
    path = root / "gas0001.vdb"
    openvdb.write(str(path), grids=[grid])
    gas = addon.manta_import
    shared = bpy.data.scenes.new("Shared")
    shared.collection.objects.link(domain)
    try:
        gas.install_volume(scene, domain, path, 1, 1)
    except ValueError as exc:
        assert "single-user" in str(exc)
    else:
        raise AssertionError("Hid a domain in a second scene")
    assert not domain.hide_viewport and not domain.hide_render
    shared.collection.objects.unlink(domain)
    instance = bpy.data.objects.new("Instance", None)
    shared.collection.objects.link(instance)
    instance.instance_type = 'COLLECTION'
    collection = bpy.data.collections.new("Instanced")
    scene.collection.children.link(collection)
    collection.objects.link(domain)
    domain.modifiers[-1].domain_settings.fluid_group = collection
    gas._check_owner(scene, domain)
    instance.instance_collection = collection
    try:
        gas.install_volume(scene, domain, path, 1, 1)
    except ValueError as exc:
        assert "non-instanced" in str(exc)
    else:
        raise AssertionError("Hid an instanced domain")
    bpy.data.objects.remove(instance, do_unlink=True)
    bpy.data.collections.remove(collection)
    bpy.data.scenes.remove(shared)
    volume = gas.install_volume(scene, domain, path, 1, 1)
    new = scene.view_layers.new("New")
    new.update()
    assert not domain.visible_get(view_layer=new) and volume.visible_get(view_layer=new)
    assert volume.hide_get(view_layer=other)
    domain.hide_viewport = domain.hide_render = False
    domain.hide_set(False)
    key = "_physika_gas_" + volume["physika_domain_hidden"]
    detach = addon.dust.detached

    @contextmanager
    def fail(links):
        with detach(links):
            yield
            raise RuntimeError("abort install")

    with patch.object(addon.dust, "detached", fail):
        try:
            gas.install_volume(scene, domain, path, 1, 1)
        except RuntimeError as exc:
            assert str(exc) == "abort install"
        else:
            raise AssertionError("Expected failed rebake")
    assert list(gas.playback(scene)) == [volume] and volume.hide_get(view_layer=other)
    assert not domain.hide_get() and not domain.hide_render and not domain.hide_viewport
    assert key in bpy.context.view_layer and key not in new
    volume = gas.install_volume(scene, domain, path, 1, 1)
    assert domain.hide_viewport and domain.hide_render
    gas.restore(scene, [(volume, scene.collection)])
    assert not domain.hide_viewport and not domain.hide_render and not domain.hide_get()
    assert domain.hide_get(view_layer=other) and not domain.hide_get(view_layer=new)
    assert all(key not in layer for layer in scene.view_layers)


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
    first.modifiers.new("Render only", "DISPLACE").show_viewport = False
    first.lock_location[1] = True
    sc.frame_set(1)
    first.location.z = 7
    path = root / "rest"
    exporter = import_module(".export", addon.__name__)
    with patch.object(exporter, "sampling_scene", side_effect=AssertionError("Rebuilt static graph")):
        export_scene(sc, path, print)
    original = packed(path)
    assert list(column(path, "rigid.locks", "<u4")) == [2, 33]

    # Evaluating a pending edit on the live graph would fire this handler
    # before the exporter could read the authored pose.
    def move_on_update(scene, graph):
        if scene == sc:
            first.location.z = 18

    bpy.app.handlers.depsgraph_update_post.append(move_on_update)
    try:
        first.location.z = 7
        export_scene(sc, path, print)
        assert packed(path) == original and first.location.z == 7
    finally:
        bpy.app.handlers.depsgraph_update_post.remove(move_on_update)
    sc.frame_set(2)
    export_scene(sc, path, print)
    assert packed(path) == original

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
    export_scene(sc, path, print)
    original = packed(path)
    assert column(path, "rigid.parent", "<u8")[2] == column(path, "id", "<u8")[0]
    bpy.ops.object.light_add()
    light = bpy.context.object.data
    light.keyframe_insert("energy", frame=1)
    result = export_scene(sc, path, print)
    assert packed(path) == original
    assert len(result[3][c]) == 40
    assert result[6][b][2] == a
    assert exporter.physical_memory() > 0
    with patch.object(exporter, "physical_memory", return_value=28 * 40 * 4):
        export_scene(sc, path, print)
    with patch.object(exporter, "physical_memory", return_value=28 * 40 * 4 - 1):
        try:
            export_scene(sc, path, print)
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
        export_scene(sc, path, print)
        assert np.array_equal(column(path, "scale", "<f4", "resize", 2), [0, 1, 1])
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
    export_scene(sc, path, print)
    assert wind["gust"] == 42
    assert column(path, "strength", "<f4", "field", 40)[0] == 40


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
    tracks = export_scene(sc, path, print)[3]
    assert len(tracks[held]) == 9 and tracks[held][0] == tracks[held][-1]
    assert list(samples(path, "field")) == [1]
    assert list(column(path, "index", "<u4", "field", 2)) == [0]

    def compare():
        rows = export_scene(sc, path, print)[3][held]
        data = packed(path)
        # A frame handler requires evaluating the complete scene.
        def observe(*args):
            pass
        bpy.app.handlers.frame_change_post.append(observe)
        try:
            export_scene(sc, path, print)
            assert data == packed(path)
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
    result = export_scene(sc, path, print)
    assert [row[0] for row in result[3][held]][::8] == [1, 9]
    assert set(result[5]) == set(range(2, 10)), result[5]
    host = fields.HostSampler(sc, result[5], result[1])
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
    rows = export_scene(sc, path, print)[3][held]
    assert rows[-1][0] == 18 and held.location == before[0]
    sc.animation_data_clear()
    falling = next(o for o in sc.objects if o.rigid_body and o != held)
    wind.parent = falling
    sc.keyframe_insert('rigidbody_world.enabled', frame=1)
    for frame in (1, 9):
        sc.rigidbody_world.effector_weights.wind = frame / 10
        sc.keyframe_insert('rigidbody_world.effector_weights.wind', frame=frame)
    export_scene(sc, path, print)
    assert list(samples(path, "field")) == list(range(1, 9))
    assert np.isclose(column(path, "weight", "<f4", "field", 9)[0], .9)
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
        export_scene(sc, path, print)
        assert not column(path, "rigid.enabled", "u1", "joint", 4)[0]
        assert np.array_equal(column(path, "gravity", "<f4", "world", 9), [9, 0, -9])
    finally:
        bpy.app.handlers.frame_change_post.remove(change)
    bpy.ops.object.empty_add()
    parent = bpy.context.object
    held.parent = parent
    parent.driver_add('location', 1).driver.expression = 'frame * 2'
    wind.parent = parent
    rows = compare()
    assert rows[-1][1] == 18 and column(path, "index", "<u4", "field", 9)[0] == 0
    # Persistent ownership of a read-only collider adds exactly one scene reference.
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
    export_scene(sc, path, print)
    assert collider.library and collider.users == users + 1
    keys = Reader(path).manifest["slots"]
    export_scene(sc, path, print)
    assert collider.users == users + 1 and Reader(path).manifest["slots"] == keys
    assert list(samples(path, "pose")) == [0, 1, 2]
    saved = str(root / "linked-keys.blend")
    bpy.ops.wm.save_as_mainfile(filepath=saved)
    bpy.ops.wm.open_mainfile(filepath=saved)
    sc = bpy.context.scene
    export_scene(sc, path, print)
    assert Reader(path).manifest["slots"] == keys
    assert sc.objects["Linked collider"].users == users + 1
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
    export_scene(sc, path, lambda _: None)
    assert not column(path, "rigid.active", "u1")[piece_row(path, anchor)]
    assert np.array_equal(column(path, "gravity", "<f4", "world", 13), [0, 0, -8])
    assert Reader(path).manifest["clock"]["spans"][-1]["dt"] == "1/48"
    assert 14 in column(path, "mass", "<f4", "material", 13)
    assert anchor.name not in sc.objects and joint.name not in sc.objects
    assert sum(r["count"] for r in samples(path, "resize").values()) == 4
    assert not column(path, "rigid.enabled", "u1", "joint", 25)[0]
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
    export_scene(sc, path, lambda _: None, [addon.debris(held)])
    assert Reader(path).manifest["intent"][0]["kind"] == "debris"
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
        objects, first, last, *_ = export_scene(sc, path, lambda _: None)
        if f == 1:
            initial = packed(path)
        else:
            assert packed(path) == initial
        assert Reader(path).manifest["rigid"] == dict(
            substeps=2, iterations=3, friction_combine="product", restitution_combine="product")
        assert column(path, "substeps", "<u4", "world", 25)[0] == 20
        assert column(path, "iterations", "<u4", "world", 25)[0] == 21
        assert np.allclose(shape_data(path, tray), [1, .5, .5])
    bpy.ops.wm.save_as_mainfile(filepath=str(root / 'followers.blend'))
    actions = set(bpy.data.actions.keys())
    capture_motion = addon.take.motion
    captured = []

    def capture(*args):
        captured.append(capture_motion(*args))
        return captured[-1]

    with patch.object(addon.take, 'motion', capture):
        assert bpy.ops.physika.bake() == {'FINISHED'}
    for threads in (1, 4):
        replay = root / f"followers-{threads}.vsim"
        subprocess.run([addon.ENGINE, path, replay, '--threads', str(threads)], check=True, timeout=10)
        assert read_poses(sc, objects, first, last, replay).tobytes() == captured[0].tobytes(), threads
    motion = captured[0]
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
        export_scene(sc, root / "incomplete", messages.append)
        assert any("1 incomplete constraints ignored" in m for m in messages)
        assert w.enabled and set(bpy.data.actions.keys()) == actions
        # Reload to discard edits to the hinge settings.
        bpy.ops.wm.open_mainfile(filepath=str(root / (name + ".blend")))
        sc = bpy.context.scene
        w = sc.rigidbody_world
        bodies = [sc.objects[key] for key in sorted(before) if sc.objects[key].rigid_body
                  and sc.objects[key].rigid_body.type == 'ACTIVE']
    if name == "dominoes-1k":
        # Measure embedded cache growth against the same scene with source identities.
        export_scene(sc, root / "identity.vsim", print)
        baseline = root / "identified.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(baseline), copy=True, compress=False)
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
    installed = snapshot(sc)
    if name == "mesh":
        installed.pop(sc[addon.cache.SYNC].name)
        assert "upper floor" in sc.rigidbody_world.collection.all_objects
    assert installed == before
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
            assert saved.stat().st_size < baseline.stat().st_size + ref.nbytes + 500_000
        assert not (root / ("blendcache_" + saved.stem)).exists()
        bpy.ops.wm.open_mainfile(filepath=str(saved))
        sc = bpy.context.scene
        point = sc.rigidbody_world.point_cache
        assert sc.rigidbody_world.enabled and point.is_baked and not point.use_disk_cache
        if name == "mesh":
            assert "upper floor" in sc.rigidbody_world.collection.all_objects
            sc.frame_set(first)
            sc.frame_set(first + 1)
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
    if name == "mesh":
        assert "upper floor" in sc.rigidbody_world.collection.all_objects
        assert sc.objects["upper floor"].rigid_body.mesh_source == 'DEFORM'
        assert addon.cache.SYNC not in sc
    print("PASS", name, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(generator.parent))
    from check_engine import compare_resume, engine_checks

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shared = os.environ.get("PHYSIKA_TEST_SCENES")
        scenes = Path(shared) if shared else root / "scenes"
        cases = ["dominoes-1k", "glued-1k", "bridge-500", "wall-2k", "pile-10k"]
        if not shared:
            subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1",
                            "--python", generator, "--", scenes, *cases], check=True)
        if os.name == "posix":
            addon.ENGINE.chmod(0o644)
        cloth_stress_checks(root)
        cloth_modifier_checks(root)
        panel_checks()
        intent_checks(root)
        fracture_surface_checks()
        impact_checks(root)
        fracture_checks(root)
        explosion_checks(root)
        fluted_drum(root)
        fracture_geometry_checks()
        if os.name == "posix":  # Bake also restores execute permission independently.
            addon.ENGINE.chmod(0o644)
        follower_checks(root)
        follower_reopen(root)
        hierarchy_checks(root)
        sampling_checks(root)
        animated_settings_checks(root)
        program_checks(root)
        gas_visibility_checks(root)
        field_checks(root)
        scene_checks(root)
        if not shared:  # The Unix suite runs this once in its own installed profile.
            engine_checks(root)
        format_check(root)
        library_checks(root)
        concave_checks(root)
        surface_checks(root)
        feature_checks(root)
        for case in ["mesh", *cases]:
            check(case, root)
