# SPDX-License-Identifier: GPL-3.0-or-later
"""Translate Blender Cloth to a prescribed-boundary cloth solve."""
from math import frexp, hypot, sqrt
from pathlib import Path
import os
from uuid import uuid4

import bpy
import numpy as np
from mathutils import Vector

from . import fabric, fields as effectors, manta_import as translation
from .export import before_modifier


def playback(scene):
    return (o for o in scene.objects if o.type == 'MESH' and "physika_liquid" not in o and "physika_domain" in o
            and "physika_domain_hidden" in o and "physika_domain_hide_render" in o)


def retire(links):
    for obj in {obj for obj, _ in links}:
        if not obj.users:
            bpy.data.objects.remove(obj)


_TARGET = {
    "mass": "uniform mass per vertex",
    "air_damping": "isotropic velocity drag on the sheet fall timescale",
    "quality": "minimum swept intervals per frame",
    "collision_quality": "swept triangle tests",
    "time_scale": "seconds per cache frame",
    "vertex_group_mass": "animated evaluated goals, unit weight fixed",
    "pin_stiffness": "partial goal spring",
    "distance_min": "object contact gap plus collider outer thickness",
    "self_distance_min": "minimum surface separation",
    "friction": "Coulomb coefficient × 0.1",
    "self_friction": "self contact coefficient × 0.1",
    "uniform_pressure_force": "uniform offset in ambient pressure units",
    "use_sewing_springs": "ramp loose edges to zero rest length",
    "sewing_force_max": "force limit per sewing spring in N, zero for unlimited",
    "use_collision": "include Blender Collision surfaces",
    "use_self_collision": "enable same-sheet contact",
    "collection": "filter scene objects",
    "bending_model": "rest hinge curvature",
    "vertex_group_bending": "hinge rigidity multiplier",
    "use_pressure": "one chamber per closed connected shell",
    "use_pressure_volume": "override each shell's rest volume",
    "target_volume": "equilibrium volume in cubic metres, zero disables feedback",
    "pressure_factor": "ambient pressure in kPa",
    "fluid_density": "signed hydrostatic density in kg/L",
    "gravity": "weighted scene acceleration",
}


def collision_index(obj):
    if not obj.collision or not obj.collision.use:
        return None
    return next((i for i, m in enumerate(obj.modifiers)
                 if m.type == 'COLLISION' and m.show_viewport), None)


def inspect(context, obj, mod):
    tr = translation.Translation(context.evaluated_depsgraph_get())
    s, c, cache = mod.settings, mod.collision_settings, mod.point_cache
    weights = s.effector_weights
    for section, settings in (("cloth", s), ("collision", c), ("weights", weights), ("cache", cache)):
        for prop in settings.bl_rna.properties:
            if prop.is_readonly:
                continue
            key = prop.identifier
            tr.read(obj, settings, key)
            target = _TARGET.get(key, "inactive or Blender default")
            if section == "cache":
                target = "PC2 sample range" if key in ("frame_start", "frame_end") else "independent PC2 storage"
            elif "stiffness" in key and not key.startswith(("internal", "pin")):
                target = ("hinge rigidity" if "bending" in key else
                          "paired quad diagonals" if "shear" in key else "structural edge stiffness")
            elif "shrink" in key:
                target = "edge rest length"
            elif key.endswith("_damping") and key != "air_damping":
                target = "mean relative velocity diffusion"
            elif section == "weights":
                target = "effector filter or multiplier"
            tr.properties[-1].update(section=section, target=target)

    def reject(key, remedy):
        tr.block(obj, key, remedy)

    try:
        translation._check_owner(context.scene, obj, "cloth object")
    except ValueError as exc:
        reject("object", str(exc))
    if not obj.is_editable or obj.mode != 'OBJECT':
        reject("object", "Use a local Object Mode mesh in one scene.")
    if obj.name not in context.view_layer.objects:
        reject("object", "Include the cloth in the active view layer.")
    if obj.data.shape_keys or obj.rigid_body or obj.modifiers.get("Physika Cloth"):
        reject("object", "Remove cloth shape keys, rigid body or conflicting Physika Cloth cache.")
    if sum(m.type == 'CLOTH' for m in obj.modifiers) != 1:
        reject("modifiers", "Use one Cloth modifier.")
    for m in obj.modifiers:
        if m == mod:
            break
        if m.type not in {'ARMATURE', 'HOOK', 'LATTICE', 'SIMPLE_DEFORM', 'CAST', 'DISPLACE'}:
            reject(m.name, "Apply upstream modifiers except fixed-topology deformers.")
    for settings, keys in (
        (s, "use_internal_springs use_dynamic_mesh rest_shape_key vertex_group_pressure"),
        (c, "impulse_clamp self_impulse_clamp vertex_group_self_collisions vertex_group_object_collisions damping"),
        (cache, "use_external"),
    ):
        for key in keys.split():
            if getattr(settings, key):
                reject(key, f"Clear {key} before baking.")
    for key in ("goal_min", "goal_max", "goal_default", "goal_friction", "internal_friction",
                "collider_friction", "density_target", "density_strength", "voxel_cell_size"):
        if s.is_property_set(key) and getattr(s, key) != s.bl_rna.properties[key].default:
            reject(key, f"Reset {key} to its default.")
    if s.bending_model != 'ANGULAR':
        reject("bending_model", "Use angular bending.")
    if cache.frame_step != 1 or cache.frame_end <= cache.frame_start:
        reject("frame_step", "Use at least two consecutive cache frames with step 1.")
    for key in ("vertex_group_mass", "vertex_group_structural_stiffness", "vertex_group_shear_stiffness",
                "vertex_group_bending", "vertex_group_shrink"):
        name = getattr(s, key)
        if name and name not in obj.vertex_groups:
            reject(key, f"Restore vertex group {name}.")
    for key in ("mass", "time_scale", "bending_stiffness", "tension_stiffness",
                "compression_stiffness", "shear_stiffness"):
        if getattr(s, key) <= 0:
            reject(key, "Use positive mass, speed and stiffness.")
    colliders, fields = [], []
    for other in context.scene.objects:
        if other == obj:
            continue
        candidate = (c.use_collision and other.collision and
                     (not c.collection or other.name in c.collection.all_objects) and
                     any(m.type == 'COLLISION' for m in other.modifiers))
        if candidate:
            # Include disabled candidates so the check is independent of the
            # frame where the operator was invoked.
            tr.properties.append(dict(object=other.name, section="membership", property="active_collision_index",
                                      value=collision_index(other), target="active Collision stack position"))
            tr.read(other, other.collision, "use")
            tr.properties[-1].update(section="membership", target="contact enabled")
            for modifier in other.modifiers:
                if modifier.type == 'COLLISION':
                    tr.read(other, modifier, "show_viewport")
                    tr.properties[-1].update(section="membership", modifier=modifier.name,
                                             target="contact enabled")
        if candidate and collision_index(other) is not None:
            first = len(tr.properties)
            tr.read(other, other.collision, "thickness_outer cloth_friction use_culling use_normal")
            for prop in tr.properties[first:]:
                prop.update(section="collider", target="prescribed triangle contact")
            if other.name not in context.view_layer.objects:
                tr.block(other, "collision", "Include the collider in the active view layer.")
            elif other.type != 'MESH' or other.collision.use_normal:
                tr.block(other, "collision", "Use a mesh collider without normal override.")
            elif any(m.type == 'CLOTH' for m in other.modifiers):
                tr.block(other, "collision", "Bake interacting cloth together with v.cloth().")
            else:
                colliders.append(other)
        field = other.field
        if not field or field.type == 'NONE' or (weights.collection and other.name not in weights.collection.all_objects):
            continue
        names = {'GUIDE': 'curve_guide', 'MAGNET': 'magnetic', 'LENNARDJ': 'lennardjones', 'FLUID_FLOW': 'smokeflow'}
        factor = weights.all * getattr(weights, names.get(field.type, field.type.lower()), 1.)
        if not factor:
            continue
        first = len(tr.properties)
        tr.read(other, field, "type strength shape noise falloff_power use_max_distance use_min_distance "
                "distance_min distance_max z_direction use_absorption apply_to_location falloff_type "
                "flow harmonic_damping size seed use_gravity_falloff use_global_coords radial_min "
                "radial_max use_radial_min use_radial_max radial_falloff")
        for prop in tr.properties[first:]:
            prop.update(section="field", target="face-relative wind pressure" if field.type == 'WIND' else "shared force evaluator")
        if not field.apply_to_location:
            continue
        if other.name not in context.view_layer.objects or field.use_absorption:
            tr.block(other, "type", "Include the effector in the view layer and turn off absorption.")
        elif field.type == 'WIND':
            if (field.noise or field.falloff_power or field.z_direction != 'BOTH' or
                    field.use_max_distance or field.use_min_distance or field.falloff_type != 'SPHERE'):
                tr.block(other, "type", "Use uniform Wind with zero falloff and noise.")
            else:
                fields.append((other, factor))
        elif (field.type in {'FORCE', 'VORTEX', 'MAGNET', 'HARMONIC', 'DRAG', 'TURBULENCE'}
              and field.shape in {'POINT', 'LINE', 'PLANE'}):
            fields.append((other, factor))
        else:
            tr.block(other, "type", "Use point, line or plane force fields without textures or guides.")
    # RNA accepts non-finite floats. Keep the rejected value readable in
    # strict JSON so the user gets the offending property and its remedy.
    for prop in tr.properties:
        value = prop["value"]
        if isinstance(value, float) and not np.isfinite(value):
            prop["value"] = str(value)
            tr.block(context.scene.objects[prop["object"]], prop["property"],
                     f"Set {prop['property']} to a finite value.")
    report = dict(object=obj.name, frame=cache.frame_start, end=cache.frame_end,
                  properties=tr.properties, blockers=tr.blockers, warnings=[],
                  colliders=[o.name for o in colliders], fields=[o.name for o, _ in fields])
    return report, colliders, fields


def nodes(obj, s):
    groups = {g.index: g.name for g in obj.vertex_groups}
    for v in obj.data.vertices:
        weights = {groups[g.group]: g.weight for g in v.groups if g.group in groups}

        def value(key, group):
            base = getattr(s, key)
            return base + (getattr(s, key + "_max") - base) * weights.get(group, 0.)

        pin = weights.get(s.vertex_group_mass, 0.)
        goal = 0. if pin == 1 else 1000 * s.pin_stiffness * pin**4 / (1 - pin)
        shrink = s.shrink_min + (s.shrink_max - s.shrink_min) * weights.get(s.vertex_group_shrink, 0.)
        stretch = (value("tension_stiffness", s.vertex_group_structural_stiffness)
                   + value("compression_stiffness", s.vertex_group_structural_stiffness)) / 30
        shear = value("shear_stiffness", s.vertex_group_shear_stiffness)
        bend = value("bending_stiffness", s.vertex_group_bending)
        if min(1 - shrink, stretch, bend, shear) <= 0:
            raise ValueError("Keep mapped stiffness and rest lengths positive.")
        # Saturating fit to DC30. Keep weak bends compliant and preserve
        # the continuous slider and painted values between fabrics.
        bend = bend**1.7 / (1 + bend**1.7)
        yield int(pin == 1), goal, 1 - shrink, stretch, bend, shear


class FieldWriter:
    """Inline the shared field sampler's permutation asset in the text stream."""
    entries = ()

    def __init__(self, frame):
        # No additional tick is added by the cloth stream. Request the absolute seed.
        self.first = frame
        self.payload = b""

    def asset(self, data):
        self.payload = data
        return "00" * 16


def write_collider_faces(emit, base, triangles):
    # Blender can emit the same generated surface in different polygon
    # orders. Face IDs break ties between equal BVH centres. Keep winding
    # and tessellation intact but assign IDs in vertex-index order.
    for tri in sorted(triangles):
        emit(*(base + j for j in tri))


def write_faces(emit, polygons, triangles, params):
    # Preserve Blender's collision tessellation. A quad has two shear
    # springs, regardless of which diagonal Blender draws.
    start = 0
    for poly in polygons:
        stop = start + poly.loop_total - 2
        if poly.loop_total == 4:
            first, second = triangles[start:stop]
            i = next(i for i, v in enumerate(first) if v not in second)
            a, b, c = first[i-1], first[i], first[(i+1) % 3]
            d = next(v for v in second if v not in first)
            shear = sum(params[v][-1] for v in (a, b, c, d)) / 4
            # One kN/m per shear unit on a square cell.
            emit("Q", a, b, c, d, .001 / shear)
        else:
            for tri in triangles[start:stop]:
                emit(*tri)
        start = stop


def write_field(emit, graph, source, weights, frame):
    writer = FieldWriter(frame)
    row = effectors.field_sample(graph, (source, source, None, None), writer, weights, {}, (frame, 0), {})
    _, kind, shape, falloff, side, inverse, global_coords, _, seed, origin, axis, distance, radial, _, *values = row
    emit(effectors.KINDS[kind], effectors.SHAPES[shape], effectors.FALLOFF[falloff],
         side, int(inverse), int(global_coords), seed, *origin, *axis, *distance, *radial, *values,
         *writer.payload)


def write(context, probe, mod, colliders, fields, stream, report, copies):
    scene = context.scene
    s, c = mod.settings, mod.collision_settings
    frames = range(report["frame"], report["end"] + 1)
    params = list(nodes(probe, s))
    targets = [i for i, node in enumerate(params) if node[0] or node[1]]
    # Settings baked into the rest constraints cannot vary with the frame.
    settings = {"cloth": s, "collision": c, "weights": s.effector_weights}
    fixed = []
    membership = {}
    for prop in report["properties"]:
        section, key = prop["section"], prop["property"]
        if section == "collider":
            fixed.append((scene.objects[prop["object"]], "collision", prop))
        elif section == "membership" and key == "active_collision_index":
            source = scene.objects[prop["object"]]
            membership[source] = prop["value"]
        elif section == "field":
            source = scene.objects[prop["object"]]
            if key in {"type", "shape", "use_absorption", "apply_to_location"} or (
                    source.field.type == 'WIND' and key != "strength"):
                fixed.append((source, "field", prop))
        elif section in settings:
            fixed.append((settings[section], None, prop))
    seams = [tuple(e.vertices) for e in probe.data.edges if e.is_loose] if s.use_sewing_springs else []
    surfaces = [probe]
    for body in colliders:
        index = collision_index(body)
        if index + 1 == len(body.modifiers):
            surfaces.append(body)
        else:
            surfaces.append(before_modifier(body, index, scene, copies))
    analytic = [source for source, _ in fields if source.field.type != 'WIND']
    winds = [(source, factor) for source, factor in fields if source.field.type == 'WIND']
    transforms = []
    topology = []
    sizes = []

    def emit(*values):
        print(*values, file=stream)

    for frame in frames:
        scene.frame_set(frame)
        graph = context.evaluated_depsgraph_get()
        for source, index in membership.items():
            if collision_index(source.evaluated_get(graph)) != index:
                message = f"Keep Collision use and show_viewport membership fixed through frame {frame}."
                report["blockers"].append(dict(object=source.name, property="active_collision_index", remedy=message))
                raise ValueError(message)
        for source, section, prop in fixed:
            settings_block = getattr(source.evaluated_get(graph), section) if section else source
            key = prop["property"]
            if translation._value(getattr(settings_block, key)) != prop["value"]:
                report["blockers"].append(dict(object=prop["object"], property=key,
                                               remedy=f"Keep {key} constant through frame {frame}."))
                raise ValueError(report["blockers"][-1]["remedy"])
        evaluated = [o.evaluated_get(graph) for o in surfaces]
        # Translate before applying the matrix to float mesh coordinates.
        # Keep the same frame for animated targets, colliders and PC2 so a
        # large object location never has to round-trip through a vertex.
        if frame == frames.start:
            # Split off only the high bits of the location. A binary cell
            # covering the object keeps the residual near the mesh scale
            # without subtracting a fractional offset from nearby geometry.
            cell = 2.0 ** frexp(evaluated[0].dimensions.length)[1]
            # Remove only translation common to the cloth and its colliders.
            # A distant cloth must not move a near-origin prop out of range.
            axes = zip(*(ob.matrix_world.translation for ob in evaluated))
            anchor = Vector([round((max(0, min(a)) + min(0, max(a))) / cell) * cell for a in axes])
        positions = []
        for i, ob in enumerate(evaluated):
            mesh = ob.data
            # Compare the entire ordered polygon stream, including face boundaries.
            # Bulk RNA reads avoid rebuilding a Python tuple per polygon per frame.
            starts = np.empty(len(mesh.polygons), dtype=np.int32)
            corners = np.empty(len(mesh.loops), dtype=np.int32)
            mesh.polygons.foreach_get("loop_start", starts)
            mesh.loops.foreach_get("vertex_index", corners)
            count = len(mesh.vertices)
            if frame == frames.start:
                topology.append((starts, corners))
                sizes.append(count)
                if not len(starts) or len(np.unique(corners)) != count:
                    raise ValueError(f"{ob.name} needs faces with no isolated points.")
            if (count != sizes[i] or not np.array_equal(starts, topology[i][0])
                    or not np.array_equal(corners, topology[i][1]) or (not i and count != len(params))):
                raise ValueError(f"{ob.name} changed topology at frame {frame}.")
            # Only prescribed coordinates are read after the initial rest pose.
            matrix = ob.matrix_world.copy()
            matrix.translation -= anchor
            if not i:
                try:
                    transforms.append(matrix.inverted())
                except ValueError as exc:
                    raise ValueError(f"Use nonzero scale on the cloth and its parents at frame {frame}.") from exc
            indices = targets if not i and frame != frames.start else range(count)
            vertices = mesh.vertices
            positions.append([matrix @ vertices[j].co for j in indices])
        g = scene.gravity * s.effector_weights.gravity if scene.use_gravity else Vector()
        wind = Vector()
        for source, factor in winds:
            ob = source.evaluated_get(graph)
            force = ob.matrix_world.to_quaternion() @ Vector((0, 0, ob.field.strength * factor))
            wind += force
        wind = wind.normalized() * sqrt(wind.length / .61)
        if frame == frames.start:
            triangles = [[tuple(t.vertices) for t in ob.data.loop_triangles] for ob in evaluated]
            p = positions[0]
            area = sum((p[b]-p[a]).cross(p[d]-p[a]).length / 2 for a,b,d in triangles[0])
            if area <= 0:
                raise ValueError("Remove degenerate cloth faces.")
            density = s.mass * len(p) / area
            # Advisory only. Preserve the authored vertex mass even for non-fabric sheets.
            if not .01 <= density <= 2:
                report["warnings"].append(
                    f"{report['object']} weighs {density:.4g} kg/m². Blender Cloth Mass is per vertex. "
                    f"For fabric, set Mass to target kg/m² × {area:.6g} m² / {len(p)} vertices "
                    f"(e.g. {.15 * area / len(p):.6g} kg for a 0.15 kg/m² flag)."
                )
            # Native free fall advances g/1000 per frame squared regardless
            # of render FPS. Normalize air damping by the gravitational
            # time over one sheet length, independent of the vertex count.
            fps = sqrt(1000) / s.time_scale
            drag = sqrt(9.81 / sqrt(area)) * s.air_damping
            if fps < 1:
                raise ValueError("Reduce cloth time scale.")
            damping = s.tension_damping+s.compression_damping+s.shear_damping+s.bending_damping
            diffusion = 150 * (damping / 15.5)**.25
            report["intent"] = dict(density=density, wind=list(wind), acceleration=list(g),
                                    fps=fps, drag=drag, diffusion=diffusion, quality=s.quality)
            emit(0, 0, len(surfaces), sum(sizes), len(seams), len(analytic),
                 sum(map(len, triangles)), len(frames), 0, fps, s.quality)
            if analytic:
                # Analytic fields (including global noise) use world space.
                emit("O", *anchor)
            # Membrane compliance (m/N) and reciprocal plate rigidity (1/N m).
            # Fit in Blender mass units. Limit both plate rigidity and
            # rigidity per areal mass so light fabrics remain flexible.
            stretch, bend = 4e-7, hypot(1, 45 / density) / 80
            # Keep one row per material for mapped-scene readers. Blender
            # advances gravity at 1/1000 in frame units. Our clock is in
            # seconds, with pressures in Pa and density in kg/m³.
            chamber = ()
            if s.use_pressure:
                chamber = ("P", s.target_volume if s.use_pressure_volume else -1,
                           1000 * s.pressure_factor, 1000 * s.fluid_density)
            emit(sizes[0], density, stretch, bend, c.friction/10, max(c.distance_min, 1e-6),
                 c.self_distance_min if c.use_self_collision else 0, c.self_friction/10, int(bool(winds)),
                 s.uniform_pressure_force if s.use_pressure else 0, *g, diffusion, 0, drag, *chamber)
            for size, body in zip(sizes[1:], colliders):
                col = body.collision
                emit(size, 1, 1, 1, (col.cloth_friction+c.friction)/20, max(col.thickness_outer, 1e-6), *([0]*8), int(col.use_culling), 0)
            for point, node in zip(p, params):
                emit(*point, 0, 0, 0, *node[:-1])
            for points in positions[1:]:
                for point in points:
                    emit(*point, 0, 0, 0, 1, 0, 1, 1, 1)
            base = 0
            for size, tris in zip(sizes, triangles):
                if base == 0:
                    write_faces(emit, evaluated[0].data.polygons, tris, params)
                else:
                    write_collider_faces(emit, base, tris)
                base += size
            cap = ("S", s.sewing_force_max) if s.sewing_force_max else ()
            for seam in seams:
                emit(*cap, *seam)
        else:
            emit(*wind, *g, *([0]*6*len(colliders)))
            for source in analytic:
                write_field(emit, graph, source, s.effector_weights, frame)
            for point in positions[0]:
                emit(*point)
            for points in positions[1:]:
                for point in points:
                    emit(*point)
    return transforms, sum(sizes)


def bake_modifier(context, obj, engine, destination=None):
    if not bpy.data.filepath or not obj or obj.type != 'MESH':
        raise ValueError("Save the blend and select a mesh with Cloth.")
    mod = next((m for m in obj.modifiers if m.type == 'CLOTH'), None)
    if not mod:
        raise ValueError("Select a mesh with Cloth.")
    scene = context.scene
    folder = Path(destination or bpy.data.filepath).parent / ("physika_cloth_" + uuid4().hex)
    folder.mkdir()
    path = folder / "translation.json"
    report, bodies, fields = inspect(context, obj, mod)
    translation.write_report(report, path)
    if report["blockers"]:
        raise ValueError(f'{report["blockers"][0]["remedy"]} See {path}')
    src = folder / "input"
    saved = scene.frame_current, scene.frame_subframe
    copies = []
    hidden = obj.hide_viewport
    try:
        # Sampling the upstream copy must not also simulate Blender Cloth.
        obj.hide_viewport = True
        probe = before_modifier(obj, obj.modifiers.find(mod.name), scene, copies)
        probe.hide_viewport = False
        try:
            with src.open("w") as stream:
                transforms, stride = write(context, probe, mod, bodies, fields, stream, report, copies)
        except (ValueError, ZeroDivisionError) as exc:
            if not report["blockers"]:
                report["blockers"].append(dict(object=obj.name, property="geometry", remedy=str(exc)))
            src.unlink(missing_ok=True)
            raise ValueError(f"{exc} See {path}") from exc
    finally:
        for duplicate in copies:
            bpy.data.objects.remove(duplicate, do_unlink=True)
        scene.frame_set(saved[0], subframe=saved[1])
        obj.hide_viewport = hidden
        translation.write_report(report, path)
    if not os.access(engine, os.X_OK):
        engine.chmod(engine.stat().st_mode | 0o100)
    cache = folder / "cloth.pc2"
    try:
        with fabric.solve(engine, src, len(transforms)) as raw:
            output = obj.copy()
            try:
                # Object.copy also copies the source frame's playback identity.
                for key in ("physika_liquid", "physika_first", "physika_water_source",
                            "physika_hidden", "physika_view_hidden"):
                    if key in output:
                        del output[key]
                while output.modifiers.get(mod.name):
                    output.modifiers.remove(output.modifiers[0])
                fabric.attach(output, report["frame"], transforms, raw, cache, stride=stride)
                translation.install_playback(scene, obj, output, playback, retire)
            except BaseException:
                bpy.data.objects.remove(output, do_unlink=True)
                raise
    finally:
        src.unlink(missing_ok=True)
    return dict(ok=True, cache=str(cache), translation=str(path), object=output.name, frames=len(transforms))
