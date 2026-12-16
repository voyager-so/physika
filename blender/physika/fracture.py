# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare native rigid bodies and Fixed bonds from a closed mesh."""
import math
import subprocess
import tempfile

import bpy
from mathutils import Vector
from mathutils.geometry import barycentric_transform

from .schema import FRACTURE as MATERIALS, DEFAULT, CUT, Error, public

BREAK_REFERENCE_HZ = 240


def cut(engine, source, style, count, seed):
    mesh = source.data
    mesh.calc_loop_triangles()
    if len(mesh.vertices) < 4 or len(mesh.loop_triangles) < 4:
        raise ValueError(f"{source.name}: fracture needs a closed mesh with volume")
    transform = source.matrix_world.to_3x3()
    rotation = source.matrix_world.to_quaternion()
    local = rotation.inverted().to_matrix() @ transform
    if local.determinant() <= 0:
        raise ValueError("Apply negative scale and check face normals before fracturing")
    positions = [local @ v.co for v in mesh.vertices]
    pieces, bonds = {}, []
    # Spool the interchange so dense meshes do not also live in memory
    # as complete input and output strings alongside the parsed geometry.
    with tempfile.TemporaryFile("w+t") as request, tempfile.TemporaryFile("w+t") as response:
        print(style, count, seed, len(positions), len(mesh.loop_triangles), file=request)
        for p in positions:
            print(*p, file=request)
        for tri in mesh.loop_triangles:
            print(*tri.vertices, file=request)
        request.seek(0)
        result = subprocess.run([engine, "--fracture"], stdin=request, stdout=response,
                                stderr=subprocess.PIPE, text=True)
        if result.returncode:
            raise ValueError(result.stderr.strip() or "Fracture engine failed")
        response.seek(0)
        for line in response:
            tag, idx, *values = line.split()
            if tag == "bond":
                bonds.append((int(idx), int(values[0]), float(values[1])))
                continue
            volume, n = float(values[0]), int(values[1])
            coords = iter(map(float, values[2:2+3*n]))
            vertices = [Vector(v) for v in zip(coords, coords, coords)]
            indices = iter(map(int, values[2+3*n:]))
            faces = list(zip(indices, indices, indices, indices))
            center = sum(vertices, Vector()) / n
            pieces[int(idx)] = volume, center, [v-center for v in vertices], faces
    if len(pieces) < 2 or not bonds or any(a not in pieces or b not in pieces for a, b, _ in bonds):
        raise ValueError("No connected fracture cells. Try a different seed or more sites")
    return rotation, pieces, bonds, positions


def surface(src, mesh, center, faces, positions):
    # Manifold keeps the original triangle ID, including across UV seams.
    for slot in src.material_slots:
        mesh.materials.append(slot.material)
    layers = [(uv, mesh.uv_layers.new(name=uv.name, do_init=False)) for uv in src.data.uv_layers]
    for polygon, (index, *_) in zip(mesh.polygons, faces):
        if index < 0:
            polygon.material_index = src.active_material_index
            continue
        tri = src.data.loop_triangles[index]
        polygon.material_index = tri.material_index
        polygon.use_smooth = tri.use_smooth
        for original, target in layers:
            xyz = [positions[i] for i in tri.vertices]
            uv = [original.data[i].uv.to_3d() for i in tri.loops]
            for loop, vertex in zip(polygon.loop_indices, polygon.vertices):
                point = mesh.vertices[vertex].co + center
                target.data[loop].uv = barycentric_transform(point, *xyz, *uv).xy
    for original, target in layers:
        if original.active_render:
            target.active_render = True
    if layers:
        mesh.uv_layers.active_index = src.data.uv_layers.active_index


class PHYSIKA_OT_fracture(bpy.types.Operator):
    bl_idname = "physika.fracture"
    bl_label = "Fracture Active Mesh"
    bl_description = "Cut a closed mesh into glued rigid bodies, then use Bake to simulate impacts"
    bl_options = {'REGISTER', 'UNDO'}

    material: bpy.props.EnumProperty(name="Material", items=[
        ('concrete', "Concrete", "Irregular three-dimensional cells"),
        ('wood', "Wood", "Long splinters along the longest local dimension"),
        ('glass', "Glass", "Through-thickness cracks concentrated at the pane centre")])
    count: bpy.props.IntProperty(name="Sites", **CUT["count"])
    strength: bpy.props.FloatProperty(name="Strength multiplier", **CUT["strength"])
    seed: bpy.props.IntProperty(name="Seed", **CUT["seed"])

    @classmethod
    def poll(cls, context):
        from . import PHYSIKA_OT_bake
        obj = context.active_object
        return (obj and obj.type == 'MESH' and obj.is_editable and PHYSIKA_OT_bake.poll(context))

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        try:
            result = fracture(material=self.material, count=self.count, seed=self.seed, strength=self.strength)
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Created {result['pieces']} pieces and {result['bonds']} bonds. Bake to simulate")
        return {'FINISHED'}


@public("fracture", "Use a closed editable mesh in Object Mode and check fracture parameters.")
def fracture(obj=None, *, material=DEFAULT, count=CUT["count"]["default"], seed=CUT["seed"]["default"],
             strength=CUT["strength"]["default"]):
    context = bpy.context
    from . import executable, _check_scene, shared_collections
    src = obj if obj is not None else context.active_object
    _check_scene(context.scene)
    if (not isinstance(src, bpy.types.Object) or src.type != 'MESH' or not src.is_editable
            or context.view_layer.objects.get(src.name) != src):
        raise ValueError("Pass an editable mesh object in the active view layer, e.g. bpy.context.object")
    if not isinstance(material, str) or material not in MATERIALS:
        raise Error("fracture", "unsupported", f"Unknown material {material!r}.",
                    "Choose from " + ", ".join(MATERIALS), path="material")
    if type(count) is not int or not CUT["count"]["min"] <= count <= CUT["count"]["max"]:
        raise ValueError("Fracture count must be an integer from 2 to 50000")
    try:
        value = None if isinstance(strength, (bool, str, bytes)) else float(strength)
        if value is not None and strength < 0:  # before rounding: a tiny negative becomes -0.0
            value = None
    except (TypeError, ValueError, ArithmeticError):  # ArithmeticError: overflow, Decimal NaN
        value = None
    if value is None or not (value >= 0 and math.isfinite(value)):
        raise ValueError("Fracture strength must be a finite nonnegative number")
    strength = value
    if type(seed) is not int or not CUT["seed"]["min"] <= seed <= CUT["seed"]["max"]:
        raise ValueError("Fracture seed must be an integer from 0 to 2147483647")
    context.view_layer.update()
    scene = context.scene
    world = scene.rigidbody_world
    if (src.parent or src.children or src.constraints or src.animation_data or src.data.shape_keys
            or len(src.users_scene) != 1 or any(m.type != 'COLLISION' for m in src.modifiers)
            or (src.rigid_body and (src.rigid_body.kinematic or not src.rigid_body.enabled
                                   or src.rigid_body.type != 'ACTIVE'))
            or (world and world.constraints and any(
                o.rigid_body_constraint and src in (o.rigid_body_constraint.object1, o.rigid_body_constraint.object2)
                for o in world.constraints.all_objects))):
        raise ValueError("Use an unanimated, standalone mesh. Apply modifiers and remove joints first")
    # Fragments are linked only to this scene, while hiding the source affects every instance.
    _, shared = shared_collections(scene)
    if any(collection in shared for collection in src.users_collection):
        raise ValueError(f"{src.name}: move the mesh out of collections that instances, particles, modifiers "
                         "or node groups use before fracturing")
    # Blender can refuse to remove a disabled source even when its ID is editable.
    if src.rigid_body:
        with context.temp_override(active_object=src, object=src):
            if not bpy.ops.rigidbody.object_remove.poll():
                raise ValueError(f"{src.name}: enable the object in the viewport so Blender can remove its rigid body")
    from .records import source, KEY, PARENT
    rotation, pieces, bonds, positions = cut(executable(), src, material.upper(), count, seed)

    density, stress = MATERIALS[material]
    if src.rigid_body:
        density = src.rigid_body.mass / sum(p[0] for p in pieces.values())
    mass = bpy.types.RigidBodyObject.bl_rna.properties["mass"]
    # Match the body mass range in engine/core/read_scene.cpp as well as RNA.
    low, high = max(mass.hard_min, 1e-12), min(mass.hard_max, 1e9)
    for piece in pieces.values():
        kg = piece[0] * density
        if not low <= kg <= high:
            if src.rigid_body:
                action = "Increase" if kg < low else "Reduce"
                fix = (f"{action} the source rigid body mass ({src.rigid_body.mass:g} kg) or remove "
                       f"the rigid body before fracture to use {material} density ({MATERIALS[material][0]:g} kg/m³).")
            else:
                fix = ("Reduce count or enlarge the mesh." if kg < low else
                       "Increase count or shrink the mesh.")
            raise Error("fracture", "mass", f"{src.name}: Fragment mass {kg:g} kg outside "
                        f"{low:g} to {high:g} kg. {fix}", fix)
    threshold = bpy.types.RigidBodyConstraint.bl_rna.properties["breaking_threshold"]
    if any(not strength * stress * area / BREAK_REFERENCE_HZ <= threshold.hard_max for *_, area in bonds):
        raise ValueError("Bond strength outside Blender's range. Lower the fracture strength")
    origin = src.matrix_world.translation.copy()
    src["physika_fracture_material"] = material
    source(src)
    objects = {}
    template = link = None
    layer = context.view_layer
    collection = bpy.data.collections.new(src.name + " fragments")
    scene.collection.children.link(collection)
    for index, (volume, center, vertices, faces) in pieces.items():
        mesh = bpy.data.meshes.new(src.name + " shard")
        mesh.from_pydata(vertices, [], [face[1:] for face in faces])
        surface(src, mesh, center, faces, positions)
        obj = template.copy() if template else bpy.data.objects.new(mesh.name, mesh)
        obj.data = mesh
        if template:
            del obj[KEY]  # Template copies are always new sources.
        source(obj)
        obj[PARENT] = src
        obj["physika_fracture_material"] = material
        collection.objects.link(obj)
        if template is None:
            layer.objects.active = template = obj
            bpy.ops.rigidbody.object_add()
        obj.location = origin + rotation @ center
        obj.rotation_mode = 'QUATERNION'
        obj.rotation_quaternion = rotation
        rb = obj.rigid_body
        rb.collision_shape = 'CONVEX_HULL'
        rb.use_margin = False
        rb.mass = density * volume
        if src.rigid_body:
            for prop in ("friction", "restitution", "collision_collections", "linear_damping",
                         "angular_damping", "use_deactivation", "use_start_deactivated",
                         "deactivate_linear_velocity", "deactivate_angular_velocity"):
                setattr(rb, prop, getattr(src.rigid_body, prop))
        objects[index] = obj
    for a, b, area in bonds:
        obj = link.copy() if link else bpy.data.objects.new(src.name + " bond", None)
        collection.objects.link(obj)
        if link is None:
            layer.objects.active = link = obj
            bpy.ops.rigidbody.constraint_add()
        obj.empty_display_size = .01
        obj.location = (objects[a].location + objects[b].location) / 2
        joint = obj.rigid_body_constraint
        joint.type = 'FIXED'
        joint.object1, joint.object2 = objects[a], objects[b]
        joint.disable_collisions = joint.use_breaking = True
        joint.breaking_threshold = strength * stress * area / BREAK_REFERENCE_HZ
    layer.objects.active = src
    if src.rigid_body:
        bpy.ops.rigidbody.object_remove()
    src.hide_render = src.hide_viewport = True
    layer.objects.active = template
    template.select_set(True)
    return dict(pieces=len(objects), bonds=len(bonds))
