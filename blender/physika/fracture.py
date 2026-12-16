# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare native rigid bodies and Fixed bonds from a closed mesh."""
import math

import bpy
from mathutils import Vector
from mathutils.geometry import barycentric_transform

from . import relief as surfaces
from .schema import FRACTURE as MATERIALS, DEFAULT, CUT, SURFACE, Error, public

BREAK_REFERENCE_HZ = 240


def geometry(source):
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
    return rotation, positions


def cut(engine, source, style, count, seed):
    mesh = source.data
    rotation, positions = geometry(source)
    from .cut import cells
    pieces, bonds = cells(engine, style, count, seed, positions,
                          [t.vertices[:] for t in mesh.loop_triangles], Vector)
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
        ('stone', "Stone", "Coarse mineral fractures"),
        ('glass', "Glass", "Through-thickness cracks concentrated at the pane centre")])
    count: bpy.props.IntProperty(name="Sites", **CUT["count"])
    strength: bpy.props.FloatProperty(name="Strength multiplier", **CUT["strength"])
    seed: bpy.props.IntProperty(name="Seed", **CUT["seed"])

    detail: bpy.props.IntProperty(name="Render detail", default=-1, min=-1, max=CUT["detail"]["max"],
                                  description="Subdivision levels, -1 for automatic, 0 for flat cuts")
    relief: bpy.props.FloatProperty(name="Relief multiplier", **CUT["relief"])

    @classmethod
    def poll(cls, context):
        from . import PHYSIKA_OT_bake
        obj = context.active_object
        return (obj and obj.type == 'MESH' and obj.is_editable and PHYSIKA_OT_bake.poll(context))

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        try:
            result = fracture(material=self.material, count=self.count, seed=self.seed, strength=self.strength,
                              detail=None if self.detail == -1 else self.detail, relief=self.relief)
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Created {result['pieces']} pieces and {result['bonds']} bonds. Bake to simulate")
        return {'FINISHED'}


@public("fracture", "Use a closed editable mesh in Object Mode and check fracture parameters.")
def fracture(obj=None, *, material=DEFAULT, count=CUT["count"]["default"], seed=CUT["seed"]["default"],
             strength=CUT["strength"]["default"], mode="precut", min_size=0.05, detail=None, relief=1.):
    context = bpy.context
    from . import executable, _check_scene, shared_collections
    src = obj if obj is not None else context.active_object
    _check_scene(context.scene)
    if (not isinstance(src, bpy.types.Object) or src.type != 'MESH' or not src.is_editable
            or context.view_layer.objects.get(src.name) != src):
        raise ValueError("Pass an editable mesh object in the active view layer, e.g. bpy.context.object")
    from .cut import validate
    strength = validate(material, count, strength, seed, detail, relief)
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
    if mode not in ("impact", "precut"):
        raise ValueError("Choose impact or precut fracture")
    if mode == "impact":
        if detail is not None or relief != 1.:
            raise ValueError("Render detail and relief apply to precut fracture")
        if type(min_size) not in (int, float) or not (0 < min_size < math.inf):
            raise ValueError("min_size must be positive and finite in metres")
        if count != CUT["count"]["default"]:
            raise ValueError("Use min_size instead of count for impact fracture")
        if src.hide_render or src.hide_viewport or any(src.lock_location) or any(src.lock_rotation):
            raise ValueError("Use a visible, unlocked impact source")
        _, positions = geometry(src)
        volume = sum(positions[a].dot(positions[b].cross(positions[c]))
                     for a, b, c in (tri.vertices for tri in src.data.loop_triangles)) / 6
        if volume <= 0:
            raise ValueError("Impact fracture requires positive volume and outward normals")
        if not src.rigid_body:
            with context.temp_override(active_object=src, object=src):
                bpy.ops.rigidbody.object_add()
            src.rigid_body.mass = volume * MATERIALS[material][0]
        src.rigid_body.collision_shape = 'CONVEX_HULL'
        src.rigid_body.use_margin = True
        src.rigid_body.collision_margin = 0
        src["physika_fracture_material"] = material
        src["physika_impact"] = dict(strength=strength, seed=seed, minimum=min_size)
        return dict(ok=True, mode=mode, pieces=1, bonds=0)
    style = "CONCRETE" if material == "stone" else material.upper()
    rotation, pieces, bonds, positions = cut(executable(), src, style, count, seed)

    density, stress = MATERIALS[material]
    if src.rigid_body:
        density = src.rigid_body.mass / sum(p[0] for p in pieces.values())
    mass = bpy.types.RigidBodyObject.bl_rna.properties["mass"]
    # Match the body mass range in engine/world/rigid.cpp as well as RNA.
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
    if detail is None:
        triangles = sum(len(p[3]) for p in pieces.values())
        # First split gives three quads per triangle. Each further split gives
        # four per quad. Keep one split even for large casts to sample each cut.
        detail = max(1, min(5, 1 + int(math.log(6_000_000 / (6 * triangles), 4))))
    group = None
    neighbours = {}
    if (detail and relief) or material == "glass":
        if material == "glass":
            neighbours = {i: [] for i in pieces}
        surfaces.match(pieces, bonds, neighbours)
        degree = max(map(len, neighbours.values()), default=0)
        # Match the cutter's solid bounds even if the source has loose vertices.
        used = {loop.vertex_index for loop in src.data.loops}
        bounds = [(min(a), max(a)) for a in zip(*(positions[i] for i in used))]
        span = [hi - lo for lo, hi in bounds]
        centre = [(lo + hi) * .5 for lo, hi in bounds]
        size = (sum(p[0] for p in pieces.values()) / len(pieces)) ** (1 / 3)
        names = surfaces.attribute_names(src.data)
        group = surfaces.group(material, SURFACE[material], centre, span, min(size, min(span)), detail if relief else 0,
                               relief if detail else 0, names, degree, src)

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
        mesh.from_pydata([v-center for v in vertices], [], [face[1:] for face in faces])
        surface(src, mesh, center, faces, positions)
        if group:
            surfaces.attributes(mesh, vertices, faces, names, degree)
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
            if group and not neighbours:
                mod = obj.modifiers.new("Fracture surface", 'NODES')
                mod.node_group = group
                mod.show_viewport = False
        obj.location = origin + rotation @ center
        obj.rotation_mode = 'QUATERNION'
        obj.rotation_quaternion = rotation
        rb = obj.rigid_body
        rb.collision_shape = 'CONVEX_HULL'
        rb.mesh_source = 'BASE'
        rb.use_margin = False
        rb.mass = density * volume
        if src.rigid_body:
            for prop in ("friction", "restitution", "collision_collections", "linear_damping",
                         "angular_damping", "use_deactivation", "use_start_deactivated",
                         "deactivate_linear_velocity", "deactivate_angular_velocity"):
                setattr(rb, prop, getattr(src.rigid_body, prop))
        objects[index] = obj
    if neighbours:
        surfaces.bind_neighbours(group, collection, neighbours, objects, pieces)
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
