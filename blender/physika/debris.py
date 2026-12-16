# SPDX-License-Identifier: GPL-3.0-or-later
"""Store sparse chip trajectories in the blend. Only the visible samples instance geometry."""
from contextlib import contextmanager
from uuid import uuid4

import bpy
import numpy as np

from . import dust
from .schema import Error, PLAYBACK


def generated(scene):
    return (o for o in scene.objects if o.type == 'MESH' and o.get("physika_debris_cache"))


# Each point retains 44 bytes. Budget another 12 for one contiguous
# foreach_set vector and headroom for mesh storage and bounded input chunks.
INSTALL_LIMIT = 704 << 20
CACHE = "physika_debris_data"


def chunks(path):
    with path.open("rb") as stream:
        while len(rows := np.fromfile(stream, '<f4', count=65536 * 12)):
            yield rows.reshape(-1, 12)


def setup(obj, preset, path, count, owned):
    def column(start, size):
        values = np.empty((count, size), dtype=np.float32)
        offset = 0
        for rows in chunks(path):
            part = rows[rows[:, 11] == preset, start:start + size]
            values[offset:offset + len(part)] = part
            offset += len(part)
        if offset != count:
            raise ValueError("Debris sample count changed during installation")
        return values.ravel()

    mesh = obj.data
    mesh.vertices.add(count)
    mesh.vertices.foreach_set("co", column(0, 3))
    mesh.update()
    mat = bpy.data.materials.new(obj.name)
    owned["material"] = mat
    mesh.materials.append(mat)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    color = ((.39, .35, .30), (.47, .24, .08), (.58, .84, .84))[preset]
    mat.diffuse_color = (*color, 1)
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = .76 if preset != 2 else .12
    if preset == 2:
        shader.inputs["Transmission Weight"].default_value = .82

    mod = obj.modifiers.new("Debris", 'NODES')
    tree = bpy.data.node_groups.new(obj.name, 'GeometryNodeTree')
    owned["nodes"] = tree
    mod.node_group = tree
    for io in ('INPUT', 'OUTPUT'):
        tree.interface.new_socket(name="Geometry", in_out=io, socket_type="NodeSocketGeometry")

    def node(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = (x, y)
        return n

    link = tree.links.new

    def attribute(name, start, size, x, y):
        kind = 'FLOAT_VECTOR' if size == 3 else 'FLOAT'
        attr = mesh.attributes.new(name, kind, 'POINT')
        attr.data.foreach_set("vector" if size == 3 else "value", column(start, size))
        read = node('GeometryNodeInputNamedAttribute', x, y)
        read.data_type = kind
        read.inputs["Name"].default_value = name
        return read.outputs["Attribute"]

    # One sample per moving frame. A resting sample spans the remaining frames.
    time = node('GeometryNodeInputSceneTime', -1040, 0)
    rounded = node('ShaderNodeMath', -840, 0)
    rounded.operation = 'ROUND'
    link(time.outputs["Frame"], rounded.inputs[0])
    both = node('FunctionNodeBooleanMath', -390, 50)
    both.operation = 'AND'
    for i, op in enumerate(('GREATER_EQUAL', 'LESS_EQUAL')):
        compare = node('FunctionNodeCompare', -600, 160 - 240*i)
        compare.data_type = 'FLOAT'
        compare.operation = op
        link(rounded.outputs[0], compare.inputs[0])
        link(attribute(("first", "last")[i], 9+i, 1, -840, 210 - 430*i), compare.inputs[1])
        link(compare.outputs[0], both.inputs[i])
    instance = node('GeometryNodeInstanceOnPoints', 290, 350)
    link(node('NodeGroupInput', -390, 350).outputs[0], instance.inputs["Points"])
    link(both.outputs[0], instance.inputs["Selection"])
    link(attribute("tumble", 3, 3, 40, -100), instance.inputs["Rotation"])
    link(attribute("extent", 6, 3, 40, -310), instance.inputs["Scale"])

    # Distort the prototype once, before instancing, to break the symmetry of the facets.
    if preset == 0:
        shape = node('GeometryNodeMeshIcoSphere', -630, 630)
        shape.inputs["Subdivisions"].default_value = 1
    elif preset == 1:
        shape = node('GeometryNodeMeshCube', -630, 630)
        shape.inputs["Size"].default_value = (2, 2, 2)
    else:
        shape = node('GeometryNodeMeshCylinder', -630, 630)
        shape.inputs["Vertices"].default_value = 3
        shape.inputs["Depth"].default_value = 2
    jitter = node('FunctionNodeRandomValue', -630, 960)
    jitter.data_type = 'FLOAT_VECTOR'
    jitter.inputs[0].default_value = (-.29, -.26, -.12)
    jitter.inputs[1].default_value = (.29, .26, .12)
    deform = node('GeometryNodeSetPosition', -360, 690)
    link(shape.outputs[0], deform.inputs["Geometry"])
    link(jitter.outputs[0], deform.inputs["Offset"])
    surface = node('GeometryNodeSetMaterial', -80, 670)
    surface.inputs["Material"].default_value = mat
    link(deform.outputs[0], surface.inputs[0])
    link(surface.outputs[0], instance.inputs["Instance"])
    link(instance.outputs[0], node('NodeGroupOutput', 550, 350).inputs[0])


def detach_data(scene):
    if CACHE not in scene:
        return {}
    # Save Copy must see only the new generation, even during a rebake.
    data = scene[CACHE].to_dict()
    del scene[CACHE]
    return data


def retire(links, data):
    pools = {"nodes": bpy.data.node_groups, "mesh": bpy.data.meshes, "material": bpy.data.materials}
    owned = {field: set() for field in pools}
    for entry in data.values():
        for field in pools:
            owned[field].add(entry.get(field))
    for obj in {obj for obj, _ in links}:
        # Objects can outlive their source scene in another collection.
        for field in pools:
            owned[field].add(obj.get("physika_chip_" + field))
        if not obj.users:
            bpy.data.objects.remove(obj)
    # Remove the users of the material before checking the material itself.
    for field, pool in pools.items():
        for block in owned[field]:
            if block and not block.users:
                pool.remove(block)


@contextmanager
def detached(scene, links):
    # Stage every ownership change before Save Copy, including objects
    # still linked to other scenes. Restore all registries on rollback.
    old = detach_data(scene)
    added = []
    try:
        with dust.detached(links):
            for obj in {obj for obj, _ in links if obj.users_collection}:
                entry = {field: obj.get("physika_chip_" + field) for field in ("nodes", "mesh", "material")}
                for other in obj.users_scene:
                    if other != scene and other.is_editable:
                        if CACHE not in other:
                            other[CACHE] = {}
                        key = uuid4().hex
                        other[CACHE][key] = {k: v for k, v in entry.items() if v}
                        added.append((other, key))
            yield
    except BaseException:
        for other, key in added:
            del other[CACHE][key]
            if not len(other[CACHE]):
                del other[CACHE]
        if old:
            scene[CACHE] = old
        raise
    dust.cleanup(retire, links, old)


@contextmanager
def install(scene, path, count):
    created = []
    with detached(scene, dust.cached(scene, generated)):
        try:
            if type(count) is not int or count < 0:
                raise ValueError("Invalid debris sample count")
            if count:
                if path.stat().st_size != count * 48:
                    raise ValueError("Unexpected debris cache size")
                if count * 64 + (8 << 20) > INSTALL_LIMIT:
                    raise Error("debris", "memory", "Debris installation exceeds 704 MiB, reduce amount or frame count",
                                "Reduce amount or frame count.", path="amount", estimate={"bytes": count * 64 + (8 << 20)})
                counts = [0, 0, 0]
                for rows in chunks(path):
                    if not np.isfinite(rows).all():
                        raise ValueError("Invalid debris samples")
                    for i in range(3):
                        counts[i] += int(np.count_nonzero(rows[:, 11] == i))
                if sum(counts) != count:
                    raise ValueError("Invalid debris material")
                scene[CACHE] = {}
                for i, kind in enumerate(("Aggregate", "Splinters", "Glass")):
                    if counts[i]:
                        name = "Physika " + kind
                        mesh = bpy.data.meshes.new(name)
                        scene[CACHE][kind] = {"mesh": mesh}
                        obj = bpy.data.objects.new(name, mesh)
                        created.append(obj)
                        obj["physika_debris_cache"] = True
                        obj["physika_material"] = PLAYBACK[i]
                        setup(obj, i, path, counts[i], scene[CACHE][kind])
                        # A linked copy may survive Clear in the original scene.
                        for field, block in scene[CACHE][kind].items():
                            obj["physika_chip_" + field] = block
                        scene.collection.objects.link(obj)
            yield
        except BaseException:
            for obj in created:
                bpy.data.objects.remove(obj, do_unlink=True)
            dust.cleanup(retire, [], detach_data(scene))
            raise
