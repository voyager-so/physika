# SPDX-License-Identifier: GPL-3.0-or-later
"""Stream chip motion through native PC2 mesh caches and instance the visible chips."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import shutil
import struct
import tempfile
from uuid import uuid4

import bpy
import numpy as np

from . import dust
from .schema import Error, PLAYBACK


def generated(scene):
    return (o for o in scene.objects if o.type == 'MESH' and o.get("physika_debris_cache"))


CACHE = "physika_debris_data"
KINDS = ("Aggregate", "Splinters", "Glass")


class Tracks:
    """Two vertices per chip. The second half carries XYZ Euler angles."""
    def __init__(self, size, start, end, file):
        self.start = start
        self.file = file
        file.write(struct.pack("<12siiffi", b"POINTCACHE2", 1, 2 * size, 0, 1, end - start + 1))
        self.pose = np.zeros((2, size, 3), np.float32)
        self.extent = np.zeros((2 * size, 3), np.float32)
        self.birth = np.full(2 * size, end + 1, np.float32)
        self.live = np.empty(0, np.int32)
        self.used = 0

    def append(self, frame, positions, angles, scale, live):
        # Solver::chips compacts survivors in order, then appends births.
        # Retired slots keep their last transform and are never reused.
        n = len(positions) - len(self.live)
        if n < 0 or self.used + n > self.pose.shape[1]:
            raise ValueError("Inconsistent debris tracks")
        if n:
            slots = np.arange(self.used, self.used + n, dtype=np.int32)
            self.extent[slots] = scale[-n:]
            self.birth[slots] = frame
            self.live = np.concatenate((self.live, slots))
            self.used += n
        self.pose[0, self.live] = positions
        self.pose[1, self.live] = angles
        self.live = self.live[live]
        self.file.write(memoryview(self.pose).cast("B"))


def samples(reader, k, end):
    n = reader.index(k)["tables"]["debris"]["count"]

    def column(name, dtype):
        return np.frombuffer(reader.column(k, "debris", name), dtype).reshape(n)

    material = column("material", "<u4")
    # Settled samples remain visible if the take is later extended.
    until = column("rigid.last", "<i8")
    until = np.where(until == np.iinfo(np.int64).max, end, until)
    if (np.any(material > 2) or np.any(column("rigid.first", "<i8") != k)
            or np.any((until != k) & (until != end))):
        raise ValueError("Invalid debris samples")
    return material, until


def sequence(reader, count, first, last, folder):
    # Every chip has exactly one terminal sample, even when it never sleeps.
    sizes = [0] * 3
    starts = [last] * 3
    total = 0
    for k in range(last - first + 1):
        material, until = samples(reader, k, last - first)
        total += len(material)
        for i in range(3):
            matches = material == i
            if matches.any():
                starts[i] = min(starts[i], first + k)
                sizes[i] += int(np.count_nonzero(matches & (until == last - first)))
    if total != count or not sum(sizes) or any(not sizes[i] and starts[i] < last for i in range(3)):
        raise ValueError("Incomplete debris tracks")
    required = sum(32 + 24 * n * (last - start + 1) for n, start in zip(sizes, starts) if n)
    if required > shutil.disk_usage(folder).free:
        raise Error("bake", "disk", "Insufficient space for debris playback",
                    "Free disk space or reduce debris amount.", estimate={"bytes": required})
    with ExitStack() as stack:
        tracks = {i: Tracks(n, starts[i], last, stack.enter_context((folder / (KINDS[i] + ".pc2")).open("wb")))
                  for i, n in enumerate(sizes) if n}
        for k in range(min(starts) - first, last - first + 1):
            material, until = samples(reader, k, last - first)
            vectors = [np.frombuffer(reader.column(k, "debris", name), "<f4").reshape(len(material), 3)
                       for name in ("P", "rigid.euler", "scale")]
            if not all(np.isfinite(v).all() for v in vectors):
                raise ValueError("Invalid debris transform")
            for i, track in tracks.items():
                if first + k >= track.start:
                    mask = material == i
                    track.append(first + k, *(v[mask] for v in vectors), until[mask] == k)
        for track in tracks.values():
            # The Blender mesh only needs the static attributes from here on.
            del track.pose, track.live
            expected = 32 + 24 * track.used * (last - track.start + 1)
            track.file.flush()
            if Path(track.file.name).stat().st_size != expected:
                raise OSError("Incomplete debris cache")
        return tracks


def setup(obj, preset, track, last, base, owned):
    mesh = obj.data
    count = track.used
    mesh.vertices.add(2 * count)
    mesh.update()
    mesh.attributes.new("birth", 'FLOAT', 'POINT').data.foreach_set("value", track.birth)
    mesh.attributes.new("extent", 'FLOAT_VECTOR', 'POINT').data.foreach_set("vector", track.extent.ravel())
    cache = obj.modifiers.new("Chip motion", 'MESH_CACHE')
    cache.cache_format = 'PC2'
    cache.frame_start = track.start
    cache.filepath = bpy.path.relpath(track.file.name, start=str(base))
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

    def attribute(name, kind, x, y):
        read = node('GeometryNodeInputNamedAttribute', x, y)
        read.data_type = kind
        read.inputs["Name"].default_value = name
        return read.outputs["Attribute"]

    time = node('GeometryNodeInputSceneTime', -1040, 0)
    both = node('FunctionNodeBooleanMath', -390, 50)
    both.operation = 'AND'
    for i, op in enumerate(('GREATER_EQUAL', 'LESS_THAN')):
        compare = node('FunctionNodeCompare', -600, 160 - 240*i)
        compare.data_type = 'FLOAT'
        compare.operation = op
        link(time.outputs["Frame"], compare.inputs[0])
        if i:
            compare.inputs[1].default_value = last + 1
        else:
            link(attribute("birth", 'FLOAT', -840, 210), compare.inputs[1])
        link(compare.outputs[0], both.inputs[i])
    index = node('FunctionNodeIntegerMath', -390, -250)
    index.operation = 'ADD'
    index.inputs[1].default_value = count
    link(node('GeometryNodeInputIndex', -620, -300).outputs[0], index.inputs[0])
    rotation = node('GeometryNodeFieldAtIndex', -100, -100)
    rotation.data_type = 'FLOAT_VECTOR'
    link(index.outputs[0], rotation.inputs["Index"])
    link(node('GeometryNodeInputPosition', -390, -470).outputs[0], rotation.inputs["Value"])
    instance = node('GeometryNodeInstanceOnPoints', 290, 350)
    link(node('NodeGroupInput', -390, 350).outputs[0], instance.inputs["Points"])
    link(both.outputs[0], instance.inputs["Selection"])
    link(rotation.outputs["Value"], instance.inputs["Rotation"])
    link(attribute("extent", 'FLOAT_VECTOR', -100, -380), instance.inputs["Scale"])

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


def create_objects(scene, reader, count, first, last, folder, base, created):
    try:
        tracks = sequence(reader, count, first, last, folder)
        scene[CACHE] = {}
        for i, track in tracks.items():
            kind = KINDS[i]
            name = "Physika " + kind
            mesh = bpy.data.meshes.new(name)
            scene[CACHE][kind] = {"mesh": mesh}
            obj = bpy.data.objects.new(name, mesh)
            created.append(obj)
            obj["physika_debris_cache"] = True
            obj["physika_material"] = PLAYBACK[i]
            setup(obj, i, track, last, base, scene[CACHE][kind])
            # A linked copy may survive Clear in the original scene.
            for field, block in scene[CACHE][kind].items():
                obj["physika_chip_" + field] = block
            scene.collection.objects.link(obj)
            del track.extent, track.birth
    except MemoryError as exc:
        raise Error("debris", "memory", "Out of memory installing debris playback",
                    "Reduce debris amount or run with more memory.", path="amount") from exc


@contextmanager
def install(scene, reader, count, first, last, destination=None, previous=None):
    created = []
    folders = []
    if previous is None:
        previous = dust.cached(scene, generated)
    with detached(scene, previous):
        try:
            if type(count) is not int or count < 0:
                raise ValueError("Invalid debris sample count")
            if count:
                source = Path(bpy.data.filepath)
                parent = (destination or source).parent
                folder = Path(tempfile.mkdtemp(prefix="physika_debris_", dir=parent))
                folders.append(folder)
                base = source.parent if source.drive == folder.drive else parent
                create_objects(scene, reader, count, first, last, folder, base, created)
            yield folders.clear
        except BaseException:
            for folder in folders:
                dust.cleanup(shutil.rmtree, folder)
            for obj in created:
                bpy.data.objects.remove(obj, do_unlink=True)
            dust.cleanup(retire, [], detach_data(scene))
            raise
