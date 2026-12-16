# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn the engine's sparse density tiles into a native Volume sequence."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile

import bpy
import numpy as np

COLORS = {"CONCRETE": (.68, .61, .52), "WOOD": (.55, .32, .14), "GLASS": (.78, .85, .87)}
TILE = np.dtype([("origin", "<i4", 3), ("values", "<f4", (8, 8, 8))])


def write_frame(vdb, path, grid):
    vdb.write(str(path), grids=[grid])
    # File::write can silently lose the last buffer. A seekable VDB records
    # the absolute end of each grid. Check it before mapping any leaf data.
    with path.open("rb") as file:
        # Magic, format and library versions, offsets flag, UUID. We emit
        # no file metadata, one grid and three length-prefixed names.
        file.seek(20)
        offsets = file.read(1)
        file.seek(36, 1)
        counts = file.read(8)
        for _ in range(3):
            file.seek(int.from_bytes(file.read(4), "little"), 1)
        file.seek(16, 1)  # grid and block offsets
        end = int.from_bytes(file.read(8), "little")
        if (offsets != b"\1" or counts != bytes(4) + (1).to_bytes(4, "little")
                or end <= file.tell() or end != file.seek(0, 2)):
            raise OSError(f"Incomplete dust frame {path.name}. Check free disk space, quota and file limits.")
    if vdb.read(str(path), "density").activeVoxelCount() != grid.activeVoxelCount():
        raise RuntimeError(f"Could not verify dust frame {path.name}")


def sequence(source, folders, frames, settings):
    import openvdb as vdb
    with source.open("rb") as stream:
        for index in range(1, frames + 1):
            for folder, row in zip(folders, settings):
                voxel = row["voxel"]
                count = stream.read(8)
                if len(count) != 8:
                    raise ValueError("Missing dust frame")
                size = int.from_bytes(count, "little")
                if size > (source.stat().st_size - stream.tell()) // TILE.itemsize:
                    raise ValueError("Truncated dust tiles")
                if size > 131072:
                    raise ValueError("Dust frame exceeds tile limit")
                grid = vdb.FloatGrid()
                grid.name = "density"
                grid.gridClass = vdb.GridClass.FOG_VOLUME
                grid.transform = vdb.createLinearTransform(voxelSize=voxel)
                for start in range(0, size, 1024):
                    for origin, values in np.fromfile(stream, TILE, min(1024, size - start)):
                        grid.copyFromArray(values, ijk=tuple(map(int, origin)), tolerance=1e-6)
                write_frame(vdb, folder / f"dust_{index:07}.vdb", grid)
        if stream.read(1):
            raise ValueError("Extra dust frames")


def shader(material, preset):
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    out = tree.nodes.new('ShaderNodeOutputMaterial')
    volume = tree.nodes.new('ShaderNodeVolumePrincipled')
    volume.location.x = -320
    volume.inputs["Color"].default_value = (*COLORS[preset], 1)
    volume.inputs["Density"].default_value = 1
    volume.inputs["Anisotropy"].default_value = .2
    tree.links.new(volume.outputs[0], out.inputs["Volume"])


def remove(obj):
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if not data.users:
        material = data.materials[0] if data.materials else None
        bpy.data.volumes.remove(data)
        if material and not material.users:
            bpy.data.materials.remove(material)


def generated(scene):
    if bpy.data.volumes:
        for obj in scene.objects:
            if obj.type == 'VOLUME' and obj.get("physika_dust_cache"):
                yield obj


def cached(scene, objects_in=generated):
    # A user may have moved the Volume since baking. Unlinking from a
    # shared collection would also change other projects or instances.
    objects = list(objects_in(scene))
    if not objects:
        return []
    from . import shared_collections
    local, shared = shared_collections(scene)
    links = [(o, c) for o in objects for c in o.users_collection if c in local]
    for obj, collection in links:
        if collection in shared or not collection.is_editable:
            raise RuntimeError(f"Move {obj.name} out of shared collection {collection.name} before clearing or rebaking")
    return links


@contextmanager
def detached(links):
    # The saved scene must only reference the new generation. Keep the
    # old objects alive until every output, including Save Copy, commits.
    count = 0
    try:
        for obj, collection in links:
            collection.objects.unlink(obj)
            count += 1
        yield
    except BaseException:
        for index in range(count):
            obj, collection = links[index]
            collection.objects.link(obj)
        raise


def cleanup(retire, *args):
    # After the commit point a cleanup failure must never roll back another
    # output that the saved project now references.
    try:
        retire(*args)
    except Exception as exc:
        print(f"Warning: could not remove previous bake data: {exc}")


def retire(links):
    # A saved blend, backup or undo step can still reference any sequence.
    for obj in {obj for obj, _ in links}:
        if not obj.users:
            remove(obj)


@contextmanager
def install(settings, path, scene, first, last, destination=None):
    previous = cached(scene)
    source = Path(bpy.data.filepath)
    objects, folders = [], []

    def commit():
        # A published project owns this sequence even if later cleanup fails.
        folders.clear()

    try:
        if settings:
            parent = (destination or source).parent
            for _ in settings:
                folders.append(Path(tempfile.mkdtemp(prefix="physika_dust_", dir=parent)))
            sequence(path / "tiles", folders, last - first + 1, settings)
        for folder, row in zip(folders, settings):
            data = bpy.data.volumes.new("Physika Dust")
            obj = bpy.data.objects.new("Physika Dust " + row["name"], data)
            obj["physika_record"] = row["name"]
            objects.append(obj)
            obj["physika_dust_cache"] = True
            frame = str(folder / "dust_0000001.vdb")
            # The CLI rebases existing assets before a cross-drive bake.
            base = source.parent if source.drive == folder.drive else parent
            data.filepath = bpy.path.relpath(frame, start=str(base))
            data.is_sequence = True
            data.frame_start = first
            data.frame_duration = last - first + 1
            data.sequence_mode = 'CLIP'
            material = bpy.data.materials.new("Physika Dust")
            data.materials.append(material)
            shader(material, row["material"].removesuffix("_dust").upper())
            scene.collection.objects.link(obj)
        with detached(previous):
            yield commit
    except BaseException:
        try:
            for obj in objects:
                remove(obj)
        finally:
            for folder in folders:
                shutil.rmtree(folder)
        raise
    cleanup(retire, previous)
