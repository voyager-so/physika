# SPDX-License-Identifier: GPL-3.0-or-later
"""Install engine-written VDB sequences as native Volumes."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile

import bpy
from .volume import COLORS, configure, shader


def sequence(source, folders, frames, settings):
    counts = {"dust": 0, "fire": 0}
    for folder, row in zip(folders, settings, strict=True):
        kind = "fire" if row.get("kind") == "fire" else "dust"
        name = f"{kind}.{counts[kind]}"
        counts[kind] += 1
        for k in range(frames):
            origin = source.path / "vdb" / name / f"{k:06}.vdb"
            target = folder / f"dust_{k+1:07}.vdb"
            shutil.copyfile(origin, target)
            if not origin.stat().st_size or target.stat().st_size != origin.stat().st_size:
                raise OSError(f"Incomplete volume frame {target.name}. Check free disk space.")


def remove(obj):
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if not data.users:
        material = data.materials[0] if data.materials else None
        bpy.data.volumes.remove(data)
        if material and not material.users:
            tree = material.node_tree
            groups = {node.node_tree for node in tree.nodes if node.type == 'GROUP'
                      and node.node_tree and node.node_tree.get("physika_volume")} if tree else set()
            bpy.data.materials.remove(material)
            for group in groups:
                if not group.users:
                    bpy.data.node_groups.remove(group)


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
    from .manta_import import visibility_record
    local, shared = shared_collections(scene)
    links = [(o, c) for o in objects for c in o.users_collection if c in local]
    # A domain may use its own collection as a Fluid filter. Apply the
    # same ownership check as publication, once per source across frames.
    # Playback can still be in the old collection after a source move.
    shared_by_source = {}

    def shared_for(source):
        if source not in shared_by_source:
            _, shared_by_source[source] = shared_collections(scene, owner=source)
        return shared_by_source[source]

    for obj, collection in links:
        source = obj.get("physika_domain")
        if collection not in shared and collection.is_editable:
            continue
        if isinstance(source, bpy.types.Object) and collection.is_editable:
            if collection not in shared_for(source):
                continue
        raise RuntimeError(f"Move {obj.name} out of shared collection {collection.name} before clearing or rebaking")
    # Keep the record if the source moved away. An unused collection is
    # harmless, but an instance can consume the source outside users_scene.
    for obj in objects:
        source, changes = visibility_record(obj)
        if changes and (not source.is_editable or source.users_scene != (scene,)
                        or shared_for(source).intersection(source.users_collection)):
            raise RuntimeError(f"{source.name}: Make the source local and single-user in a "
                               "non-instanced collection in this scene before clearing or rebaking")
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
            sequence(path, folders, last - first + 1, settings)
        for folder, row in zip(folders, settings):
            fire = row.get("kind") == "fire"
            label = "Physika Fire" if fire else "Physika Dust"
            data = bpy.data.volumes.new(label)
            obj = bpy.data.objects.new(label + " " + row["name"], data)
            obj["physika_kind"] = "fire" if fire else "smoke"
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
            configure(data)
            material = bpy.data.materials.new(label)
            data.materials.append(material)
            albedo = (.08, .065, .05) if fire else COLORS[row["material"]]
            shader(material, row.get("albedo", albedo), fire, row["voxel"])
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
