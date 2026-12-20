# SPDX-License-Identifier: GPL-3.0-or-later
"""Fixed-topology cloth interchange for the GPU bake."""
from collections import Counter
import hashlib
from contextlib import contextmanager
import os
from uuid import uuid4
from pathlib import Path
import struct
import tempfile

import bpy
import numpy as np

from . import worker
from .records import OWNERS


def write_scene(scene, obj, row, stream):
    return write_batch(scene, [(obj, row)], stream)[0]


def write_batch(scene, targets, stream):
    sheets = []
    for obj, row in targets:
        if not obj or obj.name not in scene.objects or obj.type != 'MESH':
            raise ValueError("Restore the cloth target mesh.")
        mesh = obj.data
        mesh.calc_loop_triangles()
        group = obj.vertex_groups[row["pins"]].index if row["pins"] else -1
        pins = [any(g.group == group and g.weight > 0 for g in v.groups) for v in mesh.vertices]
        sheets.append((obj, row, pins))
    objects = {obj for obj, _ in targets}
    bodies = [o for o in scene.objects if o not in objects and o.rigid_body]
    frames = range(scene.frame_start, scene.frame_end + 1)
    transforms = [[] for _ in targets]
    shapes = []
    def emit(*args):
        print(*args, file=stream)

    saved = scene.frame_current, scene.frame_subframe
    try:
        for frame in frames:
            scene.frame_set(frame)
            if frame == frames.start:
                emit(0, len(sheets), sum(len(pins) for _, _, pins in sheets),
                     sum(len(o.data.loop_triangles) for o, _, _ in sheets),
                     len(frames), len(bodies), scene.render.fps / scene.render.fps_base)
                for _, row, pins in sheets:
                    emit(len(pins), *(row["profile"][k] for k in
                                      ("density", "stretch", "bend", "friction", "shell")))
            else:
                for _, row, _ in sheets:
                    emit(*(row["wind_"+axis] for axis in "xyz"))
            for index, (obj, row, pins) in enumerate(sheets):
                matrix = obj.matrix_world.copy()
                transforms[index].append(matrix.inverted())
                for v, pin in zip(obj.data.vertices, pins):
                    if frame == frames.start:
                        emit(*(matrix @ v.co), 0, 0, 0, int(pin))
                    elif pin:
                        emit(*(matrix @ v.co))
            if frame == frames.start:
                base = 0
                for obj, _, pins in sheets:
                    for tri in obj.data.loop_triangles:
                        emit(*(base+i for i in tri.vertices))
                    base += len(pins)
            for i, body in enumerate(bodies):
                kind = body.rigid_body.collision_shape
                location, rotation, scale = body.matrix_world.decompose()
                if frame == frames.start:
                    shapes.append(tuple(scale))
                    if kind in {'BOX', 'SPHERE'}:
                        size = body.dimensions * .5
                        emit(kind, *(size if kind == 'BOX' else (max(size),)))
                    elif kind == 'MESH' and body.type == 'MESH':
                        data = body.data
                        data.calc_loop_triangles()
                        edges = Counter(edge for poly in data.polygons for edge in poly.edge_keys)
                        closed = all(count == 2 for count in edges.values())
                        emit(kind if closed else "SHELL", len(data.loop_triangles))
                        for tri in data.loop_triangles:
                            for index in tri.vertices:
                                emit(*(a*b for a,b in zip(scale, data.vertices[index].co)))
                    else:
                        raise ValueError("Use box, sphere or mesh rigid collision shapes.")
                elif any(abs(a-b) > 1e-5 for a, b in zip(scale, shapes[i])):
                    raise ValueError("Animated collider scale is unsupported.")
                emit(*location, rotation.x, rotation.y, rotation.z, rotation.w)
    finally:
        scene.frame_set(saved[0], subframe=saved[1])
    return transforms


def attach(obj, start, transforms, raw, path, offset=0, stride=None):
    n = len(obj.data.vertices)
    stride = stride or n
    if raw.stat().st_size != 12*stride*len(transforms):
        raise ValueError("Unexpected cloth sample count.")
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / path.name
        with raw.open("rb") as source, temp.open("wb") as dest:
            dest.write(struct.pack("<12siiffi", b"POINTCACHE2", 1, n, start, 1., len(transforms)))
            for frame, inverse in enumerate(transforms):
                source.seek(12*(frame*stride+offset))
                world = np.frombuffer(source.read(12*n), dtype="<f4").reshape(n, 3)
                matrix = np.asarray(inverse, dtype=np.float32)
                local = world @ matrix[:3, :3].T + matrix[:3, 3]
                dest.write(local.astype("<f4", copy=False).tobytes())
        os.replace(temp, path)
    mod = obj.modifiers.get("Physika Cloth") or obj.modifiers.new("Physika Cloth", "MESH_CACHE")
    mod.cache_format = 'PC2'
    mod.filepath = str(path)
    mod.time_mode = 'FRAME'
    mod.frame_start = start
    obj.modifiers.move(obj.modifiers.find(mod.name), 0)


def _build_id(engine):
    # Match the identity in the engine's checkpoint key without reading
    # and hashing an entire executable on Blender's main thread.
    with worker.Request(engine, "build") as request:
        lines = list(request)
        if request.returncode or len(lines) != 1 or not lines[0].startswith(b"BUILD "):
            raise RuntimeError("Could not identify the cloth worker")
        return lines[0].strip()


@contextmanager
def solve(engine, src, frames):
    key = hashlib.blake2b(os.fsencode(bpy.data.filepath), digest_size=32)
    key.update(_build_id(engine))
    with src.open("rb") as data:
        for block in iter(lambda: data.read(1 << 20), b""):
            key.update(block)
    folder = Path(bpy.data.filepath).parent / (".physika-cloth-" + key.hexdigest())
    raw = folder / "positions"
    threads = min(8, os.cpu_count() or 1)
    with worker.Request(engine, "cloth", src, raw, folder, str(frames-1), str(threads)) as request:
        lines = iter(request)
        messages = []
        for line in lines:
            if line.rstrip() == b"CLOTH":
                break
            messages.append(line)
        else:
            detail = b"".join(messages).decode(errors="replace")
            raise RuntimeError(f"{detail}Cloth restart data is in {folder}")
        yield raw
        # Remove only generated files. Preserve unrelated files in the directory.
        (folder / "checkpoint.json").unlink(missing_ok=True)
        raw.unlink()
        for tick in (*range(23, frames-1, 24), frames-1):
            (folder / "packs" / f"checkpoint-{tick:06d}.pack").unlink(missing_ok=True)
        for path in (folder/"packs", folder):
            if path.exists() and not any(path.iterdir()):
                path.rmdir()
        request.send(b"release\0")
        if b"".join(lines) or request.returncode:
            raise RuntimeError("Cloth worker stopped while retiring restart data")


def bake_cloth(scene, rows, engine):
    if not bpy.data.filepath or any(r["kind"] != "cloth" for r in rows):
        raise ValueError("Save the blend and bake cloth separately from other modules.")
    targets = []
    for row in rows:
        key, = row["targets"]
        obj = scene.get(OWNERS, {}).get(key)
        if not obj or obj.name not in scene.objects:
            raise ValueError("Restore the original cloth target.")
        if len(obj.users_scene) != 1 or any(o == obj for o, _ in targets):
            raise ValueError("Use a separate object for each cloth record and scene.")
        if obj.modifiers.get("Physika Cloth") and not obj.get("physika_cloth_record"):
            raise ValueError("Rename the existing Physika Cloth modifier before baking.")
        targets.append((obj, row))
    if not os.access(engine, os.X_OK):
        engine.chmod(engine.stat().st_mode | 0o100)
    caches = []
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/"scene"
        with src.open("w") as stream:
            transforms = write_batch(scene, targets, stream)
        stride = sum(len(obj.data.vertices) for obj, _ in targets)
        with solve(engine, src, len(transforms[0])) as raw:
            offset = 0
            for (obj, row), matrices in zip(targets, transforms):
                path = Path(bpy.data.filepath).with_suffix("." + uuid4().hex + ".pc2")
                attach(obj, scene.frame_start, matrices, raw, path, offset, stride)
                obj["physika_cloth_record"] = row["name"]
                caches.append(str(path))
                offset += len(obj.data.vertices)
    return dict(ok=True, cache=caches[0], caches=caches, frames=len(transforms[0]), warnings=[])
