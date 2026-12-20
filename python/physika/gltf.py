# SPDX-License-Identifier: MIT OR Apache-2.0
"""Binary glTF 2.0. Rotate the entire coordinate system -90 degrees around X."""

from collections import defaultdict
import json
import struct

import numpy as np

from .formats import game_poses, game_tracks, yup


def _normals(vertices, faces):
    # Squaring an area can exceed the float32 range even when the
    # coordinates and the resulting unit normal are representable.
    vertices = np.asarray(vertices, dtype=np.float64)
    a, b, c = vertices[faces.T]
    normals = np.zeros_like(vertices)
    area = np.cross(b - a, c - a)
    for indices in faces.T:
        np.add.at(normals, indices, area)
    length = np.linalg.norm(normals, axis=1)
    normals[length == 0] = (0, 1, 0)
    return normals / np.where(length == 0, 1, length)[:, None]


def rigid_mesh(points, faces):
    """Split corners into smooth fans. Takes store triangles without shading flags."""
    points = yup(points)
    a, b, c = points[faces.T].astype(np.float64)
    area = np.cross(b - a, c - a)
    lengths = np.linalg.norm(area, axis=1)
    unit = area / np.where(lengths == 0, 1, lengths)[:, None]

    # Match opposite half-edges and join both endpoints across smooth edges.
    # Boundaries, non-manifold edges and creases of 30 degrees or more stay split.
    start = faces.ravel().astype(np.int64)
    following = np.arange(len(start)).reshape(-1, 3)[:, [1, 2, 0]].ravel()
    end = start[following]
    keys = np.minimum(start, end) * len(points) + np.maximum(start, end)
    order = keys.argsort()
    runs = np.flatnonzero(np.r_[True, np.diff(keys[order]) != 0, True])
    pairs = runs[:-1][np.diff(runs) == 2]
    i, j = order[pairs], order[pairs + 1]
    smooth = (start[i] == end[j]) & ((unit[i // 3] * unit[j // 3]).sum(1) > np.sqrt(.75))
    i, j = i[smooth], j[smooth]
    left, right = np.r_[i, following[i]], np.r_[following[j], j]

    # Hook higher roots to lower ones and compress paths in parallel.
    roots = np.arange(len(start))
    while True:
        u, v = roots[left], roots[right]
        if np.array_equal(u, v):
            break
        np.minimum.at(roots, np.maximum(u, v), np.minimum(u, v))
        roots = roots[roots]
    corners, indices = np.unique(roots, return_inverse=True)
    return points[start[corners]], indices.reshape(faces.shape)


class Document:
    def __init__(self, fps):
        self.fps = fps
        self.data = bytearray()
        self.doc = dict(
            asset=dict(version="2.0", generator="Physika"),
            scene=0,
            nodes=[],
            meshes=[],
            accessors=[],
            bufferViews=[],
        )
        self.animation = dict(name="Physika", channels=[], samplers=[])
        self.times = {}
        self.geometry = {}

    def accessor(self, values, target=None, bounds=False):
        indices = target == 34963
        a = np.asarray(values, dtype="<u4" if indices else "<f4")
        view = dict(buffer=0, byteOffset=len(self.data), byteLength=a.nbytes)
        if target:
            view["target"] = target
        self.data.extend(a.tobytes())
        item = dict(
            bufferView=len(self.doc["bufferViews"]),
            componentType=5125 if indices else 5126,
            count=len(a),
            type="SCALAR" if a.ndim == 1 else f"VEC{a.shape[1]}",
        )
        if bounds:
            item.update(
                min=np.atleast_1d(a.min(axis=0)).tolist(),
                max=np.atleast_1d(a.max(axis=0)).tolist(),
            )
        self.doc["bufferViews"].append(view)
        self.doc["accessors"].append(item)
        return len(self.doc["accessors"]) - 1

    def mesh(self, points, faces):
        key = (
            points.astype("<f4", copy=False).tobytes(),
            faces.astype("<u4", copy=False).tobytes(),
        )
        if key not in self.geometry:
            vertices, faces = rigid_mesh(points, faces)
            positions = self.accessor(vertices, 34962, bounds=True)
            primitive = dict(
                attributes=dict(POSITION=positions, NORMAL=self.accessor(_normals(vertices, faces), 34962)),
                indices=self.accessor(faces.ravel(), 34963),
            )
            self.geometry[key] = len(self.doc["meshes"])
            self.doc["meshes"].append(dict(primitives=[primitive]))
        return self.geometry[key]

    def channel(self, node, path, ticks, values):
        self.doc["nodes"][node][path] = values[0].tolist()
        if not np.all(values == values[0]):
            self.animate(node, path, ticks, values)

    def animate(self, node, path, ticks, values):
        if ticks not in self.times:
            self.times[ticks] = self.accessor(np.asarray(ticks) / self.fps, bounds=True)
        samplers = self.animation["samplers"]
        self.animation["channels"].append(
            dict(sampler=len(samplers), target=dict(node=node, path=path))
        )
        samplers.append(
            dict(
                input=self.times[ticks],
                output=self.accessor(values),
                interpolation="STEP" if path == "scale" else "LINEAR",
            )
        )

    def node(self, name, mesh, start, end, last, scale):
        index = len(self.doc["nodes"])
        self.doc["nodes"].append(dict(name=name, mesh=mesh))
        # Core glTF has no visibility channel. Collapse outside the live interval.
        # Keep the basis invertible for importers that decompose node transforms.
        keys = {start: scale}
        if start:
            keys[0] = np.full(3, 1e-7)
        if end < last:
            keys[end + 1] = np.full(3, 1e-7)
        # Keep the clip running through a static tail after a birth or retirement.
        if len(keys) > 1:
            keys[last] = keys[max(keys)]
        ticks = tuple(sorted(keys))
        self.channel(index, "scale", ticks, np.array([keys[t] for t in ticks]))
        return index

    def save(self, path, last):
        nodes = self.doc["nodes"]
        if not nodes:
            raise ValueError("No visible meshes to export")
        if last > 0 and not self.animation["channels"]:
            # A motionless take still has a duration and a playable clip.
            self.animate(0, "scale", (0, last), np.array([nodes[0]["scale"]] * 2))
        self.doc.update(
            scenes=[dict(nodes=list(range(len(nodes))))],
            buffers=[dict(byteLength=len(self.data))],
        )
        if self.animation["channels"]:
            self.doc["animations"] = [self.animation]
        header = json.dumps(self.doc, separators=(",", ":"), allow_nan=False).encode()
        header += b" " * (-len(header) % 4)
        size = 28 + len(header) + len(self.data)
        if size >= 2**32:
            raise ValueError("GLB exceeds the 4 GiB format limit")
        with path.open("wb") as out:
            out.write(struct.pack("<4sIII4s", b"glTF", 2, size, len(header), b"JSON"))
            out.write(header)
            out.write(struct.pack("<I4s", len(self.data), b"BIN\0"))
            out.write(self.data)


def write(take, path):
    doc = Document(take.fps)
    last, tracks = game_tracks(take, doc.mesh)
    groups = defaultdict(list)
    for key, (name, mesh, start, scale, data) in tracks.items():
        p, q = game_poses(data)
        end = start + len(p) - 1
        # EXT_mesh_gpu_instancing has no per-instance animation. Keep all
        # animated chips (including births) on portable core glTF tracks.
        if isinstance(key, tuple) and start == 0 and np.all(p == p[0]) and np.all(q == q[0]):
            groups[mesh].append((name, p[0], q[0], scale))
            continue
        node = doc.node(name, mesh, start, end, last, scale)
        ticks = range(start, end + 1)
        doc.channel(node, "translation", ticks, p)
        doc.channel(node, "rotation", ticks, q)

    for mesh, instances in groups.items():
        # Amortize the three additional views and accessors over a batch.
        if len(instances) < 16:
            for name, p, q, scale in instances:
                node = doc.node(name, mesh, 0, last, last, scale)
                doc.doc["nodes"][node].update(translation=p.tolist(), rotation=q.tolist())
            continue
        node = doc.node("Chips", mesh, 0, last, last, np.ones(3))
        extension = "EXT_mesh_gpu_instancing"
        doc.doc["extensionsUsed"] = doc.doc["extensionsRequired"] = [extension]
        _, positions, rotations, scales = zip(*instances)
        attributes = dict(
            TRANSLATION=doc.accessor(positions),
            ROTATION=doc.accessor(rotations),
            SCALE=doc.accessor(scales),
        )
        doc.doc["nodes"][node]["extensions"] = {extension: dict(attributes=attributes)}
    doc.save(path, last)
