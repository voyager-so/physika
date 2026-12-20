# SPDX-License-Identifier: MIT OR Apache-2.0
"""Vertex animation textures. Rows within a frame run left to right, top to bottom."""

import json
import struct

import numpy as np

from .formats import game_poses, game_tracks, yup
from .gltf import Document, _normals, rigid_mesh


def _exr(path, pixels):
    """Uncompressed scanline OpenEXR with four linear FLOAT channels."""
    h, w, _ = pixels.shape

    def attr(name, kind, value):
        return name + b"\0" + kind + b"\0" + struct.pack("<I", len(value)) + value

    box = struct.pack("<4i", 0, 0, w - 1, h - 1)
    channels = b"".join(c + struct.pack("<xi4xii", 2, 1, 1) for c in (b"A", b"B", b"G", b"R"))
    header = b"".join([
        struct.pack("<II", 20000630, 2),
        attr(b"channels", b"chlist", channels + b"\0"),
        attr(b"compression", b"compression", b"\0"),
        attr(b"dataWindow", b"box2i", box),
        attr(b"displayWindow", b"box2i", box),
        attr(b"lineOrder", b"lineOrder", b"\0"),
        attr(b"pixelAspectRatio", b"float", struct.pack("<f", 1)),
        attr(b"screenWindowCenter", b"v2f", bytes(8)),
        attr(b"screenWindowWidth", b"float", struct.pack("<f", 1)),
        b"\0",
    ])
    with path.open("wb") as out:
        out.write(header)
        offsets = len(header) + 8 * h + np.arange(h, dtype="<u8") * (8 + 16 * w)
        out.write(offsets.tobytes())
        for y, row in enumerate(pixels):
            if not np.isfinite(row).all():
                raise ValueError("Non-finite VAT sample")
            out.write(struct.pack("<iI", y, 16 * w))
            out.write(row[:, ::-1].T.tobytes())


class Atlas:
    def __init__(self, count, frames, fps, soft):
        # Fit a desktop 8K texture, avoiding
        # padding across thousands of frames by balancing the row lengths.
        rows = (count + 8191) // 8192
        if not count or not frames or rows * frames > 8192:
            raise ValueError("VAT needs a nonempty shot fitting 8192 rows")
        width = (count + rows - 1) // rows
        self.meta = dict(width=width, rows=rows, frames=frames, fps=fps, soft=soft, count=count)
        shape = (frames, rows * width, 4)
        self.position = np.zeros(shape, "<f4")
        self.direction = np.zeros(shape, "<f4")
        self.direction[:, :, 3] = 1
        ids = np.arange(count)
        self.uv = (np.column_stack((ids % width, ids // width)) + 0.5) / (width, rows)

    def save(self, path, vertices, faces, uv, low, high):
        path.mkdir()
        doc = Document(self.meta["fps"])
        # The mesh and samples are already in the same Y-up basis.
        attr = dict(POSITION=doc.accessor(vertices, 34962, bounds=True),
                    NORMAL=doc.accessor(_normals(vertices, faces), 34962),
                    TEXCOORD_0=doc.accessor(uv, 34962))
        primitive = dict(attributes=attr, indices=doc.accessor(faces.ravel(), 34963))
        doc.doc["meshes"].append(dict(primitives=[primitive]))
        doc.doc["nodes"].append(dict(mesh=0, name="VAT"))
        doc.save(path / "mesh.glb", last=0)
        for name, array in (("position", self.position), ("direction", self.direction)):
            _exr(path / (name + ".exr"), array.reshape(-1, self.meta["width"], 4))
        self.meta.update(min=low.tolist(), max=high.tolist())
        (path / "vat.json").write_text(json.dumps(self.meta, allow_nan=False, indent=2) + "\n")


def write_sheet(take, path):
    count = sum(row["vertices"] for row in take.manifest["cloth"])
    frames = sum(1 for _ in take.ticks())
    samples = (take.array(k, "cloth", "P", width=3) for k in take.ticks())
    return _soft(path, samples, take.cloth_faces(), take.fps, frames, count)


def write(take, path):
    last, tracks = game_tracks(take, rigid_mesh)
    atlas = Atlas(len(tracks), last + 1, take.fps, False)
    vertices, indices, uv = [], [], []
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    rest_low, rest_high = low.copy(), high.copy()
    offset = 0
    for i, (_, (points, faces), start, scale, data) in enumerate(tracks.values()):
        p, q = game_poses(data)
        live = slice(start, start + len(p))
        atlas.position[live, i, :3] = p
        atlas.position[live, i, 3] = 1
        atlas.direction[live, i] = q
        local = points * scale
        # Keep small offsets intact even when the pivot is kilometres away.
        vertices.append(local)
        indices.append(faces + offset)
        uv.append(np.broadcast_to(atlas.uv[i], (len(points), 2)))
        offset += len(points)
        rest_low = np.minimum(rest_low, local.min(axis=0) + p[0])
        rest_high = np.maximum(rest_high, local.max(axis=0) + p[0])
        radius = np.linalg.norm(local, axis=1).max()
        low = np.minimum(low, p.min(axis=0) - radius)
        high = np.maximum(high, p.max(axis=0) + radius)
    atlas.meta.update(rest_min=rest_low.tolist(), rest_max=rest_high.tolist())
    atlas.save(path, np.vstack(vertices), np.vstack(indices), np.vstack(uv), low, high)


def cloth(source, target):
    """Export fixed triangle topology and sampled world positions from Blender."""
    from .take import _export

    return _export(source, target, _write_cloth)


def _write_cloth(source, path):
    with np.load(source, allow_pickle=False) as data:
        points, faces, fps = data["positions"], data["faces"], float(data["fps"])
    if (points.ndim != 3 or points.shape[2] != 3 or points.dtype.kind != "f"
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= points.shape[1]
            or not 0 < fps < np.inf):
        raise ValueError("Expected frames of XYZ positions, triangle indices and positive fps")
    return _soft(path, points, faces, fps, len(points), points.shape[1])


def _soft(path, points, faces, fps, frames, count):
    atlas = Atlas(count, frames, fps, True)
    for k, frame in enumerate(points):
        vertices = yup(frame).astype("<f4")
        atlas.position[k, :len(frame), :3] = vertices
        atlas.position[k, :len(frame), 3] = 1
        atlas.direction[k, :len(frame), :3] = _normals(vertices, faces)
    samples = atlas.position[:, :count, :3]
    atlas.save(path, samples[0], faces, atlas.uv, samples.min((0, 1)), samples.max((0, 1)))
