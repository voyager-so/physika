# SPDX-License-Identifier: GPL-3.0-or-later
"""Read committed take columns in host order without changing pose precision."""
import numpy as np

from .identity import check_slots


def motion(reader, scene, roots, objects, frames):
    manifest = reader.manifest
    check_slots(scene, manifest["slots"], roots)
    if manifest["up"] != "+Z" or manifest["origin"] != [0, 0, 0] or manifest["units"] != "SI":
        raise ValueError("Expected a Blender-frame take")
    if list(reader.ticks()) != list(range(frames)):
        raise ValueError("Incomplete rigid take")
    pieces = {item["key"]: item["piece"] for item in manifest["objects"] if item["piece"] != "0"}
    keys = dict(zip(roots, manifest["slots"]))
    expected = np.array([pieces[keys[obj]] for obj in objects], dtype="<u8")
    indices = (expected & ((1 << 48) - 1)).astype(np.intp)
    poses = np.empty((frames, len(objects), 7), dtype=np.float32)
    signs = np.ones(len(objects), dtype=np.int8)
    for k, pose in enumerate(poses):
        def column(name, dtype, width):
            return np.frombuffer(reader.column(k, "pieces", name), dtype).reshape(-1, width)[indices]

        if not np.array_equal(column("id", "<u8", 1).ravel(), expected):
            raise ValueError("Inconsistent piece ids")
        pose[:, :3] = column("P", "<f4", 3)
        pose[:, 3:] = column("orient", "<f4", 4)
        if not np.isfinite(pose).all():
            raise ValueError("Engine returned non-finite motion")
        q = pose[:, 3:]
        if not np.allclose(np.einsum("ij,ij->i", q, q), 1, atol=1e-4, rtol=0):
            raise ValueError("Engine returned invalid rotations")
        if k:
            signs[np.einsum("ij,ij->i", q, previous) < 0] *= -1
        previous = q.copy()
        q *= signs[:, None]
    return poses
