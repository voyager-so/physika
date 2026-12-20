# SPDX-License-Identifier: MIT OR Apache-2.0
"""Pack a take's orthographic Cycles renders and projected sparse grid moments."""
from fractions import Fraction
import json
from pathlib import Path
import re
import struct
import subprocess
import zlib

import numpy as np

from .publish import _export


def timeline(start, frames, stride, fade):
    # Consume extra source frames at the head. The final blend is followed
    # by the *next* head sample, including when the overlap is one frame.
    for i in range(frames):
        k = start + (fade + i) * stride
        j = i + fade - frames
        if j < 0:
            yield [(k, 1.)]
        else:
            t = (j + 1) / (fade + 1)
            yield [(k, 1 - t), (start + j * stride, t)]


def cells(take, k, name, *, bounds=False, temperature=False):
    keys = np.frombuffer(take.field(k, name, "keys"), "<i4").reshape(-1, 3)
    density = np.frombuffer(take.field(k, name, "density"), "<f4")
    if name.startswith("fire."):
        grid = take.manifest["grids"][name]
        if any(f["name"] == "front" for f in grid["fields"]):
            front = np.frombuffer(take.field(k, name, "front"), "<f4")
            density = density + (.12 / grid["h"]) * np.square(front).clip(0, 1)
    velocity = None if bounds else np.frombuffer(take.field(k, name, "vel"), "<f4").reshape(-1, 3)
    heat = None
    if temperature and name.startswith("fire."):
        heat = np.frombuffer(take.field(k, name, "temperature"), "<f4")
    for begin in range(0, len(density), 1 << 19):
        idx = np.flatnonzero(density[begin:begin + (1 << 19)] > 0) + begin
        if idx.size:
            xyz = keys[idx // 512] + np.stack((idx % 8, idx // 8 % 8, idx // 64 % 8), axis=1)
            yield xyz, density[idx], None if bounds else velocity[idx], heat[idx] - 293 if heat is not None else 0


def project(take, k, grids, center, span, side, temperature):
    """Integrate optical depth and its velocity and depth moments along +Y."""
    result = np.zeros((side, side, 5), np.float32)
    for name, h in grids.items():
        # Accumulate on the native lattice or the output lattice, whichever
        # is coarser. Resample moments before division to avoid edge halos.
        step = max(h, span / side)
        n = int(np.ceil(span / step)) + 4
        buf = np.zeros((n * n, 5), np.float32)
        origin = np.floor((center[[0, 2]] - span / 2) / step) - 1
        for xyz, density, velocity, heat in cells(take, k, name, temperature=temperature):
            x, z = (xyz[:, [0, 2]] * (h / step) - origin).T
            ix, iz = x.astype(int), z.astype(int)
            mass = density * h * (h / step)**2
            values = (1, velocity[:, 0], velocity[:, 2], xyz[:, 1] * h, heat)
            # Splat subpixel cells instead of rounding entire voxel columns
            # into one bin, which would stripe otherwise uniform smoke.
            for dx, wx in enumerate((1 - (x - ix), x - ix)):
                for dz, wz in enumerate((1 - (z - iz), z - iz)):
                    weight = mass * wx * wz
                    if weight.any():
                        indices = (iz + dz) * n + ix + dx
                        for i, value in enumerate(values):
                            np.add.at(buf[:, i], indices, weight * value)
        uv = (np.arange(side) + .5 - side / 2) * (span / side)
        x, z = (center[[0, 2], None] + uv) / step - origin[:, None]
        ix, iz = x.astype(int), z[::-1].astype(int)
        for dx, wx in enumerate((1 - (x - ix), x - ix)):
            for dz, wz in enumerate((1 - (z[::-1] - iz), z[::-1] - iz)):
                result += buf[(iz[:, None] + dz) * n + ix + dx] * (wz[:, None] * wx)[..., None]
    return result


def png(path, pixels):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    h, w, c = pixels.shape
    header = struct.pack(">2I5B", w, h, 8, {1: 0, 3: 2, 4: 6}[c], 0, 0, 0)
    rows = np.zeros((h, 1 + w*c), np.uint8)
    rows[:, 1:] = pixels.reshape(h, -1)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def export(take, path, blender, *, grid="8x8", size=2048, start=0, frames=None,
           stride=1, loop=False, crossfade=0, temperature=False, depth=False):
    match = re.fullmatch(r"([1-9][0-9]*)x([1-9][0-9]*)", grid)
    if not match:
        raise ValueError("Expected grid COLSxROWS")
    cols, rows = map(int, match.groups())
    side = size // max(cols, rows)
    if side < 8 or size > 8192 or size % max(cols, rows):
        raise ValueError("Size must divide into square tiles of at least 8 pixels and be at most 8192")
    if start < 0 or stride < 1 or crossfade < 0:
        raise ValueError("Expected nonnegative start and crossfade and positive stride")
    available = len(range(start, sum(1 for _ in take.ticks()), stride)) - crossfade
    if frames is None:
        frames = min(cols * rows, available)
    if not 0 <= crossfade < frames <= min(cols * rows, available):
        raise ValueError("Check frame range, grid capacity and extra crossfade samples")
    grids = {name: g["h"] for name, g in take.manifest["grids"].items()
             if re.fullmatch(r"(dust|fire)[.][0-9]+", name)}
    if not grids:
        raise ValueError("No smoke or fire grids in this take")
    fps = float(1 / Fraction(take.manifest["clock"]["spans"][0]["dt"])) / stride
    timing = list(timeline(start, frames, stride, crossfade))
    meta = dict(grid=[cols, rows], tile=side, frames=frames, fps=fps, start=start, stride=stride,
                loop=bool(loop or crossfade), crossfade=crossfade, order="top-left row-major",
                color_space="linear", format="UNORM8", beauty="premultiplied RGBA",
                normal="RGB * 2 - 1, right/up/toward camera",
                motion="(RG * 255 - 128) / 127 * motion_scale, tile UV/frame, right/up")
    return _export(take, path, lambda src, dst: bake(src, dst, blender, grids, timing, meta, temperature, depth))


def bake(take, dst, blender, grids, timing, meta, temperature, depth):
    from tempfile import mkdtemp

    # The enclosing publication transaction removes the whole staging tree.
    work = Path(mkdtemp(dir=dst.parent))
    side = meta["tile"]
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    sources = {}
    for pair in timing:
        for k, _ in pair:
            sources[k] = {}
            for name, h in grids.items():
                for xyz, _, _, _ in cells(take, k, name, bounds=True):
                    lo = np.minimum(lo, (xyz.min(0) - 1.5) * h)
                    hi = np.maximum(hi, (xyz.max(0) + 1.5) * h)
                    sources[k][name] = str((take.path / "vdb" / name / f"{k:06}.vdb").absolute())
    if not np.isfinite(lo).all():
        raise ValueError("No visible gas in selected frames")
    center = (lo + hi) / 2
    span = float(max((hi - lo)[[0, 2]]) * 1.1)
    meta.update(center_m=center.tolist(), width_m=span, view="+Y, Z up")
    if depth:
        meta["depth_y_m"] = [float(lo[1]), float(hi[1])]
    if temperature:
        meta["temperature_K"] = [293, 4000]
    job = work / "render.json"
    job.write_text(json.dumps(dict(sources=sources, spacing=grids, center=center.tolist(), span=span,
                                   length=float(hi[1]-lo[1]), side=side)))
    script = Path(__file__).with_name("flipbook_render.py")
    proc = subprocess.run([blender, "-b", "--factory-startup", "--disable-autoexec",
                           "--python-exit-code", "1", "-P", script, "--", job],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-1500:].decode(errors="replace"))
    cols, rows = meta["grid"]
    sheets = {}
    peak = 0.
    for i, pair in enumerate(timing):
        beauty = np.zeros((side, side, 4), np.float32)
        moments = np.zeros((side, side, 5), np.float32)
        for k, weight in pair:
            beauty += weight * np.load(work / f"{k}.npy")
            moments += weight * project(take, k, grids, center, span, side, temperature)
        mass = moments[..., :1]
        moments[..., 1:] /= np.maximum(mass, 1e-12)
        if not np.isfinite(beauty).all() or not np.isfinite(moments).all():
            raise ValueError("Non-finite gas render or grid values")
        motion = moments[..., 1:3] / (span * meta["fps"])
        peak = max(peak, float(np.max(np.abs(motion))))
        np.save(work / f"v{i}", motion)
        dy, dx = np.gradient(-np.expm1(-mass[..., 0]))
        normal = np.stack((-dx * side, dy * side, np.full_like(dx, 4)), -1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        maps = dict(beauty=beauty, normal=.5 + .5 * normal)
        if depth:
            maps["depth"] = (moments[..., 3:4] - lo[1]) / (hi[1] - lo[1])
        if temperature:
            maps["temperature"] = moments[..., 4:] / (4000 - 293)
        for name, values in maps.items():
            if name not in sheets:
                sheets[name] = np.zeros((rows, side, cols, side, values.shape[-1]), np.uint8)
            sheets[name][i // cols, :, i % cols] = np.rint(values.clip(0, 1) * 255)
    meta["motion_scale"] = peak or 1.
    vectors = sheets["motion"] = np.full((rows, side, cols, side, 3), 128, np.uint8)
    for i in range(meta["frames"]):
        v = np.load(work / f"v{i}.npy")
        vectors[i // cols, :, i % cols, :, :2] = np.rint(128 + 127 * v / meta["motion_scale"])
    dst.mkdir()
    for name, pixels in sheets.items():
        png(dst / (name + ".png"), pixels.reshape(rows * side, cols * side, -1))
    (dst / "flipbook.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
