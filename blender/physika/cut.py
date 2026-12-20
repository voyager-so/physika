# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare native rigid bodies and Fixed bonds from a closed mesh."""
import math
import struct
import subprocess
import tempfile

import numpy as np

from .schema import CUT, SURFACE, Error, FRACTURE as MATERIALS


def validate(material, count, strength, seed, detail, relief):
    if not isinstance(material, str) or material not in MATERIALS:
        raise Error("fracture", "unsupported", f"Unknown material {material!r}.",
                    "Choose from " + ", ".join(MATERIALS), path="material")
    if type(count) is not int or not CUT["count"]["min"] <= count <= CUT["count"]["max"]:
        raise ValueError("Fracture count must be an integer from 2 to 50000")
    if detail is not None and (type(detail) is not int or not 0 <= detail <= CUT["detail"]["max"]):
        raise ValueError("Fracture detail must be None or an integer from 0 to 6")
    if type(relief) not in (float, int) or not 0 <= relief <= CUT["relief"]["max"]:
        raise ValueError("Fracture relief must be a number from 0 to 2")
    try:
        value = None if isinstance(strength, (bool, str, bytes)) else float(strength)
        if value is not None and strength < 0:  # before rounding: a tiny negative becomes -0.0
            value = None
    except (TypeError, ValueError, ArithmeticError):  # ArithmeticError: overflow, Decimal NaN
        value = None
    if value is None or not (value >= 0 and math.isfinite(value)):
        raise ValueError("Fracture strength must be a finite nonnegative number")
    strength = value
    if type(seed) is not int or not CUT["seed"]["min"] <= seed <= CUT["seed"]["max"]:
        raise ValueError("Fracture seed must be an integer from 0 to 2147483647")
    return strength


def cells(engine, style, count, seed, positions, triangles):
    pieces, bonds = {}, []
    # Clip in solid-local coordinates. An offset mesh can otherwise lose
    # matching cut corners even in double precision. Ignore loose vertices.
    points = np.asarray(positions, dtype=np.float64)
    used = points[np.unique(triangles)]
    origin = (used.min(axis=0) + used.max(axis=0)) * .5
    points = points - origin
    # Spool the interchange so dense meshes do not also live in memory
    # as complete input and output strings alongside the parsed geometry.
    with tempfile.TemporaryFile("w+t") as request, tempfile.TemporaryFile("w+t") as response:
        print(style, count, seed, len(positions), len(triangles), file=request)
        for p in points:
            print(*p.tolist(), file=request)
        for tri in triangles:
            print(*tri, file=request)
        request.seek(0)
        result = subprocess.run([engine, "--fracture"], stdin=request, stdout=response,
                                stderr=subprocess.PIPE, text=True)
        if result.returncode:
            raise ValueError(result.stderr.strip() or "Fracture engine failed")
        response.seek(0)
        for line in response:
            tag, idx, *values = line.split()
            if tag == "bond":
                bonds.append((int(idx), int(values[0]), float(values[1]), tuple(map(float, values[2:]))))
                continue
            volume, n = float(values[0]), int(values[1])
            # Preserve cutter precision until the shard origin has been
            # subtracted. Large local offsets can swallow a cut in float32.
            vertices = np.asarray(values[2:2+3*n], dtype=np.float64).reshape(n, 3)
            indices = iter(map(int, values[2+3*n:]))
            faces = list(zip(indices, indices, indices, indices))
            center = vertices.mean(axis=0)
            pieces[int(idx)] = volume, center, vertices, faces
    if len(pieces) < 2 or not bonds or any(a not in pieces or b not in pieces for a, b, _, _ in bonds):
        raise ValueError("No connected fracture cells. Try a different seed or more sites")
    return pieces, bonds, origin, points


def match(pieces, bonds, neighbours):
    """Copy one tessellation across each common patch, including holes."""
    lookup = {i: {tuple(p): j for j, p in enumerate(points)}
              for i, (_, _, points, _) in pieces.items()}
    remaining = {i: sum(t < 0 for t, *_ in faces) for i, (_, _, _, faces) in pieces.items()}
    for a, b, _, _ in bonds:
        left, right = lookup[a], lookup[b]
        common = left.keys() & right.keys()
        if len(common) < 3:
            continue
        remap = {left[p]: right[p] for p in common}
        ids = set(remap.values())
        src, dst = pieces[a][3], pieces[b][3]
        reverse = [(-1, remap[x], remap[z], remap[y]) for t, x, y, z in src
                   if t < 0 and x in remap and y in remap and z in remap]
        slots = [k for k, (t, x, y, z) in enumerate(dst)
                 if t < 0 and x in ids and y in ids and z in ids]
        if len(reverse) == len(slots) and boundary(reverse) == boundary(dst[k] for k in slots):
            if neighbours:
                neighbours[a].append(b)
                neighbours[b].append(a)
                for k, (t, x, y, z) in enumerate(src):
                    if t < 0 and x in remap and y in remap and z in remap:
                        src[k] = (-len(neighbours[a]), x, y, z)
                reverse = [(-len(neighbours[b]), x, y, z) for _, x, y, z in reverse]
            remaining[a] -= len(slots)
            remaining[b] -= len(slots)
            for k, tri in zip(slots, reverse):
                dst[k] = tri
    # A T-junction or different clipping boundary cannot be safely displaced.
    # Reject before creating any pieces to keep the intact surface closed.
    if any(remaining.values()):
        raise ValueError("Cut boundaries disagree. Change the fracture seed or simplify the source mesh")


def boundary(faces):
    edges = set()
    for _, a, b, c in faces:
        for x, y in ((a, b), (b, c), (c, a)):
            if (y, x) in edges:
                edges.remove((y, x))
            else:
                edges.add((x, y))
    return edges


def surfaces(engine, pieces, bonds, positions, triangles, material, detail, relief):
    """Match opposite patches before refinement. Never displace collision hulls."""
    if detail is None:
        count = sum(len(p[3]) for p in pieces.values())
        detail = max(1, min(5, 1 + int(math.log(6_000_000 / (6 * count), 4))))
    neighbours = {i: [] for i in pieces} if material == "glass" else {}
    if not (detail and relief) and not neighbours:
        return {}, {}, None
    match(pieces, bonds, neighbours)
    skin = np.asarray(positions, dtype=np.float64)[triangles]
    low, high = skin.min(axis=(0, 1)), skin.max(axis=(0, 1))
    span = high - low
    if not (detail and relief):
        flat = {i: (np.asarray(v), np.asarray(v), np.asarray(f, np.int32))
                for i, (_, _, v, f) in pieces.items()}
        return flat, neighbours, span

    size = min(min(span), (sum(p[0] for p in pieces.values()) / len(pieces)) ** (1 / 3))
    profile = SURFACE[material]
    axis = span.argmin() if material == "glass" else span.argmax()
    with tempfile.TemporaryFile() as request, tempfile.TemporaryFile() as response:
        request.write(struct.pack("<3i12d", detail, len(skin), len(pieces), size, profile["depth"] * relief,
                                  profile["frequency"], profile["roughness"], profile.get("grain", 0.),
                                  *((low + high) * .5), *np.eye(3)[axis], span[axis] * .5))
        request.write(skin.tobytes())
        for _, _, vertices, faces in pieces.values():
            request.write(struct.pack("<2i", len(vertices), len(faces)))
            request.write(np.asarray(vertices, "<f8").tobytes())
            request.write(np.asarray(faces, "<i4").tobytes())
        request.seek(0)
        result = subprocess.run([engine, "--surface"], stdin=request, stdout=response, stderr=subprocess.PIPE)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace") or "Surface generation failed")
        response.seek(0)
        meshes = {}
        for i in pieces:
            n, t = struct.unpack("<2i", response.read(8))
            rest, xyz = np.frombuffer(response.read(48*n), "<f8").reshape(2, n, 3)
            faces = np.frombuffer(response.read(16*t), "<i4").reshape(t, 4)
            meshes[i] = rest, xyz, faces
        return meshes, neighbours, span
