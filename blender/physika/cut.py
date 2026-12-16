# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare native rigid bodies and Fixed bonds from a closed mesh."""
import math
import subprocess
import tempfile

from .schema import CUT, Error, FRACTURE as MATERIALS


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


def cells(engine, style, count, seed, positions, triangles, vector):
    pieces, bonds = {}, []
    # Spool the interchange so dense meshes do not also live in memory
    # as complete input and output strings alongside the parsed geometry.
    with tempfile.TemporaryFile("w+t") as request, tempfile.TemporaryFile("w+t") as response:
        print(style, count, seed, len(positions), len(triangles), file=request)
        for p in positions:
            print(*p, file=request)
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
                bonds.append((int(idx), int(values[0]), float(values[1])))
                continue
            volume, n = float(values[0]), int(values[1])
            coords = iter(map(float, values[2:2+3*n]))
            vertices = [vector(v) for v in zip(coords, coords, coords)]
            indices = iter(map(int, values[2+3*n:]))
            faces = list(zip(indices, indices, indices, indices))
            center = sum(vertices, vector((0, 0, 0))) / n
            pieces[int(idx)] = volume, center, vertices, faces
    if len(pieces) < 2 or not bonds or any(a not in pieces or b not in pieces for a, b, _ in bonds):
        raise ValueError("No connected fracture cells. Try a different seed or more sites")
    return pieces, bonds
