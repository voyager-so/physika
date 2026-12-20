# SPDX-License-Identifier: MIT OR Apache-2.0
"""Export the take in a separate pass. Frame 1 is the initial pose."""

from pathlib import Path
import os
import struct
import subprocess
import tempfile

import numpy as np


def chip_rotations(angles):
    x, y, z = (np.asarray(angles) * 0.5).T
    cx, cy, cz = np.cos([x, y, z])
    sx, sy, sz = np.sin([x, y, z])
    return np.column_stack(
        (
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        )
    )


def usd(take, path):
    from pxr import Gf, Tf, Usd, UsdGeom, Vt

    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetFramesPerSecond(take.fps)
    stage.SetTimeCodesPerSecond(take.fps)
    stage.SetStartTimeCode(1)
    active = {}
    instancer = None
    for k, births, poses, chips in take.frames():
        frame = k + 1
        for i, (name, points, faces) in enumerate(take.surfaces(k)):
            mesh = UsdGeom.Mesh.Define(stage, f"/World/Surfaces/Surface_{i}_{Tf.MakeValidIdentifier(name)}")
            mesh.GetPrim().SetDisplayName(name)
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(points), frame)
            mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()), frame)
            mesh.CreateFaceVertexCountsAttr().Set([3] * len(faces), frame)
        for i, (name, phase, xyz, velocity, radii, ids) in enumerate(take.liquid_points(k)):
            points = UsdGeom.Points.Define(stage, f"/World/Particles/{phase}_{i}_{Tf.MakeValidIdentifier(name)}")
            points.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz), frame)
            points.CreateVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(velocity), frame)
            points.CreateIdsAttr().Set(Vt.Int64Array.FromNumpy(ids.view("<i8")), frame)
            points.CreateWidthsAttr().Set(Vt.FloatArray.FromNumpy((2*radii).astype("f")), frame)
        for i in active.keys() - poses.keys():
            active.pop(i)[0].CreateVisibilityAttr().Set("invisible", frame)
        for i, (name, points, faces) in births.items():
            mesh = UsdGeom.Mesh.Define(stage, f"/World/{Tf.MakeValidIdentifier(name)}_{i}")
            mesh.GetPrim().SetDisplayName(name)
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
            mesh.CreateFaceVertexCountsAttr([3] * len(faces))
            if k:
                mesh.CreateVisibilityAttr().Set("invisible", 1)
            mesh.CreateVisibilityAttr().Set("inherited", frame)
            active[i] = mesh, mesh.AddTranslateOp(), mesh.AddOrientOp()
        for i, (p, q) in poses.items():
            _, translate, orient = active[i]
            translate.Set(Gf.Vec3d(*map(float, p)), frame)
            orient.Set(Gf.Quatf(float(q[3]), *map(float, q[:3])), frame)
        if not chips:
            continue
        if not instancer:
            instancer = UsdGeom.PointInstancer.Define(stage, "/World/Chips")
            for shape, name in [
                (UsdGeom.Sphere, "Concrete"),
                (UsdGeom.Cube, "Wood"),
                (UsdGeom.Cylinder, "Glass"),
            ]:
                proto = shape.Define(stage, "/World/Chips/" + name)
                instancer.CreatePrototypesRel().AddTarget(proto.GetPath())
            if k:
                instancer.CreateVisibilityAttr().Set("invisible", 1)
                instancer.GetVisibilityAttr().Set("inherited", frame)
        positions, angles, scales, materials = zip(*chips.values())
        quats = chip_rotations(angles)
        instancer.CreateIdsAttr().Set(list(chips), frame)
        instancer.CreateProtoIndicesAttr().Set(list(materials), frame)
        instancer.CreatePositionsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(positions)), frame)
        instancer.CreateScalesAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(scales)), frame)
        instancer.CreateOrientationsAttr().Set(Vt.QuathArray.FromNumpy(quats.astype(np.float16)), frame)
    stage.SetEndTimeCode(frame)
    stage.GetRootLayer().Save()


def alembic(take, path):
    # Stream local topology at birth, then world poses and points. The SDK
    # handles Ogawa storage and compression outside the engine process.
    with tempfile.TemporaryFile() as data:
        data.write(struct.pack("<d", take.fps))
        for k, births, poses, chips in take.frames():
            surfaces = list(take.surfaces(k))
            layers = list(take.liquid_points(k))
            data.write(struct.pack("<5I", len(births), len(poses), len(chips), len(surfaces), len(layers)))
            for name, phase, xyz, velocity, radii, ids in layers:
                label = "".join(c if c.isascii() and c.isalnum() else "_" for c in phase+"_"+name).encode()
                data.write(struct.pack("<II", len(label), len(ids)))
                data.write(label)
                data.write(ids.astype("<u8", copy=False).tobytes())
                data.write(xyz.astype("<f4", copy=False).tobytes())
                data.write(velocity.astype("<f4", copy=False).tobytes())
                data.write((2*radii).astype("<f4").tobytes())
            for name, points, faces in surfaces:
                label = "".join(c if c.isascii() and c.isalnum() else "_" for c in name).encode()
                data.write(struct.pack("<III", len(label), len(points), len(faces)))
                data.write(label)
                data.write(points.astype("<f4", copy=False).tobytes())
                data.write(faces[:, ::-1].astype("<i4").tobytes())
            for i, (name, points, faces) in births.items():
                label = "".join(c if c.isascii() and c.isalnum() else "_" for c in name).encode()
                data.write(struct.pack("<QIII", i, len(label), len(points), len(faces)))
                data.write(label)
                data.write(points.astype("<f4").tobytes())
                data.write(faces[:, ::-1].astype("<i4").tobytes())
            for i, (p, q) in poses.items():
                data.write(struct.pack("<Q7f", i, *p, *q))
            for i, (p, angles, scale, material) in chips.items():
                data.write(struct.pack("<Q4f", i, *p, 2 * max(scale)))
        data.seek(0)
        helper = Path(__file__).with_name("physika-abc.exe" if os.name == "nt" else "physika-abc")
        subprocess.run([helper, path], stdin=data, check=True)


def yup(values):
    return values[:, [0, 2, 1]] * np.array([1, 1, -1], dtype="f")


def game_tracks(take, mesh):
    """Collect contiguous live samples and geometry for Y-up, metre-based exports."""
    tracks = {}
    prototypes = {}
    last = -1
    for last, births, poses, chips in take.frames():
        for i, (name, points, faces) in births.items():
            tracks[i] = (
                f"{name}_{i}",
                mesh(points, faces),
                last,
                np.ones(3),
                bytearray(),
            )
        for i, (p, q) in poses.items():
            tracks[i][-1].extend(struct.pack("<7f", *p, *q))
        if chips:
            positions, angles, scales, materials = zip(*chips.values())
            for i, p, q, scale, material in zip(
                chips, positions, chip_rotations(angles), scales, materials
            ):
                key = ("Chip", i)
                if key not in tracks:
                    if material not in prototypes:
                        prototypes[material] = mesh(*chip_mesh(material))
                    tracks[key] = (
                        f"Chip_{i}",
                        prototypes[material],
                        last,
                        scale[[0, 2, 1]],
                        bytearray(),
                    )
                tracks[key][-1].extend(struct.pack("<7f", *p, *q))

    return last, tracks


def game_poses(data):
    samples = np.frombuffer(data, "<f4").reshape(-1, 7)
    p = yup(samples)
    q = samples[:, [3, 5, 4, 6]]
    q[:, 2] *= -1
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    # Choose a continuous quaternion hemisphere, including across 180 degrees.
    flips = (q[1:] * q[:-1]).sum(axis=1) < 0
    q[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
    return p, q


def chip_mesh(material):
    # Unit-radius aggregate, box splinter or cylindrical glass chip.
    if material == 0:
        points = np.vstack((np.eye(3), -np.eye(3)))
        faces = [(0, 1, 2), (1, 3, 2), (3, 4, 2), (4, 0, 2)]
        return points, np.array(faces + [(b, a, 5) for a, b, _ in faces])
    n = 4 if material == 1 else 8
    ring = np.arange(n) * (2 * np.pi / n) + np.pi / n
    radius = np.sqrt(2) if n == 4 else 1
    points = [
        (radius * np.cos(a), radius * np.sin(a), z) for z in (-1, 1) for a in ring
    ]
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.extend([(i, j, j + n), (i, j + n, i + n)])
    for i in range(1, n - 1):
        faces.extend([(0, i + 1, i), (n, n + i, n + i + 1)])
    return np.array(points), np.array(faces)
