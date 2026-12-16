# SPDX-License-Identifier: MIT OR Apache-2.0
"""Export the take in a separate pass. Frame 1 is the initial pose."""

import struct
import subprocess
import tempfile

import numpy as np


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
        x, y, z = (np.asarray(angles) * 0.5).T
        cx, cy, cz = np.cos([x, y, z])
        sx, sy, sz = np.sin([x, y, z])
        quats = np.column_stack(
            (
                sx * cy * cz - cx * sy * sz,
                cx * sy * cz + sx * cy * sz,
                cx * cy * sz - sx * sy * cz,
                cx * cy * cz + sx * sy * sz,
            )
        )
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
            data.write(struct.pack("<III", len(births), len(poses), len(chips)))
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
        subprocess.run(["physika-abc", path], stdin=data, check=True)
