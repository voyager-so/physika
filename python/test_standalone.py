# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run with the installed wheel, in isolated mode."""

from pathlib import Path
import tempfile
import sys
import numpy as np
import physika as pk


def test(root):
    assert "bpy" not in sys.modules
    scene = pk.Scene(fps=23.976)
    scene.box("floor", (10, 10, 0.2), position=(0, 0, -0.1), static=True)
    body = scene.box("block", position=(0, 0, 1.4))
    scene.bake(root / "uncut.vsim", frames=2, threads=1)
    assert scene.fracture(body, count=8, strength=0.00001)["bonds"]
    scene.debris(body)
    scene.smoke(body, voxel=0.2)
    assert scene.intent()[1]["voxel"] == 0.2
    assert scene.remove("smoke", "block") and not scene.remove("smoke", "block")
    try:
        scene.debris(body, amont=1)
    except pk.Error as e:
        assert e.code == "debris.unknown_key" and "amount" in str(e)
    else:
        raise AssertionError("Unknown key accepted")
    take = scene.bake(root / "full.vsim", frames=24, checkpoint_every=12, threads=2)
    assert take.fps == 23.976
    assert len(take.poses(0)) == len(dict(take.meshes())) == len(scene.bodies)
    assert take.inspect()["report"]["chips"] > 0
    try:
        pk.resume(take.path, root / "resume.vsim", tick=11)
    except pk.Error as exc:
        assert exc.code == "cli.resume" and not (root / "resume.vsim").exists()
    else:
        raise AssertionError("Resumed without a checkpoint")
    resumed = pk.resume(take.path, root / "resume.vsim", tick=12, threads=1)
    for k in take.ticks():
        assert resumed.index(k) == take.index(k)
    assert min(p[2] for p, _ in take.poses(23).values() if p[2] > 0) < 1.4
    scene.smoke(body, voxel=0.2)
    dust = scene.bake(root / "dust.vsim", frames=18, threads=1)
    assert dust.field(17, "dust.0", "density")
    check_usd(resumed, root / "cut.usdc")
    check_concurrent_publish(resumed, root / "race.usdc")
    scene = pk.Scene()
    scene.box("Floor", (12, 12, 0.25), static=True, position=(0, 0, -0.125))
    wall = scene.box("Wall", (2, 0.25, 1), position=(0, 0, 0.5), mass=1200)
    scene.sphere("Ball", radius=0.4, position=(0, 0, 3), mass=300)
    scene.fracture(wall, material="stone", mode="impact", strength=0.1, min_size=0.2)
    scene.debris(wall, amount=0.25)
    impact = scene.bake(root / "impact.vsim", frames=36, threads=1, checkpoint_every=20)
    assert len(impact.poses(35)) > 3
    restored = pk.resume(impact.path, root / "restored.vsim", tick=20, threads=2)
    assert restored.index(35) == impact.index(35)
    check_usd(restored, root / "impact.usda")
    print("Standalone bake, effects, resume and USD passed")


def check_concurrent_publish(take, target):
    from unittest.mock import patch

    def competing_writer(take, staged):
        staged.write_bytes(b"complete")
        target.write_bytes(b"other writer")

    with patch("physika.formats.usd", competing_writer):
        try:
            take.export(target)
        except pk.Error as exc:
            assert isinstance(exc.__cause__, FileExistsError)
        else:
            raise AssertionError("Replaced a concurrent export")
    assert target.read_bytes() == b"other writer"


def check_usd(take, path):
    from pxr import Usd, UsdGeom

    take.export(path)
    try:
        take.export(path)
    except pk.Error as exc:
        assert isinstance(exc.__cause__, FileExistsError)
    else:
        raise AssertionError("Overwrote an existing export")
    stage = Usd.Stage.Open(str(path))
    assert stage.GetTimeCodesPerSecond() == take.fps
    assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1
    meshes = {
        int(p.GetName().rsplit("_", 1)[1]): UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)
    }
    for k, _, poses, chips in take.frames():
        visible = {i for i, m in meshes.items() if m.ComputeVisibility(k + 1) != "invisible"}
        assert poses.keys() == visible
        for i, (p, q) in poses.items():
            ops = meshes[i].GetOrderedXformOps()
            assert np.allclose(ops[0].Get(k + 1), p)
            quat = ops[1].Get(k + 1)
            assert np.allclose([*quat.GetImaginary(), quat.GetReal()], q)
        if chips:
            inst = UsdGeom.PointInstancer.Get(stage, "/World/Chips")
            assert list(inst.GetIdsAttr().Get(k + 1)) == list(chips)
            assert np.allclose(inst.GetPositionsAttr().Get(k + 1), [c[0] for c in chips.values()])


with tempfile.TemporaryDirectory() as tmp:
    test(Path(tmp))
