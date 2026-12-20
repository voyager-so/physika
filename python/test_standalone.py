# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run with the installed wheel, in isolated mode."""

from pathlib import Path
import os
import tempfile
import json
import sys
import numpy as np
import physika as pk


def force_programs(root):
    assert "scene.bake(" in pk.help("bake")["example"]
    for module in ("rigid", "box", "float_box", "force", "fire", "smoke", "fracture", "debris", "cloth", "liquid"):
        assert pk.help(module)["example"].startswith("scene.")
    assert "export_vdb" in pk.help("export-vdb")["example"]
    assert "gas_skipped" in pk.help("fire")["export"]
    assert pk.help("smoke")["status"] == "Preview" and pk.help("smoke")["known_differences"]
    assert pk.help("fire")["status"] == "Preview" and pk.help("fire")["known_differences"]
    cloth = pk.help("cloth")
    assert "mesh.glb" in cloth["export"]
    assert "Custom Volume" in cloth["blender_pressure"]
    assert "Constant normal load" in cloth["parameters"]["pressure"]["description"]
    scene = pk.Scene(gravity=(0, 0, 0), fps=10, substeps=2)
    material = pk.Material(linear_damping=0, angular_damping=0)
    a = scene.box("a", position=(0, 0, 0), velocity=(1, 0, 0), material=material)
    b = scene.box("b", position=(4, 0, 0), velocity=(-1, 0, 0), material=material)
    scene.force([a, b], "-p.velocity", name="drag")
    scene.force(a, "inputs.center - p.position", inputs={"center": (0, 2, 0)}, name="attract")
    scene.force(a, "float3(0, 0, max(0, inputs.height - p.position.z))",
                inputs={"height": 3}, name="buoyancy")
    scene.force([a, b], "p.id == bodies.a.id ? bodies.b.position-p.position : bodies.a.position-p.position",
                name="spring", bodies={"a": a, "b": b})
    scene.force(b, "cross(float3(0,0,1), p.velocity) * length(p.velocity)",
                torque="float3(0,0,p.dt + p.time)", name="vortex")
    one = scene.bake(root / "forces.vsim", frames=5, threads=1, checkpoint_every=2)
    many = scene.bake(root / "parallel.vsim", frames=5, threads=4)
    restart = pk.resume(root / "forces.vsim", root / "continued.vsim", tick=2, threads=3)
    v = one.array(1, "pieces", "v", width=3)
    assert v[0, 0] > 1 and v[0, 1] > 0 and v[0, 2] > 0
    assert v[1, 0] < -1 and v[1, 1] < 0 and one.array(1, "pieces", "w", width=3)[1, 2] > 0
    for tick in range(5):
        for col in ("v", "w", "P", "orient"):
            expected = one.column(tick, "pieces", col)
            assert expected == many.column(tick, "pieces", col) == restart.column(tick, "pieces", col)
    assert scene.remove("force", "drag")
    joint = pk.Scene(gravity=(0, 0, 0))
    support = joint.box("support", static=True, position=(0, 0, -2))
    rotor = joint.box("rotor", angular_velocity=(0, 0, 2))
    joint.joint("bearing", support, rotor, position=(0, 0, 0), break_torque=1)
    take = joint.bake(root / "torque.vsim", frames=2, threads=1)
    assert take.array(1, "links", "broken", "<i8")[0] == 1
    assert abs(take.array(1, "events", "angular_impulse", width=3)[0,2]) > .3
    assert np.max(np.abs(take.array(1, "events", "linear_impulse", width=3))) < 1e-5


def read_glb(path):
    import json
    import struct

    raw = path.read_bytes()
    magic, version, size, length, kind = struct.unpack_from("<4sIII4s", raw)
    assert (magic, version, size, kind) == (b"glTF", 2, len(raw), b"JSON")
    doc = json.loads(raw[20:20 + length])
    assert struct.unpack_from("<I4s", raw, 20 + length) == (len(raw) - 28 - length, b"BIN\0")

    def values(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = {5126: "<f4", 5125: "<u4"}[a["componentType"]]
        offset = 28 + length + view["byteOffset"]
        return np.frombuffer(raw, dtype, view["byteLength"] // 4, offset).reshape(a["count"], -1)

    return doc, values


def check_normals(root):
    from physika import gltf, vat

    for size in (1e-12, 1e10):
        vertices = np.array([[0, 0, 0], [size, 0, 0], [0, size, 0]], "f")
        assert np.allclose(gltf._normals(vertices, np.array([[0, 1, 2]])), [0, 0, 1])

    class Crease:
        fps = 24

        def frames(self):
            # Two triangles meet at a shallow angle, a third at a right angle.
            points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .2], [0, 0, 1]], "f")
            faces = np.array([[0, 1, 2], [2, 1, 3], [1, 0, 4]])
            yield 0, {1: ("Piece", points, faces)}, {1: ((0, 0, 0), (0, 0, 0, 1))}, {}

    gltf.write(Crease(), root / "crease.glb")
    vat.write(Crease(), root / "crease.vat")
    for path in (root / "crease.glb", root / "crease.vat/mesh.glb"):
        doc, values = read_glb(path)
        primitive = doc["meshes"][0]["primitives"][0]
        attrs = primitive["attributes"]
        normals = values(attrs["NORMAL"])
        assert normals.shape == values(attrs["POSITION"]).shape == (7, 3)
        assert np.allclose(np.linalg.norm(normals, axis=1), 1)
        n = normals[values(primitive["indices"]).ravel()]
        assert np.allclose(n[6:], [0, 0, -1])
        assert np.allclose(n[0], [0, 1, 0])
        average = np.array([-.2, 2, .2])
        assert np.allclose(n[1:5], average / np.linalg.norm(average))
        if "TEXCOORD_0" in attrs:
            assert np.allclose(values(attrs["TEXCOORD_0"]), np.full((7, 2), .5))


def check_glb(take, path):
    import subprocess
    import json

    command = "import sys, physika_cli; sys.exit(physika_cli.main())"
    args = [sys.executable, "-I", "-c", command, "export", str(take.path), "--gltf", str(path), "--json"]
    assert json.loads(subprocess.check_output(args))["ok"]
    doc, values = read_glb(path)
    assert "extensionsRequired" not in doc
    animation, = doc["animations"]
    tracks = {}
    for channel in animation["channels"]:
        target = channel["target"]
        sampler = animation["samplers"][channel["sampler"]]
        ticks = values(sampler["input"]).ravel() * take.fps
        assert np.allclose(ticks, ticks.round())
        tracks[target["node"], target["path"]] = ticks.round(), values(sampler["output"])
    nodes = {n["name"]: i for i, n in enumerate(doc["nodes"])}

    def sample(node, prop, k):
        if (node, prop) not in tracks:
            return np.asarray(doc["nodes"][node][prop])
        times, samples = tracks[node, prop]
        return samples[max(0, np.searchsorted(times, k, side="right") - 1)]

    labels = {}
    for k, births, poses, chips in take.frames():
        labels.update({i: f"{name}_{i}" for i, (name, _, _) in births.items()})
        for i, label in labels.items():
            node = nodes[label]
            assert (sample(node, "scale", k).max() > 0.5) == (i in poses)
            if i in poses:
                (x, y, z), (a, b, c, w) = poses[i]
                assert np.allclose(sample(node, "translation", k), [x, z, -y])
                assert np.isclose(abs(sample(node, "rotation", k) @ [a, c, -b, w]), 1)
        for i, (p, _, _, _) in chips.items():
            node = nodes[f"Chip_{i}"]
            assert np.allclose(sample(node, "translation", k), [p[0], p[2], -p[1]])


def check_instances(path):
    from physika.gltf import write

    class Static:
        fps = 24

        def frames(self):
            chips = {i: (np.array([i, 2, 3]), np.zeros(3), np.ones(3), 0) for i in range(100)}
            for k in range(3):
                yield k, {}, {}, chips

    write(Static(), path)
    doc, values = read_glb(path)
    animation, = doc["animations"]
    assert animation["name"] == "Physika"
    assert np.allclose(values(animation["samplers"][0]["input"]).ravel(), [0, 2 / Static.fps])
    node, = doc["nodes"]
    attrs = node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]
    assert np.array_equal(values(attrs["TRANSLATION"]), [[i, 3, -2] for i in range(100)])


def check_flipbook(root):
    from physika.flipbook import export, project, timeline
    from types import SimpleNamespace
    from unittest.mock import patch
    import json

    # A single voxel moving right and up, with an empty first frame.
    def field(k, name, key):
        data = np.zeros((512, 3), "<f4")
        data[0] = (2, 0, 1)
        return {"keys": np.zeros(3, "<i4"), "density": data[:, 0].copy() * k,
                "vel": data}[key].tobytes()

    grids = {"dust.0": {"h": 1.}}
    take = SimpleNamespace(manifest={"grids": grids, "clock": {"spans": [{"dt": "1/24"}]}},
                           field=field, ticks=lambda: iter(range(4)), path=root)
    assert list(timeline(3, 3, 2, 1)) == [[(5, 1.)], [(7, 1.)], [(9, .5), (3, .5)]]
    p = project(take, 1, {"dust.0": 1.}, np.zeros(3), 5, 5, False)
    np.testing.assert_allclose(p[2, 2], [2, 4, 2, 0, 0])

    def render(args, **kwargs):
        job = args[-1]
        spec = json.loads(job.read_text())
        assert spec["spacing"] == {"dust.0": 1.}
        for k in spec["sources"]:
            np.save(job.parent / k, np.zeros((16, 16, 4), np.float32))
        return SimpleNamespace(returncode=0)

    with patch("physika.flipbook.subprocess.run", render):
        path = export(take, root / "atlas", "blender", grid="2x1", size=32, stride=2, depth=True)
    meta = json.loads((path / "flipbook.json").read_text())
    assert meta["frames"] == 2 and meta["fps"] == 12 and meta["motion_scale"] > 0
    for sheet in ("beauty", "motion", "normal", "depth"):
        assert (path / (sheet + ".png")).read_bytes().startswith(b"\x89PNG")


    # An isolated half-strength sheet has the same optical depth at both pitches.
    def fire_field(k, name, key):
        if key == "front":
            return np.array([.5] + [0.] * 511, "<f4").tobytes()
        return field(0, name, key)

    take.field = fire_field
    for h in (.01, .02):
        grids["fire.0"] = {"h": h, "fields": [{"name": "front"}]}
        p = project(take, 0, {"fire.0": h}, np.zeros(3), 5*h, 5, False)
        np.testing.assert_allclose(p[2, 2], [.03, .06, .03, 0, 0], rtol=1e-6)


def check_vat(take, root):
    import json
    import subprocess
    from physika.vat import Atlas

    def export(source, name):
        path = root / name
        cmd = "import sys,physika_cli;sys.exit(physika_cli.main())"
        args = [sys.executable, "-I", "-c", cmd, "export", str(source), "--vat", str(path), "--json"]
        assert json.loads(subprocess.check_output(args))["ok"]
        meta = json.loads((path / "vat.json").read_text())
        doc, values = read_glb(path / "mesh.glb")
        attrs = doc["meshes"][0]["primitives"][0]["attributes"]
        assert len(values(attrs["POSITION"])) == len(values(attrs["TEXCOORD_0"]))

        def pixels(name):
            raw = (path / name).read_bytes()
            assert raw[:4] == bytes.fromhex("762f3101")
            h = meta["frames"] * meta["rows"]
            w = meta["width"]
            data = np.frombuffer(raw, "<f4", offset=len(raw) - h * (8 + 16 * w))
            return data.reshape(h, -1)[:, 2:].reshape(h, 4, w)[:, ::-1].transpose(0, 2, 1)

        return meta, pixels("position.exr"), pixels("direction.exr")

    meta, p, q = export(take.path, "impact.vat")
    ids = {}
    for k, births, poses, chips in take.frames():
        for key in [*births, *(("chip", i) for i in chips)]:
            ids.setdefault(key, len(ids))
        assert np.count_nonzero(p[k, :, 3]) == len(poses) + len(chips)
        for key, ((x, y, z), (a, b, c, d)) in poses.items():
            i = ids[key]
            assert np.array_equal(p[k, i], [x, z, -y, 1])
            assert abs(abs(q[k, i] @ [a, c, -b, d]) - 1) < 1e-5
    assert meta["count"] == len(ids)
    points = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype="f")
    source = root / "cloth.npz"
    np.savez(source, positions=np.vstack([points, points + 1]), faces=[[0, 1, 2]], fps=30)
    meta, p, q = export(source, "cloth.vat")
    assert meta["soft"] and np.array_equal(p[1, 2], [1, 1, -2, 1])
    assert np.array_equal(q[1, 0, :3], [0, 1, 0])
    # A 0.2 mm edge would collapse if translated to 4096 m before float32 storage.
    from physika.vat import write

    class Distant:
        fps = 24

        def frames(self):
            mesh = ("Tiny", points[0] * 0.0002, np.array([[0, 1, 2]]))
            yield 0, {1: mesh}, {1: ((4096, 0, 0), (0, 0, 0, 1))}, {}

    path = root / "tiny.vat"
    write(Distant(), path)
    doc, values = read_glb(path / "mesh.glb")
    vertices = values(doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    assert vertices[1, 0] - vertices[0, 0] == np.float32(0.0002)
    atlas = Atlas(20181, 2, 24, False)
    assert atlas.meta["rows"] == 3 and np.allclose(atlas.uv[-1] * (6727, 3), [6726.5, 2.5])


def test(root):
    force_programs(root)
    # A one-metre box can sit a long way from its local origin. Its two
    # x coordinates coincide in float32 until the local offset is removed.
    unit = pk.Scene().box("unit")
    offset = np.array([2**24 + .5, 0, 0])
    hulls = []
    for level in (0, 2):
        shifted = pk.Scene()
        solid = shifted.mesh("box", unit.vertices + offset, unit.faces, position=-offset)
        shifted.fracture(solid, count=6, seed=17, detail=level)
        hulls.append([o.data for o in shifted.bodies])
        assert len(shifted.bodies) == 6
        for part in shifted.bodies:
            assert np.max(np.abs(part.vertices + part.position)) <= .500001
    for flat, detailed in zip(*hulls, strict=True):
        np.testing.assert_array_equal(flat, detailed)
    assert "bpy" not in sys.modules
    scene = pk.Scene(fps=23.976)
    for describe in (pk.help, scene.help):
        assert describe("smoke")["ok"]
        for args in [(), ("missing",)]:
            try:
                describe(*args)
            except pk.Error as exc:
                assert exc.code.endswith(".unsupported")
            else:
                raise AssertionError("Invalid standalone help request accepted")
        assert describe("cloth")["parameters"]["pins"]["unit"] == "zero-based"
    # A fire outlet needs a rigid body, but no fracture or breakable joint.
    fire = pk.Scene(gravity=(0, 0, 0))
    wick = fire.box("Wick", (.04, .04, .04))
    assert "heat_rate_k_s" in pk.help("smoke")["heating"]
    try:
        fire.fire(wick, heat_rate=120000, heat_rate_k_s=100)
    except pk.Error as exc:
        assert exc.code == "fire.unsupported" and exc.report["path"] == "heat_rate_k_s"
        assert "W/m³" in exc.report["fix"] and "K/s" in exc.report["fix"]
    else:
        raise AssertionError("Accepted two heat rate units")
    fire.fire(wick, material="campfire", voxel=.05, heat_rate=120000)
    assert fire.intent()[0]["heat_rate"] == 120000
    flame = fire.bake(root / "fire.vsim", frames=4, threads=1)
    report = json.loads((flame.path / "report.json").read_text())
    if report.get("gas_skipped"):
        assert any("Metal or Vulkan GPU" in w for w in report["warnings"])
    else:
        assert flame.field(3, "fire.0", "density")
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
    # The engine can reject arguments before reading the live export pipe.
    try:
        scene.bake(root / "bad-threads.vsim", frames=2, threads=0)
    except pk.Error as exc:
        assert exc.code == "cli.arguments", exc.report
    else:
        raise AssertionError("Accepted zero engine threads")
    dust = scene.bake(root / "dust.vsim", frames=18, threads=1)
    report = json.loads((root / "dust.vsim" / "report.json").read_text())
    if report.get("gas_skipped"):
        assert any("Metal or Vulkan GPU" in w for w in report["warnings"])
        assert not dust.field(17, "dust.0", "density")
    else:
        assert dust.field(17, "dust.0", "density")
        volumes = dust.export_vdb(root / "volumes")
        assert len(list((volumes / "dust.0").glob("*.vdb"))) == 18
        assert (volumes / "dust.0/0000018.vdb").read_bytes() == (dust.path / "vdb/dust.0/000017.vdb").read_bytes()
    assert len(dust.field(17, "dust.0", "vel")) == 3 * len(dust.field(17, "dust.0", "density"))
    archive = resumed.export(root / "cut.abc")
    with archive.open("rb") as stream:
        assert stream.read(6) == b"Ogawa\xff"
    check_normals(root)
    check_instances(root / "chips.glb")
    check_glb(resumed, root / "cut.glb")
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
    for name in ("v", "w"):
        velocities = impact.array(35, "impact.poses", name, width=3)
        assert len(velocities) > 1 and np.isfinite(velocities).all() and np.any(velocities)
    restored = pk.resume(impact.path, root / "restored.vsim", tick=20, threads=2)
    assert restored.index(35) == impact.index(35)
    check_flipbook(root)
    check_vat(restored, root)
    check_glb(restored, root / "impact.glb")
    check_usd(restored, root / "impact.usda")
    print("Standalone bake, effects, resume, Alembic, GLB and USD passed")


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


def liquid_layers(root):
    """Exercise particle birth and retirement even on a machine without a GPU."""
    from physika import formats
    from pxr import Usd, UsdGeom

    # Decimal voxel widths must keep the same surface raster after
    # translating by the native pressure hierarchy pitch.
    from physika.liquid_surface import surface
    markers = np.array([[.25,.25,.25,1], [.25,.25,.3125,1]])
    shift = 4096*float(np.float32(.1))
    local, faces, *_ = surface(markers, .1)
    markers[:,0] += shift
    world, moved, *_ = surface(markers, .1)
    np.testing.assert_array_equal(faces, moved)
    np.testing.assert_array_equal((local+[shift,0,0]).astype("f"), world)

    # A square jet two cells across. Each marker represents a quarter
    # by quarter by half cell prism. The corners of this uniform shaft
    # must not sprout separate drop caps as layers cross raster samples.
    h = 1/16
    jet = np.array([((i-3.5)*h/4, (j-3.5)*h/4, k*h/2, .25)
                    for i in range(8) for j in range(8) for k in range(32)])
    xyz, *_ = surface(jet, h)
    shaft = xyz[(xyz[:, 2] > 3*h) & (xyz[:, 2] < 12*h)]
    assert np.linalg.norm(shaft[:, :2], axis=1).max() <= np.sqrt(2)*h

    class Markers(pk.Take):
        def __init__(self):
            self.manifest = dict(intent=[dict(kind="liquid", name="Tank", voxel=.1)],
                                 schemas={"liquid.0": [dict(name="liquid.phase")]})

        @property
        def fps(self):
            return 24

        def frames(self):
            for k in range(3):
                yield k, {}, {}, {}

        def array(self, tick, table, column, dtype="<f4", width=1):
            values = {"P": [[1,2,3], [2,3,4], [3,4,5]], "v": [[1,0,0]]*3,
                      "liquid.phase": [1,2,3], "liquid.weight": [1,0,0],
                      "liquid.area": [0,.02,.03], "liquid.id": [2**40,2,3]}
            return np.asarray(values[column], dtype=dtype)[:3 if tick == 1 else 0]

    take = Markers()
    formats.alembic(take, root / "layers.abc")
    formats.usd(take, root / "layers.usdc")
    stage = Usd.Stage.Open(str(root / "layers.usdc"))
    for i, (_, label, xyz, v, radii, ids) in enumerate(take.liquid_points(1)):
        layer = UsdGeom.Points.Get(stage, f"/World/Particles/{label}_{i}_Tank")
        assert [len(layer.GetPointsAttr().Get(k)) for k in (1,2,3)] == [0,1,0]
        np.testing.assert_array_equal(layer.GetIdsAttr().Get(2), ids)
        np.testing.assert_array_equal(layer.GetPointsAttr().Get(2), xyz)
        np.testing.assert_array_equal(layer.GetVelocitiesAttr().Get(2), v)
        np.testing.assert_allclose(layer.GetWidthsAttr().Get(2), 2*radii)


def liquid_take(root):
    from pxr import Usd, UsdGeom

    assert {"velocity", "flows"} <= pk.help("liquid")["parameters"].keys()
    distant = pk.Scene()
    angle = np.pi/8
    tilted = distant.box("Tilt", position=(90000,)*3, orient=(0,0,np.sin(angle),np.cos(angle)))
    try:
        distant.liquid(tilted)
    except pk.Error as exc:
        assert exc.code.startswith("liquid.")
    else:
        raise AssertionError("tilted liquid source")
    scene = pk.Scene(substeps=2)
    pool = scene.box("Pool", (.5,)*3, position=(0, 0, .5), orient=(0, 0, 2**-.5, 2**-.5))
    try:
        scene.liquid(pool, voxel=.125, inflow=1)
    except pk.Error as exc:
        assert exc.code.startswith("liquid.") and not json.loads(json.dumps(exc.report))["ok"]
    else:
        raise AssertionError("stationary inflow")
    scene.liquid(pool, voxel=.125, inflow=1, velocity=(0, 0, -2))
    scene.fire(pool, name="Conflict", material="campfire", voxel=.05)
    try:
        scene.bake(root / "conflict.vsim", frames=2)
    except pk.Error as exc:
        assert exc.code == "fire.bad_target"
    else:
        raise AssertionError("liquid source emitted fire")
    assert scene.remove("fire", "Conflict")
    try:
        inlet = scene.bake(root / "inlet.vsim", frames=3)
    except pk.Error as exc:
        if exc.code != "gpu.absent":
            raise
        print("Skipping liquid device test", exc)
        return
    assert not inlet.poses(0) and not len(next(inlet.surfaces(0))[1])
    assert len(next(inlet.surfaces(2))[1])
    inlet.export(root / "inlet.abc")
    inlet.export(root / "inlet.usdc")
    scene.liquid(pool, voxel=.125)
    scene.box("Floor", (2,)*3, position=(0, 0, -1), static=True)
    box = scene.float_box(scene.box("Boat", (.25,)*3, position=(0,0,.75)), density=500)
    assert box.mass == 500*.25**3
    take = scene.bake(root / "water.vsim", frames=4)
    take.export(root / "water.abc")
    take.export(root / "water.usdc")
    stage = Usd.Stage.Open(str(root / "water.usdc"))
    mesh = UsdGeom.Mesh.Get(stage, "/World/Surfaces/Surface_0_Pool")
    frames = {}
    for k in take.ticks():
        _, xyz, faces = next(take.surfaces(k))
        a, b, c = xyz[faces].transpose(1, 0, 2)
        # Half the boat occupies the initial pool. Buried seeds are excluded.
        assert abs(np.sum(a*np.cross(b, c))/6 - (.5**3 - .25**3/2)) < .001
        np.testing.assert_array_equal(mesh.GetPointsAttr().Get(k+1), xyz)
        frames[str(k)] = xyz
    np.savez(root / "water.npz", **frames)
    assert len(take.poses(2)) == 2
    # A native collision-only prototype has no optional display geometry.
    for proto in take.manifest["prototypes"]:
        proto["mesh"] = None
    np.testing.assert_array_equal(next(take.surfaces(2))[1], frames["2"])

    # Every module contributes in receiver order even if one domain drains dry.
    empty = scene.box("Empty", position=(2,0,0))
    seed = scene.box("Seed", (.25,)*3, position=(2,0,0))
    sink = scene.box("Sink", (.5,)*3, position=(2,0,0))
    scene.liquid(empty, voxel=.125, flows=[dict(source=seed), dict(source=sink, behavior="outflow")])
    for i in range(2):
        if i:
            scene.remove("liquid", "Pool")
            scene.liquid(pool, voxel=.125)
        mixed = scene.bake(root / f"mixed-{i}.vsim", frames=4)
        for key, (position, _) in take.poses(3).items():
            np.testing.assert_allclose(mixed.poses(3)[key][0], position, atol=1e-6, rtol=0)

    open_scene = pk.Scene(substeps=1, iterations=1)
    cage = open_scene.box("Open", (2,)*3, position=(.03125,0,.5))
    fill = open_scene.box("Fill", (.5,)*3, position=(.125,0,.75))
    open_scene.liquid(cage, voxel=.125, flows=[dict(source=fill)])
    offset = open_scene.bake(root / "offset.vsim", frames=3)
    np.savez(root / "offset.npz", **{str(k): next(offset.surfaces(k))[1] for k in offset.ticks()})

    tank = pk.Scene(substeps=2)
    water = tank.box("Water", (.5,)*3, position=(0,0,.5))
    domain = tank.box("Tank", (2,)*3, position=(0,0,1))
    tap = tank.box("Tap", (.25,)*3, position=(0,0,1.5))
    drain = tank.box("Drain", (.75,.75,.25), position=(0,0,.375))
    flows = [dict(source=water), dict(source=tap, behavior="inflow", velocity=(0,0,-2)),
             dict(source=drain, behavior="outflow")]
    tank.liquid(domain, voxel=.125, flows=flows)
    assert [b["behavior"] for b in tank.intent()[0]["boxes"]] == ["FLUX", "GEOMETRY", "OUTFLOW"]
    result = tank.bake(root / "domain.vsim", frames=6)
    assert not result.poses(0) and not list(result.meshes())
    # Half the pool drains on initialization. The tap replenishes over time.
    initial = result.array(0, "liquid.0", "P", width=3)
    assert len(initial) == 256 + 64 and initial[:,2].min() >= .5
    assert result.array(5, "liquid.0", "P", width=3)[:,2].max() > 1.375
    assert tank.remove("liquid", "Tank") and not tank.intent()


def compare_liquid(root):
    import bpy

    if not (root / "water.npz").exists():
        return
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    bpy.ops.mesh.primitive_cube_add(location=(0,0,-1))
    bpy.ops.rigidbody.object_add()
    rb = bpy.context.object.rigid_body
    rb.type, rb.collision_shape = "PASSIVE", "BOX"
    rb.use_margin, rb.collision_margin = True, 0
    bpy.ops.mesh.primitive_cube_add(size=.25, location=(0,0,.75))
    bpy.ops.rigidbody.object_add()
    rb = bpy.context.object.rigid_body
    rb.collision_shape, rb.mass = "BOX", 500*.25**3
    rb.use_margin, rb.collision_margin = True, 0
    scene.rigidbody_world.substeps_per_frame = 2
    scene.rigidbody_world.point_cache.frame_end = 4
    bpy.ops.mesh.primitive_cube_add(size=.5, location=(0,0,.5))
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "water.blend"))
    pk.liquid(bpy.context.object, voxel=.125)
    pk.bake()
    bpy.ops.wm.alembic_import(filepath=str(root / "water.abc"), as_background_job=False)
    imported, = [o for o in scene.objects if o.name.startswith("Surface_Pool_")]
    data = np.load(root / "water.npz")
    for k in range(4):
        scene.frame_set(k+1)
        obj, = [o for o in scene.objects if o.get("physika_liquid") and not o.hide_render]
        actual = np.array([v.co[:] for v in obj.data.vertices])
        print("Liquid parity", k, np.max(np.abs(actual-data[str(k)])), flush=True)
        np.testing.assert_allclose(actual, data[str(k)], rtol=0, atol=1e-6)
        cached = imported.evaluated_get(bpy.context.evaluated_depsgraph_get())
        xyz = np.array([cached.matrix_world @ v.co for v in cached.data.vertices])
        np.testing.assert_allclose(xyz, data[str(k)], rtol=0, atol=1e-6)


    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    bpy.ops.mesh.primitive_cube_add(size=.5, location=(.125,0,.75))
    flow = bpy.context.object.modifiers.new("Flow", "FLUID")
    flow.fluid_type = "FLOW"
    bpy.context.view_layer.update()
    flow.flow_settings.flow_type = "LIQUID"
    flow.flow_settings.flow_behavior = "GEOMETRY"
    bpy.ops.mesh.primitive_cube_add(size=2, location=(.03125,0,.5))
    cage = bpy.context.object
    mod = cage.modifiers.new("Domain", "FLUID")
    mod.fluid_type = "DOMAIN"
    bpy.context.view_layer.update()
    d = mod.domain_settings
    d.domain_type = "LIQUID"
    d.cache_type, d.cache_frame_end, d.resolution_max = "MODULAR", 3, 16
    d.use_diffusion, d.viscosity_base, d.viscosity_exponent = True, 1, 6
    d.mesh_scale, d.mesh_particle_radius = 2, 1
    d.mesh_smoothen_pos = d.mesh_smoothen_neg = 4
    for side in ("left", "right", "front", "back", "bottom", "top"):
        setattr(d, "use_collision_border_"+side, False)
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "offset.blend"))
    pk._addon.manta_import.bake_domain(bpy.context, cage, pk._addon.ENGINE)
    data = np.load(root / "offset.npz")
    for k in range(3):
        scene.frame_set(k+1)
        obj, = [o for o in scene.objects if o.get("physika_liquid") and not o.hide_render]
        xyz = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
        print("Open domain parity", k, np.max(np.abs(xyz-data[str(k)])), flush=True)
        np.testing.assert_allclose(xyz, data[str(k)], rtol=0, atol=1e-6)


def cloth_take(root):
    from pxr import Usd, UsdGeom

    scene = pk.Scene()
    mesh = scene.mesh("Banner", [(0, 0, 1), (.2, 0, 1), (0, .2, 1), (.2, .2, 1)],
                      [(0, 1, 2), (1, 3, 2)])
    for options in [dict(pins=[4]), dict(wind=(101, 0, 0)), dict(material="missing"),
                    dict(pins=[0], pin_springs=1e-50)]:
        try:
            scene.cloth(mesh, **options)
        except pk.Error as exc:
            assert exc.code.startswith("cloth.") and not json.loads(json.dumps(exc.report))["ok"]
        else:
            raise AssertionError(options)
    scene.cloth(mesh, pins=[0, 1], wind=(1, 2, 3))
    assert scene.intent()[0]["pins"] == [0, 1]
    try:
        scene.bake(root / "banner.vsim", frames=5)
    except pk.Error as exc:
        if exc.code != "cloth.gpu":
            raise
        print("Skipping cloth device test", exc)
        return
    take = pk.Take(root / "banner.vsim")
    report = take.inspect()
    assert report["modules"] == ["cloth"] and report["engine"]["build"]
    assert report["objects"][0]["key"] == report["intent"][0]["targets"][0]
    points = np.stack([take.array(k, "cloth", "P", width=3) for k in take.ticks()])
    assert points.shape == (5, 4, 3) and points[-1, 2, 2] > 1
    assert np.all(points[:, :2] == points[0, :2])
    np.testing.assert_array_equal(take.cloth_faces(), mesh.faces)
    take.export(root / "banner.abc")
    take.export(root / "banner.usdc")
    stage = Usd.Stage.Open(str(root / "banner.usdc"))
    surface = next(UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
    for k, frame in enumerate(points):
        np.testing.assert_array_equal(surface.GetPointsAttr().Get(k + 1), frame)
    try:
        take.export(root / "banner.glb")
    except pk.Error as exc:
        assert "--vat" in exc.report["message"]
    else:
        raise AssertionError("Cloth requires vertex animation")
    take.export(root / "banner.vat")
    info = json.loads((root / "banner.vat/vat.json").read_text())
    assert info["soft"] and info["frames"] == 5 and info["count"] == 4
    np.savez(root / "banner.npz", points=points, faces=mesh.faces)

    # Mapped solver input uses mesh order, even when targets are authored
    # in reverse order. Pressure on another sheet must not affect the pins.
    batch = pk.Scene(gravity=(0, 0, 0))
    left = batch.mesh("Left", mesh.vertices, mesh.faces)
    right = batch.mesh("Right", mesh.vertices, mesh.faces, position=(1, 0, 0))
    targets = [[[.2, 0, 1+.01*k], [0, 0, 1]] for k in (0, 1, 1, 0)]
    batch.cloth(left, pins=[1, 0], pin_springs=[0, 100], pin_targets=targets,
                shrink=.01, stretch_scale=[1, 1, .9, 1])
    batch.cloth(right, pressure=1, fields=[dict(kind="FORCE", strength=.001),
                                          dict(kind="TURBULENCE", strength=.0001)])
    batch.box("Floor", (5, 5, .1), static=True)
    pair = batch.bake(root / "pair.vsim", frames=4)
    (a, first, faces), (b, second, other) = pair.surfaces(3)
    assert (a, b) == ("Left", "Right") and second[2, 2] > 1
    np.testing.assert_array_equal(faces, other)
    np.testing.assert_allclose(first[1], targets[-1][0], rtol=0, atol=1e-6)
    for tick, vz in enumerate((.24, 0, -.24), 1):
        np.testing.assert_allclose(pair.array(tick, "cloth", "v", width=3)[1],
                                   [0, 0, vz], rtol=0, atol=1e-6)
    assert batch.remove("cloth", "Left")
    assert batch.intent()[0]["name"] == "Right"


def compare_cloth(root):
    import bpy

    if not (root / "banner.npz").exists():
        return
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    data = np.load(root / "banner.npz")
    points = data["points"]
    mesh = bpy.data.meshes.new("Banner")
    mesh.from_pydata(points[0].tolist(), [], data["faces"].tolist())
    obj = bpy.data.objects.new("Banner", mesh)
    scene.collection.objects.link(obj)
    obj.vertex_groups.new(name="Hem").add([0, 1], 1., "REPLACE")
    scene.frame_end = len(points)
    scene.render.fps = 24
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "cloth.blend"))
    pk.cloth(obj, pins="Hem", wind_x=1, wind_y=2, wind_z=3)
    pk.bake()
    bpy.ops.wm.alembic_import(filepath=str(root / "banner.abc"), as_background_job=False)
    for k, expected in enumerate(points):
        scene.frame_set(k+1)
        graph = bpy.context.evaluated_depsgraph_get()
        meshes = [o.evaluated_get(graph) for o in scene.objects if o.type == "MESH"]
        assert len(meshes) == 2
        for o in meshes:
            actual = np.array([o.matrix_world @ v.co for v in o.data.vertices])
            print("Cloth parity", o.name, k, np.max(np.abs(actual - expected)), flush=True)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)


def parity(root):
    """Compare the installed hosts using identical input triangles and exposed cuts."""
    import subprocess
    import physika_cli

    blender = os.environ["BLENDER"]
    env = dict(os.environ, BLENDER_USER_RESOURCES=str(root / "profile"))
    subprocess.run([blender, "--command", "extension", "install-file", "-r", "user_default", "-e",
                    physika_cli.HERE / "extension.zip"], check=True, env=env)
    for material in ("concrete", "stone", "wood", "glass"):
        scene = pk.Scene()
        shape = pk.Scene().box("shape", (3, 2, 1))
        # The offset and corners fit in Blender floats, but the cut does not.
        offset = np.array([0, 2**23 if material == "wood" else 0, 0])
        block = scene.mesh("Block", shape.vertices + offset, shape.faces, position=-offset)
        scene.fracture(block, material=material, count=12, seed=17, detail=3, relief=.8)
        parts = sorted(scene.bodies, key=lambda o: o.position[0])
        arrays = dict(vertices=block.vertices, faces=block.faces, position=block.position)
        for i, part in enumerate(parts):
            assert len(part.vertices) > len(part.data) // 3
            arrays[f"v{i}"] = part.position + part.vertices
            arrays[f"f{i}"] = part.faces
        np.savez(root / (material + ".npz"), **arrays)
        if material == "concrete":
            take = scene.bake(root / "detail.vsim", frames=2)
            take.export(root / "detail.abc")
            for _, (name, xyz, faces) in take.meshes():
                part = next(o for o in parts if o.name == name)
                np.testing.assert_array_equal(faces, part.faces)
                np.testing.assert_allclose(xyz, part.vertices, rtol=0, atol=1e-6)
    subprocess.run([blender, "-b", "--disable-autoexec", "--python-exit-code", "1",
                    "--python", Path(__file__).resolve(), "--", root], check=True, env=env)


def compare_blender(root):
    import bpy

    compare_liquid(root)
    compare_cloth(root)
    for material in ("concrete", "stone", "wood", "glass"):
        bpy.ops.wm.read_homefile(use_empty=True)
        with np.load(root / (material + ".npz")) as data:
            mesh = bpy.data.meshes.new("Block")
            mesh.from_pydata(data["vertices"].tolist(), [], data["faces"].tolist())
            src = bpy.data.objects.new("Block", mesh)
            src.location = data["position"]
            bpy.context.scene.collection.objects.link(src)
            pk.fracture(src, material=material, count=12, seed=17, detail=3, relief=.8)
            bodies = bpy.context.scene.rigidbody_world.collection.all_objects
            parts = sorted(bodies, key=lambda o: o.location.x)
            assert len(parts) == 12
            centres = [np.array(o.location) for o in parts]
            surfaces = []
            for i, body in enumerate(parts):
                surface = body.children[0] if material == "glass" else body
                surface.hide_viewport = False
                surface.modifiers[0].show_viewport = True
                body.location.x += i * .1  # open every glass interface
                surfaces.append(surface)
            graph = bpy.context.evaluated_depsgraph_get()
            peak = 0.
            for i, obj in enumerate(surfaces):
                result = obj.evaluated_get(graph).data
                xyz = np.array([v.co[:] for v in result.vertices]) + centres[i]
                faces = np.array([t.vertices[:] for t in result.loop_triangles])
                np.testing.assert_array_equal(faces, data[f"f{i}"])
                peak = max(peak, np.max(np.abs(xyz - data[f"v{i}"])))
            print("Surface parity", material, peak, flush=True)
            assert peak <= 1e-6  # float32 local coordinates and object translations
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.alembic_import(filepath=str(root / "detail.abc"), as_background_job=False)
    imported = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    assert len(imported) == 12
    with np.load(root / "concrete.npz") as data:
        assert sorted(len(o.data.polygons) for o in imported) == sorted(len(data[f"f{i}"]) for i in range(12))


if "bpy" in sys.modules:
    compare_blender(Path(sys.argv[-1]))
else:
    with tempfile.TemporaryDirectory() as tmp:
        liquid_layers(Path(tmp))
        liquid_take(Path(tmp))
        cloth_take(Path(tmp))
        if os.environ.get("BLENDER"):
            parity(Path(tmp))
        test(Path(tmp))
