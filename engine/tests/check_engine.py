"""Black-box engine tests run with Blender's Python against the installed binary."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile

from mathutils import Quaternion
import numpy as np
from physika import _addon as addon
from scenarios import Child, Field, Link, Piece, World, chips, codec, debris_record, motion as read_motion, smoke, tile_frames, write


dust = smoke(.1)
world = World((0, 0, -10), 10, 4, 10, 1, 1, 3)
transform = "0 0 2 0 0 0 1 1 1 1"
body_fields = "1 0 0 0 0 0 0 0 0 1 .4 .5"
body = Piece("A", True, 0, "BOX", body_fields, transform, ".5 .5 .5")
passive = replace(body, name="B", active=False)
joint = Link("C", "FIXED", "A", "B", 1, 1, 1, 0, transform, area=.024)


def summary(result):
    last = result.stdout.splitlines()[-1]
    assert last.startswith("DONE "), result
    return json.loads(last[5:])


def compare_resume(take, middle, stdin=None):
    # Compare pack bytes too: an index alone would miss a writer publishing
    # the right hashes but the wrong data. The prefix is copied, never solved.
    expected = sorted((take / "ticks").glob("*.json"))[middle+1:]
    assert expected
    for threads in (1, 4):
        with tempfile.TemporaryDirectory(dir=take.parent) as tmp:
            target = Path(tmp) / "continued"
            result = subprocess.run([addon.ENGINE, take, target, "--resume", str(middle),
                                     "--threads", str(threads)], input=stdin, capture_output=True,
                                    encoding="utf-8", timeout=300)
            assert result.returncode == 0, result
            report = summary(result)
            if report.get("gas_skipped"):
                assert any("Metal or Vulkan GPU" in w for w in report["warnings"])
            assert report["resumable"]
            assert report["modules"] == json.loads((take / "report.json").read_bytes())["modules"]
            progress = [int(line.split()[1])-1 for line in result.stdout.splitlines() if line.startswith("PROGRESS ")]
            assert progress == [int(index.stem) for index in expected]
            # Internal fracture records can differ even when all published
            # tick bytes agree. Compare the fresh final checkpoint as well.
            last = expected[-1].stem
            for name in (Path("checkpoints") / (last + ".json"), Path("packs") / f"checkpoint-{last}.pack"):
                assert (target / name).read_bytes() == (take / name).read_bytes(), (threads, take, name)
            for index in expected:
                for name in (index.relative_to(take), Path("packs") / (index.stem + ".pack")):
                    assert (target / name).read_bytes() == (take / name).read_bytes(), (threads, take, name)


def resume_benchmarks(root):
    from bench_scenes import CASES, generate_input
    for generate, frames, _ in CASES:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            source, take = Path(tmp) / "scene", Path(tmp) / generate.__name__
            generate_input(source, generate, frames)
            middle = frames // 2
            subprocess.run([addon.ENGINE, source, take, "--threads", "4", "--checkpoint-every", str(middle)],
                           check=True, stdout=subprocess.DEVNULL, timeout=300)
            compare_resume(take, middle)
            if generate.__name__ == "pile":
                # Block two intersects the Jolt body stream. Failure there
                # must release the body manager lock before world destruction.
                name = f"{middle:06}"
                refs = json.loads((take / "checkpoints" / (name + ".json")).read_bytes())["state"]
                with (take / "packs" / (refs[1]["pack"] + ".pack")).open("r+b") as pack:
                    pack.truncate(refs[1]["offset"])
                bad = subprocess.run([addon.ENGINE, take, Path(tmp) / "truncated", "--resume", str(middle)],
                                     capture_output=True, timeout=30)
                assert bad.returncode == 1 and b"ERROR " in bad.stderr, bad
            print("PASS fresh-process resume", generate.__name__, flush=True)


class Engine:
    def __init__(self, root):
        self.root = root
        self.source = root / "input 東京.vsim"
        self.output = root / "take 東京.vsim"
        self.recorded = []

    def prepare(self, *rows):
        if self.source.exists():
            shutil.rmtree(self.source)
        self.recorded = write(self.source, *rows)

    def __call__(self, *rows, extra=(), out=None, stdin=None):
        self.prepare(*rows)
        if out is None and self.output.exists():
            shutil.rmtree(self.output)
        middle = (rows[0].last - rows[0].first) // 2
        if middle:
            extra = (*extra, "--checkpoint-every", str(middle))
        result = subprocess.run([addon.ENGINE, self.source, out or self.output, *extra], input=stdin,
                                capture_output=True, encoding="utf-8", timeout=60)
        if middle and result.returncode == 0:
            compare_resume(out or self.output, middle, stdin)
        return result

    def success(self, *rows, **options):
        result = self(*rows, **options)
        assert result.returncode == 0, result
        return result

    def poses(self, *shape):
        return read_motion(self.output, self.recorded).reshape(*shape, 7)


def tilted_column(run):
    # A diagonal gravity frame must not double the apparent layer height.
    from mathutils import Vector
    q = Quaternion((1, 0, 0), np.radians(45))

    def box(i, y, size):
        p = q @ Vector((0, y, 0))
        xf = " ".join(map(str, (*p, q.x, q.y, q.z, q.w, 1, 1, 1)))
        return Piece(str(i), i >= 0, 0, "BOX", ".5 1 0 0 0 1 0 1 0 1 .4 .5", xf, size)

    rows = [box(i, .05 + .1 * i, ".05 .05 .05") for i in range(10)]
    rows.append(box(-1, -.1, "2 .1 2"))
    gravity = tuple(q @ Vector((0, -9.81, 0)))
    run.success(World(gravity, 24, 10, 10, 1, 1, 37), *rows)
    poses = run.poses(37, 10)
    drift = np.linalg.norm(poses[-1, :, :3] - poses[0, :, :3], axis=1)
    assert drift.max() < .001, drift
    flags = codec.Reader(run.output).column(36, "pieces", "flags")
    assert (np.frombuffer(flags, "<u4")[:10] & 4).all()


def coincident_boxes(run):
    # After the weld breaks, the penetration axes tie. Rotating the whole
    # scene must preserve the selected face in the boxes' local frame.
    from mathutils import Vector
    for angle in (0, 90, 120):
        q = Quaternion((1, 0, 0), np.radians(angle))
        p = q @ Vector((0, 0, 2))
        xf = " ".join(map(str, (*p, q.x, q.y, q.z, q.w, 1, 1, 1)))
        gravity = tuple(q @ Vector((0, 0, -10)))
        run.success(World(gravity, 10, 2, 10, 1, 1, 3), replace(body, pose=xf),
                    replace(passive, pose=xf), replace(joint, pose=xf))
        local = run.poses(3)[:, :3] @ np.array(q.to_matrix())
        if angle == 0:
            reference = local
            assert np.linalg.norm(local[1] - local[0]) > .05
        else:
            np.testing.assert_allclose(local, reference, atol=1e-4)


def resting_hull(run):
    # Resting hull from pile-10k. A 5 mm floor margin exposes a reversed
    # EPA normal that pushed the hull down 189 mm in the first step.
    hull = json.loads(Path(__file__).with_name("hull-on-box.json").read_text())
    result = run.success(World((0, 0, -9.81), 240, 1, 10, 1, 1, 4), *(Piece(**row) for row in hull),
                         extra=("--threads", "1"))
    assert Path(summary(result)["take"]) == run.output
    heights = run.poses(4)[:, 2]
    assert np.all(abs(heights - heights[0]) < .002), heights


def host_fields(run):
    targets = [replace(body, name=f"t{i}", pose=f"{2*i}" + transform[1:]) for i in range(17)]
    fields = [Field(0, "WIND", 2, noise=1, seed=42), Field(1, "TEXTURE", 2),
              Field(2, "WIND", 2, noise=2, seed=37), Field(3, "FORCE", 2)]
    samples = "".join(f"{i} 0 0 1\n" for i in range(len(targets))) * 8

    def field_run(threads):
        result = run.success(world, *targets, *fields, extra=("--threads", str(threads)), stdin=samples)
        requests = [line for line in result.stdout.splitlines() if line.startswith("SAMPLE ")]
        assert len(requests) == 8 and list(map(float, requests[0].split()[3::3])) == list(range(0, 34, 2))
        assert requests[0].startswith("SAMPLE 1 1 ")
        return requests, run.poses(-1).tobytes()

    assert field_run(1) == field_run(4)
    result = run(world, *targets, Field(0, "WIND", 2, 1e30, 1e30), extra=("--threads", "4"))
    assert result.returncode == 1 and "non-finite field force" in result.stderr, result
    result = run(world, body, Field(0, "TEXTURE"), stdin="invalid\n")
    assert result.returncode == 1 and "cli.field" in result.stderr
    assert list(codec.Reader(run.output).ticks()) == [0]


def publication_limits(run):
    run.prepare(world, body, Field(0, "TEXTURE"))
    target = run.root / "concurrent.vsim"
    with subprocess.Popen([addon.ENGINE, run.source, target, "--threads", "1"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            assert proc.stdout.readline().startswith(b"PROGRESS ")
            assert proc.stdout.readline().startswith(b"SAMPLE ")
            assert list(codec.Reader(target).ticks()) == [0]
            race = subprocess.run([addon.ENGINE, run.source, target], capture_output=True, timeout=10)
            assert race.returncode == 1 and b"cli.exists" in race.stderr
            limited = sys.platform == "linux" and shutil.which("prlimit")
            if limited:
                import resource
                resource.prlimit(proc.pid, resource.RLIMIT_FSIZE, (64, 64))
            _, error = proc.communicate(b"0 0 0 1\n" * 8, timeout=10)
            assert proc.returncode == int(bool(limited)), error
            assert list(codec.Reader(target).ticks()) == ([0] if limited else [0, 1, 2])
        finally:
            if proc.poll() is None:
                proc.kill()
    if os.name == "posix":
        blocked = run.root / "blocked.vsim"
        with subprocess.Popen([addon.ENGINE, run.source, blocked], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            assert proc.stdout.readline().startswith(b"PROGRESS ")
            assert proc.stdout.readline().startswith(b"SAMPLE ")
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=10)
            assert proc.returncode == 2 and (blocked / "checkpoints/000000.json").is_file()
        # Interrupt the last sample of a tick with its final number unfinished.
        partial = run.root / "partial.vsim"
        with subprocess.Popen([addon.ENGINE, run.source, partial], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                assert proc.stdout.readline().startswith(b"PROGRESS ")
                for step in range(world.steps):
                    assert proc.stdout.readline().startswith(b"SAMPLE 1 ")
                    proc.stdin.write(b"0 0 0 1" + (b"\n" if step + 1 < world.steps else b""))
                    proc.stdin.flush()
                import time
                time.sleep(.05)
                proc.send_signal(signal.SIGINT)
                assert proc.wait(timeout=10) == 2
                assert list(codec.Reader(partial).ticks()) == [0]
            finally:
                if proc.poll() is None:
                    proc.kill()
        continued = run.root / "unblocked.vsim"
        resumed = subprocess.run([addon.ENGINE, blocked, continued, "--resume", "0"], capture_output=True,
                                 input=b"0 0 0 1\n" * 8, timeout=10)
        assert resumed.returncode == 0 and resumed.stdout.startswith(b"SAMPLE 1 "), resumed
    if sys.platform == "linux" and shutil.which("prlimit"):
        result = subprocess.run(["prlimit", "--as=536870912:536870912", "--", addon.ENGINE,
                                 run.source, run.root / "limited.vsim", "--threads", "1"],
                                input=b"0 0 0 1\n" * 8, capture_output=True, timeout=10)
        assert result.returncode == 0, result
        # Retain the allocation failure check with a larger working set.
        run.prepare(world, *(replace(body, name=str(i)) for i in range(8192)))
        result = subprocess.run(["prlimit", "--as=67108864:67108864", "--", addon.ENGINE,
                                 run.source, run.root / "exhausted.vsim", "--threads", "1"],
                                capture_output=True, timeout=10)
        assert result.returncode == 1 and b"memory" in result.stderr.lower(), result


def changing_shapes(run):
    for hull in ("0 0 0", "0 0 0 1 0 0", "0 0 0 1 0 0 0 1 0",
                 "0 0 0 .02 0 0 .01 .00001 0",
                 "0 0 0 .0005 0 0 0 .0005 0 0 0 .0005"):
        shard = Piece("A", True, 0, "CONVEX_HULL", "1 1e33 0 0 0 1 0 0 0 1 1e20 1e30", transform, hull)
        result = run(world, shard, ("material", 2, "A", 2, 1e33, 0, 0, 0))
        assert result.returncode == 0, result
        poses = run.poses(3)
        assert np.isfinite(poses).all() and poses[-1, 2] < poses[0, 2]

    # The center of this tetrahedron moves when scaled. Its locked origin must stay put.
    offset = Piece("A", True, 0, "CONVEX_HULL", body_fields, transform, "0 0 0 1 0 0 0 1 0 0 0 1")
    result = run(world, offset, ("locks", "A", 63), ("resize", 2, "A", 3, 1, 1))
    assert result.returncode == 0, result
    poses = run.poses(3)
    assert np.allclose(poses[:, :3], [0, 0, 2], atol=.001), poses

    # Both a lifted triangle and a taller box must intercept the falling cube.
    plane = Piece("B", False, 0, "MESH", body_fields, "0 0 0 0 0 0 1 1 1 1", "-5 -5 0 5 -5 0 0 5 0")
    for support, change in [(plane, ("deform", 2, "B", "-5 -5 1 5 -5 1 0 5 1")),
                            (replace(passive, pose="0 0 0 0 0 0 1 1 1 1"), ("resize", 2, "B", 5, 5, 2))]:
        result = run(replace(world, last=12), body, support, change)
        assert result.returncode == 0, result
        z = run.poses(12)[-1, 2]
        assert abs(z - 1.5) < .03, z

    asleep = replace(body, settings="1 0 0 0 0 1 1 0 0 1 .4 .5")
    support = replace(passive, pose="0 0 0 0 0 0 1 1 1 1", geometry="2 2 1.5")
    result = run(world, asleep, support, ("resize", 2, "B", 1, 1, .1))
    assert result.returncode == 0, result
    assert run.poses(3)[-1, 2] < 1.9

    excluded = replace(support, settings="1 0 0 0 0 0 0 0 0 2 .4 .5")
    result = run(world, asleep, excluded, ("resize", 2, "B", 1, 1, .1))
    assert result.returncode == 0, result
    assert run.poses(3)[-1, 2] == 2

    # A non-solid keeps its finite surface, with no invented thickness.
    sheet = Piece("A", True, 0, "MESH", body_fields, transform, "-3 -3 0 3 -3 0 0 3 0", (1, 1, 0))
    for surface in [sheet, replace(sheet, moments=None, geometry="0 0 0 100 0 0 0 .01 0"),
                    replace(sheet, geometry=sheet.geometry + " -3 -3 0 3 -3 0 0 0 1")]:
        result = run(world, surface)
        assert result.returncode == 0, result.stderr
        poses = run.poses(3)
        assert np.isfinite(poses).all() and poses[-1, 2] < 1.9



def mesh_inertia(run):
    # An L prism scaled 2x along X hangs from its corner. The source has
    # volume 6, COM x=5/3 and polar moment/mass 5 about the pin. Its shell
    # must add no inertia. A second case adds a unit cube to the compound.
    outline = [(0,0), (2,0), (2,1), (1,1), (1,2), (0,2)]
    vertices = [(x,y,z) for z in [-.5,.5] for x,y in outline]
    faces = []
    for a,b,c in [(0,1,3),(1,2,3),(0,3,5),(3,4,5)]:
        faces += [(c,b,a),(a+6,b+6,c+6)]
    for i in range(6):
        j = (i+1) % 6
        faces += [(i,j,j+6),(i,j+6,i+6)]
    data = ' '.join(str(v) for f in faces for i in f for v in vertices[i])
    pivot = World((0, -10, 0), 100, 1, 100, 1, 1, 2)
    base = Piece("A", True, 0, "COMPOUND", "7 0 0 0 0 0 0 1 .04 1 .4 .5", "0 0 0 0 0 0 1 1 1 1")
    for lines, alpha in [
            ([replace(base, kind="MESH", pose="0 0 0 0 0 0 1 2 1 1", geometry=data)], -10/3),
            ([base, Child("A", "MESH", .04, "0 0 0 0 0 0 1 2 1 1", data),
              Child("A", "BOX", 0, "-.5 -.5 0 0 0 0 1 1 1 1", ".5 .5 .5")], -95/(30+2/3))]:
        run.success(pivot, *lines, ("locks", "A", 31))
        pose = run.poses(2)[1]
        assert np.allclose(pose[:3], 0, atol=1e-5), pose
        assert np.isclose(2*pose[5]*100**2, alpha, rtol=.001), pose

    # The nearest hull plane of this thin plate is almost always the top
    # or bottom. A ball must pass through its deep lateral notch.
    plate = replace(base, kind="MESH", pose="0 0 0 0 0 0 1 1 1 .01", geometry=data)
    ball = Piece("B", True, 0, "SPHERE", body_fields, "1.25 1.25 1 0 0 0 1 1 1 1", ".1")
    run.success(World((0, 0, -10), 24, 10, 10, 1, 1, 16), plate, ("locks", "A", 63), ball)
    assert run.poses(16, 2)[-1, 1, 2] < -.5

    # Chamfer the two walls to 45 degrees. Even the outward normals now
    # exit through the top or bottom long before reaching the notch width.
    mid = [(0,0), (2,0), (2,1.005), (1.005,1.005), (1.005,2), (0,2)]
    vertices = [(x,y,z) for z, ring in [(-.005, outline), (.005, outline), (0, mid)] for x,y in ring]
    walls = []
    for lo, hi in [(0, 12), (12, 6)]:
        for i in range(6):
            j = (i+1) % 6
            walls += [(lo+i,lo+j,hi+j), (lo+i,hi+j,hi+i)]
    bevel = ' '.join(str(v) for f in faces[:8]+walls for i in f for v in vertices[i])
    # A distant thick component of the same object must not raise the
    # error budget for this plate.
    distant = ' '.join(str(float(v) + (10 if i % 3 == 0 else 0)) for i, v in enumerate(data.split()))
    for geometry in (bevel, bevel + ' ' + distant):
        run.success(World((0, 0, -10), 24, 10, 10, 1, 1, 16), replace(base, kind="MESH", pose="0 0 0 0 0 0 1 1 1 1", geometry=geometry),
                    ("locks", "A", 63), ball)
        assert run.poses(16, 2)[-1, 1, 2] < -.5

    # An open Animated paddle lifts a box. Releasing the same geometry
    # uses triangle leaves even when a kinematic BVH is already cached.
    origin = "0 0 0 0 0 0 1 1 1 1"
    paddle = Piece("P", True, 1, "MESH", body_fields, origin, "-4 -4 0 4 -4 0 0 4 0")
    raised = origin.replace("0 0 0", "0 0 .2", 1)
    track = ("pose", "P", f"{origin} {raised} {raised}")
    run.success(world, paddle, track, replace(body, pose=origin.replace("0 0 0", "0 0 .5", 1)))
    assert run.poses(3)[-1, 2] > .65
    sampled = replace(paddle, mode=2)
    run.success(world, sampled, ("pose", "P", f"{origin} 1 {raised} 1 {raised} 2"), body)
    released = replace(paddle, name="Q", mode=2)
    result = run(world, paddle, track, released, ("pose", "Q", f"{origin} 1 {raised} 1 {raised} 0"))
    assert result.returncode == 0, result.stderr
    assert np.isfinite(run.poses(-1)).all()

    # Oppositely wound nested shells form one solid with a cavity.
    cavity = []
    for radius in (2, -1):
        corners = [(x*radius, y*radius, z*radius) for z in [-1, 1]
                   for x, y in [(-1,-1), (1,-1), (1,1), (-1,1)]]
        for a, b, c, d in [(3,2,1,0), (4,5,6,7), (0,1,5,4), (1,2,6,5), (2,3,7,6), (3,0,4,7)]:
            cavity.extend(str(v) for i in (a,b,c,a,c,d) for v in corners[i])
    cube = np.array(cavity[:108], dtype=float).reshape(-1, 3) / 4
    def mesh_data(points):
        return " ".join(map(str, points.ravel().tolist()))

    # One step about a pin through the centre of the left face. Gravity
    # applies torque -mgL/2, and I_pin = mL²/6 + m(L/2)².
    small = cube * .01 + [.005, 0, 0]
    dt = .001
    light = body_fields.replace("1 ", ".001 ", 1)
    for kind, geometry in [("MESH", mesh_data(small)), ("CONVEX_HULL", mesh_data(np.unique(small, axis=0)))]:
        run.success(World((0, -10, 0), 1000, 1, 100, 1, 1, 2),
                    Piece("A", True, 0, kind, light, origin, geometry), ("locks", "A", 31))
        pose = run.poses(2)[1]
        omega = 2 * np.arctan2(pose[5], pose[6]) / dt
        expected = -10 * .005 * dt / (.01**2 / 6 + .005**2)
        assert np.isclose(omega, expected, rtol=.001), (kind, omega, expected)

    def mesh(points):
        return Piece("A", True, 0, "MESH", body_fields, origin, mesh_data(points))
    # Separate watertight components may meet at a corner. Translation
    # through that corner and complete enclosure both share volume.
    for sign in (1, -1):
        run.success(World((0, -10, 0), 1000, 1, 100, 1, 1, 2),
                    mesh(sign * np.vstack((cube, cube + 1))), ("locks", "A", 31))
        # Only the solid has an offset COM and turns about the pin.
        pose = run.poses(2)[1]
        omega = 2 * np.arctan2(pose[5], pose[6]) / dt
        assert sign * omega < 0, omega
    for other in (cube + .75, cube * .5):
        result = run(pivot, mesh(np.vstack((cube, other))))
        assert result.returncode == 1 and "overlapping" in result.stderr, result
    run.success(pivot, mesh(np.vstack((cube * 4, -cube * 2, cube))))
    for duplicate in [np.vstack((cube, cube, cube + [6, 0, 0])), np.repeat(cube.reshape(-1, 9), 2, axis=0)]:
        result = run(pivot, mesh(duplicate))
        assert result.returncode == 0, result.stderr
        assert np.isfinite(run.poses(-1)).all()
    # Subdivision defeats duplicate detection by complete edge keys.
    a, b, c = cube.reshape(-1, 3, 3).transpose(1, 0, 2)
    u, v, w = (a+b)/2, (b+c)/2, (c+a)/2
    split = np.stack([a,u,w, u,b,v, w,v,c, u,v,w], axis=1).reshape(-1, 3)
    result = run(pivot, mesh(np.vstack((cube, split, cube + [6,0,0]))))
    assert result.returncode == 1 and "overlapping" in result.stderr, result
    large = np.vstack([cube*8e8 + [5.5e8, y, 0] for y in (-5e8, 5e8)])
    result = run(pivot, mesh(large))
    assert result.returncode == 1 and "collision compound centre" in result.stderr, result
    # Concentric walls already require more leaves than the decomposition
    # can produce. Reject before testing every cavity against every shell.
    walls = np.arange(8194, 0, -1)
    walls[1::2] *= -1
    nested = walls[:, None, None] * (cube * 2).astype(int)
    result = run(pivot, mesh(nested))
    assert result.returncode == 1 and "too many disconnected mesh solids" in result.stderr, result
    # A slender analytic box still has well-defined principal moments.
    run.success(pivot, replace(body, geometry=".0005 .0005 5"))
    bar = cube * [32, 1, 1] + [16, 0, 0]
    result = run(pivot, mesh(np.vstack((bar, bar + [2**27, 0, 0]))))
    assert result.returncode == 1 and "principal inertia outside solver precision" in result.stderr, result

    result = run(pivot, base,
                 Child("A", "MESH", 0, origin, "0 0 0 100 0 0 0 .01 0"))
    assert result.returncode == 0, result.stderr
    result = run(world, Piece("A", True, 0, "CONVEX_HULL", body_fields, transform, "0 0 0 1 0 0"),
                 ("locks", "A", 16), ("material", 2, "A", 2, .5, 0, 0, 0))
    assert result.returncode == 0, result.stderr
    assert np.isfinite(run.poses(-1)).all()

    # Exact zero moments from a line of points do not lose precision
    # through a parallel-axis subtraction.
    result = run(pivot, base,
                 Child("A", "CONVEX_HULL", 0, "-1 0 0 0 0 0 1 1 1 1", "0 0 0"),
                 Child("A", "CONVEX_HULL", 0, "1 0 0 0 0 0 1 1 1 1", "0 0 0"))
    assert result.returncode == 0, result.stderr
    assert np.isfinite(run.poses(-1)).all()

    # The parallel-axis sum for widely separated primitive children
    # can lose the same axial moment in single precision.
    result = run(pivot, base,
                 Child("A", "BOX", 0, "100000 100004 0 0 0 0 1 1 1 1", ".5 .5 .5"),
                 Child("A", "BOX", 0, "-100000 -100004 0 0 0 0 1 1 1 1", ".5 .5 .5"))
    assert result.returncode == 1 and "principal inertia outside solver precision" in result.stderr, result

    result = run(pivot, base,
                 Child("A", "BOX", 0, "4096 1 0 0 0 0 1 1 1 1", "2.25 2.25 2.25"),
                 Child("A", "BOX", 0, "-4096 -1 0 0 0 0 1 1 1 1", "2.25 2.25 2.25"))
    assert result.returncode == 1 and "principal inertia outside solver precision" in result.stderr, result

    # At default density the inertia overflows float. At 1 kg it fits.
    # Increase gravity so the angular step clears Jolt's rotation cutoff.
    run.success(World((0, 0, -1000000), 100, 1, 100, 1, 1, 2),
                mesh(cube * 1e8 + [0, 5e7, 0]), ("locks", "A", 55))
    pose = run.poses(2)[1]
    assert np.isclose(2 * pose[3] * 100, -1.2e-4, rtol=.001), pose

    run.success(World((0, 0, -10), 24, 10, 10, 1, 1, 30), replace(base, kind="MESH", pose="0 0 0 0 0 0 1 1 1 1", geometry=' '.join(cavity)),
                ("locks", "A", 63), replace(ball, pose=origin))
    bottom = run.poses(30, 2)[-1, 1, 2]
    assert abs(bottom + .86) < .02, bottom

    # A pinned singleton already has its rest rotation before and after release.
    rotated = Piece("A", True, 0, "MESH", body_fields, "0 0 5 0 0 .6 .8 1 1 1", data)
    run.success(world, rotated, passive, joint)
    poses = run.poses(3)
    assert np.allclose(poses[:, 3:], (0, 0, .6, .8), atol=1e-5), poses
    assert poses[-1, 2] < 5


def motion_bytes(path):
    return read_motion(path, [0, 1]).tobytes()


def slide(run):
    # Start a breakable, frictionless pair flush on its support. Tangential
    # speed grows past 4 m/s without a new compressive impact.
    floor = replace(passive, name="floor", pose="0 0 1 0 0 0 1 1 1 1", geometry="20 20 .5")
    run.success(World((5, 0, -10), 24, 4, 10, 1, 1, 25), body,
                replace(body, name="B", pose="1" + transform[1:]), floor,
                replace(joint, threshold=1e6), debris_record(1))
    assert run.poses(25, 2)[-1, 0, 0] > 2
    take = codec.Reader(run.output)
    for k in range(25):
        assert not any(take.column(k, "events", "rigid.emit"))


def sidecars(run):
    slide(run)
    # A free-falling pair breaks in midair. Integrated cross section must
    # fade independently of grid width, without perturbing the rigid solve.
    pair = (world, body, replace(body, name="B", pose="1" + transform[1:]),
            replace(joint, pose="0 2 2 0 0 0 1 1 1 1"))
    run.success(*pair)
    motion = motion_bytes(run.output)
    # Enough births to cross both parallel integration thresholds.
    bonds = [replace(joint, name=f"burst{i}") for i in range(128)]
    paths = [run.root / f"parallel-{threads}" for threads in (1, 4)]
    for path, threads in zip(paths, (1, 4)):
        run.success(*pair[:3], *bonds, debris_record(2), dust, out=path, extra=("--threads", str(threads)))
    a, b = map(codec.Reader, paths)
    for k in range(3):
        for column in a.manifest["schemas"]["debris"]:
            assert a.column(k, "debris", column["name"]) == b.column(k, "debris", column["name"])
        for field in ("keys", "density", "vel"):
            assert a.field(k, "dust.0", field) == b.field(k, "dust.0", field)
    assert len(a.column(1, "debris", "id")) > 1024 * 8
    debris(run, pair, motion)
    gas = dust_output(run, pair, motion)
    scoped = run.root / "scoped"
    run.success(*pair, debris_record(1, "A", "B"), smoke(.1, 1, 0, "A"), out=scoped)
    assert np.array_equal(chips(scoped), chips(run.root / "debris-1"))
    # Identical break event, but only the scoped take also emits from moving chips.
    def totals(path):
        return np.array([t["values"].sum(dtype=np.float64) for t in tile_frames(path, 3)])
    base = totals(run.root / "motion-0.1")
    trailed = totals(scoped)
    assert trailed[0] == base[0] == 0
    if gas:
        assert trailed[2] > base[2], (trailed, base)
    else:
        assert not trailed.any()
    other = run.root / "filtered"
    run.success(*pair, replace(passive, name="P", pose="9" + transform[1:]),
                debris_record(1, "P", material="glass"), smoke(.1, 1, .68, "P"), smoke(.1, 1, .68, "B"), out=other)
    assert not len(chips(other))
    if gas:
        assert [bool(len(t)) for t in tile_frames(other, 6)] == [False, False, False, True, False, True]
        dust_collisions(run, pair)
    else:
        assert not any(map(len, tile_frames(other, 6)))
    # Releasing a sampled support opens an earlier failure, even if no
    # other weld breaks. Engine also resumes from tick 1 with it pending.
    delayed = run.root / "delayed"
    run.success(*pair, replace(pair[3], name="hold", threshold=1000),
                ("joint", 3, "hold", 0, 1, 1, 1000), dust, debris_record(1), out=delayed)
    take = codec.Reader(delayed)
    assert not any(take.column(1, "events", "rigid.emit"))
    assert sum(take.column(2, "events", "rigid.emit")) == 1
    assert struct.unpack("<qq", take.column(2, "links", "broken")) == (1, -1)
    assert [bool(len(t)) for t in tile_frames(delayed, 3)] == [False, False, gas]
    impact_emission(run, pair)


def debris(run, pair, motion):
    root = run.root
    for amount in (-1, 101):
        try:
            run.prepare(*pair, debris_record(amount))
        except ValueError as error:
            assert "amount" in str(error)
        else:
            raise AssertionError("Writer accepted an invalid debris amount")
    for amount in (0, 1, 2):
        target = root / f"debris-{amount}"
        result = run.success(*pair, debris_record(amount), out=target)
        assert motion_bytes(target) == motion, result
        if amount:
            samples = chips(target)
            assert np.isfinite(samples).all() and np.all(samples[:, 6:9] > 0)
            assert (samples[:, 9] == 2).sum() == 12 * amount
        else:
            assert not len(chips(target))
    # The seeded debris stream must agree across platforms.
    assert samples[0, 6] == float.fromhex("0x1.cdbd88p-6")
    # Isolate the anchor from its two sources so only the test obstacle
    # can change the trajectory. The wall starts 3 mm behind the anchor.
    remote = replace(joint, pose="0 3 2 0 0 0 1 1 1 1")
    panel = replace(passive, name="P")

    def obstacle(name, *lines):
        target = root / name
        run.success(*pair[:3], remote, *lines, debris_record(1), out=target)
        points = chips(target)
        assert len(points) == 24
        return points

    shelf = obstacle("shelf", replace(panel, pose="0 3 2.04 0 0 0 1 1 1 1", geometry="1 1 .01"))
    assert np.all(shelf[:, 2] - shelf[:, 8] < 2.03)
    wall = obstacle("wall", replace(panel, pose=".007 3 2 0 0 0 1 1 1 1", geometry=".01 1 1"))
    assert np.all(wall[:, 0] < -.003)
    start = "-.25 3 2 0 0 0 1 1 1 1"
    end = ".25 3 2 0 0 0 1 1 1 1"
    swept = obstacle("panel", replace(panel, mode=1, pose=start, geometry=".01 1 1"),
                     ("pose", "P", f"{start} {start} {end}"))
    assert np.all(swept[swept[:, 9] == 3, 0] >= .26)
    # At 4096 m the separation skin is less than half a float step.
    high = root / "high-floor"
    run.success(replace(world, last=12), *pair[1:3],
                replace(remote, pose="0 3 4096.01 0 0 0 1 1 1 1"),
                replace(panel, pose="0 3 4095.5 0 0 0 1 1 1 1", geometry="10 10 .5"), debris_record(1), out=high)
    elevated = chips(high)
    assert len(elevated) and (elevated[:, 2] - elevated[:, 8]).min() >= 4096
    # A passive anchor authored first must not override the glass endpoint.
    run.success(world, body, replace(passive, pose="1" + transform[1:]),
                replace(joint, a="B", b="A"), ("joint", 2, "C", 1, 1, 1, 0),
                ("chip", "A", "glass"), debris_record(1, material="glass"), out=root / "anchor")
    glass = chips(root / "anchor")
    assert len(glass) and np.all(glass[:, 11] == 2)


def dust_output(run, pair, motion):
    root = run.root
    try:
        run.prepare(*pair, smoke(0, 1, 0))
    except ValueError as error:
        assert "voxel" in str(error)
    else:
        raise AssertionError("Writer accepted zero voxel size")
    # Older density-only engine exports cannot restore velocity. Give
    # the script author a migration path before any frames are written.
    run.prepare(*pair, dust)
    path = run.source / "manifest.json"
    manifest = json.loads(path.read_bytes())
    fields = manifest["grids"]["dust.0"]["fields"]
    fields.pop()
    fields[0]["roles"] = 1
    path.write_text(json.dumps(manifest))
    old = subprocess.run([addon.ENGINE, run.source, root / "old"], capture_output=True, timeout=60)
    assert old.returncode and b"smoke.legacy" in old.stderr and b"Re-export" in old.stderr, old

    for width in (.05, .075, .1):
        target = root / f"motion-{width}"
        result = run.success(*pair, smoke(width, 1, 0), out=target)
        assert motion_bytes(target) == motion, result
        area = [tiles["values"].sum() * width**3 for tiles in tile_frames(target, 3)]
        gas = not summary(result).get("gas_skipped")
        if not gas:
            assert "Metal or Vulkan GPU" in result.stderr and not any(area)
            continue
        assert np.isclose(area[1], 2 * pair[3].area * .03 * 125, rtol=.03), area
        assert area[0] == 0 and np.isclose(area[2], area[1] * np.exp(-.1 / 2.6), rtol=.001), area

    # The live-export handshake must preserve the ordinary path's output
    # and GPU skip semantics, including when no user cache can be created.
    live = root / "live-gas"
    blocked = str(run.source / "manifest.json")
    result = subprocess.run([addon.ENGINE, "export", "gas", live], capture_output=True, timeout=60,
                            input=f"{run.source}\0".encode("utf-8"),
                            env=dict(os.environ, XDG_CACHE_HOME=blocked, LOCALAPPDATA=blocked))
    assert result.returncode == 0, result
    assert bool(json.loads((live / "report.json").read_bytes()).get("gas_skipped")) == (not gas)
    for path in (target / "ticks").glob("*.json"):
        assert path.read_bytes() == (live / "ticks" / path.name).read_bytes()
    for path in (target / "vdb").rglob("*.vdb"):
        assert path.read_bytes() == (live / path.relative_to(target)).read_bytes()
    aborted = root / "interrupted-export"
    result = subprocess.run([addon.ENGINE, "export", "gas", aborted], input=b"partial",
                            capture_output=True, timeout=60)
    assert result.returncode and b"cli.export" in result.stderr and not aborted.exists()

    if not gas:
        return False

    # A dense substep recording would need over 512 MiB for this still frame.
    sleeping = root / "sleeping-dust"
    boxes = [Piece(f"b{i}", True, 0, "BOX", "1 0 0 0 0 1 1 0 0 1 .4 .5", f"{i % 100} {i // 100} 0 0 0 0 1 1 1 1", ".1 .1 .1") for i in range(10000)]
    run.success(World((0, 0, 0), 24, 1500, 10, 1, 1, 2), *boxes, dust, out=sleeping, extra=("--threads", "4"))
    assert not any(map(len, tile_frames(sleeping, 2)))
    poses = read_motion(sleeping, list(range(10000))).tobytes()
    assert len(poses) == 560000 and poses[:280000] == poses[280000:]


    # Multiple full smoke grids must be admitted together before allocation.
    result = run(*pair, *([dust] * 256), out=root / "clouds")
    assert result.returncode and "budget" in result.stderr.lower(), result.stderr

    # A rupture outside the grid fails after tick zero. Its index stays readable.
    remote = replace(joint, pose="23000000" + transform[1:])
    partial = root / "partial"
    result = run(*pair[:3], remote, smoke(.01, 1, 0), out=partial)
    assert result.returncode and "PROGRESS 1 3" in result.stdout and "smoke.capacity" in result.stderr, result
    assert list(codec.Reader(partial).ticks()) == [0]

    retry = root / "retry"
    run.success(*pair, dust, out=retry, extra=("--threads", "1"))
    # Resume is checked in Engine.__call__. Compare full fields across fresh processes too.
    repeat = root / "repeat"
    run.success(*pair, dust, out=repeat, extra=("--threads", "4"))
    a, b = map(codec.Reader, (retry, repeat))
    for k in range(3):
        for field in ("keys", "density", "vel"):
            assert a.field(k, "dust.0", field) == b.field(k, "dust.0", field)
    assert run(*pair, dust, out=retry).returncode
    assert motion_bytes(retry) == motion
    return True


def dust_collisions(run, pair):
    root = run.root
    # Put the rupture in free air, away from the two falling boxes.
    # An open plume crosses both planes. A thin wall, floor and animated
    # piston should redirect the plume. Measure the visible core and
    # core position separately from low density tails.
    def plume(name, *colliders, frames=24):
        target = root / name
        run.success(World((0, 0, -10), 24, 4, 10, 1, 1, frames),
                    replace(body, pose="6" + transform[1:]),
                    replace(pair[2], pose="7" + transform[1:]),
                    *colliders, replace(joint, pose="0 0 .2 0 0 0 1 1 1 1"),
                    smoke(.05, 1, 0), out=target)
        for frame, tiles in enumerate(tile_frames(target, frames)):
            if frame:
                values = tiles["values"]
                assert np.isfinite(values).all() and values.min() >= 0 and values.max() > 0
                rows, *local = np.nonzero(values > .01 * values.max())
                xyz = tiles["origin"][rows] + np.array(local).T
                assert len(xyz)
                yield xyz * .05

    clear = list(plume("open"))
    free = clear[-1]
    assert free[:, 0].max() > .2 and free[:, 2].min() < 0
    wall = Piece("W", False, 0, "BOX", body_fields, ".12 0 0 0 0 0 1 1 1 1", ".02 5 5")
    floor = Piece("F", False, 0, "BOX", body_fields, "0 0 -.02 0 0 0 1 1 1 1", "5 5 .02")
    # A sheet halfway between the rupture and the next voxel must
    # block even the adjacent sample of the Gaussian footprint.
    sheet = replace(wall, pose=".025 0 0 0 0 0 1 1 1 1", geometry=".005 5 5")
    for xyz in plume("adjacent", sheet, frames=3):
        assert xyz[:, 0].max() <= 0
    for xyz in plume("corner", wall, floor):
        assert xyz[:, 0].max() <= .2 and xyz[:, 2].min() >= 0
    mesh = (Piece("M", False, 0, "MESH", body_fields, "0 0 0 0 0 0 1 1 1 1", "-4 -4 0 4 -4 0 4 4 0 -4 -4 0 4 4 0 -4 4 0"))
    for xyz in plume("sheet", mesh):
        assert xyz[:, 2].min() >= 0
    # Growth and deformation at frame two must reach the cloud.
    small_wall = replace(wall, pose="1.1 0 0 0 0 0 1 1 1 1")
    for xyz in plume("grow", small_wall, ("resize", 2, "W", 50, 1, 1)):
        assert xyz[:, 0].max() <= .2
    coords = mesh.geometry.split()
    lowered = replace(mesh, geometry=" ".join("-4" if i % 3 == 2 else c for i, c in enumerate(coords)))
    for xyz in plume("lift", lowered, ("deform", 2, "M", " ".join(coords))):
        assert xyz[:, 2].min() >= 0
    # A freely falling slab must entrain the plume downwards.
    slab = Piece("S", True, 0, "BOX", body_fields, "0 0 1.4 0 0 0 1 1 1 1", "4 4 .05")
    assert list(plume("slab", slab))[-1][:, 2].mean() < -1
    piston = replace(wall, mode=1, pose="-1 0 0 0 0 0 1 1 1 1")
    positions = np.linspace(-1, .5, 24)
    track = ("pose", "W", " ".join(f"{x} 0 0 0 0 0 1 1 1 1" for x in positions))
    pushed = list(plume("push", piston, track))
    assert pushed[-1][:, 0].mean() > .35

    # The bond breaks on substep one, before a fast piston crosses
    # its anchor between substeps one and two.
    early = replace(piston, pose="-.4 0 0 0 0 0 1 1 1 1")
    track = ("pose", "W", " ".join(f"{x} 0 0 0 0 0 1 1 1 1" for x in [-.4] + [.8]*2))
    assert next(plume("early", early, track, frames=3))[:, 0].mean() > .2

    # Exclude the interior of overlapping passive boxes from emission.
    embedded = Piece("E", False, 0, "BOX", body_fields, "-.04 0 0 0 0 0 1 1 1 1", ".1 4 4")
    outer = replace(embedded, name="O", geometry=".12 4 4")
    assert not (np.abs(next(plume("overlap", embedded, outer, frames=3))[:, 0]) < .05).any()

    # A disconnected child must not receive emission from the near child.
    compound = Piece("E", False, 0, "COMPOUND", body_fields, "0 0 0 0 0 0 1 1 1 1")
    near = Child("E", "BOX", 0, "-.04 0 0 0 0 0 1 1 1 1", ".1 4 4")
    far = Child("E", "BOX", 0, "1 0 0 0 0 0 1 1 1 1", ".1 4 4")
    for xyz in plume("compound-dust", compound, near, far):
        assert xyz[:, 0].max() <= 1

    # Spinning a sphere in place cannot change its contact surface.
    sphere = Piece("P", False, 1, "SPHERE", body_fields, "1.05 0 .2 0 0 0 1 1 1 1", "1")
    for label, rotations in (("still", ["0 1"] * 6), ("spin", ["0 1"] + ["1 0"] * 5)):
        track = ("pose", "P", " ".join(f"1.05 0 .2 0 0 {q} 1 1 1" for q in rotations))
        # Rotation changes surface velocity and the motion substeps.
        for xyz in plume(label, sphere, track, frames=6):
            assert np.linalg.norm(xyz - [1.05, 0, .2], axis=1).min() >= .95

    # Integrated mesh mass puts a COM wrapper around the compound.
    # A distant tetrahedron must not change which wall the source exits.
    tetra = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    triangles = " ".join(str(x) for i in (0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3) for x in tetra[i])
    mesh_child = Child("E", "MESH", 0, "0 6 0 0 0 0 1 1 1 1", triangles)
    for xyz in plume("mesh-compound", replace(compound, active=True),
                     near, far, mesh_child, ("locks", "E", 63)):
        assert xyz[:, 0].max() <= 1

    # A half-turn about the centre of a cube cannot sweep up a
    # distant particle just because the local chord passes through it.
    rotor = Piece("R", False, 1, "COMPOUND", body_fields, ".45 0 .2 0 0 0 1 1 1 1")
    children = [Child("R", "BOX", 0, f"0 0 {z} 0 0 0 1 1 1 1", ".1 .1 .1") for z in (0, 2)]
    turn = ("pose", "R", " ".join(f".45 0 .2 0 0 {q} 1 1 1" for q in ["0 1"] + ["1 0"]*2))
    initial = next(plume("rotor", rotor, *children, turn, frames=3))
    assert np.linalg.norm(initial.mean(axis=0) - clear[0].mean(axis=0)) < .05


def impact_emission(run, pair):
    root = run.root
    # A sampled Fixed pair strikes the floor intact. Only contact can emit.
    ground = replace(passive, name="G", pose="0 0 -.5 0 0 0 1 1 1 1", geometry="5 5 .5")
    result = run.success(World((0, 0, -10), 10, 4, 10, 1, 1, 10), *pair[1:3], ground,
                         Link("C", "FIXED", "A", "B", 1, 1, 0, 1000, transform), ("joint", 2, "C", 1, 1, 1, 1000),
                         smoke(.1, 1, 0, "G"), debris_record(3, "G"), out=root / "contact")
    assert summary(result)["broken"] == 0, result
    gas = not summary(result).get("gas_skipped")
    assert any(map(len, tile_frames(root / "contact", 10))) == gas
    samples = chips(root / "contact")
    assert len(samples) and samples[:, 2].min() >= 0
    # Both triangle windings and both endpoint orders must emit above
    # the sheet. Allow two voxels for the density kernel.
    vertices = [(-5,-5), (5,-5), (5,5), (-5,5)]
    for order in [(0,1,2,0,2,3), (2,1,0,3,2,0)]:
        points = " ".join(f"{vertices[i][0]} {vertices[i][1]} 0" for i in order)
        sheet = Piece("G", False, 0, "MESH", body_fields, "0 0 0 0 0 0 1 1 1 1", points)
        for first in (True, False, None):
            if first is None:
                # The incident side belongs to the contacted leaf even
                # when the root has a mix of primitive and mesh children.
                bodies = (*pair[1:3], replace(sheet, kind="COMPOUND", geometry=""),
                          Child("G", "MESH", 0, sheet.pose, points),
                          Child("G", "BOX", 0, "3 3 -1 0 0 0 1 1 1 1", ".1 .1 .1"))
            else:
                bodies = (sheet, *pair[1:3]) if first else (*pair[1:3], sheet)
            target = root / f"sheet-{order[0]}-{first}"
            result = run.success(World((0, 0, -10), 10, 4, 10, 1, 1, 7), *bodies,
                                 Link("C", "FIXED", "A", "B", 1, 1, 0, 1000, transform), ("joint", 2, "C", 1, 1, 1, 1000),
                                 smoke(.02, 1, 0), out=target)
            assert summary(result)["broken"] == 0, result
            total = 0
            for tiles in tile_frames(target, 7):
                for row in tiles:
                    total += row["values"].sum()
                    below = row["origin"][2] + np.arange(8) < -2
                    assert not row["values"][:, :, below].any()
            assert (total > 0) == gas

    # After 21 substeps the two boxes are still 1 mm above the floor.
    # Restitution resolves the impact without a penetrating callback.
    bounce = [replace(line, settings="1 0 1 0 0 0 0 0 0 1 .4 .5", pose=line.pose.replace("0 2 0 0 0 1", "0 1.94475 0 0 0 1"))
              for line in (*pair[1:3], ground)]
    for mode, changes in (("bounce", []), ("elastic", []), ("disabled", [("joint", 3, "C", 0, 1, 1, 1000)]),
                          ("intact", [("joint", 3, "C", 1, 1, 0, 1000)])):
        # A fully elastic bounce dissipates no work. Keep the speculative
        # contact test at partial restitution as well.
        bodies = bounce if mode == "elastic" else [
            replace(b, settings=b.settings.replace("1 0 1 ", "1 0 .8 ")) for b in bounce]
        result = run.success(World((0, 0, -10), 10, 4, 10, 1, 1, 7), *bodies,
                             Link("C", "FIXED", "A", "B", 0, 1, 1, 1000, transform), ("joint", 2, "C", 1, 1, 1, 1000),
                             *changes, dust, out=root / mode)
        assert summary(result)["broken"] == 0, result
        assert any(map(len, tile_frames(root / mode, 7))) == (gas and mode == "bounce"), mode

    # A locked hinge uses the same internal constraint, but is not a bond.
    axes = " 0 0 0 0" * 6
    result = run.success(World((0, 0, -10), 10, 4, 10, 1, 1, 10), *pair[1:3], ground,
                         Link("C", "HINGE", "A", "B", 1, 1, 0, 1000, transform, axes),
                         ("joint", 2, "C", 1, 1, 1, 0, axes), smoke(.1, 1, 0), out=root / "locked")
    assert summary(result)["broken"] == 1, result
    assert not any(map(len, tile_frames(root / "locked", 10)))


def motors_and_tracks(run):
    motor = Link("C", "MOTOR", "A", "B", 1, 1, 0, 0, transform, "1 1 1e9 0 0 0")
    result = run(world, body, passive, motor, ("gravity", 2, (0, 0, -10), 1e-30))
    assert result.returncode == 1 and "invalid motor" in result.stderr, result
    run.success(replace(world, scale=1e-30), body, passive, replace(motor, axes="1 1 0 0 0 0"),
                ("joint", 2, "C", 1, 1, 0, 0, "1 1 1e9 0 0 0"), ("gravity", 2, (0, 0, -10), 1))

    # Turn 90 degrees around Y, brake, then drive world Z (locked) or X
    # (free). A body-relative swing lock would swap the two responses.
    y_axis = "0 0 2 0 0 .70710678 .70710678 1 1 1"
    z_axis = "0 0 2 0 -.70710678 0 .70710678 1 1 1"
    for axis, angle in [(z_axis, 0), (transform, .5)]:
        run.success(World((0, 0, 0), 10, 10, 10, 1, 1, 3), body, ("locks", "A", 32), passive,
                    Link("Y", "MOTOR", "A", "B", 1, 1, 0, 0, y_axis, "0 0 0 1 15.707963 10"),
                    Link("P", "MOTOR", "A", "B", 1, 1, 0, 0, axis, "0 0 0 0 0 0"),
                    ("material", 3, "A", 2, 0, 0, 0, 0),  # Updating mass must preserve the lock.
                    ("joint", 3, "Y", 1, 1, 0, 0, "0 0 0 1 0 10"),
                    ("joint", 3, "P", 1, 1, 0, 0, "0 0 0 1 5 10"))
        poses = run.poses(3)
        turn = Quaternion((0, 1, 0), np.pi / 2)
        for pose, expected in zip(poses[1:], (turn, Quaternion((1, 0, 0), angle) @ turn)):
            assert np.allclose(pose[[6, 3, 4, 5]], expected[:], atol=1e-4), poses

    # A quarter turn in one substep releases the child with the chord
    # velocity from (3, 0) to (0, 3), including when it sorts first.
    start = "3 0 2 0 0 0 1 1 1 1"
    turn = "0 0 2 0 0 .70710678 .70710678 1 1 1"
    child = replace(body, name="C", mode=2, pose=start)
    for speed in (1, 2e7):  # Same turn even when angular velocity is below 1e-6 rad/s.
        run.success(World((0, 0, 0), 10, 1, 10, speed, 1, 3), child, replace(body, mode=2),
                    ("pose", "C", f"{start} 1 {start} 1 {start} 0"), ("pose", "A", f"{transform} 1 {turn} 1 {turn} 1"),
                    ("follow", "C", "A", " 3 0 0 0 0 0 1 1 1 1" * 3))
        point = run.poses(3, 2)[-1, 0, :3]
        assert np.allclose(point, [-3, 6, 2], atol=1e-4), point

    # Recapture from free fall has nonzero travel despite constant authored keys.
    result = run(world, replace(body, mode=2), ("pose", "A", f"{transform} 0 {transform} 0 {transform} 1"),
                 ("gravity", 3, (0, 0, -10), 1e-12))
    assert result.returncode == 1 and "track velocity" in result.stderr, result
    sleeper = replace(body, settings="1 0 0 0 0 1 1 0 0 1 .4 .5")
    result = run.success(world, sleeper, ("gravity", 2, (0, 0, -10), .5))
    assert np.all(run.poses(3)[:, 2] == 2)
    run.success(world, body, ("steps", 2, 1, 20), ("steps", 3, 2, 5))
    assert np.allclose(run.poses(3)[:, 2], [2, 1.9, 1.725])


def crossings(run):
    step = World((0, 0, 0), 24, 1, 10, 1, 1, 2)
    face = "0 -2 -2 0 2 -2 0 0 2"
    rotation = "0 0 0 1 1 1 1"
    # A position correction starts inside C. Its initial overlap must
    # not hide a second collision with the sheet 5 mm ahead.
    run.success(step, Piece("A", True, 0, "SPHERE", body_fields, f".24 0 0 {rotation}", ".1"),
                Piece("C", False, 0, "BOX", body_fields, f"0 0 0 {rotation}", ".25 1 1"),
                Piece("B", False, 0, "MESH", body_fields, f".245 0 0 {rotation}", face))
    assert np.isclose(run.poses(2)[1, 0], .145)
    # An animated sheet can cross a sleeping sphere between samples.
    sweep = (step, Piece("A", True, 0, "SPHERE", "1 0 0 0 0 1 1 0 0 1 .4 .5", f"0 0 0 {rotation}", ".1"),
             Piece("B", False, 1, "MESH", body_fields, f"-1 0 0 {rotation}", face),
             ("pose", "B", f"-1 0 0 {rotation} 1 0 0 {rotation}"))
    run.success(*sweep)
    assert np.isclose(run.poses(2)[1, 0], 1.1)
    take = codec.Reader(run.output)
    assert struct.unpack("<I", take.column(1, "events", "kind")) == (1,)
    assert np.isclose(struct.unpack("<f", take.column(1, "events", "frac"))[0], .5)
    assert np.allclose(struct.unpack("<3f", take.column(1, "events", "P")), (0, 0, 0))
    # The 1 kg sphere receives +48 m/s. Endpoint B is the moving sheet.
    assert np.allclose(struct.unpack("<3f", take.column(1, "events", "linear_impulse")), (-48, 0, 0))
    thick = Piece("B", False, 1, "BOX", body_fields, f"-1 0 0 {rotation}", ".25 2 2")
    run.success(*sweep[:2], thick, sweep[-1], ("resize", 2, "B", .004, 1, 1))
    assert np.isclose(run.poses(2)[1, 0], 1.101, atol=.0001)
    for x in (1, .35):
        run.success(*sweep[:3], ("pose", "B", f"-1 0 0 {rotation} {x} 0 0 {rotation}"),
                    Piece("C", False, 0, "MESH", body_fields, f".5 0 0 {rotation}", face))
        assert np.isclose(run.poses(2)[1, 0], .4)

    # The tip of a diagonal box passes beside this short face, even
    # though its X support would reach an infinite plane at the same X.
    box = replace(sweep[1], kind="BOX", pose="0 0 0 0 0 .38268343 .9238795 1 1 1", geometry=".6 .02 .1")
    run.success(step, box, sweep[2], ("pose", "B", f"-1 0 0 {rotation} .001 0 0 {rotation}"),
                Piece("C", False, 0, "MESH", body_fields, f".7 0 0 {rotation}", "0 -.03 -.3 0 .03 -.3 0 0 .3"))
    assert run.poses(2)[1, 0] > .43

    # A post catches the wing of a falling sheet outside the centroid
    # path. The two endpoints are disjoint without a continuous cast.
    sheet = replace(body, kind="MESH", geometry="-1 -1 0 1 -1 0 0 2 0")
    post = replace(passive, pose=".6 -.6 -.5 "+rotation, geometry=".1 .1 .5")
    run.success(World((0, 0, -4), 1, 1, 10, 1, 1, 2), sheet, post)
    assert abs(run.poses(2)[1, 2]) < .001
    assert np.linalg.norm(np.frombuffer(codec.Reader(run.output).column(1, "pieces", "w"), "<f4")) > .1

    # A thin solid still has a volume cast against a static mesh even
    # when its center passes outside the edge.
    wing = replace(sheet, kind="BOX", geometry=".1 .1 .00005")
    edge = replace(passive, kind="MESH", pose="0 0 0 "+rotation, geometry=".05 -1 0 1 0 0 .05 1 0")
    run.success(World((0, 0, -4), 1, 1, 10, 1, 1, 2), wing, edge)
    assert abs(run.poses(2)[1, 2]) < .001

    # Interleave misses and completed-step crossings across worker ranges.
    # Hit after the checkpoint so the one-worker replay must publish the
    # same poses, impulses and events as the parallel pass.
    field = "1 .5 0 0 0 0 0 0 0 1 .4 .5"
    ground = Piece("ground", False, 0, "MESH", field, f"0 0 0 {rotation}",
                   "-5 -5 0 5 -5 0 5 5 0 -5 -5 0 5 5 0 -5 5 0")
    shards = [Piece(f"T{i}", True, 0, "MESH", field,
                    f"{i % 40 * .1 - 2} {i // 40 * .1 - 1} {10 if i % 3 == 0 else 4} {rotation}",
                    "-.01 -.01 0 .01 -.01 0 0 .02 0") for i in range(800)]
    result = run.success(World((0, 0, -2), 1, 1, 10, 1, 1, 3), ground, *shards, extra=("--threads", "4"))
    assert summary(result)["surface_recoveries"] == 533
    assert run.poses(3, 800)[-1, :, 2].min() >= 0


def collision_shapes(run):
    # A collinear triangle has no area. Keep the stable ID for host lookup.
    bad = replace(body, name="Broken plate", kind="MESH", geometry="0 0 0 1 0 0 2 0 0")
    result = run(world, passive, bad)
    assert result.returncode == 1, result
    issue = json.loads(result.stderr.split("ERROR ")[-1])
    assert issue["code"] == "rigid.invalid" and issue["target"] == str((3 << 48) + 1), issue
    assert "zero-area" in issue["fix"], issue

    compound = replace(body, kind="COMPOUND", geometry="")
    sheet = Child("A", "CONVEX_HULL", 0, transform, "0 0 0 1 0 0 1 1 0 0 1 0")
    result = run.success(world, compound, sheet, Child("A", "BOX", 0, transform, ".5 .5 .5"))
    assert summary(result)["slop"] == .0001, result

    charge = Field(0, "CHARGE", strength=200)
    assert run(world, body).returncode == 0
    neutral = run.poses(-1).tobytes()
    assert run(world, body, charge).returncode == 0 and run.poses(-1).tobytes() == neutral
    assert run(world, body, charge, charge).returncode != 0
    assert run(world, body, replace(charge, shape=999)).returncode != 0

    # Tumbling 8 mm tetrahedra on a finite plane. The COM is at the origin,
    # so a negative z really does put the centre on the wrong side.
    rng = np.random.default_rng(1)
    shard = "-.04 -.03 -.002 .04 -.03 -.002 0 .05 -.002 0 .01 .006"
    field = "1 .5 0 0 0 0 0 0 0 1 .4 .5"
    plane = Piece("P", False, 0, "CONVEX_HULL", field, "0 0 0 0 0 0 1 1 1 1", "-60 -60 0 60 -60 0 60 60 0 -60 60 0")
    pieces = []
    for i in range(400):
        q = rng.normal(size=4)
        rot = ' '.join(str(float(x)) for x in q / np.linalg.norm(q))
        pieces.append(Piece(f"B{i}", True, 0, "CONVEX_HULL", field, f"{i % 20 * 3 - 30} {i // 20 * 3 - 30} 2 {rot} 1 1 1", shard))
    run.success(World((0, 0, -10), 24, 2, 10, 1, 1, 80), plane, *pieces, extra=("--threads", "4"))
    z = run.poses(80, 400)[:, :, 2]
    assert z.min() > 0, z.min()

    # Two planar surfaces use face crossings. Drop one through a mesh
    # in one step to exercise the completed-step recovery ray.
    def drop(mesh, start, gravity="0 0 -2", hits=1, margin=0):
        ground = Piece("P", False, 0, "MESH", body_fields, "0 0 0 0 0 0 1 1 1 1", mesh)
        leaf = (Piece("A", True, 0, "MESH", body_fields, f"{start} 0 0 0 1 1 1 1", "-.01 -.01 0 .01 -.01 0 0 .02 0"))
        if margin:
            leaf = replace(leaf, settings=f"1 0 0 0 0 0 0 1 {margin} 1 .4 .5")
        result = run.success(World(tuple(map(float, gravity.split())), 1, 1, 10, 1, 1, 2), ground, leaf)
        assert summary(result)["surface_recoveries"] == hits
        return run.poses(2)[1, :3]

    # Compression shifts the seam at x=0 to the right. The left leaf's
    # uncompressed bounds used to exclude a ray through its last 30 µm.
    strip = []
    for a in range(-200, 200, 50):
        b = a + 50
        strip.append(f"{a} -5 0 {b} -5 0 {b} 5 0 {a} -5 0 {b} 5 0 {a} 5 0")
    assert drop(" ".join(strip), ".00003 0 1")[2] >= 0

    # The centre ends one micrometre through z=x/2. Subtracting the
    # distant vertex in float can put the intersection beyond the step.
    x, _, z = drop("-100 -100 -50 100 -100 50 0 100 0", ".1 0 2.049999")
    assert z > x / 2

    # Sliding down the ramp after impact used to leave the triangle
    # below the horizontal face on the other side of the crease.
    ramp = ("-2 -2 0 2 -2 0 2 0 0 -2 -2 0 2 0 0 -2 0 0 "
            "-2 0 0 2 0 0 2 2 2 -2 0 0 2 2 2 -2 2 2")
    for margin in (0, .00005):
        _, y, z = drop(ramp, "0 .1 1", margin=margin)
        assert y < 0 and z >= 0

    # The ray midpoint is exactly the midpoint of BC. Independently
    # rounded barycentrics gave u+v > 1 on BOTH triangles. The last,
    # remote triangle fixes the codec grid so BC is exactly representable.
    def grid(*coords):
        return " ".join(str(x / 2**20) for x in coords)

    def edge_hit(a, b, c, start, direction, neighbour=()):
        q, r = 2**20, 2**20 - 1
        mesh = grid(*a, *b, *c, *neighbour, -q, -q, -q, r, r, -q, r, -q, r)
        point = drop(mesh, grid(*start), grid(*direction))
        a, b, c = np.array([a, b, c], dtype=float) / q
        assert np.cross(b - a, c - a) @ (point - a) > 0

    a, b = (-280314, 923904, 310392), (-484118, -405790, 73202)
    c, d = (409304, 405366, -612590), (205500, -924328, -849780)
    edge_hit(a, b, c, (287806, -37171, -236467), (-650426, 73918, -66454), (*d, *c, *b))

    # An exposed edge has no neighbour to accept a rounded zero.
    edge_hit((407596, 198134, -605124), (53040, 967572, -652544), (919010, 804140, -231168),
             (970840, 1173155, -509046), (-969630, -574598, 134380))

    # This ray is parallel to AB, translated by A-C in the plane.
    # No edge has a resolved orientation. A rounded plane determinant
    # alone reported a spurious crossing at 9/16 of the step.
    q, r = 2**20, 2**20 - 1
    mesh = grid(-307395, 546387, -731316, 30424, 602177, 847997, 277002, 225936, -654998,
                -q, -q, -q, r, r, -q, r, -q, r)
    point = drop(mesh, grid(-891792, 866838, -807634), grid(337819, 55790, 1579313), hits=0)
    assert np.allclose(point, np.array([-553973, 922628, 771679]) / q)

    # Conversely, all three edge signs can be within the error bound
    # on a real grazing hit. The midpoint lies one quarter of the way
    # along each edge from A, with a nonzero determinant of -2**-60.
    mesh = grid(-126101, -148205, -436120, -118132, -140235, -638527, -301949, -324052, -822345,
                -q, -q, -q, r, r, -q, r, -q, r)
    drop(mesh, grid(-80147.25, -102251.25, -390166), grid(-175847, -175846, -386224))

    # 1000 m/s after one step. The stock 500 m/s cap halves the displacement.
    run.success(World((0, 0, -10000), 10, 1, 10, 1, 1, 2), body)
    assert np.isclose(run.poses(2)[1, 2], -98)



def invalid_inputs(run):
    for rows in [(world, replace(body, pose="0 0 2 0 0 0 0 1 1 1")),
                 (world, replace(body, mode=1), passive),
                 (world, body, passive, replace(joint, b="A"))]:
        result = run(*rows)
        assert result.returncode == 1 and result.stderr.startswith("ERROR "), result
        assert "DONE " not in result.stdout
    for options in [dict(extra=("--threads", "999999")), dict(out=run.root), dict(out=run.source)]:
        result = run(world, body, **options)
        assert result.returncode == 1 and result.stderr.startswith("ERROR "), result
    run.prepare(world, body)
    file = run.source / "manifest.json"
    original = json.loads(file.read_bytes())
    for change in (dict(rigid=dict(substeps=0, iterations=10)), dict(physika=1), dict(vsim=2), dict(gravity=[0, 0, float("nan")]),
                   dict(objects=original["objects"]*2), dict(clock=dict(t0="0", spans=[dict(dt="-1", ticks=1)]))):
        file.write_text(json.dumps(dict(original, **change)))
        result = subprocess.run([addon.ENGINE, run.source, run.root / f"invalid-{next(iter(change))}"],
                                capture_output=True, timeout=10)
        assert result.returncode == 1 and result.stderr.startswith(b"ERROR "), result
        assert json.loads(result.stderr[6:])["code"] != "cli.exists", result
    if hasattr(os, "mkfifo"):
        fifo = run.root / "fifo"
        os.mkfifo(fifo)
        assert run(world, body, out=fifo).returncode == 1


def timing(run):
    # 24000/1001 must survive export without rounding fps before division.
    run.success(World((0, 0, -10), 24000, 10, 10, 1001, 1, 60), body)
    expected = run.poses(60).tobytes()
    run.success(World((0, 0, -10), 24, 10, 10, 1, 1, 60, fps_base=float(np.float32(1.001))), body)
    assert run.poses(60).tobytes() == expected

    # Free fall at 25 fps with three substeps must use exactly the 75 Hz step.
    # Rounding 1/25 first loses one ulp and changes the trajectory.
    run.success(World((0, 0, -10), 75, 1, 10, 1, 1, 91), body)
    reference = run.poses(91)[::3].tobytes()
    for threads in ("1", "4"):
        run.success(World((0, 0, -10), 25, 3, 10, 1, 1, 31), body, extra=("--threads", threads))
        assert run.poses(31).tobytes() == reference

    kinematic_pose = "0 5 2 0 0 0 1 1 1 1"
    kinematic = replace(passive, mode=1, pose=kinematic_pose)
    track = ("pose", "B", " ".join(str(x) + kinematic_pose[1:] for x in (0, 5, 10)))
    result = run.success(world, body, kinematic, track)
    assert summary(result)["fast"], result

    # Animation advances across a paused interval. Releasing on resume
    # should retain the paused pose without launching the body.
    paused = replace(body, mode=2)
    shifted = "4" + transform[1:]
    run.success(World((0, 0, 0), 24, 4, 10, 0, 1, 3), paused,
                ("pose", "A", f"{transform} 1 {shifted} 1 {shifted} 0"), ("gravity", 3, (0, 0, 0), 1))
    assert np.allclose(run.poses(3)[:, 0], [0, 4, 4])

    # Proportional quaternions for a stationary body must survive the short-step velocity check.
    pose_a = "0 5 2 .264892578125 .794677734375 .1324462890625 .52978515625 1 1 1"
    pose_b = "0 5 2 .2642822265625 .7928466796875 .13214111328125 .528564453125 1 1 1"
    run.success(World((0, 0, 0), 1, 1, 10, 1e-13, 1, 2), body, replace(kinematic, pose=pose_a),
                ("pose", "B", f"{pose_a} {pose_b}"))

    for first, last, scale in [(1, 1, 1), (-2, 3, 0.5), (1, 3, 2)]:
        result = run.success(World((0, 0, -10), 10, 4, 10, scale, first, last), body, extra=("--threads", "1"))
        frames = last - first + 1
        assert result.stdout.splitlines()[:-1] == [f"PROGRESS {i} {frames}" for i in range(1, frames + 1)]
        assert summary(result)["frames"] == frames and summary(result)["recorded"] == 1
        n, dt = 4 * (frames - 1), scale / 40
        assert np.isclose(run.poses(frames)[-1, 2],
                          2 - 10 * dt**2 * n * (n + 1) / 2, atol=1e-5)

    damped = replace(body, settings="1 0 0 0.9 0 0 0 0 0 1 .4 .5")
    run.success(world, damped)
    expected_z, velocity, dt = 2, 0, 0.025
    for _ in range(8):
        velocity = (velocity - 10 * dt) * 0.1**dt
        expected_z += velocity * dt
    assert np.isclose(run.poses(3)[-1, 2], expected_z, atol=1e-5)


def breaking(run):
    # 1 kg under 10 m/s². Thresholds represent 9.6 and 12 N at 240 Hz.
    for steps in (2, 8):
        for threshold, broken in [(.04, 1), (.05, 0)]:
            for kind in ("FIXED", "SLIDER", "PISTON", "GENERIC"):
                limits = "" if kind == "FIXED" else " 0 0 0 0" * 6
                loaded = replace(joint, kind=kind, threshold=threshold, axes=limits)
                result = run.success(replace(world, steps=steps), body, passive, loaded)
                assert summary(result)["broken"] == broken, (kind, result)

    # The fixed support holds 1 kg but breaks when the sampled load doubles.
    # Its original rest frame and collision suppression must survive edits.
    loaded = replace(joint, threshold=.05)
    result = run.success(world, body, passive, loaded, ("material", 3, "A", 2, .5, 0, 0, 0))
    assert summary(result)["broken"] == 1, result
    assert run(world, body, passive, loaded, ("material", 3, "A", -2, .5, 0, 0, 0)).returncode == 1
    try:
        run.prepare(world, body, passive, loaded, ("gravity", 4, (0, 0, -10), 1))
    except ValueError as error:
        assert "track tick" in str(error)
    else:
        raise AssertionError("Writer accepted a track beyond the clock")


def structures(run):
    # A cantilever supported only at the first piece. One velocity iteration
    # must give zero sag. The end section carries 120 N and 720 Nm.
    # For a square metre, hypot(120, 6*720)/240 = 18.007 N s.
    support = replace(passive, pose="0 0 -8 0 0 0 1 1 1 1")
    beam = [replace(body, name=f"P{i}", pose=f"{i} 0 2 0 0 0 1 1 1 1")
            for i in range(12)]
    bonds = [Link(f"J{i}", "FIXED", f"P{i}", f"P{i + 1}", 1, 1, 1, 100, f"{i + 0.5} 0 2 0 0 0 1 1 1 1") for i in range(11)]
    end = "-.5 0 2 0 0 0 1 1 1 1"
    for threshold, fails in ((18.1, False), (17.9, True)):
        result = run.success(World((0, 0, -10), 24, 2, 1, 1, 1, 25), *beam, support,
                             *bonds, Link("anchor", "FIXED", "P0", "B", 1, 1, 1, threshold, end))
        assert summary(result)["broken"] == int(fails)
        z = run.poses(25, 12)[:, :, 2]
        assert np.ptp(z, axis=1).max() < 1e-5
        assert (z[-1, 0] < -2 if fails else np.all(z == 2))

    run.success(World((0, 0, -10), 24, 2, 1, 1, 1, 25), *beam, support,
                *bonds, Link("anchor", "FIXED", "P0", "B", 1, 1, 1, 18.1, end), ("gravity", 20, (0, 0, -20), 1))
    z = run.poses(25, 12)[:, :, 2]
    assert np.all(z[:19] == 2) and np.all(z[-1] < 2) and np.ptp(z, axis=1).max() < 1e-5, z

    # Sweep a compound more than its thickness per step against a thin box.
    # The floor catches the entire row, including its far end.
    floor = replace(passive, pose="5 0 0 0 0 0 1 1 1 1", geometry="12 10 .1")
    run.success(World((0, 0, -1000), 24, 1, 10, 1, 1, 5), *beam, floor,
                *[replace(b, threshold=1e6) for b in bonds])
    falling = run.poses(5, 12)
    assert falling[:, :, 2].min() > .5
    assert np.allclose(np.linalg.norm(falling[:, -1, :3] - falling[:, 0, :3], axis=1), 11)

    # During a sweep, tangential translation over a frictionless plane
    # must not change the normal impulse's moment arm. Both trajectories
    # strike the same lower member of an asymmetric pair.
    landing = replace(passive, pose="0 0 -.05 0 0 0 1 1 1 1", geometry="100 100 .05")
    raised = replace(beam[1], pose="1 0 2.5 0 0 0 1 1 1 1")
    for gx in (0, 4000):
        for strength, expected in ((5.4, 1), (5.5, 0)):
            result = run.success(World((gx, 0, -2000), 24, 1, 10, 1, 1, 2), landing, beam[0], raised,
                                 Link("ab", "FIXED", "P0", "P1", 1, 1, 1, strength, ".5 0 2.25 0 0 0 1 1 1 1"))
            assert summary(result)["broken"] == expected, result

    # Two connections at midspan share load according to area. The
    # smaller cannot carry even one piece alone. Their combined limit
    # brackets 20 N. Coincident off-centre supports also see bending.
    middle = ".5 0 2 0 0 0 1 1 1 1"
    for second, broken in ((.09, 0), (.05, 2)):
        result = run.success(World((0, 0, -10), 24, 2, 1, 1, 1, 10), *beam[:2],
                             support, bonds[0],
                             Link("left", "FIXED", "P0", "B", 1, 1, 1, .02, middle),
                             Link("right", "FIXED", "P1", "B", 1, 1, 1, second, middle))
        assert summary(result)["broken"] == broken, result

    # A driven block moves 0.4 mm, then strikes a weak pinned piece.
    # Speculative contact alone must neither break the bond nor move it.
    for hit in (False, True):
        path = [1.004, 1.0036, .99 if hit else 1.0032]
        samples = [f"{x} 0 2 0 0 0 1 1 1 1" for x in path]
        ram = replace(passive, name="R", mode=1, pose=samples[0])
        result = run.success(World((0, 0, 0), 240, 1, 1, 1, 1, 3), body, ram,
                             support, ("pose", "R", " ".join(samples)),
                             Link("pin", "FIXED", "A", "B", 1, 1, 1, .001, transform))
        assert summary(result)["broken"] == int(hit), result

    # Strike the weak end of an anchored row. The detached tip travels
    # away from the ram, while the rest retains every authored pose.
    track = [f"11 {y} 2 0 0 0 1 1 1 1" for y in (1.05, .98, .91, 1.2, 1.3)]
    ram = replace(passive, name="R", mode=1, pose=track[0], geometry=".3 .5 .3")
    result = run.success(World((0, 0, 0), 24, 1, 1, 1, 1, 5), *beam, ram,
                         support, ("pose", "R", " ".join(track)),
                         *bonds[:-1], replace(bonds[-1], threshold=.01),
                         Link("pin", "FIXED", "P0", "B", 1, 1, 1, 100, transform))
    assert summary(result)["broken"] == 1, result
    row = run.poses(5, 12)
    assert np.allclose(row[:, :-1], row[0, :-1]) and row[-1, -1, 1] < -.05

    # Below the bounce cutoff a high restitution value cannot consume
    # the release impulse. Throw a 1 kg sphere into an anchored box.
    elastic = replace(body, settings="1 0 1 0 0 0 0 0 0 1 .4 .5")
    ball = replace(elastic, name="R", mode=2, kind="SPHERE")
    ball = replace(ball, pose="1.1" + transform[1:], geometry=".5")
    samples = [f"{1.1 if i == 0 else 1.05}{transform[1:]} {int(i < 2)}" for i in range(8)]
    run.success(World((0, 0, 0), 10, 1, 10, 1, 1, 8), elastic, ball,
                support, ("pose", "R", " ".join(samples)),
                Link("pin", "FIXED", "A", "B", 1, 1, 1, .001, transform))
    assert run.poses(8, 2)[-1, 0, 0] < -.05

    # A face rotating around its centre closes on only one side. Averaging
    # the separating edge into the load would give zero normal velocity.
    start = "0 1 2 0 0 0 1 1 1 1"
    ram = replace(passive, name="R", mode=1, pose=start)
    for spin in (-1, 1):
        end = f"0 1 2 0 0 {spin * .04997917} .99875026 1 1 1"
        result = run.success(World((0, 0, 0), 24, 1, 1, 1, 1, 2), body, ram,
                             support, ("pose", "R", f"{start} {end}"),
                             Link("pin", "FIXED", "A", "B", 1, 1, 1, .001, transform))
        assert summary(result)["broken"] == 1, result

    # When the second edge starts closing, the same face still carries
    # about 1 N s. Do not halve the impulse as the edge crosses zero.
    for approach in (.99, 1.01):
        end = f"0 {1-approach/24} 2 0 0 .04165461 .99913207 1 1 1"
        result = run.success(World((0, 0, 0), 24, 1, 1, 1, 1, 2), body, ram,
                             support, ("pose", "R", f"{start} {end}"),
                             Link("pin", "FIXED", "A", "B", 1, 1, 1, .15, transform))
        assert summary(result)["broken"] == 0, result

    # Breaking must include the motor/spring rows even on otherwise free axes.
    for kind, settings in [
        ("MOTOR", " 1 5 1 0 0 0"),
        ("GENERIC_SPRING", " 0 -1 0 0" * 2 + " 0 -1 100 0" + " 0 -1 0 0" * 3),
    ]:
        loaded = replace(joint, kind=kind, threshold=.001, axes=settings)
        result = run.success(world, body, passive, loaded)
        assert summary(result)["broken"] == 1, result


def sleep(run):
    # Even below the authored cutoffs, uninterrupted motion must survive
    # the former two-second timeout in free flight and on a frictionless floor.
    floor = replace(passive, pose="0 0 1 0 0 0 1 1 1 1", geometry="2 2 .5")
    for step, cutoff, support in [(.01, .2, ()), (.01, .05, ()),
                                  (.0005, .2, ()), (.0005, .2, (floor,)),
                                  (.0001, .2, (floor,))]:
        distance = 31 * step
        moving = replace(body, mode=2, settings=f"1 0 0 0 0 1 0 0 0 1 {cutoff} .5")
        samples = [f"{0 if i == 0 else step}{transform[1:]} {int(i < 2)}" for i in range(32)]
        gravity = (0, 0, -10 if support else 0)
        run.success(World(gravity, 10, 4, 10, 1, 1, 32), moving, *support, ("pose", "A", " ".join(samples)))
        x = run.poses(-1)[-1, 0]
        assert abs(x - distance) < .5 * step, (x, distance)

    # Normal support cannot cancel a small tangential acceleration.
    slider = replace(body, settings="1 0 0 0 0 1 0 0 0 1 .4 .5")
    run.success(World((.001, 0, -10), 120, 1, 10, 1, 1, 241), slider, floor)
    assert .0019 < run.poses(-1)[-1, 0] < .0021

    # At 0.01 rad/s the centre stays put while the outer probes still move.
    spinning = replace(body, mode=2, settings="1 0 0 0 0 1 0 0 0 1 .2 .5")
    turned = f"0 0 2 0 0 {np.sin(.0005)} {np.cos(.0005)} 1 1 1"
    track = f"{transform} 1 {turned} 1" + f" {turned} 0" * 30
    run.success(World((0, 0, -10), 10, 4, 10, 1, 1, 32), spinning, floor, ("pose", "A", track))
    yaw = 2 * np.arcsin(run.poses(-1)[-1, 5])
    assert abs(yaw - .031) < .001, yaw


def collision_filters(run):
    # A disabled zero-threshold joint must never break. With two enabled joints,
    # breaking one must leave the collision filter held by the other.
    zero_g = replace(world, gravity=(0, 0, 0))
    overlap = replace(passive, pose=".8 0 2 0 0 0 1 1 1 1")
    holding = replace(joint, name="D", breaking=0)
    disabled = replace(joint, enabled=0)
    outputs = []
    for constraint, broken in [(disabled, 0), (joint, 1)]:
        result = run.success(zero_g, body, overlap, holding, constraint)
        assert summary(result)["broken"] == broken
        outputs.append(run.poses(-1).tobytes())
    assert outputs[0] == outputs[1]
    # Removing the final joint restores contacts only for overlapping masks.
    for mask, collides in [(2, False), (3, True)]:
        other = replace(overlap, settings=body_fields.replace("1 .4", f"{mask} .4"))
        run.success(zero_g, body, other, joint)
        x = run.poses(-1)[-1, 0]
        assert bool(x < -.01) == collides, (mask, x)


def fracture_load_checks(engine):

    def pose(x, y=0, z=0):
        return f"{x} {y} {z} 0 0 0 1 1 1 1"

    def box(name, x, y=0, z=0, mass=1, kind="ACTIVE 0", size=".5 .5 .5"):
        return Piece(str(name), kind.startswith("ACTIVE"), int(kind[-1]), "BOX",
                     f"{mass} 0 0 0 0 0 0 0 0 1 .4 .5", pose(x,y,z), size)

    def bond(a, b, limit, x=0, y=0, z=0):
        return Link(f"{a}_{b}", "FIXED", str(a), str(b), 1, 1, 1, limit, pose(x,y,z))

    def run(lines, frames=6, gravity=0, threads=1):
        result = engine.success(World((0, 0, gravity), 240, 1, 20, 1, 1, frames), *lines, extra=("--threads", str(threads)))
        return summary(result)["broken"], engine.poses(frames, -1)

    # A chunk drops out below two rough cut faces whose collision hulls
    # overlap. Their own bond fails too, but both still hang from the lintel.
    # Re-enabling contact across the closed seam fights the surviving welds.
    frames = 32
    pin = box("pin", 0, z=3, kind="PASSIVE 1", size="1 .5 .5")
    edge = [pin, ("pose", "pin", " ".join([pin.pose] * frames)),
            box("L", -.49, z=2), box("R", .49, z=2), box("loose", -.49, z=1),
            bond("L", "R", 0, z=2), bond("L", "loose", 0, -.49, z=1.5),
            bond("L", "pin", 100, -.49, z=2.5), bond("R", "pin", 100, .49, z=2.5)]
    result = engine.success(World((0, 0, -10), 24, 5, 10, 1, 1, frames), *edge)
    assert summary(result)["broken"] == 2
    poses = engine.poses(frames, 3)
    assert poses[-1, 2, 2] < 0
    settled = poses[8:, :2].astype(np.float64)
    # Orthographic seam render of both front faces at 2 mm/pixel.
    # Cast +Y rays into each unit box in its local frame. Render the faces
    # separately so that one moving shard cannot mask the other's motion.
    z, x = np.ogrid[1.481:2.52:.002, -.039:.04:.002]
    def render(pose):
        px, _, pz, qx, qy, qz, qw = pose
        axes = np.array(Quaternion((qw, qx, qy, qz)).to_matrix())
        # Project onto the local -Y face along the camera direction.
        dx, dz = x - px, z - pz
        dy = (-.5 - dx * axes[0, 1] - dz * axes[2, 1]) / axes[1, 1]
        def inside(i):
            return np.abs(dx * axes[0, i] + dy * axes[1, i] + dz * axes[2, i]) <= .5
        return inside(0) & inside(2)

    for shard in range(2):
        first = render(poses[0, shard])
        assert first.any() and not first.all()
        for sample in settled[:, shard]:
            assert not np.any(render(sample) ^ first)
    # Below 10 micrometres RMS per axis and 1e-5 per quaternion component.
    assert settled.var(axis=0).max() < 1e-10
    assert np.max(np.abs(settled - poses[0, :2])) < 1e-5

    # Disable the right support after the midpoint checkpoint. The
    # overlapping faces must separate in the very first unheld step.
    engine.success(World((0, 0, -10), 24, 1, 10, 1, 1, frames), *edge,
                   ("joint", 20, "R_pin", 0, 1, 1, 100))
    released = engine.poses(frames, 3)
    assert released[19, 1, 0] - released[18, 1, 0] > .001

    # Four suspended 1 kg chips. Gravity loads each seam in pure
    # tension at 10 N. Cross that limit without an impact or timer.
    for force in (10.1, 9.9):
        chips = [box(i, 2*i, z=1) for i in range(4)]
        pins = [box(f"pin{i}", 2*i, z=2, kind="PASSIVE 0") for i in range(4)]
        links = [bond(i, f"pin{i}", force/240, 2*i, z=1.5) for i in range(4)]
        broken, motion = run(chips + pins + links, frames=106, gravity=-10)
        assert broken == (4 if force < 10 else 0)
        drop = motion[0, :, 2] - motion[-1, :, 2]
        assert np.all(drop > .94) if broken else np.all(np.abs(drop) < 1e-5)

    # Two glued point fragments have zero inertia about the bond axis.
    points = [Piece(name, True, 0, "CONVEX_HULL", "1 0 0 0 0 0 0 1 0 1 .4 .5", pose(x), "0 0 0")
              for name, x in (("A", -1), ("B", 1))]
    broken, motion = run([*points, bond("A", "B", 100)], gravity=-10)
    assert not broken and np.isfinite(motion).all() and np.all(motion[-1, :, 2] < 0)

    # Two supports at the point transmit force without an angular couple.
    pin = replace(points[0], pose=pose(0))
    broken, motion = run([pin, box("L", -4, kind="PASSIVE 0"), box("R", 4, kind="PASSIVE 0"),
                          bond("A", "L", 100), bond("A", "R", 100)], gravity=-10)
    assert not broken and np.isfinite(motion).all() and np.allclose(motion[:, 0, 2], 0)

    anchor = box("G", 0, 0, -50, kind="PASSIVE 0")

    def throw(name, start, step, frames=6, y=0, **kw):
        samples = [f"{pose(start + min(i, 1)*step, y)} {int(i < 2)}" for i in range(frames)]
        return [box(name, start, y, kind="ACTIVE 2", **kw), ("pose", name, " ".join(samples))]

    # This cast transfers momentum while the 1e8 kg driver's velocity
    # change rounds to zero in float. Check at the first hit, before
    # any later discrete contacts can break the joint.
    target = [box("P", 0), box("Q", 0, 1), bond("P", "Q", 1, y=.5)]
    assert run(target + throw("D", -1.69, .4, 3, mass=1e8), frames=3)[0] == 1

    # At a remote shared pin the moment arm can dwarf the section.
    # Both connections should snap, without losing a matrix pivot.
    remote = bond("P", "G", 1, 1e9)
    assert run([anchor, box("P", 0), remote, replace(remote, name="other")],
               gravity=-10, frames=2)[0] == 2

    # A 10 mg, 10 cm cube clamped at its end has 0.1 mN shear
    # and 0.3 mN equivalent bending demand even at tiny inertia.
    light = [anchor, box("P", .05, mass=1e-5, size=".05 .05 .05")]
    assert run(light + [bond("P", "G", .00031/240)], gravity=-10, frames=2)[0] == 1
    assert run(light + [bond("P", "G", .00032/240)], gravity=-10, frames=2)[0] == 0

    # Six unit cubes. Contact bearings 5 m apart give 30 N each, so
    # M_mid = 30*2.5 - 10*(2.5+1.5+.5) = 30 Nm. The middle section
    # has zero shear and Z/A = 1/6 m. Narrow bearings allow 0.3 Nm
    # of reaction eccentricity. Free fall should carry no dead load.
    def span(limit):
        return ([box(i, i, z=1) for i in range(6)] +
                [bond(i, i+1, limit/240, i+.5, z=1) for i in range(5)])

    bearings = [box(f"G{i}", i, kind="PASSIVE 0", size=".01 .4 .5") for i in (0, 5)]
    assert run(span(1), gravity=-10)[0] == 0
    assert run(span(183) + bearings, gravity=-10)[0] == 0
    assert run(span(177) + bearings, gravity=-10, frames=2)[0] == 1

    # At the first internal section of a cantilever, the five outboard
    # pieces exert 50 N and 125 Nm. Combined limit hypot(50,750)=751.665 N.
    clamp = [anchor, bond(0, "G", 100, -.5, z=1)]
    assert run(span(752) + clamp, gravity=-10)[0] == 0
    assert run(span(751) + clamp, gravity=-10, frames=2)[0] == 1

    # Three 1 kg shelves share a post but have separate bearings at
    # their far ends. Each carries about 5 N at either end. Concentrating
    # the three bearing reactions on one shelf creates fictitious bending.
    rack = [box("post", 0, z=1.5, size=".05 .5 1.5"),
            box("base", 0, z=-.5, kind="PASSIVE 0", size=".1 .6 .5")]
    for i in range(3):
        z = i + .5
        rack.extend([box(i, 1, z=z, size=".95 .5 .05"),
                     bond("post", i, 40/240, .05, z=z),
                     box(f"rail{i}", 1.9, z=z-.1, kind="PASSIVE 0", size=".05 .5 .05")])
    assert run(rack, gravity=-10)[0] == 0
    # With the last bearing removed its 9.5 Nm cantilever moment
    # exceeds the same joint's capacity even at the full shelf depth.
    assert run(rack[:-1], gravity=-10)[0] > 0

    # A 280 mm slab on four columns, 5 m between bearing centres.
    # Withdraw one column after a settled interval. The unsupported
    # corner must drop relative to the two adjacent bearings.
    def floor_panel(remove):
        panel = []
        limit = 2e6 * .5 * .28 / 240
        for i in range(11):
            for j in range(11):
                k = i*11 + j
                panel.append(box(k, i*.5, j*.5, 2.14, mass=2350*.5*.5*.28, size=".25 .25 .14"))
                if i:
                    panel.append(bond(k-11, k, limit, i*.5-.25, j*.5, 2.14))
                if j:
                    panel.append(bond(k-1, k, limit, i*.5, j*.5-.25, 2.14))
        for x, y in [(5, 0), (0, 5), (5, 5)]:
            panel.append(box(f"G{x}{y}", x, y, 1, kind="PASSIVE 0", size=".2 .2 1"))
        panel.append(box("P", 0, z=1, kind="PASSIVE 1", size=".2 .2 1"))
        panel.append(("pose", "P", " ".join(pose(0, z=-2 if remove and i >= 5 else 1) for i in range(60))))
        return run(panel, frames=60, gravity=-9.81)

    assert floor_panel(False)[0] == 0
    count, floor = floor_panel(True)
    assert 0 < count < 220 and np.allclose(floor[:5, :, 2], 2.14, atol=1e-4)
    assert floor[-1, 0, 2] < min(floor[-1, 10, 2], floor[-1, 110, 2]) - .1

    # A 4.5 x 3 m wall, 0.2 m thick. A 500 kg ball at 5 m/s carries
    # 6250 J. The footing holds under gravity. Only part of the wall
    # should detach, and the released pieces must respect that budget.
    wall = [box("G", 0, z=-.1, kind="PASSIVE 0", size="6 6 .1")]
    for i in range(9):
        for j in range(6):
            k, x, z = i*6+j, (i-4)*.5, .25+j*.5
            wall.append(box(k, x, z=z, mass=117.5, size=".25 .1 .25"))
            if i:
                wall.append(bond(k-6, k, 2e5/240, x-.25, z=z))
            wall.append(bond(k-1 if j else "G", k, 2e5/240, x, z=z-.25))
    assert run(wall, gravity=-9.81)[0] == 0
    ball = Piece("R", True, 2, "SPHERE", "500 0 0 0 0 0 0 0 0 1 .4 .5", pose(0, -1, 1.25), ".4")
    track = ("pose", "R", " ".join(
        f"{pose(0,-1+min(i,1)*5/240,1.25)} {int(i<2)}" for i in range(60)))
    count, motion = run([*wall, ball, track], frames=60, gravity=-9.81)
    assert 0 < count < 102 and motion[-1, :-1, 1].max() > .1
    speed = np.diff(motion[:, :, 1], axis=0) * 240
    assert np.max((117.5*(speed[:, :-1]**2).sum(axis=1) + 500*speed[:, -1]**2)/2) < 6300

    # Strong beam, weak foundation. The blow lands on the far end.
    beam = [anchor, box("A", 0), box("B", 1), bond("A", "B", 100), bond("A", "G", 1)]
    broken, poses = run(beam + throw("R", 2.1, -.08))
    assert broken == 1 and poses[-1, 0, 0] < 0, (broken, poses[-1])

    # With all angular axes locked the ram still transfers linear momentum.
    count, motion = run(beam + throw("R", 2.1, -.08) + [("locks", "R", 56)])
    assert count == 1 and motion[-1, 0, 0] < -.01, motion[-1]

    for inert in ("NONE", "FORCE"):
        count, motion = run(beam + throw("R", 2.1, -.08) + [Field(0, inert, owner="A", strength=0)])
        assert count == broken and np.array_equal(poses, motion), (inert, count, broken, np.max(abs(poses - motion)))

    # Each load fits separately. Together the downward tap and both
    # pieces' weight exceed the single footing's 0.15 N s capacity.
    post = [anchor, box("A", 0), box("B", 0, z=1), bond("A", "B", 100), bond("A", "G", .15)]
    tap = [box("R", 0, z=2, kind="PASSIVE 1", mass=.1),
           ("pose", "R", " ".join(pose(0, z=z) for z in [2, 1.996, 3, 3, 3, 3]))]
    assert run(post, gravity=-10)[0] == run(post + tap)[0] == 0
    assert run(post + tap, gravity=-10)[0] == 1

    # Two columns and a lintel. Cut one footing with an upward tap.
    # Together the footings carry the weight, neither can carry it alone.
    # The remaining footing fails under gravity alone.
    building = [anchor, box("A", -1), box("B", 1), box("C", 0, z=1, size="1.5 .5 .5"),
                bond("A", "C", 100, -1, z=.5), bond("B", "C", 100, 1, z=.5),
                bond("A", "G", .08, -1), bond("B", "G", .08, 1)]
    assert run(building, gravity=-10)[0] == 0
    ram = [box("R", -1, z=-1.001, kind="PASSIVE 1", mass=.18),
           ("pose", "R", " ".join(pose(-1, z=x) for x in [-1.001, -.996] + [-3]*118))]
    assert run(building + ram, frames=120)[0] == 1
    # Restore gravity only after the ram is gone to isolate dead load.
    broken, poses = run(building + ram + [("gravity", 5, (0, 0, -10), 1)], frames=120)
    assert broken == 2 and poses[3, 2, 2] == 1 and poses[-1, 2, 2] < .1
    broken, poses = run(building + ram, frames=120, gravity=-10)
    assert broken == 2 and poses[-1, 2, 2] < .1, (broken, poses[-1])

    # Broad dynamic ram with high transverse inertia hits five leaves.
    leaves = [box(f"P{i}", 0, i-2, size=".5 .48 .5") for i in range(5)]
    pins = [bond(f"P{i}", "G", .01) for i in range(5)]
    ties = [bond(f"P{i}", f"P{i+1}", .01) for i in range(4)]
    broken, poses = run([anchor, *leaves, *pins, *ties, *throw("R", 1.08, -.08, size=".5 50 .5")])
    v = (poses[-1, :, :3] - poses[-2, :, :3]) * 240
    assert broken == 9 and np.all(v[:5, 0] < 0), (broken, v)
    assert np.sum(v*v) <= 19.2**2 * 1.001 and np.isclose(v[:, 0].sum(), -19.2, atol=.01), v

    # A free elastic target can take nearly all the ram's energy before
    # the pinned leaf is released. Only the remaining loss is available.
    ram = throw("R", 1.08, -.08, size=".5 50 .5")
    ram[0] = replace(ram[0], settings="1 0 1 0 0 0 0 0 0 1 .4 .5")
    free = replace(box("F", 0, 1), settings=ram[0].settings)
    broken, poses = run([anchor, box("A", 0, -1), free, bond("A", "G", .01), *ram])
    v = (poses[-1, :, :3] - poses[-2, :, :3]) * 240
    assert broken == 1 and v[1, 0] < -18 and np.sum(v*v) <= 19.2**2 * 1.001, v

    pinned = [anchor, box("A", 0), bond("A", "G", .01)]
    # The first projectile intercepts the second before its cast reaches A.
    shots = throw("L", -13, 8, 3) + throw("R", 8, -4, 3)
    for i, mask in ((0, 2), (2, 3)):
        shots[i] = replace(shots[i], settings=shots[i].settings.replace("1 .4 .5", f"{mask} .4 .5"))
    # L passes through the panel mask. R would hit it beyond the intercept.
    panel = [anchor, box("A", -.5), bond("A", "G", .01)]
    assert run(panel + shots[2:], frames=3)[0] == 1
    broken, poses = run(panel + shots, frames=3)
    assert broken == 0, (broken, poses[:, :, 0])

    # Collinear simultaneous hits compress the leaf but transmit zero
    # resultant force or moment to its central pin.
    both = pinned + throw("L", -1.08, .08) + throw("R", 1.08, -.08)
    for threads in (1, 4):
        broken, poses = run(both, threads=threads)
        assert broken == 0 and abs(poses[-1, 0, 0]) < 1e-5, (broken, poses[-1])

    # Frictionless rams slide past each other while breaking separate
    # pins. Their net momentum vanishes, but each leaf must move.
    pair = [anchor, box("A", 1, .5, size=".5 .45 .5"), box("B", -1, -.5, size=".5 .45 .5"),
            bond("A", "G", .01), bond("B", "G", .01),
            *throw("R", -.08, .08, y=.5), *throw("L", .08, -.08, y=-.5)]
    broken, poses = run(pair)
    assert broken == 2 and poses[-1, 0, 0] > 1.1 and poses[-1, 1, 0] < -1.1, poses[-1]

    tiny = [anchor, box("A", 0, mass=1e-6), bond("A", "G", 2e-7)]
    assert run(tiny + throw("R", 1.005, -.003, mass=1e-6))[0] == 1

    # A centred blow along Y cannot torque the stack about Z. Accumulating
    # world coordinates in float used to put the COM outside the material.
    def stack(x):
        n = 10001
        blocks = [box(f"S{i}", x, z=(i-n//2)*.125, size=".5 .5 .05") for i in range(n)]
        links = [bond(f"S{i}", f"S{i+1}", 1e10, x, z=(i-n//2+.5)*.125) for i in range(n-1)]
        path = [pose(x, y) for y in (1, .98, 1.2, 2)]
        driver = box("R", x, 1, kind="PASSIVE 1", size=".5 .5 .04")
        return run([*blocks, *links, driver, ("pose", "R", " ".join(path))], frames=4)[1][-1, n//2]

    near, far = stack(0), stack(1000000)
    assert near[1] < 0 and np.allclose(near[1:], far[1:], atol=1e-5), (near, far)

    # A 40 km horizontal cantilever would exceed the bending limit.
    # Hang the chain axially so its maximum load is just 400 kN.
    n = 40000
    chain = [box(f"Link{i}", 0, z=-100-i) for i in range(n)]
    chain.extend(bond(f"Link{i}", f"Link{i+1}", 1e6, z=-100.5-i) for i in range(n-1))
    assert run([anchor, *chain, bond("Link0", "G", 1e6, z=-99.5)], frames=2, gravity=-10)[0] == 0


def engine_checks(root):
    from rigid_cases import check as rigid_cases
    from mesh_contacts import check as mesh_contacts
    run = Engine(root)
    for test in (rigid_cases, mesh_contacts, coincident_boxes, tilted_column, resting_hull, host_fields, publication_limits, changing_shapes,
                 mesh_inertia, sidecars,
                 motors_and_tracks, crossings, collision_shapes, invalid_inputs, timing, breaking,
                 structures, sleep, collision_filters, fracture_load_checks):
        test(run)
    resume_benchmarks(root)
    print("PASS engine validation, timing and constraints", flush=True)
