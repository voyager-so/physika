"""Black-box engine tests run with Blender's Python against the installed binary."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

from mathutils import Quaternion
import numpy as np
from physika import _addon as addon


dust = "dust CONCRETE .1 1 .68"
world = "world 0 0 -10 10 4 10 1 1 3 0"
transform = "0 0 2 0 0 0 1 1 1 1"
body_fields = "1 0 0 0 0 0 0 0 0 1 .4 .5"
body = f"body A ACTIVE 0 1 BOX {body_fields} {transform} .5 .5 .5"
passive = body.replace("A ACTIVE", "B PASSIVE")
joint = f"constraint C FIXED A B 1 1 1 0 {transform}"


def summary(result):
    last = result.stdout.splitlines()[-1]
    assert last.startswith("DONE "), result
    return json.loads(last[5:])


class Engine:
    def __init__(self, root):
        self.root = root
        self.source = root / "input 東京"
        self.output = root / "motion 東京"

    def __call__(self, *lines, extra=(), out=None, header="physika 1"):
        self.source.write_text("\n".join((header, *lines)) + "\n")
        return subprocess.run([addon.ENGINE, self.source, out or self.output, *extra],
                              capture_output=True, text=True, timeout=10)

    def success(self, *lines, **options):
        result = self(*lines, **options)
        assert result.returncode == 0, result
        return result

    def poses(self, *shape):
        return np.fromfile(self.output, "<f4", offset=8).reshape(*shape, 7)


def resting_hull(run):
    output = run.output
    # Resting hull from pile-10k. A 5 mm floor margin exposes a reversed
    # EPA normal that pushed the hull down 189 mm in the first step.
    fixture = Path(__file__).with_name("hull-on-box.scene")
    result = subprocess.run([addon.ENGINE, fixture, output, "--threads", "1"],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result
    heights = run.poses(4)[:, 2]
    assert np.all(abs(heights - heights[0]) < .002), heights


def host_fields(run):
    source = run.source
    output = run.output
    # Physical fields on both sides of a host request. Uneven job ranges
    # must preserve every sample, its order, and the noisy force sum.
    targets = [body.replace("A ACTIVE", f"t{i} ACTIVE").replace(transform, f"{2*i}" + transform[1:])
               for i in range(17)]
    params = "PLANE SPHERE 0 0 0 24 1 1 0 0 0 0 0 0 1 0 0 0 -1 0 0 -1 0"
    fields = [f"field 2 0 - WIND {params} noise 1 42", f"field 2 1 - TEXTURE {params}",
              f"field 2 2 - WIND {params} noise 2 37", f"field 2 3 - FORCE {params}"]
    source.write_text("\n".join(("physika 1", world, *targets, *fields)) + "\n")
    samples = "".join(f"{i} 0 0 1\n" for i in range(len(targets))) * 8
    def field_run(threads):
        result = subprocess.run([addon.ENGINE, source, output, "--threads", str(threads)],
                                input=samples, capture_output=True, text=True, check=True, timeout=10)
        requests = [line for line in result.stdout.splitlines() if line.startswith("SAMPLE ")]
        assert len(requests) == 8 and list(map(float, requests[0].split()[3::3])) == list(range(0, 34, 2))
        return requests, output.read_bytes()

    assert field_run(1) == field_run(4)
    extreme = params.replace("24 1 1 ", "24 1e30 1e30 ")
    result = run(world, *targets, f"field 2 0 - WIND {extreme}", extra=("--threads", "4"))
    assert result.returncode == 1 and "non-finite field force" in result.stderr, result


def publication_limits(run):
    root = run.root
    source = run.source
    output = run.output
    # A successful retry atomically replaces an older result. Refusal leaves
    # that result byte-for-byte intact and never publishes a new destination.
    if sys.platform == "linux" and shutil.which("prlimit"):
        import resource

        def limited(which, cap, target):
            # Use a separate process to set hard limits without forking Blender's
            # Python callbacks or lowering the limit on the test runner itself.
            command = ["prlimit", f"--{which}={cap}:{cap}", "--", addon.ENGINE,
                       source, target, "--threads", "1"]
            return subprocess.run(command, capture_output=True, text=True, timeout=10)

        source.write_text("\n".join(("physika 1", world, body)) + "\n")
        output.write_bytes(b"older completed result")
        result = limited("fsize", 64, output)
        assert result.returncode == 1 and "file size limit" in result.stderr and "92 bytes" in result.stderr, result
        assert output.read_bytes() == b"older completed result" and not result.stdout
        missing = root / "refused-motion"
        result = limited("as", 512 << 20, missing)
        assert result.returncode == 1 and "Insufficient memory" in result.stderr and "MiB" in result.stderr, result
        assert not missing.exists() and not list(root.glob(".physika-partial-*"))

        # Lower the cap after the disk preflight to exercise the actual
        # buffered write/close failure while preserving the previous result.
        texture = "field 2 0 - TEXTURE POINT SPHERE 0 0 0 24 1 1 0 0 0 0 0 0 0 0 1 0 -1 0 0 -1 0"
        with source.open("a") as scene:
            scene.write(texture + "\n")
        with subprocess.Popen([addon.ENGINE, source, output, "--threads", "1"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                assert proc.stdout.readline().startswith(b"PROGRESS ")
                assert proc.stdout.readline().startswith(b"SAMPLE ")
                assert output.read_bytes() == b"older completed result"
                stage, = root.glob(".physika-partial-*")
                assert stage.stat().st_mode & 0o077 == 0
                resource.prlimit(proc.pid, resource.RLIMIT_FSIZE, (64, 64))
                _, error = proc.communicate(b"0 0 0 1\n" * 8, timeout=10)
                assert proc.returncode == 1 and b"file size limit" in error and b"92 bytes" in error, error
            finally:
                if proc.poll() is None:
                    proc.kill()
        assert output.read_bytes() == b"older completed result"
        assert not list(root.glob(".physika-partial-*"))


def changing_shapes(run):
    for hull in ("1 0 0 0", "2 0 0 0 1 0 0", "3 0 0 0 1 0 0 0 1 0",
                 "3 0 0 0 .02 0 0 .01 .00001 0",
                 "4 0 0 0 .0005 0 0 0 .0005 0 0 0 .0005"):
        shard = f"body A ACTIVE 0 1 CONVEX_HULL 1 1e33 0 0 0 1 0 0 0 1 1e20 1e30 {transform} {hull}"
        result = run(world, shard, "material 2 A 2 1e33 0 0 0")
        assert result.returncode == 0, result
        poses = run.poses(3)
        assert np.isfinite(poses).all() and poses[-1, 2] < poses[0, 2]

    # The center of this tetrahedron moves when scaled. Its locked origin must stay put.
    offset = f"body A ACTIVE 0 1 CONVEX_HULL {body_fields} {transform} 4 0 0 0 1 0 0 0 1 0 0 0 1"
    result = run(world, offset, "locks A 63", "resize 2 A 3 1 1")
    assert result.returncode == 0, result
    poses = run.poses(3)
    assert np.allclose(poses[:, :3], [0, 0, 2], atol=.001), poses

    # Both a lifted triangle and a taller box must intercept the falling cube.
    plane = f"body B PASSIVE 0 1 MESH {body_fields} 0 0 0 0 0 0 1 1 1 1 -5 -5 0 5 -5 0 0 5 0"
    for support, change in [(plane, "deform 2 B -5 -5 1 5 -5 1 0 5 1"),
                            (passive.replace(transform, "0 0 0 0 0 0 1 1 1 1"), "resize 2 B 5 5 2")]:
        result = run(world.replace("1 3 0", "1 12 0"), body, support, change)
        assert result.returncode == 0, result
        z = run.poses(12)[-1, 2]
        assert abs(z - 1.5) < .03, z

    asleep = body.replace(body_fields, "1 0 0 0 0 1 1 0 0 1 .4 .5")
    support = passive.replace(transform + " .5 .5 .5", "0 0 0 0 0 0 1 1 1 1 2 2 1.5")
    result = run(world, asleep, support, "resize 2 B 1 1 .1")
    assert result.returncode == 0, result
    assert run.poses(3)[-1, 2] < 1.9

    excluded = support.replace(body_fields, "1 0 0 0 0 0 0 0 0 2 .4 .5")
    result = run(world, asleep, excluded, "resize 2 B 1 1 .1")
    assert result.returncode == 0, result
    assert run.poses(3)[-1, 2] == 2

    # A non-solid keeps its finite surface, with no invented thickness.
    sheet = f"body A ACTIVE 0 1 MESH {body_fields} {transform} moments 1 1 0 -3 -3 0 3 -3 0 0 3 0"
    for surface in [sheet, sheet.split("moments")[0] + "0 0 0 100 0 0 0 .01 0", sheet + " -3 -3 0 3 -3 0 0 0 1"]:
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
    pivot = "world 0 -10 0 100 1 100 1 1 2 0"
    base = "body A ACTIVE 0 1 {} 7 0 0 0 0 0 0 1 .04 1 .4 .5 0 0 0 0 0 0 1"
    for lines, alpha in [
            ([base.format("MESH") + " 2 1 1 " + data], -10/3),
            ([base.format("COMPOUND") + " 1 1 1", "child A MESH .04 0 0 0 0 0 0 1 2 1 1 " + data,
              "child A BOX 0 -.5 -.5 0 0 0 0 1 1 1 1 .5 .5 .5"], -95/(30+2/3))]:
        run.success(pivot, *lines, "locks A 31")
        pose = run.poses(2)[1]
        assert np.allclose(pose[:3], 0, atol=1e-5), pose
        assert np.isclose(2*pose[5]*100**2, alpha, rtol=.001), pose

    # The nearest hull plane of this thin plate is almost always the top
    # or bottom. A ball must pass through its deep lateral notch.
    plate = base.format("MESH") + " 1 1 .01 " + data
    ball = f"body B ACTIVE 0 1 SPHERE {body_fields} 1.25 1.25 1 0 0 0 1 1 1 1 .1"
    run.success("world 0 0 -10 24 10 10 1 1 16 0", plate, "locks A 63", ball)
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
        run.success("world 0 0 -10 24 10 10 1 1 16 0", base.format("MESH") + " 1 1 1 " + geometry,
                    "locks A 63", ball)
        assert run.poses(16, 2)[-1, 1, 2] < -.5

    # An open Animated paddle lifts a box. Releasing the same geometry
    # uses triangle leaves even when a kinematic BVH is already cached.
    origin = "0 0 0 0 0 0 1 1 1 1"
    paddle = f"body P ACTIVE 1 1 MESH {body_fields} {origin} -4 -4 0 4 -4 0 0 4 0"
    raised = origin.replace("0 0 0", "0 0 .2", 1)
    track = f"track P 3 {origin} {raised} {raised}"
    run.success(world, paddle, track, body.replace(transform, origin.replace("0 0 0", "0 0 .5", 1)))
    assert run.poses(3)[-1, 2] > .65
    sampled = paddle.replace("ACTIVE 1", "ACTIVE 2")
    run.success(world, sampled, f"track P 3 {origin} 1 {raised} 1 {raised} 2", body)
    released = paddle.replace("P ACTIVE 1", "Q ACTIVE 2")
    result = run(world, paddle, track, released, f"track Q 3 {origin} 1 {raised} 1 {raised} 0")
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
    for kind, geometry in [("MESH", mesh_data(small)), ("CONVEX_HULL", "8 " + mesh_data(np.unique(small, axis=0)))]:
        run.success("world 0 -10 0 1000 1 100 1 1 2 0",
                    f"body A ACTIVE 0 1 {kind} {light} {origin} {geometry}", "locks A 31")
        pose = run.poses(2)[1]
        omega = 2 * np.arctan2(pose[5], pose[6]) / dt
        expected = -10 * .005 * dt / (.01**2 / 6 + .005**2)
        assert np.isclose(omega, expected, rtol=.001), (kind, omega, expected)

    mesh = f"body A ACTIVE 0 1 MESH {body_fields} {origin} "
    # Separate watertight components may meet at a corner. Translation
    # through that corner and complete enclosure both share volume.
    for sign in (1, -1):
        run.success("world 0 -10 0 1000 1 100 1 1 2 0",
                    mesh + mesh_data(sign * np.vstack((cube, cube + 1))), "locks A 31")
        # Only the solid has an offset COM and turns about the pin.
        pose = run.poses(2)[1]
        omega = 2 * np.arctan2(pose[5], pose[6]) / dt
        assert sign * omega < 0, omega
    for other in (cube + .75, cube * .5):
        result = run(pivot, mesh + mesh_data(np.vstack((cube, other))))
        assert result.returncode == 1 and "overlapping" in result.stderr, result
    run.success(pivot, mesh + mesh_data(np.vstack((cube * 4, -cube * 2, cube))))
    for duplicate in [np.vstack((cube, cube, cube + [6, 0, 0])), np.repeat(cube.reshape(-1, 9), 2, axis=0)]:
        result = run(pivot, mesh + mesh_data(duplicate))
        assert result.returncode == 0, result.stderr
        assert np.isfinite(run.poses(-1)).all()
    # Subdivision defeats duplicate detection by complete edge keys.
    a, b, c = cube.reshape(-1, 3, 3).transpose(1, 0, 2)
    u, v, w = (a+b)/2, (b+c)/2, (c+a)/2
    split = np.stack([a,u,w, u,b,v, w,v,c, u,v,w], axis=1).reshape(-1, 3)
    result = run(pivot, mesh + mesh_data(np.vstack((cube, split, cube + [6,0,0]))))
    assert result.returncode == 1 and "overlapping" in result.stderr, result
    large = np.vstack([cube*8e8 + [5.5e8, y, 0] for y in (-5e8, 5e8)])
    result = run(pivot, mesh + mesh_data(large))
    assert result.returncode == 1 and "collision compound centre" in result.stderr, result
    # Concentric walls already require more leaves than the decomposition
    # can produce. Reject before testing every cavity against every shell.
    walls = np.arange(8194, 0, -1)
    walls[1::2] *= -1
    nested = walls[:, None, None] * (cube * 2).astype(int)
    result = run(pivot, mesh + mesh_data(nested))
    assert result.returncode == 1 and "too many disconnected mesh solids" in result.stderr, result
    # A slender analytic box still has well-defined principal moments.
    run.success(pivot, body.replace(".5 .5 .5", ".0005 .0005 5"))
    bar = cube * [32, 1, 1] + [16, 0, 0]
    result = run(pivot, mesh + mesh_data(np.vstack((bar, bar + [2**27, 0, 0]))))
    assert result.returncode == 1 and "principal inertia outside solver precision" in result.stderr, result

    result = run(pivot, base.format("COMPOUND") + " 1 1 1",
                 f"child A MESH 0 {origin} 0 0 0 100 0 0 0 .01 0")
    assert result.returncode == 0, result.stderr
    result = run(world, f"body A ACTIVE 0 1 CONVEX_HULL {body_fields} {transform} 2 0 0 0 1 0 0",
                 "locks A 16", "material 2 A 2 .5 0 0 0")
    assert result.returncode == 0, result.stderr
    assert np.isfinite(run.poses(-1)).all()

    # Exact zero moments from a line of points do not lose precision
    # through a parallel-axis subtraction.
    result = run(pivot, base.format("COMPOUND") + " 1 1 1",
                 "child A CONVEX_HULL 0 -1 0 0 0 0 0 1 1 1 1 1 0 0 0",
                 "child A CONVEX_HULL 0 1 0 0 0 0 0 1 1 1 1 1 0 0 0")
    assert result.returncode == 0, result.stderr
    assert np.isfinite(run.poses(-1)).all()

    # The parallel-axis sum for widely separated primitive children
    # can lose the same axial moment in single precision.
    result = run(pivot, base.format("COMPOUND") + " 1 1 1",
                 "child A BOX 0 100000 100004 0 0 0 0 1 1 1 1 .5 .5 .5",
                 "child A BOX 0 -100000 -100004 0 0 0 0 1 1 1 1 .5 .5 .5")
    assert result.returncode == 1 and "principal inertia outside solver precision" in result.stderr, result

    result = run(pivot, base.format("COMPOUND") + " 1 1 1",
                 "child A BOX 0 4096 1 0 0 0 0 1 1 1 1 2.25 2.25 2.25",
                 "child A BOX 0 -4096 -1 0 0 0 0 1 1 1 1 2.25 2.25 2.25")
    assert result.returncode == 1 and "principal inertia outside solver precision" in result.stderr, result

    # At default density the inertia overflows float. At 1 kg it fits.
    # Increase gravity so the angular step clears Jolt's rotation cutoff.
    run.success("world 0 0 -1000000 100 1 100 1 1 2 0",
                mesh + mesh_data(cube * 1e8 + [0, 5e7, 0]), "locks A 55")
    pose = run.poses(2)[1]
    assert np.isclose(2 * pose[3] * 100, -1.2e-4, rtol=.001), pose

    run.success("world 0 0 -10 24 10 10 1 1 30 0", base.format("MESH") + " 1 1 1 " + ' '.join(cavity),
                "locks A 63", ball.replace("1.25 1.25 1", "0 0 0"))
    bottom = run.poses(30, 2)[-1, 1, 2]
    assert abs(bottom + .86) < .02, bottom

    # A pinned singleton already has its rest rotation before and after release.
    rotated = f"body A ACTIVE 0 1 MESH {body_fields} 0 0 5 0 0 .6 .8 1 1 1 " + data
    run.success(world, rotated, passive, joint)
    poses = run.poses(3)
    assert np.allclose(poses[:, 3:], (0, 0, .6, .8), atol=1e-5), poses
    assert poses[-1, 2] < 5


def sidecars(run):
    # A free-falling pair breaks in midair. Integrated cross section must
    # fade independently of grid width, without perturbing the rigid solve.
    pair = (world, body, body.replace("A ACTIVE", "B ACTIVE").replace(transform, "1" + transform[1:]), joint)
    run.success(*pair)
    motion = run.output.read_bytes()
    replace_motion(run, pair, motion)
    debris(run, pair, motion)
    dust_output(run, pair, motion)
    scoped = run.root / "scoped"
    run.success(*pair, "chips CONCRETE 1 A B", "dust CONCRETE .1 1 0 A", out=scoped)
    for file, folder in [("chips", "debris-1"), ("tiles", "motion-0.1")]:
        assert (scoped / file).read_bytes() == (run.root / folder / file).read_bytes(), file
    other = run.root / "filtered"
    run.success(*pair, passive.replace("body B ", "body P ").replace(transform, "9" + transform[1:]),
                "chips GLASS 1 P", dust + " P", dust + " B", out=other)
    assert not (other / "chips").exists()
    assert [bool(len(t)) for t in tile_frames(other, 6)] == [False, False, False, True, False, True]
    dust_collisions(run, pair)
    impact_emission(run, pair)


def replace_motion(run, pair, motion):
    root, output = run.root, run.output
    if os.name == "nt":
        parent = root / ("p" * (245 - len(str(root)) - 1))
        parent.mkdir()
        target = parent / "m"
        target.write_bytes(b"old")
        with target.open("rb") as reader:
            result = run(*pair, out=target)
            assert result.returncode == 1 and "in use" in result.stderr and "PROGRESS" not in result.stdout, result
            assert reader.read() == target.read_bytes() == b"old"
        import _winapi
        import msvcrt
        # GENERIC_READ, SHARE_READ | SHARE_WRITE | SHARE_DELETE, OPEN_EXISTING.
        handle = _winapi.CreateFile(str(target), 0x80000000, 7, 0, 3, 0, 0)
        with os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb") as reader:
            result = run.success(*pair, out=target)
            assert target.read_bytes() == motion, result
            assert reader.read() == b"old"
    if os.name == "posix":
        link = root / "motion-link"
        link.symlink_to(output.name)
        output.write_bytes(b"older result")
        output.chmod(0o600)
        result = run.success(*pair, out=link)
        assert link.is_symlink() and output.read_bytes() == motion, result
        assert output.stat().st_mode & 0o777 == 0o600


def debris(run, pair, motion):
    root = run.root
    for amount in (-1, 101):
        assert run(*pair, f"debris {amount}", out=root / "invalid").returncode
    for amount in (0, 1, 2):
        target = root / f"debris-{amount}"
        result = run.success(*pair, f"debris {amount}", out=target)
        assert (target / "motion").read_bytes() == motion, result
        if amount:
            samples = np.fromfile(target / "chips", "<f4").reshape(-1, 12)
            assert np.isfinite(samples).all() and np.all(samples[:, 6:9] > 0)
            assert (samples[:, 9] == 2).sum() == 12 * amount
        else:
            assert not (target / "chips").exists()
    # The seeded debris stream must agree across platforms.
    assert samples[0, 6] == float.fromhex("0x1.d3943p-6")
    # Isolate the anchor from its two sources so only the test obstacle
    # can change the trajectory. The wall starts 3 mm behind the anchor.
    remote = joint.replace(transform, "0 3 2 0 0 0 1 1 1 1")
    panel = f"body P PASSIVE 0 1 BOX {body_fields} "

    def obstacle(name, *lines):
        target = root / name
        run.success(*pair[:3], remote, *lines, "debris 1", out=target)
        points = np.fromfile(target / "chips", "<f4").reshape(-1, 12)
        assert len(points) == 24
        return points

    shelf = obstacle("shelf", panel + "0 3 2.04 0 0 0 1 1 1 1 1 1 .01")
    assert np.all(shelf[:, 2] - shelf[:, 8] < 2.03)
    wall = obstacle("wall", panel + ".007 3 2 0 0 0 1 1 1 1 .01 1 1")
    assert np.all(wall[:, 0] < -.003)
    start = "-.25 3 2 0 0 0 1 1 1 1"
    end = ".25 3 2 0 0 0 1 1 1 1"
    swept = obstacle("panel", panel.replace("PASSIVE 0", "PASSIVE 1") + start + " .01 1 1",
                     f"track P 3 {start} {start} {end}")
    assert np.all(swept[swept[:, 9] == 3, 0] >= .26)
    # At 4096 m the separation skin is less than half a float step.
    high = root / "high-floor"
    run.success(world.replace("1 1 3 0", "1 1 12 0"), *pair[1:3],
                remote.replace("0 3 2 0", "0 3 4096.01 0"),
                panel + "0 3 4095.5 0 0 0 1 1 1 1 10 10 .5", "debris 1", out=high)
    elevated = np.fromfile(high / "chips", "<f4").reshape(-1, 12)
    assert len(elevated) and (elevated[:, 2] - elevated[:, 8]).min() >= 4096
    # A passive anchor authored first must not override the glass endpoint.
    run.success(world, body, passive.replace(transform, "1" + transform[1:]),
                joint.replace("FIXED A B", "FIXED B A"), "joint_sample 2 C 1 1 1 0",
                "chip_material A GLASS", "debris 1", out=root / "anchor")
    glass = np.fromfile(root / "anchor/chips", "<f4").reshape(-1, 12)
    assert len(glass) and np.all(glass[:, 11] == 2)


def tile_frames(target, frames):
    with (target / "tiles").open("rb") as stream:
        for _ in range(frames):
            count, = struct.unpack("<Q", stream.read(8))
            tiles = np.fromfile(stream, addon.dust.TILE, count)
            assert len(tiles) == count
            yield tiles


def dust_output(run, pair, motion):
    root, source = run.root, run.source
    assert run(*pair, "dust CONCRETE 0 1 0").returncode == 1
    for width in (.05, .1):
        target = root / f"motion-{width}"
        result = run.success(*pair, f"dust CONCRETE {width} 1 0", out=target)
        assert (target / "motion").read_bytes() == motion, result
        area = [tiles["values"].sum() * width**3 for tiles in tile_frames(target, 3)]
        assert np.allclose(area, [0, .18, .18 * np.exp(-.1 / 2.6)]), area

    # A dense substep recording would need over 512 MiB for this still frame.
    sleeping = root / "sleeping-dust"
    boxes = [f"body b{i} ACTIVE 0 1 BOX 1 0 0 0 0 1 1 0 0 1 .4 .5 "
             f"{i%100} {i//100} 0 0 0 0 1 1 1 1 .1 .1 .1" for i in range(10000)]
    run.success("world 0 0 0 24 1500 10 1 1 2 0", *boxes, dust, out=sleeping, extra=("--threads", "4"))
    assert (sleeping / "tiles").read_bytes() == bytes(16)
    poses = (sleeping / "motion").read_bytes()[8:]
    assert len(poses) == 560000 and poses[:280000] == poses[280000:]

    # Refuse the first excess trajectory and aggregate even empty plumes.
    bonds = [joint.replace("constraint C ", f"constraint C{i} ") for i in range(14000)]
    burst = root / "burst"
    result = run(*pair[:3], *bonds, "dust CONCRETE .1 0 .68", dust, out=burst)
    assert result.returncode and "smoke.particles" in result.stderr and " 1 Smoke" in result.stderr
    assert not burst.exists()
    result = run(*pair, *([dust] * 8192), out=burst)
    assert result.returncode and "smoke.memory" in result.stderr and not burst.exists(), result

    # Oversized requests fail before touching either output. Retry the
    # same path and check the canonical stream on every platform.
    retry = root / "retry"
    sidecar = retry / "tiles"
    result = run(world.replace("1 3 0", "1 400000 0"), *pair[1:], dust, out=retry)
    assert result.returncode and "16 GiB" in result.stderr, result
    assert not retry.exists() and not sidecar.exists()
    # A rupture outside the grid fails only after frame one.
    remote = joint.replace(transform, "20000000" + transform[1:])
    result = run(*pair[:3], remote, "dust CONCRETE .01 1 0", out=retry)
    assert result.returncode and "PROGRESS 1 3" in result.stdout and "grid coordinate" in result.stderr, result
    assert not retry.exists() and not sidecar.exists()
    run.success(*pair, dust, out=retry, extra=("--threads", "1"))
    digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert digest == "fbc6539f952d1b209a2bed02e605829a41d294595e44beb955428f94da8ca725", digest
    assert run(*pair, dust, out=retry).returncode
    assert (retry / "motion").read_bytes() == motion
    assert hashlib.sha256(sidecar.read_bytes()).hexdigest() == digest

    if sys.platform == "linux" and shutil.which("prlimit"):
        target = root / "limited-tiles"
        result = subprocess.run(["prlimit", "--fsize=256:256", "--", addon.ENGINE, source, target],
                                capture_output=True, text=True, timeout=10)
        assert result.returncode == 1 and "file size limit" in result.stderr, result
        assert "about 0 bytes" not in result.stderr and not target.exists()
        assert not list(root.glob(".physika-partial-*"))

    # Pause after preflight while another writer publishes the same directory.
    race = root / "race"
    texture = "field 2 0 - TEXTURE POINT SPHERE 0 0 0 24 1 1 0 0 0 0 0 0 0 0 1 0 -1 0 0 -1 0"
    source.write_text("\n".join(("physika 1", world, body, texture, dust)))
    with subprocess.Popen([addon.ENGINE, source, race], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        assert proc.stdout.readline().startswith(b"PROGRESS ")
        assert proc.stdout.readline().startswith(b"SAMPLE ")
        retry.rename(race)
        _, error = proc.communicate(b"0 0 0 1\n" * 8, timeout=10)
        assert b"cannot publish dust output" in error and not list(root.glob(".physika-partial-*")), error
        assert proc.returncode and (race / "motion").read_bytes() == motion
        assert hashlib.sha256((race / "tiles").read_bytes()).hexdigest() == digest


def dust_collisions(run, pair):
    root = run.root
    # Put the rupture in free air, away from the two falling boxes.
    # An open plume crosses both planes. A thin wall, floor and animated
    # piston must bound every nonzero voxel within the two-voxel kernel.
    def plume(name, *colliders):
        target = root / name
        run.success("world 0 0 -10 24 4 10 1 1 24 0",
                    body.replace(transform, "6" + transform[1:]),
                    pair[2].replace("1" + transform[1:], "7" + transform[1:]),
                    *colliders, joint.replace(transform, "0 0 .2 0 0 0 1 1 1 1"),
                    "dust CONCRETE .05 1 0", out=target)
        for frame, tiles in enumerate(tile_frames(target, 24)):
            if frame:
                rows, *local = np.nonzero(tiles["values"])
                xyz = tiles["origin"][rows] + np.array(local).T
                assert len(xyz)
                yield xyz * .05

    clear = list(plume("open"))
    free = clear[-1]
    assert free[:, 0].max() > .3 and free[:, 2].min() < -.1
    wall = f"body W PASSIVE 0 1 BOX {body_fields} .12 0 0 0 0 0 1 1 1 1 .02 5 5"
    floor = f"body F PASSIVE 0 1 BOX {body_fields} 0 0 -.02 0 0 0 1 1 1 1 5 5 .02"
    for xyz in plume("corner", wall, floor):
        assert xyz[:, 0].max() <= .2 and xyz[:, 2].min() >= -.1
    mesh = (f"body M PASSIVE 0 1 MESH {body_fields} 0 0 0 0 0 0 1 1 1 1 "
            "-4 -4 0 4 -4 0 4 4 0 -4 -4 0 4 4 0 -4 4 0")
    for xyz in plume("sheet", mesh):
        assert xyz[:, 2].min() >= -.1
    # Growth and deformation at frame two must reach the cloud.
    small_wall = wall.replace(".12 0 0", "1.1 0 0")
    for xyz in plume("grow", small_wall, "resize 2 W 50 1 1"):
        assert xyz[:, 0].max() <= .2
    coords = mesh.split()[-18:]
    lowered = " ".join(mesh.split()[:-18] + ["-4" if i % 3 == 2 else c for i, c in enumerate(coords)])
    for xyz in plume("lift", lowered, "deform 2 M " + " ".join(coords)):
        assert xyz[:, 2].min() >= -.1
    # A freely falling slab overtakes the entire plume. By frame 24 its
    # underside is more than three metres below the original source.
    slab = f"body S ACTIVE 0 1 BOX {body_fields} 0 0 1.4 0 0 0 1 1 1 1 4 4 .05"
    assert list(plume("slab", slab))[-1][:, 2].max() < -3
    piston = wall.replace("PASSIVE 0", "PASSIVE 1").replace(".12 ", "-1 ")
    positions = np.linspace(-1, .5, 24)
    track = "track W 24 " + " ".join(f"{x} 0 0 0 0 0 1 1 1 1" for x in positions)
    for xyz, x in zip(plume("push", piston, track), positions[1:]):
        assert xyz[:, 0].min() >= x + .02 - .1

    # The bond breaks on substep one, before a fast piston crosses
    # its anchor between substeps one and two.
    early = piston.replace("-1 ", "-.4 ")
    track = "track W 24 " + " ".join(f"{x} 0 0 0 0 0 1 1 1 1" for x in [-.4] + [.8]*23)
    assert next(plume("early", early, track))[:, 0].min() >= .72

    # Overlapping passive shapes share an exit face. Both must let
    # the same embedded emission escape along the common normal.
    embedded = f"body E PASSIVE 0 1 BOX {body_fields} -.04 0 0 0 0 0 1 1 1 1 .1 4 4"
    outer = embedded.replace("body E ", "body O ").replace(".1 4 4", ".12 4 4")
    assert next(plume("overlap", embedded, outer))[:, 0].min() >= -.02

    # A disconnected child further along the normal must not become
    # the exit face when recovering from inside the near child.
    compound = f"body E PASSIVE 0 1 COMPOUND {body_fields} 0 0 0 0 0 0 1 1 1 1"
    near = "child E BOX 0 -.04 0 0 0 0 0 1 1 1 1 .1 4 4"
    far = "child E BOX 0 1 0 0 0 0 0 1 1 1 1 .1 4 4"
    for xyz in plume("compound-dust", compound, near, far):
        assert xyz[:, 0].max() <= 1

    # Spinning a sphere in place cannot change its contact surface.
    sphere = f"body P PASSIVE 1 1 SPHERE {body_fields} 1.05 0 .2 0 0 0 1 1 1 1 1"
    for label, rotations in (("still", ["0 1"] * 24), ("spin", ["0 1", "1 0"] * 12)):
        track = "track P 24 " + " ".join(f"1.05 0 .2 0 0 {q} 1 1 1" for q in rotations)
        list(plume(label, sphere, track))
    assert (root / "still/tiles").read_bytes() == (root / "spin/tiles").read_bytes()

    # Integrated mesh mass puts a COM wrapper around the compound.
    # A distant tetrahedron must not change which wall the source exits.
    tetra = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    triangles = " ".join(str(x) for i in (0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3) for x in tetra[i])
    mesh_child = "child E MESH 0 0 6 0 0 0 0 1 1 1 1 " + triangles
    for xyz in plume("mesh-compound", compound.replace("PASSIVE", "ACTIVE"),
                     near, far, mesh_child, "locks E 63"):
        assert xyz[:, 0].max() <= 1

    # A half-turn about the centre of a cube cannot sweep up a
    # distant particle just because the local chord passes through it.
    rotor = f"body R PASSIVE 1 1 COMPOUND {body_fields} .45 0 .2 0 0 0 1 1 1 1"
    children = [f"child R BOX 0 0 0 {z} 0 0 0 1 1 1 1 .1 .1 .1" for z in (0, 2)]
    turn = "track R 24 " + " ".join(f".45 0 .2 0 0 {q} 1 1 1" for q in ["0 1"] + ["1 0"]*23)
    initial = next(plume("rotor", rotor, *children, turn))
    assert np.array_equal(initial, clear[0])


def impact_emission(run, pair):
    root = run.root
    # A sampled Fixed pair strikes the floor intact. Only contact can emit.
    ground = passive.replace("B PASSIVE", "G PASSIVE").replace(
        transform + " .5 .5 .5", "0 0 -.5 0 0 0 1 1 1 1 5 5 .5")
    result = run.success("world 0 0 -10 10 4 10 1 1 10 0", *pair[1:3], ground,
                         f"constraint C FIXED A B 1 1 0 1000 {transform}", "joint_sample 2 C 1 1 1 1000",
                         "dust CONCRETE .1 1 0 G", "chips CONCRETE 3 G", out=root / "contact")
    assert summary(result)["broken"] == 0, result
    assert (root / "contact/tiles").stat().st_size > 10 * 8
    samples = np.fromfile(root / "contact/chips", "<f4").reshape(-1, 12)
    assert len(samples) and samples[:, 2].min() >= 0
    # Both triangle windings and both endpoint orders must emit above
    # the sheet. Allow two voxels for the density kernel.
    vertices = [(-5,-5), (5,-5), (5,5), (-5,5)]
    for order in [(0,1,2,0,2,3), (2,1,0,3,2,0)]:
        points = " ".join(f"{vertices[i][0]} {vertices[i][1]} 0" for i in order)
        sheet = f"body G PASSIVE 0 1 MESH {body_fields} 0 0 0 0 0 0 1 1 1 1 {points}"
        for first in (True, False):
            bodies = (sheet, *pair[1:3]) if first else (*pair[1:3], sheet)
            target = root / f"sheet-{order[0]}-{first}"
            result = run.success("world 0 0 -10 10 4 10 1 1 10 0", *bodies,
                                 f"constraint C FIXED A B 1 1 0 1000 {transform}", "joint_sample 2 C 1 1 1 1000",
                                 "dust CONCRETE .02 1 0", out=target)
            assert summary(result)["broken"] == 0, result
            total = 0
            for tiles in tile_frames(target, 10):
                for row in tiles:
                    total += row["values"].sum()
                    below = row["origin"][2] + np.arange(8) < -2
                    assert not row["values"][:, :, below].any()
            assert total > 0

    # After 21 substeps the two boxes are still 1 mm above the floor.
    # Restitution resolves the impact without a penetrating callback.
    bounce = [line.replace(body_fields, "1 0 1 0 0 0 0 0 0 1 .4 .5").replace("0 2 0 0 0 1", "0 1.94475 0 0 0 1")
              for line in (*pair[1:3], ground)]
    for mode, changes in (("bounce", []), ("disabled", ["joint_sample 3 C 0 1 1 1000"]),
                          ("intact", ["joint_sample 3 C 1 1 0 1000"])):
        result = run.success("world 0 0 -10 10 4 10 1 1 7 0", *bounce,
                             f"constraint C FIXED A B 0 1 1 1000 {transform}", "joint_sample 2 C 1 1 1 1000",
                             *changes, dust, out=root / mode)
        assert summary(result)["broken"] == 0, result
        assert ((root / mode / "tiles").stat().st_size > 7 * 8) == (mode == "bounce"), mode

    # A locked hinge uses the same internal constraint, but is not a bond.
    axes = " 0 0 0 0" * 6
    result = run.success("world 0 0 -10 10 4 10 1 1 10 0", *pair[1:3], ground,
                         f"constraint C HINGE A B 1 1 0 1000 {transform}" + axes,
                         "joint_sample 2 C 1 1 1 0" + axes, "dust CONCRETE .1 1 0", out=root / "locked")
    assert summary(result)["broken"] == 1, result
    assert (root / "locked/tiles").stat().st_size == 10 * 8


def motors_and_tracks(run):
    motor = f"constraint C MOTOR A B 1 1 0 0 {transform} 1 1 1e9 0 0 0"
    result = run(world, body, passive, motor, "environment 2 0 0 -10 1e-30")
    assert result.returncode == 1 and "invalid motor" in result.stderr, result
    run.success(world.replace("10 1 1 3", "10 1e-30 1 3"), body, passive, motor.replace("1e9", "0"),
                "joint_sample 2 C 1 1 0 0 1 1 1e9 0 0 0", "environment 2 0 0 -10 1")

    # Turn 90 degrees around Y, brake, then drive world Z (locked) or X
    # (free). A body-relative swing lock would swap the two responses.
    y_axis = "0 0 2 0 0 .70710678 .70710678 1 1 1"
    z_axis = "0 0 2 0 -.70710678 0 .70710678 1 1 1"
    for axis, angle in [(z_axis, 0), (transform, .5)]:
        run.success("world 0 0 0 10 10 10 1 1 3 0", body, "locks A 32", passive,
                    f"constraint Y MOTOR A B 1 1 0 0 {y_axis} 0 0 0 1 15.707963 10",
                    f"constraint P MOTOR A B 1 1 0 0 {axis} 0 0 0 0 0 0",
                    "material 3 A 2 0 0 0 0",  # Updating mass must preserve the lock.
                    "joint_sample 3 Y 1 1 0 0 0 0 0 1 0 10",
                    "joint_sample 3 P 1 1 0 0 0 0 0 1 5 10")
        poses = run.poses(3)
        turn = Quaternion((0, 1, 0), np.pi / 2)
        for pose, expected in zip(poses[1:], (turn, Quaternion((1, 0, 0), angle) @ turn)):
            assert np.allclose(pose[[6, 3, 4, 5]], expected[:], atol=1e-4), poses

    # A quarter turn in one substep releases the child with the chord
    # velocity from (3, 0) to (0, 3), including when it sorts first.
    start = "3 0 2 0 0 0 1 1 1 1"
    turn = "0 0 2 0 0 .70710678 .70710678 1 1 1"
    child = body.replace("A ACTIVE 0", "C ACTIVE 2").replace(transform, start)
    for speed in (1, 2e7):  # Same turn even when angular velocity is below 1e-6 rad/s.
        run.success(f"world 0 0 0 10 1 10 {speed} 1 3 0", child, body.replace("ACTIVE 0", "ACTIVE 2"),
                    f"track C 3 {start} 1 {start} 1 {start} 0", f"track A 3 {transform} 1 {turn} 1 {turn} 1",
                    "follow C A" + " 3 0 0 0 0 0 1 1 1 1" * 3)
        point = run.poses(3, 2)[-1, 0, :3]
        assert np.allclose(point, [-3, 6, 2], atol=1e-4), point

    # Recapture from free fall has nonzero travel despite constant authored keys.
    result = run(world, body.replace("ACTIVE 0", "ACTIVE 2"), f"track A 3 {transform} 0 {transform} 0 {transform} 1",
                 "environment 3 0 0 -10 1e-12")
    assert result.returncode == 1 and "track velocity" in result.stderr, result
    sleeper = body.replace(body_fields, "1 0 0 0 0 1 1 0 0 1 .4 .5")
    result = run.success(world, sleeper, "environment 2 0 0 -10 .5")
    assert np.all(run.poses(3)[:, 2] == 2)
    run.success(world, body, "stepping 2 1 20", "stepping 3 2 5")
    assert np.allclose(run.poses(3)[:, 2], [2, 1.9, 1.725])


def crossings(run):
    step = "world 0 0 0 24 1 10 1 1 2 0"
    face = "0 -2 -2 0 2 -2 0 0 2"
    rotation = "0 0 0 1 1 1 1"
    # A position correction starts inside C. Its initial overlap must
    # not hide a second collision with the sheet 5 mm ahead.
    run.success(step, f"body A ACTIVE 0 1 SPHERE {body_fields} .24 0 0 {rotation} .1",
                f"body C PASSIVE 0 1 BOX {body_fields} 0 0 0 {rotation} .25 1 1",
                f"body B PASSIVE 0 1 MESH {body_fields} .245 0 0 {rotation} {face}")
    assert np.isclose(run.poses(2)[1, 0], .145)
    # An animated sheet can cross a sleeping sphere between samples.
    sweep = (step, f"body A ACTIVE 0 1 SPHERE 1 0 0 0 0 1 1 0 0 1 .4 .5 0 0 0 {rotation} .1",
             f"body B PASSIVE 1 1 MESH {body_fields} -1 0 0 {rotation} {face}",
             f"track B 2 -1 0 0 {rotation} 1 0 0 {rotation}")
    run.success(*sweep)
    assert np.isclose(run.poses(2)[1, 0], 1.1)
    thick = f"body B PASSIVE 1 1 BOX {body_fields} -1 0 0 {rotation} .25 2 2"
    run.success(*sweep[:2], thick, sweep[-1], "resize 2 B .004 1 1")
    assert np.isclose(run.poses(2)[1, 0], 1.101, atol=.0001)
    for x in (1, .35):
        run.success(*sweep[:3], f"track B 2 -1 0 0 {rotation} {x} 0 0 {rotation}",
                    f"body C PASSIVE 0 1 MESH {body_fields} .5 0 0 {rotation} {face}")
        assert np.isclose(run.poses(2)[1, 0], .4)

    # The tip of a diagonal box passes beside this short face, even
    # though its X support would reach an infinite plane at the same X.
    box = sweep[1].replace("SPHERE", "BOX").replace(rotation + " .1", "0 0 .38268343 .9238795 1 1 1 .6 .02 .1")
    run.success(step, box, sweep[2], f"track B 2 -1 0 0 {rotation} .001 0 0 {rotation}",
                f"body C PASSIVE 0 1 MESH {body_fields} .7 0 0 {rotation} 0 -.03 -.3 0 .03 -.3 0 0 .3")
    assert run.poses(2)[1, 0] > .43


def collision_shapes(run):
    output = run.output
    compound = body.replace("BOX", "COMPOUND").removesuffix(" .5 .5 .5")
    sheet = f"child A CONVEX_HULL 0 {transform} 4 0 0 0 1 0 0 1 1 0 0 1 0"
    result = run.success(world, compound, sheet, f"child A BOX 0 {transform} .5 .5 .5")
    assert summary(result)["slop"] == .0001, result

    charge = "field 2 0 - CHARGE POINT SPHERE 0 0 0 24 1 200 0 0 0 0 0 0 0 0 1 0 -1 0 0 -1 0"
    assert run(world, body).returncode == 0
    neutral = output.read_bytes()
    assert run(world, body, charge).returncode == 0 and output.read_bytes() == neutral
    assert run(world, body, charge, charge).returncode != 0
    assert run(world, body, charge.replace("POINT", "INVALID")).returncode != 0

    # Tumbling 8 mm tetrahedra on a finite plane. The COM is at the origin,
    # so a negative z really does put the centre on the wrong side.
    rng = np.random.default_rng(1)
    shard = "4 -.04 -.03 -.002 .04 -.03 -.002 0 .05 -.002 0 .01 .006"
    field = "1 .5 0 0 0 0 0 0 0 1 .4 .5"
    plane = f"body P PASSIVE 0 1 CONVEX_HULL {field} 0 0 0 0 0 0 1 1 1 1 4 -60 -60 0 60 -60 0 60 60 0 -60 60 0"
    pieces = []
    for i in range(400):
        q = rng.normal(size=4)
        rot = ' '.join(str(float(x)) for x in q / np.linalg.norm(q))
        pieces.append(f"body B{i} ACTIVE 0 1 CONVEX_HULL {field} {i % 20 * 3 - 30} {i // 20 * 3 - 30} 2 "
                      f"{rot} 1 1 1 {shard}")
    run.success("world 0 0 -10 24 2 10 1 1 80 0", plane, *pieces, extra=("--threads", "4"))
    z = run.poses(80, 400)[:, :, 2]
    assert z.min() > 0, z.min()

    # A planar triangle uses discrete contacts. Drop it through a mesh
    # in one step to exercise the completed-step recovery ray.
    def drop(mesh, start, gravity="0 0 -2", hits=1):
        ground = f"body P PASSIVE 0 1 MESH {body_fields} 0 0 0 0 0 0 1 1 1 1 {mesh}"
        leaf = (f"body A ACTIVE 0 1 MESH {body_fields} {start} 0 0 0 1 1 1 1 "
                "-.01 -.01 0 .01 -.01 0 0 .02 0")
        result = run.success(f"world {gravity} 1 1 10 1 1 2 0", ground, leaf)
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
    _, y, z = drop(ramp, "0 .1 1")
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
    run.success("world 0 0 -10000 10 1 10 1 1 2 0", body)
    assert np.isclose(run.poses(2)[1, 2], -98)


def invalid_inputs(run):
    root = run.root
    source = run.source
    output = run.output
    for lines, message in [
        ([], "missing world"),
        ([body], "world record first"),
        ([world, world, body], "duplicate world"),
        ([world.replace("1 1 3 0", "1 3 1 0"), body], "frame range"),
        ([world.replace("1 1 3 0", "-1 1 3 0"), body], "world settings"),
        ([world.replace("-10", "NaN"), body], "invalid fields"),
        ([world, passive], "no dynamic"),
        ([world, body, body], "duplicate body"),
        ([world, body.rsplit(" ", 1)[0]], "shape data"),
        ([world, body + " junk"], "trailing fields"),
        ([world, body.replace("BOX", "CONVEX_HULL").rsplit(" ", 3)[0] + " 99999 0 0 0"], "shape data"),
        ([world, body.replace("BOX", "MESH")], "incomplete triangle mesh"),
        ([world, body.replace(transform, "0 0 2 0 0 0 0 1 1 1")], "unit quaternion"),
        ([world, body, f"track X 3 {transform}"], "unknown body"),
        ([world, body.replace("ACTIVE 0", "ACTIVE 1"), "track A 3", passive], "invalid transform"),
        ([world, body, joint], "invalid constraint endpoints"),
        ([world, body, passive, joint.replace("FIXED", "UNKNOWN")], "unsupported constraint"),
        ([world, body, passive, joint.replace("A B", "A A")], "invalid constraint endpoints"),
    ]:
        result = run(*lines)
        assert result.returncode == 1 and result.stderr.startswith("ERROR ") and message in result.stderr, result
        assert "DONE " not in result.stdout
    for result, message in [
        (run(world, body, header=""), "scene header"),
        (run(world, body, header="physika 2"), "unsupported scene version"),
        (run(world, body, header="physika 1 extra"), "trailing fields"),
        (run(world, body, "future"), "unknown record"),
        (run(world, body, extra=("--threads", "999999"), out=output), "thread count"),
        (run(world, body, out=root), "output file"),
        (run(world, body, out=source), "must differ"),
    ]:
        assert result.returncode == 1 and result.stderr.startswith("ERROR ") and message in result.stderr, result
    assert source.read_text().startswith("physika 1\nworld ")
    if hasattr(os, "mkfifo"):
        fifo = root / "fifo"
        os.mkfifo(fifo)
        result = subprocess.run([addon.ENGINE, fifo, output], capture_output=True, text=True, timeout=10)
        assert result.returncode == 1 and "ERROR scene input must be a regular file" in result.stderr
        result = run(world, body, out=fifo)
        assert result.returncode == 1 and "ERROR output file must be a regular file" in result.stderr


def timing(run):
    output = run.output
    kinematic_pose = "0 5 2 0 0 0 1 1 1 1"
    kinematic = passive.replace("PASSIVE 0", "PASSIVE 1").replace(transform, kinematic_pose)
    track = "track B 3 " + " ".join(str(x) + kinematic_pose[1:] for x in (0, 5, 10))
    result = run.success(world, body, kinematic, track)
    assert "WARNING A fast Animated body" in result.stderr, result

    # Animation advances across a paused interval. Releasing on resume
    # should retain the paused pose without launching the body.
    paused = body.replace("ACTIVE 0", "ACTIVE 2")
    shifted = "4" + transform[1:]
    run.success("world 0 0 0 24 4 10 0 1 3 0", paused,
                f"track A 3 {transform} 1 {shifted} 1 {shifted} 0", "environment 3 0 0 0 1")
    assert np.allclose(run.poses(3)[:, 0], [0, 4, 4])

    # Proportional quaternions for a stationary body must survive the short-step velocity check.
    pose_a = "0 5 2 .264892578125 .794677734375 .1324462890625 .52978515625 1 1 1"
    pose_b = "0 5 2 .2642822265625 .7928466796875 .13214111328125 .528564453125 1 1 1"
    run.success("world 0 0 0 1 1 10 1e-13 1 2 0", body, kinematic.replace(kinematic_pose, pose_a),
                f"track B 2 {pose_a} {pose_b}")

    for first, last, scale in [(1, 1, 1), (-2, 3, 0.5), (1, 3, 2)]:
        result = run.success(f"world 0 0 -10 10 4 10 {scale} {first} {last} 0", body, extra=("--threads", "1"))
        frames = last - first + 1
        assert result.stdout.splitlines()[:-1] == [f"PROGRESS {i} {frames}" for i in range(1, frames + 1)]
        assert tuple(np.fromfile(output, np.int32, 2)) == (frames, 1)
        n, dt = 4 * (frames - 1), scale / 40
        assert np.isclose(run.poses(frames)[-1, 2],
                          2 - 10 * dt**2 * n * (n + 1) / 2, atol=1e-5)

    damped = body.replace(f"BOX {body_fields}", "BOX 1 0 0 0.9 0 0 0 0 0 1 .4 .5")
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
                loaded = joint.replace("FIXED", kind).replace("1 1 1 0 ", f"1 1 1 {threshold} ", 1)
                result = run.success(world.replace("10 4 10", f"10 {steps} 10"), body, passive, loaded + limits)
                assert summary(result)["broken"] == broken, (kind, result)

    # The fixed support holds 1 kg but breaks when the sampled load doubles.
    # Its original rest frame and collision suppression must survive edits.
    loaded = joint.replace("1 1 1 0 ", "1 1 1 .05 ", 1)
    result = run.success(world, body, passive, loaded, "material 3 A 2 .5 0 0 0")
    assert summary(result)["broken"] == 1, result
    for record in ("material 3 A -2 .5 0 0 0", "environment 4 0 0 -10 1", "joint_sample 2 X 1 1 0 0"):
        assert run(world, body, passive, loaded, record).returncode == 1


def structures(run):
    # A cantilever supported only at the first piece. One velocity iteration
    # must give zero sag. The end section carries 120 N and 720 Nm.
    # For a square metre, hypot(120, 6*720)/240 = 18.007 N s.
    support = passive.replace(transform, "0 0 -8 0 0 0 1 1 1 1")
    beam = [body.replace("A ACTIVE", f"P{i} ACTIVE").replace(transform, f"{i} 0 2 0 0 0 1 1 1 1")
            for i in range(12)]
    bonds = [f"constraint J{i} FIXED P{i} P{i+1} 1 1 1 100 {i+.5} 0 2 0 0 0 1 1 1 1" for i in range(11)]
    end = "-.5 0 2 0 0 0 1 1 1 1"
    for threshold, fails in ((18.1, False), (17.9, True)):
        result = run.success("world 0 0 -10 24 2 1 1 1 25 0", *beam, support,
                             *bonds, f"constraint anchor FIXED P0 B 1 1 1 {threshold} {end}")
        assert summary(result)["broken"] == int(fails)
        z = run.poses(25, 12)[:, :, 2]
        assert np.ptp(z, axis=1).max() < 1e-5
        assert (z[-1, 0] < -2 if fails else np.all(z == 2))

    run.success("world 0 0 -10 24 2 1 1 1 25 0", *beam, support,
                *bonds, f"constraint anchor FIXED P0 B 1 1 1 18.1 {end}", "environment 20 0 0 -20 1")
    z = run.poses(25, 12)[:, :, 2]
    assert np.all(z[:19] == 2) and np.all(z[-1] < 2) and np.ptp(z, axis=1).max() < 1e-5, z

    # Sweep a compound more than its thickness per step against a thin box.
    # The floor catches the entire row, including its far end.
    floor = passive.replace(transform, "5 0 0 0 0 0 1 1 1 1").replace(" .5 .5 .5", " 12 10 .1")
    run.success("world 0 0 -1000 24 1 10 1 1 5 0", *beam, floor,
                *[b.replace(" 100 ", " 1000000 ") for b in bonds])
    falling = run.poses(5, 12)
    assert falling[:, :, 2].min() > .5
    assert np.allclose(np.linalg.norm(falling[:, -1, :3] - falling[:, 0, :3], axis=1), 11)

    # During a sweep, tangential translation over a frictionless plane
    # must not change the normal impulse's moment arm. Both trajectories
    # strike the same lower member of an asymmetric pair.
    landing = passive.replace(transform, "0 0 -.05 0 0 0 1 1 1 1").replace(" .5 .5 .5", " 100 100 .05")
    raised = beam[1].replace("1 0 2 0 0 0 1", "1 0 2.5 0 0 0 1")
    for gx in (0, 4000):
        for strength, expected in ((5.4, 1), (5.5, 0)):
            result = run.success(f"world {gx} 0 -2000 24 1 10 1 1 2 0", landing, beam[0], raised,
                                 f"constraint ab FIXED P0 P1 1 1 1 {strength} .5 0 2.25 0 0 0 1 1 1 1")
            assert summary(result)["broken"] == expected, result

    # Two connections at midspan share load according to area. The
    # smaller cannot carry even one piece alone. Their combined limit
    # brackets 20 N. Coincident off-centre supports also see bending.
    middle = ".5 0 2 0 0 0 1 1 1 1"
    for second, broken in ((.09, 0), (.05, 2)):
        result = run.success("world 0 0 -10 24 2 1 1 1 10 0", *beam[:2],
                             support, bonds[0],
                             f"constraint left FIXED P0 B 1 1 1 .02 {middle}",
                             f"constraint right FIXED P1 B 1 1 1 {second} {middle}")
        assert summary(result)["broken"] == broken, result

    # A driven block moves 0.4 mm, then strikes a weak pinned piece.
    # Speculative contact alone must neither break the bond nor move it.
    for hit in (False, True):
        path = [1.004, 1.0036, .99 if hit else 1.0032]
        samples = [f"{x} 0 2 0 0 0 1 1 1 1" for x in path]
        ram = passive.replace("B PASSIVE 0", "R PASSIVE 1").replace(transform, samples[0])
        result = run.success("world 0 0 0 240 1 1 1 1 3 0", body, ram,
                             support, "track R 3 " + " ".join(samples),
                             f"constraint pin FIXED A B 1 1 1 .001 {transform}")
        assert summary(result)["broken"] == int(hit), result

    # Strike the weak end of an anchored row. The detached tip travels
    # away from the ram, while the rest retains every authored pose.
    track = [f"11 {y} 2 0 0 0 1 1 1 1" for y in (1.05, .98, .91, 1.2, 1.3)]
    ram = passive.replace("B PASSIVE 0", "R PASSIVE 1").replace(transform, track[0]).replace(".5 .5 .5", ".3 .5 .3")
    result = run.success("world 0 0 0 24 1 1 1 1 5 0", *beam, ram,
                         support, "track R 5 " + " ".join(track),
                         *bonds[:-1], bonds[-1].replace(" 100 ", " .01 "),
                         f"constraint pin FIXED P0 B 1 1 1 100 {transform}")
    assert summary(result)["broken"] == 1, result
    row = run.poses(5, 12)
    assert np.allclose(row[:, :-1], row[0, :-1]) and row[-1, -1, 1] < -.05

    # Below the bounce cutoff a high restitution value cannot consume
    # the release impulse. Throw a 1 kg sphere into an anchored box.
    elastic = body.replace(body_fields, "1 0 1 0 0 0 0 0 0 1 .4 .5")
    ball = elastic.replace("A ACTIVE 0", "R ACTIVE 2").replace("BOX", "SPHERE")
    ball = ball.replace(transform + " .5 .5 .5", "1.1" + transform[1:] + " .5")
    samples = [f"{1.1 if i == 0 else 1.05}{transform[1:]} {int(i < 2)}" for i in range(8)]
    run.success("world 0 0 0 10 1 10 1 1 8 0", elastic, ball,
                support, "track R 8 " + " ".join(samples),
                f"constraint pin FIXED A B 1 1 1 .001 {transform}")
    assert run.poses(8, 2)[-1, 0, 0] < -.05

    # A face rotating around its centre closes on only one side. Averaging
    # the separating edge into the load would give zero normal velocity.
    start = "0 1 2 0 0 0 1 1 1 1"
    ram = passive.replace("B PASSIVE 0", "R PASSIVE 1").replace(transform, start)
    for spin in (-1, 1):
        end = f"0 1 2 0 0 {spin * .04997917} .99875026 1 1 1"
        result = run.success("world 0 0 0 24 1 1 1 1 2 0", body, ram,
                             support, f"track R 2 {start} {end}",
                             f"constraint pin FIXED A B 1 1 1 .001 {transform}")
        assert summary(result)["broken"] == 1, result

    # When the second edge starts closing, the same face still carries
    # about 1 N s. Do not halve the impulse as the edge crosses zero.
    for approach in (.99, 1.01):
        end = f"0 {1-approach/24} 2 0 0 .04165461 .99913207 1 1 1"
        result = run.success("world 0 0 0 24 1 1 1 1 2 0", body, ram,
                             support, f"track R 2 {start} {end}",
                             f"constraint pin FIXED A B 1 1 1 .15 {transform}")
        assert summary(result)["broken"] == 0, result

    # Breaking must include the motor/spring rows even on otherwise free axes.
    for kind, settings in [
        ("MOTOR", " 1 5 1 0 0 0"),
        ("GENERIC_SPRING", " 0 -1 0 0" * 2 + " 0 -1 100 0" + " 0 -1 0 0" * 3),
    ]:
        loaded = joint.replace("FIXED", kind).replace("1 1 1 0 ", "1 1 1 .001 ", 1)
        result = run.success(world, body, passive, loaded + settings)
        assert summary(result)["broken"] == 1, result


def sleep(run):
    # A constant 0.1 m/s release should sleep after two seconds below both
    # thresholds, but keep coasting with a lower linear threshold.
    for cutoff, distance in [(.2, .21), (.05, .31)]:
        moving = body.replace("ACTIVE 0", "ACTIVE 2").replace(body_fields, f"1 0 0 0 0 1 0 0 0 1 {cutoff} .5")
        samples = [f"{0 if i == 0 else .01}{transform[1:]} {int(i < 2)}" for i in range(32)]
        run.success("world 0 0 0 10 4 10 1 1 32 0", moving, "track A 32 " + " ".join(samples))
        x = run.poses(-1)[-1, 0]
        assert abs(x - distance) < .005, (x, distance)


def collision_filters(run):
    output = run.output
    # A disabled zero-threshold joint must never break. With two enabled joints,
    # breaking one must leave the collision filter held by the other.
    zero_g = world.replace("-10", "0")
    overlap = passive.replace("0 0 2", ".8 0 2")
    holding = joint.replace("C FIXED", "D FIXED").replace("1 1 1 0", "1 1 0 0", 1)
    disabled = joint.replace("A B 1", "A B 0")
    outputs = []
    for constraint, broken in [(disabled, 0), (joint, 1)]:
        result = run.success(zero_g, body, overlap, holding, constraint)
        assert summary(result)["broken"] == broken
        outputs.append(output.read_bytes())
    assert outputs[0] == outputs[1]
    # Removing the final joint restores contacts only for overlapping masks.
    for mask, collides in [(2, False), (3, True)]:
        other = overlap.replace(body_fields, body_fields.replace("1 .4", f"{mask} .4"))
        run.success(zero_g, body, other, joint)
        x = run.poses(-1)[-1, 0]
        assert bool(x < -.01) == collides, (mask, x)


def fracture_load_checks(engine):

    def pose(x, y=0, z=0):
        return f"{x} {y} {z} 0 0 0 1 1 1 1"

    def box(name, x, y=0, z=0, mass=1, kind="ACTIVE 0", size=".5 .5 .5"):
        return f"body {name} {kind} 1 BOX {mass} 0 0 0 0 0 0 0 0 1 .4 .5 {pose(x,y,z)} {size}"

    def bond(a, b, limit, x=0, y=0, z=0):
        return f"constraint {a}_{b} FIXED {a} {b} 1 1 1 {limit} {pose(x,y,z)}"

    def run(lines, frames=6, gravity=0, threads=1):
        result = engine.success(f"world 0 0 {gravity} 240 1 20 1 1 {frames} 0", *lines, extra=("--threads", str(threads)))
        return summary(result)["broken"], engine.poses(frames, -1)

    # Two glued point fragments have zero inertia about the bond axis.
    points = [f"body {name} ACTIVE 0 1 CONVEX_HULL 1 0 0 0 0 0 0 1 0 1 .4 .5 {pose(x)} 1 0 0 0"
              for name, x in (("A", -1), ("B", 1))]
    broken, motion = run([*points, bond("A", "B", 100)], gravity=-10)
    assert not broken and np.isfinite(motion).all() and np.all(motion[-1, :, 2] < 0)

    # Two supports at the point transmit force without an angular couple.
    pin = points[0].replace(pose(-1), pose(0))
    broken, motion = run([pin, box("L", -4, kind="PASSIVE 0"), box("R", 4, kind="PASSIVE 0"),
                          bond("A", "L", 100), bond("A", "R", 100)], gravity=-10)
    assert not broken and np.isfinite(motion).all() and np.allclose(motion[:, 0, 2], 0)

    anchor = box("G", 0, 0, -50, kind="PASSIVE 0")

    def throw(name, start, step, frames=6, y=0, **kw):
        samples = [f"{pose(start + min(i, 1)*step, y)} {int(i < 2)}" for i in range(frames)]
        return [box(name, start, y, kind="ACTIVE 2", **kw), f"track {name} {frames} " + " ".join(samples)]

    # This cast transfers momentum while the 1e8 kg driver's velocity
    # change rounds to zero in float. Check at the first hit, before
    # any later discrete contacts can break the joint.
    target = [box("P", 0), box("Q", 0, 1), bond("P", "Q", 1, y=.5)]
    assert run(target + throw("D", -1.69, .4, 3, mass=1e8), frames=3)[0] == 1

    # At a remote shared pin the moment arm can dwarf the section.
    # Both connections should snap, without losing a matrix pivot.
    remote = bond("P", "G", 1, 1e9)
    assert run([anchor, box("P", 0), remote, remote.replace("P_G", "other")],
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
        panel.append("track P 60 " + " ".join(pose(0, z=-2 if remove and i >= 5 else 1) for i in range(60)))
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
    ball = f"body R ACTIVE 2 1 SPHERE 500 0 0 0 0 0 0 0 0 1 .4 .5 {pose(0,-1,1.25)} .4"
    track = "track R 60 " + " ".join(
        f"{pose(0,-1+min(i,1)*5/240,1.25)} {int(i<2)}" for i in range(60))
    count, motion = run([*wall, ball, track], frames=60, gravity=-9.81)
    assert 0 < count < 102 and motion[-1, :-1, 1].max() > .1
    speed = np.diff(motion[:, :, 1], axis=0) * 240
    assert np.max((117.5*(speed[:, :-1]**2).sum(axis=1) + 500*speed[:, -1]**2)/2) < 6300

    # Strong beam, weak foundation. The blow lands on the far end.
    beam = [anchor, box("A", 0), box("B", 1), bond("A", "B", 100), bond("A", "G", 1)]
    broken, poses = run(beam + throw("R", 2.1, -.08))
    assert broken == 1 and poses[-1, 0, 0] < 0, (broken, poses[-1])

    # With all angular axes locked the ram still transfers linear momentum.
    count, motion = run(beam + throw("R", 2.1, -.08) + ["locks R 56"])
    assert count == 1 and motion[-1, 0, 0] < -.01, motion[-1]

    for inert in ("A NONE", "A FORCE POINT SPHERE 0 0 0 24 1 0 0 0 0 0 0 0 0 0 1 0 -1 0 0 -1 0"):
        count, motion = run(beam + throw("R", 2.1, -.08) + ["field 2 0 " + inert])
        assert count == broken and np.array_equal(poses, motion)

    # Each load fits separately. Together the downward tap and both
    # pieces' weight exceed the single footing's 0.15 N s capacity.
    post = [anchor, box("A", 0), box("B", 0, z=1), bond("A", "B", 100), bond("A", "G", .15)]
    tap = [box("R", 0, z=2, kind="PASSIVE 1", mass=.1),
           "track R 6 " + " ".join(pose(0, z=z) for z in [2, 1.996, 3, 3, 3, 3])]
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
           "track R 120 " + " ".join(pose(-1, z=x) for x in [-1.001, -.996] + [-3]*118)]
    assert run(building + ram, frames=120)[0] == 1
    # Restore gravity only after the ram is gone to isolate dead load.
    broken, poses = run(building + ram + ["environment 5 0 0 -10 1"], frames=120)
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
    ram[0] = ram[0].replace("BOX 1 0 0", "BOX 1 0 1")
    free = box("F", 0, 1).replace("BOX 1 0 0", "BOX 1 0 1")
    broken, poses = run([anchor, box("A", 0, -1), free, bond("A", "G", .01), *ram])
    v = (poses[-1, :, :3] - poses[-2, :, :3]) * 240
    assert broken == 1 and v[1, 0] < -18 and np.sum(v*v) <= 19.2**2 * 1.001, v

    pinned = [anchor, box("A", 0), bond("A", "G", .01)]
    # The first projectile intercepts the second before its cast reaches A.
    shots = throw("L", -13, 8, 3) + throw("R", 8, -4, 3)
    for i, mask in ((0, 2), (2, 3)):
        shots[i] = shots[i].replace("1 .4 .5", f"{mask} .4 .5")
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
        return run([*blocks, *links, driver, "track R 4 " + " ".join(path)], frames=4)[1][-1, n//2]

    near, far = stack(0), stack(1000000)
    assert near[1] < 0 and np.allclose(near[1:], far[1:], atol=1e-5), (near, far)

    # A 40 km horizontal cantilever would exceed the bending limit.
    # Hang the chain axially so its maximum load is just 400 kN.
    n = 40000
    chain = [box(f"Link{i}", 0, z=-100-i) for i in range(n)]
    chain.extend(bond(f"Link{i}", f"Link{i+1}", 1e6, z=-100.5-i) for i in range(n-1))
    assert run([anchor, *chain, bond("Link0", "G", 1e6, z=-99.5)], frames=2, gravity=-10)[0] == 0


def engine_checks(root):
    run = Engine(root)
    for test in (resting_hull, host_fields, publication_limits, changing_shapes, mesh_inertia, sidecars,
                 motors_and_tracks, crossings, collision_shapes, invalid_inputs, timing, breaking,
                 structures, sleep, collision_filters, fracture_load_checks):
        test(run)
    print("PASS engine validation, timing and constraints", flush=True)
