"""Y-up rigid contact regressions."""

from dataclasses import replace
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scenarios import Child, Piece, World, codec, intent


def numbers(data):
    return " ".join(map(str, np.ravel(data)))


def check(run):
    rows, velocities = [], []
    zero = (0, 0, 0)

    def body(kind, data, p, mu, mass=1, v=zero, bounce=0, angle=0, orient=None):
        name = str(len(velocities))
        settings = f"{mass or 1} {mu} {bounce} 0 0 0 0 1 0 1 .4 .5"
        orient = orient or (0, 0, -math.sin(angle / 2), math.cos(angle / 2))
        pose = (*p, *orient, 1, 1, 1)
        rows.append(Piece(name, bool(mass), 0, kind, settings, numbers(pose), numbers(data)))
        velocities.append(v)
        return name

    def solve(seconds, hz=240, gravity=(0, -9.81, 0)):
        original = intent.Writer.write

        def emit(writer, *args):
            writer.manifest["rigid"].update(friction_combine="geometric_mean", restitution_combine="max")
            writer.tables["pieces"]["v"][:] = velocities
            original(writer, *args)

        # The host puts colliders after dynamic bodies. Keep the same solve order.
        rows.append(rows.pop(0))
        velocities.append(velocities.pop(0))
        count = round(seconds * hz) + 1
        with patch.object(intent.Writer, "write", emit):
            run.success(World(gravity, hz, 1, 10, 1, 1, count), *rows, extra=("--threads", "1"))
        rows.clear()
        velocities.clear()
        take = codec.Reader(run.output)
        return [
            np.array(
                [np.frombuffer(take.column(k, "pieces", key), "<f4").reshape(-1, 3) for k in range(count)]
            )[:, :-1]
            for key in ("P", "v", "w")
        ]

    def plane(length, width, nx, nz, origin, angle, mu):
        down = np.array([math.cos(angle), -math.sin(angle), 0])
        points = [
            origin + down * (length * i / nx) + [0, 0, width * j / nz]
            for j in range(nz + 1)
            for i in range(nx + 1)
        ]
        faces = []
        for j in range(nz):
            for i in range(nx):
                a = j * (nx + 1) + i
                b, c, d = a + 1, a + nx + 1, a + nx + 2
                faces.extend((a, c, b, b, c, d) if (i + j) % 2 else (a, c, d, a, d, b))
        body("MESH", np.array(points)[faces], zero, mu, 0)
        return down, np.array([math.sin(angle), math.cos(angle), 0])

    # Native Y-axis primitives laid on their sides, as in the host.
    encode = codec.encode_shape
    q = math.sqrt(0.5)
    for degrees in (2, 10):
        angle = math.radians(degrees)
        g = 9.81 * math.sin(angle)
        body("BOX", (20, 0.1, 10), (0, -0.1, 0), 0.6, 0)
        for kind, radius, half, z in (
            ("CYLINDER", 0.04, 0.06, -1.5),
            ("CYLINDER", 0.03, 0.12, -0.5),
            ("CAPSULE", 0.04, 0.10, 0.5),
        ):
            body(kind, (radius, half), (0, radius, z), 0.6, 0.5, orient=(q, 0, 0, q))
        with patch.object(codec, "encode_shape", lambda record: encode(dict(record, axis=1))):
            p, v, _ = solve(1, gravity=(g, -9.81 * math.cos(angle), 0))
        # Axial I/(m r²) weighted by cylinder and spherical cap volumes.
        inertia = (0.12 * 0.5 + 4 * 0.04 / 3 * 0.4) / (0.12 + 4 * 0.04 / 3)
        acceleration = g / np.array([1.5, 1.5, 1 + inertia])
        # The adapter measures 240 samples starting at zero against one second.
        # Also check velocity during the slow phase when cached contacts matter.
        ratio = 2 * (p[239, :, 0] - p[0, :, 0]) / acceleration
        assert (abs(ratio - 1) <= 0.02).all(), (degrees, ratio)
        assert np.allclose(v[60, :, 0], acceleration / 4, rtol=0.02), (degrees, v[60])

    body("MESH", [0, 0, 0, 1, 0, 0, 1, 0, 1e-5], zero, 0.5, 0)
    body("SPHERE", [0.01], (0.75, 0.03, 3e-6), 0.5)
    p, v, _ = solve(0.5)
    assert p[:, 0, 1].min() > 0.0095 and abs(p[-1, 0, 1] - 0.01) < 0.0005 and abs(v[-1, 0, 1]) < 0.01

    # A pose change smaller than the pair cache tolerance can traverse
    # the entire contact shell of a submillimetre ball.
    plane(0.01, 0.01, 1, 1, np.array([0, 0, -0.005]), 0, 0)
    body("SPHERE", [0.0002], (-0.00039, 0.00012, 0), 0, 0.05, (0.02, 0, 0))
    p, v, _ = solve(6 / 240, gravity=zero)
    assert v[-1, 0, 1] > 0 and p[-1, 0, 1] > 0.00012, (p, v)

    # The leading edge is first approached, then missed by 0.1 radius.
    # The tangent plane at the initial closest point cuts through the path.
    radius = 0.005
    d = radius / math.sqrt(2)
    body("BOX", (0.5, 0.05, 0.1), (0.5, -0.05, 0), 0.5, 0)
    body("SPHERE", [radius], (-1.9 * d, 0.3 * d, 0), 0.3, 0.05, (4, 4, 0))
    _, v, _ = solve(3 / 240, gravity=zero)
    assert np.linalg.norm(v[:, 0] - [4, 4, 0], axis=1).max() <= 1e-5

    # Wrapping the same moving sphere must not turn the near miss into
    # an impact against the initial speculative tangent.
    body("BOX", (0.5, 0.05, 0.1), (0.5, -0.05, 0), 0.5, 0)
    sphere = body("COMPOUND", [], (-1.9 * d, 0.3 * d, 0), 0.3, 0.05, (4, 4, 0))
    rows.append(Child(sphere, "SPHERE", 0, "0 0 0 0 0 0 1 1 1 1", str(radius)))
    _, wrapped, _ = solve(3 / 240, gravity=zero)
    assert np.allclose(wrapped, v, atol=1e-5, rtol=0), wrapped

    panel = body("BOX", (0.5, 0.05, 0.1), (0.5, -0.05, 0), 0.5, 0)
    rows[0] = replace(rows[0], mode=1, active=True)
    rows.append(("pose", panel, " ".join([rows[0].pose] * 4)))
    body("SPHERE", [radius], (-1.9 * d, 0.3 * d, 0), 0.3, 0.05, (4, 4, 0))
    _, stationary, _ = solve(3 / 240, gravity=zero)
    assert np.allclose(stationary, v, atol=1e-5, rtol=0), stationary

    parent = body("COMPOUND", [], zero, 0.5, 0)
    for x in (0.5, 2):
        rows.append(Child(parent, "BOX", 0, f"{x} -0.05 0 0 0 0 1 1 1 1", "0.5 0.05 0.1"))
    body("SPHERE", [radius], (-1.9 * d, 0.3 * d, 0), 0.3, 0.05, (4, 4, 0))
    _, v, _ = solve(3 / 240, gravity=zero)
    assert math.dist(v[-1, 0], (4, 4, 0)) <= 1e-5, v

    # The projection starts on the top face but clears it before impact.
    body("BOX", (0.5, 0.05, 0.1), (0.5, -0.05, 0), 0.5, 0)
    body("SPHERE", [radius], (0.0001, 0.0055, 0), 0.3, 0.05, (-4, -1, 0))
    _, v, _ = solve(1 / 240, gravity=zero)
    assert math.dist(v[-1, 0], (-4, -1, 0)) <= 1e-5, v

    # A second ledge below the projected plane is also a near miss.
    parent = body("COMPOUND", [], zero, 0, 0)
    rows.append(Child(parent, "BOX", 0, "0.5 -0.05 0 0 0 0 1 1 1 1", "0.5 0.05 0.1"))
    rows.append(Child(parent, "BOX", 0, "-0.0099 -0.05008 0 0 0 0 1 1 1 1", "0.0001 0.05 0.1"))
    body("SPHERE", [radius], (0.0001, 0.0055, 0), 0, 0.05, (-20, -1, 0))
    _, v, _ = solve(1 / 240, gravity=zero)
    assert math.dist(v[-1, 0], (-20, -1, 0)) <= 1e-5, v

    # A sweep stops at impact. A flat landing should keep its full slide.
    body("BOX", (1, 0.05, 0.1), (0, -0.05, 0), 0, 0)
    body("SPHERE", [radius], (0, 0.0055, 0), 0, 0.05, (20, -1, 0))
    p, _, _ = solve(1 / 240, gravity=zero)
    assert abs(p[-1, 0, 0] - 20 / 240) < 1e-6, p

    # The plane impact lies on a different triangle than the one below
    # the initial centre. An internal seam must not truncate the slide.
    plane(2, 0.2, 2, 1, np.array([-1, 0, -0.1]), 0, 0)
    body("SPHERE", [radius], (-0.009, 0.0055, 0), 0, 0.05, (20, -1, 0))
    p, _, _ = solve(1 / 240, gravity=zero)
    assert abs(p[-1, 0, 0] + 0.009 - 20 / 240) < 1e-6, p

    # Cancel gravity for one tick to prime the pair cache at rest.
    # On the next tick the identical pose has a sweeping velocity.
    body("BOX", (0.5, 0.05, 0.1), (0.5, -0.05, 0), 0.5, 0)
    body("SPHERE", [radius], (-1.9 * d, 0.3 * d, 0), 0.3, 0.05, (-4, -4, 0))
    _, v, _ = solve(2 / 240, gravity=(960, 960, 0))
    assert math.dist(v[-1, 0], (4, 4, 0)) <= 1e-5, v

    # At one degree, the tangent at entry is almost horizontal. The
    # frictionless 40-degree hit checks the normal against restitution.
    top, front = 0.1005, 0.3
    angle, hit = map(math.radians, (1, 40))
    body("BOX", (0.5, 0.0005, 0.1), (0.8, 0.1, 0), 0.5, 0)
    for i, speed in enumerate((20, 50, 200)):
        body(
            "SPHERE",
            [radius],
            (0, top + radius + front * math.tan(angle), 0.04 * i),
            0.3,
            0.004,
            (speed * math.cos(angle), -speed * math.sin(angle), 0),
            0.1,
        )
    body("SPHERE", [radius], (0, top + radius * math.cos(hit), -0.04), 0, 0.004, (50, 0, 0), 0.1)
    p, v, _ = solve(0.05, gravity=zero)
    for i, speed in enumerate((20, 50, 200)):
        over = (p[:, i, 0] > front) & (p[:, i, 0] < front + 1)
        vx, vy, _ = v[over, i][0]
        assert vx >= 0.98 * speed and vy <= 0.1 * speed * math.sin(angle) + 0.02, (speed, vx, vy)
        assert p[over, i, 1].min() >= top + radius - 0.0005
    impulse = 1.1 * 50 * math.sin(hit)
    assert math.dist(v[-1, 3, :2], (50 - impulse * math.sin(hit), impulse * math.cos(hit))) <= 0.5
    assert abs(v[-1, 3, 2]) <= 0.001

    plane(4, 2, 200, 20, (-0.5, 0, -1), 0, 0.2)
    box = (0.05, 0.03, 0.05)
    body("BOX", box, (0, 0.0301, 0), 0.2, v=(2, 0, 0))
    p, v, w = solve(0.6)
    assert abs(p[-1, 0, 0] - (2 * 0.6 - 0.5 * 0.2 * 9.81 * 0.6**2)) <= 0.015
    assert abs(v[:, 0, 2]).max() <= 0.002 and p[5:, 0, 1].max() <= 0.0305
    assert np.linalg.norm(w, axis=2).max() <= 0.05

    angle = math.radians(30)
    down, normal = plane(3, 2, 150, 16, (0, 2, -1), angle, 0.3)
    start = [0, 2, 0] + 0.2 * down + 0.0302 * normal
    hexagon = [
        (0.06 * math.cos(a), y, 0.06 * math.sin(a)) for y in (-0.03, 0.03) for a in np.arange(6) * math.pi / 3
    ]
    body("BOX", box, start - [0, 0, 0.35], 0.3, angle=angle)
    body("CONVEX_HULL", np.round(hexagon, 6), start + [0, 0, 0.35], 0.3, angle=angle)
    p, _, w = solve(0.8)
    expected = 0.5 * 9.81 * (math.sin(angle) - 0.3 * math.cos(angle)) * 0.8**2
    assert abs((p[-1] - p[0]) @ down - expected).max() <= 0.015
    assert abs(p[:, :, 2] - p[0, :, 2]).max() <= 0.001
    assert np.linalg.norm(w, axis=2).max() <= 0.05

    angle = math.radians(7)
    down, normal = plane(2, 1, 200, 4, (0, 1, -0.5), angle, 0.6)
    start = [0, 1, 0] + 0.2 * down + 0.0602 * normal
    body("CYLINDER", (0.06, 0.07), start - [0, 0, 0.22], 0.6)
    body("CAPSULE", (0.06, 0.10), start + [0, 0, 0.22], 0.6)
    p, _, _ = solve(1.2)
    # I/(mr²) is 1/2 for the cylinder. This capsule has equal volumes
    # in its cylindrical middle and two hemispheres.
    expected = 0.5 * 9.81 * math.sin(angle) * 1.2**2 / np.array([1.5, 1.45])
    travel = (p[-1] - p[0]) @ down
    assert abs(travel / expected - 1).max() <= 0.025, travel
    assert abs(p[:, :, 2] - p[0, :, 2]).max() <= 0.0005

    # Sweep each strip and groove on the same single-precision incline.
    arc = [(0.0165 * math.cos(a), 0.0165 * (1 + math.sin(a))) for a in np.linspace(math.pi, 2 * math.pi, 25)]
    groove = [(-0.0265, 0.0265), (-0.0165, 0.0265), *arc, (0.0165, 0.0265), (0.0265, 0.0265)]
    flat = [(-0.03, 0), (0.03, 0)]
    for nx, profile in ((400, flat), (120, flat), (24, flat), (120, groove), (400, groove)):
        width = len(profile)
        vertices = [[0, 1, z] + down * (1.2 * i / nx) + normal * h for i in range(nx + 1) for z, h in profile]
        triangles = []
        for i in range(nx):
            for j in range(width - 1):
                a = i * width + j
                triangles.extend((a, a + width + 1, a + 1, a, a + width, a + width + 1))
        body("MESH", np.array(vertices)[triangles], zero, 0.5, 0)
        body("SPHERE", [0.0125], [0, 1, 0] + 0.015 * down + 0.0127 * normal, 0.35, 0.0205, bounce=0.25)
        _, v, _ = solve(1.3)
        acceleration = 2 * np.diff(np.linalg.norm(v[[60, 180, 300], 0], axis=1))
        assert abs(acceleration - 5 / 7 * 9.81 * math.sin(angle)).max() <= 0.015, (nx, width, acceleration)

    # An exposed vertex still supports an overhanging sphere.
    bench = np.array([[-1.5, 0, -0.7], [-1.5, 0, 0.7], [1.5, 0, 0.7], [1.5, 0, -0.7]])
    for hz in (240, 480):
        body("MESH", bench[[0, 1, 2, 0, 2, 3]], zero, 0.5, 0)
        body("SPHERE", [0.008], (1.504, math.sqrt(0.008**2 - 2 * 0.004**2), 0.704), 0.3, 0.016836, bounce=0.2)
        _, v, _ = solve(0.05, hz)
        assert (v[-1, 0, [0, 2]] > 0.01).all()

        # Crossing the internal diagonal must also work for mesh children.
        parent = body("COMPOUND", [], zero, 0.5, 0)
        rows.append(Child(parent, "MESH", 0, "0 0 0 0 0 0 1 1 1 1", numbers(bench[[0, 1, 2, 0, 2, 3]])))
        body("SPHERE", [0.008], (0.95, 0.008, 0.42), 0.3, 0.016836, (-0.85, 0, 0), 0.2)
        p, v, _ = solve(0.1, hz)
        assert abs(v[:, 0, 2]).max() < 0.0005 and p[-1, 0, 0] < 0.89 and abs(p[-1, 0, 1] - 0.008) < 0.0002

    for n in (8, 600):
        points, balls = [], []
        for speed in (0.1, 0.25):
            for offset in (0.0001, 0.0002, 0.0004, 0.0007):
                z = 3 * len(balls)
                ring = [(math.cos(a), 0, z - math.sin(a)) for a in (2 * np.arange(n) + 1) * math.pi / n]
                for i in range(n):
                    points.extend(((0, 0, z), ring[i - 1], ring[i]))
                balls.append(((0.06 * speed, 0.008, z + offset), (-speed, 0, 0)))
        for hz in (240, 480):
            body("MESH", points, zero, 0.5, 0)
            for pos, velocity in balls:
                body("SPHERE", [0.008], pos, 0.3, 0.016836, velocity, 0.2)
            p, v, _ = solve(0.15, hz)
            assert abs(v[:, :, 2]).max() < 0.0005, (n, hz, abs(v[:, :, 2]).max())
            assert p[-1, :, 0].max() < -0.003 and abs(p[-1, :, 1] - 0.008).max() < 0.0002

    for curved in (False, True):
        if curved:
            body("BOX", (2, 0.1, 2), (0, -0.1, 0), 0.6, 0)
            bowl = body("COMPOUND", [], zero, 0.6, 1.2, bounce=0.05)
            for k in range(30):
                layer, i = divmod(k, 10)
                a = (i - 1) * 2 * math.pi / 3 + 0.35 * layer if i < 4 else (i - 4) * math.pi / 3 + 0.25 * layer
                r = 0 if i == 0 else 0.032 if i < 4 else 0.068
                body(
                    "SPHERE",
                    [0.014],
                    (r * math.cos(a), 0.12 + 0.034 * layer, r * math.sin(a)),
                    0.4,
                    0.015,
                    bounce=0.1,
                )
        else:
            plane(2, 2, 40, 40, (-1, 0, -1), 0, 0.35)
            bowl = body("COMPOUND", [], (0, 0.001, 0), 0.35, 2, (0.4, 0, 0))
            for a in np.arange(6) * math.pi / 3:
                body(
                    "SPHERE",
                    [0.018],
                    (0.045 * math.cos(a), 0.075, 0.045 * math.sin(a)),
                    0.4,
                    0.04,
                    (0.4, 0, 0),
                    0.05,
                )
        # One local XYZ point cloud per convex child, cooked from the
        # two original bowls with a 16-hull decomposition.
        with (Path(__file__).parent / "contacts" / ("round.hulls" if curved else "flat.hulls")).open() as f:
            for hull in f:
                rows.append(Child(bowl, "CONVEX_HULL", 0, "0 0 0 0 0 0 1 1 1 1", hull))
        p, _, _ = solve(1.5 if curved else 0.5)
        center = p[-1, 0]
        balls = p[-1, 1:]
        radii = np.linalg.norm((balls - center)[:, [0, 2]], axis=1)
        if curved:
            assert np.linalg.norm(center - p[0, 0]) < 0.005, center
            assert np.count_nonzero((radii < 0.12) & (balls[:, 1] > 0.015) & (balls[:, 1] < 0.11)) >= 28
        else:
            assert center[0] >= 0.01 and (radii < 0.13).all() and (balls[:, 1] > 0.015).all(), center
