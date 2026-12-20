"""Y-up ABI fixtures for distance bounds, weld loads and contact episodes."""
from unittest.mock import patch

import numpy as np
from mathutils import Quaternion, Vector
from scenarios import Piece, Link, World, codec, intent


def check(run):
    zero = (0, 0, 0)
    rows, velocities, frames, torques = [], [], [], []

    def pose(p):
        return " ".join(map(str, p)) + " 0 0 0 1 1 1 1"

    def body(p, size, mass=1, v=zero, w=zero, bounce=0, asleep=False, friction=.5):
        name = str(len(velocities))
        sphere = isinstance(size, float)
        geom = str(size) if sphere else " ".join(str(d/2) for d in size)
        settings = f"{mass or 1} {friction} {bounce} 0 0 1 {int(asleep)} 1 0 1 .4 .5"
        rows.append(Piece(name, bool(mass), 0, "SPHERE" if sphere else "BOX", settings, pose(p), geom))
        velocities.append((v, w))
        return name

    def floor():
        return body((0, -.1, 0), (10, .2, 10), 0)

    def bond(a, b, offset, force, torque=np.inf, other=None):
        rows.append(Link("link"+str(len(frames)), "FIXED", a, b, 1, 1, 1, force/240, pose(zero)))
        frames.append((offset, other if other is not None else np.negative(offset)))
        torques.append(torque)

    def solve(hz, ticks, gravity=-9.81, distance=None, *, cone=False, spring=None, program=None, material=None, unused_load=False):
        original = intent.Writer.write

        def emit(writer, *args):
            writer.manifest["rigid"].update(friction_combine="geometric_mean", restitution_combine="max")
            pieces = writer.tables["pieces"]
            pieces["v"][:], pieces["w"][:] = zip(*velocities)
            if program:
                a, b = map(str, pieces["id"][:2])
                writer.manifest["forces"] = [dict(targets=[a, b], bodies={"a": a, "b": b}, inputs={},
                                                  force=f"({program}) / p.inverseMass", torque="float3(0)")]
            if frames:
                links = writer.tables["links"]
                schemas = writer.manifest["schemas"] = dict(writer.manifest["schemas"])
                if unused_load:
                    schemas["rigid.load"] = intent.columns(
                        0, "id:u64 force:f32x3:N torque:f32x3:N*m end_force:f32x3:N end_torque:f32x3:N*m")
                if material is not None:
                    schemas["links"] = list(schemas["links"])
                    links["type"][material] = 8
                else:
                    schemas["links"] = [c for c in schemas["links"] if not c["name"].startswith("rigid.anchor")]
                    del links["rigid.anchor_P"], links["rigid.anchor_orient"]
                    links["frame_a_P"][:], links["frame_b_P"][:] = zip(*frames)
                schemas["links"] += intent.columns(1, "break_torque:f32:N*m")
                links["break_torque"] = np.array(torques, "<f4")
                if distance is not None:
                    schemas["links"] += intent.columns(1, "distance_limits:f32x2:m")
                    links["type"][0] = 10
                    links["distance_limits"] = np.array([distance] + [(0, 0)]*(len(frames)-1), "<f4")
                if cone:
                    schemas["links"] += intent.columns(1, "swing_limits:f32x2:rad twist_limits:f32x2:rad")
                    links["type"][:] = 11
                    links["swing_limits"] = np.array([[.6, .3]], "<f4")
                    links["twist_limits"] = np.array([[-.4, .4]], "<f4")
                if spring:
                    schemas["links"] += intent.columns(1, "linear_target:f32x3:m angular_target:f32x3:rad")
                    links["type"][:] = 6
                    for axis in range(6):
                        links[f"rigid.limit{axis}"][:] = (0, -1, 400, 80) if axis == spring[0] else (0,)*4
                    links["linear_target"] = np.array([spring[1]], "<f4")
                    links["angular_target"] = np.array([spring[2]], "<f4")
            original(writer, *args)

        with patch.object(intent.Writer, "write", emit):
            run.success(World((0, gravity, 0), hz, 1, 10, 1, 1, ticks+1), *rows, extra=("--threads", "1"))
        for group in rows, velocities, frames, torques:
            group.clear()
        take = codec.Reader(run.output)
        events = []
        for k in range(1, ticks+1):
            def data(key, dtype="<f4"):
                return np.frombuffer(take.column(k, "events", key), dtype)
            for i, kind in enumerate(data("kind", "<u4")):
                events.append((int(kind), k, float(data("frac")[i]), *(
                    data(name).reshape(-1, 3)[i] for name in ("P", "linear_impulse", "angular_impulse"))))
        return take, events

    # Tangential sheet motion can trigger CCD without sweeping towards
    # the projectile. The fast normal cast must survive either ID order.
    # Conversely a faster tangent on the sphere can miss a rising sheet.
    for height, drift, shot in ((1, (.1, 0, 0), (0, 0, -60)), (.15, (0, 0, 4.8), (12, 0, 0))):
        for sheet_first in (True, False):
            for sheet in (sheet_first, not sheet_first):
                if sheet:
                    rows.append(Piece(str(len(rows)), True, 0, "MESH", "1 0 0 0 0 0 0 0 0 1 .4 .5",
                                      pose(zero), "-1 -1 0 1 -1 0 0 2 0"))
                    velocities.append((drift, zero))
                else:
                    body((0, 0, height), .1, v=shot)
            take, events = solve(24, 1, 0)
            z = np.frombuffer(take.column(1, "pieces", "P"), "<f4")[2::3]
            assert events and z[int(sheet_first)] > z[int(not sheet_first)], (z, events)

    # A falling load reaches a touching bed after the resume point.
    # The island spans several parallel batches. Store the refined
    # impulses once and replay identically across worker counts.
    for z in range(20):
        for x in range(20):
            body(((x-9.5)*.1, .025, (z-9.5)*.1), (.1, .05, .1), .05)
    body((0, .48, 0), .18, 12)
    floor()
    take, events = solve(240, 96)
    heights = [np.frombuffer(take.column(t, "pieces", "P"), "<f4").reshape(-1, 3)[400, 1]
               for t in range(48, 97)]
    assert .215 < min(heights) and abs(heights[-1] - .23) < .015, (min(heights), heights[-1])
    assert any(kind == 1 and tick > 48 for kind, tick, *_ in events)

    # Less than one slop of closing travel. The pad slows the lower
    # sphere during refinement. The touching upper one must follow.
    for y in (.23, .59):
        body((0, y, 0), .18, 50, (0, -.02, 0))
    body((0, .025, 0), (.4, .05, .4), .05)
    floor()
    take, _ = solve(480, 2, 0)
    vy = np.frombuffer(take.column(1, "pieces", "v"), "<f4")[1::3]
    assert abs(vy[0] - vy[1]) < .001 and vy[1] > -.019, vy

    # The measured point still closes even when another interval
    # of the same length would suffice to resolve the error.
    for mass, wall in ((2, False), (8, False), (2, True)):
        if wall:
            # A frictionless tangent cannot exchange axial momentum.
            body((.2, .1, 0), (.2, .15, .2), 0, friction=0)
        body((0, .1, 0), .1)
        body((0, .3, 0), .1, mass)
        floor()
        take, _ = solve(120, 1)
        vy = np.frombuffer(take.column(1, "pieces", "v"), "<f4")[1::3]
        assert max(abs(vy)) < .001, vy

    # A shallow angle between the two axes still transfers most of
    # the error back to the opposite point on every sweep.
    for angle in np.deg2rad([12, 16]):
        axis = np.array([np.sin(angle), np.cos(angle), 0])
        body((0, .1, 0), .1, friction=0)
        body((0, .1, 0) + .2*axis, .1, 1000, friction=0)
        floor()
        take, _ = solve(120, 1)
        speed = np.frombuffer(take.column(1, "pieces", "v"), "<f4").reshape(-1, 3)
        assert min(speed[0,1], (speed[1] - speed[0]) @ axis) > -.001, speed

    # Refinement can turn an initially separating pair into a load
    # path. Follow that reaction to the last touching sphere.
    for masses, speeds in (((1, 100, 100, 100), (1, 1, 1, 1)),
                           ((1, 100, 90, 90), (1, 1, .4, .4))):
        for i, (mass, speed) in enumerate(zip(masses, speeds)):
            body((0, .1 + .2*i, 0), .1, mass, (0, -speed, 0))
        floor()
        take, _ = solve(120, 1, 0)
        vy = np.frombuffer(take.column(1, "pieces", "v"), "<f4")[1::3]
        assert max(abs(vy)) < .01, vy

    # The right edge closes from spin alone, with both centres at
    # rest. The point constraint must hold on either side of 100:1.
    for ratio in (99.5, 100.5, 1000):
        body((0, .15, 0), (.4, .2, .2), ratio, w=(0, 0, -2))
        body((.15, .025, 0), (.1, .05, .2))
        floor()
        take, _ = solve(240, 1, 0)
        v, w = (np.frombuffer(take.column(1, "pieces", key), "<f4") for key in ("v", "w"))
        assert v[1] + .2*w[2] > -.025, (ratio, v, w)

    # A heavy striker and its follower reach a supported pad together.
    # The impact must reach the follower through the distance joint
    # within the same velocity solve, before integration and caching.
    for mass in (1, 36, 1200):
        striker = body((0, .23, 0), .18, 12, (0, -2, 0))
        follower = body((0, .73, 0), .1, mass, (0, -2, 0))
        bond(striker, follower, zero, np.inf, other=zero)
        if mass == 36:
            # A fixed joint carries the impact one more link down the chain.
            tail = body((0, 1.23, 0), .1, 36, (0, -2, 0))
            bond(follower, tail, (0, .5, 0), np.inf, other=zero)
        body((0, .025, 0), (.4, .05, .4), .05)
        floor()
        take, _ = solve(240, 2, 0, (.5, .5))
        vy = np.frombuffer(take.column(1, "pieces", "v"), "<f4")[1::3]
        linked = vy[:-2]
        assert np.ptp(linked) < .001 and np.max(np.abs(linked)) < .025, vy

    for v in ((0, 1, 0), (0, 0, -2)):
        bond(body(zero, .01, v=v), body(zero, .01, 0), zero, np.inf)
        take, _ = solve(120, 5, 0, (0, 0))
        for k in range(1, 6):
            assert not np.frombuffer(take.column(k, "pieces", "P"), "<f4").any()

    bond(body(zero, .1, v=(0, -1, 0), w=(0, 0, 1)), body((1, 0, 0), .1, 0),
         (1, 0, 0), np.inf, other=zero)
    take, _ = solve(10, 1, 0, (0, 0))
    p, q = [np.frombuffer(take.column(1, "pieces", key), "<f4") for key in ("P", "orient")]
    assert (Vector(p[3:6]-p[:3]) - Quaternion((q[3], *q[:3])) @ Vector((1, 0, 0))).length < .0001

    body((0, -.1, 0), (8000, .2, 10), 0)
    body((3000, .101, 0), .1, v=(0, -1, 0))
    assert len(solve(120, 2, 0)[1]) == 1

    floor()
    body((0, .1, 0), .1, asleep=True)
    rows.append(("resize", 3, "0", 2, 1, 1))
    assert not solve(120, 4)[1]

    floor()
    sleeper = body((0, .15, 0), .1, asleep=True)
    rows.append(("resize", 3, sleeper, 2, 2, 2))
    assert len(solve(120, 4)[1]) == 1

    bond(body(zero, .1), body(zero, .1, 0), zero, 12)
    rows.append(("steps", 300, 2, 10))
    assert not solve(120, 301)[1]

    for moving in (False, True):
        a = body(zero, .1, w=(0, 0, 1))
        b = body((2, 0, 0), .1, int(moving), (0.02, 0, 0) if moving else zero)
        bond(a, b, (1, 0, 0), np.inf, other=zero)
        take, _ = solve(10, 1, 0, (0, 1.007))
        p, q = [np.frombuffer(take.column(1, "pieces", key), "<f4") for key in ("P", "orient")]
        delta = Vector(p[3:6]-p[:3]) - Quaternion((q[3], *q[:3])) @ Vector((1, 0, 0))
        assert abs(delta.length-1.007) < .0001, delta.length

    # A unilateral rope must still allow free travel inside its interval.
    for low, start in ((0, .4), (1, 1)):
        bond(body((start, 0, 0), .1, v=(2, 0, 0)), body(zero, .1, 0), zero, np.inf)
        take, _ = solve(120, 48, 0, (low, 1))
        for k, x in ((18, .7 if not low else 1), (48, 1)):
            assert np.isclose(np.frombuffer(take.column(k, "pieces", "P"), "<f4")[0], x, atol=1e-5)

    def asleep(take, k):
        return bool(np.frombuffer(take.column(k, "pieces", "flags"), "<u4")[0] & 4)

    # A slack distance row carries no load. Check the original two-second
    # witness and keep going past the former long sleep timeout.
    for rope, program in ((True, None), (False, None), (True, "float3(0,-0.001,0)")):
        weight = body((0, -.4, 0), .1)
        anchor = body(zero, .1, 0)
        if rope:
            bond(weight, anchor, zero, np.inf)
        take, _ = solve(120, 300, 0 if program else -.001, (0, 1) if rope else None, program=program)
        drop = -.4 - float(np.frombuffer(take.column(240, "pieces", "P"), "<f4")[1])
        assert .0019 < drop < .0021 and not any(asleep(take, k) for k in range(1, 301)), (rope, program, drop)

    for wake in ("rest", "gravity", "impact", "break"):
        weight = body((0, -1, 0), .1)
        anchor = body(zero, .1, int(wake == "break"))
        bond(weight, anchor, zero, np.inf)
        if wake == "gravity":
            rows.append(("gravity", 85, (5, -9.81, 0), 1))
        if wake == "break":
            bond(anchor, body((0, 2, 0), .1, 0), zero, 30, other=(0, -2, 0))
        if wake in ("impact", "break"):
            body((-1.8, 0 if wake == "break" else -1, 0), .1, 5, (2, 0, 0))
        take, events = solve(120, 245 if wake == "rest" else 112,
                             0 if wake in ("impact", "break") else -9.81, (0, 1))
        assert asleep(take, 70) and asleep(take, 80), wake
        if wake == "rest":
            assert not asleep(take, 60) and all(asleep(take, k) for k in range(61, 246))
        else:
            assert not asleep(take, 112), wake
        if wake == "break":
            assert any(e[0] == 0 and e[1] > 80 for e in events)

    cube = (.2,)*3
    for mode in ("fixed", "floor", "spin"):
        spin = (0, 0, 4) if mode == "spin" else zero
        a = body((0, .1, 0), cube, v=(.4, 0, 0) if mode == "spin" else zero, w=spin)
        b = body((0, .3, 0), cube, v=(-.4, 0, 0) if mode == "spin" else zero, w=spin)
        bond(a, b, (0, .1, 0), 500)
        if mode == "fixed":
            bond(a, body((0, .1, 0), cube, 0), zero, 500)
        if mode == "floor":
            floor()
        take, events = solve(120, 12, 0 if mode == "spin" else -9.81)
        assert not any(e[0] == 0 for e in events)
        peak = 0
        for k in range(1, 13):
            p, q = [np.frombuffer(take.column(k, "pieces", key), "<f4") for key in ("P", "orient")]
            assert np.array_equal(q[:4], q[4:8])
            offset = Quaternion((q[3], *q[:3])) @ Vector((0, .2, 0))
            peak = max(peak, (Vector(p[3:6]-p[:3]) - offset).length)
            if mode == "fixed":
                assert np.linalg.norm(p[:3] - (0, .1, 0)) < 1e-6
        print("weld", mode, peak)
        assert peak < 1e-6
        if mode == "spin":
            assert abs(q[2]) > .1

    bond(body((0, -1, 0), cube), body(zero, cube, 0), (0, 1, 0), 9.8, other=zero)
    take, events = solve(120, 1)
    assert len(events) == 1 and events[0][:3] == (0, 1, 1.)
    assert np.isclose(abs(events[0][4][1]), 9.81/120)
    assert np.frombuffer(take.column(1, "links", "broken"), "<i8")[0] == 1

    bond(body(zero, cube), body(zero, cube, 0), (.1, 0, 0), np.inf, other=(.6, 0, 0))
    take, _ = solve(120, 60, 0)
    assert np.isclose(np.frombuffer(take.column(60, "pieces", "P"), "<f4")[0], .5)

    for force, torque in ((1, np.inf), (np.inf, 5)):
        bond(body(zero, (1,)*3, w=(0, 0, 3)), body(zero, cube, 0), zero, force, torque)
        _, events = solve(120, 1, 0)
        if force == 1:
            assert not events
        else:
            assert len(events) == 1 and events[0][:3] == (0, 1, 1.)
            assert not events[0][4].any() and np.isclose(abs(events[0][5][2]), .5)

    for force, torque in ((1, np.inf), (np.inf, 1)):
        bond(body(zero, cube, v=(1, 0, 0), w=(0, 0, 5)), body(zero, cube, 0), zero, force, torque)
        _, events = solve(240, 1, 0)
        assert len(events) == 1 and events[0][:3] == (0, 1, 1.)
        assert np.isclose(abs(events[0][4][0]), 1) and np.isclose(abs(events[0][5][2]), 1/30)

    # The 1 mm lever is below one world-coordinate ULP at 100 km.
    remote = (100000, 0, 0)
    bond(body(remote, cube), body(remote, cube, 0), (.001, 0, 0), np.inf, .005, other=(.001, 0, 0))
    _, events = solve(120, 1)
    assert len(events) == 1 and np.isclose(abs(events[0][5][2])*120, .00981)

    # A receding pad touching the right half cannot take any of the
    # left pad's impulse. Its presence must leave the seam wrench intact.
    for moving in (False, True):
        reference = None
        for receding in (False, True):
            bond(body((-.1, .1, 0), cube, v=(0, -1, 0)),
                 body((.1, .1, 0), cube, v=(0, -1, 0)), (.1, 0, 0), .1)
            body((-.1, -.1, 0), (.18, .2, .2), 2 if moving else 0)
            if receding:
                body((.1, -.1, 0), (.18, .2, .2), 1, (0, -3, 0))
            _, events = solve(120, 1, 0)
            failure, = [e for e in events if e[0] == 0]
            assert failure[1] == 1
            wrench = np.concatenate(failure[4:])
            if receding:
                assert np.allclose(wrench, reference, atol=1e-5), (wrench, reference)
            else:
                reference = wrench

    # Redundant supports share the reaction equally regardless of limits.
    a = body(zero, cube)
    for x in (1, 2):
        bond(a, body((x, 0, 0), cube, 0), zero, 4, other=(-x, 0, 0))
    _, events = solve(120, 1)
    assert len(events) == 2 and all(np.isclose(abs(e[4][1]), 9.81/240) for e in events)

    # Equal and opposite forces do no net work on the rigid pair. Each
    # target must still see its own mass and position, and load the seam.
    bond(body((-.1, 0, 0), cube), body((.1, 0, 0), cube), (.1, 0, 0), 5)
    _, events = solve(120, 1, 0, program="100*p.position")
    assert len(events) == 1 and np.isclose(abs(events[0][4][0]), 10/120)

    # The weaker of two parallel welds breaks first. The other still
    # binds the pair, so shared body IDs cannot determine event direction.
    a, b = body((-.1, 0, 0), cube), body((.1, 0, 0), cube)
    for limit in (4, 6):
        bond(a, b, (.1, 0, 0), limit)
    take, events = solve(120, 2, 0, program="100*p.position")
    assert [e[1] for e in events] == [1, 2]
    for event, load in zip(events, (5, 10)):
        k = event[1]
        endpoint = np.frombuffer(take.column(k, "events", "b"), "<u8")[0]
        first = np.frombuffer(take.column(k, "pieces", "id"), "<u8")[0]
        assert np.isclose(event[4][0]*120, load if endpoint == first else -load)

    for lift in (0, .25):
        bond(body((0, .1+lift, 0), cube), body((0, .3+lift, 0), cube), (0, .1, 0), 1)
        floor()
        _, events = solve(120, 30)
        breaks = [e for e in events if e[0] == 0]
        assert len(breaks) == 1 and breaks[0][1:3] == (28 if lift else 1, 1.)
        if lift:
            assert next(e[1:3] for e in events if e[0] == 1) == (28, 0.)
        else:
            assert np.isclose(abs(breaks[0][4][1]), 9.81/120, rtol=.01)

    chain = [body((.2*i, 0, 0), cube) for i in range(5)]
    for a, b in zip(chain, chain[1:]):
        bond(a, b, (.1, 0, 0), 100, 50)
    body((0, 0, -.25), .05, 2, (0, 0, 20), bounce=.2)
    _, events = solve(240, 12, 0)
    breaks = [e for e in events if e[0] == 0]
    assert len(breaks) == 4
    for _, _, _, _, linear, couple in breaks:
        assert np.linalg.norm(linear) >= 100/240 or np.linalg.norm(couple) >= 50/240

    for level in range(4):
        for x in (-.6, 0, .6):
            pair = [body((x+dx, .14+.28*level, 0), (.30, .28, .24), 10) for dx in (-.15, .15)]
            bond(*pair, (.15, 0, 0), 20, 5)
    body((-.6, .70, .22), .02, .001, (0, 0, -.5))
    floor()
    _, events = solve(120, 36)
    assert all(e[0] != 0 and e[1] > 1 for e in events), events[:3]

    for hz in (120, 240):
        body((0, 1.1, 0), .1, bounce=.65)
        floor()
        _, events = solve(hz, hz*6//5)
        assert len(events) == 2
        for kind, k, frac, point, impulse, _ in events:
            assert kind == 1 and abs(point[1]) < 1e-5 and impulse[1] < 0
        assert events[0][1:3] == (int(.45*hz)+1, 0.)
        if hz == 240:
            assert events[1][1:3] == (250, 0.)
            assert np.allclose([e[4][1] for e in events], [-7.324795, -4.748447], atol=1e-4)

    for v in (zero, (1, -1, 0)):
        body((0, .1, 0), .1, v=v)
        floor()
        assert not solve(240, 8)[1]

    # Starting separated inside the speculative range still produces
    # an onset with friction. No minimum speed applies.
    body((0, .101, 0), .1, v=(1, -1, 0))
    floor()
    _, events = solve(240, 8)
    assert len(events) == 1 and events[0][4][0] > 0

    body((0, .1001, 0), .1, v=(0, -.001, 0))
    floor()
    _, events = solve(240, 40, 0)
    assert len(events) == 1 and events[0][0] == 1 and events[0][1] > 1

    panels = [body((0, .14, z), (.6, .28, .12), 30, asleep=True) for z in (-.06, .06)]
    bond(*panels, (0, 0, .06), 500, 50)
    body((0, .14, 2), .1, 5, (0, 0, -1000))
    floor()
    _, events = solve(120, 3)
    hit = next(e for e in events if e[0] == 1)
    assert hit[1] == 1 and abs(hit[2]/120-.00178) < 1e-6
    assert np.isclose(hit[3][2], .12, atol=1e-5)
    # Both 30 kg panels participate at time of impact.
    assert np.isclose(abs(hit[4][2]), 1000 / (1/5 + 1/60), rtol=.001)
    assert [e[1:3] for e in events if e[0] == 0] == [(2, 1.)]

    # The force capacity is independent of the substep. Opposing member
    # loads cancel in the compound motion but pull the material apart.
    for steps in (1, 4):
        for capacity in (9, 11):
            bond(body((-.1, 0, 0), cube), body((.1, 0, 0), cube), (.1, 0, 0), capacity)
            rows.append(("steps", 2, steps, 10))
            _, events = solve(120, 2, 0, material=0, program="100*p.position")
            breaks = [e for e in events if e[0] == 0]
            assert len(breaks) == int(capacity < 10), (capacity, steps, breaks)
            if breaks:
                assert np.isclose(abs(breaks[0][4][0]) * 120 * steps, 10), breaks

    # An unrelated program, empty load schema or clock change cannot
    # turn a compressed material bond into a force-limited pin.
    for mode in ("plain", "program", "schema", "clock"):
        body((10, 0, 0), cube)
        body((12, 0, 0), cube)
        bond(body((0, .1, 0), cube), body((0, -.1, 0), cube, 0), (0, -.1, 0), 1)
        if mode == "clock":
            rows.append(("steps", 2, 4, 10))
        _, events = solve(120, 3, material=0, unused_load=mode == "schema",
                          program="float3(1,0,0)" if mode == "program" else None)
        assert not events, (mode, events)

    # Mixed material/structural chains retain separate bodies. A cast
    # sees only the first panel, independent of which seam is material.
    for material in (0, 1):
        panels = [body((0, .14, z), (.6, .28, .12), 30, asleep=True) for z in (-.18, -.06, .06)]
        for a, b in zip(panels, panels[1:]):
            bond(a, b, (0, 0, .06), 500)
        body((0, .14, 2), .1, 5, (0, 0, -1000))
        _, events = solve(120, 1, 0, material=material)
        assert len(events) == 1 and events[0][0] == 1
        assert np.isclose(abs(events[0][4][2]), 1000 / (1/5 + 1/30), rtol=.001)

    # Acceleration expressions supplied by hosts convert to N at the COM.
    for program, expected in (
        ("-p.velocity", (-2, 0, 0)),
        ("float3(0,1,0)-p.position", (-1, 1, 0)),
        ("float3(0,0,max(0,3-p.position.z))", (0, 0, 3)),
        ("4*((p.id == bodies.a.id ? bodies.b.position : bodies.a.position)-p.position)", (-8, 0, 0)),
        ("cross(float3(0,0,1),p.position)*length(p.velocity)", (0, 2, 0)),
    ):
        body((1, 0, 0), .1, 2, (2, 0, 0))
        body((-1, 0, 0), .1, 2)
        take, _ = solve(60, 1, 0, program=program)
        v = np.frombuffer(take.column(1, "pieces", "v"), "<f4")
        assert np.allclose((v[:3] - (2, 0, 0))*60, expected, atol=1e-5)
        if expected[0] == -8:
            assert np.allclose(v[3:]*60, (8, 0, 0))

    a = body((.4, 0, 0), (.8, .1, .1), 1, (0, 2, -1.2), (4, 3, 5))
    bond(a, body(zero, .1, 0), (-.4, 0, 0), np.inf, other=zero)
    take, _ = solve(240, 144, 0, cone=True)
    for k in range(1, 145):
        x, y, z, w = np.frombuffer(take.column(k, "pieces", "orient"), "<f4")[:4]
        swing, twist = Quaternion((w, x, y, z)).inverted().to_swing_twist("X")
        assert abs(twist) < .45
        assert (swing.y/np.sin(.3))**2 + (swing.z/np.sin(.15))**2 < 1.12

    for axis, target in ((0, .3), (3, .2), (3, -.2), (1, 0)):
        bond(body(zero, (1,)*3, 10 if axis == 1 else 1), body(zero, cube, 0), zero, np.inf)
        linear = (target, 0, 0) if axis == 0 else zero
        angular = (target, 0, 0) if axis == 3 else zero
        take, _ = solve(240, 480, -9.81 if axis == 1 else 0, spring=(axis, linear, angular))
        if axis == 3:
            qx = np.frombuffer(take.column(480, "pieces", "orient"), "<f4")[0]
            assert abs(2*np.arcsin(qx) + target) < .001
        else:
            position = np.frombuffer(take.column(480, "pieces", "P"), "<f4")[axis]
            assert abs(position + (target if axis == 0 else 10*9.81/400)) < .001
