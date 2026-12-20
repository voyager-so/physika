# SPDX-License-Identifier: MIT OR Apache-2.0
"""Exercise the real device, from rest mesh through readback."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def solve(text, valid=True, remedy=None):
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/"scene", Path(tmp)/"frames"
        src.write_text(text)
        result = subprocess.run([sys.argv[1], src, dst], stderr=subprocess.PIPE if remedy else None)
        rc = result.returncode
        if remedy:
            assert remedy in result.stderr, result.stderr
        if rc == 77:
            sys.exit(rc)
        assert (rc == 0) == valid
        if valid:
            data = list(struct.iter_unpack("<3f", dst.read_bytes()))
            assert all(math.isfinite(x) for p in data for x in p)
            return data


# Imported cloth must run on a CPU-only host, including a restart with a
# different worker count. The patches travel twice the distance to the
# floor in a single contact interval.
def imported(count):
    n = 3*count
    text = f"0 0 2 {n+3} 0 0 {count+1} 4 0 30 5\n"
    text += f"{n} 2 .00008 .08 .5 .006 .01 .5 0 0 0 0 0 0 0 0\n"
    text += "3 1 1 1 .5 .004 0 0 0 0 0 0 0 0 1 0\n"
    for i in range(count):
        for x,y in [(0,0), (.2,0), (0,.2)]:
            text += f"{i+x} {y} .05 0 0 -15 0 0 1 1 1\n"
    floor = [(-2,-2), (2*count+4,-2), (-2,4)]
    for x,y in floor:
        text += f"{x} {y} 0 0 0 0 1 0 1 1 1\n"
    text += "".join(f"{i} {i+1} {i+2}\n" for i in range(0,n+3,3))
    text += ("0 0 0 0 0 0 0 0 0 0 0 0\n" + "".join(f"{x} {y} 0\n" for x,y in floor))*3
    return text


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = root/"input"
    # Leave moving triangles in the final partial range. Their through-hits
    # must be processed even when several workers finish ahead of them.
    patches = 83
    vertices = 3 * (patches + 1)
    src.write_text(imported(patches))

    def bake(name, tick, threads):
        raw = root/name
        result = subprocess.run([sys.argv[1], src, raw, root/(name+"-restart"), str(tick), str(threads)],
                                capture_output=True, check=True)
        assert b"Slang CPU" in result.stderr
        return raw.read_bytes()

    reference = bake("one", 3, 1)
    assert bake("split", 1, 4) == reference[:2*vertices*12]
    assert bake("split", 3, 2) == reference
    assert bake("full", 3, 8) == reference
    points = list(struct.iter_unpack("<3f", reference))
    assert len(points) == 4*vertices
    for i in range(vertices, len(points), vertices):
        assert min(z for _,_,z in points[i:i+vertices-3]) > .009
        assert points[i+vertices-3:i+vertices] == points[vertices-3:vertices]

solve(imported(1).replace("30 5\n", "30 513\n"), False)


# An oblique, light sheet takes many elastic steps. Rounding the two
# ends of an internal impulse independently must not propel the sheet.
fall = solve("""0 0 1 3 0 0 1 9 0 31.6227766 50
3 .000002 .0000004 360000 .5 .015 0 .5 0 0 0 0 -9.81 150 0 0
46 -28 62 0 0 0 0 0 1 1 1
49 -63 119 0 0 0 0 0 1 1 1
32 -84 28 0 0 0 0 0 1 1 1
0 1 2
""" + "0 0 0 0 0 -9.81\n"*8)
assert len(fall) == 27
for i, (x, y, z) in enumerate(fall):
    a, b, c = fall[i % 3]
    assert max(abs(x-a), abs(y-b), abs(z-c + .004905*(i//3)**2)) < .001


# Regular octahedral membrane. Each edge owns 2 sqrt(3)/3 of area.
# Stretch length is sqrt(2) R. The hinge lever is sqrt(3/8), gap
# R/sqrt(2), and compliance .1 * 3 sqrt(3)/16. Balance the twelve
# pairs' elastic energy derivative against P d(4 R^3 / 3)/dR.
def membrane(target=-1, uniform=1, scale=30, density=0, quality=1,
             frames=90, gravity=0, second=False, opened=False, drag=8):
    points = [(1,0,0), (0,1,0), (-1,0,0), (0,-1,0), (0,0,1), (0,0,-1)]
    faces = [(i, (i+1)%4, 4) for i in range(4)] + [((i+1)%4, i, 5) for i in range(4)]
    if second:
        points += [(8+x/2,y/2,z/2) for x,y,z in points]
        faces += [(a+6,c+6,b+6) for a,b,c in faces]
    if opened:
        faces.pop()
    text = f"0 0 1 {len(points)} 0 0 {len(faces)} {frames} 0 30 {quality}\n"
    text += f"{len(points)} 1 .01 .1 .5 .006 0 0 0 {uniform} 0 0 {gravity} 0 0 {drag}\n"
    text += f"P {target} {scale} {density}\n"
    text += "".join(f"{x} {y} {z} 0 0 0 0 0 1 1 1\n" for x,y,z in points)
    text += "".join(f"{a} {b} {c}\n" for a,b,c in faces)
    return text + f"0 0 0 0 0 {gravity}\n"*(frames-1)


# A conservative pressure budget above the clock capacity is not
# an inversion. A resting chamber still has zero gauge pressure.
resting = solve(membrane(uniform=0, scale=5000000, frames=2))
assert resting[:6] == resting[6:]
# Zero ambient pressure also removes the offset. Compare a deformed
# shell, not just a motionless equilibrium, with the feature off.
for opened in (True, False):
    active = membrane(uniform=4, scale=0, opened=opened, frames=6).replace(
        "1 0 0 0 0 0 0 0 1 1 1\n", "1 0 0 2 0 0 0 0 1 1 1\n", 1)
    off = active.replace("P -1 0 0\n", "").replace("0 4 0 0 0 0 0 8", "0 0 0 0 0 0 0 8")
    unloaded = solve(off)
    assert unloaded[:6] != unloaded[-6:]
    assert solve(active) == solve(active.replace("P -1 0 0", "P -1 0 1e-8")) == unloaded
# Custom volume at Blender's cutoff leaves prescribed normal pressure.
constant = membrane(target=1e-6, uniform=4, scale=3, opened=True, frames=3)
assert solve(constant) == solve(constant.replace("P 1e-06 3 0\n", "").replace(
    "0 4 0 0 0 0 0 8", "0 12 0 0 0 0 0 8"))
solve(membrane(opened=True), False, b"Seal open edges")
solve(membrane().replace("0 1 4\n", "1 0 4\n"), False)
for target, uniform in [(-1,1), (0,1), (2,0)]:
    sample = solve(membrane(target, uniform))
    lo, hi = 1., 1.2
    for _ in range(40):
        r = (lo+hi)/2
        pressure = 30*(uniform + ((1 if target < 0 else target*.75)/r**3-1 if target else 0))
        if (800*math.sqrt(3) + 320/math.sqrt(3))*(r-1) > 4*pressure*r*r:
            hi = r
        else:
            lo = r
    assert max(abs(math.hypot(*p)-r) for p in sample[-6:]) < .002
    assert max(math.dist(a,b) for a,b in zip(sample[-12:-6], sample[-6:])) < .0001

# Translated 2 m cube. Each corner receives 1 m² from each adjacent
# panel, regardless of the collision diagonal. The target doubles the
# rest volume, so 300 Pa on a 3 kg corner gives 100 m/s² per axis.
def box_input(rotation, density, kick=False, panel=False):
    points = [(x, y, z) for z in (-1, 1) for x, y in
              [(-1,-1), (1,-1), (1,1), (-1,1)]]
    panels = [(3,2,1,0), (4,5,6,7)] + [
        (i, (i+1)%4, (i+1)%4+4, i+4) for i in range(4)]
    n = 11 if panel else 8
    text = f"0 0 1 {n} 0 0 {12 + int(panel)} 2 0 720 1\n"
    if kick:
        text += f"{n} 1 .00001 .001 0 .006 0 0 0 0 0 0 0 0 0 0\n"
    else:
        text += f"{n} 1 1 1 0 .006 0 0 0 0 0 0 0 0 0 0 P 16 300 {density}\n"
    for i,(x,y,z) in enumerate(points):
        text += f"{x+3} {y-2} {z} {75 if kick and i == 0 else 0} 0 0 0 0 1 1 1\n"
    if panel:
        text += "".join(f"{x} {y} 0 0 0 0 0 0 1 1 1\n" for x,y in [(10,0),(13,0),(10,6)])
    for q in panels:
        text += "Q " + " ".join(map(str, q[rotation:]+q[:rotation])) + (" .00001\n" if kick else " 1\n")
    if panel:
        text += "8 9 10\n"
    return text, points


def box(rotation, density):
    text, points = box_input(rotation, density)
    sample = solve(text + "0 0 0 0 0 0\n")
    for start, end, direction in zip(sample, sample[8:], points):
        target = [v + d*100/720**2 for v,d in zip(start,direction)]
        assert math.dist(end, target) < 5e-7
    return sample


# A collision diagonal shared by two existing triangles needs the
# same non-manifold diagnosis as a third ordinary face.
invalid, _ = box_input(0, 0)
invalid = invalid.replace("12 2 0 720", "14 2 0 720").replace(
    "Q 3 2 1 0", "3 1 4\n1 3 5\nQ 3 2 1 0")
solve(invalid + "0 0 0 0 0 0\n", False, b"Split non-manifold edges")

# With no gravity, the first hydrostatic step has the same uniform load.
assert box(0, 0) == box(1, 0) == box(0, 1)


# Add a disconnected open panel with the same area per vertex.
# Kicking one corner must still exercise the same closed-shell rows.
def kick_box(panel):
    text, _ = box_input(0, 0, kick=True, panel=panel)
    n = 11 if panel else 8
    return solve(text + "0 0 0 0 0 0\n")[n:n+8]


assert kick_box(False) == kick_box(True)


# A shared frame must retain the metre-wide patch even though float
# spacing at the first patch is eight metres.
wide = """0 0 1 6 0 0 2 2 0 720 1
6 1 1 1 0 .006 0 0 0 0 0 0 0 0 0 0
100000000 100000000 100000000 0 0 0 0 0 1 1 1
100000032 100000000 100000000 0 0 0 0 0 1 1 1
100000000 100000032 100000000 0 0 0 0 0 1 1 1
0 0 0 0 0 0 0 0 1 1 1
1 0 0 0 0 0 0 0 1 1 1
0 1 0 0 0 0 0 0 1 1 1
0 1 2
3 4 5
0 0 0 0 0 0
"""
assert solve(wide)[-3:] == [(0,0,0), (1,0,0), (0,1,0)]


# A pair of quad fans joined around a staggered rim. Each pole shares
# one shear row and two generated hinge rows with each sector. The
# original mesh fits 256 colours even though those rows alone need 288.
def quad_fans(sectors):
    rim = 2 * sectors
    text = f"0 0 1 {rim+2} 0 0 {2*rim} 2 0 30 5\n"
    text += f"{rim+2} 1 .01 .1 0 .006 0 0 0 1 0 0 0 0 0 0 P -1 1 0\n"
    for i in range(rim):
        t = math.tau*i/rim
        text += f"{math.cos(t)} {math.sin(t)} 0 0 0 0 0 0 1 1 1\n"
    for z in (-1, 1):
        text += f"0 0 {z} 0 0 0 0 0 1 1 1\n"
    for i in range(0, rim, 2):
        text += f"Q {rim+1} {i} {i+1} {(i+2)%rim} .01\n"
        text += f"Q {rim} {(i+3)%rim} {(i+2)%rim} {i+1} .01\n"
    return text + "0 0 0 0 0 0\n"


fan = solve(quad_fans(96))
assert len(fan) == 388
# A small pressure kick can widen the ring while shortening the poles.
# Its maximum displacement must stay below free motion of an apex.
assert 0 < max(math.dist(a,b) for a,b in zip(fan, fan[194:])) < .01
assert abs(fan[-2][2] + fan[-1][2]) < 1e-5


# An explicit target equals the first shell's rest volume. Only the
# smaller, reversed shell should expand. A seam-free shell cannot leak
# its volume error to its neighbour.
pair = solve(membrane(4/3, 0, 5, second=True))
assert max(math.dist(p,q) for p,q in zip(pair[:6],pair[-12:-6])) < 1e-5
assert math.dist(pair[-6],pair[-4]) > 1.01
assert solve(membrane(scale=0))[-6:] == pair[:6]

# Water in free fall has no weight relative to its shell, even at high mass ratios.
def fall(density, quality=24):
    return solve(membrane(uniform=0, scale=0, density=density, gravity=-9.81,
                          frames=10, quality=quality, drag=0))


def pinned_bipyramid():
    # Only the top apex can move. It receives 1/4 of the hydrostatic
    # force, despite accounting for only 1/12 of the surface points.
    ring = [(math.cos(i*math.pi/5), math.sin(i*math.pi/5), 0) for i in range(10)]
    points = ring + [(0, 0, 1), (0, 0, -1)]
    faces = [(i, (i+1)%10, 10) for i in range(10)] + [((i+1)%10, i, 11) for i in range(10)]
    text = "0 0 1 12 0 0 20 20 0 30 24\n12 .1 .01 .1 .5 .006 0 0 0 0 0 0 0 0 0 0\nP -1 0 1000\n"
    text += "".join(f"{x} {y} {z} 0 0 0 {int(i != 10)} 0 1 1 1\n" for i, (x,y,z) in enumerate(points))
    text += "".join(f"{a} {b} {c}\n" for a,b,c in faces)
    pins = "".join(f"{x} {y} {z}\n" for x,y,z in ring + [points[-1]])
    return text + ("0 0 0 0 0 -.0001\n" + pins)*19


apex = solve(pinned_bipyramid())[10::12]
assert min(z for x,y,z in apex) > .999 and max(z for x,y,z in apex) <= 1.
empty = fall(0)
water = fall(1000)
assert max(math.dist(p, q) for p, q in zip(empty, water)) < .002
# The octahedron has area 4 sqrt(3) and volume 4/3. External fluid
# at the same bulk density must balance gravity in the mean.
neutral_fluid = fall(-3*math.sqrt(3))
assert abs(sum(z for _,_,z in neutral_fluid[-6:])/6) < .002

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = root/"input"
    src.write_text(membrane(density=.5, gravity=-1, frames=12))
    reference = bake("one", 11, 1)
    assert bake("split", 4, 4) == reference[:5*6*12]
    assert bake("split", 11, 2) == reference
    assert bake("full", 11, 8) == reference


# Extended material input. Pressure is force per area, so a density of
# 2 kg/m² under 8 Pa accelerates at 4 m/s² regardless of triangle area.
pressure_patch = """0 0 1 3 0 0 1 2 0 720 1
3 2 .00008 .08 .5 .01 0 0 0 8 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 1 1
1 0 0 0 0 0 0 0 1 1 1
0 1 0 0 0 0 0 0 1 1 1
0 1 2
0 0 0 2 0 0
"""
# Signed pressure on an open sheet must survive without volume feedback.
# Repeat on CPU-only hosts too, before the first device-only case.
for winding, sign in (("0 1 2", 1), ("0 2 1", -1)):
    for load in (-4, 0, 4):
        case = pressure_patch.replace("\n0 1 2\n", f"\n{winding}\n").replace("0 8 0", f"0 {load} 0")
        sample = solve(case)
        assert len(sample) == 6 and sample == solve(case)
        for _, _, height in sample[3:]:
            assert abs(height - sign * load / (2 * 720**2)) < 1e-8


# Two parallel half-square-metre patches, 1 kg per vertex. Each of
# three stitches initially saturates at 1 N. The free patch must move
# by the symplectic Euler sum of 1 m/s² at either substep duration.
def stitched(quality, force):
    text = f"0 0 1 6 3 0 2 2 0 30 {quality}\n"
    text += "6 6 4e-7 .08 .5 .006 .015 0 0 0 0 0 0 0 0 0\n"
    for z, pin in [(0, 0), (.1, 1)]:
        for x, y in [(0, 0), (1, 0), (0, 1)]:
            text += f"{x} {y} {z} 0 0 0 {pin} 0 1 1 1\n"
    text += "0 1 2\n3 4 5\n"
    cap = f"S {force} " if force else ""
    for i in range(3):
        text += f"{cap}{i} {i+3}\n"
    return text + "0 0 0 0 0 0\n0 0 .1\n1 0 .1\n0 1 .1\n"


for steps in (24, 48):
    capped = stitched(steps, 1)
    sample = solve(capped)
    assert sample == solve(capped)
    expected = (steps + 1) / (2 * steps * 30**2)
    for _, _, height in sample[6:9]:
        assert abs(height - expected) < 1e-6, (height, expected)
    assert solve(stitched(steps, 0))[6][2] > 4 * expected
solve(stitched(24, -1), False)


# The pinned panel's second face starts 4 mm behind the stitch.
# A 15 mm shell there would hold the free tip 11 mm short.
def narrow_seam(joined):
    right = [(0,0),(.004,-1),(.004,1),(1,0)]
    if not joined:
        right = [(0,0),(.002,-1),(.002,1),(1,0),(.004,-1),(.004,1)]
    n = 3 + len(right)
    text = f"0 0 1 {n} 1 0 3 21 0 30 5\n{n} 1 4e-7 .08 .5 .006 .015 0 0 0 0 0 0 0 0 0\n"
    for i,(x,y) in enumerate([(-.1,0),(-.6,.5),(-.6,-.5)] + right):
        text += f"{x} {y} 0 0 0 0 {int(i>=3)} 0 1 1 1\n"
    text += "0 1 2\n3 4 5\n" + ("5 4 6" if joined else "8 7 6") + "\n0 3\n"
    return text + ("0 0 0 0 0 0\n" + "".join(f"{x} {y} 0\n" for x,y in right))*20


tip = solve(narrow_seam(True))[-7]
assert -.001 < tip[0] < 0 and math.dist(tip, (0, 0, 0)) < .001, tip
# The same obstacle on a separate panel keeps its full clearance.
assert solve(narrow_seam(False))[-9][0] < -.0109


# One tip enters the 10 mm floor shell. The raised corners must
# continue their free flight, even though they share the swept face.
tilt = """0 0 2 6 0 0 2 2 0 720 1
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
3 1 1 1 .5 .004 0 0 0 0 0 0 0 0 1 0
0 0 .011 0 0 -2.16 0 0 1 1 1
.2 0 .05 0 0 -2.16 0 0 1 1 1
0 .2 .05 0 0 -2.16 0 0 1 1 1
-1 -1 0 0 0 0 1 0 1 1 1
2 -1 0 0 0 0 1 0 1 1 1
-1 2 0 0 0 0 1 0 1 1 1
0 1 2
3 4 5
0 0 0 0 0 0 0 0 0 0 0 0
-1 -1 0
2 -1 0
-1 2 0
"""
tips = solve(tilt)[6:9]
assert abs(tips[0][2] - .01) < 1e-6
assert all(abs(z - .047) < 1e-6 for _, _, z in tips[1:]), tips


# Stretch the prescribed triangle about the stationary contact tip.
# Its centroid travels, but friction must not tow the cloth with it.
pivot = tilt.replace("-1 -1 0", "0 0 0").replace("2 -1 0", "2 0 0").replace("-1 2 0", "0 2 0")
pivot = pivot.replace("\n2 0 0\n", "\n2.009 0 0\n")
assert abs(solve(pivot)[6][0]) < 1e-6

# Two tips land together. The second lies at the fixed point of a
# stretching floor, while the first sees tangential motion.
pair = tilt.replace("0 0 .011", "-.2 0 .011").replace(".2 0 .05", "0 0 .011")
pair = pair.replace("\n-1 -1 0\n2 -1 0\n", "\n-1.003 -1 0\n2.003 -1 0\n")
landed = solve(pair)
assert landed[6][0] < -.2001 and abs(landed[7][0]) < 1e-6, landed[6:8]

# The tip would finish near the moving bottom layer, but the stationary
# upper layer of the same collider stops it first.
layers = tilt.splitlines()
layers[0] = "0 0 2 9 0 0 3 2 0 720 1"
layers[2] = "6" + layers[2][1:]
layers[3] = layers[3].replace("-2.16", "-19.44")
layers[9:9] = [f"{x} {y} -.018 0 0 0 1 0 1 1 1" for x, y in [(-1,-1), (2,-1), (-1,2)]]
layers.insert(14, "6 7 8")
layers.extend(["-.997 -1 -.018", "2.003 -1 -.018", "-.997 2 -.018"])
tip = solve("\n".join(layers) + "\n")[9]
assert abs(tip[2] - .01) < 1e-6 and abs(tip[0]) < 1e-6, tip

# Authored rest clearances make both layers project to the same height.
# The top face still blocks friction from the lower one.
close = "\n".join(layers).replace("-.018", "-.0009765625").replace(".011", ".0078125")
close = close.replace("-2.16", "-11.25").replace("-19.44", "-11.25")
tip = solve(close + "\n")[9]
assert abs(tip[0]) < 1e-6, tip

reordered = close.replace("3 4 5\n6 7 8", "6 7 8\n3 4 5")
assert solve(reordered + "\n")[9] == tip

# Only the interior of the pinned edge crosses this small paddle.
# Both endpoints and both frame samples are clear. A prescribed through-hit
# must stop the bake even when the cloth has no mobile vertices.
def paddle(pin, center, start=-.1, end=.1, cull=0):
    return f"""0 0 2 6 0 0 2 2 0 24 5
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
3 1 1 1 0 .004 0 0 0 0 0 0 0 0 {cull} 0
-1 0 0 0 0 0 1 0 1 1 1
1 0 0 0 0 0 1 0 1 1 1
0 1 0 0 0 0 {pin} 0 1 1 1
{center-.1} -.1 {start} 0 0 0 1 0 1 1 1
{center+.1} -.1 {start} 0 0 0 1 0 1 1 1
{center} .1 {start} 0 0 0 1 0 1 1 1
0 1 2
3 4 5
0 0 0 0 0 0 0 0 0 0 0 0
-1 0 0 1 0 0 {"0 1 0" if pin else ""}
{center-.1} -.1 {end} {center+.1} -.1 {end} {center} .1 {end}
"""


for pin in (0, 1):
    solve(paddle(pin, 0), False)
    solve(paddle(pin, 2))  # Beyond the pin span.
    solve(paddle(pin, 0, 0, -.1))  # Authored separation at t=0.
    solve(paddle(pin, 0, .1, -.1, cull=1))  # Back of a one-sided face.
    solve(paddle(pin, 0, cull=1), False)


# A one-sided paddle translates and tilts over a pinned patch. At the
# origin the signed side is .1 - (t-.5)^2. The first crossing is from
# behind. The second one must block, even though both endpoints are clear.
returning = """0 0 2 6 0 0 2 2 0 24 5
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
3 1 1 1 0 .004 0 0 0 0 0 0 0 0 1 0
0 0 0 0 0 0 1 0 1 1 1
.01 0 0 0 0 0 1 0 1 1 1
0 .01 0 0 0 0 1 0 1 1 1
-1.5 -2 .9 0 0 0 1 0 1 1 1
4.5 -2 -2.1 0 0 0 1 0 1 1 1
-1.5 4 .9 0 0 0 1 0 1 1 1
0 1 2
3 4 5
0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 .01 0 0 0 .01 0
-2.5 -2 -1.1 3.5 -2 1.9 -2.5 4 -1.1
"""
solve(returning, False)

# A back-to-front tilt exactly at the subdivision boundary. At t=.5
# the next interval starts coplanar and the paddle rotates away.
opening = returning.split("-1.5 -2 .9")[0] + """-1 -1 1.5 0 0 0 1 0 1 1 1
1 -1 -.5 0 0 0 1 0 1 1 1
0 1 .5 0 0 0 1 0 1 1 1
0 1 2
3 4 5
0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 .01 0 0 0 .01 0
-1 -1 -1.5 1 -1 .5 0 1 -.5
"""
solve(opening)

# Hard attachments permit the entire expanding rest metric.
expand = """0 0 1 3 0 0 1 41 0 30 5
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 1 0 1.5 1 1
1 0 0 0 0 0 0 0 1.5 1 1
0 1 0 0 0 0 0 0 1.5 1 1
0 1 2
""" + "0 0 0 0 0 0 0 0 0\n" * 40
a, b, c = solve(expand)[-3:]
assert abs(math.dist(a, b) - 1.5) < 1e-4
assert abs(math.dist(a, c) - 1.5) < 1e-4

# Three circular fans share one rim point. The original edges fit
# into 256 colours, while their two-segment paths need more.
fans = ["0 0 1 601 0 0 600 1 0 30 5", "601 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0",
        "0 0 0 0 0 0 0 0 1 1 1"]
triangles = []
for sheet in range(3):
    center = 1 + 200*sheet
    radius = sheet + 1
    fans.append(f"{radius} 0 0 0 0 0 0 0 1 1 1")
    ring = [0] + list(range(center + 1, center + 200)) + [0]
    for k in range(1, 200):
        angle = k*math.pi/100
        x, y = radius*(1-math.cos(angle)), radius*math.sin(angle)
        fans.append(f"{x} {y} 0 0 0 0 {int(k == 100)} 0 1 1 1")
    triangles.extend(f"{center} {a} {b}" for a,b in zip(ring, ring[1:]))
assert len(solve("\n".join(fans + triangles) + "\n")) == 601

# The centre of this quad fan participates in 200 membrane rows.
# Both samples on each spoke and one on each outer triangle's
# hinge involve the centre, so the hinge schedule needs 300 colours.
fan = ["0 0 1 301 0 0 300 1 0 30 5", "301 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0",
       "0 0 0 0 0 0 0 0 1 1 1"]
faces = []
for k in range(100):
    for radius, offset in ((1, 0), (1.1, .5), (1.2, 0)):
        angle = (k + offset) * math.pi / 50
        fan.append(f"{radius*math.cos(angle)} {radius*math.sin(angle)} 0 0 0 0 0 0 1 1 1")
    a, b = 3*k + 1, 3*((k+1) % 100) + 1
    faces.extend((f"Q {a} {a+1} {b} 0 .001", f"{a+1} {a} {a+2}"))
assert len(solve("\n".join(fan + faces) + "\n")) == 301

# The free corner shares a hinge vertex with the prescribed face.
# A whole-face exclusion would let it cross through the interior.
hinge = """0 0 1 5 0 0 2 2 0 720 1
5 2 .00008 .08 .5 .006 .01 0 0 0 0 0 0 0 0 0
0 0 .02 0 0 -36 0 0 1 1 1
.2 0 .3 0 0 -36 0 0 1 1 1
-1 -1 0 0 0 0 1 0 1 1 1
2 -1 0 0 0 0 1 0 1 1 1
-1 2 0 0 0 0 1 0 1 1 1
0 1 2
2 3 4
0 0 0 0 0 0
-1 -1 0
2 -1 0
-1 2 0
"""
assert abs(solve(hinge)[5][2] - .01) < 1e-6

# Two perpendicular prescribed surfaces. A single corner crosses both
# in one tick, ending outside either proximity query.
walls = ["-2 -2 0", "6 -2 0", "-2 6 0", "0 -2 -2", "0 6 -2", "0 -2 6"]
for order in ("3 4 5\n6 7 8", "6 7 8\n3 4 5"):
    text = """0 0 2 9 0 0 3 2 0 720 1
3 2 .00008 .08 .5 .006 0 0 0 0 0 0 0 0 0 0
6 1 1 1 0 .004 0 0 0 0 0 0 0 0 1 0
.02 0 .02 -36 0 -36 0 0 1 1 1
1.02 0 .02 -36 0 -36 0 0 1 1 1
.02 1 1.02 -36 0 -36 0 0 1 1 1
"""
    text += "".join(p + " 0 0 0 1 0 1 1 1\n" for p in walls)
    text += "0 1 2\n" + order + "\n" + "0 " * 12 + "\n" + "\n".join(walls) + "\n"
    a, b, c = solve(text)[9:12]
    assert math.dist(a, (.01, 0, .01)) < 1e-6
    assert math.dist(b, (.97, 0, .01)) < 1e-6
    assert math.dist(c, (.01, 1, .97)) < 1e-6

# Across a shared edge both tips reach the same plane, but only the
# right-hand half of the floor stretches.
seam = pair.splitlines()
seam[0] = "0 0 2 7 0 0 3 2 0 720 1"
seam[2] = "4" + seam[2][1:]
seam[4] = seam[4].replace("0 0 .011", ".2 0 .011")
floor = ["0 -1 0", "0 1 0", "-1 0 0", "1 0 0"]
seam[6:9] = [p + " 0 0 0 1 0 1 1 1" for p in floor]
seam.insert(12, "4 3 6")
seam[-3:] = floor[:3] + ["1.003 0 0"]
tips = solve("\n".join(seam) + "\n")[7:9]
assert abs(tips[0][0] + .2) < 1e-6 and tips[1][0] > .2001, tips


# A stiff patch at 23 fps needs 512 elastic steps. The initial 103
# sweeps of five would overflow the budget, so use 128 sweeps of four.
stiff = imported(1).replace("30 5\n", "23 5\n").replace("3 2 .00008", "3 .015 .0000008")
assert len(solve(stiff)) == 24

# A fully prescribed animation has no dynamic surface to collide with.
prescribed = """0 0 1 3 0 0 1 2 0 24 5
3 1 .00008 .08 .5 .01 0 0 0 0 0 0 0 0 0 0
1000 0 0 0 0 0 1 0 1 1 1
1000 1 0 0 0 0 1 0 1 1 1
1000 0 1 0 0 0 1 0 1 1 1
0 1 2
0 0 0 0 0 0
0.00000762939453125 0 0
0.00000762939453125 1 0
0.00000762939453125 0 1
"""
# The destination is exact in float32 but lost in start + (end - start).
assert solve(prescribed)[-3:] == [(2**-17, y, z) for y,z in [(0,0), (1,0), (0,1)]]


mesh = """0 0 .15 0 0 0 0
.2 0 .15 0 0 0 0
0 .2 .15 0 0 0 0
.2 .2 .15 0 0 0 0
0 1 2
1 3 2
"""
scene = "4 2 9 1 24 .18 .00008 .08 .45 .006\n" + mesh
scene += "BOX 25 25 .1 0 0 -.1 0 0 0 1\n"
scene += "0 0 0 0 0 -.1 0 0 0 1\n"*8
points = solve(scene)
assert len(points) == 36
assert abs(points[4][2] - (.15 - 9.81*31/(60*24*24))) < .0001
assert all(.0059 < z < .0061 for x,y,z in points[-4:])
assert points == solve(scene)
solve(scene.replace("1 3 2", "1 4 2"), False)
pinned = "4 2 2 0 24 .18 .00008 .08 .45 .006\n" + mesh.replace("0 0 0 0\n","0 0 0 1\n",1)
result = solve(pinned+"0 0 0 .02 0 .15\n")
assert math.dist(result[4], (.02, 0, .15)) < 1e-6
assert math.dist(result[4], result[5]) < .21
# A flat patch whose entire span is inside the contact offset must remain flat.
fine = """4 2 2 0 24 .18 .00008 .08 .45 .006
.007 0 0 0 0 0 0
.008 0 0 0 0 0 0
.007 .001 0 0 0 0 0
.008 .001 0 0 0 0 0
0 1 2
1 3 2
0 0 0
"""
result = solve(fine)
for a,b in zip(result,result[4:]):
    assert math.dist(a[:2],b[:2]) < 1e-6

# A short edge cannot resolve a large relative impulse. Use compliant
# edges to isolate velocity diffusion and compare with uniform translation.
def impulse(other):
    scene = f"""3 1 2 0 720 .18 1e8 1e8 .45 .006
0 0 0 30 0 0 0
.01 0 0 {other} 0 0 0
0 .01 0 {other} 0 0 0
0 1 2
0 0 0
"""
    return solve(scene)[3][0]

assert abs(impulse(0) - .0015) < 1e-5
assert abs(impulse(30) - 30/720) < 1e-6

# Two parallel layers inside their combined shell should fall together.
# Starting in compression must not supply an outward velocity proportional
# to the inverse timestep.
layers = """0 2 6 2 3 0 720
3 .18 .00008 .08 .45 .006
3 .18 .00008 .08 .45 .006
0 0 0 0 0 0 0
1 0 0 0 0 0 0
0 1 0 0 0 0 0
0 0 .01 0 0 0 0
1 0 .01 0 0 0 0
0 1 .01 0 0 0 0
0 1 2
3 4 5
0 0 0 0 0 0
0 0 0 0 0 0
"""
for gap in (.01, .00005):
    points = solve(layers.replace(".01 ", f"{gap} "))
    for i in (6,12):
        for j in range(i,i+3):
            assert abs(points[j+3][2] - points[j][2] - gap) < 1e-6

# A prescribed lower layer must respect the same authored separation.
fixed = layers.splitlines()
for j in range(3,6):
    fixed[j] = fixed[j][:-1] + "1"
for j in range(11,13):
    fixed[j] += " 0 0 0 1 0 0 0 1 0"
held = solve("\n".join(fixed)+"\n")
assert all(abs(held[j][2]-.01) < 1e-6 for j in (9,10,11,15,16,17))

# Nearby material in the same rest sheet can move in plane within
# the shell. A 6 mm slit can narrow by 1 mm without a through-hit.
slit = """6 2 2 0 720 .18 .00008 .08 .45 .006
-1 0 0 .72 0 0 0
0 0 0 .72 0 0 0
0 1 0 .72 0 0 0
.006 0 0 0 0 0 0
1 0 0 0 0 0 0
.006 1 0 0 0 0 0
0 1 2
3 4 5
0 0 0
"""
narrowed = solve(slit)
assert abs(narrowed[9][0]-narrowed[7][0]-.005) < 1e-6

# When both layers gather the same corner pair, share closure once.
closing = layers.replace(".01 0 0 0", ".006 0 0 -.72")
points = solve(closing)
assert all(abs(points[j+3][2]-points[j][2]-.006) < 1e-6 for j in range(6,9))

# Only the small triangle sees the other face within the shell. Its
# correction must restore the whole clearance without a reciprocal gather.
patch = layers.split("0 0 .01")[0] + """.2 .2 .006 0 0 -.72 0
.3 .2 .006 0 0 -.72 0
.2 .3 .006 0 0 -.72 0
0 1 2
3 4 5
0 0 0 0 0 0
0 0 0 0 0 0
"""
points = solve(patch)
assert all(abs(points[j][2] - points[6][2] - .006) < 1e-6 for j in range(9,12))

# Two interlocking triangles of one sheet. Only edge interiors meet,
# so corner proximity cannot restore the 12 mm self-collision distance.
star = """6 2 2 0 720 .18 .00008 .08 .45 .006
0 1 .02 0 0 -14.4 0
-.866 -.5 .02 0 0 -14.4 0
.866 -.5 .02 0 0 -14.4 0
0 -1 0 0 0 0 0
.866 .5 0 0 0 0 0
-.866 .5 0 0 0 0 0
0 1 2
3 4 5
0 0 0
"""
crossing = solve(star)[6:]
assert min(z for _,_,z in crossing[:3]) - max(z for _,_,z in crossing[3:]) > .0119

# Two folds authored inside the shell retain their normal spacing.
stack = star.replace(".02 0 0 -14.4", ".006 0 0 -.72")
fold = solve(stack)[6:]
assert min(z for _,_,z in fold[:3]) - max(z for _,_,z in fold[3:]) > .00599

# Coincident authored faces separate, then the prescribed face crosses
# back through the mobile one. The sweep must stop the crossing.
touching = fixed.copy()
for j,z in ((11,-.01),(12,.01)):
    touching[j] = f"0 0 0 0 0 0 0 0 {z} 1 0 {z} 0 1 {z}"
# The numerical stopping tolerance must not enlarge a thin layer.
for initial in (0, .000002, .000025):
    text = "\n".join(touching).replace(".01 0 0 0 0", f"{initial} 0 0 0 0")
    separated = solve(text+"\n")
    for vertex in separated[15:18]:
        spacing = vertex[2]-separated[12][2]
        if initial:
            assert abs(spacing-initial) < 1e-6
        else:
            assert 0 < spacing < .000101

# A ray through an open sheet must not classify the half-space as interior.
sheet = fine.replace("4 2 2 0", "4 2 2 1").rsplit("0 0 0\n",1)[0]
sheet += "SHELL 1 1 -1 -1 1 1 -1 1 0 1 0 0 0 0 0 0 1\n"
sheet += "0 0 0 0 0 0 0 0 0 1\n"
assert solve(sheet) == result

# The shared world's STATE columns and the animated input cursor survive restart.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = root/"scene"
    src.write_text(scene)
    def run(name, tick, threads, folder, valid=True):
        dst = root/name
        rc = subprocess.run([sys.argv[1], src, dst, root/folder, str(tick), str(threads)]).returncode
        assert (rc == 0) == valid
        if valid:
            return dst.read_bytes()
    uninterrupted = run("all",8,1,"one")
    first = run("partial",4,8,"many")
    assert first == uninterrupted[:len(first)]
    (root/"partial").write_bytes(first+b"interrupted")
    assert run("partial",8,2,"many") == uninterrupted
    (root/"partial").write_bytes(bytes(len(uninterrupted)))
    run("partial",8,2,"many",False)
    assert (root/"one/checkpoint.json").read_bytes() == (root/"many/checkpoint.json").read_bytes()
    src.write_text(scene.replace(".18 ", ".19 "))
    run("bad",8,1,"many",False)

# The interiors of two perpendicular edges meet halfway through a step.
# All six vertices and both endpoints of the sweep miss the opposing face.
strip = """-.5 0 .05 0 0 -72 0
.5 0 .05 0 0 -72 0
.5 .02 .05 0 0 -72 0
"""
rail = """.123 -.5 0 0 0 0 1
.123 .5 0 0 0 0 1
.13 .5 0 0 0 0 1
"""
targets = ".123 -.5 0 .123 .5 0 .13 .5 0\n"
pair = "0 2 6 2 2 0 720\n3 .18 .00008 .08 .45 .006\n3 .065 .00015 .3 .22 .004\n"
pair += strip + rail + "0 1 2\n3 4 5\n0 0 0 0 0 0\n" + targets
assert min(z for _,_,z in solve(pair)[6:9]) > .009
fold = "6 2 2 0 720 .18 .00008 .08 .45 .006\n" + strip + rail
fold += "0 1 2\n3 4 5\n0 0 0\n" + targets
assert min(z for _,_,z in solve(fold)[6:9]) > .011

# An uneven tree must still find the same interior edge hit across subtrees.
# Put unrelated faces on either side of the pair in rest space.
isolated = solve(fold)[6:9]
for count in (1, 63, 129):
    n = 6 + 3*count
    text = f"{n} {2+count} 2 0 720 .18 .00008 .08 .45 .006\n" + strip + rail
    for i in range(count):
        x = (i+2)*(-1 if i%2 else 1)
        text += f"{x} 0 0 0 0 0 0\n{x} 1 0 0 0 0 0\n{x} 0 1 0 0 0 0\n"
    text += "".join(f"{i} {i+1} {i+2}\n" for i in range(0,n,3))
    assert solve(text + "0 0 0\n" + targets)[n:n+3] == isolated

# The decoys' boxes overlap the moving strip, but their edges miss it.
# Keep the only true through-hit beyond the first 4096-node traversal.
count = 4094
n = 6 + 3*count
decoy = "-1 -1 0 0 0 0 1\n-1 .1 0 0 0 0 1\n-.4 -1 0 0 0 0 1\n"
late = f"{n} {count+2} 2 0 720 .18 .00008 .08 .45 .006\n" + strip + rail
late += decoy*count
late += "".join(f"{i} {i+1} {i+2}\n" for i in range(0,n,3))
late += "0 0 0\n" + targets + "-1 -1 0 -1 .1 0 -.4 -1 0\n"*count
assert solve(late)[n:n+3] == isolated

# A second traversal overflow on a later substep must also have no
# effect on time sampling, even if travel exceeds the shell.
def falling_strip(count):
    n = 3 + 3*count
    text = f"{n} {1+count} 2 0 360 .18 .00008 .08 .45 .00003\n"
    text += strip.replace(".05 0 0 -72", "0 0 0 0") + decoy*count
    text += "".join(f"{i} {i+1} {i+2}\n" for i in range(0,n,3))
    text += "0 0 0\n" + "-1 -1 0 -1 .1 0 -.4 -1 0\n"*count
    return solve(text)[n:n+3]

assert falling_strip(2048) == falling_strip(0)

wall = "3 1 2 1 720 .18 .00008 .08 .45 .006\n" + strip + "0 1 2\n"
for shape in ("BOX .004 .5 .0005 .127 0 0", "SHELL 1 .123 -.5 0 .123 .5 0 .13 .5 0 0 0 0"):
    scene = wall + shape + " 0 0 0 1\n0 0 0 " + " ".join(shape.split()[-3:]) + " 0 0 0 1\n"
    assert min(z for _,_,z in solve(scene)[3:]) > .005

# The swept bounds must cover travel many times the triangle size.
fast = """3 1 2 1 720 .18 .00008 .08 .45 .006
0 0 .1 0 0 -144 0
.02 0 .1 0 0 -144 0
0 .02 .1 0 0 -144 0
0 1 2
BOX .5 .5 .0005 0 0 0 0 0 0 1
0 0 0 0 0 0 0 0 0 1
"""
assert min(z for _,_,z in solve(fast)[3:]) > .006

# A curved obstacle and a mesh subtree whose only nearby triangle is last.
rail = ".123 -.5 0 .123 .5 0 .13 .5 0 "
remote = "1 0 0 1 1 0 1 0 1 "
for shape in ("SPHERE .004 .127 0 0", "SHELL 17 "+remote*16+rail+"0 0 0"):
    hit = wall + shape + " 0 0 0 1\n0 0 0 " + " ".join(shape.split()[-3:]) + " 0 0 0 1\n"
    assert min(z for _,_,z in solve(hit)[3:]) > .005

# A distant sheet with a larger shell must leave the first patch bit-identical.
wide = fast.replace("3 1 2 1 720 .18", "0 2 6 2 2 1 720\n3 .18")
wide = wide.replace(".45 .006\n", ".45 .006\n3 .42 .00003 .012 .55 .008\n")
wide = wide.replace("0 1 2\n", """8 0 1 0 0 0 0
9 0 1 0 0 0 0
8 1 1 0 0 0 0
0 1 2
3 4 5
""").replace("0 0 0 0 0 0 0 0 0 1\n", "0 0 0 0 0 0 0 0 0 0 0 0 1\n")
assert solve(fast)[3:] == solve(wide)[6:9]

# Rotate the mesh, pins and wind together around gravity. This exercises
# negative coordinates and both halves of the coordinate transform.
def twin(rotated):
    def turn(x,y,z):
        return (-y,x,z) if rotated else (x,y,z)
    def emit(*args):
        return " ".join(map(str,args))+"\n"
    text = "4 2 4 0 24 .18 .00008 .08 .45 .006\n"
    for x,y in [(0,0),(.2,0),(0,.2),(.2,.2)]:
        text += emit(*turn(x,y,.15),0,0,0,int(x==0))
    text += "0 1 2\n1 3 2\n"
    for k in range(1,4):
        text += emit(*turn(1,2,3),*turn(.01*k,0,.15),*turn(.01*k,.2,.15))
    return solve(text)

for (x,y,z),p in zip(twin(False),twin(True)):
    assert math.dist((-y,x,z),p) < 1e-4

# A long rotating shell must transfer local motion near the pivot, not the
# velocity at the triangle centroid, which would launch the patch on tick 2.
pivot = """3 1 3 1 720 .18 .00008 .08 .45 .006
.003 -.19 .0009 0 0 -1 0
.004 -.19 .0009 0 0 -1 0
.003 -.189 .0009 0 0 -1 0
0 1 2
SHELL 1 -.02 -.2 0 .3 -.2 0 .3 .2 0 0 0 0 0 0 0 1
"""
pivot += f"0 0 0 0 0 0 0 {math.sin(-.015)} 0 {math.cos(.015)}\n"*2
track = solve(pivot)
assert all(.005 < z < .008 for x,y,z in track[3:])

# A coincident stack has no initial side. Keep the full multi-round
# walk and replay check on a stack separated by positive clearances
# entirely within the 12 mm self shell.
duplicates = 3100
stack_header = f"{3*duplicates} {duplicates} 2 0 720 .18 .00008 .08 .45 .006\n"


def stack_input(gap):
    rows = "".join(f"{x} {y} {i*gap} 0 0 0 0\n" for i in range(duplicates)
                   for x,y in ((0,0),(1,0),(0,1)))
    faces = "".join(f"{i} {i+1} {i+2}\n" for i in range(0,3*duplicates,3))
    return stack_header + rows + faces + "0 0 0\n"


solve(stack_input(0), False)
dense = stack_input(1e-6)
result = solve(dense)
assert len(result) == 6*duplicates and result == solve(dense)

patch = pressure_patch
points = solve(patch)
for start, end in zip(points[:3], points[3:]):
    assert abs(end[0]-start[0]-2/720**2) < 1e-7
    assert abs(end[2]-4/720**2) < 1e-8
# A step change of 20% would launch the patch in its first millisecond.
# Check both the start of the ramp and convergence to the actual rest length.
contract = patch.replace("0 1 1 1\n", "0 .8 1 1\n")
assert .999 < math.dist(*solve(contract)[3:5]) < 1
contract = contract.replace("2 0 720 1", "31 0 30 5") + "0 0 0 2 0 0\n"*29
shrunk = solve(contract)
assert abs(math.dist(*shrunk[-3:-1]) - .8) < .001
solve(patch.replace("0 1 1 1\n","0 -1 1 1\n"), False)

# A point force at the origin accelerates the other two corners radially.
radial = patch.replace("1 3 0 0 1", "1 3 0 1 1")
radial += "FORCE POINT SPHERE 0 0 0 0  0 0 0  0 0 1  0 -1 0  0 -1 0  1 1 10 0 0 0 0\n"
# A motionless, zero-strength analytic field routes the same patch through
# the device kernel. Compare the multirate result to the CPU kernel.
free = patch.replace("2 0 720 1", "2 0 30 5")
neutral = radial.replace("2 0 720 1", "2 0 30 5").replace("1 1 10 0 0 0 0", "1 1 0 0 0 0 0")
for cpu, gpu in zip(solve(free), solve(neutral)):
    assert math.dist(cpu, gpu) < 1e-5
moved = solve(radial)
assert moved[4][0] > points[4][0] and moved[5][1] > points[5][1]

# Moving the point force with its receivers preserves the radial load.
# The field evaluator needs world positions even though integration is local.
translated = radial.splitlines()
translated.insert(1, "O 2 0 0")
for i in (3, 4, 5):
    x, rest = translated[i].split(" ", 1)
    translated[i] = f"{int(x) + 8} {rest}"
translated[-1] = translated[-1].replace("  0 0 0  ", "  10 0 0  ")
for (x, y, z), expected in zip(solve("\n".join(translated) + "\n"), moved):
    assert math.dist((x - 8, y, z), expected) < 1e-6

# Isotropic air resistance also damps in-plane motion. The backward Euler
# factor for a unit substep times the drag rate is one half.
damped = solve(patch.replace("8 0 0 0 0 0 0\n", "8 0 0 0 0 0 720\n"))
assert abs(damped[3][0] - points[3][0]/2) < 1e-7
assert abs(damped[3][2] - points[3][2]/2) < 1e-9

# Zero incident pressure cannot act as a second air damper. A moving
# sheet without viscosity retains exactly its normal speed.
coast = patch.replace("0 8 0 0 0 0 0 0", "0 0 0 0 0 0 0 0")
coast = coast.replace("0 0 0 0 0 1 1 1\n", "0 0 10 0 0 1 1 1\n")
assert all(abs(z - 10/720) < 1e-7 for _, _, z in solve(coast)[3:])


# The symmetric, area-lumped octahedron has equal point masses on
# both clocks. Exercise the same chamber on the actual device.
for density in (0, -.1, .1):
    cpu = solve(membrane(density=density, gravity=-1, frames=12, quality=24))
    gpu = solve(membrane(density=density, gravity=-1, frames=12, quality=0))
    assert max(math.dist(p,q) for p,q in zip(cpu,gpu)) < 1e-4
    assert solve(membrane(density=density, gravity=-1, frames=12, quality=0)) == gpu

assert max(math.dist(p,q) for p,q in zip(water,fall(1000, 0))) < .002

# At a closed fold the incident area vectors cancel, but the two
# pressure reactions add. The shared corners carry two half-triangles
# at equal vertex mass. Reversing winding must not reverse the load.
folded = """0 0 1 4 0 0 2 2 0 720 1
4 2 1e8 1e8 .5 .01 0 0 1 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 1 1
1 0 0 0 0 0 0 0 1 1 1
0 1 0 0 0 0 0 0 1 1 1
0 1 0 0 0 0 0 0 1 1 1
0 1 2
1 0 3
0 0 10 0 0 0
"""
for i, (_, _, z) in enumerate(solve(folded)[4:]):
    assert abs(z - (2 if i < 2 else 1) * 61 / (3 * 720**2)) < 1e-8

# Uniform translation with the incident flow removes all relative load.
advected = folded.replace("0 0 0 0 0 1 1 1\n", "0 0 10 0 0 1 1 1\n")
assert all(abs(z - 10/720) < 1e-7 for _, _, z in solve(advected)[4:])
# A fractional velocity coefficient leaves 5 m/s relative speed.
partial = advected.replace(".01 0 0 1 ", ".01 0 0 .5 ")
assert abs(solve(partial)[4][2] - 10/720 - 2*.61*25/(3*720**2)) < 1e-8
# Turning off Wind must also turn off its velocity-dependent load.
calm = advected.replace("2 2 0 720", "2 3 0 720") + "0 0 0 0 0 0\n"
assert all(abs(z - 20/720) < 1e-7 for _, _, z in solve(calm)[8:])

# A small normal kick on a flat hinge has a first-order restoring
# moment. A chord spring cannot resist it to first order. The hinge
# must conserve momentum while giving both shared endpoints a reaction.
def kick(bend, velocity="0 0 .072"):
    data = f"""0 0 1 4 0 0 2 2 0 720 1
4 1 .00008 {bend} .5 .006 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 1 1
1 0 0 0 0 0 0 0 1 1 1
.5 1 0 {velocity} 0 0 1 1 1
.5 -1 0 0 0 0 0 0 1 1 1
0 1 2
1 0 3
0 0 0 0 0 0
"""
    return solve(data)[-4:]


assert kick(1, "0 .72 0") == kick(1e-6, "0 .72 0")
soft, stiff = ([z for _, _, z in kick(bend)] for bend in (1, 1e-6))
assert soft[2] > .000099 and stiff[2] < .00008
assert min(stiff[:2]) > .00002 and stiff[3] < -.00002
assert abs(sum(stiff) - .0001) < 1e-9

# A shallow pair closes in one step. Cancelling face normals at
# the closed fold must not erase the restoring force.
closed = """0 0 1 4 0 0 2 2 0 1024 1
4 1 .00008 .000001 .5 .006 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 1 1 1
1 0 0 0 0 0 0 0 1 1 1
.25 .015625 0 0 -32 0 0 0 1 1 1
.75 -.015625 0 0 0 0 0 0 1 1 1
0 1 2
1 0 3
0 0 0 0 0 0
"""
assert solve(closed)[-4][1] < -1e-4
assert solve(closed.replace("-32 0", "-24 0"))[-4][1] < -1e-4
