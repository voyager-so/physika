"""Build test scenes as plain Blender rigid body .blend files.

blender -b --factory-startup --python make_scenes.py -- OUTDIR [SCENE ...]

Each scene is what a user would build by hand or with Cell Fracture: one object per body, Blender's default
rigid body world (10 substeps, 10 iterations at 24 fps), default deactivation (off), default friction (0.5).
Glued scenes use breakable FIXED constraints between face neighbours, the way Cell Fracture + "Connect" does.
"""
import math
import os
import random
import sys
import time

import bpy
import bmesh
from mathutils import Matrix, Vector

FPS = 24
FRAMES = 6 * FPS


def reset(frames):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, frames
    bpy.ops.rigidbody.world_add()
    w = sc.rigidbody_world
    w.collection = bpy.data.collections.new("RigidBodyWorld")
    w.point_cache.frame_start, w.point_cache.frame_end = 1, frames
    coll = bpy.data.collections.new("sim")
    sc.collection.children.link(coll)
    return coll


_mesh_cache = {}


def mesh(key, build):
    if key not in _mesh_cache:
        me = bpy.data.meshes.new(key[0])
        bm = bmesh.new()
        build(bm)
        bm.to_mesh(me)
        bm.free()
        _mesh_cache[key] = me
    return _mesh_cache[key]


def box_mesh(sx, sy, sz):
    def build(bm):
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((sx, sy, sz, 1)))
    return mesh(("box", sx, sy, sz), build)


def sphere_mesh(r):
    def build(bm):
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=r)
    return mesh(("sphere", r), build)


def rock_mesh(seed, r):
    def build(bm):
        rnd = random.Random(seed)
        for _ in range(32):
            v = Vector((rnd.gauss(0, 1), rnd.gauss(0, 1), rnd.gauss(0, 1))).normalized()
            v *= r * rnd.uniform(0.75, 1.0)
            v.z *= 0.7
            bm.verts.new(v)
        bmesh.ops.convex_hull(bm, input=bm.verts[:])
        # recentre on the vertex mean so the origin sits inside the hull
        c = sum((v.co for v in bm.verts), Vector()) / len(bm.verts)
        bmesh.ops.translate(bm, vec=-c, verts=bm.verts[:])
    return mesh(("rock", seed, r), build)


def obj(coll, name, mesh, loc, rot=(0, 0, 0)):
    ob = bpy.data.objects.new(name, mesh)
    ob.location = loc
    ob.rotation_euler = rot
    coll.objects.link(ob)
    return ob


def add_rigid(objs, kind, shape, mass=None):
    """The same operator a user's 'Add Active/Passive' click runs, then per-object settings."""
    if not objs:
        return
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.rigidbody.objects_add(type=kind)
    for o in objs:
        rb = o.rigid_body
        rb.collision_shape = shape
        if mass is not None:
            rb.mass = mass


def animate_kinematic(ob, keys):
    """keys: [(frame, location)]; passive + Animated, linear keys."""
    ob.rigid_body.kinematic = True
    for f, loc in keys:
        ob.location = loc
        ob.keyframe_insert("location", frame=f)
    if ob.animation_data and ob.animation_data.action:
        from bpy_extras.anim_utils import action_get_channelbag_for_slot
        bag = action_get_channelbag_for_slot(ob.animation_data.action, ob.animation_data.action_slot)
        for fc in bag.fcurves:
            for k in fc.keyframe_points:
                k.interpolation = "LINEAR"


def ground(coll, size=200.0):
    g = obj(coll, "ground", box_mesh(size, size, 1.0), (0, 0, -0.5))
    add_rigid([g], "PASSIVE", "BOX")
    return g


def add_constraints(pairs, kind, threshold, pivots, axes=None):
    """One empty per constraint, as Blender's own 'Connect' operator makes."""
    sc = bpy.context.scene
    coll = bpy.data.collections.new("constraints")
    sc.collection.children.link(coll)
    rbc_coll = bpy.data.collections.new("RigidBodyConstraints")
    sc.rigidbody_world.constraints = rbc_coll
    # rigid_body_constraint only exists through the operator, which is slow per call (it grows with scene size:
    # 2,700 calls took about a minute), so make one template and copy it; Object.copy() keeps the constraint.
    tmpl = bpy.data.objects.new("c_template", None)
    coll.objects.link(tmpl)
    bpy.context.view_layer.objects.active = tmpl
    bpy.ops.rigidbody.constraint_add(type=kind)
    rbc_coll.objects.unlink(tmpl)
    coll.objects.unlink(tmpl)
    for i, ((a, b), p) in enumerate(zip(pairs, pivots)):
        e = tmpl.copy()
        e.name = f"c{i:06d}"
        e.location = p
        if axes is not None:
            e.rotation_euler = axes[i]
        coll.objects.link(e)
        rbc_coll.objects.link(e)
        c = e.rigid_body_constraint
        c.object1, c.object2 = a, b
        if threshold is not None:
            c.use_breaking = True
            c.breaking_threshold = threshold
    bpy.data.objects.remove(tmpl, do_unlink=True)


# ---------------------------------------------------------------- scenes

def dominoes(coll, n):
    ground(coll)
    per_row = 50
    rows = n // per_row
    w, d, h, gap = 0.1, 0.02, 0.2, 0.1
    side = math.ceil(math.sqrt(rows))
    me = box_mesh(w, d, h)
    obs = []
    for r in range(rows):
        x0 = (r % side) * 0.4 - side * 0.2
        y0 = (r // side) * (per_row * gap + 0.5) - side * (per_row * gap + 0.5) / 2
        for k in range(per_row):
            tilt = math.radians(20) if k == 0 else 0.0
            obs.append(obj(coll, f"d{r:04d}_{k:02d}", me, (x0, y0 + k * gap, h / 2 + (0.01 if k == 0 else 0)), (tilt, 0, 0)))
    add_rigid(obs, "ACTIVE", "BOX", mass=0.05)


def pile(coll, n):
    ground(coll)
    rnd = random.Random(7)
    side = math.ceil(n ** (1 / 3) * 1.6)
    layers = math.ceil(n / (side * side))
    sp = 0.5
    half = side * sp / 2
    # bin walls
    walls = []
    for i, (loc, size) in enumerate([((half + 0.25, 0, 3), (0.5, side * sp + 1, 6)), ((-half - 0.25, 0, 3), (0.5, side * sp + 1, 6)),
                                       ((0, half + 0.25, 3), (side * sp + 1, 0.5, 6)), ((0, -half - 0.25, 3), (side * sp + 1, 0.5, 6))]):
        walls.append(obj(coll, f"wall{i}", box_mesh(*size), loc))
    add_rigid(walls, "PASSIVE", "BOX")
    boxes, spheres, rocks = [], [], []
    i = 0
    for L in range(layers):
        for a in range(side):
            for b in range(side):
                if i >= n:
                    break
                loc = (-half + (a + 0.5) * sp + rnd.uniform(-0.03, 0.03), -half + (b + 0.5) * sp + rnd.uniform(-0.03, 0.03), 1.0 + L * sp)
                rot = (rnd.uniform(0, 6.28), rnd.uniform(0, 6.28), rnd.uniform(0, 6.28))
                kind = i % 3
                if kind == 0:
                    boxes.append(obj(coll, f"p{i:05d}", box_mesh(0.3, 0.2, 0.15), loc, rot))
                elif kind == 1:
                    spheres.append(obj(coll, f"p{i:05d}", sphere_mesh(0.12), loc, rot))
                else:
                    rocks.append(obj(coll, f"p{i:05d}", rock_mesh(i % 16, 0.17), loc, rot))
                i += 1
    add_rigid(boxes, "ACTIVE", "BOX")
    add_rigid(spheres, "ACTIVE", "SPHERE")
    add_rigid(rocks, "ACTIVE", "CONVEX_HULL")


def wall(coll, n):
    ground(coll)
    bw, bd, bh = 0.4, 0.2, 0.2
    cols = 50
    rows = n // cols
    me = box_mesh(bw, bd, bh)
    half = box_mesh(bw / 2, bd, bh)
    obs = []
    for r in range(rows):
        off = (bw / 2) if r % 2 else 0.0
        for c in range(cols):
            x = -cols * bw / 2 + c * bw + bw / 2 + off
            m = me
            if r % 2 and c == cols - 1:
                m, x = half, x - bw / 4
            obs.append(obj(coll, f"w{r:03d}_{c:02d}", m, (x, 0, bh / 2 + r * bh)))
    add_rigid(obs, "ACTIVE", "BOX", mass=2.0)
    ball = obj(coll, "ball", sphere_mesh(1.0), (0, -6, 2.0))
    add_rigid([ball], "PASSIVE", "SPHERE")
    animate_kinematic(ball, [(24, (0, -6, 2.0)), (24 + 48, (0, 6, 2.0))])


def jenga(coll, n):
    ground(coll)
    L, W, H = 0.075 * 3, 0.075, 0.045
    per_tower = 54
    towers = n // per_tower
    side = math.ceil(math.sqrt(towers))
    mx, my = box_mesh(L, W, H), box_mesh(W, L, H)
    obs = []
    for t in range(towers):
        cx, cy = (t % side) * 0.6, (t // side) * 0.6
        for layer in range(per_tower // 3):
            for k in range(3):
                z = H / 2 + layer * H
                if layer % 2 == 0:
                    obs.append(obj(coll, f"j{t:03d}_{layer:02d}_{k}", mx, (cx, cy + (k - 1) * W, z)))
                else:
                    obs.append(obj(coll, f"j{t:03d}_{layer:02d}_{k}", my, (cx + (k - 1) * W, cy, z)))
    add_rigid(obs, "ACTIVE", "BOX", mass=0.02)


def glued(coll, n):
    ground(coll)
    k = round(n ** (1 / 3))
    s = 0.5
    me = box_mesh(s, s, s)
    grid = {}
    obs = []
    for i in range(k):
        for j in range(k):
            for h in range(k):
                ob = obj(coll, f"g{i:02d}_{j:02d}_{h:02d}", me, ((i - k / 2 + 0.5) * s, (j - k / 2 + 0.5) * s, (h + 0.5) * s))
                grid[(i, j, h)] = ob
                obs.append(ob)
    # fractured pieces come out of Cell Fracture as convex hulls; ~125 kg concrete-ish blocks
    add_rigid(obs, "ACTIVE", "CONVEX_HULL", mass=125.0)
    pairs, pivots = [], []
    for (i, j, h), a in grid.items():
        for di, dj, dh in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            b = grid.get((i + di, j + dj, h + dh))
            if b is not None:
                pairs.append((a, b))
                pivots.append((a.location + b.location) / 2)
    add_constraints(pairs, "FIXED", 400.0, pivots)
    ball = obj(coll, "ball", sphere_mesh(1.5), (-k * s, 0, k * s * 0.6))
    add_rigid([ball], "PASSIVE", "SPHERE")
    animate_kinematic(ball, [(12, (-k * s / 2 - 4, 0, k * s * 0.6)), (12 + 72, (k * s / 2 + 4, 0, k * s * 0.6))])


def bridge(coll, n):
    ground(coll)
    per = 50
    bridges = n // per
    pw, pl, pt = 0.2, 1.0, 0.05
    me = box_mesh(pw, pl, pt)
    posts, planks, drops = [], [], []
    pairs, pivots, axes = [], [], []
    for b in range(bridges):
        y = b * 2.0
        x0 = -per * pw / 2
        pa = obj(coll, f"postA{b}", box_mesh(0.4, 1.2, 0.4), (x0 - 0.2 - 0.01, y, 3.0))
        pb = obj(coll, f"postB{b}", box_mesh(0.4, 1.2, 0.4), (-x0 + 0.2 + 0.01, y, 3.0))
        posts += [pa, pb]
        prev = pa
        for k in range(per):
            pl_ob = obj(coll, f"plank{b:02d}_{k:02d}", me, (x0 + (k + 0.5) * pw, y, 3.0))
            planks.append(pl_ob)
            pairs.append((prev, pl_ob))
            pivots.append(Vector((x0 + k * pw, y, 3.0)))
            axes.append((math.radians(90), 0, 0))  # constraint Z -> world Y (hinge axis across the bridge)
            prev = pl_ob
        pairs.append((prev, pb))
        pivots.append(Vector((-x0, y, 3.0)))
        axes.append((math.radians(90), 0, 0))
        for d in range(10):
            drops.append(obj(coll, f"drop{b:02d}_{d}", box_mesh(0.3, 0.3, 0.3), (x0 + (d + 0.5) * per * pw / 10, y, 5.0 + d * 0.3)))
    add_rigid(posts, "PASSIVE", "BOX")
    add_rigid(planks, "ACTIVE", "BOX", mass=2.0)
    add_rigid(drops, "ACTIVE", "BOX", mass=10.0)
    add_constraints(pairs, "HINGE", None, pivots, axes)


SCENES = {
    "dominoes-1k": (dominoes, 1000), "dominoes-10k": (dominoes, 10000),
    "pile-1k": (pile, 1000), "pile-5k": (pile, 5000), "pile-10k": (pile, 10000),
    "wall-2k": (wall, 2000), "jenga-3k": (jenga, 3024),
    "glued-1k": (glued, 1000), "glued-5k": (glued, 4913),
    "bridge-500": (bridge, 500),
}

if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    OUT = argv[0]
    ONLY = set(argv[1:])
    os.makedirs(OUT, exist_ok=True)
    for name, (fn, n) in SCENES.items():
        if ONLY and name not in ONLY:
            continue
        t0 = time.monotonic()
        _mesh_cache.clear()
        fn(reset(FRAMES), n)
        path = os.path.join(OUT, name + ".blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=False)
        nb = len(bpy.context.scene.rigidbody_world.collection.objects)
        nc = len(bpy.context.scene.rigidbody_world.constraints.objects) if bpy.context.scene.rigidbody_world.constraints else 0
        print(f"MADE {name} bodies={nb} constraints={nc} frames={FRAMES} in {time.monotonic() - t0:.1f}s", flush=True)
