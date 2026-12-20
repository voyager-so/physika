"""Small authored solver fixtures. Reuse the installed adapter's intent and take codecs."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from physika import _addon as addon

intent = import_module(".intent_v2", addon.__package__)
codec = import_module(".physika_vsim", addon.__package__)
schema = import_module(".schema", addon.__package__)
fields = import_module(".fields", addon.__package__)


@dataclass(frozen=True)
class World:
    gravity: tuple
    fps: int
    steps: int
    iterations: int
    scale: float
    first: int
    last: int
    fps_base: float = 1


@dataclass(frozen=True)
class Piece:
    name: str
    active: bool
    mode: int
    kind: str
    settings: str
    pose: str
    geometry: str = ""
    moments: tuple = None


@dataclass(frozen=True)
class Link:
    name: str
    kind: str
    a: str
    b: str
    enabled: int
    nocoll: int
    breaking: int
    threshold: float
    pose: str
    axes: str = ""
    area: float = 0.


@dataclass(frozen=True)
class Child:
    parent: str
    kind: str
    margin: float
    pose: str
    geometry: str


@dataclass(frozen=True)
class Field:
    index: int
    kind: str
    shape: int = 0
    weight: float = 1
    strength: float = 1
    noise: float = 0
    seed: int = 0
    owner: str = None


def smoke(voxel, amount=1, turbulence=.68, *targets):
    return dict(kind="smoke", material="concrete_dust", voxel=voxel, amount=amount,
                turbulence=turbulence, targets=targets)


def debris_record(amount, *targets, material="concrete"):
    return dict(kind="debris", material=material, amount=amount, targets=targets)


def values(numbers):
    return tuple(map(float, numbers.split()))


def joint_settings(kind, enabled, nocoll, breaking, threshold, axes):
    force = float(np.float32(threshold)) * 240 if breaking else float("inf")
    limits = [(0, -1, 0, 0)] * 6
    motors = [(0, 0)] * 3
    if kind == "MOTOR":
        motors = np.array(values(axes)).reshape(2, 3).T
    elif axes:
        limits = np.array(values(axes)).reshape(6, 4)
    return force, enabled, nocoll, *limits, *motors


def write(path, world, *rows):
    pieces = {r.name: r for r in rows if isinstance(r, Piece)}
    links = {r.name: r for r in rows if isinstance(r, Link)}
    records = []
    emitter_counts = defaultdict(int)
    groups = defaultdict(list)
    for r in rows:
        if isinstance(r, dict):
            params = schema.expand(r["kind"], r["material"], {})
            records.append(dict(params, **r, name=str(emitter_counts[r["kind"]])))
            emitter_counts[r["kind"]] += 1
            records[-1]["targets"] = list(r["targets"] or pieces)
        elif isinstance(r, tuple):
            groups[r[0]].append(r[1:])

    # The fixtures have no Blender objects. Supply stable source keys directly.
    entries = {}
    for group, column, stream in ((pieces, "piece", 3), (links, "link", 1)):
        for i, name in enumerate(group):
            assert name not in entries, name
            obj = dict(key=name, name=name, id=str((2 << 48) + len(entries)), parent="0", piece="0", link="0")
            obj[column] = str((stream << 48) + i)
            entries[name] = obj
    render = SimpleNamespace(fps=world.fps, fps_base=world.fps_base)
    objects = list(entries.values())
    registry = codec.Encoded(objects)
    with patch.object(intent.identity, "allocate", return_value=(objects, list(pieces), entries, registry)):
        class Scene(dict):
            pass
        scene = Scene()
        scene.render = render
        w = intent.Writer(scene, [], [], [], records, world.first, world.last)

    gravity, scale, stepping = world.gravity, world.scale, (world.steps, world.iterations)
    changes = {f: (g, s) for f, g, s in groups["gravity"]}
    steps = {f: (n, it) for f, n, it in groups["steps"]}
    for frame in sorted({world.first, *changes, *steps}):
        gravity, scale = changes.get(frame, (gravity, scale))
        stepping = steps.get(frame, stepping)
        w.world(frame, gravity, float(np.float32(scale)), stepping)

    @lru_cache(None)
    def shape(kind, geometry, moments=None):
        params = dict(data=values(geometry))
        if moments is not None:
            params["mean_square"] = moments
        return w.shape(kind, params)

    children = defaultdict(list)
    for r in rows:
        if isinstance(r, Child):
            xf = values(r.pose)
            children[r.parent].append(dict(shape=shape(r.kind, r.geometry), margin=r.margin,
                                           P=xf[:3], orient=xf[3:7], scale=xf[7:]))
    tracks = dict(groups["pose"])
    followers = {key: (parent, offsets) for key, parent, offsets in groups["follow"]}
    materials = dict(groups["chip"])
    locks = dict(groups["locks"])
    recorded = []
    for i, (key, piece) in enumerate(pieces.items()):
        if piece.active and piece.mode != 1:
            recorded.append(i)
        settings = values(piece.settings)
        mass, friction, restitution, linear, angular, sleep, asleep, margin, width, mask, v, spin = settings
        # The text fixture stores every setting as a float. Match the integer
        # RNA fields before packing the typed pieces row.
        sleep, asleep, margin, mask = map(int, (sleep, asleep, margin, mask))
        rb = SimpleNamespace(type="ACTIVE" if piece.active else "PASSIVE", kinematic=piece.mode == 1,
                             use_deactivation=sleep, use_start_deactivated=asleep, use_margin=margin,
                             collision_margin=width, deactivate_linear_velocity=v, deactivate_angular_velocity=spin)
        parent, relative = followers.get(key, (None, None))
        dynamic = piece.active and not piece.mode
        if key in tracks:
            poses = np.array(values(tracks[key])).reshape(w.last + 1, -1)
            offsets = np.array(values(relative)).reshape(-1, 10) if relative else None
            dynamic = piece.active and piece.mode == 2 and bool((poses[:, 10] == 0).any())
            w.poses[w.piece(key)] = poses, offsets
        asset = (w.shape("COMPOUND", {}, children[key]) if piece.kind == "COMPOUND"
                 else shape(piece.kind, piece.geometry, piece.moments))
        obj = Object(key)
        w.body(obj, i, rb, piece.mode, dynamic, values(piece.pose), asset, mask, locks.get(key, 0),
               settings[:5], parent)
        if key in materials:
            w.tables["pieces"]["material"][i] = schema.PLAYBACK.index(materials[key])
    for i, (key, link) in enumerate(links.items()):
        settings = joint_settings(link.kind, link.enabled, link.nocoll, link.breaking, link.threshold, link.axes)
        w.joint(key, i, link.kind, link.a, link.b, values(link.pose), settings, link.area)
    for frame, key, enabled, nocoll, breaking, threshold, *axes in groups["joint"]:
        settings = joint_settings(links[key].kind, enabled, nocoll, breaking, threshold, *axes or [""])
        w.sample(frame, "joint", w.link(key), *settings)
    for frame, key, *material in groups["material"]:
        w.sample(frame, "material", w.piece(key), *material)
    for frame, key, *scale in groups["resize"]:
        w.sample(frame, "resize", w.piece(key), scale)
    for frame, key, geometry in groups["deform"]:
        w.sample(frame, "deform", w.piece(key), np.frombuffer(bytes.fromhex(shape("MESH", geometry)), "<u4"))
    for r in rows:
        if isinstance(r, Field):
            w.sample(world.first + 1, "field", r.index, w.piece(r.owner) if r.owner else 0,
                     fields.KINDS.index(r.kind), r.shape, 0, 0, 0, 0, 0, r.seed + 1,
                     (0, 0, 0), (0, 0, 1), (0, -1, 0), (0, -1, 0), (0,)*4,
                     24, r.weight, r.strength, 0, 0, 0, r.noise)

    def pose_sample(poses, k, offsets):
        xf = poses[k]
        rel = offsets[k] if offsets is not None else (0, 0, 0, 0, 0, 0, 1, 1, 1, 1)
        return xf[:3], xf[3:7], xf[7:10], xf[10] if len(xf) == 11 else 1, rel[:3], rel[3:7], rel[7:]
    w.write(path, pose_sample)
    return recorded


class Object(str):
    def get(self, key, default):
        return default


def motion(path, recorded):
    take = codec.Reader(path)
    def rows(k, name, n):
        return np.frombuffer(take.column(k, "pieces", name), "<f4").reshape(-1, n)[recorded]
    return np.stack([np.column_stack((rows(k, "P", 3), rows(k, "orient", 4))) for k in take.ticks()])


def chips(path):
    take = codec.Reader(path)
    samples = []
    ticks = list(take.ticks())
    for k in ticks:
        def get(name, dtype="<f4", width=3):
            return np.frombuffer(take.column(k, "debris", name), dtype).reshape(-1, width)
        samples.append(np.column_stack((get("P"), get("rigid.euler"), get("scale"),
                                        get("rigid.first", "<i8", 1)+1, np.minimum(get("rigid.last", "<i8", 1), ticks[-1])+1,
                                        get("material", "<u4", 1))))
    return np.concatenate(samples).astype("<f4")


def tile_frames(path, frames):
    take = codec.Reader(path)
    dtype = [("origin", "<i4", 3), ("values", "<f4", (8, 8, 8))]
    count = 0
    for k in take.ticks():
        for grid in take.manifest["grids"]:
            keys = np.frombuffer(take.field(k, grid, "keys"), "<i4").reshape(-1, 3)
            tiles = np.empty(len(keys), dtype=dtype)
            tiles["origin"] = keys
            density = np.frombuffer(take.field(k, grid, "density"), "<f4")
            tiles["values"] = density.reshape(-1, 8, 8, 8).transpose(0, 3, 2, 1)
            yield tiles
            count += 1
    assert count == frames
