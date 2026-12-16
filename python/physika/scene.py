# SPDX-License-Identifier: MIT OR Apache-2.0
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile
import json
import math
import struct
import subprocess

import numpy as np
import physika_cli

from . import cut, identity, intent_v2, schema
from .schema import public, Error
from .take import Take


@contextmanager
def executable():
    with TemporaryDirectory() as tmp, ZipFile(physika_cli.HERE / "extension.zip") as archive:
        (member,) = [n for n in archive.namelist() if Path(n).stem == "physika_engine"]
        path = Path(archive.extract(member, tmp))
        path.chmod(0o700)
        yield path


def solve(source, output, threads, checkpoint_every, resume=None):
    with executable() as engine:
        args = [engine, source, output]
        for option, value in (
            ("--threads", threads),
            ("--checkpoint-every", checkpoint_every),
            ("--resume", resume),
        ):
            if value is not None:
                args.extend([option, str(value)])
        result = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode:
            message = result.stderr.strip()
            terminal = message.splitlines()[-1] if message else ""
            if terminal.startswith("ERROR {"):
                detail = json.loads(terminal[6:])
                error = Error(detail["module"], "engine", detail["message"], detail["fix"])
                error.report, error.code = detail, detail["code"]
                raise error
            raise ValueError(message or f"Engine exit {result.returncode}")
    return Take(output)


@dataclass(frozen=True)
class Material:
    friction: float = 0.5
    restitution: float = 0
    linear_damping: float = 0.04
    angular_damping: float = 0.1


def vector(value, n=3):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {n} finite coordinates")
    return a


def rotation(value):
    q = vector(value, 4)
    if not math.isclose(np.linalg.norm(q), 1, abs_tol=1e-5):
        raise ValueError("Expected unit quaternion (x,y,z,w)")
    return q / np.linalg.norm(q)


def rotate(q, p):
    v = q[:3]
    return p + 2 * np.cross(v, np.cross(v, p) + q[3] * p)


class Item:
    def __init__(self, name):
        self.name = name
        self.props = {}
        self.parent = None

    def get(self, key, default=None):
        return self.props.get(key, default)

    def __getitem__(self, key):
        return self.props[key]


class Writer(intent_v2.Writer):
    @staticmethod
    def allocate(scene, slots, bodies, joints):
        return identity.registry(
            scene, slots, bodies, joints, lambda n: lambda o: o.key, lambda o: o.parent, Item
        )

    @staticmethod
    def impact_geometry(obj):
        return obj.vertices, obj.faces

    @staticmethod
    def local_frame(pieces, identifier, anchor):
        i = identity.row(identifier)
        inv = pieces["orient"][i] * np.array([-1, -1, -1, 1])
        a, b = inv[:3], anchor[3:6]
        return (
            rotate(inv, anchor[:3] - pieces["P"][i]),
            (*(inv[3] * b + anchor[6] * a + np.cross(a, b)), inv[3] * anchor[6] - a @ b),
        )

    def emit(self, o, order):
        params = dict(data=o.data)
        if o.kind == "MESH" and not o.static:
            params["mean_square"] = np.mean(o.vertices**2, axis=0)
        shape = self.shape(o.kind, params)
        # Native prototype layout: points, triangle indices, corner UVs,
        # corner normals, face material slots. No authored attributes yet.
        mesh = self.asset(
            struct.pack("<II", len(o.vertices), len(o.faces))
            + o.vertices.astype("<f4").tobytes()
            + o.faces.astype("<u4").tobytes()
            + bytes(64 * len(o.faces))
        )
        rb = SimpleNamespace(
            type="PASSIVE" if o.static else "ACTIVE",
            kinematic=False,
            use_deactivation=False,
            use_start_deactivated=False,
            use_margin=True,
            collision_margin=o.margin,
            deactivate_linear_velocity=0.4,
            deactivate_angular_velocity=0.5,
        )
        m = o.material
        self.body(
            o,
            order,
            rb,
            0,
            not o.static,
            (*o.position, *o.orient, 1, 1, 1),
            shape,
            1,
            0,
            (o.mass, m.friction, m.restitution, m.linear_damping, m.angular_damping),
            None,
            mesh=mesh,
        )
        i = identity.row(self.piece(o))
        self.pieces["v"][i], self.pieces["w"][i] = o.velocity, o.angular_velocity


class Registry(dict):
    """Persistent identity and clock data for the intent writer."""


class Scene:
    """Independent scene. SI units, Z up, local vertices relative to the body origin."""

    help = staticmethod(schema.help)

    def __init__(self, *, fps=24, gravity=(0, 0, -9.81), substeps=10, iterations=10):
        self._registry = Registry()
        try:
            rate = Fraction(str(fps))
            if rate <= 0:
                raise ValueError
        except (ValueError, ZeroDivisionError):
            raise Error("scene", "fps", "Invalid frame rate.", "Use a positive frame rate.", path="fps") from None
        self._registry.render = SimpleNamespace(fps=rate, fps_base=1)
        self.gravity = vector(gravity).tolist()
        self.stepping = substeps, iterations
        self.bodies, self.joints, self.records = [], [], []
        self._names = {}
        self._items = {}

    def _add(self, name):
        if not isinstance(name, str) or not name.strip() or name in self._items:
            raise ValueError(f"Expected a unique nonempty name, got {name!r}")
        item = self._items[name] = Item(name)
        item.key = f"{len(self._items):032x}"
        return item

    def _body(
        self,
        name,
        vertices,
        triangles,
        kind,
        data,
        *,
        position=(0, 0, 0),
        orient=(0, 0, 0, 1),
        velocity=(0, 0, 0),
        angular_velocity=(0, 0, 0),
        mass=1,
        material=Material(),
        static=False,
        margin=0,
    ):
        p, q = vector(position), rotation(orient)
        v, w = vector(velocity), vector(angular_velocity)
        if static and (v.any() or w.any()):
            raise ValueError("Static colliders cannot have velocity")
        if not 0 < mass <= 1e9 or not isinstance(material, Material):
            raise ValueError("Use positive mass up to 1e9 kg and a Material")
        o = self._add(name)
        o.kind, o.data = kind, data
        o.vertices, o.faces = np.asarray(vertices, float), np.asarray(triangles, int)
        o.dimensions = np.ptp(o.vertices, axis=0).tolist()
        o.position, o.orient, o.velocity, o.angular_velocity = p, q, v, w
        o.static, o.mass, o.material, o.margin = static, mass, material, margin
        self.bodies.append(o)
        return o

    @public("box", "Use positive XYZ dimensions in metres.")
    def box(self, name, size=(1, 1, 1), **kw):
        half = vector(size) / 2
        if min(half) <= 0:
            raise ValueError("Box needs thickness")
        vertices = [(x, y, z) for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
        for i in range(4):
            j = (i + 1) % 4
            faces.extend([(i, j, j + 4), (i, j + 4, i + 4)])
        return self._body(name, vertices * half, faces, "BOX", tuple(half), **kw)

    @public("sphere", "Use a positive radius in metres.")
    def sphere(self, name, radius=0.5, **kw):
        if not 0 < radius < math.inf:
            raise ValueError("Invalid radius")
        vertices, faces = [(0, 0, -1)], []
        for j in range(1, 12):
            z = -math.cos(j * math.pi / 12)
            r = math.sin(j * math.pi / 12)
            for i in range(24):
                a = i * math.pi / 12
                vertices.append((r * math.cos(a), r * math.sin(a), z))
                k = len(vertices) - 1
                n = k + 1 if i < 23 else k - 23
                if j == 1:
                    faces.append((0, n, k))
                else:
                    faces.extend([(k - 24, n - 24, n), (k - 24, n, k)])
                if j == 11:
                    faces.append((k, n, 265))
        vertices.append((0, 0, 1))
        return self._body(name, np.array(vertices) * radius, faces, "SPHERE", (radius,), **kw)

    @public("mesh", "Pass local XYZ vertices and zero-based triangle indices.")
    def mesh(self, name, vertices, triangles, *, convex=True, **kw):
        p, t = np.asarray(vertices, float), np.asarray(triangles)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or not np.isfinite(p).all()
            or t.ndim != 2
            or t.shape[1] != 3
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or t.max() >= len(p)
        ):
            raise ValueError("Invalid triangle mesh")
        return self._body(
            name, p, t, "CONVEX_HULL" if convex else "MESH", (p if convex else p[t]).ravel(), **kw
        )

    @public("joint", "Use two distinct bodies and a world-space anchor.")
    def joint(
        self,
        name,
        a,
        b,
        *,
        kind="FIXED",
        position=None,
        orient=(0, 0, 0, 1),
        break_force=math.inf,
        disable_collisions=True,
    ):
        if a is b or a not in self.bodies or b not in self.bodies or a.static and b.static:
            raise ValueError("Expected two bodies with a dynamic endpoint")
        if a.get("physika_impact") or b.get("physika_impact"):
            raise ValueError("Remove joints from impact bodies")
        if kind not in ("FIXED", "POINT", "HINGE", "SLIDER", "PISTON") or not break_force >= 0:
            raise ValueError("Invalid joint kind or break force")
        anchor = np.r_[
            (a.position + b.position) / 2 if position is None else vector(position), rotation(orient)
        ]
        j = self._add(name)
        j.ends, j.kind, j.anchor = (a, b), kind, anchor
        j.settings = (break_force, True, disable_collisions, *([(0, -1, 0, 0)] * 6), (0, 0), (0, 0), (0, 0))
        self.joints.append(j)
        return j

    @public("fracture", "Use a closed editable mesh in Object Mode and check fracture parameters.")
    def fracture(
        self,
        obj,
        *,
        material=schema.DEFAULT,
        count=schema.CUT["count"]["default"],
        seed=1,
        strength=1,
        mode="precut",
        min_size=0.05,
        detail=None,
        relief=1.0,
    ):
        strength = cut.validate(material, count, strength, seed, detail, relief)
        if mode == "impact" and (detail is not None or relief != 1):
            raise ValueError("Render detail and relief apply to precut fracture")
        if detail not in (None, 0) or relief not in (0, 1):
            raise Error(
                "fracture",
                "unsupported",
                "Render detail requires Blender Geometry Nodes.",
                "Use detail=0 for standalone fracture.",
                path="detail",
            )
        if (
            obj not in self.bodies
            or obj.static
            or obj.parent
            or obj.props
            or any(obj in j.ends for j in self.joints)
        ):
            raise ValueError("Use an intact active body before adding joints")
        if mode == "impact":
            a, b, c = obj.vertices[obj.faces].transpose(1, 0, 2)
            if np.sum(a * np.cross(b, c)) <= 0:
                raise ValueError("Impact fracture requires positive volume and outward normals")
            if obj.velocity.any() or obj.angular_velocity.any():
                raise ValueError("Impact bodies must start at rest. Give the striker velocity instead.")
            if count != schema.CUT["count"]["default"]:
                raise ValueError("Use min_size instead of count for impact fracture")
            if not 0 < min_size < math.inf:
                raise ValueError("min_size must be positive and finite in metres")
            obj.kind, obj.data, obj.margin = "CONVEX_HULL", obj.vertices.ravel(), 0
            obj.props.update(
                physika_impact=dict(strength=strength, seed=seed, minimum=min_size),
                physika_fracture_material=material,
            )
            return dict(ok=True, mode=mode, pieces=1, bonds=0)
        if mode != "precut":
            raise ValueError("Choose impact or precut fracture")
        with executable() as engine:
            pieces, bonds = cut.cells(
                engine,
                schema.playback_material(material).upper(),
                count,
                seed,
                obj.vertices.tolist(),
                obj.faces.tolist(),
                np.array,
            )
        density = obj.mass / sum(p[0] for p in pieces.values())
        names = [f"{obj.name}_piece_{i}" for i in pieces] + [
            f"{obj.name}_bond_{i}" for i in range(len(bonds))
        ]
        if any(not 1e-12 <= density * p[0] <= 1e9 for p in pieces.values()):
            raise ValueError("Piece mass outside supported range")
        if self._items.keys() & set(names):
            raise ValueError("Fracture names already in use")
        parts = {}
        for i, (volume, center, points, faces) in pieces.items():
            offset = rotate(obj.orient, center)
            part = self.mesh(
                f"{obj.name}_piece_{i}",
                np.asarray(points) - center,
                [f[1:] for f in faces],
                position=obj.position + offset,
                orient=obj.orient,
                mass=density * volume,
                material=obj.material,
                velocity=obj.velocity + np.cross(obj.angular_velocity, offset),
                angular_velocity=obj.angular_velocity,
            )
            part.parent = obj
            part.props["physika_fracture_material"] = material
            parts[i] = part
        for i, (a, b, area) in enumerate(bonds):
            self.joint(
                f"{obj.name}_bond_{i}",
                parts[a],
                parts[b],
                break_force=strength * schema.FRACTURE[material][1] * area,
            )
        obj.props["physika_fracture_material"] = material
        self.bodies.remove(obj)
        return dict(pieces=len(parts), bonds=len(bonds))

    def _declare(self, kind, targets, name, material, overrides):
        try:
            items = [targets] if isinstance(targets, Item) else list(targets)
        except TypeError:
            raise schema.bad(kind, "Invalid or deleted target.") from None
        if not items or any(
            not isinstance(o, Item) or self._items.get(o.name) is not o or o in self.joints for o in items
        ):
            raise schema.bad(kind, "Expected one or more scene meshes.")
        row = schema.declare(
            self.records, self._names, lambda n: lambda o: o.key, kind, items, name, material, overrides
        )
        if name is None:
            self._names[kind + ":" + items[0].key] = row["name"]
        return deepcopy(row)

    @public("debris", "Check help('debris') and the target meshes.")
    def debris(self, targets, name=None, material=None, **overrides):
        return self._declare("debris", targets, name, material, overrides)

    @public("smoke", "Check help('smoke') and the target meshes.")
    def smoke(self, targets, name=None, material=None, **overrides):
        return self._declare("smoke", targets, name, material, overrides)

    def intent(self):
        return schema.validate_rows(deepcopy(self.records))

    def remove(self, kind, name):
        if not isinstance(name, str) or not name.strip():
            raise Error("remove", "invalid_name", "Invalid record name.", "Use a nonempty name.", path="name")
        schema.help(kind)
        for index, row in enumerate(self.records):
            if (row["kind"], row["name"]) == (kind, name):
                del self.records[index]
                return True
        return False

    @public("bake", "Check the scene, frame count and destination. Use a fresh take path.")
    def bake(self, path, *, frames, threads=None, checkpoint_every=None):
        if not self.bodies:
            raise ValueError("Add bodies before baking")
        if type(frames) is not int or frames < 2:
            raise ValueError("Use at least two frames")
        emitters = {o for o in self.bodies if o.get("physika_impact")}
        for j in self.joints:
            if j.kind == "FIXED" and math.isfinite(j.settings[0]):
                emitters.update(j.ends)
        keys = {item.key for o in emitters for item in (o, o.parent) if item}
        by_key = {o.key: o.name for o in self._items.values()}
        for row in self.records:
            kind, name = row["kind"], row["name"]
            for key in row["targets"]:
                if key not in keys:
                    target = by_key[key]
                    raise Error(
                        kind,
                        "bad_target",
                        f"{target} cannot emit {kind}.",
                        schema.help(kind)["targets"],
                        path="targets",
                        target=target,
                        record=name,
                    )
        # Initial IDs and simulation order both affect the ordering of break
        # events and therefore chip trajectories. Match the Blender adapter.
        bodies = sorted(self.bodies, key=lambda body: body.name)
        joints = sorted(self.joints, key=lambda joint: joint.name)
        writer = Writer(self._registry, bodies, bodies, joints, self.intent(), 1, frames)
        writer.world(1, self.gravity, 1, self.stepping)
        for i, o in enumerate(bodies):
            writer.emit(o, i)
        for i, j in enumerate(joints):
            writer.joint(j, i, j.kind, *j.ends, j.anchor, j.settings)
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "scene.vsim"
            writer.write(source, None)
            return solve(source, path, threads, checkpoint_every)
