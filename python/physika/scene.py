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
import warnings

import numpy as np
import physika_cli

from . import cut, identity, intent_v2, schema
from .schema import public, Error
from .take import Take


@contextmanager
def executable(binary="physika_engine"):
    with TemporaryDirectory() as tmp, ZipFile(physika_cli.HERE / "extension.zip") as archive:
        (member,) = [n for n in archive.namelist() if Path(n).stem == binary]
        path = Path(archive.extract(member, tmp))
        path.chmod(0o700)
        yield path


def solve(source, output, threads, checkpoint_every, resume=None, *, export_gas=None):
    with executable() as engine:
        args = [engine, "export", "gas", output] if export_gas else [engine, source, output]
        for option, value in (
            ("--threads", threads),
            ("--checkpoint-every", checkpoint_every),
            ("--resume", resume),
        ):
            if value is not None:
                args.extend([option, str(value)])
        with subprocess.Popen(args, stdin=subprocess.PIPE if export_gas else subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as process:
            ready = None
            if export_gas:
                try:
                    export_gas(source)
                    ready = intent_v2.export_path(source)
                except BaseException:
                    process.kill()
                    raise
            _, stderr = process.communicate(ready)
        messages = stderr.decode("utf-8", errors="replace")
        if process.returncode:
            message = messages.strip()
            terminal = message.splitlines()[-1] if message else ""
            if terminal.startswith("ERROR {"):
                detail = json.loads(terminal[6:])
                error = Error(detail["module"], "engine", detail["message"], detail["fix"])
                error.report, error.code = detail, detail["code"]
                raise error
            raise ValueError(message or f"Engine exit {process.returncode}")
        for line in messages.splitlines():
            if line.startswith("WARNING "):
                warnings.warn(line[8:], stacklevel=2)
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


def liquid_box(obj):
    from .liquid_surface import box_bounds
    return box_bounds(rotate(obj.orient, obj.vertices) + obj.position)


class Writer(intent_v2.Writer):
    @staticmethod
    def allocate(scene, slots, bodies, joints, extra=()):
        return identity.registry(
            scene, slots, bodies, joints, lambda n: lambda o: o.key, lambda o: o.parent, Item, extra
        )

    @staticmethod
    def liquid_source(scene, key):
        return scene.sources[key]

    liquid_box = staticmethod(liquid_box)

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

    @staticmethod
    @public("help", "Pass a module name.")
    def help(module):
        spec = schema.help(module)
        if module == "bake":
            return dict(ok=True, module=module, example='take = scene.bake("shot.vsim", frames=48)',
                        targets="Use a fresh directory and at least two frames. Bake cloth separately.",
                        output="Check take.inspect()['report'].get('gas_skipped') for gas. See pk.help('export').")
        if module == "rigid":
            return dict(ok=True, module=module, example='scene.sphere("Ball", .2, position=(0, 0, 2), mass=10)',
                        targets="Use scene.box, scene.sphere or scene.mesh. SI units, Z up. Set static=True "
                                "for a fixed collider or velocity=(x, y, z) in m/s for a moving body.")
        if module == "export-vdb":
            spec["example"] = 'take.export_vdb("volumes")'
        for key in ("example", "example_spring"):
            if spec.get(key, "").startswith("v."):
                spec[key] = "scene." + spec[key][2:]
        if module == "fracture":
            spec["mass"] = "Set mass in kg on the active body before fracture. Pieces share it by volume."
        if module in ("smoke", "fire"):
            spec["export"] = ('Check take.inspect()["report"].get("gas_skipped") before '
                              'take.export_vdb("volumes"). Use a fresh directory.')
        if module == "fire":
            spec["example"] = 'scene.fire(wick, material="campfire", voxel=.05)'
        if module == "debris":
            spec["output"] = "Chip poses in the take. Export animated rigid geometry with take.export('chips.glb')."
        if module == "liquid":
            spec.update(targets="An axis-aligned scene box. Other bodies participate in two-way coupling.",
                        example='scene.liquid(pool, material="water", voxel=.05)',
                        output="Liquid markers and rigid poses in the take. Export surfaces as USD or Alembic.")
            spec["parameters"]["velocity"] = dict(type="float3", unit="m/s", min=-100, max=100)
            spec["parameters"]["flows"] = dict(type="list", source="stationary scene box",
                behavior=["geometry", "inflow", "outflow"], velocity="XYZ m/s")
            spec["output"] += " Takes with phases also export spray, foam and bubble points."
            spec["crate"] = "Use scene.float_box(crate, density=500) on an active box. Density is in kg/m³."
            spec["export"] = 'take.export("water.abc") or take.export("water.usdc") with the usd extra.'
        if module == "cloth":
            spec["blender_mass"] = (
                "Blender Cloth Mass is kg per vertex. Subdividing without reducing Mass makes cloth heavier "
                "in both solvers. Set Mass = density (kg/m²) × rest area (m²) / vertex count. "
                "A typical flag uses 0.1–0.2 kg/m²."
            )
            spec.update(output="Take with world positions and velocities, USD, Alembic and VAT.",
                        targets="One triangle mesh per sheet. Bake separately with only static colliders.",
                        export='take.export("flag.vat") writes mesh.glb, EXRs and vat.json. '
                               'Use a VAT shader for animation in Godot. Direct GLB tracks are rigid only.',
                        example='scene.cloth(mesh, material="cotton", pins=[0, 1], wind=(5, 0, 0))')
            spec["parameters"].update(pins=dict(type="vertex indices", unit="zero-based"),
                                      wind=dict(type="float3", unit="m/s", min=-100, max=100))
            from .fabric import OPTIONS
            spec["parameters"].update(deepcopy(OPTIONS))
            spec["parameters"]["pressure"]["description"] = (
                "Constant normal load in Pa. Volume feedback is available through Blender Cloth import.")
            for preset in spec["presets"].values():
                preset["pins"] = []
        return spec

    @public("scene", "Use a positive frame rate and three finite gravity components.")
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

        def steps(key, value):
            # Validate the integer the manifest will serialize, including IntEnum.
            if type(value) is not bool and issubclass(type(value), int):
                count = int.__int__(value)
                if 1 <= count <= 32767:
                    return count
            raise Error("scene", key, f"Invalid {key}.", "Use an integer from 1 to 32767.", path=key)

        self.stepping = steps("substeps", substeps), steps("iterations", iterations)
        self.bodies, self.joints, self.records = [], [], []
        self._cloth = {}
        self._flows = {}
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
        break_torque=None,
        disable_collisions=True,
    ):
        if a is b or a not in self.bodies or b not in self.bodies or a.static and b.static:
            raise ValueError("Expected two bodies with a dynamic endpoint")
        if a.get("physika_impact") or b.get("physika_impact"):
            raise ValueError("Remove joints from impact bodies")
        if kind not in ("FIXED", "POINT", "HINGE", "SLIDER", "PISTON") or not break_force >= 0:
            raise ValueError("Invalid joint kind or break force")
        if break_torque is not None and not break_torque >= 0:
            raise ValueError("Expected a nonnegative break torque")
        anchor = np.r_[
            (a.position + b.position) / 2 if position is None else vector(position), rotation(orient)
        ]
        j = self._add(name)
        j.break_torque = break_torque
        j.ends, j.kind, j.anchor = (a, b), kind, anchor
        j.settings = (break_force, True, disable_collisions, *([(0, -1, 0, 0)] * 6), (0, 0), (0, 0), (0, 0))
        self.joints.append(j)
        return j

    @public("fracture", "Fracture a closed active body before adding joints. Check pk.help('fracture').")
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
            pieces, bonds, origin, points = cut.cells(
                engine,
                schema.playback_material(material).upper(),
                count,
                seed,
                obj.vertices,
                obj.faces,
            )
            renders, _, _ = cut.surfaces(
                engine, pieces, bonds, points, obj.faces, material, detail, relief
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
        shift = rotate(obj.orient, origin)
        position = obj.position + shift
        for i, (volume, center, points, faces) in pieces.items():
            offset = rotate(obj.orient, center)
            part = self.mesh(
                f"{obj.name}_piece_{i}",
                np.asarray(points) - center,
                [f[1:] for f in faces],
                position=position + offset,
                orient=obj.orient,
                mass=density * volume,
                material=obj.material,
                velocity=obj.velocity + np.cross(obj.angular_velocity, shift + offset),
                angular_velocity=obj.angular_velocity,
            )
            if i in renders:
                _, xyz, triangles = renders.pop(i)
                # The collision payload in part.data remains the coarse hull.
                part.vertices = (xyz - center).astype(np.float32)
                part.faces = triangles[:, 1:]
            part.parent = obj
            part.props["physika_fracture_material"] = material
            parts[i] = part
        for i, (a, b, area, anchor) in enumerate(bonds):
            bond = self.joint(
                f"{obj.name}_bond_{i}",
                parts[a],
                parts[b],
                position=position + rotate(obj.orient, np.asarray(anchor)),
                break_force=strength * schema.FRACTURE[material][1] * area,
            )
            bond.props["physika_bond_area"] = area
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

    def _source(self, obj):
        if (obj not in self.bodies or obj.kind != "BOX"
                or obj.velocity.any() or obj.angular_velocity.any()):
            raise schema.bad("liquid", "Choose a stationary, axis-aligned box from this scene")
        return liquid_box(obj)

    def _domain(self, domain, flows):
        from .liquid_surface import source_union

        center, half = self._source(domain)
        bounds = [(center-half).tolist(), (center+half).tolist()]
        inputs, keys = [], set()
        for flow in flows:
            if not isinstance(flow, dict) or set(flow) - {"source", "behavior", "velocity"}:
                raise ValueError("Use flow dictionaries with source, behavior and optional velocity")
            obj = flow.get("source")
            center, half = self._source(obj)
            if obj is domain or obj.key in keys:
                raise ValueError("Give each flow a separate source box inside the domain")
            keys.add(obj.key)
            mode = str(flow.get("behavior", "geometry")).upper()
            if mode not in ("GEOMETRY", "INFLOW", "OUTFLOW"):
                raise ValueError("Use geometry, inflow or outflow")
            v = vector(flow.get("velocity", (0,0,0)))
            if (np.abs(v)>100).any() or (mode == "OUTFLOW" and v.any()):
                raise ValueError("Use velocity components within ±100 m/s and zero for drains")
            box = dict(center=center.tolist(), size=(2*half).tolist(), velocity=v.tolist(),
                       behavior=("FLUX" if "velocity" in flow else "RESERVOIR") if mode == "INFLOW" else mode)
            inputs.append(dict(flow_behavior=mode, use_inflow=True, boxes=[box]))
        boxes = list(source_union(inputs, bounds))
        if not any(box["behavior"] != "OUTFLOW" for box in boxes):
            raise ValueError("Place an inflow or geometry source inside the domain")
        return keys, dict(bounds=bounds, boxes=boxes)

    def _sources(self):
        keys = {r["targets"][0] for r in self.records if r["kind"] == "liquid"}
        for sources, _ in self._flows.values():
            keys.update(sources)
        return keys

    @public("liquid", "Use an axis-aligned source box and a material from help('liquid').")
    def liquid(self, domain, name=None, material=None, *, velocity=None, flows=None, **overrides):
        """Fill a box or supply domain flows.

        An inflow without a velocity replenishes missing volume. A supplied
        velocity prescribes flux through every inward face of the source.
        Set inflow=1 for an initially empty continuous source.
        """
        self._source(domain)
        if flows is not None:
            if velocity is not None or {"inflow","vx","vy","vz"}.intersection(overrides):
                raise ValueError("Specify behavior and velocity on the individual flows")
            keys, options = self._domain(domain, flows)
            row = self._declare("liquid", domain, name, material, overrides)
            self._flows[row["name"]] = keys, options
            return self._domain_row(row)
        if velocity is not None:
            for axis, value in zip("xyz", vector(velocity)):
                if "v" + axis in overrides:
                    raise ValueError("Specify velocity or individual components once")
                overrides["v" + axis] = float(value)
        inflow = overrides.get("inflow", 0)
        if inflow not in (0, 1) or (inflow and not any(overrides.get("v"+a, 0) for a in "xyz")):
            raise ValueError("Use inflow=1 with a nonzero velocity")
        overrides["inflow"] = int(inflow)
        row = self._declare("liquid", domain, name, material, overrides)
        self._flows.pop(row["name"], None)
        return row

    def _domain_row(self, row):
        for key in ("inflow", "vx", "vy", "vz"):
            row.pop(key)
        row.update(deepcopy(self._flows[row["name"]][1]))
        return row

    @public("liquid", "Use an active scene box and a positive density in kg/m³.")
    def float_box(self, box, *, density):
        if box not in self.bodies or box.kind != "BOX" or box.static:
            raise schema.bad("liquid", "Choose an active box from this scene")
        mass = float(density) * float(np.prod(box.dimensions))
        if not 0 < mass <= 1e9:
            raise ValueError("Use a density giving positive mass up to 1e9 kg")
        box.mass = mass
        return box

    @public("cloth", "Use a scene mesh, zero-based pin indices and wind in m/s.")
    def cloth(self, mesh, name=None, material=None, *, pins=(), wind=None, **overrides):
        if mesh not in self.bodies:
            raise schema.bad("cloth", "Choose a mesh from this scene.")
        indices = list(pins)
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
               or not 0 <= i < len(mesh.vertices) for i in indices):
            raise ValueError("Invalid cloth pin index")
        if wind is not None:
            for axis, value in zip("xyz", vector(wind)):
                if "wind_" + axis in overrides:
                    raise ValueError("Specify wind or individual components once")
                overrides["wind_" + axis] = float(value)
        from .fabric import controls
        options = controls(len(mesh.vertices), indices, overrides)
        row = self._declare("cloth", mesh, name, material, overrides)
        self._cloth[row["name"]] = options
        return dict(row, **deepcopy(options))

    @public("debris", "Check help('debris') and the target meshes.")
    def debris(self, targets, name=None, material=None, **overrides):
        return self._declare("debris", targets, name, material, overrides)

    @public("fire", "Check help('fire') and the target meshes.")
    def fire(self, targets, name=None, material=None, **overrides):
        return self._declare("fire", targets, name, material, overrides)

    @public("smoke", "Check help('smoke') and the target meshes.")
    def smoke(self, targets, name=None, material=None, **overrides):
        return self._declare("smoke", targets, name, material, overrides)

    def intent(self):
        rows = schema.validate_rows(deepcopy(self.records))
        for row in rows:
            if row["kind"] == "liquid" and row["name"] in self._flows:
                self._domain_row(row)
            if row["kind"] == "cloth":
                row.update(deepcopy(self._cloth[row["name"]]))
        return rows

    def remove(self, kind, name):
        if not isinstance(name, str) or not name.strip():
            raise Error("remove", "invalid_name", "Invalid record name.", "Use a nonempty name.", path="name")
        self.help(kind)
        for index, row in enumerate(self.records):
            if (row["kind"], row["name"]) == (kind, name):
                if kind == "cloth":
                    del self._cloth[name]
                if kind == "liquid":
                    self._flows.pop(name, None)
                del self.records[index]
                return True
        return False

    @public("force", "Check help('force') and the target rigid bodies.")
    def force(self, targets, force, *, name="force", torque="float3(0)", inputs=None, bodies=None):
        objects = [targets] if isinstance(targets, Item) else list(targets)
        def resolve(obj):
            if obj not in self.bodies:
                raise ValueError("Expected a rigid body in this scene")
            return obj.key
        return schema.force_row(self.records, objects, resolve, name, force, torque, inputs, bodies)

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

        def target_keys(objects):
            return {item.key for o in objects for item in (o, o.parent) if item}

        kinds = {row["kind"] for row in self.records}
        if "cloth" in kinds:
            from .fabric import bake
            if kinds != {"cloth"} or self.joints or checkpoint_every is not None or emitters:
                raise ValueError("Bake cloth separately without joints, fracture or checkpoints")
            return bake(self, path, frames)
        sources = self._sources()
        if sources:
            if not sources <= {o.key for o in self.bodies} or any(
                    o.key in sources for j in self.joints for o in j.ends):
                raise schema.bad("liquid", "Keep liquid source boxes unfractured and free of joints")
        breakable = target_keys(emitters)
        outlets = target_keys(self.bodies) - sources if "fire" in kinds else set()
        by_key = {o.key: o.name for o in self._items.values()}
        for row in self.records:
            kind, name = row["kind"], row["name"]
            if kind == "liquid":
                continue
            if kind == "force":
                if not set(row["targets"] + list(row["bodies"].values())) <= {o.key for o in self.bodies} - sources:
                    raise ValueError("Missing force program body")
                continue
            keys = outlets if kind == "fire" else breakable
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
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "scene.vsim"
            if kinds.intersection({"smoke", "fire"}):
                return solve(source, path, threads, checkpoint_every,
                             export_gas=lambda target: self._export(target, frames))
            self._export(source, frames)
            return solve(source, path, threads, checkpoint_every)

    def _export(self, source, frames):
        # Initial IDs and simulation order both affect the ordering of break
        # events and therefore chip trajectories. Match the Blender adapter.
        sources = self._sources()
        self._registry.sources = {o.key: o for o in self.bodies if o.key in sources}
        bodies = sorted((o for o in self.bodies if o.key not in sources), key=lambda body: body.name)
        joints = sorted(self.joints, key=lambda joint: joint.name)
        # A source-only world still needs a rigid slot for the pressure service.
        slots = bodies
        if not bodies and sources:
            domain = next(r["targets"][0] for r in self.records if r["kind"] == "liquid")
            slots = [self._registry.sources[domain]]
        writer = Writer(self._registry, slots, slots, joints, self.intent(), 1, frames)
        if not bodies and slots:
            obj = slots[0]
            rb = SimpleNamespace(type="PASSIVE", kinematic=False, use_deactivation=False,
                                 use_start_deactivated=False, use_margin=False, collision_margin=0,
                                 deactivate_linear_velocity=0, deactivate_angular_velocity=0)
            writer.body(obj, 0, rb, 0, False, (0,0,0,0,0,0,1,1,1,1),
                        writer.shape("EMPTY", {}), 0, 0, (1,0,0,0,0), None)
        if any(j.break_torque is not None for j in joints):
            schemas = writer.manifest["schemas"] = dict(writer.manifest["schemas"])
            schemas["links"] = schemas["links"] + intent_v2.columns(1, "break_torque:f32:N*m")
            links = writer.tables["links"]
            limits = links["break_torque"] = np.full(len(links["id"]), np.inf, dtype="<f4")
            for j in joints:
                if j.break_torque is not None:
                    limits[identity.row(writer.link(j))] = j.break_torque
        writer.world(1, self.gravity, 1, self.stepping)
        for i, o in enumerate(bodies):
            writer.emit(o, i)
        for i, j in enumerate(joints):
            writer.joint(j, i, j.kind, *j.ends, j.anchor, j.settings, j.get("physika_bond_area", 0.))
        writer.write(source, None)
