# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's column declarations and host-to-tick mapping for Physika intent 2."""
from collections import defaultdict
from fractions import Fraction
from struct import Struct
import os

import numpy as np

from . import identity
from .schema import FRACTURE, PLAYBACK, gas_clip, playback_material


def export_path(path):
    """NUL-terminated CLI path, native bytes on POSIX and UTF-8 on Windows."""
    return (os.fspath(path).encode("utf-8") if os.name == "nt" else os.fsencode(path)) + b"\0"


def columns(roles, specs):
    result = []
    for spec in specs.split():
        name, kind, *unit = spec.split(":")
        result.append(dict(name=name, type=kind, roles=roles, unit=unit[0] if unit else ""))
    return result


POSE = "P:f32x3:m orient:f32x4"
VELOCITY = "v:f32x3:m/s w:f32x3:rad/s"
MATERIAL = "rigid.friction:f32 rigid.restitution:f32 rigid.linear_damping:f32 rigid.angular_damping:f32"
JOINT = ("rigid.enabled:u8 rigid.nocoll:u8 " + " ".join(f"rigid.limit{i}:f32x4" for i in range(6))
         + " rigid.motor_enabled:u8x2 rigid.motor_velocity:f32x2 rigid.motor_impulse:f32x2")
SCHEMAS = {
    "objects": columns(1, "id:u64 key:u32 owner:u32"),
    "materials": columns(1, "strength:f32:Pa density_kg:f32:kg/m^3 chip:u32"),
    "pieces": (columns(3, f"id:u64 {POSE} {VELOCITY} flags:u32 mass:f32:kg scale:f32x3 proto:u32 material:u32")
               + columns(1, "turn:f32x4")
               + columns(0, "rigid.order:u32 rigid.active:u8 rigid.mode:u8 rigid.sleep:u8 rigid.start_asleep:u8 "
                         "rigid.use_margin:u8 rigid.mask:u32 rigid.locks:u32 rigid.parent:u64 rigid.dynamic:u8 "
                         f"{MATERIAL} rigid.margin:f32:m rigid.linear_sleep:f32:m/s rigid.angular_sleep:f32:rad/s")),
    "links": (columns(3, "id:u64 a:u64 b:u64 type:u32 broken:i64:tick")
              + columns(1, "frame_a_P:f32x3:m frame_a_orient:f32x4 frame_b_P:f32x3:m frame_b_orient:f32x4 "
                        "break_force:f32:N area:f32:m^2 material:u32")
              + columns(0, f"rigid.order:u32 rigid.anchor_P:f32x3:m rigid.anchor_orient:f32x4 {JOINT}")),
    "events": columns(1, "kind:u32 tick:i64:tick frac:f32 P:f32x3:m N:f32x3 v:f32x3:m/s impulse:f32:N*s "
                      "linear_impulse:f32x3:N*s angular_impulse:f32x3:N*m*s "
                      "a:u64 b:u64 material:u32 site_first:u32 site_count:u32 link:u64 "
                      "rigid.speed:f32:m/s rigid.yield:f32 rigid.closing:f32:m/s rigid.source_v:f32x3:m/s rigid.emit:u8"),
    "event_sites": columns(1, "P:f32x3:m area:f32:m^2 v:f32x3:m/s"),
    "knots": columns(1, f"id:u64 frac:f32 {POSE} {VELOCITY}"),
    "debris": columns(1, "id:u64 P:f32x3:m rigid.euler:f32x3:rad scale:f32x3 material:u32 rigid.first:i64:tick rigid.last:i64:tick"),
    "rigid.pose": columns(0, f"id:u64 {POSE} scale:f32x3 mode:u8 relative_P:f32x3:m relative_orient:f32x4 relative_scale:f32x3"),
    "rigid.world": columns(0, "gravity:f32x3:m/s^2 substeps:u32 iterations:u32"),
    "rigid.material": columns(0, f"id:u64 mass:f32:kg {MATERIAL}"),
    "rigid.resize": columns(0, "id:u64 scale:f32x3"),
    "rigid.deform": columns(0, "id:u64 shape:u32x4"),
    "rigid.joint": columns(0, f"id:u64 break_force:f32:N {JOINT}"),
    "rigid.field": columns(0, "index:u32 owner:u64 type:u32 shape:u32 falloff:u32 side:i32 inverse_square:u8 "
                           "global:u8 project:u8 seed:u32 origin:f32x3:m axis:f32x3 distance:f32x3 radial:f32x3 "
                           "payload:u32x4 fps:f32 weight:f32 strength:f32 damping:f32 flow:f32 size:f32 noise:f32"),
}
SCHEMAS["fluid.field"] = SCHEMAS["rigid.field"] + columns(
    0, "grid_origin:f32x3:m velocity_scale:f32 impulse_rate:f32")
TYPES = {"u8": "u1", "u32": "<u4", "u64": "<u8", "i32": "<i4", "i64": "<i8", "f32": "<f4"}
LINKS = ("FIXED", "POINT", "HINGE", "SLIDER", "PISTON", "GENERIC", "GENERIC_SPRING", "MOTOR")
UNIT = (0, 0, 0, 1)


def layout(name):
    for spec in SCHEMAS[name]:
        kind, _, lanes = spec["type"].partition("x")
        yield spec["name"], TYPES[kind], (int(lanes),) if lanes else ()


def table(name, count):
    return {key: np.zeros((count, *shape), dtype=dtype) for key, dtype, shape in layout(name)}


# Pack one evaluated RNA sample in one call. Transpose only once, when
# submitting contiguous columns to the codec. Keep inactive rows in place.
PIECES = np.dtype(list(layout("pieces")))
FORMATS = {"u1": "B", "<u4": "I", "<u8": "Q", "<f4": "f"}
PIECE = Struct("<" + "".join(FORMATS[dtype] * (shape[0] if shape else 1)
                             for _, dtype, shape in layout("pieces")))
assert PIECE.size == PIECES.itemsize


def clock(render, scales, last):
    # Recover Blender's decimal fps_base (notably 1.001) from its binary32 storage.
    base = Fraction(str(np.float32(render.fps_base)))
    spans = []
    for k in range(1, last + 1):
        if k in scales or k == 1:
            dt = str(Fraction(scales.get(k, scales[0])) * base / render.fps)
            if not spans or dt != spans[-1]["dt"]:
                spans.append(dict(ticks=0, dt=dt))
        spans[-1]["ticks"] += 1
    return dict(t0="0", spans=spans)


def local_frame(pieces, identifier, anchor):
    from mathutils import Quaternion, Vector
    i = identity.row(identifier)
    x, y, z, w = pieces["orient"][i]
    inverse = Quaternion((w, x, y, z)).inverted()
    p = inverse @ (Vector(anchor[:3]) - Vector(pieces["P"][i]))
    q = inverse @ Quaternion((anchor[6], *anchor[3:6]))
    return tuple(p), (q.x, q.y, q.z, q.w)


class Writer:
    @staticmethod
    def allocate(scene, slots, bodies, joints, extra=()):
        return identity.allocate(scene, slots, bodies, joints, extra)

    @staticmethod
    def liquid_source(scene, key):
        from .records import OWNERS
        return scene[OWNERS][key]

    @staticmethod
    def liquid_box(obj):
        from .liquid import _box
        return _box(obj)

    local_frame = staticmethod(local_frame)

    def __init__(self, scene, slots, bodies, joints, records, first, last):
        from . import physika_vsim
        self.codec = physika_vsim
        records = [dict(r) for r in records]
        schemas = SCHEMAS.copy()
        extra = []
        for row in records:
            if row["kind"]!="liquid":
                continue
            obj = self.liquid_source(scene, row["targets"][0])
            if "bounds" not in row:
                center, radius = self.liquid_box(obj)
                row.update(zip(("x","y","z","sx","sy","sz"),map(float,(*center,*(2*radius)))))
            schemas[f"liquid.{len(extra)}"] = columns(3,"P:f32x3:m v:f32x3:m/s liquid.weight:f32 liquid.area:f32:m2 liquid.age:f32:s liquid.phase:u32 liquid.id:u64")
            if row.get("transfer") == "APIC":
                schemas[f"liquid.{len(extra)}"] += columns(2, "liquid.Cx:f32x3 liquid.Cy:f32x3 liquid.Cz:f32x3")
            extra.append(obj)
        objects, ordered, self.entries, registry = self.allocate(scene, slots, bodies, joints, extra)
        self.first = first
        self.last = last - first
        self.render = scene.render
        self.scales = {}
        self.assets = {}
        self.primitives = {}
        self.prototypes = {}
        self.samples = defaultdict(list)
        self.poses = {}
        smoke = [r for r in records if r["kind"] == "smoke"]
        density = dict(columns(3, "density:f32:1/m")[0], **{"class": "fog"}, background=[0])
        velocity = dict(columns(3, "vel:f32x3:m/s")[0], **{"class": "vector"}, background=[0, 0, 0])
        grids = {f"dust.{i}": dict(h=r["voxel"], fields=[density, velocity], clip=None)
                 for i, r in enumerate(smoke)}
        for i, row in enumerate(r for r in records if r["kind"] == "fire"):
            fields = [dict(c, **{"class": "fog"}, background=[0])
                      for c in columns(3, "density:f32:1/m fuel:f32:kg/m^3 temperature:f32:K flame:f32")]
            fields.append(dict(columns(3, "vel:f32x3:m/s")[0], **{"class": "vector"}, background=[0]*3))
            if "soot_color" in row:
                fields.append(dict(columns(3, "color:f32x3")[0], **{"class": "vector"}, background=[0]*3))
            h = row["voxel"]
            clip = gas_clip(row["bounds"], h) if "bounds" in row else None
            grids[f"fire.{i}"] = dict(h=h, fields=fields, clip=clip)
        streams = identity.streams(scene, records)
        self.manifest = dict(vsim=1, physika=2, up="+Z", units="SI", origin=[0, 0, 0], seed="0",
                             intent=[{k: v for k, v in r.items() if k != "bounds" or r["kind"] != "fire"} for r in records if r["kind"] != "force"],
                             objects=registry, slots=ordered, streams=streams,
                             imports=[], dense=[], schemas=schemas, grids=grids, prototypes=[],
                             engine=dict(build="", kernels={}, slang=""))
        programs = [r for r in records if r["kind"] == "force"]
        if programs:
            ids = {entry["key"]: entry["piece"] for entry in self.entries.values()}
            self.manifest["forces"] = [
                dict(force=r["force"], torque=r["torque"], inputs=r["inputs"],
                     targets=[ids[key] for key in r["targets"]],
                     bodies={k: ids[key] for k, key in r["bodies"].items()})
                for r in programs]
        self.tables = {"objects": table("objects", len(objects)), "materials": table("materials", len(PLAYBACK))}
        self.tables["objects"]["id"][:] = [int(item["id"]) for item in objects]
        self.tables["objects"]["key"][:] = np.arange(len(objects))
        self.tables["materials"]["density_kg"][:] = [FRACTURE[m][0] for m in PLAYBACK]
        self.tables["materials"]["chip"][:] = np.arange(len(PLAYBACK))
        for name, ref in (("pieces", "piece"), ("links", "link")):
            ids = sorted(int(item[ref]) for item in objects if item[ref] != "0")
            if name == "pieces":
                self.pieces = np.zeros(len(ids), dtype=PIECES)
                data = {key: self.pieces[key] for key in PIECES.names}
            else:
                data = table(name, len(ids))
            self.tables[name] = data
            data["id"][:] = ids
            data["rigid.order"].fill(0xffffffff)
        self.tables["links"]["broken"].fill(-1)
        self.tables["pieces"]["turn"][:] = UNIT
        self.impacts = []

    def world(self, frame, gravity, scale, stepping):
        tick = frame - self.first
        self.scales[tick] = scale
        if not tick:
            self.manifest.update(gravity=gravity, rigid=dict(
                substeps=stepping[0], iterations=stepping[1],
                friction_combine="product", restitution_combine="product"))
        else:
            self.sample(frame, "world", gravity, *stepping)

    def sample(self, frame, name, *values):
        self.samples[frame - self.first, "rigid." + name].append(values)

    def tracks(self, pose_sample):
        keys = set(self.samples)
        if self.poses:
            keys.update((k, "rigid.pose") for k in range(self.last + 1))
        for k, name in sorted(keys):
            if name == "rigid.pose":
                rows = [(identifier, *pose_sample(track, k, ancestor))
                        for identifier, (track, ancestor) in self.poses.items()]
            else:
                rows = self.samples[k, name]
            if name != "rigid.world":
                rows.sort(key=lambda r: r[0])
            data = table(name, len(rows))
            for column, values in zip(data.values(), zip(*rows), strict=True):
                column[:] = values
            yield k, int(k != 0), name, data

    def asset(self, raw):
        key = self.codec.digest(raw)
        self.assets.setdefault(key, raw)
        return key

    def shape(self, kind, params, children=()):
        dimensions = params.get("data")
        # Only positive primitive dimensions compare by value. Mesh and hull
        # coordinates can contain signed zero, which changes the asset hash.
        if (kind in {"BOX", "SPHERE", "CAPSULE", "CYLINDER"} and
                isinstance(dimensions, tuple) and not children and len(params) == 1):
            key = kind, dimensions
            if key in self.primitives:
                return self.primitives[key]
        else:
            key = None
        value = self.asset(self.codec.encode_shape(dict(kind=kind, axis=2, children=children, **params)))
        if key is not None:
            self.primitives[key] = value
        return value

    def piece(self, obj):
        return int(self.entries[obj]["piece"])

    def link(self, obj):
        return int(self.entries[obj]["link"])

    def body(self, obj, order, rb, mode, dynamic, xf, shape, mask, locks, material, parent, mesh=None):
        key = shape if mesh is None else (shape, mesh)
        if key not in self.prototypes:
            self.prototypes[key] = len(self.prototypes)
            self.manifest["prototypes"].append(dict(collision=shape, mesh=mesh, com=[0]*3, inertia=[0]*9))
        identifier = self.piece(obj)
        asleep = rb.use_start_deactivated
        flags = 1 | (2 if rb.kinematic else 0) | (4 if asleep else 0)
        declaration = obj.get("physika_impact", None)
        material_name = obj.get("physika_fracture_material", "concrete")
        if declaration is not None:
            # Early impact bakes kept the preset inside the declaration.
            material_name = declaration.get("material", material_name)
            self.impacts.append((obj, material_name))
        preset = PLAYBACK.index(playback_material(material_name))
        PIECE.pack_into(self.pieces, identity.row(identifier) * PIECE.size,
                        identifier, xf[0], xf[1], xf[2], xf[3], xf[4], xf[5], xf[6],
                        0, 0, 0, 0, 0, 0, flags, material[0], xf[7], xf[8], xf[9],
                        self.prototypes[key], preset, 0, 0, 0, 1, order, rb.type == 'ACTIVE', mode,
                        rb.use_deactivation, asleep, rb.use_margin, mask, locks,
                        self.piece(parent) if parent else 0, dynamic,
                        material[1], material[2], material[3], material[4],
                        rb.collision_margin, rb.deactivate_linear_velocity, rb.deactivate_angular_velocity)

    def joint(self, obj, order, kind, a, b, anchor, settings, area=0.):
        data = self.tables["links"]
        i = identity.row(self.link(obj))
        data["type"][i] = LINKS.index(kind)
        data["area"][i] = area
        data["rigid.order"][i] = order
        # Blender takes spring equilibrium at this shared initial frame.
        # Omitted linear_target and angular_target both mean zero offset.
        data["rigid.anchor_P"][i], data["rigid.anchor_orient"][i] = anchor[:3], anchor[3:7]
        for end, target in (("a", a), ("b", b)):
            identifier = self.piece(target)
            data[end][i] = identifier
            p, q = self.local_frame(self.tables["pieces"], identifier, anchor)
            data[f"frame_{end}_P"][i], data[f"frame_{end}_orient"][i] = p, q
        for spec, value in zip(SCHEMAS["rigid.joint"][1:], settings, strict=True):
            data[spec["name"]][i] = value

    @staticmethod
    def impact_geometry(obj):
        from .impact import impact_geometry
        return impact_geometry(obj)

    def write(self, path, pose_sample):
        self.manifest["clock"] = clock(self.render, self.scales, self.last)
        # The codec reads contiguous little-endian buffers synchronously. Release
        # Blender lookup maps before building lineage and avoid copying each column.
        if self.impacts:
            export_impact(self, self.impacts, columns)
        self.entries.clear()
        self.prototypes.clear()
        self.tables["pieces"] = {k: np.ascontiguousarray(v) for k, v in self.tables["pieces"].items()}
        del self.pieces
        self.codec.write(path, self.manifest, self.tables, self.assets, self.tracks(pose_sample))


# Nominal fracture work in J/m².
WORK = {"glass": 10, "concrete": 100, "wood": 350}


def export_impact(writer, sources, columns):
    schemas = writer.manifest["schemas"] = dict(writer.manifest["schemas"])
    schemas.update({
        "impact.sources": columns(0, "id:u64 minimum:f32:m stress:f32:Pa work:f32 seed:u32 points:u32 faces:u32"),
        "impact.points": columns(0, "P:f32x3:m"),
        "impact.triangles": columns(0, "vertices:u32x3"),
        "impact.births": columns(1, "id:u64 parent:u64 mass:f32:kg points:u32 faces:u32"),
        "impact.vertices": columns(1, "P:f32x3:m"),
        "impact.faces": columns(1, "vertices:u32x3 source:i32"),
        "impact.motion": columns(1, f"id:u64 frac:f32 {POSE} {VELOCITY}"),
        "impact.poses": columns(1, f"id:u64 {POSE} {VELOCITY}"),
    })
    rows, vertices, triangles = [], [], []
    for obj, material in sources:
        props = obj["physika_impact"]
        scale = props["strength"]
        points, tris = writer.impact_geometry(obj)
        rows.append((writer.piece(obj), props["minimum"], FRACTURE[material][1] * scale,
                     WORK[playback_material(material)] * scale, props["seed"], len(points), len(tris)))
        vertices.extend(points)
        triangles.extend(tris)
    writer.tables["impact.sources"] = {
        c["name"]: np.asarray(data, dtype=dtype)
        for c, data, dtype in zip(schemas["impact.sources"], zip(*rows), ("<u8","<f4","<f4","<f4","<u4","<u4","<u4"), strict=True)}
    writer.tables["impact.points"] = {"P": np.asarray(vertices, dtype="<f4")}
    writer.tables["impact.triangles"] = {"vertices": np.asarray(triangles, dtype="<u4")}


def impact_column(reader, tick, table, name, dtype="<u8", width=1):
    data = np.frombuffer(reader.column(tick, "impact." + table, name), dtype)
    return data.reshape(-1, width) if width > 1 else data


def impact_births(reader, tick):
    def column(*args):
        return impact_column(reader, tick, *args)

    points = column("vertices", "P", "<f4", 3)
    triangles = column("faces", "vertices", "<u4", 3)
    source = column("faces", "source", "<i4")
    v = f = 0
    for i, parent, mass, nv, nf in zip(column("births", "id"), column("births", "parent"),
                                       column("births", "mass", "<f4"), column("births", "points", "<u4"),
                                       column("births", "faces", "<u4"), strict=True):
        nv, nf = int(nv), int(nf)
        faces = np.column_stack((source[f:f+nf], triangles[f:f+nf])).astype("<i4")
        yield int(i), (int(parent), float(mass), points[v:v+nv], faces)
        v += nv
        f += nf


def impact_samples(reader, first):
    for tick in reader.ticks():
        for i, (parent, mass, vertices, faces) in impact_births(reader, tick):
            yield i, first + tick, (parent, mass, vertices.tolist(), faces.tolist()), None
        for i, p, q in zip(impact_column(reader, tick, "poses", "id"),
                           impact_column(reader, tick, "poses", "P", "<f4", 3),
                           impact_column(reader, tick, "poses", "orient", "<f4", 4), strict=True):
            yield int(i), first + tick, None, (*p, *q)
