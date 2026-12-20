# SPDX-License-Identifier: MIT OR Apache-2.0
"""Adapt standalone meshes to the cloth engine's batched scene stream."""
import subprocess

import numpy as np

from . import intent_v2
from .publish import _export
from .schema import Error
from .scene import Writer, executable, rotate, vector
from .take import Take


# Values are in the units consumed by the mapped cloth batch. Per-vertex
# multipliers affect the same edge constraints as imported vertex groups.
FIELD_KINDS = ("FORCE", "VORTEX", "MAGNET", "HARMONIC", "DRAG", "TURBULENCE")
OPTIONS = dict(
    fields=dict(type="scene-wide analytic fields", choices=list(FIELD_KINDS)),
    thickness=dict(unit="m"),
    friction=dict(unit="ratio", min=0),
    pin_targets=dict(type="frames × pins × 3", unit="world m"),
    pin_springs=dict(type="scalar or per pin", unit="N/m", min=0, default=0),
    seams=dict(type="vertex index pairs", unit="zero-based"),
    shrink=dict(type="scalar or per vertex", unit="fraction", default=0),
    stretch_scale=dict(type="scalar or per vertex", unit="ratio", default=1),
    bend_scale=dict(type="scalar or per vertex", unit="ratio", default=1),
    pressure=dict(unit="Pa", default=0),
    self_distance=dict(unit="m", min=0),
    self_friction=dict(unit="ratio", min=0, default=0),
    damping=dict(unit="1/s", min=0, default=150),
    air_drag=dict(unit="1/s", min=0, default=0),
    entrainment=dict(unit="ratio", min=0, default=1),
    backface_cull=dict(type="boolean", default=False),
)


def field(kind, *, strength, origin=(0, 0, 0), axis=(0, 0, 1), shape="POINT",
          falloff="SPHERE", side=0, inverse_square=False, global_coords=False,
          distance=(0, -1, 0), radial=(0, -1, 0), seed=0, weight=1,
          damping=0, flow=0, size=0, noise=0):
    if (kind not in FIELD_KINDS or shape not in ("POINT", "LINE", "PLANE")
            or falloff not in ("SPHERE", "TUBE", "CONE") or side not in (-1, 0, 1)
            or type(seed) is not int or not 0 <= seed <= 0xffffffff
            or type(inverse_square) is not bool or type(global_coords) is not bool):
        raise ValueError("Invalid analytic cloth field")
    axis = vector(axis)
    length = np.linalg.norm(axis)
    if length == 0:
        raise ValueError("Expected a nonzero field axis")
    scalars = vector([weight, strength, damping, flow, size, noise], 6)
    return dict(kind=kind, shape=shape, falloff=falloff, side=int(side), seed=seed,
                inverse_square=inverse_square, global_coords=global_coords,
                origin=vector(origin).tolist(), axis=(axis / length).tolist(),
                distance=vector(distance).tolist(), radial=vector(radial).tolist(),
                **dict(zip(("weight", "strength", "damping", "flow", "size", "noise"), scalars.tolist())))


def write_field(stream, f, fps, frame):
    from .field_data import PERMUTATION

    # The mapped cloth stream takes an absolute destination-frame seed.
    seed = (f["seed"] + frame) & 0xffffffff if f["noise"] > 0 else 0
    print(f["kind"], f["shape"], f["falloff"], f["side"], int(f["inverse_square"]),
          int(f["global_coords"]), seed, *f["origin"], *f["axis"], *f["distance"],
          *f["radial"], fps, f["weight"], f["strength"], f["damping"], f["flow"], f["size"],
          f["noise"], *(PERMUTATION if f["kind"] == "TURBULENCE" else ()), file=stream)


def controls(count, indices, overrides):
    indices = list(map(int, indices))
    if len(indices) != len(set(indices)):
        raise ValueError("Pin indices must be unique")
    result = dict(pins=indices)
    for key, spec in OPTIONS.items():
        if key not in overrides:
            continue
        value = overrides.pop(key)
        if key == "fields":
            result[key] = [field(**f) for f in value]
            continue
        if key == "backface_cull":
            if type(value) is not bool:
                raise ValueError("Expected a boolean for backface_cull")
            result[key] = value
            continue
        a = np.asarray(value)
        if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError(f"Expected finite numbers for {key}")
        if key == "seams":
            if a.size == 0:
                continue
            if (a.ndim != 2 or a.shape[1] != 2 or a.dtype.kind not in "iu"
                    or a.min() < 0 or a.max() >= count or (a[:, 0] == a[:, 1]).any()):
                raise ValueError("Use pairs of distinct in-range seam vertices")
        elif key == "pin_targets":
            if not indices or a.ndim != 3 or a.shape[1:] != (len(indices), 3):
                raise ValueError("Supply one XYZ per pin per frame")
        else:
            size = len(indices) if key == "pin_springs" else count
            mapped = key in ("pin_springs", "stretch_scale", "bend_scale", "shrink")
            if a.ndim and (not mapped or a.shape != (size,)):
                raise ValueError(f"Invalid dimensions for {key}")
            if (("min" in spec and (a < spec["min"]).any())
                    or (key == "shrink" and (a >= 1).any())
                    or ((key.endswith("_scale") or key == "thickness") and (a <= 0).any())):
                raise ValueError(f"Invalid {key}")
        if key == "pin_springs":
            # A nonzero spring consumes a target each frame. Keep that
            # decision identical to the engine's binary32 comparison.
            with np.errstate(over="ignore", under="ignore"):
                springs = a.astype("<f4")
            if not np.isfinite(springs).all() or ((a > 0) & (springs == 0)).any():
                raise ValueError("Use pin spring values representable as float32")
            a = springs
        result[key] = a.tolist()
    return result


def collider(o):
    if o.kind in ("BOX", "SPHERE"):
        return " ".join(map(str, (o.kind, *o.data)))
    edges = np.sort(np.vstack([o.faces[:, [i, (i+1) % 3]] for i in range(3)]), axis=1)
    closed = np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
    return ("MESH" if closed else "SHELL") + " " + str(len(o.faces))


def prepare(scene, path, frames, stream):
    records = scene.intent()
    objects = {o.key: o for o in scene.bodies}
    sheets = []
    for row in records:
        obj = objects.pop(row["targets"][0], None)
        if obj is None:
            raise ValueError("Use a distinct unfractured mesh for each cloth record")
        sheets.append(obj)
    if any(not o.static for o in objects.values()):
        raise ValueError("Use static cloth colliders")
    writer = Writer(scene._registry, sheets, [], [], [], 1, frames)
    writer.world(1, scene.gravity, 1, scene.stepping)
    faces, fixed = [], []
    count = sum(len(o.vertices) for o in sheets)
    fields = [f for row in records for f in row.get("fields", [])]
    seams = []
    # Zero requests the scripted solver clock, sweeping every elastic step.
    print(0, 0, len(sheets), count, sum(len(r.get("seams", [])) for r in records), len(fields),
          sum(len(o.faces) for o in sheets), frames, len(objects), float(writer.render.fps), 0, file=stream)
    for o, row in zip(sheets, records):
        profile = row["profile"]
        profile["shell"] = row.get("thickness", profile["shell"])
        profile["friction"] = row.get("friction", profile["friction"])
        print(len(o.vertices), *(profile[k] for k in ("density", "stretch", "bend", "friction", "shell")),
              row.get("self_distance", 2*profile["shell"]), row.get("self_friction", 0),
              row.get("entrainment", 1), row.get("pressure", 0), *scene.gravity,
              row.get("damping", 150), int(row.get("backface_cull", False)), row.get("air_drag", 0),
              file=stream)
    offset = 0
    for o, row in zip(sheets, records):
        local = rotate(o.orient, o.vertices)
        points = local + o.position
        velocity = o.velocity + np.cross(o.angular_velocity, local)
        pins = row["pins"]
        spring = np.zeros(len(points), dtype="<f4")
        spring[pins] = row.get("pin_springs", 0)
        hard = np.zeros(len(points), bool)
        hard[pins] = spring[pins] == 0
        velocity[hard] = 0
        targets = points[sorted(pins)][None]
        if "pin_targets" in row:
            animated = np.asarray(row.pop("pin_targets"))
            if animated.shape != (frames, len(pins), 3) or not np.allclose(animated[0], points[pins], rtol=0, atol=1e-6):
                raise ValueError("Match the frame count and start pin targets at the mesh positions")
            # The solver consumes goals in ascending vertex order.
            targets = animated[:, np.argsort(pins)]
        fixed.append(targets)
        scales = np.broadcast_arrays(np.ones(len(points)), 1. - np.asarray(row.get("shrink", 0)),
                                     row.get("stretch_scale", 1), row.get("bend_scale", 1))
        np.savetxt(stream, np.column_stack((points, velocity, hard, spring, *scales[1:])),
                   fmt="%.9g " * 6 + "%d" + " %.9g" * 4)
        seams.extend((a+offset, b+offset) for a, b in row.get("seams", []))
        faces.append(o.faces + offset)
        offset += len(points)
        row.update(vertices=len(points), triangles=len(o.faces))
    triangles = np.vstack(faces).astype("<u4")
    np.savetxt(stream, triangles, fmt="%d")
    for seam in seams:
        print(*seam, file=stream)
    for frame in range(frames):
        if frame:
            for row in records:
                print(*(row["wind_" + axis] for axis in "xyz"), *scene.gravity, file=stream)
            for f in fields:
                write_field(stream, f, float(writer.render.fps), frame + 1)
            for points in fixed:
                if points.shape[1]:
                    np.savetxt(stream, points[frame if len(points) > 1 else 0], fmt="%.9g")
        for o in objects.values():
            if not frame:
                print(collider(o), file=stream)
                if o.kind not in ("BOX", "SPHERE"):
                    np.savetxt(stream, o.vertices[o.faces].reshape(-1, 3), fmt="%.9g")
            print(*o.position, *o.orient, file=stream)
    schemas = {"cloth": intent_v2.columns(3, "P:f32x3:m v:f32x3:m/s"),
               "cloth.faces": intent_v2.columns(0, "vertices:u32x3")}
    writer.manifest.update(schemas=schemas, cloth=records,
                           clock=intent_v2.clock(writer.render, writer.scales, frames-1))
    writer.codec.write(path, writer.manifest, {"cloth.faces": {"vertices": triangles}}, {}, [])


def bake(scene, path, frames):
    def run(scene, dest):
        with executable("physika_cloth") as engine:
            source = engine.parent / "scene"
            with source.open("w") as stream:
                prepare(scene, dest, frames, stream)
            result = subprocess.run([engine, source, dest], capture_output=True)
            if result.returncode:
                raise Error("cloth", "gpu" if result.returncode == 77 else "solve",
                            result.stderr.decode(errors="replace").strip(),
                            "Check mesh topology and Metal or Vulkan availability.")
            Take(dest)
    return Take(_export(scene, path, run))
