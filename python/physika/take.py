# SPDX-License-Identifier: MIT OR Apache-2.0
from functools import cached_property
from pathlib import Path

from physika_vsim import Reader, inspect as inspect_indexes
from .publish import _export, _publish
from .schema import Error, public


@public("resume", "Use a saved tick of a trusted take from the same build.")
def resume(source, path, *, tick, threads=None, checkpoint_every=None):
    from .scene import solve

    if type(tick) is not int or tick < 0 or not (Path(source) / "checkpoints" / f"{tick:06d}.json").is_file():
        raise Error("cli", "resume", "Missing checkpoint.", "Select a saved tick.", path="tick")
    return solve(source, path, threads, checkpoint_every, tick)


def inspect_take(path):
    """Read indexes once, including standalone cloth declarations when present."""
    import json

    report = inspect_indexes(path)
    if "cloth" in report["schemas"]:
        manifest = json.loads((Path(path) / "manifest.json").read_bytes())
        if "cloth" in manifest:
            report.update(modules=["cloth"], intent=manifest["cloth"])
    return report


class Take(Reader):
    def inspect(self):
        return inspect_take(self.path)

    def poses(self, tick):
        """Map visible piece IDs to (XYZ position, XYZW quaternion)."""
        if "cloth" in self.manifest:
            return {}
        poses = {
            int(i): (p, q)
            for i, p, q, flags in zip(
                self.array(tick, "pieces", "id", "<u8"),
                self.array(tick, "pieces", "P", width=3),
                self.array(tick, "pieces", "orient", width=4),
                self.array(tick, "pieces", "flags", "<u4"),
                strict=True,
            )
            if flags & 1 and int(i) not in self._domains
        }
        if "impact.poses" in self.manifest["schemas"]:
            poses.update(
                {
                    int(i): (p, q)
                    for i, p, q in zip(
                        self.array(tick, "impact.poses", "id", "<u8"),
                        self.array(tick, "impact.poses", "P", width=3),
                        self.array(tick, "impact.poses", "orient", width=4),
                        strict=True,
                    )
                }
            )
        return poses

    @property
    def fps(self):
        from fractions import Fraction

        (span,) = self.manifest["clock"]["spans"]
        return float(1 / Fraction(span["dt"]))

    def array(self, tick, table, name, dtype="<f4", width=1):
        import numpy as np

        values = np.frombuffer(self.column(tick, table, name), dtype)
        return values.reshape(-1, width) if width > 1 else values

    def meshes(self):
        import numpy as np
        import struct
        from functools import lru_cache

        @lru_cache(None)
        def geometry(index):
            key = self.manifest["prototypes"][index]["mesh"]
            if not key:
                raise ValueError("Export requires render meshes from a standalone scene")
            raw = self.asset(key)
            n, t = struct.unpack_from("<II", raw)
            return (
                np.frombuffer(raw, "<f4", 3 * n, 8).reshape(-1, 3),
                np.frombuffer(raw, "<u4", 3 * t, 8 + 12 * n).reshape(-1, 3),
            )

        if "cloth" in self.manifest:
            return
        names = {int(o["piece"]): o["name"] for o in self.manifest["objects"]}
        for i, proto, flags in zip(
            self.array(0, "pieces", "id", "<u8"),
            self.array(0, "pieces", "proto", "<u4"),
            self.array(0, "pieces", "flags", "<u4"),
            strict=True,
        ):
            if flags & 1 and int(i) not in self._domains:
                yield int(i), (names[int(i)], *geometry(proto))

    @cached_property
    def _cloth_faces(self):
        """Triangle indices into the concatenated cloth position column."""
        import numpy as np

        refs = self.scene["tables"]["cloth.faces"]["columns"]["vertices"]
        return np.frombuffer(self._read(refs, -1), "<u4").reshape(-1, 3)

    def cloth_faces(self):
        return self._cloth_faces

    @cached_property
    def liquids(self):
        return [r for r in self.manifest["intent"] if r["kind"] == "liquid"]

    @cached_property
    def _domains(self):
        return self._liquid_exclusions

    def _phase(self, tick, table):
        if any(c["name"] == "liquid.phase" for c in self.manifest["schemas"][table]):
            return self.array(tick, table, "liquid.phase", "<u4")

    def liquid_points(self, tick):
        """Yield (name, phase, positions, velocities, radii, IDs) for each particle layer."""
        from .liquid_surface import particle_radii

        for i, row in enumerate(self.liquids):
            table = f"liquid.{i}"
            phase = self._phase(tick, table)
            if phase is None:
                continue
            xyz = self.array(tick, table, "P", width=3)
            velocity = self.array(tick, table, "v", width=3)
            ids = self.array(tick, table, "liquid.id", "<u8")
            for value, label in enumerate(("spray", "foam", "bubbles"), 1):
                mask = phase == value
                weight = (self.array(tick, table, "liquid.weight")[mask] if value == 1
                          else -self.array(tick, table, "liquid.area")[mask])
                radii = particle_radii(weight, row["voxel"])
                yield row["name"], label, xyz[mask], velocity[mask], radii, ids[mask]

    def surfaces(self, tick):
        """Named world-space triangle meshes, in declaration order."""
        import numpy as np
        from .liquid_surface import box_colliders, surface

        solids = box_colliders(self, tick) if self.liquids else ()
        for i, row in enumerate(self.liquids):
            table = f"liquid.{i}"
            xyz = self.array(tick, table, "P", width=3)
            weight = self.array(tick, table, "liquid.weight")
            phase = self._phase(tick, table)
            if phase is not None:
                bulk = phase == 0
                xyz, weight = xyz[bulk], weight[bulk]
            if not len(xyz):
                yield row["name"], xyz, np.empty((0, 3), "<i4")
                continue
            points, faces, *_ = surface(np.column_stack((xyz, weight)), row["voxel"], bounds=row.get("bounds"), solids=solids)
            yield row["name"], points, faces
        if "cloth" in self.manifest:
            points = self.array(tick, "cloth", "P", width=3)
            faces = self.cloth_faces()
            v = f = 0
            for sheet in self.manifest["cloth"]:
                nv, nf = sheet["vertices"], sheet["triangles"]
                yield sheet["name"], points[v:v+nv], faces[f:f+nf] - v
                v += nv
                f += nf

    def frames(self):
        """Stream births, visible transforms and live chips including settled chips."""
        import numpy as np
        from .intent_v2 import impact_births

        chips = {}
        for k in self.ticks():

            def read(table, name, dtype="<f4", width=3):
                return self.array(k, table, name, dtype, width)

            if "cloth" in self.manifest:
                yield k, {}, {}, {}
                continue
            births = dict(self.meshes()) if not k else {}
            poses = self.poses(k)
            if "impact.births" in self.manifest["schemas"]:
                for i, (_, _, vertices, faces) in impact_births(self, k):
                    if i in poses:  # A shard can retire in its birth tick.
                        births[i] = ("Shard", vertices, faces[:, 1:].copy())
            for i, p, angles, scale, material in zip(
                read("debris", "id", "<u8", 1),
                read("debris", "P"),
                read("debris", "rigid.euler"),
                read("debris", "scale"),
                read("debris", "material", "<u4", 1),
            ):
                chips[int(i)] = (p, angles, scale, int(material))
            yield k, births, poses, chips.copy()

    @public("export", "Choose a fresh directory and a volume take.")
    def export_vdb(self, path):
        """Export one numbered VDB sequence per smoke or fire grid."""
        from tempfile import TemporaryDirectory
        import re
        import shutil

        target = Path(path).absolute()
        grids = [name for name in self.manifest["grids"] if re.fullmatch(r"(dust|fire)[.][0-9]+", name)]
        if not grids:
            raise ValueError("No volume grids in this take")
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / "vdb"
            for name in grids:
                folder = staged / name
                folder.mkdir(parents=True)
                for k in self.ticks():
                    source = self.path / "vdb" / name / f"{k:06}.vdb"
                    shutil.copyfile(source, folder / f"{k+1:07}.vdb")
            _publish(staged, target)
        return target

    @public("export", "Use a standalone take, install the format dependencies and choose a fresh path.")
    def export(self, path):
        from . import formats, gltf, vat

        suffix = Path(path).suffix
        if suffix not in (".usd", ".usda", ".usdc", ".abc", ".glb", ".vat"):
            raise ValueError("Choose .usd, .usda, .usdc, .abc, .glb or .vat. "
                             "For volumes use take.export_vdb(directory).")
        if suffix in (".glb", ".vat") and self.liquids:
            raise ValueError("Choose Alembic or USD for changing liquid topology")
        if suffix == ".glb" and "cloth" in self.manifest:
            raise ValueError("GLB animation tracks are rigid only. "
                             "Use take.export('flag.vat') or --vat flag.vat for cloth. "
                             "Play mesh.glb with the textures and a VAT shader.")
        if suffix == ".vat" and "cloth" in self.manifest:
            return _export(self, path, vat.write_sheet)
        writer = {".abc": formats.alembic, ".glb": gltf.write, ".vat": vat.write}.get(suffix, formats.usd)
        return _export(self, path, writer)
