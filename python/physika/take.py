# SPDX-License-Identifier: MIT OR Apache-2.0
from pathlib import Path

from physika_vsim import Reader
from .schema import Error, public


@public("resume", "Use a saved tick of a trusted take from the same build.")
def resume(source, path, *, tick, threads=None, checkpoint_every=None):
    from .scene import solve

    if type(tick) is not int or tick < 0 or not (Path(source) / "checkpoints" / f"{tick:06d}.json").is_file():
        raise Error("cli", "resume", "Missing checkpoint.", "Select a saved tick.", path="tick")
    return solve(source, path, threads, checkpoint_every, tick)


class Take(Reader):
    def poses(self, tick):
        """Map visible piece IDs to (XYZ position, XYZW quaternion)."""
        poses = {
            int(i): (p, q)
            for i, p, q, flags in zip(
                self.array(tick, "pieces", "id", "<u8"),
                self.array(tick, "pieces", "P", width=3),
                self.array(tick, "pieces", "orient", width=4),
                self.array(tick, "pieces", "flags", "<u4"),
                strict=True,
            )
            if flags & 1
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

        names = {int(o["piece"]): o["name"] for o in self.manifest["objects"]}
        for i, proto, flags in zip(
            self.array(0, "pieces", "id", "<u8"),
            self.array(0, "pieces", "proto", "<u4"),
            self.array(0, "pieces", "flags", "<u4"),
            strict=True,
        ):
            if flags & 1:
                yield int(i), (names[int(i)], *geometry(proto))

    def frames(self):
        """Stream births, visible transforms and live chips including settled chips."""
        import numpy as np
        from .intent_v2 import impact_births

        chips = {}
        for k in self.ticks():

            def read(table, name, dtype="<f4", width=3):
                return self.array(k, table, name, dtype, width)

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

    @public("export", "Use a standalone take, install the format dependencies and choose a fresh path.")
    def export(self, path):
        from tempfile import TemporaryDirectory
        from . import formats

        target = Path(path).absolute()
        if target.is_symlink() or target.exists():
            raise FileExistsError(target)
        if target.suffix not in (".usd", ".usda", ".usdc", ".abc"):
            raise ValueError("Choose .usd, .usda, .usdc or .abc")
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            writer = formats.alembic if target.suffix == ".abc" else formats.usd
            writer(self, staged)
            _publish(staged, target)
        return target


def _publish(staged, target):
    """Atomically move the complete file into a vacant name on the same volume."""
    import os
    import sys

    if sys.platform == "win32":
        # Windows rename is exclusive. POSIX rename replaces existing files.
        staged.rename(target)
        return

    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    source, destination = os.fsencode(staged), os.fsencode(target)
    if sys.platform == "darwin":
        rename_excl = 4
        result = libc.renamex_np(source, destination, rename_excl)
    else:
        at_fdcwd, rename_noreplace = -100, 1
        result = libc.renameat2(at_fdcwd, source, at_fdcwd, destination, rename_noreplace)
    if result:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), target)
