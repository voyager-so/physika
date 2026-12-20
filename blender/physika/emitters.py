# SPDX-License-Identifier: MIT OR Apache-2.0
"""SI samples for the sparse pyro emitter pass. No Blender dependencies."""
from dataclasses import dataclass
from math import ceil, floor, isfinite
from struct import Struct

_SAMPLE = Struct("<16f")
_MODES = ("INFLOW", "GEOMETRY", "OUTFLOW")


@dataclass(frozen=True)
class EmitterSample:
    position: tuple
    radius: float
    velocity: tuple
    begin: float
    end: float
    density: float = 0.
    fuel: float = 0.
    temperature: float = 293.
    flame: float = 0.
    mask: float = 1.
    mode: str = "INFLOW"

    def pack(self, voxel):
        """Normalise the compact kernel over cell centres before clipping."""
        if len(self.position) != 3 or len(self.velocity) != 3:
            raise ValueError("Expected three position and velocity components")
        mode = _MODES.index(self.mode)
        raw = _SAMPLE.pack(*self.position, self.radius, *self.velocity, self.begin, self.end,
                           self.density, self.fuel, self.temperature, self.flame, self.mask, mode, 1.)
        words = _SAMPLE.unpack(raw)
        if not all(map(isfinite, words)) or not isfinite(voxel) or voxel <= 0:
            raise ValueError("Expected finite source data and positive voxel spacing")
        if words[8] < words[7] or (mode != 1 and words[8] == words[7]):
            raise ValueError("Invalid emission interval at float32 precision")
        if min(words[9:14]) < 0 or words[13] > 1:
            raise ValueError("Invalid emission amount or mask")
        radius = words[3] / voxel
        if radius <= 0:
            raise ValueError("Expected positive emitter radius")
        axes = [[(i-x)**2 for i in range(ceil(x-radius), floor(x+radius)+1)]
                for x in (v/voxel for v in words[:3])]
        r2 = radius**2
        total = sum((1-(x+y+z)/r2)**2 for x in axes[0] for y in axes[1]
                    for z in axes[2] if x+y+z < r2)
        if not total:
            raise ValueError("Emitter misses cell centres. Increase radius or reduce voxel spacing.")
        return _SAMPLE.pack(*words[:-1], 1/total)
