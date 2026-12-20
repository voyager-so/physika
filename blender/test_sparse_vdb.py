# SPDX-License-Identifier: GPL-3.0-or-later
"""Run in factory Blender after building the engine and native reader."""
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile

import bpy
import numpy as np
import openvdb as vdb

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / 'blender'), str(root / 'engine/tests')]
import physika
physika._addon = physika
from physika import dust, volume
from scenarios import Link, Piece, World, codec, smoke, write

engine = root / "engine/build" / ("physika_engine.exe" if sys.platform == "win32" else "physika_engine")
world = World((0, 0, -10), 10, 4, 10, 1, 1, 3)
pose = "0 0 2 0 0 0 1 1 1 1"
body = Piece("A", True, 0, "BOX", "1 0 0 0 0 0 0 0 0 1 .4 .5", pose, ".5 .5 .5")
joint = Link("C", "FIXED", "A", "B", 1, 1, 1, 0, pose, area=.024)
with tempfile.TemporaryDirectory() as tmp:
    scene, take, resumed = (Path(tmp) / p for p in ("scene", "take", "resumed"))
    write(scene, world, body, replace(body, name="B", pose="1" + pose[1:]), joint, smoke(.125))
    subprocess.run([engine, scene, take, "--threads", "2", "--checkpoint-every", "1"], check=True)
    subprocess.run([engine, take, resumed, "--threads", "1", "--resume", "1"], check=True)
    reader = codec.Reader(take)
    dust.sequence(reader, [Path(tmp)], 3, [{}])
    for k in reader.ticks():
        grid = vdb.read(str(Path(tmp) / f"dust_{k+1:07}.vdb"), "density")
        keys = np.frombuffer(reader.field(k, "dust.0", "keys"), "<i4").reshape(-1, 3)
        values = np.frombuffer(reader.field(k, "dust.0", "density"), "<f4").astype("<f2")
        assert grid.activeVoxelCount() == np.count_nonzero(values)
        assert grid.transform.voxelSize() == (.125,)*3
        assert grid.saveFloatAsHalf
        accessor = grid.getConstAccessor()
        for row, origin in enumerate(keys):
            for i in range(512):
                xyz = tuple(map(int, origin + (i % 8, (i // 8) % 8, i // 64)))
                assert accessor.getValue(xyz) == values[row*512+i], xyz
        path = Path("vdb/dust.0") / f"{k:06}.vdb"
        assert (take / path).read_bytes() == (resumed / path).read_bytes()
        del accessor, grid
    assert values.any()

    # The final CLI sample exposes vel and private combustion state alongside
    # the public fields. Only the former becomes velocity in the archive.
    fire = Path(tmp) / "fire"
    burner = replace(body, geometry=".01 .01 .01")
    write(fire, replace(world, fps=24, steps=2), burner,
          dict(kind="fire", material="wood", voxel=.1, targets=["A"]))
    output = Path(tmp) / "firetake"
    continued = Path(tmp) / "continued"
    subprocess.run([engine, fire, output, "--threads", "2", "--checkpoint-every", "1"], check=True)
    subprocess.run([engine, output, continued, "--threads", "1", "--resume", "1"], check=True)
    reader = codec.Reader(output)
    reacting = False
    for k in reader.ticks():
        frame = output / "vdb/fire.0" / f"{k:06}.vdb"
        assert frame.read_bytes() == (continued / frame.relative_to(output)).read_bytes()
        grids = {g.name: g for g in vdb.readAll(str(frame))[0]}
        assert set(grids) == {"density", "temperature", "flame", "front", "velocity"}
        reacting |= grids["front"].activeVoxelCount() > 0
        assert grids["temperature"].background == 293
        keys = np.frombuffer(reader.field(k, "fire.0", "keys"), "<i4").reshape(-1, 3)
        for name, grid in grids.items():
            width = 3 if name == "velocity" else 1
            raw = reader.field(k, "fire.0", "vel" if width == 3 else name)
            tiles = np.frombuffer(raw, "<f4").reshape(-1, 8, 8, 8, width)
            if name == "flame":
                tiles = tiles.clip(0, 1)
            for key, tile in zip(keys, tiles, strict=True):
                data = np.empty((8, 8, 8, width), dtype=np.float32)
                grid.copyToArray(data.squeeze(), ijk=tuple(map(int, key)))
                np.testing.assert_array_equal(data.transpose(2, 1, 0, 3), tile.astype(np.float16))
        del grid, grids
    assert len(keys) and reacting

    # No moving walls force subdivision. Advecting a whole frame after
    # one injection leaves the stationary wick cold despite active flame.
    candle = Path(tmp) / "candle"
    wick = replace(body, active=False, geometry=".001 .001 .001")
    # Preserve the original 60 mg/s high-flow stress case.
    write(candle, replace(world, fps=24, steps=1), wick,
          dict(kind="fire", material="candle", voxel=.005, amount=60/3.5, targets=["A"]))
    output = Path(tmp) / "candletake"
    subprocess.run([engine, candle, output, "--threads", "2"], check=True)
    temperature = vdb.read(str(output / "vdb/fire.0/000002.vdb"), "temperature")
    # At four steps the full kick sweeps 5.4 mm from rest, exceeding
    # the 5 mm cell. Even without radiation a 1750 K parcel would cool
    # to this bound over 1/96 s. Eight steps keep the pilot hotter.
    assert temperature.evalMinMax()[1] > 293 + (1750 - 293) * np.exp(-1 / (96 * .3))

    # With the same grid and clock, the nominal wick stays lit and compact.
    # Check the thermal extent directly so exposure cannot hide a tall jet.
    candle = Path(tmp) / "nominal"
    write(candle, replace(world, fps=24, steps=1, last=14), wick,
          dict(kind="fire", material="candle", voxel=.005, targets=["A"]))
    output = Path(tmp) / "nominaltake"
    subprocess.run([engine, candle, output, "--threads", "2"], check=True)
    temperature = vdb.read(str(output / "vdb/fire.0/000013.vdb"), "temperature")
    lo, hi = temperature.evalActiveVoxelBoundingBox()
    field = np.empty(np.subtract(hi, lo) + 1, np.float32)
    temperature.copyToArray(field, ijk=lo)
    hot = np.argwhere(field > 1100)
    assert len(hot) and 2 <= np.ptp(hot[:, 2]) <= 15, temperature.evalMinMax()

    # At 72 Hz a 2000 K contrast requires two kicks. A weight of four
    # and a quarter of the contrast must produce the identical bake.
    profile = dict(physika.schema.expand("fire", "candle", {})["profile"],
                   decay=0, fade=0, burn_limit=1, flame_curl=0)
    fields = []
    for weight in (1, 4):
        source = Path(tmp) / f"particle{weight}"
        output = Path(tmp) / f"result{weight}"
        particle = [0., 0., 2.1, .02, 0., 0., 0., weight]
        flow = dict(target="A", thickness=0, volume=1, inherit=0, normal=0,
                    absolute=0, velocity=0, particles=[particle], tick=1,
                    sample=[0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 293+2000/weight, 0, 1, 0, 0])
        if weight == 4:
            # A particle outside the cage must not change the batch's
            # thermal travel estimate, even at very high weight.
            flow["particles"].append([100., 0., 2.1, .02, 0., 0., 0., 1.e24])
        write(source, replace(world, fps=72, steps=1), wick,
              dict(kind="fire", material="candle", voxel=.01, targets=["A"], profile=profile,
                   bounds=[[-.12, -.12, 1.96], [.12, .12, 2.24]], amount=0, flows=[flow],
                   closed=0, buoyancy=0, heat_lift=1))
        subprocess.run([engine, source, output, "--threads", "2"], check=True)
        frame = output / "vdb/fire.0/000001.vdb"
        assert vdb.read(str(frame), "temperature").evalMinMax()[1] > 293
        fields.append(frame.read_bytes())
    assert fields[0] == fields[1]

    # A jet moves four cells per frame across a one-cell nozzle.
    # The coupled solve must replenish the source between sweeps.
    jet = dict(target="A", thickness=.005, volume=1, inherit=0, normal=0,
               absolute=1, velocity=1,
               sample=[0, 0, 0, .01, .96, 0, 0, 0, 1, 1, 0, 293, 0, 1, 0, 1])
    source, output = Path(tmp) / "jet", Path(tmp) / "jet-take"
    write(source, replace(world, fps=24, steps=1), replace(wick, geometry=".01 .01 .01"),
          dict(kind="fire", material="candle", voxel=.01, targets=["A"], profile=profile,
               bounds=[[-.12, -.12, 1.88], [.12, .12, 2.12]], amount=0, flows=[jet],
               closed=0, buoyancy=0, heat_lift=0))
    subprocess.run([engine, source, output, "--threads", "2"], check=True)
    density = vdb.read(str(output / "vdb/fire.0/000001.vdb"), "density")
    field = np.empty((24, 24, 24), np.float32)
    density.copyToArray(field, ijk=(-12, -12, 188))
    assert field[12, 12, 12] > .5 and field.sum() > 27, (field.sum(), field[12, 12, 12])

    # A particle carries its own speed. An unrelated out-of-cage
    # nozzle must not affect the coupled step count or trip its limit.
    spray = dict(jet, tick=1, particles=[[0., 0., 2., .005, .96, 0., 0., 1.]])
    spray["sample"] = [*jet["sample"]]
    spray["sample"][4] = 0.
    remote = dict(jet, target="B", sample=[*jet["sample"]])
    remote["sample"][4] = 2.e9
    # A subcell additive particle at a corner misses all three
    # staggered face sets, despite overlapping their Cartesian bounds.
    corner = dict(spray, absolute=0, particles=[[.005, .005, 2.005, .0001, 2.e9, 0., 0., 1.]])
    source, output = Path(tmp) / "spray", Path(tmp) / "spray-take"
    write(source, replace(world, fps=24, steps=1), wick, replace(wick, name="B", pose="1" + pose[1:]),
          dict(kind="fire", material="candle", voxel=.01, targets=["A", "B"], profile=profile,
               bounds=[[-.12, -.12, 1.88], [.12, .12, 2.12]], amount=0, flows=[spray, remote, corner],
               closed=0, buoyancy=0, heat_lift=0))
    subprocess.run([engine, source, output, "--threads", "2"], check=True)
    density = vdb.read(str(output / "vdb/fire.0/000001.vdb"), "density")
    density.copyToArray(field, ijk=(-12, -12, 188))
    assert field[12, 12, 12] > .5 and field.sum() > 1.5, (field.sum(), field[12, 12, 12])

    # Projection includes the entire partially clipped tile. A jet
    # reachable in its first row must keep its substeps at the open edge.
    edge = dict(spray, absolute=0, particles=[[.5, .25, 0., .4, 96., 0., 0., 1.]])
    # The closest x face is exactly tangent and has zero velocity weight.
    edge["particles"].append([.5, .375, 0., .375, 2.e11, 0., 0., 1.])
    tracer = dict(spray, velocity=0, particles=[[1., 2., 0., 1., 0., 0., 0., 1.]])
    peaks = []
    for y in (0, 1):
        source, output = Path(tmp) / f"edge{y}", Path(tmp) / f"edge-take{y}"
        write(source, replace(world, fps=24, steps=1), wick,
              dict(kind="fire", material="candle", voxel=1., targets=["A"], profile=profile,
                   bounds=[[-8, y, -8], [7, 7, 7]], amount=0, flows=[edge, tracer],
                   closed=0, buoyancy=0, heat_lift=0))
        subprocess.run([engine, source, output, "--threads", "2"], check=True)
        vel = np.frombuffer(codec.Reader(output).field(1, "fire.0", "vel"), "<f4")
        peaks.append(np.max(np.abs(vel)))
    assert peaks[0] > 1 and np.isclose(*peaks, rtol=.01), peaks

    # The near edge rounds back to x at 2**26. At 2**29, the FP32
    # error margin alone exceeds the tile budget on all three axes.
    for x, particle, bounds in (
        (2**26, [2**26, 0., 2., 2.5], [[2**26+1, -5, -3], [2**26+12, 6, 8]]),
        (2**29, [2**29, 2**29, 2**29, 1.], [[2**29-256]*3, [2**29+256]*3]),
        # The device displacement at x=8 rounds back to the radius.
        (2**28, [-2**28, 0., 0., 2**28], [[8, -4, -4], [15, 4, 4]]),
    ):
        large = dict(flow, absolute=1, particles=[particle + [0., 0., 0., 1]])
        source, output = Path(tmp) / f"large{x}", Path(tmp) / f"large-take{x}"
        write(source, replace(world, fps=72, steps=1), wick,
              dict(kind="fire", material="candle", voxel=1., targets=["A"], profile=profile,
                   bounds=bounds, amount=0, flows=[large], closed=0, buoyancy=0, heat_lift=1))
        subprocess.run([engine, source, output, "--threads", "2"], check=True)
        grid = vdb.read(str(output / "vdb/fire.0/000001.vdb"), "temperature")
        assert grid.evalMinMax()[1] > 293

    # An open high face inside a tile belongs to the next cell. Its
    # independently rounded centre lies two metres beyond the last one.
    source, output = Path(tmp) / "face", Path(tmp) / "face-take"
    x = 2**24
    pulse = dict(flow, velocity=1, particles=[[x+2, 0., 0., 1.25, 4., 0., 0., 1]],
                 sample=[0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 293, 0, 1, 0, 0])
    cloud = dict(pulse, velocity=0, particles=[[x, 0., 0., 1., 0., 0., 0., 1]],
                 sample=[0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 293, 0, 1, 0, 0])
    write(source, replace(world, fps=72, steps=1), wick,
          dict(kind="fire", material="candle", voxel=1., targets=["A"], profile=profile,
               bounds=[[x, -4, -4], [x+2, 4, 4]], amount=0, flows=[cloud, pulse],
               closed=0, buoyancy=0, heat_lift=0))
    subprocess.run([engine, source, output, "--threads", "2"], check=True)
    velocity = np.frombuffer(codec.Reader(output).field(1, "fire.0", "vel"), "<f4")
    assert np.max(np.abs(velocity)) > .001

    # Two FP32 steps past the same radius there is no coverage. A
    # radius-relative margin alone would reserve over a million tiles.
    source, output = Path(tmp) / "outside", Path(tmp) / "outside-take"
    outside = dict(flow, absolute=1, particles=[[-2**28, 0., 0., 2**28, 0., 0., 0., 1]])
    write(source, replace(world, fps=72, steps=1), wick,
          dict(kind="fire", material="candle", voxel=1., targets=["A"], profile=profile,
               bounds=[[64, -4096, -4096], [72, 4096, 4096]], amount=0, flows=[outside],
               closed=0, buoyancy=0, heat_lift=1))
    subprocess.run([engine, source, output, "--threads", "2"], check=True)

material = bpy.data.materials.new("Fire")
group = volume.shader(material, (.08,.065,.05), True, .1)
assert material.cycles.volume_interpolation == 'CUBIC'
assert not any(n.type == 'TEX_NOISE' for n in group.node_tree.nodes)
print("Sparse VDB replay and shader passed")
