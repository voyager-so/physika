# SPDX-License-Identifier: GPL-3.0-or-later
"""Run in factory-startup Blender with --disable-autoexec."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from physika import cache, identity, take
from physika.schema import Error

scene = bpy.context.scene
cube = scene.objects["Cube"]
objects, slots, entries, _ = identity.allocate(scene, [cube], [cube], [])
duplicate = cube.copy()
scene.collection.objects.link(duplicate)
cube.name = 'Renamed "雪"'
updated, ordered, mapping, _ = identity.allocate(scene, [duplicate, cube], [duplicate, cube], [])
assert mapping[cube]["piece"] == entries[cube]["piece"]
assert ordered[0] != slots[0] == ordered[1]
try:
    identity.check_slots(scene, ordered, [cube, duplicate])
except Error as exc:
    assert exc.code == "blender.slot_mismatch"
else:
    raise AssertionError("accepted reordered slots")


class Fixed:
    manifest = dict(objects=objects, slots=slots, up="+Z", units="SI", origin=[0, 0, 0])

    def ticks(self):
        return range(4)

    def column(self, k, table, name):
        assert table == "pieces"
        return {"id": np.array([int(entries[cube]["piece"])], "<u8"),
                "P": np.array([k, .5, -k], "<f4"),
                "orient": np.array([0, 0, 0, (-1)**k], "<f4")}[name].tobytes()


poses = take.motion(Fixed(), scene, [cube], [cube], 4)
with tempfile.TemporaryDirectory() as tmp:
    cache.populate(Path(tmp), 1, 1, np.array([0]), poses, [])
    digest = hashlib.sha256(b"".join((Path(tmp) / str(i)).read_bytes() for i in range(1, 5)))
    assert digest.hexdigest() == "1eb01666ba754b53e0af7bab2e8439437e25e328cf3258042bb925cad8116c29"
    print("PASS BPHYSICS fixed", digest.hexdigest())

from physika import chips, dust, export, physika_vsim
import openvdb

bpy.context.view_layer.objects.active = cube
bpy.ops.rigidbody.object_add()
cube.rigid_body.collision_shape = 'BOX'
scene.render.fps = 24
scene.render.fps_base = 1.001
scene.rigidbody_world.point_cache.frame_end = 4
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "input.vsim"
    export(scene, path, print)
    reader = physika_vsim.Reader(path)
    assert reader.manifest["clock"]["spans"] == [dict(dt="1001/24000", ticks=3)]
    assert reader.manifest["slots"] == slots
    registry = json.dumps(reader.manifest["objects"], separators=(",", ":"))
    assert registry == scene[identity.REGISTRY]
    assert ('"objects":' + registry).encode("ascii") in (path / "manifest.json").read_bytes()
    assert reader.scene["tables"]["pieces"]["count"] == 2
    print("PASS packed scene, deleted piece and fractional rate")


from physika.intent_v2 import Writer

writer = Writer(scene, [cube], [cube], [], [], 1, 4)
positive = writer.shape("CONVEX_HULL", dict(data=(0., 0., 0.)))
negative = writer.shape("CONVEX_HULL", dict(data=(-0., 0., 0.)))
assert positive != negative
assert writer.shape("BOX", dict(data=(1., 1., 1.))) == writer.shape("BOX", dict(data=(1., 1., 1.)))
assert len(writer.assets) == 3
print("PASS signed zero in hull asset identities")


class Effects:
    manifest = dict(intent=[dict(kind="debris", name="Wood")], streams={"4": "debris:Wood/debris"})

    def ticks(self):
        return range(1)

    def index(self, k):
        return dict(grids={"dust.0": dict(count=1)}, tables={"debris": dict(count=int(k == 0))})

    def field(self, k, grid, name):
        if name == "keys":
            return np.array([-8, 0, 8], "<i4").tobytes()
        values = np.zeros((8, 8, 8), "<f4")
        values[1, 2, 3] = .375
        return values.tobytes()

    def column(self, k, table, name):
        if k:
            return b""
        if name == "id":
            return np.array([4 << 48], "<u8").tobytes()
        if name == "material":
            return np.array([1], "<u4").tobytes()
        if name.startswith("rigid.") and name != "rigid.euler":
            return np.array([0 if name == "rigid.first" else 2], "<i8").tobytes()
        return np.array([.5, -.25, .125], "<f4").tobytes()


with tempfile.TemporaryDirectory() as tmp:
    effects = Effects()
    effects.path = Path(tmp)
    folder = effects.path / "vdb/dust.0"
    folder.mkdir(parents=True)
    grid = openvdb.FloatGrid()
    grid.name = "density"
    grid.getAccessor().setValueOn((-5, 2, 9), .375)
    openvdb.write(str(folder / "000000.vdb"), grids=[grid])
    dust.sequence(effects, [Path(tmp)], 1, [dict(voxel=.125)])
    grid = openvdb.read(str(Path(tmp) / "dust_0000001.vdb"), "density")
    assert grid.getAccessor().getValue((-5, 2, 9)) == .375
    assert grid.activeVoxelCount() == 1
    with chips.install(scene, Effects(), 1, 7, 9, Path(tmp) / "test.blend"):
        obj, = chips.generated(scene)
        assert obj["physika_material"] == "wood"
        assert obj.data.attributes["birth"].data[0].value == 7
        path, = Path(tmp).glob("physika_debris_*/*.pc2")
        samples = np.fromfile(path, "<f4", offset=32).reshape(1, 2, 3)
        assert np.all(samples == (.5, -.25, .125))
print("PASS VDB transpose and PC2 debris intervals")


# Explicit ancestry may run opposite to declaration order, including ancestors
# no longer assigned a piece. Reordering links never recycles their sequence.
ancestor = bpy.data.objects.new("Source", None)
parent = bpy.data.objects.new("Shard", None)
child = bpy.data.objects.new("Second generation", None)
parent["physika_origin"] = ancestor
child["physika_origin"] = parent
link_a = bpy.data.objects.new("A", None)
link_b = bpy.data.objects.new("B", None)
_, _, first, _ = identity.allocate(scene, [child], [child], [link_a, link_b])
assert first[child]["parent"] == first[parent]["id"]
assert first[parent]["parent"] == first[ancestor]["id"]
assert first[ancestor]["piece"] == first[parent]["piece"] == "0"
link_a.name = "Renamed link"
_, _, second, _ = identity.allocate(scene, [child], [child], [link_b, link_a])
for obj in (child, parent, ancestor, link_a, link_b):
    for field in ("id", "piece", "link", "key"):
        assert first[obj][field] == second[obj][field]
print("PASS two-level source ancestry and stable link ids")
