"""Run after building the physika_vsim_native target."""

import errno
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender/physika"))
import physika_vsim as v


def manifest():
    return dict(
        vsim=1,
        physika=2,
        up="+Z",
        units="SI",
        origin=[0, 0, 0],
        clock=dict(t0="0", spans=[dict(ticks=2, dt="1/10")]),
        seed="18446744073709551615",
        rigid=dict(substeps=2, iterations=10),
        intent=[],
        objects=[],
        slots=[],
        streams={},
        imports=[],
        dense=[],
        prototypes=[],
        schemas={},
        grids={},
        engine=dict(build="", kernels={}, slang=""),
    )


class Codec(unittest.TestCase):
    def test_asset(self):
        self.assertEqual(v.digest(b""), "99aa06d3014798d86001c324468d497f")
        self.assertEqual(
            v.encode_shape(dict(kind="BOX", data=[1, 2, 3])),
            struct.pack("<4I3d3f", 1, 2, 3, 0, -1, -1, -1, 1, 2, 3),
        )
        with tempfile.TemporaryDirectory() as d:
            data = bytes(range(256)) * 8192 + b"tail"
            key = v.digest(data)
            v.write(d, manifest(), {}, {key: data}, [])
            pack = Path(d, "packs/scene.pack")
            self.assertEqual(pack.stat().st_size, 1048580)
            r = v.Reader(d)
            self.assertEqual(r.asset(key), data)
            pack.write_bytes(b"x")
            with self.assertRaises(ValueError):
                r.asset(key)

    def test_invalid_shape(self):
        for shape in [
            dict(kind="EMPTY", axis=-1),
            dict(kind="COMPOUND"),
            dict(kind="CONVEX_HULL"),
            dict(kind="MESH"),
            dict(kind="BOX", data=[1, 2, 0]),
            dict(kind="SPHERE", data=[float("nan")]),
            dict(kind="BOX", data=[1, 2, 3], mean_square=[0, -1, 1]),
        ]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                v.encode_shape(shape)

    def test_rows(self):
        with tempfile.TemporaryDirectory() as d:
            m = manifest()
            m["schemas"]["points"] = [dict(name="P", type="f32x3", unit="m", roles=1)]
            data = struct.pack("<6f", 1, 2, 3, -1, -2, -3)
            v.write(d, m, {"points": {"P": data}}, {}, [])
            scene = json.loads(Path(d, "scene.json").read_bytes())
            self.assertEqual(scene["tables"]["points"]["bounds"], [[-1, -2, -3], [1, 2, 3]])

    def test_published_columns(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            m = manifest()
            m["schemas"]["points"] = [dict(name="P", type="f32x3", unit="m", roles=1)]
            data = struct.pack("<3f", 1, 2, 3)
            v.write(path, m, {"points": {"P": data}}, {}, [])
            scene = v.Reader(path).scene
            (path / "ticks").mkdir()
            tick = dict(
                tick=0,
                time="0",
                tables=scene["tables"],
                grids={},
                lineage={},
                dense=[],
                warnings=["test"],
                knot_h=None,
                event_counts={},
            )
            index = path / "ticks/000000.json"
            index.write_text(json.dumps(tick))
            (path / "packs/000000.pack").touch()
            reader = v.Reader(path)
            self.assertEqual(reader.column(0, "points", "P"), data)
            self.assertEqual(reader.index(0), tick)
            self.assertEqual(reader.column(0, "points", "P"), data)
            self.assertFalse(reader.inspect()["complete"])
            tick["tables"]["points"]["columns"]["P"][0]["pack"] = "000001"
            index.write_text(json.dumps(tick))
            with self.assertRaises(ValueError):
                v.Reader(path)

    def test_tracks_and_retry(self):
        with tempfile.TemporaryDirectory() as d:
            m = manifest()
            m["schemas"] = {n: [dict(name="v0", type="u8", unit="", roles=0)] for n in ("a", "z")}
            samples = [(1, 0.5 + i * 1e-9, n, {"v0": b"x"}) for i, n in enumerate("aza")]
            with self.assertRaises(ValueError):
                v.write(d, m, {}, {}, iter(samples))
            v.write(d, m, {}, {}, reversed(samples[:2]))
            self.assertEqual([t["table"] for t in v.Reader(d).scene["tracks"]], ["a", "z"])
            self.assertEqual(Path(d, "packs/scene.pack").read_bytes(), b"x")

    def test_validation(self):
        with tempfile.TemporaryDirectory() as d:
            m = manifest()
            m["schemas"]["points"] = [dict(name="P", type="f32x3", unit="m", roles=1)]
            data = struct.pack("<3f", 1, 2, 3)
            v.write(d, m, {"points": {"P": data}}, {}, [])
            path = Path(d, "scene.json")
            raw = path.read_bytes()
            for old, new in [
                (b'"count":1', b'"count":2'),
                (b'"bytes":12', b'"bytes":11'),
                (b'"scene"', b'"../bad"'),
                (b'"offset":0', b'"offset":1'),
                (b'"count":1', b'"count":1,"count":1'),
                (b'"count":1', b'"count":1.0'),
                (b'"count":1', b'"count":NaN'),
                (b'"count":1', b'"count":1e999'),
                (b'"points"', b'"bad\\u0000"'),
                (b'"points"', b'"bad\xff"'),
            ]:
                with self.subTest(new=new), self.assertRaises(ValueError):
                    path.write_bytes(raw.replace(old, new))
                    v.Reader(d)
            path.write_bytes(raw)
            (Path(d) / "ticks").mkdir()
            (Path(d) / "ticks/000000.json.tmp").write_text("unfinished")
            (Path(d) / "packs/000000.pack").write_bytes(b"orphan")
            self.assertEqual(list(v.Reader(d).ticks()), [])
            self.assertFalse(v.inspect(d)["complete"])

    def test_lineage_write_error_preserves_errno(self):
        with tempfile.TemporaryDirectory() as d:
            failure = OSError(errno.ENOSPC, "No space left on device")
            with patch.object(Path, "write_bytes", side_effect=failure), self.assertRaises(OSError) as caught:
                v.write(d, manifest(), {}, {}, [])
            self.assertEqual(caught.exception.errno, errno.ENOSPC)
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_invalid_authored_registry_never_published(self):
        a, b = str(1 << 48), str((1 << 48) + 1)
        for parent, slots, piece in [(b, ["a"], "0"), ("0", ["b", "b"], "0"),
                                     ("0", ["missing"], "0"), ("0", ["a"], str(2 << 48))]:
            m = manifest()
            m["streams"] = {"1": "rigid:world/objects"}
            m["objects"] = [
                dict(key="a", name="A", id=a, parent=parent, piece=piece, link="0"),
                dict(key="b", name="B", id=b, parent=a, piece="0", link="0"),
            ]
            m["slots"] = slots
            with self.subTest(parent=parent, slots=slots, piece=piece), tempfile.TemporaryDirectory() as d:
                with self.assertRaises(ValueError):
                    v.write(d, m, {}, {}, [])
                self.assertEqual(list(Path(d).iterdir()), [])

    def test_ancestry(self):
        with tempfile.TemporaryDirectory() as d:
            m = manifest()
            m["streams"] = {"1": "rigid:world/objects", "2": "rigid:world/pieces"}
            ids = [str((1 << 48) + i) for i in range(3)]
            m["objects"] = [
                dict(
                    key=str(i),
                    name="é",
                    id=n,
                    parent=ids[i - 1] if i else "0",
                    piece=str(2 << 48) if i == 2 else "0",
                    link="0",
                )
                for i, n in reversed(list(enumerate(ids)))
            ]
            v.write(d, m, {}, {}, [])
            births = v.Reader(d).scene["lineage"]
            self.assertEqual(births["2"][0]["root"], ids[0])
            self.assertEqual(births["1"][2]["cause"], 1)


if __name__ == "__main__":
    unittest.main()
