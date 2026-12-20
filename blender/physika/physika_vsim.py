# SPDX-License-Identifier: MIT OR Apache-2.0
"""Packed little-endian Physika scenes and takes. No Blender or NumPy dependency."""

import ctypes
from functools import cached_property, lru_cache
import json
import platform
import tempfile
from pathlib import Path
import re
import struct

_BLOCK = 1 << 20
_NATIVE = "physika_vsim_native.bin"


@lru_cache(maxsize=1)
def _native():
    here = Path(__file__).resolve().parent
    if (here / "blender_manifest.toml").is_file() and (here / "bin").is_dir():
        target = {"Darwin": "macos-arm64", "Linux": "linux-x64", "Windows": "windows-x64"}[
            platform.system()
        ]
        here = here / "bin" / target
    elif here.name == "physika" and here.parent.name == "blender":
        here = here.parent.parent / "engine/build"
    lib = ctypes.CDLL(str(here / _NATIVE))
    lib.physika_digest.argtypes = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p
    lib.physika_digest.restype = None
    lib.physika_shape_valid.argtypes = ctypes.c_void_p, ctypes.c_size_t
    lib.physika_shape_valid.restype = ctypes.c_int
    lib.physika_scene_index.argtypes = (ctypes.c_char_p,)
    lib.physika_scene_index.restype = ctypes.c_void_p
    lib.physika_scan.argtypes = ctypes.c_char_p, ctypes.c_int
    lib.physika_scan.restype = ctypes.c_void_p
    lib.physika_columns.argtypes = ctypes.c_char_p, ctypes.c_size_t
    lib.physika_columns.restype = ctypes.c_void_p
    lib.physika_free.argtypes = (ctypes.c_void_p,)
    lib.physika_free.restype = None
    return lib


def _scan(path, fingerprints):
    return _result(_native().physika_scan(str(path).encode(), fingerprints))


def _result(raw):
    return json.loads(_text(raw))


def _text(raw):
    if not raw:
        raise MemoryError("Cannot inspect scene")
    try:
        text = ctypes.string_at(raw)
    finally:
        _native().physika_free(raw)
    if text.startswith(b"!"):
        raise ValueError(text[1:].decode(errors="replace"))
    return text


def digest(buffer):
    """Canonical XXH3-128, shared with the engine."""
    if not isinstance(buffer, bytes):
        buffer = bytes(memoryview(buffer))
    result = (ctypes.c_ubyte * 16)()
    _native().physika_digest(buffer, len(buffer), result)
    return bytes(result).hex()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash(value):
    _require(re.fullmatch("[0-9a-f]{32}", value), "Invalid hash")
    return bytes.fromhex(value)


_KINDS = ("EMPTY", "BOX", "SPHERE", "CAPSULE", "CYLINDER", "CONVEX_HULL", "MESH", "COMPOUND")
_SHAPE_HEADER = struct.Struct("<4I3d")


def box_half_extents(data):
    """Return local half dimensions only for analytic collision boxes."""
    kind, _, count, children, *_ = _SHAPE_HEADER.unpack_from(data)
    if kind == _KINDS.index("BOX") and count == 3 and not children:
        return struct.unpack_from("<3f", data, _SHAPE_HEADER.size)


def encode_shape(shape):
    kind = _KINDS.index(shape["kind"])
    data = shape.get("data", ())
    children = shape.get("children", ())
    axis = shape.get("axis", 2)
    _require(0 <= axis <= 2, "Invalid shape axis")
    mean = shape.get("mean_square", (-1,) * 3)
    result = bytearray(_SHAPE_HEADER.pack(kind, axis, len(data), len(children), *mean))
    result.extend(struct.pack(f"<{len(data)}f", *data))
    for c in children:
        _require(
            [len(c[k]) for k in ("P", "orient", "scale")] == [3, 4, 3],
            "Invalid child",
        )
        result.extend(
            struct.pack("<16s11f", _hash(c["shape"]), *c["P"], *c["orient"], *c["scale"], c["margin"])
        )
    data = bytes(result)
    _require(_native().physika_shape_valid(data, len(data)), "Invalid collision shape")
    return data


def _stride(t):
    base, _, lanes = t.partition("x")
    _require(lanes in ("", "2", "3", "4") or t == "f32x9", "Invalid lanes")
    return {"u8": 1, "u32": 4, "i32": 4, "u64": 8, "i64": 8, "f32": 4}[base] * int(lanes or 1)


def _table_hash(count, columns):
    data = bytearray(struct.pack("<Q", count))
    for name in sorted(columns):
        refs = columns[name]
        key = name.encode()
        data.extend(struct.pack("<I", len(key)) + key + struct.pack("<Q", sum(r["bytes"] for r in refs)))
        for r in refs:
            data.extend(_hash(r["hash"]))
    return digest(data)


class _Pack:
    def __init__(self, file):
        self.file = file
        self.catalog = {}

    def blocks(self, data):
        data = memoryview(data).cast("B") if memoryview(data).nbytes else b""
        refs = []
        for offset in range(0, len(data), _BLOCK):
            chunk = data[offset : offset + _BLOCK]
            key = digest(chunk)
            if key not in self.catalog:
                self.catalog[key] = dict(
                    hash=key, pack="scene", offset=self.file.tell(), bytes=len(chunk)
                )
                self.file.write(chunk)
            refs.append(self.catalog[key])
        return refs

    def table(self, schema, columns, track=False):
        strides = {c["name"]: _stride(c["type"]) for c in schema}
        _require(len(strides) == len(schema) and columns.keys() == strides.keys(), "Schema mismatch")
        count = None
        refs = {}
        for name in sorted(columns):
            n, remainder = divmod(memoryview(columns[name]).nbytes, strides[name])
            _require(not remainder and n < 2**32 and count in (None, n), "Column length mismatch")
            count = n
            refs[name] = self.blocks(columns[name])
        result = dict(count=count or 0, columns=refs)
        if not track:
            bounds = None
            if count and "P" in columns:
                p = memoryview(columns["P"]).cast("B").cast("f")
                _require(len(p) == 3 * count, "Invalid P")
                bounds = [[f(p[i::3]) for i in range(3)] for f in (min, max)]
            result.update(bounds=bounds, hash=_table_hash(count or 0, refs))
        return result


class Encoded:
    """Freeze a JSON value shared by the host registry and the manifest."""
    def __init__(self, value):
        self.text = json.dumps(value, allow_nan=False, separators=(",", ":"))


def _dump(path, data):
    temp = path.with_suffix(".tmp")

    # dumps uses the accelerated encoder. Write one stream at a time so
    # the encoded object dictionary and all birth spans never coexist.
    def encode(value):
        return value.text if isinstance(value, Encoded) else Encoded(value).text

    with temp.open("w", encoding="ascii") as out:
        out.write("{")
        for i, (key, value) in enumerate(data.items()):
            if i:
                out.write(",")
            out.write(encode(key) + ":")
            if key != "lineage":
                out.write(encode(value))
                continue
            out.write("{")
            for j, (stream, rows) in enumerate(value.items()):
                if j:
                    out.write(",")
                out.write(encode(str(stream)) + ":" + encode(rows))
            out.write("}")
        out.write("}")
    temp.replace(path)


def write(path, manifest, tables, assets, tracks):
    """Write a fresh scene. Columns are packed buffers. Tracks are (tick, frac, table, columns)."""
    path = Path(path)
    manifest = dict(manifest)
    path.mkdir(parents=True, exist_ok=True)
    _require(not any(path.iterdir()), "Scene directory must be empty")
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        stage = Path(tmp)
        _write(stage, manifest, tables, assets, tracks)
        moved = []
        try:
            for name in ("packs", "manifest.json", "scene.json"):
                (stage / name).rename(path / name)
                moved.append(name)
        except OSError:
            for name in reversed(moved):
                (path / name).rename(stage / name)
            raise


def _write(path, manifest, tables, assets, tracks):
    lineage = manifest.pop("lineage", None)
    (path / "packs").mkdir()
    tmp = path / "packs/scene.tmp"
    scene = dict(tables={}, assets={}, tracks=[], lineage=lineage)
    with tmp.open("wb") as file:
        pack = _Pack(file)
        for name in sorted(tables):
            scene["tables"][name] = pack.table(manifest["schemas"][name], tables[name])
        for key in sorted(assets):
            _require(key == digest(assets[key]), "Asset hash mismatch")
            scene["assets"][key] = pack.blocks(assets[key])
        # Pack each sample as it arrives. Sort only its small descriptors.
        seen = set()
        for k, frac, name, cols in tracks:
            _require(0 <= frac <= 1 and (k or not frac), "Invalid fraction")
            frac = struct.unpack("<f", struct.pack("<f", frac))[0]
            _require(
                type(k) is int and k >= 0 and (k, frac, name) not in seen and name not in tables,
                "Invalid track",
            )
            seen.add((k, frac, name))
            scene["tracks"].append(
                dict(tick=k, frac=frac, table=name, **pack.table(manifest["schemas"][name], cols, True))
            )
    scene["tracks"].sort(key=lambda r: (r["tick"], r["frac"], r["table"]))
    tmp.replace(path / "packs/scene.pack")
    _dump(path / "manifest.json", manifest)
    if lineage is None:
        del scene["lineage"]
    _dump(path / "scene.json", scene)
    if lineage is None:
        # Keep filesystem writes in Python so disk, quota and file-size
        # failures retain their errno through the Blender resource handler.
        index = _text(_native().physika_scene_index(str(path).encode()))
        (path / "scene.json").write_bytes(index)
    else:
        _scan(path, True)


def inspect(path):
    """Summarize a scene or take from indexes alone."""
    return _scan(Path(path), False)


class _Columns:
    def _read(self, refs, k):
        chunks = []
        for r in refs:
            pack = r["pack"]
            _require(
                pack == "scene"
                or (pack.isascii() and pack.isdigit() and int(pack) <= k and pack == f"{int(pack):06d}"),
                "Invalid pack",
            )
            _require(0 < r["bytes"] <= _BLOCK and r["offset"] >= 0, "Invalid block")
            with (self.path / f"packs/{pack}.pack").open("rb") as file:
                file.seek(r["offset"])
                data = file.read(r["bytes"])
            _require(len(data) == r["bytes"] and digest(data) == r["hash"], "Damaged block")
            chunks.append(data)
        return b"".join(chunks)

    def column(self, k, table, name):
        return self._read(self._frame(k)["tables"][table]["columns"][name], k)


class PublishedColumns(_Columns):
    """Read a local engine's atomically published ticks in order.

    Check each block as it is consumed. Before accepting the result, validate
    the complete take against the exact index bytes used during the bake.
    """

    def __init__(self, path, progress):
        self.path = Path(path)
        self._progress = iter(progress)
        self._seen = {}
        self._last = None

    def _frame(self, k):
        if self._last is None or self._last["tick"] != k:
            _require(k == len(self._seen) and next(self._progress, None) == k, "Missing liquid frame")
            name = f"ticks/{k:06d}.json"
            raw = (self.path / name).read_bytes()
            self._seen[name] = digest(raw)
            self._last = _result(_native().physika_columns(raw, len(raw)))
            _require(self._last["tick"] == k, "Wrong liquid frame")
        return self._last

    def column(self, k, table, name):
        # The final schema scan has not run yet. Report malformed locations
        # through the same bake error path as a damaged block.
        try:
            return super().column(k, table, name)
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
            raise ValueError(f"Invalid {table}.{name} at tick {k}") from error

    def finish(self):
        _require(next(self._progress, None) is None, "Unexpected liquid frame")
        checked = _scan(self.path, True)
        _require(len(checked) == len(self._seen)+2 and self._seen.items() <= checked.items(),
                 "Liquid take changed during bake")


class Reader(_Columns):
    """Read individual columns without assembling a whole frame."""

    def __init__(self, path):
        self.path = Path(path)
        self._checked = _scan(self.path, True)
        self.manifest = self._json("manifest.json")
        self._scene = None
        self._last = None

    def _json(self, name, *, columns=False):
        raw = (self.path / name).read_bytes()
        _require(digest(raw) == self._checked[name], "Index changed after validation")
        if columns:
            return _result(_native().physika_columns(raw, len(raw)))
        return json.loads(raw)

    @property
    def scene(self):
        if self._scene is None:
            self._scene = self._json("scene.json")
        return self._scene

    def inspect(self):
        return inspect(self.path)

    def ticks(self):
        return iter(range(len(self._checked) - 2))

    def index(self, k):
        return self._frame(k, columns=False)

    def _frame(self, k, *, columns=True):
        _require(type(k) is int and 0 <= k < len(self._checked) - 2, "Unpublished tick")
        if (
            self._last is None
            or self._last["tick"] != k
            or (not columns and "lineage" not in self._last)
        ):
            self._last = self._json(f"ticks/{k:06d}.json", columns=columns)
        return self._last

    def field(self, k, grid, name):
        row = self._frame(k)["grids"][grid]
        return self._read(row["keys"] if name == "keys" else row["fields"][name], k)

    @cached_property
    def _liquid_exclusions(self):
        keys = {r["targets"][0] for r in self.manifest["intent"] if r["kind"] == "liquid"}
        return {int(o["piece"]) for o in self.manifest["objects"] if o["key"] in keys}

    @cached_property
    def _collision_boxes(self):
        return {}

    def box_instances(self, tick):
        """Yield poses, scales and half extents of collision boxes."""
        if "pieces" not in self.manifest["schemas"]:
            return

        def read(key, fmt):
            return struct.iter_unpack("<"+fmt, self.column(tick, "pieces", key))

        sizes = self._collision_boxes
        for (key,), (flags,), (proto,), scale, p, q in zip(
            read("id", "Q"), read("flags", "I"), read("proto", "I"),
            read("scale", "3f"), read("P", "3f"), read("orient", "4f"), strict=True
        ):
            if not flags & 1 or key in self._liquid_exclusions:
                continue
            asset = self.manifest["prototypes"][proto]["collision"]
            if asset not in sizes:
                sizes[asset] = box_half_extents(self.asset(asset)) if asset else None
            if sizes[asset] is not None:
                yield p, q, scale, sizes[asset]

    def asset(self, key):
        data = self._read(self.scene["assets"][key], -1)
        _require(digest(data) == key, "Damaged asset")
        return data
