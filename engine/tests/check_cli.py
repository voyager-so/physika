"""Black-box ABI 2 CLI checks. Pass the built engine and optionally a same-build main motion file."""
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

engine = Path(sys.argv[1]).resolve()
source = Path(__file__).with_name("break.vsim")


def run(*args, code=0):
    p = subprocess.run([engine, *args], capture_output=True, text=True, encoding="utf8", timeout=30)
    assert p.returncode == code, p
    if code:
        assert p.stderr.startswith("ERROR ") and json.loads(p.stderr[6:])["ok"] is False, p
    return p.stdout


def inspect(path):
    return json.loads(run("inspect", path, "--json"))


def poses(path):
    # Compare only the recorded (active) row, XYZ then XYZW.
    motion = bytearray(struct.pack("<ii", 3, 1))
    for file in sorted((path / "ticks").glob("*.json")):
        pieces = json.loads(file.read_bytes())["tables"]["pieces"]["columns"]
        for column, size in (("P", 12), ("orient", 16)):
            ref, = pieces[column]
            with (path / "packs" / (ref["pack"] + ".pack")).open("rb") as pack:
                pack.seek(ref["offset"])
                motion.extend(pack.read(size))
    return motion


@contextmanager
def affinity(cpus):
    """Children started inside run on these CPUs only; yields the CPUs allowed now, or None on macOS."""
    if hasattr(os, "sched_setaffinity"):
        # Linux: pid 0 is the calling thread, which the child inherits from.
        before = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, cpus or before)
        try:
            yield cpus or before
        finally:
            os.sched_setaffinity(0, before)
    elif os.name == "nt":
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # A nonzero primary mask can also describe just one of several groups.
        if kernel32.GetActiveProcessorGroupCount() > 1:
            yield None
            return
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                                    ctypes.POINTER(ctypes.c_size_t))
        kernel32.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        me = kernel32.GetCurrentProcess()
        assert kernel32.GetProcessAffinityMask(me, ctypes.byref(process), ctypes.byref(system))
        if not process.value:  # A process spanning groups has no single affinity mask.
            yield None
            return
        before = [cpu for cpu in range(64) if process.value >> cpu & 1]
        if cpus:
            assert kernel32.SetProcessAffinityMask(me, sum(1 << cpu for cpu in cpus)), ctypes.get_last_error()
        try:
            yield cpus or before
        finally:
            if cpus:
                assert kernel32.SetProcessAffinityMask(me, process.value)
    else:
        yield None


def default_threads(root, reference):
    def bake(name):
        target = root / name
        lines = run(source, target).splitlines()
        assert poses(target) == reference
        return json.loads(lines[-1][5:])["threads"]

    unrestricted = bake("default")
    with affinity(None) as cpus:
        if cpus is None:
            return
    assert 1 <= unrestricted <= len(cpus), (unrestricted, cpus)
    for count in range(1, min(2, len(cpus)) + 1):
        with affinity(cpus[:count]):
            threads = bake(f"affinity-{count}")
        assert threads == min(count, unrestricted), (threads, cpus[:count], unrestricted)


def windows_publication(root):
    import _winapi
    import msvcrt

    # The Blender CLI still replaces .blend files using these helpers.
    target = root / "out.blend"
    staged = root / "new.blend"
    target.write_bytes(b"old")
    staged.write_bytes(b"new")
    with target.open("rb") as reader:
        run("--check-replacement", target, code=1)
        assert reader.read() == target.read_bytes() == b"old"

    # GENERIC_READ, SHARE_READ | SHARE_WRITE | SHARE_DELETE, OPEN_EXISTING.
    handle = _winapi.CreateFile(str(target), 0x80000000, 7, 0, 3, 0, 0)
    with os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb") as reader:
        run("--check-replacement", target)
        run("--publish", staged, target)
        assert reader.read() == b"old" and target.read_bytes() == b"new"
        assert not staged.exists()


def check(root):
    if os.name == "nt":
        windows_publication(root)
    reference = Path(sys.argv[2]).read_bytes() if len(sys.argv) > 2 else None
    for threads in ("1", "8"):
        output = root / ("take 東京 " + threads)
        lines = run(source, output, "--threads", threads).splitlines()
        assert lines[:-1] == [f"PROGRESS {i} 3" for i in range(1, 4)]
        assert lines[-1].startswith("DONE ")
        report = json.loads(lines[-1][5:])
        assert report["ok"] and report["broken"] == 1 and report["last_tick"] == 2
        take = inspect(output)
        assert take["complete"] and take["report"] == report and take["engine"]["build"]
        assert take["scene"]["lineage"] == json.loads((source / "scene.json").read_bytes())["lineage"]
        assert take["ticks"][0]["lineage"] == {}
        assert take["ticks"][1]["event_counts"]["0"] == 1
        motion = poses(output)
        assert len(motion) == 92 and (reference is None or motion == reference)
        reference = motion
        run(source, output, code=1)
        assert inspect(output) == take
    saved = root / "saved"
    run(source, saved, "--threads", "1", "--checkpoint-every", "1")
    resumed = root / "continued"
    assert run(saved, resumed, "--resume", "1", "--threads", "4").startswith("PROGRESS 3 3")
    assert inspect(resumed)["complete"] and poses(resumed) == reference
    assert (saved / "ticks/000002.json").read_bytes() == (resumed / "ticks/000002.json").read_bytes()
    manifest = saved / "manifest.json"
    doc = json.loads(manifest.read_bytes())
    doc["clock"]["spans"][0]["ticks"] = 4
    manifest.write_text(json.dumps(doc))
    extended = root / "extended"
    run(saved, extended, "--resume", "2")
    assert inspect(extended)["last_tick"] == 4
    manifest.write_text(json.dumps(dict(doc, gravity=[0, 0, -2])))
    run(saved, root / "changed", "--resume", "1", code=1)
    manifest.write_text(json.dumps(doc))
    (saved / "packs/checkpoint-000001.pack").write_bytes(b"damaged")
    run(saved, root / "damaged", "--resume", "1", code=1)
    # A module may emit on initialization. Its first id follows the scene
    # stream immediately. Replaying an authored range would duplicate ids.
    tick = output / "ticks/000000.json"
    frame = json.loads(tick.read_bytes())
    base = take["scene"]["lineage"]["3"]
    birth = dict(base[-1], first=str(int(base[-1]["first"]) + 1), cause=1)
    frame["lineage"] = {"3": [birth]}
    tick.write_text(json.dumps(frame), encoding="utf8")
    assert inspect(output)["ticks"][0]["lineage"] == frame["lineage"]
    frame["lineage"] = {"3": base}
    tick.write_text(json.dumps(frame), encoding="utf8")
    run("inspect", output, "--json", code=1)
    default_threads(root, reference)
    run(source, root / "bad", "--threads", "0", code=1)
    invalid = root / "invalid"
    shutil.copytree(source, invalid)
    (invalid / "packs/scene.pack").write_bytes(b"")
    run(invalid, root / "truncated", code=1)
    run(source, root / "truncated")

    if os.name == "posix":
        # Wait for publication before interrupting. Every indexed tick must inspect.
        long = root / "long"
        shutil.copytree(source, long)
        file = long / "manifest.json"
        m = json.loads(file.read_bytes())
        m["clock"]["spans"][0]["ticks"] = 10000
        file.write_text(json.dumps(m))
        output = root / "partial"
        with subprocess.Popen([engine, long, output, "--threads", "1"], stdout=subprocess.PIPE) as p:
            assert p.stdout.readline() == b"PROGRESS 1 10001\n"
            p.send_signal(signal.SIGINT)
            p.communicate(timeout=10)
            assert p.returncode == 2
        take = inspect(output)
        assert (output / "checkpoints" / f'{take["last_tick"]:06}.json').is_file()
        assert take["report"]["cancelled"] and not take["complete"]
        assert take["last_tick"] == take["report"]["last_tick"] >= 0


with TemporaryDirectory() as temp:
    check(Path(temp))

# Multiple requests share one process but no world state. A live export
# interrupted before the path arrives must not create an output directory.
with TemporaryDirectory() as tmp:
    base = Path(tmp)
    fresh = base / "fresh"
    run(source, fresh)
    def field(path):
        return str(path).encode("utf8") + b"\0"
    outputs = [base / "first Ω", base / "second"]
    requests = b"warm\0" + b"".join(b"bake\0" + field(source) + field(path) for path in outputs)
    p = subprocess.run([engine, "--worker-v1"], input=requests, capture_output=True, timeout=60)
    assert not p.returncode and p.stdout.splitlines().count(b"END") == 2, p
    for path in outputs:
        for pattern in ("ticks/*", "packs/*", "checkpoints/*"):
            for item in fresh.glob(pattern):
                assert item.read_bytes() == (path / item.relative_to(fresh)).read_bytes(), item
    missing = base / "unpublished"
    p = subprocess.run([engine, "--worker-v1"], input=b"export\0gas\0" + field(missing),
                       capture_output=True, timeout=60)
    assert p.returncode and b"END" not in p.stdout.splitlines() and not missing.exists(), p
    assert b"ERROR " in p.stdout, p
print("PASS CLI")
