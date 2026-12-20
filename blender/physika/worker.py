# SPDX-License-Identifier: GPL-3.0-or-later
"""One private serial engine pipe per enabled extension, owned by Blender's main thread."""
import errno
import os
import subprocess
import tempfile

from .intent_v2 import export_path

_child = _identity = _mesh_cache = _active = None


def _binary_identity(engine):
    stat = engine.stat()
    return engine, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def stop():
    global _child, _identity, _mesh_cache, _active
    child, cache, active = _child, _mesh_cache, _active
    _child = _identity = _mesh_cache = _active = None
    if child:
        if child.poll() is None:
            child.kill()
        child.wait()
        if active and active.reader and active.reader.ident is not None:
            active.reader.join()
        try:
            child.stdin.close()
        except OSError:
            pass
        child.stdout.close()
    if cache:
        cache.cleanup()


def _get(engine):
    global _child, _identity, _mesh_cache
    if _active is not None:
        raise RuntimeError("Another Physika bake is in progress")
    key = _binary_identity(engine)
    if _child and (_identity != key or _child.poll() is not None):
        stop()
    if _child is None:
        _mesh_cache = tempfile.TemporaryDirectory(prefix="physika-mesh-", ignore_cleanup_errors=True)
        try:
            _child = subprocess.Popen([engine, "--worker-v1"],
                                      env=dict(os.environ, PHYSIKA_MESH_CACHE=_mesh_cache.name),
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except BaseException:
            stop()
            raise
        _identity = key
    return _child


def warm(engine):
    if _active is None:
        child = _get(engine)
        child.stdin.write(b"warm\0")
        child.stdin.flush()


class Request:
    """END follows teardown. EOF, cancellation and incomplete exports retire the child."""
    reader = None
    returncode = None
    truncated = False

    def __init__(self, engine, *fields):
        global _active
        self.child = _get(engine)
        _active = self
        try:
            self.send(b"".join(export_path(field) for field in fields))
        except BaseException:
            self.close()
            raise

    def send(self, data):
        try:
            self.child.stdin.write(data)
            self.child.stdin.flush()
        except OSError as exc:
            # Read the engine's diagnostic even if it rejected a live export early.
            if not isinstance(exc, BrokenPipeError) and not (os.name == "nt" and exc.errno == errno.EINVAL):
                raise

    def __iter__(self):
        for line in self.child.stdout:
            if line.rstrip(b"\r\n") == b"END":
                self.returncode = 0
                return
            yield line
        code = self.child.wait()
        self.truncated = code == 0
        self.returncode = code or 1

    def close(self):
        global _active
        if _active is self:
            if self.returncode == 0:
                if self.reader:
                    self.reader.join()
                _active = None
            else:
                stop()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
