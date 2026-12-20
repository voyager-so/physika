# SPDX-License-Identifier: MIT OR Apache-2.0
from pathlib import Path


def _export(source, path, writer):
    from tempfile import TemporaryDirectory

    target = Path(path).absolute()
    if target.is_symlink() or target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        writer(source, staged)
        _publish(staged, target)
    return target


def _publish(staged, target):
    """Atomically move the complete file or directory into a vacant name on the same volume."""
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
