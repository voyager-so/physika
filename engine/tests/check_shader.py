# SPDX-License-Identifier: MIT OR Apache-2.0
"""Recompile from source in an empty directory and check actual linked bytes."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile


def check(output, binaries, commands):
    with tempfile.TemporaryDirectory() as directory:
        for command in commands:
            subprocess.run(command, cwd=directory, check=True)
        expected = (Path(directory) / output).read_bytes()
    if not expected:
        raise ValueError(f"Empty shader {output}")
    digest = hashlib.sha256(expected).hexdigest()
    actual = hashlib.sha256(Path(output).read_bytes()).hexdigest()
    if actual != digest:
        raise ValueError(f"{output} SHA-256 {actual}, fresh compile {digest}")
    for binary in binaries:
        if expected not in Path(binary).read_bytes():
            raise ValueError(f"{binary} missing {output} SHA-256 {digest}")
    print(output, digest, *binaries)


if __name__ == "__main__":
    args = sys.argv[2:]
    start = args.index("--")
    commands = []
    for arg in args[start:]:
        if arg == "--":
            commands.append([])
        else:
            commands[-1].append(arg)
    check(sys.argv[1], args[:start], commands)
