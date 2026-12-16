# SPDX-License-Identifier: MIT
"""Run each builder and read its cache through the installed extension."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
# Compile camera and asset scripts without downloading art or starting a render.
for script in root.rglob("*.py"):
    compile(script.read_bytes(), str(script), "exec")
with tempfile.TemporaryDirectory() as tmp:
    for script in sorted(root.glob("*/scene.py")):
        subprocess.run(
            [
                sys.argv[1],
                "-b",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "-P",
                str(root / "run.py"),
                "--",
                script.parent.name,
                "physika",
                "--tiny",
                "--output",
                tmp,
            ],
            check=True,
        )
        bake = Path(tmp) / script.parent.name / "physika"
        result = json.loads((bake / "result.json").read_text())
        if (
            result["scene"] != script.parent.name
            or result["frame"] != 4
            or not (bake / "scene.blend").is_file()
        ):
            raise RuntimeError(f"Incomplete tiny bake for {script}")
