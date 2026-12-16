# SPDX-License-Identifier: MIT
"""Put native Blender left and Physika right. Use the actual bake times."""

from pathlib import Path
import json
import subprocess
import sys
import runpy
import tempfile
from film import views


def duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes} min {seconds} s" if minutes else f"{seconds} s"


folder = Path(sys.argv[1]).resolve()
cmd = ["ffmpeg", "-v", "error", "-n"]
results = []
for side in ("blender", "physika"):
    result = json.loads((folder / side / "result.json").read_text())
    if result["engine"] != side:
        raise ValueError("Wrong bake")
    results.append(result)
    shot = views.get(result["scene"], ("wide",))[0]
    cmd += ["-i", folder / side / f"{shot}.mp4"]
name = results[0]["scene"]
if name != results[1]["scene"]:
    raise ValueError("Mismatched scenes")
scale = "scale=960:540:flags=lanczos"
if name == "tower-split":
    scale = "crop=1280:1080,scale=960:810:flags=lanczos"
if name == "supermarket":
    scale = "crop=960:1080"
graph = f"[0:v]{scale}[l];[1:v]{scale}[r];[l][r]hstack,pad=1920:1080:0:(oh-ih)/2"
with tempfile.TemporaryDirectory() as tmp:
    if name == "tower-split":
        overlay = runpy.run_path(str(Path(__file__).parent / name / "hero.py"))["overlay"]
        png = Path(tmp) / "labels.png"
        overlay("Physika", *(duration(r["seconds"]) for r in results), png)
        cmd += ["-i", png]
        graph += "[split];[split][2:v]overlay=format=auto"
    subprocess.run(
        cmd
        + [
            "-filter_complex",
            graph,
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            folder / "split.mp4",
        ],
        check=True,
    )
