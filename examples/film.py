# SPDX-License-Identifier: MIT
"""Photograph a saved bake with Blender 5.2 and encode the 24 fps edit."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import shutil
import tempfile
import urllib.request
from assets import FILES

root = Path(__file__).resolve().parent
views = {
    "agent-demo": ("wide", "macro"),
    "bowling": ("wide", "macro", "track"),
    "dominoes-logo": ("wide", "macro"),
    "earthquake": ("wide", "macro"),
    "galton": ("wide", "macro"),
    "implosion": ("wide", "street", "pier"),
    "jenga": ("wide", "macro"),
    "rube-goldberg": ("follow", "chain", "mesh"),
}


def download(directory, name):
    for local, url, digest in FILES.get(name, []):
        path = directory / local
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(
            "https://dl.polyhaven.org/file/ph-assets/" + url, headers={"User-Agent": "Physika/1"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            with path.open("xb") as target:
                shutil.copyfileobj(response, target)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {local}")
    if name == "supermarket":
        subprocess.run([sys.executable, root / name / "art.py"], cwd=directory, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bake", type=Path)
    parser.add_argument("view", nargs="?")
    args = parser.parse_args()
    folder = args.bake.resolve()
    info = json.loads((folder / "result.json").read_text())
    if info["tiny"] or info["subset"]:
        parser.error("The camera edits need the full scene")
    name = info["scene"]
    if name == "million-dominoes":
        name = "dominoes-logo"
    if name not in {p.parent.name for p in root.glob("*/look.py")}:
        parser.error("Unknown scene")
    choices = views.get(name, ("wide",))
    shot = args.view or choices[0]
    if shot not in choices:
        parser.error("Choose from " + ", ".join(choices))
    first = (
        0 if name in ("dominoes", "dominoes-logo", "avalanche", "galton", "jenga", "rube-goldberg") else 1
    )
    count = 144
    if name == "supermarket":
        count = 192
    if shot == "follow":
        count = 210
    frames = folder / shot
    frames.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        download(work, name)
        if name == "implosion":
            subprocess.run(
                [
                    os.environ.get("BLENDER", "blender"),
                    "-b",
                    "--factory-startup",
                    "--disable-autoexec",
                    "--python-exit-code",
                    "1",
                    "-P",
                    root / name / "district.py",
                ],
                check=True,
                cwd=work,
                env=dict(os.environ, BLENDER_USER_RESOURCES=str(work / "profile")),
            )
        subprocess.run(
            [
                os.environ.get("BLENDER", "blender"),
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                folder / "scene.blend",
                "--python-exit-code",
                "1",
                "-P",
                root / "render.py",
                "--",
                name,
                shot,
                str(first),
                str(first + count - 1),
                frames,
            ],
            check=True,
            cwd=work,
            env=dict(os.environ, BLENDER_USER_RESOURCES=str(work / "profile")),
        )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-framerate",
            "24",
            "-start_number",
            str(first),
            "-i",
            frames / "%04d.png",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            folder / (shot + ".mp4"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
