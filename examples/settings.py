# SPDX-License-Identifier: MIT
import sys
import argparse
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("scene", choices=sorted(p.parent.name for p in root.glob("*/scene.py")))
parser.add_argument("engine", choices=("physika", "blender"))
parser.add_argument("--output", type=Path, default=Path("renders"))
scale = parser.add_mutually_exclusive_group()
scale.add_argument("--tiny", action="store_true")
scale.add_argument("--subset", action="store_true")

args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
tiny, subset = args.tiny, args.subset
if subset and args.scene not in ("million-dominoes", "dominoes", "earthquake"):
    parser.error("This scene has no measured subset")
out = args.output.resolve() / args.scene / args.engine
