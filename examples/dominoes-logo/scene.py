# SPDX-License-Identifier: MIT

# The logo is the painted reveal of the million-tile bake.
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parents[1] / "million-dominoes" / "scene.py"))
