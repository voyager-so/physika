#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Git Bash normally exposes native Windows Python as python.exe.
case "$OSTYPE" in
  msys*) exec python blender/build.py ;;
  *) exec python3 blender/build.py ;;
esac
