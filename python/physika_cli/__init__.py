"""Command line for Physika."""
from collections import deque
import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

from .schema import HELP_TOPICS, Error, help, inspect

HERE = Path(__file__).parent


def finite_number(token):
    number = float(token)
    if not math.isfinite(number):
        raise Error("inspect", "number", f"Non-finite number {token[:64]}.", "Use finite JSON numbers.")
    return number


def candidates(explicit):
    if explicit:
        yield Path(explicit).expanduser()
        return
    found = shutil.which("blender")
    if found:
        yield Path(found)
    if sys.platform == "darwin":
        for root in (Path("/Applications"), Path.home() / "Applications"):
            yield from sorted(root.glob("Blender*.app"), reverse=True)
    elif sys.platform == "win32":
        for root in ("ProgramFiles", "LOCALAPPDATA"):
            if root in os.environ:
                base = Path(os.environ[root])
                for folder in (base, base / "Programs"):
                    yield from sorted(folder.glob("Blender Foundation/Blender*/blender.exe"), reverse=True)
    else:
        for name in ("/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender",
                     "~/.local/bin/blender", "/var/lib/flatpak/exports/bin/org.blender.Blender",
                     "~/.local/share/flatpak/exports/bin/org.blender.Blender"):
            yield Path(name).expanduser()
        yield from sorted(Path("/opt").glob("blender*/blender"), reverse=True)


def discover(explicit):
    failures = []
    for path in dict.fromkeys(candidates(explicit)):
        if path.suffix == ".app":
            path /= "Contents/MacOS/Blender"
        if not path.is_file():
            continue
        # Blender locates bundled Python relative to its macOS executable.
        if sys.platform == "darwin":
            path = path.resolve()
        try:
            proc = subprocess.run([path.absolute(), "--version"], capture_output=True,
                                  text=True, errors="replace", timeout=20)
            match = re.search(r"Blender (\d+)\.(\d+)\.\d+", proc.stdout)
            if not proc.returncode and match and tuple(map(int, match.groups())) >= (4, 5):
                return str(path.absolute()), match[0]
            failures.append(f"{path} ({match[0] if match else 'version check failed'})")
        except (OSError, subprocess.TimeoutExpired) as exc:
            failures.append(str(exc))
    raise RuntimeError("Blender 4.5 or later required. Pass --blender PATH. " + ", ".join(failures))


def run(args, data):
    paths = []
    if args.command in ("bake", "preview", "inspect"):
        source = args.scene.expanduser().absolute()
        if not source.is_file() or source.suffix.lower() != ".blend":
            raise ValueError(f"Expected an existing .blend file at {source}")
    if args.command == "inspect":
        paths = [source]
    elif args.command == "preview":
        paths = [source, args.output.expanduser().absolute(), args.frames]
    elif args.command == "bake":
        target = source if args.in_place else (
            args.output.expanduser().absolute() if args.output else source.with_suffix(".baked.blend"))
        if target.suffix.lower() != ".blend" or target.is_dir():
            raise ValueError("Output must be a .blend file")
        if not args.in_place and (target.resolve() == source.resolve()
                                  or target.exists() and source.samefile(target)):
            raise Error("bake", "input_output", "Use --in-place to overwrite the input",
                        "Choose another output or pass --in-place.")
        if not (args.in_place or args.overwrite) and os.path.lexists(target):
            raise Error("bake", "output_exists", f"Output already exists: {target}",
                        "Choose another output or pass --overwrite.")
        paths = [source, target]
        if args.cloth is not None:
            paths.extend(["--cloth", args.cloth])
        if args.in_place or args.overwrite:
            paths.append("--overwrite")

    blender, version = discover(args.blender)
    data.update(blender=blender, version=version)

    def launch(*argv):
        with subprocess.Popen([blender, *argv], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as proc:
            lines = deque(maxlen=12)
            for line in proc.stdout:
                lines.append(line.strip())
                if not args.json and line.strip():
                    print(line.rstrip(), flush=True)
            if proc.wait():
                message = "\n".join(lines) or f"Blender exited with {proc.returncode}"
                if proc.returncode < 0:
                    raise Error("cli", "failed", message, "Blender terminated by signal. Run Blender -b in "
                                "the same profile and check GPU access if it crashes during device detection.")
                raise RuntimeError(message)


    if args.command == "install-blender":
        launch("--command", "extension", "install-file", "-r", "user_default",
               "-e", HERE / "extension.zip")
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "result.json"
        launch("-b", "--disable-autoexec", "--python-exit-code", "1",
                          "--python", HERE / "bridge.py", "--", report, args.command, *paths)
        if not report.exists():
            raise RuntimeError("Blender stopped without reporting a result")
        data.update(json.loads(report.read_text(encoding="utf8")))
    if data.get("ok", True) and not paths and not all(
            data[k] for k in ("installed", "enabled", "engine_runnable")):
        raise RuntimeError("Physika is not ready. Check the fields above and run physika install-blender.")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        if "--json" in sys.argv[1:]:
            print(json.dumps(dict(ok=False, code="cli.arguments", module="cli", message=message,
                                  fix="Check the command arguments with --help.")))
            self.exit(2)
        super().error(message)


def main():
    parser = Parser(description="Bake Blender scenes and export standalone Physika takes.",
        epilog="Example: physika bake pile.blend --json")
    commands = parser.add_subparsers(dest="command", required=True)
    parser.add_argument("--json", action="store_true", help="Print one JSON object")
    for name, description, example in [
        ("export-vdb", "Export a take as OpenVDB sequences.", "take.vsim -o volumes"),
        ("export", "Export a standalone bake. For Alembic or USD use Python take.export(path).", "shot.vsim --gltf shot.glb"),
        ("help", "Describe a module or workflow. For standalone settings use physika.help(module).", "smoke --json"),
        ("inspect", "Read project intent and outputs without baking.", "pile.blend --json"),
        ("doctor", "Check Blender, extension and engine readiness.", "--json"),
        ("install-blender", "Install and enable the bundled extension.", "--blender /Applications/Blender.app"),
        ("preview", "Render CPU Cycles PNGs.", "pile.blend --frames 1,60,120 -o stills"),
        ("bake", "Bake the active scene to SCENE.baked.blend by default. "
                 "For existing Mantaflow domains run bpy.ops.physika.bake_gas() in Blender with the domain active.", "pile.blend -o result.blend")]:
        p = commands.add_parser(name, help=description, description=description,
                                epilog=f"Example: physika {name} {example}")
        p.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                       help="Print one JSON object")
        if name == "export":
            p.add_argument("take", type=Path, metavar="TAKE.vsim")
            output = p.add_mutually_exclusive_group(required=True)
            output.add_argument("--gltf", type=Path, metavar="OUT.glb", help="Rigid animation only. Use --vat for cloth.")
            output.add_argument("--flipbook", type=Path, metavar="DIR", help="Render a smoke or fire atlas")
            options = p.add_argument_group("flipbook")
            options.add_argument("--blender", metavar="PATH")
            options.add_argument("--grid", default="8x8")
            options.add_argument("--size", type=int, default=2048)
            options.add_argument("--start", type=int, default=0)
            options.add_argument("--frames", type=int)
            options.add_argument("--stride", type=int, default=1)
            options.add_argument("--crossfade", type=int, default=0)
            for flag in ("loop", "depth", "temperature"):
                options.add_argument("--" + flag, action="store_true")
            output.add_argument("--vat", type=Path, metavar="OUT.vat", help="Rigid or cloth take, or cloth .npz, to VAT directory")
            continue
        p.add_argument("--blender", help="Blender 4.5 or later executable or macOS .app", metavar="PATH")
        if name == "export-vdb":
            p.add_argument("take", type=Path)
            p.add_argument("-o", "--output", required=True, type=Path)
        if name == "help":
            p.add_argument("module", help=", ".join(HELP_TOPICS))
        if name in ("bake", "preview", "inspect"):
            p.add_argument("scene", type=Path, metavar="PROJECT" if name == "inspect" else "SCENE.blend")
        if name == "preview":
            p.add_argument("--frames", required=True, metavar="1,60,120")
            p.add_argument("-o", "--output", required=True, type=Path, metavar="DIR")
        if name == "bake":
            p.add_argument("--cloth", metavar="OBJECT", help="Bake this mesh’s Blender Cloth modifier")
            p.add_argument("--overwrite", action="store_true", help="Replace an existing output file")
            group = p.add_mutually_exclusive_group()
            group.add_argument("-o", "--output", type=Path, metavar="OUT.blend", help="Destination file")
            group.add_argument("--in-place", action="store_true", help="Overwrite the input file")
    args = parser.parse_args()
    data = dict(platform=platform.platform(), machine=platform.machine())
    try:
        if args.command == "export-vdb":
            from physika import Take
            data = dict(output=str(Take(args.take).export_vdb(args.output)))
        elif args.command == "help":
            data = help(args.module)
        elif args.command == "export":
            from physika import Take

            source = args.take.expanduser()
            target = (args.gltf or args.vat or args.flipbook).expanduser()
            suffix = ".glb" if args.gltf else ".vat"
            if args.flipbook:
                from physika.flipbook import export

                opts = {k: getattr(args, k) for k in ("grid", "size", "start", "frames", "stride",
                                                      "crossfade", "loop", "depth", "temperature")}
                data["output"] = str(export(Take(source), target, discover(args.blender)[0], **opts))
            elif target.suffix != suffix:
                parser.error(f"Expected a {suffix} destination")
            elif args.vat and source.suffix == ".npz":
                from physika.vat import cloth

                data["output"] = str(cloth(source, target))
            else:
                data["output"] = str(Take(source).export(target))
        elif args.command == "inspect" and (args.scene.suffix.lower() == ".vsim" or
                                           args.scene.name == "manifest.json" and
                                           (args.scene.expanduser().parent / "scene.json").is_file()):
            from physika.take import inspect_take
            path = args.scene.expanduser()
            data = inspect_take(path.parent if path.name == "manifest.json" else path)
        elif args.command == "inspect" and args.scene.suffix.lower() == ".json":
            raw = args.scene.expanduser().read_text(encoding="utf8")
            data = inspect(json.loads(raw, parse_constant=finite_number, parse_float=finite_number))
        else:
            run(args, data)
    except Exception as exc:
        data.update(getattr(exc, "report", dict(ok=False, code="cli.failed", module="cli", message=str(exc),
                    fix=f"Check physika {args.command} --help and run physika doctor --json.")))
    data.setdefault("ok", True)
    if args.json:
        print(json.dumps(data))
    else:
        for key, value in data.items():
            print(f"{key}: {value}", file=sys.stderr if not data["ok"] else sys.stdout)
    return int(not data["ok"])
