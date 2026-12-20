"""Executed by Blender's Python in background mode."""
from contextlib import nullcontext, suppress
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import bpy

# Use the wheel's registered-class lookup directly. This process also drives
# older extension installs which do not ship the wheel.
panel = getattr(bpy.types, "PHYSIKA_PT_scene", None)
addon = sys.modules[panel.__module__] if panel else None


def inspect_install(repair):
    enabled = hasattr(addon, "ENGINE")
    if enabled:
        root = Path(addon.__file__).parent
    else:
        # Inspect the CLI installer destination even when the extension is disabled.
        repo = next((r for r in bpy.context.preferences.extensions.repos
                     if r.module == "user_default"), None)
        if repo is None:
            raise RuntimeError("Blender user_default repository is missing")
        root = Path(repo.directory) / "physika"
    from bl_pkg.cli.blender_ext import platform_from_this_system
    filename = "physika_engine.exe" if sys.platform == "win32" else "physika_engine"
    engine = addon.ENGINE if enabled else root / "bin" / platform_from_this_system() / filename
    present = engine.is_file()
    runnable = False
    if present:
        try:
            if repair and enabled:
                addon.executable()
            probe = subprocess.run([engine], capture_output=True, timeout=10)
            if probe.returncode == 1 and probe.stderr.startswith(b"ERROR "):
                error = json.loads(probe.stderr[6:])
                runnable = isinstance(error, dict) and error.get("code") == "cli.arguments"
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    return dict(installed=(root / "blender_manifest.toml").is_file(), enabled=enabled,
                engine=str(engine), engine_present=present, engine_runnable=runnable)


def process(source, output=None, frames=None, *, overwrite=False, cloth=None):
    if 'FINISHED' not in bpy.ops.wm.open_mainfile(filepath=source):
        raise RuntimeError(f"Cannot load {source}")
    if command == "inspect":
        return addon.inspect()
    if not hasattr(addon, "preview" if frames is not None else "bake"):
        raise RuntimeError("Physika is unavailable. Run physika install-blender")
    scene = bpy.context.scene
    if frames is not None:
        try:
            numbers = [int(f) for f in frames.split(",")]
        except ValueError:
            raise ValueError("Use comma-separated integer frames") from None
        return dict(images=addon.preview(numbers, output, scene))
    target = Path(output)
    # A relative path cannot span Windows drives. Resolve the input assets
    # before baking so new sibling paths already refer to the delivery.
    cross_drive = Path(bpy.data.filepath).drive != target.drive
    if cross_drive and 'FINISHED' not in bpy.ops.file.make_paths_absolute():
        raise RuntimeError(f"Cannot resolve paths in {source}")

    def windows_output(*args):
        with subprocess.Popen([addon.ENGINE, *args, target], stderr=subprocess.PIPE) as proc:
            try:
                _, error = proc.communicate()
            except BaseException:
                # Finish any in-flight rename before deciding who owns the dust.
                proc.kill()
                proc.wait()
                raise
            if proc.returncode:
                message = error.decode(errors="replace").strip()
                if message.startswith("ERROR {"):
                    message = json.loads(message[6:])["message"]
                raise addon.Error("bake", "output_path", message or f"Cannot publish {output}",
                                  "Close programs using the destination or choose another writable output folder.")

    def save(result, commit_dust=lambda: None):
        cache = scene.rigidbody_world.point_cache if cloth is None else None
        if cloth is None and (not cache.is_baked or cache.use_disk_cache or not scene.rigidbody_world.enabled):
            raise RuntimeError("Missing embedded rigid body bake")
        print("Saving", output, flush=True)
        resources = (addon.bake_resources(scene, result["bodies"], saving=True)
                     if cloth is None and hasattr(addon, "bake_resources") else nullcontext())
        with resources:
            # Save a sibling copy so relative assets resolve exactly as they
            # will after publication. Never let Blender rotate the live file.
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".blend", delete=False) as file:
                stage = Path(file.name)
            try:
                bpy.context.preferences.filepaths.save_version = 0
                if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(
                        filepath=str(stage), copy=True, compress=True, relative_remap=not cross_drive):
                    raise RuntimeError(f"Cannot save {output}")
                with bpy.data.libraries.load(str(stage)) as (project, _):
                    if scene.name not in project.scenes:
                        raise RuntimeError(f"Cannot verify saved scene in {output}")
                # The parent reads this only after Blender exits. A report
                # write failure must still be able to abort publication.
                write_report(dict(output=output, scene=scene.name, **result))
                try:
                    if not overwrite:
                        try:
                            if sys.platform == "win32":
                                stage.rename(target)  # Windows rename refuses an existing file.
                            else:
                                target.hardlink_to(stage)
                        except FileExistsError as exc:
                            raise addon.Error("bake", "output_exists", f"Output already exists: {target}",
                                              "Choose another output or pass --overwrite.") from exc
                        commit_dust()
                        if sys.platform != "win32":
                            with suppress(OSError):
                                stage.unlink()
                        return
                    if sys.platform == "win32":
                        windows_output("--publish", stage)
                    else:
                        stage.replace(target)
                    commit_dust()
                except BaseException:
                    # A rename consumes the stage. An interrupted link can
                    # leave both names pointing at the published project.
                    try:
                        staged = stage.lstat()
                        if not overwrite and sys.platform != "win32" and os.path.samestat(staged, target.lstat()):
                            commit_dust()
                    except FileNotFoundError:
                        if not stage.exists():
                            commit_dust()
                    except OSError:
                        commit_dust()
                    raise
            except BaseException:
                for path in (stage, Path(str(stage) + "@")):
                    with suppress(OSError):
                        path.unlink()
                raise

    if overwrite and sys.platform == "win32":
        windows_output("--check-replacement")
    if cloth is not None:
        save(addon.cloth_import.bake_modifier(bpy.context, scene.objects.get(cloth), addon.ENGINE, target))
    else:
        addon.bake_project(scene, target, save)


def write_report(result):
    Path(report).write_text(json.dumps(result), encoding="utf8")


report, command, *paths = sys.argv[sys.argv.index("--") + 1:]
try:
    cloth = None
    if command == "bake" and len(paths) >= 4 and paths[2] == "--cloth":
        cloth = paths.pop(3)
        paths.pop(2)
    overwrite = command == "bake" and paths[-1] == "--overwrite"
    if overwrite:
        paths.pop()
    result = process(*paths, overwrite=overwrite, cloth=cloth) if paths else inspect_install(command == "install-blender")
except Exception as exc:
    result = getattr(exc, "report", dict(ok=False, code="cli.failed", module="cli", message=str(exc),
                                         fix="Check the project and run physika doctor --json."))
if result is not None:
    write_report(result)
