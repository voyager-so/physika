# SPDX-License-Identifier: GPL-3.0-or-later
"""Upgrade from the published 0.1.0 extension to this build in one Blender session, then bake the demo.

python3 blender/test_upgrade.py BLENDER EXTENSION_ZIP FIXTURE_DIR

FIXTURE_DIR holds dominoes.blend and the platform ZIP from https://github.com/voyager-so/physika/releases/tag/v0.1.0.

Installs with the operator behind Preferences > Add-ons > Install from Disk, once over an enabled 0.1.0 and
once over a 0.1.0 that was used and then disabled, which leaves its modules imported. Each run uses a fresh
Blender profile.
"""
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SHA256 = {
    "dominoes.blend": "b629d3e4da2441224be311736e95ce2a187053da63ff9997c584eec82ac927b0",
    "physika-0.1.0-linux-x64.zip": "a4afbcae8f7211d37fb908de9a10b65f7e733ebe00868f44a135f79cc8bb4177",
    "physika-0.1.0-macos-arm64.zip": "762ea2d38669b382a9b0e61763c08f8032eea0ac376a0c0b6785fb83540be2ef",
    "physika-0.1.0-windows-x64.zip": "c2affb313cecfb545a7a714bedaa93ee27038f5ccf994b779d08c7618b1b18e4",
}
NAME = "bl_ext.user_default.physika"


def fixture(folder, name):
    path = folder / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        raise ValueError(f"{name} does not match the published 0.1.0 release")
    return path


def drive():
    blender, new = sys.argv[1], Path(sys.argv[2]).resolve(strict=True)
    fixtures = Path(sys.argv[3]).resolve(strict=True)
    platform = {"darwin": "macos-arm64", "linux": "linux-x64", "win32": "windows-x64"}[sys.platform]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old = fixture(fixtures, f"physika-0.1.0-{platform}.zip")
        demo = fixture(fixtures, "dominoes.blend")
        for mode in ("enabled", "disabled"):
            work = tmp / mode
            work.mkdir()
            env = {k: v for k, v in os.environ.items() if not k.startswith("BLENDER_USER_")}
            env["BLENDER_USER_RESOURCES"] = str(work / "profile")
            subprocess.run([blender, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                            "--python", __file__, "--", mode, old, new, demo, work], check=True, env=env)
            print(f"Upgrade from 0.1.0 ({mode}) passed", flush=True)


def loaded():
    return {name: module for name, module in sys.modules.items() if name == NAME or name.startswith(NAME + ".")}


def snapshot():
    """Every module, function and class the loaded version defines, kept alive so identity checks hold."""
    objects = []
    for module in loaded().values():
        objects.append(module)
        objects.extend(v for v in vars(module).values() if str(getattr(v, "__module__", "")).startswith(NAME))
    return objects


def check_replaced(previous, version):
    import addon_utils
    import bpy
    from importlib.metadata import version as dist_version

    def stale(value):
        return any(value is old for old in previous)

    assert addon_utils.check(NAME) == (True, True), addon_utils.check(NAME)
    modules = loaded()
    addon = modules[NAME]
    for name, module in modules.items():
        assert name == NAME or not stale(module), f"{name} is still the earlier version's module"
        for key, value in vars(module).items():
            assert key.startswith("__") or not stale(value), f"{name}.{key} still comes from the earlier version"
    # Exactly this version's classes and handlers are registered.
    registered = {name for name in dir(bpy.types) if name.startswith("PHYSIKA_")}
    assert registered == {cls.__name__ for cls in addon.classes}, registered
    for name in registered:
        assert not stale(getattr(bpy.types, name)), f"{name} is still registered from the earlier version"
    for kind in dir(bpy.app.handlers):
        handlers = getattr(bpy.app.handlers, kind)
        if not isinstance(handlers, list):
            continue
        ours = [fn for fn in handlers if getattr(fn, "__module__", "").startswith(NAME)]
        for fn in ours:
            assert getattr(sys.modules[fn.__module__], fn.__name__) is fn, f"stale {kind} handler {fn.__name__}"
        assert len(ours) == len({fn.__name__ for fn in ours}), f"duplicate {kind} handlers"
    import physika
    assert physika._addon is addon and dist_version("physika_api") == version, dist_version("physika_api")


def install(path, version):
    import bpy
    import tomllib

    # Preferences > Add-ons > Install from Disk.
    result = bpy.ops.extensions.package_install_files(filepath=str(path), repo="user_default",
                                                      enable_on_install=True)
    assert result == {'FINISHED'}, result
    # The operator can report FINISHED even when it failed to replace the directory.
    manifest = Path(sys.modules[NAME].__file__).with_name("blender_manifest.toml")
    installed = tomllib.loads(manifest.read_text(encoding="utf-8"))["version"]
    assert installed == version, f"{manifest}: expected {version}, found {installed}"


def disable():
    import addon_utils
    import bpy
    bpy.ops.preferences.addon_disable(module=NAME)
    assert addon_utils.check(NAME) == (False, False) and NAME in sys.modules


def bake_demo(demo, path):
    import bpy
    shutil.copyfile(demo, path)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    # Windows may still hold the executable open when Blender renames the
    # installed package for the next upgrade. Run the same binary outside it.
    addon = sys.modules[NAME]
    engine = addon.ENGINE
    if sys.platform == "win32":
        addon.ENGINE = shutil.copyfile(engine, path.with_suffix(".exe"))
    try:
        assert bpy.ops.physika.bake() == {'FINISHED'}
    finally:
        addon.ENGINE = engine
    scene = bpy.context.scene
    assert scene.rigidbody_world.point_cache.is_baked
    scene.frame_set(scene.frame_end)
    tiles = [o for o in scene.objects if o.rigid_body and o.rigid_body.type == 'ACTIVE']
    standing = [o.name for o in tiles if math.degrees(math.acos(o.matrix_world.col[2].xyz.normalized().z)) < 45]
    assert len(tiles) == 20 and not standing, f"Still standing: {standing}"


def upgrade():
    import tomllib
    import zipfile
    mode, old, new, demo, work = sys.argv[sys.argv.index("--") + 1:]
    work = Path(work)
    with zipfile.ZipFile(new) as archive:
        version = tomllib.loads(archive.read("blender_manifest.toml").decode())["version"]
    install(old, "0.1.0")
    bake_demo(demo, work / "before.blend")
    previous = snapshot()
    if mode == "disabled":
        # Disabling keeps the add-on's modules imported, so enabling the new files reloads in place.
        disable()
    install(new, version)
    check_replaced(previous, version)
    bake_demo(demo, work / "after.blend")
    if mode == "disabled":
        # Then this version is the one replaced.
        previous = snapshot()
        disable()
        install(new, version)
        check_replaced(previous, version)
        bake_demo(demo, work / "again.blend")


if __name__ == "__main__":
    try:
        import bpy  # noqa: F401
    except ImportError:
        drive()
    else:
        upgrade()
