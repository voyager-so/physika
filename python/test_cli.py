"""Run against an installed wheel."""
import json
import os
from pathlib import Path
from importlib.metadata import distribution
import shutil
import subprocess
import tempfile
import unittest


GENERATOR = Path(__file__).resolve().parents[1] / "engine/tests/make_scenes.py"


class TestCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "Test 東京"
        cls.root.mkdir()
        cls.env = dict(os.environ, BLENDER_USER_RESOURCES=str(cls.root / "profile"))
        blender = cls.env.get("BLENDER")
        cls.options = ["--blender", shutil.which(blender) or blender] if blender else []
        cls.missing = cls.cli("doctor", success=False)
        cls.installed = [cls.cli("install-blender") for _ in range(2)]
        cls.info = cls.cli("doctor")
        cases = ("dominoes-1k", "glued-1k")
        if scenes := cls.env.get("PHYSIKA_TEST_SCENES"):
            for case in cases:
                shutil.copyfile(Path(scenes) / (case + ".blend"), cls.root / (case + ".blend"))
        else:
            subprocess.run([cls.info["blender"], "-b", "--factory-startup", "--python-exit-code", "1",
                            "--python", GENERATOR, "--", cls.root, *cases], env=cls.env, check=True)

    @classmethod
    def cli(cls, *args, success=True, profile=None):
        proc = subprocess.run(["physika", *args, *cls.options, "--json"], env=profile or cls.env,
                              capture_output=True, text=True)
        if proc.returncode != (0 if success else 1):
            raise AssertionError(proc)
        result = json.loads(proc.stdout)
        if result["ok"] != success:
            raise AssertionError(result)
        return result

    def test_missing_cloth(self):
        scene = self.root / "dominoes-1k.blend"
        target = self.root / "missing-cloth.blend"
        result = self.cli("bake", scene, "--cloth", "No such mesh", "-o", target, success=False)
        self.assertIn("mesh with Cloth", result["message"])
        self.assertFalse(target.exists())

    def test_inspect_scene(self):
        source = GENERATOR.with_name("break.vsim")
        result = self.cli("inspect", source)
        self.assertEqual(result["physika"], 2)
        self.assertEqual(result["scene"]["tables"]["pieces"]["count"], 2)
        self.assertEqual(self.cli("inspect", source / "manifest.json"), result)

    def test_install(self):
        spec = self.cli("help", "smoke")
        source = self.root / "intent.json"
        manifest = dict(physika=2, objects=[dict(key="wall")], intent=[
            dict(kind="smoke", name="Cloud", targets=["wall"], material="wood_dust")])
        source.write_text(json.dumps(manifest))
        self.assertEqual(self.cli("inspect", source)["intent"][0]["profile"]["fall"], .28)
        source.write_text(json.dumps(dict(physika=2, objects={}, intent=[])))
        self.assertEqual(self.cli("inspect", source, success=False)["code"], "intent.invalid")
        manifest["intent"][0]["implicit"] = True
        source.write_text(json.dumps(manifest))
        self.assertEqual(self.cli("inspect", source, success=False)["code"], "smoke.unknown_key")
        self.assertEqual(set(spec["presets"]), {"concrete_dust", "wood_dust", "glass_dust", "debris_dust", "steam", "demolition_dust"})
        self.assertEqual(spec["presets"]["wood_dust"]["profile"]["fall"], .28)
        result = subprocess.run(["physika", "help", "--json"], capture_output=True, text=True)
        self.assertEqual(json.loads(result.stdout)["code"], "cli.arguments")
        self.assertEqual(self.cli("help", "liquid")["material"], "water")
        self.assertIn("v.bake()", self.cli("help", "bake")["example"])
        self.assertIn("bake_gas", self.cli("help", "mantaflow")["example"])
        self.assertIn("shape keys", self.cli("help", "export")["cloth"])
        self.assertIn(".vsim", self.cli("help", "export-vdb")["example"])
        unsupported = self.cli("help", "grains", success=False)
        self.assertEqual(unsupported["code"], "grains.unsupported")
        self.assertIn(self.cli("help", "force")["module"], unsupported["fix"])
        self.assertFalse(self.missing["installed"])
        self.assertTrue(all(result["enabled"] for result in self.installed))
        info = self.info
        self.assertTrue(info["engine_runnable"])
        self.assertTrue(Path(info["engine"]).resolve().is_relative_to(self.root.resolve()))

    def test_custom_repository_and_dust_delivery(self):
        root, env, info = self.root, self.env, self.info
        custom = dict(env, BLENDER_USER_RESOURCES=str(root / "custom"))
        archive = distribution("physika").locate_file("physika_cli/extension.zip")
        subprocess.run([info["blender"], "-c", "extension", "repo-add", "studio"], env=custom, check=True)
        subprocess.run([info["blender"], "-c", "extension", "install-file", "-r", "studio", "-e", archive],
                       env=custom, check=True)
        # Expose the installed distribution ahead of the extension, without
        # injecting a different CPython ABI's NumPy into Blender's startup.
        modules = root / "host"
        for package in ("physika_cli", "physika"):
            shutil.copytree(archive.parent.parent / package, modules / package)
        custom["PYTHONPATH"] = str(modules)
        subprocess.run([info["blender"], "-b", "--python-use-system-env", "--python-exit-code", "1", "--python-expr", """
import physika_cli
import addon_utils
import bpy
import physika as v
from pathlib import Path
assert v.bake.__module__ == "bl_ext.studio.physika"
assert v.bake.__module__ not in addon_utils._extensions_warnings_get()
s = bpy.context.scene
wall = bpy.context.object
assert v.fracture(wall, material="concrete", count=4, seed=1)["pieces"] == 4
s.rigidbody_world.point_cache.frame_end = 24
bpy.ops.wm.save_as_mainfile(filepath=str(Path("api.blend").resolve()))
report = v.bake(s)
assert report == v.last_report and report["bodies"] == 4
assert any("Cube shard" in warning and "Still moving" in warning for warning in report["warnings"])
before = s.camera, s.frame_current, s.render.engine, s.render.resolution_x
# Preview must also produce visible geometry without lights, a world or a GPU.
bpy.data.lights.remove(bpy.data.objects["Light"].data, do_unlink=True)
s.world = None
# Look up at the underside of the cube, away from overhead illumination.
s.camera.location = (0, 0, -10)
s.camera.rotation_euler = (3.14159265, 0, 0)
s.cycles.device = "GPU"
image = bpy.data.images.load(v.preview([2], "camera")[0])
red = image.pixels[:][::4]
assert max(red) - min(red) > 0.1
assert s.cycles.device == "GPU" and len(bpy.data.lights) == 0
assert before == (s.camera, s.frame_current, s.render.engine, s.render.resolution_x)
v.clear(s)
assert not s.rigidbody_world.point_cache.is_baked
for call, code in [(lambda: v.smoke(wall, voxl=.2), "smoke.unknown_key"),
                   (lambda: v.smoke([], amount=1), "smoke.bad_target"),
                   (lambda: v.smoke(wall, voxel=0), "smoke.unsupported"),
                   (lambda: v.cloth(wall, wind_x=101), "cloth.unsupported")]:
    try:
        call()
        raise AssertionError(code)
    except v.Error as exc:
        assert exc.report["fix"] and exc.code == code
assert callable(v.liquid) and not hasattr(v, "grains") and v.intent() == []
assert v.help("smoke")["parameters"]["voxel"]["unit"] == "m"
v.smoke(wall)
report = v.bake(s)
if report["gas_skipped"]:
    assert any("Metal or Vulkan GPU" in w for w in report["warnings"])
    assert s.rigidbody_world.point_cache.is_baked
    Path("gas-skipped").touch()
else:
    other = bpy.data.scenes.new("Archive")
    volume, = (o for o in s.objects if o.get("physika_dust_cache"))
    other.collection.objects.link(volume.copy())
    with bpy.context.temp_override(point_cache=s.rigidbody_world.point_cache):
        assert bpy.ops.ptcache.free_bake() == {'FINISHED'}
    bpy.ops.wm.save_as_mainfile(filepath=str(Path("dust.blend").resolve()))
"""], cwd=root, env=custom, check=True)
        self.assertTrue(self.cli("doctor", profile=custom)["enabled"])
        if (root / "gas-skipped").exists():
            self.skipTest("Volume delivery requires a Metal or Vulkan GPU")
        source = root / "dust.blend"
        self.assertEqual(self.cli("inspect", source, profile=custom)["intent"][0]["material"], "concrete_dust")
        old, = root.glob("physika_dust_*")
        before = {frame: frame.read_bytes() for frame in old.glob("*.vdb")}
        delivery = root / "delivery"
        delivery.mkdir()
        destination = delivery
        if os.name == "nt":
            drive = next(c + ":" for c in "ZYXWVUTSRQPONMLK" if not Path(c + ":/").exists())
            subprocess.run(["subst", drive, delivery], check=True)
            destination = Path(drive + "/")
        try:
            self.assertEqual(self.cli("bake", source, "-o", destination / "shot.blend")["frames"], 24)
        finally:
            if os.name == "nt":
                subprocess.run(["subst", drive, "/d"], check=True)
        target = delivery.rename(root / "moved") / "shot.blend"
        self.assertEqual(list(root.glob("physika_dust_*")), [old])
        self.assertEqual(before, {frame: frame.read_bytes() for frame in old.glob("*.vdb")})
        subprocess.run([info["blender"], "-b", "--disable-autoexec", target, "--python-exit-code", "1",
                        "--python-expr", """
import bpy, openvdb
from pathlib import Path
scene = bpy.context.scene
assert scene.rigidbody_world.point_cache.is_baked
obj, = (o for o in scene.objects if o.get("physika_dust_cache"))
assert obj.data.filepath.startswith("//"), obj.data.filepath
folder = Path(bpy.path.abspath(obj.data.filepath)).parent
assert folder.parent == Path(bpy.data.filepath).parent
assert len(list(folder.glob("*.vdb"))) == 24
archived, = bpy.data.scenes["Archive"].objects
original = Path(bpy.path.abspath(archived.data.filepath)).resolve()
assert original.parent.parent == Path(bpy.data.filepath).parent.parent.resolve()
openvdb.read(str(original), "density")
openvdb.read(str(folder / "dust_0000024.vdb"), "density")
"""], env=env, check=True)

    def test_bake(self):
        root = self.root
        for name in ("dominoes", "glued"):
            source = root / f"{name}-1k.blend"
            result = self.cli("bake", source)
            self.assertEqual((result["bodies"], result["frames"]), (1000, 144))
            self.assertEqual(set(result["timings"]), {"export", "engine", "cache"})
            self.assertTrue(all(t >= 0 for t in result["timings"].values()))
            self.assertIsInstance(result["warnings"], list)
            self.assertEqual(result["breaks"] > 0, name == "glued")
            baked = source.with_suffix(".baked.blend")
            self.assertEqual(Path(result["output"]), baked)
            self.assertTrue(baked.is_file())
            self.assertLess(baked.stat().st_size, source.stat().st_size + 5_000_000)
            self.assertFalse((root / ("blendcache_" + source.stem)).exists())
            self.assertFalse((root / ("blendcache_" + baked.stem)).exists())
        missing = root / "missing-folder" / "out.blend"
        error = self.cli("bake", source, "-o", missing, success=False)
        self.assertEqual(error["code"], "bake.output_path")
        self.assertIn("output", error["fix"])
        self.assertFalse(missing.exists())
        before = baked.read_bytes()
        for args in ((), ("-o", baked)):
            error = self.cli("bake", source, *args, success=False)
            self.assertEqual(error["code"], "bake.output_exists")
            self.assertIn("--overwrite", error["fix"])
            self.assertEqual(baked.read_bytes(), before)
        self.cli("bake", source, "--overwrite")
        error = self.cli("bake", source, "-o", source, "--overwrite", success=False)
        self.assertIn("--in-place", error["fix"])
        self.assertIn("Free the existing", self.cli("bake", baked, success=False)["message"])

        self.check_preview(baked)

    def check_preview(self, baked):
        root, env, info = self.root, self.env, self.info
        images = self.cli("preview", baked, "--frames", "1,60", "-o", root / "images")["images"]
        self.assertEqual([Path(i).name for i in images], ["0001.png", "0060.png"])
        for image in images:
            self.assertTrue(Path(image).read_bytes().startswith(b"\x89PNG"))
        # Timestamps and render timings can differ even for identical pixels.
        subprocess.run([info["blender"], "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python-expr", """
import bpy, sys
first, last = [bpy.data.images.load(path) for path in sys.argv[-2:]]
assert first.pixels[:] != last.pixels[:], "Preview repeated the same frame"
""", "--", *images], env=env, check=True)

    def test_parented(self):
        root, env, info = self.root, self.env, self.info
        source = root / "glued-1k.blend"
        parented = root / "parented.blend"
        subprocess.run([info["blender"], "-b", str(source), "--python-exit-code", "1",
                        "--python-expr", "import bpy\n"
                        "scene = bpy.context.scene\n"
                        "body = next(o for o in scene.objects if o.rigid_body)\n"
                        "parent = bpy.data.objects.new('Parent', None)\n"
                        "scene.collection.objects.link(parent)\n"
                        "body.parent = parent\n"
                        f"bpy.ops.wm.save_as_mainfile(filepath={str(parented)!r})"],
                       env=env, check=True)
        self.assertEqual(self.cli("bake", parented)["frames"], 144)
        self.assertTrue(parented.with_suffix(".baked.blend").exists())


if __name__ == "__main__":
    unittest.main()
