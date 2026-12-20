import os
import sys
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


PLATFORMS = {
    "bin/macos-arm64/physika_engine": "macosx_13_0_arm64",
    "bin/linux-x64/physika_engine": "linux",
    "bin/windows-x64/physika_engine.exe": "win_amd64",
}


def linux_tag(binary):
    # The executable lives inside a ZIP, invisible to normal wheel repair tools.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "engine"
        path.write_bytes(binary)
        info = subprocess.check_output(["readelf", "-dV", path], text=True)
    libraries = set(re.findall(r"NEEDED.*?\[(.*?)\]", info))
    unexpected = libraries - {"libc.so.6", "libm.so.6", "ld-linux-x86-64.so.2", "libpthread.so.0", "libdl.so.2"}
    if unexpected:
        raise ValueError(f"Non-portable Linux executable dependencies: {unexpected}")
    minor = max(map(int, re.findall(r"GLIBC_2\.(\d+)", info)))
    return f"manylinux_2_{max(minor, 17)}_x86_64"


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if self.target_name != "wheel":
            raise RuntimeError("Source distributions are disabled. Build with uv build --wheel python.")
        package = Path(self.root).resolve()
        root = package.parent
        if package.name != "python" or not all((root / path).is_file() for path in (
                "engine/CMakeLists.txt", "blender/build.py", "blender/physika/blender_manifest.toml")):
            raise RuntimeError("Building a Physika wheel requires the full repository checkout.")
        archive = root / "dist" / f"physika-{self.metadata.version}.zip"
        subprocess.run([sys.executable, root / "blender/build.py", self.metadata.version], cwd=root, check=True)
        for name in ("__init__.py", "bridge.py"):
            path = Path(self.root) / "physika_cli" / name
            if path.is_symlink() or path.parent.is_symlink():
                raise ValueError(path)
        build = root / "engine/build/abc"
        args = ["cmake", "-S", package / "physika/alembic", "-B", build, "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release"]
        if sys.platform == "darwin":
            args.extend(["-DCMAKE_OSX_ARCHITECTURES=arm64", "-DCMAKE_OSX_DEPLOYMENT_TARGET=13.0"])
        subprocess.run(args, check=True)
        subprocess.run(["cmake", "--build", build, "--target", "physika-abc", "--parallel",
                        str(min(12, os.cpu_count() or 1))], check=True)
        helper = build / ("physika-abc.exe" if os.name == "nt" else "physika-abc")
        build_data["force_include"][str(helper)] = "physika/" + helper.name
        # Tag the payload, independent of the machine assembling the wheel.
        with ZipFile(archive) as extension:
            engines = PLATFORMS.keys() & set(extension.namelist())
            if len(engines) != 1:
                raise ValueError("Expected exactly one supported engine in the extension ZIP")
            engine = engines.pop()
            tag = PLATFORMS[engine]
            if tag == "linux":
                tag = max(linux_tag(extension.read(engine)), linux_tag(helper.read_bytes()),
                          key=lambda t: int(t.split("_")[2]))
        schema = root / "blender/physika/schema.py"
        build_data["force_include"][str(schema.with_name("physika_vsim.py"))] = "physika_vsim.py"
        native = root / "engine/build/physika_vsim_native.bin"
        build_data["force_include"][str(native)] = native.name
        build_data["force_include"][str(schema)] = "physika_cli/schema.py"
        for name in ("cut", "identity", "intent_v2", "api", "emitters"):
            build_data["force_include"][str(schema.with_name(name + ".py"))] = f"physika/{name}.py"
        for name in ("flipbook_render", "volume", "field_data", "liquid_surface"):
            build_data["force_include"][str(schema.with_name(name + ".py"))] = f"physika/{name}.py"
        build_data["tag"] = "py3-none-" + tag
        build_data["pure_python"] = False
        build_data["force_include"][str(archive)] = "physika_cli/extension.zip"
