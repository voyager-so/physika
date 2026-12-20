"""Build one native engine and package only that platform's extension."""
import base64
import hashlib
import os
from pathlib import Path
import platform
import json
import sys
import shutil
import subprocess
import tempfile
from zipfile import ZipFile, ZipInfo


if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def platform_manifest(path, module, target):
    data = tomllib.loads(path.read_text(encoding="utf8"))
    version = data["version"]
    wheel = f"./wheels/{module}_api-{version}-py3-none-any.whl"
    if (data["id"] != module or data["wheels"] != [wheel]
            or sorted(data["platforms"]) != ["linux-x64", "macos-arm64", "windows-x64"]
            or target not in data["platforms"]):
        raise ValueError("Unexpected extension identity, wheel or platforms")
    data["platforms"] = [target]
    # The manifest uses strings and arrays of strings in one level of tables.
    lines = []
    for section, fields in [("", data), *((k, v) for k, v in data.items() if isinstance(v, dict))]:
        if section:
            lines.append(f"\n[{section}]")
        for key, value in fields.items():
            if not isinstance(value, dict):
                lines.append(f"{key} = {json.dumps(value, ensure_ascii=False)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")
    if tomllib.loads(path.read_text(encoding="utf8")) != data:
        raise ValueError("Platform manifest failed to round-trip")
    return version


def build_api(source, addon, version):
    module = addon.name
    identity = f"{module}_api-{version}"
    filename = f"{identity}-py3-none-any.whl"
    info = identity + ".dist-info"
    name = module.replace("_", "-") + "-api"
    files = {
        f"{module}/__init__.py": source.read_bytes(),
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode(),
        f"{info}/WHEEL": b"Wheel-Version: 1.0\nGenerator: physika\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    rows = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        rows.append(f"{name},sha256={digest},{len(data)}\n")
    files[f"{info}/RECORD"] = ("".join(rows) + f"{info}/RECORD,,\n").encode()
    wheels = addon / "wheels"
    wheels.mkdir()
    with ZipFile(wheels / filename, "w") as wheel:
        for name, data in files.items():
            wheel.writestr(ZipInfo(name), data)



def build():
    os.chdir(Path(__file__).resolve().parents[1])
    import runpy
    schema = runpy.run_path("blender/physika/schema.py")
    if Path("engine/core/effects.h").read_text() != schema["engine_header"]():
        raise ValueError("Regenerate with python3 blender/physika/schema.py --engine > engine/core/effects.h")
    host = (platform.system(), platform.machine().lower())
    target = {("Darwin", "arm64"): "macos-arm64", ("Linux", "x86_64"): "linux-x64",
              ("Windows", "amd64"): "windows-x64"}[host]
    # Both check and release staging run the linked shader checks here,
    # before copying executables into the extension.
    args = ["cmake", "-S", "engine", "-B", "engine/build", "-G", "Ninja",
            f"-DPython3_EXECUTABLE={sys.executable}",
            "-DCMAKE_BUILD_TYPE=Release", "-DFETCHCONTENT_UPDATES_DISCONNECTED=ON"]
    blender = os.environ.get("BLENDER", "blender")
    if target == "linux-x64":
        args.extend(["-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc",
                     "-DUSE_SSE4_1=OFF", "-DUSE_SSE4_2=OFF"])
    if target == "macos-arm64":
        args.extend(["-DCMAKE_OSX_ARCHITECTURES=arm64", "-DCMAKE_OSX_DEPLOYMENT_TARGET=13.0"])
        blender = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
    subprocess.run(args, check=True)
    subprocess.run(["cmake", "--build", "engine/build", "--parallel", str(min(32, os.cpu_count() or 1))], check=True)
    subprocess.run(["ctest", "--test-dir", "engine/build", "--output-on-failure"], check=True)
    engine = "physika_engine" + (".exe" if os.name == "nt" else "")
    Path("dist").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=Path("dist").resolve()) as tmp:
        addon = Path(tmp) / "physika"
        addon.mkdir()
        source = Path("blender/physika")
        if source.is_symlink() or (source / "api.py").is_symlink():
            raise ValueError(source)
        for name in ("LICENSE", "__init__.py", "blender_manifest.toml",
                     "buoyancy.py", "liquid.py", "liquid_surface.py",
                     "cache.py", "debris.py", "dust.py", "volume.py", "worker.py", "flipbook_render.py", "emitters.py", "manta_import.py", "manta_liquid.py", "cloth_import.py", "export.py", "field_data.py", "fields.py", "fracture.py", "impact.py", "preview.py",
                     "cut.py", "records.py", "fabric.py", "relief.py", "schema.py", "physika_vsim.py", "identity.py", "intent_v2.py", "take.py"):
            if (source / name).is_symlink():
                raise ValueError(name)
            shutil.copyfile(source / name, addon / name)
        version = platform_manifest(addon / "blender_manifest.toml", addon.name, target)
        if sys.argv[1:] and sys.argv[1:] != [version]:
            raise ValueError(f"Expected extension version {sys.argv[1]}, found {version}")
        for name in ("publish.py", "flipbook.py"):
            shutil.copyfile(Path("python/physika") / name, addon / name)
        build_api(source / "api.py", addon, version)
        binary = addon / "bin" / target
        binary.mkdir(parents=True)
        shutil.copy2(Path("engine/build") / engine, binary)
        shutil.copy2(Path("engine/build") / engine.replace("physika_engine","liquid_study"),binary)

        shutil.copy2(Path("engine/build") / engine.replace("physika_engine", "physika_cloth"), binary)
        shutil.copy2(Path("engine/build/physika_vsim_native.bin"), binary)
        for name in ("LICENSE-MIT", "LICENSE-APACHE", "NOTICE"):
            shutil.copyfile(Path("engine") / name, addon / "bin" / name)
        shutil.copyfile("engine/build/_deps/manifold-src/LICENSE", addon / "bin/Manifold-LICENSE.txt")
        subprocess.run([blender, "--command", "extension", "build", "--source-dir", addon,
                        "--output-dir", tmp], env=dict(os.environ, BLENDER_USER_RESOURCES=tmp),
                       check=True)
        archive, = Path(tmp).glob("*.zip")
        if archive.name != f"{addon.name}-{version}.zip":
            raise ValueError(f"Unexpected extension archive: {archive.name}")
        archive.replace(Path("dist") / archive.name)


if __name__ == "__main__":
    build()
