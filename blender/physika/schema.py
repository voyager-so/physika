# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared by the extension and the standalone CLI. No Blender imports."""
from copy import deepcopy
from difflib import get_close_matches
from functools import wraps

# Stable IDs in the private playback stream, independent of schema row order.
PLAYBACK = ("concrete", "wood", "glass")
# kg/m³ and nominal bond strength in Pa.
FRACTURE = dict(concrete=(2350, 2e6), wood=(650, .6e6), glass=(2500, .25e6), stone=(2700, 4e6))
SURFACE = dict(
    concrete=dict(depth=.23, frequency=4., roughness=.62, grain=1.),
    wood=dict(depth=.24, frequency=10., roughness=.36, grain=45.),
    glass=dict(depth=.023, frequency=4., roughness=.28),
    stone=dict(depth=.27, frequency=2.2, roughness=.48, grain=1.))
DEFAULT = "concrete"
CUT = dict(count=dict(default=32, min=2, max=50000), seed=dict(default=1, min=0, max=2147483647),
           strength=dict(default=1, min=0), detail=dict(default=None, min=0, max=6),
           relief=dict(default=1., min=0., max=2.))
AMOUNT = dict(unit="multiplier", min=0, max=100)
TARGETS = ("Use a fractured source or rigid roots joined by enabled breakable Fixed constraints "
           "with a dynamic endpoint. Use the root for compound bodies.")
DEBRIS = dict(concrete=(.038, .74, .49, 12, .43, .31, .58),
              wood=(.068, .16, .09, 8, .55, .24, .52),
              glass=(.043, .59, .065, 17, .63, .39, .38))
SMOKE = dict(concrete_dust=(.18, .16, 2.6), wood_dust=(.065, .28, 1.7), glass_dust=(.018, .55, .85))
MODULES = {
    "debris": dict(
        output="Each chip has a persistent ID in the take. Blender plays the chips from per-material PC2 mesh caches.",
        material=DEFAULT, inherit="physika_fracture_material",
        example='v.debris(wall, material="wood", amount=2)',
        parameters=dict(amount=AMOUNT),
        units=dict(length="m", width="ratio", thickness="ratio", count="chips", launch="ratio",
                   restitution="ratio", friction="ratio"), profiles=DEBRIS),
    "smoke": dict(
        output="CPU dust emits at breaks and impacts. Each record produces a density grid for OpenVDB playback.",
        material="concrete_dust", cells=20,
        example='v.smoke(wall, material="glass_dust", voxel=0.05)',
        parameters=dict(amount=AMOUNT, voxel=dict(unit="m", min=.01, max=1),
                        turbulence=dict(unit="m/s", min=0, max=10)),
        units=dict(area="m²", fall="m/s", life="s"), profiles=SMOKE),
}
for kind, spec in MODULES.items():
    spec["targets"] = TARGETS
    defaults = dict(amount=1.) if kind == "debris" else dict(amount=1., turbulence=.68)
    spec["presets"] = {name: dict(**defaults, profile=dict(zip(spec["units"], values)))
                       for name, values in spec.pop("profiles").items()}
    if "inherit" in spec:
        spec["default_source"] = f"First target’s fracture material, otherwise {spec['material']}."
    else:
        spec["default_source"] = (f"{spec['material']}. Voxel width is the first target’s longest dimension "
                                  f"divided by {spec['cells']}, clamped to the voxel range.")


def playback_material(material):
    return "concrete" if material == "stone" else material


def defaults(kind, obj):
    spec = MODULES[kind]
    if "inherit" in spec:
        material = obj.get(spec["inherit"], spec["material"])
        return playback_material(material), {}
    p = spec["parameters"]["voxel"]
    return spec["material"], dict(voxel=min(p["max"], max(p["min"], max(obj.dimensions) / spec["cells"])))


def public(module, fix):
    def decorate(fn):
        @wraps(fn)
        def call(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except Error:
                raise
            except Exception as exc:
                raise Error(module, "unsupported", str(exc) or type(exc).__name__, fix) from exc
        return call
    return decorate


class Error(RuntimeError):
    def __init__(self, module, reason, message, fix, **details):
        self.report = dict(ok=False, code=f"{module}.{reason}", module=module,
                           message=message, fix=fix, **details)
        self.code = self.report["code"]
        super().__init__(message)


class UnsupportedModule(Error, AttributeError):
    """Absent modules also behave correctly with hasattr and getattr."""


@public("help", "Pass a module name.")
def help(module):
    if module == "fracture":
        return dict(ok=True, module=module, material=DEFAULT, parameters=dict(deepcopy(CUT), mode=dict(default="precut", choices=["precut", "impact"]),
                                    min_size=dict(default=.05, unit="m")),
                    example='v.fracture(wall, material="concrete", count=200, seed=1)',
                    modes=dict(precut="Use count to create bonded pieces immediately. "
                                        "Only precut supports detail and relief for rendered cuts.",
                               impact="Omit count. Collisions can split the intact mesh during bake. "
                                      "Minimum piece volume is min_size ** 3 in cubic metres."),
                    mass="Leave the mesh without a rigid body to use preset density. An existing active "
                         "rigid body's mass (even the default 1 kg) is split among pieces by volume.",
                    units=dict(density="kg/m³", stress="Pa"),
                    presets={k: dict(density=d, stress=s, **SURFACE[k]) for k, (d, s) in FRACTURE.items()})
    if not isinstance(module, str) or module not in MODULES:
        raise UnsupportedModule(str(module), "unsupported", f"Unsupported module {module}.",
                    "Choose " + " or ".join((*MODULES, "fracture")) + ".")
    spec = deepcopy(MODULES[module])
    spec.pop("inherit", None)
    return dict(ok=True, module=module, **spec)


def expand(kind, material, overrides):
    if kind not in MODULES:
        raise UnsupportedModule(str(kind), "unsupported", f"Unsupported declaration {kind}.",
                                "Choose " + " or ".join(MODULES) + ".")
    spec = help(kind)
    presets = spec["presets"]
    if not isinstance(material, str) or material not in presets:
        raise Error(kind, "unsupported", f"Unsupported {kind} material {material!r}.",
                    "Choose from " + ", ".join(presets), path="material")
    values = presets[material]
    params = spec["parameters"]
    for key, value in overrides.items():
        if key not in params:
            match = get_close_matches(key, params, n=1, cutoff=0)
            raise Error(kind, "unknown_key", f"Unknown {kind} key {key!r}. Did you mean {match[0]!r}?",
                        "Valid keys are " + ", ".join(params), path=key)
        p = params[key]
        if type(value) not in (int, float) or not p["min"] <= value <= p["max"]:
            raise Error(kind, "unsupported", f"Invalid {key} value {value!r}.",
                        f"Use {p['min']} to {p['max']} ({p['unit']}).", path=key)
        values[key] = value
    return values


def bad(kind, message):
    return Error(kind, "bad_target", message, "Use unique editable meshes in the active scene.", path="targets")


def declare(rows, names, sources, kind, objects, name, material, overrides):
    """Resolve defaults and upsert the record after validating host targets."""
    first = objects[0]
    implicit = name is None
    if implicit:
        name = first.name
    if not isinstance(name, str) or not name.strip():
        raise Error(kind, "invalid_name", "Empty or invalid name.", "Use a nonempty string.", path="name")
    preset, params = defaults(kind, first)
    if material is None:
        material = preset
    values = expand(kind, material, {**params, **overrides})
    if len(set(objects)) != len(objects):
        raise bad(kind, "Duplicate source.")
    resolve = sources(len(objects))
    keys = [resolve(o) for o in objects]
    if implicit:
        previous = names.get(kind + ":" + keys[0])
        used = {r["name"] for r in rows if r["kind"] == kind}
        if any(r["kind"] == kind and r["name"] == previous and r["targets"][0] == keys[0] for r in rows):
            name = previous
        elif name in used:
            name = next(f"{first.name}.{i:03}" for i in range(1, len(used)+1)
                        if f"{first.name}.{i:03}" not in used)
    row = dict(kind=kind, name=name, targets=keys, material=material, **values)
    for i, old in enumerate(rows):
        if (old["kind"], old["name"]) == (kind, name):
            rows[i] = row
            break
    else:
        rows.append(row)
    return row


def validate_rows(rows, *, require_resolution=True):
    if not isinstance(rows, list):
        raise ValueError
    seen = set()
    for row in rows:
        kind, name = row["kind"], row["name"]
        keys = row["targets"]
        if (not isinstance(name, str) or not name.strip() or not isinstance(keys, list) or not keys
                or not all(isinstance(k, str) and k for k in keys) or len(set(keys)) != len(keys)
                or (kind, name) in seen):
            raise ValueError("Invalid intent record")
        seen.add((kind, name))
        values = {k: v for k, v in row.items() if k not in ("kind", "name", "targets", "material", "profile")}
        expanded = expand(kind, row["material"], values)
        if ("profile" in row and row["profile"] != expanded["profile"]) or (
                require_resolution and kind == "smoke" and "voxel" not in values):
            raise ValueError
        row.update(expanded)
    return rows


@public("inspect", "Supply a version 2 manifest with objects and intent.")
def inspect(manifest):
    """Inspect intent without loading geometry or requiring Blender."""
    if not isinstance(manifest, dict) or type(manifest.get("physika")) is not int or manifest["physika"] != 2:
        raise Error("inspect", "unsupported", "Unknown manifest version.", "Use physika=2.", path="physika")
    try:
        if not isinstance(manifest["objects"], list):
            raise ValueError
        keys = [obj["key"] for obj in manifest["objects"]]
        if not all(isinstance(key, str) and key for key in keys) or len(keys) != len(set(keys)):
            raise ValueError
        rows = validate_rows(deepcopy(manifest["intent"]), require_resolution=False)
    except (KeyError, ValueError, TypeError) as exc:
        raise Error("intent", "invalid", "Invalid objects or intent.", "Use unique keys and named records.") from exc
    known = set(keys)
    for row in rows:
        if not known.issuperset(row["targets"]):
            raise Error(row["kind"], "bad_target", "Unknown source in " + row["name"],
                        "Use a key from objects.", path="targets", record=row["name"])
    return dict(ok=True, intent=rows, baked=False, resumable=False, take=None, outputs=[])


def markdown():
    for kind in MODULES:
        spec = help(kind)
        yield f"### {kind}"
        yield ""
        yield f"`{spec['example']}`"
        yield ""
        yield spec["targets"]
        yield ""
        yield spec["output"]
        yield ""
        yield "Presets include " + ", ".join(spec["presets"]) + ". " + spec["default_source"]
        yield ""
        yield "| Preset | " + " | ".join(f"{k} ({v})" for k, v in spec["units"].items()) + " |"
        yield "| --- |" + " --- |" * len(spec["units"])
        for name, row in spec["presets"].items():
            yield f"| {name} | " + " | ".join(map(str, row["profile"].values())) + " |"
        yield ""
        yield "| Override | Unit | Range | Defaults in preset order |"
        yield "| --- | --- | --- | --- |"
        for key, p in spec["parameters"].items():
            defaults = ", ".join(str(row.get(key, "size")) for row in spec["presets"].values())
            yield f"| {key} | {p['unit']} | {p['min']}–{p['max']} | {defaults} |"
        yield ""


def engine_header():
    # Keep standalone engine builds independent of Blender and Python.
    lines = ["// SPDX-License-Identifier: MIT OR Apache-2.0",
             "// Generated by blender/physika/schema.py --engine", "#pragma once",
             "#include <string>", "", "namespace physika::effects {"]
    for kind, spec in MODULES.items():
        names = [m + ("_dust" if kind == "smoke" else "") for m in PLAYBACK]
        lines.append(f"struct {kind}_profile {{ float " + ", ".join(spec["units"]) + "; };")
        lines.append(f"inline constexpr {kind}_profile {kind}_profiles[] = {{")
        for name in names:
            row = spec["presets"][name]["profile"]
            lines.append("  {" + ", ".join(f"{float(row[k])}f" for k in spec["units"]) + "},")
        lines.append("};")
        lines.append(f"inline int {kind}_material(const std::string &name) {{")
        for i, preset in enumerate(names):
            material = preset.removesuffix("_dust").upper()
            lines.append(f'  if (name == "{material}") return {i};')
        lines.extend(["  return -1;", "}"])
        for key, p in spec["parameters"].items():
            lines.append(f"inline bool {kind}_{key}(float v) {{ return v >= {float(p['min'])}f && v <= {float(p['max'])}f; }}")
    return "\n".join([*lines, "}", ""])


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--engine"]:
        print(engine_header(), end="")
    else:
        print("\n".join(markdown()))
