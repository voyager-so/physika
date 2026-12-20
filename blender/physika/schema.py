# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared by the extension and the standalone CLI. No Blender imports."""
from copy import deepcopy
from difflib import get_close_matches
from functools import wraps
import math

# Stable IDs in the private playback stream, independent of schema row order.
PLAYBACK = ("concrete", "wood", "glass")
# kg/m³ and nominal bond strength in Pa.
FRACTURE = dict(concrete=(2350, 2e6), wood=(650, .6e6), glass=(2500, .25e6), stone=(2700, 4e6),
                brick=(1850, 1.5e6), plaster=(950, .5e6))
SURFACE = dict(
    concrete=dict(depth=.23, frequency=4., roughness=.62, grain=1.),
    wood=dict(depth=.24, frequency=10., roughness=.36, grain=45.),
    glass=dict(depth=.023, frequency=4., roughness=.28),
    brick=dict(depth=.18, frequency=5., roughness=.6, grain=1.),
    plaster=dict(depth=.12, frequency=6., roughness=.5, grain=1.),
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
SMOKE = dict(concrete_dust=(.18, .16, 2.6), wood_dust=(.065, .28, 1.7), glass_dust=(.018, .55, .85),
             debris_dust=(.11, .24, 2.), demolition_dust=(.3, .22, 6.), steam=(.08, 0., .65))
SHAPING = dict(swirl_size=dict(unit="m", min=.001, max=1000),
               disturbance=dict(unit="m/s²", min=0, max=100),
               sharpening=dict(unit="1/s", min=0, max=100),
               vorticity=dict(unit="1/s", min=0, max=100))
MODULES = {
    "fire": dict(
        output="One native OpenVDB sequence with density, temperature, flame and front per record.",
        material="wood", cells=16, example='v.fire(log, material="wood", voxel=.025)',
        parameters=dict(**SHAPING, amount=AMOUNT, voxel=dict(unit="m", min=.005, max=1),
                        blast_strength=dict(unit="impulse scale per outlet", min=0, max=1000000),
                        blast_speed=dict(unit="m/s", min=.01, max=10000),
                        heat_rate=dict(unit="W/m³", min=0, max=3.4028234e38),
                        heat_rate_k_s=dict(unit="K/s", min=0, max=3.4028234e38),
                        premixed=dict(unit="mass fraction", min=0, max=1),
                        turbulence=dict(unit="m/s", min=0, max=10),
                        ignition=dict(unit="K", min=293, max=4000),
                        shredding=dict(unit="m/s²", min=0, max=100),
                        start=dict(unit="s", min=0, max=86400), duration=dict(unit="s", min=0, max=86400),
                        **{f"wind_{a}": dict(unit="m/s", min=-100, max=100) for a in "xyz"}),
        units=dict(area="m³/s", fall="m/s", life="s", speed="m/s", burn="1/s", heat="K", cooling="s", soot="1/m"),
        profiles=dict(wood=(.004, 0, 4., .5, 5., 2000., .8, 1.2),
                      gasoline=(.012, 0, 6., 1., 10., 2200., .55, 28.),
                      explosion=(1., 0, 8., 12., 15., 2300., .4, 3.),
                      campfire=(.007, 0, 5., .65, 5., 1950., .9, 1.6),
                      torch=(.003, 0, 2., 1.6, 8., 2100., .6, .65),
                      house_fire=(.04, 0, 10., 1., 4., 2050., 1.2, 3.2),
                      candle=(.0000035, 0, 1., .1, 8., 1750., .3, .02))),
    "debris": dict(
        output="Each chip has a persistent ID in the take. Blender plays the chips from per-material PC2 mesh caches.",
        material=DEFAULT, inherit="physika_fracture_material",
        example='v.debris(wall, material="wood", amount=2)',
        parameters=dict(amount=AMOUNT),
        units=dict(length="m", width="ratio", thickness="ratio", count="chips", launch="ratio",
                   restitution="ratio", friction="ratio"), profiles=DEBRIS),
    "smoke": dict(
        output="Dust requires a usable Metal or Vulkan GPU. Without one, the bake skips gas and reports why. Each record produces a density grid for OpenVDB playback.",
        material="concrete_dust", cells=20,
        example='v.smoke(wall, material="glass_dust", voxel=0.05)',
        parameters=dict(**SHAPING, amount=AMOUNT, voxel=dict(unit="m", min=.01, max=1),
                        turbulence=dict(unit="m/s", min=0, max=10)),
        units=dict(area="m²", fall="m/s", life="s"), profiles=SMOKE),
}
for kind, spec in MODULES.items():
    spec["targets"] = TARGETS
    defaults = dict(amount=1.) if kind == "debris" else dict(
        amount=1., turbulence=.68, swirl_size=.35, disturbance=.8, sharpening=.6, vorticity=1.)
    spec["presets"] = {name: dict(**defaults, profile=dict(zip(spec["units"], values)))
                       for name, values in spec.pop("profiles").items()}
    if kind == "fire":
        spec["targets"] = ("Use rigid mesh origins as fuel outlets. Place the origin near an exposed surface. "
                           "Fire includes smoke density. Use smoke() for break dust.")
        for key, preset in spec["presets"].items():
            preset.update(blast_strength=16000. if key == "explosion" else 0., blast_speed=24.,
                          premixed=1. if key == "explosion" else 0., start=0., duration=.12 if key == "explosion" else 0.,
                          wind_x=0., wind_y=0., wind_z=0., turbulence=.15, ignition=650., shredding=2.)
        spec["presets"]["candle"].update(swirl_size=.04, turbulence=.02, disturbance=.1)
        spec["presets"]["torch"].update(swirl_size=.12, disturbance=8., shredding=10.)
        spec["presets"]["gasoline"].update(ignition=550., disturbance=12., shredding=16., vorticity=4.)
        spec["presets"]["house_fire"].update(swirl_size=1.)
    elif kind == "smoke":
        spec["presets"]["steam"].update(turbulence=.1, swirl_size=.15, sharpening=0.)
    if "inherit" in spec:
        spec["default_source"] = f"First target’s fracture material, otherwise {spec['material']}."
    else:
        spec["default_source"] = (f"The default is {spec['material']}. Voxel width is the first target’s longest dimension "
                                  f"divided by {spec['cells']}, clamped to the voxel range.")


MODULES["liquid"] = dict(
    targets="One stationary axis-aligned box without a rigid body. Set inflow=1 and a nonzero velocity for a continuous inlet.",
    output="Native animated meshes from the world bake. Liquid pressure and viscous shear act on dynamic rigid bodies, whose motion displaces the liquid.",
    material="water", cells=24, default_source="Water, with 24 voxels along the longest dimension.",
    example='v.liquid(pool, material="water", voxel=0.05)',
    parameters=dict(voxel=dict(unit="m", min=.01, max=1), inflow=dict(unit="0 or 1",min=0,max=1),
                    **{k:dict(unit="m/s",min=-100,max=100) for k in ("vx","vy","vz")}),
    units=dict(density="kg/m³", viscosity="m²/s"),
    presets={name: dict(vx=0,vy=0,vz=0,inflow=0,profile=dict(density=rho, viscosity=nu))
             for name, rho, nu in (("water", 1000, 1e-6), ("honey", 1420, .007), ("mud", 1650, .025))})

FABRICS = dict(cotton=(.18, .00008, .08, .45, .006), silk=(.065, .00015, .3, .22, .004),
               denim=(.42, .00003, .012, .55, .008), leather=(.8, .00006, .004, .62, .009),
               rubber_sheet=(1.1, .003, .05, .85, .006), sail=(.25, .000012, .02, .3, .006))
fabric_units = dict(density="kg/m²", stretch="m/N", bend="1/(N·m)", friction="ratio", shell="m")
MODULES["cloth"] = dict(
    output="Bake cloth records to native PC2 Mesh Caches beside the saved blend.",
    material="cotton", default_source="Cotton unless specified.",
    example='v.cloth(banner, material="cotton", pins="Hem", wind_x=5)',
    targets="One triangle or polygon mesh. Pins follow a named vertex group.",
    blender_pressure="Bake an existing Cloth modifier with bpy.ops.physika.bake_cloth(). Volume feedback uses "
                     "one chamber per closed, consistently wound shell with nonzero initial volume. "
                     "Pressure Scale (kPa) scales "
                     "the uniform offset and volume feedback. Custom Volume (m³) replaces each rest "
                     "volume. At or below 1 cm³, volume feedback stops. Fluid Density still applies, "
                     "adding weight when positive and "
                     "external buoyancy when negative. Open sheets accept constant pressure with zero "
                     "Custom Volume and no fluid. Zero scale and no fluid give no load. "
                     "Pressure vertex groups and internal springs "
                     "are unsupported.",
    units=fabric_units,
    parameters=dict(pins=dict(unit="vertex group", type="string"),
                    **{"wind_"+axis: dict(unit="m/s", min=-100, max=100) for axis in "xyz"}),
    presets={key: dict(profile=dict(zip(fabric_units, values)), pins="", wind_x=0., wind_y=0., wind_z=0.)
             for key, values in FABRICS.items()})


def playback_material(material):
    return "concrete" if material in ("stone", "brick", "plaster") else material


def defaults(kind, obj):
    spec = MODULES[kind]
    if "inherit" in spec:
        material = obj.get(spec["inherit"], spec["material"])
        return playback_material(material), {}
    if "cells" not in spec:
        return spec["material"], {}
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


HELP_TOPICS = (*MODULES, "fracture", "force", "rigid", "box", "float_box", "bake",
               "mantaflow", "export", "export-vdb")


@public("help", "Pass a module name.")
def help(module):
    if module == "bake":
        return dict(ok=True, module=module, example="report = v.bake()",
                    targets="Save first in Object Mode. Match scene and rigid cache ranges. Bake scripted cloth "
                            "separately. For existing modifiers use bpy.ops.physika.bake_cloth() or "
                            "bpy.ops.physika.bake_gas() for a Fluid domain.",
                    output="Check warnings and gas_skipped, then save with external caches. Clear before rebaking.")
    if module == "rigid":
        return dict(ok=True, module=module, example="bpy.ops.rigidbody.object_add()",
                    targets="In Blender select a mesh and make it active. Use PASSIVE for a fixed collider "
                            "or ACTIVE for a dynamic body. Set Animated for prescribed motion.",
                    standalone="Use scene.box, scene.sphere or scene.mesh in Python. See pk.help('box').")
    if module == "box":
        return dict(ok=True, module=module, example='scene.box("Crate", (.3, .3, .3), position=(0, 0, 1))',
                    targets="Standalone Python. Use full XYZ dimensions in metres and the center position. "
                            "Mass defaults to 1 kg. Set static=True for a fixed obstacle.",
                    parameters=dict(size="XYZ m", position="XYZ m", velocity="XYZ m/s", mass="kg"))
    if module == "float_box":
        return dict(ok=True, module=module, example="scene.float_box(crate, density=500)",
                    targets="Standalone Python. Set mass on an active box from density in kg/m³ times volume. "
                            "Add water separately with scene.liquid(pool).")
    if module == "mantaflow":
        return dict(ok=True, module=module, example="bpy.ops.physika.bake_gas()",
                    targets="Make the gas or liquid domain active in a saved Blender file in Object Mode.",
                    output="Check FINISHED and blockers in the translation report, then save the project. "
                           "Smoke and fire (Preview) need hardware Metal or Vulkan. Liquids need Metal or Vulkan. "
                           "Software Vulkan can be very slow for liquids. Only combined bakes report gas_skipped. "
                           "The ordinary scene bake does not import Fluid domains.")
    if module == "export":
        return dict(ok=True, module=module, example='take.export("shot.abc")',
                    targets="Standalone .vsim take. In Blender use its own exporters for evaluated meshes.",
                    rigid="Animated .glb, .vat, Alembic or USD (usd extra).",
                    liquid="Use .abc or .usdc for changing topology.",
                    cloth="Use .abc, .usdc or .vat (mesh.glb, textures and shader playback). "
                          "For a short self-contained GLB, sample each frame into Blender shape keys.",
                    volumes="Use take.export_vdb(directory) for smoke, fire or dust.")
    if module == "export-vdb":
        return dict(ok=True, module=module, example="physika export-vdb shot.vsim -o volumes --json",
                    output="One numbered sequence per gas grid in a fresh directory. Check gas_skipped first. "
                           "Blender already writes VDBs beside the saved project.")
    if module == "force":
        return dict(ok=True, module=module, targets="One or more rigid bodies.",
                    example='v.force(ball, "-inputs.k * p.velocity", inputs={"k": 2})',
                    parameters=dict(force="float3 expression in N", torque="float3 expression in N*m",
                                    inputs="named scalars or triples", bodies="named rigid bodies"),
                    state="p.position (COM), p.velocity, p.inverseMass, p.time, p.dt, p.id == bodies.anchor.id",
                    operations="+ - * / .x .y .z ?: float3 dot cross length normalize min max abs sqrt sin cos",
                    example_spring='v.force(a, "5*(bodies.anchor.position-p.position)", bodies={"anchor": b})')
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
                    "Choose a topic from " + ", ".join(HELP_TOPICS) + ". "
                    "For bpy.ops.physika.bake_gas() use help('mantaflow').")
    spec = deepcopy(MODULES[module])
    if module == "smoke":
        spec.update(status="Preview", known_differences=[
            "Smoke height, rise speed and density can differ from Mantaflow."],
            review="Compare a short bake with Mantaflow before rendering a full sequence.")
    if module == "fire":
        spec.update(status="Preview", known_differences=[
            "Flame brightness, height and motion can differ from Mantaflow.",
            "Smoke can rise at a different speed or have a different density.",
            "Fireballs may split into separate cores or fade early."],
            review="Compare a short bake with Mantaflow before rendering a full sequence.")
    if module in ("smoke", "fire"):
        spec["heating"] = ("Use fire(amount=0, heat_rate=120000) for a fuel-free heater in W/m³, "
                           "or heat_rate_k_s=100 for local K/s. Continuous gas flows take the same "
                           "keys per flow. Temperature is an inflow target. Fracture dust carries no heat.")
    spec.pop("inherit", None)
    return dict(ok=True, module=module, **spec)


def gas_clip(bounds, h):
    lo, hi = bounds
    clip = [[math.ceil(x/h) for x in lo], [math.ceil(x/h)-1 for x in hi]]
    if any(a > b for a, b in zip(*clip)):
        raise Error("fire", "unsupported", "Gas bounds contain no voxel centres.",
                    "Expand the bounds or reduce voxel spacing.", path="bounds")
    return clip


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
    if "heat_rate" in overrides and "heat_rate_k_s" in overrides:
        raise Error(kind, "unsupported", "heat_rate and heat_rate_k_s cannot be combined.",
                    "Choose heat_rate in W/m³ or heat_rate_k_s in K/s.", path="heat_rate_k_s")
    for key, value in overrides.items():
        if kind == "fire" and key == "bounds":
            if not (isinstance(value, (list, tuple)) and len(value) == 2 and
                    all(isinstance(v, (list, tuple)) and len(v) == 3 and
                        all(type(x) in (int, float) and math.isfinite(x) for x in v) for v in value)
                    and all(a < b for a, b in zip(*value))):
                raise Error(kind, "unsupported", "Invalid fire bounds.", "Supply two ordered XYZ corners in metres.")
            values[key] = [list(v) for v in value]
            continue
        if key not in params:
            match = get_close_matches(key, params, n=1, cutoff=0)
            raise Error(kind, "unknown_key", f"Unknown {kind} key {key!r}. Did you mean {match[0]!r}?",
                        "Valid keys are " + ", ".join(params), path=key)
        if key == "blast_strength" and material != "explosion" and value:
            raise Error(kind, "unsupported", "Blast requires explosion.", "Use material='explosion'.", path=key)
        p = params[key]
        if p.get("type") == "string":
            if not isinstance(value, str):
                raise Error(kind, "unsupported", "Invalid group.", "Use a vertex group name.", path=key)
            values[key] = value
            continue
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
    # Validate new declarations here. Existing records must remain
    # editable if their old bounds contain no cells at the stored pitch.
    if "bounds" in values and "voxel" in values:
        gas_clip(values["bounds"], values["voxel"])
    if kind == "cloth" and (len(objects) != 1 or
                            (values["pins"] and values["pins"] not in first.vertex_groups)):
        raise bad(kind, "Use one mesh and an existing pin group.")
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


def force_row(rows, targets, resolve, name, force, torque, inputs, bodies):
    row = dict(kind="force", name=name, targets=[resolve(o) for o in targets],
               bodies={k: resolve(v) for k, v in (bodies or {}).items()},
               inputs=deepcopy(inputs or {}), force=force, torque=torque)
    validate_rows([row])
    for i, old in enumerate(rows):
        if (old["kind"], old["name"]) == ("force", name):
            rows[i] = row
            break
    else:
        rows.append(row)
    return deepcopy(row)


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
        if isinstance(kind, str) and kind != "force" and kind not in MODULES:
            raise UnsupportedModule("intent", "unsupported", f"This Physika version cannot read {kind!r} records.",
                                    "Open the file with the Physika version that created it or a newer version.",
                                    record=name)
        if kind == "force":
            if set(row) != {"kind", "name", "targets", "bodies", "inputs", "force", "torque"}:
                raise ValueError("Invalid force program")
            for key in ("force", "torque"):
                if not isinstance(row[key], str) or not row[key].strip():
                    raise ValueError("Expected force and torque expressions")
            for key in ("bodies", "inputs"):
                if not isinstance(row[key], dict) or any(not isinstance(k, str) or not k.isascii()
                                                         or not k.isidentifier() for k in row[key]):
                    raise ValueError("Expected named force bindings")
            if any(not isinstance(k, str) or not k for k in row["bodies"].values()):
                raise ValueError("Invalid body reference")
            for v in row["inputs"].values():
                values = v if isinstance(v, (list, tuple)) else [v]*3
                if len(values) != 3 or any(type(x) not in (float, int) or not math.isfinite(x) for x in values):
                    raise ValueError("Force inputs must be finite scalars or triples")
            continue
        values = {k: v for k, v in row.items() if k not in ("kind", "name", "targets", "material", "profile")}
        if "solver" in values and (kind, values.pop("solver")) != ("smoke", "smoke"):
            raise ValueError("Invalid smoke solver")
        row.pop("solver", None)  # 0.2 explicit concrete smoke
        expanded = expand(kind, row["material"], values)
        # Early fire studies stored heat yield before the change to
        # adiabatic temperature. Recognize only those exact preset rows.
        if kind == "fire" and row["material"] in ("wood", "gasoline", "explosion", "candle") and "profile" in row:
            heat, cooling = {"wood": (850., .45), "gasoline": (1050., .4),
                             "explosion": (1150., .32), "candle": (900., .22)}[row["material"]]
            previous = expanded["profile"]
            if row["material"] == "gasoline":
                previous = dict(previous, soot=2.8)
            if row["material"] == "candle":
                previous = dict(previous, area=.00006)
            if row["profile"] in (previous, dict(previous, heat=heat, cooling=cooling)):
                row["profile"] = expanded["profile"]
        if ("profile" in row and row["profile"] != expanded["profile"]) or (
                require_resolution and kind in ("smoke", "fire", "liquid") and "voxel" not in values):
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
        records = deepcopy(manifest["intent"])
        for row in records:
            if row["kind"]=="liquid":
                for key in ("x","y","z","sx","sy","sz"):
                    row.pop(key,None)
        rows = validate_rows(records, require_resolution=False)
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
            defaults = ", ".join(str(row.get(key, "size" if key == "voxel" else 0)) for row in spec["presets"].values())
            if p.get("type") == "string":
                yield f"| {key} | {p['unit']} | name | unpinned |"
                continue
            yield f"| {key} | {p['unit']} | {p['min']}–{p['max']} | {defaults} |"
        yield ""


def engine_header():
    # Keep standalone engine builds independent of Blender and Python.
    lines = ["// SPDX-License-Identifier: MIT OR Apache-2.0",
             "// Generated by blender/physika/schema.py --engine", "#pragma once",
             "#include <string>", "", "namespace physika::effects {"]
    for kind, spec in MODULES.items():
        if kind in ("cloth","liquid"):
            continue
        names = list(spec["presets"]) if kind == "fire" else list(SMOKE) if kind == "smoke" else PLAYBACK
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
