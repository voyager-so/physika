# SPDX-License-Identifier: GPL-3.0-or-later
"""Read evaluated fluid settings without modifying Fluid modifiers or their caches."""
from pathlib import Path
from uuid import uuid4
import json
import re

import bpy
from mathutils import Vector


# Empirical Blender units to the fire profile.
# Match the integral of the soft emission band, leaving sink distances intact.
_EMISSION_WIDTH = .65
# Blender advances 0.1 solver units per frame at 25 fps.
_SOLVER_RATE = 2.5
# One Blender fuel unit represents an ambient charge (smoke/module.h).
_FUEL = 1.2 / 15
_TEMPERATURE = 100.


def _value(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "name"):
        return value.name
    return list(value)


class Translation:
    def __init__(self, graph):
        self.graph = graph
        self.properties = []
        self.blockers = []

    def read(self, obj, settings, names):
        values = {}
        for key in names.split():
            value = _value(getattr(settings, key))
            self.properties.append(dict(object=obj.name, property=key, value=value))
            values[key] = value
        return values

    def block(self, obj, key, remedy):
        self.blockers.append(dict(object=obj.name, property=key, remedy=remedy))

    def domain(self, obj, d):
        read = lambda names: self.read(obj, d, names)
        if d.domain_type == "LIQUID":
            from .manta_liquid import domain_settings
            values = domain_settings(self, obj, d)
        else:
            values = read("domain_type resolution_max use_adaptive_domain use_noise use_guide "
                      "cache_frame_start cache_frame_end cache_frame_offset time_scale "
                      "alpha beta vorticity burning_rate flame_smoke flame_smoke_color "
                      "flame_vorticity flame_ignition flame_max_temp use_dissolve_smoke "
                      "delete_in_obstacle fluid_group effector_group force_collection "
                      "use_adaptive_timesteps cfl_condition timesteps_min timesteps_max")
        self.read(obj, d, "cache_type cache_directory cache_resumable cache_data_format cache_mesh_format "
                  "cache_noise_format openvdb_cache_compress_type openvdb_data_depth "
                  "export_manta_script gravity")
        self.read(obj, d.effector_weights, "gravity all")
        if d.use_guide:
            values.update(read("guide_source guide_parent guide_alpha guide_beta guide_vel_factor"))
            if d.guide_source == "DOMAIN":
                parent = d.guide_parent
                source = next((m.domain_settings for m in parent.modifiers
                               if m.type == "FLUID" and m.fluid_type == "DOMAIN"), None) if parent else None
                if (not source or parent == obj or source.use_adaptive_domain or
                        not source.has_cache_baked_data or source.cache_type == "REPLAY"):
                    self.block(obj, "guide_source", "Choose a separate baked, fixed-size Modular or All domain "
                               "as parent, or use Effector guides.")
        if not all(-1048574 <= endpoint+d.cache_frame_offset <= 1048574
                   for endpoint in (d.cache_frame_start, d.cache_frame_end)):
            self.block(obj, "cache_frame_offset", "Keep the shifted range inside Blender's playback range.")
        if values.get("use_noise"):
            values.update(read("noise_scale noise_strength noise_pos_scale noise_time_anim highres_sampling"))
        if values.get("use_dissolve_smoke"):
            values.update(read("dissolve_speed use_dissolve_smoke_log"))
        if values.get("use_adaptive_domain"):
            values.update(read("additional_res adapt_margin adapt_threshold"))
        values["walls"] = {}
        for side in ("left", "right", "front", "back", "bottom", "top"):
            key = "use_collision_border_" + side
            values["walls"][side] = "closed" if read(key)[key] else "open"
        # Fluid can replace the evaluated mesh with a cropped cache. Use
        # the original cage for extents and the evaluated transform for poses.
        for modifier in obj.modifiers:
            if modifier.type == "FLUID" and modifier.fluid_type == "DOMAIN":
                break
            # Removed legacy modifiers survive versioning as inert base RNA
            # objects. They have no operator and cannot change the cage.
            if modifier.bl_rna.identifier == "Modifier" and not modifier.type:
                continue
            if modifier.show_viewport or modifier.show_render:
                self.block(obj, modifier.name, "Apply geometry modifiers before the Fluid domain.")
        if obj.original.data.shape_keys:
            self.block(obj, "shape_keys", "Apply shape keys to the domain box.")
        matrix = obj.matrix_world
        corners = [matrix @ v.co for v in obj.original.data.vertices]
        if not corners:
            self.block(obj, "data", "Use a nonempty box as the domain.")
            return values
        lo, hi = [Vector([fn(v[i] for v in corners) for i in range(3)]) for fn in (min, max)]
        if any(matrix[i][j] != 0 for i in range(3) for j in range(3) if i != j):
            self.block(obj, "matrix_world", "Apply domain rotation and use an axis-aligned box.")
        if any(x <= 0 for x in hi-lo):
            self.block(obj, "dimensions", "Give the domain positive dimensions on all axes.")
        scale = values.get("noise_scale", 1)
        length = max(hi-lo)
        values.update(bounds=[list(lo), list(hi)], voxel=length/(d.resolution_max*scale))
        if d.domain_type == "LIQUID":
            values["viscosity"] = d.viscosity_base*10.**(-d.viscosity_exponent) if d.use_diffusion else 0.
            if d.use_viscosity:
                # Mantaflow's high-viscosity grid uses dx = 1 / resolution.
                # Unlike diffusion, its coefficient is passed through unscaled.
                values["viscosity"] += d.viscosity_value * length**2
            if values["viscosity"] > 1:
                self.block(obj, "viscosity_value" if d.use_viscosity else "viscosity_base",
                           "Reduce combined kinematic viscosity to at most 1 m²/s.")
        return values

    def flow(self, obj, f, h):
        read = lambda names: self.read(obj, f, names)
        values = read("flow_type flow_behavior flow_source use_inflow subframes")
        if f.flow_type == "LIQUID":
            self.block(obj, "flow_type", "Exclude liquid emitters from the gas flow collection.")
        if f.flow_source == "PARTICLES":
            values.update(read("particle_system use_particle_size particle_size"))
            if f.particle_system and f.particle_system.settings.child_type != "NONE":
                self.block(obj, "particle_system.child_type", "Disable child particles or bake with Mantaflow.")
            if not f.particle_system:
                self.block(obj, "particle_system", "Select a particle system on this flow.")
        else:
            values.update(read("surface_distance volume_density use_plane_init density_vertex_group use_texture"))
            width = f.surface_distance
            if width and f.flow_behavior != "OUTFLOW":
                # Blender searches one cell diagonal. Integrate sqrt(1 - d/width)
                # up to that cutoff, relative to the full calibrated profile.
                width *= _EMISSION_WIDTH * (1 - max(0., 1 - 1.732/width)**1.5)
            values["thickness"] = width*h
            if f.density_vertex_group and not obj.vertex_groups.get(f.density_vertex_group):
                self.block(obj, "density_vertex_group", "Select an existing vertex group.")
            if f.use_texture:
                values.update(read("noise_texture texture_map_type texture_size texture_offset uv_layer"))
                if not f.noise_texture:
                    self.block(obj, "noise_texture", "Assign a texture or disable texture emission.")
        if f.flow_behavior != "OUTFLOW":
            values.update(read("density smoke_color fuel_amount temperature use_absolute use_initial_velocity"))
            if f.temperature < -2:
                self.block(obj, "temperature", "Set Temperature Difference to -2 or higher or bake with Mantaflow.")
            if f.use_initial_velocity:
                values.update(read("velocity_factor"))
                # Particle systems only inherit motion. Blender retains the
                # mesh controls in RNA after a source switch.
                if f.flow_source == "MESH":
                    values.update(read("velocity_coord velocity_normal velocity_random"))
                    if f.velocity_random:
                        self.block(obj, "velocity_random", "Set random initial velocity to zero.")
        return values

    def effector(self, obj, e, guiding):
        values = self.read(obj, e, "effector_type use_effector surface_distance use_plane_init velocity_factor subframes")
        if e.effector_type == "GUIDE":
            values.update(self.read(obj, e, "guide_mode"))
            if guiding and e.use_effector and e.subframes:
                self.block(obj, "subframes", "Guide velocity uses consecutive frame poses. Set sampling substeps to zero.")
            if guiding and e.use_effector and obj.type != "MESH":
                self.block(obj, "effector_type", "Convert the guide to a mesh to sample its surface velocity.")
        return values


def fluid_field(item, d, report=None):
    from .fields import field_weight
    field = item.field
    if not field or field.type == "NONE":
        return None
    kind = field.type
    weights = d.effector_weights
    group = weights.collection
    weight = field_weight(weights, kind)
    if any(c and item.name not in c.all_objects for c in (group, d.force_collection)):
        return None
    if kind == "FLUID_FLOW":
        target = "ignored, Blender disables fluid feedback on fluid domains"
    elif kind == "BOID":
        target = "ignored, only boids respond"
    elif not field.apply_to_location or weight <= 0:
        target = "ignored, location disabled or zero influence"
    elif kind == "TEXTURE" and (not field.texture or not field.strength):
        target = "ignored, missing texture or zero strength"
    elif kind == "TEXTURE" or field.use_absorption:
        key = "field.type" if kind == "TEXTURE" else "field.use_absorption"
        target = ("Fluid grids cannot query Blender textures." if kind == "TEXTURE" else
                  "Fluid fields do not trace absorption rays. Disable Absorption.")
        if report:
            report.block(item, key, target + " Exclude this field from the domain collection or bake with Mantaflow.")
    else:
        target = {"GUIDE": "Blender fluid point response, particle path controls do not apply",
                  "CHARGE": "neutral fluid, only Flow damping applies",
                  "LENNARDJ": "zero particle radius, only Flow damping applies"}.get(kind, "fluid grid force")
        if not report:
            return True
    if not report:
        return False
    values = dict(object=item.name, weight=weight, target=target)
    for key in ("type shape strength flow noise seed size harmonic_damping use_global_coords "
                "falloff_type falloff_power z_direction use_gravity_falloff use_min_distance "
                "distance_min use_max_distance distance_max use_radial_min radial_min use_radial_max "
                "radial_max radial_falloff apply_to_location use_absorption").split():
        values[key] = _value(getattr(field, key))
        report.properties.append(dict(object=item.name, property="field."+key,
                                      value=values[key], target=target))
    return values


def inspect_domain(context, domain):
    graph = context.evaluated_depsgraph_get()
    report = Translation(graph)
    obj = domain.evaluated_get(graph)
    mod, = [m for m in obj.modifiers if m.type == "FLUID" and m.fluid_type == "DOMAIN"]
    d = mod.domain_settings
    settings = report.domain(obj, d)
    flows, effectors, forces = [], [], []
    for item in sorted(graph.objects, key=lambda ob: ob.name_full):
        field = fluid_field(item, d, report)
        if field:
            forces.append(field)
        for system in item.particle_systems:
            if not system.settings:
                continue
            for slot in ("force_field_1", "force_field_2"):
                kind = getattr(system.settings, slot).type
                if kind != "NONE":
                    report.properties.append(dict(object=item.name, property=system.name+"."+slot,
                                                  value=kind, target="ignored, fluids sample object fields only"))
        for m in item.modifiers:
            if m.type != "FLUID" or m.fluid_type not in {"FLOW", "EFFECTOR"}:
                continue
            flow = m.fluid_type == "FLOW"
            group = d.fluid_group if flow else d.effector_group
            if group and item.name not in group.all_objects:
                continue
            if not m.show_render or not m.show_viewport:
                if m.show_render != m.show_viewport:
                    report.block(item, "show_render", "Match the Fluid viewport and render toggles.")
                continue
            if d.domain_type == "LIQUID":
                after = list(item.modifiers)[list(item.modifiers).index(m)+1:]
                for modifier in after:
                    if modifier.show_viewport or modifier.show_render:
                        report.block(item,modifier.name,"Apply geometry modifiers before Fluid.")
            if flow:
                if d.domain_type == "LIQUID":
                    from .manta_liquid import flow_settings
                    values = flow_settings(report, item, m.flow_settings, settings.get("voxel", 0))
                else:
                    values = report.flow(item, m.flow_settings, settings.get("voxel", 0)*settings.get("noise_scale", 1))
                flows.append(dict(object=item.name, **values))
            else:
                effector = report.effector(item, m.effector_settings, d.use_guide and d.guide_source == "EFFECTOR")
                if effector["effector_type"] == "GUIDE" and (not d.use_guide or d.guide_source != "EFFECTOR"):
                    effector["target"] = "ignored, enable Effector guiding on this domain"
                effectors.append(dict(object=item.name, **effector))
    if d.domain_type == "GAS" and len(flows) > 1:
        # Blender writes inlet heat in collision-relation order. Renaming
        # one of two overlapping emitters must not switch the winner.
        objects = d.fluid_group.all_objects if d.fluid_group else context.view_layer.objects
        order = {item.name: i for i, item in enumerate(objects)}
        flows.sort(key=lambda flow: order.get(flow["object"], len(order)))
    if not flows:
        report.block(obj, "fluid_group", "Include at least one flow in the domain collection.")
    if d.domain_type == "LIQUID":
        from .manta_liquid import validate
        validate(report, obj, settings, flows, effectors)
    return dict(frame=context.scene.frame_current, object=obj.name, domain=settings,
                flows=flows, effectors=effectors, forces=forces, properties=report.properties, blockers=report.blockers)


_TARGETS = {
    "cache_frame_offset": "shift playback only, sample the original bake interval",
    "guide_source": "relax toward guide velocities before projection",
    "guide_alpha": "inverse relaxation rate, in frames",
    "guide_beta": "smooth influence radius in base voxels",
    "guide_vel_factor": "multiplier on guide target velocity",
    "guide_mode": "blend overlapping guide targets in object name order",
    "gravity": "scene gravity when enabled, otherwise domain gravity, multiplied by domain weight",
    "all": "multiplier on all external fields",
    "resolution_max": "largest world extent divided by effective resolution",
    "use_noise": "solve at the requested detail resolution",
    "noise_scale": "multiplier on resolution and smoke emission, with lift in base density units",
    "time_scale": "simulation seconds per frame = time_scale × fps_base / fps",
    "temperature": "Inlet contrast in units of 100 K above ambient.",
    "alpha": "density lift divided by the longest domain side",
    "beta": "lift per temperature unit divided by the longest domain side",
    "use_adaptive_domain": "sparse tile activation",
    "burning_rate": f"consumption × {_SOLVER_RATE*_FUEL} kg/m³/s",
    "flame_vorticity": "confinement per remaining fuel unit per unscaled frame",
    "flame_smoke": "smoke per consumed charge × (0.10 − 0.05 × min(initial charges, 1))",
    "flame_ignition": "flame temperature at zero reaction, 100 K per unit above ambient",
    "flame_max_temp": f"peak flame temperature × {_TEMPERATURE} K above ambient. Playback keeps the authored flame range.",
    "use_dissolve_smoke": "density and heat loss only",
    "dissolve_speed": "inverse loss fraction per unscaled frame",
    "use_dissolve_smoke_log": "Multiply by 1 − step/speed or subtract step/speed, step in unscaled frames.",
    "density": "smoke concentration, additive inflows divide by simulated seconds per frame",
    "fuel_amount": f"{_FUEL} kg/m³ per unit, additive inflows divide by simulated seconds per frame",
    "surface_distance": f"base voxels, emission width × {_EMISSION_WIDTH} with soft profile truncated at 1.732, full distance for sinks",
    "volume_density": "interior volume fraction",
    "use_inflow": "active intervals sampled on cache frames",
    "velocity_factor": "inherited velocity multiplier",
    "velocity_coord": "mesh initial velocity in m/s at inlet faces",
    "velocity_normal": "base cells per solver time unit converted to m/s",
    "density_vertex_group": "triangle corner mask",
    "use_texture": "texture evaluated at triangle corners",
    "flow_behavior": "inflow, single deposition or sink",
    "flow_source": "mesh distance field or binned particle samples",
    "particle_system": "evaluated live parent particles",
    "use_absolute": "target concentration or additive rate",
    "vorticity": "velocity confinement per unscaled frame",
}
for _field in ("cache_type cache_directory cache_resumable cache_data_format cache_mesh_format "
               "cache_noise_format openvdb_cache_compress_type openvdb_data_depth "
               "export_manta_script").split():
    _TARGETS[_field] = "ignored, Physika writes an independent playback sequence"
for _field in ("noise_strength", "noise_pos_scale", "noise_time_anim", "highres_sampling"):
    _TARGETS[_field] = "not applied, full resolution replaces synthetic noise"
for _field in ("cfl_condition", "use_adaptive_timesteps", "timesteps_min", "timesteps_max"):
    _TARGETS[_field] = "Physika CFL subdivision replaces Mantaflow time stepping"
for _field in ("adapt_margin", "adapt_threshold", "additional_res"):
    _TARGETS[_field] = "Physika sparse support replaces Mantaflow adaptive padding"
for _field in ("smoke_color", "flame_smoke_color"):
    _TARGETS[_field] = "linear RGB carried by smoke density"

def write_report(report, path):
    blocked = {(b["object"], b["property"]) for b in report["blockers"]}
    for prop in report["properties"]:
        key = prop["property"]
        prop["status"] = "blocked" if (prop["object"], key) in blocked else "read"
        if "target" not in prop and key.startswith("use_collision_border_"):
            prop["target"] = "closed wall" if prop["value"] else "open boundary"
        elif "target" not in prop and key in _TARGETS:
            prop["target"] = _TARGETS[key]
    Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


def playback(scene):
    return (o for o in scene.objects if o.type == "VOLUME" and "physika_domain" in o
            and "physika_domain_hidden" in o and "physika_domain_hide_render" in o)


def _eye_key(token):
    if not re.fullmatch("[0-9a-f]{32}", token):
        raise ValueError("Invalid gas visibility record")
    return "_physika_gas_" + token


def visibility_record(obj):
    """Publication only hides. A saved True or absent switch was never changed."""
    if "physika_domain_hidden" in obj:
        source = obj.get("physika_domain")
        keys = ("physika_domain_hide_render", "physika_domain_hide_viewport")
    else:
        source = obj.get("physika_water_source")
        keys = ("physika_hidden", "physika_view_hidden")
    if not isinstance(source, bpy.types.Object):
        return None, ()
    return source, tuple(attr for attr, key in zip(("hide_render", "hide_viewport"), keys)
                         if key in obj and not obj[key] and getattr(source, attr))


def restore(scene, links):
    for obj, _ in links:
        original, changes = visibility_record(obj)
        if original and scene in original.users_scene:
            for attr in changes:
                setattr(original, attr, False)
        else:
            original = None
        if "physika_domain_hidden" not in obj:
            continue
        saved = obj["physika_domain_hidden"]
        if isinstance(saved, str):
            key = _eye_key(saved)
            for layer in scene.view_layers:
                if key in layer:
                    if original and original.name in layer.objects:
                        original.hide_set(layer[key], view_layer=layer)
                    del layer[key]
        elif original:
            # Early gas bakes stored just the active layer's eye state.
            original.hide_set(saved)


def playback_collections(scene, domain):
    from . import shared_collections
    local, shared = shared_collections(scene, owner=domain)
    # hide_render belongs to the object, so every scene and every layer
    # using this domain must be covered by the same publication.
    collections = set(domain.users_collection)
    if not collections <= local - shared or any(not c.is_editable for c in collections):
        return set()
    return collections


def _check_owner(scene, domain, kind="gas domain"):
    if not domain.is_editable:
        raise ValueError(f"{domain.name}: Make the {kind} local before baking.")
    # Both render and viewport switches belong to the Object, across scenes.
    from . import shared_collections
    # The domain itself may use its own collection as a flow or effector filter.
    _, shared = shared_collections(scene, owner=domain)
    if domain.users_scene != (scene,) or shared.intersection(domain.users_collection):
        raise ValueError(f"{domain.name}: Use a single-user {kind} in a non-instanced collection before baking.")


def install_volume(scene, domain, first_file, first, last):
    """Publish a completed world-space sequence with the original material."""
    _check_owner(scene, domain)
    path = Path(first_file).resolve(strict=True)
    match = re.fullmatch(r"(.*?)([0-9]+)\.vdb", path.name)
    if not match or last < first:
        raise ValueError("Expected a numbered VDB sequence and a nonempty frame range")
    prefix, digits = match.groups()
    import openvdb
    for offset in range(last-first+1):
        name = f"{prefix}{int(digits)+offset:0{len(digits)}d}.vdb"
        frame = path.with_name(name)
        if not frame.is_file():
            raise FileNotFoundError(frame)
        grids = openvdb.readAllGridMetadata(str(frame))
        if "density" not in {g.name for g in grids}:
            raise ValueError(f"Missing density grid in {frame}")
    from . import dust
    data = bpy.data.volumes.new(domain.name + " Physika")
    obj = bpy.data.objects.new(data.name, data)
    try:
        data.filepath = str(path)
        dust.configure(data)
        data.is_sequence = True
        data.frame_start = first
        data.frame_offset = int(digits) - 1
        data.frame_duration = last-first+1
        data.sequence_mode = 'CLIP'
        if domain.active_material:
            material = domain.active_material
            # Quick Smoke leaves Color Attribute empty. Keep custom
            # links and the source domain's material intact.
            targets = []
            if any(g.name == "color" for g in grids) and material.node_tree:
                targets = [node.name for node in material.node_tree.nodes
                           if node.type == 'PRINCIPLED_VOLUME' and not node.inputs["Color"].is_linked
                           and not node.inputs["Color Attribute"].default_value]
            if targets:
                material = material.copy()
            data.materials.append(material)
            for name in targets:
                node = material.node_tree.nodes[name]
                node.inputs["Color Attribute"].default_value = "color"
                node.inputs["Color"].default_value = (1., 1., 1., 1.)
        return install_playback(scene, domain, obj, playback, dust.retire)
    except BaseException:
        dust.remove(obj)
        raise


def install_playback(scene, domain, obj, outputs, retire, frames=None):
    """Swap playback and remember the source visibility on each view layer."""
    from . import dust
    previous = [o for o in outputs(scene) if o.get("physika_domain") == domain]
    if outputs is playback:
        from .liquid import generated, retire as retire_water
        previous.extend(o for o in generated(scene) if o.get("physika_domain")==domain)
        def retire(old):
            water = [pair for pair in old if pair[0].type == "MESH"]
            dust.retire([pair for pair in old if pair[0].type == "VOLUME"])
            retire_water(water)
    objects = frames or [obj]
    for frame in objects:
        frame["physika_domain"] = domain
    links = dust.cached(scene, lambda _: previous)
    previous = [o for o in previous if "physika_domain_hidden" in o]
    viewport, render = domain.hide_viewport, domain.hide_render
    # Unlinking the old Volume can discard its per-layer eye settings.
    eyes = [(old, layer, old.hide_get(view_layer=layer))
            for old in {o for o, _ in links} for layer in scene.view_layers if old.name in layer.objects]
    changed = []
    try:
        # Preserve collection render switches and layer exclusions. Liquid
        # frames are already staged in the scene root before publication.
        collections = playback_collections(scene, domain)
        if not collections:
            raise ValueError(f"{domain.name}: Move the source into an editable local collection.")
        for frame in objects:
            for collection in collections:
                if not frames or collection != scene.collection:
                    collection.objects.link(frame)
            if frames and scene.collection not in collections:
                scene.collection.objects.unlink(frame)
        # Carry forward switches hidden by a previous bake. A switch the
        # user has since revealed becomes ours if this rebake hides it.
        for attr, current in (("hide_render", render), ("hide_viewport", viewport)):
            prop = "physika_domain_" + attr
            obj[prop] = current and (not previous or previous[0].get(prop, True))
        if not frames and obj.type == 'MESH':
            # A rebake copies the source with both visibility switches off.
            obj.hide_render = obj["physika_domain_hide_render"]
            obj.hide_viewport = obj["physika_domain_hide_viewport"]
        # Layer eyes survive renames. The object switch also covers future layers.
        saved = previous[0]["physika_domain_hidden"] if previous else None
        token = saved if isinstance(saved, str) else uuid4().hex
        key = _eye_key(token)
        obj["physika_domain_hidden"] = token
        with dust.detached(links):
            for layer in scene.view_layers:
                layer.update()
                if domain.name not in layer.objects:
                    continue
                hidden = domain.hide_get(view_layer=layer)
                changed.append((layer, hidden, key not in layer))
                if key not in layer:
                    if saved is not None and not isinstance(saved, str) and layer == bpy.context.view_layer:
                        hidden = saved
                    layer[key] = hidden
                for frame in objects:
                    frame.hide_set(layer[key], view_layer=layer)
                domain.hide_set(True, view_layer=layer)
            domain.hide_viewport = domain.hide_render = True
        dust.cleanup(retire, links)
        return obj
    except BaseException:
        domain.hide_viewport, domain.hide_render = viewport, render
        for old, layer, hidden in eyes:
            old.hide_set(hidden, view_layer=layer)
        for layer, hidden, added in changed:
            domain.hide_set(hidden, view_layer=layer)
            if added and key in layer:
                del layer[key]
        raise


def guide_sample(item, e, d, writer, previous, pitch, fps):
    import numpy as np
    from .fields import KINDS, SHAPES
    mesh = item.data
    triangles = np.asarray([t.vertices[:] for t in mesh.loop_triangles], dtype=np.int32)
    vertices = np.asarray([item.matrix_world @ v.co for v in mesh.vertices], dtype="<f4")
    old, topology = previous.get(item.name, (vertices, triangles))
    if not len(triangles) or old.shape != vertices.shape or not np.array_equal(topology, triangles):
        raise ValueError(f"{item.name}: use a nonempty guide with fixed triangle topology.")
    previous[item.name] = vertices, triangles
    velocity = (vertices-old)*(fps*e.velocity_factor*d.guide_vel_factor/d.time_scale)
    data = np.concatenate((vertices[triangles], velocity[triangles]), axis=1)
    key = tuple(np.frombuffer(bytes.fromhex(writer.asset(data.tobytes())), "<u4"))
    mode = ("AVERAGED", "OVERRIDE", "MINIMUM", "MAXIMUM").index(e.guide_mode)
    inner = pitch*e.surface_distance
    outer = inner+pitch*max(1, d.guide_beta)
    zero = (0.,)*3
    return (0, KINDS.index("GUIDE"), SHAPES.index("SURFACE"), 0, 0, 0, 0, 0, 0,
            zero, zero, zero, zero, key, max(1.,fps), fps/max(.01,d.guide_alpha),
            inner, mode, 0., outer, 0.)


def parent_sample(d, writer, frame, lower, extent, fps):
    """Match the parent cache to the child in normalized grid coordinates."""
    import numpy as np
    from .fields import SHAPES
    parent = d.guide_parent
    settings = next(m.domain_settings for m in parent.modifiers
                    if m.type == "FLUID" and m.fluid_type == "DOMAIN")
    dims = tuple(settings.domain_resolution)
    count = int(np.prod(dims))
    cache_frame = frame-settings.cache_frame_offset
    if (not settings.cache_frame_start <= cache_frame <= settings.cache_frame_end or
            count <= 0 or len(settings.velocity_grid) != 3*count):
        raise ValueError(f"{parent.name}: bake parent velocity data covering frame {frame}.")
    if count > (16*1024**2-288)//12:
        raise ValueError(f"{parent.name}: reduce the parent guide below 1.39 million cells.")
    v = np.asarray(settings.velocity_grid[:], dtype="<f4").reshape(*dims[::-1], 3)
    # Centre each negative MAC face component before trilinear sampling.
    for a in range(3):
        face = v[..., a].swapaxes(0, 2-a)
        face[:-1] = .5*(face[:-1]+face[1:])
    pitch = extent/max(dims)
    v *= 2.5*pitch*d.guide_vel_factor
    data = np.asarray(dims, dtype="<f4").tobytes()+v.tobytes()
    key = tuple(np.frombuffer(bytes.fromhex(writer.asset(data)), "<u4"))
    centre = tuple(x+.5*pitch for x in lower)
    zero = (0.,)*3
    return (0, 13, SHAPES.index("POINT"), 0, 0, 0, 0, 0, 0, centre, zero, zero, zero, key,
            max(1.,fps), fps/max(.01,d.guide_alpha), 1., 0., 0., pitch, 0.)


def sample_fields(domain, graph, frame, writer, previous, origin):
    from .fields import field_sample
    obj = domain.evaluated_get(graph)
    d = next(m.domain_settings for m in obj.modifiers if m.type == "FLUID" and m.fluid_type == "DOMAIN")
    scene = graph.scene_eval
    gravity = scene.gravity if scene.use_gravity else d.gravity
    fps = scene.render.fps/scene.render.fps_base
    corners = [obj.matrix_world @ v.co for v in obj.original.data.vertices]
    lower = [min(v[i] for v in corners) for i in range(3)]
    extent = max(max(v[i] for v in corners)-lower[i] for i in range(3))
    rows = []
    for item in sorted(graph.objects, key=lambda ob: ob.name_full):
        if fluid_field(item, d):
            source = item.original
            row = field_sample(graph, (source, source, None, None), writer, d.effector_weights,
                               {}, (frame,len(rows)), {})
            rows.append((0,*row[1:]))
        if not d.use_guide or d.guide_source != "EFFECTOR":
            continue
        if d.effector_group and item.name not in d.effector_group.all_objects:
            continue
        for m in item.modifiers:
            if m.type == "FLUID" and m.fluid_type == "EFFECTOR" and m.show_viewport:
                e = m.effector_settings
                if e.effector_type == "GUIDE" and e.use_effector:
                    rows.append(guide_sample(item, e, d, writer, previous, extent/d.resolution_max, fps))
    if frame > writer.first:
        if d.use_guide and d.guide_source == "DOMAIN":
            rows.append(parent_sample(d, writer, frame, lower, extent, fps))
        for i, row in enumerate(rows):
            # Mantaflow velocity uses normalized domain lengths per solver time
            # unit (2.5 per second). One frame impulse is shared across substeps.
            writer.samples[frame-writer.first, "fluid.field"].append(
                (i, *row, origin, 1/(2.5*extent), fps))
    return [x*d.effector_weights.gravity for x in gravity]


def export_colliders(context, objects, records, first, last, path, *, sample=None, time_scale=1., tank=None,
                     domain=None):
    """Write animated passive meshes through the existing piece and pose tables.

    No Blender rigid bodies, point cache or playback slots are created.
    """
    from types import SimpleNamespace
    import numpy as np
    from .export import Track, mat_rows, mesh_geometry, pose_sample
    from .intent_v2 import Writer

    scene = context.scene
    current = scene.frame_current, scene.frame_subframe
    objects = sorted(set(objects), key=lambda ob: ob.name_full)
    # Tick zero contains only initial poses. Duplicate the starting pose
    # so cache frame one receives its own emission interval.
    liquid = bool(records) and all(r["kind"]=="liquid" for r in records)
    start = first - 1 if records and not liquid else first
    writer = Writer(scene, [], objects, [], records, start, last)
    passive = SimpleNamespace(type="PASSIVE", kinematic=True, use_start_deactivated=False,
                              use_deactivation=False, use_margin=False, collision_margin=0.,
                              deactivate_linear_velocity=0., deactivate_angular_velocity=0.)
    tracks = {o: Track(last-start+1) for o in objects}
    assets = {}
    previous = {}
    try:
        for frame in range(start, last+1):
            scene.frame_set(max(first, frame))
            graph = context.evaluated_depsgraph_get()
            evaluated = graph.scene_eval
            gravity = list(evaluated.gravity) if evaluated.use_gravity else [0.]*3
            if sample and frame >= first:
                sample(frame, graph)
            if domain is not None:
                gravity = sample_fields(domain, graph, frame, writer, previous,
                                        tank[1]["origin"] if tank else (0.,)*3)
            writer.world(frame, gravity, time_scale, (1, 1))
            for order, obj in enumerate(objects):
                item = obj.evaluated_get(graph)
                if tank and obj == tank[0]:
                    from .manta_liquid import walls
                    from mathutils import Matrix
                    if frame == start:
                        writer.body(obj, order, passive, 1, False, mat_rows(Matrix.Identity(4)),
                                    walls(writer, tank[1]), 0, 0, (1., 0., 0., 0., 0.), None)
                        writer.poses[writer.piece(obj)] = tracks[obj], None
                    tracks[obj].add(frame-start, Matrix.Identity(4), 1)
                    continue
                matrix = item.matrix_world
                if tank:
                    matrix = matrix.copy()
                    matrix.translation = [x-o for x,o in zip(matrix.translation,tank[1]["origin"])]
                xf = mat_rows(matrix)
                axes = matrix.to_3x3().normalized()
                if any(abs(axes.col[i].dot(axes.col[j])) > 1e-5 for i in range(3) for j in range(i)):
                    raise ValueError(f"{obj.name}: apply shear before importing frame {frame}")
                if item.type != "MESH":
                    raise ValueError(f"{obj.name}: convert the flow or obstacle to a mesh")
                if liquid and not tank:
                    # Named box studies supply world-space box tracks.
                    # Keep the original analytic primitive and origin offset.
                    from .liquid import _box
                    from mathutils import Matrix
                    centre,half = _box(item)
                    matrix = Matrix.Translation(centre)
                    xf = mat_rows(matrix)
                    shape,params = "BOX",dict(data=tuple(map(float,half)))
                else:
                    shape, params = mesh_geometry(item.data, "MESH", xf, obj.name, "PASSIVE")
                if frame == start:
                    assets[obj] = xf[7:], params["data"]
                    writer.body(obj, order, passive, 1, False, xf, writer.shape(shape, params),
                                0, 0, (1., 0., 0., 0., 0.), None)
                    writer.poses[writer.piece(obj)] = tracks[obj], None
                else:
                    scale, vertices = assets[obj]
                    if not np.allclose(scale, xf[7:]) or not np.array_equal(vertices, params["data"]):
                        raise ValueError(f"{obj.name}: apply scale and bake deformation before importing frame {frame}")
                tracks[obj].add(frame-start, matrix, 1)
        for record in records:
            if "flows" in record and not record["flows"]:
                raise ValueError("Enable a flow for at least one simulation interval.")
            order = {key:i for i,key in enumerate(record["targets"])}
            record.get("flows", []).sort(key=lambda f: order[f["target"]])
        writer.write(path, pose_sample)
    finally:
        scene.frame_set(current[0], subframe=current[1])


def corner_mask(obj, settings, bounds):
    """Evaluate the legacy texture and density group at triangle corners."""
    mesh = obj.data
    group = obj.vertex_groups.get(settings.density_vertex_group)
    texture = settings.noise_texture if settings.use_texture else None
    if not group and not texture:
        return None
    uv = None
    if texture and settings.texture_map_type == "UV":
        uv = mesh.uv_layers.get(settings.uv_layer) if settings.uv_layer else mesh.uv_layers.active
        if not uv:
            raise ValueError(f"{obj.name}.uv_layer — Select a UV layer on the emitter.")
    size = Vector(bounds[1])-Vector(bounds[0])
    rotation_scale = obj.matrix_world.to_3x3()
    weights = []
    for tri in mesh.loop_triangles:
        for vi, li in zip(tri.vertices, tri.loops, strict=True):
            vert = mesh.vertices[vi]
            w = 1.
            if group:
                w = next((g.weight for g in vert.groups if g.group == group.index), 0.)
            if texture:
                if uv:
                    u, v = uv.data[li].uv
                    coord = (2*u-1, 2*v-1, settings.texture_offset)
                else:
                    local = rotation_scale @ vert.co
                    coord = Vector([local[i]/size[i] for i in range(3)])
                    coord.z -= settings.texture_offset
                    coord /= settings.texture_size
                w *= texture.evaluate(coord)[3]
            weights.append(min(1., max(0., w)))
    return weights


def bake_domain(context, domain, engine):
    from . import worker
    import tempfile
    from . import intent_v2, schema
    from .records import Sources

    if not bpy.data.filepath:
        raise ValueError("Save the project before baking fluid.")
    scene = context.scene
    modifier = next(m for m in domain.modifiers if m.type == "FLUID" and m.fluid_type == "DOMAIN")
    liquid = modifier.domain_settings.domain_type == "LIQUID"
    _check_owner(scene, domain, "liquid domain" if liquid else "gas domain")
    folder = Path(tempfile.mkdtemp(prefix="physika_liquid_" if liquid else "physika_gas_", dir=Path(bpy.data.filepath).parent))
    report_path = folder / "translation.json"
    original = scene.frame_current, scene.frame_subframe
    visible = modifier.show_viewport
    try:
        # Evaluating the Replay modifier while sampling animated flows would
        # also simulate Mantaflow. We only read the cage and evaluated settings.
        if visible:
            modifier.show_viewport = False
        first = modifier.domain_settings.cache_frame_start
        scene.frame_set(first)
        report = inspect_domain(context, domain)
        if liquid:
            from .manta_liquid import bake
            return bake(context, domain, engine, report, report_path)
        d = report["domain"]
        last = d["cache_frame_end"]
        def block(name, key, remedy):
            report["blockers"].append(dict(object=name, property=key, remedy=remedy))

        if d["time_scale"] <= 0:
            block(domain.name, "time_scale", "Choose a positive time scale.")
        if not .01 <= d.get("voxel", 0) <= 1:
            key = "noise_scale" if d["use_noise"] else "resolution_max"
            controls = "resolution or Noise upres factor" if d["use_noise"] else "resolution"
            block(domain.name, key, f"Effective voxel width is {d.get('voxel', 0):.6g} m. "
                  f"Adjust {controls} for a width from 0.01 to 1 metre.")
        if first > last:
            block(domain.name, "cache_frame_end", "Choose a nonempty frame range.")
        if all(v == "closed" for v in d["walls"].values()) and any(
                f["flow_type"] in {"BOTH", "FIRE"} for f in report["flows"]):
            block(domain.name, "use_collision_border_top", "Open one side for combustion expansion.")
        if d["delete_in_obstacle"]:
            block(domain.name, "delete_in_obstacle", "Disable Delete in Obstacle.")
        if d["burning_rate"] <= 0:
            block(domain.name, "burning_rate", "Choose a positive burn rate.")
        for f in report["flows"]:
            for key in ("subframes", "use_plane_init"):
                if f.get(key):
                    block(f["object"], key, "Disable this flow option or bake with Mantaflow.")
        for e in report["effectors"]:
            if e["use_effector"] and e["effector_type"] == "COLLISION":
                for key, default in (("surface_distance", 0), ("velocity_factor", 1),
                                     ("subframes", 0), ("use_plane_init", False)):
                    if e[key] != default:
                        block(e["object"], key, f"Set {key} to {default} or bake with Mantaflow.")
        write_report(report, report_path)
        if report["blockers"]:
            b = report["blockers"][0]
            raise ValueError(f"{b['object']}.{b['property']} — {b['remedy']} See {report_path}")
        flows = [scene.objects[f["object"]] for f in report["flows"]]
        obstacles = [scene.objects[e["object"]] for e in report["effectors"] if e["use_effector"] and e["effector_type"] == "COLLISION"]
        sources = Sources(scene, len(flows))
        keys = [sources(o) for o in flows]
        # Blender burns the whole fuel population without an air mixing delay.
        fuel_present = any(f.get("fuel_amount") and f["flow_type"] != "SMOKE" for f in report["flows"])
        params = schema.expand("fire", "wood", dict(amount=0., voxel=d["voxel"], turbulence=0.,
                                                    disturbance=0., sharpening=0., shredding=0., vorticity=0.,
                                                    ignition=293., premixed=float(fuel_present)))
        profile = params["profile"]
        dt = scene.render.fps_base/scene.render.fps
        # Confinement is an impulse per unscaled frame. The converted rate
        # can exceed the native UI range at high frame rates.
        params["vorticity"] = d["vorticity"]/dt
        profile.update(burn_limit=_SOLVER_RATE*_FUEL*d["burning_rate"],
                       flame_curl=d["flame_vorticity"]/(_FUEL*dt), decay=0., fade=0.,
                       heat=293+_TEMPERATURE*d["flame_max_temp"], soot=d["flame_smoke"])
        if d["use_dissolve_smoke"]:
            profile["decay" if d["use_dissolve_smoke_log"] else "fade"] = 1/(d["dissolve_speed"]*dt)
        row = dict(kind="fire", name=domain.name, targets=keys, material="wood", flows=[], **params)
        colors = [f["smoke_color"] for f in report["flows"]
                  if "smoke_color" in f and f["flow_type"] != "FIRE"]
        if fuel_present:
            colors.append(d["flame_smoke_color"])
        if any(abs(x-.7)>1e-6 for rgb in colors for x in rgb):
            row["soot_color"] = d["flame_smoke_color"]
        sides = ("left", "right", "front", "back", "bottom", "top")
        # The Blender solver divides both lifts by the full cage length.
        # Our thermal acceleration uses excess kelvin divided by ambient.
        size = max(b-a for a, b in zip(*d["bounds"]))
        # Blender smoke_script.h scales densityIn by the upres factor on
        # the display grid. Velocity is driven by unscaled base density.
        upres = d.get("noise_scale", 1)
        row.update(bounds=d["bounds"], flame_range=[d["flame_ignition"], d["flame_max_temp"]],
                   buoyancy=d["alpha"]/(size*upres), heat_lift=(293/_TEMPERATURE)*d["beta"]/size,
                   closed=sum(1 << i for i, side in enumerate(sides) if d["walls"][side]=="closed"))
        seconds = d["time_scale"]*dt
        for key, f in zip(keys, report["flows"], strict=True):
            mode = ("INFLOW", "GEOMETRY", "OUTFLOW").index(f["flow_behavior"])
            velocity = f.get("use_initial_velocity", False)
            density = upres*f.get("density", 0.) if f["flow_type"] != "FIRE" else 0.
            fuel = _FUEL*f.get("fuel_amount", 0.) if f["flow_type"] != "SMOKE" else 0.
            temp = 293+_TEMPERATURE*f.get("temperature", 0.)
            coord = f.get("velocity_coord", (0.,)*3)
            sample = [0., 0., 0., d["voxel"], *coord,
                      0., (last-first)*seconds, density, fuel, temp, 0., float(f["use_inflow"]), mode, 1.]
            # Blender adds an authored amount per cache frame. The engine
            # integrates SI rates over the exact substep overlap.
            absolute = f.get("use_absolute", False)
            if mode == 0 and not absolute:
                sample[9] /= seconds
                sample[10] /= seconds
            row["flows"].append(dict(target=key, sample=sample, velocity=int(velocity), absolute=int(absolute),
                                     thickness=f.get("thickness", 0.), volume=f.get("volume_density", 0.),
                                     inherit=f["velocity_factor"] if velocity else 0.,
                                     # Blender adds the normal directly in grid units.
                                     normal=f.get("velocity_normal", 0.)*_SOLVER_RATE*size/d["resolution_max"]))
            if "soot_color" in row and density:
                row["flows"][-1]["color"] = f["smoke_color"]
        # Evaluate the enable switch at each frame boundary. Keep one
        # interval per continuous inflow and a single event for geometry.
        templates, row["flows"] = row["flows"], []
        live = {}
        def sample_frame(frame, graph):
            if frame != first:
                current = inspect_domain(context, domain)
                for group in ("domain", "effectors", "flows"):
                    old = [report[group]] if group=="domain" else report[group]
                    new = [current[group]] if group=="domain" else current[group]
                    if len(old)!=len(new):
                        raise ValueError(f"{domain.name}.{group} — Keep the collection membership fixed.")
                    for a, b in zip(old, new, strict=True):
                        for prop in a.keys() | b.keys():
                            if prop in {"use_inflow", "use_texture", "noise_texture", "texture_offset",
                                        "texture_size", "texture_map_type", "uv_layer", "density_vertex_group"}:
                                continue
                            if a.get(prop)!=b.get(prop):
                                owner = a.get("object", domain.name)
                                remedy = f"Keep {prop} constant. It changes at frame {frame}."
                                block(owner, prop, remedy)
                                raise ValueError(f"{owner}.{prop} — {remedy}")
                if current["blockers"]:
                    report["blockers"].extend(current["blockers"])
                    b = current["blockers"][0]
                    raise ValueError(f"{b['object']}.{b['property']} at frame {frame} — {b['remedy']}")
            for obj, template in zip(flows, templates, strict=True):
                settings = next(m.flow_settings for m in obj.evaluated_get(graph).modifiers
                                if m.type == "FLUID" and m.fluid_type == "FLOW")
                key = template["target"]
                if not settings.use_inflow:
                    live.pop(key, None)
                    continue
                if template["sample"][14] == 1 and frame != first:
                    continue
                if settings.flow_source == "PARTICLES":
                    from .emitters import EmitterSample
                    from struct import unpack
                    h = d["voxel"]
                    radius = h*max(1., settings.particle_size if settings.use_particle_size else 1.)
                    particles = []
                    for part in settings.particle_system.particles:
                        if part.alive_state != "ALIVE":
                            continue
                        v = part.velocity*template["inherit"]
                        data = EmitterSample(tuple(part.location), radius, tuple(v), 0., 1.)
                        packed = unpack("<16f", data.pack(h))
                        particles.append([*packed[:7], packed[-1]])
                    batch = dict(template, sample=template["sample"].copy(), particles=particles, tick=frame-first+1)
                    batch["sample"][7:9] = [seconds*(frame-first), seconds*(frame-first+1)]
                    batch["sample"][13] = 1.
                    row["flows"].append(batch)
                    continue
                mask = corner_mask(obj.evaluated_get(graph), settings, d["bounds"])
                if key in live and live[key].get("mask") != mask:
                    del live[key]
                if key not in live:
                    active = dict(template, sample=template["sample"].copy())
                    if mask is not None:
                        active["mask"] = mask
                        report["mask_sampling"] = "Barycentric interpolation of evaluated triangle corner weights"
                    active["sample"][7] = seconds*(frame-first)
                    active["sample"][13] = 1.
                    row["flows"].append(active)
                    live[key] = active
                live[key]["sample"][8] = seconds*(frame-first+1)

        report["intent"] = row
        write_report(report, report_path)
        with tempfile.TemporaryDirectory(dir=folder) as work:
            src, dst = Path(work)/"input.vsim", Path(work)/"result.vsim"
            with worker.Request(engine, "export", "flows", dst) as process:
                try:
                    export_colliders(context, flows+obstacles, [row], first, last, src,
                                     sample=sample_frame, time_scale=d["time_scale"], domain=domain)
                except ValueError as exc:
                    if not report["blockers"]:
                        block(domain.name, "flow", str(exc))
                    raise ValueError(f"{exc} See {report_path}") from exc
                finally:
                    write_report(report, report_path)
                process.send(intent_v2.export_path(src))
                output = b"".join(process)
            if process.returncode:
                messages = output.decode("utf-8", errors="replace")
                for line in messages.splitlines():
                    if line.startswith("ERROR {"):
                        detail = json.loads(line[6:])
                        report["engine_error"] = detail
                        if detail["code"] == "smoke.tiles":
                            key = "noise_scale" if d["use_noise"] else "resolution_max"
                            remedy = "Reduce the domain resolution"
                            if d["use_noise"]:
                                remedy += " or lower the Noise upres factor"
                            remedy += " to fit the tile budget."
                            block(domain.name, key, remedy)
                            write_report(report, report_path)
                            raise RuntimeError(f"{domain.name}.{key} — {detail['path']}. {remedy} See {report_path}")
                        write_report(report, report_path)
                        raise RuntimeError(f"{detail['message']}. {detail['fix']} See {report_path}")
                raise RuntimeError(f"{messages[-1000:]} See {report_path}")
            summary = json.loads((dst/"report.json").read_text(encoding="utf8"))
            if summary.get("gas_skipped"):
                remedy = "Use a supported Metal or Vulkan GPU or bake with Mantaflow."
                block(domain.name, "GPU", remedy)
                write_report(report, report_path)
                raise RuntimeError(f"{domain.name}.GPU — Gas was skipped. {remedy} See {report_path}")
            # This take is temporary and on the destination filesystem.
            # Tick zero contains only initial poses. install_volume validates
            # every grid before changing the scene.
            for tick in range(1, last-first+2):
                frame = dst / "vdb" / "fire.0" / f"{tick:06}.vdb"
                frame.rename(folder / f"dust_{tick:07}.vdb")
        offset = d["cache_frame_offset"]
        return install_volume(scene, domain, folder/"dust_0000001.vdb", first+offset, last+offset), report_path
    finally:
        try:
            scene.frame_set(original[0], subframe=original[1])
        finally:
            if visible:
                modifier.show_viewport = True
