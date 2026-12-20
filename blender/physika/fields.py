# SPDX-License-Identifier: GPL-3.0-or-later
"""Sample evaluated Blender effectors for destination frames."""
import bpy
from .export import before_modifier, fmt, remove_sample, sampling_scene
from mathutils import Vector
from pathlib import Path
from functools import partial
import numpy as np

from .field_data import PERMUTATION


def effectors(scene, sample, copies, full):
    for o in scene.objects:
        if o.field and (o.field.type != 'NONE' or full):
            surface = o
            for i, mod in enumerate(o.modifiers):
                if mod.type == 'SURFACE':
                    if i + 1 < len(o.modifiers):
                        surface = before_modifier(o, i + 1, sample, copies)
                    break
            yield o, surface, None, None
        for ps in o.particle_systems:
            settings = ps.settings
            if settings and (full or settings.force_field_1.type != 'NONE' or settings.force_field_2.type != 'NONE' or settings.animation_data):
                for slot in (1, 2):
                    yield o, None, ps.name, slot


def particles(system):
    data = system.particles
    amount = system.settings.effector_amount
    step = max(1, (len(data) + amount - 1) // amount) if amount else 1
    return [(p.location.copy(), p.rotation @ Vector((1, 0, 0))) if p.alive_state == 'ALIVE' else None
            for p in (data[i] for i in range(0, len(data), step))]


def settings_for(obj, system, slot):
    if not system:
        return obj.field
    return getattr(obj.particle_systems[system].settings, f"force_field_{slot}")


KINDS = "NONE FORCE WIND VORTEX MAGNET HARMONIC CHARGE LENNARDJ TURBULENCE DRAG GUIDE TEXTURE FLUID_FLOW".split()
SHAPES = "POINT LINE PLANE POINTS PARTICLE_POINT PARTICLE_LINE PARTICLE_PLANE SURFACE CURVE EDGES CURVE_EDGES".split()
FALLOFF = ("SPHERE", "TUBE", "CONE")
EMPTY_FIELD = (0,) * 9 + ((0, 0, 0),) * 4 + ((0, 0, 0, 0),) + (0,) * 7


def field_weight(weights, kind):
    name = {'GUIDE': 'curve_guide', 'MAGNET': 'magnetic', 'LENNARDJ': 'lennardjones', 'FLUID_FLOW': 'smokeflow'}
    return weights.all * getattr(weights, name.get(kind, kind.lower()))


def field_sample(graph, descriptor, writer, weights, host_fields, key, states):
    source, surface, system, slot = descriptor
    obj = source.evaluated_get(graph)
    field = settings_for(obj, system, slot)
    kind = field.type
    owner = writer.piece(source) if not system and kind != 'NONE' and source in writer.entries else 0
    collection = weights.collection
    if (obj.name not in graph.view_layer_eval.objects or kind in {'NONE', 'BOID'} or not field.apply_to_location
            or system and not any(m.type == 'PARTICLE_SYSTEM' and m.show_viewport and
                                   m.particle_system and m.particle_system.name == system for m in obj.modifiers)
            or collection and obj.name not in collection.all_objects
            or kind == 'TEXTURE' and not field.texture
            or kind == 'FLUID_FLOW' and not field.source_object):
        return (owner, *EMPTY_FIELD[1:])
    weight = field_weight(weights, kind)
    matrix = obj.matrix_world
    side = {'BOTH': 0, 'POSITIVE': 1, 'NEGATIVE': -1}[field.z_direction]
    shape = 'PARTICLE_' + field.shape if system else field.shape
    if shape == 'SURFACE':
        if kind == 'GUIDE' or not any(m.type == 'SURFACE' and m.show_viewport for m in obj.modifiers):
            shape = 'POINT'
        elif obj.type == 'CURVE':
            shape = 'CURVE'
    if weight <= 0:
        return (owner, *EMPTY_FIELD[1:])
    if kind == 'TEXTURE':
        host_fields[key[0]][key[1]] = (source, system, slot, None)
    elif kind == 'FLUID_FLOW':
        host_fields[key[0]][key[1]] = (field.source_object.original, None, None, field.use_smoke_density)
    vectors = []
    if system:
        rows = states[source, system]
        if kind == 'HARMONIC' and not field.use_multiple_springs:
            rows = rows[:1]
        vectors = [v for row in rows if row for v in row]
    elif shape in {'POINTS', 'SURFACE', 'CURVE'}:
        geometry = obj if shape == 'POINTS' else surface.evaluated_get(graph)
        mesh = geometry.to_mesh()
        try:
            if shape == 'POINTS':
                vectors = [item for v in mesh.vertices for item in
                           (matrix @ v.co, (matrix.to_3x3() @ v.normal).normalized())]
            else:
                primitives = mesh.loop_triangles
                if not primitives:
                    primitives = mesh.edges
                    shape = 'CURVE_EDGES' if shape == 'CURVE' else 'EDGES'
                vectors = [matrix @ mesh.vertices[i].co for t in primitives for i in t.vertices]
        finally:
            geometry.to_mesh_clear()
    if not vectors and (system or shape in {'POINTS', 'EDGES', 'CURVE_EDGES'}):
        return (owner, *EMPTY_FIELD[1:])
    global_coords = field.use_2d_force if kind == 'TEXTURE' else field.use_global_coords
    values = (graph.scene_eval.render.fps, weight, field.strength,
              field.harmonic_damping, field.flow, field.size,
              *matrix.translation, *matrix.col[2].xyz.normalized(),
              field.distance_min if field.use_min_distance else 0,
              field.distance_max if field.use_max_distance else -1, field.falloff_power,
              field.radial_min if field.use_radial_min else 0,
              field.radial_max if field.use_radial_max else -1, field.radial_falloff)
    payload = bytes(PERMUTATION) if kind == 'TURBULENCE' else b""
    if vectors:
        payload += np.asarray(vectors, dtype="<f4").tobytes()
    key_bytes = bytes.fromhex(writer.asset(payload)) if payload else bytes(16)
    project = kind == 'TEXTURE' and field.use_2d_force and not field.use_object_coords
    noise = field.noise if kind != 'TEXTURE' else 0
    # The solver adds the transition tick. Blender seeded noise with the
    # absolute destination frame, including for negative cache starts.
    destination = key[0]
    seed = (field.seed + abs(destination) - (destination - writer.first)) & 0xffffffff
    return (owner, KINDS.index(kind), SHAPES.index(shape), FALLOFF.index(field.falloff_type), side,
            field.use_gravity_falloff, global_coords, project, seed if noise > 0 else 0,
            values[6:9], values[9:12], values[12:15], values[15:18],
            tuple(np.frombuffer(key_bytes, "<u4")), *values[:6], noise)


def texture_sampler(obj, field):
    local, flat, mode = field.use_object_coords, field.use_2d_force, field.texture_mode
    tex = field.texture
    inverse = obj.matrix_world.inverted_safe()
    color = (tex.use_color_ramp or tex.type in {'IMAGE', 'MAGIC'} or
             tex.type == 'VORONOI' and tex.color_mode != 'INTENSITY' or
             getattr(tex, 'cloud_type', '') == 'COLOR' or tex.use_nodes)
    step = field.texture_nabla

    def sample(point):
        p = Vector(point)
        if local:
            p = inverse @ p
            if flat:
                p.z = 0
        base = tex.evaluate(p)
        if color and mode == 'RGB':
            return (.5 - base.x, .5 - base.y, .5 - base.z, 1)
        if not step:
            return (0, 0, 0, 0)
        nearby = [tex.evaluate(p + axis * step) for axis in
                  (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))]
        if color and mode == 'CURL':
            x, y, z = [(v - base) / step for v in nearby]
            return (y.z - z.y, z.x - x.z, x.y - y.x, 1)

        def intensity(v):
            return sum(v[:3]) / 3 if color else v.w

        gradient = [(intensity(base) - intensity(v)) / step for v in nearby]
        return (*gradient, 1)

    return sample


def fluid_sampler(domain, frame, use_density, base_mesh):
    settings = next((m.domain_settings for m in domain.modifiers
                     if m.type == 'FLUID' and m.domain_settings), None)
    if not settings or not len(settings.velocity_grid):
        return lambda p, weighted: (0, 0, 0, 0)
    resolution = np.array(settings.domain_resolution)
    velocity = np.asarray(settings.velocity_grid[:], dtype=np.float32).reshape(*resolution[::-1], 3)
    grids = []
    if use_density:
        # RNA exposes the noisy display grid and no fuel. The simulation
        # cache stores the base grids in XYZ order, including resumable fuel.
        cache = Path(bpy.path.abspath(settings.cache_directory, library=domain.library))
        path = cache / "data" / f"fluid_data_{frame:04}.vdb"
        if settings.cache_data_format == 'OPENVDB' and path.is_file():
            import openvdb
            for grid in openvdb.readAllGridMetadata(str(path)):
                if grid.name in {'density', 'fuel'}:
                    data = np.empty(resolution, np.float32)
                    openvdb.read(str(path), grid.name).copyToArray(data)
                    grids.append(data.T)
        elif len(settings.density_grid):
            density = np.asarray(settings.density_grid[:], dtype=np.float32)
            scale = settings.noise_scale if settings.use_noise else 1
            grids.append(density.reshape(resolution[::-1] * scale))
    matrix = domain.matrix_world.copy()
    inverse = matrix.inverted_safe()
    bounds = np.array(domain.bound_box)
    lower = bounds.min(axis=0)
    size = bounds.max(axis=0) - lower
    # The evaluated adaptive mesh covers only the active cells.
    base = np.ptp([v.co[:] for v in base_mesh.vertices], axis=0) * np.abs(domain.scale)
    scale = 2.5 * max(base) / settings.resolution_max

    def sample(point, weighted):
        uvw = (np.array(inverse @ Vector(point)) - lower) / size
        if (uvw < 0).any() or (uvw > 1).any():
            return (0, 0, 0, 0)

        def interpolate(grid):
            dims = np.array(grid.shape[:3][::-1])
            cell = np.clip(uvw * dims - .5, 0, dims - 1)
            x, y, z = lo = cell.astype(int)
            i, j, k = np.minimum(lo + 1, dims - 1)
            a, b, c = cell - lo

            def plane(r):
                return ((grid[r,y,x]*(1-a) + grid[r,y,i]*a)*(1-b) +
                        (grid[r,j,x]*(1-a) + grid[r,j,i]*a)*b)

            return plane(z)*(1-c) + plane(k)*c

        speed = interpolate(velocity)
        direction = (matrix.to_3x3() @ Vector(speed)).normalized()
        return (*direction * (scale * np.linalg.norm(speed)), max(map(interpolate, grids), default=1) if weighted else 1)

    return sample


class HostSampler:
    """Keep evaluated textures on the destination frame after copying fluid grids."""

    def __init__(self, scene, sources, first):
        self.first = first
        self.sources = sources
        self.layer = bpy.context.view_layer.name
        self.actions = []
        self.scene = sampling_scene(scene, self.layer, self.actions)
        self.frame = None
        self.copies = []
        self.inputs = {}

    def prepare(self, frame):
        self.samplers = {}
        fields = self.sources[frame]
        for fluid in (True, False):
            group = {i: data for i, data in fields.items() if (data[-1] is not None) == fluid}
            if not group:
                continue
            if fluid:
                for domain, _, _, _ in group.values():
                    if domain not in self.inputs:
                        index = next((i for i, m in enumerate(domain.modifiers)
                                      if m.type == 'FLUID' and m.domain_settings), 0)
                        self.inputs[domain] = before_modifier(domain, index, self.scene, self.copies) if index else None
            self.scene.frame_set(frame - int(fluid))
            graph = self.scene.view_layers[self.layer].depsgraph
            weighted = {obj for obj, _, _, density in group.values() if density}
            shared = {}
            for i, (source, system, slot, density) in group.items():
                obj = source.evaluated_get(graph)
                if fluid:
                    if source not in shared:
                        base = self.inputs[source]
                        mesh = base.evaluated_get(graph).data if base else source.data
                        shared[source] = fluid_sampler(obj, frame - 1, source in weighted, mesh)
                    self.samplers[i] = partial(shared[source], weighted=density)
                else:
                    self.samplers[i] = texture_sampler(obj, settings_for(obj, system, slot))
        self.frame = frame

    def reply(self, line):
        _, tick, index, coords = line.split(maxsplit=3)
        frame = self.first + int(tick)
        if self.frame != int(frame):
            self.prepare(int(frame))
        values = iter(map(float, coords.split()))
        sample = self.samplers[int(index)]
        return (fmt(x for p in zip(values, values, values) for x in sample(p)) + '\n').encode()

    def close(self):
        for duplicate in self.copies:
            bpy.data.objects.remove(duplicate, do_unlink=True)
        remove_sample(self.scene, self.actions)
