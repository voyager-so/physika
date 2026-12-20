# SPDX-License-Identifier: GPL-3.0-or-later
"""Surface extraction and native changing-topology playback for liquid studies."""
from contextlib import contextmanager
import json
import bpy
import numpy as np


def liquid_progress(request):
    """Drain the worker, preserving the solver's diagnosis through playback."""
    tail = ""
    failure = None
    for raw in request:
        line = raw.decode("utf8", errors="replace")
        if line.startswith("PROGRESS "):
            yield int(line.split()[1])-1
        elif line.startswith("ERROR {"):
            detail = json.loads(line[6:])
            failure = f'{detail["code"]} — {detail["message"]}. {detail["fix"]}'
        else:
            tail = (tail+line)[-1200:]
    if request.returncode:
        raise ValueError(failure or tail.strip() or "Liquid worker stopped")


def _coverage(foam, coords, h):
    """Scatter projected area to a world-aligned lattice, then interpolate."""
    if not len(foam):
        return np.zeros(len(coords), "f")
    pos = foam[:,:3]/h
    origin = np.floor(pos.min(0)).astype(int)-1
    pos -= origin
    shape = tuple(np.floor(pos.max(0)).astype(int)+3)
    if np.prod(shape,dtype=float)>32_000_000:
        raise ValueError("Foam raster too large for study mesher.")
    def stencil(x):
        base = np.floor(x).astype(int)
        dx,dy,dz = (x-base).T
        # The two padded boundary planes contain zero area. Samples
        # outside the occupied range therefore have zero coverage.
        np.clip(base,0,np.asarray(shape)-2,out=base)
        start = np.ravel_multi_index(tuple(base.T),shape)
        for i,j,k in np.ndindex(2,2,2):
            offset = (i*shape[1]+j)*shape[2]+k
            yield start+offset,(dx if i else 1-dx)*(dy if j else 1-dy)*(dz if k else 1-dz)
    area = np.zeros(np.prod(shape), "f")
    for idx,w in stencil(pos):
        np.add.at(area,idx,-foam[:,3]*w/(h*h))
    local = coords/h-origin
    inside = ((local>=0)&(local<np.asarray(shape)-1)).all(axis=1)
    result = np.zeros(len(coords),"f")
    result[inside] = sum(area[idx]*w for idx,w in stencil(local[inside]))
    return np.clip(result,0,1)


def add_particles(mesh, particles, radii, phases):
    """Store loose vertices alongside the surface for portable playback."""
    n = len(mesh.vertices)
    mesh.vertices.add(len(particles))
    xyz = np.empty((len(mesh.vertices),3),"f")
    mesh.vertices.foreach_get("co",xyz.ravel())
    xyz[n:] = particles[:,:3]
    mesh.vertices.foreach_set("co",xyz.ravel())
    for key,values in (("liquid.radius",radii),("liquid.phase",phases),
                       ("liquid.age",abs(particles[:,7])),("velocity",particles[:,4:7])):
        vector = values.ndim==2
        data = np.zeros((len(xyz),*values.shape[1:]),"f")
        data[n:] = values
        attr = mesh.attributes.new(key,"FLOAT_VECTOR" if vector else "FLOAT","POINT")
        attr.data.foreach_set("vector" if vector else "value",data.ravel())
    mesh.update()


def _water_material(points=False):
    """Keep the recipe editable in Blender and share it across frames."""
    key = "points" if points else "surface"
    for material in bpy.data.materials:
        if material.get("physika_water_shader")==key:
            return material
    material = bpy.data.materials.new("Aerated water" if points else "Liquid water")
    material["physika_water_shader"] = key
    material.use_nodes = True
    tree = material.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    bsdf.location = (-320,360)
    bsdf.inputs["Base Color"].default_value = (.94,.99,1,1) if points else (.22,.72,.84,1)
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Transmission Weight"].default_value = .65 if points else .89
    bsdf.inputs["Roughness"].default_value = .06
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "liquid.phase" if points else "liquid.foam"
    attr.location = (-760,630)
    factor = attr.outputs["Fac"]
    if points:
        # Rounded droplets transmit light. Dense foam and entrained
        # bubbles approximate multiple scattering with diffuse white.
        test = tree.nodes.new("ShaderNodeMath")
        test.operation = "GREATER_THAN"
        test.inputs[1].default_value = 1.5
        test.location = (-520,630)
        tree.links.new(factor,test.inputs[0])
        factor = test.outputs[0]
    scatter = tree.nodes.new("ShaderNodeBsdfDiffuse")
    scatter.location = (-320,650)
    scatter.inputs["Color"].default_value = (.86,.96,1,1)
    mix = tree.nodes.new("ShaderNodeMixShader")
    mix.location = (80,420)
    tree.links.new(factor,mix.inputs[0])
    tree.links.new(bsdf.outputs[0],mix.inputs[1])
    tree.links.new(scatter.outputs[0],mix.inputs[2])
    tree.links.new(mix.outputs[0],tree.nodes.get("Material Output").inputs["Surface"])
    return material


def _whitewater(obj):
    group = next((g for g in bpy.data.node_groups if g.get("physika_whitewater")),None)
    if group is None:
        group = bpy.data.node_groups.new("Liquid whitewater","GeometryNodeTree")
        group["physika_whitewater"] = True
        for direction in ("INPUT","OUTPUT"):
            group.interface.new_socket(name="Geometry",in_out=direction,socket_type="NodeSocketGeometry")
        node = group.nodes.new
        link = group.links.new
        src = node("NodeGroupInput")
        dst = node("NodeGroupOutput")
        radius = node("GeometryNodeInputNamedAttribute")
        radius.data_type = "FLOAT"
        radius.inputs["Name"].default_value = "liquid.radius"
        split = node("GeometryNodeSeparateGeometry")
        link(src.outputs[0],split.inputs[0])
        test = node("ShaderNodeMath")
        test.operation = "GREATER_THAN"
        test.inputs[1].default_value = 0
        link(radius.outputs["Attribute"],test.inputs[0])
        link(test.outputs[0],split.inputs["Selection"])
        points = node("GeometryNodeMeshToPoints")
        link(split.outputs["Selection"],points.inputs["Mesh"])
        link(radius.outputs["Attribute"],points.inputs["Radius"])
        shade = node("GeometryNodeSetMaterial")
        shade.inputs["Material"].default_value = _water_material(points=True)
        link(points.outputs[0],shade.inputs[0])
        join = node("GeometryNodeJoinGeometry")
        link(split.outputs["Inverted"],join.inputs[0])
        link(shade.outputs[0],join.inputs[0])
        link(join.outputs[0],dst.inputs[0])
    obj.modifiers.new("Whitewater","NODES").node_group = group


def surface(points, voxel, ids=None, *, smoothing=4, samples=3, bounds=None, solids=()):
    points = np.asarray(points)
    if points.shape[1]<8:
        return _bulk(points,voxel,smoothing,samples,bounds=bounds,solids=solids)
    air = points[:,3]<0
    secondary = air | (points[:,7]>0)
    mesh = _bulk(points[~secondary],voxel,smoothing,samples,points[air & (points[:,7]>0)],bounds,solids) if (~secondary).any() else bpy.data.meshes.new("Liquid spray")
    if secondary.any():
        particles = points[secondary]
        w = particles[:,3]
        from .liquid_surface import particle_radii
        radii = particle_radii(w,voxel)
        add_particles(mesh,particles,radii,np.where(w>0,1,np.where(particles[:,7]>0,2,3)))
        if ids is not None:
            keys = ids[secondary]
            for shift in (0,32):
                values = np.zeros(len(mesh.vertices),"i")
                values[-len(keys):] = (keys>>shift).astype("u4").view("i4")
                mesh.attributes.new(f"liquid.id{shift}","INT","POINT").data.foreach_set("value",values)
    return mesh


def _bulk(points, voxel, smoothing, samples, foam=(), bounds=None, solids=()):
    from .liquid_surface import surface as reconstruct
    coords, faces, *_ = reconstruct(points, voxel, smoothing, samples, bounds, solids)
    mesh = bpy.data.meshes.new("Liquid surface")
    indices = faces.ravel()
    starts = 3*np.arange(len(faces),dtype="i")
    mesh.vertices.add(len(coords))
    mesh.vertices.foreach_set("co",coords.ravel())
    mesh.loops.add(len(indices))
    mesh.loops.foreach_set("vertex_index",indices)
    mesh.polygons.add(len(starts))
    mesh.polygons.foreach_set("loop_start",starts)
    mesh.update(calc_edges=True)
    mesh.polygons.foreach_set("use_smooth",np.ones(len(starts),dtype=bool))
    if points.shape[1]>=7:
        foam = _coverage(foam,coords,voxel)
        mesh.attributes.new("liquid.foam","FLOAT","POINT").data.foreach_set("value",foam)
    return mesh


def _remove_frame(obj):
    mesh = obj.data
    action = obj.animation_data.action if obj.animation_data else None
    bpy.data.objects.remove(obj, do_unlink=True)
    if not mesh.users:
        bpy.data.meshes.remove(mesh)
    if action and not action.users:
        bpy.data.actions.remove(action)


def install_frame(collection, mesh, frame):
    obj = bpy.data.objects.new(f"Liquid {frame:04}",mesh)
    try:
        collection.objects.link(obj)
        if "liquid.radius" in mesh.attributes:
            _whitewater(obj)
        for key in ("hide_render","hide_viewport"):
            for tick in (frame-1,frame+1,frame):
                setattr(obj,key,tick!=frame)
                obj.keyframe_insert(data_path=key,frame=tick)
    except BaseException:
        _remove_frame(obj)
        raise
    return obj


def _box(obj):
    transform = np.asarray(obj.matrix_world, dtype=np.float64)
    corners = np.asarray(obj.bound_box) @ transform[:3,:3].T
    from .liquid_surface import box_bounds
    center, half = box_bounds(corners)
    return center + transform[:3,3], half


def bake_liquid(name, *, colliders, executable=None, velocity=(0,0,0), inflow=False):
    """Bake one box volume and translating box colliders into the active scene."""
    from pathlib import Path
    import tempfile
    from . import worker, executable as installed_binary
    from .intent_v2 import export_path
    from .manta_import import export_colliders
    from .physika_vsim import PublishedColumns
    from .records import intent, validate_targets
    from .schema import Error

    scene = bpy.context.scene
    rows = [r for r in intent() if r["kind"]=="liquid" and r["name"]==name]
    if len(rows)!=1 or len(rows[0]["targets"])!=1 or not colliders:
        raise Error("liquid","bad_target","Expected one source and at least one collider.",
                    "Use a named liquid box and a list of collider boxes.")
    validate_targets(scene, {}, rows, set())
    first,last = scene.frame_start,scene.frame_end
    binary = Path(executable) if executable else None
    if binary and binary.stem == "liquid_study":
        binary = binary.with_name("physika_engine"+binary.suffix)
    engine = installed_binary(binary)
    collection = bpy.data.collections.new(name+" liquid")
    previous = scene.frame_current,scene.frame_subframe
    try:
        scene.frame_set(first)
        vx,vy,vz = map(float,velocity)
        row = dict(rows[0],vx=vx,vy=vy,vz=vz,inflow=int(inflow))
        with tempfile.TemporaryDirectory() as work:
            src,dst = Path(work)/"input.vsim",Path(work)/"result.vsim"
            solids = []
            def sample(frame, graph):
                boxes = [_box(ob.evaluated_get(graph)) for ob in colliders]
                solids.append([(c-h,c+h) for c,h in boxes])
            export_colliders(bpy.context,colliders,[row],first,last,src,sample=sample)
            row["solids"] = solids
            with worker.Request(engine,"export","liquid",dst) as request:
                request.send(export_path(src))
                reader = PublishedColumns(dst,liquid_progress(request))
                with install([row],reader,scene,first,last,collection=collection):
                    reader.finish()
                    scene.collection.children.link(collection)
        return dict(ok=True,collection=collection.name,frames=last-first+1)
    except Exception as exc:
        bpy.data.collections.remove(collection)
        raise Error("liquid","study",str(exc),"Check geometry, marker budget and engine path.") from exc
    finally:
        scene.frame_set(previous[0],subframe=previous[1])


def float_box(obj, *, density):
    """Set the mass of an active rigid box from its density in kg/m³."""
    from .schema import Error
    rb = obj.rigid_body
    if (not rb or rb.type != "ACTIVE" or rb.kinematic or rb.collision_shape != "BOX"
            or not np.isfinite(density) or density <= 0):
        raise Error("liquid", "bad_target", "Expected a dynamic rigid box and positive density.",
                    "Use an active, unanimated BOX collider and specify density in kg/m³.")
    bpy.context.view_layer.update()
    mass = float(np.prod(obj.dimensions)) * density
    limits = rb.bl_rna.properties["mass"]
    if not limits.hard_min <= mass <= limits.hard_max:
        raise ValueError("Box mass is outside Blender's rigid body range.")
    rb.mass = mass


def is_generated(obj):
    return obj.get("physika_liquid") and obj.type == "MESH"


def generated(scene):
    return filter(is_generated, scene.objects)


def retire(links):
    for obj in {obj for obj,_ in links}:
        if not obj.users:
            _remove_frame(obj)


@contextmanager
def install(rows,reader,scene,first,last,existing=None,*,collection=None):
    from . import dust
    from .records import OWNERS
    from .liquid_surface import box_colliders
    imported = rows[0]["targets"][0] if rows and "bounds" in rows[0] else None
    if existing is None:
        existing = generated(scene)
    names = {row["name"] for row in rows}
    previous = [] if imported else dust.cached(scene,lambda _: (
        o for o in existing if "physika_domain" not in o
        and (collection is None or o.get("physika_liquid") in names)))
    created = []
    hidden = {obj:(obj.hide_render,obj.hide_viewport) for frame,_ in previous
              if (obj:=frame.get("physika_water_source")) is not None}
    try:
        with dust.detached(previous):
            from .manta_import import restore
            restore(scene, previous)
            for i,row in enumerate(rows):
                obj = scene[OWNERS][row["targets"][0]]
                hidden.setdefault(obj,(obj.hide_render,obj.hide_viewport))
                original = obj.hide_render,obj.hide_viewport
                first_mesh = True
                for k in range(last-first+1):
                    table = f"liquid.{i}"
                    xyz = np.frombuffer(reader.column(k,table,"P"),"<f4").reshape(-1,3)
                    if not len(xyz):
                        continue
                    w = np.frombuffer(reader.column(k,table,"liquid.weight"),"<f4")
                    velocity = np.frombuffer(reader.column(k,table,"v"),"<f4").reshape(-1,3)
                    area,age,phase = (np.frombuffer(reader.column(k,table,"liquid."+key),"<u4" if key=="phase" else "<f4")
                                      for key in ("area","age","phase"))
                    ids = np.frombuffer(reader.column(k,table,"liquid.id"),"<u8")
                    markers = np.column_stack((xyz,w-area,velocity,np.where(phase==3,-age,age)))
                    mesh = surface(markers,row["voxel"],ids,bounds=row.get("bounds"),
                                   solids=row["solids"][k] if "solids" in row else box_colliders(reader,k),
                                   smoothing=row.get("smoothing",4),samples=row.get("samples",3))
                    mesh.materials.append(obj.active_material or _water_material())
                    frame = install_frame(collection if collection is not None else scene.collection,mesh,k+first)
                    created.append(frame)
                    if imported:
                        # Object transforms are binary32. Keep the sub-ULP
                        # part of a distant lattice origin in mesh space.
                        from mathutils import Matrix
                        frame.location = row["origin"]
                        offset = [o-x for o,x in zip(row["origin"],frame.location)]
                        if any(offset):
                            mesh.transform(Matrix.Translation(offset))
                    frame["physika_liquid"] = row["name"]
                    frame["physika_first"] = first_mesh
                    if not imported and first_mesh and not any(f.get("physika_water_source")==obj for f in created):
                        obj.hide_render = obj.hide_viewport = True
                        frame["physika_water_source"] = obj
                        frame["physika_hidden"],frame["physika_view_hidden"] = original
                    first_mesh = False
            if imported and not created:
                raise ValueError("No liquid remained in the domain on any frame.")
            yield created
            if imported:
                from .manta_import import install_playback, playback
                install_playback(scene,scene[OWNERS][imported],created[0],playback,dust.retire,frames=created)
    except BaseException:
        for obj,value in hidden.items():
            obj.hide_render,obj.hide_viewport = value
        for frame in created:
            _remove_frame(frame)
        raise
    dust.cleanup(retire,previous)


def export_liquid(obj, path):
    """Write a baked frame's triangle mesh and whitewater points to one NPZ."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    xyz = np.empty((len(mesh.vertices),3),"f")
    faces = np.empty((len(mesh.loop_triangles),3),"i")
    mesh.vertices.foreach_get("co",xyz.ravel())
    mesh.loop_triangles.foreach_get("vertices",faces.ravel())

    def column(key, dtype="f"):
        values = np.zeros(len(xyz),dtype)
        if key in mesh.attributes:
            mesh.attributes[key].data.foreach_get("value",values)
        return values

    phase = column("liquid.phase").astype("u4")
    secondary = phase!=0
    bulk = ~secondary
    velocity = np.zeros_like(xyz)
    if secondary.any():
        mesh.attributes["velocity"].data.foreach_get("vector",velocity.ravel())
    result = dict(vertices=xyz[bulk], triangles=(np.cumsum(bulk,dtype="i")-1)[faces],
                  foam=column("liquid.foam")[bulk], P=xyz[secondary], v=velocity[secondary],
                  phase=phase[secondary], radius=column("liquid.radius")[secondary],
                  age=column("liquid.age")[secondary])
    if "liquid.id0" in mesh.attributes:
        lo,hi = (column("liquid.id"+s,"i").view("u4")[secondary].astype("u8") for s in ("0","32"))
        result["id"] = lo | (hi<<32)
    with open(path,"xb") as f:
        np.savez(f,**result)
