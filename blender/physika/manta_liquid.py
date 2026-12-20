# SPDX-License-Identifier: GPL-3.0-or-later
"""Lower a Mantaflow liquid domain to a single interacting marker table."""
from pathlib import Path
from . import worker
import tempfile

from .liquid_surface import source_union
from .manta_import import export_colliders, inspect_domain, playback_collections, write_report

SIDES = ("left", "right", "front", "back", "bottom", "top")
SECONDARY = ("use_spray_particles", "use_foam_particles", "use_bubble_particles")


def whitewater(d):
    if not any(d[key] for key in SECONDARY):
        return dict(types=0,trappedair=[0,0],wavecrest=[0,0],energy=[0,0],
                    sampling=[0,0],lifetime=[0,0],buoyancy=0,drag=0)

    def limits(field):
        return [d[f"sndparticle_potential_{end}_{field}"] for end in ("min","max")]

    # Blender advances Mantaflow by 0.1 × 25 / fps per unscaled frame.
    return dict(types=sum(1<<i for i,key in enumerate(SECONDARY) if d[key]),
                trappedair=limits("trappedair"), wavecrest=limits("wavecrest"),
                energy=limits("energy"),
                sampling=[d["sndparticle_sampling_trappedair"],d["sndparticle_sampling_wavecrest"]],
                lifetime=[d["sndparticle_life_"+end]/2.5 for end in ("min","max")],
                buoyancy=d["sndparticle_bubble_buoyancy"], drag=d["sndparticle_bubble_drag"])


def domain_settings(report, obj, d):
    values = report.read(obj, d, "domain_type resolution_max cache_frame_start cache_frame_end "
                         "cache_frame_offset time_scale fluid_group effector_group force_collection "
                         "use_guide simulation_method flip_ratio use_fractions use_mesh mesh_scale "
                         "mesh_generator mesh_particle_radius mesh_smoothen_pos mesh_smoothen_neg "
                         "mesh_concave_lower mesh_concave_upper particle_number particle_min particle_max "
                         "particle_radius particle_randomness particle_band_width use_flip_particles "
                         "use_diffusion viscosity_base viscosity_exponent surface_tension use_viscosity "
                         "viscosity_value use_spray_particles use_foam_particles use_bubble_particles "
                         "use_tracer_particles use_adaptive_timesteps timesteps_min timesteps_max cfl_condition")
    if any(values[key] for key in SECONDARY):
        values.update(report.read(obj, d, "sndparticle_potential_min_trappedair sndparticle_potential_max_trappedair "
                                  "sndparticle_potential_min_wavecrest sndparticle_potential_max_wavecrest "
                                  "sndparticle_potential_min_energy sndparticle_potential_max_energy "
                                  "sndparticle_sampling_trappedair sndparticle_sampling_wavecrest "
                                  "sndparticle_life_min sndparticle_life_max "
                                  "sndparticle_bubble_buoyancy sndparticle_bubble_drag"))
        settings = whitewater(values)
        for field in ("trappedair","wavecrest","energy","lifetime"):
            lo,hi = settings[field]
            if lo>hi:
                key = "sndparticle_life_min" if field=="lifetime" else "sndparticle_potential_min_"+field
                report.block(obj,key,"Choose a minimum no greater than the maximum.")
    if d.use_tracer_particles:
        report.block(obj, "use_tracer_particles", "No tracer system is published. Disable tracers or bake with Mantaflow.")
    if d.use_fractions:
        report.read(obj, d, "fractions_threshold fractions_distance")
    report.read(obj, d, "use_speed_vectors sys_particle_maximum")
    if d.use_diffusion and d.surface_tension:
        report.block(obj, "surface_tension", "Set surface tension to zero or use Mantaflow.")
    if d.cache_frame_end <= d.cache_frame_start:
        report.block(obj, "cache_frame_end", "Bake at least two frames.")
    if d.time_scale <= 0:
        report.block(obj, "time_scale", "Choose a positive time scale.")
    return values


def volumes(obj, velocity, behavior, voxel):
    """Use nonzero winding. Matching shells add and reversed interiors carve cavities."""
    import bmesh
    from math import ceil, floor, fsum
    from collections import defaultdict
    mesh = bmesh.new()
    try:
        mesh.from_mesh(obj.data)
        mesh.transform(obj.matrix_world)
        if not mesh.faces or not all(e.is_manifold for e in mesh.edges):
            raise ValueError("Use a closed manifold mesh.")
        if not all(e.is_contiguous for e in mesh.edges):
            raise ValueError("Orient the faces consistently within each closed shell.")
        axes = [sorted(set(v.co[i] for v in mesh.verts)) for i in range(3)]
        # A closed shell on the six bounding planes has one inlet
        # footprint regardless of its tessellation. The signed covering
        # of the top plane counts complete shells, including cancellations.
        bounds = [(a[0],a[-1]) for a in axes]
        if all(any(all(v.co[i]==side for v in face.verts)
                   for i,pair in enumerate(bounds) for side in pair) for face in mesh.faces):
            (x0,x1),(y0,y1),(z0,z1) = bounds
            twice_area = 2*(x1-x0)*(y1-y0)
            if twice_area<=0 or z1<=z0:
                raise ValueError("Use a source with positive volume.")
            def terms():
                for face in mesh.faces:
                    if all(v.co.z==z1 for v in face.verts):
                        for loop in face.loops:
                            a,b = loop.vert.co,loop.link_loop_next.vert.co
                            yield (a.x-x0)*(b.y-y0)-(a.y-y0)*(b.x-x0)
            if not round(fsum(terms())/twice_area):
                raise ValueError("No interior samples. Check the winding of coincident shells.")
            return [dict(center=[(a+b)/2 for a,b in bounds], size=[b-a for a,b in bounds],
                         behavior=behavior, velocity=velocity)]
        if behavior == "OUTFLOW":
            raise ValueError("Use an axis-aligned box for drains.")
        triangles = [[tuple(loop.vert.co) for loop in tri] for tri in mesh.calc_loop_triangles()]
    finally:
        mesh.free()
    # Winding depends only on geometry. A velocity edit must not
    # change the discretisation of the volume or its boundary.
    order = (0, 1, 2)
    axes = [axes[a] for a in order]
    lo = [a[0] for a in axes]
    hi = [a[-1] for a in axes]
    nx,ny = [max(1,ceil((hi[i]-lo[i])*2/voxel)) for i in range(2)]
    if nx*ny>1000000:
        raise ValueError("Source exceeds the marker budget. Reduce resolution.")
    dx,dy = (hi[0]-lo[0])/nx,(hi[1]-lo[1])/ny
    # Rasterize projected triangles once. A half-open edge rule assigns
    # shared edges to one triangle even at large world offsets. Repeated
    # nearest-hit ray casts can step over thin folds or hit a face twice.
    columns = defaultdict(list)
    for tri in triangles:
        tri = [tuple(v[a] for a in order) for v in tri]
        a,b,c = tri
        area = (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if not area:
            continue
        if area < 0:
            b,c = c,b
        edges = [(b,c),(c,a),(a,b)]
        def span(axis, pitch, n):
            lower,upper = min(v[axis] for v in tri),max(v[axis] for v in tri)
            return range(max(0,floor((lower-lo[axis])/pitch)), min(n,1+floor((upper-lo[axis])/pitch)))
        for i in span(0,dx,nx):
            x = lo[0]+(i+.5)*dx
            for j in span(1,dy,ny):
                y = lo[1]+(j+.5)*dy
                weights = []
                for u,v in edges:
                    w = (u[0]-x)*(v[1]-y)-(u[1]-y)*(v[0]-x)
                    if w < 0 or (w == 0 and u[:2] > v[:2]):
                        break
                    weights.append(w)
                else:
                    z = sum(w*p[2] for w,p in zip(weights,(a,b,c)))/abs(area)
                    columns[i,j].append((z,1 if area<0 else -1))
    # Non-zero winding keeps overlap filled and respects oriented
    # cavities. Group coincident hits before deciding on a transition.
    from itertools import groupby
    result = []
    for (i,j),hits in sorted(columns.items()):
        winding = 0
        for height,events in groupby(sorted(hits),lambda event:event[0]):
            previous = winding
            winding += sum(delta for _,delta in events)
            if not previous and winding:
                start = height
            elif previous and not winding:
                center = [lo[0]+(i+.5)*dx,lo[1]+(j+.5)*dy,(start+height)/2]
                size = [dx,dy,height-start]
                result.append(dict(center=[center[order.index(a)] for a in range(3)],
                                   size=[size[order.index(a)] for a in range(3)],
                                   behavior=behavior,velocity=velocity))
        if winding:
            raise ValueError("Ambiguous mesh intersections. Apply transforms and repair the source.")
    if not result:
        raise ValueError("No interior samples. Increase resolution.")
    return result


def flow_settings(report, obj, f, voxel):
    values = report.read(obj, f, "flow_type flow_behavior flow_source use_inflow use_plane_init "
                         "surface_distance subframes use_initial_velocity velocity_coord velocity_factor "
                         "velocity_normal velocity_random")
    if f.flow_type != "LIQUID" or f.flow_source != "MESH":
        report.block(obj, "flow_type", "Use a liquid mesh flow.")
    if f.use_plane_init or f.subframes:
        report.block(obj, "use_plane_init" if f.use_plane_init else "subframes",
                     "Use a closed stationary volume without sampling substeps.")
    velocity = values["velocity_coord"] if f.use_initial_velocity else [0., 0., 0.]
    if f.use_initial_velocity and (f.velocity_normal or f.velocity_random):
        report.block(obj, "velocity_normal" if f.velocity_normal else "velocity_random",
                     "Use only coordinate velocity.")
    behavior = f.flow_behavior
    if behavior == "INFLOW":
        behavior = "FLUX" if f.use_initial_velocity else "RESERVOIR"
    if f.surface_distance:
        report.block(obj, "surface_distance", "Set liquid surface emission to zero.")
    if obj.type == "MESH" and voxel>0:
        try:
            values["boxes"] = volumes(obj,velocity,behavior,voxel)
        except ValueError as exc:
            report.block(obj, "data", str(exc))
    else:
        report.block(obj, "data", "Use a mesh flow and positive voxel width.")
    return values


def validate(report, obj, d, flows, effectors):
    if "bounds" in d:
        lo,hi = d["bounds"]
        corners = {tuple(obj.matrix_world @ v.co) for v in obj.original.data.vertices}
        if len(corners)!=8 or any(any(p[i] not in (lo[i],hi[i]) for i in range(3)) for p in corners):
            report.block(obj, "data", "Use a rectangular domain cage with eight corners.")
    if d.get("voxel",0)>0:
        lower,upper = lattice(d)[1]
        if any(a>=b for a,b in zip(lower,upper)):
            report.block(obj,"resolution_max","Increase resolution to leave space inside the closed borders.")
    if not .01 <= d.get("voxel",0) <= 1:
        report.block(obj, "resolution_max", "Choose a voxel width from 0.01 to 1 metre.")
    if not any(f["use_inflow"] and f["flow_behavior"]!="OUTFLOW" for f in flows):
        report.block(obj, "fluid_group", "Include an enabled geometry or inflow source.")
    for e in effectors:
        if e["use_effector"] and e["effector_type"] == "COLLISION":
            for key, default in (("surface_distance",0), ("velocity_factor",1),
                                 ("subframes",0), ("use_plane_init",False)):
                if e[key]!=default:
                    report.block(report.graph.objects[e["object"]], key, f"Set {key} to {default}.")
    targets = dict(simulation_method="staggered affine transfer for APIC or blended FLIP",
                   use_fractions="cut-cell collider coverage is always active",
                   fractions_threshold="ignored, solver computes fractional face coverage",
                   fractions_distance="ignored, solver samples the collision surface directly",
                   viscosity_value="scaled by squared domain length and added to implicit diffusion",
                   use_speed_vectors="ignored, playback meshes carry no motion vectors",
                   sys_particle_maximum="replaced by the solver marker budget",
                   velocity_coord="world m/s", use_inflow="enabled for entire bake",
                   surface_distance="exact box or collider surface, no emission band",
                   flow_source="closed mesh at half-cell pitch or exact box", flow_behavior="initial fill, inward boundary flux with initial velocity enabled, reservoir otherwise, or swept drain",
                   use_mesh="always output a native mesh sequence", mesh_scale="surface samples per cell, minimum 3",
                   mesh_particle_radius="density filter width", mesh_smoothen_pos="density smoothing",
                   mesh_smoothen_neg="density smoothing", viscosity_base="base × 10⁻ᵉˣᵖ m²/s when diffusion enabled",
                   viscosity_exponent="negative power of ten", flip_ratio="solver controlled FLIP blend")
    for prop in report.properties:
        key = prop["property"]
        if key.startswith("use_collision_border_"):
            prop["target"] = "one-cell solid border" if prop["value"] else "open boundary"
        elif key in SECONDARY:
            prop["target"] = "whitewater point phase" if prop["value"] else "disabled"
        elif key.startswith("sndparticle_"):
            prop["target"] = ("lifetime in simulation seconds = Mantaflow value ÷ 2.5" if "_life_" in key
                              else "whitewater "+key.removeprefix("sndparticle_").replace("_"," "))
        elif key in targets:
            prop["target"] = targets[key]
        elif key.startswith(("mesh_", "particle_", "use_flip")):
            prop["target"] = "replaced by volume-weighted markers and fitted density contour"


def lattice(d):
    # Pressure samples live at integer coordinates. Anchor the first cell
    # centre to the cage and put solid boundaries on MAC faces. A wall
    # through a cell centre pins even tangential motion in that layer.
    lo,hi = d["bounds"]
    h = d["voxel"]
    if "closed" in d["walls"].values():
        origin = [v+.5*h for v in lo]
    else:
        # Preserve cell grouping and red/black parity through all 12
        # pressure levels. The solver reads voxel widths as float32.
        from ctypes import c_float
        pitch = (1 << 12)*c_float(h).value
        origin = [round((l+r)/(2*pitch))*pitch for l,r in zip(lo,hi)]
    bounds = [[x-o for x,o in zip(side,origin)] for side in (lo,hi)]
    for i,side in enumerate(SIDES):
        if d["walls"][side]=="closed":
            axis = i//2
            cells = round((hi[axis]-lo[axis])/h)
            # Reserve the exterior cell for the closed border.
            bounds[i%2][axis] = (cells-1.5 if i%2 else .5)*h
    return origin,bounds


def walls(writer, row):
    lo, hi = row["bounds"]
    leaves = []
    for i,side in enumerate(SIDES):
        if row["walls"][side] != "closed":
            continue
        axis = i//2
        width = row["voxel"]
        center = [(a+b)/2 for a,b in zip(lo,hi)]
        radius = [(b-a)/2+width for a,b in zip(lo,hi)]
        radius[axis] = width
        center[axis] = hi[axis]+width if i%2 else lo[axis]-width
        leaves.append(dict(shape=writer.shape("BOX",dict(data=tuple(radius))), P=center,
                           orient=[0,0,0,1], scale=[1,1,1], margin=0.))
    return writer.shape("COMPOUND",{},leaves) if leaves else writer.shape("EMPTY",{})


def bake(context, domain, engine, report, path):
    from .intent_v2 import export_path
    from .records import Sources
    from .physika_vsim import PublishedColumns
    from .liquid import install, liquid_progress
    scene = context.scene
    d = report["domain"]
    first, last = d["cache_frame_start"], d["cache_frame_end"]
    if not playback_collections(scene,domain):
        report["blockers"].append(dict(object=domain.name, property="users_collection",
                                       remedy="Move the liquid domain into an editable local collection."))
    write_report(report,path)
    if report["blockers"]:
        b = report["blockers"][0]
        raise ValueError(f"{b['object']}.{b['property']} — {b['remedy']} See {path}")
    origin,bounds = lattice(d)
    report["grid_origin"] = origin
    domain_bounds = [[x+o for x,o in zip(side,origin)] for side in bounds]
    boxes = list(source_union(report["flows"],domain_bounds))
    for box in boxes:
        box["center"] = [x-o for x,o in zip(box["center"],origin)]
    if not any(b["behavior"]!="OUTFLOW" for b in boxes):
        remedy = "Place at least one enabled liquid source inside the domain."
        report["blockers"].append(dict(object=domain.name,property="fluid_group",remedy=remedy))
        write_report(report,path)
        raise ValueError(f"{remedy} See {path}")
    row = dict(kind="liquid", name=domain.name, targets=[Sources(scene,1)(domain)], material="water",
               profile=dict(density=1000, viscosity=d["viscosity"]), voxel=d["voxel"],
               bounds=bounds, boxes=boxes, whitewater=whitewater(d), transfer=d["simulation_method"])
    obstacles = [scene.objects[e["object"]] for e in report["effectors"] if e["use_effector"] and e["effector_type"] == "COLLISION"]
    report["intent"] = row
    report["mesher"] = dict(samples=max(3,d["mesh_scale"]), smoothing=min(12,round(
        d["mesh_particle_radius"]**2*(d["mesh_smoothen_pos"]+d["mesh_smoothen_neg"])/2)))
    write_report(report,path)

    solids = []
    def sample(frame, graph):
        import numpy as np
        from .liquid_surface import box_bounds
        boxes = []
        for ob in obstacles:
            item = ob.evaluated_get(graph)
            if len(item.data.vertices)!=8 or len(item.data.polygons)!=6:
                continue
            corners = np.array([tuple(item.matrix_world @ v.co) for v in item.data.vertices])-origin
            try:
                centre,half = box_bounds(corners)
            except ValueError:
                continue
            boxes.append((centre-half,centre+half))
        solids.append(boxes)
        if frame != first:
            current = inspect_domain(context, domain)
            for key in ("domain","flows","effectors","blockers"):
                if current[key]!=report[key]:
                    raise ValueError(f"Animated {key} at frame {frame}. Use static settings and box sources.")
    try:
        with tempfile.TemporaryDirectory(dir=path.parent) as work:
            src, dst = Path(work)/"input.vsim", Path(work)/"result.vsim"
            with worker.Request(engine, "export", "liquid", dst) as process:
                export_colliders(context, [domain,*obstacles], [row], first,last,src,
                                 time_scale=d["time_scale"], domain=domain, tank=(domain,dict(d,bounds=bounds,origin=origin)),
                                 sample=sample)
                process.send(export_path(src))
                reader = PublishedColumns(dst,liquid_progress(process))
                with install([dict(row,origin=origin,solids=solids,**report["mesher"])],
                             reader,scene,first+d["cache_frame_offset"],last+d["cache_frame_offset"]) as frames:
                    reader.finish()
                    return frames[0],path
    except (OSError,RuntimeError,ValueError) as exc:
        report["blockers"].append(dict(object=domain.name,property="bake",remedy=str(exc)))
        write_report(report,path)
        raise ValueError(f"{exc} See {path}") from exc
