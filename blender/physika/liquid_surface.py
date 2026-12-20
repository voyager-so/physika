# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared world-space liquid reconstruction without Blender dependencies."""
import ctypes
import warnings
import numpy as np
from .physika_vsim import _native


def _drop_components(centers,radii,micro,groups):
    roots = np.fromiter(groups,dtype=np.int32,count=len(groups))
    order, ends = np.empty_like(roots), np.empty_like(roots)
    fn = _native().physika_liquid_drops
    array = np.ctypeslib.ndpointer
    integers = array(dtype=np.int32,ndim=1,flags="C_CONTIGUOUS")
    fn.argtypes = [array(dtype=np.float64,ndim=2,flags="C_CONTIGUOUS"),
                   array(dtype=np.float64,ndim=1,flags="C_CONTIGUOUS"),
                   array(dtype=np.bool_,ndim=1,flags="C_CONTIGUOUS"),
                   ctypes.c_int,integers,ctypes.c_int,integers,integers]
    fn.restype = ctypes.c_bool
    if not fn(centers,np.ascontiguousarray(radii,dtype=np.float64),micro,len(micro),
              roots,len(roots),order,ends):
        raise ValueError("Cannot index unresolved liquid drops.")
    start = 0
    while start<len(roots):
        end = int(ends[start])
        yield order[start:abs(end)], end<0
        start = abs(end)


def box_bounds(corners):
    lo, hi = corners.min(0), corners.max(0)
    # Tolerance follows the box size, independent of world translation.
    if (hi <= lo).any() or (np.minimum(corners-lo, hi-corners) > 1e-6*(hi-lo)).any():
        raise ValueError("Use axis-aligned boxes for liquid study inputs.")
    return (lo+hi)/2, (hi-lo)/2


def box_colliders(reader, tick):
    """World-space cuts for analytic collision boxes aligned with the raster."""
    boxes = []
    for p,q,scale,size in reader.box_instances(tick):
        # A signed permutation of local axes still gives an aligned box.
        q = np.asarray(q,dtype=float)
        q /= np.linalg.norm(q)
        v = q[:3]
        axes = np.eye(3)
        axes += 2*np.cross(v, np.cross(v, axes) + q[3]*axes)
        if np.max(abs(axes - np.rint(axes))) > 1e-6:
            continue
        half = (np.abs(scale)*size) @ abs(np.rint(axes))
        boxes.append((p-half, p+half))
    return boxes


def particle_radii(weight, voxel):
    """Positive spray weights encode volume in marker units, negative weights encode air area."""
    return np.where(weight > 0, voxel*.5*np.cbrt(3*weight/(4*np.pi)),
                    np.sqrt(np.maximum(-weight, 0)/np.pi))


def _contour(grid, level):
    native = _native()
    fn = native.physika_liquid_contour
    fn.restype = ctypes.c_void_p
    fn.argtypes = [np.ctypeslib.ndpointer(dtype="<f4", ndim=3, flags="C_CONTIGUOUS"),
                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.POINTER(ctypes.c_double)]
    volume = ctypes.c_double()
    ptr = fn(grid, *grid.shape, level, ctypes.byref(volume))
    if not ptr:
        raise ValueError("Cannot allocate liquid surface")
    try:
        n, m = (ctypes.c_uint32 * 2).from_address(ptr)
        xyz = np.ctypeslib.as_array((ctypes.c_float * (3*n)).from_address(ptr+8)).copy()
        quads = np.ctypeslib.as_array((ctypes.c_int32 * (4*m)).from_address(ptr+8+12*n)).copy()
        return (xyz.reshape(-1, 3), np.empty((0, 3), "i"), quads.reshape(-1, 4)), volume.value
    finally:
        native.physika_free(ptr)


def _project(vertices,bounds,solids,radii=None):
    # Project onto the complement of the union. Resolving the nearest
    # face of each obstacle in turn can push a point through the floor.
    if not len(vertices):
        return
    radius = 0. if radii is None else radii[:,None]
    if bounds is not None:
        if radii is not None and (bounds[1]-bounds[0]<2*radius).any():
            raise ValueError("Liquid drop diameter exceeds the space between boundaries.")
        np.clip(vertices,bounds[0]+radius,bounds[1]-radius,out=vertices)
    if not solids:
        return
    inside = np.zeros(len(vertices),bool)
    for lo,hi in solids:
        inside |= ((vertices>lo-radius)&(vertices<hi+radius)).all(axis=1)
    hits = np.flatnonzero(inside)
    if not len(hits):
        return
    domain = bounds if bounds is not None else np.array([[-np.inf]*3,[np.inf]*3])
    for r in ([0.] if radii is None else np.unique(radii[hits])):
        rows = hits if radii is None else hits[radii[hits]==r]
        free = [(domain[0]+r,domain[1]-r)]
        for lo,hi in solids:
            free = [piece for a,b in free for piece in subtract(a,b,lo-r,hi+r)]
        if not free:
            raise ValueError("No space for a liquid sample between solid boundaries.")
        p = vertices[rows]
        best = np.full(len(rows),np.inf)
        for lo,hi in free:
            q = np.clip(p,lo,hi)
            dist = ((q-p)**2).sum(1)
            nearer = dist<best
            vertices[rows[nearer]] = q[nearer]
            best[nearer] = dist[nearer]


def _polygons(grid,target,peak,bounds,solids):
    # Adjust the density contour, preserving marker locations. Use a
    # bracketed secant search since topology can change between contours.
    if not target:
        return _contour(grid, .5)[0]
    low,high = 0.,float(peak)
    level = min(.5, high*.95)
    previous = best = None
    for iteration in range(12):
        polygons, volume = _contour(grid, level)
        error = volume-target
        if best is None or abs(error)<best[0]:
            best = abs(error),polygons
        if abs(error)<=.003*target:
            break
        if error>0:
            low = level
        else:
            high = level
        guess = level+.05*np.sign(error)
        if previous:
            guess = ((low+high)/2 if previous[1]==error else
                     level-error*(level-previous[0])/(error-previous[1]))
        previous = level,error
        # A tiny drop can cross a topology change with a steep volume
        # gradient. Force bracket contraction when secant steps stall.
        margin = .1*(high-low) if iteration>=4 else 0.
        level = guess if low+margin<guess<high-margin else (low+high)/2
    if not len(best[1][0]):
        raise ValueError("Source too small for liquid surface resolution.")
    # At a topology transition the polygon volume can jump across the
    # target. Finish the fit in vertex space along the volume gradient,
    # keeping displacements local even for widely separated components.
    vertices,tris,quads = best[1]
    # Keep clipped coordinates in the precision of the boundary planes.
    # Rounding inward to float32 would mark a pinned face as free again.
    vertices = vertices.astype(float)
    _project(vertices,bounds,solids)
    if bounds is not None or len(solids) or best[0]>.003*target:
        faces = np.vstack((tris,quads[:,[0,1,2]],quads[:,[0,2,3]]))
        # The quarter-sample displacement bound can require many steps
        # after clipping. Keep improving while the measured error falls.
        previous = np.inf
        # Bound work even for an infeasible target by the number of
        # quarter steps across the entire reconstruction grid.
        limit = int(np.ceil(4*np.linalg.norm(grid.shape)))
        for iteration in range(limit+1):
            a,b,c = vertices[faces].transpose(1,0,2)
            normals = np.cross(b-a,c-a)
            volume = np.sum(a*normals,dtype=float)/6
            error = np.copysign(target,volume)-volume
            if abs(error)<=.003*target:
                break
            if iteration and abs(error)>=previous:
                # Signed volume is cubic along the linearized normal
                # step. Backtrack from the last accepted configuration
                # if clipping or an overshoot makes the residual worse.
                vertices = accepted.copy()
                step *= .5
                if iteration==limit or abs(step)<=np.spacing(float(max(grid.shape))):
                    break
                vertices += normal*step
                _project(vertices,bounds,solids)
                continue
            if iteration==limit:
                break
            accepted = vertices.copy()
            previous = abs(error)
            gradient = np.zeros_like(vertices)
            for corner in faces.T:
                np.add.at(gradient,corner,normals/6)
            if bounds is not None:
                # Pinned coordinates cannot contribute work against a
                # solid. Redistribute the residual over the free surface.
                gradient[((vertices<=bounds[0]) & (error*gradient<0)) |
                         ((vertices>=bounds[1]) & (error*gradient>0))] = 0
            if len(solids):
                # Probe the permitted direction at the active faces of
                # the solid union, including corners shared by two boxes.
                probe = np.nextafter(vertices, vertices+np.sign(error)*gradient)
                _project(probe,bounds,solids)
                gradient[probe==vertices] = 0
            # Use normal displacement per unit area. Otherwise a few
            # stretched quads set the step for the whole component and
            # the fit stalls as soon as a thin sheet touches a wall.
            area = np.linalg.norm(gradient,axis=1,keepdims=True)
            free = area.sum()
            if not free:
                break
            normal = np.divide(gradient,area,out=gradient,where=area>0)
            step = np.clip(error/free,-.25,.25)
            vertices += normal*step
            _project(vertices,bounds,solids)
        a,b,c = vertices[faces].transpose(1,0,2)
        volume = abs(np.sum(a*np.cross(b-a,c-a),dtype=float)/6)
        if abs(volume-target)>.003*target:
            warnings.warn(f"Liquid component volume residual {volume/target-1:+.3%}",RuntimeWarning)
    return vertices,tris,quads


def _mesh_planes(box, inward):
    # Pick representable boundary planes before fitting. Rounding the
    # fitted vertices to float32 can then never cross these planes.
    exact = np.asarray(box,float)
    planes = exact.astype("f")
    sign = np.array([[1.],[-1.]]) * (1 if inward else -1)
    wrong = sign*planes < sign*exact
    np.nextafter(planes,(sign*np.inf).astype("f"),out=planes,where=wrong)
    return planes.astype(float)


def surface(points, voxel, smoothing=4, samples=3, bounds=None, solids=()):
    points = np.asarray(points)
    if not len(points) or not (voxel>0 and samples>0 and smoothing>=0):
        raise ValueError("Invalid liquid surface dimensions.")
    xyz = np.ascontiguousarray(points[:,:3],dtype="<f8")
    weight = points[:,3] if points.shape[1]>3 else np.ones(len(points))
    if not np.isfinite(weight).all() or (weight<=0).any():
        raise ValueError("Expected positive finite water weights.")
    labels = np.empty(len(points),"<i4")
    fn = _native().physika_liquid_components
    array = np.ctypeslib.ndpointer
    fn.argtypes = [array(dtype="<f8",ndim=2,flags="C_CONTIGUOUS"),ctypes.c_int,ctypes.c_double,
                   array(dtype="<f8",ndim=1,flags="C_CONTIGUOUS"),
                   array(dtype="<i4",ndim=1,flags="C_CONTIGUOUS")]
    fn.restype = ctypes.c_bool
    pitch = float(np.float32(voxel))
    radii = .5*np.cbrt(.75*weight.astype(float))
    if not fn(xyz,len(points),pitch,radii,labels):
        raise ValueError("Cannot index liquid surface components.")
    groups = [points]
    if labels.any():
        order = np.argsort(labels,kind="stable")
        groups = [points[g] for g in np.split(order,np.flatnonzero(np.diff(labels[order]))+1)]
    # A separating slab may be thinner than a raster cell. Split before
    # filtering, and fit each side against its own face of the slab.
    limits = _mesh_planes(bounds,True) if bounds is not None else np.array([[-np.inf]*3,[np.inf]*3])
    solids = [_mesh_planes(box,False) for box in solids]
    regions = [(g,limits) for g in groups]
    for lo,hi in solids:
        split = []
        for g,box in regions:
            a,b = g[:,:3].min(0),g[:,:3].max(0)
            covered = (a>=lo)&(b<=hi)
            if covered.sum()==2:
                axis = int(np.argmin(covered))
                left,right = g[:,axis]<=lo[axis],g[:,axis]>=hi[axis]
                if left.any() and right.any() and (left|right).all():
                    low,high = box.copy(),box.copy()
                    low[1,axis], high[0,axis] = lo[axis],hi[axis]
                    split.extend(((g[left],low),(g[right],high)))
                    continue
            split.append((g,box))
        regions = split
    coords,faces = [],[]
    offset = 0
    for group,box in regions:
        if np.any(box[0]>=box[1]):
            raise ValueError('No representable liquid thickness between boundaries.')
        vertices,triangles = _component(group,voxel,smoothing,samples,box,solids)
        coords.append(vertices)
        faces.append(triangles+offset)
        offset += len(vertices)
    return np.vstack(coords),np.vstack(faces)


def _component(points, voxel, smoothing, samples, bounds, solids):
    # Use the same pitch as the native pressure grid and domain origin.
    voxel = float(np.float32(voxel))
    step = voxel / samples
    points = np.asarray(points)
    weight = points[:,3] if points.shape[1]>3 else np.ones(len(points))
    scale = voxel/(2*step)
    q = np.asarray(points, dtype=np.float64)[:, :3] / step
    if not np.isfinite(q).all() or np.abs(q).max()>2**50:
        raise ValueError("Liquid samples exceed the raster coordinate range.")
    max_radius = scale*np.cbrt(weight.max()*3/(4*np.pi))
    padding = max(4, smoothing+1, int(np.ceil(max_radius+.5))+1)
    origin = np.floor(q.min(0)).astype(int) - padding
    q -= origin
    lo = np.floor(q).astype(int)
    shape = tuple(lo.max(0) + padding + 2)
    if np.prod(shape, dtype=float) > 32_000_000:
        raise ValueError("Liquid surface too large for study mesher. Increase voxel width.")
    # Resolve isolated sub-sample drops locally. A very short inlet tick
    # must not change the pitch of a whole existing pool.
    micro = scale*np.cbrt(weight*3/(4*np.pi)) < np.sqrt(.75)
    if micro.any():
        # Nearby samples in the inlet usually stay adjacent in storage.
        # A touching pair big enough to resolve already belongs to the
        # bulk, as does any connected component containing that pair.
        radii = scale*np.cbrt(.75*weight)
        threshold = np.sqrt(.75)**3*4*np.pi/(3*scale**3)
        for stride in (1,2,4,8):
            if stride>=len(q) or not micro.any():
                break
            delta = q[stride:]-q[:-stride]
            touch = np.einsum("ij,ij->i",delta,delta)<(radii[stride:]+radii[:-stride])**2
            bulk = touch & (weight[stride:]+weight[:-stride]>=threshold)
            micro[stride:] &= ~bulk
            micro[:-stride] &= ~bulk
    drops = []
    if micro.any():
        # A coalesced drop can now reach a previously disjoint neighbor.
        # Rebuild only after merging, keeping the original raster samples
        # for groups large enough to join the bulk field.
        groups = {i:[i] for i in np.flatnonzero(micro)}
        centers = q.copy()
        while groups:
            pending = {}
            for connected,bulk in _drop_components(centers,radii,micro,groups):
                i = connected[0]
                group = [k for j in connected for k in groups[j]]
                volume = weight[group].sum(dtype=float)
                if (bulk or scale*np.cbrt(volume*3/(4*np.pi))>=np.sqrt(.75)
                        or (len(group)>1 and np.ptp(q[group],axis=0).max()>1.)):
                    micro[group] = False
                else:
                    pending[i] = group
            if len(pending)==len(groups):
                drops = [((centers[i]+origin)*step,weight[g].sum(dtype=float))
                         for i,g in pending.items()]
                break
            groups = pending
            for i,g in groups.items():
                if len(g)>1:
                    centers[i] = np.average(q[g],axis=0,weights=weight[g])
                    radii[i] = scale*np.cbrt(.75*weight[g].sum(dtype=float))
    # Flatten the eight stencil offsets once. Reduce duplicate destinations
    # in contiguous storage instead of issuing one atomic update per sample.
    density = np.zeros(shape, dtype=np.float32)
    index = np.ravel_multi_index(tuple(lo.T),shape)
    dx,dy,dz = (q-lo).T
    amount = weight*(~micro)*scale**3
    for i,j,k in np.ndindex(2,2,2):
        offset = (i*shape[1]+j)*shape[2]+k
        w = amount*(dx if i else 1-dx)*(dy if j else 1-dy)*(dz if k else 1-dz)
        bins = np.bincount(index,w)
        density.ravel()[offset:offset+len(bins)] += bins
    # Smooth across a marker spacing before contouring the bulk.
    if smoothing:
        smooth = _native().physika_liquid_smooth
        smooth.argtypes = [np.ctypeslib.ndpointer(dtype="<f4", ndim=3, flags="C_CONTIGUOUS"),
                           ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        if not smooth(density, *shape, smoothing):
            raise ValueError("Cannot allocate liquid density filter")
    # The filtered bulk field erases isolated drops and one-marker rims.
    # A large parcel may also extend beyond the entire filter support.
    # Test the entire cell receiving the marker. A nearest-sample
    # decision stamps separate drops onto a continuous jet whenever
    # its corners cross half a raster spacing.
    sparse = np.ones(len(q), dtype=bool)
    for i,j,k in np.ndindex(2,2,2):
        offset = (i*shape[1]+j)*shape[2]+k
        sparse &= density.ravel()[index+offset] < .28
    if max_radius>smoothing+1:
        sparse |= scale*np.cbrt(weight*3/(4*np.pi))>smoothing+1
    sparse &= ~micro
    centers = q[sparse]
    radius = scale*np.cbrt(weight[sparse]*3/(4*np.pi))
    base = lo[sparse]
    spans = np.ceil(radius+.5).astype(int)
    for span in np.unique(spans):
        match = spans==span
        starts,centres,r = base[match],centers[match],radius[match]
        for offset in np.ndindex(*([2*span]*3)):
            at = starts + offset - (span-1)
            distance = np.linalg.norm(at-centres,axis=1)
            np.maximum.at(density,tuple(at.T),.5 + r-distance)
    grid = np.ascontiguousarray(density, dtype="<f4")
    local = None
    if bounds is not None:
        limits = np.asarray(bounds)/step-origin
        if (limits[0]>0).any() or (limits[1]<np.asarray(shape)-1).any():
            local = limits
    cuts = []
    for solid in solids:
        lower,upper = np.asarray(solid)/step-origin
        if (upper<=0).any() or (lower>=shape).any():
            continue
        cuts.append((lower,upper))
        begin = np.maximum(0,np.ceil(lower).astype(int))
        end = np.minimum(shape,np.floor(upper).astype(int)+1)
        # A sub-sample wall still needs a zero plane between its sides.
        thin = begin>=end
        begin[thin] = np.rint((lower[thin]+upper[thin])*.5).clip(0,np.array(shape)[thin]-1)
        end[thin] = begin[thin]+1
        grid[tuple(map(slice,begin,end))] = 0
    vertices, tris, quads = _polygons(grid,weight[~micro].sum(dtype=float)*scale**3,density.max(),local,cuts)
    # Positive-inside density needs outward winding for playback.
    # Keep isolated drops separate from the bulk contour fit.
    if drops:
        ring = np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,1],[0,0,-1]])
        centers,volumes = map(np.asarray,zip(*drops))
        sizes = scale*np.cbrt(.75*volumes)
        extra = (centers/step-origin)[:,None,:]+sizes[:,None,None]*ring
        # Translate unresolved drops as units so clipping a wall does
        # not remove part of their volume.
        centres = extra.mean(1)
        _project(centres,local,cuts,sizes)
        extra = centres[:,None,:]+sizes[:,None,None]*ring
        faces = np.array([(j,(j+1)%4,4) for j in range(4)]+
                         [((j+1)%4,j,5) for j in range(4)])
        faces = faces+len(vertices)+6*np.arange(len(drops))[:,None,None]
        tris = np.vstack((tris,faces.reshape(-1,3)[:,::-1]))
        vertices = np.vstack((vertices,extra.reshape(-1,3)))
    coords = ((vertices+origin)*step).astype("f")
    # Use the same diagonal as the signed-volume fit, including on
    # non-planar quads. Both hosts receive this exact winding.
    faces = np.vstack((tris[:, ::-1], quads[:, [0, 2, 1]], quads[:, [0, 3, 2]])).astype("<i4", copy=False)
    return coords, faces


def subtract(lo, hi, a, b):
    """Cut a bounding box out of another, yielding disjoint slabs."""
    if any(x>=v or y<=u for x,y,u,v in zip(lo,hi,a,b)):
        yield lo,hi
        return
    lo,hi = lo.copy(),hi.copy()
    for axis in range(3):
        if lo[axis]<a[axis]:
            end = hi.copy()
            end[axis] = a[axis]
            yield lo.copy(),end
            lo[axis] = a[axis]
        if hi[axis]>b[axis]:
            start = lo.copy()
            start[axis] = b[axis]
            yield start,hi.copy()
            hi[axis] = b[axis]


def _source_tree(columns):
    """Store each clipped column once, regardless of its direction or length."""
    lower = [min(a[i] for a,b,_ in columns) for i in range(3)]
    upper = [max(b[i] for a,b,_ in columns) for i in range(3)]
    if len(columns) <= 8:
        return lower, upper, columns, ()
    # Partition by centre spread so long, parallel columns stay together.
    def spread(i):
        centres = [a[i]+b[i] for a,b,_ in columns]
        return max(centres)-min(centres)
    axis = max(range(3), key=spread)
    columns.sort(key=lambda pair: pair[0][axis]+pair[1][axis])
    mid = len(columns)//2
    return lower, upper, (), (_source_tree(columns[:mid]), _source_tree(columns[mid:]))


def _source_hits(tree, a, b):
    lo, hi, columns, children = tree
    if any(x>=v or y<=u for x,y,u,v in zip(lo,hi,a,b)):
        return
    yield from columns
    for child in children:
        yield from _source_hits(child, a, b)


def source_union(flows, bounds):
    """Clip before sampling. Continuous emitters own shared space at startup."""
    lo,hi = bounds
    active = [f for f in flows if f["use_inflow"]]
    active.sort(key=lambda f:f["flow_behavior"]!="INFLOW")
    last = max((i for i,f in enumerate(active) if f["flow_behavior"]!="OUTFLOW"), default=-1)
    used = []
    for i,flow in enumerate(active):
        # Columns from one closed mesh are disjoint by construction.
        pending = []
        for box in flow["boxes"]:
            a = [max(l,c-w/2) for l,c,w in zip(lo,box["center"],box["size"])]
            b = [min(r,c+w/2) for r,c,w in zip(hi,box["center"],box["size"])]
            if any(l>=r for l,r in zip(a,b)):
                continue
            fragments = [(a,b)]
            if box["behavior"]!="OUTFLOW":
                if i<last:
                    pending.append((a,b,len(pending)))
                for tree in used:
                    for u,v,_ in sorted(_source_hits(tree,a,b), key=lambda hit: hit[2]):
                        fragments = [f for l,r in fragments for f in subtract(l,r,u,v)]
                        if not fragments:
                            break
                    if not fragments:
                        break
            for start,end in fragments:
                # The engine subtracts shared faces after clipping. A
                # fragment can own exposed area on more than one axis.
                yield dict(box,center=[(l+r)/2 for l,r in zip(start,end)],
                           size=[r-l for l,r in zip(start,end)])
        if pending:
            used.append(_source_tree(pending))
