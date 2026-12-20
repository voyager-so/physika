# SPDX-License-Identifier: GPL-3.0-or-later
"""Quadrature for liquid study sources."""


MARKER_LIMIT = 4096*512


def lattice(center, radius, voxel, velocity, interval=None):
    """Cell-centred quadrature. Inlet flux is area times normal speed."""
    import numpy as np
    size = 2*np.asarray(radius, dtype=float)
    if interval is not None:
        moving = np.flatnonzero(velocity)
        if len(moving) != 1:
            raise ValueError("Choose one nonzero axis for inlet velocity.")
        axis = moving[0]
        size[axis] = abs(velocity[axis])*interval
    counts = np.maximum(1, np.rint(2*size/voxel))
    if not np.isfinite(size).all() or min(size)<=0 or counts.prod()>MARKER_LIMIT:
        raise ValueError("Invalid source or too many liquid markers.")
    return size, counts.astype(int)


def seed(center, radius, voxel, velocity, interval=None):
    import numpy as np
    size, counts = lattice(center, radius, voxel, velocity, interval)
    axes = [p+d*((np.arange(n)+.5)/n-.5) for p,d,n in zip(center,size,counts)]
    points = np.zeros((counts.prod(),8),dtype="<f4")
    points[:,:3] = np.array(np.meshgrid(*axes,indexing="ij")).reshape(3,-1).T
    points[:,3] = np.prod(size/(voxel/2))/len(points)
    points[:,4:7] = velocity
    if interval is not None:
        points[:,7] = interval/counts[np.flatnonzero(velocity)[0]]
    return points
