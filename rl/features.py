"""ROS-independent scan and map features. Length units are metres."""
import math
import numpy as np


def yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


def scan_features(ranges, range_min, range_max, sectors=36):
    a = np.asarray(ranges, dtype=np.float32)
    if a.size < sectors:
        raise ValueError('Scan must contain at least 36 rays')
    # +inf represents no return; NaN, -inf, and below-min readings fail closed.
    a = np.where(np.isposinf(a), range_max, a)
    a = np.where(np.isfinite(a) & (a >= range_min), a, 0.)
    a = np.clip(a, 0, range_max)
    return np.asarray([chunk.min()/range_max for chunk in np.array_split(a, sectors)],
                      dtype=np.float32), float(a.min())


def known_keys(grid):
    """Track map cells by coordinates rather than changing array indices.

    This is an approximate explored-area proxy; SLAM corrections can shift cells.
    """
    a = np.asarray(grid.data).reshape(grid.info.height, grid.info.width)
    rows, cols = np.where(a >= 0)
    r = grid.info.resolution
    theta = yaw(grid.info.origin.orientation)
    x, y = (cols+.5)*r, (rows+.5)*r
    wx = grid.info.origin.position.x + math.cos(theta)*x - math.sin(theta)*y
    wy = grid.info.origin.position.y + math.sin(theta)*x + math.cos(theta)*y
    return set(zip(np.floor(wx/r + 1e-5).astype(int), np.floor(wy/r + 1e-5).astype(int)))


def local_patch(grid, x, y, heading, size=11, spacing=.25):
    """Robot-centred occupancy view: unknown=0, free=-1, occupied=+1."""
    axis = (np.arange(size) - size//2)*spacing
    forward, left = np.meshgrid(axis, axis)
    wx = x + np.cos(heading)*forward - np.sin(heading)*left
    wy = y + np.sin(heading)*forward + np.cos(heading)*left
    ox, oy = grid.info.origin.position.x, grid.info.origin.position.y
    t = yaw(grid.info.origin.orientation)
    gx = np.floor((np.cos(t)*(wx-ox) + np.sin(t)*(wy-oy))/grid.info.resolution).astype(int)
    gy = np.floor((-np.sin(t)*(wx-ox) + np.cos(t)*(wy-oy))/grid.info.resolution).astype(int)
    valid = (gx >= 0) & (gx < grid.info.width) & (gy >= 0) & (gy < grid.info.height)
    out = np.zeros((size, size), dtype=np.float32)
    a = np.asarray(grid.data).reshape(grid.info.height, grid.info.width)
    values = a[gy[valid], gx[valid]]
    out[valid] = np.where(values < 0, 0., np.where(values < 50, -1., 1.))
    return out.ravel()
