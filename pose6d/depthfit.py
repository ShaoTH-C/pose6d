"""Point-to-plane terms between depth points and the surface of an object model."""
from copy import copy

import numpy as np
from scipy.spatial import cKDTree

from .pnp import huber_weights


class SurfaceIndex:
    """k-d tree over area-weighted samples of a model's faces, with outward unit normals."""

    def __init__(self, model, n=20000, seed=0):
        a, b, c = np.asarray(model.points, float)[np.asarray(model.faces).T]
        normal = np.cross(b - a, c - a)
        # winding is not reliable in scanned meshes: the vertex normals decide per face, the enclosed volume for all
        flip = (normal * np.asarray(model.normals, float)[model.faces].sum(1)).sum(1) < 0
        normal[flip] *= -1
        if (normal * (a - model.center)).sum() < 0:
            normal *= -1
        area = np.linalg.norm(normal, axis=1)
        rng = np.random.default_rng(seed)
        face = rng.choice(len(area), n, p=area / area.sum())
        u, v = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
        self.points = (1 - u) * a[face] + u * (1 - v) * b[face] + u * v * c[face]
        self.normals = normal[face] / area[face, None]
        self.tree = cKDTree(self.points)

    def facing(self, T):
        """The index without the faces that look away from the camera at pose T."""
        eye = -T[:3, :3].T @ T[:3, 3]
        keep = ((self.points - eye) * self.normals).sum(1) < 0
        part = copy(self)
        part.points, part.normals = self.points[keep], self.normals[keep]
        part.tree = cKDTree(part.points, balanced_tree=False)
        return part


def depth_noise(z, tilt=1.0, a=1.5e-6, s_m=2.0):
    """Standard deviation in mm of a point-to-plane residual at depth z in mm.

    a z^2 is the noise of the sensor in z, tilt how much of it is along the normal, s_m what model and registration add.
    """
    return np.sqrt((a * z * z * tilt) ** 2 + s_m * s_m)


def align_along_rays(index, points_cam, T, passes=2):
    """T moved towards or away from the camera until the depth points, in the median, lie on the surface seen along their rays."""
    T = np.array(T, float)
    for _ in range(passes):
        R = T[:3, :3]
        p = index.points[::8] @ R.T + T[:3, 3]
        p = p[(p * (index.normals[::8] @ R.T)).sum(1) < 0]
        _, near = cKDTree(p[:, :2] / p[:, 2:]).query(points_cam[:, :2] / points_cam[:, 2:])
        T[:3, 3] *= np.median(points_cam[:, 2] / p[near, 2])
    return T


def point_to_plane(points_cam, T, y, n):
    """Distance n (T^-1 p - y) of fixed matches (M,) and its Jacobian for T exp(xi) (M, 6)."""
    g = (points_cam - T[:3, 3]) @ T[:3, :3]
    return ((g - y) * n).sum(1), np.concatenate([-n, np.cross(n, g)], 1)


def depth_terms(index, points_cam, T, a=1.5e-6, s_m=2.0, max_dist=15.0, huber=2.0):
    """Lambda (6, 6), gradient (6,), residuals in mm (M,), their standard deviations (M,) and Huber weights (M,).

    Points farther than max_dist from the surface have residual NaN, the smallest standard deviation there is and weight 0.
    """
    dist, near = index.tree.query((points_cam - T[:3, 3]) @ T[:3, :3], distance_upper_bound=max_dist)
    hit = np.isfinite(dist)
    near = near[hit]
    d, J = point_to_plane(points_cam[hit], T, index.points[near], index.normals[near])
    z = points_cam[hit, 2]
    s = depth_noise(z, ((points_cam[hit] @ T[:3, :3]) * index.normals[near]).sum(1) / z, a, s_m)
    w = huber_weights(np.abs(d) / s, huber)
    Jw = J * (w / (s * s))[:, None]
    residuals, spread, weights = np.full(len(hit), np.nan), np.full(len(hit), float(s_m)), np.zeros(len(hit))
    residuals[hit], spread[hit], weights[hit] = d, s, w
    return Jw.T @ J, Jw.T @ d, residuals, spread, weights
