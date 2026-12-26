"""Pinhole camera (OpenCV frame, pixel centres at integers) and the crop used by the network."""
import numpy as np


def project(K, p, jac=False):
    """(..., 3) camera points -> (..., 2) pixels; with jac also d uv / d p, (..., 2, 3)."""
    p = np.asarray(p, float)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    uv = np.stack([fx * x / z + cx, fy * y / z + cy], -1)
    if not jac:
        return uv
    J = np.zeros(p.shape[:-1] + (2, 3))
    J[..., 0, 0] = fx / z
    J[..., 0, 2] = -fx * x / (z * z)
    J[..., 1, 1] = fy / z
    J[..., 1, 2] = -fy * y / (z * z)
    return uv, J


def backproject(K, uv, z):
    uv = np.asarray(uv, float)
    z = np.asarray(z, float)
    x = (uv[..., 0] - K[0, 2]) / K[0, 0] * z
    y = (uv[..., 1] - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], -1)


def crop_box(box, pad=1.5):
    """(x, y, w, h) -> (cx, cy, side) of the square crop."""
    x, y, w, h = box
    return x + 0.5 * (w - 1), y + 0.5 * (h - 1), pad * max(w, h)


def crop_matrix(cx, cy, side, out=192):
    """Affine image -> crop, usable with cv2.warpAffine."""
    s = out / side
    c = 0.5 * (out - 1)
    return np.array([[s, 0.0, c - s * cx], [0.0, s, c - s * cy]])


def view_basis(t):
    """Rows: two lateral axes and the unit ray to a point at camera-frame position t."""
    t = np.asarray(t, float)
    ray = t / np.linalg.norm(t, axis=-1, keepdims=True)
    e1 = np.stack([ray[..., 2], np.zeros_like(ray[..., 0]), -ray[..., 0]], -1)
    n = np.linalg.norm(e1, axis=-1, keepdims=True)
    e1 = np.where(n < 1e-9, np.array([1.0, 0.0, 0.0]), e1 / np.where(n < 1e-9, 1.0, n))
    e2 = np.cross(ray, e1)
    return np.stack([e1, e2, ray], -2)
