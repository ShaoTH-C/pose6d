"""Pose errors as BOP defines them. Poses are (4, 4) object to camera, points (N, 3) in mm, symmetries (S, 4, 4)."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _apply(T, points):
    return points @ np.swapaxes(T[..., :3, :3], -1, -2) + T[..., None, :3, 3]


def _pixels(T, K, points):
    p = _apply(T, points) @ K.T
    return p[..., :2] / p[..., 2:]


def mssd(T_est, T_gt, points, syms):
    """Largest distance of a model point from where it should be, smallest over the symmetries, mm."""
    return np.linalg.norm(_apply(T_est, points) - _apply(T_gt @ syms, points), axis=-1).max(-1).min()


def mspd(T_est, T_gt, K, points, syms):
    """The same in the image, pixels."""
    return np.linalg.norm(_pixels(T_est, K, points) - _pixels(T_gt @ syms, K, points), axis=-1).max(-1).min()


def add(T_est, T_gt, points):
    """Mean distance of the model points, mm."""
    return np.linalg.norm(_apply(T_est, points) - _apply(T_gt, points), axis=-1).mean()


def adds(T_est, T_gt, points):
    """Mean distance to the nearest point of the estimated model, mm."""
    return cKDTree(_apply(T_est, points)).query(_apply(T_gt, points))[0].mean()


def tangent_error(T_gt, T_est, syms):
    """Log((T_gt S)^-1 T_est) as (translation mm, rotation rad), smallest over the symmetries S with 1 rad counted as 50 mm."""
    E = np.linalg.inv(T_gt @ syms) @ T_est
    phi, t = Rotation.from_matrix(E[:, :3, :3]).as_rotvec(), E[:, :3, 3]
    angle = np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-4)
    turned = np.cross(phi, t)
    rho = t - turned / 2 + (1 - angle / 2 / np.tan(angle / 2)) / angle**2 * np.cross(phi, turned)
    k = ((rho**2).sum(1) + 50**2 * (phi**2).sum(1)).argmin()
    return np.concatenate([rho[k], phi[k]])


def recall(errors, thresholds):
    """Share of errors below each threshold; a target without an estimate counts as inf."""
    return (np.asarray(errors)[:, None] < np.asarray(thresholds)).mean(0)
