"""Checks of a stated covariance against errors, and the tables that make a covariance pass them."""
import json
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2, norm

from . import camera

_MAD = 1.4826


def nees(err, cov):
    """Squared Mahalanobis distance e^T cov^-1 e over leading axes."""
    err = np.asarray(err, float)
    return np.einsum("...i,...i->...", err, np.linalg.solve(cov, err[..., None])[..., 0])


def wilson(k, n, conf=0.95):
    if n == 0:
        return 0.0, 1.0
    z = norm.ppf(0.5 + conf / 2)
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(mid - half), float(mid + half)


def coverage(d2, dof, levels=(0.5, 0.9, 0.99)):
    """Per level: share of d2 inside the chi-square bound, its Wilson 95 % interval, n. Non-finite d2 count as outside."""
    d2 = np.asarray(d2, float).ravel()
    out = {}
    for p in levels:
        k = int(np.sum(d2 <= chi2.ppf(p, dof)))
        lo, hi = wilson(k, d2.size)
        out[p] = {"share": k / max(d2.size, 1), "lo": lo, "hi": hi, "n": int(d2.size)}
    return out


def reliability(d2, dof, n=20):
    """Stated levels and the observed share inside each."""
    d2 = np.asarray(d2, float).ravel()
    levels = np.arange(1, n + 1) / (n + 1)
    p = chi2.cdf(d2[np.isfinite(d2)], dof)
    return levels, (p[None, :] <= levels[:, None]).sum(1) / max(d2.size, 1)


def view_frame(T_co):
    """(..., 3, 3) taking an object-frame translation perturbation to (lateral, lateral, along the ray)."""
    T_co = np.asarray(T_co, float)
    return camera.view_basis(T_co[..., :3, 3]) @ T_co[..., :3, :3]


def _view_errors(errors, T_co):
    errors = np.asarray(errors, float)
    a = (view_frame(T_co) @ errors[..., :3, None])[..., 0]
    return a, errors[..., 3:], np.linalg.norm(np.asarray(T_co)[..., :3, 3], axis=-1)


@dataclass
class EmpiricalTable:
    """Per object: sigma lateral (mm), sigma along the ray (fraction of the distance), sigma rotation (rad)."""
    sigma: dict = field(default_factory=dict)

    def cov(self, obj_id, T_co):
        lat, frac, rot = self.sigma[int(obj_id)]
        B = view_frame(T_co)
        d = np.linalg.norm(T_co[:3, 3])
        C = np.zeros((6, 6))
        C[:3, :3] = B.T @ np.diag([lat ** 2, lat ** 2, (frac * d) ** 2]) @ B
        C[3:, 3:] = np.eye(3) * rot ** 2
        return C

    def to_json(self):
        return json.dumps({"kind": "empirical", "sigma": {str(k): list(v) for k, v in self.sigma.items()}})

    @classmethod
    def from_json(cls, s):
        return cls({int(k): tuple(v) for k, v in json.loads(s)["sigma"].items()})


def fit_empirical(errors, T_co, obj_ids, center=False):
    """Robust spreads of tangent errors (N, 6) per object; center removes the per-object median first."""
    a, phi, dist = _view_errors(errors, T_co)
    ray = a[:, 2] / dist
    obj_ids = np.asarray(obj_ids)
    table = EmpiricalTable()
    for o in np.unique(obj_ids):
        m = obj_ids == o
        lat, r, p = a[m, :2], ray[m], phi[m]
        if center:
            lat, r, p = lat - np.median(lat, 0), r - np.median(r), p - np.median(p, 0)
        table.sigma[int(o)] = tuple(float(_MAD * np.median(np.abs(x))) for x in (lat, r, p))
    return table


@dataclass
class ScaleTable:
    """(obj_id, mode) -> (s_lat, s_ray, s_rot), factors on the standard deviations of a raw covariance."""
    scales: dict = field(default_factory=dict)

    def get(self, obj_id, mode="rgb"):
        return self.scales[(int(obj_id), mode)]

    def apply(self, cov_raw, T_co, obj_id, mode="rgb"):
        return apply_scales(cov_raw, T_co, self.get(obj_id, mode))

    def to_json(self):
        return json.dumps({"kind": "scale", "scales": {f"{o}:{m}": list(v) for (o, m), v in self.scales.items()}})

    @classmethod
    def from_json(cls, s):
        out = cls()
        for k, v in json.loads(s)["scales"].items():
            o, m = k.split(":", 1)
            out.scales[(int(o), m)] = tuple(v)
        return out


def _group_d2(errors, covs, T_co):
    B = view_frame(T_co)
    a = (B @ errors[..., :3, None])[..., 0]
    Ct = B @ covs[..., :3, :3] @ np.swapaxes(B, -1, -2)
    return (nees(a[..., :2], Ct[..., :2, :2]), a[..., 2] ** 2 / Ct[..., 2, 2],
            nees(errors[..., 3:], covs[..., 3:, 3:]))


def fit_scales(errors, covs, T_co, obj_ids, mode="rgb", table=None):
    """Per object: the three factors that bring the median group Mahalanobis distance to the chi-square median."""
    errors, covs, T_co = np.asarray(errors, float), np.asarray(covs, float), np.asarray(T_co, float)
    obj_ids = np.asarray(obj_ids)
    table = table or ScaleTable()
    groups = _group_d2(errors, covs, T_co)
    for o in np.unique(obj_ids):
        m = obj_ids == o
        table.scales[(int(o), mode)] = tuple(
            float(np.sqrt(np.median(d2[m]) / chi2.ppf(0.5, dof))) for d2, dof in zip(groups, (2, 1, 3)))
    return table


def apply_scales(cov_raw, T_co, scales):
    s_lat, s_ray, s_rot = scales
    B = view_frame(T_co)
    M = np.zeros((6, 6))
    M[:3, :3] = B.T @ np.diag([s_lat, s_lat, s_ray]) @ B
    M[3:, 3:] = np.eye(3) * s_rot
    return M @ cov_raw @ M.T


def with_depth_scale(cov_meas, T_co, s_beta):
    """Adds the depth-scale term s_beta^2 h h^T, h = R^T t, to a measurement covariance."""
    h = T_co[:3, :3].T @ T_co[:3, 3]
    cov = np.array(cov_meas, float)
    cov[:3, :3] += s_beta ** 2 * np.outer(h, h)
    return cov


def sqrtm(S):
    """Symmetric square root, batched."""
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(np.clip(w, 0.0, None))[..., None, :]) @ np.swapaxes(V, -1, -2)


def fit_correlation(errors, covs, rays, groups, theta0_grid=None, max_d2=None):
    """(r0, theta0) of Cov(xi_j, xi_k) = r0 exp(-theta_jk / theta0) L_j L_k^T from all pairs inside each group.

    errors (N, 6), covs (N, 6, 6), rays (N, 3) viewing directions in the object frame, groups (N,) labels:
    only measurements of the same group (same object instance, static) are paired.
    max_d2 drops measurements whose own Mahalanobis distance is above it (gross failures).
    """
    errors, covs, rays = np.asarray(errors, float), np.asarray(covs, float), np.asarray(rays, float)
    groups = np.asarray(groups)
    w = np.linalg.solve(sqrtm(covs), errors[..., None])[..., 0]
    u = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    if max_d2 is not None:
        keep = (w * w).sum(1) <= max_d2
        w, u, groups = w[keep], u[keep], groups[keep]
    theta, prod = [], []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        j, k = np.triu_indices(len(idx), 1)
        j, k = idx[j], idx[k]
        theta.append(np.arccos(np.clip((u[j] * u[k]).sum(1), -1, 1)))
        prod.append((w[j] * w[k]).sum(1))
    if not theta or sum(map(len, theta)) == 0:
        return 0.0, 0.35
    theta, prod = np.concatenate(theta), np.concatenate(prod)
    # normalised by the observed whitened power, so a wrong overall scale of covs does not leak into r0
    prod = prod / (w * w).sum(1).mean()
    if theta0_grid is None:
        theta0_grid = np.geomspace(0.02, 20.0, 240)
    best = (np.inf, 0.0, 0.35)
    for t0 in theta0_grid:
        f = np.exp(-theta / t0)
        r = float(np.clip((prod * f).sum() / (f * f).sum(), 0.0, 0.99))
        sse = float(((prod - r * f) ** 2).sum())
        if sse < best[0]:
            best = (sse, r, float(t0))
    return best[1], best[2]


def fit_depth_scale_sigma(errors, T_co, obj_ids):
    """s_beta: robust spread over objects of the per-object median relative depth error."""
    a, _, dist = _view_errors(errors, T_co)
    obj_ids = np.asarray(obj_ids)
    b = np.array([np.median((a[:, 2] / dist)[obj_ids == o]) for o in np.unique(obj_ids)])
    return float(_MAD * np.median(np.abs(b)))


def fit_floor(errors, covs, iterations=60):
    """Diagonal (6, 6) covariance of an error that the predicted covariances do not contain.

    errors (P, 6): one fused error per group that shares the systematic part (an object in one rest period),
    covs (P, 6, 6): what the fusion predicted for each. Per component the floor f solves
    median(e^2 / (cov + f)) = chi-square median, so a few gross groups do not set it; 0 where cov already explains e.
    """
    errors, covs = np.asarray(errors, float), np.asarray(covs, float)
    target = chi2.ppf(0.5, 1)
    floor = np.zeros(6)
    for i in range(6):
        e2, c = errors[:, i] ** 2, covs[:, i, i]
        if np.median(e2 / c) <= target:
            continue
        lo, hi = 0.0, float(e2.max() / target)
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if np.median(e2 / (c + mid)) > target else (lo, mid)
        floor[i] = 0.5 * (lo + hi)
    return np.diag(floor)


def fit_visibility(d2, visib, edges=(0.5, 0.8), dof=6):
    """Variance factor per bin of the visible fraction: median d2 of the bin over the chi-square median."""
    d2, bins = np.asarray(d2, float), np.digitize(visib, edges)
    return [float(np.median(d2[bins == b]) / chi2.ppf(0.5, dof)) if (bins == b).any() else 1.0 for b in range(len(edges) + 1)]


def visibility_factor(visib, factors, edges=(0.5, 0.8)):
    return np.asarray(factors, float)[np.digitize(visib, edges)]


def conformal_factor(d2, dof, level=0.9):
    """gamma such that cov * gamma holds the chi-square bound at this level on the rows it is fitted on.

    On new rows the level is guaranteed only if they are exchangeable with those rows and nothing else in cov was fitted on them;
    a factor fitted on the rows that also fitted the noise table is a scale factor, not split conformal.
    """
    d2 = np.sort(np.asarray(d2, float)[np.isfinite(d2)])
    if d2.size == 0:
        return 1.0
    k = min(int(np.ceil((d2.size + 1) * level)), d2.size) - 1
    return float(d2[k] / chi2.ppf(level, dof))
