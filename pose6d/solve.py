"""Pose and covariance of one object from network correspondences and, if there are any, depth points."""
import time
from dataclasses import dataclass

import numpy as np

from . import calib, camera, pnp
from .depthfit import SurfaceIndex, align_along_rays, depth_terms
from .estimate import Estimate

THRESH_PX = 4.0
MAX_COND = 1e12
MIN_DEPTH = 20
MAX_RAY_OFFSET = 0.15
REACH = 15.0
APPARENT_SIZE = 0.03


@dataclass
class Correspondences:
    uv: np.ndarray  # (N, 2) image pixels
    xyz: np.ndarray  # (N, 3) object coordinates, mm
    sigma: np.ndarray  # (N,) mm
    zoom: float = 1.0  # crop side / 192
    cell: np.ndarray = None  # (N, 2) cells of the 48 x 48 network output, integers


def depth_points_from(depth_mm, K, mask_or_box, stride=1):
    """Camera-frame points (M, 3) of the depth readings inside a mask (H, W) or a box (x, y, w, h)."""
    region = np.asarray(mask_or_box)
    if region.ndim == 2:
        x0, y0, part = 0, 0, np.where(region, depth_mm, 0)
    else:
        x, y, w, h = region
        x0, y0 = max(int(np.ceil(x)), 0), max(int(np.ceil(y)), 0)
        part = depth_mm[y0:max(int(np.floor(y + h)), 0), x0:max(int(np.floor(x + w)), 0)]
    part = part[::stride, ::stride]
    v, u = np.nonzero(part > 0)
    return camera.backproject(K, np.stack([x0 + stride * u, y0 + stride * v], 1), part[v, u])


def _wrong_size(T):
    """Displacement (6,) of an object whose apparent size is off by one standard deviation."""
    return np.r_[APPARENT_SIZE * T[:3, :3].T @ T[:3, 3], 0, 0, 0]


def _add_depth(rows, xyz, share, points, surface, T, huber, neff):
    """Joint fit of reprojection rows, weighted by share, and depth points from the RGB pose T.

    Errors of depth points are common to many of them, all together count for neff. The size that the rows see is left open.
    Returns T, the Lambda of the depth points and their residuals in mm; None if the points do not meet the surface.
    """
    few = points[::max(1, len(points) // 200)]
    # RGB is off by centimetres along the ray, far more than the matching to the nearest surface can bridge
    rgb_z, T = T[2, 3], align_along_rays(surface, few, T)
    if abs(T[2, 3] / rgb_z - 1) > MAX_RAY_OFFSET:
        return None
    for p, reach, steps in ((few, 2 * REACH, 3), (points, REACH, 10)):
        seen, w = surface.facing(T), min(1.0, neff / len(p))

        def terms(M):
            cost, g, L, _ = pnp.normal_equations(rows(M), xyz, huber)
            h = _wrong_size(M)
            u, pull = share * L @ h, share * g @ h
            k = 1 / (1 + u @ h)
            Ld, gd, d, s, _ = depth_terms(seen, p, M, max_dist=reach, huber=huber)
            # an unmatched point costs as much as one at the limit, otherwise losing points would pay
            d = np.where(np.isnan(d), reach, np.abs(d))
            L = share * L - k * np.outer(u, u) + w * Ld
            return share * cost - 0.5 * k * pull ** 2 + w * pnp.huber_cost(d / s, huber).sum(), share * g - k * pull * u + w * gd, L, L

        T, _ = pnp.gauss_newton(terms, T, steps, 0.03)
    Ld, _, d, _, _ = depth_terms(seen, points, T, max_dist=REACH, huber=huber)
    d = d[np.isfinite(d)]
    return (T, w * Ld, d) if len(d) >= max(MIN_DEPTH, len(points) // 4) else None


def solve(corr, K, model, depth_points=None, scale=None, depth_scale_sigma=0.0, surface=None, sigma_px=0.5, huber=2.0, eiv=1.0,
          ell=0.0, depth_neff=4.0, depth_offset_mm=3.0):
    """Pose of one object with its covariance. What can go wrong with the data comes back as ok=False and a reason.

    ell is the length in cells over which the errors of the coordinates are correlated; it needs corr.cell.
    Fewer than 20 depth points are as good as none; more than that have to lie on the object. However many there are, they count as
    depth_neff independent ones, and the sensor may be off by depth_offset_mm along the ray (standard deviation).
    """
    clock = [time.perf_counter()]
    uv, xyz = np.asarray(corr.uv, float).reshape(-1, 2), np.asarray(corr.xyz, float).reshape(-1, 3)
    sigma = np.asarray(corr.sigma, float).ravel()
    good = np.isfinite(uv).all(1) & np.isfinite(xyz).all(1) & np.isfinite(sigma) & (sigma > 0)
    uv, xyz, sigma = uv[good], xyz[good], sigma[good]
    cell = None if corr.cell is None else np.asarray(corr.cell, int).reshape(-1, 2)[good]
    info = {"mode": "rgb", "n_corr": len(uv), "n_inliers": 0, "rms_px": np.nan, "n_depth": 0, "rms_depth_mm": np.nan,
            "cov_raw": np.full((6, 6), np.nan), "calibrated": False, "time_s": {}}

    def lap(stage):
        clock.append(time.perf_counter())
        info["time_s"][stage] = clock[-1] - clock[-2]

    def failed(reason):
        nothing = np.full((6, 6), np.nan)
        return Estimate(model.obj_id, nothing[:4, :4].copy(), nothing, False, reason, 0.0, info, nothing.copy())

    if len(uv) == 0:
        return failed("no correspondences")
    # the most precise quarter by its own account: more of them agree, so RANSAC stops early
    best = np.argsort(sigma)[:max(200, len(uv) // 4)]
    start = pnp.ransac(uv[best], xyz[best], K, corr.zoom, THRESH_PX)
    lap("ransac")
    if start is None:
        return failed("RANSAC found no pose")
    T, L, fit = pnp.refine(uv, xyz, sigma, K, start[0], corr.zoom, sigma_px, huber, eiv=eiv)
    lap("refine")

    if not (np.isfinite(T).all() and np.isfinite(L).all() and np.linalg.cond(L) < MAX_COND):
        return failed("ill-conditioned information matrix")
    k, rows, share, L_depth = fit["kept"], fit["rows"], 1.0, 0.0
    cell = None if cell is None else cell[k]
    if depth_points is not None and len(depth_points) >= MIN_DEPTH:
        # correlated residuals count for fewer than there are, or they would drown the depth
        G = pnp.information(rows, huber, cell, ell)[1]
        weight = 6 / np.trace(np.linalg.solve(L, G))
        joint = _add_depth(lambda M: pnp.whitened_rows(uv[k], xyz[k], sigma[k], K, M, sigma_px * corr.zoom, eiv), xyz[k], weight,
                           np.asarray(depth_points, float), surface or SurfaceIndex(model), T, huber, depth_neff)
        lap("depth")
        if joint is None:
            return failed("depth does not fit")
        T, L_depth, d = joint
        rows, share = pnp.whitened_rows(uv[k], xyz[k], sigma[k], K, T, sigma_px * corr.zoom, eiv), weight
        info.update(mode="rgbd", n_depth=len(d), rms_depth_mm=float(np.sqrt(np.mean(d * d))))

    p = xyz @ T[:3, :3].T + T[:3, 3]
    miss = np.linalg.norm(camera.project(K, p) - uv, axis=1)
    inliers = (miss < THRESH_PX * corr.zoom) & (p[:, 2] > 0)
    info["n_inliers"] = int(inliers.sum())
    if info["n_inliers"] < pnp.MIN_INLIERS:
        return failed("fewer than 12 inliers")
    info["rms_px"] = float(np.sqrt(np.mean(miss[inliers] ** 2)))

    cov = pnp.covariance(rows, xyz[k], huber, cell, ell, share, L_depth, _wrong_size(T) if info["mode"] == "rgbd" else None)
    info["cov_raw"] = cov_raw = 0.5 * (cov + cov.T)
    info["calibrated"] = scale is not None and (model.obj_id, info["mode"]) in scale.scales
    cov_meas = scale.apply(cov_raw, T, model.obj_id, info["mode"]) if info["calibrated"] else cov_raw
    # as a share of the distance: what apparent size leaves open, or the offset of the depth sensor
    s_beta = depth_scale_sigma if info["mode"] == "rgb" else depth_offset_mm / float(np.linalg.norm(T[:3, 3]))
    lap("covariance")
    return Estimate(model.obj_id, T, calib.with_depth_scale(cov_meas, T, s_beta), True, "", info["n_inliers"] / len(uv), info,
                    cov_meas, s_beta)
