"""Pose from 2D-3D correspondences with noise on the 3D side, and the covariance of that pose."""
from functools import lru_cache

import cv2
import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.linalg import eigh

from . import camera, se3

MIN_INLIERS = 12
GATE = 4.0
GRID = 48  # cells per side of the network output
_CHI2_MEDIAN = 2 * np.log(2)


def _columns(f, ray, z, R):
    """d pi / d rho for points of depth z seen at ray (2, N) = f (x, y) / z: three arrays (2, N)."""
    return [(f[:, None] * R[:2, k, None] - ray * R[2, k]) / z for k in range(3)]


def _stack(r, a, b, c, xyz):
    """[r | J] as (N, 2, 7), J for T exp(xi), from the residual and d pi / d rho."""
    x, y, z = xyz.T
    return np.stack([r, a, b, c, y * c - z * b, z * a - x * c, x * b - y * a]).T


def reprojection(uv, xyz, K, T):
    """Residual pi(K, T x) - u (N, 2) and its Jacobian for T exp(xi) (N, 2, 6)."""
    p = xyz @ T[:3, :3].T + T[:3, 3]
    est = camera.project(K, p)
    rows = _stack((est - uv).T, *_columns(K.diagonal()[:2], (est - K[:2, 2]).T, p[:, 2], T[:3, :3]), xyz)
    return rows[..., 0], rows[..., 1:]


def whitened_rows(uv, xyz, sigma, K, T, px, eiv=1.0):
    """[r | J] scaled to unit noise, (N, 2, 7), for C_i = sigma_i^2 P_i P_i^T + px^2 I.

    P and J belong to the true point, not to the noisy one: taken at T x they are correlated with the noise of x and the
    depth comes out too large by about 2 sigma^2 / radius^2. eiv = 1 takes them at the pixel that the noise model puts the true
    point in, for coordinates that are truth plus noise. eiv = 0 takes them at T x, which is right for coordinates whose error
    does not depend on their own value (a regression to the mean).
    """
    R, f = T[:3, :3], K.diagonal()[:2]
    seen = (uv - K[:2, 2]).T
    x, y, z = R @ xyz.T + T[:3, 3:]
    r = f[:, None] * np.stack([x, y]) / z - seen
    s2, px2 = (sigma / z) ** 2, px * px
    a, c = s2 * ((f * f)[:, None] + seen * seen) + px2
    b = s2 * seen[0] * seen[1]
    det = a * c - b * b
    ray = seen + (1 - eiv) * r
    if eiv:
        ray += eiv * px2 / det * np.stack([c * r[0] - b * r[1], a * r[1] - b * r[0]])
    first, slope, second = 1 / np.sqrt(a), b / a, np.sqrt(a / det)

    def whiten(v):
        return np.stack([v[0] * first, (v[1] - slope * v[0]) * second])

    return _stack(whiten(r), *map(whiten, _columns(f, ray, z, R)), xyz)


def huber_weights(norm, k):
    return k / np.maximum(norm, k)


def huber_cost(norm, k):
    w = huber_weights(norm, k)
    return norm * norm * w * (1 - w / 2)


def _turning(rows, w, xyz):
    """Residuals times the second derivative of the rotation, (3, 3).

    The scatter of the coordinates counts as lever arm in J^T J, though turning a scatter teaches nothing; this takes it out.
    """
    M = (w * (rows.T[:1] * rows.T[1:4]).sum(1)) @ xyz
    return 0.5 * (M + M.T) - np.trace(M) * np.eye(3)


def normal_equations(rows, xyz, huber):
    """Robust cost, gradient, information matrix and curvature of whitened rows (N, 2, 7)."""
    norm = np.sqrt((rows[..., 0] ** 2).sum(1))
    w = huber_weights(norm, huber)
    A = (rows.T * np.sqrt(w)).reshape(7, -1)
    N = A @ A.T
    # past the threshold the Huber cost is linear in the length of the residual
    far = norm > huber
    along = (rows[far, :, :1] * rows[far, :, 1:]).sum(1) / norm[far, None]
    H = N[1:, 1:] - (along * w[far, None]).T @ along
    H[3:, 3:] += _turning(rows, w, xyz)
    return huber_cost(norm, huber).sum(), N[1:, 0], N[1:, 1:], H


def gauss_newton(terms, T, max_iter=10, tol=0.01, start=None):
    """Levenberg-damped descent over T exp(xi) until a step is below tol standard deviations: T, steps.

    terms(T) gives cost, gradient, Lambda and curvature; start is its value at the first T if that is known.
    """
    cost, g, L, H = start or terms(T)
    damp = 1e-7
    for n in range(1, max_iter + 1):
        step = np.linalg.solve(H + np.diag(damp * np.diag(L) + 1e-12), -g)
        T_new = T @ se3.exp(step)
        if step @ L @ step < tol * tol:
            return T_new, n
        new = terms(T_new)
        # the noise model moves with T, so the root of the gradient is not exactly the lowest cost
        if new[0] <= 1.02 * cost + 1e-3:
            T, (cost, g, L, H), damp = T_new, new, 0.1 * damp
        else:
            damp = 10 * max(damp, 1e-4)
    return T, max_iter


def refine(uv, xyz, sigma, K, T0, zoom, sigma_px=0.5, huber=2.0, max_iter=10, eiv=1.0):
    """Robust weighted fit from T0: (T, Lambda, info), T exp(xi) being the perturbation that Lambda is about.

    Points beyond 4 robust standard deviations are cut, once at T0 and once at the first optimum; Huber weights act on the rest.
    info has the points kept, their rows at T for covariance(), the spread and the number of steps.
    """
    uv, xyz, sigma = (np.asarray(v, float) for v in (uv, xyz, sigma))
    px, T, n = sigma_px * zoom, np.asarray(T0, float), 0
    keep = np.ones(len(uv), bool)
    # reweighting is safe from a rough start, the true curvature is fast near the optimum
    for tol, newton in ((0.3, False), (0.01, True)):
        rows = whitened_rows(uv, xyz, sigma, K, T, px, eiv)
        d2 = (rows[..., 0] ** 2).sum(1)
        spread = max(1.0, np.median(d2[keep]) / _CHI2_MEDIAN)
        keep = d2 <= GATE ** 2 * spread
        u, x, s = uv[keep], xyz[keep], sigma[keep]

        def terms(M, rows=None):
            cost, g, L, H = normal_equations(whitened_rows(u, x, s, K, M, px, eiv) if rows is None else rows, x, huber)
            return cost, g, L, H if newton else L

        T, k = gauss_newton(terms, T, max_iter, tol, terms(T, rows[keep]))
        n += k
    rows = whitened_rows(u, x, s, K, T, px, eiv)
    return T, information(rows, huber)[0], {"kept": keep, "rows": rows, "spread": float(np.sqrt(spread)), "iterations": n}


def _on_grid(values, cell):
    """Columns of values (N, C) summed into their cells, on a grid padded to twice its size: (C, 96, 96)."""
    at = cell[:, 0] * 2 * GRID + cell[:, 1]
    return np.stack([np.bincount(at, v, 4 * GRID * GRID) for v in values.T]).reshape(-1, 2 * GRID, 2 * GRID)


def _cell_distance():
    d = np.minimum(np.arange(2 * GRID), 2 * GRID - np.arange(2 * GRID))
    return np.hypot(d[:, None], d)


@lru_cache(maxsize=16)
def _kernel(ell):
    S = rfft2(np.exp(-_cell_distance() / ell)).real / (2 * GRID) ** 2
    S[:, 1:-1] *= 2  # the half spectrum stands for both halves
    return S.ravel()


def _pair_sum(A, cell, ell):
    """Sum over i, j of exp(-d_ij / ell) A_i^T A_j for A (N, 2, 6): exact, as a convolution over the grid."""
    F = rfft2(_on_grid(A.reshape(len(A), -1), cell)).reshape(2, 6, -1)
    return sum((f * _kernel(ell)) @ f.conj().T for f in F).real


def information(rows, huber=2.0, cell=None, ell=0.0):
    """Lambda of whitened rows and the covariance G of the gradient. They are equal for independent residuals; with the cells (N, 2)
    and a length ell > 0 the residuals correlate as exp(-distance / ell)."""
    if ell > 0 and cell is None:
        raise ValueError("a correlation length needs the cells of the correspondences")
    w = huber_weights(np.sqrt((rows[..., 0] ** 2).sum(1)), huber)
    A = rows[..., 1:] * w[:, None, None]
    flat = A.reshape(-1, 6)
    L = flat.T @ rows[..., 1:].reshape(-1, 6)
    if not ell > 0:
        return L, L
    return L, L + _pair_sum(A, cell, ell) - flat.T @ flat


def covariance(rows, xyz, huber=2.0, cell=None, ell=0.0, share=1.0, other=0.0, loose=None):
    """Covariance (6, 6) of xi at the optimum of whitened rows, H^-1 G H^-1.

    H is Lambda without the scatter of the coordinates (_turning). other is the information of independent measurements in the
    same fit, share the weight that the rows had in it. The rows as a whole may be displaced by loose (6,), one standard deviation.
    """
    L, G = information(rows, huber, cell, ell)
    norm = np.sqrt((rows[..., 0] ** 2).sum(1))
    w = huber_weights(norm, huber)
    # the displacement is a seventh unknown, dropped at the end
    B = np.eye(6) if loose is None else np.c_[np.eye(6), loose]
    known = np.eye(B.shape[1])
    known[:6, :6] = other
    H = share * B.T @ L @ B + known
    # Huber weights cut the residuals in _turning by more than the scatter in Lambda, for Gaussian noise by this ratio
    cut = w.sum() / (w * np.where(norm > huber, 0.5, 1.0)).sum()
    # generalised eigenvalues against Lambda, so that a bad fit cannot make H singular
    M = np.zeros_like(H)
    M[3:6, 3:6] = share * cut * _turning(rows, w, xyz)
    ev, V = eigh(H + M, H)
    inverse = (V / np.maximum(ev, 0.25)) @ V.T
    return (inverse @ (share * share * B.T @ G @ B + known) @ inverse)[:6, :6]


def residual_correlation(residuals, cells, huber=2.0):
    """Correlation of whitened residuals (N, 2) by the distance of their cells (N, 2), pooled over solves: distance, rho, pairs."""
    power, pairs = 0.0, 0.0
    for r, cell in zip(residuals, cells):
        r = r * huber_weights(np.linalg.norm(r, axis=1), huber)[:, None]
        F = np.abs(rfft2(_on_grid(np.column_stack([r, np.ones(len(r))]), cell))) ** 2
        power, pairs = power + F[:2].sum(0) / 2, pairs + F[2]
    power, pairs = irfft2(power).ravel(), irfft2(pairs).ravel()
    d = _cell_distance().ravel()
    at, bins = np.unique(np.round(d[pairs > 0.5], 6), return_inverse=True)
    total, n = np.bincount(bins, power[pairs > 0.5]), np.bincount(bins, pairs[pairs > 0.5])
    return at[1:], total[1:] / n[1:] * n[0] / total[0], n[1:]


def fit_correlation_length(residuals, cells, huber=2.0):
    """ell of exp(-d / ell), in cells, by least squares over all pairs of the same solve.

    Take the residuals at the true pose where it is known: a fitted pose has absorbed the longest waves, and ell comes out short.
    """
    d, rho, n = residual_correlation(residuals, cells, huber)
    ell = np.geomspace(0.1, 100, 600)
    return float(ell[((rho - np.exp(-d / ell[:, None])) ** 2 @ n).argmin()])


def ransac(uv, xyz, K, zoom, thresh_px=4.0, iters=150, rng_seed=0):
    """(T0, inlier mask) from EPnP in RANSAC; None if fewer than 12 points agree on a pose in front of the camera.

    It stops before iters once 90 % sure to have drawn five inliers: refine() needs a start, not an answer.
    """
    if len(uv) < MIN_INLIERS:
        return None
    # OpenCV seeds its sampler with a constant, so the seed acts through the order of the points
    order = np.random.default_rng(rng_seed).permutation(len(uv))
    found, rvec, tvec, idx = cv2.solvePnPRansac(np.asarray(xyz, float)[order], np.asarray(uv, float)[order], K, None,
                                                iterationsCount=iters, reprojectionError=thresh_px * zoom, confidence=0.9, flags=cv2.SOLVEPNP_EPNP)
    if not found or idx is None or len(idx) < MIN_INLIERS:
        return None
    T = se3.make(se3.exp_so3(rvec.ravel()), tvec.ravel())
    inliers = np.zeros(len(uv), bool)
    inliers[order[idx.ravel()]] = True
    if not np.isfinite(T).all() or T[2, 3] <= 0 or (np.asarray(xyz)[inliers] @ T[2, :3] + T[2, 3]).min() <= 0:
        return None
    return T, inliers
