"""Fusion of object poses from several views: generalised least squares on SE(3) with view correlation,
a depth-scale state, symmetry relabelling, seeded consensus and restart after a move."""
import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import chi2

from . import se3
from .calib import sqrtm
from .symmetry import min_error, relabel

_I4 = np.eye(4)


@lru_cache(maxsize=32)
def _threshold(gate):
    return float(chi2.ppf(gate, 6))


@dataclass
class FuseResult:
    T_wo: np.ndarray
    cov: np.ndarray
    inliers: np.ndarray
    d2: np.ndarray
    depth_scale: float
    depth_scale_sigma: float
    ok: bool = True
    cost: float = 0.0
    cov_model: np.ndarray = None  # cov without the systematic floor


def _empty(n, s_beta):
    return FuseResult(_I4.copy(), np.full((6, 6), np.inf), np.zeros(n, bool), np.full(n, np.inf), 0.0, s_beta, False)


class _Problem:
    def __init__(self, Y, cov, extra, rays, syms, gate, r0, theta0, s_beta, beta0, floor=None, cov_scale=1.0):
        S = _I4[None] if syms is None else np.asarray(syms, float)
        A = se3.adjoint(se3.inverse(S))
        At = np.swapaxes(A, -1, -2)
        self.S = S
        self.n = len(Y)
        self.Y = Y[:, None] @ S
        self.tot = A @ (cov + extra)[:, None] @ At
        self.thr = _threshold(gate)
        self.floor = np.zeros((6, 6)) if floor is None else np.asarray(floor, float)
        self.cov_scale = cov_scale
        self.r0, self.theta0, self.s_beta, self.beta0 = r0, theta0, s_beta, beta0
        self.dim = 7 if s_beta > 0 else 6
        if rays is not None:
            self.rays = (rays[:, None, :] + S[None, :, :3, 3])[:, :, None, :] @ S[None, :, :3, :3]
            self.rays = self.rays[:, :, 0, :]
            self.dir = self.rays / np.linalg.norm(self.rays, axis=-1, keepdims=True)
        if r0 > 0:
            self.extra = A @ extra[:, None] @ At
            self.L = sqrtm(A @ cov[:, None] @ At)
        self.cache = {}

    def information(self, idx, lab):
        n = len(idx)
        if self.r0 > 0 and n > 1:
            u = self.dir[idx, lab]
            G = self.r0 * np.exp(-np.arccos(np.clip(u @ u.T, -1.0, 1.0)) / self.theta0)
            np.fill_diagonal(G, 1.0)
            L = self.L[idx, lab]
            C = np.einsum("jk,jab,kcb->jakc", G, L, L).reshape(6 * n, 6 * n)
            for i, E in enumerate(self.extra[idx, lab]):
                C[6 * i:6 * i + 6, 6 * i:6 * i + 6] += E
            return np.linalg.inv(C)
        Ci = np.zeros((6 * n, 6 * n))
        for i, W in enumerate(np.linalg.inv(self.tot[idx, lab])):
            Ci[6 * i:6 * i + 6, 6 * i:6 * i + 6] = W
        return Ci

    def solve(self, idx, lab):
        n, d = len(idx), self.dim
        Y = self.Y[idx, lab]
        H = np.zeros((n, 6, d))
        H[:, :, :6] = np.eye(6)
        if d == 7:
            H[:, :3, 6] = self.rays[idx, lab]
        H = H.reshape(6 * n, d)
        Ci = self.information(idx, lab)
        W = Ci @ H
        A = H.T @ W
        b0 = np.zeros(d)
        if d == 7:
            A[6, 6] += 1.0 / self.s_beta ** 2
            b0[6] = self.beta0 / self.s_beta ** 2
        P = np.linalg.inv(A)
        X = Y[0].copy()
        for _ in range(25):
            e = se3.log(se3.inverse(X) @ Y).reshape(-1)
            x = P @ (W.T @ e + b0)
            X = X @ se3.exp(x[:6])
            if np.linalg.norm(x[:6]) < 1e-7:
                break
        X[:3, :3] = se3.project_rotation(X[:3, :3])
        r = e - H @ x
        beta = x[6] if d == 7 else 0.0
        cost = float(r @ Ci @ r)
        if d == 7:
            cost += (beta - self.beta0) ** 2 / self.s_beta ** 2
        return X, float(beta), P, cost

    def gate(self, X, beta, P):
        """d2 and best label of every measurement against M references: X (M, 4, 4), beta (M,), P (M, d, d)."""
        r = se3.log(se3.inverse(X)[:, None, None] @ self.Y)
        G = P[:, None, None, :6, :6]
        if self.dim == 7:
            h = self.rays
            r[..., :3] -= beta[:, None, None, None] * h
            J = np.zeros(h.shape[:2] + (6, 7))
            J[..., :6] = np.eye(6)
            J[..., :3, 6] = h
            G = J @ P[:, None, None] @ np.swapaxes(J, -1, -2)
        d2 = np.einsum("...i,...i->...", r, np.linalg.solve(self.tot + G + self.floor, r[..., None])[..., 0])
        lab = d2.argmin(-1)
        return np.take_along_axis(d2, lab[..., None], -1)[..., 0], lab

    def seeds(self):
        """Every measurement alone as the reference, in its given labelling."""
        X = self.Y[:, 0].copy()
        P = np.zeros((self.n, self.dim, self.dim))
        P[:, :6, :6] = self.tot[:, 0]
        beta = np.full(self.n, self.beta0)
        if self.dim == 7:
            h, s2 = self.rays[:, 0], self.s_beta ** 2
            P[:, :3, :3] += s2 * h[:, :, None] * h[:, None, :]
            P[:, :3, 6] = P[:, 6, :3] = -s2 * h
            P[:, 6, 6] = s2
            if self.beta0:
                shift = np.zeros((self.n, 6))
                shift[:, :3] = -self.beta0 * h
                X = X @ se3.exp(shift)
        d2, lab = self.gate(X, beta, P)
        for k in range(self.n):
            self.cache[((k,), (0,))] = (X[k], float(beta[k]), P[k], 0.0, d2[k], lab[k])

    def covariance(self, X, P):
        return P[:6, :6]

    def step(self, idx, lab):
        key = (tuple(idx.tolist()), tuple(lab.tolist()))
        if key not in self.cache:
            X, beta, P, cost = self.solve(idx, lab)
            d2, labels = self.gate(X[None], np.array([beta]), P[None])
            self.cache[key] = (X, beta, P, cost, d2[0], labels[0])
        return key, self.cache[key]

    def run(self):
        if self.n == 0:
            return _empty(0, self.s_beta)
        best = None
        self.seeds()
        for seed in range(self.n):
            idx, lab = np.array([seed]), np.zeros(1, int)
            seen = set()
            while True:
                key, out = self.step(idx, lab)
                d2, labels = out[4], out[5]
                new = np.flatnonzero(d2 <= self.thr)
                if key in seen or len(new) == 0 or (np.array_equal(new, idx) and np.array_equal(labels[new], lab)):
                    break
                seen.add(key)
                idx, lab = new, labels[new]
            rank = (len(idx), -out[3])
            if best is None or rank > best[0]:
                best = (rank, idx, lab, out)
        _, idx, lab, (X, beta, P, cost, d2, _) = best
        inl = np.zeros(self.n, bool)
        inl[idx] = True
        cov = self.covariance(X, P)
        if lab[0] != 0:
            X, cov = relabel(X, cov, se3.inverse(self.S[lab[0]]))
        sb = float(np.sqrt(P[6, 6])) if self.dim == 7 else 0.0
        cov = 0.5 * (cov + cov.T)
        return FuseResult(X, (cov + self.floor) * self.cov_scale, inl, d2, beta, sb, True, cost, cov)


def _turned(R):
    """From (position in object axes, rotation) to (position in world axes, rotation)."""
    D = np.zeros(R.shape[:-2] + (6, 6))
    D[..., :3, :3] = R
    D[..., 3:, 3:] = np.eye(3)
    return D


def _diff(X, Y):
    """Y seen from X, position in world axes."""
    return np.concatenate([Y[..., :3, 3] - X[..., :3, 3], se3.log_so3(np.swapaxes(X[..., :3, :3], -1, -2) @ Y[..., :3, :3])], -1)


class _StillCamera(_Problem):
    """Positions are compared in world axes and a viewing ray runs from the camera to the fused position.
    Taken from the rotation measured in the same frame, its noise would pass for a change of view."""

    def __init__(self, Y, cov, extra, rays, *rest):
        super().__init__(Y, cov, extra, rays, *rest)
        D = _turned(self.Y[..., :3, :3])
        Dt = np.swapaxes(D, -1, -2)
        self.tot = D @ self.tot @ Dt
        if rays is not None:
            w = (Y[:, :3, :3] @ rays[..., None])[..., 0]
            self.cam = Y[:, :3, 3] - w
            self.dir = np.repeat((w / np.linalg.norm(w, axis=1, keepdims=True))[:, None], len(self.S), 1)
        if self.r0 > 0:
            self.extra, self.L = D @ self.extra @ Dt, D @ self.L @ Dt

    def solve(self, idx, lab):
        n, d = len(idx), self.dim
        Y = self.Y[idx, lab]
        Ci = self.information(idx, lab)
        H = np.zeros((n, 6, d))
        H[:, :, :6] = np.eye(6)
        X = Y[0].copy()
        for _ in range(25):
            if d == 7:
                H[:, :3, 6] = X[:3, 3] - self.cam[idx]
            J = H.reshape(6 * n, d)
            W = Ci @ J
            A, b = J.T @ W, W.T @ _diff(X, Y).reshape(-1)
            if d == 7:
                A[6, 6] += 1.0 / self.s_beta ** 2
                b[6] += self.beta0 / self.s_beta ** 2
            P = np.linalg.inv(A)
            x = P @ b
            if d == 7:
                x, P = self.hold(x, P)
            X = se3.make(X[:3, :3] @ se3.exp_so3(x[3:6]), X[:3, 3] + x[:3])
            if np.linalg.norm(x[:6]) < 1e-7:
                break
        X[:3, :3] = se3.project_rotation(X[:3, :3])
        r, beta, cost = _diff(X, Y), 0.0, 0.0
        if d == 7:
            beta = float(x[6])
            r[:, :3] -= beta * (X[:3, 3] - self.cam[idx])
            cost = (beta - self.beta0) ** 2 / self.s_beta ** 2
        r = r.reshape(-1)
        return X, beta, P, cost + float(r @ Ci @ r)

    def hold(self, x, P):
        """Take back the part of the depth-scale step that the views leave to the prior, and state the covariance of what remains."""
        s2 = self.s_beta ** 2
        left = P[6, 6] / s2
        g = P[:, 6] / P[6, 6]
        return x - left * (x[6] - self.beta0) * g, P + left ** 2 * (s2 - P[6, 6]) * np.outer(g, g)

    def gate(self, X, beta, P):
        """d2 and best label of every measurement against M references: X (M, 4, 4), beta (M,), P (M, d, d)."""
        r = _diff(X[:, None, None], self.Y)
        G = P[:, None, :6, :6]
        if self.dim == 7:
            h = X[:, None, :3, 3] - self.cam
            r[..., :3] -= (beta[:, None, None] * h)[:, :, None]
            J = np.zeros(h.shape[:2] + (6, 7))
            J[..., :6] = np.eye(6)
            J[..., :3, 6] = h
            G = J @ P[:, None] @ np.swapaxes(J, -1, -2)
        D = _turned(X[:, :3, :3])
        C = self.tot + (G + (D @ self.floor @ np.swapaxes(D, -1, -2))[:, None])[:, :, None]
        d2 = np.einsum("...i,...i->...", r, np.linalg.solve(C, r[..., None])[..., 0])
        lab = d2.argmin(-1)
        return np.take_along_axis(d2, lab[..., None], -1)[..., 0], lab

    def seeds(self):
        """Every measurement alone as the reference, in its given labelling."""
        X = self.Y[:, 0].copy()
        P = np.zeros((self.n, self.dim, self.dim))
        P[:, :6, :6] = self.tot[:, 0]
        beta = np.full(self.n, self.beta0)
        if self.dim == 7:
            h, s2 = (X[:, :3, 3] - self.cam) / (1 + self.beta0), self.s_beta ** 2
            P[:, :3, :3] += s2 * h[:, :, None] * h[:, None, :]
            P[:, :3, 6] = P[:, 6, :3] = -s2 * h
            P[:, 6, 6] = s2
            X[:, :3, 3] = self.cam + h
        d2, lab = self.gate(X, beta, P)
        for k in range(self.n):
            self.cache[((k,), (0,))] = (X[k], float(beta[k]), P[k], 0.0, d2[k], lab[k])

    def covariance(self, X, P):
        D = _turned(X[:3, :3])
        return D.T @ P[:6, :6] @ D


def _check(rays, r0, s_beta):
    if rays is None and (r0 > 0 or s_beta > 0):
        raise ValueError("rays are needed for r0 > 0 and for the depth-scale state")


def fuse(T_wo_list, cov_list, symmetries=None, gate=0.99, r0=0.0, theta0=0.35, rays=None, depth_scale_sigma=0.0, floor=None,
         cov_scale=1.0, still_camera=False):
    """Consensus fusion of world-frame object poses. The result is labelled like its first inlier.

    floor (6, 6): covariance of an error common to all measurements; it widens the gate and the result and no frame count removes it.
    cov_scale: a factor on the returned covariance, fitted on recordings with ground truth (cov_model stays without floor and factor).
    still_camera: for frames from one spot or nearly so; their depth is then averaged.
    """
    _check(rays, r0, depth_scale_sigma)
    Y = np.asarray(T_wo_list, float).reshape(-1, 4, 4)
    cov = np.asarray(cov_list, float).reshape(-1, 6, 6)
    rays = None if rays is None else np.asarray(rays, float)
    problem = _StillCamera if still_camera else _Problem
    return problem(Y, cov, np.zeros_like(cov), rays, symmetries, gate, r0, theta0, depth_scale_sigma, 0.0, floor, cov_scale).run()


@dataclass
class _Meas:
    Y: np.ndarray
    cov: np.ndarray
    extra: np.ndarray
    ray: np.ndarray
    stamp: float
    s_beta: float = 0.0


DEPTH_SCALE_SIGMA = 0.03


class Fuser:
    """Sliding-window fusion of one static object seen from a moving camera, with restart when it is moved.

    depth_scale_sigma None: the largest depth_scale_sigma the estimates in the window report, 0.03 if they report none;
    0 switches the depth-scale state off. still_camera: see fuse.
    """

    def __init__(self, symmetries=None, window=10, gate=0.99, r0=0.0, theta0=0.35, depth_scale_sigma=None,
                 restart_after=2, min_inliers=1, drift_mm_s=0.0, drift_rad_s=0.0, floor=None, cov_scale=1.0,
                 still_camera=False):
        self.symmetries = symmetries
        self._problem = _StillCamera if still_camera else _Problem
        self.floor = None if floor is None else np.asarray(floor, float)
        if self.floor is not None and self.floor.ndim == 1:
            self.floor = np.diag(self.floor)
        self.cov_scale = cov_scale
        self.window, self.gate, self.r0, self.theta0 = window, gate, r0, theta0
        self.restart_after, self.min_inliers = restart_after, min_inliers
        self._s_beta = depth_scale_sigma
        self._drift = np.diag([drift_mm_s ** 2] * 3 + [drift_rad_s ** 2] * 3)
        self._prior = None
        self._meas = []
        self._was_in = []
        self.T_wo = _I4.copy()
        self.cov = np.full((6, 6), np.inf)
        self.cov_model = np.full((6, 6), np.inf)
        self.inliers = np.zeros(0, bool)
        self.ok = False
        self.moved = False
        self.depth_scale = 0.0
        self.depth_scale_sigma = DEPTH_SCALE_SIGMA if depth_scale_sigma is None else depth_scale_sigma

    @classmethod
    def from_constants(cls, source, **kw):
        """A Fuser with fitted constants: a dict or a json file with r0, theta0, depth_scale_sigma, floor (6 variances or 6x6), cov_scale."""
        if not isinstance(source, dict):
            with open(source, encoding="utf-8") as f:
                source = json.load(f)
        keys = ("r0", "theta0", "depth_scale_sigma", "floor", "cov_scale")
        return cls(**{**{k: source[k] for k in keys if k in source}, **kw})

    def _sigma(self):
        if self._s_beta is not None:
            return self._s_beta
        return max((m.s_beta for m in self._meas), default=0.0) or DEPTH_SCALE_SIGMA

    def _run(self, meas, prior):
        newest = meas[-1].stamp
        extra = np.stack([
            m.extra + self._drift * max(newest - m.stamp, 0.0) if None not in (newest, m.stamp) else m.extra
            for m in meas])
        return self._problem(np.stack([m.Y for m in meas]), np.stack([m.cov for m in meas]), extra,
                        np.stack([m.ray for m in meas]), self.symmetries, self.gate, self.r0, self.theta0,
                        prior[1], prior[0], self.floor, self.cov_scale).run()

    def reset(self):
        """Forget the place of the object (it was moved); the depth scale found so far stays as the prior."""
        if self.ok and self._sigma() > 0:
            self._prior = (self.depth_scale, self.depth_scale_sigma)
        self._meas, self._was_in = [], []
        self.inliers = np.zeros(0, bool)
        self.ok = False

    def add(self, est, T_wc, cov_wc=None, stamp=None):
        """Take one single-frame estimate (anything with T_co, cov, ok) and the camera pose it was seen from."""
        self.moved = False
        if not est.ok or not (np.isfinite(est.T_co).all() and np.isfinite(est.cov).all()):
            return
        T_co = np.asarray(est.T_co, float)
        extra = np.zeros((6, 6))
        if cov_wc is not None:
            A = se3.adjoint(se3.inverse(T_co))
            extra = A @ cov_wc @ A.T
        cov = getattr(est, "cov_meas", None)
        self._meas.append(_Meas(np.asarray(T_wc, float) @ T_co, np.asarray(est.cov if cov is None else cov, float), extra,
                                T_co[:3, :3].T @ T_co[:3, 3], stamp, float(getattr(est, "depth_scale_sigma", 0.0) or 0.0)))
        self._was_in.append(False)
        self._meas, self._was_in = self._meas[-self.window:], self._was_in[-self.window:]

        prior = self._prior or (0.0, self._sigma())
        res = self._run(self._meas, prior)
        m = self.restart_after
        if len(self._meas) > m:
            new, old = res.inliers[-m:], res.inliers[:-m]
            carried = (self.depth_scale, self.depth_scale_sigma) if self.ok and prior[1] > 0 else prior
            cut = None
            if not new.any() and old.any():
                sub = self._run(self._meas[-m:], carried)
                if sub.inliers.all():
                    cut = sub
            elif new.all() and not old.any() and any(self._was_in[:-m]):
                cut = self._run(self._meas[-m:], carried)
            if cut is not None:
                self._meas, self._prior, res, self.moved = self._meas[-m:], carried, cut, True

        T, cov, model = res.T_wo, res.cov, res.cov_model
        if self.symmetries is not None and self.ok and not self.moved:
            _, k = min_error(self.T_wo, T, self.symmetries)
            if k:
                S = se3.inverse(self.symmetries[k])
                model = relabel(T, model, S)[1]
                T, cov = relabel(T, cov, S)
        self.T_wo, self.cov, self.cov_model, self.inliers = T, cov, model, res.inliers
        self._was_in = list(res.inliers)
        self.depth_scale, self.depth_scale_sigma = res.depth_scale, res.depth_scale_sigma
        self.ok = bool(res.ok and res.inliers.sum() >= self.min_inliers)
