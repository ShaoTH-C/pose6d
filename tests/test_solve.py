import time
from dataclasses import replace

import numpy as np
import pytest
from test_depthfit import INDEX
from test_pnp import K, MODEL, SURF, apply, correlated_scenes, measure, near, report, view, visible

from pose6d import calib, camera, pnp, se3
from pose6d.depthfit import depth_noise
from pose6d.solve import Correspondences, depth_points_from, solve


WHITE = {"depth_neff": np.inf, "depth_offset_mm": 0.0}  # what depth_sample() makes


def depth_sample(rng, T, m=500, patches=None):
    """Camera points of the visible side whose distance to the surface has the solver's noise, one draw per point or per patch."""
    x, n = visible(rng, SURF, T, m)
    p = apply(T, x)
    draw = rng.normal(size=m)
    if patches:
        draw = draw[np.linalg.norm(x[:, None] - x[:patches], axis=2).argmin(1)]
    return apply(T, x + n * (draw * depth_noise(p[:, 2], (p @ T[:3, :3] * n).sum(1) / p[:, 2]))[:, None])


def scene(rng, outliers=0.0, z=None):
    T, x, zoom = view(rng, SURF, z=z)
    return T, Correspondences(*measure(rng, T, x, zoom, outliers), zoom)


def error(T, est):
    return se3.log(se3.inverse(T) @ est.T_co)


def along_ray(err, T):
    return (calib.view_frame(T)[:, 2] * err[:, :3]).sum(1)


def ray_sd(cov, T):
    ray = calib.view_frame(T)[:, 2]
    return np.sqrt(np.einsum("ni,nij,nj->n", ray, cov[:, :3, :3], ray))


def run(seed, n, with_depth, start=None, **kw):
    """n solves of the same scenes for the same seed; start replaces RANSAC by a pose as rough as its result."""
    err, cov, pose = [], [], []
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        T, corr = scene(rng, **kw)
        if start is not None:
            start.setattr(pnp, "ransac", lambda *a: (near(rng, T), None))
        est = solve(corr, K, MODEL, depth_sample(rng, T) if with_depth else None, surface=INDEX, **WHITE)
        assert est.ok and est.info["mode"] == ("rgbd" if with_depth else "rgb"), est.reason
        err.append(error(T, est))
        cov.append(est.cov)
        pose.append(est.T_co)
    return np.array(err), np.array(cov), np.array(pose)


def test_depth_adds_information_as_stated(monkeypatch):
    err, cov, pose = run(10, 700, True, monkeypatch)
    d2 = report("RGB and 500 depth points", err, cov, pose)
    assert abs(d2.mean() - 6) < 0.3
    err0, cov0, pose0 = run(10, 200, False, monkeypatch)
    report("RGB alone, the first 200 scenes", err0, cov0, pose0)
    seen = along_ray(err0, pose0).std() / along_ray(err, pose).std()
    stated = np.sqrt(np.mean(ray_sd(cov0, pose0) ** 2) / np.mean(ray_sd(cov, pose) ** 2))
    print(f"spread along the ray falls by {seen:.2f}, the information matrices say {stated:.2f}")
    assert abs(seen / stated - 1) < 0.15


def test_uncertainty_is_long_along_the_ray():
    rng = np.random.default_rng(11)
    ratio = []
    for _ in range(50):
        T, corr = scene(rng, z=1000.0)
        est = solve(corr, K, MODEL)
        w, V = np.linalg.eigh(est.cov_t_camera())
        ray = est.T_co[:3, 3] / np.linalg.norm(est.T_co[:3, 3])
        assert np.degrees(np.arccos(abs(V[:, 2] @ ray))) < 10
        ratio.append(np.sqrt(w[2] / w[1]))
    print(f"\nspread along the ray over lateral at 1 m: median {np.median(ratio):.1f}, smallest {min(ratio):.1f}")
    assert min(ratio) > 3


def test_no_failure_with_outliers():
    err, cov, pose = run(12, 200, False, outliers=0.2)
    d2 = report("RANSAC and refinement, 20 % wrong points", err, cov, pose)
    assert d2.mean() < 7.5


def test_depth_corrects_a_wrong_apparent_size():
    rng = np.random.default_rng(13)
    gap = []
    for _ in range(60):
        T, corr = scene(rng)
        corr.xyz = corr.xyz * 0.96
        points = depth_sample(rng, T)
        points[:100] *= 1 - rng.uniform(40, 120, 100)[:, None] / points[:100, 2:]
        alone, both = solve(corr, K, MODEL), solve(corr, K, MODEL, points, surface=INDEX)
        assert both.info["mode"] == "rgbd"
        gap.append([np.linalg.norm(error(T, e)[:3]) for e in (alone, both)])
    print("\ncoordinates 4 % too small, 20 % of the depth on an occluder: median, largest translation error, RGB", np.round([np.median(gap, 0)[0], np.max(gap, 0)[0]], 1),
          "mm, with depth", np.round([np.median(gap, 0)[1], np.max(gap, 0)[1]], 1), "mm")
    assert np.median(gap, 0)[0] > 20 and np.max(gap, 0)[1] < 5


def test_correlated_coordinates_do_not_drown_the_depth():
    err, cov, pose = [[], []], [[], []], [[], []]
    for rng, T, uv, xyz, sigma, zoom, cell in correlated_scenes(17, 100, lambda d: np.exp(-d / 6)):
        points = depth_sample(rng, T)
        for k, ell in enumerate((0.0, 6.0)):
            est = solve(Correspondences(uv, xyz, sigma, zoom, cell), K, MODEL, points, surface=INDEX, ell=ell, **WHITE)
            assert est.info["mode"] == "rgbd"
            for out, v in ((err, error(T, est)), (cov, est.cov), (pose, est.T_co)):
                out[k].append(v)
    turned = [np.degrees(np.linalg.norm(np.array(e)[:, 3:], axis=1)) for e in err]
    print(f"\nmedian rotation error {np.median(turned[0]):.2f} deg as if independent, {np.median(turned[1]):.2f} deg with the length")
    report("RGB-D, coordinates correlated over 6 cells, as if independent", *(np.array(v[0]) for v in (err, cov, pose)))
    d2 = report("with the length", *(np.array(v[1]) for v in (err, cov, pose)))
    assert np.median(turned[1]) < np.median(turned[0]) and abs(d2.mean() - 6) < 3 * (12 / 100) ** 0.5


def test_depth_errors_that_points_share():
    d2, alike = {4.0: [], np.inf: []}, []
    for i in range(100):
        rng = np.random.default_rng([19, i])
        T, corr = scene(rng)
        points = depth_sample(rng, T, patches=4)
        points *= 1 + 3 * rng.normal() / np.linalg.norm(T[:3, 3])
        for neff, out in d2.items():
            est = solve(corr, K, MODEL, points, surface=INDEX, depth_neff=neff)
            assert est.info["mode"] == "rgbd"
            out.append(calib.nees(error(T, est), est.cov))
        if i < 10:
            one, three = (solve(corr, K, MODEL, np.repeat(points, k, 0), surface=INDEX) for k in (1, 3))
            alike.append([np.abs(error(one.T_co, three)).max(), np.abs(three.cov / one.cov - 1).max()])
    held = {neff: calib.coverage(np.array(v), 6)[0.9]["share"] for neff, v in d2.items()}
    print(f"\n500 depth points with 4 independent errors and an offset of 3 mm: inside the 90 % bound {held[4.0]:.2f} counted as 4, {held[np.inf]:.2f} counted as 500; "
          f"three times the same points change the pose by {np.max(alike, 0)[0]:.1e} and the covariance by {np.max(alike, 0)[1]:.1e}")
    # three standard errors of a share of 0.9 in 100
    assert held[4.0] > 0.9 - 3 * (0.09 / 100) ** 0.5 and held[np.inf] < 0.5


def test_a_length_needs_cells():
    T, corr = scene(np.random.default_rng(20))
    with pytest.raises(ValueError, match="cells"):
        solve(replace(corr, cell=None), K, MODEL, ell=5.0)


def test_covariances_of_the_estimate():
    rng = np.random.default_rng(14)
    T, corr = scene(rng)
    table = calib.ScaleTable({(1, "rgb"): (2.0, 3.0, 1.5), (1, "rgbd"): (4.0, 5.0, 6.0)})
    raw = solve(corr, K, MODEL)
    est = solve(corr, K, MODEL, scale=table, depth_scale_sigma=0.03)
    assert not raw.info["calibrated"] and np.array_equal(raw.cov, raw.info["cov_raw"]) and raw.depth_scale_sigma == 0
    assert np.allclose(est.cov_meas, calib.apply_scales(raw.cov, est.T_co, (2.0, 3.0, 1.5)))
    h = est.T_co[:3, :3].T @ est.T_co[:3, 3]
    assert np.allclose((est.cov - est.cov_meas)[:3, :3], 0.03 ** 2 * np.outer(h, h)) and est.depth_scale_sigma == 0.03
    assert 0.3 < est.score == est.info["n_inliers"] / 800 <= 1 and 0 < est.info["rms_px"] < 4 * corr.zoom

    points = depth_sample(rng, T)
    both = solve(corr, K, MODEL, points, scale=table, depth_scale_sigma=0.03, surface=INDEX)
    assert both.info["n_depth"] > 450 and 1.5 < both.info["rms_depth_mm"] < 3
    assert np.allclose(both.cov_meas, calib.apply_scales(both.info["cov_raw"], both.T_co, (4.0, 5.0, 6.0)))
    ray = both.T_co[:3, :3].T @ both.T_co[:3, 3] / np.linalg.norm(both.T_co[:3, 3])
    assert np.allclose((both.cov - both.cov_meas)[:3, :3], 3.0 ** 2 * np.outer(ray, ray)) and np.isclose(both.depth_scale_sigma, 3 / np.linalg.norm(both.T_co[:3, 3]))
    # a handful of readings says nothing against the pose
    few = solve(corr, K, MODEL, points[:19] + [0, 0, 400.0], scale=table, surface=INDEX)
    assert few.ok and few.info["mode"] == "rgb" and few.info["n_depth"] == 0
    assert np.array_equal(few.T_co, est.T_co) and np.allclose(few.cov, est.cov_meas)


def test_failures_come_back_with_a_reason(monkeypatch):
    rng = np.random.default_rng(15)
    T, corr = scene(rng)
    points = depth_sample(rng, T)

    def reason(uv, xyz, sigma, depth=None):
        est = solve(Correspondences(uv, xyz, sigma, corr.zoom), K, MODEL, depth, surface=INDEX)
        assert not est.ok and est.score == 0 and np.isnan(est.cov).all() and np.isnan(est.T_co).all()
        return est.reason

    uv, xyz, sigma = corr.uv, corr.xyz, corr.sigma
    assert reason(uv[:0], xyz[:0], sigma[:0]) == "no correspondences"
    assert reason(uv, xyz * np.nan, sigma) == "no correspondences"
    wrong = rng.uniform(-60, 60, (300, 3))
    assert reason(uv[:300], wrong, sigma[:300]) == "RANSAC found no pose"
    assert reason(uv[:300], wrong, sigma[:300], points) == "RANSAC found no pose"
    assert reason(uv[:8], xyz[:8], sigma[:8]) == "RANSAC found no pose"
    assert reason(uv, xyz, sigma, points + [0, 0, 400.0]) == "depth does not fit"
    some = xyz.copy()
    some[::7] = np.nan
    est = solve(Correspondences(uv, some, sigma, corr.zoom), K, MODEL)
    assert est.ok and est.info["n_corr"] == np.isfinite(some).all(1).sum()

    line = np.outer(np.linspace(-60, 60, 100), [1.0, 0, 0])
    monkeypatch.setattr(pnp, "ransac", lambda *a: (T, np.ones(100, bool)))
    assert reason(camera.project(K, apply(T, line)), line, np.ones(100)) == "ill-conditioned information matrix"
    away = T @ se3.exp([0, 0, 0, 0, 0, 3.0])
    monkeypatch.setattr(pnp, "ransac", lambda *a: (away, np.ones(len(uv), bool)))
    monkeypatch.setattr(pnp, "refine", lambda *a, **k: (away, np.eye(6), {"kept": np.ones(len(uv), bool), "rows": None}))
    assert reason(uv[:100], xyz[:100] + 500, sigma[:100]) == "fewer than 12 inliers"


def test_depth_points_from_a_region():
    depth = np.zeros((480, 640), np.float32)
    depth[100:200, 300:360] = 800
    depth[150, 330] = 0
    p = depth_points_from(depth, K, (290, 90, 40, 40))
    assert len(p) == 30 * 30 and np.allclose(camera.project(K, p).min(0), [300, 100]) and np.allclose(camera.project(K, p).max(0), [329, 129])
    mask = np.zeros((480, 640), bool)
    mask[140:160, 320:340] = True
    assert len(depth_points_from(depth, K, mask)) == 399
    q = depth_points_from(depth, K, mask, stride=4)
    assert len(q) == 25 and np.allclose(camera.project(K, q) % 4, 0, atol=1e-6)
    assert np.allclose(q[:, 2], 800)
    assert depth_points_from(depth, K, (-80, -90, 40, 40)).shape == (0, 3)
    assert depth_points_from(depth, K, (600, 440, 200, 200)).shape == (0, 3)


def test_time_of_one_solve():
    rng = np.random.default_rng(16)
    T, corr = scene(rng, z=800.0)
    points = depth_sample(rng, T)
    for depth in (None, points):
        took, stages = [], []
        for _ in range(50):
            start = time.perf_counter()
            est = solve(corr, K, MODEL, depth, surface=INDEX)
            took.append(time.perf_counter() - start)
            stages.append(list(est.info["time_s"].values()))
        print(f"\n{est.info['mode']}: median {1e3 * np.median(took):.1f} ms,", dict(zip(est.info["time_s"], (1e3 * np.median(stages, 0)).round(2).tolist())))
    assert est.ok
