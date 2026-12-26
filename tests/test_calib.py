import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from pose6d import calib, se3


def poses(rng, n):
    R = Rotation.random(n, random_state=rng.integers(1 << 30)).as_matrix()
    t = rng.normal(size=(n, 3)) * [150, 120, 0] + np.stack([np.zeros(n), np.zeros(n), rng.uniform(500, 1200, n)], -1)
    return se3.make(R, t)


def draw(rng, covs):
    return (np.linalg.cholesky(covs) @ rng.normal(size=(len(covs), 6, 1)))[..., 0]


def test_nees_and_coverage_of_exact_gaussian_draws():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6))
    cov = A @ A.T
    e = rng.multivariate_normal(np.zeros(6), cov, size=20000)
    d2 = calib.nees(e, cov)
    assert d2.shape == (20000,)
    assert abs(d2.mean() - 6) < 0.1
    for dof, d in ((6, d2), (3, calib.nees(e[:, :3], cov[:3, :3]))):
        cv = calib.coverage(d, dof)
        for level, c in cv.items():
            assert c["lo"] <= level <= c["hi"], (dof, level, c)
            assert c["n"] == 20000 and c["hi"] - c["lo"] < 0.02
    levels, seen = calib.reliability(d2, 6, n=20)
    assert levels.shape == seen.shape == (20,)
    assert np.abs(levels - seen).max() < 0.012


def test_coverage_sees_a_covariance_that_is_too_small():
    rng = np.random.default_rng(1)
    d2 = calib.nees(rng.normal(size=(5000, 6)) * 1.5, np.eye(6))
    c = calib.coverage(d2, 6)[0.9]
    assert c["hi"] < 0.9 and abs(c["share"] - chi2.cdf(chi2.ppf(0.9, 6) / 2.25, 6)) < 0.02
    assert calib.coverage([np.nan, 1.0], 6)[0.99]["share"] == 0.5
    assert calib.wilson(0, 0) == (0.0, 1.0)


def test_fit_empirical_recovers_known_sigmas():
    rng = np.random.default_rng(2)
    true = calib.EmpiricalTable({1: (2.0, 0.015, 0.03), 8: (6.0, 0.04, 0.12)})
    n = 6000
    T = poses(rng, n)
    obj = np.where(np.arange(n) % 2 == 0, 1, 8)
    covs = np.stack([true.cov(o, t) for o, t in zip(obj, T)])
    err = draw(rng, covs)
    fit = calib.fit_empirical(err, T, obj)
    for o in (1, 8):
        assert np.allclose(fit.sigma[o], true.sigma[o], rtol=0.05), (fit.sigma[o], true.sigma[o])
    d2 = calib.nees(err, np.stack([fit.cov(o, t) for o, t in zip(obj, T)]))
    c = calib.coverage(d2, 6)[0.9]
    assert abs(c["share"] - 0.9) < 0.02


def test_fit_empirical_is_robust_and_centres():
    rng = np.random.default_rng(3)
    true = calib.EmpiricalTable({5: (3.0, 0.02, 0.05)})
    n = 6000
    T = poses(rng, n)
    obj = np.full(n, 5)
    err = draw(rng, np.stack([true.cov(5, t) for t in T]))
    err[:300] = rng.normal(size=(300, 6)) * [200, 200, 200, 2, 2, 2]
    fit = calib.fit_empirical(err, T, obj)
    assert np.allclose(fit.sigma[5], true.sigma[5], rtol=0.12)

    B = calib.view_frame(T)
    bias = (np.swapaxes(B, -1, -2) @ (np.array([0, 0, 0.03]) * np.linalg.norm(T[:, :3, 3], axis=1)[:, None])[..., None])[..., 0]
    err2 = draw(rng, np.stack([true.cov(5, t) for t in T]))
    err2[:, :3] += bias
    assert calib.fit_empirical(err2, T, obj).sigma[5][1] > 0.03
    assert np.allclose(calib.fit_empirical(err2, T, obj, center=True).sigma[5], true.sigma[5], rtol=0.05)


def test_fit_scales_recovers_known_factors():
    rng = np.random.default_rng(4)
    n = 6000
    T = poses(rng, n)
    obj = np.where(np.arange(n) % 2 == 0, 1, 9)
    A = rng.normal(size=(n, 6, 6)) * np.array([1, 1, 1, 0.01, 0.01, 0.01])[:, None]
    raw = A @ np.swapaxes(A, -1, -2) + np.diag([1, 1, 1, 1e-4, 1e-4, 1e-4])
    raw[:, :3, 3:] = 0
    raw[:, 3:, :3] = 0
    true = {1: (2.0, 3.5, 1.5), 9: (0.7, 5.0, 2.5)}
    covs = np.stack([calib.apply_scales(c, t, true[o]) for c, t, o in zip(raw, T, obj)])
    err = draw(rng, covs)
    table = calib.fit_scales(err, raw, T, obj, mode="rgb")
    for o in (1, 9):
        assert np.allclose(table.get(o, "rgb"), true[o], rtol=0.05), (table.get(o), true[o])
    err[:200] *= 40
    dirty = calib.fit_scales(err, raw, T, obj, mode="rgb")
    for o in (1, 9):
        assert np.allclose(dirty.get(o, "rgb"), true[o], rtol=0.1), (dirty.get(o), true[o])
    fixed = np.stack([table.apply(c, t, o) for c, t, o in zip(raw, T, obj)])
    assert abs(calib.coverage(calib.nees(err[200:], fixed[200:]), 6)[0.9]["share"] - 0.9) < 0.02
    assert calib.coverage(calib.nees(err[200:], raw[200:]), 6)[0.9]["share"] < 0.6

    calib.fit_scales(err, raw, T, obj, mode="rgbd", table=table)
    assert len(table.scales) == 4


def test_apply_scales_acts_along_the_ray():
    T = se3.make(Rotation.from_euler("xyz", [0.3, -1.0, 2.0]).as_matrix(), [100.0, -50.0, 700.0])
    cov = calib.apply_scales(np.eye(6), T, (1.0, 4.0, 2.0))
    R = T[:3, :3]
    ray = T[:3, 3] / np.linalg.norm(T[:3, 3])
    cam = R @ cov[:3, :3] @ R.T
    assert np.isclose(ray @ cam @ ray, 16.0)
    assert np.allclose(np.linalg.eigvalsh(cam), [1.0, 1.0, 16.0])
    assert np.allclose(cov[3:, 3:], 4 * np.eye(3))


def correlated_groups(rng, n_groups, n_views, r0, theta0, table):
    errs, covs, rays, groups = [], [], [], []
    for g in range(n_groups):
        T = poses(rng, n_views)
        T[:, :3, 3] = np.array([0, 0, 800.0]) + rng.normal(size=(n_views, 3)) * 20
        T[:, :3, :3] = Rotation.random(random_state=rng.integers(1 << 30)).as_matrix() @ \
            Rotation.from_rotvec(rng.normal(size=(n_views, 3)) * 0.5).as_matrix()
        h = (np.swapaxes(T[:, :3, :3], -1, -2) @ T[:, :3, 3:])[..., 0]
        u = h / np.linalg.norm(h, axis=1, keepdims=True)
        G = r0 * np.exp(-np.arccos(np.clip(u @ u.T, -1, 1)) / theta0)
        np.fill_diagonal(G, 1.0)
        z = np.linalg.cholesky(G) @ rng.normal(size=(n_views, 6))
        c = np.stack([table.cov(1, t) for t in T])
        errs.append((calib.sqrtm(c) @ z[..., None])[..., 0])
        covs.append(c)
        rays.append(h)
        groups.append(np.full(n_views, g))
    return map(np.concatenate, (errs, covs, rays, groups))


def test_fit_correlation_recovers_the_model():
    rng = np.random.default_rng(5)
    table = calib.EmpiricalTable({1: (3.0, 0.02, 0.04)})
    err, cov, rays, groups = correlated_groups(rng, 300, 25, 0.5, 0.35, table)
    r0, theta0 = calib.fit_correlation(err, cov, rays, groups)
    assert abs(r0 - 0.5) < 0.05 and abs(theta0 - 0.35) < 0.07, (r0, theta0)
    r0, theta0 = calib.fit_correlation(err * 3, cov, rays, groups)
    assert abs(r0 - 0.5) < 0.05

    err, cov, rays, groups = correlated_groups(rng, 300, 25, 0.0, 0.35, table)
    r0, theta0 = calib.fit_correlation(err, cov, rays, groups)
    assert r0 * np.exp(-0.1 / theta0) < 0.02, (r0, theta0)


def test_fit_depth_scale_sigma():
    rng = np.random.default_rng(6)
    n_obj, per = 4000, 5
    obj = np.repeat(np.arange(n_obj), per)
    T = poses(rng, n_obj * per)
    beta = np.repeat(rng.normal(size=n_obj) * 0.03, per)
    dist = np.linalg.norm(T[:, :3, 3], axis=1)
    view = np.zeros((len(T), 3))
    view[:, 2] = beta * dist + rng.normal(size=len(T)) * 2.0
    view[:, :2] = rng.normal(size=(len(T), 2)) * 3.0
    err = np.zeros((len(T), 6))
    err[:, :3] = (np.swapaxes(calib.view_frame(T), -1, -2) @ view[..., None])[..., 0]
    assert abs(calib.fit_depth_scale_sigma(err, T, obj) / 0.03 - 1) < 0.05


def test_json_round_trip():
    e = calib.EmpiricalTable({1: (2.0, 0.015, 0.03), 12: (6.0, 0.04, 0.12)})
    e2 = calib.EmpiricalTable.from_json(e.to_json())
    assert e2.sigma == e.sigma
    T = se3.make(np.eye(3), [10.0, 20.0, 600.0])
    assert np.array_equal(e2.cov(12, T), e.cov(12, T))
    s = calib.ScaleTable({(1, "rgb"): (2.0, 3.0, 1.5), (1, "rgbd"): (1.2, 1.1, 1.4)})
    s2 = calib.ScaleTable.from_json(s.to_json())
    assert s2.scales == s.scales


def test_fit_floor_recovers_a_known_floor():
    rng = np.random.default_rng(7)
    P = 4000
    A = rng.normal(size=(P, 6, 6)) * np.array([1.5, 1.5, 1.5, 0.01, 0.01, 0.01])[:, None]
    covs = A @ np.swapaxes(A, -1, -2) / 6 + np.diag([0.5, 0.5, 0.5, 2e-5, 2e-5, 2e-5])
    true = np.diag([9.0, 4.0, 0.0, 1e-3, 4e-4, 2.5e-3])
    err = draw(rng, covs + true)
    floor = calib.fit_floor(err, covs)
    assert np.array_equal(floor, np.diag(np.diag(floor)))
    assert np.allclose(np.diag(floor)[[0, 1, 3, 4, 5]], np.diag(true)[[0, 1, 3, 4, 5]], rtol=0.15), np.diag(floor)
    assert floor[2, 2] < 0.4
    d2 = calib.nees(err, covs + floor)
    assert abs(calib.coverage(d2, 6)[0.9]["share"] - 0.9) < 0.02 and abs(d2.mean() - 6) < 0.4, (calib.coverage(d2, 6)[0.9], d2.mean())
    assert calib.coverage(calib.nees(err, covs), 6)[0.9]["share"] < 0.5
    err[:120] *= 30
    dirty = calib.fit_floor(err, covs)
    assert np.allclose(np.diag(dirty)[[0, 1, 3, 4, 5]], np.diag(true)[[0, 1, 3, 4, 5]], rtol=0.25), np.diag(dirty)
    assert np.array_equal(calib.fit_floor(draw(rng, covs), covs * 1.5), np.zeros((6, 6)))


def test_visibility_factors_and_conformal():
    rng = np.random.default_rng(8)
    visib = rng.uniform(0, 1, 9000)
    true = np.array([4.0, 1.5, 0.8])
    d2 = rng.chisquare(6, 9000) * calib.visibility_factor(visib, true)
    fit = calib.fit_visibility(d2, visib)
    assert np.allclose(fit, true, rtol=0.07), fit
    assert np.allclose(calib.visibility_factor([0.2, 0.6, 0.9, 1.0], fit), [fit[0], fit[1], fit[2], fit[2]])

    d2 = rng.chisquare(6, 4000) * 2.5
    gamma = calib.conformal_factor(d2, 6, 0.9)
    assert abs(gamma - 2.5) < 0.2
    fresh = rng.chisquare(6, 20000) * 2.5 / gamma
    assert abs(calib.coverage(fresh, 6)[0.9]["share"] - 0.9) < 0.015
    assert calib.conformal_factor([], 6) == 1.0
