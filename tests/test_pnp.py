import cv2
import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.spatial.distance import pdist

from pose6d import calib, camera, pnp, se3
from pose6d.bop import ObjectModel

K = np.array([[572.4, 0.0, 325.3], [0.0, 573.6, 242.0], [0.0, 0.0, 1.0]])


def blob(n=36, m=64):
    """Bumpy ellipsoid about 150 mm long, 4480 faces wound outward, star-shaped about the origin."""
    th, ph = np.meshgrid(np.pi * np.arange(1, n) / n, 2 * np.pi * np.arange(m) / m, indexing="ij")
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    d = np.concatenate([d, [[0, 0, 1.0], [0, 0, -1.0]]])
    x, y, z = d.T
    bumps = 1 + 0.08 * np.sin(4 * x + 1) * np.cos(3 * y) + 0.06 * np.sin(5 * z + 2 * x)
    points = d * (bumps / np.linalg.norm(d / [72, 52, 44], axis=1))[:, None]
    i = np.arange((n - 2) * m).reshape(n - 2, m)
    j = np.roll(i, -1, 1)
    top, last, pole = i[0], i[-1] + m, len(d) - 2
    faces = np.concatenate([np.stack(f, -1).reshape(-1, 3) for f in (
        (i, i + m, j + m), (i, j + m, j),
        (np.full(m, pole), top, np.roll(top, -1)), (np.full(m, pole + 1), np.roll(last, -1), last))])
    a, b, c = points[faces.T]
    normals = np.zeros_like(points)
    for corner in faces.T:
        np.add.at(normals, corner, np.cross(b - a, c - a))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    lo, hi = points.min(0), points.max(0)
    return ObjectModel(1, points, normals, faces, (lo + hi) / 2, hi - lo, pdist(points).max(), np.eye(4)[None])


def surface(model, rng, n=40000):
    """Area-weighted points on the faces and their outward normals."""
    a, b, c = model.points[model.faces.T]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    f = rng.choice(len(area), n, p=area / area.sum())
    u, v = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    return (1 - u) * a[f] + u * (1 - v) * b[f] + u * v * c[f], cross[f] / area[f, None]


def visible(rng, surf, T, n):
    """n points of the visible side spread evenly over the silhouette, and their normals."""
    i = rng.integers(len(surf[0]), size=8 * n)
    x, normal = surf[0][i], surf[1][i]
    p = apply(T, x)
    facing = -(p * (normal @ T[:3, :3].T)).sum(1) / np.linalg.norm(p, axis=1)
    seen = np.flatnonzero(rng.random(len(i)) < facing)[:n]
    assert len(seen) == n
    return x[seen], normal[seen]


def view(rng, surf, n=800, z=None):
    """A random pose, n visible points and the zoom of a crop around them."""
    t = [rng.uniform(-150, 150), rng.uniform(-100, 100), rng.uniform(600, 1200) if z is None else z]
    T = se3.make(se3.exp_so3(rng.normal(size=3) * 1.5), t)
    x, _ = visible(rng, surf, T, n)
    return T, x, 1.5 * np.ptp(camera.project(K, apply(T, x)), axis=0).max() / 192


def apply(T, x):
    return x @ T[:3, :3].T + T[:3, 3]


def measure(rng, T, x, zoom, outliers=0.0, size=1.0):
    """Pixels, object coordinates and sigmas with exactly the noise the solver assumes; the last share are wrong points."""
    sigma = size * rng.uniform(1, 6, len(x))
    uv = camera.project(K, apply(T, x)) + rng.normal(size=(len(x), 2)) * 0.5 * size * zoom
    xyz = x + rng.normal(size=x.shape) * sigma[:, None]
    k = int(outliers * len(x))
    if k:
        xyz[-k:] = rng.uniform(x.min(0), x.max(0), (k, 3))
    return uv, xyz, sigma


def near(rng, T, mm=(3, 3, 12), rad=0.05):
    """T disturbed about as much as a RANSAC pose is."""
    R = T[:3, :3]
    return T @ se3.exp(np.r_[R.T @ (rng.normal(size=3) * mm), rng.normal(size=3) * rad])


def monte_carlo(seed, n, outliers=0.0, stated=1.0, size=1.0, inverse=False, **kw):
    """Errors log(T_true^-1 T_est), covariances and poses of n fits, with inverse also Lambda^-1.

    size scales the noise, stated the sigmas given to the solver.
    """
    rng = np.random.default_rng(seed)
    err, cov, pose, plain = np.zeros((n, 6)), np.zeros((n, 6, 6)), np.zeros((n, 4, 4)), np.zeros((n, 6, 6))
    for i in range(n):
        T, x, zoom = view(rng, SURF)
        uv, xyz, sigma = measure(rng, T, x, zoom, outliers, size)
        T_est, L, info = pnp.refine(uv, xyz, stated * sigma, K, near(rng, T), zoom, sigma_px=0.5 * size * stated, **kw)
        err[i], pose[i] = se3.log(se3.inverse(T) @ T_est), T_est
        cov[i], plain[i] = pnp.covariance(info["rows"], xyz[info["kept"]]), np.linalg.inv(L)
    return (err, cov, pose, plain) if inverse else (err, cov, pose)


def report(name, err, cov, pose):
    d2 = calib.nees(err, cov)
    ray = calib.view_frame(pose)[:, 2]
    e, sd = (ray * err[:, :3]).sum(1), np.sqrt(np.einsum("ni,nij,nj->n", ray, cov[:, :3, :3], ray))
    share = {p: round(c["share"], 3) for p, c in calib.coverage(d2, 6).items()}
    print(f"\n{name}: NEES {d2.mean():.2f} +- {d2.std() / len(d2) ** 0.5:.2f}, median {np.median(d2):.2f}, coverage {share}, "
          f"along the ray: mean error {e.mean():.2f} mm, spread {e.std():.2f}, stated {np.sqrt((sd ** 2).mean()):.2f}")
    return d2


MODEL = blob()
SURF = surface(MODEL, np.random.default_rng(1))


def central(f, T, mm=1e-2, rad=1e-4):
    """Central differences of f(T exp(xi)) in the six directions, stacked on the last axis."""
    out = []
    for h, d in zip([mm] * 3 + [rad] * 3, np.eye(6)):
        out.append((f(T @ se3.exp(h * d)) - f(T @ se3.exp(-h * d))) / (2 * h))
    return np.stack(out, -1)


def test_reprojection_jacobian():
    rng = np.random.default_rng(0)
    T, x, zoom = view(rng, SURF, 100)
    uv = camera.project(K, apply(T, x))
    off = uv + rng.normal(size=uv.shape) * 5
    J = pnp.reprojection(off, x, K, T)[1]
    num = central(lambda M: pnp.reprojection(off, x, K, M)[0], T)
    assert np.all(np.abs(J - num).max((0, 1)) < 1e-5 * np.abs(num).max((0, 1)))
    # without noise the solver's rows are the whitened residual and its derivative
    sigma = rng.uniform(1, 6, 100)
    rows = pnp.whitened_rows(uv, x, sigma, K, T, 0.5 * zoom)
    P = camera.project(K, apply(T, x), jac=True)[1]
    C = sigma[:, None, None] ** 2 * P @ np.swapaxes(P, 1, 2) + (0.5 * zoom) ** 2 * np.eye(2)
    info = np.einsum("nki,nkl,nlj->ij", num, np.linalg.inv(C), num)
    assert np.allclose(np.einsum("nki,nkj->ij", rows[..., 1:], rows[..., 1:]), info, rtol=1e-5)


def test_exact_correspondences_give_the_exact_pose():
    rng = np.random.default_rng(1)
    for eiv in (1.0, 0.0):
        for _ in range(20):
            T, x, zoom = view(rng, SURF)
            uv = camera.project(K, apply(T, x))
            T_est, _, info = pnp.refine(uv, x, rng.uniform(1, 6, len(x)), K, near(rng, T), zoom, eiv=eiv)
            e = se3.log(se3.inverse(T) @ T_est)
            assert np.linalg.norm(e[:3]) < 1e-6 and np.linalg.norm(e[3:]) < 1e-8
            assert info["kept"].all()


def test_agrees_with_opencv_when_only_the_pixels_are_noisy():
    rng = np.random.default_rng(2)
    gap, own, other = [], [], []
    for _ in range(100):
        T, x, zoom = view(rng, SURF)
        uv = camera.project(K, apply(T, x)) + rng.normal(size=(len(x), 2))
        T_est, L, _ = pnp.refine(uv, x, np.full(len(x), 1e-3), K, near(rng, T), zoom, sigma_px=1 / zoom)
        rvec, tvec = se3.log_so3(T[:3, :3]).reshape(3, 1), T[:3, 3:].copy()
        _, rvec, tvec = cv2.solvePnP(x, uv, K, None, rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        T_cv = se3.make(se3.exp_so3(rvec.ravel()), tvec.ravel())
        for out, A, B in ((gap, T_cv, T_est), (own, T, T_est), (other, T, T_cv)):
            e = se3.log(se3.inverse(A) @ B)
            out.append(e @ L @ e)
    print(f"\nmean squared Mahalanobis distance: ours to truth {np.mean(own):.2f}, OpenCV to truth {np.mean(other):.2f}, ours to OpenCV {np.mean(gap):.3f}")
    assert np.mean(gap) < 0.5 and np.max(gap) < 3


def test_stated_covariance():
    d2 = report("800 correspondences", *monte_carlo(0, 1000))
    assert abs(d2.mean() - 6) < 0.3
    assert abs(calib.coverage(d2, 6)[0.9]["share"] - 0.9) < 0.02


def test_stated_covariance_with_outliers():
    d2 = report("20 % wrong points", *monte_carlo(1, 300, outliers=0.2))
    assert d2.mean() < 7.5 and d2.max() < 60


def test_linearising_at_the_noisy_point_biases_the_depth():
    ray = []
    for eiv in (0.0, 1.0):
        out = monte_carlo(2, 200, eiv=eiv)
        report(f"eiv = {eiv:g}", *out)
        ray.append((calib.view_frame(out[2])[:, 2] * out[0][:, :3]).sum(1))
    assert ray[0].mean() > 2 and abs(ray[1].mean()) < 3 * ray[1].std() / 200 ** 0.5


def test_scatter_of_the_coordinates_is_not_information():
    # points 12 mm off lengthen the lever arms in J^T J, so Lambda^-1 comes out too small
    err, cov, pose, plain = monte_carlo(5, 400, size=2.0, inverse=True)
    plain, turned = (report(f"noise twice as large, {name}", err, C, pose) for name, C in (("inverse of Lambda", plain), ("covariance()", cov)))
    gain = plain - turned
    assert gain.mean() > 3 * gain.std() / 20 and abs(turned.mean() - 6) < 3 * (12 / 400) ** 0.5


def recalibrated(err, cov, pose):
    """Covariances of the odd trials with the factors fitted on the even ones."""
    table = calib.fit_scales(err[::2], cov[::2], pose[::2], np.ones(len(err[::2]), int))
    return np.stack([table.apply(c, T, 1) for c, T in zip(cov[1::2], pose[1::2])]), table


def test_wrong_sigmas_show_and_are_repaired():
    err, cov, pose = monte_carlo(3, 1000, stated=0.5)
    raw = report("noise twice the stated one", err, cov, pose)
    assert 3 < raw.mean() / 6 < 4.4
    # factors from the medians of 500 fits move the mean by 0.3 (one sigma), so both halves take their turn
    d2 = []
    for turn in (slice(None), slice(None, None, -1)):
        e, c, T = err[turn], cov[turn], pose[turn]
        fixed, table = recalibrated(e, c, T)
        d2.append(report(f"after factors {np.round(table.get(1), 2)}, other half", e[1::2], fixed, T[1::2]))
    assert abs(np.mean(d2) - 6) < 0.5


def correlated_scenes(seed, n, rho):
    """rng, T, pixels, coordinates, sigmas, zoom and cells: one point per cell of the 48-grid with the spreads of measure() and
    coordinate noise that correlates as rho(distance in cells)."""
    lag = np.minimum(np.arange(96), 96 - np.arange(96))
    root = np.sqrt(np.clip(rfft2(rho(np.hypot(lag[:, None], lag))).real, 0, None))
    rng = np.random.default_rng(seed)
    for _ in range(n):
        T, x, zoom = view(rng, SURF, 2500)
        uv, _, sigma = measure(rng, T, x, zoom)
        cell = (np.floor((uv - uv.min(0)) / (4 * zoom)).astype(int) + 6)[:, ::-1]
        first = np.unique(cell[:, 0] * 48 + cell[:, 1], return_index=True)[1]
        uv, x, sigma, cell = uv[first], x[first], sigma[first], cell[first]
        field = irfft2(rfft2(rng.normal(size=(3, 96, 96))) * root)[:, cell[:, 0], cell[:, 1]].T
        yield rng, T, uv, x + sigma[:, None] * field, sigma, zoom, cell


def correlated_fits(seed, n, rho):
    """Errors, poses, and per fit the rows, coordinates and cells used and the whitened residuals and cells at the true pose."""
    err, pose, used, true = np.zeros((n, 6)), np.zeros((n, 4, 4)), [], []
    for i, (rng, T, uv, xyz, sigma, zoom, cell) in enumerate(correlated_scenes(seed, n, rho)):
        T_est, _, info = pnp.refine(uv, xyz, sigma, K, near(rng, T), zoom)
        k = info["kept"]
        err[i], pose[i] = se3.log(se3.inverse(T) @ T_est), T_est
        used.append((info["rows"], xyz[k], cell[k]))
        true.append((pnp.whitened_rows(uv, xyz, sigma, K, T, 0.5 * zoom)[..., 0], cell))
    return err, pose, used, true


def test_covariance_with_the_true_correlation():
    err, pose, used, true = correlated_fits(7, 300, lambda d: np.exp(-d / 4))
    ell = pnp.fit_correlation_length(*zip(*true))
    cov = np.array([pnp.covariance(rows, x, cell=cell, ell=ell) for rows, x, cell in used])
    d2 = report(f"exponential over 4 cells, fitted {ell:.2f}", err, cov, pose)
    assert abs(ell - 4) < 0.4 and abs(d2.mean() - 6) < 0.6
    # the convolution is the double sum
    rows, x, cell = used[0]
    w = pnp.huber_weights(np.linalg.norm(rows[..., 0], axis=1), 2.0)
    A = rows[..., 1:] * w[:, None, None]
    rho = np.exp(-np.linalg.norm(cell[:, None] - cell[None], axis=-1) / ell)
    L, G = pnp.information(rows, 2.0, cell, ell)
    assert np.allclose(G - L, np.einsum("nki,nm,mkj->ij", A, rho - np.eye(len(A)), A), rtol=1e-8)
    assert np.array_equal(pnp.covariance(rows, x, cell=cell), pnp.covariance(rows, x))


def test_correlated_noise():
    err, pose, used, true = correlated_fits(4, 800, lambda d: np.exp(-d * d / 72))
    odd = slice(1, None, 2)
    report("correlated over 6 cells, as if independent", err[odd], np.array([pnp.covariance(rows, x) for rows, x, _ in used[odd]]), pose[odd])
    ell = pnp.fit_correlation_length(*zip(*true[::2]))
    cov = np.array([pnp.covariance(rows, x, cell=cell, ell=ell) for rows, x, cell in used])
    report(f"with the length fitted on the other half, {ell:.1f} cells", err[odd], cov[odd], pose[odd])
    fixed, table = recalibrated(err, cov, pose)
    d2 = report(f"and the factors {np.round(table.get(1), 2)}", err[odd], fixed, pose[odd])
    assert abs(d2.mean() - 6) < 0.6
    assert abs(calib.coverage(d2, 6)[0.9]["share"] - 0.9) < 0.04


def test_ransac_is_a_good_enough_start():
    rng = np.random.default_rng(6)
    for _ in range(50):
        T, x, zoom = view(rng, SURF)
        uv, xyz, sigma = measure(rng, T, x, zoom, outliers=0.2)
        T0, inliers = pnp.ransac(uv, xyz, K, zoom)
        (A, L, _), (B, _, _) = (pnp.refine(uv, xyz, sigma, K, start, zoom) for start in (T0, T))
        gap = se3.log(se3.inverse(A) @ B)
        assert gap @ L @ gap < 1
    again = pnp.ransac(uv, xyz, K, zoom)
    assert np.array_equal(again[0], T0) and np.array_equal(again[1], inliers)
    assert pnp.ransac(uv[:11], xyz[:11], K, zoom) is None
    wrong = rng.uniform(-60, 60, (200, 3))
    assert pnp.ransac(uv[:200], wrong, K, zoom) is None
