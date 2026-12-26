import numpy as np
from scipy.spatial.transform import Rotation

from pose6d import calib, se3
from pose6d.cli import SIGMA
from pose6d.estimate import Estimate
from pose6d.fuse import Fuser, fuse
from pose6d.symmetry import min_error, relabel

TABLE = calib.EmpiricalTable({1: (3.0, 0.02, 0.03)})
TIGHT = calib.EmpiricalTable({1: (2.0, 0.01, 0.02)})
PLAIN = calib.EmpiricalTable({1: SIGMA})
DEG = np.pi / 180


def unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def look_at(rng, c, target):
    z = (target - c) / np.linalg.norm(target - c)
    x = np.cross(unit(rng), z)
    x /= np.linalg.norm(x)
    return se3.make(np.stack([x, np.cross(z, x), z], 1), c)


class Scene:
    """One object and cameras on an arc around it, angles (rad) measured at the object."""

    def __init__(self, rng, angles, table=TABLE, dist=800.0, shake=1.0):
        self.X = se3.make(Rotation.random(random_state=rng.integers(1 << 30)).as_matrix(), rng.normal(size=3) * 100)
        d0 = unit(rng)
        u = np.cross(d0, unit(rng))
        u /= np.linalg.norm(u)
        p = self.X[:3, 3]
        self.T_wc = np.stack([
            look_at(rng, p + dist * (1 + shake * rng.uniform(-0.1, 0.1)) * (np.cos(a) * d0 + np.sin(a) * u), p + shake * rng.normal(size=3) * 40)
            for a in angles])
        self.T_co = se3.inverse(self.T_wc) @ self.X
        self.cov = np.stack([table.cov(1, T) for T in self.T_co])
        self.L = calib.sqrtm(self.cov)
        self.n = len(angles)
        self.away = (self.T_wc[:, :3, 3] - p).mean(0)
        self.away /= np.linalg.norm(self.away)

    def mix(self, r0, theta0):
        h = (np.swapaxes(self.T_co[:, :3, :3], -1, -2) @ self.T_co[:, :3, 3:])[..., 0]
        u = h / np.linalg.norm(h, axis=1, keepdims=True)
        G = r0 * np.exp(-np.arccos(np.clip(u @ u.T, -1, 1)) / theta0)
        np.fill_diagonal(G, 1.0)
        return np.linalg.cholesky(G)

    def draw(self, rng, beta=0.0, mix=None):
        z = rng.normal(size=(self.n, 6))
        if mix is not None:
            z = mix @ z
        T_co = self.T_co @ se3.exp((self.L @ z[..., None])[..., 0])
        T_co[:, :3, 3] *= 1 + beta
        rays = (np.swapaxes(T_co[:, :3, :3], -1, -2) @ T_co[:, :3, 3:])[..., 0]
        return T_co, self.T_wc @ T_co, rays

    def d2(self, res):
        return calib.nees(se3.log(se3.inverse(res.T_wo) @ self.X), res.cov)


def arc(rng, n, step):
    return (np.arange(n) + rng.uniform(-0.2, 0.2, n)) * step * DEG


def check_consistent(d2, tol_nees=0.3, tol_cov=0.02):
    cov90 = calib.coverage(d2, 6)[0.9]["share"]
    assert abs(d2.mean() - 6) < tol_nees, d2.mean()
    assert abs(cov90 - 0.9) < tol_cov, cov90


def test_a_independent_anisotropic_views():
    rng = np.random.default_rng(0)
    d2, single = [], []
    for _ in range(4):
        sc = Scene(rng, arc(rng, 6, 12))
        for _ in range(500):
            _, Y, _ = sc.draw(rng)
            res = fuse(Y, sc.cov)
            d2.append(sc.d2(res))
            single.append(np.linalg.norm(Y[0, :3, 3] - sc.X[:3, 3]) / np.linalg.norm(res.T_wo[:3, 3] - sc.X[:3, 3]))
    d2 = np.array(d2)
    print("a: nees", d2.mean(), "cov90", calib.coverage(d2, 6)[0.9]["share"], "single/fused err", np.median(single))
    check_consistent(d2)
    assert np.median(single) > 2.0


def test_b_view_correlated_noise():
    rng = np.random.default_rng(1)
    r0, theta0 = 0.5, 0.35
    with_model, without = [], []
    for _ in range(4):
        sc = Scene(rng, arc(rng, 6, 8))
        mix = sc.mix(r0, theta0)
        for _ in range(500):
            _, Y, rays = sc.draw(rng, mix=mix)
            with_model.append(sc.d2(fuse(Y, sc.cov, r0=r0, theta0=theta0, rays=rays)))
            without.append(sc.d2(fuse(Y, sc.cov)))
    with_model, without = np.array(with_model), np.array(without)
    cov_wo = calib.coverage(without, 6)[0.9]["share"]
    print("b: nees", with_model.mean(), "cov90", calib.coverage(with_model, 6)[0.9]["share"],
          "| r0=0 assumed: nees", without.mean(), "cov90", cov_wo)
    check_consistent(with_model)
    assert without.mean() > 8.0 and cov_wo < 0.82


def test_c_common_depth_scale():
    rng = np.random.default_rng(2)
    s = 0.03
    d2, d2_off, z, beta_true, along, along_off, err = [], [], [], [], [], [], []
    for _ in range(4):
        sc = Scene(rng, arc(rng, 4, 20))
        for _ in range(500):
            beta = rng.normal() * s
            _, Y, rays = sc.draw(rng, beta=beta)
            res = fuse(Y, sc.cov, rays=rays, depth_scale_sigma=s)
            off = fuse(Y, sc.cov)
            d2.append(sc.d2(res))
            d2_off.append(sc.d2(off))
            z.append((res.depth_scale - beta) / res.depth_scale_sigma)
            beta_true.append(beta)
            err.append(se3.log(se3.inverse(res.T_wo) @ sc.X) / np.sqrt(np.diag(res.cov)))
            along.append((res.T_wo[:3, 3] - sc.X[:3, 3]) @ sc.away)
            along_off.append((off.T_wo[:3, 3] - sc.X[:3, 3]) @ sc.away)
    d2, d2_off, z, err = np.array(d2), np.array(d2_off), np.array(z), np.array(err)
    slope = np.polyfit(beta_true, along, 1)[0]
    slope_off = np.polyfit(beta_true, along_off, 1)[0]
    beta_cov = np.mean(np.abs(z) < 1.6449)
    print("c: nees", d2.mean(), "cov90", calib.coverage(d2, 6)[0.9]["share"], "beta cov90", beta_cov, "beta z^2", (z ** 2).mean(),
          "| without state: nees", d2_off.mean(), "cov90", calib.coverage(d2_off, 6)[0.9]["share"],
          "| mm of position error per unit beta, with", slope, "without", slope_off,
          "| mean error in sigmas", np.abs(err.mean(0)).max())
    check_consistent(d2)
    assert abs(beta_cov - 0.9) < 0.02 and abs((z ** 2).mean() - 1) < 0.1
    assert np.abs(err.mean(0)).max() < 4 / np.sqrt(len(err))
    assert abs(slope) < 0.25 * abs(slope_off)
    assert d2_off.mean() > 6.3 and calib.coverage(d2_off, 6)[0.9]["share"] < 0.88


def narrow(rng, n, spread):
    """Cameras evenly on an arc of spread degrees, 750 mm from the object; 0 is one camera that takes n frames."""
    sc = Scene(rng, np.linspace(-0.5, 0.5, n) * spread * DEG, table=PLAIN, dist=750.0, shake=0.0)
    if spread == 0:
        for name in ("T_wc", "T_co", "cov", "L"):
            setattr(sc, name, np.repeat(getattr(sc, name)[:1], n, 0))
    return sc


def stated(T_co):
    return np.stack([PLAIN.cov(1, T) for T in T_co])


def test_c_depth_is_averaged_when_the_camera_hardly_moves():
    rng = np.random.default_rng(14)
    for spread in (0, 1, 2, 3, 5):
        fused, mean = [], []
        for _ in range(300):
            sc = narrow(rng, 10, spread)
            T_co, Y, rays = sc.draw(rng)
            ray = sc.X[:3, 3] - sc.T_wc[-1, :3, 3]
            ray /= np.linalg.norm(ray)
            res = fuse(Y, stated(T_co), rays=rays, depth_scale_sigma=0.03, still_camera=True)
            fused.append(abs((res.T_wo[:3, 3] - sc.X[:3, 3]) @ ray))
            mean.append(abs((Y[:, :3, 3].mean(0) - sc.X[:3, 3]) @ ray))
        print(f"c: spread {spread} deg, median depth error {np.median(fused):.2f} mm, plain mean {np.median(mean):.2f} mm")
        assert np.median(fused) < 1.2 * np.median(mean)


def test_c_covariance_is_consistent_when_the_camera_hardly_moves():
    rng = np.random.default_rng(15)
    s = 0.03
    for spread in (0, 5, 15):
        d2, z = [], []
        for _ in range(1200):
            sc = narrow(rng, 6, spread)
            beta = rng.normal() * s
            T_co, Y, rays = sc.draw(rng, beta=beta)
            res = fuse(Y, stated(T_co), rays=rays, depth_scale_sigma=s, still_camera=True)
            d2.append(sc.d2(res))
            z.append((res.depth_scale - beta) / res.depth_scale_sigma)
        d2, z = np.array(d2), np.array(z)
        print(f"c: spread {spread} deg, nees {d2.mean():.2f}, cov90 {calib.coverage(d2, 6)[0.9]['share']:.3f}, beta z^2 {(z ** 2).mean():.2f}")
        check_consistent(d2, 0.4, 0.03)
        assert abs((z ** 2).mean() - 1) < 0.15


def test_c_still_camera_is_off_unless_asked_for():
    rng = np.random.default_rng(16)
    sc = narrow(rng, 6, 0)
    T_co, Y, rays = sc.draw(rng)
    cov = stated(T_co)
    kw = {"rays": rays, "depth_scale_sigma": 0.03}

    def last(**option):
        f = Fuser(**option)
        for T, C, T_wc in zip(T_co, cov, sc.T_wc):
            f.add(Estimate(1, T, C), T_wc)
        return f.T_wo

    assert np.allclose(last(), fuse(Y, cov, **kw).T_wo)
    assert np.allclose(last(still_camera=True), fuse(Y, cov, still_camera=True, **kw).T_wo)
    assert not np.allclose(last(), last(still_camera=True))


def test_d_gross_outliers():
    rng = np.random.default_rng(3)
    d2, all_out, kept, exact = [], [], [], []
    for _ in range(4):
        sc = Scene(rng, arc(rng, 10, 6))
        for _ in range(500):
            _, Y, _ = sc.draw(rng)
            bad = np.zeros(10, bool)
            bad[rng.choice(10, 4, replace=False)] = True
            for k in np.flatnonzero(bad):
                gross = np.concatenate([unit(rng) * rng.uniform(40, 300), unit(rng) * rng.uniform(0.3, 2.8)])
                Y[k] = sc.X @ se3.exp(gross)
            res = fuse(Y, sc.cov)
            all_out.append(not res.inliers[bad].any())
            kept.append(res.inliers[~bad].mean())
            exact.append(np.array_equal(res.inliers, ~bad))
            d2.append(sc.d2(res))
    d2 = np.array(d2)
    print("d: all four rejected", np.mean(all_out), "inliers kept", np.mean(kept), "exact set", np.mean(exact),
          "nees", d2.mean(), "cov90", calib.coverage(d2, 6)[0.9]["share"])
    assert np.mean(all_out) >= 0.99
    assert np.mean(kept) > 0.98
    check_consistent(d2)


def sequence(rng, n, table=TIGHT):
    sc = Scene(rng, arc(rng, n, 9), table=table)
    T_co, _, _ = sc.draw(rng)
    return sc, T_co


def test_e_moved_object_restarts():
    rng = np.random.default_rng(4)
    first, spurious, between, mixed, total = [], 0, 0, 0, 0
    for _ in range(100):
        sc, T_co = sequence(rng, 20)
        jump = se3.make(np.eye(3), unit(rng) * 50.0)
        A, B = sc.X[:3, 3], (jump @ sc.X)[:3, 3]
        T_co[10:] = se3.inverse(sc.T_wc[10:]) @ jump @ sc.T_wc[10:] @ T_co[10:]
        f = Fuser(window=10, restart_after=2, depth_scale_sigma=0.0)
        hits = []
        for k in range(20):
            f.add(Estimate(1, T_co[k], sc.cov[k]), sc.T_wc[k])
            assert f.ok
            if f.moved:
                hits.append(k)
            total += 1
            between += 0.25 < (f.T_wo[:3, 3] - A) @ (B - A) / 2500.0 < 0.75
            frames = np.arange(k + 1)[-len(f.inliers):][f.inliers]
            mixed += (frames < 10).any() and (frames >= 10).any()
            if k >= 13:
                assert np.linalg.norm(f.T_wo[:3, 3] - B) < 20.0
        first.append(hits[0] if hits else -1)
        spurious += len(hits) - (1 if hits else 0)
    first = np.array(first)
    print("e: restart at frame 11 in", np.mean(first == 11), "of sequences, by frame 12 in", np.mean((first >= 11) & (first <= 12)),
          "| extra restarts", spurious, "| inlier sets mixing both places", mixed, "| poses in the middle half of the way", between, "of", total)
    assert np.mean(first == 11) >= 0.97
    assert np.all((first >= 11) & (first <= 13))
    assert spurious == 0
    assert mixed == 0
    assert between <= 2


def test_e_one_stray_outlier_causes_no_restart():
    rng = np.random.default_rng(5)
    for _ in range(100):
        sc, T_co = sequence(rng, 20)
        gross = np.concatenate([unit(rng) * rng.uniform(40, 300), unit(rng) * rng.uniform(0.3, 2.8)])
        T_co[10] = T_co[10] @ se3.exp(gross)
        f = Fuser(window=10, restart_after=2, depth_scale_sigma=0.0)
        for k in range(20):
            f.add(Estimate(1, T_co[k], sc.cov[k]), sc.T_wc[k])
            assert f.ok and not f.moved
            if k >= 3:
                assert np.linalg.norm(f.T_wo[:3, 3] - sc.X[:3, 3]) < 20.0
            if k == 10:
                assert not f.inliers[-1] and f.inliers[:-1].sum() >= 8


def test_e_depth_scale_survives_a_restart():
    rng = np.random.default_rng(6)
    sc = Scene(rng, arc(rng, 14, 12), table=calib.EmpiricalTable({1: (0.5, 0.002, 0.005)}))
    T_co, _, _ = sc.draw(rng)
    jump = se3.make(np.eye(3), unit(rng) * 200.0)
    T_co[8:] = se3.inverse(sc.T_wc[8:]) @ jump @ sc.T_wc[8:] @ T_co[8:]
    T_co[:, :3, 3] *= 1.03
    f = Fuser(window=10, restart_after=2, depth_scale_sigma=0.03)
    for k in range(14):
        f.add(Estimate(1, T_co[k], sc.cov[k]), sc.T_wc[k])
        if k == 7:
            before = (f.depth_scale, f.depth_scale_sigma)
            assert abs(before[0] - 0.03) < 4 * before[1] + 1e-3 and before[1] < 0.005
        if k == 9:
            assert f.moved and len(f.inliers) == 2
            assert f.depth_scale_sigma <= before[1] * 1.0001
            assert abs(f.depth_scale - 0.03) < 4 * before[1] + 1e-3
    assert calib.nees(se3.log(se3.inverse(f.T_wo) @ jump @ sc.X), f.cov) < 22.5


def rz(deg):
    return se3.make(Rotation.from_euler("z", deg, degrees=True).as_matrix(), np.zeros(3))


def test_f_mixed_symmetry_labels():
    rng = np.random.default_rng(7)
    syms = np.stack([rz(0), rz(90), rz(180), rz(270)])
    for kw in ({}, {"depth_scale_sigma": 0.03}, {"r0": 0.4, "depth_scale_sigma": 0.03}):
        for _ in range(20):
            sc = Scene(rng, arc(rng, 6, 15))
            _, Y, rays = sc.draw(rng, beta=0.02 if kw else 0.0)
            Y[4] = sc.X @ se3.exp(np.array([80.0, -60, 30, 0.5, 0.2, -0.7]))
            lab = rng.integers(0, 4, 6)
            Ym, covm, raysm = Y.copy(), sc.cov.copy(), rays.copy()
            for k, l in enumerate(lab):
                Ym[k], covm[k] = relabel(Y[k], sc.cov[k], syms[l])
                raysm[k] = syms[l][:3, :3].T @ rays[k]
            a = fuse(Y, sc.cov, symmetries=syms, rays=rays, **kw)
            b = fuse(Ym, covm, symmetries=syms, rays=raysm, **kw)
            plain = fuse(Y, sc.cov, rays=rays, **kw)
            assert np.allclose(a.T_wo, plain.T_wo, atol=1e-9) and np.allclose(a.cov, plain.cov, rtol=1e-9, atol=1e-15)
            e, k = min_error(a.T_wo, b.T_wo, syms)
            assert k == lab[np.flatnonzero(a.inliers)[0]] and np.abs(e).max() < 1e-6
            assert np.allclose(relabel(a.T_wo, a.cov, syms[k])[1], b.cov, rtol=1e-6, atol=1e-12)
            assert np.array_equal(a.inliers, b.inliers) and not a.inliers[4]
            assert abs(a.depth_scale - b.depth_scale) < 1e-9
            assert np.allclose(a.d2[a.inliers], b.d2[b.inliers], rtol=1e-6, atol=1e-9)


def test_g_single_measurement_returns_the_input():
    rng = np.random.default_rng(8)
    sc = Scene(rng, [0.0])
    T_co, Y, rays = sc.draw(rng)
    res = fuse(Y, sc.cov)
    assert res.ok and np.array_equal(res.inliers, [True]) and res.d2[0] < 1e-18
    assert np.allclose(res.T_wo, Y[0], atol=1e-12) and np.allclose(res.cov, sc.cov[0], rtol=1e-12, atol=0)
    assert res.depth_scale == 0.0 and res.depth_scale_sigma == 0.0

    wide = fuse(Y, sc.cov, rays=rays, depth_scale_sigma=0.03)
    h = rays[0]
    assert np.allclose(wide.T_wo, Y[0], atol=1e-9)
    extra = np.zeros((6, 6))
    extra[:3, :3] = 0.03 ** 2 * np.outer(h, h)
    assert np.allclose(wide.cov, sc.cov[0] + extra, rtol=1e-8, atol=1e-12)
    ray = h / np.linalg.norm(h)
    assert np.isclose(ray @ wide.cov[:3, :3] @ ray, ray @ sc.cov[0][:3, :3] @ ray + (0.03 * np.linalg.norm(T_co[0, :3, 3])) ** 2)
    assert np.isclose(wide.depth_scale_sigma, 0.03) and abs(wide.depth_scale) < 1e-12

    f = Fuser(depth_scale_sigma=0.03)
    f.add(Estimate(1, T_co[0], sc.cov[0]), sc.T_wc[0])
    assert f.ok and np.allclose(f.T_wo, Y[0], atol=1e-9) and np.allclose(f.cov, wide.cov)


def test_fuser_bookkeeping():
    rng = np.random.default_rng(9)
    sc = Scene(rng, arc(rng, 12, 10))
    T_co, Y, _ = sc.draw(rng)
    f = Fuser(window=5, min_inliers=3, depth_scale_sigma=0.0)
    assert not f.ok
    f.add(Estimate(1, T_co[0], sc.cov[0], ok=False, reason="ransac"), sc.T_wc[0])
    assert not f.ok and len(f.inliers) == 0
    for k in range(12):
        f.add(Estimate(1, T_co[k], sc.cov[k]), sc.T_wc[k])
        assert f.ok == (k >= 2)
        assert len(f.inliers) == min(k + 1, 5)
    ref = fuse(Y[-5:], sc.cov[-5:])
    assert np.allclose(f.T_wo, ref.T_wo) and np.allclose(f.cov, ref.cov)

    cam = np.diag([4.0, 4.0, 4.0, 1e-4, 1e-4, 1e-4])
    g = Fuser(window=5, depth_scale_sigma=0.0)
    d = Fuser(window=5, depth_scale_sigma=0.0, drift_mm_s=2.0, drift_rad_s=0.01)
    for k in range(5):
        g.add(Estimate(1, T_co[k], sc.cov[k]), sc.T_wc[k], cov_wc=cam)
        d.add(Estimate(1, T_co[k], sc.cov[k]), sc.T_wc[k], stamp=0.5 * k)
    plain = fuse(Y[:5], sc.cov[:5])
    assert np.all(np.linalg.eigvalsh(g.cov - plain.cov) > 0)
    assert np.all(np.linalg.eigvalsh(d.cov - plain.cov) > 0)
    A = se3.adjoint(se3.inverse(T_co[:5]))
    ref = fuse(Y[:5], sc.cov[:5] + A @ cam @ np.swapaxes(A, -1, -2))
    assert np.allclose(g.cov, ref.cov) and np.allclose(g.T_wo, ref.T_wo)


def test_degenerate_inputs():
    res = fuse(np.zeros((0, 4, 4)), np.zeros((0, 6, 6)))
    assert not res.ok and len(res.inliers) == 0
    rng = np.random.default_rng(10)
    sc = Scene(rng, arc(rng, 3, 15))
    _, Y, _ = sc.draw(rng)
    try:
        fuse(Y, sc.cov, r0=0.3)
    except ValueError:
        pass
    else:
        raise AssertionError("r0 > 0 without rays must be refused")


def test_estimate_cov_meas_goes_into_the_fusion():
    rng = np.random.default_rng(11)
    sc = Scene(rng, arc(rng, 5, 15))
    T_co, Y, rays = sc.draw(rng, beta=0.02)
    f, g = Fuser(depth_scale_sigma=0.03), Fuser(depth_scale_sigma=0.03)
    for k in range(5):
        full = calib.with_depth_scale(sc.cov[k], T_co[k], 0.03)
        e = Estimate(1, T_co[k], full, cov_meas=sc.cov[k], depth_scale_sigma=0.03)
        assert np.isclose(np.sqrt(rays[k] @ (full - sc.cov[k])[:3, :3] @ rays[k]) / (rays[k] @ rays[k]), 0.03)
        f.add(e, sc.T_wc[k])
        g.add(Estimate(1, T_co[k], sc.cov[k]), sc.T_wc[k])
    assert np.allclose(f.T_wo, g.T_wo) and np.allclose(f.cov, g.cov)
    ref = fuse(Y, sc.cov, rays=rays, depth_scale_sigma=0.03)
    assert np.allclose(f.T_wo, ref.T_wo) and np.allclose(f.cov, ref.cov)
    before = (f.depth_scale, f.depth_scale_sigma)
    f.reset()
    assert not f.ok and len(f.inliers) == 0
    f.add(e, sc.T_wc[4])
    assert f.ok and len(f.inliers) == 1 and np.isclose(f.depth_scale, before[0]) and f.depth_scale_sigma <= before[1] * 1.0001


def test_common_floor_keeps_the_fused_covariance_consistent():
    rng = np.random.default_rng(12)
    floor = np.diag([9.0, 4.0, 6.0, 4e-4, 9e-4, 2.5e-4])
    Lf = np.sqrt(np.diag(floor))
    with_floor, without = [], []
    for _ in range(4):
        sc = Scene(rng, arc(rng, 8, 10))
        for _ in range(500):
            truth = sc.X.copy()
            sc.X = truth @ se3.exp(Lf * rng.normal(size=6))
            sc.T_co = se3.inverse(sc.T_wc) @ sc.X
            _, Y, _ = sc.draw(rng)
            sc.X = truth
            sc.T_co = se3.inverse(sc.T_wc) @ truth
            res = fuse(Y, sc.cov, floor=floor)
            with_floor.append(sc.d2(res))
            without.append(calib.nees(se3.log(se3.inverse(res.T_wo) @ sc.X), res.cov_model))
            assert np.allclose(res.cov, res.cov_model + floor)
    with_floor, without = np.array(with_floor), np.array(without)
    print("floor: nees", with_floor.mean(), "cov90", calib.coverage(with_floor, 6)[0.9]["share"],
          "| floor left out: nees", without.mean(), "cov90", calib.coverage(without, 6)[0.9]["share"])
    check_consistent(with_floor)
    assert without.mean() > 12 and calib.coverage(without, 6)[0.9]["share"] < 0.6
    one = fuse(Y[:1], sc.cov[:1], floor=floor)
    assert np.allclose(one.cov, sc.cov[0] + floor) and np.allclose(one.T_wo, Y[0])
    f = Fuser(depth_scale_sigma=0.0, floor=floor)
    f.add(Estimate(1, se3.inverse(sc.T_wc[0]) @ Y[0], sc.cov[0]), sc.T_wc[0])
    assert np.allclose(f.cov, f.cov_model + floor)


def test_cov_scale_default_depth_scale_and_constants(tmp_path):
    import json
    rng = np.random.default_rng(13)
    sc = Scene(rng, arc(rng, 5, 15))
    T_co, Y, rays = sc.draw(rng, beta=0.02)
    floor = np.array([4.0, 4.0, 4.0, 1e-4, 1e-4, 1e-4])
    plain = fuse(Y, sc.cov, rays=rays, depth_scale_sigma=0.03, floor=np.diag(floor))
    scaled = fuse(Y, sc.cov, rays=rays, depth_scale_sigma=0.03, floor=np.diag(floor), cov_scale=2.5)
    assert np.allclose(scaled.cov, 2.5 * plain.cov) and np.allclose(scaled.cov_model, plain.cov_model) and np.allclose(scaled.T_wo, plain.T_wo)

    def run(fuser, sigma=0.0):
        for k in range(5):
            fuser.add(Estimate(1, T_co[k], sc.cov[k], depth_scale_sigma=sigma), sc.T_wc[k])
        return fuser

    default = run(Fuser())
    assert np.allclose(default.T_wo, run(Fuser(depth_scale_sigma=0.03)).T_wo) and default.depth_scale_sigma < 0.03
    told = run(Fuser(), sigma=0.06)
    assert np.allclose(told.T_wo, run(Fuser(depth_scale_sigma=0.06)).T_wo) and not np.allclose(told.T_wo, default.T_wo)
    off = run(Fuser(depth_scale_sigma=0), sigma=0.06)
    assert off.depth_scale == 0.0 and np.allclose(off.T_wo, fuse(Y, sc.cov).T_wo)

    constants = {"r0": 0.3, "theta0": 0.8, "depth_scale_sigma": 0.03, "floor": floor.tolist(), "cov_scale": 2.5, "note": "ignored"}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(constants))
    a, b = run(Fuser.from_constants(constants)), run(Fuser.from_constants(path, window=5))
    ref = fuse(Y, sc.cov, rays=rays, r0=0.3, theta0=0.8, depth_scale_sigma=0.03, floor=np.diag(floor), cov_scale=2.5)
    assert np.allclose(a.T_wo, ref.T_wo) and np.allclose(a.cov, ref.cov) and np.allclose(b.cov, ref.cov)
    assert np.allclose(a.cov, 2.5 * (a.cov_model + np.diag(floor)))
