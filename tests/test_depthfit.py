from dataclasses import replace

import numpy as np
from test_pnp import MODEL, SURF, apply, central, view, visible

from pose6d import pnp, se3
from pose6d.depthfit import SurfaceIndex, align_along_rays, depth_noise, depth_terms, point_to_plane

INDEX = SurfaceIndex(MODEL)


def test_point_to_plane_jacobian():
    rng = np.random.default_rng(0)
    T, x, _ = view(rng, SURF, 100)
    p = apply(T, x + rng.normal(size=x.shape) * 3)
    i = rng.integers(len(INDEX.points), size=100)
    y, n = INDEX.points[i], INDEX.normals[i]
    J = point_to_plane(p, T, y, n)[1]
    num = central(lambda M: point_to_plane(p, M, y, n)[0], T)
    assert np.all(np.abs(J - num).max(0) < 1e-5 * np.abs(num).max(0))


def test_terms_are_the_weighted_sums():
    rng = np.random.default_rng(1)
    T, x, _ = view(rng, SURF, 300)
    p = apply(T, x + rng.normal(size=x.shape) * 3)
    L, g, d, s, w = depth_terms(INDEX, p, T, a=3e-6, s_m=1.5, huber=1.0)
    near = INDEX.tree.query(apply(se3.inverse(T), p))[1]
    e, J = point_to_plane(p, T, INDEX.points[near], INDEX.normals[near])
    # an error in z moves a point along its ray, the plane sees the part along the normal
    slope = ((p @ T[:3, :3]) * INDEX.normals[near]).sum(1) / p[:, 2]
    assert np.allclose(s, np.sqrt((3e-6 * p[:, 2] ** 2 * slope) ** 2 + 1.5 ** 2))
    weight = np.minimum(1, 1 / np.maximum(np.abs(e / s), 1e-12))
    assert np.allclose(d, e) and np.allclose(w, weight) and (weight < 1).any()
    assert np.allclose(L, sum(k / v ** 2 * np.outer(j, j) for k, v, j in zip(weight, s, J)))
    assert np.allclose(g, sum(k / v ** 2 * j * r for k, v, j, r in zip(weight, s, J, e)))


def test_normals_point_outward_whatever_the_winding():
    rng = np.random.default_rng(2)
    faces = MODEL.faces.copy()
    turned = rng.random(len(faces)) < 0.3
    faces[turned] = faces[turned][:, ::-1]
    for model in (MODEL, replace(MODEL, faces=faces), replace(MODEL, faces=MODEL.faces[:, ::-1], normals=-MODEL.normals)):
        index = SurfaceIndex(model)
        assert len(index.points) == 20000 and np.allclose(np.linalg.norm(index.normals, axis=1), 1)
        # star-shaped about the origin
        assert ((index.points * index.normals).sum(1) > 0).all()


def test_samples_are_spread_by_area():
    a, b, c = MODEL.points[MODEL.faces.T]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    centre = area @ (a + b + c) / 3 / area.sum()
    assert np.abs(INDEX.points.mean(0) - centre).max() < 4 * INDEX.points.std(0).max() / 20000 ** 0.5
    assert np.array_equal(SurfaceIndex(MODEL).points, INDEX.points)


def test_points_off_the_surface():
    rng = np.random.default_rng(3)
    T, _, _ = view(rng, SURF, z=800.0)
    x, n = visible(rng, SURF, T, 300)
    off = np.zeros(300)
    off[:100], off[100:200] = 40, 8
    _, _, d, s, w = depth_terms(INDEX, apply(T, x + off[:, None] * n), T)
    assert np.isnan(d[:100]).all() and np.isfinite(d[100:]).all() and not w[:100].any() and (s[:100] == depth_noise(0)).all()
    assert np.allclose(d[100:200], 8, atol=0.5) and np.allclose(w[100:200], 2 * s[100:200] / d[100:200])
    assert np.abs(d[200:]).max() < 0.2 and (w[200:] == 1).all()


def test_faces_turned_away_take_no_points():
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    sides = [(0, 2, 6, 4), (1, 3, 7, 5), (0, 1, 5, 4), (2, 3, 7, 6), (0, 1, 3, 2), (4, 5, 7, 6)]
    plate = SurfaceIndex(replace(MODEL, points=corners * [40, 30, 1], normals=corners / 3 ** 0.5, center=np.zeros(3),
                                 faces=np.array([f for a, b, c, d in sides for f in ((a, b, c), (a, c, d))])))
    T = np.diag([1.0, -1, -1, 1])
    T[2, 3] = 700
    seen = plate.facing(T)
    assert (seen.normals == [0, 0, 1]).all() and len(seen.points) == len(seen.tree.data) and len(plate.points) == 20000
    # readings 1.5 mm behind the front of a plate of 2 mm are nearer to its back
    x = np.random.default_rng(6).uniform([-30, -20, -0.5], [30, 20, -0.5], (200, 3))
    assert np.allclose(np.median(depth_terms(plate, apply(T, x), T)[2]), -0.5) and np.allclose(depth_terms(seen, apply(T, x), T)[2], -1.5)


def test_depth_alone_pulls_a_small_offset_back():
    rng = np.random.default_rng(4)
    for _ in range(10):
        T, _, _ = view(rng, SURF)
        x, _ = visible(rng, SURF, T, 2000)
        p = apply(T, x)

        def terms(M):
            L, g, d, s, _ = depth_terms(INDEX, p, M)
            return pnp.huber_cost(np.abs(np.nan_to_num(d, nan=15.0)) / s, 2.0).sum(), g, L, L

        start = T @ se3.exp(rng.normal(size=6) * [3, 3, 3, 0.03, 0.03, 0.03])
        e = se3.log(se3.inverse(T) @ pnp.gauss_newton(terms, start, max_iter=30)[0])
        assert np.linalg.norm(e[:3]) < 0.2 and np.linalg.norm(e[3:]) < 0.005


def test_alignment_along_the_rays_bridges_what_matching_cannot():
    rng = np.random.default_rng(5)
    for true in (0.9, 0.97, 1.0, 1.03, 1.1):
        T, _, _ = view(rng, SURF)
        p = apply(T, visible(rng, SURF, T, 300)[0])
        off = T.copy()
        off[:3, 3] *= true
        assert abs(align_along_rays(INDEX, p, off)[2, 3] / T[2, 3] - 1) < 0.01
