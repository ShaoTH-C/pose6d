import numpy as np

from pose6d import camera

K = np.array([[572.4, 0.0, 325.3], [0.0, 573.6, 242.0], [0.0, 0.0, 1.0]])


def test_project_jacobian_finite_differences():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(50, 3)) * [150, 150, 100] + [0, 0, 800]
    uv, J = camera.project(K, p, jac=True)
    assert uv.shape == (50, 2) and J.shape == (50, 2, 3)
    for i in range(3):
        h = 1e-6 * np.abs(p[:, i]).max()
        d = np.zeros(3)
        d[i] = h
        num = (camera.project(K, p + d) - camera.project(K, p - d)) / (2 * h)
        assert np.abs(J[:, :, i] - num).max() < 1e-6 * np.abs(J).max()


def test_project_backproject_round_trip():
    rng = np.random.default_rng(1)
    p = rng.normal(size=(4, 7, 3)) * [150, 150, 100] + [0, 0, 800]
    uv = camera.project(K, p)
    assert np.abs(camera.backproject(K, uv, p[..., 2]) - p).max() < 1e-9
    assert np.allclose(camera.project(K, [0.0, 0.0, 500.0]), [K[0, 2], K[1, 2]])


def test_crop_maps_the_box_centre_and_edges():
    box = (100, 50, 41, 21)
    cx, cy, side = camera.crop_box(box)
    assert (cx, cy, side) == (120.0, 60.0, 61.5)
    M = camera.crop_matrix(cx, cy, side, out=192)
    to = lambda u, v: M @ [u, v, 1.0]
    assert np.allclose(to(cx, cy), [95.5, 95.5])
    assert np.allclose(to(cx - side / 2, cy - side / 2), [-0.5, -0.5])
    assert np.allclose(to(cx + side / 2, cy + side / 2), [191.5, 191.5])


def test_crop_matrix_agrees_with_warp_affine():
    import cv2
    img = np.zeros((480, 640), np.float32)
    img[200, 300] = 1.0
    M = camera.crop_matrix(300.0, 200.0, 48.0, out=192)
    out = cv2.warpAffine(img, M, (192, 192), flags=cv2.INTER_LINEAR)
    v, u = np.unravel_index(out.argmax(), out.shape)
    assert abs(u - 95.5) <= 0.5 and abs(v - 95.5) <= 0.5


def test_view_basis():
    rng = np.random.default_rng(2)
    t = rng.normal(size=(100, 3)) * [200, 200, 100] + [0, 0, 700]
    B = camera.view_basis(t)
    assert np.abs(B @ np.swapaxes(B, -1, -2) - np.eye(3)).max() < 1e-12
    assert np.allclose(np.linalg.det(B), 1.0)
    assert np.allclose((B @ t[..., None])[..., 0], np.stack([0 * t[:, 0], 0 * t[:, 0], np.linalg.norm(t, axis=1)], -1), atol=1e-9)
    assert np.allclose(camera.view_basis([0.0, 0.0, 5.0]), np.eye(3))
    up = camera.view_basis([0.0, 3.0, 0.0])
    assert np.abs(up @ up.T - np.eye(3)).max() < 1e-12
