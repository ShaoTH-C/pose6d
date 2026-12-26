import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose6d import se3


def unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


ANGLES = [0.0, 1e-12, 1e-9, 1e-6, 1e-3, 9.9e-3, 1.01e-2, 0.3, 1.5, 3.0, np.pi - 1e-3, np.pi - 1e-6, np.pi - 1e-9, np.pi]


@pytest.mark.parametrize("angle", ANGLES)
def test_rotation_matches_scipy(angle):
    rng = np.random.default_rng(1)
    for _ in range(20):
        phi = unit(rng) * angle
        ref = Rotation.from_rotvec(phi).as_matrix()
        R = se3.exp_so3(phi)
        assert np.abs(R - ref).max() < 1e-14
        back = se3.log_so3(ref)
        assert np.abs(se3.exp_so3(back) - ref).max() < 1e-12
        assert abs(np.linalg.norm(back) - angle) < 1e-7
        if angle < np.pi - 1e-5:
            assert np.abs(back - phi).max() < 1e-9 * max(1.0, angle / 1e-3)


@pytest.mark.parametrize("angle", ANGLES)
def test_exp_log_round_trip(angle):
    rng = np.random.default_rng(2)
    for _ in range(20):
        xi = np.concatenate([rng.normal(size=3) * 300, unit(rng) * angle])
        T = se3.exp(xi)
        assert np.abs(se3.exp(se3.log(T)) - T).max() < 1e-9
        assert np.abs(T[:3, :3] @ T[:3, :3].T - np.eye(3)).max() < 1e-14
        if angle < np.pi - 1e-5:
            assert np.abs(se3.log(T) - xi).max() < 1e-7


def test_batched_equals_single():
    rng = np.random.default_rng(3)
    xi = rng.normal(size=(4, 5, 6)) * [50, 50, 50, 0.5, 0.5, 0.5]
    T = se3.exp(xi)
    assert T.shape == (4, 5, 4, 4)
    assert np.allclose(T[2, 3], se3.exp(xi[2, 3]), atol=1e-15)
    assert np.allclose(se3.log(T), xi, atol=1e-10)
    assert np.allclose(se3.inverse(T) @ T, np.eye(4), atol=1e-10)
    assert np.allclose(se3.adjoint(T)[1, 4], se3.adjoint(T[1, 4]), atol=1e-15)


def test_inverse_and_adjoint():
    rng = np.random.default_rng(4)
    for _ in range(50):
        T = se3.exp(rng.normal(size=6) * [100, 100, 100, 1, 1, 1])
        xi = rng.normal(size=6) * [5, 5, 5, 0.2, 0.2, 0.2]
        assert np.abs(se3.inverse(T) - np.linalg.inv(T)).max() < 1e-12
        lhs = T @ se3.exp(xi) @ se3.inverse(T)
        assert np.abs(lhs - se3.exp(se3.adjoint(T) @ xi)).max() < 1e-9
        assert np.abs(se3.adjoint(se3.inverse(T)) @ se3.adjoint(T) - np.eye(6)).max() < 1e-9


@pytest.mark.parametrize("angle", [0.0, 1e-7, 1e-3, 0.02, 0.7, 2.5, 3.1])
def test_left_jacobian_finite_differences(angle):
    rng = np.random.default_rng(5)
    h = 1e-6
    for _ in range(10):
        phi = unit(rng) * angle
        J = se3.left_jacobian(phi)
        num = np.zeros((3, 3))
        Rinv = se3.exp_so3(phi).T
        for i in range(3):
            d = np.zeros(3)
            d[i] = h
            num[:, i] = (se3.log_so3(se3.exp_so3(phi + d) @ Rinv) - se3.log_so3(se3.exp_so3(phi - d) @ Rinv)) / (2 * h)
        assert np.abs(J - num).max() < 1e-6 * max(1.0, np.abs(J).max())
        assert np.abs(se3.left_jacobian_inv(phi) @ J - np.eye(3)).max() < 1e-10


def test_right_perturbation_jacobian_of_a_point():
    # d (T exp(xi) x) / d xi = R [I | -[x]x], the Jacobian the refinement uses
    rng = np.random.default_rng(6)
    h = 1e-6
    for _ in range(10):
        T = se3.exp(rng.normal(size=6) * [200, 200, 200, 1, 1, 1])
        x = rng.normal(size=3) * 50
        J = T[:3, :3] @ np.hstack([np.eye(3), -se3.hat(x)])
        num = np.zeros((3, 6))
        for i in range(6):
            d = np.zeros(6)
            d[i] = h
            num[:, i] = ((T @ se3.exp(d))[:3] @ np.append(x, 1) - (T @ se3.exp(-d))[:3] @ np.append(x, 1)) / (2 * h)
        assert np.abs(J - num).max() < 1e-6 * np.abs(J).max()


def test_project_rotation():
    rng = np.random.default_rng(7)
    R = Rotation.random(random_state=7).as_matrix()
    noisy = R + rng.normal(size=(3, 3)) * 1e-3
    P = se3.project_rotation(noisy)
    assert np.abs(P @ P.T - np.eye(3)).max() < 1e-14
    assert np.linalg.det(P) > 0
    assert np.abs(P - R).max() < 5e-3
    flipped = se3.project_rotation(np.diag([1.0, 1.0, -1.0]))
    assert np.linalg.det(flipped) > 0
