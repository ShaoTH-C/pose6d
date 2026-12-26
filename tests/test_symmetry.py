import numpy as np
from scipy.spatial.transform import Rotation

from pose6d import se3
from pose6d.symmetry import load_symmetries, min_error, relabel


def rz(deg, t=(0.0, 0.0, 0.0)):
    return se3.make(Rotation.from_euler("z", deg, degrees=True).as_matrix(), t)


INFO = {
    "1": {"diameter": 100.0},
    "10": {"symmetries_discrete": [rz(180, (0.3, -0.2, 0.0)).ravel().tolist()]},
    "11": {"symmetries_discrete": [rz(90).ravel().tolist()]},
    12: {"symmetries_discrete": [rz(180).ravel().tolist(), se3.make(np.diag([1.0, -1.0, -1.0]), [0, 0, 0]).ravel().tolist()]},
}


def test_load_symmetries_closes_the_group():
    assert load_symmetries(INFO, 1).shape == (1, 4, 4)
    for obj, size in ((10, 2), (11, 4), (12, 4)):
        S = load_symmetries(INFO, obj)
        assert S.shape == (size, 4, 4)
        assert np.array_equal(S[0], np.eye(4))
        for A in S:
            for B in S:
                assert min(np.abs(A @ B - C).max() for C in S) < 1e-9
            assert min(np.abs(se3.inverse(A) - C).max() for C in S) < 1e-9


def test_symmetric_pose_gives_zero_error():
    rng = np.random.default_rng(0)
    S = load_symmetries(INFO, 11)
    for k in range(len(S)):
        T = se3.exp(rng.normal(size=6) * [300, 300, 300, 1, 1, 1])
        e, j = min_error(T, T @ S[k], S)
        assert j == k and np.abs(e).max() < 1e-9


def test_min_error_is_the_smallest_and_matches_plain_log():
    rng = np.random.default_rng(1)
    S = load_symmetries(INFO, 12)
    for _ in range(20):
        T = se3.exp(rng.normal(size=6) * [300, 300, 300, 1, 1, 1])
        xi = rng.normal(size=6) * [3, 3, 3, 0.05, 0.05, 0.05]
        k = rng.integers(len(S))
        e, j = min_error(T, T @ S[k] @ se3.exp(xi), S)
        assert j == k and np.abs(e - xi).max() < 1e-9
    e, j = min_error(T, T @ se3.exp(xi))
    assert j == 0 and np.abs(e - xi).max() < 1e-9


def test_relabel_keeps_the_distribution():
    rng = np.random.default_rng(2)
    S = load_symmetries(INFO, 10)[1]
    T = se3.exp(rng.normal(size=6) * [300, 300, 300, 1, 1, 1])
    A = rng.normal(size=(6, 6)) * [[1], [1], [1], [0.01], [0.01], [0.01]]
    cov = A @ A.T
    T2, cov2 = relabel(T, cov, S)
    assert np.allclose(T2, T @ S)
    xi = rng.multivariate_normal(np.zeros(6), cov, size=200)
    moved = se3.log(se3.inverse(T2) @ (T @ se3.exp(xi) @ S))
    d2 = np.einsum("ni,ij,nj->n", xi, np.linalg.inv(cov), xi)
    d2b = np.einsum("ni,ij,nj->n", moved, np.linalg.inv(cov2), moved)
    assert np.allclose(d2, d2b, rtol=1e-6)
    back = relabel(T2, cov2, se3.inverse(S))
    assert np.allclose(back[0], T) and np.allclose(back[1], cov)


def test_inexact_stored_symmetries():
    # a fitted half turn, 1.5 deg short, as the LM-O glue has it
    S = rz(178.5, (0.4, -0.3, 0.1))
    info = {"11": {"diameter": 175.0, "symmetries_discrete": [S.ravel().tolist()]}}
    syms = load_symmetries(info, 11)
    assert syms.shape == (2, 4, 4) and np.array_equal(syms[0], np.eye(4)) and np.allclose(syms[1], S)
    rng = np.random.default_rng(3)
    T = se3.exp(rng.normal(size=6) * [300, 300, 300, 1, 1, 1])
    xi = rng.normal(size=6) * [2, 2, 2, 0.03, 0.03, 0.03]
    e, k = min_error(T, T @ syms[1] @ se3.exp(xi), syms)
    assert k == 1 and np.abs(e - xi).max() < 1e-9
    A = rng.normal(size=(6, 6)) * [[1], [1], [1], [0.01], [0.01], [0.01]]
    T2, cov2 = relabel(T, A @ A.T, syms[1])
    T3, cov3 = relabel(T2, cov2, se3.inverse(syms[1]))
    assert np.allclose(T3, T) and np.allclose(cov3, A @ A.T)


def test_real_models_info_agrees_with_bop():
    import json
    import os
    from pathlib import Path

    import pytest
    folder = Path(os.environ.get("POSE6D_DATA", "data")) / "lmo" / "models"
    if not (folder / "models_info.json").exists():
        pytest.skip("no LM-O models")
    from pose6d import bop
    info = json.loads((folder / "models_info.json").read_text())
    models = bop.load_models(folder)
    for obj, model in models.items():
        syms = load_symmetries(info, obj)
        assert syms.shape == model.symmetries.shape, obj
        assert np.allclose(syms, model.symmetries, atol=1e-9), obj
    assert len(load_symmetries(info, 10)) == 2 and len(load_symmetries(info, 11)) == 2 and len(load_symmetries(info, 1)) == 1
