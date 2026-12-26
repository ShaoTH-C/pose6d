import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import fusion_published as fp  # noqa: E402
from pose6d import calib, se3  # noqa: E402


def poses(rng, n):
    R = Rotation.random(n, random_state=rng.integers(1 << 30)).as_matrix()
    return se3.make(R, rng.normal(size=(n, 3)) * [100, 100, 50] + [0, 0, 900])


def test_chordal_mean_relabels_to_the_newest():
    rng = np.random.default_rng(0)
    half = se3.make(Rotation.from_euler("z", 178.5, degrees=True).as_matrix(), [0.3, 0.1, 0.0])
    syms = np.stack([np.eye(4), half])
    X = poses(rng, 1)[0]
    Y = X @ se3.exp(rng.normal(size=(6, 6)) * [1, 1, 1, 0.01, 0.01, 0.01])
    mixed = Y.copy()
    mixed[[0, 2, 3]] = mixed[[0, 2, 3]] @ half
    a, b = fp.chordal_mean(Y, syms), fp.chordal_mean(mixed, syms)
    assert np.linalg.norm(se3.log(se3.inverse(X) @ a)[:3]) < 2.0
    assert np.linalg.norm(a[:3, 3] - b[:3, 3]) < 1.0 and np.linalg.norm(se3.log_so3(a[:3, :3].T @ b[:3, :3])) < 0.03


def test_centred_removes_a_per_object_bias():
    rng = np.random.default_rng(1)
    T = poses(rng, 400)
    obj = np.repeat([1, 5], 200)
    table = calib.EmpiricalTable({1: (2.0, 0.01, 0.02), 5: (3.0, 0.02, 0.03)})
    err = np.stack([rng.multivariate_normal(np.zeros(6), table.cov(o, t)) for o, t in zip(obj, T)])
    B = calib.view_frame(T)
    bias = np.where(obj == 1, 0.03, -0.02) * np.linalg.norm(T[:, :3, 3], axis=1)
    biased = err.copy()
    biased[:, :3] += B[:, 2] * bias[:, None]
    out = fp.centred(biased, T, obj)
    assert np.abs(out - err).max() < 6.0 and np.abs((out - err)[:, :3]).mean() < 1.5
    along = (B @ out[:, :3, None])[:, 2, 0] / np.linalg.norm(T[:, :3, 3], axis=1)
    assert abs(np.median(along[obj == 1])) < 1e-9 and abs(np.median(along[obj == 5])) < 1e-9


def test_restart_counts():
    d = {"obj": np.array([1] * 8 + [5] * 4), "track": np.array([0] * 8 + [0] * 4),
         "rest": np.array([0, 0, 0, 1, 1, 1, 1, 2, 0, 0, 0, 0])}
    moved = np.zeros(12, bool)
    moved[[4, 6, 10]] = True
    rows = np.ones(12, bool)
    assert fp.restart_counts(d, moved, rows) == (2, 1, 3, 2)
    assert fp.restart_counts(d, moved, d["obj"] == 5) == (0, 0, 1, 1)
