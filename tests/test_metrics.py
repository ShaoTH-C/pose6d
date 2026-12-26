import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from pose6d import bop, metrics

DATA = Path(os.environ.get("POSE6D_DATA", "data"))
RUN = DATA / "results" / "bop_eval" / "cdpnv2-pbr_lmo-test"

K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
HALF_TURN = np.diag([-1.0, -1, 1, 1])
SYMS = np.array([np.eye(4), HALF_TURN])


def pose(rng, z=800):
    T = np.eye(4)
    T[:3, :3] = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
    T[:3, 3] = [*rng.uniform(-100, 100, 2), z]
    return T


def exp(xi):
    x, y, z = xi[3:]
    return expm(np.block([[np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]), xi[:3, None]], [np.zeros((1, 4))]]))


def test_a_plain_shift():
    plate = np.array([[x, y, 0.0] for x in (-40, 0, 40) for y in (-30, 30)])
    T_gt = np.eye(4)
    T_gt[2, 3] = 600
    T_est = T_gt.copy()
    T_est[0, 3] = 3
    one = np.eye(4)[None]
    assert metrics.mssd(T_est, T_gt, plate, one) == pytest.approx(3)
    assert metrics.mspd(T_est, T_gt, K, plate, one) == pytest.approx(3)
    assert metrics.add(T_est, T_gt, plate) == pytest.approx(3)
    assert metrics.adds(T_est, T_gt, plate) == pytest.approx(3)
    T_est[0, 3] = 40
    assert metrics.adds(T_est, T_gt, plate) == pytest.approx(40 / 3)


def test_symmetric_poses_are_equal():
    rng = np.random.default_rng(0)
    half = rng.uniform(-50, 50, (200, 3))
    points = np.concatenate([half, half * [-1, -1, 1]])
    T_gt = pose(rng)
    flipped = T_gt @ HALF_TURN
    assert metrics.mssd(flipped, T_gt, points, SYMS) < 1e-9
    assert metrics.mspd(flipped, T_gt, K, points, SYMS) < 1e-9
    assert metrics.mssd(flipped, T_gt, points, SYMS[:1]) > 50
    assert metrics.adds(flipped, T_gt, points) < 1e-9 < metrics.add(flipped, T_gt, points)


def test_tangent_error_returns_the_perturbation():
    rng = np.random.default_rng(1)
    for size in (1e-7, 1e-4, 1e-2, 0.5):
        for S in SYMS:
            xi = np.concatenate([rng.normal(0, 20, 3), rng.normal(0, size, 3)])
            T_gt = pose(rng)
            assert np.allclose(metrics.tangent_error(T_gt, T_gt @ S @ exp(xi), SYMS), xi, rtol=0, atol=1e-8)


def test_recall_is_strict():
    assert metrics.recall([1, 2, np.inf], [1, 2, 3]).tolist() == pytest.approx([0, 1 / 3, 2 / 3])


@pytest.fixture(scope="module")
def cdpn():
    """Our errors of every scored CDPNv2 estimate next to the ones bop_toolkit wrote."""
    if not (RUN / "scores_bop19.json").exists():
        pytest.skip("score cdpnv2-pbr_lmo-test.csv with benchmarks/score_bop.py first")
    # the toolkit takes the stored matrices as they are, so load_scene and its projection stay out of this
    raw = json.loads((DATA / "lmo/test/000002/scene_gt.json").read_text())
    cam = bop.load_scene(DATA / "lmo/test/000002").K
    models = bop.load_models(DATA / "lmo/models_eval")
    info = json.loads((DATA / "lmo/models_eval/models_info.json").read_text())
    syms = {o: np.array([np.eye(4), *(np.reshape(S, (4, 4)) for S in info[str(o)].get("symmetries_discrete", []))]) for o in models}
    found = {}
    for r in bop.read_csv(DATA / "subs/cdpnv2-pbr_lmo-test.csv"):
        found.setdefault((r["im_id"], r["obj_id"]), []).append(np.block([[r["R"], r["t"][:, None]], [np.eye(4)[3:]]]))
    out = {}
    for kind in ("mssd", "mspd"):
        rows = json.loads((RUN / f"error={kind}_ntop=-1" / "errors_000002.json").read_text())
        ours, theirs = [], []
        for e in rows:
            im, o = e["im_id"], e["obj_id"]
            (gt_id, (value,)), = e["errors"].items()
            g = raw[str(im)][int(gt_id)]
            T_gt = np.block([[np.reshape(g["cam_R_m2c"], (3, 3)), np.reshape(g["cam_t_m2c"], (3, 1))], [np.eye(4)[3:]]])
            T_est = found[im, o][e["est_id"]]
            error = metrics.mssd(T_est, T_gt, models[o].points, syms[o]) if kind == "mssd" else metrics.mspd(T_est, T_gt, cam[im], models[o].points, syms[o])
            ours.append(error / models[o].diameter if kind == "mssd" else error)
            theirs.append(value / models[o].diameter if kind == "mssd" else value)
        out[kind] = np.array(ours), np.array(theirs)
    return out


@pytest.mark.parametrize("kind", ["mssd", "mspd"])
def test_same_errors_as_bop_toolkit(cdpn, kind):
    ours, theirs = cdpn[kind]
    known = np.isfinite(theirs)
    assert known.sum() > 200
    assert np.allclose(ours[known], theirs[known], rtol=1e-6, atol=0)
    # the toolkit writes inf when the pose is off by more than the diameter
    assert (ours[~known] > 0.9).all()


def test_same_average_recall_as_bop_toolkit(cdpn):
    official = json.loads((RUN / "scores_bop19.json").read_text())
    targets = len(bop.load_targets(DATA / "lmo/test_targets_bop19.json"))
    for kind, thresholds in (("mssd", np.arange(0.05, 0.51, 0.05)), ("mspd", np.arange(5, 51, 5))):
        errors = np.full(targets, np.inf)
        errors[:len(cdpn[kind][0])] = cdpn[kind][0]
        assert metrics.recall(errors, thresholds).mean() == pytest.approx(official[f"bop19_average_recall_{kind}"], abs=1e-12)
