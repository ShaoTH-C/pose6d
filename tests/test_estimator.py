import ast
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_pnp import K, MODEL, apply
from test_solve import scene as synthetic

from pose6d import calib, camera, se3
from pose6d.estimator import Estimator, closer_box, mask_in_image, read_calibration

SMALL = np.diag([0.25, 0.25, 1]) @ K  # a 160 x 120 camera
SHAPE = (120, 160)
T = se3.make(se3.exp_so3(np.array([0.4, -1.1, 0.7])), [40.0, -25.0, 700.0])


def cast(uv):
    """Object coordinates where the rays through the pixels (N, 2) first meet MODEL, NaN where they miss it."""
    eye, corners = -T[:3, :3].T @ T[:3, 3], MODEL.points[MODEL.faces]
    a, b, c = corners[((corners[:, 0] - eye) * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])).sum(1) < 0].transpose(1, 0, 2)
    ray = camera.backproject(SMALL, uv, np.ones(len(uv))) @ T[:3, :3]
    s, e1, e2 = eye - a, b - a, c - a
    q = np.cross(s, e1)
    det = ray @ np.cross(e2, e1).T
    u, v, far = ray @ np.cross(e2, s).T / det, ray @ q.T / det, (e2 * q).sum(1) / det
    far[(u < 0) | (v < 0) | (u + v > 1) | (far < 0)] = np.inf
    far = far.min(1)
    return np.where(np.isfinite(far)[:, None], eye + np.where(np.isfinite(far), far, 0)[:, None] * ray, np.nan)


def look(win):
    """The maps of a network that makes no error."""
    from pose6d.infer import grid_pixels

    x = cast(grid_pixels(win).reshape(-1, 2))
    return np.where(np.isfinite(x[:, 0]), 0.99, 0.01).reshape(48, 48), np.nan_to_num(x).reshape(48, 48, 3), np.full((48, 48), 2.0)


def rendered():
    """Depth image of MODEL at T and the box around it."""
    v, u = np.mgrid[30:90, 50:130]
    x = cast(np.stack([u.ravel(), v.ravel()], 1).astype(float))
    depth = np.zeros(SHAPE, np.float32)
    depth[30:90, 50:130] = np.nan_to_num(apply(T, x)[:, 2]).reshape(u.shape)
    v, u = np.nonzero(depth)
    return depth, (u.min(), v.min(), np.ptp(u) + 1, np.ptp(v) + 1)


@pytest.fixture(scope="module")
def scene():
    """Depth image, box, window and the network's maps."""
    infer = pytest.importorskip("pose6d.infer")
    depth, box = rendered()
    win = np.array(camera.crop_box(box, infer.PAD))
    return depth, box, win, look(win)


def test_perfect_maps_give_the_exact_pose(scene, monkeypatch):
    from pose6d import infer

    depth, box, _, maps = scene
    asked = []
    monkeypatch.setattr(infer, "predict", lambda net, crops, idx: asked.append((crops.shape, idx)) or tuple(np.stack([m, m]) for m in maps))
    estimator = Estimator(SimpleNamespace(obj_ids=[5, 1]), {1: MODEL})
    image = np.zeros((*SHAPE, 3), np.uint8)
    first, second = estimator(image, SMALL, [box, box], [1, 1], scores=[0.5, 0.25])
    assert asked == [((2, 3, 192, 192), [1, 1])]
    e = se3.log(se3.inverse(T) @ first.T_co)
    assert first.info["mode"] == "rgb" and np.linalg.norm(e[:3]) < 1e-6 and np.linalg.norm(e[3:]) < 1e-8
    assert first.score == 0.5 and second.score == 0.25 and not first.info["calibrated"]
    est = estimator(image, SMALL, [box, box], [1, 1], depth)[0]
    e = se3.log(se3.inverse(T) @ est.T_co)
    print(f"\n{est.info['n_depth']} depth points, error {np.linalg.norm(e[:3]):.3f} mm, {np.degrees(np.linalg.norm(e[3:])):.3f} deg")
    assert est.info["mode"] == "rgbd" and est.info["n_depth"] > 300 and calib.nees(e, est.cov) < 1
    assert estimator(image, SMALL, [], []) == []


def test_a_second_look_goes_closer(scene, monkeypatch):
    from pose6d import infer

    depth, (x, y, w, h), win, _ = scene
    windows, cut = [], infer.crop_batch
    monkeypatch.setattr(infer, "crop_batch", lambda *a: windows.append(cut(*a)) or windows[-1])
    monkeypatch.setattr(infer, "predict", lambda *a: tuple(np.stack(m) for m in zip(*map(look, windows[-1][1].win))))
    estimator, image = Estimator(SimpleNamespace(obj_ids=[1]), {1: MODEL}), np.zeros((*SHAPE, 3), np.uint8)
    whole = (x - w, y - h / 2, 2.5 * w, 2.5 * h)
    found = estimator(image, SMALL, [(x, y, w, h), whole], [1, 1], depth)
    assert [len(c[0]) for c in windows] == [2, 1]
    # as fine as the cells of the first look allow
    assert np.abs(windows[1][1].win[0] - win).max() < 1.5 * 2 * windows[0][1].win[1][2] / 48
    for est in found:
        assert est.info["n_depth"] > 300 and np.linalg.norm(se3.log(se3.inverse(T) @ est.T_co)[:3]) < 0.5
    once = estimator.observe(image, SMALL, [whole], [1], looks=1)[0][0]
    assert once.zoom == 1.5 * 2.5 * max(w, h) / 192 and closer_box(np.zeros((48, 48)), win, whole) is None


def test_mask_in_the_image(scene):
    depth, _, win, maps = scene
    mask = mask_in_image(maps[0], win, SHAPE)
    assert (mask & (depth > 0)).sum() / (mask | (depth > 0)).sum() > 0.9


def test_calibration_file(tmp_path):
    table = calib.ScaleTable({(1, "rgb"): (2.0, 3.0, 1.5)})
    path = tmp_path / "cal.json"
    path.write_text(table.to_json(), encoding="utf-8")
    assert read_calibration(path) == {"scale": table}
    path.write_text(json.dumps(json.loads(table.to_json()) | {"ell": 4.5, "depth_scale_sigma": 0.02, "fit": {}}), encoding="utf-8")
    assert read_calibration(path) == {"scale": table, "ell": 4.5, "depth_scale_sigma": 0.02}
    more = {"eiv": 0.0, "depth_scale": {"1": -0.02}, "depth_scale_sigma": {"1": 0.01}, "depth_neff": 3.0, "ckpt_samples": 500}
    path.write_text(json.dumps(json.loads(table.to_json()) | more), encoding="utf-8")
    known = {"scale": table, "eiv": 0.0, "depth_scale_sigma": {1: 0.01}, "depth_neff": 3.0}
    assert read_calibration(path) == read_calibration(path, ckpt_samples=500) == known
    assert read_calibration(path, apply_depth_scale=True) == known | {"depth_scale": {1: -0.02}}

    torch = pytest.importorskip("torch")
    torch.save({"samples": 600}, tmp_path / "ckpt.pt")
    with pytest.raises(ValueError, match="500 training samples, the checkpoint has 600"):
        Estimator.load(tmp_path / "ckpt.pt", {1: MODEL}, path)
    with pytest.raises(KeyError):  # past the check, and there is no network in the file
        Estimator.load(tmp_path / "ckpt.pt", {1: MODEL}, path, any_checkpoint=True)


def test_depth_scale_undoes_a_shrunk_object():
    corr = synthetic(np.random.default_rng(18))[1]
    small = replace(corr, xyz=MODEL.center + 0.96 * (corr.xyz - MODEL.center), sigma=0.96 * corr.sigma)
    plain = Estimator(None, {1: MODEL}).pose(1, corr, K)
    near = Estimator(None, {1: MODEL}).pose(1, small, K)
    fixed = Estimator(None, {1: MODEL}, depth_scale={1: -0.04}, depth_scale_sigma={1: 0.01}).pose(1, small, K)
    assert np.isclose(np.linalg.norm(near.T_co[:3, 3]) / np.linalg.norm(plain.T_co[:3, 3]), 0.96, atol=2e-3)
    assert np.allclose(fixed.T_co, plain.T_co, atol=1e-6) and np.allclose(fixed.cov_meas, plain.cov, rtol=1e-6)
    assert fixed.depth_scale_sigma == 0.01 and np.allclose(fixed.cov, calib.with_depth_scale(fixed.cov_meas, fixed.T_co, 0.01))


def test_import_does_without_torch():
    folder, todo, seen, foreign = Path(__file__).parents[1] / "pose6d", ["estimator"], set(), set()
    while todo:
        name = todo.pop()
        seen.add(name)
        for node in ast.parse((folder / f"{name}.py").read_text(encoding="utf-8")).body:
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            names = [node.module] if isinstance(node, ast.ImportFrom) and node.module else [a.name for a in node.names]
            own = {n for n in names if (folder / f"{n}.py").exists()}
            todo += own - seen
            foreign |= {n.split(".")[0] for n in names if n not in own}
    assert {"bop", "solve", "pnp", "depthfit"} <= seen and foreign <= {"cv2", "numpy", "scipy"} | sys.stdlib_module_names
