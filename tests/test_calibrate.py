import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_pnp import K, MODEL, apply, correlated_scenes
from test_solve import depth_sample

from pose6d import calib, camera, se3
from pose6d.depthfit import depth_noise
from pose6d.estimator import Estimator, read_calibration
from pose6d.solve import Correspondences

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import calibrate


def poses(rng, n):
    return np.stack([se3.make(se3.exp_so3(rng.normal(size=3)), [rng.uniform(-100, 100), rng.uniform(-100, 100), rng.uniform(500, 1500)]) for _ in range(n)])


def test_factors_are_found_at_both_levels():
    rng = np.random.default_rng(20)
    n = 4000
    T, true, sigma = poses(rng, n), (2.0, 1.5, 3.0), 0.002
    A = rng.normal(size=(n, 6, 9)) * np.r_[np.ones(3), 0.01 * np.ones(3)][:, None]
    raw = A @ np.swapaxes(A, 1, 2)
    cov = np.array([calib.with_depth_scale(calib.apply_scales(C, t, true), t, sigma) for C, t in zip(raw, T)])
    err = (np.linalg.cholesky(cov) @ rng.normal(size=(n, 6, 1)))[..., 0]
    f = SimpleNamespace(mode="rgb", obj=np.ones(n, int), T=T, raw=raw, err=err, view=(calib.view_frame(T) @ err[:, :3, None])[..., 0], dist=np.linalg.norm(T[:, :3, 3], axis=1),
                        gross=np.zeros(n, bool))
    for level in (0.5, 0.9):
        found = calibrate.factors(f, {1: sigma}, level)["1:rgb"]
        assert np.allclose(found, true, rtol=0.08)


def test_share_that_views_of_one_instance_have_in_common():
    rng = np.random.default_rng(21)
    instance = np.repeat(np.arange(300), 10)
    x = 0.8 * rng.normal(size=300)[instance] + 0.6 * rng.normal(size=3000)
    assert abs(calibrate.common_share(x, instance) - 0.64) < 0.08
    assert calibrate.common_share(rng.normal(size=3000), instance) < 0.15


def test_gross_failures():
    T = poses(np.random.default_rng(22), 5)
    to_object = np.swapaxes(calib.view_frame(T), 1, 2)
    err = np.zeros((5, 6))
    for i, off in ((1, [30.0, 0, 0]), (2, [0, 0, 0.2 * np.linalg.norm(T[2, :3, 3])])):
        err[i, :3] = to_object[i] @ off
    err[3, 3:], err[4] = [0, 0, 1.0], np.nan
    assert calibrate.gross_failures(err, T, np.full(5, 100.0)).tolist() == [False, True, True, True, True]


def test_simulated_depth_lies_on_the_object_under_the_mask():
    rng = np.random.default_rng(23)
    q, T = rng.uniform(-1, 1, (128, 128, 3)), poses(rng, 1)[0]
    row = {"win": np.array([300.0, 200, 256]), "T_co": T.astype(np.float32), "box": np.array([250, 160, 100, 80], np.float32), "visib": 1.0}
    crop = calibrate.crop_inside(calibrate.detection(row, rng), row["win"])
    assert abs(crop[:2] - [299.5, 199.5]).max() <= 5 and 135 <= crop[2] <= 165
    for visible, low, high in ((0.5, 127, 156), (0.05, 180, 220)):
        box = calibrate.detection(row | {"visib": visible}, rng)
        assert low < box[2] < high and np.isclose(box[3], 0.8 * box[2]) and abs(camera.crop_box(box)[0] - 299.5) <= 5
    assert np.array_equal(calibrate.crop_inside(box, row["win"]), row["win"])
    prob = np.zeros((48, 48))
    prob[:, 24:] = 1
    points = calibrate.sensor_points(row, q, np.ones((128, 128)), prob, crop, MODEL, rng)
    i, j = np.nonzero(np.ones((128, 128)))
    u = 300 + 256 * ((j + 0.5) / 128 - 0.5)
    truth = apply(T, MODEL.center + q[i, j] * MODEL.extents / 2)[(u > crop[0]) & (u < crop[0] + crop[2] / 2) & (abs(200 + 256 * ((i + 0.5) / 128 - 0.5) - crop[1]) < crop[2] / 2)]
    truth = truth[::len(truth) // calibrate.DEPTH_POINTS]
    assert len(points) == len(truth) and np.allclose(camera.project(K, points), camera.project(K, truth), atol=1e-2)
    off = np.array([(calibrate.sensor_points(row, q, np.ones((128, 128)), prob, crop, MODEL, rng) - truth)[:, 2] for _ in range(60)]) / depth_noise(truth[:, 2])
    # the usual spread, and most of it common to neighbours
    assert abs(off.std() - 1) < 0.1 and 2 < off.mean(1).std() ** -2 < 12


def test_crops_are_taken_as_the_estimator_takes_them(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from test_dataset import FakeCache

    from pose6d import infer
    from pose6d.train import cache

    fake = FakeCache(24, ids=(1,))
    index = fake.index
    index["visib"], index["K"], index["T_cw"], index["T_co"] = np.resize([1.0, 0.2], 24), K, np.eye(4), se3.make(np.eye(3), [0, 0, 800.0])

    def predict(net, images, idx):
        """Reads the coordinates from the paint of FakeCache."""
        seen = images.reshape(len(images), 3, 48, 4, 48, 4).mean((3, 5)).transpose(0, 2, 3, 1)
        q = (seen - 127.5) / 120
        return 1.0 * (abs(seen - 60).max(-1) > 3), MODEL.center + q * MODEL.extents / 2, np.full(q.shape[:3], 2.0)

    monkeypatch.setattr(cache, "Cache", lambda folder, scenes: fake)
    monkeypatch.setattr(infer, "load_checkpoint", lambda *a: (SimpleNamespace(obj_ids=[1]), {}))
    monkeypatch.setattr(infer, "predict", predict)
    torch.save({"samples": 1234}, tmp_path / "ckpt.pt")
    order = np.random.default_rng(48).permutation(24)
    ask = tmp_path, tmp_path / "ckpt.pt", 48, 24, {1: MODEL}, tmp_path / "keep.part"
    assert calibrate.samples(*ask, 0) is None
    found, trained = calibrate.samples(*ask, 1)
    assert trained == 1234 and len(found) == 24
    for i, s in zip(order, found):
        # a detection of the whole object is twice as large as the fifth that can be seen, the second look is as close as with all in view
        assert s["closer"] == (index["visib"][i] < 1) and abs(s["corr"].zoom * 192 / (1.5 * index["box"][i][2]) - 1) < 0.12
        x, y, _ = (2 * (s["corr"].xyz - MODEL.center) / MODEL.extents @ fake.turn[i].T).T
        place = index["win"][i][:2] + index["win"][i][2] / 4 * np.stack([x, y], 1)
        assert np.median(np.linalg.norm(s["corr"].uv - place, axis=1)) < s["corr"].zoom and len(s["points"]) > 100
    monkeypatch.setattr(infer, "predict", None)
    assert len(calibrate.samples(*ask, 0)[0]) == 24


def test_result_files_on_the_test_images(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    import run_lmo
    import test_estimator as small

    from pose6d import infer

    depth, (x, y, w, h) = small.rendered()
    windows, cut = [], infer.crop_batch
    monkeypatch.setattr(infer, "crop_batch", lambda *a: windows.append(cut(*a)) or windows[-1])
    monkeypatch.setattr(infer, "predict", lambda *a: tuple(np.stack(m) for m in zip(*map(small.look, windows[-1][1].win))))
    estimator = Estimator(SimpleNamespace(obj_ids=[1]), {1: MODEL})
    estimator.step = 7
    monkeypatch.setattr(Estimator, "load", lambda *a, **k: estimator)
    ims = 3, 4
    for name, value in {"load_models": {1: MODEL}, "load_targets": [{"scene_id": 2, "im_id": i, "obj_id": 1} for i in ims], "read_rgb": np.zeros((*small.SHAPE, 3), np.uint8),
                        "read_depth": depth, "load_detections": {(2, 3): [(1, (x, y, w, h), 0.9)], (2, 4): [(1, (x - w, y - h / 2, 2.5 * w, 2.5 * h), 0.8)]},
                        "load_scene": SimpleNamespace(K=dict.fromkeys(ims, small.SMALL), gt=dict.fromkeys(ims, [(1, small.T)]), info=dict.fromkeys(ims, [{"visib_fract": 0.9}]))}.items():
        monkeypatch.setattr(run_lmo.bop, name, lambda *a, value=value: value)
    torch.save({"samples": 1234}, tmp_path / "ckpt.pt")
    table = json.loads(calib.ScaleTable({(1, "rgb"): (2.0, 2.0, 2.0), (1, "rgbd"): (3.0, 3.0, 3.0)}).to_json())
    (tmp_path / "cal.json").write_text(json.dumps(table | {"ckpt_samples": 1234, "ell": 2.0}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_lmo.py", "--data", str(tmp_path), "--run", "x", "--ckpt", str(tmp_path / "ckpt.pt"), "--depth", "--calibration", str(tmp_path / "cal.json")])
    run_lmo.main()
    shown = capsys.readouterr().out
    assert shown.count("a second look at 1 of 2: add(-s) 1.000 before and 1.000 after") == 4
    for name in ("ours-x", "ours-x-d", "ours-x-raw", "ours-x-d-raw"):
        z = np.load(tmp_path / "results" / f"{name}.npz")
        assert z["ok"].all() and z["recall"].all() and z["closer"].tolist() == [False, True] and z["ckpt_samples"] == 1234
        assert (z["n_depth"] > 0).all() == ("-d" in name) and len((tmp_path / "results" / f"{name}_lmo-test.csv").read_text().splitlines()) == 3
    (tmp_path / "cal.json").write_text(json.dumps(table | {"ckpt_samples": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="99 training samples"):
        run_lmo.main()


def simulated(seed, n):
    """Samples whose coordinates are 4 % too small and have errors correlated over 6 cells."""
    out = []
    for i, (rng, T, uv, xyz, sigma, zoom, cell) in enumerate(correlated_scenes(seed, n, lambda d: np.exp(-d / 6))):
        out.append({"obj": 1, "K": K, "T": T, "place": np.array([10.0 * (i // 4), 0, 0]), "points": depth_sample(rng, T),
                    "corr": Correspondences(uv, MODEL.center + 0.96 * (xyz - MODEL.center), sigma, zoom, cell)})
    return out


def test_calibration_holds_on_other_samples(tmp_path):
    models = {1: MODEL}
    fitted = calibrate.fit(simulated(24, 100), models)
    assert abs(fitted["depth_scale"][1] + 0.04) < 0.01 and 4 < fitted["ell"] < 8 and fitted["depth_neff"] > 100
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(fitted), encoding="utf-8")
    others = simulated(25, 100)
    print(f"\neiv {fitted['eiv']:g}, depth scale {100 * fitted['depth_scale'][1]:.2f} %, ell {fitted['ell']:.1f}, depth points worth {fitted['depth_neff']:.0f}, "
          f"factors {np.round(fitted['scales']['1:rgb'], 2)}")
    for apply_depth_scale, left in ((False, -0.04), (True, 0.0)):
        f = calibrate.Fits(Estimator(None, models, **read_calibration(path, apply_depth_scale)), others)
        share = calib.coverage(calib.nees(f.err, f.cov), 6)[0.9]["share"]
        print(f"left along the ray {100 * np.median(f.ray):+.2f} %, coverage at 90 % on other samples {share:.2f}")
        assert not f.gross.any() and abs(np.median(f.ray) - left) < 0.01 and share > 0.8
