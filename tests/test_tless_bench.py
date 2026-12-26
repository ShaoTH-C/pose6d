import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import score_pieces  # noqa: E402
import tless  # noqa: E402
from pose6d import bop, calib, se3  # noqa: E402
from pose6d._bop_raster import depth_map  # noqa: E402
from pose6d.cli import SIGMA  # noqa: E402
from test_bop import CORNERS, FACES, write_model  # noqa: E402

RING = {"symmetries_continuous": [{"axis": [0, 0, 1], "offset": [0, 0, 0]}]}
HALF = np.diag([-1.0, -1, 1, 1])
PLACES = {1: [(0, 0), (30, 0)], 2: [(150, 0)], 3: [(0, 180), (170, 170)]}  # the two of object 1 are closer than their diameter of 50


@pytest.fixture
def toy(tmp_path):
    models = tmp_path / "tless" / "models_eval"
    models.mkdir(parents=True)
    write_model(models, "ascii", True)
    info = json.loads((models / "models_info.json").read_text())["3"]
    for o in (1, 2):
        shutil.copy(models / "obj_000003.ply", models / f"obj_{o:06d}.ply")
    (models / "models_info.json").write_text(json.dumps({1: {**info, **RING}, 2: {**info, "symmetries_discrete": [HALF.ravel().tolist()]}, 3: info}))

    rng, table = np.random.default_rng(0), calib.EmpiricalTable(dict.fromkeys((1, 2, 3), SIGMA))
    rows, targets = [], []
    for scene in (1, 2):
        gt, cameras, visible = {}, {}, {}
        for im in range(5, 65, 5):
            T_wc = se3.make(Rotation.from_euler("xz", [150, 6 * im], degrees=True).as_matrix(), [0, 0, 0])
            T_wc[:3, 3] = [70, 80, 0] - 750 * T_wc[:3, 2]
            T_cw = se3.inverse(T_wc)
            cameras[im] = {"cam_K": [1000, 0, 360, 0, 1000, 270, 0, 0, 1], "depth_scale": 0.1,
                           "cam_R_w2c": T_cw[:3, :3].ravel().tolist(), "cam_t_w2c": T_cw[:3, 3].tolist()}
            gt[im], visible[im] = [], []
            for o, places in PLACES.items():
                targets.append({"scene_id": scene, "im_id": im, "obj_id": o, "inst_count": len(places)})
                for k, (x, y) in enumerate(places):
                    T = T_cw @ se3.make(Rotation.from_euler("z", 40 * k + 10 * o, degrees=True).as_matrix(), [x, y, 0])
                    gt[im].append({"obj_id": o, "cam_R_m2c": T[:3, :3].ravel().tolist(), "cam_t_m2c": T[:3, 3].tolist()})
                    visible[im].append({"visib_fract": 0.9 - 0.1 * k})
                    if o == 2 and rng.random() < 0.5:
                        T = T @ HALF
                    T = T @ se3.exp(rng.multivariate_normal(np.zeros(6), table.cov(o, T)))
                    if o == 3 and im == 30:
                        T[:3, 3] += [90, 0, 0]
                    rows.append({"scene_id": scene, "im_id": im, "obj_id": o, "score": 0.9 - 0.1 * k, "R": T[:3, :3], "t": T[:3, 3], "time": 0.2})
            rows.append({**rows[-1], "score": 0.01, "t": np.array([0, 0, 500.0])})  # more estimates than instances
            gt[im].append({**gt[im][-1], "cam_t_m2c": [0, 0, 500]})  # hidden, not a target
            visible[im].append({"visib_fract": 0.02})
        folder = tmp_path / "tless" / "test_primesense" / f"{scene:06d}"
        folder.mkdir(parents=True)
        for name, content in (("scene_gt", gt), ("scene_camera", cameras), ("scene_gt_info", visible)):
            (folder / f"{name}.json").write_text(json.dumps(content))
    lost = next(r for r in rows if (r["im_id"], r["obj_id"], r["score"]) == (35, 3, 0.9))
    lost["t"] = np.array([1e30, 0, 2e47])
    (tmp_path / "tless" / "test_targets_bop19.json").write_text(json.dumps(targets))
    (tmp_path / "subs").mkdir()
    bop.write_csv(tmp_path / "subs" / "cdpnv2_tless-test.csv", rows)
    (tmp_path / "results" / "fusion").mkdir(parents=True)
    (tmp_path / "results" / "fusion" / "cdpnv2.transfer.json").write_text(json.dumps({
        "table": {"sigma": SIGMA}, "r0": 0.3, "theta0": 0.5, "depth_scale_sigma": 0.02, "floor": [1, 1, 1, 1e-4, 1e-4, 1e-4],
        "cov_scale": 1.5, "cov_scale_3": 1.4, "cov_scale_single": 1.3}))
    return tmp_path


def test_the_whole_table(toy, capsys, monkeypatch):
    run = lambda *more: monkeypatch.setattr(sys, "argv", ["tless.py", "--method", "cdpnv2", "--data", str(toy), *more]) or tless.main()
    with pytest.raises(SystemExit, match="1 scenes are not done"):
        run("--part", "0/2")
    run()
    folder = toy / "results" / "tless"
    out = json.loads((folder / "cdpnv2.json").read_text())
    acc = out["accuracy"]
    assert acc["single"]["targets"] == acc["single"]["answers"] == 2 * 12 * 5
    assert out["verdict"] == "no official scores yet"
    assert acc["default_10"]["t_med"] < 0.7 * acc["single"]["t_med"] and out["difference"]["default_10"]["t_med"][2] < 0
    n_gross = out["gross_windows"]["newest frame gross"]["n"]
    assert n_gross >= 5 and acc["single"]["gross"] == n_gross / 120 and acc["default_10"]["gross"] <= 5 / 120
    assert [out["classes"][c]["accuracy"]["single"]["targets"] for c in tless.CLASSES] == [48, 24, 48]
    assert 0.8 < out["coverage"]["single, default"]["all"]["no_gross"]["6"]["0.9"]["share"] < 1

    z = np.load(folder / "cdpnv2.npz")
    one = z["obj"] == 1
    first = one & (z["track"] == 1)
    assert (z["default_10_terr"][one] < 25).all()  # the neighbours stay apart
    most = lambda rule: max(Counter(zip(z["im"][first], z[rule][first])).values())
    assert most("default_10_instance") == 1 and most("default_10_nearest_instance") == 2
    single, fused = bop.read_csv(toy / "subs" / "cdpnv2_tless-test.csv"), bop.read_csv(folder / "cdpnv2-default10_tless-test.csv")
    key = lambda r: (r["scene_id"], r["im_id"], r["obj_id"], r["score"])
    assert sorted(map(key, fused)) == sorted(key(r) for r in single if r["score"] > 0.1)

    for name, ar in (("cdpnv2", 0.4), ("cdpnv2-default10", 0.5)):
        (folder / f"{name}.scores.json").write_text(json.dumps({**dict.fromkeys(("ar", "ar_vsd", "ar_mssd", "ar_mspd"), ar),
                                                                "per_obj": {"1": {"ar": ar}, "2": {"ar": 1}, "3": {"ar": 0}}}))
    capsys.readouterr()
    run()
    out = json.loads((folder / "cdpnv2.json").read_text())
    assert out["official"]["default10"]["ar"] == 0.5 and "| 0.500 |" in capsys.readouterr().out
    assert out["verdict"] == "carries over" and out["official"]["default10"]["classes"] == {"continuous": 0.5, "discrete": 1, "none": 0}

    monkeypatch.setitem(tless.fusion.OPTION, "still_camera", False)
    constants = toy / "results" / "fusion" / "cdpnv2.transfer.json"
    constants.with_name("cdpnv2-still.transfer.json").write_bytes(constants.read_bytes())
    before = (folder / "cdpnv2.json").read_bytes()
    run("--still-camera")
    still = json.loads((folder / "cdpnv2-still.json").read_text())
    assert (folder / "cdpnv2.json").read_bytes() == before and list(still["official"]) == ["single"]
    assert not np.allclose(np.load(folder / "cdpnv2-still.npz")["default_10_T"], z["default_10_T"])


def test_nearest_instance():
    places = {7: np.zeros(3), 8: np.array([30.0, 0, 0]), 9: np.array([500.0, 0, 0])}
    there = [np.array([1.0, 0, 0]), np.array([90.0, 0, 0])]
    assert tless.assign([7, 8, 9], places, there, 50, False) == {7: 0, 8: 0, 9: None}
    assert tless.assign([7, 8, 9], places, there, 50, True) == {7: 0, 8: None, 9: None}
    assert tless.assign([7, 8, 9], places, there, 70, True) == {7: 0, 8: 1, 9: None}
    assert tless.assign([7], places, [], 50, True) == {7: None}


def mssd(R_e, t_e, R_g, t_g, pts, syms):
    return min(np.linalg.norm(pts @ R_e.T + t_e.T - (pts @ s["R"].T + s["t"].T) @ R_g.T - t_g.T, axis=1).max() for s in syms)


def test_shortcut_over_the_symmetries():
    rng = np.random.default_rng(1)
    pts = rng.normal(0, 30, (3000, 3))
    syms = [{"R": Rotation.from_euler("z", a).as_matrix(), "t": np.zeros((3, 1))} for a in np.linspace(0, 2 * np.pi, 315, endpoint=False)]
    calls = []
    counted = lambda *a: calls.append(1) or mssd(*a)
    for _ in range(5):
        R_e, R_g = Rotation.random(2, random_state=rng.integers(1000)).as_matrix()
        pose = R_e, rng.normal(0, 20, (3, 1)), R_g, np.zeros((3, 1))
        assert score_pieces.best_first(counted)(*pose, pts, syms) == pytest.approx(mssd(*pose, pts, syms), abs=1e-10)
    assert len(calls) < 5 * 100


def test_shortcut_on_a_crop():
    ren = score_pieces.Raster(320, 240)
    ren.mesh[1] = CORNERS, FACES
    K = np.array([[500, 0, 160], [0, 510, 120], [0, 0, 1.0]])
    R, t = Rotation.from_euler("xyz", [20, 30, 40], degrees=True).as_matrix(), np.array([[10.0], [-20], [600]])
    image = ren.render_object(1, R, t, 500, 510, 160, 120)["depth"]
    assert np.array_equal(image, depth_map(CORNERS @ R.T + t.ravel(), FACES, 500, 510, 160, 120, 320, 240)) and (image > 0).sum() > 100

    def rays(*a):  # sums what depends on the pixel position
        depth, K, ren = a[4], a[5], a[10]
        est, gt = (ren.render_object()["depth"] for _ in range(2))
        y, x = np.nonzero((est > 0) & (gt > 0))
        return est.shape, len(y), ((x - K[0, 2]) / K[0, 0]).sum(), ((y - K[1, 2]) / K[1, 1]).sum(), depth[y, x].sum()

    test = np.random.default_rng(0).normal(600, 5, (240, 320))
    args = [R, t, R, t + 3, test, K, 15, [0.1], True, 50, None, 1]
    full = [ren.render_object(1, R, x, 500, 510, 160, 120)["depth"] for x in (t, t + 3)]
    plain = rays(*args[:10], score_pieces.Images(full), 1)
    quick = score_pieces.on_a_crop(rays)(*args[:10], ren, 1)
    assert quick[0][0] < 60 and quick[1] == plain[1] and np.allclose(quick[2:], plain[2:])
