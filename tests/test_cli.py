import json
import runpy
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_bop import write_model, write_scene

from pose6d import Estimate, bop, calib, se3
from pose6d.cli import SIGMA, main

FAKE_TOOLKIT = '''
import argparse, json, pathlib
from bop_toolkit_lib.rendering import renderer
p = argparse.ArgumentParser()
for x in ("num_workers", "renderer_type", "result_filenames", "results_path", "eval_path"):
    p.add_argument("--" + x)
a = p.parse_args()
assert renderer.create_renderer.__name__ == "Raster"
text = (pathlib.Path(a.results_path) / a.result_filenames).read_text()
assert "broken" not in text, "a broken file"
out = pathlib.Path(a.eval_path) / a.result_filenames[:-4]
for kind, n in (("vsd", 100), ("mssd", 10), ("mspd", 10)):
    for i in range(n):
        (out / f"error={kind}_{i}").mkdir()
        (out / f"error={kind}_{i}" / "scores_0.json").write_text(json.dumps({"obj_recalls": {"11": 0.5, "5": i / n}}))
(out / "scores_bop19.json").write_text(json.dumps({"bop19_average_recall": 0.5, "bop19_average_recall_vsd": 0.4,
                                                    "bop19_average_recall_mssd": 0.5, "bop19_average_recall_mspd": 0.6}))
'''


@pytest.fixture
def toy(tmp_path):
    """Four objects standing still, seen by a camera on an arc, and a result file with noisy poses of them."""
    scene, models = tmp_path / "toy" / "test" / "000002", tmp_path / "toy" / "models"
    scene.mkdir(parents=True)
    models.mkdir()
    write_model(models, "ascii", True)
    info = json.loads((models / "models_info.json").read_text())["3"]
    for o in (1, 2, 4):
        shutil.copy(models / "obj_000003.ply", models / f"obj_{o:06d}.ply")
    (models / "models_info.json").write_text(json.dumps({o: info for o in (1, 2, 3, 4)}))

    rng, table = np.random.default_rng(0), calib.EmpiricalTable(dict.fromkeys((1, 2, 3, 4), SIGMA))
    world = {o: se3.make(Rotation.from_rotvec([0.4 * o, -0.2, 0.5]).as_matrix(), [60 * o - 150, 20 * o, 900]) for o in (1, 2, 3, 4)}
    poses, rows = {}, []
    for im in range(12):
        a = np.radians(5 * im - 30)
        T_wc = se3.exp(np.array([900 * np.sin(a), 0, 900 * (1 - np.cos(a)), 0, a, 0]))
        poses[im] = {o: se3.inverse(T_wc) @ T for o, T in world.items()}
        for o, T in poses[im].items():
            T = T @ se3.exp(rng.multivariate_normal(np.zeros(6), table.cov(o, T)))
            rows.append({"scene_id": 2, "im_id": im, "obj_id": o, "score": 0.9, "R": T[:3, :3], "t": T[:3, 3]})
    rows.append({"scene_id": 2, "im_id": 0, "obj_id": 1, "score": 0.1, "R": np.eye(3), "t": np.array([0, 0, 500.0])})
    write_scene(scene, poses)
    bop.write_csv(tmp_path / "noisy_toy-test.csv", rows)
    return tmp_path, poses, rows


def test_fuse(toy, capsys):
    folder, poses, rows = toy
    out = folder / "fused_toy-test.csv"
    assert main(["fuse", str(folder / "noisy_toy-test.csv"), "--data", str(folder), "--out", str(out)]) == 0
    shown = capsys.readouterr().out.splitlines()
    fused = bop.read_csv(out)
    assert [(r["im_id"], r["obj_id"], r["score"]) for r in fused] == [(r["im_id"], r["obj_id"], r["score"]) for r in rows]
    assert np.array_equal(fused[-1]["t"], [0, 0, 500])
    single, after = (np.median([np.linalg.norm(r["t"] - poses[r["im_id"]][r["obj_id"]][:3, 3]) for r in x[:-1]]) for x in (rows, fused))
    print(f"median {single:.1f} mm, fused {after:.1f} mm")
    assert after < 0.6 * single
    assert shown[-2].split() == ["all", "48", f"{single:.1f}", f"{after:.1f}"] and shown[-1] == str(out)


def test_fuse_with_a_table(toy, capsys):
    folder, _, _ = toy
    csv, table, out = folder / "noisy_toy-test.csv", folder / "table.json", folder / "f_toy-test.csv"
    command = ["fuse", str(csv), "--data", str(folder), "--table", str(table), "--out", str(out)]
    table.write_text(calib.EmpiricalTable(dict.fromkeys((1, 2, 3), SIGMA)).to_json())
    assert main(command) == 2 and "the table is for [1, 2, 3]" in capsys.readouterr().err and not out.exists()
    table.write_text("[1, 2]")
    assert main(command) == 2 and '"sigma"' in capsys.readouterr().err
    table.write_text(calib.EmpiricalTable(dict.fromkeys((1, 2, 3, 4), SIGMA)).to_json())
    assert main(command) == 0


def test_fuse_with_a_continuous_symmetry(toy, capsys):
    folder, _, _ = toy
    path = folder / "toy" / "models" / "models_info.json"
    info = json.loads(path.read_text())
    info["2"]["symmetries_continuous"] = [{"axis": [0, 0, 1], "offset": [20, 15, 0]}]
    path.write_text(json.dumps(info))
    command = ["fuse", str(folder / "noisy_toy-test.csv"), "--data", str(folder), "--out", str(folder / "f_toy-test.csv")]
    assert main(command) == 2 and "--continuous-step" in capsys.readouterr().err
    assert main([*command, "--continuous-step", "30"]) == 0


@pytest.fixture
def toolkit(tmp_path):
    lib = tmp_path / "toolkit" / "bop_toolkit_lib"
    (lib / "rendering").mkdir(parents=True)
    (tmp_path / "toolkit" / "scripts").mkdir()
    for name in ("__init__", "common_utils", "config", "inout", "rendering/__init__"):
        (lib / f"{name}.py").touch()
    (lib / "rendering" / "renderer.py").write_text("class Renderer: pass\n")
    (tmp_path / "toolkit" / "scripts" / "eval_bop19_pose.py").write_text(FAKE_TOOLKIT)
    (tmp_path / "toolkit" / "COMMIT").write_text("0123456789\n")
    return tmp_path / "toolkit"


def test_score(tmp_path, toolkit, capsys, monkeypatch):
    monkeypatch.setenv("POSE6D_BOP_TOOLKIT", str(toolkit))
    monkeypatch.delenv("POSE6D_BOP_PYTHON", raising=False)
    (tmp_path / "toy").mkdir()
    csv = tmp_path / "ours_toy-test.csv"
    csv.write_text(bop.HEADER + "\n")
    assert main(["score", str(csv), "--data", str(tmp_path)]) == 0
    assert capsys.readouterr().out == "ours_toy-test AR=0.5000 VSD=0.4000 MSSD=0.5000 MSPD=0.6000\n"
    result = json.loads((tmp_path / "results" / "ours.scores.json").read_text())
    assert result["source"] == "bop_toolkit 0123456" and list(result["per_obj"]) == ["5", "11"]
    assert np.allclose([result["per_obj"]["5"][k] for k in ("ar_vsd", "ar_mssd", "ar")], [0.495, 0.45, 0.465])

    shutil.rmtree(tmp_path / "results")
    monkeypatch.setattr(sys, "argv", ["", str(csv), str(tmp_path)])
    runpy.run_path(str(Path(__file__).parents[1] / "examples" / "score_submission.py"))
    assert capsys.readouterr().out.splitlines() == ["AR 0.500", "  object  5  0.465", "  object 11  0.500"]

    csv = tmp_path / "bad_toy-test.csv"
    csv.write_text("broken")
    assert main(["score", str(csv), "--data", str(tmp_path)]) == 2
    said = capsys.readouterr().err
    assert said.count("\n") == 1 and "AssertionError: a broken file" in said and str(tmp_path / "results" / "bop_eval" / "bad_toy-test" / "toolkit.log") in said


def fake_estimator(image, K, boxes, obj_ids, depth, scores):
    assert image.shape == (6, 8, 3) and image[0, 0].tolist() == [200, 0, 0] and K[0].tolist() == [500, 0, 320] and K[1].tolist() == [0, 510, 240]
    assert depth is None or np.allclose(depth, 900)
    T = se3.make(Rotation.from_rotvec([0.1, 0.2, 0.3]).as_matrix(), [0, 0, 1000])
    cov = calib.EmpiricalTable({5: (2.0, 0.01, np.radians(1.5))}).cov(5, T)
    info = {"mode": "rgb" if depth is None else "rgbd", "calibrated": False}
    return [Estimate(o, T, cov, score=s, info=info) if o == 5 else Estimate(o, T * np.nan, cov * np.nan, False, "no correspondences", 0.0, info)
            for o, s in zip(obj_ids, scores)]


@pytest.fixture
def picture(tmp_path):
    red = np.zeros((6, 8, 3), np.uint8)
    red[..., 2] = 200
    cv2.imwrite(str(tmp_path / "rgb.png"), red)
    cv2.imwrite(str(tmp_path / "depth.png"), np.full((6, 8), 9000, np.uint16))
    (tmp_path / "boxes.json").write_text(json.dumps([{"category_id": 5, "bbox": [1, 1, 4, 4], "score": 0.5}, {"category_id": 1, "bbox": [0, 0, 2, 2]}]))
    write_model(tmp_path, "ascii", True)
    return ["estimate", "--weights", str(tmp_path / "w.pt"), "--models", str(tmp_path), "--image", str(tmp_path / "rgb.png"),
            "--K", "500,510,320,240", "--boxes", str(tmp_path / "boxes.json")]


def test_estimate(tmp_path, picture, capsys, monkeypatch):
    from pose6d.estimator import Estimator

    fake = type("Fake", (), {"net": SimpleNamespace(obj_ids=[1, 5]), "models": {1: None, 5: None}, "__call__": staticmethod(fake_estimator)})()
    monkeypatch.setattr(Estimator, "load", lambda *a: fake)
    assert main(picture) == 0
    shown = capsys.readouterr()
    first, second = map(json.loads, shown.out.splitlines())
    assert "calibration" in shown.err and not first["calibrated"]
    assert first["obj_id"] == 5 and first["ok"] and first["score"] == 0.5 and first["t"] == [0, 0, 1000] and first["mode"] == "rgb"
    assert [first[k] for k in ("sigma_ray_mm", "sigma_lateral_mm", "sigma_rot_deg")] == [10, 2, 1.5]
    assert second == {"obj_id": 1, "ok": False, "score": 0, "reason": "no correspondences"}
    assert main([*picture, "--depth", str(tmp_path / "depth.png"), "--depth-scale", "0.1"]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0])["mode"] == "rgbd"
    monkeypatch.setattr(Estimator, "load", lambda *a: {}["ema"])
    assert main(picture) == 2 and "without 'ema'" in capsys.readouterr().err
    monkeypatch.setattr(Estimator, "load", lambda *a: fake)
    fake.models = {1: None}
    assert main(picture) == 2 and "know [1]" in capsys.readouterr().err


def test_estimate_without_torch(picture, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert main(picture) == 2
    assert "pose6d[torch]" in capsys.readouterr().err


def test_wrong_input_is_one_line(tmp_path, picture, toolkit, capsys, monkeypatch):
    monkeypatch.delenv("POSE6D_BOP_TOOLKIT", raising=False)
    (tmp_path / "toy").mkdir()
    good, short, data = tmp_path / "x_toy-test.csv", tmp_path / "short_toy-test.csv", ["--data", str(tmp_path)]
    good.write_text(bop.HEADER + "\n")
    short.write_text(bop.HEADER + "\n2,1,5,0.9\n")
    (tmp_path / "xtoy.csv").touch()
    (tmp_path / "text.png").write_text("text")
    at = {k: picture.index(k) + 1 for k in ("--image", "--boxes")}
    for command, part in [
        (["score", str(tmp_path / "gone_toy-test.csv"), *data], "gone_toy-test.csv"),
        (["score", str(tmp_path / "xtoy.csv"), *data], "METHOD_DATASET-SPLIT"),
        (["score", str(good), "--data", str(tmp_path / "nowhere")], "no dataset"),
        (["score", str(good), *data], "POSE6D_BOP_TOOLKIT"),
        (["score", str(good), *data, "--toolkit", str(toolkit), "--bop-python", "no-python"], "POSE6D_BOP_PYTHON"),
        (["fuse", str(tmp_path / "gone_toy-test.csv"), *data], "gone_toy-test.csv"),
        (["fuse", str(short), *data], "line 2"),
        (["fuse", str(good), *data], "scene_gt.json"),
        ([*picture[:at["--image"]], str(tmp_path / "text.png"), *picture[at["--image"] + 1:]], "not an image"),
        ([*picture[:at["--boxes"]], str(tmp_path / "models_info.json")], "category_id"),
        ([*picture, "--calibration", str(tmp_path / "boxes.json")], "boxes.json is not a calibration"),
        ([*picture, "--depth", str(tmp_path / "rgb.png")], "(6, 8, 3)"),
    ]:
        assert main(command) == 2, command
        shown = capsys.readouterr()
        assert shown.out == "" and shown.err.count("\n") == 1 and part in shown.err, shown.err


@pytest.mark.parametrize("args, code", [(["--help"], 0), (["score", "--help"], 0), (["fuse", "--help"], 0), (["estimate", "--help"], 0),
                                        ([], 2), (["fuse"], 2), (["estimate", "--K", "1,2,3"], 2)])
def test_usage(args, code, capsys):
    with pytest.raises(SystemExit) as stop:
        main(args)
    assert stop.value.code == code
