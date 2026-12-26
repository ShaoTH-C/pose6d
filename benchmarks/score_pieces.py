"""Official BOP scores of a large result file, one scene at a time.

PYTHONPATH=. BOP_PYTHON benchmarks/score_pieces.py CSV --data DIR --out JSON [--part 0/2]
Runs the scripts of bop_toolkit like `pose6d score`, in the toolkit's own interpreter. A finished scene leaves a mark: the same
command goes on where the last one stopped (exit code 3 says that scenes are missing), and several parts can run side by side.
"""
import argparse
import json
import os
import pickle
import runpy
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from pose6d._bop_raster import depth_map
from pose6d.scoring import KINDS, _collect, _commit

VSD = ["--vsd_deltas=hb:15,icbin:15,itodd:5,lm:15,lmo:15,tless:15,tudl:15,ycbv:15", "--vsd_normalized_by_diameter=True",
       "--vsd_taus=" + ",".join(map(str, np.arange(0.05, 0.51, 0.05)))]


def boxed(image):
    """Row and column of the box that holds everything rendered, and the box."""
    y, x = np.flatnonzero(image.any(1)), np.flatnonzero(image.any(0))
    if not len(y):
        return 0, 0, image[:1, :1]
    return y[0], x[0], image[y[0]:y[-1] + 1, x[0]:x[-1] + 1].copy()


class Raster:
    """Stands in for the toolkit's renderer. An estimate is asked for once per instance of its object, the ground truth by every result file."""
    truth = {}

    def __init__(self, width, height, *_, **__):
        self.width, self.height, self.mesh = width, height, {}

    def add_object(self, obj_id, model_path, **_):
        from bop_toolkit_lib import inout
        ply = inout.load_ply(model_path)
        self.mesh[obj_id] = ply["pts"], ply["faces"].astype(int)

    @lru_cache(maxsize=32)
    def _depth(self, obj_id, R, t, *K):
        pts, faces = self.mesh[obj_id]
        return depth_map(pts @ np.frombuffer(R).reshape(3, 3).T + np.frombuffer(t), faces, *K, self.width, self.height)

    def render_object(self, obj_id, R, t, fx, fy, cx, cy):
        return {"depth": self._depth(obj_id, np.asarray(R, float).tobytes(), np.asarray(t, float).tobytes(), fx, fy, cx, cy)}

    def render_truth(self, obj_id, R, t, *K):
        key = obj_id, R.tobytes(), t.tobytes(), K
        if key not in self.truth:
            self.truth[key] = boxed(self.render_object(obj_id, R, t, *K)["depth"])
        return self.truth[key]


class Images:
    def __init__(self, images):
        self.images = iter(images)

    def render_object(self, *_):
        return {"depth": next(self.images)}


def on_a_crop(vsd):
    """The toolkit's vsd on the box that holds both renderings; outside of it nothing is counted."""
    def error(R_e, t_e, R_g, t_g, depth, K, delta, taus, normalized, diameter, ren, obj_id, cost_type="step"):
        camera = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        parts = boxed(ren.render_object(obj_id, R_e, t_e, *camera)["depth"]), ren.render_truth(obj_id, R_g, t_g, *camera)
        y0, x0 = (min(p[k] for p in parts) for k in (0, 1))
        y1, x1 = (max(p[k] + p[2].shape[k] for p in parts) for k in (0, 1))
        images = np.zeros((2, y1 - y0, x1 - x0))
        for image, (y, x, part) in zip(images, parts):
            image[y - y0:y - y0 + part.shape[0], x - x0:x - x0 + part.shape[1]] = part
        K = K - [[0, 0, x0], [0, 0, y0], [0, 0, 0]]
        return vsd(R_e, t_e, R_g, t_g, depth[y0:y1, x0:x1], K, delta, taus, normalized, diameter, Images(images), obj_id, cost_type)
    return error


def best_first(full):
    """The toolkit's mssd or mspd, called for one symmetry at a time in the order of the error on the outermost points.

    That error is a lower bound, so most of the 315 turns of a round object never need all points.
    """
    outer = {}

    def error(R_e, t_e, R_g, t_g, *K, pts, syms):
        if len(syms) < 10:
            return full(R_e, t_e, R_g, t_g, *K, pts, syms)
        if id(pts) not in outer:
            directions = np.random.default_rng(0).normal(size=(3, 300))
            outer[id(pts)] = pts, pts[np.unique((pts @ directions).argmax(0))].T
        few = outer[id(pts)][1]
        A = R_e @ few + t_e
        B = R_g @ (np.array([s["R"] for s in syms]) @ few + np.array([s["t"] for s in syms])) + t_g
        if K:
            A, B = K[0] @ A, K[0] @ B
            A, B = A[:2] / A[2], B[:, :2] / B[:, 2:]
        bound = np.linalg.norm(A - B, axis=1).max(1)
        best = np.inf
        for k in np.argsort(bound):
            if bound[k] >= best:
                break
            best = min(best, full(R_e, t_e, R_g, t_g, *K, pts, [syms[k]]))
        return best
    return lambda *a: error(*a[:-2], pts=a[-2], syms=a[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path)
    ap.add_argument("--data", type=Path, default=os.environ.get("POSE6D_DATA"), required="POSE6D_DATA" not in os.environ)
    ap.add_argument("--toolkit", type=Path, help="default DATA/bop_toolkit")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", default="0/1", metavar="I/N", help="every N-th scene, default all")
    ap.add_argument("--seconds", type=float, default=480, help="starts no further scene after this time, default %(default)s")
    a = ap.parse_args()
    t0 = time.time()
    data, csv = a.data.resolve(), a.csv.resolve()
    toolkit = (a.toolkit or data / "bop_toolkit").resolve()
    evals = data / "results" / "bop_eval"
    folder = evals / csv.stem
    folder.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(toolkit))
    from bop_toolkit_lib import common_utils, config, dataset_params, inout, pose_error
    from bop_toolkit_lib.rendering import renderer
    config.datasets_path = str(data)
    renderer.create_renderer = Raster
    pose_error.vsd, pose_error.mssd, pose_error.mspd = on_a_crop(pose_error.vsd), best_first(pose_error.mssd), best_first(pose_error.mspd)
    inout.load_ply, inout.load_bop_results = lru_cache(None)(inout.load_ply), lru_cache(None)(inout.load_bop_results)

    def run(cmd, _message=""):
        argv, sys.argv = sys.argv, [str(c) for c in cmd[1:]]
        try:
            runpy.run_path(sys.argv[0], run_name="__main__")
        finally:
            sys.argv = argv

    common = [f"--results_path={csv.parent}", f"--eval_path={evals}", f"--result_filenames={csv.name}", "--renderer_type=raster", "--num_workers=1"]
    dataset, split = csv.stem.split("_")[1].split("-")[:2]
    targets = inout.load_json(Path(dataset_params.get_split_params(str(data), dataset, split)["base_path"]) / "test_targets_bop19.json")
    scenes = sorted({t["scene_id"] for t in targets})
    first, step = map(int, a.part.split("/"))
    marks = {(kind, s): folder / f"done_{kind}_{s:06d}" for kind in KINDS for s in scenes}

    def missing():
        return [k for k, m in marks.items() if not m.exists() or m.stat().st_mtime < csv.stat().st_mtime]

    for kind, scene in missing():
        if scene not in scenes[first::step]:
            continue
        if time.time() - t0 > a.seconds:
            break
        t1 = time.time()
        renders = evals / f"truth_{dataset}_{scene:06d}.pkl"
        Raster.truth = pickle.loads(renders.read_bytes()) if kind == "vsd" and renders.exists() else {}
        known = len(Raster.truth)
        only = folder / f"targets_{scene:06d}.json"
        only.write_text(json.dumps([t for t in targets if t["scene_id"] == scene]))
        run(["python", toolkit / "scripts" / "eval_calc_errors.py", "--n_top=-1", f"--error_type={kind}", f"--targets_filename={only}",
             "--max_sym_disc_step=0.01", "--skip_missing=1", *common, *(VSD if kind == "vsd" else [])])
        if len(Raster.truth) > known:
            part = renders.with_suffix(f".{os.getpid()}")
            part.write_bytes(pickle.dumps(Raster.truth))
            part.replace(renders)
        marks[kind, scene].write_text(f"{time.time() - t1:.1f} s\n")
        print(f"PIECE {csv.stem} {kind} {scene} {time.time() - t1:.1f} s", flush=True)
    if missing():
        print(f"PIECE {csv.stem}: {len(missing())} of {len(marks)} pieces missing", flush=True)
        sys.exit(3)

    common_utils.run_subprocess = lambda cmd, message: None if "eval_calc_errors" in str(cmd[1]) else run(cmd, message)
    run(["python", toolkit / "scripts" / "eval_bop19_pose.py", *common])
    seconds = sum(float(m.read_text().split()[0]) for m in marks.values())
    scores = {**_collect(folder), "source": f"bop_toolkit {_commit(toolkit)}", "seconds": round(seconds, 1)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(scores, indent=1))
    print(f"SCORE {csv.stem} AR={scores['ar']:.4f} VSD={scores['ar_vsd']:.4f} MSSD={scores['ar_mssd']:.4f} MSPD={scores['ar_mspd']:.4f}")


if __name__ == "__main__":
    main()
