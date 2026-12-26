"""The command pose6d: score a result file, fuse it over views, estimate poses in one image."""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

from . import Estimate, Fuser, __version__, bop, calib, scoring, se3, symmetry

SIGMA = 4.0, 0.02, np.radians(3)  # an EmpiricalTable row for poses that come without a covariance


def score(a):
    s = scoring.score(a.csv, a.data, a.bop_python, a.toolkit)
    print(f"{Path(a.csv).stem} AR={s['ar']:.4f} VSD={s['ar_vsd']:.4f} MSSD={s['ar_mssd']:.4f} MSPD={s['ar_mspd']:.4f}")


def _miss(T_gt, T, syms):
    k = symmetry.min_error(T_gt, T, syms)[1]
    return np.linalg.norm(T[:3, 3] - (T_gt @ syms[k])[:3, 3])


def _fuse_object(rows, scene, model, table, window):
    """Replaces the poses in rows (one object, one row per image) by the fused ones; returns the errors in mm before and after."""
    track = bop.camera_track(scene, leave_out=model.obj_id)
    errors, current = [], None
    for r in sorted(rows, key=lambda r: r["im_id"]):
        k, T_wc = track[r["im_id"]]
        if k != current:
            fuser, current = Fuser(symmetries=model.symmetries, window=window), k
        T = se3.make(se3.project_rotation(r["R"]), r["t"])
        fuser.add(Estimate(model.obj_id, T, table.cov(model.obj_id, T)), T_wc)
        fused = se3.inverse(T_wc) @ fuser.T_wo if fuser.ok else T
        r.update(R=fused[:3, :3], t=fused[:3, 3])
        T_gt = dict(scene.gt[r["im_id"]]).get(model.obj_id)
        if T_gt is not None:
            errors.append([_miss(T_gt, x, model.symmetries) for x in (T, fused)])
    return errors


def _read_table(path):
    try:
        return calib.EmpiricalTable.from_json(Path(path).read_text(encoding="utf-8"))
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError(f'{path} is not {{"sigma": {{"1": [mm sideways, share of the distance along the ray, rad], ...}}}}') from None


def fuse(a):
    csv = Path(a.csv)
    rows = bop.read_csv(csv)
    method, _, name = csv.stem.partition("_")
    dataset, _, split = name.partition("-")
    if not split:
        raise ValueError(f"{csv.name} is not named METHOD_DATASET-SPLIT.csv")
    root = Path(a.data) / dataset
    scene, models = bop.load_scene(root / split / f"{a.scene:06d}"), bop.load_models(root / "models", a.continuous_step)
    table = _read_table(a.table) if a.table else calib.EmpiricalTable(dict.fromkeys(models, SIGMA))
    best = {}
    for r in rows:
        key = r["obj_id"], r["im_id"]
        if r["scene_id"] == a.scene and (key not in best or r["score"] > best[key]["score"]):
            best[key] = r
    objects = sorted({o for o, _ in best})
    if not best or not {im for _, im in best} <= set(scene.gt):
        raise ValueError(f"{csv.name} does not belong to scene {a.scene} of {dataset}")
    if not set(objects) <= set(models) & set(table.sigma):
        raise ValueError(f"{csv.name} has the objects {objects}, the models are {sorted(models)}, the table is for {sorted(table.sigma)}")

    errors = {o: _fuse_object([r for (x, _), r in best.items() if x == o], scene, models[o], table, a.window) for o in objects}
    print("object  frames  single mm  fused mm   (median translation error)")
    for o, e in [*errors.items(), ("all", sum(errors.values(), []))]:
        if e:
            print(f"{o:>6}{len(e):8d}{np.median([x[0] for x in e]):11.1f}{np.median([x[1] for x in e]):10.1f}")
    out = a.out or f"{method}-fused_{name}.csv"
    bop.write_csv(out, rows)
    print(out)


def _line(est):
    out = {"obj_id": int(est.obj_id), "ok": bool(est.ok), "score": round(float(est.score), 4)}
    if not est.ok:
        return {**out, "reason": est.reason}
    B = calib.view_frame(est.T_co)
    C = B @ est.cov[:3, :3] @ B.T
    return {**out, "R": est.T_co[:3, :3].round(6).tolist(), "t": est.T_co[:3, 3].round(3).tolist(),
            "sigma_ray_mm": round(float(C[2, 2] ** 0.5), 3), "sigma_lateral_mm": round(float(np.linalg.eigvalsh(C[:2, :2])[-1] ** 0.5), 3),
            "sigma_rot_deg": round(float(est.sigma_rot_deg()), 3), "mode": est.info["mode"], "calibrated": est.info["calibrated"]}


def estimate(a):
    from .estimator import Estimator, read_calibration

    image = bop._read_image(a.image, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    depth = None
    if a.depth:
        depth = bop._read_image(a.depth, cv2.IMREAD_UNCHANGED).astype(np.float32) * np.float32(a.depth_scale)
        if depth.shape != image.shape[:2]:
            raise ValueError(f"{a.depth} has the shape {depth.shape}, the image {image.shape[:2]}")
    try:
        found = json.loads(Path(a.boxes).read_text(encoding="utf-8"))
        ids, scores = [int(d["category_id"]) for d in found], [float(d.get("score", 1)) for d in found]
        boxes = np.array([d["bbox"] for d in found], float).reshape(len(found), 4)
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError(f'{a.boxes} is not a list of {{"category_id": 1, "bbox": [x, y, w, h], "score": 0.9}}') from None
    if a.calibration:
        try:
            read_calibration(a.calibration)
        except (AttributeError, KeyError, TypeError, ValueError):
            raise ValueError(f"{a.calibration} is not a calibration") from None
    try:
        estimator = Estimator.load(a.weights, a.models, a.calibration, a.device)
    except pickle.UnpicklingError:
        raise ValueError(f"{a.weights} is not a checkpoint") from None
    except KeyError as e:
        raise ValueError(f"{a.weights} is a checkpoint without {e}") from None
    known = set(estimator.net.obj_ids) & set(estimator.models)
    if not set(ids) <= known:
        raise ValueError(f"{a.boxes} has the objects {sorted(set(ids))}, the network and the models know {sorted(known)}")
    lines = [_line(est) for est in estimator(image, a.K, boxes, ids, depth, scores)]
    for x in lines:
        print(json.dumps(x))
    if not all(x.get("calibrated", True) for x in lines):
        print("pose6d: without a calibration the standard deviations are far too small", file=sys.stderr)


def intrinsics(text):
    fx, fy, cx, cy = map(float, text.split(","))
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


def _parser():
    ap = argparse.ArgumentParser(prog="pose6d", description="6D object poses with a covariance.")
    ap.add_argument("--version", action="version", version=f"pose6d {__version__}")
    commands = ap.add_subparsers(metavar="COMMAND", required=True)

    text = "official BOP score of a result file, computed by bop_toolkit"
    p = commands.add_parser("score", help=text, description=text + "; also written to DATA/results/METHOD.scores.json")
    p.add_argument("csv", metavar="CSV", help="METHOD_DATASET-SPLIT.csv in the BOP format")
    scoring.add_options(p)
    p.set_defaults(run=score)

    text = "fuse the single-frame poses of a result file along the camera track"
    p = commands.add_parser("fuse", help=text, description=text + ". The track is the camera poses in scene_camera.json, without them it comes from the ground truth of the other objects. "
                            "One instance per object and image; the best scored row is fused, the others stay as they are.")
    p.add_argument("csv", metavar="CSV", help="METHOD_DATASET-SPLIT.csv in the BOP format")
    p.add_argument("--data", default=os.environ.get("POSE6D_DATA"), required="POSE6D_DATA" not in os.environ,
                   help="folder with the BOP datasets (lmo/...), default $POSE6D_DATA")
    p.add_argument("--scene", type=int, default=2, help="default %(default)s")
    p.add_argument("--window", type=int, default=10, help="views fused at most, default %(default)s")
    p.add_argument("--continuous-step", type=float, metavar="DEG", help="turn a continuous symmetry into turns this far apart; "
                   "without it an object that has one is an error")
    p.add_argument("--table", metavar="FILE", help="JSON of a calib.EmpiricalTable with the errors of the method per object, "
                   "default 4 mm sideways, 2 %% of the distance along the ray and 3 deg for every object")
    p.add_argument("--out", metavar="CSV", help="default METHOD-fused_DATASET-SPLIT.csv in this folder")
    p.set_defaults(run=fuse)

    text = "poses of detected objects in one image, one JSON line each"
    p = commands.add_parser("estimate", help=text, description=text + ": pose (mm), standard deviations along the viewing ray, "
                            "sideways and in rotation (the worst direction of each). Needs torch.")
    p.add_argument("--weights", metavar="CKPT", required=True)
    p.add_argument("--models", metavar="DIR", required=True, help="BOP models folder (obj_*.ply, models_info.json)")
    p.add_argument("--image", metavar="PNG", required=True)
    p.add_argument("--K", type=intrinsics, metavar="fx,fy,cx,cy", required=True)
    p.add_argument("--boxes", metavar="JSON", required=True, help='[{"category_id": 1, "bbox": [x, y, w, h], "score": 0.9}, ...] as in BOP detection files')
    p.add_argument("--depth", metavar="PNG", help="16 bit, registered to the image")
    p.add_argument("--depth-scale", type=float, default=1.0, help="mm per unit of the depth image, default %(default)s")
    p.add_argument("--calibration", metavar="FILE", help="scale factors for the covariance; without them it is not calibrated")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.set_defaults(run=estimate)
    return ap


def main(argv=None):
    a = _parser().parse_args(argv)
    try:
        a.run(a)
    except (OSError, ValueError, RuntimeError, ImportError) as e:
        text = f"{e.strerror}: {e.filename}" if getattr(e, "filename", None) else " ".join(str(e).split())
        print(f"pose6d: {text}" + (", install the extra pose6d[torch]" if isinstance(e, ImportError) else ""), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
