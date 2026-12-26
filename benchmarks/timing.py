"""Time of the solver, the fuser, the network and the whole estimator on LM-O images, in one process with two threads."""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "2")

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose6d import bop, se3
from pose6d.estimate import Estimate
from pose6d.estimator import Estimator
from pose6d.fuse import Fuser
from pose6d.infer import crop_batch, predict

TARGETS = 20


def stats(seconds):
    ms = 1e3 * np.asarray(seconds)
    return {"median": round(float(np.median(ms)), 2), "p10": round(float(np.quantile(ms, 0.1)), 2), "n": len(ms)}


def timed(f, repeats):
    """Statistics of f() without its first call."""
    took = []
    for _ in range(repeats + 1):
        start = time.perf_counter()
        f()
        took.append(time.perf_counter() - start)
    return stats(took[1:])


class Images:
    """LM-O test images with the best default detection of each target."""

    def __init__(self, data):
        self.folder = data / "lmo" / "test" / "000002"
        self.K = bop.load_scene(self.folder).K
        found = bop.load_detections(data / "dets" / "gdrnppdet-pbr_lmo-test.json")
        self.boxes = {}
        for t in bop.load_targets(data / "lmo" / "test_targets_bop19.json"):
            best = max((d for d in found.get((t["scene_id"], t["im_id"]), []) if d[0] == t["obj_id"]), key=lambda d: d[2], default=None)
            if best is not None:
                self.boxes.setdefault(t["im_id"], {})[t["obj_id"]] = best[1]

    def read(self, im):
        return bop.read_rgb(self.folder, im), self.K[im], bop.read_depth(self.folder, im)


def targets(estimator, images):
    """(object, K, correspondences, depth points) of targets spread over images and objects, those that depth can be fitted to."""
    out, ims, objs = [], sorted(images.boxes), sorted(estimator.models)
    for k in range(len(ims)):
        im, o = ims[k * 7 % len(ims)], objs[k % len(objs)]
        if o not in images.boxes[im]:
            continue
        image, K, depth = images.read(im)
        corr, points = estimator.observe(image, K, [images.boxes[im][o]], [o], depth)[0]
        if estimator.pose(o, corr, K, points).info["mode"] == "rgbd":
            out.append((o, K, corr, points))
        if len(out) == TARGETS:
            break
    return out


def solver(estimator, seen, repeats, with_depth):
    """The whole solve and its stages over all targets."""
    took = {"total": []}
    for k in range(repeats + 1):
        for o, K, corr, points in seen:
            start = time.perf_counter()
            est = estimator.pose(o, corr, K, points if with_depth else None)
            spent = {"total": time.perf_counter() - start} | est.info["time_s"]
            for stage, s in spent.items() if k else ():
                took.setdefault(stage, []).append(s)
    return {stage: stats(s) for stage, s in took.items()}


def fuser(repeats):
    """Fuser.add with a full window of 10, a fifth of the poses wrong, correlated views and the depth-scale state."""
    rng = np.random.default_rng(0)
    sd = np.r_[2.0, 2.0, 2.0, np.radians([2.0, 2.0, 2.0])]
    fused = Fuser(window=10, r0=0.5, theta0=0.35, depth_scale_sigma=0.03)
    took = []
    for k in range(10 + repeats):
        T_wc = se3.make(se3.exp_so3([0, 0.05 * k, 0]), [0, 0, 0])
        T_wc[:3, 3] = -T_wc[:3, :3] @ [0, 0, 900.0]
        noise = rng.normal(size=6) * sd * (1 if rng.random() > 0.2 else 40)
        est = Estimate(1, se3.inverse(T_wc) @ se3.exp(noise), np.diag(sd ** 2))
        start = time.perf_counter()
        fused.add(est, T_wc)
        took.append(time.perf_counter() - start)
    return stats(took[10:])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=os.environ.get("POSE6D_DATA"), help="default $POSE6D_DATA")
    p.add_argument("--run", default="r1")
    p.add_argument("--ckpt", type=Path, help="default runs/NAME/ckpt_last.pt")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--quick", action="store_true", help="5 repeats")
    p.add_argument("--out", type=Path, help="default results/timing.json")
    a = p.parse_args()
    if a.data is None:
        p.error("no --data and no $POSE6D_DATA")
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    begin, n, data = time.time(), 5 if a.quick else a.repeats, Path(a.data)
    estimator = Estimator.load(a.ckpt or data / "runs" / a.run / "ckpt_last.pt", data / "lmo" / "models", a.calibration, a.device, any_checkpoint=True)
    images = Images(data)
    seen = targets(estimator, images)
    full = next(im for im, found in images.boxes.items() if len(found) == 8)
    image, K, depth = images.read(full)
    objs, boxes = zip(*images.boxes[full].items())
    crops, index = crop_batch(image, K, boxes)[0], [estimator.net.obj_ids.index(o) for o in objs]

    ms = {f"solve rgb, {len(seen)} targets": solver(estimator, seen, n, False), f"solve rgbd, {len(seen)} targets": solver(estimator, seen, n, True),
          "Fuser.add, window 10": {"total": fuser(4 * n)},
          "network, 1 crop": {"total": timed(lambda: predict(estimator.net, crops[:1], index[:1]), n)},
          "network, 8 crops": {"total": timed(lambda: predict(estimator.net, crops, index), n)},
          "Estimator, 8 objects, rgb": {"total": timed(lambda: estimator(image, K, boxes, objs), n)},
          "Estimator, 8 objects, rgbd": {"total": timed(lambda: estimator(image, K, boxes, objs, depth), n)}}
    print(f"ms, median (10th percentile); {a.device}, 2 threads, {platform.processor()}")
    for name, stages in ms.items():
        print(f"{name:28}" + "  ".join(f"{stage} {s['median']:.1f} ({s['p10']:.1f})" for stage, s in stages.items()))
    out = a.out or data / "results" / "timing.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"cpu": platform.processor(), "device": a.device, "threads": 2, "run": a.run, "step": estimator.step, "repeats": n,
                               "calibrated": a.calibration is not None, "ell": estimator.ell, "ms": ms}, indent=1), encoding="utf-8")
    print(f"{out}, {time.time() - begin:.0f} s")


if __name__ == "__main__":
    main()
