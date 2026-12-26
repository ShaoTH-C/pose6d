"""Poses of a run on the LM-O test images with the default detections: a BOP result file and the errors per object."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_pbr import arguments, map_errors, pose_errors, report, solve, subsets
from pose6d import bop
from pose6d.infer import SIZE, crop_batch, grid_pixels, load_checkpoint, predict


def visible(path, win):
    """The dataset's visible mask at the output cells of a crop."""
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) > 0
    u, v = np.rint(grid_pixels(win)).astype(int).transpose(2, 0, 1)
    inside = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
    return mask[np.clip(v, 0, mask.shape[0] - 1), np.clip(u, 0, mask.shape[1] - 1)] & inside


def main():
    a = arguments(__doc__).parse_args()
    t0 = time.time()
    cv2.setRNGSeed(0)
    run, folder = a.data / "runs" / a.run, a.data / "lmo" / "test" / "000002"
    models, scene = bop.load_models(a.data / "lmo" / "models"), bop.load_scene(folder)
    points = subsets(models)
    detections = bop.load_detections(a.data / "dets" / "gdrnppdet-pbr_lmo-test.json")
    net, meta = load_checkpoint(a.ckpt or run / "ckpt_last.pt", a.device)
    wanted = {}
    for t in bop.load_targets(a.data / "lmo" / "test_targets_bop19.json"):
        wanted.setdefault((t["scene_id"], t["im_id"]), []).append(t["obj_id"])
    rows, per_obj = [], {o: [] for o in sorted(models)}
    for (scene_id, im), targets in sorted(wanted.items()):
        best, K = {}, scene.K[im]
        for o, box, score in detections.get((scene_id, im), []):
            best.setdefault(o, (box, score))
        objs = [o for o in targets if o in best]
        image = bop.read_rgb(folder, im)
        start = time.perf_counter()
        crops, params = crop_batch(image, K, [best[o][0] for o in objs])
        prob, xyz, _ = predict(net, crops, [net.obj_ids.index(o) for o in objs])
        poses = [solve(grid_pixels(w)[p > 0.5], x[p > 0.5], K, 4 * w[2] / SIZE) for w, p, x in zip(params.win, prob, xyz)]
        spent = time.perf_counter() - start
        rows += [{"scene_id": scene_id, "im_id": im, "obj_id": o, "score": best[o][1], "R": T[:3, :3], "t": T[:3, 3], "time": spent} for o, T in zip(objs, poses) if T is not None]
        for o in targets:
            k, T_gt = next((k, T) for k, (obj, T) in enumerate(scene.gt[im]) if obj == o)
            if o not in objs:
                per_obj[o].append({"est": False, "iou": np.nan, "px": np.nan} | pose_errors(None, T_gt, models[o], points[o]))
                continue
            j = objs.index(o)
            seen = visible(folder / "mask_visib" / f"{im:06d}_{k:06d}.png", params.win[j])
            per_obj[o].append({"est": poses[j] is not None} | map_errors(prob[j], xyz[j], seen, params.win[j], T_gt, K, models[o]) | pose_errors(poses[j], T_gt, models[o], points[o]))
    csv = a.data / "results" / f"{a.run}-{meta['step']}_lmo-test.csv"
    csv.parent.mkdir(exist_ok=True)
    bop.write_csv(csv, rows)
    report(per_obj, run / f"eval_lmo_{meta['step']}.json", run=a.run, step=meta["step"], cfg=meta["cfg"])
    print(f"{len(rows)} estimates in {csv}, step {meta['step']}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
