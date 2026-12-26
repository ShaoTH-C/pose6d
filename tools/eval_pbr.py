"""Mask, coordinates and pose of a run on cached PBR instances: the check on a held-out scene."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose6d import metrics, se3
from pose6d.bop import load_models
from pose6d.camera import project
from pose6d.infer import SIZE, grid_pixels, load_checkpoint, predict
from pose6d.train.cache import Cache
from pose6d.train.dataset import Crops, Objects, zoom

HOW = {"est": np.sum, "iou": np.mean, "recall": np.mean, "mssd": np.mean}  # the other columns are medians
FORMATS = {"n": "{:5.0f}", "est": "{:5.0f}", "iou": "{:6.3f}", "px": "{:6.2f}", "coord_mm": "{:9.2f}", "center_mm": "{:10.1f}", "sigma_mm": "{:9.2f}", "t_mm": "{:7.1f}", "ray_mm": "{:7.1f}",
           "side_mm": "{:8.1f}", "rot_deg": "{:8.1f}", "recall": "{:7.3f}", "mssd": "{:6.3f}"}


def solve(uv, xyz, K, threshold):
    """Pose from image points and object points by EPnP in RANSAC, None if that fails."""
    if len(uv) < 6:
        return None
    ok, r, t, _ = cv2.solvePnPRansac(xyz, uv, K, None, iterationsCount=150, reprojectionError=threshold, flags=cv2.SOLVEPNP_EPNP)
    return se3.make(cv2.Rodrigues(r)[0], t[:, 0]) if ok else None


def map_errors(prob, xyz, seen, crop, T_gt, K, model):
    """Mask overlap, and how far the predicted points land from their cells under the true pose, in pixels of the crop."""
    found, uv = prob > 0.5, grid_pixels(crop)
    both = found & seen
    p = [T[:3, :3] @ xyz[both].T + T[:3, 3:] for T in T_gt @ model.symmetries]
    off = [np.linalg.norm(project(K, q.T) - uv[both], axis=1) * SIZE / crop[2] for q in p]
    return {"iou": both.sum() / max(1, (found | seen).sum()), "px": min(off, key=lambda d: d.mean()) if both.any() else np.nan}


def pose_errors(T, T_gt, model, points):
    """Errors of an estimate. recall: ADD, for symmetric objects ADD-S, on points below a tenth of the diameter; mssd: the same for MSSD."""
    if T is None:
        return {k: np.nan for k in ("t_mm", "ray_mm", "side_mm", "rot_deg")} | {"recall": False, "mssd": False}
    e = metrics.tangent_error(T_gt, T, model.symmetries)
    twin = T @ se3.inverse(se3.exp(e))  # the equivalent true pose nearest to T
    d, ray = (T - twin)[:3, 3], T_gt[:3, 3] / np.linalg.norm(T_gt[:3, 3])
    mean = (metrics.adds if len(model.symmetries) > 1 else metrics.add)(T, T_gt, points)
    return {"t_mm": np.linalg.norm(d), "ray_mm": abs(d @ ray), "side_mm": np.linalg.norm(d - d @ ray * ray), "rot_deg": np.degrees(np.linalg.norm(e[3:])),
            "recall": mean < 0.1 * model.diameter, "mssd": metrics.mssd(T, T_gt, model.points, model.symmetries) < 0.1 * model.diameter}


def summary(rows):
    out = {"n": len(rows)}
    for key in rows[0]:
        v = np.concatenate([np.atleast_1d(r[key]) for r in rows]).astype(float)
        v = v[np.isfinite(v)]
        out[key] = float(HOW.get(key, np.median)(v)) if len(v) else np.nan
    return out


def report(per_obj, path, **about):
    """Prints one line per object and one for all, and writes them with the rest to path."""
    table = {str(o): summary(rows) for o, rows in per_obj.items() if rows}
    table["all"] = summary([r for rows in per_obj.values() for r in rows])
    cols = list(table["all"])
    print("obj" + "".join(f"{c:>{len(FORMATS[c].format(0)) + 1}}" for c in cols))
    for name, row in table.items():
        print(f"{name:>3}" + "".join(" " + FORMATS[c].format(row[c]) for c in cols))
    path.write_text(json.dumps(about | {"table": table}, indent=1))


def subsets(models, n=2000):
    rng = np.random.default_rng(0)
    return {o: m.points[rng.permutation(len(m.points))[:n]] for o, m in models.items()}


def coordinate_errors(item, xyz, sigma, objects, model):
    k, seen = item["obj"], item["mask"][0] > 0
    maps = objects.sym[k, :objects.n_sym[k]]
    twins = model.center + model.extents / 2 * (np.einsum("sij,jn->sni", maps[..., :3], item["q"][:, seen]) + maps[:, None, :, 3])
    off = np.linalg.norm(xyz[seen] - twins, axis=-1)
    return {"coord_mm": off[off.mean(1).argmin()], "center_mm": np.linalg.norm(twins[0] - model.center, axis=-1), "sigma_mm": sigma[seen]}


def arguments(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--ckpt", type=Path, help="default runs/NAME/ckpt_last.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def main():
    p = arguments(__doc__)
    p.add_argument("--scene", type=int, default=49)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    t0 = time.time()
    cv2.setRNGSeed(0)
    run = a.data / "runs" / a.run
    models = load_models(a.data / "lmo" / "models")
    objects, points = Objects(models), subsets(models)
    data = Crops(Cache(a.data / "cache", [a.scene]), objects)
    net, meta = load_checkpoint(a.ckpt or run / "ckpt_last.pt", a.device)
    per_obj = {o: [] for o in objects.ids}
    pick = np.sort(np.random.default_rng(0).permutation(len(data))[:a.n])
    for lot in np.array_split(pick, max(1, len(pick) // a.batch)):
        items = [data[int(i)] for i in lot]
        maps = predict(net, np.stack([it["image"] for it in items]), [it["obj"] for it in items])
        for i, item, prob, xyz, sigma in zip(lot, items, *maps):
            row, o = data.cache.index[i], objects.ids[item["obj"]]
            K, T_gt, crop = row["K"].astype(float), row["T_co"].astype(float), zoom(row["box"], row["win"].astype(float))
            found = prob > 0.5
            T = solve(grid_pixels(crop)[found], xyz[found], K, 4 * crop[2] / SIZE)
            per_obj[o].append(map_errors(prob, xyz, item["mask"][0] > 0, crop, T_gt, K, models[o]) | coordinate_errors(item, xyz, sigma, objects, models[o])
                              | pose_errors(T, T_gt, models[o], points[o]))
    report(per_obj, run / f"eval_pbr_{a.scene}_{meta['step']}.json", run=a.run, scene=a.scene, step=meta["step"], cfg=meta["cfg"])
    print(f"scene {a.scene}, step {meta['step']}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
