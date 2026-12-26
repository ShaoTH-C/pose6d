"""The estimator on the LM-O test images with the default detections: BOP result files, the errors with their covariances, tables.

With --depth the RGB results are written as well, with --calibration also the uncalibrated ones, as NAME-raw.
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibrate import gross_failures

from pose6d import bop, calib, metrics
from pose6d.camera import crop_box
from pose6d.estimator import Estimator, read_calibration

COLUMNS = "obj targets   est    ok  ray_mm  bias_mm  side_mm  rot_deg  add(-s)  sd_ray  sd_side  sd_rot    d2/6   50 %   90 %   99 %  gross"


def observed(data, ckpt, models, device, keep, minutes):
    """Every target as the network sees it. It runs once per checkpoint, keep holds the result. None if the time ran out."""
    kept = pickle.loads(keep.read_bytes()) if keep.exists() else {"images": 0, "rows": []}
    wanted = {}
    for t in bop.load_targets(data / "lmo" / "test_targets_bop19.json"):
        wanted.setdefault((t["scene_id"], t["im_id"]), []).append(t["obj_id"])
    left = sorted(wanted.items())[kept["images"]:]
    if not left:
        return kept
    import torch

    from pose6d.infer import SIZE

    folder = data / "lmo" / "test" / "000002"
    scene, detections = bop.load_scene(folder), bop.load_detections(data / "dets" / "gdrnppdet-pbr_lmo-test.json")
    estimator = Estimator.load(ckpt, models, device=device)
    kept |= {"step": estimator.step, "samples": int(torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)["samples"])}
    begin, before = time.time(), kept["images"]
    for (scene_id, im), objs in left:
        if time.time() - begin > 60 * minutes:
            break
        best = {}
        for o, box, score in detections.get((scene_id, im), []):
            best.setdefault(o, (box, score))
        objs = [o for o in objs if o in best]
        image, depth = bop.read_rgb(folder, im), bop.read_depth(folder, im)
        start = time.perf_counter()
        seen = estimator.observe(image, scene.K[im], [best[o][0] for o in objs], objs, depth)
        spent = (time.perf_counter() - start) / max(1, len(objs))
        twice = [o for o, (corr, _) in zip(objs, seen) if corr.zoom < 0.99 * crop_box(best[o][0])[2] / SIZE]
        first = dict(zip(twice, estimator.observe(image, scene.K[im], [best[o][0] for o in twice], twice, depth, looks=1)))
        for o, (corr, points) in zip(objs, seen):
            k, T = next((k, T) for k, (obj, T) in enumerate(scene.gt[im]) if obj == o)
            kept["rows"].append({"scene": scene_id, "im": im, "obj": o, "K": scene.K[im], "T": T, "visib": scene.info[im][k]["visib_fract"], "score": best[o][1],
                                 "corr": corr, "points": points, "network_s": spent, "first": first.get(o)})
        kept["images"] += 1
    if kept["images"] > before:
        keep.write_bytes(pickle.dumps(kept))
    print(f"{kept['images']} of {len(wanted)} images, {time.time() - begin:.0f} s", flush=True)
    return kept if kept["images"] == len(wanted) else None


def poses(estimator, seen, depth, points):
    """One row per target: the estimate, its errors, and benchmark diagnostics."""
    rows, per_image = [], {}
    for s in seen:
        o, model = s["obj"], estimator.models[s["obj"]]
        start = time.perf_counter()
        est = estimator.pose(o, s["corr"], s["K"], s["points"] if depth else None)
        spent = time.perf_counter() - start
        row = {"scene": s["scene"], "im": s["im"], "obj": o, "T_co": est.T_co, "cov": est.cov, "cov_raw": est.info["cov_raw"], "ok": est.ok,
               "n_inliers": est.info["n_inliers"], "rms_px": est.info["rms_px"], "visib": s["visib"], "err": np.full(6, np.nan), "d2": np.nan,
               "n_corr": est.info["n_corr"], "n_depth": est.info["n_depth"], "score": est.score * s["score"], "recall": False, "network_s": s["network_s"], "solve_s": spent,
               "cov_meas": est.cov_meas, "depth_scale_sigma": est.depth_scale_sigma, "reason": est.reason, "closer": s["first"] is not None}
        if est.ok:
            row["err"] = metrics.tangent_error(s["T"], est.T_co, model.symmetries)
            row["d2"] = calib.nees(row["err"], est.cov)
            row["recall"] = (metrics.adds if len(model.symmetries) > 1 else metrics.add)(est.T_co, s["T"], points[o]) < 0.1 * model.diameter
        per_image[s["im"]] = per_image.get(s["im"], 0) + spent + s["network_s"]
        rows.append(row)
    wrong = gross_failures(np.array([r["err"] for r in rows]), np.array([r["T_co"] for r in rows]), np.array([estimator.models[r["obj"]].diameter for r in rows]))
    return [r | {"time": per_image[r["im"]], "gross": bool(w)} for r, w in zip(rows, wrong)]


def table(rows, targets):
    """Medians per object: errors along the ray, sideways and in rotation, the standard deviations stated for them, coverage of all estimates."""
    print(COLUMNS)
    for name in sorted(targets) + ["all"]:
        r = [x for x in rows if name in ("all", x["obj"])]
        n = targets.get(name) or sum(targets.values())
        good = [x for x in r if x["ok"]]
        if not good:
            print(f"{name:>3}{n:8d}{len(r):6d}{0:6d}")
            continue
        err, cov, T, d2 = (np.array([x[k] for x in good]) for k in ("err", "cov", "T_co", "d2"))
        B = calib.view_frame(T)
        e, C = (B @ err[:, :3, None])[..., 0], B @ cov[:, :3, :3] @ np.swapaxes(B, 1, 2)
        side, rot = np.linalg.norm(e[:, :2], axis=1), np.degrees(np.linalg.norm(err[:, 3:], axis=1))
        sd = np.sqrt([C[:, 2, 2], C[:, 0, 0] + C[:, 1, 1], np.trace(cov[:, 3:, 3:], axis1=1, axis2=2) * np.degrees(1) ** 2])
        m = np.median([np.abs(e[:, 2]), e[:, 2], side, rot, *sd, d2 / 6], 1)
        share = [100 * c["share"] for c in calib.coverage(d2, 6).values()]
        print(f"{name:>3}{n:8d}{len(r):6d}{len(good):6d}{m[0]:8.1f}{m[1]:9.1f}{m[2]:9.1f}{m[3]:9.1f}{sum(x['recall'] for x in r) / n:9.3f}"
              f"{m[4]:8.2f}{m[5]:9.2f}{m[6]:8.2f}{m[7]:8.1f}" + "".join(f"{s:7.1f}" for s in share) + f"{100 * np.mean([x['gross'] for x in good]):6.1f}%")
    fine = np.array([x["d2"] for x in rows if not x["gross"]])
    print("without gross failures, inside the 50 / 90 / 99 % bound: " + " / ".join(f"{100 * c['share']:.1f}" for c in calib.coverage(fine, 6).values()) + f" of {len(fine)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--depth", action="store_true")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--ckpt", type=Path, help="default runs/NAME/ckpt_last.pt")
    p.add_argument("--eiv", type=float, help="in place of the calibration's")
    p.add_argument("--minutes", type=float, default=np.inf, help="stop the network after this time; the same command goes on from there")
    p.add_argument("--only-network", action="store_true")
    a = p.parse_args()
    ckpt, results = a.ckpt or a.data / "runs" / a.run / "ckpt_last.pt", a.data / "results"
    models, stamp, begin = bop.load_models(a.data / "lmo" / "models"), ckpt.stat().st_mtime, time.time()
    results.mkdir(exist_ok=True)
    kept = observed(a.data, ckpt, models, a.device, results / f"ours-{a.run}.{int(stamp)}.part", a.minutes)
    if kept is None or a.only_network:
        return print("the network is through" if kept else "run again to go on")
    points = {o: m.points[np.random.default_rng(0).permutation(len(m.points))[:2000]] for o, m in models.items()}
    targets = {}
    for t in bop.load_targets(a.data / "lmo" / "test_targets_bop19.json"):
        targets[t["obj_id"]] = targets.get(t["obj_id"], 0) + 1
    other = {} if a.eiv is None else {"eiv": a.eiv}
    estimators = {"": Estimator(None, models, **((read_calibration(a.calibration, ckpt_samples=kept["samples"]) if a.calibration else {}) | other))}
    if a.calibration:
        estimators["-raw"] = Estimator(None, models, **other)
    for suffix, estimator in estimators.items():
        rgb = None
        for depth in (False, True) if a.depth else (False,):
            name = f"ours-{a.run}{'-d' if depth else ''}{suffix}"
            rows = poses(estimator, kept["rows"], depth, points)
            np.savez(results / f"{name}.npz", ckpt_samples=kept["samples"], ckpt_time=stamp, **{k: np.array([r[k] for r in rows]) for k in rows[0]})
            bop.write_csv(results / f"{name}_lmo-test.csv", [{"scene_id": r["scene"], "im_id": r["im"], "obj_id": r["obj"], "score": r["score"], "R": r["T_co"][:3, :3],
                                                              "t": r["T_co"][:3, 3], "time": r["time"]} for r in rows if r["ok"]])
            print(f"\n{name}, step {kept['step']}, {kept['samples']} samples{', calibrated' if a.calibration and not suffix else ''}")
            table(rows, targets)
            ms = [1e3 * np.median([r[k] for r in rows]) for k in ("network_s", "solve_s")]
            print(f"median per crop {ms[0]:.0f} ms network and {ms[1]:.0f} ms solver, per image {1e3 * np.median(list({r['im']: r['time'] for r in rows}.values())):.0f} ms")
            twice = [r for r in rows if r["closer"]]
            if twice:
                before = poses(estimator, [s | {"corr": s["first"][0], "points": s["first"][1]} for s in kept["rows"] if s["first"]], depth, points)
                print(f"a second look at {len(twice)} of {len(rows)}: add(-s) {np.mean([r['recall'] for r in before]):.3f} before and {np.mean([r['recall'] for r in twice]):.3f} after, "
                      f"ok {sum(r['ok'] for r in before)} and {sum(r['ok'] for r in twice)}, gross or failed {sum(r['gross'] for r in before)} and {sum(r['gross'] for r in twice)}")
            if depth:
                out = [r for r, d in zip(rgb, rows) if r["ok"] and d["reason"] == "depth does not fit"]
                print(f"depth does not fit: {len(out)} of {sum(r['ok'] for r in rgb)}; from RGB alone {sum(r['gross'] for r in out)} of them are gross failures and "
                      f"{sum(r['recall'] for r in out)} pass add(-s); RGB has {sum(r['ok'] and r['gross'] for r in rgb)} gross failures that it calls ok")
            rgb = rgb or rows
    print(f"\n{time.time() - begin:.0f} s")


if __name__ == "__main__":
    main()
