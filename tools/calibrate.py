"""Fits what the single-frame covariance needs on crops of a synthetic scene the network has not seen, and checks it on another one."""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import chi2, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose6d import calib, metrics, pnp
from pose6d.bop import load_models
from pose6d.camera import crop_box
from pose6d.depthfit import SurfaceIndex, depth_noise, depth_terms
from pose6d.estimator import DEPTH_POINTS, Estimator, closer_box, read_calibration
from pose6d.solve import MIN_DEPTH, Correspondences

VISIBLE = 0.1  # the BOP targets start here
LEVEL = 0.9  # the bound that the factors are made to hold
PATCH = 16  # cells of the stored map, a quarter of the visible box; assumed, no real sensor was measured


def detection(row, rng):
    """A rough box (x, y, w, h) around all of an object, taken as larger than its visible part by 1 / sqrt(visible fraction), at most 2."""
    x, y, w, h = row["box"].astype(float)
    grow = min(float(row["visib"]) ** -0.5, 2.0) * rng.uniform(0.9, 1.1)
    cx, cy = x + (0.5 + rng.uniform(-0.05, 0.05)) * w, y + (0.5 + rng.uniform(-0.05, 0.05)) * h
    return cx - grow * w / 2, cy - grow * h / 2, grow * w, grow * h


def crop_inside(box, win):
    """The crop (cx, cy, side) that the estimator takes of a box, kept inside the stored window."""
    cx, cy, side = crop_box(box)
    side = min(side, win[2])
    room = (win[2] - side) / 2
    return np.array([np.clip(cx, win[0] - room, win[0] + room), np.clip(cy, win[1] - room, win[1] + room), side])


def sensor_points(row, q, mask, prob, crop, model, rng):
    """Camera points of the visible surface under the predicted mask, off in z by what depth_noise says.

    The part of the sensor is white, that of model and registration is a smooth field.
    """
    i, j = np.nonzero(mask)
    at = (np.stack([i, j], 1) + 0.5) / len(mask) - 0.5
    cell = np.floor(((at * row["win"][2] + row["win"][[1, 0]] - crop[[1, 0]]) / crop[2] + 0.5) * len(prob)).astype(int)
    inside = ((cell >= 0) & (cell < len(prob))).all(1)
    inside[inside] = prob[tuple(cell[inside].T)] > 0.5
    i, j = (v[inside][::max(1, inside.sum() // DEPTH_POINTS)] for v in (i, j))
    p = (model.center + q[i, j] * model.extents / 2) @ row["T_co"][:3, :3].T.astype(float) + row["T_co"][:3, 3]
    z = p[:, 2]
    field = gaussian_filter(rng.normal(size=mask.shape), PATCH, mode="wrap") * 2 * np.pi ** 0.5 * PATCH
    off = depth_noise(z, s_m=0) * rng.normal(size=len(z)) + depth_noise(0) * field[i, j]
    return (p * (1 + off / z)[:, None]).astype(np.float32)


def samples(data, ckpt, scene, n, models, keep, minutes):
    """n crops of a cached scene as the network sees them, as in Estimator.observe(), and the samples it was trained on.

    The network runs once, keep holds the result. None if the time ran out.
    """
    kept = pickle.loads(keep.read_bytes()) if keep.exists() else {"found": []}
    done = kept["found"]
    if len(done) >= n:
        return done[:n], kept["ckpt_samples"]
    import torch

    from pose6d.infer import SIZE, grid_pixels, load_checkpoint, predict
    from pose6d.train.cache import Cache
    from pose6d.train.dataset import cut

    cache = Cache(data / "cache", [scene])
    pick = np.random.default_rng(scene).permutation(np.flatnonzero(cache.index["visib"] > VISIBLE))[:n]
    net, _ = load_checkpoint(ckpt, "cpu")
    kept["ckpt_samples"] = int(torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)["samples"])
    torch.set_num_threads(2)

    def look(batch, boxes):
        if not batch:
            return []
        crops = [crop_inside(box, s["row"]["win"].astype(float)) for s, box in zip(batch, boxes)]
        images = [cut(s["rgb"], s["q"], s["mask"], s["row"]["win"].astype(float), crop)[0].transpose(2, 0, 1) for s, crop in zip(batch, crops)]
        return list(zip(crops, *predict(net, np.stack(images), [net.obj_ids.index(int(s["row"]["obj"])) for s in batch])))

    start, before = time.time(), len(done)
    while len(done) < len(pick) and time.time() - start < 60 * minutes:
        batch = []
        for i in pick[len(done):len(done) + 16]:
            row, rng, (q, mask) = cache.index[i], np.random.default_rng((scene, int(i))), cache.xyz(i)
            batch.append({"row": row, "rng": rng, "rgb": cache.rgb(i), "q": q, "mask": mask.astype(np.uint8), "box": detection(row, rng)})
        seen = look(batch, [s["box"] for s in batch])
        closer = [closer_box(prob, crop, s["box"]) for s, (crop, prob, _, _) in zip(batch, seen)]
        again = [k for k, box in enumerate(closer) if box is not None]
        for k, second in zip(again, look([batch[k] for k in again], [closer[k] for k in again])):
            seen[k] = second
        for s, box, (crop, prob, xyz, sigma) in zip(batch, closer, seen):
            row, cell = s["row"], np.argwhere(prob > 0.5)
            a, b = cell.T
            T, o = row["T_co"].astype(float), int(row["obj"])
            corr = Correspondences(grid_pixels(crop)[a, b], xyz[a, b].astype(np.float32), sigma[a, b].astype(np.float32), crop[2] / SIZE, cell.astype(np.int16))
            done.append({"obj": o, "K": row["K"].astype(float), "T": T, "place": (np.linalg.inv(row["T_cw"].astype(float)) @ T)[:3, 3], "corr": corr,
                         "points": sensor_points(row, s["q"], s["mask"], prob, crop, models[o], s["rng"]), "closer": box is not None})
    if len(done) > before:
        keep.write_bytes(pickle.dumps(kept))
    print(f"scene {scene}: {len(done)} of {len(pick)} crops, {sum(s['closer'] for s in done)} looked at twice, {time.time() - start:.0f} s", flush=True)
    return (done, kept["ckpt_samples"]) if len(done) == len(pick) else None


def gross_failures(err, T_co, diameter):
    """Another pose altogether: 45 degrees, a quarter of the diameter sideways or 15 % of the distance off, or none at all.

    Fixed limits, so what counts as a failure does not depend on the covariance that is checked.
    """
    with np.errstate(invalid="ignore"):
        off = (calib.view_frame(T_co) @ err[:, :3, None])[..., 0]
        return ~((np.linalg.norm(err[:, 3:], axis=1) < np.pi / 4) & (np.linalg.norm(off[:, :2], axis=1) < 0.25 * diameter)
                 & (np.abs(off[:, 2]) < 0.15 * np.linalg.norm(T_co[:, :3, 3], axis=1)))


class Fits:
    """Estimates of samples with their errors, from RGB or with the simulated depth."""

    def __init__(self, estimator, found, depth=False):
        self.mode = "rgbd" if depth else "rgb"
        models = estimator.models
        est = [estimator.pose(s["obj"], s["corr"], s["K"], s["points"] if depth else None) for s in found]
        self.ok, self.reason = np.array([e.ok and e.info["mode"] == self.mode for e in est]), np.array([e.reason for e in est])
        self.obj = np.array([s["obj"] for s in found])
        self.T, self.cov, self.raw = (np.array(v) for v in zip(*((e.T_co, e.cov, e.info["cov_raw"]) for e in est)))
        self.err = np.array([metrics.tangent_error(s["T"], e.T_co, models[s["obj"]].symmetries) if ok else np.full(6, np.nan) for s, e, ok in zip(found, est, self.ok)])
        with np.errstate(invalid="ignore"):
            self.view = (calib.view_frame(self.T) @ self.err[:, :3, None])[..., 0]
        self.dist = np.linalg.norm(self.T[:, :3, 3], axis=1)
        self.ray = self.view[:, 2] / np.array([np.linalg.norm(s["T"][:3, 3]) for s in found])
        self.gross = gross_failures(self.err, self.T, np.array([models[o].diameter for o in self.obj]))

    def rescale(self, scales, sigma):
        """The covariances with other factors {"obj:mode": ...} and depth-scale deviations {obj: ...}."""
        table = calib.ScaleTable.from_json(json.dumps({"scales": scales}))
        for i in np.flatnonzero(self.ok):
            o = int(self.obj[i])
            self.cov[i] = calib.with_depth_scale(table.apply(self.raw[i], self.T[i], o, self.mode), self.T[i], sigma[o] if self.mode == "rgb" else 0.0)
        return self


def spread(x, level=0.5):
    """Standard deviation of the normal distribution that has this share of |x| below the same value."""
    return float(np.quantile(np.abs(x), level) / norm.ppf(0.5 + level / 2))


def common_share(x, instance):
    """Share of the variance of x that the views of one instance have in common, from medians over pairs."""
    order = np.lexsort((np.random.default_rng(0).random(len(x)), instance))
    pair = instance[order][1:] == instance[order][:-1]
    any_two = np.random.default_rng(1).permutation(x)
    return float(np.clip(1 - (spread(np.diff(x[order])[pair]) / spread(np.diff(any_two))) ** 2, 0, 1))


def effective_points(found, models):
    """As many independent depth points have a mean that scatters like that of all points of a crop does at the true pose."""
    surfaces, mean = {o: SurfaceIndex(m) for o, m in models.items()}, []
    for s in found:
        if len(s["points"]) >= MIN_DEPTH:
            _, _, d, sd, _ = depth_terms(surfaces[s["obj"]].facing(s["T"]), s["points"].astype(float), s["T"])
            mean.append(np.nanmean(d / sd))
    return spread(mean) ** -2


def factors(f, sigma, level):
    """{"obj:mode": (s_lat, s_ray, s_rot)}: each group of directions holds its chi-square bound at this level, gross failures aside.

    sigma {obj: ...} is the depth-scale deviation that explains part of the ray error already.
    """
    out = {}
    for o in np.unique(f.obj).tolist():
        k = ~f.gross & (f.obj == o)
        B = calib.view_frame(f.T[k])
        C = B @ f.raw[k][:, :3, :3] @ np.swapaxes(B, 1, 2)
        side, turn = (np.sqrt(np.quantile(d2, level) / chi2.ppf(level, dof)) for d2, dof in (
            (calib.nees(f.view[k, :2], C[:, :2, :2]), 2), (calib.nees(f.err[k, 3:], f.raw[k][:, 3:, 3:]), 3)))
        known, lo, hi = (sigma.get(o, 0.0) * f.dist[k]) ** 2, 1e-2, 1e4
        for _ in range(60):
            s = (lo * hi) ** 0.5
            wide = np.quantile(f.view[k, 2] ** 2 / (s * s * C[:, 2, 2] + known), level) < chi2.ppf(level, 1)
            lo, hi = (lo, s) if wide else (s, hi)
        out[f"{o}:{f.mode}"] = float(side), float(s), float(turn)
    return out


def fit(found, models):
    """The calibration as Estimator.load() reads it, with what it was decided on under "fit" and the median variant under "median"."""
    ids, about = sorted(models), {"n": len(found)}
    plain = {eiv: Fits(Estimator(None, models, eiv=eiv), found) for eiv in (1.0, 0.0)}
    for eiv, f in plain.items():
        about[f"eiv {eiv:g}"] = {"signed ray error": float(np.median(f.ray[~f.gross])), "spread": spread(f.ray[~f.gross] - np.median(f.ray[~f.gross])), "gross": float(f.gross.mean())}
    eiv = min(plain, key=lambda k: abs(about[f"eiv {k:g}"]["signed ray error"]))
    f = plain[eiv]
    shift = {o: float(np.median(f.ray[~f.gross & (f.obj == o)])) for o in ids}

    residuals, cells = [], []
    for s in (s for s, gross in zip(found, f.gross) if not gross):
        # depth_scale_sigma stands for the wrong size, ell for the rest
        m, c, g = models[s["obj"]], s["corr"], 1 / (1 + shift[s["obj"]])
        x = m.center + g * (c.xyz - m.center)
        rows = [pnp.whitened_rows(c.uv, x, g * c.sigma, s["K"], s["T"] @ S, 0.5 * c.zoom)[..., 0] for S in m.symmetries]
        residuals.append(min(rows, key=lambda r: np.median(np.linalg.norm(r, axis=1))))
        cells.append(c.cell.astype(int))
    ell, neff = pnp.fit_correlation_length(residuals, cells), effective_points(found, models)

    # the simulated sensor has no offset
    better = Estimator(None, models, eiv=eiv, ell=ell, depth_neff=neff, depth_offset_mm=0.0)
    rgb, rgbd = Fits(better, found), Fits(better, found, True)
    good = ~rgb.gross
    instance = np.unique(np.c_[rgb.obj, np.round(np.array([s["place"] for s in found]) / 2)], axis=0, return_inverse=True)[1].ravel()
    common = common_share(rgb.ray[good], instance[good])
    variants = {}
    for level in (0.5, LEVEL):
        # the mean error is common to all views as well
        sigma = {o: (shift[o] ** 2 + common * spread(rgb.ray[good & (rgb.obj == o)] - shift[o], level) ** 2) ** 0.5 for o in ids}
        variants[level] = {"scales": factors(rgb, sigma, level) | factors(rgbd, {}, level), "depth_scale_sigma": sigma}
    about |= {"common share": common, "gross rgb": float(rgb.gross.mean()), "gross rgbd": float(rgbd.gross.mean())}
    return {"kind": "scale", "eiv": eiv, "ell": ell, "depth_neff": neff, "depth_scale": shift} | variants[LEVEL] | {"median": variants[0.5], "fit": about}


def summary(f, name):
    """Coverage of pose, translation and rotation per object, gross failures left out and counted."""
    print(f"\n{name}: % inside the 50 / 90 / 99 % bound, 90 % with its Wilson interval, gross failures left out\n"
          "obj    n gross  pose                     translation              rotation                 mean, median d2/6  signed ray error")
    e, C = np.where(f.ok[:, None], f.err, 1e9), np.where(f.ok[:, None, None], f.cov, np.eye(6))
    d2 = calib.nees(e, C), calib.nees(e[:, :3], C[:, :3, :3]), calib.nees(e[:, 3:], C[:, 3:, 3:])
    out = {}
    for o in [*np.unique(f.obj).tolist(), "all"]:
        m = np.ones(len(f.ok), bool) if o == "all" else f.obj == o
        k = m & ~f.gross
        share = [calib.coverage(d[k], dof) for d, dof in zip(d2, (6, 3, 3))]
        print(f"{o:>3}{m.sum():5d} {100 * f.gross[m].mean():4.1f}%  " + "  ".join(
            f"{100 * c[0.5]['share']:3.0f} {100 * c[0.9]['share']:5.1f} [{100 * c[0.9]['lo']:3.0f},{100 * c[0.9]['hi']:3.0f}] {100 * c[0.99]['share']:4.0f}" for c in share)
            + f"  {d2[0][k].mean() / 6:8.2f}{np.median(d2[0][k]) / 6:8.2f}  {100 * np.median(f.ray[k]):+.2f} %")
        out[str(o)] = {"n": int(m.sum()), "gross": float(f.gross[m].mean()), "nees": float(d2[0][k].mean()), "median d2": float(np.median(d2[0][k])),
                       "signed ray error": float(np.median(f.ray[k]))} | {g: {str(p): v for p, v in c.items()} for g, c in zip(("pose", "translation", "rotation"), share)}
    whole = calib.coverage(d2[0], 6)
    print("with the gross failures: " + " / ".join(f"{100 * c['share']:.1f}" for c in whole.values()))
    return out | {"with gross": {str(p): v for p, v in whole.items()}}


def check(found, models, path, ckpt_samples):
    """Coverage with and without the calibration, and what the depth test throws out."""
    exact = {"depth_offset_mm": 0.0}
    fitted, median = read_calibration(path, ckpt_samples=ckpt_samples) | exact, json.loads(path.read_text(encoding="utf-8"))["median"]
    median["depth_scale_sigma"] = {int(o): s for o, s in median["depth_scale_sigma"].items()}
    out, rgb = {}, None
    for depth in (False, True):
        f = Fits(Estimator(None, models, **fitted), found, depth)
        out[f"{f.mode} uncalibrated"] = summary(Fits(Estimator(None, models, **exact), found, depth), f"{f.mode} uncalibrated")
        out[f"{f.mode} calibrated"] = summary(f, f"{f.mode} calibrated")
        out[f"{f.mode} median factors"] = summary(f.rescale(median["scales"], median["depth_scale_sigma"]), f"{f.mode} calibrated on medians")
        rgb = rgb or f
    flagged = rgb.ok & (f.reason == "depth does not fit")
    out["depth does not fit"] = {"n": int(flagged.sum()), "gross": int((flagged & rgb.gross).sum()), "of gross": int((rgb.ok & rgb.gross).sum())}
    print("\ndepth does not fit: {n}, of these {gross} gross failures of RGB; RGB has {of gross} gross failures that it calls ok".format(**out["depth does not fit"]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--ckpt", type=Path, help="default runs/NAME/ckpt_last.pt")
    p.add_argument("--scene", type=int, default=48)
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--check", type=int, metavar="SCENE", help="evaluate --out on this scene instead of fitting it")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--minutes", type=float, default=np.inf, help="stop the network after this time; the same command goes on from there")
    p.add_argument("--only-network", action="store_true")
    a = p.parse_args()
    ckpt, scene = a.ckpt or a.data / "runs" / a.run / "ckpt_last.pt", a.scene if a.check is None else a.check
    models, stamp, start = load_models(a.data / "lmo" / "models"), int(ckpt.stat().st_mtime), time.time()
    kept = samples(a.data, ckpt, scene, a.n, models, a.out.with_name(f"{a.out.stem}.{stamp}.{scene}.part"), a.minutes)
    if kept is None or a.only_network:
        return print("the network is through" if kept else "run again to go on")
    found, trained = kept
    if a.check is None:
        path, result = a.out, fit(found, models) | {"scene": scene, "ckpt_samples": trained, "ckpt_time": stamp}
        print("\n".join(f"{k}: {json.dumps(v)}" for k, v in result.items()))
    else:
        path, result = a.out.with_name(f"{a.out.stem}.check{scene}.json"), check(found, models, a.out, trained)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{path}, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
