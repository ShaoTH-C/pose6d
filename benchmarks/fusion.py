"""Fusion of single-frame poses along the camera motion of the LM-O test sequence.

python benchmarks/fusion.py --method cdpnv2|gdrnpp [--data DIR]
python benchmarks/fusion.py --method ours --run NAME [--data DIR]      reads DATA/results/ours-NAME.npz
Writes DATA/results/fusion/METHOD.npz, .json and .constants.json, the BOP result files, and prints the tables.
A run that would take too long stores what it has and says so; the same command goes on from there.
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose6d import bop, calib, metrics, se3  # noqa: E402
from pose6d.estimate import Estimate  # noqa: E402
from pose6d.fuse import Fuser, fuse  # noqa: E402
from pose6d.symmetry import min_error  # noqa: E402

FILES = {"cdpnv2": "cdpnv2-pbr_lmo-test.csv", "gdrnpp": "gdrnpp-smodel_lmo-test.csv"}

# Protocol v2, fixed after an outside audit of v1; nothing here was chosen by comparing results.
PROTOCOL = {
    "version": 2,
    "rows": "the 1445 BOP targets; a target without an estimate is a miss in every row and in the official score",
    "input": "every estimate of the result file goes to the fuser; nothing from the ground truth of the tested object at test time",
    "camera": "motion chained through the ground truth of the other objects (LM-O has no camera poses); not a leaderboard entry",
    "default": "pose6d.Fuser with library defaults and the table of the command line (4 mm, 2 % of the distance, 3 deg); no fitted constant",
    "fitted": "noise table, score factors, s_beta, r0, theta0, floor and scale factor from the other three tracks",
    "gate": 0.99, "restart_after": 2, "min_inliers": 1, "windows": [3, 10],
    "default_sigma": [4.0, 0.02, 3.0], "iso_sigma": [10.0, 5.0], "camera_noise": [1.0, 0.2], "camera_noise_seed": 0,
    "gross": "translation above half the diameter or rotation above 30 deg", "add": "ADD(-S) below 0.1 diameter, about 1500 model points",
    "followed": "a restart within 3 frames of a move; one restart credits one move",
    "intervals": "bootstrap over (object, track) sequences, 1000 resamples, seed 0",
}
WINDOWS = tuple(PROTOCOL["windows"])
GATE, RESTART_AFTER, MIN_INLIERS = PROTOCOL["gate"], PROTOCOL["restart_after"], PROTOCOL["min_inliers"]
DEFAULT_SIGMA = (4.0, 0.02, np.radians(3.0))
ISO = np.diag([10.0 ** 2] * 3 + [np.radians(5.0) ** 2] * 3)
CAMERA_NOISE = np.diag([1.0] * 3 + [np.radians(0.2) ** 2] * 3)
VARIANTS = ("best_score", "mean", "weighted", "consensus_iso", "consensus", "default", "full", "oracle", "noise")
ONLY_10 = ("consensus_iso", "noise")
SCORED = (("default", 10, "default10"), ("full", 3, "fitted3"), ("full", 10, "fitted10"), ("mean", 10, "mean10"), ("best_score", 10, "bestscore10"))
SCALED = ("full",)  # fused variants that get a scale factor of their own; single always does, the noise row takes the one of full
STAGES = ("model", "with floor", "scale factor from other tracks")
STEPS = (("single frame to default", "single", "default_10"), ("best score of the window to default", "best_score_10", "default_10"),
         ("weights", "mean_10", "weighted_10"), ("rejection, restart, depth scale", "weighted_10", "consensus_iso_10"),
         ("6x6 table against one isotropic covariance", "consensus_iso_10", "default_10"), ("fitted constants", "default_10", "full_10"),
         ("camera noise", "full_10", "noise_10"))
LEVELS = (0.5, 0.9, 0.99)
FLOOR_MIN_FRAMES, FLOOR_MIN_PERIODS, FLOOR_MAX_FRAMES = 3, 6, 30
PIECE_SECONDS = 250
OPTION = {}  # --still-camera


def read_ours(path):
    """Rows of our own estimator as result rows, and its covariances; rows that are not ok are no estimate."""
    z = np.load(path)
    keep = np.flatnonzero(z["ok"] & np.isfinite(z["T_co"]).all((1, 2)) & np.isfinite(z["cov"]).all((1, 2)))
    times = z["time"] if "time" in z.files else np.full(len(z["ok"]), -1.0)
    rows = [{"scene_id": int(z["scene"][i]), "im_id": int(z["im"][i]), "obj_id": int(z["obj"][i]), "score": float(z["score"][i]),
             "R": z["T_co"][i][:3, :3], "t": z["T_co"][i][:3, 3], "time": float(times[i])} for i in keep]
    separate = "cov_meas" in z.files
    own = {"cov": z["cov"][keep], "cov_meas": z["cov_meas"][keep] if separate else z["cov"][keep], "separate": separate,
           "s_beta": z["depth_scale_sigma"][keep] if "depth_scale_sigma" in z.files else np.zeros(len(keep))}
    return rows, own


def load(data, method, run=None):
    """One row per (object, image) the method gave an estimate for, in the order (object, image)."""
    scene = bop.load_scene(data / "lmo" / "test" / "000002")
    models = bop.load_models(data / "lmo" / "models")
    wanted = {(t["obj_id"], t["im_id"]) for t in bop.load_targets(data / "lmo" / "test_targets_bop19.json")}
    own = None
    if method == "ours":
        published, own = read_ours(data / "results" / f"ours-{run}.npz")
    else:
        published = bop.read_csv(data / "subs" / FILES[method])
    best = {}
    for i, r in enumerate(published):
        key = (r["obj_id"], r["im_id"])
        if key not in best or r["score"] > published[best[key]]["score"]:
            best[key] = i
    cols = {k: [] for k in ("im", "obj", "track", "rest", "visib", "T_gt", "T_wc", "single_T", "csv", "score", "target", "has_gt")}
    for obj in sorted({o for o, _ in best}):
        track = bop.camera_track(scene, leave_out=obj)
        moved = bop.moves(scene, obj)
        for im in sorted(i for o, i in best if o == obj):
            gt = [(j, T) for j, (o, T) in enumerate(scene.gt[im]) if o == obj]
            j, T_gt = gt[0] if gt else (None, np.full((4, 4), np.nan))
            k, T_wc = track[im]
            r = published[best[obj, im]]
            row = (im, obj, k, sum(m <= im and track[m][0] == k for m in moved), scene.info[im][j]["visib_fract"] if gt else np.nan,
                   T_gt, T_wc, se3.make(se3.project_rotation(r["R"]), r["t"]), best[obj, im], r["score"], (obj, im) in wanted and bool(gt), bool(gt))
            for name, v in zip(cols, row):
                cols[name].append(v)
    d = {k: np.array(v) for k, v in cols.items()}
    d["n_targets"] = {int(o): sum(1 for x, _ in wanted if x == o) for o in sorted({x for x, _ in wanted})}
    if own:
        d["own_cov"], d["own_cov_meas"], d["own_s_beta"], d["own_separate"] = (
            own["cov"][d["csv"]], own["cov_meas"][d["csv"]], own["s_beta"][d["csv"]], own["separate"])
    rng = np.random.default_rng(PROTOCOL["camera_noise_seed"])
    shake = {im: se3.exp(np.sqrt(np.diag(CAMERA_NOISE)) * rng.normal(size=6)) for im in sorted(scene.gt)}
    d["T_wc_noisy"] = np.stack([T @ shake[im] for T, im in zip(d["T_wc"], d["im"])])
    return d, models, published


def errors(T_gt, T, syms):
    """Tangent error, translation error (mm) and rotation error (deg) against the closest equivalent ground truth."""
    e, k = min_error(T_gt, T, syms)
    return e, np.linalg.norm(T[:3, 3] - (T_gt @ syms[k])[:3, 3]), np.degrees(np.linalg.norm(e[3:]))


def centred(err, T, obj):
    """Tangent errors without the per-object median of each view-aligned component."""
    B = calib.view_frame(T)
    dist = np.linalg.norm(T[:, :3, 3], axis=1)
    a = (B @ err[:, :3, None])[..., 0]
    a[:, 2] /= dist
    phi = err[:, 3:].copy()
    for o in np.unique(obj):
        m = obj == o
        a[m] -= np.median(a[m], 0)
        phi[m] -= np.median(phi[m], 0)
    a[:, 2] *= dist
    return np.concatenate([(np.swapaxes(B, -1, -2) @ a[..., None])[..., 0], phi], 1)


def rays_of(T):
    return (np.swapaxes(T[:, :3, :3], -1, -2) @ T[:, :3, 3:])[..., 0]


def fit_floors(d, m, fold, models):
    """Per object the systematic floor: what the fusion of a whole rest period misses beyond its own covariance."""
    period = d["obj"] * 10000 + d["track"] * 100 + d["rest"]
    errs, covs, objs = [], [], []
    for p in np.unique(period[m]):
        rows = np.flatnonzero(m & (period == p))[-FLOOR_MAX_FRAMES:]
        if len(rows) < FLOOR_MIN_FRAMES:
            continue
        syms = models[int(d["obj"][rows[0]])].symmetries
        res = fuse(d["T_wc"][rows] @ d["single_T"][rows], fold["cov_meas"][rows], symmetries=syms if len(syms) > 1 else None, gate=GATE,
                   r0=fold["r0"], theta0=fold["theta0"], rays=rays_of(d["single_T"][rows]), depth_scale_sigma=fold["s_beta"], **OPTION)
        errs.append(min_error(d["T_wc"][rows[-1]] @ d["T_gt"][rows[-1]], res.T_wo, syms)[0])
        covs.append(res.cov)
        objs.append(d["obj"][rows[0]])
    errs, covs, objs = np.array(errs), np.array(covs), np.array(objs)
    pooled = calib.fit_floor(errs, covs)
    floors = {int(o): calib.fit_floor(errs[objs == o], covs[objs == o]) if (objs == o).sum() >= FLOOR_MIN_PERIODS else pooled
              for o in np.unique(d["obj"])}
    return floors, pooled, {int(o): int((objs == o).sum()) for o in np.unique(d["obj"])}


def calibrate(d, err, gross, models, own=False):
    """Leave one track out: the covariance model of every track is fitted on the targets of the others, with ground truth.

    own: the estimator's covariance is the measurement noise as it is; only the fusion constants are fitted.
    """
    folds = {}
    period = d["obj"] * 10000 + d["track"] * 100 + d["rest"]
    for k in np.unique(d["track"]):
        m = (d["track"] != k) & d["target"]
        T, obj = d["single_T"][m], d["obj"][m]
        cen = centred(err[m], T, obj)
        edge = (float(np.median(d["score"][m])),)
        if own:
            table, base, factors = calib.EmpiricalTable(), d["own_cov_meas"], [1.0, 1.0]
        else:
            table = calib.fit_empirical(err[m], T, obj, center=True)
            base = np.stack([table.cov(o, t) for o, t in zip(d["obj"], d["single_T"])])
            clean = ~gross[m]
            factors = calib.fit_visibility(calib.nees(cen, base[m])[clean], d["score"][m][clean], edge)
        cov_meas = base * calib.visibility_factor(d["score"], factors, edge)[:, None, None]
        r0, theta0 = calib.fit_correlation(cen, cov_meas[m], rays_of(T), period[m], max_d2=chi2.ppf(0.99, 6))
        fold = {"table": table, "s_beta": calib.fit_depth_scale_sigma(err[m], T, obj), "r0": r0, "theta0": theta0, "n_train": int(m.sum()),
                "score_edge": edge[0], "score_factors": factors, "cov_base": base, "cov_meas": cov_meas}
        fold["floor"], fold["floor_pooled"], fold["floor_periods"] = fit_floors(d, m, fold, models)
        floor = np.stack([fold["floor"][int(o)] for o in d["obj"]])
        scale = np.stack([calib.with_depth_scale(np.zeros((6, 6)), t, fold["s_beta"]) for t in d["single_T"]])
        fold["single_model"] = d["own_cov"] if own and d["own_separate"] else base + scale
        fold["single_floor"] = cov_meas + scale + floor
        folds[int(k)] = fold
    return folds


def chordal_mean(Y, syms):
    """Plain mean of poses, each relabelled to the newest."""
    new = Y[-1]
    Y = np.stack([y @ se3.inverse(syms[min_error(new, y, syms)[1]]) for y in Y])
    return se3.make(se3.project_rotation(Y[:, :3, :3].sum(0)), Y[:, :3, 3].mean(0))


def blank(M, N):
    nan = lambda *shape: np.full((M, *shape), np.nan)
    return {"T": nan(4, 4), "cov": nan(6, 6), "cov_model": nan(6, 6), "cov_floor": nan(6, 6), "ok": np.zeros(M, bool), "n": np.zeros(M, int),
            "moved": np.zeros(M, bool), "beta": nan(), "beta_sigma": nan(), "used": np.full((M, N), -1), "inl": np.zeros((M, N), bool)}


def put(out, i, T_cam, cov, cov_model, ok, inl, moved, beta, beta_sigma, used):
    out["T"][i], out["cov"][i], out["cov_floor"][i], out["cov_model"][i] = T_cam, cov, cov, cov_model
    out["ok"][i], out["n"][i], out["moved"][i], out["beta"][i], out["beta_sigma"][i] = ok, int(np.sum(inl)), moved, beta, beta_sigma
    out["used"][i, :len(used)] = used
    out["inl"][i, :len(used)] = inl


def run_fuser(d, seq, out, f, estimate, cut=False, noisy=False):
    T_wc = d["T_wc_noisy" if noisy else "T_wc"]
    for j, i in enumerate(seq):
        if cut and j and d["rest"][i] != d["rest"][seq[j - 1]]:
            f.reset()
        f.add(estimate(i), T_wc[i], CAMERA_NOISE if noisy else None)
        used = seq[j + 1 - len(f.inliers):j + 1]
        put(out, i, se3.inverse(T_wc[i]) @ f.T_wo, f.cov, f.cov_model, f.ok, f.inliers, f.moved, f.depth_scale, f.depth_scale_sigma, used)


def run_sequence(d, seq, syms, fold, out, variants=VARIANTS, own=False):
    obj = int(d["obj"][seq[0]])
    Y = d["T_wc"][seq] @ d["single_T"][seq]
    cam = se3.inverse(d["T_wc"][seq])
    group = syms if len(syms) > 1 else None
    cov_meas = fold["cov_meas"]
    fitted = lambda i: Estimate(obj, d["single_T"][i], fold["single_floor"][i], cov_meas=cov_meas[i])
    if own:
        plain = lambda i: Estimate(obj, d["single_T"][i], d["own_cov"][i], cov_meas=d["own_cov_meas"][i], depth_scale_sigma=d["own_s_beta"][i])
    else:
        table = calib.EmpiricalTable({obj: DEFAULT_SIGMA})
        plain = lambda i: Estimate(obj, d["single_T"][i], table.cov(obj, d["single_T"][i]))
    iso = lambda i: Estimate(obj, d["single_T"][i], ISO)
    kw = {"gate": GATE, "restart_after": RESTART_AFTER, "min_inliers": MIN_INLIERS, **OPTION}
    full = {"r0": fold["r0"], "theta0": fold["theta0"], "depth_scale_sigma": fold["s_beta"], "floor": fold["floor"][obj], **kw}
    for N in WINDOWS:
        for j, i in enumerate(seq):
            w = slice(max(0, j - N + 1), j + 1)
            used = seq[w]
            ones = np.ones(len(used), bool)
            if "best_score" in variants:
                put(out["best_score", N], i, cam[j] @ Y[w][np.argmax(d["score"][used])], np.nan, np.nan, True, ones, False, np.nan, np.nan, used)
            if "mean" in variants:
                put(out["mean", N], i, cam[j] @ chordal_mean(Y[w], syms), np.nan, np.nan, True, ones, False, np.nan, np.nan, used)
            if "weighted" in variants:
                res = fuse(Y[w], cov_meas[used], symmetries=group, gate=1.0)
                put(out["weighted", N], i, cam[j] @ res.T_wo, res.cov, res.cov_model, res.ok, res.inliers, False, np.nan, np.nan, used)
        runs = (("consensus_iso", iso, lambda: Fuser(symmetries=syms, window=N, **OPTION), {}),
                ("default", plain, lambda: Fuser(symmetries=syms, window=N, **OPTION), {}),
                ("consensus", fitted, lambda: Fuser(symmetries=group, window=N, r0=0.0, depth_scale_sigma=0.0, **kw), {}),
                ("full", fitted, lambda: Fuser(symmetries=group, window=N, **full), {}),
                ("oracle", fitted, lambda: Fuser(symmetries=group, window=N, **full), {"cut": True}),
                ("noise", fitted, lambda: Fuser(symmetries=group, window=N, **full), {"noisy": True}))
        for name, estimate, make, how in runs:
            if name in variants and (name, N) in out:
                run_fuser(d, seq, out[name, N], make(), estimate, **how)


def score_rows(d, T, cov, ok, models):
    """Per row with ground truth: tangent error, d2, translation mm, rotation deg, gross failure, ADD(-S) inside 0.1 diameter."""
    M = len(T)
    e, d2, terr, rerr = np.full((M, 6), np.nan), np.full(M, np.nan), np.full(M, np.nan), np.full(M, np.nan)
    gross, hit = np.zeros(M, bool), np.zeros(M, bool)
    for i in np.flatnonzero(ok & d["has_gt"]):
        model = models[int(d["obj"][i])]
        e[i], terr[i], rerr[i] = errors(d["T_gt"][i], T[i], model.symmetries)
        if np.isfinite(cov[i]).all():
            d2[i] = calib.nees(e[i], cov[i])
        gross[i] = terr[i] > 0.5 * model.diameter or rerr[i] > 30.0
        pts = model.points[::max(1, len(model.points) // 1500)]
        dist = metrics.adds if len(model.symmetries) > 1 else metrics.add
        hit[i] = dist(T[i], d["T_gt"][i], pts) < 0.1 * model.diameter
    return {"err": e, "d2": d2, "terr": terr, "rerr": rerr, "gross": gross, "hit": hit}


def sequences(d):
    for obj in np.unique(d["obj"]):
        for k in np.unique(d["track"][d["obj"] == obj]):
            yield np.flatnonzero((d["obj"] == obj) & (d["track"] == k))


def restart_counts(d, moved, rows):
    """True moves between consecutive rows, moves followed by a restart within 3 frames (one restart credits one move),
    restarts, restarts that follow no move."""
    true = followed = made = 0
    for seq in sequences(d):
        if not rows[seq[0]]:
            continue
        at = [j for j in range(1, len(seq)) if d["rest"][seq[j]] != d["rest"][seq[j - 1]]]
        hits = [int(h) for h in np.flatnonzero(moved[seq])]
        free = list(hits)
        for j in at:
            match = next((h for h in free if j <= h <= j + 2), None)
            if match is not None:
                free.remove(match)
                followed += 1
        true += len(at)
        made += len(hits)
    return true, followed, made, made - followed


def resamples(d, rows):
    """Row index sets of 1000 bootstrap draws of whole (object, track) sequences."""
    seqs = [s[rows[s]] for s in sequences(d)]
    seqs = [s for s in seqs if len(s)]
    rng = np.random.default_rng(0)
    return [np.concatenate([seqs[k] for k in rng.integers(0, len(seqs), len(seqs))]) for _ in range(1000)]


def stats(s, ok, idx, n):
    m = idx[ok[idx]]
    return np.array([np.median(s["terr"][m]), 100 * s["gross"][m].sum() / n, 100 * s["hit"][m].sum() / n])


def interval(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def accuracy_row(d, s, ok, used, moved, rows, n_targets, draws, counts):
    m = rows & ok
    t = s["terr"][m]
    scale = n_targets / rows.sum()
    boot = np.array([stats(s, ok, idx, len(idx) * scale) for idx in draws])
    row = {"targets": int(n_targets), "answers": int(m.sum()), "no_answer": int(n_targets - m.sum()),
           "t_med": float(np.median(t)), "t_med_lo": interval(boot[:, 0])[0], "t_med_hi": interval(boot[:, 0])[1],
           "t_p90": float(np.percentile(t, 90)), "r_med": float(np.median(s["rerr"][m])),
           "gross": float(s["gross"][m].sum() / n_targets), "gross_ci": [x / 100 for x in interval(boot[:, 1])],
           "add_recall": float(s["hit"][m].sum() / n_targets), "add_ci": [x / 100 for x in interval(boot[:, 2])],
           "window": float((used[rows] >= 0).sum(1).mean()) if used is not None else 1.0}
    if counts:
        row["true_moves"], row["moves_followed"], row["restarts"], row["restarts_without_move"] = restart_counts(d, moved, np.ones(len(rows), bool))
    return row, boot


def coverage_row(err, cov, gross, rows):
    out = {}
    for label, m in (("all", rows), ("no_gross", rows & ~gross)):
        m = m & np.isfinite(err).all(1) & np.isfinite(cov).all((1, 2))
        e, c = err[m], cov[m]
        d2 = calib.nees(e, c)
        parts = {"6": (d2, 6), "t": (calib.nees(e[:, :3], c[:, :3, :3]), 3), "r": (calib.nees(e[:, 3:], c[:, 3:, 3:]), 3)}
        out[label] = {"n": int(m.sum()), "nees_median": float(np.median(d2)) if m.any() else float("nan"),
                      **{k: {str(p): v for p, v in calib.coverage(x, dof, LEVELS).items()} for k, (x, dof) in parts.items()}}
    return out


def scale_factors(d, folds, models, single, own):
    """Per fold one factor for single frames and one per scaled fused variant and window, fitted on the targets of the other tracks.

    Not split conformal: the same rows fitted the noise table and the other constants.
    """
    M = len(d["im"])
    fused = [(v, N) for v in SCALED for N in WINDOWS if not (v in ONLY_10 and N != 10)]
    gamma = {"single": np.ones(M), **{key: np.ones(M) for key in fused}}
    for k, fold in folds.items():
        m = (d["track"] != k) & d["target"]
        d2 = calib.nees(single["err"][m], fold["single_floor"][m])
        fold["gamma"] = {"single": calib.conformal_factor(d2[~single["gross"][m]], 6), "single_with_gross": calib.conformal_factor(d2, 6)}
        out = {key: blank(M, key[1]) for key in fused}
        for seq in sequences(d):
            if d["track"][seq[0]] != k:
                run_sequence(d, seq, models[int(d["obj"][seq[0]])].symmetries, fold, out, SCALED, own)
        for (v, N), o in out.items():
            s = score_rows(d, o["T"], o["cov"], o["ok"] & m, models)
            fold["gamma"][f"{v}_{N}"] = calib.conformal_factor(s["d2"][m & o["ok"] & ~s["gross"]], 6)
            fold["gamma"][f"{v}_{N}_with_gross"] = calib.conformal_factor(s["d2"][m & o["ok"]], 6)
            gamma[v, N][d["track"] == k] = fold["gamma"][f"{v}_{N}"]
        gamma["single"][d["track"] == k] = fold["gamma"]["single"]
    return gamma


def auc(score, positive):
    """Probability that a positive row has the lower score."""
    r = rankdata(score)
    n1, n0 = positive.sum(), (~positive).sum()
    return float(1 - (r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def gross_flags(d, single, out):
    """What flags a gross single-frame failure without ground truth."""
    t = d["target"]
    g = single["gross"][t]
    res = {"single_gross": int(g.sum()), "rows": int(t.sum()), "auc_score": auc(d["score"][t], g),
           "gross_in_lowest_score_fifth": float((d["score"][t] <= np.quantile(d["score"][t], 0.2))[g].mean())}
    for name in ("default", "full"):
        o = out[name, 10]
        newest_in = o["inl"][np.arange(len(t)), (o["used"] >= 0).sum(1) - 1][t]
        res[f"{name}_10"] = {"gross_flagged_outlier": float((~newest_in)[g].mean()), "good_flagged_outlier": float((~newest_in)[~g].mean())}
    return res


def beta_check(d, beta, single):
    """Depth scale found by the fusion at the end of each rest period against the one the ground truth shows."""
    B = calib.view_frame(d["single_T"])
    rel = (B @ single["err"][:, :3, None])[:, 2, 0] / np.linalg.norm(d["single_T"][:, :3, 3], axis=1)
    est, truth, n = [], [], []
    for seq in sequences(d):
        seq = seq[d["has_gt"][seq]]
        for r in np.unique(d["rest"][seq]):
            period = seq[d["rest"][seq] == r]
            est.append(float(beta[period[-1]]))
            truth.append(float(np.median(rel[seq])))
            n.append(len(period))
    est, truth, n = map(np.array, (est, truth, n))
    stat = lambda m: {"periods": int(m.sum()), "corr": float(np.corrcoef(est[m], truth[m])[0, 1]),
                      "mean_abs_diff": float(np.abs(est[m] - truth[m]).mean()), "mean_abs_truth": float(np.abs(truth[m]).mean())}
    return {"all": stat(np.ones(len(n), bool)), "five_frames_or_more": stat(n >= 5)}


def analyse(d, models, own, part, source):
    """Calibration, all variants and their tables for one way of getting the measurement covariance."""
    d = dict(d)
    M = len(d["im"])
    everything = np.ones(M, bool)
    first = score_rows(d, d["single_T"], np.full((M, 6, 6), np.nan), everything, models)
    t0 = time.time()

    def fit():
        folds = calibrate(d, first["err"], first["gross"], models, own)
        return folds, scale_factors(d, folds, models, first, own)

    stored = fresh(part, source)
    folds, gamma = kept(part, source, fit)
    if not stored and time.time() - t0 > PIECE_SECONDS:
        sys.exit(f"the calibration is stored in {part.name}; run the same command again for the rest")
    pick = lambda key: np.stack([folds[int(k)][key][i] for i, k in enumerate(d["track"])])
    d["single_cov_meas"], d["single_cov_model"], d["single_cov_floor"] = pick("cov_meas"), pick("single_model"), pick("single_floor")
    d["single_cov"] = d["single_cov_floor"] * gamma["single"][:, None, None]
    single = score_rows(d, d["single_T"], d["single_cov"], everything, models)

    out = {(v, N): blank(M, N) for v in VARIANTS for N in WINDOWS if not (v in ONLY_10 and N != 10)}
    for seq in sequences(d):
        run_sequence(d, seq, models[int(d["obj"][seq[0]])].symmetries, folds[int(d["track"][seq[0]])], out, own=own)
    for key in gamma:
        if key != "single":
            out[key]["cov"] = out[key]["cov_floor"] * gamma[key][:, None, None]
    out["noise", 10]["cov"] = out["noise", 10]["cov_floor"] * gamma["full", 10][:, None, None]
    scored = {key: score_rows(d, o["T"], o["cov"], o["ok"], models) for key, o in out.items()}

    rows, n = d["target"], sum(d["n_targets"].values())
    draws = resamples(d, rows)
    summary = {"calibration": "own" if own else "empirical", "accuracy": {}, "coverage": {}, "per_object": {}, "steps": []}
    acc, boots = {}, {}
    acc["single"], boots["single"] = accuracy_row(d, single, everything, None, None, rows, n, draws, False)
    cov = {"single": {st: coverage_row(single["err"], d[c], single["gross"], rows)
                      for st, c in zip(STAGES, ("single_cov_model", "single_cov_floor", "single_cov"))}}
    for (v, N), o in out.items():
        name = f"{v}_{N}"
        acc[name], boots[name] = accuracy_row(d, scored[v, N], o["ok"], o["used"], o["moved"], rows, n, draws,
                                              v in ("consensus_iso", "default", "consensus", "full", "noise"))
        if v in ("full", "noise"):
            keys = dict(zip(STAGES, ("cov_model", "cov_floor", "cov")))
        else:
            keys = {STAGES[1] if v == "oracle" else STAGES[0]: "cov"}
        if v in ("consensus_iso", "default", "consensus", "full", "oracle", "noise"):
            cov[name] = {st: coverage_row(scored[v, N]["err"], o[c], scored[v, N]["gross"], rows) for st, c in keys.items()}
    summary["accuracy"], summary["coverage"] = acc, cov
    for label, a, b in STEPS:
        diff = boots[b] - boots[a]
        now = [acc[b]["t_med"] - acc[a]["t_med"], 100 * (acc[b]["gross"] - acc[a]["gross"]), 100 * (acc[b]["add_recall"] - acc[a]["add_recall"])]
        summary["steps"].append({"step": label, "from": a, "to": b,
                                 **{k: [float(now[i]), *interval(diff[:, i])] for i, k in enumerate(("t_med", "gross", "add"))}})
    for o in np.unique(d["obj"]):
        m = rows & (d["obj"] == o)
        nt = d["n_targets"][int(o)]
        per = {"targets": nt, "answers": int(m.sum())}
        for name, s, ok in (("single", single, everything), ("default_10", scored["default", 10], out["default", 10]["ok"]),
                            ("full_10", scored["full", 10], out["full", 10]["ok"])):
            k = m & ok
            per[name] = {"t_med": float(np.median(s["terr"][k])), "gross": float(s["gross"][k].sum() / nt), "add_recall": float(s["hit"][k].sum() / nt),
                         "cov90": calib.coverage(s["d2"][k], 6)[0.9]["share"],
                         "cov90_no_gross": calib.coverage(s["d2"][k & ~s["gross"]], 6)[0.9]["share"]}
            if name != "single":
                key = (name.split("_")[0], 10)
                per[name]["true_moves"], per[name]["moves_followed"], per[name]["restarts"], per[name]["restarts_without_move"] = restart_counts(
                    d, out[key]["moved"], d["obj"] == o)
        summary["per_object"][int(o)] = per
    summary["beta"] = beta_check(d, out["full", 10]["beta"], single)
    summary["gross_flags"] = gross_flags(d, single, out)
    summary["folds"] = {k: {"sigma": {int(o): list(s) for o, s in f["table"].sigma.items()}, "gamma": f["gamma"],
                            "score_edge": f["score_edge"], "score_factors": f["score_factors"],
                            "floor": {o: np.diag(F).tolist() for o, F in f["floor"].items()}, "floor_pooled": np.diag(f["floor_pooled"]).tolist(),
                            "floor_periods": f["floor_periods"], **{x: f[x] for x in ("s_beta", "r0", "theta0", "n_train")}}
                        for k, f in folds.items()}

    arrays = {k: d[k] for k in ("single_cov", "single_cov_meas", "single_cov_model", "single_cov_floor")}
    arrays.update(single_err=single["err"], single_d2=single["d2"])
    for (v, N), o in out.items():
        arrays.update({f"{v}_{N}_{k}": x for k, x in o.items()})
        arrays.update({f"{v}_{N}_err": scored[v, N]["err"], f"{v}_{N}_d2": scored[v, N]["d2"]})
    return summary, arrays, out


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}"


def report(summary, title):
    text = []
    acc = summary["accuracy"]
    rows = []
    for name, a in acc.items():
        moves = f"{a['restarts']} / {a['true_moves']} ({a['moves_followed']} followed, {a['restarts_without_move']} without a move)" if "restarts" in a else ""
        rows.append([name, a["answers"], a["no_answer"], f"{a['t_med']:.1f} [{a['t_med_lo']:.1f}, {a['t_med_hi']:.1f}]", f"{a['t_p90']:.1f}",
                     f"{a['r_med']:.2f}", f"{pct(a['gross'])} [{pct(a['gross_ci'][0])}, {pct(a['gross_ci'][1])}]",
                     f"{pct(a['add_recall'])} [{pct(a['add_ci'][0])}, {pct(a['add_ci'][1])}]", f"{a['window']:.1f}", moves])
    text += [f"\n### {title}: accuracy on {acc['single']['targets']} targets, eight objects\n",
             table(["variant", "answers", "no answer", "t median mm [95 %]", "t p90 mm", "rot median deg", "gross %", "ADD(-S) %",
                    "window", "restarts / true moves"], rows)]
    rows = [[s["step"], f"{s['from']} -> {s['to']}", *(f"{s[k][0]:+.1f} [{s[k][1]:+.1f}, {s[k][2]:+.1f}]" for k in ("t_med", "gross", "add"))]
            for s in summary["steps"]]
    text += [f"\n### {title}: paired differences\n", table(["step", "rows", "t median mm", "gross, points", "ADD(-S), points"], rows)]
    rows = []
    for name, stages in summary["coverage"].items():
        for stage, both in stages.items():
            for label, c in both.items():
                cell = lambda k, p: f"{pct(c[k][p]['share'])} [{pct(c[k][p]['lo'])}, {pct(c[k][p]['hi'])}]"
                rows.append([name, stage, "all estimates" if label == "all" else "gross removed", c["n"], *(cell("6", str(p)) for p in LEVELS),
                             cell("t", "0.9"), cell("r", "0.9"), f"{c['nees_median']:.1f}"])
    text += [f"\n### {title}: share inside the chi-square bound, %\n",
             table(["variant", "stage", "rows", "n", "6D at 50", "6D at 90", "6D at 99", "translation at 90", "rotation at 90", "NEES median"], rows)]
    rows = [[o, p["targets"], p["answers"], *(f"{p[k]['t_med']:.1f}" for k in ("single", "default_10", "full_10")),
             *(pct(p[k]["gross"]) for k in ("single", "default_10", "full_10")), p["default_10"]["true_moves"],
             f"{p['default_10']['restarts']} ({p['default_10']['moves_followed']})", f"{p['full_10']['restarts']} ({p['full_10']['moves_followed']})"]
            for o, p in summary["per_object"].items()]
    text += [f"\n### {title}: per object (single, default, fitted at N = 10)\n",
             table(["obj", "targets", "answers", "t single", "t default", "t fitted", "gross single %", "gross default %", "gross fitted %", "moves",
                    "restarts default (followed)", "restarts fitted (followed)"], rows)]
    rows = [[k, f["n_train"], f"{f['s_beta']:.4f}", f"{f['r0']:.2f}", f"{f['theta0']:.2f}", f"{f['score_edge']:.3f}",
             " ".join(f"{x:.2f}" for x in f["score_factors"]),
             *(f"{f['gamma'][x]:.2f} ({f['gamma'][x + '_with_gross']:.1f})" for x in ("single", "full_3", "full_10")),
             " ".join(f"{x:.1f}" for x in np.sqrt(f["floor_pooled"][:3])) + " mm, " + " ".join(f"{np.degrees(x):.2f}" for x in np.sqrt(f["floor_pooled"][3:])) + " deg"]
            for k, f in summary["folds"].items()]
    text += [f"\n### {title}: constants of each fold, fitted on the other tracks\n",
             table(["track", "n", "s_beta", "r0", "theta0", "score edge", "variance factor below, above", "scale single (with gross)", "scale fitted_3",
                    "scale fitted_10", "pooled floor sigma"], rows)]
    b = summary["beta"]["all"]
    text.append(f"\ndepth scale against ground truth over {b['periods']} rest periods: correlation {b['corr']:.2f}, "
                f"mean abs difference {b['mean_abs_diff']:.4f} against {b['mean_abs_truth']:.4f}\n\ngross flags: {json.dumps(summary['gross_flags'])}")
    return "\n".join(text)


def fresh(path, source):
    newest = max(source.stat().st_mtime, Path(__file__).stat().st_mtime)
    return path.exists() and path.stat().st_mtime > newest


def kept(path, source, make):
    """A finished part of a long run, stored so that the command can be run in pieces."""
    if fresh(path, source):
        return pickle.loads(path.read_bytes())
    out = make()
    path.write_bytes(pickle.dumps(out))
    return out


def constants(summary):
    """Per fold what Fuser.from_constants takes; the floor is the pooled one, per object under floor_per_object."""
    return {"method": summary["method"], "protocol": PROTOCOL["version"],
            "folds": {k: {"r0": f["r0"], "theta0": f["theta0"], "depth_scale_sigma": f["s_beta"], "floor": f["floor_pooled"],
                          "cov_scale": f["gamma"]["full_10"], "cov_scale_3": f["gamma"]["full_3"], "floor_per_object": f["floor"],
                          "table": f["sigma"], "score_edge": f["score_edge"], "score_factors": f["score_factors"]}
                      for k, f in summary["folds"].items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", choices=sorted([*FILES, "ours"]), required=True)
    ap.add_argument("--run", help="name of the run for --method ours")
    ap.add_argument("--data", default=os.environ.get("POSE6D_DATA"), help="folder with lmo, subs and results, default $POSE6D_DATA")
    ap.add_argument("--still-camera", action="store_true", help="run the fuser with this option; the files are named METHOD-still")
    a = ap.parse_args()
    OPTION["still_camera"] = a.still_camera
    if not a.data:
        ap.error("--data or POSE6D_DATA is needed")
    if a.method == "ours" and not a.run:
        ap.error("--method ours needs --run")
    data = Path(a.data)
    ours = a.method == "ours"
    results = data / "results"
    out_dir = results / "fusion"
    out_dir.mkdir(parents=True, exist_ok=True)
    source = results / f"ours-{a.run}.npz" if ours else data / "subs" / FILES[a.method]
    mark = "-still" if a.still_camera else ""
    stem, prefix = a.method + mark, (f"ours-{a.run}" if ours else a.method) + mark
    d, models, published = load(data, a.method, a.run)

    t0 = time.time()
    halves = {}
    for name in ("own", "empirical") if ours else ("empirical",):
        done = out_dir / f"{prefix}.{name}.part"
        if not fresh(done, source) and halves and time.time() - t0 > PIECE_SECONDS:
            sys.exit(f"{name}: not started; run the same command again")
        halves[name] = kept(done, source, lambda: analyse(d, models, name == "own", out_dir / f"{prefix}.{name}.calib.part", source))
    print(f"computed in {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    part, arrays, out = halves["own" if ours else "empirical"]
    summary = {"method": a.method, "protocol": PROTOCOL, "source": source.name,
               "source_time": time.strftime("%Y-%m-%d %H:%M", time.localtime(source.stat().st_mtime)), **part, "official": {}}
    if ours:
        summary["run"] = a.run
        summary["empirical"] = halves["empirical"][0]
        arrays.update({f"empirical_{k}": v for k, v in halves["empirical"][1].items()})
    arrays.update({k: d[k] for k in ("im", "obj", "track", "rest", "visib", "score", "target", "has_gt", "T_gt", "T_wc", "T_wc_noisy", "single_T")})
    np.savez_compressed(out_dir / f"{stem}.npz", **arrays)

    for v, N, label in SCORED:
        rows = [dict(r) for r in published]
        for i in np.flatnonzero(out[v, N]["ok"]):
            rows[d["csv"][i]].update(R=out[v, N]["T"][i][:3, :3], t=out[v, N]["T"][i][:3, 3])
        path = results / f"{prefix}-{label}_lmo-test.csv"
        new = path.with_suffix(".tmp")
        bop.write_csv(new, rows)
        if path.exists() and path.read_bytes() == new.read_bytes():
            new.unlink()
        else:
            os.replace(new, path)
    for name in (f"ours-{a.run}" if ours else FILES[a.method].split("_")[0], *(f"{prefix}-{label}" for _, _, label in SCORED)):
        done, csv = results / f"{name}.scores.json", results / f"{name}_lmo-test.csv"
        if done.exists() and (not csv.exists() or "-" not in name.removeprefix(prefix) or done.stat().st_mtime > csv.stat().st_mtime):
            summary["official"][name] = json.loads(done.read_text())
    (out_dir / f"{stem}.json").write_text(json.dumps(summary, indent=1))
    (out_dir / f"{stem}.constants.json").write_text(json.dumps(constants(summary), indent=1))
    print(report(summary, stem + (", own covariance" if ours else "")))
    if ours:
        print(report(summary["empirical"], "ours, empirical table"))


if __name__ == "__main__":
    main()
