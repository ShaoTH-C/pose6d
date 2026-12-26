"""The T-LESS check of the fuser: published BOP'19 results fused with the frozen defaults, nothing fitted on T-LESS.

python benchmarks/tless.py --method cdpnv2|gdrnpp [--data DIR]
The protocol is in benchmarks/README.md. Reads DATA/tless and DATA/results/fusion/METHOD.transfer.json, writes
DATA/results/tless/METHOD.npz, METHOD.json and the fused result files, and prints the tables. The official scores come from
score_pieces.py; run again after it to put them in. Finished scenes are kept, a run that would take too long says so.
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import fusion
from pose6d import bop, calib, se3
from pose6d.cli import SIGMA
from pose6d.estimate import Estimate
from pose6d.fuse import DEPTH_SCALE_SIGMA, Fuser
from transfer_constants import single_cov

STEP_DEG = 5
WINDOWS = 3, 10
CLASSES = "continuous", "discrete", "none"
# how estimates find their instance: each lets an instance take one estimate per image, nearest does not look who else took it
MAIN, OTHER = "each", "nearest"
PIECE_SECONDS = 250


def load(data, method):
    """One row per estimate that counts: the inst_count best scored ones of every target."""
    models = bop.load_models(data / "tless" / "models_eval", STEP_DEG)
    info = json.loads((data / "tless" / "models_eval" / "models_info.json").read_text())
    kind = {int(o): CLASSES[0] if i.get("symmetries_continuous") else CLASSES[1] if i.get("symmetries_discrete") else CLASSES[2]
            for o, i in info.items()}
    wanted = {(t["scene_id"], t["im_id"], t["obj_id"]): t["inst_count"] for t in bop.load_targets(data / "tless" / "test_targets_bop19.json")}
    found = {}
    for r in bop.read_csv(data / "subs" / f"{method}_tless-test.csv"):
        found.setdefault((r["scene_id"], r["im_id"], r["obj_id"]), []).append(r)
    rows = [(k, r) for k, n in sorted(wanted.items()) for r in sorted(found.get(k, []), key=lambda r: -r["score"])[:n]]
    scenes = {s: bop.load_scene(data / "tless" / "test_primesense" / f"{s:06d}") for s in sorted({s for s, _, _ in wanted})}
    track = {s: bop.camera_track(scene) for s, scene in scenes.items()}
    d = {"track": np.array([k[0] for k, _ in rows]), "im": np.array([k[1] for k, _ in rows]), "obj": np.array([k[2] for k, _ in rows]),
         "score": np.array([r["score"] for _, r in rows]), "time": np.array([r["time"] for _, r in rows]),
         "single_T": np.stack([se3.make(se3.project_rotation(r["R"]), r["t"]) for _, r in rows]),
         "T_wc": np.stack([track[s][im][1] for (s, im, _), _ in rows]),
         "has_gt": np.ones(len(rows), bool), "rest": np.zeros(len(rows), int)}
    d["kind"] = np.array([kind[o] for o in d["obj"]])
    n_targets = {c: {} for c in CLASSES}
    for (_, _, o), n in wanted.items():
        n_targets[kind[o]][o] = n_targets[kind[o]].get(o, 0) + n
    return d, models, scenes, wanted, n_targets


def singular(cov):
    """The file of CDPNv2 has poses up to 1e47 mm away, whose covariance cannot be inverted in double precision."""
    return np.linalg.cond(cov) > 1e15


def sound(cov):
    """With the unit matrix in place of a singular covariance such a pose counts as outside of its bound."""
    return np.where(singular(cov)[:, None, None], np.eye(6), cov)


def assign(group, places, positions, reach, one_each):
    """Instance index per estimate of one image, None where a new instance starts: closest pairs first, none beyond reach."""
    out = dict.fromkeys(group)
    pairs = sorted((np.linalg.norm(places[i] - p), i, k) for i in group for k, p in enumerate(positions))
    taken = set()
    for dist, i, k in pairs:
        if dist <= reach and out[i] is None and not (one_each and k in taken):
            out[i] = k
            taken.add(k)
    return out


def follow(d, rows, model, make, estimate, one_each):
    """Fuses the estimates of one object in one scene, image by image. rows: indices in image order, best score first in an image."""
    places = dict(zip(rows, (d["T_wc"][rows] @ d["single_T"][rows])[:, :3, 3]))
    # nothing else is within a diameter of a pose that far away: it stays alone and keeps its pose, without the fuser
    out = {i: (d["single_T"][i], np.eye(6), -1, [i], np.ones(1, bool), False) for i in rows if singular(estimate(i).cov)}
    rows, instances = [i for i in rows if i not in out], []
    for im in dict.fromkeys(d["im"][rows]):
        group = [i for i in rows if d["im"][i] == im]
        batches = [group] if one_each else [[i] for i in group]
        for batch in batches:
            where = assign(batch, places, [f.T_wo[:3, 3] for f, _ in instances], model.diameter, one_each)
            for i, k in where.items():
                if k is None:
                    k = len(instances)
                    instances.append((make(), []))
                fuser, used = instances[k]
                fuser.add(estimate(i), d["T_wc"][i])
                used.append(i)
                out[i] = se3.inverse(d["T_wc"][i]) @ fuser.T_wo, fuser.cov, k, used[-fuser.window:], fuser.inliers.copy(), fuser.moved
    return out


def window_mean(d, used, syms):
    Y = d["T_wc"][used] @ d["single_T"][used]
    return se3.inverse(d["T_wc"][used[-1]]) @ fusion.chordal_mean(Y, syms)


def fuse_object(d, obj, model, constants):
    """All runs on one object of a scene, by name and row. The constants of LM-O only run with the main rule."""
    out = {}
    rows = [int(i) for i in np.flatnonzero(d["obj"] == obj)]
    table = calib.EmpiricalTable({obj: SIGMA})
    lmo = calib.EmpiricalTable({obj: tuple(constants["table"]["sigma"])})
    plain = lambda i: Estimate(obj, d["single_T"][i], table.cov(obj, d["single_T"][i]))
    fitted = lambda i: Estimate(obj, d["single_T"][i], lmo.cov(obj, d["single_T"][i]))
    for rule, suffix in ((MAIN, ""), (OTHER, f"_{OTHER}")):
        for N in WINDOWS:
            kw = {"symmetries": model.symmetries, "window": N, **fusion.OPTION}
            scale = constants["cov_scale" if N == 10 else f"cov_scale_{N}"]
            for name, estimate, make in (("default", plain, lambda: Fuser(**kw)),
                                         ("lmo", fitted, lambda: Fuser.from_constants({**constants, "cov_scale": scale}, **kw))):
                if name == "default" or rule == MAIN:
                    out[f"{name}_{N}{suffix}"] = follow(d, rows, model, make, estimate, rule == "each")
        of = out[f"default_10{suffix}"]
        out[f"mean_10{suffix}"] = {i: (window_mean(d, of[i][3], model.symmetries), None, *of[i][2:]) for i in rows}
    return out


def kept(path, make):
    if not path.exists():
        path.with_suffix(".tmp").write_bytes(pickle.dumps(make()))
        path.with_suffix(".tmp").replace(path)
    return pickle.loads(path.read_bytes())


def match(d, T, scenes, wanted, models):
    """The ground truth each estimate is compared with.

    As in the toolkit only the inst_count most visible instances count, estimates choose in the order of their score and an instance
    is used once. An estimate that is a gross failure for every free instance waits until the others have chosen.
    """
    T_gt = np.full((len(T), 4, 4), np.nan)
    keys = np.stack([d["track"], d["im"], d["obj"]], 1)
    for key in np.unique(keys, axis=0):
        scene, im, obj = map(int, key)
        rows = np.flatnonzero((keys == key).all(1))
        model, info = models[obj], scenes[scene].info[im]
        order = sorted(range(len(info)), key=lambda j: -info[j]["visib_fract"])
        free = [scenes[scene].gt[im][j][1] for j in order if scenes[scene].gt[im][j][0] == obj][:wanted[scene, im, obj]]
        rest = sorted(rows, key=lambda i: -d["score"][i])
        for limit in (True, False):
            for i in list(rest):
                best = None
                for j, G in enumerate(free):
                    e, terr, rerr = fusion.errors(G, T[i], model.symmetries)
                    if limit and (terr > 0.5 * model.diameter or rerr > 30):
                        continue
                    cost = e[:3] @ e[:3] + 50 ** 2 * e[3:] @ e[3:]
                    if best is None or cost < best[0]:
                        best = cost, j
                if best:
                    T_gt[i] = free.pop(best[1])
                    rest.remove(i)
    return T_gt


def piece(d, scene, scenes, models, wanted, constants, parts):
    """Everything of one scene that is not a statistic: poses, covariances and errors of every run."""
    at = np.flatnonzero(d["track"] == scene)
    e = {k: v[at] for k, v in d.items()}
    M = len(at)
    nothing, sure = np.full((M, 6, 6), np.nan), np.ones(M, bool)
    out, runs = {}, {}
    for o in map(int, np.unique(e["obj"])):
        for name, run in kept(parts / f"{scene:06d}-{o}.pkl", lambda: fuse_object(e, o, models[o], constants)).items():
            runs.setdefault(name, {}).update(run)

    def keep(name, T, cov, **more):
        s = fusion.score_rows({**e, "T_gt": match(e, T, scenes, wanted, models)}, T, cov, sure, models)
        out[name] = {"T": T, "cov": cov, **more, **s}

    keep("single", e["single_T"], nothing)
    for name, run in runs.items():
        T, cov, inst, window, inl, moved = ([run[i][k] for i in range(M)] for k in range(6))
        used, inside = np.full((M, 10), -1), np.zeros((M, 10), bool)
        for i in range(M):
            used[i, :len(window[i])] = at[window[i]]
            inside[i, len(window[i]) - len(inl[i]):len(window[i])] = inl[i]
        keep(name, np.stack(T), nothing if name.startswith("mean") else np.stack(cov),
             instance=np.array(inst), used=used, inl=inside, moved=np.array(moved))
    return out


def gross_windows(runs, suffix=""):
    """Windows of ten with a gross single-frame error in them, and what the fusion made of them."""
    single, mean, fused = runs["single"], runs[f"mean_10{suffix}"], runs[f"default_10{suffix}"]
    used = fused["used"]
    bad = single["gross"]
    count = np.where(used >= 0, bad[used], False).sum(1)
    size = (used >= 0).sum(1)
    out = {"windows": len(used), "with_gross": int((count > 0).sum())}
    for label, m in (("no gross frame", count == 0), ("a gross frame, not the newest", (count > 0) & ~bad), ("newest frame gross", bad),
                     ("newest frame gross, most others good", bad & (count - 1 < 0.5 * (size - 1))),
                     ("half or more of the window gross", (count > 0) & (count >= 0.5 * size))):
        out[label] = {"n": int(m.sum()), **{f"{k}_{x}": float(v) for k, s in (("single", single), ("mean", mean), ("fused", fused))
                                            for x, v in (("t_med", np.median(s["terr"][m]) if m.any() else np.nan), ("gross", s["gross"][m].sum()))}}
    return out


def analyse(d, runs, n_targets, constants, data, method, stem):
    M = len(d["obj"])
    sure = np.ones(M, bool)
    summary = {"accuracy": {}, "difference": {}, "classes": {}, "coverage": {}, "gross_windows": gross_windows(runs),
               f"gross_windows_{OTHER}": gross_windows(runs, f"_{OTHER}"), "rule": MAIN, "official": {}}
    n_targets["all"] = {o: n for c in CLASSES for o, n in n_targets[c].items()}
    groups = {"all": sure, **{c: d["kind"] == c for c in CLASSES}}
    for group, rows in groups.items():
        n = sum(n_targets[group].values())
        draws = fusion.resamples(d, rows)
        acc, boots = {}, {}
        for name, s in runs.items():
            acc[name], boots[name] = fusion.accuracy_row(d, s, sure, s.get("used"), None, rows, n, draws, False)
        diff = {}
        for name in runs:
            if name != "single":
                now = [acc[name]["t_med"] - acc["single"]["t_med"], 100 * (acc[name]["gross"] - acc["single"]["gross"]),
                       100 * (acc[name]["add_recall"] - acc["single"]["add_recall"])]
                diff[name] = {k: [float(now[i]), *fusion.interval((boots[name] - boots["single"])[:, i])] for i, k in enumerate(("t_med", "gross", "add"))}
        if group == "all":
            summary["accuracy"], summary["difference"] = acc, diff
        else:
            summary["classes"][group] = {"accuracy": acc, "difference": diff}

    single, T, obj = runs["single"], d["single_T"], d["obj"]
    default = calib.EmpiricalTable(dict.fromkeys(np.unique(obj).tolist(), SIGMA))
    lmo = calib.EmpiricalTable(dict.fromkeys(np.unique(obj).tolist(), tuple(constants["table"]["sigma"])))
    covs = {"single, default": (single, single_cov(default, T, obj, DEPTH_SCALE_SIGMA, 0)),
            "single, lmo": (single, single_cov(lmo, T, obj, constants["depth_scale_sigma"], np.diag(constants["floor"])) * constants["cov_scale_single"])}
    for N in WINDOWS:
        for name in ("default", "lmo"):
            covs[f"fused {N}, {name}"] = runs[f"{name}_{N}"], runs[f"{name}_{N}"]["cov"]
    for name, (s, cov) in covs.items():
        summary["coverage"][name] = {g: fusion.coverage_row(s["err"], sound(cov), s["gross"], rows) for g, rows in groups.items()}
    for key, name in (("single", method), *((x, f"{stem}-{x}") for x in FILES)):
        path = data / "results" / "tless" / f"{name}.scores.json"
        if path.exists():
            s = summary["official"][key] = json.loads(path.read_text())
            s["classes"] = {c: sum(s["per_obj"][str(o)]["ar"] * n for o, n in n_targets[c].items()) / sum(n_targets[c].values()) for c in CLASSES}
    return summary


FILES = {"default3": "default_3", "default10": "default_10", "mean10": "mean_10",
         f"{OTHER}10": f"default_10_{OTHER}", f"{OTHER}mean10": f"mean_10_{OTHER}"}
SHOWN = (("single frame", "single", "single"), ("mean of 10", "mean_10", "mean10"), ("fused 3", "default_3", "default3"), ("fused 10", "default_10", "default10"),
         (f"mean of 10, {OTHER}", f"mean_10_{OTHER}", f"{OTHER}mean10"), (f"fused 10, {OTHER}", f"default_10_{OTHER}", f"{OTHER}10"),
         ("fused 3, LM-O constants", "lmo_3", None), ("fused 10, LM-O constants", "lmo_10", None))


def verdict(summary, run="default_10", file="default10"):
    official = summary["official"]
    if "single" not in official or file not in official:
        return "no official scores yet"
    if official[file]["ar"] < official["single"]["ar"]:
        return "worse"
    return "carries over" if summary["difference"][run]["t_med"][2] < 0 else "no better"


def report(summary, method):
    span = lambda x, f: f"{x[0]:{f}} [{x[1]:{f}}, {x[2]:{f}}]"
    mm = lambda x: f"{x:.1f}" if x < 1e5 else f"{x:.0e}"
    lines = [f"## {method} on T-LESS", "", "| | AR | VSD | MSSD | MSPD | median mm | gross % | ADD(-S) % |", "|---|---|---|---|---|---|---|---|"]
    for label, run, file in SHOWN:
        a, s = summary["accuracy"][run], summary["official"].get(file)
        scores = " | ".join(f"{s[k]:.3f}" for k in ("ar", "ar_vsd", "ar_mssd", "ar_mspd")) if s else "- | - | - | -"
        lines.append(f"| {label} | {scores} | {span([a['t_med'], a['t_med_lo'], a['t_med_hi']], '.1f')} | {100 * a['gross']:.1f} | "
                     f"{span([100 * a['add_recall'], 100 * a['add_ci'][0], 100 * a['add_ci'][1]], '.1f')} |")
    lines += ["", "| against the single frame | median mm | gross, points | ADD(-S), points |", "|---|---|---|---|"]
    for label, run, _ in SHOWN[1:]:
        x = summary["difference"][run]
        lines.append(f"| {label} | {span(x['t_med'], '+.2f')} | {span(x['gross'], '+.1f')} | {span(x['add'], '+.1f')} |")
    lines += ["", f"fused 10 against the single frame: {verdict(summary)}; {OTHER}: {verdict(summary, f'default_10_{OTHER}', f'{OTHER}10')}", "",
              "| symmetry | targets | answers | AR single / mean / fused | single mm | mean of 10 | fused 10 | difference | gross % single / mean / fused | ADD(-S) % single / mean / fused |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for c in CLASSES:
        a, x = summary["classes"][c]["accuracy"], summary["classes"][c]["difference"]["default_10"]
        ar = " / ".join(f"{summary['official'][f]['classes'][c]:.3f}" if f in summary["official"] else "-" for f in ("single", "mean10", "default10"))
        three = lambda k: " / ".join(f"{100 * a[r][k]:.1f}" for r in ("single", "mean_10", "default_10"))
        lines.append(f"| {c} | {a['single']['targets']} | {a['single']['answers']} | {ar} | {a['single']['t_med']:.1f} | {a['mean_10']['t_med']:.1f} | {a['default_10']['t_med']:.1f} | "
                     f"{span(x['t_med'], '+.2f')} | {three('gross')} | {three('add_recall')} |")
    for title, key in (("windows of ten", "gross_windows"), (f"windows of ten, {OTHER}", f"gross_windows_{OTHER}")):
        g = summary[key]
        lines += ["", f"{title}: {g['with_gross']} of {g['windows']} ({100 * g['with_gross'] / g['windows']:.1f} %) hold a gross single-frame error", "",
                  "| | n | median mm single / mean / fused | gross single / mean / fused |", "|---|---|---|---|"]
        for label, row in g.items():
            if isinstance(row, dict):
                lines.append(f"| {label} | {row['n']} | " + " / ".join(mm(row[k + "_t_med"]) for k in ("single", "mean", "fused")) + " | "
                             + " / ".join(f"{row[k + '_gross']:.0f}" for k in ("single", "mean", "fused")) + " |")
    lines += ["", "| inside the stated 50 / 90 / 99 % bound | all | without gross | median d2 (5.35) all / without gross |", "|---|---|---|---|"]
    for name, row in summary["coverage"].items():
        cells = [" / ".join(f"{100 * row['all'][k]['6'][str(p)]['share']:.1f}" for p in fusion.LEVELS) for k in ("all", "no_gross")]
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | {row['all']['all']['nees_median']:.1f} / {row['all']['no_gross']['nees_median']:.1f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", choices=("cdpnv2", "gdrnpp"), required=True)
    ap.add_argument("--data", default=os.environ.get("POSE6D_DATA"), required="POSE6D_DATA" not in os.environ, help="default $POSE6D_DATA")
    ap.add_argument("--part", default="0/1", metavar="I/N", help="every N-th scene, so that several runs can work side by side")
    ap.add_argument("--still-camera", action="store_true", help="as in fusion.py, with the constants of transfer_constants.py --still-camera")
    a = ap.parse_args()
    t0 = time.time()
    fusion.OPTION["still_camera"] = a.still_camera
    stem = a.method + ("-still" if a.still_camera else "")
    data = Path(a.data)
    folder = data / "results" / "tless"
    parts = folder / f"{stem}.parts"
    parts.mkdir(parents=True, exist_ok=True)
    constants = json.loads((data / "results" / "fusion" / f"{stem}.transfer.json").read_text())
    d, models, scenes, wanted, n_targets = load(data, a.method)
    first, step = map(int, a.part.split("/"))
    for s in sorted(scenes)[first::step]:
        path = parts / f"{s:06d}.pkl"
        if path.exists():
            continue
        if time.time() - t0 > PIECE_SECONDS:
            break
        t1 = time.time()
        kept(path, lambda: piece(d, s, scenes, models, wanted, constants, parts))
        for p in parts.glob(f"{s:06d}-*.pkl"):
            p.unlink()
        print(f"scene {s}: {int((d['track'] == s).sum())} estimates, {time.time() - t1:.0f} s", flush=True)
    todo = [s for s in scenes if not (parts / f"{s:06d}.pkl").exists()]
    if todo:
        sys.exit(f"{len(todo)} scenes are not done; run the same command again")

    done = [pickle.loads((parts / f"{s:06d}.pkl").read_bytes()) for s in sorted(scenes)]
    runs = {name: {k: np.concatenate([p[name][k] for p in done]) for k in done[0][name]} for name in done[0]}
    for label, name in FILES.items():
        path = folder / f"{stem}-{label}_tless-test.csv"
        new = path.with_suffix(".tmp")
        bop.write_csv(new, [{"scene_id": d["track"][i], "im_id": d["im"][i], "obj_id": d["obj"][i], "score": d["score"][i], "time": d["time"][i],
                             "R": T[:3, :3], "t": T[:3, 3]} for i, T in enumerate(runs[name]["T"])])
        if path.exists() and path.read_bytes() == new.read_bytes():  # the scores of an unchanged file stay valid
            new.unlink()
        else:
            new.replace(path)
    summary = {"method": a.method, "constants": constants, **analyse(d, runs, n_targets, constants, data, a.method, stem)}
    summary["verdict"] = verdict(summary)
    np.savez_compressed(folder / f"{stem}.npz", **{**d, **{f"{name}_{k}": x for name, r in runs.items() for k, x in r.items()}})
    (folder / f"{stem}.json").write_text(json.dumps(summary, indent=1))
    print(report(summary, stem))


if __name__ == "__main__":
    main()
