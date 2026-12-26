"""Every table the README quotes, read from the result files (nothing is computed again).

python benchmarks/tables.py [--data DIR] [--method cdpnv2|gdrnpp|ours]
"""
import argparse
import json
import os
from pathlib import Path

from fusion import FILES, SCORED, STAGES, table
from rescore_published import PUBLISHED

ROWS = ("single", "best_score_10", "mean_10", "weighted_10", "consensus_iso_10", "default_3", "default_10", "full_3", "full_10", "noise_10")
NAMES = {"full_3": "fitted_3", "full_10": "fitted_10", "noise_10": "fitted_10, camera noise 1 mm 0.2 deg"}
LABELS = {f"{v}_{n}": label for v, n, label in SCORED}


def scores(results, name):
    done, csv = results / f"{name}.scores.json", results / f"{name}_lmo-test.csv"
    fused = name.rsplit("-", 1)[-1] in LABELS.values()
    if done.exists() and (not csv.exists() or not fused or done.stat().st_mtime > csv.stat().st_mtime):
        return json.loads(done.read_text())


def ar(s, key="ar"):
    return f"{s[key]:.3f}" if s else ""


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}"


def score_name(summary, row):
    ours = summary["method"] == "ours"
    prefix = f"ours-{summary['run']}" if ours else summary["method"]
    if row == "single":
        return prefix if ours else FILES[summary["method"]].split("_")[0]
    return f"{prefix}-{LABELS[row]}" if row in LABELS else None


def official(summary, results, row):
    name = score_name(summary, row)
    return scores(results, name) if name else None


def leaderboard(results):
    rows = []
    for name, (label, _, pub) in PUBLISHED.items():
        s = scores(results, name)
        rows.append([label, *(f"{x:.3f}" for x in pub), *(ar(s, k) for k in ("ar", "ar_vsd", "ar_mssd", "ar_mspd"))])
    return "### LM-O, BOP19: published and scored again here\n\n" + table(
        ["method", "AR", "VSD", "MSSD", "MSPD", "AR here", "VSD here", "MSSD here", "MSPD here"], rows)


def accuracy(summary, part, results, title, with_ar=True):
    acc = part["accuracy"]
    out = [[NAMES.get(r, r), f"{acc[r]['answers']} / {acc[r]['targets']}", f"{acc[r]['t_med']:.1f} [{acc[r]['t_med_lo']:.1f}, {acc[r]['t_med_hi']:.1f}]",
            f"{acc[r]['t_p90']:.1f}", pct(acc[r]["gross"]), pct(acc[r]["add_recall"], 1), ar(official(summary, results, r)) if with_ar else ""]
           for r in ROWS if r in acc]
    note = ("\n\nMulti-view rows use the camera motion computed from the ground truth of the other objects in each image; "
            "they are not leaderboard entries. Intervals: bootstrap over (object, track) sequences.")
    return f"### {title}: accuracy on the {acc['single']['targets']} BOP targets, eight objects\n\n" + table(
        ["variant", "answers / targets", "t median mm [95 %]", "t p90 mm", "gross %", "ADD(-S) %", "AR"], out) + note


def gammas(part, key):
    g = [f["gamma"][key] for f in part["folds"].values() if key in f["gamma"]]
    return f"{min(g):.1f} to {max(g):.1f}" if g else ""


def coverage(part, title, rows=("single", "default_10", "full_10", "noise_10")):
    cov = part["coverage"]
    out = []
    for r in rows:
        for stage in STAGES:
            if r not in cov or stage not in cov[r]:
                continue
            cells = []
            for which in ("all", "no_gross"):
                c = cov[r][stage][which]["6"]
                cells.append(" / ".join(pct(c[p]["share"]) for p in ("0.5", "0.9", "0.99")))
            out.append([NAMES.get(r, r), stage, *cells, gammas(part, "full_10" if r == "noise_10" else r) if stage == STAGES[2] else ""])
    return f"### {title}: share inside the 6D bound at 50 / 90 / 99 %\n\n" + table(
        ["variant", "covariance", "all estimates", "gross removed", "scale factor"], out)


def per_object(summary, part, results, title):
    s = {r: official(summary, results, r) for r in ("single", "default_10", "full_10")}
    out = []
    for o, p in part["per_object"].items():
        obj_ar = [f"{s[r]['per_obj'][str(o)]['ar']:.3f}" if s[r] and str(o) in s[r]["per_obj"] else "" for r in s]
        d, f = p["default_10"], p["full_10"]
        out.append([o, p["targets"], d["true_moves"], f"{d['restarts']} ({d['moves_followed']})", f"{f['restarts']} ({f['moves_followed']})",
                    " / ".join(f"{p[r]['t_med']:.1f}" for r in s), " / ".join(pct(p[r]["gross"]) for r in s), " / ".join(obj_ar)])
    return f"### {title}: per object, single / default / fitted at N = 10\n\n" + table(
        ["obj", "targets", "moves", "restarts default (moves followed)", "restarts fitted (moves followed)", "t median mm", "gross %", "AR"], out)


def steps(summary, part, results, title):
    out = []
    for s in part["steps"]:
        a, b = (official(summary, results, x) for x in (s["from"], s["to"]))
        out.append([s["step"], f"{NAMES.get(s['from'], s['from'])} -> {NAMES.get(s['to'], s['to'])}",
                    *(f"{s[k][0]:+.1f} [{s[k][1]:+.1f}, {s[k][2]:+.1f}]" for k in ("t_med", "gross", "add")),
                    f"{b['ar'] - a['ar']:+.3f}" if a and b else ""])
    return f"### {title}: paired differences, N = 10 (sequence bootstrap)\n\n" + table(
        ["step", "rows", "t median mm", "gross, points", "ADD(-S), points", "AR"], out)


def method_tables(summary, results):
    parts = [(summary, summary["method"] + (", own covariance" if summary["method"] == "ours" else ""))]
    if "empirical" in summary:
        parts.append((summary["empirical"], "ours, empirical table"))
    text = []
    for i, (part, title) in enumerate(parts):
        text += [accuracy(summary, part, results, title, i == 0), per_object(summary, part, results, title), coverage(part, title),
                 steps(summary, part, results, title)]
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=os.environ.get("POSE6D_DATA"), help="default $POSE6D_DATA")
    ap.add_argument("--method", help="only this method")
    a = ap.parse_args()
    if not a.data:
        ap.error("--data or POSE6D_DATA is needed")
    results = Path(a.data) / "results"
    text = [] if a.method else [leaderboard(results)]
    for path in sorted((results / "fusion").glob("*.json")):
        if path.name.endswith(".constants.json") or a.method not in (None, path.stem):
            continue
        summary = json.loads(path.read_text())
        if summary.get("protocol", {}).get("version") == 2:
            text += method_tables(summary, results)
    print("\n\n".join(text))


if __name__ == "__main__":
    main()
