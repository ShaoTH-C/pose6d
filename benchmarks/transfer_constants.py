"""Fusion constants fitted on all LM-O targets of one method, to be used on another dataset.

python benchmarks/transfer_constants.py --method cdpnv2|gdrnpp [--data DIR]
One noise row for all objects instead of one per object, no factor for the score. Writes DATA/results/fusion/METHOD.transfer.json;
Fuser.from_constants reads it. Everything else is fitted as in fusion.py.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2

import fusion
from pose6d import calib
from pose6d.estimate import Estimate
from pose6d.fuse import Fuser


def single_cov(table, T, obj, s_beta, floor):
    return np.stack([calib.with_depth_scale(table.cov(o, t), t, s_beta) + floor for o, t in zip(obj, T)])


def fit(d, models):
    M, m = len(d["im"]), d["target"]
    T, obj = d["single_T"], d["obj"]
    single = fusion.score_rows(d, T, np.full((M, 6, 6), np.nan), np.ones(M, bool), models)
    err, good = single["err"], ~single["gross"]
    cen = fusion.centred(err[m], T[m], obj[m])
    row = calib.fit_empirical(cen, T[m], np.zeros(m.sum(), int)).sigma[0]
    table = calib.EmpiricalTable(dict.fromkeys(models, row))
    cov = np.stack([table.cov(o, t) for o, t in zip(obj, T)])
    period = obj * 10000 + d["track"] * 100 + d["rest"]
    r0, theta0 = calib.fit_correlation(cen, cov[m], fusion.rays_of(T[m]), period[m], max_d2=chi2.ppf(0.99, 6))
    s_beta = calib.fit_depth_scale_sigma(err[m], T[m], obj[m])
    _, floor, periods = fusion.fit_floors(d, m, {"cov_meas": cov, "r0": r0, "theta0": theta0, "s_beta": s_beta}, models)
    out = {"table": {"sigma": list(row)}, "r0": r0, "theta0": theta0, "depth_scale_sigma": s_beta, "floor": np.diag(floor).tolist(),
           "floor_periods": sum(periods.values()), "targets": int(m.sum())}

    d2 = calib.nees(err, single_cov(table, T, obj, s_beta, floor))
    out["cov_scale_single"] = calib.conformal_factor(d2[m & good], 6)
    for N, name in ((10, "cov_scale"), (3, "cov_scale_3")):
        fused = fusion.blank(M, N)
        for seq in fusion.sequences(d):
            o = int(obj[seq[0]])
            f = Fuser(symmetries=models[o].symmetries, window=N, r0=r0, theta0=theta0, depth_scale_sigma=s_beta, floor=floor, **fusion.OPTION)
            fusion.run_fuser(d, seq, fused, f, lambda i: Estimate(o, T[i], cov[i]))
        s = fusion.score_rows(d, fused["T"], fused["cov"], fused["ok"], models)
        out[name] = calib.conformal_factor(s["d2"][m & fused["ok"] & ~s["gross"]], 6)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--method", choices=sorted(fusion.FILES), required=True)
    ap.add_argument("--data", default=os.environ.get("POSE6D_DATA"), required="POSE6D_DATA" not in os.environ)
    ap.add_argument("--still-camera", action="store_true", help="as in fusion.py")
    a = ap.parse_args()
    fusion.OPTION["still_camera"] = a.still_camera
    data = Path(a.data)
    d, models, _ = fusion.load(data, a.method)
    out = {"method": a.method, "source": fusion.FILES[a.method], "fitted": time.strftime("%Y-%m-%d %H:%M:%S"), **fit(d, models)}
    path = data / "results" / "fusion" / f"{a.method}{'-still' if a.still_camera else ''}.transfer.json"
    path.write_text(json.dumps(out, indent=1))
    print(path)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
