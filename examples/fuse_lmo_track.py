"""One object of LM-O along one camera track: published single-frame poses against their fusion.
Reads the data folder named by POSE6D_DATA (default data).

The covariance is a rough guess for every object, good enough to weight the views and to reject bad ones. The fused sigma that
comes out of it is too small; benchmarks/fusion.py fits the covariance to each method and object."""
import os
import sys
from pathlib import Path

import numpy as np

import pose6d
from pose6d import bop, calib, se3

OBJ, TRACK = 8, 0  # driller, the first of four tracks
data = Path(os.environ.get("POSE6D_DATA", "data"))
folder, csv = data / "lmo" / "test" / "000002", data / "subs" / "cdpnv2-pbr_lmo-test.csv"
if not (folder.is_dir() and csv.is_file()):
    sys.exit(f"{data} has no lmo/ and subs/; supply LM-O and published BOP results")

scene = bop.load_scene(folder)
model = bop.load_models(data / "lmo" / "models")[OBJ]
track = bop.camera_track(scene, leave_out=OBJ)
table = calib.EmpiricalTable({OBJ: (4.0, 0.02, np.radians(3))})
fuser = pose6d.Fuser(symmetries=model.symmetries, window=10)

print("image  single mm  fused mm  sigma mm  views used")
rows = [r for r in bop.read_csv(csv) if r["obj_id"] == OBJ and track[r["im_id"]][0] == TRACK]
for r in sorted(rows, key=lambda r: r["im_id"]):
    T_co, T_wc = se3.make(r["R"], r["t"]), track[r["im_id"]][1]
    fuser.add(pose6d.Estimate(OBJ, T_co, table.cov(OBJ, T_co)), T_wc)
    fused = se3.inverse(T_wc) @ fuser.T_wo
    truth = dict(scene.gt[r["im_id"]])[OBJ]
    single_mm, fused_mm = (np.linalg.norm(T[:3, 3] - truth[:3, 3]) for T in (T_co, fused))
    sigma = np.linalg.eigvalsh(fuser.cov[:3, :3])[-1] ** 0.5
    print(f"{r['im_id']:5d}{single_mm:11.1f}{fused_mm:10.1f}{sigma:10.1f}  {fuser.inliers.sum()}/{len(fuser.inliers)}{'  moved' if fuser.moved else ''}")
