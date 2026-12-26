"""A static object seen from eight camera poses: single-frame poses with a long error along the
viewing ray, two gross failures, a shared depth-scale error. No data needed."""
import numpy as np

import pose6d
from pose6d import calib, se3

rng = np.random.default_rng(0)
T_wo = se3.exp(np.array([40.0, -20.0, 900.0, 0.3, -0.2, 0.5]))
beta = 0.02
fuser = pose6d.Fuser(window=10, depth_scale_sigma=0.03)

print(" view  single mm  fused mm  sigma mm  inliers")
for k in range(8):
    a = np.radians(-35 + 10 * k)
    T_wc = se3.exp(np.array([900 * np.sin(a), 0, 900 * (1 - np.cos(a)), 0, a, 0]))
    T_co = se3.inverse(T_wc) @ T_wo

    B = calib.view_frame(T_co)
    cov = np.zeros((6, 6))
    cov[:3, :3] = B.T @ np.diag([3.0, 3.0, 15.0]) ** 2 @ B
    cov[3:, 3:] = np.eye(3) * np.radians(3.0) ** 2

    T_meas = T_co @ se3.exp(rng.multivariate_normal(np.zeros(6), cov))
    T_meas[:3, 3] *= 1 + beta
    if k in (2, 5):
        T_meas = T_meas @ se3.exp(np.array([0, 0, 0, 0, 0, np.pi / 2]))

    est = pose6d.Estimate(obj_id=1, T_co=T_meas, cov=calib.with_depth_scale(cov, T_meas, 0.03), cov_meas=cov)
    fuser.add(est, T_wc)

    single = np.linalg.norm((T_wc @ T_meas)[:3, 3] - T_wo[:3, 3])
    fused = np.linalg.norm(fuser.T_wo[:3, 3] - T_wo[:3, 3])
    sigma = np.sqrt(np.linalg.eigvalsh(fuser.cov[:3, :3])[-1])
    print(f"{k:5d} {single:10.1f} {fused:9.1f} {sigma:9.1f}  {int(fuser.inliers.sum())}/{len(fuser.inliers)}")

print(f"depth scale {fuser.depth_scale:+.3f} +- {fuser.depth_scale_sigma:.3f} (true {beta:+.3f})")
