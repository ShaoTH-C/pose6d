"""Median absolute depth error along the newest ray of a ten-view camera sweep."""
import argparse
import functools
import numpy as np
from scipy.spatial.transform import Rotation

from pose6d import calib, fuse, se3
from pose6d.cli import SIGMA

FRAMES, DISTANCE, DEPTH_SCALE_SIGMA = 10, 750.0, 0.03
SPREADS = 0, 1, 2, 3, 5, 10, 20, 30, 60, 90, 180
TABLE = calib.EmpiricalTable({1: SIGMA})


def scene(rng, spread, common):
    """Measured poses in the world, their covariances and rays, the place of the object and the viewing direction of the newest frame."""
    X = se3.make(Rotation.random(random_state=rng.integers(1 << 30)).as_matrix(), rng.normal(size=3) * 100)
    first, side = np.linalg.qr(rng.normal(size=(3, 2)))[0].T
    angle = np.radians(np.linspace(-0.5, 0.5, FRAMES) * spread)[:, None]
    z = np.cos(angle) * first + np.sin(angle) * side
    x = np.broadcast_to(np.cross(first, side), z.shape)
    T_wc = se3.make(np.stack([x, np.cross(z, x), z], -1), X[:3, 3] - DISTANCE * z)
    T_co = se3.inverse(T_wc) @ X
    T_co = T_co @ se3.exp((calib.sqrtm(np.stack([TABLE.cov(1, T) for T in T_co])) @ rng.normal(size=(FRAMES, 6, 1)))[..., 0])
    T_co[:, :3, 3] *= 1 + common
    rays = (np.swapaxes(T_co[:, :3, :3], 1, 2) @ T_co[:, :3, 3:])[..., 0]
    return T_wc @ T_co, np.stack([TABLE.cov(1, T) for T in T_co]), rays, X[:3, 3], z[-1]


def ratio(x, a, b, pick):
    """Median of column a over that of column b with its 95 % interval over the draws."""
    of = lambda y: np.median(y[..., a], -1) / np.median(y[..., b], -1)
    lo, hi = np.percentile(of(x[pick]), [2.5, 97.5])
    return f"{of(x):.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spreads", nargs="*", type=float, metavar="SPREAD", default=SPREADS, help="degrees between the first and the last viewing direction")
    ap.add_argument("--common", type=float, default=0.0, help="depth error that all frames share, as a fraction of the distance")
    ap.add_argument("--draws", type=int, default=64)
    a = ap.parse_args()
    if a.draws < 1:
        ap.error("--draws must be positive")
    methods = [functools.partial(fuse, still_camera=True), fuse]
    print("| spread (deg) | single (mm) | mean (mm) | still (mm) | still / mean | default (mm) | still / default |")
    print("|---|---|---|---|---|" + "---|---|" * (len(methods) - 1), flush=True)
    for spread in a.spreads:
        rng, off = np.random.default_rng((0, round(10 * spread))), np.zeros((a.draws, 4))
        for row in off:
            Y, cov, rays, place, ray = scene(rng, spread, a.common)
            found = [Y[-1, :3, 3], Y[:, :3, 3].mean(0), *(f(Y, cov, rays=rays, depth_scale_sigma=DEPTH_SCALE_SIGMA).T_wo[:3, 3] for f in methods)]
            row[:len(found)] = np.abs((np.array(found) - place) @ ray)
        pick = np.random.default_rng(0).integers(0, a.draws, (500, a.draws))
        m = np.median(off, 0)
        print(f"| {spread:g} | {m[0]:.1f} | {m[1]:.2f} | {m[2]:.2f} | {ratio(off, 2, 1, pick)} |" + f" {m[3]:.2f} | {ratio(off, 2, 3, pick)} |", flush=True)


if __name__ == "__main__":
    main()
