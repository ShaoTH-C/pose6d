"""Depth rasteriser in place of bop_toolkit's OpenGL renderers, and the BOP19 evaluation run with it.

Started by scoring.py in the toolkit's own interpreter: _bop_raster.py TOOLKIT DATASETS CSV EVAL_DIR
"""
import runpy
import sys
from pathlib import Path

import numpy as np

CHUNK = 1_000_000  # candidate pixels per pass
NEAR = 1e-3


def depth_map(points, faces, fx, fy, cx, cy, width, height):
    """z-buffer of a triangle mesh given in camera coordinates, 0 where nothing is hit."""
    x, y, z = points.T
    front = z > NEAR
    faces = faces[front[faces].all(1)]
    iz = 1 / np.where(front, z, 1.0)
    # OpenGL samples pixel i at i + 0.5
    u = (fx * x * iz + cx - 0.5)[faces]
    v = (fy * y * iz + cy - 0.5)[faces]
    iz = iz[faces]
    area = (u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0]) - (u[:, 2] - u[:, 0]) * (v[:, 1] - v[:, 0])

    x0 = np.clip(np.ceil(u.min(1)), 0, width).astype(int)
    y0 = np.clip(np.ceil(v.min(1)), 0, height).astype(int)
    nx = np.clip(np.floor(u.max(1)), -1, width - 1).astype(int) - x0 + 1
    ny = np.clip(np.floor(v.max(1)), -1, height - 1).astype(int) - y0 + 1
    keep = (nx > 0) & (ny > 0) & (np.abs(area) > 1e-12)
    u, v, iz, area, x0, y0, nx, ny = (a[keep] for a in (u, v, iz, area, x0, y0, nx, ny))

    n = nx * ny
    end = np.cumsum(n)
    best = np.zeros(width * height)
    for g in np.unique(end // CHUNK):
        s = np.flatnonzero(end // CHUNK == g)
        k = np.repeat(s, n[s])
        i = np.arange(len(k)) - np.repeat(np.cumsum(n[s]) - n[s], n[s])
        px, py = x0[k] + i % nx[k], y0[k] + i // nx[k]
        du, dv = u[k] - px[:, None], v[k] - py[:, None]
        a = (du[:, 1] * dv[:, 2] - du[:, 2] * dv[:, 1]) / area[k]
        b = (du[:, 2] * dv[:, 0] - du[:, 0] * dv[:, 2]) / area[k]
        c = 1 - a - b
        hit = (a >= 0) & (b >= 0) & (c >= 0)
        # 1/z is linear in the image
        w = a * iz[k, 0] + b * iz[k, 1] + c * iz[k, 2]
        np.maximum.at(best, (py * width + px)[hit], w[hit])
    depth = np.divide(1.0, best, out=np.zeros_like(best), where=best > 0)
    return depth.reshape(height, width)


def evaluate(toolkit, datasets, csv, eval_dir):
    sys.path[0] = str(toolkit)  # was the folder of this file, whose module names are common ones
    from bop_toolkit_lib import common_utils, config, inout
    from bop_toolkit_lib.rendering import renderer

    class Raster(renderer.Renderer):
        def __init__(self, width, height, *_, **__):
            super().__init__(width, height)
            self.mesh = {}

        def add_object(self, obj_id, model_path, **_):
            ply = inout.load_ply(model_path)
            self.mesh[obj_id] = ply["pts"], ply["faces"].astype(int)

        def render_object(self, obj_id, R, t, fx, fy, cx, cy):
            pts, faces = self.mesh[obj_id]
            return {"depth": depth_map(pts @ R.T + t.ravel(), faces, fx, fy, cx, cy, self.width, self.height)}

    # the toolkit starts its steps as processes, which would not see the renderer
    def run_here(cmd, _message):
        argv, sys.argv = sys.argv, [str(c) for c in cmd[1:]]
        try:
            runpy.run_path(sys.argv[0], run_name="__main__")
        finally:
            sys.argv = argv

    config.datasets_path = str(datasets)
    common_utils.run_subprocess = run_here
    renderer.create_renderer = Raster
    run_here(["python", toolkit / "scripts" / "eval_bop19_pose.py", "--num_workers=1", "--renderer_type=raster",
              f"--result_filenames={csv.name}", f"--results_path={csv.parent}", f"--eval_path={eval_dir}"], "")


if __name__ == "__main__":
    evaluate(*(Path(a).resolve() for a in sys.argv[1:5]))
