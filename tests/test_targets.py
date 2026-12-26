import json
import os
import pickle
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial import cKDTree

from pose6d.train.cache import Cache
from pose6d.train.targets import cut, decode_xyz, encode_xyz, object_coords, target_map, window

K = np.array([[572.4114, 0, 325.2611], [0, 573.57043, 242.04899], [0, 0, 1]])
DATA = Path(os.environ.get("POSE6D_DATA", "no data"))
SCENES = sorted(int(f.name[:6]) for f in (DATA / "cache").glob("*.idx.npy"))
cached = pytest.mark.parametrize("scene", SCENES or [pytest.param(None, marks=pytest.mark.skip("no crop cache under POSE6D_DATA"))])


def cell_centres(win, n=128):
    """Image position of the window's cells, written out here and not taken from the code under test."""
    cx, cy, side = (float(v) for v in win)
    g = (np.arange(n) + 0.5) * side / n - side / 2
    return np.stack(np.meshgrid(cx + g, cy + g), -1)


def project(x, K, T):
    p = (x @ T[:3, :3].T + T[:3, 3]) @ K.T
    return p[:, :2] / p[:, 2:]


@pytest.fixture
def plane():
    """Pose of a tilted plane z_o = 0 and its depth image."""
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array([0.9, -0.4, 0.3]))[0]
    T[:3, 3] = 40, -25, 900
    v, u = np.mgrid[:480, :640]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
    return T, ((T[:3, 2] @ T[:3, 3]) / (rays @ T[:3, 2])).astype(np.float32)


def test_code_round_trip():
    rng = np.random.default_rng(0)
    q = rng.uniform(-1, 1, (128, 128, 3)).astype(np.float32)
    mask = rng.random((128, 128)) < 0.4
    q[0, :2], mask[0, :2] = [[-1, -1, -1], [1, 1, 1]], True
    code = encode_xyz(q, mask)
    back, seen = decode_xyz(code)
    assert code.dtype == np.uint16 and back.dtype == np.float32
    assert (seen == mask).all() and not back[~mask].any()
    assert np.abs(back - q)[mask].max() < 2 / 65534


def test_object_coords_on_a_plane(plane):
    T, depth = plane
    mask = np.zeros(depth.shape, bool)
    mask[150:350, 200:500] = True
    x = object_coords(depth, mask, K, T)
    v, u = np.nonzero(mask)
    assert np.abs(x[mask][:, 2]).max() < 1e-3
    assert np.abs(project(x[mask].astype(float), K, T) - np.stack([u, v], -1)).max() < 1e-3
    assert not x[~mask].any()


@pytest.mark.parametrize("side", [61.3, 128, 200.5, 431])
def test_cut_samples_where_the_window_says(side):
    ramps = np.dstack([*np.meshgrid(np.arange(640), np.arange(480)), np.ones((480, 640))]).astype(np.float32)
    win = (301.7, 222.4, side)
    want = cell_centres(win)
    smooth = cut(ramps, *win, 128, cv2.INTER_LINEAR)
    nearest = cut(ramps, *win, 128, cv2.INTER_NEAREST)
    assert np.abs(smooth[..., :2] - want).max() < 0.03
    assert np.abs(nearest[..., :2] - want).max() < 0.502
    assert np.abs(smooth[..., 2] - 1).max() < 1e-6


@pytest.mark.parametrize("interp", [cv2.INTER_LINEAR, cv2.INTER_NEAREST])
def test_outside_the_image_is_black(interp):
    win = (5.0, 470.0, 300.0)
    got = cut(np.full((480, 640, 3), 200, np.uint8), *win, 256, interp)
    u, v = np.moveaxis(cell_centres(win, 256), -1, 0)
    inside = (u > 1) & (u < 638) & (v > 1) & (v < 478)
    outside = (u < -2) | (v > 481)
    assert (got[inside] == 200).all() and not got[outside].any()


@pytest.mark.parametrize("box", [(300, 180, 45, 60), (250, 120, 190, 130)])
def test_target_map_on_a_plane(plane, box):
    T, depth = plane
    x, y, w, h = box
    mask = np.zeros(depth.shape, np.uint8)
    mask[y:y + h + 1, x:x + w + 1] = 255
    depth[y:y + 9, x:x + 9] += 400
    win = window(box)
    center, extents = np.array([5.0, -3, 1]), np.array([900.0, 900, 40])
    q, seen = target_map(depth, mask, K, T, win, center, extents, 5)
    want = cell_centres(win)
    solid = (np.abs(want - [x + w / 2, y + h / 2]) < [w / 2 - 1, h / 2 - 1]).all(-1)
    patch = (want < [x + 7, y + 7]).all(-1) & solid
    assert seen[solid & (want > [x + 10, y + 10]).any(-1)].all() and not seen[patch].any()
    assert np.abs(project(center + q[seen] * extents / 2, K, T) - want[seen]).max() < 1e-3


def decoded(cache, i, info):
    row = cache.index[i]
    m = info[str(row["obj"])]
    low, size = (np.array([m[f"{n}_{a}"] for a in "xyz"]) for n in ("min", "size"))
    q, seen = cache.xyz(i)
    return low + (q[seen].astype(float) + 1) / 2 * size, row["K"].astype(float), row["T_co"].astype(float), cell_centres(row["win"])[seen]


@cached
def test_cached_coordinates_reproject(scene):
    cache = Cache(DATA / "cache", [scene])
    info = json.loads((DATA / "lmo" / "models" / "models_info.json").read_text())
    err = []
    for i in np.random.default_rng(scene).choice(len(cache), 50, replace=False):
        x, K, T, uv = decoded(cache, i, info)
        err.append(np.linalg.norm(project(x, K, T) - uv, axis=1))
    err = np.concatenate(err)
    print(f"scene {scene}: {len(err)} cells, median {np.median(err):.5f} px, 99 % {np.percentile(err, 99):.4f}, above 0.5 px {100 * np.mean(err > 0.5):.3f} %")
    assert np.mean(err < 0.5) >= 0.99


@cached
def test_cached_coordinates_lie_on_the_model(scene):
    """Also finds the shift of the pixel grid that fits the model best: half a pixel here means a wrong principal point."""
    cache = Cache(DATA / "cache", [scene])
    models = DATA / "lmo" / "models"
    info = json.loads((models / "models_info.json").read_text())
    rng, rows = np.random.default_rng(scene), []
    for obj in np.unique(cache.index["obj"]):
        with open(models / f"obj_{obj:06d}.ply") as f:
            n = int(next(line for line in f if line.startswith("element vertex")).split()[-1])
            next(line for line in f if line.startswith("end_header"))
            ply = np.loadtxt(f, max_rows=n, usecols=range(6))
        tree = cKDTree(ply[:, :3])
        for i in rng.choice(np.flatnonzero(cache.index["obj"] == obj), 6, replace=False):
            x, K, T, _ = decoded(cache, i, info)
            j = tree.query(x)[1]
            z, normal = x @ T[2, :3] + T[2, 3], ply[j, 3:] @ T[:3, :3].T
            rows.append(np.c_[normal[:, 0] * z / K[0, 0], normal[:, 1] * z / K[1, 1], ((x - ply[j, :3]) * ply[j, 3:]).sum(1)])
    rows = np.concatenate(rows)
    off, near = np.abs(rows[:, 2]), rows[np.abs(rows[:, 2]) < 2]
    shift = np.linalg.lstsq(near[:, :2], -near[:, 2], rcond=None)[0]
    print(f"scene {scene}: distance from the model surface median {np.median(off):.3f} mm, 95 % {np.percentile(off, 95):.2f}, grid shift {shift.round(3)} px")
    assert np.median(off) < 0.5 and np.mean(off < 3) > 0.95
    assert np.abs(shift).max() < 0.15


@cached
def test_reader_survives_pickling(scene):
    cache = Cache(DATA / "cache", [scene])
    rgb = cache.rgb(3)
    copy = pickle.loads(pickle.dumps(cache))
    assert rgb.shape == (256, 256, 3) and (copy.rgb(3) == rgb).all() and len(copy) == len(cache)
