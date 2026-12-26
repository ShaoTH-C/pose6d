import pickle

import cv2
import numpy as np
import pytest

pytest.importorskip("torch")

from pose6d.bop import ObjectModel
from pose6d.infer import crop_batch, grid_pixels
from pose6d.train.dataset import GRID, OUT, Crops, Objects, Stream, cut, normalised_symmetry, zoom

FIELDS = [("scene", "u2"), ("im", "u4"), ("gt_idx", "u2"), ("obj", "u1"), ("visib", "f4"), ("box", "f4", 4), ("win", "f4", 3), ("T_co", "f4", (4, 4)), ("T_cw", "f4", (4, 4)),
          ("K", "f4", (3, 3))]
HALF_TURN = [-1, 0, 0, 0.4, 0, -1, 0, -0.6, 0, 0, 1, 0, 0, 0, 0, 1]


class FakeCache:
    """Spheres painted with their own coordinates, seen from random directions, in windows of twice their size."""

    def __init__(self, n, ids=(1, 10), seed=0):
        rng = np.random.default_rng(seed)
        self.index = np.zeros(n, FIELDS)
        self.index["obj"] = np.resize(ids, n)
        size = rng.uniform(40, 120, n)
        low = rng.uniform(50, 300, (n, 2))
        self.index["box"] = np.c_[low, size, size]
        self.index["win"] = np.c_[low + size[:, None] / 2 - 0.5, 2 * size]
        self.turn = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]

    def __len__(self):
        return len(self.index)

    def xyz(self, i, n=128):
        u = 2 * ((2 * np.arange(n) + 1) / n - 1)
        x, y = np.meshgrid(u, u)
        mask = x * x + y * y < 1
        q = np.dstack([x, y, -np.sqrt(np.clip(1 - x * x - y * y, 0, 1))]) @ self.turn[i]
        return np.where(mask[..., None], q, 0).astype(np.float32), mask

    def rgb(self, i):
        q, mask = self.xyz(i, 256)
        return np.where(mask[..., None], 127.5 + 120 * q, 60).astype(np.uint8)


def two_objects():
    sets = {10: np.stack([np.eye(4), np.reshape(HALF_TURN, (4, 4))]), 1: np.eye(4)[None]}
    return Objects({o: ObjectModel(o, None, None, None, np.array([-2.5, 0, -5]), np.array([75.0, 60, 100]), 130.0, s) for o, s in sets.items()})


@pytest.fixture
def objects():
    return two_objects()


def test_crop_and_targets_show_the_same_place():
    rng = np.random.default_rng(0)
    level = np.arange(256, dtype=np.uint8)
    rgb = np.dstack([*np.meshgrid(level, level), np.zeros((256, 256), np.uint8)])
    g = (np.arange(128) + 0.5) / 64 - 1
    q = np.dstack([*np.meshgrid(g, g), np.zeros((128, 128))]).astype(np.float32)
    win, box = np.array([300.0, 200, 160]), (270, 160, 61, 81)
    cell = 4 * np.arange(GRID) + 1.5
    for _ in range(50):
        crop = zoom(box, win, rng)
        image, got, mask = cut(rgb, q, np.ones((128, 128), bool), win, crop)
        assert mask.all()
        for axis in (0, 1):
            place = (crop[axis] + (cell - 95.5) * crop[2] / OUT - win[axis]) / (win[2] / 2)
            half_cell = crop[2] / GRID / win[2]
            seen, shown = (a[..., axis].astype(float) if axis == 0 else a[..., axis].astype(float).T for a in (got, image))
            assert np.abs(seen - place).max() < half_cell
            between = (shown[:, 1::4] + shown[:, 2::4]) / 2
            assert np.abs((between + 0.5) / 128 - 1 - place).max() < 0.01


def test_zoom_stays_in_the_window():
    rng = np.random.default_rng(1)
    box, win = (100, 50, 40, 81), np.array([119.5, 90, 162])
    assert zoom(box, win) == (119.5, 90, 121.5)
    crops = np.array([zoom(box, win, rng) for _ in range(500)])
    ratio = crops[:, 2] / 121.5
    assert 0.75 <= ratio.min() < 0.78 and 1.22 < ratio.max() <= 1.25
    assert (np.abs(crops[:, :2] - win[:2]) + crops[:, 2:] / 2 <= win[2] / 2 + 1e-9).all()
    assert np.ptp(crops[:, 0]) > 15 and np.ptp(crops[:, 1]) > 30


def test_outside_the_window_is_empty():
    q = np.ones((128, 128, 3), np.float32)
    image, got, mask = cut(np.full((256, 256, 3), 200, np.uint8), q, np.ones((128, 128), bool), (0.0, 0.0, 100.0), (50.0, 0.0, 100.0))
    assert mask[:, :23].all() and not mask[:, 25:].any()
    assert not got[~mask].any() and not image[:, 100:].any()


def test_inference_sees_what_training_saw():
    v, u = np.mgrid[:480, :640]
    image = np.dstack([127 + 100 * np.sin(u / 17), 127 + 100 * np.cos(v / 13), (u + v) / 5]).astype(np.uint8)
    box = (200, 120, 90, 60)
    win = np.array([200 + 44.5, 120 + 29.5, 180])
    s = 256 / win[2]
    stored = cv2.warpAffine(image, np.array([[s, 0, 127.5 - s * win[0]], [0, s, 127.5 - s * win[1]]]), (256, 256))
    crop = zoom(box, win)
    trained = cut(stored, np.zeros((128, 128, 3)), np.ones((128, 128), bool), win, crop)[0]
    K = np.array([[572.4, 0, 325.3], [0, 573.6, 242.0], [0, 0, 1]])
    crops, params = crop_batch(image, K, [box])
    assert np.abs(crops[0].transpose(1, 2, 0).astype(float) - trained).mean() < 1.5
    assert params.win[0] == pytest.approx(crop)
    cells = np.stack(np.meshgrid(4 * np.arange(GRID) + 1.5, 4 * np.arange(GRID) + 1.5), -1)
    back = grid_pixels(params.win)[0] @ params.M[0][:, :2].T + params.M[0][:, 2]
    assert np.abs(back - cells).max() < 1e-9
    assert params.K[0] @ [0, 0, 1] == pytest.approx([*(params.M[0] @ [325.3, 242.0, 1]), 1])


def test_symmetry_on_normalised_coordinates(objects):
    S = np.reshape(HALF_TURN, (4, 4))
    c, e = objects.centers[1], objects.extents[1]
    x = np.random.default_rng(2).uniform(-50, 50, (20, 3))
    A = normalised_symmetry(S, c, e)
    twin = c + e / 2 * ((2 * (x - c) / e) @ A[:, :3].T + A[:, 3])
    assert np.abs(twin @ S[:3, :3].T + S[:3, 3] - x).max() < 1e-9
    assert objects.ids == [1, 10] and list(objects.n_sym) == [1, 2]
    assert objects.sym.shape == (2, 2, 3, 4) and np.array_equal(objects.sym[0, 1], np.eye(3, 4))


def test_samples(objects):
    data = pickle.loads(pickle.dumps(Crops(FakeCache(6), objects)))
    plain, a, b, c = data[3], data[3, 7], data[3, 7], data[3, 8]
    assert plain["image"].shape == (3, OUT, OUT) and plain["image"].dtype == np.uint8
    assert plain["q"].shape == (3, GRID, GRID) and plain["mask"].shape == (1, GRID, GRID)
    assert (plain["obj"], plain["n_sym"]) == (1, 2) and data[2]["n_sym"] == 1
    assert np.array_equal(a["image"], b["image"]) and np.array_equal(a["q"], b["q"]) and not np.array_equal(a["q"], c["q"])
    for key, radius in (("mask", 0.5), ("core", 0.5 - 2 / 128)):  # one stored cell is 2 / 128 of the box
        assert plain[key].sum() * (1.5 / GRID) ** 2 == pytest.approx(np.pi * radius ** 2, rel=0.03)
    assert (a["core"] <= a["mask"]).all()
    painted = (plain["image"][:, 1::4, 1::4].astype(float) - 127.5) / 120
    inner = np.linalg.norm(np.stack(np.meshgrid(*2 * [np.arange(GRID) - 23.5])), axis=0) < 12
    assert np.abs(painted - plain["q"])[:, inner].mean() < 0.03


def test_stream_goes_on_where_it_stopped():
    whole = list(Stream(10, 0, 35, seed=3))
    assert list(Stream(10, 13, 35, seed=3)) == whole[13:]
    assert sorted(i for i, _ in whole[10:20]) == list(range(10))
    assert [c for _, c in whole] == list(range(35))
    assert [i for i, _ in whole[:10]] != [i for i, _ in whole[10:20]]
