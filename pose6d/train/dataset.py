import cv2
import numpy as np
from torch.utils.data import Dataset, Sampler

from ..camera import crop_box

PAD, OUT, GRID = 1.5, 192, 48


class Objects:
    """Centres, extents and symmetries of the models, the latter as affine maps on normalised coordinates."""

    def __init__(self, models):
        self.ids = sorted(models)
        models = [models[o] for o in self.ids]
        self.centers, self.extents = np.array([m.center for m in models]), np.array([m.extents for m in models])
        self.n_sym = np.array([len(m.symmetries) for m in models])
        self.sym = np.tile(np.eye(3, 4, dtype=np.float32), (len(models), self.n_sym.max(), 1, 1))
        for sym, m in zip(self.sym, models):
            sym[:len(m.symmetries)] = [normalised_symmetry(S, m.center, m.extents) for S in m.symmetries]


def normalised_symmetry(S, center, extents):
    """T S is as good a pose as T, and then a pixel that showed x shows S^-1 x. That map for q = 2 (x - center) / extents."""
    A = np.linalg.inv(S)
    return np.c_[A[:3, :3] * extents / extents[:, None], 2 * (A[:3, :3] @ center + A[:3, 3] - center) / extents]


def zoom(box, win, rng=None):
    """Crop (cx, cy, side) in image pixels: the padded square around the box, jittered with rng, kept inside the stored window."""
    cx, cy, side = crop_box([float(v) for v in box], PAD)
    if rng is not None:
        side *= rng.uniform(0.75, 1.25)
        cx += rng.uniform(-0.25, 0.25) * float(box[2])
        cy += rng.uniform(-0.25, 0.25) * float(box[3])
    room = max(0.0, (win[2] - side) / 2)
    return np.clip(cx, win[0] - room, win[0] + room), np.clip(cy, win[1] - room, win[1] + room), side


def _axis(center, side, out, win_center, win_side, n):
    """index in the window = a * index in the crop + b, along one axis, pixel centres at integers"""
    a = side / out * n / win_side
    return a, (center - side / 2 - win_center + win_side / 2) * n / win_side + a / 2 - 0.5


def cut(rgb, q, mask, win, crop):
    """Image (192, 192, 3), coordinates (48, 48, 3) and mask (48, 48) of a crop inside the stored window. The mask may be any map that is 0 where there is no object."""
    n = rgb.shape[0]
    (ax, bx), (ay, by) = (_axis(crop[k], crop[2], OUT, win[k], win[2], n) for k in (0, 1))
    image = cv2.warpAffine(rgb, np.array([[ax, 0, bx], [0, ay, by]]), (OUT, OUT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    n = q.shape[0]
    cols, rows = (np.floor(a * np.arange(GRID) + b + 0.5).astype(int) for a, b in (_axis(crop[k], crop[2], GRID, win[k], win[2], n) for k in (0, 1)))
    seen = np.ix_(np.clip(rows, 0, n - 1), np.clip(cols, 0, n - 1))
    inside = ((rows >= 0) & (rows < n))[:, None] & ((cols >= 0) & (cols < n))
    m = mask[seen] * inside
    return image, np.where(m[..., None] > 0, q[seen], 0), m


class Crops(Dataset):
    """Zoomed crops from the cache. A key is an instance index, or (index, draw) for a jittered crop that depends on seed and draw only."""

    def __init__(self, cache, objects, seed=0):
        self.cache, self.objects, self.seed = cache, objects, seed
        self.obj = np.searchsorted(objects.ids, cache.index["obj"])

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, key):
        i, draw = key if isinstance(key, tuple) else (key, None)
        row = self.cache.index[i]
        rng = None if draw is None else np.random.default_rng((self.seed, draw))
        win = row["win"].astype(float)
        q, mask = self.cache.xyz(i)
        mask = mask.astype(np.uint8)
        # 2 inside, 1 on the outermost stored cells, where one label in eighty belongs to another surface
        image, q, mask = cut(self.cache.rgb(i), q, mask + cv2.erode(mask, np.ones((3, 3), np.uint8)), win, zoom(row["box"], win, rng))
        k = self.obj[i]
        return {"image": image.transpose(2, 0, 1).copy(), "q": q.transpose(2, 0, 1).astype(np.float32), "mask": (mask[None] > 0).astype(np.float32),
                "core": (mask[None] > 1).astype(np.float32), "obj": int(k),
                "sym": self.objects.sym[k], "n_sym": int(self.objects.n_sym[k])}


def one_thread(_=None):
    cv2.setNumThreads(1)


class Stream(Sampler):
    """Endless shuffled (index, draw) pairs. It is a function of the sample counter, so a run can stop anywhere and go on."""

    def __init__(self, n, start, stop, seed=0):
        self.n, self.start, self.stop, self.seed = n, start, stop, seed

    def __len__(self):
        return self.stop - self.start

    def __iter__(self):
        epoch, order = None, None
        for c in range(self.start, self.stop):
            if c // self.n != epoch:
                epoch = c // self.n
                order = np.random.default_rng((self.seed, epoch)).permutation(self.n)
            yield int(order[c % self.n]), c
