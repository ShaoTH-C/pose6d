"""Training targets from rendered depth: object coordinates per pixel, and the square window they are stored in."""
import math

import cv2
import numpy as np

from ..camera import backproject, crop_box, crop_matrix

LEVELS = 65534


def object_coords(depth_mm, mask, K, T_co):
    """Object-frame mm of the masked pixels, (H, W, 3) float32, zero elsewhere."""
    v, u = np.nonzero(mask)
    p = backproject(K, np.stack([u, v], -1), depth_mm[v, u])
    out = np.zeros(mask.shape + (3,), np.float32)
    out[v, u] = (p - T_co[:3, 3]) @ T_co[:3, :3]
    return out


def normalise(x, center, extents):
    return 2 * (x - center) / extents


def encode_xyz(q, mask):
    """uint16, 0 where nothing is visible."""
    return np.where(mask[..., None], 1 + np.rint((np.clip(q, -1, 1) + 1) / 2 * LEVELS), 0).astype(np.uint16)


def decode_xyz(code):
    mask = code[..., 0] > 0
    q = (code.astype(np.float32) - 1) * (2 / LEVELS) - 1
    q[~mask] = 0
    return q, mask


def window(box_visib):
    """(cx, cy, side) of the stored window, for camera.crop_matrix."""
    return crop_box(box_visib, pad=2.0)


def cut(image, cx, cy, side, out, interp):
    """The window resampled to out x out, zero outside the image. Shrinking averages, except with INTER_NEAREST."""
    k = 1 if interp == cv2.INTER_NEAREST else max(1, math.ceil(side / out))
    big = cv2.warpAffine(image, crop_matrix(cx, cy, side, k * out), (k * out, k * out), flags=interp)
    return big if k == 1 else cv2.resize(big, (out, out), interpolation=cv2.INTER_AREA)


def target_map(depth_mm, mask, K, T_co, win, center, extents, slack, size=128):
    """Normalised coordinates and mask on the window grid, without points more than slack mm outside the model's box."""
    z = cut(depth_mm, *win, size, cv2.INTER_NEAREST)
    seen = (cut(mask, *win, size, cv2.INTER_NEAREST) > 0) & (z > 0)
    # the window is a camera too: depth of the nearest pixel, but on the cell's own ray
    x = object_coords(z, seen, np.vstack([crop_matrix(*win, size), [0, 0, 1]]) @ K, T_co)
    seen &= (np.abs(x - center) <= extents / 2 + slack).all(-1)
    return normalise(x, center, extents), seen
