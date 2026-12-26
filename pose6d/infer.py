from typing import NamedTuple

import cv2
import numpy as np
import torch

from .camera import crop_box, crop_matrix
from .net import MEAN, STD, PoseNet, scale

SIZE, GRID, PAD = 192, 48, 1.5


class CropParams(NamedTuple):
    win: np.ndarray  # (B, 3) centre x, centre y, side in image pixels
    M: np.ndarray  # (B, 2, 3) image pixel -> crop pixel
    K: np.ndarray  # (B, 3, 3) intrinsics of the crop


def crop_batch(image, K, boxes):
    """Crops of uint8 RGB image around (x, y, w, h) boxes as (B, 3, 192, 192) and where they come from."""
    win = np.array([crop_box(b, PAD) for b in boxes], float).reshape(-1, 3)
    M = np.array([crop_matrix(*w, SIZE) for w in win]).reshape(-1, 2, 3)
    crops = np.empty((len(win), 3, SIZE, SIZE), np.uint8)
    for crop, m in zip(crops, M):
        crop[:] = cv2.warpAffine(image, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR).transpose(2, 0, 1)
    full = np.concatenate([M, np.tile([[[0.0, 0, 1]]], (len(M), 1, 1))], 1)
    return crops, CropParams(win, M, full @ K)


def grid_pixels(win):
    """Image pixels (..., 48, 48, 2) under the centres of the output cells, for windows (..., 3)."""
    win = np.asarray(win, float)[..., None, None, :]
    t = (np.arange(GRID) + 0.5) / GRID - 0.5
    return np.stack(np.broadcast_arrays(win[..., 0] + win[..., 2] * t, win[..., 1] + win[..., 2] * t[:, None]), -1)


def load_checkpoint(path, device="cpu"):
    """The averaged network of a checkpoint in eval mode, and the rest of the checkpoint's description."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = PoseNet(ckpt["obj_ids"], pretrained=False)
    net.load_state_dict(ckpt["ema"])
    net.centers.copy_(ckpt["centers"])
    net.extents.copy_(ckpt["extents"])
    meta = {"obj_ids": ckpt["obj_ids"], "centers": ckpt["centers"].double().numpy(), "extents": ckpt["extents"].double().numpy(), "step": ckpt["step"], "cfg": ckpt["cfg"]}
    return net.to(device, memory_format=torch.channels_last).eval(), meta


@torch.inference_mode()
def predict(net, crops, obj_idx):
    """Mask probability (B, 48, 48), object coordinates in mm (B, 48, 48, 3) and their standard deviation in mm (B, 48, 48)."""
    device = net.centers.device
    x = torch.as_tensor(crops, device=device).float()
    idx = torch.as_tensor(obj_idx, device=device).long()
    mean, std = (255 * torch.tensor(v, device=device).view(3, 1, 1) for v in (MEAN, STD))
    x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        logit, q, log_b = net(x, idx)
    center, extents = (v[idx].double()[:, None, None] for v in (net.centers, net.extents))
    xyz = center + q.double().permute(0, 2, 3, 1) * extents / 2
    sigma = 2 ** 0.5 * scale(log_b[:, 0].double()) * extents.square().mean(-1).sqrt() / 2
    return logit[:, 0].double().sigmoid().cpu().numpy(), xyz.cpu().numpy(), sigma.cpu().numpy()
