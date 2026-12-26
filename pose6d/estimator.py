"""Poses of detected objects in one image: network, correspondences, solver."""
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .bop import load_models
from .calib import ScaleTable
from .depthfit import SurfaceIndex
from .pnp import MIN_INLIERS
from .solve import Correspondences, depth_points_from, solve

DEPTH_POINTS = 800
CLOSER = 0.75


def mask_in_image(prob, win, shape):
    """The predicted mask (H, W) in the image, from probabilities (48, 48) over a window (cx, cy, side)."""
    cx, cy, side = win
    cell = side / len(prob)
    M = np.array([[cell, 0, cx - side / 2 + cell / 2], [0, cell, cy - side / 2 + cell / 2]])
    return cv2.warpAffine(prob.astype(np.float32), M, shape[::-1], flags=cv2.INTER_LINEAR) > 0.5


def closer_box(prob, win, box):
    """Box (x, y, w, h) of the predicted mask if its longer side is below 3/4 of that of box, else None."""
    cells = np.argwhere(prob > 0.5)
    if len(cells) < MIN_INLIERS:
        return None
    cell, first = win[2] / len(prob), cells.min(0)
    h, w = (cells.max(0) + 1 - first) * cell
    y, x = np.asarray(win)[[1, 0]] - win[2] / 2 + first * cell + 0.5
    return (x, y, w, h) if max(w, h) < CLOSER * max(box[2:]) else None


def read_calibration(path, apply_depth_scale=False, ckpt_samples=None):
    """Keywords for Estimator from the JSON of a ScaleTable with the other fitted numbers beside "scales".

    The mean error of the distance is left out unless asked for: it was fitted on synthetic images and need not hold on others.
    ckpt_samples is the length of the training of the network in use; a calibration of another one raises.
    """
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text)
    if ckpt_samples is not None and data.get("ckpt_samples") != ckpt_samples:
        raise ValueError(f"{path} was fitted at {data.get('ckpt_samples')} training samples, the checkpoint has {ckpt_samples}")
    keys = ("eiv", "ell", "depth_scale_sigma", "depth_neff", "depth_offset_mm") + ("depth_scale",) * apply_depth_scale
    fitted = {k: data[k] for k in keys if k in data}
    for k, v in fitted.items():
        if isinstance(v, dict):
            fitted[k] = {int(o): x for o, x in v.items()}
    return fitted | {"scale": ScaleTable.from_json(text)}


class Estimator:
    """Network and solver for a set of objects.

    The other arguments come from a calibration, most of them as in solve(). depth_scale {obj_id: b} is the relative error of the
    distance that the network makes on average, depth_scale_sigma (one number or per object) what is left of it.
    """

    def __init__(self, net, models, scale=None, ell=0.0, depth_scale_sigma=0.0, eiv=1.0, depth_scale=None, depth_neff=4.0, depth_offset_mm=3.0):
        self.net, self.models = net, models
        self.scale, self.ell, self.eiv = scale, ell, eiv
        self.depth_scale, self.depth_scale_sigma = depth_scale or {}, depth_scale_sigma
        self.depth_neff, self.depth_offset_mm = depth_neff, depth_offset_mm
        self.step = None
        self._surfaces = {}

    @classmethod
    def load(cls, weights, models, calibration=None, device="auto", apply_depth_scale=False, any_checkpoint=False):
        """weights: a checkpoint; models: a BOP models folder or what load_models gives; calibration: a file for read_calibration.

        A calibration that was fitted on another checkpoint raises, unless any_checkpoint is set.
        """
        import torch

        from .infer import load_checkpoint

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        fitted = {}
        if calibration:
            samples = None if any_checkpoint else int(torch.load(weights, map_location="cpu", weights_only=True, mmap=True)["samples"])
            fitted = read_calibration(calibration, apply_depth_scale, samples)
        net, meta = load_checkpoint(weights, device)
        self = cls(net, models if isinstance(models, dict) else load_models(models), **fitted)
        self.step = meta["step"]
        return self

    def __call__(self, image, K, boxes, obj_ids, depth=None, scores=None):
        """One Estimate per box (x, y, w, h). image is uint8 RGB, depth float mm with 0 where there is no reading."""
        start = time.perf_counter()
        seen = self.observe(image, K, boxes, obj_ids, depth)
        network = (time.perf_counter() - start) / max(1, len(seen))
        out = []
        for o, score, (corr, points) in zip(obj_ids, np.ones(len(seen)) if scores is None else scores, seen):
            est = self.pose(o, corr, K, points)
            est.score *= score
            est.info["time_s"]["network"] = network
            out.append(est)
        return out

    def _look(self, image, K, boxes, obj_ids):
        """(window, mask, coordinates, sigma) of each box."""
        from .infer import crop_batch, predict

        if len(boxes) == 0:
            return []
        crops, params = crop_batch(image, K, boxes)
        return list(zip(params.win, *predict(self.net, crops, [self.net.obj_ids.index(o) for o in obj_ids])))

    def observe(self, image, K, boxes, obj_ids, depth=None, looks=2):
        """What pose() needs for each box: (Correspondences, depth points or None). This is the part with the network.

        The network was trained on crops around the visible part of an object, detectors box all of it. Where the mask comes out
        much smaller than the box, a second look goes closer.
        """
        from .infer import SIZE, grid_pixels

        seen = self._look(image, K, boxes, obj_ids)
        closer = [closer_box(prob, win, box) for box, (win, prob, _, _) in zip(boxes, seen)]
        again = [k for k, box in enumerate(closer) if box is not None and looks > 1]
        for k, look in zip(again, self._look(image, K, [closer[k] for k in again], [obj_ids[k] for k in again])):
            seen[k] = look
        out = []
        for win, prob, xyz, sigma in seen:
            cell = np.argwhere(prob > 0.5)
            i, j = cell.T
            points = None
            if depth is not None:
                mask = mask_in_image(prob, win, depth.shape)
                points = depth_points_from(depth, K, mask, stride=max(1, int((mask.sum() / DEPTH_POINTS) ** 0.5)))
            out.append((Correspondences(grid_pixels(win)[i, j], xyz[i, j], sigma[i, j], win[2] / SIZE, cell), points))
        return out

    def pose(self, obj_id, corr, K, points=None):
        """Estimate of one object, without the network."""
        model, sigma = self.models[obj_id], self.depth_scale_sigma
        stretch = 1 / (1 + self.depth_scale.get(obj_id, 0.0))
        if stretch != 1:
            # an object predicted too small is seen too near by as much
            corr = replace(corr, xyz=model.center + stretch * (corr.xyz - model.center), sigma=stretch * corr.sigma)
        if points is not None and obj_id not in self._surfaces:
            self._surfaces[obj_id] = SurfaceIndex(model)
        return solve(corr, K, model, points, self.scale, sigma.get(obj_id, 0.0) if isinstance(sigma, dict) else sigma,
                     self._surfaces.get(obj_id), eiv=self.eiv, ell=self.ell, depth_neff=self.depth_neff, depth_offset_mm=self.depth_offset_mm)
