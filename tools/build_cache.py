"""Per-instance training crops from the PBR archive, two files per scene in cache/. Run it again to go on with the scenes that are missing."""
import argparse
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose6d.train.cache import ROW
from pose6d.train.targets import cut, encode_xyz, target_map, window

ORDER = [0, 1, 2, 48, 49, *range(3, 48)]


class Archive:
    """The members of one folder at a time. zipfile takes 20 s to open this archive, it has 1.6 million entries."""

    def __init__(self, path):
        self.file = open(path, "rb")
        self.file.seek(-65536, 2)
        tail = self.file.read()
        size, start = struct.unpack_from("<QQ", tail, tail.rindex(b"PK\x06\x06") + 40)
        self.file.seek(start)
        self.directory = self.file.read(size)

    def members(self, folder):
        """name -> (offset, compressed size)"""
        d, key, out = self.directory, folder.encode(), {}
        i = d.find(key) - 46
        while i >= 0 and d.startswith(key, i + 46):
            size, _, name, extra, comment = struct.unpack_from("<IIHHH", d, i + 20)
            at, = struct.unpack_from("<I", d, i + 42)
            end = i + 46 + name
            if at == 0xFFFFFFFF:
                at, = struct.unpack_from("<Q", d, end + 4)
            out[d[i + 46 + len(key):end].decode()] = at, size
            i = end + extra + comment
        return out

    def read(self, member):
        at, size = member
        self.file.seek(at)
        name, extra = struct.unpack_from("<HH", self.file.read(30), 26)
        self.file.seek(name + extra, 1)
        return zlib.decompress(self.file.read(size), -15)


def model_boxes(models_dir):
    """obj_id -> centre, extents, diameter"""
    info = json.loads((Path(models_dir) / "models_info.json").read_text())
    out = {}
    for obj, m in info.items():
        size = np.array([m[f"size_{a}"] for a in "xyz"])
        out[int(obj)] = np.array([m[f"min_{a}"] for a in "xyz"]) + size / 2, size, m["diameter"]
    return out


def poses(gt):
    T = np.tile(np.eye(4), (len(gt), 1, 1))
    T[:, :3, :3] = np.reshape([g["cam_R_m2c"] for g in gt], (-1, 3, 3))
    T[:, :3, 3] = [g["cam_t_m2c"] for g in gt]
    return T


def camera_motion(T_co):
    """T_cw per image. The archive has no camera poses, but the objects rest while the camera moves; the world is the first camera of each arrangement."""
    first, out = None, {}
    for im, T in T_co.items():
        T_cw = T @ np.linalg.inv(first) if first is not None and len(first) == len(T) else None
        if T_cw is None or np.median(np.ptp(T_cw[:, :3, 3], axis=0)) > 0.5:
            first, T_cw = T, np.eye(4)[None]
        out[im] = T_cw[0]
    return out


def instances(archive, scene, models):
    """Index row up to K, JPEG and packed coordinates of every instance that is kept."""
    members = archive.members(f"train_pbr/{scene:06d}/")
    cams, gts, infos = ({int(im): v for im, v in json.loads(archive.read(members[f"scene_{n}.json"])).items()} for n in ("camera", "gt", "gt_info"))
    T_co = {im: poses(gt) for im, gt in gts.items()}
    T_cw = camera_motion(T_co)

    def image(name):
        return cv2.imdecode(np.frombuffer(archive.read(members[name]), np.uint8), cv2.IMREAD_UNCHANGED)

    for im, gt in gts.items():
        info = infos[im]
        keep = [k for k, g in enumerate(gt) if g["obj_id"] in models and info[k]["visib_fract"] >= 0.1 and info[k]["px_count_visib"] >= 200]
        if not keep:
            continue
        K = np.reshape(cams[im]["cam_K"], (3, 3))
        K[:2, 2] -= 0.5  # these renders have pixel centres at .5, everything here has them at integers
        bgr, depth = image(f"rgb/{im:06d}.jpg"), image(f"depth/{im:06d}.png").astype(np.float32) * cams[im]["depth_scale"]
        for k in keep:
            obj, box = gt[k]["obj_id"], info[k]["bbox_visib"]
            center, extents, diameter = models[obj]
            win = window(box)
            q, seen = target_map(depth, image(f"mask_visib/{im:06d}_{k:06d}.png"), K, T_co[im][k], win, center, extents, 0.05 * diameter)
            rgb = cv2.imencode(".jpg", cut(bgr, *win, 256, cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
            yield (scene, im, k, obj, info[k]["visib_fract"], box, win, T_co[im][k], T_cw[im], K), rgb, zlib.compress(encode_xyz(q, seen).tobytes(), 1)


def build(archive, scene, models, folder, deadline):
    """Writes one scene. False when the time is up before its end."""
    blobs, index = folder / f"{scene:06d}.bin", folder / f"{scene:06d}.idx.npy"
    rows, at, complete = [], 0, True
    with open(f"{blobs}.tmp", "wb") as f:
        for head, rgb, xyz in instances(archive, scene, models):
            if time.monotonic() > deadline:
                complete = False
                break
            f.write(rgb + xyz)
            rows.append((*head, at, len(rgb), at + len(rgb), len(xyz)))
            at += len(rgb) + len(xyz)
    if not complete:
        os.unlink(f"{blobs}.tmp")
        return False
    with open(f"{index}.tmp", "wb") as f:
        np.save(f, np.array(rows, ROW))
    os.replace(f"{blobs}.tmp", blobs)
    os.replace(f"{index}.tmp", index)
    return True


def scene_list(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=os.environ.get("POSE6D_DATA"), help="folder with zips/ and lmo/models/, default $POSE6D_DATA")
    p.add_argument("--scenes", type=scene_list, default=ORDER, help="like 0-49 or 0,3,5-7; default all, the held-out ones early")
    p.add_argument("--budget", type=float, default=math.inf, help="stop after this many seconds")
    a = p.parse_args()
    if a.data is None:
        p.error("--data or POSE6D_DATA is needed")
    deadline = time.monotonic() + a.budget
    cv2.setNumThreads(1)
    folder = Path(a.data) / "cache"
    folder.mkdir(exist_ok=True)
    archive, models = Archive(Path(a.data) / "zips" / "lm_train_pbr.zip"), model_boxes(Path(a.data) / "lmo" / "models")

    def missing():
        return [s for s in a.scenes if not (folder / f"{s:06d}.idx.npy").exists()]

    took = 0
    for scene in missing():
        start = time.monotonic()
        if start + took > deadline or not build(archive, scene, models, folder, deadline):
            break
        took = time.monotonic() - start
        n = len(np.load(folder / f"{scene:06d}.idx.npy"))
        print(f"scene {scene:06d}: {n} instances, {(folder / f'{scene:06d}.bin').stat().st_size / 1e6:.0f} MB, {took:.0f} s", flush=True)
    left = missing()
    print(f"{len(a.scenes) - len(left)} of {len(a.scenes)} scenes done" + (f", missing {','.join(map(str, left))}" if left else ""))


if __name__ == "__main__":
    main()
