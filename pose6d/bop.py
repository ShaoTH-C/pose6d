"""BOP datasets: scenes, models, result files, and the camera motion hidden in the ground truth of a scene."""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

HEADER = "scene_id,im_id,obj_id,score,R,t,time"


@dataclass
class Scene:
    folder: Path
    gt: dict  # im_id -> [(obj_id, T_co), ...]
    K: dict  # im_id -> (3, 3)
    info: dict  # im_id -> scene_gt_info entries, in the order of gt
    T_wc: dict = None  # im_id -> camera pose, where the dataset has them


@dataclass
class ObjectModel:
    obj_id: int
    points: np.ndarray  # (N, 3)
    normals: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3)
    center: np.ndarray  # of the bounding box
    extents: np.ndarray
    diameter: float
    symmetries: np.ndarray  # (S, 4, 4), identity first


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _by_image(path):
    return {int(k): v for k, v in _read_json(path).items()}


def _rotation(M):
    U, _, Vt = np.linalg.svd(np.reshape(M, (3, 3)))
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def _pose(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _rotation(R), t
    return T


def _moved(D, mm=0.5, deg=0.1):
    angle = 2 * np.arcsin(np.clip(np.linalg.norm(D[..., :3, :3] - np.eye(3), axis=(-2, -1)) / 8**0.5, 0, 1))
    return (np.linalg.norm(D[..., :3, 3], axis=-1) > mm) | (np.degrees(angle) > deg)


def load_scene(folder):
    """Ground truth and cameras of one scene folder. The stored rotations are projected onto SO(3)."""
    folder = Path(folder)
    gt = {im: [(g["obj_id"], _pose(g["cam_R_m2c"], g["cam_t_m2c"])) for g in rows]
          for im, rows in _by_image(folder / "scene_gt.json").items()}
    cameras = _by_image(folder / "scene_camera.json")
    K = {im: np.reshape(c["cam_K"], (3, 3)).astype(float) for im, c in cameras.items()}
    T_wc = None
    if all("cam_R_w2c" in c and "cam_t_w2c" in c for c in cameras.values()):
        T_wc = {im: np.linalg.inv(_pose(c["cam_R_w2c"], c["cam_t_w2c"])) for im, c in cameras.items()}
    return Scene(folder, gt, K, _by_image(folder / "scene_gt_info.json"), T_wc)


def _read_image(path, flags):
    # cv2.imread cannot open every path on Windows
    data = np.fromfile(path, np.uint8)
    image = cv2.imdecode(data, flags) if len(data) else None
    if image is None:
        raise ValueError(f"{path} is not an image")
    return image


def read_rgb(folder, im_id):
    path = Path(folder) / "rgb" / f"{im_id:06d}.png"
    if not path.exists():
        path = path.with_suffix(".jpg")
    return _read_image(path, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


@lru_cache(maxsize=64)
def _depth_scales(folder):
    return {im: c["depth_scale"] for im, c in _by_image(Path(folder) / "scene_camera.json").items()}


def read_depth(folder, im_id):
    """Depth in mm, 0 where the sensor gave nothing."""
    depth = _read_image(Path(folder) / "depth" / f"{im_id:06d}.png", cv2.IMREAD_UNCHANGED)
    return depth.astype(np.float32) * np.float32(_depth_scales(str(folder))[im_id])


def read_csv(path):
    """Pose estimates in the BOP19 format, with or without the header line."""
    rows = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.startswith("scene_id"):
            continue
        try:
            scene, im, obj, score, R, t, time = line.split(",")
            rows.append({"scene_id": int(scene), "im_id": int(im), "obj_id": int(obj), "score": float(score),
                         "R": np.array(R.split(), float).reshape(3, 3), "t": np.array(t.split(), float).reshape(3), "time": float(time)})
        except ValueError:
            raise ValueError(f"{path}, line {n}: not {HEADER}") from None
    return rows


def write_csv(path, rows):
    """Rows as from read_csv; time is per image and may be missing."""
    lines = [HEADER]
    for r in rows:
        R, t = (" ".join(map(repr, np.asarray(r[k], float).ravel().tolist())) for k in "Rt")
        lines.append(f"{r['scene_id']},{r['im_id']},{r['obj_id']},{float(r['score'])!r},{R},{t},{float(r.get('time', -1))!r}")
    Path(path).write_text("\n".join(lines) + "\n")


def load_targets(path):
    return _read_json(path)


def load_detections(path):
    """(scene_id, im_id) -> [(obj_id, (x, y, w, h), score), ...], best score first."""
    out = {}
    for d in _read_json(path):
        out.setdefault((d["scene_id"], d["image_id"]), []).append((d["category_id"], tuple(d["bbox"]), d["score"]))
    return {k: sorted(v, key=lambda d: -d[2]) for k, v in out.items()}


PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4", "float": "f4", "double": "f8",
             "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}
PLY_LISTS = {"vertex_indices": 3, "vertex_index": 3, "texcoord": 6}


def _read_ply(path):
    """The elements of a triangle mesh as structured arrays."""
    data = Path(path).read_bytes()
    head, mark, body = data.partition(b"end_header")
    if not data.startswith(b"ply") or not mark:
        raise ValueError(f"{path} is not a ply file")
    body = body[body.index(b"\n") + 1:]
    kind, elements = None, []
    for words in (line.split() for line in head.decode("latin-1").splitlines()):
        if words[0] == "format":
            kind = words[1]
        elif words[0] == "element":
            elements.append((words[1], int(words[2]), []))
        elif words[0] == "property" and words[1] == "list":
            elements[-1][2].extend([("n_" + words[4], PLY_TYPES[words[2]]), (words[4], PLY_TYPES[words[3]], PLY_LISTS[words[4]])])
        elif words[0] == "property":
            elements[-1][2].append((words[2], PLY_TYPES[words[1]]))

    tokens = body.split() if kind == "ascii" else None
    order = ">" if kind == "binary_big_endian" else "<"
    out, pos = {}, 0
    for name, count, fields in elements:
        dtype = np.dtype([(f[0], order + f[1], *f[2:]) for f in fields])
        if tokens is None:
            table = np.frombuffer(body, dtype, count, pos)
            pos += table.nbytes
        else:
            width = sum(f[2] if len(f) == 3 else 1 for f in fields)
            cells = np.array(tokens[pos:pos + count * width], float).reshape(count, width)
            pos += count * width
            table, c = np.zeros(count, dtype), 0
            for f in fields:
                w = f[2] if len(f) == 3 else 1
                table[f[0]] = cells[:, c:c + w] if len(f) == 3 else cells[:, c]
                c += w
        for f in fields:
            if len(f) == 3 and (table["n_" + f[0]] != f[2]).any():
                raise ValueError(f"{path}: only triangles are supported")
        out[name] = table
    return out


def _vertex_normals(points, faces):
    a, b, c = points[faces.T]
    n = np.zeros_like(points)
    for corner in faces.T:
        np.add.at(n, corner, np.cross(b - a, c - a))
    return n


def _turns(sym, step_deg):
    """Rotations about the axis of a continuous symmetry, identity first."""
    axis, offset = (np.array(sym[k], float) for k in ("axis", "offset"))
    n = round(360 / step_deg)
    R = [cv2.Rodrigues(axis / np.linalg.norm(axis) * 2 * np.pi * k / n)[0] for k in range(n)]
    return np.array([_pose(r, offset - r @ offset) for r in R])


def _symmetry_group(info, continuous_step_deg=None):
    """Symmetries of a models_info entry: the discrete ones closed under composition, times the turns about a continuous axis."""
    continuous = info.get("symmetries_continuous", [])
    if continuous and not continuous_step_deg:
        raise ValueError("a continuous symmetry needs a step: continuous_step_deg, --continuous-step on the command line")
    given = [np.reshape(S, (4, 4)).astype(float) for S in info.get("symmetries_discrete", [])]
    given = [_pose(S[:3, :3], S[:3, 3]) for S in given]
    group = [np.eye(4)]
    for A in group:  # grows while it is walked
        for S in given:
            B = A @ S
            # stored symmetries are fitted: the half turn of the LM-O glue is 1.5 deg short
            if all(_moved(np.linalg.inv(C) @ B, 0.02 * info["diameter"], 5) for C in group):
                group.append(B)
        if len(group) > 200:
            raise ValueError("the discrete symmetries do not close to a group")
    group = np.array(group)
    for sym in continuous:
        group = (_turns(sym, continuous_step_deg)[:, None] @ group).reshape(-1, 4, 4)
    return group


def load_models(folder, continuous_step_deg=None):
    """Object models of a BOP models folder (obj_*.ply and models_info.json), obj_id -> ObjectModel.

    A continuous symmetry becomes a set of turns continuous_step_deg apart; without a step such an object is an error.
    """
    out = {}
    for key, info in _read_json(Path(folder) / "models_info.json").items():
        ply = _read_ply(Path(folder) / f"obj_{int(key):06d}.ply")
        v, f = ply["vertex"], ply["face"]
        points = np.stack([v[k] for k in "xyz"], 1).astype(float)
        faces = f[next(k for k in ("vertex_indices", "vertex_index") if k in f.dtype.names)].astype(int)
        has_normals = "nx" in v.dtype.names
        normals = np.stack([v[k] for k in ("nx", "ny", "nz")], 1).astype(float) if has_normals else _vertex_normals(points, faces)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        low, size = (np.array([info[f"{k}_{c}"] for c in "xyz"], float) for k in ("min", "size"))
        out[int(key)] = ObjectModel(int(key), points, normals, faces, low + size / 2, size, float(info["diameter"]),
                                   _symmetry_group(info, continuous_step_deg))
    return out


def _camera_step(before, after):
    """Pose of the second camera in the first one as the largest group of objects sees it, None if no two agree."""
    both = [o for o in before if o in after]
    if len(both) < 2:
        return None
    A, B = (np.array([frame[o] for o in both]) for frame in (before, after))
    step = A @ np.linalg.inv(B)
    # [i, j]: how far object j moved if object i stood still
    agree = ~_moved(np.linalg.inv(A) @ step[:, None] @ B)
    group = agree[agree.sum(1).argmax()]
    if group.sum() < 2:
        return None
    mean = step[group].mean(0)
    return _pose(mean[:3, :3], mean[:3, 3])


def camera_track(scene, leave_out=None):
    """im_id -> (track_id, T_wc): the camera poses of the dataset as one track where it has them, W is its world.

    Otherwise chained in the order of the image ids through the objects that stood still. Then W is the first camera of each
    track, and a new track starts where no two objects agree on the camera motion.
    """
    if scene.T_wc is not None:
        return {im: (0, scene.T_wc[im]) for im in sorted(scene.gt)}
    out, track, T_wc, before = {}, -1, None, {}
    for im in sorted(scene.gt):
        now = {o: T for o, T in scene.gt[im] if o != leave_out}
        step = _camera_step(before, now)
        if step is None:
            track, T_wc = track + 1, np.eye(4)
        else:
            T_wc = T_wc @ step
        out[im] = track, T_wc
        before = now
    return out


def moves(scene, obj_id):
    """Image ids at which the object no longer stands where the previous frame of the same track showed it."""
    track = camera_track(scene, leave_out=obj_id)
    out, last = [], (None, None)
    for im in sorted(scene.gt):
        T_co = dict(scene.gt[im]).get(obj_id)
        if T_co is None:
            continue
        k, T_wc = track[im]
        T_wo = T_wc @ T_co
        if last[0] == k and _moved(np.linalg.inv(last[1]) @ T_wo):
            out.append(im)
        last = k, T_wo
    return out
