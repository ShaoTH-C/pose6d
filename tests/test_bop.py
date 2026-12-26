import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose6d import bop

DATA = Path(os.environ.get("POSE6D_DATA", "data"))
OBJECTS = (1, 5, 6, 8, 9, 10, 11, 12)

CORNERS = np.array([[0, 0, 0], [40, 0, 0], [0, 30, 0], [0, 0, 20]], float)
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def rigid(rng, turn, shift):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rng.normal(0, turn, 3)).as_matrix()
    T[:3, 3] = rng.normal(0, shift, 3)
    return T


def write_scene(folder, poses, scale=1.0):
    """poses: im_id -> {obj_id: T_co}"""
    gt = {im: [{"obj_id": o, "cam_R_m2c": T[:3, :3].ravel().tolist(), "cam_t_m2c": T[:3, 3].tolist()} for o, T in row.items()]
          for im, row in poses.items()}
    (folder / "scene_gt.json").write_text(json.dumps(gt))
    (folder / "scene_gt_info.json").write_text(json.dumps({im: [{"visib_fract": 1.0}] * len(row) for im, row in poses.items()}))
    (folder / "scene_camera.json").write_text(json.dumps({im: {"cam_K": [500, 0, 320, 0, 500, 240, 0, 0, 1], "depth_scale": scale} for im in poses}))


def test_csv_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    rows = [{"scene_id": 2, "im_id": i, "obj_id": 5, "score": rng.random(), "R": rigid(rng, 1, 1)[:3, :3], "t": rng.normal(0, 1000, 3), "time": 0.25}
            for i in range(50)]
    path = tmp_path / "ours_lmo-test.csv"
    bop.write_csv(path, rows)
    text = path.read_text()
    assert text.splitlines()[0] == bop.HEADER
    without_header = tmp_path / "plain_lmo-test.csv"
    without_header.write_text(text.split("\n", 1)[1])
    for back in (bop.read_csv(path), bop.read_csv(without_header)):
        assert len(back) == len(rows)
        for a, b in zip(rows, back):
            assert a.keys() == b.keys()
            assert all(np.array_equal(a[k], b[k]) for k in a)


def test_images(tmp_path):
    (tmp_path / "rgb").mkdir()
    (tmp_path / "depth").mkdir()
    red = np.zeros((4, 6, 3), np.uint8)
    red[..., 0] = 200
    cv2.imwrite(str(tmp_path / "rgb" / "000007.png"), red[..., ::-1])
    cv2.imwrite(str(tmp_path / "rgb" / "000008.jpg"), red[..., ::-1])
    cv2.imwrite(str(tmp_path / "depth" / "000007.png"), np.full((4, 6), 9000, np.uint16))
    write_scene(tmp_path, {7: {}, 8: {}}, scale=0.1)
    assert np.array_equal(bop.read_rgb(tmp_path, 7), red)
    assert np.abs(bop.read_rgb(tmp_path, 8).astype(int) - red).max() < 5
    depth = bop.read_depth(tmp_path, 7)
    assert depth.dtype == np.float32 and np.allclose(depth, 900)


def test_detections(tmp_path):
    rows = [{"scene_id": 2, "image_id": 3, "category_id": o, "bbox": [1, 2, 30, 40], "score": s} for o, s in ((5, 0.4), (1, 0.9))]
    (tmp_path / "d.json").write_text(json.dumps(rows))
    assert bop.load_detections(tmp_path / "d.json") == {(2, 3): [(1, (1, 2, 30, 40), 0.9), (5, (1, 2, 30, 40), 0.4)]}


def write_model(folder, kind, normals, **info):
    columns = "x y z nx ny nz".split() if normals else "x y z".split()
    vertices = np.hstack([CORNERS, np.tile([0.0, 0, 2], (4, 1))]) if normals else CORNERS
    head = ["ply", f"format {kind} 1.0", "comment made for a test", "element vertex 4", *(f"property float {c}" for c in columns),
            "property uchar red", "element face 4", "property list uchar int vertex_indices", "end_header"]
    if kind == "ascii":
        body = "\n".join([" ".join(map(str, v)) + " 7" for v in vertices] + ["3 " + " ".join(map(str, f)) for f in FACES]).encode() + b"\n"
    else:
        order = "<" if "little" in kind else ">"
        table = np.zeros(4, [(c, order + "f4") for c in columns] + [("red", "u1")])
        for c, column in zip(columns, vertices.T):
            table[c] = column
        faces = np.zeros(4, [("n", "u1"), ("i", order + "i4", 3)])
        faces["n"], faces["i"] = 3, FACES
        body = table.tobytes() + faces.tobytes()
    (folder / "obj_000003.ply").write_bytes("\n".join(head).encode() + b"\n" + body)
    box = {"min_x": 0, "min_y": 0, "min_z": 0, "size_x": 40, "size_y": 30, "size_z": 20}
    (folder / "models_info.json").write_text(json.dumps({"3": {"diameter": 50, **box, **info}}))


@pytest.mark.parametrize("kind", ["ascii", "binary_little_endian", "binary_big_endian"])
@pytest.mark.parametrize("normals", [True, False])
def test_models(tmp_path, kind, normals):
    write_model(tmp_path, kind, normals)
    m = bop.load_models(tmp_path)[3]
    assert np.array_equal(m.points, CORNERS) and np.array_equal(m.faces, FACES)
    assert m.center.tolist() == [20, 15, 10] and m.extents.tolist() == [40, 30, 20] and m.diameter == 50
    assert np.array_equal(m.symmetries, np.eye(4)[None])
    assert np.allclose(np.linalg.norm(m.normals, axis=1), 1)
    if normals:
        assert np.allclose(m.normals, [0, 0, 1])
    else:
        assert (np.einsum("ij,ij->i", m.normals, CORNERS - CORNERS.mean(0)) > 0).all()


def test_symmetries_are_closed(tmp_path):
    quarter = np.eye(4)
    quarter[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    write_model(tmp_path, "ascii", True, symmetries_discrete=[quarter.ravel().tolist()])
    S = bop.load_models(tmp_path)[3].symmetries
    assert S.shape == (4, 4, 4) and np.array_equal(S[0], np.eye(4))
    for A in S:
        for B in S:
            assert min(np.abs(A @ B - C).max() for C in S) < 1e-12

    write_model(tmp_path, "ascii", True, symmetries_discrete=[(rigid(np.random.default_rng(0), 1, 30)).ravel().tolist()])
    with pytest.raises(ValueError, match="group"):
        bop.load_models(tmp_path)
    write_model(tmp_path, "ascii", True, symmetries_continuous=[{"axis": [0, 0, 1], "offset": [0, 0, 0]}])
    with pytest.raises(ValueError, match="continuous"):
        bop.load_models(tmp_path)


def test_continuous_symmetry_in_steps(tmp_path):
    flip = np.eye(4)  # half turn about an axis through (3, -2, 0), across the continuous one
    flip[:3, :3] = np.diag([1, -1, -1])
    flip[1, 3] = -4
    ring = {"axis": [0, 0, 2], "offset": [3, -2, 0]}
    write_model(tmp_path, "ascii", True, symmetries_discrete=[flip.ravel().tolist()], symmetries_continuous=[ring])
    S = bop.load_models(tmp_path, continuous_step_deg=5)[3].symmetries
    assert S.shape == (144, 4, 4) and np.allclose(S[0], np.eye(4), atol=1e-12)
    assert np.allclose((S @ [3, -2, 0, 1])[:, :3], [3, -2, 0])
    for A in S[::17]:
        for B in S[::13]:
            assert np.abs(A @ B - S).max((1, 2)).min() < 1e-9
    write_model(tmp_path, "ascii", True, symmetries_continuous=[ring])
    S = bop.load_models(tmp_path, continuous_step_deg=5)[3].symmetries
    angles = np.degrees(Rotation.from_matrix(S[:, :3, :3]).as_rotvec()[:, 2]) % 360
    assert len(S) == 72 and np.allclose(np.diff(np.sort(np.round(angles, 9) % 360)), 5)


def test_camera_poses_of_the_dataset(tmp_path):
    rng = np.random.default_rng(5)
    T_wc = {im: rigid(rng, 1, 300) for im in (4, 2, 9)}
    T_wo = {1: rigid(rng, 1, 200)}  # one object: nothing the camera motion could be chained through
    write_scene(tmp_path, {im: {o: np.linalg.inv(T) @ X for o, X in T_wo.items()} for im, T in T_wc.items()})
    assert [k for k, _ in bop.camera_track(bop.load_scene(tmp_path)).values()] == [0, 1, 2]
    path = tmp_path / "scene_camera.json"
    cameras = json.loads(path.read_text())
    for im, T in T_wc.items():
        T_cw = np.linalg.inv(T)
        cameras[str(im)].update(cam_R_w2c=T_cw[:3, :3].ravel().tolist(), cam_t_w2c=T_cw[:3, 3].tolist())
    path.write_text(json.dumps(cameras))
    scene = bop.load_scene(tmp_path)
    for leave_out in (None, 1):
        track = bop.camera_track(scene, leave_out)
        assert list(track) == [2, 4, 9] and {k for k, _ in track.values()} == {0}
        for im, (_, T) in track.items():
            assert np.allclose(T, T_wc[im], atol=1e-9)
            assert np.allclose(T @ scene.gt[im][0][1], T_wo[1], atol=1e-9)


def test_track_and_moves_of_a_made_up_scene(tmp_path):
    rng = np.random.default_rng(3)
    ids = list(range(10, 130, 10))
    T_wo = {o: rigid(rng, 1, 200) for o in range(1, 6)}
    camera, poses = {}, {}
    T = np.eye(4)
    T[2, 3] = -900
    for im in ids:
        T = T @ rigid(rng, 0.05, 20)
        camera[im] = T
        if im == 40:
            T_wo[3] = T_wo[3] @ rigid(rng, 0.1, 5)
        if im == 60:  # not annotated here, moved meanwhile
            T_wo[2] = T_wo[2] @ rigid(rng, 0.1, 5)
        if im == 90:
            T_wo = {o: X @ rigid(rng, 0.1, 5) for o, X in T_wo.items()}
        poses[im] = {o: np.linalg.inv(T) @ X for o, X in T_wo.items() if (im, o) != (60, 2)}
    write_scene(tmp_path, poses)
    scene = bop.load_scene(tmp_path)

    track = bop.camera_track(scene)
    assert [track[im][0] for im in ids] == [0] * 8 + [1] * 4
    for im in ids:
        first = 10 if im < 90 else 90
        assert np.allclose(track[im][1], np.linalg.inv(camera[first]) @ camera[im], atol=1e-6)
    assert [bop.moves(scene, o) for o in range(1, 6)] == [[], [70], [40], [], []]


def test_an_object_does_not_carry_its_own_camera(tmp_path):
    rng = np.random.default_rng(4)
    T_wo = {o: rigid(rng, 1, 200) for o in (1, 2, 3)}
    poses = {}
    for im in (1, 2):
        T_wo[3] = T_wo[3] @ rigid(rng, 0.1, 5)
        T_wc = rigid(rng, 0.1, 30) - [[0] * 4, [0] * 4, [0, 0, 0, 900], [0] * 4]
        poses[im] = {o: np.linalg.inv(T_wc) @ X for o, X in T_wo.items()}
    write_scene(tmp_path, poses)
    scene = bop.load_scene(tmp_path)
    assert [k for k, _ in bop.camera_track(scene).values()] == [0, 0]
    assert [k for k, _ in bop.camera_track(scene, leave_out=3).values()] == [0, 0]
    assert [k for k, _ in bop.camera_track(scene, leave_out=1).values()] == [0, 1]


@pytest.fixture(scope="module")
def lmo():
    if not (DATA / "lmo/test/000002").is_dir():
        pytest.skip("no LM-O data, set POSE6D_DATA")
    return bop.load_scene(DATA / "lmo/test/000002")


def test_lmo_ground_truth(lmo):
    path = DATA / "results" / "gt_lmo-test.csv"
    if not path.exists():
        pytest.skip("no ground truth submission")
    rows = bop.read_csv(path)
    assert len(rows) == len(bop.load_targets(DATA / "lmo/test_targets_bop19.json")) == 1445
    for r in rows:
        T = dict(lmo.gt[r["im_id"]])[r["obj_id"]]
        assert np.array_equal(T[:3, 3], r["t"])
        assert np.abs(T[:3, :3].T @ T[:3, :3] - np.eye(3)).max() < 1e-12
        # the nearest rotation leaves a symmetric positive rest
        rest = T[:3, :3].T @ r["R"]
        assert np.abs(rest - rest.T).max() < 1e-9 and np.abs(rest - np.eye(3)).max() < 0.01


def test_lmo_models():
    if not (DATA / "lmo/models").is_dir():
        pytest.skip("no LM-O data, set POSE6D_DATA")
    models = bop.load_models(DATA / "lmo/models")
    assert tuple(models) == OBJECTS
    assert [len(m.symmetries) for m in models.values()] == [1, 1, 1, 1, 1, 2, 2, 1]
    for m in models.values():
        assert np.allclose((m.points.min(0) + m.points.max(0)) / 2, m.center, atol=0.01)
        assert np.allclose(np.ptp(m.points, axis=0), m.extents, atol=0.01)


def test_lmo_detections(lmo):
    path = DATA / "dets" / "gdrnppdet-pbr_lmo-test.json"
    if not path.exists():
        pytest.skip("LM-O detections missing")
    found = bop.load_detections(path)
    assert {im for _, im in found} == set(lmo.gt)
    for x in bop.load_targets(DATA / "lmo/test_targets_bop19.json"):
        assert any(obj_id == x["obj_id"] for obj_id, _, _ in found[x["scene_id"], x["im_id"]])


def test_lmo_track(lmo):
    track = bop.camera_track(lmo)
    ids = sorted(track)
    breaks = [(i, j) for i, j in zip(ids, ids[1:]) if track[i][0] != track[j][0]]
    assert breaks == [(389, 402), (695, 703), (1001, 1012)]


@pytest.mark.parametrize("obj_id", OBJECTS)
def test_lmo_objects_rest_between_moves(lmo, obj_id):
    moved = bop.moves(lmo, obj_id)
    track = bop.camera_track(lmo, leave_out=obj_id)
    rest = None
    for im in sorted(track):
        T_co = dict(lmo.gt[im]).get(obj_id)
        if T_co is None:
            continue
        k, T_wc = track[im]
        T_wo = T_wc @ T_co
        if rest is None or rest[0] != k or im in moved:
            rest = k, T_wo
        assert np.abs(T_wo - rest[1])[:3, 3].max() < 0.01
        assert np.abs(T_wo - rest[1])[:3, :3].max() < 1e-5
