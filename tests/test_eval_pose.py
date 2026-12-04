"""Pose evaluation with stick-figure truth (known answers), the safe Harmony4D reader, and the importer."""

import io
import json
import pickle
import zipfile

import cv2
import numpy as np
import pytest

from src.eval_pose import evaluate, load_truth, main, pipeline_predictions
from src.import_harmony4d import import_camera, load_npy_object
from src.video import probe
from tests.conftest import stick_figure

A = [100, 100, 160, 300]  # torso 70 px
B = [400, 100, 460, 300]


def truth_file(tmp_path, frames_people):
    """frames_people: list of {person: box}; joints = stick figure arms, torso 70 px."""
    frames = []
    for people in frames_people:
        f = {}
        for p, box in people.items():
            k = stick_figure(box)
            kpts = [None] * 17
            for j in range(5, 11):
                kpts[j] = [float(k[j, 0]), float(k[j, 1])]
            f[p] = {"box": box, "kpts": kpts, "torso_px": 70.0}
        frames.append(f)
    path = tmp_path / "c.gt_pose.json"
    json.dump({"source": "test", "frames": frames}, open(path, "w"))
    return load_truth(path)


def preds_for(frames_people, edit=None):
    out = []
    for f, people in enumerate(frames_people):
        row = []
        for p, box in people.items():
            k = stick_figure(box)
            if edit:
                k = edit(f, p, k)
            row.append({"box": box, "kpts": k})
        out.append(row)
    return out


def test_perfect_poses_score_perfectly(tmp_path):
    scene = [{"a": A, "b": B}] * 10
    r = evaluate(preds_for(scene), truth_file(tmp_path, scene))
    assert r["matched"] == 1.0
    for g in ("shoulder", "elbow", "wrist"):
        assert r["groups"][g]["apart"] == {"n": 40, "shown": 1.0, "pck20": 1.0, "median": 0.0}
        assert r["groups"][g]["overlap"]["n"] == 0
    assert r["lr_swap"]["apart"]["rate"] == 0.0



def test_wrist_error_is_measured_in_torso_lengths(tmp_path):
    scene = [{"a": A}] * 4

    def shift_left_wrist(f, p, k):
        k = k.copy()
        k[9, 0] += 21.0  # 0.3 x torso 70
        return k

    r = evaluate(preds_for(scene, shift_left_wrist), truth_file(tmp_path, scene))
    w = r["groups"]["wrist"]["apart"]
    assert w["pck20"] == 0.5 and w["median"] == pytest.approx(0.15)
    assert r["groups"]["elbow"]["apart"]["pck20"] == 1.0


def test_masked_joints_count_as_not_shown_not_wrong(tmp_path):
    scene = [{"a": A}] * 4

    def hide_right_wrist(f, p, k):
        k = k.copy()
        k[10] = np.nan
        return k

    r = evaluate(preds_for(scene, hide_right_wrist), truth_file(tmp_path, scene))
    assert r["groups"]["wrist"]["apart"] == {"n": 8, "shown": 0.5, "pck20": 1.0, "median": 0.0}
    assert r["lr_swap"]["apart"]["n"] == 0  # needs both wrists shown


def test_crossed_wrists_count_as_a_left_right_swap(tmp_path):
    scene = [{"a": A}] * 3

    def swap(f, p, k):
        k = k.copy()
        k[[9, 10]] = k[[10, 9]]
        return k

    r = evaluate(preds_for(scene, swap), truth_file(tmp_path, scene))
    assert r["lr_swap"]["apart"] == {"n": 3, "rate": 1.0}


def test_overlapping_true_boxes_go_in_the_overlap_bucket(tmp_path):
    near = [130, 100, 190, 300]  # IoU with A = 1/3
    scene = [{"a": A, "b": near}] * 2
    r = evaluate(preds_for(scene), truth_file(tmp_path, scene))
    assert r["groups"]["wrist"]["overlap"]["n"] == 8 and r["groups"]["wrist"]["apart"]["n"] == 0


def test_predictions_on_the_wrong_box_are_unmatched_not_scored(tmp_path):
    scene = [{"a": A, "b": B}] * 2
    preds = [[{"box": [300, 100, 360, 300], "kpts": stick_figure(A)}] for _ in scene]  # nowhere near either
    r = evaluate(preds, truth_file(tmp_path, scene))
    assert r["matched"] == 0.0 and r["groups"]["wrist"]["apart"]["n"] == 0


def test_torso_is_the_per_person_median(tmp_path):
    path = tmp_path / "t.gt_pose.json"
    rec = lambda t: {"box": A, "kpts": [None] * 17, "torso_px": t}  # noqa: E731
    json.dump({"frames": [{"a": rec(60)}, {"a": rec(70)}, {"a": rec(200)}]}, open(path, "w"))
    assert load_truth(path)["torso"]["a"] == 70.0


# ------------------------------------------------------------------ safe reader + importer

def npy_bytes(obj) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.array(obj, dtype=object), allow_pickle=True)
    return buf.getvalue()


class _Evil:
    def __reduce__(self):
        import os
        return (os.system, ("echo pwned",))


def test_safe_reader_loads_dicts_of_arrays_and_refuses_code():
    d = load_npy_object(npy_bytes({"aria01": np.arange(4.0).reshape(2, 2)}))
    assert np.array_equal(d["aria01"], [[0, 1], [2, 3]])
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        load_npy_object(npy_bytes({"x": _Evil()}))


def fake_take(tmp_path, n=3):
    """A Harmony4D-shaped zip: 2 people, SMPL-45 joints at known spots, 400x200 'images'."""
    zp = tmp_path / "99_spar7.zip"
    take = "99_spar7/001_spar7/"
    with zipfile.ZipFile(zp, "w") as z:
        for i in range(1, n + 1):
            fid = f"{i:05d}"
            img = np.full((200, 400, 3), 40 * i, np.uint8)
            z.writestr(f"{take}exo/cam03/images/{fid}.jpg", cv2.imencode(".jpg", img)[1].tobytes())
            joints = {p: np.tile([[100.0 + 10 * k, 50.0]], (45, 1)) for k, p in enumerate(("aria01", "aria02"))}
            for p in joints:
                joints[p][12] = [joints[p][0, 0], 10.0]  # neck 40 px above pelvis (at y=50)
                joints[p][20] = [7.0, 9.0]  # left wrist
            z.writestr(f"{take}processed_data/poses2d/cam03/{fid}.npy", npy_bytes(joints))
            boxes = {"aria01": np.array([10, 20, 110, 220]), "aria02": np.array([200, 20, 300, 220])}
            z.writestr(f"{take}processed_data/bbox/cam03/{fid}.npy", npy_bytes(boxes))
    return zp


def test_importer_writes_clip_boxes_and_arm_joints(tmp_path):
    out = import_camera(fake_take(tmp_path), "cam03", tmp_path / "clips", scale=0.5, fps=20)
    assert out["video"].name == "h4d_spar7_cam03.mp4"
    meta = probe(out["video"])
    assert (meta.width, meta.height, meta.frame_count) == (200, 100, 3)
    boxes = json.load(open(out["boxes"]))["frames"]
    assert boxes[0]["aria01"] == [5.0, 10.0, 55.0, 110.0]
    poses = json.load(open(out["poses"]))["frames"]
    rec = poses[0]["aria01"]
    assert rec["kpts"][9] == [3.5, 4.5]  # SMPL 20 (left wrist) -> COCO 9, scaled 0.5
    assert rec["kpts"][0] is None and rec["kpts"][11] is None  # only arms kept
    assert rec["torso_px"] == 20.0


def test_cli_pipeline_mode_scores_04_poses(tmp_path, capsys):
    scene = [{"a": A, "b": B}] * 3
    clips, outs = tmp_path / "clips", tmp_path / "outputs" / "c"
    clips.mkdir()
    outs.mkdir(parents=True)
    t = truth_file(clips, scene)  # writes clips/c.gt_pose.json
    assert t["torso"]["a"] == 70.0
    boxers = {"frames": [{"subject": A, "opponent": B, "uncertain": False} for _ in scene]}
    json.dump(boxers, open(outs / "03_boxers.json", "w"))
    with open(outs / "04_poses.jsonl", "w") as fh:
        for f in range(3):
            rec = {"frame": f, "uncertain": False}
            for ident, box in (("subject", A), ("opponent", B)):
                rec[ident] = {"kpts": stick_figure(box).round(1).tolist(), "reliable": True}
            fh.write(json.dumps(rec) + "\n")
    json.dump({"model": "m"}, open(outs / "04_pose_summary.json", "w"))
    assert len(pipeline_predictions(outs / "04_poses.jsonl", outs / "03_boxers.json")[0]) == 2

    assert main([str(clips / "c.mp4"), "--outputs", str(tmp_path / "outputs")]) == 0
    report = json.load(open(outs / "eval_pose.json"))
    assert report["mode"] == "pipeline" and report["matched"] == 1.0
    assert report["groups"]["wrist"]["apart"]["pck20"] == 1.0
    assert "wrist" in capsys.readouterr().out
