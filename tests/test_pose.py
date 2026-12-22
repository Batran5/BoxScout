"""Keypoint masking, Body scale, reliability and coverage on hand-built skeletons; pose stage via the CLI."""

import json

import numpy as np
import pytest

from src import keypoints as kp
from src.artifacts import ClipArtifacts
from src.config import Config
from src.pose import analyse, estimate, kpts_from_record
from src.run import main
from tests.conftest import StickPose, stick_figure
from tests.test_cli_tracking import two_boxer_clip

BOX = [100, 100, 160, 300]  # 200 px tall -> torso (shoulder 0.2 to hip 0.55) = 70 px


def tilted(k: np.ndarray, deg: float) -> np.ndarray:
    """Rotate a skeleton about its hip centre (positive = leaning right in the image)."""
    c = (k[11] + k[12]) / 2
    a = np.radians(deg)
    rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return (k - c) @ rot.T + c


def test_low_confidence_keypoints_are_masked_not_filled():
    k = stick_figure(BOX)
    s = np.full(17, 0.9)
    s[kp.IDX["left_wrist"]] = 0.29
    m = kp.mask(k, s, 0.3)
    assert np.isnan(m[kp.IDX["left_wrist"]]).all()
    assert not np.isnan(np.delete(m, kp.IDX["left_wrist"], 0)).any()
    assert not kp.arm_visible(m, "left") and kp.arm_visible(m, "right")


def test_torso_length_uses_one_side_when_the_other_is_hidden():
    k = stick_figure(BOX)
    assert kp.torso_length(k) == 70.0
    k[kp.IDX["right_shoulder"]] = np.nan
    assert abs(kp.torso_length(k) - 70.0) < 0.5  # left shoulder -> left hip (slightly slanted)
    k[kp.IDX["left_hip"]] = np.nan
    assert kp.torso_length(k) is None


def test_upright_check():
    k = stick_figure(BOX)
    assert kp.is_upright(k, 30) and kp.is_upright(tilted(k, 25), 30)
    assert not kp.is_upright(tilted(k, 45), 30)
    assert not kp.is_upright(tilted(k, 180), 30)  # upside down


def test_body_scale_is_median_of_upright_frames_only():
    upright = [stick_figure([0, 0, 60, h]) for h in (190, 200, 210)]  # torsos 66.5, 70, 73.5
    leaning_big = [tilted(stick_figure([0, 0, 60, 400]), 60)] * 5  # tilted: ignored even though there are more
    scale, info = kp.body_scale(upright + leaning_big + [None], 30, min_frames=3)
    assert np.isclose(scale, 70.0) and info == {"upright_frames": 3, "fallback": False}


def test_body_scale_falls_back_when_too_few_upright_frames():
    poses = [tilted(stick_figure(BOX), 60)] * 4
    scale, info = kp.body_scale(poses, 30, min_frames=20)
    assert np.isclose(scale, 70.0) and info["fallback"]


def test_coverage_counts_every_frame_and_identity_certain_frames_separately():
    k = stick_figure(BOX)
    no_left = k.copy()
    no_left[kp.IDX["left_wrist"]] = np.nan
    poses = [k, no_left, k, None]  # frame 3: boxer not found
    certain = [True, True, False, True]  # frame 2: identity-uncertain
    c = kp.coverage(poses, certain, [0, 1, 2, 3])
    assert c["left"] == {"visible_frames": 1, "of_frames": 0.25, "of_certain": 0.5}
    assert c["right"] == {"visible_frames": 2, "of_frames": 0.5, "of_certain": 1.0}
    assert c["certain_frames"] == 2 and c["frames"] == 4


def boxer_frames(n, uncertain=()):
    return [{"subject": BOX, "opponent": [300, 100, 360, 300], "uncertain": f in uncertain} for f in range(n)]


def test_estimate_skips_identity_uncertain_frames():
    bf = boxer_frames(5, uncertain={2})
    frames = ((f, np.zeros((400, 400, 3), np.uint8)) for f in range(5))
    raw = estimate(bf, frames, StickPose(), 0.3)
    assert raw["subject"][2] is None and raw["opponent"][2] is None
    assert all(raw["subject"][f] is not None for f in (0, 1, 3, 4))


def test_frame_with_odd_torso_is_marked_unreliable():
    cfg = Config(body_scale_min_frames=3)
    bf = boxer_frames(30)
    raw = {i: [(stick_figure(b[i]), np.full(17, 0.9)) for b in bf] for i in ("subject", "opponent")}
    raw["subject"][7] = (stick_figure([100, 100, 160, 400]), np.full(17, 0.9))  # torso 105 px vs 70
    records, summary = analyse(raw, bf, [{"round": 1, "start_s": 0, "end_s": 1.0}], 30.0, cfg)
    assert summary["body_scale"]["subject"]["px"] == 70.0
    assert not records[7]["subject"]["reliable"] and records[6]["subject"]["reliable"]
    assert summary["unreliable_frames"] == {"subject": 1, "opponent": 0}
    assert np.allclose(kpts_from_record(records[0]["subject"]), stick_figure(BOX), atol=0.1)


def _zoom_raw(n=120, big_from=60):
    """A handheld camera moves in: the boxer looks 2.5x bigger from frame `big_from` on (torso 70 -> 175 px)."""
    boxes = [[100, 100, 160, 300] if f < big_from else [100, 100, 250, 600] for f in range(n)]
    bf = [{"subject": b, "opponent": [400, 100, 460, 300], "uncertain": False} for b in boxes]
    raw = {i: [(stick_figure(b[i]), np.full(17, 0.9)) for b in bf] for i in ("subject", "opponent")}
    return raw, bf


def test_rolling_body_scale_follows_the_camera():
    raw, bf = _zoom_raw()
    records, summary = analyse(raw, bf, [{"round": 1, "start_s": 0, "end_s": 4.0}], 30.0,
                               Config(body_scale_min_frames=3, body_scale_window_s=1.0))
    assert records[10]["subject"]["scale_px"] == 70.0 and records[110]["subject"]["scale_px"] == 175.0
    assert summary["unreliable_frames"]["subject"] <= 16  # only around the zoom, within half a window
    assert summary["body_scale"]["subject"]["rolling_vs_clip"][1] > 1.2


def test_one_body_scale_per_clip_marks_a_zoomed_clip_unreliable():
    raw, bf = _zoom_raw()
    records, summary = analyse(raw, bf, [{"round": 1, "start_s": 0, "end_s": 4.0}], 30.0,
                               Config(body_scale_min_frames=3, body_scale_window_s=0.0))
    assert records[10]["subject"]["scale_px"] == records[110]["subject"]["scale_px"]
    assert summary["unreliable_frames"]["subject"] == 120


def test_rolling_body_scale_falls_back_to_the_clip_value_with_too_few_upright_frames():
    k = stick_figure(BOX)
    poses = [k] * 10 + [None] * 50 + [k] * 10
    s = kp.rolling_body_scale(poses, 30, half_window=5, min_frames=3, fallback=99.0)
    assert s[0] == 70.0 and s[35] == 99.0 and s[69] == 70.0


def test_coverage_is_reported_per_round_and_pooled():
    cfg = Config(body_scale_min_frames=3)
    bf = boxer_frames(40)
    raw = {i: [(stick_figure(b[i]), np.full(17, 0.9)) for b in bf] for i in ("subject", "opponent")}
    rounds = [{"round": 1, "start_s": 0, "end_s": 1.0}, {"round": 2, "start_s": 2.0, "end_s": 4.0}]
    _, summary = analyse(raw, bf, rounds, 10.0, cfg)  # 10 fps: round 1 = f0-9, round 2 = f20-39
    cov = summary["coverage"]["subject"]
    assert [r["frames"] for r in cov["rounds"]] == [10, 20]
    assert cov["pooled"]["frames"] == 30  # frames between rounds are left out


def test_cli_pose_stage_writes_artifacts(tmp_path, capsys):
    clip = two_boxer_clip(tmp_path / "spar.mp4", frames=40)
    out = tmp_path / "outputs"
    assert main([str(clip), "--outputs", str(out), "--subject", "1", "--opponent", "2"]) == 0
    art = ClipArtifacts(clip, out)
    assert art.exists("04_poses.jsonl", "04_pose_summary.json", "04_pose_overlay.mp4")
    lines = art.path("04_poses.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 40
    rec = json.loads(lines[0])
    assert rec["subject"]["reliable"] and len(rec["subject"]["kpts"]) == 17
    summary = art.read_json("04_pose_summary.json")
    assert abs(summary["body_scale"]["subject"]["px"] - 49.0) < 1  # ~140 px box * 0.35
    assert summary["coverage"]["subject"]["pooled"]["left"]["of_frames"] == 1.0

    capsys.readouterr()
    main([str(clip), "--outputs", str(out), "--subject", "1", "--opponent", "2"])
    assert "[pose] cached" in capsys.readouterr().out
    main([str(clip), "--outputs", str(out), "--subject", "1", "--opponent", "2", "--pose", "s"])
    assert "[pose] cached" not in capsys.readouterr().out


@pytest.mark.slow
def test_real_rtmpose_returns_17_keypoints_per_box():
    """Downloads RTMPose-m on first run. Blank frame: only shapes are checked."""
    from src.config import POSE_MODELS
    from src.pose import PoseEstimator

    url, size = POSE_MODELS["m"]
    k, s = PoseEstimator(url, size)(np.zeros((400, 400, 3), np.uint8), [BOX, [200, 50, 300, 350]])
    assert k.shape == (2, 17, 2) and s.shape == (2, 17)


# --- hidden hands ---

def from_behind(wrist_x):
    """Back to the camera (right shoulder on the image's right), left wrist at wrist_x, level with the belly."""
    k = stick_figure(BOX)
    for part, half in (("shoulder", 25), ("hip", 18)):
        y = k[kp.IDX[f"left_{part}"]][1]
        k[kp.IDX[f"left_{part}"]], k[kp.IDX[f"right_{part}"]] = [130 - half, y], [130 + half, y]
    k[kp.IDX["left_wrist"]], k[kp.IDX["right_wrist"]] = [wrist_x, 180], [200, 180]
    return k


def test_a_wrist_inside_the_torso_seen_from_behind_is_hidden():
    behind, front = from_behind(130), from_behind(130)
    front[[5, 6]], front[[11, 12]] = front[[6, 5]], front[[12, 11]]  # same outline, facing the camera
    assert kp.hand_hidden(behind, "left", CFG_POSE.hidden_min_back, CFG_POSE.hidden_max_side)
    assert not kp.hand_hidden(front, "left", CFG_POSE.hidden_min_back, CFG_POSE.hidden_max_side)
    outside = from_behind(60)  # the glove sticks out past the body: it can be seen
    assert not kp.hand_hidden(outside, "left", CFG_POSE.hidden_min_back, CFG_POSE.hidden_max_side)


def test_hidden_hands_lose_their_guessed_wrist_and_their_coverage():
    raw = {"subject": [(from_behind(130), np.full(17, 0.9))] * 5, "opponent": [None] * 5}
    recs, summary = analyse(raw, boxer_frames(5), [{"round": 1, "start_s": 0, "end_s": 1}], 5.0, CFG_POSE)
    r = recs[0]["subject"]
    assert r["hidden"] == ["left"] and r["kpts"][kp.IDX["left_wrist"]] is None
    assert r["kpts"][kp.IDX["right_wrist"]] is not None
    cov = summary["coverage"]["subject"]["pooled"]
    assert cov["left"]["of_frames"] == 0 and cov["right"]["of_frames"] == 1


CFG_POSE = Config(body_scale_min_frames=1)
