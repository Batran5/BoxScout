"""Punch detection and Habits on scripted side-on skeletons with known answers, plus the evaluator."""

import json
import math

import numpy as np
import pytest

from src.config import Config
from src.evaluate import Sequence, load_sequences, match, score, tune
from src.evaluate import main as evaluate_main
from src.events import detect_punches, find_events
from src.features import HANDS, build_features, hand_series
from src.keypoints import IDX
from src.label import Mark, save_labels

CFG = Config()
SCALE = 70.0  # torso length in px: Body scale
SUBJECT_BOX = [250, 150, 350, 400]  # centre x 300
OPPONENT_BOX = [550, 150, 650, 400]  # centre x 600 -> Subject faces right (+x)

GUARD = (60.0, 150.0)  # (upper-arm angle below horizontal, elbow flex): wrist up by the chin
EXTENDED = (0.0, 0.0)  # straight arm, horizontal
DROPPED = (80.0, 20.0)  # arm hanging, wrist below the shoulders
HOOK = (0.0, 90.0)  # upper arm out, elbow bent 90 degrees


def arm(shoulder, angles, direction=1):
    a, b = (math.radians(v) for v in angles)
    s = np.array(shoulder, float)
    e = s + 35 * np.array([direction * math.cos(a), math.sin(a)])
    w = e + 35 * np.array([direction * math.cos(a - b), math.sin(a - b)])
    return e, w


def skeleton(left=GUARD, right=GUARD, x0=300.0, direction=1):
    """Side-on boxer facing `direction` (+1 = right). Shoulders at y~200, hips at y=270 (torso 70)."""
    k = np.full((17, 2), np.nan)
    k[IDX["nose"]] = [x0 + 5 * direction, 180]
    k[IDX["left_shoulder"]], k[IDX["right_shoulder"]] = [x0, 200], [x0 - 10 * direction, 200]
    k[IDX["left_hip"]], k[IDX["right_hip"]] = [x0, 270], [x0 - 10 * direction, 270]
    for side, angles in (("left", left), ("right", right)):
        e, w = arm(k[IDX[f"{side}_shoulder"]], angles, direction)
        k[IDX[f"{side}_elbow"]], k[IDX[f"{side}_wrist"]] = e, w
    return k


def lerp(p, q, u):
    return tuple(a + (b - a) * u for a, b in zip(p, q))


def jab_angles(f, start=30, out=6, hold=3, back=9, peak=EXTENDED, fps=60):
    """Left-arm angles at frame f for a jab starting at `start` (frame counts given at 60 fps)."""
    k = fps / 60
    start, out, hold, back = (round(v * k) for v in (start, out, hold, back))
    if f < start or f > start + out + hold + back:
        return GUARD
    if f <= start + out:
        return lerp(GUARD, peak, (f - start) / out)
    if f <= start + out + hold:
        return peak
    return lerp(peak, GUARD, (f - start - out - hold) / back)


def records(subject_frames, uncertain=(), opponent=None):
    """Lists of Subject skeletons -> (pose records, boxer frames) as stages 03/04 write them."""
    poses, boxers = [], []
    for f, k in enumerate(subject_frames):
        opp = opponent if opponent is not None else skeleton(x0=600, direction=-1)
        kp = lambda a: [None if np.isnan(p).any() else [float(p[0]), float(p[1])] for p in a]  # noqa: E731
        poses.append({"frame": f, "uncertain": f in uncertain,
                      "subject": {"kpts": kp(k), "reliable": True}, "opponent": {"kpts": kp(opp), "reliable": True}})
        boxers.append({"subject": SUBJECT_BOX, "opponent": OPPONENT_BOX, "uncertain": f in uncertain})
    return poses, boxers


def events_for(frames, fps=60, uncertain=(), stance="orthodox", cfg=CFG):
    poses, boxers = records(frames, uncertain)
    feats = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, cfg)
    rounds = [{"round": 1, "start_s": 0.0, "end_s": len(frames) / fps}]
    return find_events(feats, fps, cfg, stance, rounds)["boxers"]["subject"]["punches"]


def scripted(n=120, left=None, right=None, fps=60):
    left = left or (lambda f: GUARD)
    right = right or (lambda f: GUARD)
    return [skeleton(left(f), right(f)) for f in range(n)]


def test_a_scripted_jab_is_one_punch():
    ps = events_for(scripted(left=jab_angles))
    assert len(ps) == 1
    p = ps[0]
    assert p["hand"] == "left" and p["role"] == "lead" and p["round"] == 1
    assert 36 <= p["peak"] <= 39 and p["reach"] == pytest.approx(1.0, abs=0.02)
    assert p["elbow_deg"] > 170 and p["speed"] > CFG.punch_min_speed
    assert p["distance"] == pytest.approx(310 / SCALE, abs=0.05)  # hip centres 295 and 605


def test_the_same_jab_at_20_fps_is_still_one_punch():
    ps = events_for(scripted(n=40, left=lambda f: jab_angles(f, fps=20), fps=20), fps=20)
    assert len(ps) == 1 and ps[0]["hand"] == "left"


def test_southpaw_makes_the_left_hand_the_rear_hand():
    assert events_for(scripted(left=jab_angles), stance="southpaw")[0]["role"] == "rear"
    assert events_for(scripted(left=jab_angles), stance=None)[0]["role"] is None


def test_two_jabs_are_two_punches_and_both_hands_are_tracked():
    frames = scripted(n=160, left=lambda f: jab_angles(f, start=30) if f < 80 else jab_angles(f, start=100),
                      right=lambda f: jab_angles(f, start=60))
    ps = events_for(frames)
    assert [p["hand"] for p in ps] == ["left", "right", "left"]


def test_a_slow_reach_is_not_a_punch():
    ps = events_for(scripted(n=200, left=lambda f: jab_angles(f, out=60, hold=10, back=60)))
    assert ps == []


def test_a_hook_is_missed_by_design():
    assert events_for(scripted(left=lambda f: jab_angles(f, peak=HOOK))) == []


def test_extending_away_from_the_opponent_is_not_a_punch():
    away = [skeleton(jab_angles(f), GUARD, direction=-1) for f in range(120)]  # faces left, Opponent is right
    assert events_for(away) == []


def test_identity_uncertain_frames_break_a_punch():
    assert events_for(scripted(left=jab_angles), uncertain=set(range(33, 40))) == []


def test_opposite_drop_when_the_other_hand_falls_during_the_punch():
    dropped_right = scripted(left=jab_angles, right=lambda f: DROPPED if 28 <= f <= 50 else GUARD)
    assert events_for(dropped_right)[0]["opposite_drop"] is True
    assert events_for(scripted(left=jab_angles))[0]["opposite_drop"] is False


def after_jab(f, down_frames):
    """Jab, then the left hand hangs low for `down_frames` frames before coming back up."""
    end = 30 + 6 + 3 + 9
    if end < f <= end + down_frames:
        return DROPPED
    return jab_angles(f)


def test_return_drop_needs_the_hand_low_for_100_ms():
    assert events_for(scripted(left=lambda f: after_jab(f, 12)))[0]["return_drop"] is True  # 200 ms
    assert events_for(scripted(left=lambda f: after_jab(f, 3)))[0]["return_drop"] is False  # 50 ms


def test_return_drop_is_unknown_when_the_wrist_is_hidden():
    frames = scripted(left=jab_angles)
    for f in range(47, 90):  # the arm is back by frame 46; hide the whole return window
        frames[f][IDX["left_wrist"]] = np.nan
    ps = events_for(frames)
    assert len(ps) == 1 and ps[0]["return_drop"] is None


def test_guard_features_from_a_skeleton():
    poses, boxers = records([skeleton(GUARD, DROPPED)])
    row = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)[0]["subject"]
    assert row["facing"] == 1
    assert row["left"]["guard_down"] is False and row["right"]["guard_down"] is True
    assert row["left"]["elbow_deg"] == pytest.approx(30, abs=0.5)
    assert row["left"]["guard_h"] > row["right"]["guard_h"]


def test_guard_down_is_measured_from_the_nose_not_the_shoulders():
    """A glove held up at the chin puts the wrist keypoint (glove base) below the shoulder line: still up."""
    k = skeleton()
    k[IDX["left_wrist"]] = [320, 215]   # 15 px below the shoulders, 35 px = 0.5 Body scale below the nose
    k[IDX["right_wrist"]] = [300, 240]  # 60 px = 0.86 Body scale below the nose: dropped
    poses, boxers = records([k])
    row = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)[0]["subject"]
    assert row["left"]["guard_down"] is False and row["right"]["guard_down"] is True


def test_guard_down_is_unknown_without_the_nose():
    k = skeleton(GUARD, DROPPED)
    k[IDX["nose"]] = np.nan
    poses, boxers = records([k])
    row = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)[0]["subject"]
    assert row["left"]["guard_down"] is None and row["right"]["guard_down"] is None


def test_features_use_each_frames_body_scale():
    """The same arm in a boxer who looks twice as big (camera closer) gives the same extension."""
    small = skeleton(EXTENDED)
    big = (small - small[IDX["left_hip"]]) * 2 + small[IDX["left_hip"]]
    poses, boxers = records([small, big])
    poses[0]["subject"]["scale_px"], poses[1]["subject"]["scale_px"] = SCALE, 2 * SCALE
    feats = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)
    assert feats[0]["subject"]["left"]["ext"] == pytest.approx(feats[1]["subject"]["left"]["ext"])


# --------------------------------------------------------------------------- evaluation

def test_matching_is_one_to_one_and_closest_first():
    dets = [(100, "left"), (104, "right")]
    labels = [(103, "left")]
    assert match(dets, labels, tol_frames=10) == [(1, 0)]
    assert match(dets, [(200, "left")], tol_frames=10) == []


def seq(frames, labels, boxer="a", fps=60):
    poses, boxers = records(frames)
    feats = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)
    return Sequence("clip", boxer, "subject", fps, {h: hand_series(feats, "subject", h) for h in HANDS}, labels, 0)


def test_score_counts_wrong_hand_as_found_but_not_strict():
    frames = scripted(n=160, left=lambda f: jab_angles(f, start=30) if f < 80 else jab_angles(f, start=100))
    s = seq(frames, [(37, "left"), (107, "right"), (150, "left")])  # 2nd has the wrong hand, 3rd never happened
    r = score([s], CFG)["a"]
    assert (r["detections"], r["labels"], r["matched"], r["hand_ok"]) == (2, 3, 2, 1)
    assert r["precision"] == 1.0 and r["strict_recall"] == pytest.approx(1 / 3, abs=0.001)


def test_tune_picks_thresholds_on_one_boxer_and_reports_the_other():
    slowish = lambda f: jab_angles(f, out=14)  # noqa: E731  ~3.2 Body scales/s peak: missed at 4.0, found at 2.5
    a = seq(scripted(left=slowish), [(46, "left")], boxer="a")
    b = seq(scripted(left=jab_angles), [(37, "left")], boxer="b")
    strict = Config(punch_min_speed=10.0)
    assert score([a], strict)["a"]["recall"] == 0.0
    best, scores = tune([a, b], "a", strict)
    assert best["punch_min_speed"] <= 3.0
    assert scores["a"]["strict_recall"] == 1.0 and scores["b"]["strict_recall"] == 1.0


def test_cli_evaluate_reads_features_and_labels(tmp_path, capsys):
    frames = scripted(left=jab_angles)
    poses, boxers = records(frames)
    feats = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)
    out = tmp_path / "outputs" / "c"
    out.mkdir(parents=True)
    json.dump({"video": {"fps": 60}}, open(out / "00_meta.json", "w"))
    with open(out / "05_features.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in feats)
    save_labels(tmp_path / "labels" / "c.subject.csv", [Mark(37, "left")], 60.0, "boxer_a", "subject")
    argv = [str(tmp_path / "c.mp4"), "--outputs", str(tmp_path / "outputs"), "--labels", str(tmp_path / "labels")]
    assert evaluate_main(argv) == 0
    assert "boxer_a" in capsys.readouterr().out
    assert len(load_sequences([tmp_path / "c.mp4"], tmp_path / "outputs", tmp_path / "labels")) == 1
    assert evaluate_main([str(tmp_path / "nolabels.mp4"), "--outputs", str(tmp_path / "outputs")]) == 2


def test_cli_events_stage_writes_artifacts_and_reruns_on_stance(tmp_path, capsys):
    from src.artifacts import ClipArtifacts
    from src.run import main as run_main
    from tests.test_cli_tracking import two_boxer_clip

    clip = two_boxer_clip(tmp_path / "spar.mp4", frames=30)
    out = tmp_path / "outputs"
    base = [str(clip), "--outputs", str(out), "--subject", "1", "--opponent", "2"]
    assert run_main(base) == 0
    art = ClipArtifacts(clip, out)
    assert art.exists("05_features.jsonl", "06_events.json", "06_events.mp4", "07_stats.json")
    stats = art.read_json("07_stats.json")
    assert stats["flags"] == [] and stats["boxers"]["subject"]["habits"]["return_drop"]["left"]["status"] in ("insufficient_visibility", "insufficient_evidence")
    ev = art.read_json("06_events.json")
    assert ev["boxers"]["subject"]["punches"] == []  # stick figures never punch
    assert any(w.startswith("no_stance") for w in ev["warnings"])
    capsys.readouterr()
    run_main(base)
    out_text = capsys.readouterr().out
    assert "[events] cached" in out_text and "[report] cached" in out_text
    run_main(base + ["--stance", "southpaw"])
    assert "[events] cached" not in capsys.readouterr().out
    assert art.read_json("06_events.json")["stance"] == "southpaw"


def test_unreliable_pose_frames_never_make_a_punch():
    poses, boxers = records(scripted(left=jab_angles))
    for f in range(30, 50):
        poses[f]["subject"]["reliable"] = False  # e.g. the boxer is on the floor
    feats = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)
    assert find_events(feats, 60, CFG, "orthodox", [])["boxers"]["subject"]["punches"] == []


def test_no_punch_and_no_guard_down_when_the_torso_is_horizontal():
    def lying(k):
        k = k.copy()
        for side in ("left", "right"):  # hips level with the shoulders, out to the side
            k[IDX[f"{side}_hip"]] = k[IDX[f"{side}_shoulder"]] + [-70, 0]
        return k

    poses, boxers = records([lying(k) for k in scripted(left=jab_angles, right=lambda f: DROPPED)])
    feats = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)
    assert feats[0]["subject"]["tilt_deg"] == 90.0
    assert feats[0]["subject"]["right"]["guard_down"] is None
    assert find_events(feats, 60, CFG, "orthodox", [])["boxers"]["subject"]["punches"] == []


def test_a_fast_extension_ending_below_the_hips_is_not_a_punch():
    low = (60.0, 0.0)  # straight arm pointing down-forward, wrist ends at y~261 (a reach for the legs)
    frames = scripted(left=lambda f: jab_angles(f, peak=low))
    for k in frames:  # crouched: hips up at y=220, so that wrist ends ~0.6 Body scales below them
        k[IDX["left_hip"], 1] = k[IDX["right_hip"], 1] = 220
    assert events_for(frames) == []
    assert len(events_for(scripted(left=lambda f: jab_angles(f, peak=low)))) == 1  # same arm, hips at 270: above


def test_a_body_shot_ending_a_little_below_the_hips_is_a_punch():
    low = (60.0, 0.0)
    frames = scripted(left=lambda f: jab_angles(f, peak=low))
    for k in frames:  # hips at y=240: wrist ends ~0.3 Body scales below them, like a jab to the body
        k[IDX["left_hip"], 1] = k[IDX["right_hip"], 1] = 240
    assert len(events_for(frames)) == 1
