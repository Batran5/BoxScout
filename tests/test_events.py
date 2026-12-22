"""Punch detection and Habits on scripted side-on skeletons with known answers, plus the evaluator."""

import dataclasses
import json
import math

import numpy as np
import pytest

from src.config import Config
from src.evaluate import Sequence, load_sequences, match, pooled, score, tune
from src.evaluate import main as evaluate_main
from src.events import detect_punches, find_events
from src.features import HANDS, build_features, hand_series
from src.keypoints import IDX
from src.label import Mark, save_labels

CFG = Config(punch_rule="extension")  # most scripted jabs are thrown out of range, to test the arm alone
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


def events_for(frames, fps=60, uncertain=(), stance="orthodox", cfg=CFG, opponent=None):
    poses, boxers = records(frames, uncertain, opponent)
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


def test_each_boxer_has_their_own_stance():
    """A southpaw Subject against an orthodox Opponent: the same left jab is rear for one, lead for the other."""
    poses, boxers = records(scripted(left=jab_angles))
    feats = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)
    swapped = [{**r, "subject": r["opponent"], "opponent": r["subject"]} for r in feats]  # the Opponent jabs
    rounds = [{"round": 1, "start_s": 0.0, "end_s": 999.0}]
    stances = {"subject": "southpaw", "opponent": "orthodox"}
    ev = find_events(feats, 60, CFG, stances, rounds)
    assert ev["boxers"]["subject"]["punches"][0]["role"] == "rear" and ev["stances"] == stances
    assert ev["stance"] == "southpaw"  # the Subject's, as before
    assert find_events(swapped, 60, CFG, stances, rounds)["boxers"]["opponent"]["punches"][0]["role"] == "lead"
    both = find_events(feats, 60, CFG, "orthodox", rounds)  # one Stance still means both boxers
    assert both["stances"] == {"subject": "orthodox", "opponent": "orthodox"}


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


def test_recall_over_all_labels_counts_the_ones_on_identity_uncertain_frames():
    """Leaving frames out can't make recall_all look better: their labels still count."""
    s = seq(scripted(left=jab_angles), [(37, "left")])
    s.uncertain_labels = [(120, "left"), (140, "right"), (160, "left")]
    s.excluded = 3
    r = score([s], CFG)["a"]
    assert (r["strict_recall"], r["strict_recall_all"]) == (1.0, 0.25)
    assert pooled({"a": r}, ["a"])["strict_recall_all"] == 0.25


def test_tune_picks_thresholds_on_one_boxer_and_reports_the_other():
    slowish = lambda f: jab_angles(f, out=14)  # noqa: E731  ~3.2 Body scales/s peak: missed at 4.0, found at 2.5
    a = seq(scripted(left=slowish), [(46, "left")], boxer="a")
    b = seq(scripted(left=jab_angles), [(37, "left")], boxer="b")
    strict = Config(punch_rule="extension", punch_min_speed=10.0)
    assert score([a], strict)["a"]["recall"] == 0.0
    best, scores = tune([a, b], "a", strict)
    assert best["punch_min_speed"] <= 3.0
    assert scores["a"]["strict_recall"] == 1.0 and scores["b"]["strict_recall"] == 1.0


def test_tune_on_a_group_of_boxers_pools_their_counts():
    slowish = lambda f: jab_angles(f, out=14)  # noqa: E731
    a = seq(scripted(left=slowish), [(46, "left")], boxer="a")
    b = seq(scripted(left=jab_angles), [(37, "left")], boxer="b")
    c = seq(scripted(left=jab_angles), [(37, "left")], boxer="c")
    best, scores = tune([a, b, c], ["a", "b"], Config(punch_rule="extension", punch_min_speed=10.0))
    assert best["punch_min_speed"] <= 3.0  # a's slow jab only counts if the group's pooled score includes it
    assert set(scores) == {"a", "b", "c"}
    group = pooled(scores, ["a", "b"])
    assert (group["labels"], group["hand_ok"], group["strict_recall"]) == (2, 2, 1.0)
    assert pooled(scores, ["c"])["strict_recall"] == 1.0


def test_tune_rejects_an_unknown_boxer_in_the_group():
    a = seq(scripted(left=jab_angles), [(37, "left")], boxer="a")
    with pytest.raises(ValueError, match="'zed'"):
        tune([a], ["a", "zed"], CFG)


def test_cli_evaluate_tunes_on_a_group_and_pools_the_held_out_boxers(tmp_path, capsys):
    poses, boxers = records(scripted(left=jab_angles))
    feats = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)
    for clip, (subj, opp) in {"c1": ("ann", "bo"), "c2": ("cy", "di")}.items():
        out = tmp_path / "outputs" / clip
        out.mkdir(parents=True)
        json.dump({"video": {"fps": 60}}, open(out / "00_meta.json", "w"))
        with open(out / "05_features.jsonl", "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in feats)
        save_labels(tmp_path / "labels" / f"{clip}.subject.csv", [Mark(37, "left")], 60.0, subj, "subject")
        save_labels(tmp_path / "labels" / f"{clip}.opponent.csv", [], 60.0, opp, "opponent")  # no Punches: name kept
    argv = [str(tmp_path / "c1.mp4"), str(tmp_path / "c2.mp4"), "--outputs", str(tmp_path / "outputs"),
            "--labels", str(tmp_path / "labels"), "--tune", "ann,di"]
    assert evaluate_main(argv) == 0
    text = capsys.readouterr().out
    assert "tuned on (pooled)" in text and "held out (pooled)" in text
    assert text.count("(tuned on)") == 2 and text.count("(held out)") == 2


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
    run_main(base + ["--stance", "southpaw", "--opponent-stance", "orthodox"])
    assert "[events] cached" not in capsys.readouterr().out
    assert art.read_json("06_events.json")["stances"] == {"subject": "southpaw", "opponent": "orthodox"}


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


# --------------------------------------------------------------------------- approach rule

APPROACH = dataclasses.replace(CFG, punch_rule="approach")
NEAR = skeleton(x0=420, direction=-1)  # Opponent at sparring range: nose (415, 180), torso centre (425, 235)


def test_approach_rule_finds_a_jab_at_the_opponents_head():
    ps = events_for(scripted(left=jab_angles), cfg=APPROACH, opponent=NEAR)
    assert len(ps) == 1
    p = ps[0]
    assert p["hand"] == "left" and 36 <= p["peak"] <= 40 and p["start"] == 30  # nearest at 40, by 0.001
    assert p["target_d"] == pytest.approx(49.2 / SCALE, abs=0.02)  # wrist (370, 200) to nose (415, 180)
    assert p["approach"] == pytest.approx((98.7 - 49.2) / SCALE, abs=0.03)  # from the guard (317.5, 195.3)
    assert p["return_drop"] is not None or p["return_drop"] is None  # Habits are still attached
    assert "opposite_drop" in p


def test_the_default_rule_is_approach():
    """ADR 0002: a jab in range is a Punch, the same jab at someone out of range is not."""
    assert len(events_for(scripted(left=jab_angles), cfg=Config(), opponent=NEAR)) == 1
    assert events_for(scripted(left=jab_angles), cfg=Config(), opponent=skeleton(x0=600, direction=-1)) == []


def test_approach_rule_counts_a_body_shot():
    down = (30.0, 0.0)  # straight arm angled down: wrist ends at (360.6, 235), level with the torso centre (64.4 px)
    cfg = dataclasses.replace(APPROACH, punch_max_target_d=1.0)  # this synthetic body shot ends 0.89 away
    ps = events_for(scripted(left=lambda f: jab_angles(f, peak=down)), cfg=cfg, opponent=NEAR)
    assert len(ps) == 1 and ps[0]["target_d"] == pytest.approx(62.5 / SCALE, abs=0.02)  # the arc passes nearer


def test_a_straight_arm_raised_past_the_target_is_reach_but_not_approach():
    """Like a parry upwards: the arm straightens (reach 1.0, elbow 180) but the glove gets no nearer the Opponent."""
    up = (-60.0, 0.0)
    frames = scripted(left=lambda f: jab_angles(f, peak=up))
    assert len(events_for(frames, opponent=NEAR)) == 1  # the extension rule takes it
    assert events_for(frames, cfg=APPROACH, opponent=NEAR) == []


def test_approach_rule_needs_the_glove_to_end_near_the_target():
    far = skeleton(x0=600, direction=-1)  # wrist ends 3.2 Body scales from the nose
    assert events_for(scripted(left=jab_angles), cfg=APPROACH, opponent=far) == []
    loose = dataclasses.replace(APPROACH, punch_max_target_d=99.0)
    assert len(events_for(scripted(left=jab_angles), cfg=loose, opponent=far)) == 1


def test_approach_rule_elbow_check_is_optional():
    bent = (0.0, 60.0)  # elbow at 120 degrees at the peak, glove still closes on the head
    frames = scripted(left=lambda f: jab_angles(f, peak=bent))
    cfg = dataclasses.replace(APPROACH, punch_max_target_d=99.0)  # only the elbow check is under test here
    assert len(events_for(frames, cfg=dataclasses.replace(cfg, punch_approach_min_elbow_deg=0.0), opponent=NEAR)) == 1
    assert events_for(frames, cfg=dataclasses.replace(cfg, punch_approach_min_elbow_deg=150.0), opponent=NEAR) == []


def test_approach_rule_makes_no_punch_without_the_opponents_pose():
    hidden = np.full((17, 2), np.nan)
    assert events_for(scripted(left=jab_angles), cfg=APPROACH, opponent=hidden) == []


def test_target_distance_feature():
    poses, boxers = records([skeleton()], opponent=NEAR)
    row = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)[0]["subject"]
    assert row["left"]["target_d"] == pytest.approx(98.7 / SCALE, abs=0.02)
    poses, boxers = records([skeleton()], opponent=np.full((17, 2), np.nan))
    assert build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)[0]["subject"]["left"]["target_d"] is None


def test_cli_evaluate_tunes_the_approach_rule(tmp_path, capsys):
    poses, boxers = records(scripted(left=jab_angles), opponent=NEAR)
    feats = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)
    out = tmp_path / "outputs" / "c"
    out.mkdir(parents=True)
    json.dump({"video": {"fps": 60}}, open(out / "00_meta.json", "w"))
    with open(out / "05_features.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in feats)
    save_labels(tmp_path / "labels" / "c.subject.csv", [Mark(37, "left")], 60.0, "boxer_a", "subject")
    argv = [str(tmp_path / "c.mp4"), "--outputs", str(tmp_path / "outputs"), "--labels", str(tmp_path / "labels"),
            "--rule", "approach", "--tune", "boxer_a"]
    assert evaluate_main(argv) == 0
    text = capsys.readouterr().out
    assert "punch_min_approach" in text and "punch_min_peak_ext" not in text


# --------------------------------------------------------------------------- extension, filtered by Approach

FILTERED = dataclasses.replace(CFG, punch_rule="extension_approach",  # both checks on, to test each
                               punch_filter_min_approach=0.1, punch_filter_max_target_d=1.0)


def test_filtered_rule_keeps_a_jab_that_closes_on_the_opponent():
    ps = events_for(scripted(left=jab_angles), cfg=FILTERED, opponent=NEAR)
    assert len(ps) == 1
    assert ps[0]["approach"] == pytest.approx((98.7 - 49.2) / SCALE, abs=0.03)
    assert ps[0]["target_d"] == pytest.approx(49.2 / SCALE, abs=0.02)
    assert "rise" in ps[0]  # it is still the extension rule's Punch


def test_filtered_rule_drops_a_straight_arm_raised_past_the_target():
    frames = scripted(left=lambda f: jab_angles(f, peak=(-60.0, 0.0)))
    assert len(events_for(frames, opponent=NEAR)) == 1
    assert events_for(frames, cfg=FILTERED, opponent=NEAR) == []


def test_filtered_rule_keeps_a_punch_when_the_opponents_pose_is_missing():
    """No Opponent pose: Approach is unknown, so the filter has no evidence against the Punch."""
    hidden = np.full((17, 2), np.nan)
    ps = events_for(scripted(left=jab_angles), cfg=FILTERED, opponent=hidden)
    assert len(ps) == 1 and ps[0]["approach"] is None and ps[0]["target_d"] is None


def test_cli_evaluate_tunes_the_filtered_rule(tmp_path, capsys):
    poses, boxers = records(scripted(left=jab_angles), opponent=NEAR)
    feats = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, CFG)
    out = tmp_path / "outputs" / "c"
    out.mkdir(parents=True)
    json.dump({"video": {"fps": 60}}, open(out / "00_meta.json", "w"))
    with open(out / "05_features.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in feats)
    save_labels(tmp_path / "labels" / "c.subject.csv", [Mark(37, "left")], 60.0, "boxer_a", "subject")
    argv = [str(tmp_path / "c.mp4"), "--outputs", str(tmp_path / "outputs"), "--labels", str(tmp_path / "labels"),
            "--rule", "extension_approach", "--tune", "boxer_a"]
    assert evaluate_main(argv) == 0
    text = capsys.readouterr().out
    assert "punch_min_peak_ext" in text and "punch_filter_min_approach" in text


# --------------------------------------------------------------------------- hidden hands: shoulder turn

def turning(f, start=30, out=8, back=10, advance=45.0):
    """Seen from behind, facing right: the left shoulder swings past the right one and back."""
    u = (f - start) / out if f <= start + out else 1 - (f - start - out) / back
    k = skeleton()
    k[IDX["left_shoulder"]] = [275 + advance * min(max(u, 0), 1), 200]
    k[IDX["right_shoulder"]] = [315, 200]
    k[IDX["left_elbow"]] = k[IDX["left_wrist"]] = [np.nan, np.nan]
    return k


def hidden_events(frames, hidden, cfg=Config()):
    poses, boxers = records(frames, opponent=NEAR)
    for f in hidden:
        poses[f]["subject"]["hidden"] = ["left"]
    feats = build_features(poses, boxers, {"subject": SCALE, "opponent": SCALE}, cfg)
    rounds = [{"round": 1, "start_s": 0.0, "end_s": len(frames) / 60}]
    return find_events(feats, 60, cfg, "orthodox", rounds)["boxers"]["subject"]["punches"]


def test_a_shoulder_turn_with_a_hidden_hand_is_a_punch():
    ps = hidden_events([turning(f) for f in range(120)], range(120))
    assert [(p["hand"], p["by"], p["peak"]) for p in ps] == [("left", "shoulder", 38)]
    assert ps[0]["turn"] == pytest.approx(45 / SCALE, abs=0.02) and ps[0]["approach"] is None
    assert ps[0]["return_drop"] is None  # nobody can see where that hand went


def test_the_hand_only_has_to_be_hidden_at_some_point_of_the_turn():
    assert len(hidden_events([turning(f) for f in range(120)], range(28, 34))) == 1


def test_a_shoulder_turn_of_a_hand_in_view_is_not_a_punch():
    assert hidden_events([turning(f) for f in range(120)], []) == []


def test_a_small_or_one_way_shoulder_turn_is_not_a_punch():
    assert hidden_events([turning(f, advance=20) for f in range(120)], range(120)) == []
    assert hidden_events([turning(min(f, 38)) for f in range(120)], range(120)) == []  # turned and stayed


def test_glove_and_shoulder_never_count_the_same_punch_twice():
    frames = scripted(left=jab_angles)
    for f, k in enumerate(frames):
        k[IDX["left_shoulder"]] = turning(f)[IDX["left_shoulder"]]
    ps = hidden_events(frames, range(30, 33))
    assert [p["by"] for p in ps] == ["glove"]
