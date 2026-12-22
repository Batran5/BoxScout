"""Stats, the Flag gate and Evidence clips (M5)."""

import dataclasses

import cv2
import numpy as np
import pytest

from src.config import Config
from src.report import build_stats, pick_evidence, write_evidence
from src.stats import (BLOCKED, FLAGGED, NO_EVIDENCE, NO_VISIBILITY, NOT_ABOVE_USUAL, NOT_FLAGGED,
                       block_bootstrap_mean, flag_status, habit_rate, rise_over_usual, wilson)
from src.usual import usual_rates

CFG = Config()
FPS = 30.0


# --- Wilson ---

@pytest.mark.parametrize("k,n,lo,hi", [
    (5, 10, 0.2366, 0.7634),   # reference values (z = 1.96)
    (0, 10, 0.0, 0.2775),
    (10, 10, 0.7225, 1.0),
    (30, 30, 0.8865, 1.0),
    (15, 30, 0.3315, 0.6685),
])
def test_wilson_matches_reference_values(k, n, lo, hi):
    a, b = wilson(k, n)
    assert a == pytest.approx(lo, abs=1e-4) and b == pytest.approx(hi, abs=1e-4)


def test_wilson_of_nothing_is_none():
    assert wilson(0, 0) is None
    assert habit_rate([None, None]) == {"n": 0, "yes": 0, "no": 0, "unknown": 2, "rate": None, "ci95": None}


def test_habit_rate_ignores_unknowns():
    r = habit_rate([True, True, False, None])
    assert (r["n"], r["yes"], r["no"], r["unknown"], r["rate"]) == (3, 2, 1, 1, 0.667)


# --- the Flag gate, at its edges ---

def _rate(k, n):
    return habit_rate([True] * k + [False] * (n - k))


def flag(rate, coverage, warnings, cfg, usual=0.1, known=None):
    """flag_status with a Usual rate well below the Habit's, unless the test says otherwise."""
    known = rate["n"] if known is None else known
    values = [True] * rate["yes"] + [False] * rate["no"]
    u = [usual] * known + [None] * (rate["n"] - known)
    return flag_status(rate, rise_over_usual(values, u, [10.0 * i for i in range(len(u))], cfg), coverage, warnings, cfg)


def test_flag_needs_thirty_punches():
    assert flag(_rate(29, 29), 0.9, [], CFG)[0] == NO_EVIDENCE
    assert flag(_rate(30, 30), 0.9, [], CFG)[0] == FLAGGED


def test_flag_needs_sixty_percent_coverage():
    assert flag(_rate(30, 30), 0.59, [], CFG)[0] == NO_VISIBILITY
    assert flag(_rate(30, 30), 0.60, [], CFG)[0] == FLAGGED
    assert flag(_rate(30, 30), None, [], CFG)[0] == NO_VISIBILITY


def test_flag_needs_wilson_lower_bound_of_half():
    # the smallest k out of 40 whose lower bound reaches 0.5, and the one below it
    k = next(k for k in range(41) if wilson(k, 40)[0] >= 0.5)
    assert flag(_rate(k - 1, 40), 0.9, [], CFG)[0] == NOT_FLAGGED
    assert flag(_rate(k, 40), 0.9, [], CFG)[0] == FLAGGED


def test_protocol_warning_blocks_a_flag_but_says_so():
    status, reason = flag(_rate(30, 30), 0.9, ["fps<50"], CFG)
    assert status == BLOCKED and "fps<50" in reason


def test_a_habit_no_more_common_than_usual_is_not_flagged():
    # hand down on every Punch, but always down anyway
    status, reason = flag(_rate(40, 40), 0.9, [], CFG, usual=1.0)
    assert status == NOT_ABOVE_USUAL and "100%" in reason
    # 80% on Punches, 75% usually: the rise is too small for 40 Punches to show
    assert flag(_rate(32, 40), 0.9, [], CFG, usual=0.75)[0] == NOT_ABOVE_USUAL
    assert flag(_rate(32, 40), 0.9, [], CFG, usual=0.3)[0] == FLAGGED


def test_flag_needs_thirty_punches_with_a_usual_rate():
    assert flag(_rate(40, 40), 0.9, [], CFG, known=29)[0] == NO_EVIDENCE
    assert flag(_rate(40, 40), 0.9, [], CFG, known=30)[0] == FLAGGED


def test_visibility_is_checked_before_evidence():
    assert flag(_rate(3, 3), 0.1, [], CFG)[0] == NO_VISIBILITY


# --- Usual rate ---

def test_rise_uses_only_punches_with_both_answers():
    r = rise_over_usual([True, False, None, True], [0.5, 0.5, 0.5, None], [0, 20, 40, 60], CFG)
    assert (r["n"], r["punch_rate"], r["rate"], r["rise"]) == (2, 0.5, 0.5, 0.0)
    assert rise_over_usual([True, None], [None, 0.5], [0, 20], CFG)["rise"] is None


def test_punches_close_in_time_count_as_one_block():
    # the same answers, bunched into two moments or spread out: bunched is weaker evidence
    v, u = [True] * 20 + [False] * 20, [0.2] * 40
    bunched = rise_over_usual(v, u, [0.0] * 20 + [100.0] * 20, CFG)
    spread = rise_over_usual(v, u, [20.0 * i for i in range(40)], CFG)
    width = lambda r: r["ci95"][1] - r["ci95"][0]  # noqa: E731
    assert bunched["rise"] == spread["rise"] and width(bunched) > width(spread)


def _series(down):
    n = len(down)
    return {h: {"guard_down": np.array(down, float), "lead": np.zeros(n), "hidden": np.zeros(n), "tilt": np.zeros(n)}
            for h in ("left", "right")}


ONE_ROUND = [{"round": 1, "start_s": 0.0, "end_s": 40.0}]


def test_usual_rate_ignores_moments_near_a_punch():
    down = np.zeros(1200)
    down[590:625] = 1  # the hand drops only around the Punch
    u = usual_rates([_punch(600)], _series(down), ONE_ROUND, FPS, CFG)
    assert u == {"return_drop": [0.0], "opposite_drop": [0.0]}


def test_usual_rate_skips_shoulder_turns_that_may_be_missed_punches():
    down, lead = np.zeros(1200), np.zeros(1200)
    for c in range(100, 1200, 200):  # shoulder swings out and back, and the hand drops with it
        lead[c - 6:c + 7] = 0.8 * (1 - np.abs(np.arange(-6, 7)) / 7)
        down[c - 10:c + 20] = 1
    s = _series(down)
    assert usual_rates([_punch(600)], s, ONE_ROUND, FPS, CFG)["return_drop"][0] > 0.05
    s["right"]["lead"] = lead  # either hand's shoulder counts
    assert usual_rates([_punch(600)], s, ONE_ROUND, FPS, CFG)["return_drop"] == [0.0]


def test_usual_rate_of_a_hand_that_is_always_low_is_one():
    u = usual_rates([_punch(600)], _series(np.ones(1200)), ONE_ROUND, FPS, CFG)
    assert u == {"return_drop": [1.0], "opposite_drop": [1.0]}


def test_usual_rate_never_looks_outside_the_punchs_round():
    down = np.zeros(1200)
    down[700:] = 1  # resting between rounds with the hands low
    rounds = [{"round": 1, "start_s": 0.0, "end_s": 700 / FPS}]
    assert usual_rates([_punch(600)], _series(down), rounds, FPS, CFG)["return_drop"] == [0.0]


def test_usual_rate_is_unknown_with_too_few_quiet_moments():
    assert usual_rates([_punch(600)], _series(np.full(1200, np.nan)), ONE_ROUND, FPS, CFG)["return_drop"] == [None]
    punches = [_punch(f) for f in range(20, 1200, 35)]  # never 1 s away from a Punch
    assert set(usual_rates(punches, _series(np.zeros(1200)), ONE_ROUND, FPS, CFG)["return_drop"]) == {None}
    outside = {**_punch(600), "round": None}
    assert usual_rates([outside], _series(np.zeros(1200)), ONE_ROUND, FPS, CFG)["return_drop"] == [None]


# --- block bootstrap ---

def test_bootstrap_of_a_constant_series_has_a_zero_width_interval():
    r = block_bootstrap_mean(np.full(90, 0.4), block=30, n_boot=200)
    assert r == {"mean": 0.4, "ci95": [0.4, 0.4], "frames_observed": 90}


def test_bootstrap_ignores_unobserved_frames_and_is_repeatable():
    x = np.r_[np.full(30, np.nan), np.linspace(0, 1, 60)]
    a, b = (block_bootstrap_mean(x, block=30, n_boot=300) for _ in range(2))
    assert a == b and a["frames_observed"] == 60 and a["ci95"][0] <= a["mean"] <= a["ci95"][1]
    assert block_bootstrap_mean(np.full(10, np.nan), block=5, n_boot=10) is None


# --- report + Evidence clips ---

def test_evidence_is_spread_over_the_clip():
    picked = pick_evidence(list(range(25)), 10)
    assert len(picked) == 10 and picked[0] == 0 and picked[-1] == 24
    assert pick_evidence([1, 2], 10) == [1, 2]


GAP = 75  # frames between scripted Punches: leaves quiet moments to measure the Usual rate


def _punch(f, hand="left", rd=True, od=False):
    return {"hand": hand, "role": "lead" if hand == "left" else "rear", "start": f - 3, "peak": f, "end": f + 4,
            "peak_s": round(f / FPS, 3), "round": 1, "return_drop": rd, "opposite_drop": od}


def _inputs(n_frames=2500, punches=None, warnings=(), cov=0.9):
    meta = {"video": {"fps": FPS}, "rounds": [{"round": 1, "start_s": 0.0, "end_s": n_frames / FPS}],
            "protocol_warnings": list(warnings)}
    punches = punches if punches is not None else [_punch(40 + GAP * i) for i in range(32)]
    events = {"stance": "orthodox", "boxers": {"subject": {"punches": punches}, "opponent": {"punches": []}}}
    arm = {"ext": 0.5, "elbow_deg": 90.0, "guard_down": False, "guard_h": -0.2, "dx": 0.1, "above_hips": 1.0}
    row = {"reliable": True, "facing": 1, "tilt_deg": 5.0, "left": dict(arm), "right": dict(arm)}
    features = [{"frame": f, "uncertain": False, "distance": 2.0, "subject": row, "opponent": row}
                for f in range(n_frames)]
    cover = {h: {"of_frames": cov} for h in ("left", "right")}
    pose_summary = {"coverage": {i: {"pooled": cover} for i in ("subject", "opponent")}}
    return meta, events, features, pose_summary


def test_build_stats_flags_a_habit_on_most_punches():
    meta, events, features, ps = _inputs()
    s = build_stats(meta, events, features, ps, CFG)
    rd = s["boxers"]["subject"]["habits"]["return_drop"]["left"]
    assert rd["status"] == FLAGGED and rd["pooled"]["n"] == 32 and rd["role"] == "lead"
    assert s["boxers"]["subject"]["habits"]["opposite_drop"]["left"]["status"] == NOT_FLAGGED
    assert s["boxers"]["subject"]["habits"]["return_drop"]["right"]["status"] == NO_EVIDENCE
    assert [(f["habit"], f["hand"]) for f in s["flags"]] == [("return_drop", "left")]
    assert "status" not in s["boxers"]["opponent"]["habits"]["return_drop"]["left"]  # descriptive only
    assert s["boxers"]["subject"]["guard_height"]["left"]["pooled"]["mean"] == -0.2
    assert s["distance"]["pooled"]["median"] == 2.0


def test_build_stats_does_not_flag_a_hand_that_is_always_low():
    meta, events, features, ps = _inputs()
    for f in features:
        f["subject"]["left"]["guard_down"] = True
    s = build_stats(meta, events, features, ps, CFG)
    rd = s["boxers"]["subject"]["habits"]["return_drop"]["left"]
    assert rd["status"] == NOT_ABOVE_USUAL and s["flags"] == []
    assert (rd["usual"]["rate"], rd["usual"]["rise"], rd["usual"]["n"]) == (1.0, 0.0, 32)


def test_build_stats_blocks_flags_on_broken_protocol():
    meta, events, features, ps = _inputs(warnings=["fps<50"])
    s = build_stats(meta, events, features, ps, CFG)
    assert s["flags"] == []
    assert s["boxers"]["subject"]["habits"]["return_drop"]["left"]["status"] == BLOCKED


def test_opposite_drop_needs_both_hands_visible():
    punches = [_punch(40 + GAP * i, rd=False, od=True) for i in range(32)]
    meta, events, features, ps = _inputs(punches=punches)
    ps["coverage"]["subject"]["pooled"]["right"]["of_frames"] = 0.5
    s = build_stats(meta, events, features, ps, CFG)
    assert s["boxers"]["subject"]["habits"]["opposite_drop"]["left"]["status"] == NO_VISIBILITY


def _video(path, n, size=(64, 48)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    for f in range(n):
        w.write(np.full((size[1], size[0], 3), f % 256, np.uint8))
    w.release()


def _frame_count(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def test_evidence_clips_are_cut_for_each_flag(tmp_path):
    meta, events, features, ps = _inputs()
    overlay = tmp_path / "06_events.mp4"
    _video(overlay, len(features))
    s = build_stats(meta, events, features, ps, CFG)
    out = tmp_path / "evidence"
    (out / "stale").mkdir(parents=True)
    cfg = dataclasses.replace(CFG, evidence_max=3)
    assert write_evidence(s, events, overlay, out, FPS, len(features), cfg) == 3
    assert not (out / "stale").exists()
    ev = s["flags"][0]["evidence"]
    assert [e["peak_s"] for e in ev] == [round(f / FPS, 3) for f in (40, 40 + GAP * 16, 40 + GAP * 31)]  # linspace pick 15.5 rounds to 16
    pad = round(cfg.evidence_pad_s * FPS)
    first = out / "return_drop_left" / "01.mp4"
    assert _frame_count(first) == (44 + pad) - max(0, 37 - pad) + 1  # clamped at the clip start
    last = events["boxers"]["subject"]["punches"][-1]
    assert _frame_count(out / "return_drop_left" / "03.mp4") == min(len(features) - 1, last["end"] + pad) - (last["start"] - pad) + 1
