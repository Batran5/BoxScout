"""Punch detection from per-frame arm features, then the Habits for each Punch.

A Punch (by one hand) is an extension peak that:
  - reaches at least punch_min_peak_ext Body scales from the shoulder, rising at least punch_min_rise
  - got there fast: peak outward speed >= punch_min_speed Body scales/s, within punch_max_out_s
  - has a nearly straight elbow at the peak (>= punch_min_elbow_deg)
  - comes back: loses punch_return_frac of the rise within punch_max_return_s
  - points towards the Opponent (when the Opponent's side is known)
  - is thrown upright: torso within event_max_tilt_deg of vertical at the peak, and the wrist ends no
    lower than punch_min_above_hips Body scales below the boxer's own hips (body shots count; a hand on
    the floor, or reaching for the legs, does not)
Frames with no pose or identity-uncertain frames break a Punch: no event is guessed across them.
Hooks and uppercuts mostly fail the straight-elbow test: expected under-count in v0.

That is the "extension" rule (cfg.punch_rule). The "approach" rule (detect_punches_approach) asks the
same question of the glove's distance to the Opponent instead of the arm's length: the glove closes on
their head or torso by at least punch_min_approach Body scales, fast enough, ending within
punch_max_target_d of it, and moves off again. A 2D arm pointed at a moving camera looks short, and a
parry straightens the arm without nearing the Opponent; Approach is meant to be robust to both.
When a hand is hidden behind the boxer's own body, its glove can't be followed. Then the shoulder decides
(shoulder_turns): the punching shoulder swings ahead of the other one, towards the Opponent, and back.
Those Punches have by = "shoulder" and no approach; the rest have by = "glove".
The "extension_approach" rule keeps the extension rule's Punches and drops those whose glove does not
close on the Opponent (Approach below punch_filter_min_approach, or ending further than
punch_filter_max_target_d). Without the Opponent's pose Approach is unknown and the Punch is kept.
"""

import dataclasses
from pathlib import Path

import numpy as np

from src import punch_model
from src.guards import low_hands
from src.features import HANDS, IDENTS, hand_series, opposite_drop, return_drop


def _speed(E: np.ndarray, t: int, fps: float) -> float:
    """Outward speed at frame t from neighbouring frames (central difference when possible)."""
    n = len(E)
    if 0 < t < n - 1 and not np.isnan(E[t - 1]) and not np.isnan(E[t + 1]):
        return (E[t + 1] - E[t - 1]) * fps / 2
    if t < n - 1 and not np.isnan(E[t]) and not np.isnan(E[t + 1]):
        return (E[t + 1] - E[t]) * fps
    return float("nan")


def detect_punches(s: dict[str, np.ndarray], fps: float, cfg) -> list[dict]:
    """One hand's series (from features.hand_series) -> Punches [{start, peak, end, reach, rise, speed, elbow_deg}]."""
    E, elbow, dx, facing, tilt = s["ext"], s["elbow_deg"], s["dx"], s["facing"], s["tilt"]
    n = len(E)
    max_out, max_ret = max(1, round(cfg.punch_max_out_s * fps)), max(1, round(cfg.punch_max_return_s * fps))
    cands = []
    for p in range(1, n - 1):
        if np.isnan(E[p]) or np.isnan(E[p - 1]) or np.isnan(E[p + 1]):
            continue
        if not (E[p] >= E[p - 1] and E[p] > E[p + 1]) or E[p] < cfg.punch_min_peak_ext:
            continue
        if np.isnan(tilt[p]) or tilt[p] > cfg.event_max_tilt_deg:
            continue
        if not np.isnan(s["above_hips"][p]) and s["above_hips"][p] < cfg.punch_min_above_hips:
            continue
        # outward phase: walk back while the arm was getting shorter (small noise tolerated)
        t = p
        while t - 1 >= max(p - max_out, 0) and not np.isnan(E[t - 1]) and E[t - 1] <= E[t] + 0.02:
            t -= 1
        start = t + int(np.nanargmin(E[t:p + 1]))
        rise = E[p] - E[start]
        if start == p or rise < cfg.punch_min_rise:
            continue
        speed = np.nanmax([_speed(E, u, fps) for u in range(start, p)] + [float("nan")])
        if np.isnan(speed) or speed < cfg.punch_min_speed:
            continue
        el = elbow[max(p - 1, 0):p + 2]
        if np.all(np.isnan(el)) or np.nanmax(el) < cfg.punch_min_elbow_deg:
            continue
        # return: first frame the arm has lost return_frac of the rise; a gap in the pose stops the search
        end = None
        for u in range(p + 1, min(p + max_ret, n - 1) + 1):
            if np.isnan(E[u]):
                break
            if E[u] <= E[p] - cfg.punch_return_frac * rise:
                end = u
                break
        if end is None:
            continue
        if not np.isnan(facing[p]) and not np.isnan(dx[p]) and dx[p] * facing[p] <= 0:
            continue  # arm went away from the Opponent
        cands.append({"start": int(start), "peak": int(p), "end": int(end), "reach": round(float(E[p]), 3),
                      "rise": round(float(rise), 3), "speed": round(float(speed), 2),
                      "elbow_deg": round(float(np.nanmax(el)), 1)})
    return _one_per_movement(cands, "rise", fps, cfg)


def _one_per_movement(cands: list[dict], size: str, fps: float, cfg) -> list[dict]:
    """Overlapping or too-close candidates are one movement: keep the one with the bigger `size`."""
    kept: list[dict] = []
    refr = cfg.punch_refractory_s * fps
    for c in cands:
        if kept and (c["start"] < kept[-1]["end"] or c["peak"] - kept[-1]["peak"] < refr):
            if c[size] > kept[-1][size]:
                kept[-1] = c
            continue
        kept.append(c)
    return kept


def detect_punches_approach(s: dict[str, np.ndarray], fps: float, cfg) -> list[dict]:
    """One hand's series -> Punches by Approach [{start, peak, end, approach, target_d, speed, elbow_deg, reach}].
    The peak is the frame the glove is nearest the Opponent; gaps (no pose of either boxer) break a Punch."""
    D, E, elbow, tilt = s["target_d"], s["ext"], s["elbow_deg"], s["tilt"]
    n = len(D)
    max_out, max_ret = max(1, round(cfg.punch_max_out_s * fps)), max(1, round(cfg.punch_max_return_s * fps))
    cands = []
    for p in range(1, n - 1):
        if np.isnan(D[p]) or np.isnan(D[p - 1]) or np.isnan(D[p + 1]):
            continue
        if not (D[p] < D[p - 1] and D[p] <= D[p + 1]) or D[p] > cfg.punch_max_target_d:  # first frame of a plateau
            continue
        if np.isnan(tilt[p]) or tilt[p] > cfg.event_max_tilt_deg:
            continue
        if not np.isnan(s["above_hips"][p]) and s["above_hips"][p] < cfg.punch_min_above_hips:
            continue
        # closing phase: walk back while the glove was further away (small noise tolerated)
        t = p
        while t - 1 >= max(p - max_out, 0) and not np.isnan(D[t - 1]) and D[t - 1] >= D[t] - 0.02:
            t -= 1
        start = p - int(np.nanargmax(D[t:p + 1][::-1]))  # the last frame at the furthest point
        approach = D[start] - D[p]
        if start == p or approach < cfg.punch_min_approach:
            continue
        speed = np.nanmax([-_speed(D, u, fps) for u in range(start, p)] + [float("nan")])
        if np.isnan(speed) or speed < cfg.punch_min_approach_speed:
            continue
        el = elbow[max(p - 1, 0):p + 2]
        el_max = float("nan") if np.all(np.isnan(el)) else float(np.nanmax(el))
        if cfg.punch_approach_min_elbow_deg > 0 and (np.isnan(el_max) or el_max < cfg.punch_approach_min_elbow_deg):
            continue
        end = None
        for u in range(p + 1, min(p + max_ret, n - 1) + 1):
            if np.isnan(D[u]):
                break
            if D[u] >= D[p] + cfg.punch_return_frac * approach:
                end = u
                break
        if end is None:
            continue
        cands.append({"start": int(start), "peak": int(p), "end": int(end),
                      "approach": round(float(approach), 3), "target_d": round(float(D[p]), 3),
                      "speed": round(float(speed), 2),
                      "elbow_deg": None if np.isnan(el_max) else round(el_max, 1),
                      "reach": None if np.isnan(E[p]) else round(float(E[p]), 3)})
    return _one_per_movement(cands, "approach", fps, cfg)


def shoulder_turns(s: dict[str, np.ndarray], fps: float, min_turn: float, cfg) -> list[dict]:
    """One hand's series -> [{start, peak, end, turn}]: this shoulder gets at least min_turn Body scales further
    ahead of the other one, towards the Opponent, and swings back. It needs no wrist, so it also works
    for a hidden hand, but it is weaker evidence of a Punch than the glove."""
    L, tilt = s["lead"], s["tilt"]
    n = len(L)
    max_out, max_ret = max(1, round(cfg.punch_max_out_s * fps)), max(1, round(cfg.punch_max_return_s * fps))
    cands = []
    for p in range(1, n - 1):
        if np.isnan(L[p - 1:p + 2]).any() or not (L[p] > L[p - 1] and L[p] >= L[p + 1]):
            continue
        if np.isnan(tilt[p]) or tilt[p] > cfg.event_max_tilt_deg:
            continue
        t = p
        while t - 1 >= max(p - max_out, 0) and not np.isnan(L[t - 1]) and L[t - 1] <= L[t] + 0.02:
            t -= 1
        start = t + int(np.argmin(L[t:p + 1]))
        turn = L[p] - L[start]
        if turn < min_turn:
            continue
        for u in range(p + 1, min(p + max_ret, n - 1) + 1):
            if np.isnan(L[u]):
                break
            if L[u] <= L[p] - cfg.punch_return_frac * turn:
                cands.append({"start": int(start), "peak": int(p), "end": int(u), "turn": round(float(turn), 3)})
                break
    return _one_per_movement(cands, "turn", fps, cfg)


def _with_hidden_hand(punches: list[dict], s: dict[str, np.ndarray], fps: float, cfg) -> list[dict]:
    """Add the shoulder turns during which this hand was hidden at some point."""
    out = [{**p, "by": "glove", "turn": None} for p in punches]
    if cfg.punch_hidden_min_turn <= 0 or not np.nansum(s["hidden"]):
        return out
    gap = cfg.punch_hidden_gap_s * fps
    for q in shoulder_turns(s, fps, cfg.punch_hidden_min_turn, cfg):
        if np.nansum(s["hidden"][q["start"]:q["end"] + 1]) and all(abs(q["peak"] - p["peak"]) > gap for p in punches):
            out.append({**q, "by": "shoulder", "approach": None, "target_d": None, "speed": None,
                        "elbow_deg": None, "reach": None})
    return sorted(out, key=lambda p: p["peak"])


def filter_by_approach(punches: list[dict], s: dict[str, np.ndarray], cfg) -> list[dict]:
    """Attach Approach (furthest glove-target distance from start to peak, minus the nearest within
    2 frames of the peak) and target_d to extension Punches; drop those that don't close on the Opponent."""
    D = s["target_d"]
    kept = []
    for p in punches:
        out, near = D[p["start"]:p["peak"] + 1], D[max(p["peak"] - 2, 0):p["peak"] + 3]
        if np.all(np.isnan(out)) or np.all(np.isnan(near)):
            kept.append({**p, "approach": None, "target_d": None})  # unknown: no evidence against it
            continue
        d = float(np.nanmin(near))
        approach = float(np.nanmax(out)) - d
        if approach < cfg.punch_filter_min_approach or d > cfg.punch_filter_max_target_d:
            continue
        kept.append({**p, "approach": round(approach, 3), "target_d": round(d, 3)})
    return kept


def punches_for(s: dict[str, np.ndarray], fps: float, cfg) -> list[dict]:
    """The configured Punch rule for one hand's series."""
    if cfg.punch_rule == "approach":
        return _with_hidden_hand(detect_punches_approach(s, fps, cfg), s, fps, cfg)
    if cfg.punch_rule == "extension":
        return detect_punches(s, fps, cfg)
    if cfg.punch_rule == "extension_approach":
        return filter_by_approach(detect_punches(s, fps, cfg), s, cfg)
    raise ValueError(f"unknown punch_rule {cfg.punch_rule!r} (extension, approach, extension_approach or model)")


def model_windows(features: list[dict], series: dict[str, dict[str, dict]], ident: str, fps: float, cfg):
    """What the trained model reads for one boxer: (windows per hand, the approach rule's Punches per hand)."""
    rule_cfg = dataclasses.replace(cfg, punch_rule="approach")
    rule = {h: punches_for(series[ident][h], fps, rule_cfg) for h in HANDS}
    return punch_model.windows(features, series, ident, rule, fps), rule


def detect_all(features: list[dict], series: dict[str, dict[str, dict]], ident: str, fps: float, cfg,
               model=None) -> dict[str, list[dict]]:
    """One boxer's Punches per hand with the configured rule. The trained model needs both boxers and both hands."""
    if cfg.punch_rule != "model":
        return {h: punches_for(series[ident][h], fps, cfg) for h in HANDS}
    w, rule = model_windows(features, series, ident, fps, cfg)
    scores = {h: model.scores(w[h], fps) for h in HANDS}
    return punch_model.to_punches(punch_model.peaks(scores, model.cutoff, fps), scores, rule, fps)


def lead_hand(stance: str | None) -> str | None:
    return {"orthodox": "left", "southpaw": "right"}.get(stance or "")


def _round_of(t: float, rounds: list[dict]) -> int | None:
    for r in rounds:
        if r["start_s"] <= t < r["end_s"]:
            return r["round"]
    return None


def find_events(features: list[dict], fps: float, cfg, stance: str | dict | None, rounds: list[dict],
                guards: dict | None = None) -> dict:
    """05_features records -> the 06_events.json body: Punches with Habits for both boxers, plus counts.
    `stance` is one Stance for both boxers, or {"subject": .., "opponent": ..}; `guards` is the same dict of Guard
    styles (src/guards.py). A Habit is None for a hand that is low by style: it isn't checked."""
    stances = dict(stance) if isinstance(stance, dict) else {i: stance for i in IDENTS}
    out = {"stance": stances["subject"], "stances": stances, "guards": {i: (guards or {}).get(i) for i in IDENTS},
           "fps": fps, "boxers": {}}
    model = punch_model.load(Path(cfg.model_path)) if cfg.punch_rule == "model" else None
    both = {i: {h: hand_series(features, i, h) for h in HANDS} for i in IDENTS}
    for ident in IDENTS:
        lead = lead_hand(stances[ident])
        low = low_hands(out["guards"][ident], lead)
        series = both[ident]
        found = detect_all(features, both, ident, fps, cfg, model)
        punches = []
        for hand in HANDS:
            other = "right" if hand == "left" else "left"
            for p in found[hand]:
                t = p["peak"] / fps
                d = features[p["peak"]].get("distance")
                punches.append({
                    "hand": hand, "role": None if lead is None else ("lead" if hand == lead else "rear"),
                    "peak_s": round(t, 3), "round": _round_of(t, rounds), **p, "distance": d,
                    "return_drop": None if hand in low else return_drop(series[hand]["guard_down"], p, fps, cfg),
                    "opposite_drop": None if other in low else opposite_drop(series[other]["guard_down"], p, fps, cfg),
                })
        punches.sort(key=lambda e: e["peak"])
        out["boxers"][ident] = {"punches": punches, "low_by_style": list(low),
                                "counts": count(punches, rounds)}
    return out


def count(punches: list[dict], rounds: list[dict]) -> list[dict]:
    """Descriptive counts per round and hand: Punches, and yes / no / unknown for each Habit."""
    rows = []
    for r in [*rounds, {"round": None}]:
        in_r = [p for p in punches if p["round"] == r["round"]]
        if r["round"] is None and not in_r:
            continue
        for hand in HANDS:
            ps = [p for p in in_r if p["hand"] == hand]
            row = {"round": r["round"], "hand": hand, "punches": len(ps)}
            for habit in ("return_drop", "opposite_drop"):
                row[habit] = {"yes": sum(p[habit] is True for p in ps), "no": sum(p[habit] is False for p in ps),
                              "unknown": sum(p[habit] is None for p in ps)}
            rows.append(row)
    return rows
