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
"""

import numpy as np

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
    # one Punch per extension: overlapping or too-close candidates keep the bigger rise
    kept: list[dict] = []
    refr = cfg.punch_refractory_s * fps
    for c in cands:
        if kept and (c["start"] < kept[-1]["end"] or c["peak"] - kept[-1]["peak"] < refr):
            if c["rise"] > kept[-1]["rise"]:
                kept[-1] = c
            continue
        kept.append(c)
    return kept


def lead_hand(stance: str | None) -> str | None:
    return {"orthodox": "left", "southpaw": "right"}.get(stance or "")


def _round_of(t: float, rounds: list[dict]) -> int | None:
    for r in rounds:
        if r["start_s"] <= t < r["end_s"]:
            return r["round"]
    return None


def find_events(features: list[dict], fps: float, cfg, stance: str | None, rounds: list[dict]) -> dict:
    """05_features records -> the 06_events.json body: Punches with Habits for both boxers, plus counts."""
    lead = lead_hand(stance)
    out = {"stance": stance, "fps": fps, "boxers": {}}
    for ident in IDENTS:
        series = {h: hand_series(features, ident, h) for h in HANDS}
        punches = []
        for hand in HANDS:
            other = "right" if hand == "left" else "left"
            for p in detect_punches(series[hand], fps, cfg):
                t = p["peak"] / fps
                d = features[p["peak"]].get("distance")
                punches.append({
                    "hand": hand, "role": None if lead is None else ("lead" if hand == lead else "rear"),
                    "peak_s": round(t, 3), "round": _round_of(t, rounds), **p, "distance": d,
                    "return_drop": return_drop(series[hand]["guard_down"], p, fps, cfg),
                    "opposite_drop": opposite_drop(series[other]["guard_down"], p, fps, cfg),
                })
        punches.sort(key=lambda e: e["peak"])
        out["boxers"][ident] = {"punches": punches, "counts": count(punches, rounds)}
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
