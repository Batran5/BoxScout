"""07_stats.json and Evidence clips, from the events, features and pose summary.

Per boxer and per punching hand, for each Habit: yes / no / unknown counts, the rate with a Wilson
95% CI, pooled over all rounds and per round, and the pooled Usual rate (the same check while not
punching, src/usual.py) with the rise above it. The Subject's pooled numbers go through the Flag gate
(src/stats.py); the Opponent's are descriptive only (Flags are about the Subject).
Also, descriptively: continuous guard height (wrist above the nose, in Body scales) as a mean with a
block-bootstrap CI, and inter-boxer distance per round.
Evidence clips: for each Flag, up to evidence_max Punches showing the Habit, spread across the clip,
cut from the events overlay with evidence_pad_s either side.
"""

import shutil
from pathlib import Path

import numpy as np

from src.features import HANDS, IDENTS, hand_series
from src.guards import dropping_hand
from src.stats import BY_STYLE, FLAGGED, block_bootstrap_mean, flag_status, habit_rate, rise_over_usual
from src.usual import usual_rates
from src.video import cut_clip

HABITS = ("return_drop", "opposite_drop")


def _other(hand: str) -> str:
    return "right" if hand == "left" else "left"


def habit_hands(habit: str, hand: str) -> tuple[str, ...]:
    """The hands a Habit looks at for Punches thrown by `hand` (each must be visible enough)."""
    return (hand,) if habit == "return_drop" else (hand, _other(hand))


def _frames_of(rnd: dict, fps: float, n: int) -> slice:
    return slice(max(0, round(rnd["start_s"] * fps)), min(n, round(rnd["end_s"] * fps)))


def _distance_summary(d: np.ndarray) -> dict:
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return {"frames": 0}
    p25, med, p75 = np.percentile(d, [25, 50, 75])
    return {"frames": int(len(d)), "median": round(float(med), 3), "p25": round(float(p25), 3),
            "p75": round(float(p75), 3), "mean": round(float(d.mean()), 3)}


def build_stats(meta: dict, events: dict, features: list[dict], pose_summary: dict, cfg) -> dict:
    fps = meta["video"]["fps"]
    rounds = meta["rounds"]
    warnings = list(meta["protocol_warnings"])
    n = len(features)
    block = max(1, round(cfg.stats_block_s * fps))
    out = {"stance": events.get("stance"), "stances": events.get("stances"), "guards": events.get("guards"),
           "protocol_warnings": warnings,
           "gates": {"flag_min_n": cfg.flag_min_n, "flag_min_lower": cfg.flag_min_lower,
                     "flag_min_coverage": cfg.flag_min_coverage},
           "boxers": {}, "flags": []}
    for ident in IDENTS:
        punches = events["boxers"][ident]["punches"]
        cov = pose_summary["coverage"][ident]["pooled"]
        series = {h: hand_series(features, ident, h) for h in HANDS}
        usual = usual_rates(punches, series, rounds, fps, cfg)
        low = events["boxers"][ident].get("low_by_style", [])
        down = {h: series[h]["guard_down"][~np.isnan(series[h]["guard_down"])] for h in HANDS}
        box = {"habits": {}, "guard_height": {}, "punches": {}, "low_by_style": low,
               "guard_down_share": {h: round(float(d.mean()), 3) if len(d) else None for h, d in down.items()}}
        # a hand that is low most of the time may be the boxer's style: say so, but never decide it
        box["ask_style"] = [h for h in HANDS if not (events.get("guards") or {}).get(ident)
                            and (box["guard_down_share"][h] or 0) >= cfg.style_hint_share]
        for hand in HANDS:
            mine = [p for p in punches if p["hand"] == hand]
            role = mine[0]["role"] if mine else None
            box["punches"][hand] = {"role": role, "pooled": len(mine),
                                    "rounds": [{"round": r["round"], "n": sum(p["round"] == r["round"] for p in mine)}
                                               for r in rounds]}
            for habit in HABITS:
                pooled = habit_rate([p[habit] for p in mine])
                usual_mine = [u for p, u in zip(punches, usual[habit]) if p["hand"] == hand]
                rise = rise_over_usual([p[habit] for p in mine], usual_mine, [p["peak_s"] for p in mine], cfg)
                entry = {"role": role, "pooled": pooled, "usual": rise,
                         "rounds": [{"round": r["round"],
                                     **habit_rate([p[habit] for p in mine if p["round"] == r["round"]])}
                                    for r in rounds]}
                if dropping_hand(habit, hand) in low:
                    entry.update({"status": BY_STYLE, "reason": "this hand is low by style, so it isn't checked"})
                elif ident == "subject":
                    coverage = min((cov[h]["of_frames"] for h in habit_hands(habit, hand)), default=None)
                    status, reason = flag_status(pooled, rise, coverage, warnings, cfg)
                    entry.update({"coverage": coverage, "status": status, "reason": reason})
                    if status == FLAGGED:
                        out["flags"].append({"habit": habit, "hand": hand, "role": role, **pooled, "usual": rise,
                                             "evidence": []})
                box["habits"].setdefault(habit, {})[hand] = entry
            g = series[hand]["guard_h"]
            box["guard_height"][hand] = {
                "pooled": block_bootstrap_mean(g, block, cfg.stats_n_boot),
                "rounds": [{"round": r["round"],
                            **(block_bootstrap_mean(g[_frames_of(r, fps, n)], block, cfg.stats_n_boot) or {})}
                           for r in rounds]}
        out["boxers"][ident] = box
    dist = np.array([np.nan if f["uncertain"] or f.get("distance") is None else f["distance"] for f in features])
    out["distance"] = {"pooled": _distance_summary(dist),
                       "rounds": [{"round": r["round"], **_distance_summary(dist[_frames_of(r, fps, n)])}
                                  for r in rounds]}
    return out


def pick_evidence(instances: list[dict], k: int) -> list[dict]:
    """Up to k instances spread evenly over the clip (not just the first k)."""
    if len(instances) <= k:
        return list(instances)
    idx = sorted({int(round(i)) for i in np.linspace(0, len(instances) - 1, k)})
    return [instances[i] for i in idx]


def write_evidence(stats: dict, events: dict, overlay: Path, out_dir: Path, fps: float, total_frames: int,
                   cfg) -> int:
    """Cut Evidence clips for every Flag into out_dir/<habit>_<hand>/<n>.mp4. Returns how many were written."""
    if out_dir.exists():
        shutil.rmtree(out_dir)  # our own output: stale clips from an earlier run must not linger
    pad = round(cfg.evidence_pad_s * fps)
    written = 0
    for flag in stats["flags"]:
        instances = [p for p in events["boxers"]["subject"]["punches"]
                     if p["hand"] == flag["hand"] and p[flag["habit"]] is True]
        for k, p in enumerate(pick_evidence(instances, cfg.evidence_max), 1):
            a, b = max(0, p["start"] - pad), min(total_frames - 1, p["end"] + pad)
            path = out_dir / f"{flag['habit']}_{flag['hand']}" / f"{k:02d}.mp4"
            cut_clip(overlay, path, a, b, fps)
            flag["evidence"].append({"clip": path.as_posix(), "peak_s": p["peak_s"], "round": p["round"],
                                     "start_s": round(a / fps, 3), "end_s": round(b / fps, 3)})
            written += 1
    return written
