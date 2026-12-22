"""Usual rate: how often a Habit's check says "yes" when the same boxer isn't punching.

A boxer who always holds a hand low shows Return drop on every Punch without the Punch causing it, so a
Habit's rate only means something next to this. For each Punch, the Habit's own check (same window
lengths) is repeated at quiet moments of the same round, at most usual_within_s away and at least
usual_gap_s from every detected Punch of that boxer. The Usual rate for that Punch is the share of "yes".
Unknown (None) with fewer than usual_min_windows answers, or for a Punch outside every round.

Punches the detector missed would count as quiet, so moments near a big shoulder turn (usual_min_turn, either
hand) are left out as well. That finds only some of them: Punches with little shoulder turn, or with no pose,
still slip in.
"""

import numpy as np

from src.events import shoulder_turns
from src.features import HANDS, opposite_drop, return_drop


def usual_rates(punches: list[dict], series: dict[str, dict], rounds: list[dict], fps: float,
                cfg) -> dict[str, list[float | None]]:
    """One boxer's Punches (both hands) and hand_series per hand -> {habit: [Usual rate for each Punch]}."""
    n = len(series[HANDS[0]]["guard_down"])
    quiet = np.ones(n, bool)
    gap = round(cfg.usual_gap_s * fps)
    turns = [t for h in HANDS for t in shoulder_turns(series[h], fps, cfg.usual_min_turn, cfg)] if cfg.usual_min_turn > 0 else []
    for p in [*punches, *turns]:
        quiet[max(0, p["peak"] - gap):p["peak"] + gap + 1] = False
    bounds = {r["round"]: (round(r["start_s"] * fps), min(n, round(r["end_s"] * fps))) for r in rounds}
    step, reach = max(1, round(cfg.usual_step_s * fps)), round(cfg.usual_within_s * fps)
    after = round(cfg.return_window_s * fps)
    out = {"return_drop": [], "opposite_drop": []}
    for p in punches:
        answers = {h: [] for h in out}
        if p["round"] in bounds:
            lo, hi = bounds[p["round"]]
            before, back = p["peak"] - p["start"], p["end"] - p["peak"]
            other = HANDS[1] if p["hand"] == HANDS[0] else HANDS[0]
            # the whole window has to fit in the round
            first, last = max(lo + before, p["peak"] - reach), min(hi - 1 - back - after, p["peak"] + reach)
            for f in range(first, last + 1, step):
                if quiet[f]:
                    w = {"start": f - before, "peak": f, "end": f + back}
                    answers["return_drop"].append(return_drop(series[p["hand"]]["guard_down"], w, fps, cfg))
                    answers["opposite_drop"].append(opposite_drop(series[other]["guard_down"], w, fps, cfg))
        for h, a in answers.items():
            known = [x for x in a if x is not None]
            out[h].append(float(np.mean(known)) if len(known) >= cfg.usual_min_windows else None)
    return out
