"""Statistics behind the report: Wilson intervals for Habit rates, a block bootstrap for means,
and the Flag gate.

A Flag is a claim about the Subject's Punches pooled across all rounds (ADR 0001). A Habit on one
punching hand is Flagged only when every gate passes, checked in this order:
  1. visibility  every hand the Habit looks at has pooled Visibility coverage >= flag_min_coverage
                 (else insufficient_visibility)
  2. evidence    at least flag_min_n Punches with a known yes/no (else insufficient_evidence)
  3. strength    the Wilson 95% lower bound of the yes rate is >= flag_min_lower (else not_flagged)
  4. rise        the rate is clearly above the boxer's Usual rate (src/usual.py): the 95% lower bound of
                 the rise is > 0 (else not_above_usual: the hand is low anyway), measured on at least
                 flag_min_n Punches (else insufficient_evidence)
  5. protocol    no Capture-protocol warnings (else blocked_by_protocol: it would be Flagged on
                 footage that follows the protocol, but this footage can't support the claim)
Per-round numbers are descriptive only and never Flag anything.
"""

import math

import numpy as np

Z95 = 1.959963984540054

FLAGGED = "flagged"
BLOCKED = "blocked_by_protocol"
NOT_FLAGGED = "not_flagged"
NOT_ABOVE_USUAL = "not_above_usual"
NO_EVIDENCE = "insufficient_evidence"
NO_VISIBILITY = "insufficient_visibility"
BY_STYLE = "low_by_style"  # the hand is meant to be low in this boxer's Guard style: not checked


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval for k successes out of n; None when n == 0."""
    if n <= 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def block_bootstrap_mean(x: np.ndarray, block: int, n_boot: int, seed: int = 0) -> dict | None:
    """Mean of a per-frame series (NaN = not observed) with a 95% CI from a moving-block bootstrap:
    neighbouring frames are strongly correlated, so whole blocks of `block` frames are resampled.
    None when nothing was observed."""
    x = np.asarray(x, float)
    seen = ~np.isnan(x)
    if not seen.any():
        return None
    mean = float(np.nanmean(x))
    block = max(1, min(block, len(x)))
    starts = np.arange(len(x) - block + 1)
    n_blocks = math.ceil(len(x) / block)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        idx = (rng.choice(starts, n_blocks)[:, None] + np.arange(block)).ravel()
        sample = x[idx]
        if (~np.isnan(sample)).any():
            means.append(np.nanmean(sample))
    lo, hi = (np.percentile(means, [2.5, 97.5]) if means else (mean, mean))
    return {"mean": round(mean, 3), "ci95": [round(float(lo), 3), round(float(hi), 3)],
            "frames_observed": int(seen.sum())}


def habit_rate(values: list[bool | None]) -> dict:
    """yes / no / unknown counts, the yes rate among known values, and its Wilson 95% CI."""
    yes = sum(v is True for v in values)
    no = sum(v is False for v in values)
    n = yes + no
    ci = wilson(yes, n)
    return {"n": n, "yes": yes, "no": no, "unknown": sum(v is None for v in values),
            "rate": None if n == 0 else round(yes / n, 3),
            "ci95": None if ci is None else [round(ci[0], 3), round(ci[1], 3)]}


def rise_over_usual(values: list[bool | None], usual: list[float | None], times_s: list[float], cfg,
                    seed: int = 0) -> dict:
    """How far a Habit's rate on Punches is above the Usual rate, over the Punches where both are known.
    The 95% CI is a bootstrap over blocks of usual_block_s: Punches close in time share the same quiet
    moments and the same guard, so they are resampled together, not as independent evidence."""
    known = [(float(v), u, int(t // cfg.usual_block_s)) for v, u, t in zip(values, usual, times_s)
             if v is not None and u is not None]
    if not known:
        return {"n": 0, "punch_rate": None, "rate": None, "rise": None, "ci95": None}
    v, u, b = (np.array(x) for x in zip(*known))
    ids = np.unique(b)
    sums = np.array([(v - u)[b == i].sum() for i in ids])
    sizes = np.array([(b == i).sum() for i in ids])
    pick = np.random.default_rng(seed).integers(0, len(ids), (cfg.stats_n_boot, len(ids)))
    lo, hi = np.percentile(sums[pick].sum(1) / sizes[pick].sum(1), [2.5, 97.5])
    return {"n": len(known), "punch_rate": round(float(v.mean()), 3), "rate": round(float(u.mean()), 3),
            "rise": round(float((v - u).mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}


def flag_status(rate: dict, usual: dict, coverage: float | None, protocol_warnings: list[str],
                cfg) -> tuple[str, str]:
    """(status, reason) for one pooled Habit on one hand. Gates in the order of the module docstring."""
    if coverage is None or coverage < cfg.flag_min_coverage:
        cov = "unknown" if coverage is None else f"{coverage:.0%}"
        return NO_VISIBILITY, f"Visibility coverage {cov} < {cfg.flag_min_coverage:.0%}"
    if rate["n"] < cfg.flag_min_n:
        return NO_EVIDENCE, f"n = {rate['n']} Punches with a known answer < {cfg.flag_min_n}"
    lower = rate["ci95"][0]
    if lower < cfg.flag_min_lower:
        return NOT_FLAGGED, f"Wilson lower bound {lower:.2f} < {cfg.flag_min_lower:.2f}"
    if usual["n"] < cfg.flag_min_n:
        return NO_EVIDENCE, f"Usual rate known for {usual['n']} Punches < {cfg.flag_min_n}"
    rise = f"{usual['punch_rate']:.0%} on Punches, usually {usual['rate']:.0%}"
    if usual["ci95"][0] <= 0:
        return NOT_ABOVE_USUAL, f"{rise}: not clearly higher"
    if protocol_warnings:
        return BLOCKED, "Capture protocol broken: " + ", ".join(protocol_warnings)
    return FLAGGED, f"Wilson lower bound {lower:.2f} >= {cfg.flag_min_lower:.2f} with n = {rate['n']}; {rise}"
