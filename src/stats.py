"""Statistics behind the report: Wilson intervals for Habit rates, a block bootstrap for means,
and the Flag gate.

A Flag is a claim about the Subject's Punches pooled across all rounds (ADR 0001). A Habit on one
punching hand is Flagged only when every gate passes, checked in this order:
  1. visibility  every hand the Habit looks at has pooled Visibility coverage >= flag_min_coverage
                 (else insufficient_visibility)
  2. evidence    at least flag_min_n Punches with a known yes/no (else insufficient_evidence)
  3. strength    the Wilson 95% lower bound of the yes rate is >= flag_min_lower (else not_flagged)
  4. protocol    no Capture-protocol warnings (else blocked_by_protocol: it would be Flagged on
                 footage that follows the protocol, but this footage can't support the claim)
Per-round numbers are descriptive only and never Flag anything.
"""

import math

import numpy as np

Z95 = 1.959963984540054

FLAGGED = "flagged"
BLOCKED = "blocked_by_protocol"
NOT_FLAGGED = "not_flagged"
NO_EVIDENCE = "insufficient_evidence"
NO_VISIBILITY = "insufficient_visibility"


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


def flag_status(rate: dict, coverage: float | None, protocol_warnings: list[str], cfg) -> tuple[str, str]:
    """(status, reason) for one pooled Habit on one hand. Gates in the order of the module docstring."""
    if coverage is None or coverage < cfg.flag_min_coverage:
        cov = "unknown" if coverage is None else f"{coverage:.0%}"
        return NO_VISIBILITY, f"Visibility coverage {cov} < {cfg.flag_min_coverage:.0%}"
    if rate["n"] < cfg.flag_min_n:
        return NO_EVIDENCE, f"n = {rate['n']} Punches with a known answer < {cfg.flag_min_n}"
    lower = rate["ci95"][0]
    if lower < cfg.flag_min_lower:
        return NOT_FLAGGED, f"Wilson lower bound {lower:.2f} < {cfg.flag_min_lower:.2f}"
    if protocol_warnings:
        return BLOCKED, "Capture protocol broken: " + ", ".join(protocol_warnings)
    return FLAGGED, f"Wilson lower bound {lower:.2f} >= {cfg.flag_min_lower:.2f} with n = {rate['n']}"
