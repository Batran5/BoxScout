"""Per-frame features from poses, and the two Habits.

Everything is in Body scales (one torso length per boxer per clip), so thresholds don't depend on
how far the boxer stands from the camera. Masked keypoints give NaN / None; nothing is filled in.

Per boxer, per hand, per frame:
  ext        shoulder-to-wrist distance (arm extension)
  elbow_deg  elbow angle, 180 = straight arm
  guard_down wrist below the shoulder line (+ cfg.guard_margin); None when it can't be told
  guard_h    wrist height above the nose (positive = above), for the continuous guard measure
  above_hips wrist height above the hip centre (positive = above); a Punch can't end far below them
Per boxer, per frame: facing (+1 opponent is to the right in the image, -1 left), from box centres,
and tilt_deg, the torso's angle from vertical (Guard down is left unset past cfg.event_max_tilt_deg).
Per frame: distance between hip centres, divided by the mean of the two Body scales.
"""

import math

import numpy as np

from src.keypoints import IDX, torso_vector

IDENTS = ("subject", "opponent")
HANDS = ("left", "right")


def _ok(p) -> bool:
    return p is not None and not np.isnan(p).any()


def elbow_angle(s, e, w) -> float:
    a, b = s - e, w - e
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))))


def shoulder_line_y(k: np.ndarray, x: float) -> float:
    """Height of the line through both shoulders at image x (one shoulder: its own height)."""
    ls, rs = k[IDX["left_shoulder"]], k[IDX["right_shoulder"]]
    if _ok(ls) and _ok(rs):
        if abs(rs[0] - ls[0]) < 1e-6:
            return float((ls[1] + rs[1]) / 2)
        t = (x - ls[0]) / (rs[0] - ls[0])
        t = min(max(t, 0.0), 1.0)  # don't extrapolate the line past the shoulders
        return float(ls[1] + t * (rs[1] - ls[1]))
    for s in (ls, rs):
        if _ok(s):
            return float(s[1])
    return float("nan")


def arm_features(k: np.ndarray, side: str, scale: float, guard_margin: float) -> dict:
    s, e, w = (k[IDX[f"{side}_{j}"]] for j in ("shoulder", "elbow", "wrist"))
    out = {"ext": None, "elbow_deg": None, "guard_down": None, "guard_h": None}
    if _ok(s) and _ok(w):
        out["ext"] = round(float(np.linalg.norm(w - s) / scale), 4)
    if _ok(s) and _ok(e) and _ok(w):
        a = elbow_angle(s, e, w)
        out["elbow_deg"] = None if math.isnan(a) else round(a, 1)
    if _ok(w):
        line = shoulder_line_y(k, float(w[0]))
        if not math.isnan(line):
            out["guard_down"] = bool(w[1] > line + guard_margin * scale)  # image y grows downwards
        nose = k[IDX["nose"]]
        if _ok(nose):
            out["guard_h"] = round(float((nose[1] - w[1]) / scale), 4)
    return out


def torso_tilt(k: np.ndarray) -> float | None:
    """Degrees between the torso (hips -> shoulders) and straight up; None without a torso."""
    v = torso_vector(k)
    if v is None or not np.any(v):
        return None
    return float(np.degrees(np.arctan2(abs(v[0]), -v[1])))  # 0 upright, 90 horizontal, 180 upside down


def _hip_centre(k: np.ndarray):
    lh, rh = k[IDX["left_hip"]], k[IDX["right_hip"]]
    if _ok(lh) and _ok(rh):
        return (lh + rh) / 2
    return None


def build_features(pose_records: list[dict], boxer_frames: list[dict], scales: dict, cfg) -> list[dict]:
    """04_poses.jsonl records + 03_boxers frames -> 05_features.jsonl records."""
    from src.pose import kpts_from_record

    out = []
    for rec, b in zip(pose_records, boxer_frames):
        row = {"frame": rec["frame"], "uncertain": rec["uncertain"], "distance": None}
        kp = {i: kpts_from_record(rec.get(i)) for i in IDENTS}
        centres = {i: None if b.get(i) is None else (b[i][0] + b[i][2]) / 2 for i in IDENTS}
        for ident, other in (("subject", "opponent"), ("opponent", "subject")):
            k, scale = kp[ident], scales.get(ident)
            if k is None or not scale:
                row[ident] = None
                continue
            facing = None
            if centres[ident] is not None and centres[other] is not None and centres[ident] != centres[other]:
                facing = 1 if centres[other] > centres[ident] else -1
            tilt = torso_tilt(k)
            row[ident] = {"reliable": rec[ident]["reliable"], "facing": facing,
                          "tilt_deg": None if tilt is None else round(tilt, 1),
                          **{h: arm_features(k, h, scale, cfg.guard_margin) for h in HANDS}}
            if tilt is None or tilt > cfg.event_max_tilt_deg:
                for h in HANDS:
                    row[ident][h]["guard_down"] = None  # the shoulder line means nothing lying down
            # where each wrist points, sideways from its shoulder, for the "towards the Opponent" check
            hip = _hip_centre(k)
            for h in HANDS:
                s, w = k[IDX[f"{h}_shoulder"]], k[IDX[f"{h}_wrist"]]
                row[ident][h]["dx"] = round(float((w[0] - s[0]) / scale), 4) if _ok(s) and _ok(w) else None
                row[ident][h]["above_hips"] = round(float((hip[1] - w[1]) / scale), 4) if hip is not None and _ok(w) else None
        if kp["subject"] is not None and kp["opponent"] is not None and all(scales.get(i) for i in IDENTS):
            a, c = _hip_centre(kp["subject"]), _hip_centre(kp["opponent"])
            if a is not None and c is not None:
                row["distance"] = round(float(np.linalg.norm(a - c) / np.mean([scales[i] for i in IDENTS])), 3)
        out.append(row)
    return out


def hand_series(features: list[dict], ident: str, hand: str) -> dict[str, np.ndarray]:
    """One hand's features as arrays over the clip. guard_down is 1.0 / 0.0 / NaN.
    NaN where the pose is missing, identity-uncertain, or unreliable (torso far off Body scale, e.g. the
    boxer is down or bent double): extension and the shoulder line mean nothing there."""
    n = len(features)
    keys = ("ext", "elbow_deg", "guard_down", "guard_h", "dx", "above_hips")
    s = {k: np.full(n, np.nan) for k in keys}
    s["facing"] = np.full(n, np.nan)
    s["tilt"] = np.full(n, np.nan)
    for f, row in enumerate(features):
        r = row.get(ident)
        if r is None or row["uncertain"] or not r.get("reliable", True):
            continue
        for k in keys:
            v = r[hand].get(k)
            if v is not None:
                s[k][f] = float(v)
        if r.get("facing") is not None:
            s["facing"][f] = r["facing"]
        if r.get("tilt_deg") is not None:
            s["tilt"][f] = r["tilt_deg"]
    return s


def _longest_true_run(x: np.ndarray) -> int:
    best = run = 0
    for v in x:
        run = run + 1 if v == 1.0 else 0
        best = max(best, run)
    return best


def window_drop(guard_down: np.ndarray, start: int, end: int, fps: float, cfg) -> bool | None:
    """Was the hand Guard down for >= cfg.habit_min_down_s within frames [start, end]?
    None when too few frames in the window have the wrist visible."""
    start, end = max(start, 0), min(end, len(guard_down) - 1)
    if end < start:
        return None
    w = guard_down[start:end + 1]
    if np.mean(~np.isnan(w)) < cfg.habit_min_observed:
        return None
    return _longest_true_run(w) >= max(1, math.ceil(cfg.habit_min_down_s * fps - 1e-9))


def return_drop(guard_down: np.ndarray, punch: dict, fps: float, cfg) -> bool | None:
    """Punching hand Guard down for a while within return_window_s after the Punch came back."""
    return window_drop(guard_down, punch["end"] + 1, punch["end"] + round(cfg.return_window_s * fps), fps, cfg)


def opposite_drop(other_guard_down: np.ndarray, punch: dict, fps: float, cfg) -> bool | None:
    """The other hand Guard down for a while during the Punch (start to end)."""
    return window_drop(other_guard_down, punch["start"], punch["end"], fps, cfg)
