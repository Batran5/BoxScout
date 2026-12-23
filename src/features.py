"""Per-frame features from poses, and the two Habits.

Everything is in Body scales (the frame's `scale_px` from the pose stage: one torso length per boxer
per clip, or a rolling one when cfg.body_scale_window_s > 0), so thresholds don't depend on how far
the boxer is from the camera. Masked keypoints give NaN / None; nothing is filled in.

Per boxer, per hand, per frame:
  ext        shoulder-to-wrist distance (arm extension)
  elbow_deg  elbow angle, 180 = straight arm
  guard_down wrist more than cfg.guard_below_nose Body scales below the nose; None when it can't be told
  guard_h    wrist height above the nose (positive = above), for the continuous guard measure
  above_hips wrist height above the hip centre (positive = above); a Punch can't end far below them
  target_d   wrist distance to the Opponent's nose or torso centre, whichever is nearer (for Approach)
  lead       how far this shoulder is ahead of the other one, towards the Opponent in the image
  hidden     the hand is behind the boxer's own body (src/keypoints.py): its wrist is masked
Per boxer, per frame: facing (+1 opponent is to the right in the image, -1 left), from box centres,
and tilt_deg, the torso's angle from vertical (Guard down is left unset past cfg.event_max_tilt_deg).
joints: both boxers' upper-body joints from this boxer's shoulder centre, x towards the Opponent (src/punch_model.py).
Per frame: distance between hip centres, divided by the mean of the two Body scales.
"""

import math

import numpy as np

from src.keypoints import IDX, torso_vector
from src.punch_model import OPP, OWN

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


def arm_features(k: np.ndarray, side: str, scale: float, guard_below_nose: float) -> dict:
    s, e, w = (k[IDX[f"{side}_{j}"]] for j in ("shoulder", "elbow", "wrist"))
    out = {"ext": None, "elbow_deg": None, "guard_down": None, "guard_h": None}
    if _ok(s) and _ok(w):
        out["ext"] = round(float(np.linalg.norm(w - s) / scale), 4)
    if _ok(s) and _ok(e) and _ok(w):
        a = elbow_angle(s, e, w)
        out["elbow_deg"] = None if math.isnan(a) else round(a, 1)
    nose = k[IDX["nose"]]
    if _ok(w) and _ok(nose):
        out["guard_h"] = round(float((nose[1] - w[1]) / scale), 4)  # image y grows downwards
        # the wrist keypoint sits at the base of the glove, so a glove held up at the chin still puts
        # the wrist well below the shoulders: measure the drop from the nose, with room for the glove
        out["guard_down"] = bool(out["guard_h"] < -guard_below_nose)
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


def _targets(k) -> list[np.ndarray]:
    """The Opponent's head (nose) and torso centre (shoulder centre to hip centre midpoint), where visible."""
    if k is None:
        return []
    out = [k[IDX["nose"]]] if _ok(k[IDX["nose"]]) else []
    ls, rs, hip = k[IDX["left_shoulder"]], k[IDX["right_shoulder"]], _hip_centre(k)
    if _ok(ls) and _ok(rs) and hip is not None:
        out.append(((ls + rs) / 2 + hip) / 2)
    return out


def _joints(k: np.ndarray, opp, facing: int | None, scale: float) -> dict | None:
    ls, rs = k[IDX["left_shoulder"]], k[IDX["right_shoulder"]]
    if facing is None or not (_ok(ls) and _ok(rs)):
        return None
    neck, unit = (ls + rs) / 2, np.array([facing, 1]) / scale
    rel = lambda a, names: {} if a is None else {  # noqa: E731
        j: np.round((a[IDX[j]] - neck) * unit, 3).tolist() for j in names if _ok(a[IDX[j]])}
    return {"own": rel(k, OWN), "opp": rel(opp, OPP)}


def build_features(pose_records: list[dict], boxer_frames: list[dict], scales: dict, cfg) -> list[dict]:
    """04_poses.jsonl records + 03_boxers frames -> 05_features.jsonl records."""
    from src.pose import kpts_from_record

    out = []
    for rec, b in zip(pose_records, boxer_frames):
        row = {"frame": rec["frame"], "uncertain": rec["uncertain"], "distance": None}
        kp = {i: kpts_from_record(rec.get(i)) for i in IDENTS}
        centres = {i: None if b.get(i) is None else (b[i][0] + b[i][2]) / 2 for i in IDENTS}
        fs = {i: (rec.get(i) or {}).get("scale_px") or scales.get(i) for i in IDENTS}  # this frame's Body scale
        for ident, other in (("subject", "opponent"), ("opponent", "subject")):
            k, scale = kp[ident], fs[ident]
            if k is None or not scale:
                row[ident] = None
                continue
            facing = None
            if centres[ident] is not None and centres[other] is not None and centres[ident] != centres[other]:
                facing = 1 if centres[other] > centres[ident] else -1
            tilt = torso_tilt(k)
            row[ident] = {"reliable": rec[ident]["reliable"], "facing": facing,
                          "tilt_deg": None if tilt is None else round(tilt, 1),
                          **{h: arm_features(k, h, scale, cfg.guard_below_nose) for h in HANDS}}
            if tilt is None or tilt > cfg.event_max_tilt_deg:
                for h in HANDS:
                    row[ident][h]["guard_down"] = None  # "below the nose" means nothing lying down
            opp_ok = kp[other] is not None and rec[other]["reliable"]
            row[ident]["joints"] = _joints(k, kp[other] if opp_ok else None, facing, scale)
            # where each wrist points, sideways from its shoulder, for the "towards the Opponent" check
            hip = _hip_centre(k)
            targets = _targets(kp[other])
            for h in HANDS:
                s, w = k[IDX[f"{h}_shoulder"]], k[IDX[f"{h}_wrist"]]
                o = k[IDX["right_shoulder" if h == "left" else "left_shoulder"]]
                row[ident][h]["lead"] = (round(float(facing * (s[0] - o[0]) / scale), 4)
                                         if facing is not None and _ok(s) and _ok(o) else None)
                row[ident][h]["hidden"] = h in rec[ident].get("hidden", ())
                row[ident][h]["dx"] = round(float((w[0] - s[0]) / scale), 4) if _ok(s) and _ok(w) else None
                row[ident][h]["above_hips"] = round(float((hip[1] - w[1]) / scale), 4) if hip is not None and _ok(w) else None
                row[ident][h]["target_d"] = (round(float(min(np.linalg.norm(w - t) for t in targets) / scale), 4)
                                             if targets and _ok(w) else None)
        if kp["subject"] is not None and kp["opponent"] is not None and all(fs[i] for i in IDENTS):
            a, c = _hip_centre(kp["subject"]), _hip_centre(kp["opponent"])
            if a is not None and c is not None:
                row["distance"] = round(float(np.linalg.norm(a - c) / np.mean([fs[i] for i in IDENTS])), 3)
        out.append(row)
    return out


def hand_series(features: list[dict], ident: str, hand: str) -> dict[str, np.ndarray]:
    """One hand's features as arrays over the clip. guard_down is 1.0 / 0.0 / NaN.
    NaN where the pose is missing, identity-uncertain, or unreliable (torso far off Body scale, e.g. the
    boxer is down or bent double): extension and guard height mean nothing there."""
    n = len(features)
    keys = ("ext", "elbow_deg", "guard_down", "guard_h", "dx", "above_hips", "target_d", "lead", "hidden")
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
