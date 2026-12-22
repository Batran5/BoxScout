"""COCO-17 keypoints: masking, Body scale, per-frame reliability, Visibility coverage.

Left/right are the boxer's own left/right (COCO convention), not the image's.
Keypoint arrays are (17, 2) float with NaN for masked points.
"""

import numpy as np

NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
         "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
         "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
IDX = {n: i for i, n in enumerate(NAMES)}
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
            (5, 7), (7, 9), (6, 8), (8, 10), (0, 1), (0, 2), (1, 3), (2, 4)]
ARM = {side: (IDX[f"{side}_shoulder"], IDX[f"{side}_elbow"], IDX[f"{side}_wrist"]) for side in ("left", "right")}
HANDS = ("left", "right")


def mask(kpts: np.ndarray, scores: np.ndarray, thr: float) -> np.ndarray:
    """Keypoints with score < thr become NaN. They are never filled in."""
    out = np.asarray(kpts, float).copy()
    out[np.asarray(scores) < thr] = np.nan
    return out


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) / 2


def torso_vector(k: np.ndarray) -> np.ndarray | None:
    """Hip centre -> shoulder centre. Uses both sides when visible, else whichever side is complete."""
    ls, rs, lh, rh = (k[IDX[n]] for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
    ok = lambda p: not np.isnan(p).any()  # noqa: E731
    if ok(ls) and ok(rs) and ok(lh) and ok(rh):
        return _mid(ls, rs) - _mid(lh, rh)
    for s, h in ((ls, lh), (rs, rh)):
        if ok(s) and ok(h):
            return s - h
    return None


def torso_length(k: np.ndarray) -> float | None:
    v = torso_vector(k)
    return None if v is None else float(np.hypot(*v))


def is_upright(k: np.ndarray, max_tilt_deg: float) -> bool:
    """Torso within max_tilt_deg of vertical (shoulders above hips). Image y grows downwards."""
    v = torso_vector(k)
    if v is None or v[1] >= 0:
        return False
    tilt = np.degrees(np.arctan2(abs(v[0]), -v[1]))
    return bool(tilt <= max_tilt_deg)


def body_scale(poses: list[np.ndarray | None], max_tilt_deg: float, min_frames: int) -> tuple[float | None, dict]:
    """One median upright torso length (px) for a boxer over the clip (the fallback for rolling_body_scale).

    Falls back to all frames with a torso if fewer than min_frames are upright (reported in info).
    """
    upright = [torso_length(k) for k in poses if k is not None and is_upright(k, max_tilt_deg)]
    info = {"upright_frames": len(upright), "fallback": False}
    if len(upright) < min_frames:
        upright = [t for t in (torso_length(k) for k in poses if k is not None) if t is not None]
        info["fallback"] = True
    if not upright:
        return None, info
    return float(np.median(upright)), info


def rolling_body_scale(poses: list[np.ndarray | None], max_tilt_deg: float, half_window: int, min_frames: int,
                       fallback: float | None) -> np.ndarray:
    """Per-frame Body scale (px): median upright torso length within +-half_window frames.

    A handheld camera changes how big the boxer looks, so one value per clip drifts (0.8-1.8x seen).
    Frames whose window has fewer than min_frames upright torsos use `fallback` (the clip-wide value).
    half_window <= 0 gives the clip-wide value everywhere (fixed camera)."""
    n = len(poses)
    out = np.full(n, np.nan if fallback is None else fallback, float)
    if half_window <= 0:
        return out
    up = np.array([torso_length(k) if k is not None and is_upright(k, max_tilt_deg) else np.nan for k in poses], float)
    for f in range(n):
        w = up[max(0, f - half_window):f + half_window + 1]
        w = w[~np.isnan(w)]
        if len(w) >= min_frames:
            out[f] = float(np.median(w))
    return out


def arm_visible(k: np.ndarray, side: str) -> bool:
    return not np.isnan(k[list(ARM[side])]).any()


def hand_hidden(k: np.ndarray, side: str, min_back: float, max_side: float) -> bool:
    """Is this wrist a guess at a hand behind the boxer's own body?

    The pose model places a hidden wrist somewhere inside the body, with normal confidence. So: the boxer's
    back is to the camera (right shoulder to the image's right of the left one, by min_back torso lengths)
    and the wrist is within max_side torso half-widths of the torso's midline."""
    ls, rs, lh, rh = (k[IDX[n]] for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
    w = k[IDX[f"{side}_wrist"]]
    torso = torso_length(k)
    if np.isnan([*ls, *rs, *lh, *rh, *w]).any() or not torso or rs[0] - ls[0] <= min_back * torso:
        return False
    sh, hip = _mid(ls, rs), _mid(lh, rh)
    t = (w[1] - sh[1]) / max(hip[1] - sh[1], 1e-3)
    midline = sh[0] + t * (hip[0] - sh[0])
    half_width = max(abs(ls[0] - rs[0]), abs(lh[0] - rh[0])) / 2
    return bool(abs(w[0] - midline) < max_side * half_width)


def coverage(poses: list[np.ndarray | None], certain: list[bool], frame_ids: list[int]) -> dict:
    """Per hand: share of frames where shoulder, elbow and wrist are all visible.

    Two denominators, so a reader can see where the frames went:
      of_frames   every frame in frame_ids (clinches and missed detections count against it)
      of_certain  only frames where the boxer was found and identity was certain
    """
    out = {}
    n_all = len(frame_ids)
    certain_ids = [f for f in frame_ids if certain[f] and poses[f] is not None]
    for side in HANDS:
        seen = sum(arm_visible(poses[f], side) for f in certain_ids)
        out[side] = {
            "visible_frames": seen,
            "of_frames": round(seen / n_all, 3) if n_all else 0.0,
            "of_certain": round(seen / len(certain_ids), 3) if certain_ids else 0.0,
        }
    out["frames"] = n_all
    out["certain_frames"] = len(certain_ids)
    return out
