"""RTMPose on the two selected boxers, then Body scale, per-frame reliability and Visibility coverage.

Identity-uncertain frames are skipped: their boxes may belong to the wrong boxer, and they are
excluded from findings anyway.
A wrist guessed at behind the boxer's own body is masked too, and the hand is listed as hidden.
"""

from collections.abc import Iterable

import numpy as np

from src import keypoints as kp

IDENTS = ("subject", "opponent")


class PoseEstimator:
    """rtmlib RTMPose (COCO-17). Call with a frame and a list of xyxy boxes -> (N,17,2), (N,17)."""

    def __init__(self, model: str, input_size: tuple[int, int], device: str = "cpu"):
        from rtmlib import RTMPose  # deferred: loading/downloading the model is slow

        self._rtm = RTMPose(model, model_input_size=tuple(input_size), device=device)

    def __call__(self, frame: np.ndarray, boxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
        k, s = self._rtm(frame, bboxes=boxes)
        return np.asarray(k, float).reshape(len(boxes), 17, 2), np.asarray(s, float).reshape(len(boxes), 17)


def estimate(boxer_frames: list[dict], frames: Iterable[tuple[int, np.ndarray]], estimator, kpt_thr: float,
             progress=None) -> dict[str, list]:
    """Per identity, per frame: (masked keypoints, scores) or None (absent or identity-uncertain)."""
    out: dict[str, list] = {i: [None] * len(boxer_frames) for i in IDENTS}
    for f, frame in frames:
        if f >= len(boxer_frames):
            break
        rec = boxer_frames[f]
        idents = [i for i in IDENTS if rec[i] is not None and not rec["uncertain"]]
        if idents:
            k, s = estimator(frame, [rec[i] for i in idents])
            for j, ident in enumerate(idents):
                out[ident][f] = (kp.mask(k[j], s[j], kpt_thr), s[j])
        if progress:
            progress(f + 1)
    return out


def _round_frames(rounds: list[dict], fps: float, n: int) -> list[list[int]]:
    return [[f for f in range(n) if r["start_s"] <= f / fps < r["end_s"]] for r in rounds]


def _mask_hidden_hands(raw: dict[str, list], cfg) -> tuple[dict[str, list], dict[str, list]]:
    """-> (raw with hidden wrists as NaN, per identity and frame the hidden hands)."""
    out, hidden = {}, {}
    for ident in IDENTS:
        out[ident], hidden[ident] = [], []
        for p in raw[ident]:
            hands = [] if p is None else [h for h in kp.HANDS
                                          if kp.hand_hidden(p[0], h, cfg.hidden_min_back, cfg.hidden_max_side)]
            if hands:
                k = p[0].copy()
                k[[kp.IDX[f"{h}_wrist"] for h in hands]] = np.nan
                p = (k, p[1])
            out[ident].append(p)
            hidden[ident].append(hands)
    return out, hidden


def analyse(raw: dict[str, list], boxer_frames: list[dict], rounds: list[dict], fps: float, cfg) -> tuple[list, dict]:
    """-> (per-frame records for 04_poses.jsonl, summary dict)."""
    n = len(boxer_frames)
    certain = [not r["uncertain"] for r in boxer_frames]
    per_round = _round_frames(rounds, fps, n)
    pooled = sorted({f for fr in per_round for f in fr})
    summary = {"model": cfg.pose_model, "kpt_thr": cfg.pose_kpt_thr, "body_scale": {}, "coverage": {},
               "unreliable_frames": {}, "warnings": []}
    raw, hidden = _mask_hidden_hands(raw, cfg)
    summary["hidden_hand_frames"] = {i: {h: sum(h in f for f in hidden[i]) for h in kp.HANDS} for i in IDENTS}
    scales, frame_scales = {}, {}
    half = round(cfg.body_scale_window_s * fps / 2)
    for ident in IDENTS:
        poses = [p[0] if p is not None else None for p in raw[ident]]
        scale, info = kp.body_scale(poses, cfg.upright_max_tilt_deg, cfg.body_scale_min_frames)
        scales[ident] = scale
        frame_scales[ident] = kp.rolling_body_scale(poses, cfg.upright_max_tilt_deg, half, cfg.body_scale_min_frames, scale)
        rel = frame_scales[ident] / scale if scale else np.array([np.nan])
        summary["body_scale"][ident] = {"px": None if scale is None else round(scale, 1), **info,
                                        "window_s": cfg.body_scale_window_s,
                                        "rolling_vs_clip": None if np.all(np.isnan(rel)) else
                                        [round(float(np.nanmin(rel)), 2), round(float(np.nanmax(rel)), 2)]}
        if scale is None:
            summary["warnings"].append(f"no_body_scale_{ident}")
        elif info["fallback"]:
            summary["warnings"].append(f"body_scale_from_tilted_frames_{ident}")
        summary["coverage"][ident] = {
            "pooled": kp.coverage(poses, certain, pooled),
            "rounds": [{"round": r["round"], **kp.coverage(poses, certain, fr)} for r, fr in zip(rounds, per_round)],
        }

    records = []
    unreliable = {i: 0 for i in IDENTS}
    for f in range(n):
        rec = {"frame": f, "uncertain": boxer_frames[f]["uncertain"]}
        for ident in IDENTS:
            p = raw[ident][f]
            if p is None:
                rec[ident] = None
                continue
            k, s = p
            torso = kp.torso_length(k)
            scale = frame_scales[ident][f]
            scale = None if np.isnan(scale) else float(scale)
            reliable = torso is not None and scale is not None and abs(torso / scale - 1) <= cfg.torso_tolerance
            unreliable[ident] += not reliable
            rec[ident] = {
                "kpts": [None if np.isnan(pt).any() else [round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in k],
                "scores": [round(float(v), 3) for v in s],
                "torso_px": None if torso is None else round(torso, 1),
                "scale_px": None if scale is None else round(scale, 1),
                "reliable": bool(reliable),
                "hidden": hidden[ident][f],
            }
        records.append(rec)
    summary["unreliable_frames"] = unreliable
    return records, summary


def kpts_from_record(r: dict | None) -> np.ndarray | None:
    """04_poses.jsonl entry -> (17, 2) array with NaN for masked points."""
    if r is None:
        return None
    return np.array([[np.nan, np.nan] if p is None else p for p in r["kpts"]], float)
