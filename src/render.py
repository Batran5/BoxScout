"""Overlay drawing. Colours are fixed per ID so the same person keeps one colour across a video."""

import cv2
import numpy as np


def id_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic, well-spread BGR colour per ID (golden-ratio hue steps)."""
    hue = int((track_id * 0.618033988749895 % 1.0) * 179)
    hsv = np.uint8([[[hue, 220, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_tracks(frame: np.ndarray, tracks: list[dict]) -> np.ndarray:
    out = frame.copy()
    for t in tracks:
        x1, y1, x2, y2 = (int(round(v)) for v in t["box"])
        c = id_color(t["id"])
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        label = f"ID {t['id']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y1, th + 6)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 6, ty), c, -1)
        cv2.putText(out, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def draw_frame_index(frame: np.ndarray, idx: int, fps: float) -> np.ndarray:
    """Frame number + timestamp in the corner, so a moment in the overlay can be found in the JSON."""
    label = f"f{idx}  {idx / fps:7.2f}s"
    cv2.putText(frame, label, (8, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, label, (8, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


IDENTITY_COLORS = {"subject": (80, 220, 80), "opponent": (0, 140, 255)}  # BGR: green, orange
IDENTITY_LABELS = {"subject": "SUBJECT", "opponent": "OPPONENT"}


def draw_skeleton(frame: np.ndarray, kpts: np.ndarray, color: tuple[int, int, int], dim: bool = False) -> np.ndarray:
    """Draw a COCO-17 skeleton in place. NaN (masked) points and their bones are skipped, never guessed.
    dim=True draws thin lines (frame marked unreliable)."""
    from src.keypoints import SKELETON

    t = 1 if dim else 3
    for a, b in SKELETON:
        pa, pb = kpts[a], kpts[b]
        if np.isnan(pa).any() or np.isnan(pb).any():
            continue
        cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, t, cv2.LINE_AA)
    for p in kpts:
        if not np.isnan(p).any():
            cv2.circle(frame, (int(p[0]), int(p[1])), 2 if dim else 4, (255, 255, 255), -1, cv2.LINE_AA)
    return frame


def draw_poses(frame: np.ndarray, boxer_rec: dict, pose_rec: dict) -> np.ndarray:
    """Identity boxes (03 style) plus each boxer's skeleton in their identity colour."""
    from src.pose import kpts_from_record

    out = draw_identities(frame, boxer_rec)
    for ident in ("subject", "opponent"):
        r = pose_rec.get(ident)
        k = kpts_from_record(r)
        if k is not None:
            draw_skeleton(out, k, IDENTITY_COLORS[ident], dim=not r["reliable"])
    return out


def draw_identities(frame: np.ndarray, rec: dict) -> np.ndarray:
    """Subject/Opponent boxes. Identity-uncertain frames are greyed out with a banner."""
    out = frame.copy()
    uncertain = rec.get("uncertain", False)
    for ident in ("subject", "opponent"):
        box = rec.get(ident)
        if box is None:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        c = (150, 150, 150) if uncertain else IDENTITY_COLORS[ident]
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 3)
        tid = rec.get("track_ids", {}).get(ident)
        label = f"{IDENTITY_LABELS[ident]} (t{tid})" if tid is not None else IDENTITY_LABELS[ident]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y1, th + 6)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 6, ty), c, -1)
        cv2.putText(out, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    if uncertain:
        out = cv2.addWeighted(out, 0.6, np.full_like(out, 128), 0.4, 0)
        cv2.putText(out, "IDENTITY UNCERTAIN", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, "IDENTITY UNCERTAIN", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return out


def event_annotations(events: dict, poses: list[dict], fps: float, return_window_s: float) -> dict[int, list]:
    """06_events.json -> {frame: [(text, colour, wrist_xy or None)]} for the events overlay."""
    from src.keypoints import IDX

    ann: dict[int, list] = {}
    for ident, data in events["boxers"].items():
        c = IDENTITY_COLORS[ident]
        for p in data["punches"]:
            tag = f"{IDENTITY_LABELS[ident]} {p['hand'].upper()}{' (' + p['role'] + ')' if p['role'] else ''} PUNCH"
            other = "right" if p["hand"] == "left" else "left"
            for f in range(p["start"], p["end"] + 1):
                r = poses[f].get(ident) if f < len(poses) else None
                w = r["kpts"][IDX[f"{p['hand']}_wrist"]] if r else None
                ann.setdefault(f, []).append((tag, c, w))
                if p["opposite_drop"]:
                    ow = r["kpts"][IDX[f"{other}_wrist"]] if r else None
                    ann[f].append((f"  {other} hand: OPPOSITE DROP", (0, 0, 255), ow))
            if p["return_drop"]:
                for f in range(p["end"] + 1, p["end"] + 1 + round(return_window_s * fps)):
                    ann.setdefault(f, []).append((f"{IDENTITY_LABELS[ident]} {p['hand']}: RETURN DROP", (0, 0, 255), None))
    return ann


def draw_events(frame: np.ndarray, items: list) -> np.ndarray:
    """Event labels top-left (below the uncertainty banner) and a ring on each involved wrist."""
    for i, (text, colour, wrist) in enumerate(items):
        y = 70 + 28 * i
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
        if wrist is not None:
            cv2.circle(frame, (int(wrist[0]), int(wrist[1])), 14, colour, 3, cv2.LINE_AA)
    return frame
