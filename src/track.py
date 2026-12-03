"""ByteTrack (Zhang et al., 2022), written for a handful of people in a fixed-camera gym clip.

Each frame:
  1. Predict every confirmed or lost track forward with a constant-velocity Kalman filter.
  2. Match them to high-score detections (IoU x score).
  3. Match the confirmed tracks still unmatched to low-score detections. This keeps boxers
     alive through blur and partial occlusion, which is ByteTrack's key idea.
  4. Match tentative tracks to the remaining high detections; a second hit confirms them.
  5. Start tentative tracks from leftover detections with a confident enough score.
  6. Drop lost tracks once they've been missing longer than the buffer.
IDs are assigned on confirmation, so one-frame false positives never use up an ID.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

# --- Kalman filter on (cx, cy, aspect, h) + velocities, constants from the ByteTrack reference ---
_W_POS, _W_VEL = 1 / 20, 1 / 160
_F = np.eye(8)
_F[:4, 4:] = np.eye(4)
_H = np.eye(4, 8)


def xyxy_to_xyah(b: np.ndarray) -> np.ndarray:
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / h, h])


def xyah_to_xyxy(m: np.ndarray) -> np.ndarray:
    cx, cy, a, h = m[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def kf_initiate(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = z[3]
    std = [2 * _W_POS * h, 2 * _W_POS * h, 1e-2, 2 * _W_POS * h,
           10 * _W_VEL * h, 10 * _W_VEL * h, 1e-5, 10 * _W_VEL * h]
    return np.r_[z, np.zeros(4)], np.diag(np.square(std))


def kf_predict(mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = mean[3]
    std = [_W_POS * h, _W_POS * h, 1e-2, _W_POS * h, _W_VEL * h, _W_VEL * h, 1e-5, _W_VEL * h]
    return _F @ mean, _F @ cov @ _F.T + np.diag(np.square(std))


def kf_update(mean: np.ndarray, cov: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = mean[3]
    r = np.diag(np.square([_W_POS * h, _W_POS * h, 1e-1, _W_POS * h]))
    s = _H @ cov @ _H.T + r
    k = np.linalg.solve(s, _H @ cov).T  # = cov H^T S^-1 (S symmetric)
    mean = mean + k @ (z - _H @ mean)
    cov = cov - k @ s @ k.T
    return mean, cov


# --- association ---
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(cost: np.ndarray, thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian assignment; pairs costing more than thresh are rejected."""
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return [], list(range(rows)), list(range(cols))
    r, c = linear_sum_assignment(cost)
    pairs = [(i, j) for i, j in zip(r, c) if cost[i, j] <= thresh]
    mr = {i for i, _ in pairs}
    mc = {j for _, j in pairs}
    return pairs, [i for i in range(rows) if i not in mr], [j for j in range(cols) if j not in mc]


@dataclass
class _Track:
    mean: np.ndarray
    cov: np.ndarray
    box: np.ndarray  # last matched detection box (more accurate than the KF state for drawing/pose)
    score: float
    last_frame: int
    id: int | None = None  # set on confirmation
    lost: bool = False
    hits: int = 1

    def predicted_box(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean)

    def update(self, det: np.ndarray, frame: int):
        self.mean, self.cov = kf_update(self.mean, self.cov, xyxy_to_xyah(det[:4]))
        self.box, self.score, self.last_frame = det[:4].copy(), float(det[4]), frame
        self.lost = False
        self.hits += 1


@dataclass
class ByteTracker:
    fps: float
    high_thr: float = 0.5
    new_thr: float = 0.6
    match_thr: float = 0.8
    low_match_thr: float = 0.5
    tentative_match_thr: float = 0.7
    buffer_s: float = 1.0
    low_thr: float = 0.1
    _tracks: list[_Track] = field(default_factory=list)
    _next_id: int = 1
    _frame: int = -1

    @property
    def buffer_frames(self) -> int:
        return max(1, round(self.buffer_s * self.fps))

    def _confirm(self, t: _Track):
        if t.id is None:
            t.id = self._next_id
            self._next_id += 1

    @staticmethod
    def _cost(tracks: list[_Track], dets: np.ndarray, fuse_score: bool = True) -> np.ndarray:
        if not tracks or len(dets) == 0:
            return np.zeros((len(tracks), len(dets)))
        iou = iou_matrix(np.array([t.predicted_box() for t in tracks]), dets[:, :4])
        # Score fusion (as in the ByteTrack reference) for high-score passes only; the low-score
        # pass uses plain IoU, otherwise a 0.3-score box could never get under its threshold.
        return 1 - (iou * dets[None, :, 4] if fuse_score else iou)

    def update(self, dets: np.ndarray) -> list[dict]:
        """dets: (N, 5) [x1, y1, x2, y2, score]. Returns the confirmed tracks seen this frame."""
        self._frame += 1
        f = self._frame
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
        high = dets[dets[:, 4] >= self.high_thr]
        low = dets[(dets[:, 4] >= self.low_thr) & (dets[:, 4] < self.high_thr)]

        for t in self._tracks:
            t.mean, t.cov = kf_predict(t.mean, t.cov)

        confirmed = [t for t in self._tracks if t.id is not None]
        tentative = [t for t in self._tracks if t.id is None]

        # 1st pass: confirmed (incl. lost) vs high
        pairs, um_tracks, um_high = match(self._cost(confirmed, high), self.match_thr)
        for i, j in pairs:
            confirmed[i].update(high[j], f)

        # 2nd pass: still-unmatched, currently-visible tracks vs low
        visible = [confirmed[i] for i in um_tracks if not confirmed[i].lost]
        pairs, um_vis, _ = match(self._cost(visible, low, fuse_score=False), self.low_match_thr)
        for i, j in pairs:
            visible[i].update(low[j], f)
        for i in um_vis:
            visible[i].lost = True

        # tentative vs remaining high: a second hit confirms, a miss deletes
        rest = high[um_high]
        pairs, um_tent, um_rest = match(self._cost(tentative, rest), self.tentative_match_thr)
        for i, j in pairs:
            tentative[i].update(rest[j], f)
            self._confirm(tentative[i])
        dead = {id(tentative[i]) for i in um_tent}

        # new tentative tracks (confirmed immediately on the very first frame, like ByteTrack)
        for j in um_rest:
            d = rest[j]
            if d[4] < self.new_thr:
                continue
            mean, cov = kf_initiate(xyxy_to_xyah(d[:4]))
            t = _Track(mean, cov, d[:4].copy(), float(d[4]), f)
            if f == 0:
                self._confirm(t)
            self._tracks.append(t)

        self._tracks = [
            t for t in self._tracks
            if id(t) not in dead and f - t.last_frame <= self.buffer_frames
        ]

        return [
            {"id": t.id, "box": [round(float(v), 1) for v in t.box], "score": round(t.score, 3)}
            for t in self._tracks
            if t.id is not None and t.last_frame == f
        ]


def summarize(frames: list[list[dict]]) -> dict[str, dict]:
    """Per-track first/last frame and frame count, so you can pick the Subject/Opponent IDs."""
    out: dict[int, dict] = {}
    for f, tracks in enumerate(frames):
        for t in tracks:
            s = out.setdefault(t["id"], {"first_frame": f, "last_frame": f, "n_frames": 0})
            s["last_frame"] = f
            s["n_frames"] += 1
    return {str(k): out[k] for k in sorted(out)}
