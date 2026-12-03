"""Person detection with rtmlib's YOLOX.

rtmlib's YOLOX.__call__ throws away the scores, but ByteTrack needs them, so we reuse its
preprocess/inference and read the raw NMS output (x1, y1, x2, y2, score) + labels ourselves.
"""

import numpy as np

PERSON_LABEL = 0


def parse_raw(dets: np.ndarray, labels: np.ndarray, ratio: float, frame_hw: tuple[int, int],
              score_thr: float) -> np.ndarray:
    """Raw YOLOX-with-NMS output -> (N, 5) float32 [x1, y1, x2, y2, score] in frame pixels."""
    dets = np.asarray(dets, dtype=np.float32).reshape(-1, 5)
    labels = np.asarray(labels).reshape(-1)
    keep = (labels == PERSON_LABEL) & (dets[:, 4] >= score_thr)
    out = dets[keep].copy()
    out[:, :4] /= ratio
    h, w = frame_hw
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    out = out[(out[:, 2] - out[:, 0] > 1) & (out[:, 3] - out[:, 1] > 1)]  # drop boxes clipped to nothing
    return out


class PersonDetector:
    def __init__(self, model: str, input_size: tuple[int, int], score_thr: float, device: str = "cpu"):
        from rtmlib import YOLOX  # deferred: loading/downloading the model is slow

        self._yolox = YOLOX(model, model_input_size=tuple(input_size), device=device)
        self.score_thr = score_thr

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        img, ratio = self._yolox.preprocess(frame)
        dets, labels = self._yolox.inference(img)
        return parse_raw(dets[0], labels[0], ratio, frame.shape[:2], self.score_thr)
