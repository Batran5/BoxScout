import cv2
import numpy as np
import pytest

import src.run


class BlobDetector:
    """Stand-in for the YOLOX person detector: every bright blob in the frame is a 'person' (score 0.9)."""

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h >= 20:
                boxes.append([x, y, x + w, y + h, 0.9])
        return np.array(boxes, dtype=np.float32).reshape(-1, 5)


@pytest.fixture(autouse=True)
def fake_detector(request, monkeypatch):
    if request.node.get_closest_marker("slow"):
        return  # slow tests use the real model
    monkeypatch.setattr(src.run, "make_detector", lambda cfg, device: BlobDetector())
