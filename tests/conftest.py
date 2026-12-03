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


def stick_figure(box) -> np.ndarray:
    """An upright COCO-17 skeleton filling an xyxy box (person facing the camera)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    rel = [(0, .05), (-.05, .03), (.05, .03), (-.1, .05), (.1, .05),  # face
           (-.2, .2), (.2, .2), (-.3, .35), (.3, .35), (-.3, .5), (.3, .5),  # shoulders, elbows, wrists
           (-.12, .55), (.12, .55), (-.12, .75), (.12, .75), (-.12, .95), (.12, .95)]  # hips, knees, ankles
    # COCO left = the person's left = image right when facing the camera
    return np.array([[cx - dx * w, y1 + dy * h] for dx, dy in rel], float)


class StickPose:
    """Stand-in for RTMPose: an upright stick figure in every box, all keypoints confident."""

    def __call__(self, frame, boxes):
        k = np.stack([stick_figure(b) for b in boxes]) if boxes else np.zeros((0, 17, 2))
        return k, np.full(k.shape[:2], 0.9)


@pytest.fixture(autouse=True)
def fake_models(request, monkeypatch):
    if request.node.get_closest_marker("slow"):
        return  # slow tests use the real models
    monkeypatch.setattr(src.run, "make_detector", lambda cfg, device: BlobDetector())
    monkeypatch.setattr(src.run, "make_pose_estimator", lambda cfg, device: StickPose())
