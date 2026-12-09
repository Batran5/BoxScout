"""Video reading/writing with OpenCV."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMeta:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0

    def to_dict(self) -> dict:
        return {**asdict(self), "duration_s": round(self.duration_s, 3)}


def _open(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    return cap


def probe(path: Path) -> VideoMeta:
    cap = _open(path)
    try:
        meta = VideoMeta(
            path=str(path),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()
    if meta.fps <= 0 or meta.frame_count <= 0:
        raise ValueError(f"video has no readable frames or fps: {path}")
    return meta


def iter_frames(path: Path) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame) until the stream ends."""
    cap = _open(path)
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield i, frame
            i += 1
    finally:
        cap.release()


@contextmanager
def video_writer(path: Path, fps: float, size: tuple[int, int]):
    """Context manager yielding a cv2.VideoWriter for an .mp4 (size = (width, height))."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise ValueError(f"cannot write video: {path}")
    try:
        yield writer
    finally:
        writer.release()


def cut_clip(src: Path, dst: Path, start: int, end: int, fps: float):
    """Copy frames start..end (inclusive) of src into a new .mp4 at dst."""
    cap = _open(Path(src))
    try:
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        with video_writer(dst, fps, size) as w:
            for _ in range(start, end + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                w.write(frame)
    finally:
        cap.release()
