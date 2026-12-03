import numpy as np
import pytest

from src.detect import parse_raw
from src.track import ByteTracker, iou_matrix, kf_initiate, kf_predict, kf_update, summarize, xyah_to_xyxy, xyxy_to_xyah


def box(cx, cy, w=60, h=160, score=0.9):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score]


def run(tracker, frames):
    return [tracker.update(np.array(d, dtype=float).reshape(-1, 5)) for d in frames]


def ids(out_frame):
    return sorted(t["id"] for t in out_frame)


# --- geometry / Kalman ---

def test_xyah_round_trip():
    b = np.array([10.0, 20.0, 70.0, 180.0])
    assert np.allclose(xyah_to_xyxy(xyxy_to_xyah(b)), b)


def test_iou_matrix_known_values():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert np.allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])


def test_kalman_learns_constant_velocity():
    mean, cov = kf_initiate(np.array([100.0, 200.0, 0.4, 160.0]))
    for k in range(1, 30):
        mean, cov = kf_predict(mean, cov)
        mean, cov = kf_update(mean, cov, np.array([100.0 + 5 * k, 200.0, 0.4, 160.0]))
    assert mean[4] == pytest.approx(5.0, abs=0.3)  # vx
    mean, _ = kf_predict(mean, cov)
    assert mean[0] == pytest.approx(100 + 5 * 30, abs=2)


# --- tracker behaviour ---

def test_two_people_keep_their_ids():
    frames = [[box(200 + 2 * f, 300), box(500 - 2 * f, 300)] for f in range(60)]
    out = run(ByteTracker(fps=30), frames)
    assert all(ids(o) == [1, 2] for o in out)
    left = [next(t for t in o if t["box"][0] < 350)["id"] for o in out[:20]]
    assert len(set(left)) == 1


def test_short_gap_keeps_id_long_gap_gets_new_id():
    fps = 30
    seq = [[box(300, 300)]] * 10 + [[]] * 20 + [[box(300, 300)]] * 5  # 20-frame gap < 1 s buffer
    out = run(ByteTracker(fps=fps), seq)
    assert ids(out[-1]) == [1]

    seq = [[box(300, 300)]] * 10 + [[]] * 40 + [[box(300, 300)]] * 5  # 40-frame gap > buffer
    out = run(ByteTracker(fps=fps), seq)
    assert ids(out[-1]) == [2]


def test_low_score_detection_keeps_track_alive():
    """ByteTrack's second pass: a blurred boxer (score 0.3) stays the same ID."""
    seq = [[box(300 + f, 300)] for f in range(10)]
    seq += [[box(310 + f, 300, score=0.3)] for f in range(10)]
    seq += [[box(320 + f, 300)] for f in range(10)]
    out = run(ByteTracker(fps=30), seq)
    assert all(ids(o) == [1] for o in out)


def test_one_frame_false_positive_never_gets_an_id():
    seq = [[box(200, 300)]] * 5 + [[box(200, 300), box(600, 100)]] + [[box(200, 300)]] * 5
    out = run(ByteTracker(fps=30), seq)
    assert all(ids(o) == [1] for o in out)
    assert summarize(out).keys() == {"1"}


def test_new_person_confirmed_on_second_hit():
    seq = [[box(200, 300)]] * 3 + [[box(200, 300), box(600, 300)]] * 3
    out = run(ByteTracker(fps=30), seq)
    assert ids(out[3]) == [1]  # first sighting: tentative, not reported
    assert ids(out[4]) == [1, 2]


def test_crossing_paths_keep_ids():
    """Boxers circling past each other: velocity in the Kalman filter carries IDs through the overlap."""
    frames = [[box(200 + 6 * f, 300), box(500 - 6 * f, 300)] for f in range(50)]
    out = run(ByteTracker(fps=30), frames)
    first_left_id = next(t for t in out[0] if t["box"][0] < 350)["id"]
    last_right = next(t for t in out[-1] if t["box"][0] > 350)["id"]
    assert first_left_id == last_right


def test_summarize():
    frames = [[{"id": 1}], [{"id": 1}, {"id": 2}], [], [{"id": 2}]]
    assert summarize(frames) == {
        "1": {"first_frame": 0, "last_frame": 1, "n_frames": 2},
        "2": {"first_frame": 1, "last_frame": 3, "n_frames": 2},
    }


# --- detector output parsing ---

def test_parse_raw_filters_scales_and_clips():
    dets = np.array([
        [10, 10, 50, 90, 0.9],     # person, kept
        [0, 0, 20, 20, 0.05],      # below score threshold
        [30, 30, 60, 60, 0.8],     # not a person (label 1)
        [300, 10, 400, 90, 0.7],   # runs off the right edge -> clipped
    ], np.float32)
    labels = np.array([0, 0, 1, 0])
    out = parse_raw(dets, labels, ratio=0.5, frame_hw=(200, 700), score_thr=0.1)
    assert out.shape == (2, 5)
    assert np.allclose(out[0], [20, 20, 100, 180, 0.9])
    assert out[1, 2] == 700  # 800 clipped to width


def test_parse_raw_empty():
    assert parse_raw(np.zeros((0, 5)), np.zeros(0), 1.0, (100, 100), 0.1).shape == (0, 5)
