import cv2
import numpy as np
import pytest

from src.artifacts import ClipArtifacts
from src.run import main
from src.video import probe


def two_boxer_clip(path, fps=60, frames=90, size=(480, 240)):
    """Two white 'boxers' moving towards each other and back, never fully overlapping."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for f in range(frames):
        img = np.zeros((size[1], size[0], 3), np.uint8)
        d = int(60 * np.sin(np.pi * f / frames))
        cv2.rectangle(img, (80 + d, 60), (120 + d, 200), (255, 255, 255), -1)
        cv2.rectangle(img, (360 - d, 60), (400 - d, 200), (255, 255, 255), -1)
        w.write(img)
    w.release()
    return path


def test_pipeline_writes_detections_tracks_and_overlay(tmp_path):
    clip = two_boxer_clip(tmp_path / "spar.mp4")
    out = tmp_path / "outputs"
    assert main([str(clip), "--outputs", str(out)]) == 0
    art = ClipArtifacts(clip, out)

    dets = art.read_json("01_detections.json")["frames"]
    assert len(dets) == 90 and all(len(d) == 2 for d in dets)

    tracks = art.read_json("02_tracks.json")
    assert set(tracks["tracks"]) == {"1", "2"}
    assert all(s["n_frames"] == 90 for s in tracks["tracks"].values())
    assert probe(art.path("02_tracks.mp4")).frame_count == 90


def test_downstream_stages_rerun_when_upstream_reruns(tmp_path, capsys):
    clip = two_boxer_clip(tmp_path / "spar.mp4", frames=30)
    out = tmp_path / "outputs"
    main([str(clip), "--outputs", str(out)])
    capsys.readouterr()

    main([str(clip), "--outputs", str(out)])
    log = capsys.readouterr().out
    assert "[detect] cached" in log and "[track] cached" in log

    ClipArtifacts(clip, out).path("01_detections.json").unlink()
    main([str(clip), "--outputs", str(out)])
    log = capsys.readouterr().out
    assert "[detect] cached" not in log and "[track] cached" not in log


@pytest.mark.slow
def test_real_detector_runs_end_to_end(tmp_path):
    """Downloads YOLOX-tiny on first run. Synthetic clip has no people, so we only check the plumbing."""
    clip = two_boxer_clip(tmp_path / "spar.mp4", frames=10)
    assert main([str(clip), "--outputs", str(tmp_path / "o")]) == 0
    art = ClipArtifacts(clip, tmp_path / "o")
    assert len(art.read_json("01_detections.json")["frames"]) == 10
    assert art.exists("02_tracks.json", "02_tracks.mp4")


def test_switching_detector_reruns_detection(tmp_path, capsys):
    clip = two_boxer_clip(tmp_path / "spar.mp4", frames=20)
    out = tmp_path / "outputs"
    main([str(clip), "--outputs", str(out)])
    assert ClipArtifacts(clip, out).read_json("01_detections.json")["model"] == "tiny"
    capsys.readouterr()
    main([str(clip), "--outputs", str(out), "--det", "m"])
    log = capsys.readouterr().out
    assert "re-running with 'm'" in log and "[track] cached" not in log
    assert ClipArtifacts(clip, out).read_json("01_detections.json")["model"] == "m"
