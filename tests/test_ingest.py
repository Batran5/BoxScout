import cv2
import numpy as np
import pytest

from src.artifacts import ClipArtifacts
from src.config import Config
from src.run import main, parse_rounds, parse_timestamp, protocol_warnings
from src.video import VideoMeta, probe


def make_clip(path, fps=60, frames=30, size=(160, 120)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        img = np.zeros((size[1], size[0], 3), np.uint8)
        cv2.circle(img, (10 + i * 4, 60), 8, (255, 255, 255), -1)
        w.write(img)
    w.release()
    return path


@pytest.mark.parametrize("s,expected", [("0:00", 0), ("3:00", 180), ("1:02:03", 3723), ("90", 90), ("0:30.5", 30.5)])
def test_parse_timestamp(s, expected):
    assert parse_timestamp(s) == expected


@pytest.mark.parametrize("bad", ["", "1::2", "a:b", "1:2:3:4"])
def test_parse_timestamp_rejects(bad):
    with pytest.raises(ValueError):
        parse_timestamp(bad)


def test_rounds_default_is_whole_clip():
    assert parse_rounds(None, 95.0) == [{"round": 1, "start_s": 0.0, "end_s": 95.0}]


def test_rounds_parsed_in_order():
    r = parse_rounds("0:00-3:00,4:00-7:00", 430)
    assert [(x["round"], x["start_s"], x["end_s"]) for x in r] == [(1, 0, 180), (2, 240, 420)]


@pytest.mark.parametrize("spec", ["3:00-1:00", "0:00-3:00,2:00-4:00", "0:00-9:00", "0:00", "0-1-2"])
def test_rounds_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        parse_rounds(spec, 300)


def test_protocol_warning_on_low_fps():
    cfg = Config()
    low = VideoMeta("x", 30.0, 300, 1920, 1080)
    ok = VideoMeta("x", 60.0, 600, 1920, 1080)
    assert protocol_warnings(low, cfg) == ["fps<50"]
    assert protocol_warnings(ok, cfg) == []


def test_cli_writes_meta_and_reencoded_copy(tmp_path):
    clip = make_clip(tmp_path / "spar.mp4", fps=30, frames=30)
    out = tmp_path / "outputs"
    assert main([str(clip), "--outputs", str(out)]) == 0

    art = ClipArtifacts(clip, out)
    meta = art.read_json("00_meta.json")
    assert meta["frames_decoded"] == 30
    assert meta["video"]["fps"] == pytest.approx(30)
    assert meta["rounds"] == [{"round": 1, "start_s": 0.0, "end_s": 1.0}]
    assert meta["protocol_warnings"] == ["fps<50"]
    assert probe(art.path("00_reencoded.mp4")).frame_count == 30


def test_cli_uses_cache_unless_forced(tmp_path, capsys):
    clip = make_clip(tmp_path / "spar.mp4")
    out = tmp_path / "outputs"
    main([str(clip), "--outputs", str(out)])
    capsys.readouterr()
    main([str(clip), "--outputs", str(out)])
    assert "cached" in capsys.readouterr().out
    main([str(clip), "--outputs", str(out), "--force"])
    assert "cached" not in capsys.readouterr().out


def test_cli_changed_rounds_refresh_cached_meta(tmp_path, capsys):
    clip = make_clip(tmp_path / "spar.mp4", fps=60, frames=120)
    out = tmp_path / "outputs"
    main([str(clip), "--outputs", str(out), "--rounds", "0:00-0:01,0:01-0:02"])
    capsys.readouterr()
    main([str(clip), "--outputs", str(out)])
    assert "rounds updated" in capsys.readouterr().out
    assert ClipArtifacts(clip, out).read_json("00_meta.json")["rounds"] == [
        {"round": 1, "start_s": 0.0, "end_s": 2.0}
    ]


def test_cli_bad_rounds_fails_cleanly(tmp_path):
    clip = make_clip(tmp_path / "spar.mp4")
    assert main([str(clip), "--outputs", str(tmp_path / "o"), "--rounds", "0:00-9:00"]) == 2
    assert not (tmp_path / "o" / "spar" / "00_meta.json").exists()
