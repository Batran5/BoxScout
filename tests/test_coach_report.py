"""The coach's page: plain-words verdicts, nothing claimed beyond the Flag gate, and a video browsers can play."""

import shutil

import pytest

from src import coach_report
from src.coach_report import clock, render, verdict, write_report
from src.config import Config
from src.report import build_stats
from src.stats import BLOCKED, FLAGGED, NO_EVIDENCE, NO_VISIBILITY, NOT_ABOVE_USUAL, NOT_FLAGGED
from src.video import probe
from tests.test_report import _inputs, _video

META = {"fps": 30.0, "duration_s": 100.0}


def page(warnings=(), name="clip", video="08_report.mp4", stance="orthodox"):
    meta, events, features, ps = _inputs(warnings=list(warnings))
    meta["video"] = {**META, **meta["video"]}
    events["stances"] = {"subject": stance, "opponent": stance}
    stats = build_stats(meta, events, features, ps, Config())
    return render(events, stats, meta, name, video), stats


def test_every_gate_status_has_a_verdict():
    gates = {"flag_min_n": 30, "flag_min_coverage": 0.6}
    entry = {"pooled": {"n": 12}, "usual": {"n": 12}, "coverage": 0.48}
    seen = {s: verdict("return_drop", {**entry, "status": s}, gates)
            for s in (FLAGGED, BLOCKED, NO_VISIBILITY, NO_EVIDENCE, NOT_ABOVE_USUAL, NOT_FLAGGED)}
    assert "48%" in seen[NO_VISIBILITY][2] and "60%" in seen[NO_VISIBILITY][2]
    assert "12" in seen[NO_EVIDENCE][2] and "30" in seen[NO_EVIDENCE][2]
    assert [s for s, v in seen.items() if v[1] == "Flag"] == [FLAGGED]
    with pytest.raises(ValueError):
        verdict("return_drop", {**entry, "status": "new"}, gates)


def test_too_few_quiet_moments_reports_the_smaller_count():
    v = verdict("return_drop", {"status": NO_EVIDENCE, "pooled": {"n": 40}, "usual": {"n": 9}, "coverage": 0.9},
                {"flag_min_n": 30, "flag_min_coverage": 0.6})
    assert v[2].startswith("9 ")


def test_a_flag_is_shown_and_broken_footage_takes_it_away():
    good, stats = page()
    assert len(stats["flags"]) == 1 and "1 Flag in this clip" in good and 'class="habit flag"' in good
    bad, stats = page(warnings=["fps<50"])
    assert stats["flags"] == [] and "No Flags in this clip" in bad and 'class="habit flag"' not in bad
    assert "fewer than 50 frames per second" in bad and "Not confirmed" in bad


def test_each_punch_is_on_the_page_once_per_view_and_numbers_match_the_stats():
    html, stats = page()
    n = sum(stats["boxers"]["subject"]["punches"][h]["pooled"] for h in ("left", "right"))
    assert html.count('class="p" ') == html.count('class="t" ') == n
    p = stats["boxers"]["subject"]["habits"]["return_drop"]["left"]["pooled"]
    assert f"<b>{p['yes']} of {p['n']}</b>" in html


def test_the_opposite_drop_row_names_the_hand_that_drops():
    html, _ = page()
    assert "Rear hand (right) goes low while the other hand punches" in html
    assert "Lead hand (left) stays low after its own Punch" in html


def test_clip_names_are_escaped_and_the_page_needs_no_network():
    html, _ = page(name="<img src=x>&")
    assert "<img" not in html and "&lt;img src=x&gt;&amp;" in html
    assert "http://" not in html and "https://" not in html


def test_no_stance_and_no_video_are_said():
    html, _ = page(video=None, stance=None)
    assert "<video" not in html and "ffmpeg isn't installed" in html
    assert "No Stance was given" in html and "Left hand stays low" in html


def test_clock_never_shows_sixty_seconds():
    assert [clock(t) for t in (0, 59.94, 59.96, 125.3)] == ["0:00.0", "0:59.9", "1:00.0", "2:05.3"]


def _write(tmp_path, key="a"):
    meta, events, features, ps = _inputs()
    meta["video"] = {**META, **meta["video"]}
    events["cache_key"] = {"k": key}
    stats = build_stats(meta, events, features, ps, Config())
    return write_report(events, stats, meta, "clip", tmp_path / "in.mp4", tmp_path / "r.html", tmp_path / "r.mp4")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_video_is_playable_and_only_remade_when_the_events_change(tmp_path, monkeypatch):
    _video(tmp_path / "in.mp4", 20)
    assert _write(tmp_path)
    assert probe(tmp_path / "r.mp4").frame_count == 20 and b"avc1" in (tmp_path / "r.mp4").read_bytes()
    calls = []
    monkeypatch.setattr(coach_report, "web_video", lambda a, b: calls.append(1) or True)
    assert _write(tmp_path) and calls == []
    assert _write(tmp_path, key="b") and calls == [1]


def test_without_ffmpeg_the_page_is_still_written(tmp_path, monkeypatch):
    monkeypatch.setattr(coach_report.shutil, "which", lambda _: None)
    assert not _write(tmp_path)
    assert "ffmpeg isn't installed" in (tmp_path / "r.html").read_text(encoding="utf-8")
