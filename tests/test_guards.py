"""Guard styles: a hand that is meant to be low is never called dropped, and the other hand still is."""

import pytest

from src.coach_report import render
from src.config import Config
from src.events import find_events
from src.features import build_features
from src.guards import GUARDS, dropping_hand, low_hands
from src.render import event_annotations
from src.report import build_stats
from src.run import main as run_main
from src.stats import BY_STYLE
from tests.test_events import CFG, DROPPED, SCALE, jab_angles, records, scripted
from tests.test_report import _inputs


def test_each_style_names_the_right_hand_for_the_stance():
    assert low_hands("half-guard", "left") == ("left",) and low_hands("lead-low", "right") == ("right",)
    assert low_hands("high", None) == low_hands(None, None) == ()
    with pytest.raises(ValueError, match="Stance"):
        low_hands("half-guard", None)
    with pytest.raises(ValueError, match="unknown"):
        low_hands("crab", "left")
    assert dropping_hand("return_drop", "left") == "left" and dropping_hand("opposite_drop", "left") == "right"


def punches(left, right, guard, stance="orthodox"):
    frames = scripted(left=left, right=right)
    poses, boxers = records(frames)
    feats = build_features(poses, boxers, {i: SCALE for i in ("subject", "opponent")}, CFG)
    ev = find_events(feats, 60, CFG, stance, [{"round": 1, "start_s": 0.0, "end_s": 2.0}], {"subject": guard})
    return ev, ev["boxers"]["subject"]["punches"], poses


def low_jab(f):
    """A jab thrown from, and brought back to, a low lead hand."""
    return jab_angles(f) if 30 <= f <= 47 else DROPPED


def test_a_low_lead_hand_is_a_drop_unless_the_style_keeps_it_low():
    _, (p,), _ = punches(low_jab, None, None)
    assert p["return_drop"] is True
    for guard in ("lead-low", "half-guard"):
        ev, (p,), poses = punches(low_jab, None, guard)
        assert p["return_drop"] is None and p["opposite_drop"] is False
        labels = [text for items in event_annotations(ev, poses, 60, 0.5).values() for text, _, _ in items]
        assert labels and not any("DROP" in t for t in labels)
    _, (p,), _ = punches(low_jab, None, "high")
    assert p["return_drop"] is True


def test_the_rear_hand_is_still_checked_in_a_half_guard():
    _, (p,), _ = punches(low_jab, lambda f: DROPPED, "half-guard")
    assert p["return_drop"] is None and p["opposite_drop"] is True


def test_the_lead_hand_low_during_a_rear_punch_is_style_too():
    _, (p,), _ = punches(lambda f: DROPPED, jab_angles, "half-guard")
    assert p["hand"] == "right" and p["opposite_drop"] is None and p["return_drop"] is False


def _stats(low, guard):
    meta, events, features, ps = _inputs()
    meta["video"]["duration_s"] = 100.0
    for f in features:
        f["subject"]["left"]["guard_down"] = True
    events["guards"] = {"subject": guard, "opponent": None}
    events["stances"] = {"subject": "orthodox", "opponent": "orthodox"}
    events["boxers"]["subject"]["low_by_style"] = low
    return events, build_stats(meta, events, features, ps, Config()), meta


def test_report_never_flags_a_hand_that_is_low_by_style_and_says_why():
    events, s, meta = _stats(["left"], "half-guard")
    habits = s["boxers"]["subject"]["habits"]
    assert habits["return_drop"]["left"]["status"] == habits["opposite_drop"]["right"]["status"] == BY_STYLE
    assert habits["return_drop"]["right"]["status"] != BY_STYLE and habits["opposite_drop"]["left"]["status"] != BY_STYLE
    assert s["flags"] == [] and s["boxers"]["subject"]["ask_style"] == []
    html = render(events, s, meta, "clip", None)
    assert html.count("Low by style") == 2 and "meant to be low in the Half guard style" in html
    assert "<td>low by style</td>" in html


def test_a_hand_that_is_mostly_low_asks_about_the_style_only_when_none_was_given():
    events, s, meta = _stats([], None)
    assert s["boxers"]["subject"]["ask_style"] == ["left"]
    assert "run the clip again with --guard" in render(events, s, meta, "clip", None)
    events, s, meta = _stats([], "high")
    assert s["boxers"]["subject"]["ask_style"] == []


def test_cli_needs_the_stance_with_a_guard_style(tmp_path, capsys):
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"")
    with pytest.raises(SystemExit):
        run_main([str(clip), "--guard", "half-guard"])
    assert "--guard needs --stance" in capsys.readouterr().err
    assert all(g.about and g.label and g.source and "rear" not in g.low for g in GUARDS.values())
