"""Labeller: session logic driven by scripted commands, CSV round trip, and the UI loop with a fake window."""

import cv2
import numpy as np
import pytest

from src import label
from src.label import KEYMAP, LabelSession, Mark, load_labels, save_labels
from tests.test_cli_tracking import two_boxer_clip


def session(n=600, fps=60.0, **kw):
    return LabelSession(n_frames=n, fps=fps, **kw)


def run(s, *cmds):
    for c in cmds:
        s.command(c)
    return s


def test_marks_are_stored_sorted_and_not_duplicated():
    s = session()
    s.frame = 100
    run(s, "right")
    s.frame = 40
    run(s, "left", "left")  # second press on the same frame is ignored
    assert s.marks == [Mark(40, "left"), Mark(100, "right")]
    assert "already marked" in s.message


def test_stepping_pauses_and_clamps_to_the_clip():
    s = run(session(n=100), "toggle")
    assert s.playing
    run(s, "back")
    assert not s.playing and s.frame == 0
    run(s, "fwd1s", "fwd1s")
    assert s.frame == 99  # 120 frames forward, clamped to the last frame
    run(s, "toggle")
    assert not s.playing  # can't play from the last frame


def test_playback_advances_and_stops_at_the_end():
    s = run(session(n=3), "toggle")
    for _ in range(5):
        s.tick()
    assert s.frame == 2 and not s.playing


def test_undo_skips_marks_already_deleted():
    s = session()
    s.frame = 10
    run(s, "left")
    s.frame = 50
    run(s, "right")
    run(s, "delete")  # removes the right at 50 (nearest)
    assert s.marks == [Mark(10, "left")]
    run(s, "undo")  # the right is gone already, so undo removes the left
    assert s.marks == []
    run(s, "undo")
    assert s.message == "nothing to undo"


def test_delete_only_reaches_marks_within_a_quarter_second():
    s = session()
    s.frame = 10
    run(s, "left")
    s.frame = 10 + 16  # 0.27 s away at 60 fps
    run(s, "delete")
    assert s.marks == [Mark(10, "left")] and "no mark" in s.message


def test_speed_steps_through_presets():
    s = session(speed=0.5)
    run(s, "faster", "faster", "faster")
    assert s.speed == 1.0
    run(s, "slower", "slower", "slower", "slower", "slower")
    assert s.speed == 0.1


def test_csv_round_trip_and_resume(tmp_path):
    p = tmp_path / "labels" / "clip.subject.csv"
    marks = [Mark(120, "right"), Mark(30, "left")]
    save_labels(p, marks, 60.0, "boxer_a", "subject")
    lines = p.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "time_s,frame,boxer,role,hand,type,target"
    assert lines[1] == "0.500,30,boxer_a,subject,left,,"
    assert load_labels(p, "boxer_a", "subject") == sorted(marks)
    assert load_labels(tmp_path / "missing.csv", "boxer_a", "subject") == []


def test_a_boxer_with_no_punches_keeps_their_name(tmp_path):
    p = tmp_path / "clip.opponent.csv"
    save_labels(p, [], 30.0, "red2", "opponent")
    assert p.read_text(encoding="utf-8").splitlines() == ["time_s,frame,boxer,role,hand,type,target", ",,red2,opponent,,,"]
    assert label.load_labels_any(p) == ("red2", [])
    assert load_labels(p, "red2", "opponent") == []
    with pytest.raises(ValueError, match="red2"):
        load_labels(p, "red", "opponent")  # still refused for someone else


def test_a_file_with_no_boxer_name_is_refused_for_evaluation(tmp_path):
    p = tmp_path / "clip.opponent.csv"
    p.write_text("time_s,frame,boxer,role,hand\n", encoding="utf-8")  # written before the name was kept
    with pytest.raises(ValueError, match="--boxer"):
        label.load_labels_any(p)


def test_resume_refuses_a_file_for_another_boxer(tmp_path):
    p = tmp_path / "clip.subject.csv"
    save_labels(p, [Mark(1, "left")], 60.0, "boxer_a", "subject")
    with pytest.raises(ValueError, match="boxer_a"):
        load_labels(p, "boxer_b", "subject")


def test_frame_source_reads_backwards_and_after_seeks(tmp_path):
    clip = two_boxer_clip(tmp_path / "c.mp4", frames=200, size=(160, 120))
    src = label.FrameSource(clip, cache=10)
    seq = [src.get(i) for i in range(30)]
    assert all(f is not None for f in seq)
    assert src.get(25) is seq[25]  # still cached
    far = src.get(5)  # evicted: needs a seek
    assert np.abs(far.astype(int) - seq[5].astype(int)).mean() < 2
    assert src.get(199) is not None and src.get(500) is None
    src.close()


def key_codes(*keys):
    inv = {}
    for code, cmd in KEYMAP.items():
        inv.setdefault(cmd, code)
    return [inv[k] if k in inv else ord(k) for k in keys]


@pytest.fixture
def fake_window(monkeypatch):
    """Replace the OpenCV window: waitKeyEx returns scripted keys, then -1 (no key) forever."""
    script, shown = [], []
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow", lambda win, img: shown.append(img))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(cv2, "waitKeyEx", lambda ms: script.pop(0) if script else ord("q"))
    return script, shown


def test_cli_labels_a_clip_end_to_end(tmp_path, fake_window, capsys):
    script, shown = fake_window
    clip = two_boxer_clip(tmp_path / "spar.mp4", frames=120)
    labels = tmp_path / "labels"
    # step to frame 3, mark L; jump 1 s, mark R; mark R again elsewhere then undo it; quit
    script += key_codes("fwd", "fwd", "fwd", "left", "fwd1s", "right", "fwd", "right", "undo", "quit")
    argv = [str(clip), "--role", "subject", "--boxer", "boxer_a", "--labels", str(labels),
            "--outputs", str(tmp_path / "o")]
    assert label.main(argv) == 0
    rows = (labels / "spar.subject.csv").read_text(encoding="utf-8").splitlines()
    assert rows[1:] == ["0.050,3,boxer_a,subject,left,,", "1.050,63,boxer_a,subject,right,,"]
    assert shown and shown[0].shape[1] == 480

    # resuming loads the two labels; a different boxer name on the same file is refused
    script += key_codes("quit")
    label.main(argv)
    assert "2 existing labels" in capsys.readouterr().out
    assert label.main([*argv[:3], "--boxer", "someone_else", *argv[5:]]) == 2


def test_cli_rejects_commas_in_boxer_name(tmp_path):
    clip = two_boxer_clip(tmp_path / "c.mp4", frames=5)
    with pytest.raises(SystemExit):
        label.main([str(clip), "--role", "subject", "--boxer", "a,b"])


# --- Punch types ---

def test_number_keys_mark_the_hand_for_the_stance():
    for stance, lead, rear in (("orthodox", "left", "right"), ("southpaw", "right", "left")):
        s = session(stance=stance)
        for i, cmd in enumerate(KEYMAP[ord(str(n))] for n in range(1, 8)):
            s.frame = 10 + 40 * i
            run(s, cmd)
        assert [m.hand for m in s.marks] == [lead, rear, lead, rear, lead, rear, rear]
        assert [m.type for m in s.marks] == ["jab", "rear_straight", "lead_hook", "rear_hook", "lead_uppercut", "rear_uppercut", "overhand"]


def test_a_number_gives_an_old_mark_its_type_instead_of_adding_one():
    s = session(stance="orthodox", marks=[Mark(100, "left"), Mark(200, "right")])
    run(s, "next_untyped")
    assert s.frame == 100
    s.frame = 105  # close is enough
    run(s, "jab")
    assert s.marks == [Mark(100, "left", "jab"), Mark(200, "right")]
    s.frame = 100
    run(s, "lead_hook")  # on the mark itself: corrects the type
    assert s.marks[0] == Mark(100, "left", "lead_hook")
    s.frame = 110
    run(s, "jab")  # a typed Punch nearby is another Punch: a fast double jab gives two marks
    assert s.marks[:2] == [Mark(100, "left", "lead_hook"), Mark(110, "left", "jab")]
    run(s, "undo", "undo", "undo")
    assert s.marks == [Mark(100, "left"), Mark(200, "right")]


def test_next_untyped_wraps_and_says_when_done():
    s = session(stance="orthodox", marks=[Mark(10, "left"), Mark(50, "left", "jab")])
    s.frame = 60
    run(s, "next_untyped")
    assert s.frame == 10
    run(s, "jab", "next_untyped")
    assert s.message == "every Punch has a type"


def test_body_is_toggled_and_numbers_need_a_stance():
    s = session(marks=[Mark(10, "left")])
    s.frame = 12
    run(s, "body")
    assert s.marks == [Mark(10, "left", "", "body")]
    run(s, "body")
    assert s.marks == [Mark(10, "left")]
    run(s, "jab")
    assert s.marks == [Mark(10, "left")] and "--stance" in s.message


def test_types_are_saved_and_older_files_still_load(tmp_path):
    p = tmp_path / "a.csv"
    marks = [Mark(3, "left", "jab"), Mark(9, "right", "rear_hook", "body"), Mark(20, "left")]
    save_labels(p, marks, 30.0, "a", "subject")
    assert load_labels(p, "a", "subject") == marks
    p.write_text("time_s,frame,boxer,role,hand\n0.1,3,a,subject,left\n", encoding="utf-8")
    assert load_labels(p, "a", "subject") == [Mark(3, "left")]
    p.write_text("time_s,frame,boxer,role,hand,type,target\n0.1,3,a,subject,left,kick,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="kick"):
        load_labels(p, "a", "subject")


def test_the_stance_given_to_the_pipeline_is_reused(tmp_path):
    p = tmp_path / "06_events.json"
    assert label._saved_stance(p, "subject") is None
    p.write_text('{"stances": {"subject": "southpaw", "opponent": null}}', encoding="utf-8")
    assert label._saved_stance(p, "subject") == "southpaw" and label._saved_stance(p, "opponent") is None


def test_evaluation_counts_found_punches_per_type(capsys):
    from src.config import Config
    from src.evaluate import Sequence, _print_types, score

    labels = [(10, "left"), (50, "right"), (90, "left")]
    s = Sequence("c", "a", "subject", 30.0, {}, labels, 0, types={(10, "left"): "jab", (50, "right"): "rear_hook"})
    r = score([s], Config(), found=[[(11, "left"), (50, "left")]])
    assert r["a"]["by_type"] == {"jab": [1, 1], "rear_hook": [0, 1]}
    _print_types(r)
    assert "jab 1/1, rear hook 0/1" in capsys.readouterr().out
