"""The trained Punch model on scripted boxers: what it reads, what it may see in training, and how it plugs in."""

import json

import numpy as np
import pytest

from src import punch_model
from src.config import Config
from src.evaluate import main as evaluate_main
from src.events import find_events, model_windows
from src.features import HANDS, IDENTS, build_features, hand_series
from src.keypoints import IDX
from src.label import Mark, save_labels
from tests.test_events import SCALE, jab_angles, records, scripted, skeleton

CFG = Config(punch_rule="model")
FPS = 30
JABS = [("left", 60), ("right", 130), ("left", 210), ("right", 300), ("left", 380), ("right", 450), ("left", 530)]
N = 600


def sparring(jabs=JABS, n=N, x0=480.0):
    """The Subject jabs an Opponent in range -> 05_features records."""
    def hand(side):
        return lambda f: next((a for h, s in jabs if h == side
                               for a in [jab_angles(f - s, start=0, fps=FPS)] if 0 <= f - s <= 12), jab_angles(0))
    frames = [skeleton(hand("left")(f), hand("right")(f), x0=x0) for f in range(n)]
    poses, boxers = records(frames, opponent=skeleton(x0=560, direction=-1))
    return build_features(poses, boxers, {i: SCALE for i in IDENTS}, CFG)


def windows_of(features, ident="subject"):
    series = {i: {h: hand_series(features, i, h) for h in HANDS} for i in IDENTS}
    return model_windows(features, series, ident, FPS, CFG)[0]


def example(boxer="a", clip="c", jabs=JABS):
    return punch_model.Example(clip, boxer, FPS, windows_of(sparring(jabs)), [(s + 3, h) for h, s in jabs])


@pytest.fixture(scope="module")
def trained():
    return punch_model.train([example()])


def test_it_finds_scripted_jabs_it_never_saw_with_the_right_hand(trained, tmp_path):
    trained.save(tmp_path / "m.npz")
    unseen = [("right", 45), ("left", 160), ("left", 260)]
    cfg = Config(punch_rule="model", model_path=str(tmp_path / "m.npz"))
    ps = find_events(sparring(unseen, 330), FPS, cfg, "orthodox", [{"round": 1, "start_s": 0, "end_s": 11}])
    found = ps["boxers"]["subject"]["punches"]
    assert [p["hand"] for p in found] == ["right", "left", "left"]
    assert all(abs(p["peak"] - s - 3) <= 4 for p, (_, s) in zip(found, unseen))
    assert all(p["start"] < p["peak"] < p["end"] and p["score"] > 0 for p in found)
    assert ps["boxers"]["opponent"]["punches"] == []


def test_saving_and_loading_changes_nothing(trained, tmp_path):
    trained.save(tmp_path / "m.npz")
    again = punch_model.load(tmp_path / "m.npz")
    w = windows_of(sparring())["left"]
    assert again.id == trained.id and again.trained_on == trained.trained_on
    assert np.allclose(again.scores(w, FPS), trained.scores(w, FPS))


def test_a_model_from_another_version_is_refused(trained, tmp_path, monkeypatch):
    trained.save(tmp_path / "m.npz")
    monkeypatch.setattr(punch_model, "VERSION", punch_model.VERSION + 1)
    with pytest.raises(ValueError, match="train it again"):
        punch_model.load(tmp_path / "m.npz")


def test_a_mirrored_image_reads_the_same():
    """Flip the picture and swap left and right: the left hand's windows become the right hand's."""
    k = skeleton(jab_angles(33, fps=60), x0=480.0)
    opp = skeleton(x0=560, direction=-1)

    def flip(a):
        out = a.copy()
        for name, i in IDX.items():
            twin = name.replace("left", "L").replace("right", "left").replace("L", "right")
            out[IDX[twin]] = [1000 - a[i][0], a[i][1]]
        return out

    def feats(subject, opponent, mirrored):
        poses, boxers = records([subject] * 30, opponent=opponent)
        if mirrored:
            for b in boxers:
                for i in IDENTS:
                    x1, y1, x2, y2 = b[i]
                    b[i] = [1000 - x2, y1, 1000 - x1, y2]
        return build_features(poses, boxers, {i: SCALE for i in IDENTS}, CFG)

    a, b = windows_of(feats(k, opp, False)), windows_of(feats(flip(k), flip(opp), True))
    assert np.isfinite(a["left"].x).any()
    assert np.allclose(a["left"].x, b["right"].x, atol=2e-3, equal_nan=True)
    assert np.allclose(a["right"].x, b["left"].x, atol=2e-3, equal_nan=True)


def test_unseen_joints_stay_unknown_and_frames_without_a_pose_never_make_a_punch(trained):
    feats = sparring()
    for row in feats[50:80]:
        row["uncertain"] = True
    w = windows_of(feats)["left"]
    assert np.isnan(w.x[65]).all() and not w.usable[50:80].any()
    s = trained.scores(w, FPS)
    assert (s[52:78] == 0).all()
    assert np.isfinite(s).all()


def test_the_tested_part_of_a_clip_is_hidden_from_training(monkeypatch):
    monkeypatch.setattr(punch_model, "NETS", 1)
    e = example()
    hidden = punch_model._hidden(e, 1)
    assert hidden[200 - 60:400 + 60].all() and not hidden[:140].any() and not hidden[460:].any()
    before = punch_model._fit_nets([e], 1)
    for w in e.windows.values():
        w.x[210:390] = 1.0  # deep inside the hidden part
    after = punch_model._fit_nets([e], 1)
    assert np.array_equal(before.nets[0][0], after.nets[0][0]) and np.array_equal(before.mean, after.mean)


def test_held_out_scores_ignore_the_tested_boxers_labels(monkeypatch):
    monkeypatch.setattr(punch_model, "NETS", 1)
    a, b, relabelled = example("a"), example("b"), example("b")
    relabelled.labels = [(20, "right")]
    cut1, s1 = punch_model.held_out([a, b], ["a"])
    cut2, s2 = punch_model.held_out([a, relabelled], ["a"])
    assert cut1 == cut2 and np.array_equal(s1[1]["left"], s2[1]["left"])


def test_peaks_keep_the_higher_of_two_close_ones_across_hands():
    s = {h: np.zeros(100) for h in HANDS}
    s["left"][20], s["right"][23], s["left"][40], s["left"][46], s["left"][60], s["left"][67] = 0.9, 0.8, 0.7, 0.8, 0.9, 0.9
    assert punch_model.peaks(s, 0.5, 30) == [(20, "left"), (46, "left"), (60, "left"), (67, "left")]


def test_a_rule_punch_keeps_its_measured_start_and_end():
    s = {h: np.full(50, 0.9) for h in HANDS}
    rule = {"left": [{"start": 10, "peak": 15, "end": 24, "by": "glove"}], "right": []}
    out = punch_model.to_punches([(17, "left"), (2, "right"), (48, "right")], s, rule, 30)
    assert out["left"] == [{"start": 10, "peak": 15, "end": 24, "by": "glove", "score": 0.9}]
    assert [(p["start"], p["peak"], p["end"], p["by"]) for p in out["right"]] == [(0, 2, 6, "model"), (42, 48, 49, "model")]


def write_clip(tmp_path, feats, jabs=JABS):
    d = tmp_path / "outputs" / "clip"
    d.mkdir(parents=True)
    (d / "00_meta.json").write_text(json.dumps({"video": {"fps": FPS}}))
    (d / "05_features.jsonl").write_text("\n".join(json.dumps(r) for r in feats))
    for role, boxer in (("subject", "a"), ("opponent", "b")):
        marks = [Mark(s + 3, h) for h, s in jabs] if role == "subject" else [Mark(20, "left")]
        save_labels(tmp_path / "labels" / f"clip.{role}.csv", marks, FPS, boxer, role)
    return [str(tmp_path / "clip.mp4"), "--outputs", str(tmp_path / "outputs"), "--labels", str(tmp_path / "labels")]


def test_cli_trains_and_scores_only_with_a_named_training_group(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(punch_model, "NETS", 2)
    argv = write_clip(tmp_path, sparring())
    assert punch_model.main([*argv, "--save", str(tmp_path / "m.npz")]) == 0
    assert (tmp_path / "m.npz").is_file()
    assert evaluate_main([*argv, "--rule", "model", "--tune", "a"]) == 0
    assert "(held out)" in capsys.readouterr().out
    assert evaluate_main([*argv, "--rule", "model"]) == 2
    assert "boxers to train on" in capsys.readouterr().out


def test_old_features_and_a_missing_model_say_what_to_do(tmp_path):
    feats = sparring(n=60, jabs=[])
    with pytest.raises(ValueError, match="train one"):
        find_events(feats, FPS, Config(punch_rule="model", model_path=str(tmp_path / "none.npz")), None, [])
    for r in feats:
        r["subject"].pop("joints")
    with pytest.raises(ValueError, match="re-run"):
        windows_of(feats)
