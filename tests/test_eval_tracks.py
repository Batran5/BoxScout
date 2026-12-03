from src.eval_tracks import evaluate


def t(tid, box):
    return {"id": tid, "box": box}


A = [0, 0, 10, 20]
B = [50, 0, 60, 20]


def test_perfect_tracking():
    tracks = [[t(1, A), t(2, B)]] * 5
    gt = [{"p1": A, "p2": B}] * 5
    r = evaluate(tracks, gt)
    assert r["p1"] == {**r["p1"], "coverage": 1.0, "ids": 1, "switches": 0, "main_id": 1}
    assert r["p2"]["main_id"] == 2 and r["p2"]["switches"] == 0


def test_swap_counts_one_switch_per_person():
    tracks = [[t(1, A), t(2, B)]] * 3 + [[t(2, A), t(1, B)]] * 3
    gt = [{"p1": A, "p2": B}] * 6
    r = evaluate(tracks, gt)
    assert r["p1"]["switches"] == 1 and r["p1"]["switch_frames"] == [3]
    assert r["p1"]["ids"] == 2 and r["p2"]["ids"] == 2


def test_missed_frames_lower_coverage_without_switching():
    tracks = [[t(1, A)], [], [], [t(1, A)]]
    gt = [{"p1": A}] * 4
    r = evaluate(tracks, gt)
    assert r["p1"]["coverage"] == 0.5 and r["p1"]["switches"] == 0


def test_low_iou_is_not_a_match():
    tracks = [[t(1, [5, 0, 15, 20])]]  # IoU with A = 1/3
    assert evaluate(tracks, [{"p1": A}])["p1"]["coverage"] == 0.0
    assert evaluate(tracks, [{"p1": A}], min_iou=0.3)["p1"]["coverage"] == 1.0
