"""Subject/Opponent selection on synthetic scenes: two coloured 'boxers' plus look-alike bystanders.

Track output is written by hand to reproduce real tracker failures (a merged box, an ID that comes
out of an overlap on the wrong person), and frames are drawn to match, so colour profiles are real.
"""

import numpy as np
import pytest

from src.run import main
from src.select_boxers import SelectParams, build_segments, identity_frames, select

H, W = 400, 800
RED, BLUE, GREY = (40, 40, 220), (220, 60, 40), (90, 90, 90)  # BGR
FPS = 20.0


def draw(people):
    """people: list of (box, colour). Returns a BGR frame."""
    img = np.full((H, W, 3), 30, np.uint8)
    for (x1, y1, x2, y2), c in people:
        img[int(y1):int(y2), int(x1):int(x2)] = c
    return img


def box_at(cx, w=60, h=200, top=100):
    return [cx - w / 2, top, cx + w / 2, top + h]


def scene_swap_through_overlap():
    """Red walks right, blue walks left; they merge for 6 frames; the tracker brings ID 2 out on RED
    and gives BLUE a new ID 3. Truth: subject (red) = t1 then t2; opponent (blue) = t2 then t3."""
    tracks, frames, truth = [], [], []
    for f in range(60):
        if f < 25:
            r, b = 200 + 6 * f, 600 - 6 * f  # approach (apart until ~f 25)
        elif f < 31:
            r = b = 400  # fully merged
        else:
            k = f - 31
            r, b = 400 - 6 * k, 400 + 6 * k  # separate, red goes back left
        rb, bb = box_at(r), box_at(b)
        if f < 25:
            tr = [{"id": 1, "box": rb}, {"id": 2, "box": bb}]
            truth.append({"subject": 1, "opponent": 2})
        elif f < 31:
            merged = [min(rb[0], bb[0]) - 10, 100, max(rb[2], bb[2]) + 10, 300]
            tr = [{"id": 2, "box": merged}]
            truth.append(None)
        else:
            tr = [{"id": 2, "box": rb}, {"id": 3, "box": bb}]  # ID 2 now on RED: a track swap
            truth.append({"subject": 2, "opponent": 3})
        tracks.append(tr)
        frames.append(draw([(rb, RED), (bb, BLUE)]))
    return tracks, frames, truth


def run_select(tracks, frames, s=1, o=2, at=None, p=SelectParams()):
    return select(tracks, enumerate(frames), s, o, FPS, at, p)


def test_identities_survive_a_swapped_track_after_overlap():
    tracks, frames, truth = scene_swap_through_overlap()
    out = run_select(tracks, frames)
    for f, want in enumerate(truth):
        rec = out["frames"][f]
        if want is None or rec["uncertain"]:
            continue
        assert rec["track_ids"] == want, f"frame {f}: {rec['track_ids']} != {want}"
    # most post-overlap frames must be confidently labelled, not just all flagged uncertain
    confident_after = sum(not out["frames"][f]["uncertain"] for f in range(31, 60))
    assert confident_after >= 20


def test_merged_frames_are_identity_uncertain():
    tracks, frames, _ = scene_swap_through_overlap()
    out = run_select(tracks, frames)
    assert all(out["frames"][f]["uncertain"] for f in range(25, 31))
    assert not any(out["frames"][f]["uncertain"] for f in range(0, 15))


def test_small_background_lookalike_is_never_picked():
    """A red bystander far behind (small) next to where the subject vanishes must not take its identity."""
    tracks, frames, _ = scene_swap_through_overlap()
    for f in range(60):
        bys = [430, 60, 450, 130]  # tiny red figure in the background near the merge point
        tracks[f] = tracks[f] + [{"id": 9, "box": bys}]
        frames[f] = frames[f].copy()
        frames[f][60:130, 430:450] = RED
    out = run_select(tracks, frames)
    assert all(9 not in rec["track_ids"].values() for rec in out["frames"])


def test_far_away_lookalike_is_never_picked():
    """A full-size red bystander far from the action fails the engagement rule."""
    tracks, frames, _ = scene_swap_through_overlap()
    for f in range(60):
        tracks[f] = tracks[f] + [{"id": 8, "box": [740, 100, 790, 300]}]
        frames[f] = frames[f].copy()
        frames[f][100:300, 740:790] = RED
    out = run_select(tracks, frames)
    assert all(8 not in rec["track_ids"].values() for rec in out["frames"])


def test_seed_must_be_on_screen_and_apart_at_the_given_moment():
    tracks, frames, _ = scene_swap_through_overlap()
    with pytest.raises(ValueError, match="not on screen"):
        run_select(tracks, frames, s=3, o=2, at=5)  # ID 3 doesn't exist yet at frame 5
    with pytest.raises(ValueError, match="different"):
        run_select(tracks, frames, s=1, o=1)


def test_default_anchor_is_first_moment_both_apart():
    tracks, frames, _ = scene_swap_through_overlap()
    assert run_select(tracks, frames)["seed_frame"] == 0


def test_same_kit_raises_similar_appearance_warning():
    tracks, frames, _ = scene_swap_through_overlap()
    frames = [draw([(t["box"], RED) for t in tr]) for tr in tracks]  # everyone in red
    out = run_select(tracks, frames)
    assert "similar_appearance" in out["warnings"]


def test_overlap_cuts_segments():
    tracks, _, _ = scene_swap_through_overlap()
    segs, per_frame = build_segments(tracks, SelectParams())
    # track 2 before the merge and track 2 after it must be different segments
    assert per_frame[10][2] != per_frame[40][2]
    # a clean run without overlaps or size jumps stays one segment
    assert per_frame[0][1] == per_frame[10][1]


def test_same_shirt_boxers_are_told_apart_by_headguard():
    """Sparring kit: both in the same white shirt, red vs blue headguard (top fifth of the box)."""
    tracks, _, truth = scene_swap_through_overlap()
    white = (230, 230, 230)
    frames = []
    for tr, f in zip(tracks, range(60)):
        rb, bb = (box_at(r) for r in ((200 + 6 * f, 600 - 6 * f) if f < 25 else (400, 400) if f < 31
                                      else (400 - 6 * (f - 31), 400 + 6 * (f - 31))))
        img = draw([(rb, white), (bb, white)])
        img[100:140, int(rb[0]):int(rb[2])] = RED
        img[100:140, int(bb[0]):int(bb[2])] = BLUE
        frames.append(img)
    out = run_select(tracks, frames)
    assert "similar_appearance" not in out["warnings"]
    for f, want in enumerate(truth):
        rec = out["frames"][f]
        if want is not None and not rec["uncertain"]:
            assert rec["track_ids"] == want, f"frame {f}: {rec['track_ids']} != {want}"
    assert sum(not out["frames"][f]["uncertain"] for f in range(31, 60)) >= 20


def test_a_little_overlap_at_sparring_range_keeps_identities():
    """Two boxers 40 px apart (box IoU 0.2) for a while: no segment cut, no identity-uncertain frames."""
    tracks, frames = [], []
    for f in range(40):
        gap = 200 if f < 10 else 40  # apart, then at sparring range
        rb, bb = box_at(400 - gap / 2), box_at(400 + gap / 2)
        tracks.append([{"id": 1, "box": rb}, {"id": 2, "box": bb}])
        frames.append(draw([(rb, RED), (bb, BLUE)]))
    segs, per_frame = build_segments(tracks, SelectParams())
    assert per_frame[15][1] == per_frame[39][1] and per_frame[15][2] == per_frame[39][2]
    out = run_select(tracks, frames)
    assert not any(rec["uncertain"] for rec in out["frames"][10:])
    assert all(rec["track_ids"] == {"subject": 1, "opponent": 2} for rec in out["frames"])


@pytest.mark.parametrize("gap, same_colours, uncertain", [
    (24, False, False),  # box IoU 0.43: normal when Punches land
    (16, False, True),   # box IoU 0.58: skeletons get mixed up
    (24, True, True),    # the colours don't say who is who, so any overlap limit is irrelevant
])
def test_overlap_up_to_half_is_certain_if_the_colours_are_clear(gap, same_colours, uncertain):
    """identity_frames directly: solid-colour boxes painted over each other lose the colours real boxers keep."""
    tracks = [[{"id": 1, "box": box_at(400 - gap / 2)}, {"id": 2, "box": box_at(400 + gap / 2)}] for _ in range(10)]
    segs, per_frame = build_segments(tracks, SelectParams())
    red, blue = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    for s in segs:
        s.hist = (red + blue) / 2 if same_colours else red if s.track_id == 1 else blue
    assignment = [{"subject": ids[1], "opponent": ids[2]} for ids in per_frame]
    out = identity_frames(segs, assignment, {"subject": red, "opponent": blue}, FPS, SelectParams())
    assert all(rec["track_ids"] == {"subject": 1, "opponent": 2} for rec in out)
    assert all(rec["uncertain"] == uncertain for rec in out)


def test_cli_select_needs_both_ids(tmp_path, capsys):
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"")  # never opened: argument errors come first
    with pytest.raises(SystemExit):
        main([str(clip), "--subject", "1"])
    with pytest.raises(SystemExit):
        main([str(clip), "--at", "0:01"])


def two_tone(img, box, colour, other, split=0.56):
    """A boxer seen from another side: most of the box in their colour, the right part in another."""
    x1, y1, x2, y2 = (int(v) for v in box)
    img[y1:y2, x1:x2] = colour
    img[y1:y2, int(x1 + split * (x2 - x1)):x2] = other
    return img


def test_a_boxer_seen_from_another_side_is_picked_up_again():
    """sparring_2 at 5:18: after a camera cut the Subject comes back on a new track, showing their back.
    The colours are a bit too far from their profile (~0.47) but nothing like the Opponent's."""
    tracks, frames = [], []
    for f in range(60):
        rb, bb = box_at(300), box_at(420)
        img = draw([(rb, RED), (bb, BLUE)])
        if f >= 30:
            two_tone(img, rb, RED, GREY)
        tracks.append([{"id": 1 if f < 30 else 3, "box": rb}, {"id": 2, "box": bb}])
        frames.append(img)
    out = run_select(tracks, frames)
    assert all(fr["track_ids"] == {"subject": 3, "opponent": 2} for fr in out["frames"][35:])


def scene_bystander(boxer_undetected_for):
    """The Subject leaves at frame 30 and a smaller person in the same colour stands behind the Opponent.
    For the first `boxer_undetected_for` frames after that, the Opponent isn't detected either."""
    tracks, frames = [], []
    for f in range(90):
        rb, bb, small = box_at(300), box_at(420), box_at(330, w=30, h=150, top=100)
        if f < 30:
            tracks.append([{"id": 1, "box": rb}, {"id": 2, "box": bb}])
            frames.append(draw([(rb, RED), (bb, BLUE)]))
        else:
            tr = [{"id": 9, "box": small}]
            tracks.append(tr if f < 30 + boxer_undetected_for else tr + [{"id": 2, "box": bb}])
            frames.append(draw([(small, RED), (bb, BLUE)]))
    return tracks, frames


@pytest.mark.parametrize("undetected", [0, 5])
def test_a_person_much_smaller_than_the_boxers_is_never_picked(undetected):
    """Boxers are the largest people in frame; ringside people are not, even if they are for a moment
    (undetected=5: nobody bigger was detected just then)."""
    out = run_select(*scene_bystander(undetected))
    assert all(9 not in fr["track_ids"].values() for fr in out["frames"])


def test_a_wide_low_box_is_never_picked():
    """Someone leaning through the ropes: the box covers enough area, but is far lower than the boxer's."""
    tracks, frames = [], []
    for f in range(90):
        rb, bb = box_at(260, w=110), box_at(420, w=110)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        wide = [190, bb[3] - 0.4 * h, 190 + 1.3 * w, bb[3]]  # 52% of the boxer's area, 40% of the height
        if f < 30:
            tracks.append([{"id": 1, "box": rb}, {"id": 2, "box": bb}])
            frames.append(draw([(rb, RED), (bb, BLUE)]))
        else:
            tracks.append([{"id": 9, "box": wide}, {"id": 2, "box": bb}])
            frames.append(draw([(wide, RED), (bb, BLUE)]))
    out = run_select(tracks, frames)
    assert all(9 not in fr["track_ids"].values() for fr in out["frames"])
