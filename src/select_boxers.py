"""Turn ByteTrack's track IDs into two identities, Subject and Opponent, that survive overlaps.

Tracks can't be trusted through a full overlap: the detector merges both people into one box,
and when they separate the track may come out on the wrong person. So:

1. **Segments.** Each track is cut into segments wherever it might have jumped people: when its
   box overlaps another person's box, or its width suddenly jumps (two people merged into one box).
   Inside a segment the person is assumed to be the same one.
2. **Appearance profiles.** Colour histograms of two bands of each box, averaged: the torso-to-shorts
   band and the head band (headguard, hair; often the gloves in guard). In sparring both boxers can
   wear the same shirt, while headguards usually differ, and a coach or bystander has none. The
   Subject and Opponent profiles start from the seed tracks' segments at the moment the IDs were
   read, then get refined: after a first labelling pass, each profile is rebuilt from every
   segment confidently labelled as that boxer, and labelling runs again.
3. **Labelling.** Start at the frame where the seed segments are, and walk forwards, then
   backwards from there. A free identity takes the active, unlabelled segment
   with the closest appearance, as long as it's close enough in colour, close enough to where the
   identity was last seen, a similar size to it (fixed camera), large next to the largest person in frame
   (people at ringside are smaller), and close to the other boxer (boxers stay engaged; bystanders don't).
   Once labelled, a segment keeps its label until it ends, unless the two identities drift apart
   for longer than a boxer would (then the more recent label was a look-alike bystander, and is
   withdrawn). Position only breaks near-ties.
   Segments that are never clearly apart from someone (pure overlap) only have a mixed colour
   reading, so they can be followed but never get a permanent label.
4. **Identity-uncertain frames.** Flagged so later stages leave them out:
   - the two identities' boxes overlap a lot (overlap is normal when Punches land);
   - one boxer is invisible while the other is visible (with a fixed camera that almost always
     means hidden behind, or merged into one box with, the other);
   - the colour reading can't tell the two apart (within the tie margin).
"""

import dataclasses
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.track import iou_matrix

SUBJECT, OPPONENT = "subject", "opponent"
IDENTITIES = (SUBJECT, OPPONENT)


@dataclass(frozen=True)
class SelectParams:
    hist_bins: tuple[int, int, int] = (8, 4, 4)  # H, S, V. V matters: grey vs black kit differ in brightness
    band_y: tuple[float, float] = (0.2, 0.75)  # torso-to-shorts slice of the box height
    band_x: tuple[float, float] = (0.25, 0.75)  # central slice of the width (less background)
    head_band_y: tuple[float, float] = (0.0, 0.2)  # head slice of the box height (headguard)
    head_band_x: tuple[float, float] = (0.2, 0.8)  # wider than the torso slice: the head moves side to side
    cut_iou: float = 0.35  # a track's box overlapping another person's box this much cuts its segment
                           # (boxers at sparring range overlap by 0.1-0.35 most of the time; ByteTrack
                           # keeps them apart there, and cutting at 0.15 lost the boxer for seconds)
    clean_iou: float = 0.02  # a frame is a clean colour reading only if its box overlaps nobody beyond this
                             # (a half-tangled box's colour band contains part of the other boxer)
    cut_width_jump: float = 0.35  # relative width change frame-to-frame that signals a merge/split
    max_app_dist: float = 0.5  # Bhattacharyya distance above which a segment isn't this boxer. 0.42 lost boxers
                               # seen from another side after a cut; safe only together with `prominence`
    tie_margin: float = 0.05  # appearance distances closer than this count as a tie; position decides
    gate_base: float = 0.5  # a new segment may start this many box heights from the last position...
    gate_per_s: float = 2.0  # ...plus this many box heights per second the identity was missing...
    gate_cap: float = 1.5  # ...but never more than this many box heights
    engage: float = 1.5  # a candidate must be within this many box heights of the other boxer (if visible)
    disengage_s: float = 0.5  # Subject/Opponent apart (> engage) this long -> the newer label was a bystander
    size_ratio: float = 1.6  # candidate box diagonal must be within 1/x..x of the identity's typical
                             # diagonal (fixed camera: a background bystander is much smaller; the
                             # diagonal barely changes when a boxer crouches, unlike the height)
    prominence: float = 0.4  # a candidate must be large next to the largest box in frame: at least this share
                             # of its area, now and over its segment (boxers >= 0.4 on 99% of hand-marked
                             # sparring_2 boxes; 95% of bystanders < 0.32)
    min_height: float = 0.5  # and at least this share of the tallest prominent box's height (someone leaning
                             # through the ropes makes a wide, low box with enough area)
    size_memory_s: float = 2.0  # "typical" = median diagonal over this much recent history
    uncertain_iou: float = 0.5  # Subject/Opponent boxes overlapping this much -> identity-uncertain (0.3 lost
                                # Punches thrown at close range; above 0.5 skeletons get mixed up)
    hidden_s: float = 10.0  # a boxer missing while the other is visible, and seen within this long
                           # (before or after), is taken to be hidden behind / merged with them
    similar_dist: float = 0.15  # profiles closer than this -> similar_appearance warning
    min_clean_frames: int = 5  # frames needed to build a profile


# --- appearance ---

def box_hist(frame: np.ndarray, box, p: SelectParams) -> np.ndarray | None:
    """Appearance of one box: torso band and head band histograms, averaged (each half sums to 0.5)."""
    torso = _band_hist(frame, box, p.band_y, p.band_x, p)
    head = _band_hist(frame, box, p.head_band_y, p.head_band_x, p)
    if torso is None or head is None:
        return None
    return np.concatenate([torso, head]) / 2


def _band_hist(frame: np.ndarray, box, band_y, band_x, p: SelectParams) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    ya, yb = int(y1 + band_y[0] * h), int(y1 + band_y[1] * h)
    xa, xb = int(x1 + band_x[0] * w), int(x1 + band_x[1] * w)
    ya, xa = max(ya, 0), max(xa, 0)
    yb, xb = min(yb, frame.shape[0]), min(xb, frame.shape[1])
    if yb - ya < 4 or xb - xa < 4:
        return None
    hsv = cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(p.hist_bins), [0, 180, 0, 256, 0, 256])
    hist = hist.flatten().astype(np.float32)
    s = hist.sum()
    return hist / s if s > 0 else None


def hist_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


# --- segments ---

@dataclass
class Segment:
    sid: int
    track_id: int
    frames: list[int] = field(default_factory=list)
    boxes: list[list[float]] = field(default_factory=list)
    rel_area: list[float] = field(default_factory=list)  # box area / the largest box area in that frame
    clean: list[bool] = field(default_factory=list)  # not overlapping anyone: safe for appearance
    hist: np.ndarray | None = None  # mean histogram over clean frames (all frames if none clean)
    label: str | None = None
    banned: set = field(default_factory=set)  # identities this segment was rejected for

    @property
    def start(self) -> int:
        return self.frames[0]

    @property
    def end(self) -> int:
        return self.frames[-1]

    def box_at(self, f: int) -> list[float] | None:
        i = f - self.start
        return self.boxes[i] if 0 <= i < len(self.frames) and self.frames[i] == f else None


def build_segments(track_frames: list[list[dict]], p: SelectParams) -> tuple[list[Segment], list[dict[int, int]]]:
    """Cut tracks into segments. Returns segments and, per frame, {track_id: segment index}."""
    segments: list[Segment] = []
    open_seg: dict[int, int] = {}  # track_id -> index of its current segment
    prev_box: dict[int, list[float]] = {}
    prev_frame: dict[int, int] = {}
    per_frame: list[dict[int, int]] = []

    for f, tracks in enumerate(track_frames):
        boxes = np.array([t["box"] for t in tracks], float).reshape(-1, 4)
        iou = iou_matrix(boxes, boxes)
        np.fill_diagonal(iou, 0)
        overlapping = iou.max(axis=1) > p.cut_iou if len(tracks) else np.zeros(0, bool)
        touching = iou.max(axis=1) > p.clean_iou if len(tracks) else np.zeros(0, bool)
        mapping = {}
        largest = max((_area(t["box"]) for t in tracks), default=1.0)
        for k, t in enumerate(tracks):
            tid, box = t["id"], t["box"]
            cut = tid not in open_seg or prev_frame.get(tid) != f - 1
            if not cut and overlapping[k]:
                cut = True
            if not cut:
                pw = prev_box[tid][2] - prev_box[tid][0]
                cut = abs((box[2] - box[0]) - pw) > p.cut_width_jump * max(pw, 1)
            if cut:
                segments.append(Segment(len(segments), tid))
                open_seg[tid] = len(segments) - 1
            s = segments[open_seg[tid]]
            s.frames.append(f)
            s.boxes.append(box)
            s.rel_area.append(_area(box) / max(largest, 1.0))
            s.clean.append(not touching[k])
            prev_box[tid], prev_frame[tid] = box, f
            mapping[tid] = open_seg[tid]
            if overlapping[k]:
                # an overlapping frame is a segment of its own: whoever this is, the next frame starts fresh
                del open_seg[tid]
        per_frame.append(mapping)
    return segments, per_frame


def attach_histograms(segments: list[Segment], frames_iter, p: SelectParams):
    """frames_iter yields (frame_index, BGR frame). Fills Segment.hist."""
    by_frame: dict[int, list[tuple[Segment, int]]] = {}
    for s in segments:
        for i, f in enumerate(s.frames):
            by_frame.setdefault(f, []).append((s, i))
    sums: dict[int, list[np.ndarray]] = {}
    fallback: dict[int, list[np.ndarray]] = {}
    for f, frame in frames_iter:
        for s, i in by_frame.get(f, []):
            h = box_hist(frame, s.boxes[i], p)
            if h is None:
                continue
            (sums if s.clean[i] else fallback).setdefault(s.sid, []).append(h)
    for s in segments:
        hs = sums.get(s.sid) or fallback.get(s.sid)
        s.hist = np.mean(hs, axis=0) if hs else None


def seed_segment(segments: list[Segment], track_id: int, frame: int, p: SelectParams) -> Segment:
    """The seed track's segment at `frame`: track IDs only mean a person at the moment they were read."""
    seg = next((s for s in segments if s.track_id == track_id and s.box_at(frame) is not None), None)
    if seg is None:
        raise ValueError(f"track ID {track_id} is not on screen at frame {frame} (pick IDs from 02_tracks.mp4 "
                         f"at that moment, or change --at)")
    if sum(seg.clean) < p.min_clean_frames or seg.hist is None:
        raise ValueError(f"track ID {track_id} isn't clearly apart from others around frame {frame}; "
                         f"pick a moment (--at) where the two boxers are separate")
    return seg


def refine_profiles(segments: list[Segment], profiles: dict[str, np.ndarray], p: SelectParams) -> dict:
    """Rebuild each profile from the segments a first pass labelled confidently as that boxer:
    clean colour reading, enough clean frames, and clearly closer to its own profile than the other's."""
    out = {}
    for ident in IDENTITIES:
        other = OPPONENT if ident == SUBJECT else SUBJECT
        hs, ws = [], []
        for seg in segments:
            if seg.label != ident or seg.hist is None or sum(seg.clean) < p.min_clean_frames:
                continue
            if hist_dist(seg.hist, profiles[other]) - hist_dist(seg.hist, profiles[ident]) < 2 * p.tie_margin:
                continue
            hs.append(seg.hist)
            ws.append(sum(seg.clean))
        out[ident] = np.average(hs, axis=0, weights=ws).astype(np.float32) if hs else profiles[ident]
    return out


def default_anchor(segments: list[Segment], per_frame: list[dict[int, int]], ids: tuple[int, int],
                   p: SelectParams) -> int:
    """First frame where both seed tracks are visible, apart, and in segments long enough to profile."""
    for f, mapping in enumerate(per_frame):
        if not all(t in mapping for t in ids):
            continue
        segs = [segments[mapping[t]] for t in ids]
        if all(sg.clean[f - sg.start] and sum(sg.clean) >= p.min_clean_frames and sg.hist is not None
               for sg in segs):
            return f
    raise ValueError(f"tracks {ids[0]} and {ids[1]} are never on screen together and clearly apart; "
                     f"check the IDs in 02_tracks.mp4")


# --- labelling ---

def _center(b) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _area(b) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def _height(b) -> float:
    return b[3] - b[1]


def _diag(b) -> float:
    return float(np.hypot(b[2] - b[0], b[3] - b[1]))


def _label_pass(order: list[int], segments: list[Segment], per_frame: list[dict[int, int]],
                profiles: dict[str, np.ndarray], start: dict[str, int | None], fps: float, p: SelectParams,
                out: list[dict | None]):
    """Walk frames in `order` (forwards or backwards), filling out[f] = {identity: segment index or None}."""
    current: dict[str, int | None] = dict(start)
    last_box: dict[str, list[float] | None] = {i: None for i in IDENTITIES}
    last_frame: dict[str, int | None] = {i: None for i in IDENTITIES}
    since: dict[str, int] = {}  # identity -> step at which it took its current segment
    recent_diag: dict[str, list[float]] = {i: [] for i in IDENTITIES}
    memory = max(1, round(p.size_memory_s * fps))

    def scale(ident: str) -> float | None:
        return float(np.median(recent_diag[ident])) if recent_diag[ident] else None
    apart_steps = 0
    big = 1e9

    def gated_distance(ident: str, box, f: int) -> float | None:
        """Distance in box heights from where this identity was last seen, or None if outside the gate."""
        if last_box[ident] is None:
            return 0.0
        lb = last_box[ident]
        h = max(lb[3] - lb[1], 1)
        gap_s = abs(f - last_frame[ident]) / fps
        ratio = _diag(box) / max(scale(ident) or _diag(lb), 1)
        if not 1 / p.size_ratio <= ratio <= p.size_ratio:
            return None
        d = float(np.linalg.norm(_center(box) - _center(lb)) / h)
        return d if d <= min(p.gate_base + p.gate_per_s * gap_s, p.gate_cap) else None

    def engaged(ident: str, box, f: int) -> bool:
        other = OPPONENT if ident == SUBJECT else SUBJECT
        if last_frame[other] is None or abs(f - last_frame[other]) > fps:
            return True
        ob = last_box[other]
        h = max(ob[3] - ob[1], box[3] - box[1], 1)
        return float(np.linalg.norm(_center(box) - _center(ob)) / h) <= p.engage

    for step, f in enumerate(order):
        mapping = per_frame[f]
        active = set(mapping.values())
        for ident in IDENTITIES:
            if current[ident] is not None and current[ident] not in active:
                current[ident] = None
        for sidx in active:
            lab = segments[sidx].label
            if lab and current[lab] is None:
                current[lab] = sidx
                since[lab] = step

        # boxers stay engaged: if the two identities are apart too long, the newer one is a look-alike
        if current[SUBJECT] is not None and current[OPPONENT] is not None:
            bs, bo = (segments[current[i]].box_at(f) for i in IDENTITIES)
            h = max(bs[3] - bs[1], bo[3] - bo[1], 1)
            apart = float(np.linalg.norm(_center(bs) - _center(bo)) / h) > p.engage
            apart_steps = apart_steps + 1 if apart else 0
            if apart_steps > p.disengage_s * fps:
                newer = max(IDENTITIES, key=lambda i: since.get(i, -1))
                seg = segments[current[newer]]
                if seg.label == newer:
                    seg.label = None
                seg.banned.add(newer)
                current[newer] = None
                apart_steps = 0
        else:
            apart_steps = 0

        free = [i for i in IDENTITIES if current[i] is None]
        taken = {current[i] for i in IDENTITIES if current[i] is not None}
        cands = [s for s in active if s not in taken and segments[s].label is None and segments[s].hist is not None]
        cands_for = {i: [s for s in cands if i not in segments[s].banned] for i in IDENTITIES}
        if free and cands:
            largest = max(_area(segments[s].box_at(f)) for s in active)
            cands = [s for s in cands if _area(segments[s].box_at(f)) >= p.prominence * largest
                     and np.median(segments[s].rel_area) >= p.prominence]
            tallest = max((_height(b) for b in (segments[s].box_at(f) for s in active)
                           if _area(b) >= p.prominence * largest), default=0.0)
            cands = [s for s in cands if _height(segments[s].box_at(f)) >= p.min_height * tallest]
        if free and cands:
            cost = np.full((len(free), len(cands)), big)
            for a, ident in enumerate(free):
                for b, sidx in enumerate(cands):
                    if sidx not in cands_for[ident]:
                        continue
                    seg = segments[sidx]
                    box = seg.box_at(f)
                    # Gate against EITHER boxer's last position: after an overlap we don't know who came
                    # out where, so position may only keep bystanders out; colour decides who is who.
                    dists = [d for d in (gated_distance(i, box, f) for i in IDENTITIES) if d is not None]
                    if not dists or not engaged(ident, box, f):
                        continue
                    dist_h = gated_distance(ident, box, f)
                    dist_h = dist_h if dist_h is not None else min(dists) + p.gate_cap
                    d = hist_dist(seg.hist, profiles[ident])
                    other = OPPONENT if ident == SUBJECT else SUBJECT
                    if d > p.max_app_dist:
                        continue  # too unlike this boxer
                    if any(seg.clean) and d > hist_dist(seg.hist, profiles[other]):
                        continue  # a clean colour reading that looks more like the other boxer
                    # appearance dominates; position only separates candidates within the tie margin
                    cost[a, b] = round(d / p.tie_margin) * p.tie_margin * 1000 + dist_h
            r, c = linear_sum_assignment(cost)
            for a, b in zip(r, c):
                if cost[a, b] < big:
                    sidx = cands[b]
                    current[free[a]] = sidx
                    since[free[a]] = step
                    if any(segments[sidx].clean):  # only colour read while apart earns a permanent label
                        segments[sidx].label = free[a]

        for ident in IDENTITIES:
            if current[ident] is not None:
                last_box[ident] = segments[current[ident]].box_at(f)
                last_frame[ident] = f
                recent_diag[ident] = (recent_diag[ident] + [_diag(last_box[ident])])[-memory:]
        out[f] = dict(current)


def label_segments(segments: list[Segment], per_frame: list[dict[int, int]], profiles: dict[str, np.ndarray],
                   seeds: dict[str, Segment], fps: float, p: SelectParams) -> list[dict[str, int | None]]:
    """Returns, per frame, {identity: segment index or None}. Anchored at the seed segments."""
    for ident, seg in seeds.items():
        seg.label = ident
    anchor = max(seg.start for seg in seeds.values())
    out: list[dict | None] = [None] * len(per_frame)
    _label_pass(list(range(anchor, len(per_frame))), segments, per_frame, profiles,
                {i: None for i in IDENTITIES}, fps, p, out)
    _label_pass(list(range(anchor - 1, -1, -1)), segments, per_frame, profiles,
                {i: None for i in IDENTITIES}, fps, p, out)
    return out


def identity_frames(segments: list[Segment], assignment: list[dict], profiles: dict[str, np.ndarray],
                    fps: float, p: SelectParams) -> list[dict]:
    """Per-frame output: identity boxes, source track IDs, and the identity-uncertain flag."""
    n = len(assignment)
    hidden = max(1, round(p.hidden_s * fps))
    seen = {i: np.array([f for f in range(n) if assignment[f][i] is not None]) for i in IDENTITIES}

    def seen_near(ident: str, f: int) -> bool:
        fs = seen[ident]
        if len(fs) == 0:
            return False
        k = np.searchsorted(fs, f)
        near = [abs(fs[j] - f) for j in (k - 1, k) if 0 <= j < len(fs)]
        return min(near) <= hidden

    ambiguous = {
        s.sid for s in segments
        if s.hist is not None and abs(hist_dist(s.hist, profiles[SUBJECT]) - hist_dist(s.hist, profiles[OPPONENT]))
        < p.tie_margin
    }

    frames = []
    for f, cur in enumerate(assignment):
        rec = {"subject": None, "opponent": None, "track_ids": {}, "uncertain": False}
        for ident in IDENTITIES:
            sidx = cur[ident]
            if sidx is not None:
                rec[ident] = segments[sidx].box_at(f)
                rec["track_ids"][ident] = segments[sidx].track_id
        s, o = rec[SUBJECT], rec[OPPONENT]
        if s is not None and o is not None:
            unc = iou_matrix(np.array([s]), np.array([o]))[0, 0] > p.uncertain_iou
        elif s is not None or o is not None:
            missing = OPPONENT if s is not None else SUBJECT
            unc = seen_near(missing, f)
        else:
            unc = False
        unc = unc or any(cur[i] in ambiguous for i in IDENTITIES if cur[i] is not None)
        rec["uncertain"] = bool(unc)
        frames.append(rec)
    return frames


def select(track_frames: list[list[dict]], frames_iter, subject_id: int, opponent_id: int, fps: float,
           at_frame: int | None = None, p: SelectParams = SelectParams()) -> dict:
    """at_frame: the frame the IDs were read at (default: first moment both are visible and apart)."""
    if subject_id == opponent_id:
        raise ValueError("--subject and --opponent must be different track IDs")
    segments, per_frame = build_segments(track_frames, p)
    attach_histograms(segments, frames_iter, p)
    if at_frame is None:
        at_frame = default_anchor(segments, per_frame, (subject_id, opponent_id), p)
    seed_s = seed_segment(segments, subject_id, at_frame, p)
    seed_o = seed_segment(segments, opponent_id, at_frame, p)
    seeds = {SUBJECT: seed_s, OPPONENT: seed_o}
    profiles = {SUBJECT: seed_s.hist, OPPONENT: seed_o.hist}
    label_segments(segments, per_frame, profiles, seeds, fps, p)
    profiles = refine_profiles(segments, profiles, p)
    for seg in segments:
        seg.label, seg.banned = None, set()
    assignment = label_segments(segments, per_frame, profiles, seeds, fps, p)
    prof_s, prof_o = profiles[SUBJECT], profiles[OPPONENT]
    frames = identity_frames(segments, assignment, profiles, fps, p)

    profile_dist = hist_dist(prof_s, prof_o)
    warnings = ["similar_appearance"] if profile_dist < p.similar_dist else []
    n = len(frames)
    summary = {
        ident: {"frames_present": sum(fr[ident] is not None for fr in frames),
                "track_ids": sorted({fr["track_ids"][ident] for fr in frames if ident in fr["track_ids"]})}
        for ident in IDENTITIES
    }
    summary["uncertain_frames"] = sum(fr["uncertain"] for fr in frames)
    summary["frames"] = n
    return {
        "seeds": {SUBJECT: subject_id, OPPONENT: opponent_id},
        "params": dataclasses.asdict(p),
        "seed_frame": at_frame,
        "profile_distance": round(profile_dist, 3),
        "warnings": warnings,
        "summary": summary,
        "frames": frames,
    }
