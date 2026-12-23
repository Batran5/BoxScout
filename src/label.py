"""Keyboard labeller for the Evaluation set: mark each Punch one boxer throws, by hand.

    python -m src.label <clip> --role subject --boxer NAME [--stance orthodox] [--speed 0.5] [--labels data/labels]

Shows outputs/<clip_stem>/03_boxers.mp4 when it exists (so you can see who is Subject and who is
Opponent), else the clip itself. No skeleton is drawn on purpose: the labels measure the pose-based
detector, so they must not be nudged by what the pose model thinks.

Mark the frame where the arm is at full extension. Pause and step if you need to. Hands are the
boxer's OWN left/right, not the screen's. Labels are saved after every change to
data/labels/<clip_stem>.<role>.csv with columns time_s, frame, boxer, role, hand, type, target. Re-running resumes.
A boxer with no Punches gets one row with only boxer and role filled in, so their name is kept.

Keys:
  1 - 7        mark a Punch by type: 1 jab, 2 rear straight (cross), 3 lead hook, 4 rear hook, 5 lead uppercut,
               6 rear uppercut, 7 overhand (needs the boxer's Stance). On a Punch by that hand that has no type
               yet (within 0.25 s), it adds the type instead of a new mark
  l / r        mark a Punch by the boxer's left / right hand at this frame, type unknown
  b            the Punch nearest this frame went to the body (again: undo that)
  n            jump to the next Punch without a type
  space        play / pause
  a / d  (or <- / ->)   step one frame back / forward (pauses)
  j / k        jump 1 s back / forward
  [ / ]        slower / faster playback
  u            undo the last change to a mark
  x            delete the mark nearest this frame (within 0.25 s)
  q / Esc      save and quit
"""

import argparse
import csv
import json
import os
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path

from src.punch_types import BY_NUMBER, TYPES, hand_of

HANDS = ("left", "right")
ROLES = ("subject", "opponent")
SPEEDS = (0.1, 0.25, 0.5, 0.75, 1.0)
COLUMNS = ["time_s", "frame", "boxer", "role", "hand", "type", "target"]

# cv2.waitKeyEx codes for arrow keys differ by platform; both are listed.
_LEFT_ARROWS = {2424832, 65361}
_RIGHT_ARROWS = {2555904, 65363}
KEYMAP = {
    **{ord(str(n)): t for n, t in BY_NUMBER.items()}, ord("b"): "body", ord("n"): "next_untyped",
    ord("l"): "left", ord("r"): "right", ord(" "): "toggle",
    ord("a"): "back", ord("d"): "fwd", ord("j"): "back1s", ord("k"): "fwd1s",
    ord("["): "slower", ord("]"): "faster", ord("u"): "undo", ord("x"): "delete",
    ord("q"): "quit", 27: "quit",
    **{k: "back" for k in _LEFT_ARROWS}, **{k: "fwd" for k in _RIGHT_ARROWS},
}


@dataclass(frozen=True, order=True)
class Mark:
    frame: int
    hand: str
    type: str = ""  # a key of punch_types.TYPES, "" = not labelled
    target: str = ""  # "body", or "" = head or not labelled


@dataclass
class LabelSession:
    """Everything the labeller does, without any UI, so it can be tested with scripted keys."""

    n_frames: int
    fps: float
    marks: list[Mark] = field(default_factory=list)
    frame: int = 0
    playing: bool = False
    speed: float = 0.5
    stance: str | None = None  # needed for the numbers 1-7
    _changes: list[tuple[Mark | None, Mark]] = field(default_factory=list)  # undo stack: (before, after)
    message: str = ""

    def _change(self, before: Mark | None, after: Mark):
        if before is not None:
            self.marks.remove(before)
        self.marks.append(after)
        self.marks.sort()
        self._changes.append((before, after))

    def _near(self, marks: list[Mark]) -> Mark | None:
        near = [m for m in marks if abs(m.frame - self.frame) <= 0.25 * self.fps]
        return min(near, key=lambda m: abs(m.frame - self.frame), default=None)

    def _mark_type(self, name: str):
        if self.stance is None:
            self.message = "start with --stance to use 1-7"
            return
        hand = hand_of(name, self.stance)
        mine = [m for m in self.marks if m.hand == hand]
        here = next((m for m in mine if m.frame == self.frame), None) or self._near([m for m in mine if not m.type])
        new = replace(here, type=name) if here else Mark(self.frame, hand, name)
        if new != here:
            self._change(here, new)
        self.message = f"{TYPES[name].label.upper()} ({hand}) at {new.frame / self.fps:.2f}s"

    def command(self, cmd: str) -> bool:
        """Apply one command. Returns False when the session should end."""
        last = self.n_frames - 1
        if cmd in HANDS:
            if any(m.frame == self.frame and m.hand == cmd for m in self.marks):
                self.message = f"{cmd} already marked here"
            else:
                self._change(None, Mark(self.frame, cmd))
                self.message = f"{cmd.upper()} marked at {self.frame / self.fps:.2f}s"
        elif cmd in TYPES:
            self._mark_type(cmd)
        elif cmd == "body":
            m = self._near(self.marks)
            if m is None:
                self.message = "no mark within 0.25 s"
            else:
                self._change(m, replace(m, target="" if m.target else "body"))
                self.message = f"{m.hand.upper()} at {m.frame / self.fps:.2f}s: {'not ' if m.target else ''}to the body"
        elif cmd == "next_untyped":
            todo = [m for m in self.marks if not m.type]
            if todo:
                self.playing = False
                self.frame = next((m for m in todo if m.frame > self.frame), todo[0]).frame
                self.message = f"{len(todo)} without a type"
            else:
                self.message = "every Punch has a type"
        elif cmd == "toggle":
            self.playing = not self.playing and self.frame < last
        elif cmd in ("back", "fwd"):
            self.playing = False
            self.frame = min(max(self.frame + (1 if cmd == "fwd" else -1), 0), last)
        elif cmd in ("back1s", "fwd1s"):
            step = round(self.fps) * (1 if cmd == "fwd1s" else -1)
            self.frame = min(max(self.frame + step, 0), last)
        elif cmd in ("slower", "faster"):
            i = min(range(len(SPEEDS)), key=lambda j: abs(SPEEDS[j] - self.speed))
            i = max(i - 1, 0) if cmd == "slower" else min(i + 1, len(SPEEDS) - 1)
            self.speed = SPEEDS[i]
            self.message = f"speed {self.speed:g}x"
        elif cmd == "undo":
            while self._changes and self._changes[-1][1] not in self.marks:
                self._changes.pop()  # already deleted with x
            if self._changes:
                before, m = self._changes.pop()
                self.marks.remove(m)
                if before is not None:
                    self.marks.append(before)
                    self.marks.sort()
                self.message = f"undid {m.hand.upper()} at {m.frame / self.fps:.2f}s"
            else:
                self.message = "nothing to undo"
        elif cmd == "delete":
            m = self._near(self.marks)
            if m is not None:
                self.marks.remove(m)
                self.message = f"deleted {m.hand.upper()} at {m.frame / self.fps:.2f}s"
            else:
                self.message = "no mark within 0.25 s"
        elif cmd == "quit":
            return False
        return True

    def tick(self):
        """Advance one frame while playing; stop at the end."""
        if self.playing:
            if self.frame < self.n_frames - 1:
                self.frame += 1
            else:
                self.playing = False

    def counts(self) -> dict[str, int]:
        return {h: sum(m.hand == h for m in self.marks) for h in HANDS}


def labels_path(labels_dir: Path, clip: Path, role: str) -> Path:
    return Path(labels_dir) / f"{Path(clip).stem}.{role}.csv"


def save_labels(path: Path, marks: list[Mark], fps: float, boxer: str, role: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for m in sorted(marks):
            w.writerow([f"{m.frame / fps:.3f}", m.frame, boxer, role, m.hand, m.type, m.target])
        if not marks:  # no Punches: still record whose file this is (the split is by boxer)
            w.writerow(["", "", boxer, role, "", "", ""])
    os.replace(tmp, path)


def load_labels(path: Path, boxer: str, role: str) -> list[Mark]:
    """Existing labels for resuming. Refuses a file written for a different boxer or role."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        if row["boxer"] != boxer or row["role"] != role:
            raise ValueError(f"{path} holds labels for boxer {row['boxer']!r} ({row['role']}), "
                             f"not {boxer!r} ({role}); pick another --boxer/--role or move the file")
        if row["frame"] and row["hand"] not in HANDS:
            raise ValueError(f"{path}: bad hand {row['hand']!r}")
        if (row.get("type") or "") not in ("", *TYPES) or (row.get("target") or "") not in ("", "body"):
            raise ValueError(f"{path}: bad type {row.get('type')!r} or target {row.get('target')!r}")
    # files from before types existed have no such columns
    return sorted(Mark(int(r["frame"]), r["hand"], r.get("type") or "", r.get("target") or "") for r in rows if r["frame"])


def load_labels_any(path: Path) -> tuple[str, list[Mark]]:
    """A labels file for whoever it was written for -> (boxer name, marks). For evaluation."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    names = {r["boxer"] for r in rows}
    if len(names) > 1:
        raise ValueError(f"{path} mixes boxers {sorted(names)}")
    if not names:  # header only: written before names were kept for boxers with no Punches
        raise ValueError(f"{path} has no boxer name: open it once with src.label --role .. --boxer NAME and quit")
    boxer = names.pop()
    return boxer, load_labels(path, boxer, rows[0]["role"])


# ---------------------------------------------------------------- UI (OpenCV window)

class FrameSource:
    """Random access to video frames: sequential reads, a small cache for stepping back, seeks otherwise."""

    def __init__(self, path: Path, max_width: int = 1280, cache: int = 120):
        import cv2

        self._cv2 = cv2
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ValueError(f"cannot open video: {path}")
        self.max_width, self.cache_size = max_width, cache
        self.cache: OrderedDict[int, object] = OrderedDict()
        self.next_idx = 0

    def get(self, i: int):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        if i != self.next_idx:
            self.cap.set(self._cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = self.cap.read()
        self.next_idx = i + 1
        if not ok:
            return None
        h, w = frame.shape[:2]
        if w > self.max_width:
            frame = self._cv2.resize(frame, (self.max_width, round(h * self.max_width / w)))
        self.cache[i] = frame
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return frame

    def close(self):
        self.cap.release()


HAND_COLORS = {"left": (255, 160, 0), "right": (60, 60, 255)}  # BGR: blue-ish left, red right


def draw_hud(frame, s: LabelSession, boxer: str, role: str, msg_age: float):
    import cv2

    out = frame.copy()
    h, w = out.shape[:2]
    c = s.counts()
    state = "PLAY" if s.playing else "PAUSED"
    top = (f"{role.upper()} = {boxer}   {s.frame / s.fps:7.2f}s  f{s.frame}/{s.n_frames - 1}   "
           f"{state} {s.speed:g}x   L {c['left']}  R {c['right']}")
    cv2.rectangle(out, (0, 0), (w, 30), (0, 0, 0), -1)
    cv2.putText(out, top, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if s.message and msg_age < 1.5:
        cv2.putText(out, s.message, (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, s.message, (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)

    # timeline: 10 s window around the current frame, marks as ticks
    bar_y, bar_h = h - 46, 22
    cv2.rectangle(out, (0, bar_y), (w, h), (0, 0, 0), -1)
    span = 10 * s.fps
    start = s.frame - span / 2
    for m in s.marks:
        x = int((m.frame - start) / span * w)
        if 0 <= x < w:
            y0 = bar_y + (2 if m.hand == "left" else bar_h // 2)
            cv2.rectangle(out, (x - 1, y0), (x + 1, y0 + bar_h // 2 - 2), HAND_COLORS[m.hand], -1)
    cv2.line(out, (w // 2, bar_y), (w // 2, bar_y + bar_h), (255, 255, 255), 1)
    here = s._near(s.marks)
    if here is not None:
        name = (TYPES[here.type].label if here.type else "no type") + (", body" if here.target else "")
        cv2.putText(out, f"{here.hand}: {name}", (8, h - 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, f"{here.hand}: {name}", (8, h - 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    help_ = "1-7 type  l/r mark  b body  n next  space play  a/d frame  j/k 1s  [/] speed  u undo  x delete  q quit   (boxer's own hands)"
    cv2.putText(out, help_, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return out


def run_ui(video: Path, session: LabelSession, save, boxer: str, role: str):
    import time

    import cv2

    src = FrameSource(video)
    win = "BoxScout labeller"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    msg, msg_t = "", 0.0
    last_good = None
    try:
        while True:
            t0 = time.monotonic()
            frame = src.get(session.frame)
            if frame is None:  # container frame count can overstate; clamp to what decodes
                session.n_frames = max(session.frame, 1)
                session.frame = session.n_frames - 1
                session.playing = False
                frame = last_good if last_good is not None else src.get(session.frame)
                if frame is None:
                    raise ValueError(f"cannot decode frames from {video}")
            last_good = frame
            if session.message != msg:
                msg, msg_t = session.message, time.monotonic()
            cv2.imshow(win, draw_hud(frame, session, boxer, role, time.monotonic() - msg_t))
            delay = 1000 / (session.fps * session.speed) if session.playing else 50
            key = cv2.waitKeyEx(max(1, int(delay - (time.monotonic() - t0) * 1000)))
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the mouse
            if key != -1:
                cmd = KEYMAP.get(key) or KEYMAP.get(key & 0xFF)
                if cmd:
                    before = list(session.marks)
                    if not session.command(cmd):
                        break
                    if session.marks != before:
                        save()
                    continue
            session.tick()
    finally:
        save()
        src.close()
        cv2.destroyAllWindows()


def _saved_stance(events: Path, role: str) -> str | None:
    if not events.is_file():
        return None
    return (json.loads(events.read_text(encoding="utf-8")).get("stances") or {}).get(role)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.label", description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("Keys:")[1].join(["Keys:", ""]))
    ap.add_argument("clip", type=Path)
    ap.add_argument("--role", choices=ROLES, required=True, help="which boxer you are labelling in this pass")
    ap.add_argument("--boxer", required=True,
                    help="that boxer's name or ID, the same in every clip (the Evaluation set is split by boxer)")
    ap.add_argument("--stance", choices=("orthodox", "southpaw"),
                    help="this boxer's Stance, for the numbers 1-7 (default: the one given to src.run for this clip)")
    ap.add_argument("--video", type=Path, help="video to show (default: outputs/<clip>/03_boxers.mp4, else the clip)")
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels"))
    ap.add_argument("--speed", type=float, default=0.5, choices=SPEEDS)
    args = ap.parse_args(argv)

    if not args.clip.is_file():
        ap.error(f"clip not found: {args.clip}")
    boxer = args.boxer.strip()
    if not boxer or "," in boxer:
        ap.error("--boxer must be non-empty and contain no commas")

    from src.video import probe

    video = args.video or args.outputs / args.clip.stem / "03_boxers.mp4"
    if not video.is_file():
        print(f"[label] {video} not found, showing the raw clip (run src.run with --subject/--opponent "
              f"first to see who is who)")
        video = args.clip
    try:
        clip_meta, vid_meta = probe(args.clip), probe(video)
        if abs(vid_meta.frame_count - clip_meta.frame_count) > 1:
            raise ValueError(f"{video} has {vid_meta.frame_count} frames but the clip has {clip_meta.frame_count}")
        out = labels_path(args.labels, args.clip, args.role)
        marks = load_labels(out, boxer, args.role)
    except ValueError as e:
        print(f"error: {e}")
        return 2

    stance = args.stance or _saved_stance(args.outputs / args.clip.stem / "06_events.json", args.role)
    session = LabelSession(n_frames=clip_meta.frame_count, fps=clip_meta.fps, marks=marks, speed=args.speed, stance=stance)
    print(f"[label] Stance: {stance or 'unknown, so the numbers 1-7 are off (give --stance)'}")
    print(f"[label] {len(marks)} existing labels loaded from {out}" if marks else f"[label] new file: {out}")
    run_ui(video, session, lambda: save_labels(out, session.marks, clip_meta.fps, boxer, args.role),
           boxer, args.role)
    c = session.counts()
    print(f"[label] saved {len(session.marks)} Punches (L {c['left']}, R {c['right']}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
