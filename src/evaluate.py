"""Punch detection precision/recall against the Evaluation set, per boxer.

    python -m src.evaluate data/clips/a.mp4 data/clips/b.mp4 ...
    python -m src.evaluate <clips...> --tune BOXER      # grid-search thresholds on BOXER, report the others
    python -m src.evaluate <clips...> --rule model --tune A,B   # train the Punch model on A and B, report the others

For each clip, labels come from data/labels/<clip_stem>.<role>.csv (made with src.label) and
detections are recomputed from outputs/<clip_stem>/05_features.jsonl with the current config, so a
threshold change needs no re-run of the pipeline. Run src.run on each clip first.

A detection matches a label of the same boxer when their times are within --tol seconds (one-to-one,
closest first). Reported per boxer:
  precision / recall      matched regardless of hand ("found the Punch")
  strict P / R            hand must match too (Habits are per hand) - this is the M4 done-test (>= 0.7)
Labels on identity-uncertain frames are left out of those (the pipeline makes no claims there) and counted.
  strict R all            strict recall over every label, excluded ones too, so leaving more frames out can't
                          make recall look better

--tune never edits config.py: it prints the best thresholds for the tuning boxer, and how the other
boxers score with them, so you can decide (the Evaluation set is split by boxer, never by clip).
"""

import argparse
import dataclasses
import itertools
import json
from pathlib import Path

from src import punch_model
from src.config import Config
from src.events import model_windows, punches_for
from src.features import HANDS, IDENTS, hand_series
from src.label import load_labels_any
from src.punch_types import TYPES

TOL_S = 0.25
GRID = {
    "punch_min_speed": (1.5, 2.0, 2.5, 3.0, 4.0),
    "punch_min_rise": (0.2, 0.3, 0.4),
    "punch_min_elbow_deg": (130.0, 140.0, 150.0, 160.0),
    "punch_min_peak_ext": (0.6, 0.7, 0.8, 0.9),
}
APPROACH_GRID = {  # fixed before tuning (docs/plan-v0.md, 2026-12-09 grilling)
    "punch_min_approach": (0.2, 0.3, 0.4, 0.5),
    "punch_max_target_d": (0.6, 0.8, 1.0, 1.5, 99.0),
    "punch_min_approach_speed": (1.5, 2.5, 4.0),
    "punch_approach_min_elbow_deg": (0.0, 130.0, 150.0),
}
FILTER_GRID = {**GRID,  # (0, 99) is no filter, so the plain extension rule is in the grid
               "punch_filter_min_approach": (0.0, 0.1, 0.2, 0.3),
               "punch_filter_max_target_d": (0.8, 1.0, 1.5, 99.0)}
GRIDS = {"extension": GRID, "approach": APPROACH_GRID, "extension_approach": FILTER_GRID}


@dataclasses.dataclass
class Sequence:
    """One boxer in one clip: features, fps, labels (frame, hand) and which frames are identity-uncertain."""
    clip: str
    boxer: str
    role: str
    fps: float
    series: dict
    labels: list[tuple[int, str]]
    excluded: int
    uncertain_labels: list[tuple[int, str]] = dataclasses.field(default_factory=list)  # the excluded ones
    features: list[dict] = dataclasses.field(default_factory=list, repr=False)  # both boxers (trained model only)
    types: dict = dataclasses.field(default_factory=dict)  # {(frame, hand): Punch type}, where labelled


def load_sequences(clips: list[Path], outputs: Path, labels_dir: Path) -> list[Sequence]:
    seqs = []
    for clip in clips:
        d = outputs / clip.stem
        feats_path = d / "05_features.jsonl"
        if not feats_path.is_file():
            raise ValueError(f"{feats_path} missing: run src.run {clip} --subject .. --opponent .. first")
        fps = json.load(open(d / "00_meta.json", encoding="utf-8"))["video"]["fps"]
        with open(feats_path, encoding="utf-8") as fh:
            feats = [json.loads(line) for line in fh]
        found = False
        for role in ("subject", "opponent"):
            lp = labels_dir / f"{clip.stem}.{role}.csv"
            if not lp.is_file():
                continue
            found = True
            boxer, marks = load_labels_any(lp)
            keep = [(m.frame, m.hand) for m in marks if m.frame < len(feats) and not feats[m.frame]["uncertain"]]
            dropped = [(m.frame, m.hand) for m in marks if m.frame >= len(feats) or feats[m.frame]["uncertain"]]
            seqs.append(Sequence(clip.stem, boxer, role, fps, {h: hand_series(feats, role, h) for h in HANDS},
                                 keep, len(dropped), dropped, feats,
                                 {(m.frame, m.hand): m.type for m in marks if m.type}))
        if not found:
            raise ValueError(f"no labels for {clip.stem} in {labels_dir} (make them with src.label)")
    return seqs


def match(dets: list[tuple[int, str]], labels: list[tuple[int, str]], tol_frames: float) -> list[tuple[int, int]]:
    """One-to-one pairs (det index, label index) within tol, closest pairs first."""
    pairs = sorted((abs(d[0] - l[0]), i, j) for i, d in enumerate(dets) for j, l in enumerate(labels)
                   if abs(d[0] - l[0]) <= tol_frames)
    used_d, used_l, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_d and j not in used_l:
            used_d.add(i)
            used_l.add(j)
            out.append((i, j))
    return out


def examples(seqs: list[Sequence], cfg: Config) -> list[punch_model.Example]:
    """Sequences as the trained model reads them."""
    out = []
    for s in seqs:
        both = {i: s.series if i == s.role else {h: hand_series(s.features, i, h) for h in HANDS} for i in IDENTS}
        w, _ = model_windows(s.features, both, s.role, s.fps, cfg)
        out.append(punch_model.Example(s.clip, s.boxer, s.fps, w, s.labels, s.uncertain_labels))
    return out


def score_model(seqs: list[Sequence], boxers: list[str], cfg: Config, tol_s: float = TOL_S) -> tuple[float, dict]:
    """Train the Punch model on these boxers -> (its cut-off, scores for everyone). See punch_model.held_out."""
    _check_known(seqs, boxers)
    cutoff, scores = punch_model.held_out(examples(seqs, cfg), boxers, tol_s)
    return cutoff, score(seqs, cfg, tol_s, [punch_model.peaks(x, cutoff, s.fps) for s, x in zip(seqs, scores)])


def score(seqs: list[Sequence], cfg: Config, tol_s: float = TOL_S,
          found: list[list[tuple[int, str]]] | None = None) -> dict[str, dict]:
    """Per boxer: counts and precision/recall (loose and strict). `found` replaces the rule's (peak, hand) per sequence."""
    acc: dict[str, dict] = {}
    for n, s in enumerate(seqs):
        dets = found[n] if found is not None else sorted(
            (p["peak"], h) for h in HANDS for p in punches_for(s.series[h], s.fps, cfg))
        pairs = match(dets, s.labels, tol_s * s.fps)
        a = acc.setdefault(s.boxer, {"detections": 0, "labels": 0, "matched": 0, "hand_ok": 0, "excluded": 0,
                                     "hand_ok_all": 0, "by_type": {},
                                     "clips": []})
        a["detections"] += len(dets)
        a["labels"] += len(s.labels)
        a["matched"] += len(pairs)
        right = {s.labels[j] for i, j in pairs if dets[i][1] == s.labels[j][1]}
        for lab in s.labels:
            if lab in s.types:
                t = a["by_type"].setdefault(s.types[lab], [0, 0])
                t[0] += lab in right
                t[1] += 1
        a["hand_ok"] += sum(dets[i][1] == s.labels[j][1] for i, j in pairs)
        a["excluded"] += s.excluded
        everything = s.labels + s.uncertain_labels
        a["hand_ok_all"] += sum(dets[i][1] == everything[j][1] for i, j in match(dets, everything, tol_s * s.fps))
        a["clips"].append(f"{s.clip}:{s.role}")
    for a in acc.values():
        div = lambda x, y: round(x / y, 3) if y else None  # noqa: E731
        a.update(precision=div(a["matched"], a["detections"]), recall=div(a["matched"], a["labels"]),
                 strict_precision=div(a["hand_ok"], a["detections"]), strict_recall=div(a["hand_ok"], a["labels"]),
                 strict_recall_all=div(a["hand_ok_all"], a["labels"] + a["excluded"]))
    return acc


def f1(p, r) -> float:
    return 0.0 if not p or not r else 2 * p * r / (p + r)


def pooled(scores: dict[str, dict], boxers: list[str]) -> dict:
    """Counts summed over a group of boxers, with precision/recall from the sums (each Punch weighs the same)."""
    keys = ("detections", "labels", "matched", "hand_ok", "excluded", "hand_ok_all")
    a = {k: sum(scores[b][k] for b in boxers if b in scores) for k in keys}
    div = lambda x, y: round(x / y, 3) if y else None  # noqa: E731
    a.update(precision=div(a["matched"], a["detections"]), recall=div(a["matched"], a["labels"]),
             strict_precision=div(a["hand_ok"], a["detections"]), strict_recall=div(a["hand_ok"], a["labels"]),
             strict_recall_all=div(a["hand_ok_all"], a["labels"] + a["excluded"]))
    return a


def _check_known(seqs: list[Sequence], group: list[str]):
    known = {s.boxer for s in seqs}
    missing = [b for b in group if b not in known]
    if missing:
        raise ValueError(f"no labelled sequences for boxer {missing[0]!r} (have: {', '.join(sorted(known))})")


def tune(seqs: list[Sequence], boxers: str | list[str], base: Config, tol_s: float = TOL_S) -> tuple[dict, dict]:
    """Grid-search the grid of base.punch_rule on one boxer's, or a group's, sequences (strict F1 of the
    pooled counts). Returns (best params, scores for everyone)."""
    group = [boxers] if isinstance(boxers, str) else list(boxers)
    _check_known(seqs, group)
    grid = GRIDS[base.punch_rule]
    mine = [s for s in seqs if s.boxer in group]
    best, best_f = {}, -1.0
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values))
        r = pooled(score(mine, dataclasses.replace(base, **params), tol_s), group)
        f = f1(r["strict_precision"], r["strict_recall"])
        if f > best_f:
            best, best_f = params, f
    return best, score(seqs, dataclasses.replace(base, **best), tol_s)


def _print(scores: dict[str, dict], tuned_on: list[str] | None = None):
    fmt = lambda v: "  -  " if v is None else f"{v:5.2f}"  # noqa: E731

    def row(name, a, tag=""):
        print(f"{name:20} {a['labels']:6d} {a['detections']:5d}  {fmt(a['precision'])} {fmt(a['recall'])}  "
              f"{fmt(a['strict_precision']):>8} {fmt(a['strict_recall']):>8}  {a['excluded']:8d} "
              f"{fmt(a['strict_recall_all']):>12}{tag}")

    print(f"{'boxer':20} {'labels':>6} {'dets':>5}  {'P':>5} {'R':>5}  {'strict P':>8} {'strict R':>8}  excluded  strict R all")
    for b, a in sorted(scores.items()):
        row(b, a, "" if tuned_on is None else ("  (tuned on)" if b in tuned_on else "  (held out)"))
    if tuned_on is not None:
        held = [b for b in scores if b not in tuned_on]
        if len(tuned_on) > 1:
            row("tuned on (pooled)", pooled(scores, tuned_on))
        if len(held) > 1:
            row("held out (pooled)", pooled(scores, held))


def _print_types(scores: dict[str, dict]):
    """Recall per Punch type, over the labels that have one. Precision can't be split: detections have no type."""
    total: dict[str, list[int]] = {}
    for a in scores.values():
        for name, (found, n) in a["by_type"].items():
            t = total.setdefault(name, [0, 0])
            t[0] += found
            t[1] += n
    if total:
        print("found by Punch type, all boxers above (right hand, usable frames): " + ", ".join(
            f"{TYPES[k].label} {total[k][0]}/{total[k][1]}" for k in TYPES if k in total))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.evaluate", description=__doc__.splitlines()[0])
    ap.add_argument("clips", type=Path, nargs="+")
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels"))
    ap.add_argument("--tol", type=float, default=TOL_S, help="seconds between a label and a detected peak")
    ap.add_argument("--tune", metavar="BOXER[,BOXER...]",
                    help="grid-search thresholds on these boxers (pooled); report the rest as held out")
    ap.add_argument("--rule", choices=sorted([*GRIDS, "model"]), help="Punch rule to score (default: config.py's punch_rule)")
    args = ap.parse_args(argv)
    cfg = Config() if args.rule is None else dataclasses.replace(Config(), punch_rule=args.rule)
    try:
        seqs = load_sequences(args.clips, args.outputs, args.labels)
        if args.tune:
            group = [b.strip() for b in args.tune.split(",") if b.strip()]
            if cfg.punch_rule == "model":
                cutoff, scores = score_model(seqs, group, cfg, args.tol)
                print(f"Punch model trained on {', '.join(group)}, cut-off {cutoff:.2f}; every part of a clip is scored "
                      "by a model that never saw that part")
            else:
                best, scores = tune(seqs, group, cfg, args.tol)
                print(f"best {cfg.punch_rule} thresholds for {', '.join(group)} (strict F1): {best}")
            _print(scores, group)
            _print_types({b: a for b, a in scores.items() if b not in group})
            held = [a for b, a in scores.items() if b not in group]
            if not held:
                print("warning: no other boxer to report on; the done-test needs a held-out boxer")
            print("config.py is unchanged" + ("" if cfg.punch_rule == "model" else
                                              ": copy the values above into it if you accept them"))
        elif cfg.punch_rule == "model":
            raise ValueError("--rule model needs --tune BOXER,BOXER: the boxers to train on (the others are the test)")
        else:
            scores = score(seqs, cfg, args.tol)
            _print(scores)
            _print_types(scores)
    except ValueError as e:
        print(f"error: {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
