"""Score 02_tracks.json against ground-truth person boxes.

    python -m src.eval_tracks outputs/<clip>/02_tracks.json data/clips/<clip>.gt.json
    python -m src.eval_tracks outputs/<clip>/03_boxers.json data/clips/<clip>.gt.json

03_boxers.json is scored as two tracks (Subject = ID 1, Opponent = ID 2), with its
Identity-uncertain frames left out of both sides.

Ground truth format: {"frames": [{"<person>": [x1, y1, x2, y2], ...}, ...]}, one dict per frame.
For each GT person per frame, the matched track is the one with the best IoU >= --iou (one-to-one
per frame, Hungarian). Reported per person:
  coverage    frames where some track matched / frames the person is in the GT
  ids         distinct track IDs that covered them (1 = perfect)
  switches    times the matched ID changed between matched frames (ID switch)
  main_id     the ID covering them most, and its share of matched frames
"""

import argparse
import json
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.track import iou_matrix


def match_frame(gt: dict[str, list], tracks: list[dict], min_iou: float) -> dict[str, int]:
    names = list(gt)
    if not names or not tracks:
        return {}
    iou = iou_matrix(np.array([gt[n] for n in names], float), np.array([t["box"] for t in tracks], float))
    r, c = linear_sum_assignment(-iou)
    return {names[i]: tracks[j]["id"] for i, j in zip(r, c) if iou[i, j] >= min_iou}


def evaluate(track_frames: list[list[dict]], gt_frames: list[dict], min_iou: float = 0.5) -> dict:
    n = min(len(track_frames), len(gt_frames))
    per: dict[str, dict] = {}
    for f in range(n):
        m = match_frame(gt_frames[f], track_frames[f], min_iou)
        for name in gt_frames[f]:
            p = per.setdefault(name, {"present": 0, "matched": 0, "ids": Counter(), "switches": 0, "_last": None,
                                      "switch_frames": []})
            p["present"] += 1
            tid = m.get(name)
            if tid is None:
                continue
            p["matched"] += 1
            p["ids"][tid] += 1
            if p["_last"] is not None and tid != p["_last"]:
                p["switches"] += 1
                p["switch_frames"].append(f)
            p["_last"] = tid
    out = {}
    for name, p in sorted(per.items()):
        main_id, main_n = p["ids"].most_common(1)[0] if p["ids"] else (None, 0)
        out[name] = {
            "coverage": round(p["matched"] / p["present"], 3) if p["present"] else 0.0,
            "ids": len(p["ids"]),
            "switches": p["switches"],
            "switch_frames": p["switch_frames"],
            "main_id": main_id,
            "main_id_share": round(main_n / p["matched"], 3) if p["matched"] else 0.0,
            "id_frames": dict(p["ids"].most_common()),
        }
    return out


def boxers_to_tracks(boxers: dict) -> tuple[list[list[dict]], set[int]]:
    """03_boxers.json -> (track frames with Subject=1/Opponent=2, set of identity-uncertain frames)."""
    frames, uncertain = [], set()
    for f, rec in enumerate(boxers["frames"]):
        frames.append([{"id": i, "box": rec[k]} for i, k in ((1, "subject"), (2, "opponent")) if rec[k] is not None])
        if rec["uncertain"]:
            uncertain.add(f)
    return frames, uncertain


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.eval_tracks", description=__doc__.splitlines()[0])
    ap.add_argument("tracks")
    ap.add_argument("gt")
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args(argv)
    data = json.load(open(args.tracks, encoding="utf-8"))
    gt = json.load(open(args.gt, encoding="utf-8"))["frames"]
    if "seeds" in data:  # 03_boxers.json
        tracks, uncertain = boxers_to_tracks(data)
        keep = [f for f in range(min(len(tracks), len(gt))) if f not in uncertain]
        tracks, gt = [tracks[f] for f in keep], [gt[f] for f in keep]
        print(f"scoring Subject=ID 1, Opponent=ID 2 on {len(keep)} frames "
              f"({len(uncertain)} identity-uncertain frames left out; frame numbers below are re-indexed)")
    else:
        tracks = data["frames"]
    for name, r in evaluate(tracks, gt, args.iou).items():
        print(f"{name}: coverage {r['coverage']:.1%}, {r['ids']} IDs, {r['switches']} switches, "
              f"main ID {r['main_id']} ({r['main_id_share']:.1%})")
        print(f"    frames per ID: {r['id_frames']}")
        if r["switch_frames"]:
            print(f"    switches at frames: {r['switch_frames'][:20]}{' ...' if len(r['switch_frames']) > 20 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
