"""Score pose keypoints against true joints (arms only: shoulders, elbows, wrists).

    python -m src.eval_pose <clip>                 # the pipeline's 04_poses.jsonl, as produced
    python -m src.eval_pose <clip> --model x       # RTMPose-s/m/x run on the TRUE boxes (pose quality alone)

Truth comes from data/clips/<clip_stem>.gt_pose.json (see src.import_harmony4d). Writes
outputs/<clip_stem>/eval_pose[_<model>].json and prints a table.

Per joint group, split into frames where the true boxes are apart (IoU < 0.1) or overlapping:
  shown    share of true joints the pose output did not mask
  pck20    of the shown joints, share within 0.2 torso lengths of the truth
  median   median error of shown joints, in torso lengths
and the L/R wrist swap rate (both wrists shown, true wrists > 0.3 torso apart, crossed is closer).
Torso = one median true torso length per person per clip, like Body scale.
Pipeline mode matches its boxers to true people per frame by box IoU >= 0.5; true people with no
match count against `matched` (identity-uncertain frames have no pose, so they land there).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.track import iou_matrix

GROUPS = {"shoulder": (5, 6), "elbow": (7, 8), "wrist": (9, 10)}
BUCKETS = ("apart", "overlap")
OVERLAP_IOU = 0.1
MATCH_IOU = 0.5
PCK = 0.2
SWAP_MIN_SEP = 0.3


def _arr(kpts: list) -> np.ndarray:
    return np.array([[np.nan, np.nan] if p is None else p for p in kpts], float)


def load_truth(path: Path) -> dict:
    """gt_pose.json -> {"frames": [{person: {"box", "kpts" (17,2 NaN), "torso_px"}}], "torso": {person: median}}."""
    data = json.load(open(path, encoding="utf-8"))
    frames = [{p: {"box": r["box"], "kpts": _arr(r["kpts"]), "torso_px": r["torso_px"]} for p, r in f.items()}
              for f in data["frames"]]
    torsos: dict[str, list] = {}
    for f in frames:
        for p, r in f.items():
            if r["torso_px"]:
                torsos.setdefault(p, []).append(r["torso_px"])
    return {"frames": frames, "torso": {p: float(np.median(v)) for p, v in torsos.items()}, "source": data.get("source")}


def _bucket(people: dict) -> str:
    boxes = [r["box"] for r in people.values()]
    if len(boxes) < 2:
        return "apart"
    iou = iou_matrix(np.array(boxes, float), np.array(boxes, float))
    np.fill_diagonal(iou, 0)
    return "overlap" if iou.max() >= OVERLAP_IOU else "apart"


def _match(people: dict, preds: list[dict]) -> dict[str, np.ndarray]:
    names = list(people)
    if not names or not preds:
        return {}
    iou = iou_matrix(np.array([people[n]["box"] for n in names], float), np.array([p["box"] for p in preds], float))
    r, c = linear_sum_assignment(-iou)
    return {names[i]: preds[j]["kpts"] for i, j in zip(r, c) if iou[i, j] >= MATCH_IOU}


def evaluate(pred_frames: list[list[dict]], truth: dict, frames: list[int] | None = None) -> dict:
    """pred_frames[f] = [{"box": xyxy, "kpts": (17,2) with NaN for masked}]. Returns the report dict."""
    tf = truth["frames"]
    idx = frames if frames is not None else range(min(len(tf), len(pred_frames)))
    err = {(g, b): [] for g in GROUPS for b in BUCKETS}  # error in torso units, NaN = not shown
    swaps = {b: [] for b in BUCKETS}
    person_frames = matched = 0
    for f in idx:
        people = tf[f]
        if not people:
            continue
        b = _bucket(people)
        m = _match(people, pred_frames[f])
        person_frames += len(people)
        matched += len(m)
        for p, pred in m.items():
            gt, torso = people[p]["kpts"], truth["torso"][p]
            for g, js in GROUPS.items():
                for j in js:
                    if np.isnan(gt[j]).any():
                        continue
                    err[(g, b)].append(np.nan if np.isnan(pred[j]).any() else float(np.linalg.norm(pred[j] - gt[j]) / torso))
            gl, gr, pl, pr = gt[9], gt[10], pred[9], pred[10]
            if not np.isnan([gl, gr, pl, pr]).any() and np.linalg.norm(gl - gr) > SWAP_MIN_SEP * torso:
                straight = np.linalg.norm(pl - gl) + np.linalg.norm(pr - gr)
                crossed = np.linalg.norm(pl - gr) + np.linalg.norm(pr - gl)
                swaps[b].append(crossed < straight)
    report = {"person_frames": person_frames, "matched": round(matched / person_frames, 3) if person_frames else 0.0,
              "groups": {}, "lr_swap": {}}
    for g in GROUPS:
        report["groups"][g] = {}
        for b in BUCKETS:
            e = np.array(err[(g, b)], float)
            shown = e[~np.isnan(e)]
            report["groups"][g][b] = {
                "n": int(len(e)),
                "shown": round(float(len(shown) / len(e)), 3) if len(e) else None,
                "pck20": round(float((shown < PCK).mean()), 3) if len(shown) else None,
                "median": round(float(np.median(shown)), 3) if len(shown) else None,
            }
    for b in BUCKETS:
        report["lr_swap"][b] = {"n": len(swaps[b]), "rate": round(float(np.mean(swaps[b])), 3) if swaps[b] else None}
    return report


def pipeline_predictions(poses_jsonl: Path, boxers_json: Path) -> list[list[dict]]:
    """04_poses.jsonl + 03_boxers.json -> per-frame predictions (boxer boxes with their masked keypoints)."""
    from src.pose import kpts_from_record

    boxers = json.load(open(boxers_json, encoding="utf-8"))["frames"]
    out = []
    with open(poses_jsonl, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            b = boxers[r["frame"]]
            out.append([{"box": b[i], "kpts": kpts_from_record(r[i])} for i in ("subject", "opponent")
                        if r.get(i) is not None and b.get(i) is not None])
    return out


def model_predictions(clip: Path, truth: dict, estimator, kpt_thr: float, frames: list[int]) -> tuple[list, float]:
    """Run a pose estimator on the TRUE boxes of the chosen frames. Returns (predictions, ms per frame)."""
    from src.keypoints import mask
    from src.video import iter_frames

    want = set(frames)
    preds: list[list[dict]] = [[] for _ in truth["frames"]]
    spent = 0.0
    for f, img in iter_frames(clip):
        if f >= len(truth["frames"]):
            break
        if f not in want or not truth["frames"][f]:
            continue
        boxes = [r["box"] for r in truth["frames"][f].values()]
        t0 = time.perf_counter()
        k, s = estimator(img, boxes)
        spent += time.perf_counter() - t0
        preds[f] = [{"box": bx, "kpts": mask(k[i], s[i], kpt_thr)} for i, bx in enumerate(boxes)]
    return preds, spent / max(len(want), 1) * 1000


def format_report(r: dict, title: str) -> str:
    lines = [title, f"  true person-frames {r['person_frames']}, matched {r['matched']:.1%}"]
    lines.append(f"  {'joint':9} {'bucket':8} {'n':>6} {'shown':>6} {'pck20':>6} {'median':>7}")
    for g, by in r["groups"].items():
        for b, s in by.items():
            fmt = lambda v, p=False: "   -  " if v is None else (f"{v:6.1%}" if p else f"{v:7.3f}")  # noqa: E731
            lines.append(f"  {g:9} {b:8} {s['n']:6d} {fmt(s['shown'], True)} {fmt(s['pck20'], True)} {fmt(s['median'])}")
    for b, s in r["lr_swap"].items():
        rate = "-" if s["rate"] is None else f"{s['rate']:.1%}"
        lines.append(f"  L/R wrist swaps, {b}: {rate} of {s['n']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from src.config import POSE_MODELS, Config

    ap = argparse.ArgumentParser(prog="python -m src.eval_pose", description=__doc__.splitlines()[0])
    ap.add_argument("clip", type=Path)
    ap.add_argument("--model", choices=sorted(POSE_MODELS), help="run this RTMPose size on the true boxes instead")
    ap.add_argument("--truth", type=Path, help="default: <clip folder>/<clip_stem>.gt_pose.json")
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--step", type=int, default=1, help="model mode: score every Nth frame (faster)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    truth_path = args.truth or args.clip.with_name(args.clip.stem + ".gt_pose.json")
    if not truth_path.is_file():
        ap.error(f"no truth file {truth_path} (make one with src.import_harmony4d)")
    truth = load_truth(truth_path)
    out_dir = args.outputs / args.clip.stem
    cfg = Config()

    if args.model:
        if not args.clip.is_file():
            ap.error(f"clip not found: {args.clip}")
        from src.run import make_pose_estimator
        import dataclasses

        frames = list(range(0, len(truth["frames"]), max(args.step, 1)))
        est = make_pose_estimator(dataclasses.replace(cfg, pose_model=args.model), args.device)
        preds, ms = model_predictions(args.clip, truth, est, cfg.pose_kpt_thr, frames)
        report = evaluate(preds, truth, frames)
        report.update(mode="model", model=args.model, ms_per_frame=round(ms, 1), step=args.step)
        title = f"RTMPose-{args.model} on true boxes, every {args.step} frame(s), {ms:.0f} ms/frame"
        dst = out_dir / f"eval_pose_{args.model}.json"
    else:
        poses, boxers = out_dir / "04_poses.jsonl", out_dir / "03_boxers.json"
        if not poses.is_file() or not boxers.is_file():
            ap.error(f"{poses} or {boxers} missing: run src.run with --subject/--opponent first")
        report = evaluate(pipeline_predictions(poses, boxers), truth)
        summary = json.load(open(out_dir / "04_pose_summary.json", encoding="utf-8"))
        report.update(mode="pipeline", model=summary.get("model"))
        title = f"pipeline 04_poses.jsonl (RTMPose-{summary.get('model')}, own boxes and identities)"
        dst = out_dir / "eval_pose.json"

    report["truth"] = truth["source"]
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(dst, "w"), indent=1)
    print(format_report(report, title))
    print(f"-> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
