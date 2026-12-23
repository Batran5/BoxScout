"""BoxScout CLI: python -m src.run <clip> [--subject ID --opponent ID] [--rounds ...] [--det tiny|m] [--pose s|m|x] [--force]

Stages so far:
  ingest  -> 00_meta.json, 00_reencoded.mp4   (probe, Capture-protocol warnings, rounds)
  detect  -> 01_detections.json               (people boxes + scores per frame)
  track   -> 02_tracks.json, 02_tracks.mp4    (ByteTrack IDs; pick Subject/Opponent from here)
  select  -> 03_boxers.json, 03_boxers.mp4    (Subject/Opponent across overlaps; needs --subject/--opponent)
  pose    -> 04_poses.jsonl, 04_pose_summary.json, 04_pose_overlay.mp4  (RTMPose, Body scale, coverage)
  events  -> 05_features.jsonl, 06_events.json, 06_events.mp4  (Punches, Return/Opposite drop; --stance)
  report  -> 07_stats.json, evidence/<habit>_<hand>/NN.mp4  (rates + CIs, Flags, Evidence clips)
  coach   -> 08_report.html, 08_report.mp4  (the coach's page; the video needs ffmpeg)
A stage skips itself when its artifacts exist, unless --force is given or an earlier stage re-ran.
"""

import argparse
import dataclasses
import sys
import json
import time
from pathlib import Path

from src.artifacts import ClipArtifacts
from src.coach_report import write_report
from src.guards import GUARDS
from src.config import DET_MODELS, POSE_MODELS, Config
from src.events import find_events
from src.features import build_features
from src.pose import analyse, estimate
from src import punch_model
from src.report import build_stats, write_evidence
from src.render import draw_events, draw_frame_index, draw_identities, draw_poses, draw_tracks, event_annotations
from src.stats import BY_STYLE
from src.select_boxers import SelectParams, select
from src.track import ByteTracker, summarize
from src.video import VideoMeta, iter_frames, probe, video_writer

META = "00_meta.json"
REENCODED = "00_reencoded.mp4"
DETECTIONS = "01_detections.json"
TRACKS = "02_tracks.json"
TRACKS_VIDEO = "02_tracks.mp4"
BOXERS = "03_boxers.json"
BOXERS_VIDEO = "03_boxers.mp4"
POSES = "04_poses.jsonl"
POSE_SUMMARY = "04_pose_summary.json"
POSE_VIDEO = "04_pose_overlay.mp4"
FEATURES = "05_features.jsonl"
EVENTS = "06_events.json"
EVENTS_VIDEO = "06_events.mp4"
STATS = "07_stats.json"
EVIDENCE_DIR = "evidence"
COACH_PAGE = "08_report.html"
COACH_VIDEO = "08_report.mp4"
REPORT_PARAMS = ("flag_", "stats_", "evidence_", "usual_", "style_")
EVENT_PARAMS = ("punch_", "event_", "guard_", "habit_", "return_")


def parse_timestamp(s: str) -> float:
    """'m:ss', 'h:mm:ss' or plain seconds -> seconds."""
    parts = s.strip().split(":")
    if not 1 <= len(parts) <= 3 or any(p == "" for p in parts):
        raise ValueError(f"bad timestamp: {s!r}")
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    return total


def parse_rounds(spec: str | None, duration_s: float) -> list[dict]:
    """'0:00-3:00,4:00-7:00' -> [{round, start_s, end_s}]. No spec means the whole clip is round 1."""
    if not spec:
        return [{"round": 1, "start_s": 0.0, "end_s": round(duration_s, 3)}]
    rounds = []
    prev_end = 0.0
    for i, chunk in enumerate(spec.split(","), start=1):
        try:
            a, b = chunk.split("-")
        except ValueError:
            raise ValueError(f"bad round {chunk!r}: expected start-end") from None
        start, end = parse_timestamp(a), parse_timestamp(b)
        if not start < end:
            raise ValueError(f"round {i}: start must be before end ({chunk!r})")
        if start < prev_end:
            raise ValueError(f"round {i} overlaps or is out of order ({chunk!r})")
        if end > duration_s + 0.5:  # small tolerance for container rounding
            raise ValueError(f"round {i} ends at {end:.1f}s but the clip is {duration_s:.1f}s")
        rounds.append({"round": i, "start_s": start, "end_s": min(end, duration_s)})
        prev_end = end
    return rounds


def protocol_warnings(meta: VideoMeta, cfg: Config) -> list[str]:
    """Capture-protocol checks we can make from the file alone. Each warning blocks Flags (ADR 0001)."""
    warnings = []
    if meta.fps < cfg.min_fps:
        warnings.append(f"fps<{cfg.min_fps:g}")
    return warnings


def stage_ingest(art: ClipArtifacts, rounds_spec: str | None, cfg: Config, force: bool) -> tuple[dict, bool]:
    if not force and art.exists(META, REENCODED):
        cached = art.read_json(META)
        rounds = parse_rounds(rounds_spec, cached["video"]["duration_s"])
        if rounds != cached["rounds"]:  # --rounds changed: update meta, no need to re-encode
            cached["rounds"] = rounds
            art.write_json(META, cached)
            print(f"[ingest] cached video, rounds updated: {art.path(META)}")
        else:
            print(f"[ingest] cached: {art.path(META)}")
        return cached, False

    meta = probe(art.clip)
    rounds = parse_rounds(rounds_spec, meta.duration_s)  # validate before the slow re-encode

    decoded = 0
    with video_writer(art.path(REENCODED), meta.fps, (meta.width, meta.height)) as w:
        for _, frame in iter_frames(art.clip):
            w.write(frame)
            decoded += 1

    out = {
        "clip": str(art.clip),
        "video": meta.to_dict(),
        "frames_decoded": decoded,  # the container's frame_count can be wrong; this is what we actually read
        "rounds": rounds,
        "protocol_warnings": protocol_warnings(meta, cfg),
        "config": cfg.to_dict(),
    }
    art.write_json(META, out)
    print(f"[ingest] {decoded} frames @ {meta.fps:g} fps -> {art.dir}")
    for wmsg in out["protocol_warnings"]:
        print(f"[ingest] protocol warning: {wmsg} (Flags will be suppressed)")
    return out, True


class _Progress:
    def __init__(self, stage: str, total: int):
        self.stage, self.total, self.t0, self.last = stage, total, time.monotonic(), 0.0

    def tick(self, done: int):
        now = time.monotonic()
        if now - self.last >= 5 or done == self.total:
            rate = done / max(now - self.t0, 1e-9)
            eta = (self.total - done) / rate if rate else 0
            print(f"[{self.stage}] {done}/{self.total} frames  {rate:.1f} fps  eta {eta / 60:.1f} min", flush=True)
            self.last = now


def make_detector(cfg: Config, device: str):
    from src.detect import PersonDetector

    url, input_size = DET_MODELS[cfg.det_model]
    return PersonDetector(url, input_size, cfg.det_score_thr, device)


def stage_detect(art: ClipArtifacts, meta: dict, cfg: Config, device: str, force: bool) -> tuple[list, bool]:
    if not force and art.exists(DETECTIONS):
        cached = art.read_json(DETECTIONS)
        if cached.get("model") == cfg.det_model:
            print(f"[detect] cached: {art.path(DETECTIONS)}")
            return cached["frames"], False
        print(f"[detect] cached detections came from {cached.get('model')!r}, re-running with {cfg.det_model!r}")

    detector = make_detector(cfg, device)
    prog = _Progress("detect", meta["frames_decoded"])
    frames = []
    for i, frame in iter_frames(art.clip):
        dets = detector(frame)
        frames.append([[round(float(v), 1) for v in d[:4]] + [round(float(d[4]), 3)] for d in dets])
        prog.tick(i + 1)
    art.write_json(DETECTIONS, {
        "model": cfg.det_model, "format": "per frame: [x1, y1, x2, y2, score]", "frames": frames,
    })
    return frames, True


def stage_track(art: ClipArtifacts, meta: dict, detections: list, cfg: Config, force: bool) -> tuple[dict, bool]:
    if not force and art.exists(TRACKS, TRACKS_VIDEO):
        print(f"[track] cached: {art.path(TRACKS)}")
        return art.read_json(TRACKS), False

    fps = meta["video"]["fps"]
    tracker = ByteTracker(
        fps=fps, high_thr=cfg.track_high_thr, new_thr=cfg.track_new_thr, match_thr=cfg.track_match_thr,
        low_match_thr=cfg.track_low_match_thr, tentative_match_thr=cfg.track_tentative_match_thr,
        buffer_s=cfg.track_buffer_s, low_thr=cfg.det_score_thr,
    )
    frames = [tracker.update(d) for d in detections]
    out = {"fps": fps, "tracks": summarize(frames), "frames": frames}
    art.write_json(TRACKS, out)

    v = meta["video"]
    with video_writer(art.path(TRACKS_VIDEO), fps, (v["width"], v["height"])) as w:
        for i, frame in iter_frames(art.clip):
            if i >= len(frames):
                break
            w.write(draw_frame_index(draw_tracks(frame, frames[i]), i, fps))

    print(f"[track] {len(out['tracks'])} track IDs -> {art.path(TRACKS_VIDEO)}")
    for tid, s in out["tracks"].items():
        print(f"[track]   ID {tid}: frames {s['first_frame']}-{s['last_frame']} ({s['n_frames']} seen)")
    return out, True


def stage_select(art: ClipArtifacts, meta: dict, tracks: dict, subject: int, opponent: int,
                 at: str | None, force: bool) -> tuple[dict, bool]:
    fps = meta["video"]["fps"]
    at_frame = round(parse_timestamp(at) * fps) if at else None
    if at_frame is not None and not 0 <= at_frame < len(tracks["frames"]):
        raise ValueError(f"--at {at} is outside the clip")
    if not force and art.exists(BOXERS, BOXERS_VIDEO):
        cached = art.read_json(BOXERS)
        same_anchor = at_frame is None or cached.get("seed_frame") == at_frame
        same_params = cached.get("params") == json.loads(json.dumps(dataclasses.asdict(SelectParams())))
        if cached["seeds"] == {"subject": subject, "opponent": opponent} and same_anchor and same_params:
            print(f"[select] cached: {art.path(BOXERS)}")
            return cached, False

    out = select(tracks["frames"], iter_frames(art.clip), subject, opponent, fps, at_frame)
    art.write_json(BOXERS, out)

    v = meta["video"]
    frames = out["frames"]
    with video_writer(art.path(BOXERS_VIDEO), fps, (v["width"], v["height"])) as w:
        for i, frame in iter_frames(art.clip):
            if i >= len(frames):
                break
            w.write(draw_frame_index(draw_identities(frame, frames[i]), i, fps))

    s = out["summary"]
    n = s["frames"]
    for ident in ("subject", "opponent"):
        print(f"[select] {ident}: present {s[ident]['frames_present']}/{n} frames, "
              f"from track IDs {s[ident]['track_ids']}")
    print(f"[select] Appearance profiles taken at frame {out['seed_frame']} ({out['seed_frame'] / fps:.2f}s)")
    print(f"[select] identity-uncertain frames: {s['uncertain_frames']}/{n}  "
          f"(profile distance {out['profile_distance']})")
    for wmsg in out["warnings"]:
        print(f"[select] warning: {wmsg}")
    print(f"[select] -> {art.path(BOXERS_VIDEO)}")
    return out, True


def make_pose_estimator(cfg: Config, device: str):
    from src.pose import PoseEstimator

    url, input_size = POSE_MODELS[cfg.pose_model]
    return PoseEstimator(url, input_size, device)


def stage_pose(art: ClipArtifacts, meta: dict, boxers: dict, cfg: Config, device: str, force: bool) -> tuple[dict, bool]:
    key = {"model": cfg.pose_model, "kpt_thr": cfg.pose_kpt_thr, "seeds": boxers["seeds"],
           "seed_frame": boxers["seed_frame"],
           "body": {k: getattr(cfg, k) for k in ("upright_max_tilt_deg", "body_scale_min_frames",
                                                  "body_scale_window_s", "torso_tolerance")},
           "hidden": {k: v for k, v in cfg.to_dict().items() if k.startswith("hidden_")}}
    if not force and art.exists(POSES, POSE_SUMMARY, POSE_VIDEO):
        cached = art.read_json(POSE_SUMMARY)
        if cached.get("cache_key") == key:
            print(f"[pose] cached: {art.path(POSE_SUMMARY)}")
            return cached, False

    fps = meta["video"]["fps"]
    bframes = boxers["frames"]
    estimator = make_pose_estimator(cfg, device)
    prog = _Progress("pose", len(bframes))
    raw = estimate(bframes, iter_frames(art.clip), estimator, cfg.pose_kpt_thr, prog.tick)
    records, summary = analyse(raw, bframes, meta["rounds"], fps, cfg)
    summary["cache_key"] = key

    _write_jsonl(art.path(POSES), records)

    v = meta["video"]
    with video_writer(art.path(POSE_VIDEO), fps, (v["width"], v["height"])) as w:
        for i, frame in iter_frames(art.clip):
            if i >= len(records):
                break
            w.write(draw_frame_index(draw_poses(frame, bframes[i], records[i]), i, fps))
    art.write_json(POSE_SUMMARY, summary)  # last: its presence means the stage finished

    for ident in ("subject", "opponent"):
        bs = summary["body_scale"][ident]
        cov = summary["coverage"][ident]["pooled"]
        print(f"[pose] {ident}: Body scale {bs['px']} px ({bs['upright_frames']} upright frames), "
              f"arm coverage L {cov['left']['of_frames']:.0%} / R {cov['right']['of_frames']:.0%} of frames "
              f"(L {cov['left']['of_certain']:.0%} / R {cov['right']['of_certain']:.0%} of identity-certain), "
              f"{summary['unreliable_frames'][ident]} unreliable frames")
    for wmsg in summary["warnings"]:
        print(f"[pose] warning: {wmsg}")
    print(f"[pose] -> {art.path(POSE_VIDEO)}")
    return summary, True


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _write_jsonl(path: Path, rows: list[dict]):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    tmp.replace(path)


def event_params(cfg: Config) -> dict:
    return {k: v for k, v in cfg.to_dict().items() if k.startswith(EVENT_PARAMS)}


def stage_events(art: ClipArtifacts, meta: dict, boxers: dict, pose_summary: dict, cfg: Config,
                 stance: dict, force: bool, guards: dict | None = None) -> tuple[dict, bool]:
    key = {"pose": pose_summary["cache_key"], "stance": stance, "params": event_params(cfg)}
    if guards and any(guards.values()):
        key["guards"] = guards
    model = punch_model.load(Path(cfg.model_path)) if cfg.punch_rule == "model" else None
    if model is not None:
        key["model"] = model.id
    if not force and art.exists(FEATURES, EVENTS, EVENTS_VIDEO):
        cached = art.read_json(EVENTS)
        if cached.get("cache_key") == key:
            print(f"[events] cached: {art.path(EVENTS)}")
            return cached, False

    fps = meta["video"]["fps"]
    poses = _read_jsonl(art.path(POSES))
    scales = {i: b["px"] for i, b in pose_summary["body_scale"].items()}
    features = build_features(poses, boxers["frames"], scales, cfg)
    _write_jsonl(art.path(FEATURES), features)
    events = find_events(features, fps, cfg, stance, meta["rounds"], guards)
    events["params"] = event_params(cfg)
    events["warnings"] = list(meta["protocol_warnings"])
    if stance["subject"] is None:
        events["warnings"].append("no_stance: Lead/Rear hand not set (pass --stance orthodox|southpaw)")
    if model is not None and art.dir.name in {t["clip"] for t in model.trained_on}:
        events["warnings"].append("trained_on_this_clip: the Punch model has seen this clip, so its Punches look better than "
                                  "they would on new footage")
    events["cache_key"] = key

    ann = event_annotations(events, poses, fps, cfg.return_window_s)
    v = meta["video"]
    with video_writer(art.path(EVENTS_VIDEO), fps, (v["width"], v["height"])) as w:
        for i, frame in iter_frames(art.clip):
            if i >= len(poses):
                break
            out = draw_poses(frame, boxers["frames"][i], poses[i])
            w.write(draw_frame_index(draw_events(out, ann.get(i, [])), i, fps))
    art.write_json(EVENTS, events)  # last: its presence means the stage finished

    for ident, data in events["boxers"].items():
        ps = data["punches"]
        by = {h: sum(p["hand"] == h for p in ps) for h in ("left", "right")}
        rd = sum(p["return_drop"] is True for p in ps)
        od = sum(p["opposite_drop"] is True for p in ps)
        print(f"[events] {ident}: {len(ps)} Punches (L {by['left']}, R {by['right']}); "
              f"Return drop {rd}, Opposite drop {od}")
    for wmsg in events["warnings"]:
        print(f"[events] warning: {wmsg}")
    print(f"[events] -> {art.path(EVENTS_VIDEO)}")
    return events, True


def stage_report(art: ClipArtifacts, meta: dict, events: dict, pose_summary: dict, cfg: Config,
                 force: bool) -> tuple[dict, bool]:
    key = {"events": events["cache_key"],
           "params": {k: v for k, v in cfg.to_dict().items() if k.startswith(REPORT_PARAMS)}}
    if not force and art.exists(STATS):
        cached = art.read_json(STATS)
        if cached.get("cache_key") == key:
            print(f"[report] cached: {art.path(STATS)}")
            return cached, False

    fps = meta["video"]["fps"]
    features = _read_jsonl(art.path(FEATURES))
    stats = build_stats(meta, events, features, pose_summary, cfg)
    n_clips = write_evidence(stats, events, art.path(EVENTS_VIDEO), art.path(EVIDENCE_DIR), fps,
                             len(features), cfg)
    stats["cache_key"] = key
    art.write_json(STATS, stats)  # last: its presence means the stage finished

    for habit, hands in stats["boxers"]["subject"]["habits"].items():
        for hand, h in hands.items():
            p = h["pooled"]
            if h["status"] == BY_STYLE:
                print(f"[report] subject {habit} {hand}: not checked, {h['reason']}")
                continue
            rate = "-" if p["rate"] is None else f"{p['rate']:.0%} [{p['ci95'][0]:.0%}, {p['ci95'][1]:.0%}]"
            role = f" ({h['role']})" if h["role"] else ""
            usual = "unknown" if h["usual"]["rate"] is None else f"{h['usual']['rate']:.0%}"
            print(f"[report] subject {habit} {hand}{role}: {p['yes']}/{p['n']} = {rate}, usually {usual} "
                  f"-> {h['status']}: {h['reason']}")
    for ident, box in stats["boxers"].items():
        for hand in box["ask_style"]:
            print(f"[report] {ident}: the {hand} hand is Guard down {box['guard_down_share'][hand]:.0%} of the time. If that "
                  f"is their style, re-run with --{'opponent-' if ident == 'opponent' else ''}guard")
    print(f"[report] {len(stats['flags'])} Flags, {n_clips} Evidence clips -> {art.path(STATS)}")
    return stats, True


def stage_coach(art: ClipArtifacts, meta: dict, events: dict, stats: dict):
    """The page is cheap, so it is always rewritten; its video only when the events changed."""
    page = art.path(COACH_PAGE)
    if not write_report(events, stats, meta, art.clip.stem, art.path(EVENTS_VIDEO), page, art.path(COACH_VIDEO)):
        print("[coach] warning: ffmpeg not found, so the page has no video")
    print(f"[coach] open in a browser: {page}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.run", description=__doc__.splitlines()[0])
    ap.add_argument("clip", type=Path)
    ap.add_argument("--subject", type=int, help="track ID of the Subject (from 02_tracks.mp4)")
    ap.add_argument("--opponent", type=int, help="track ID of the Opponent (from 02_tracks.mp4)")
    ap.add_argument("--at", help="time you read the IDs at in 02_tracks.mp4, e.g. 0:12.5 "
                                 "(default: first moment both are visible and apart)")
    ap.add_argument("--stance", choices=("orthodox", "southpaw"),
                    help="the Subject's Stance, for Lead/Rear hand (orthodox = left hand leads)")
    ap.add_argument("--opponent-stance", choices=("orthodox", "southpaw"),
                    help="the Opponent's Stance (default: the same as --stance)")
    ap.add_argument("--guard", choices=list(GUARDS),
                    help="the Subject's Guard style; a hand it keeps low on purpose is never called dropped: "
                         + "; ".join(f"{k} = {g.about}" for k, g in GUARDS.items()))
    ap.add_argument("--opponent-guard", choices=list(GUARDS), help="the Opponent's Guard style (default: not given)")
    ap.add_argument("--rounds", help="e.g. 0:00-3:00,4:00-7:00 (default: whole clip is round 1)")
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--det", choices=sorted(DET_MODELS), default=Config.det_model,
                    help="person detector size: tiny (fast, default) or m (more accurate, ~7x slower on CPU)")
    ap.add_argument("--pose", choices=sorted(POSE_MODELS), default=Config.pose_model,
                    help="RTMPose size: s (fast), m (default) or x (most accurate, slow on CPU)")
    ap.add_argument("--punch-rule", choices=("approach", "model"), default=Config.punch_rule,
                    help="how Punches are found: approach (default) or model (trained; see src.punch_model)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (cuda needs the [gpu] extra)")
    ap.add_argument("--force", action="store_true", help="recompute stages even if artifacts exist")
    args = ap.parse_args(argv)

    if not args.clip.is_file():
        ap.error(f"clip not found: {args.clip}")
    if (args.subject is None) != (args.opponent is None):
        ap.error("give both --subject and --opponent, or neither")
    for who, guard, stance in (("", args.guard, args.stance),
                               ("opponent-", args.opponent_guard, args.opponent_stance or args.stance)):
        if guard and stance is None:
            ap.error(f"--{who}guard needs --{who}stance, to know which hand leads")
    if args.at and args.subject is None:
        ap.error("--at needs --subject and --opponent")

    art = ClipArtifacts(args.clip, args.outputs)
    try:
        cfg = dataclasses.replace(Config(), det_model=args.det, pose_model=args.pose,
                                  punch_rule=args.punch_rule)
        meta, ran = stage_ingest(art, args.rounds, cfg, args.force)
        detections, ran = stage_detect(art, meta, cfg, args.device, args.force or ran)
        tracks, ran = stage_track(art, meta, detections, cfg, args.force or ran)
        if args.subject is None:
            print("[select] skipped: watch 02_tracks.mp4, then re-run with --subject ID --opponent ID "
                  "(pick IDs from a moment the two boxers are apart)")
        else:
            boxers, ran = stage_select(art, meta, tracks, args.subject, args.opponent, args.at, args.force or ran)
            pose_summary, ran = stage_pose(art, meta, boxers, cfg, args.device, args.force or ran)
            stances = {"subject": args.stance, "opponent": args.opponent_stance or args.stance}
            events, ran = stage_events(art, meta, boxers, pose_summary, cfg, stances, args.force or ran,
                                       {"subject": args.guard, "opponent": args.opponent_guard})
            stats, _ = stage_report(art, meta, events, pose_summary, cfg, args.force or ran)
            stage_coach(art, meta, events, stats)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
