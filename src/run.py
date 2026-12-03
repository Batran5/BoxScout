"""BoxScout CLI: python -m src.run <clip> [--rounds 0:00-3:00,4:00-7:00] [--force]

M0: probe the clip, check the Capture protocol, write 00_meta.json and a re-encoded copy.
Every stage skips itself when its artifacts already exist, unless --force is given.
"""

import argparse
import sys
from pathlib import Path

from src.artifacts import ClipArtifacts
from src.config import Config
from src.video import VideoMeta, iter_frames, probe, video_writer

META = "00_meta.json"
REENCODED = "00_reencoded.mp4"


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


def stage_ingest(art: ClipArtifacts, rounds_spec: str | None, cfg: Config, force: bool) -> dict:
    if not force and art.exists(META, REENCODED):
        cached = art.read_json(META)
        rounds = parse_rounds(rounds_spec, cached["video"]["duration_s"])
        if rounds != cached["rounds"]:  # --rounds changed: update meta, no need to re-encode
            cached["rounds"] = rounds
            art.write_json(META, cached)
            print(f"[ingest] cached video, rounds updated: {art.path(META)}")
        else:
            print(f"[ingest] cached: {art.path(META)}")
        return cached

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
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.run", description=__doc__.splitlines()[0])
    ap.add_argument("clip", type=Path)
    ap.add_argument("--rounds", help="e.g. 0:00-3:00,4:00-7:00 (default: whole clip is round 1)")
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--force", action="store_true", help="recompute stages even if artifacts exist")
    args = ap.parse_args(argv)

    if not args.clip.is_file():
        ap.error(f"clip not found: {args.clip}")

    art = ClipArtifacts(args.clip, args.outputs)
    try:
        stage_ingest(art, args.rounds, Config(), args.force)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
