# BoxScout v0
Goal: video in -> pose overlay + habit stats + evidence clips out. Offline, one GPU or CPU.
Pipeline: ingest > detect/track 2 boxers (drop referee) > RTMPose > punch events > habit stats > report.
Rules:
- Never commit video or data/. Never train on footage of under-18s.
- Split train/val by boxer, never by clip.
- Habit claims need a minimum count and a confidence interval.
- Every stage writes an inspectable artifact to outputs/ (overlay video, JSON).
Commands: `uv run pytest`, `uv run python -m src.run <clip>`
