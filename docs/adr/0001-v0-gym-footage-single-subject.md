---
status: accepted
---

# v0 analyses one Subject in fixed-camera gym footage, and Flags come from pooled rounds

v0 only supports footage that follows the Capture protocol: a fixed camera side-on to the ring, the whole ring in frame, ≥50 fps. Each clip has exactly one Subject and one Opponent, both chosen by hand from the track overlay. We chose this over automatic boxer/referee selection on broadcast footage because camera cuts, zooms and replays break tracking and make Body scale meaningless, and a referee heuristic would be the most fragile part of the system. Habit Flags are decided on Punches pooled across all rounds (n ≥ 30 per hand per Habit, Wilson 95% lower bound ≥ 0.5), not per round, because a single round rarely has enough rear-hand Punches to support a claim.

## Consequences

- Clips that break the protocol still run, but they get `protocol_warnings` and no Flags until the Evaluation set shows detection holds up under those conditions.
- Broadcast support (cut detection, automatic referee removal, re-identification across shots) is v1 work, not a tweak to v0.
- ADR 0003 adds a condition for Flags: a clear rise over the boxer's Usual rate.
- Per-round numbers are descriptive trends only, and they never trigger a Flag on their own.
