---
status: accepted
---

# A Flag needs the Habit to be clearly more common on Punches than the boxer's Usual rate

A Habit is now reported next to its Usual rate: the same check at nearby moments when that boxer isn't punching. A Flag needs the rise above it to be clear (95% lower bound > 0), on top of the gates in ADR 0001. A boxer who always holds a hand low shows Return drop on nearly every Punch, so the rate alone would Flag their guard as a punching habit. On `boxing_clip1` green's Return drop was 100% on Punches and 79% otherwise; over all four boxers Opposite drop was 37% on Punches and 35% otherwise.

## Considered options

- **Rate alone** (ADR 0001 as written): Flags a constantly low guard as a Return drop.
- **Rise alone, without the rate >= 0.5 gate**: would Flag a Habit seen on a small share of Punches. Kept both.
- **One Usual rate per clip**: mixes in rest between rounds and changes over the clip. We compare within the same round and within 20 s.

## Consequences

- A constantly low guard no longer Flags. A coach still sees it in the Usual rate and the guard height, but BoxScout makes no claim about it.
- "Not punching" means no Punch was detected, so missed Punches leak into the Usual rate. Removing the labelled ones too moved it by up to about 4 points on the development clips.
- The interval resamples 10 s blocks, because Punches close together share the same quiet moments.
