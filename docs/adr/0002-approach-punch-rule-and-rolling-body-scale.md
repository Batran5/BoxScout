---
status: accepted
---

# A Punch is the glove closing on the Opponent, measured with a rolling Body scale

Punches are detected by Approach (the glove closes on the Opponent's head or torso, ends near it and moves off) instead of by the arm straightening, and Body scale is the median upright torso length in a rolling 1 s window instead of one value per clip. In 2D, an arm punching towards or away from the camera barely lengthens, while parries and guard shuffles do straighten the arm. And when the camera moves, zooms or cuts, a boxer's size on screen changes (0.67-1.83x of the clip value on sparring_2), which made good skeletons look unreliable. We adopted the two together because the rolling scale clearly helps the approach rule and hardly helps the extension rule.

Evidence: strict F1 on held-out pairs of boxers, against the extension rule on the same tracking, 0.32 -> 0.49 (red + red2) and 0.29 -> 0.48 (green + white), on 30 fps development footage.

## Considered options

- **Extension rule** (arm straightens): kept as `punch_rule = "extension"`, for comparison.
- **Extension filtered by Approach**: more precise, but a filter can't find the Punches the extension rule misses.
- **Rolling Body scale alone**: rejected on 2026-12-09, when it was tested only with the extension rule.

## Consequences

- No Punch is found without the Opponent's pose, or when the glove ends more than 0.8 Body scales from the target: punches thrown well out of range don't count.
- The adoption test was written for single boxers and passed on pooled pairs. Most of the gain is on sparring_2.
- The Guard down threshold was fitted with one Body scale per clip. Rechecked with the rolling scale on all four boxers on 2026-12-22: 0.7 stays.
- This doesn't lift ADR 0001: footage outside the Capture protocol still gets no Flags.
