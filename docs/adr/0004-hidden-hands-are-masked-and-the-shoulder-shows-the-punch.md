---
status: accepted
---

# A hidden hand has no position, and its Punches are read from the shoulder

When a boxer's back is to the camera, the pose model still places the hidden wrist somewhere inside the body, with normal confidence. Those guesses counted as Guard down and as visible hands. We now mask a wrist that falls inside the torso of a boxer seen from behind, and call the hand a Hidden hand. If a hand is hidden at some point during a movement, a Punch can be read from the shoulder instead: the punching shoulder swings at least 0.4 Body scales ahead of the other one, towards the Opponent, and back.

## Considered options

- **Lower or raise the pose confidence limit**: doesn't work, guessed wrists score as high as real ones.
- **Mask only, no shoulder**: loses 8 of 132 right Punches, because the glove's path is broken where it leaves the body.
- **Shoulder turn as a check on every Punch**: more precise, but loses too many right Punches to pass the test used for earlier filters.
- **Shoulder turn as a Punch for hands in view too**: not adopted. The glove is better evidence when it can be seen.

## Consequences

- A Punch read from the shoulder has `by = "shoulder"` and no Approach. A Habit stays unknown when too little of the hand can be seen.
- Visibility coverage drops, because hidden hands used to count as visible. Fewer Habits reach the 60% a Flag needs, which is honest: nobody could see those hands.
- The shoulder is weaker evidence than the glove, so these Punches are wrong more often.
