---
status: accepted
---

# The Guard style is given, and a hand it keeps low is not checked for drops

BoxScout judged every hand against one idea of a guard: gloves near the head. In some styles a low hand is correct, such as the lead hand in a half guard (the popular Philly shell), so BoxScout reported good form as Return drop or Opposite drop. Each boxer can now be given a Guard style (`--guard`, `--opponent-guard`). A hand the style carries low is not checked for either Habit. The other hand is checked as before.

## Considered options

- **Guess the style from the clip**: rejected. A tired boxer with low hands looks the same as a low guard, so guessing would hide the very thing a coach wants to see. When a hand is Guard down 60% of the time or more and no style was given, the report asks instead.
- **Rely on the Usual rate alone**: it already stops most false Flags for hands that are always low, but the video still says "drop" on each Punch.
- **A separate height limit for each style and hand**: possible later. It needs labelled examples of each style, which we don't have.

- **Styles with the rear hand or both hands low**: rejected. The manuals and books we read describe only the Lead hand as low by style ([research](../research/boxing-styles-and-punches.md)). Allowing them would switch off every check without a professional source behind it.

## Consequences

- An exempt Habit has the status `low_by_style`, with no rate and no Flag. The video doesn't label it.
- BoxScout can't tell when a hand is too low even for its style.
- One style covers the whole clip. A boxer who switches guard between or within rounds isn't described well.
- A wrong style hides real drops, so the report always names the style used.
- Punch detection doesn't use the style.
