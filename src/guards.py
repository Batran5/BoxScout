"""Guard styles: which hands a boxer keeps low on purpose (ADR 0006).

A hand that is low by style can't "drop", so Return drop and Opposite drop aren't checked for it: no yes or no, no
label on the video, no Flag. The boxer's other hand is checked as before. The style is given for each boxer, like the
Stance, and never guessed from the clip: a tired boxer with low hands looks the same as a low guard.
Hand positions: docs/research/boxing-styles-and-punches.md. Fighting styles (out-boxer, swarmer, ...) aren't here
because they don't say where the hands belong.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Guard:
    label: str
    low: tuple[str, ...]  # ("lead",) when this style carries the Lead hand low, else ()
    about: str
    source: str


# Only guards that a federation manual or a named boxing source describes. No source keeps the rear hand low by style,
# so a low rear hand is always checked.
GUARDS: dict[str, Guard] = {
    "basic": Guard("Basic guard", (), "lead glove between shoulder and eye height, rear glove between collarbone and cheek",
                   "AIBA Coaches Manual p. 34; England Boxing; Boxing Canada"),
    "high": Guard("High guard", (), "both gloves by the face or brow", "AIBA Coaches Manual pp. 57, 149, 179"),
    "cuban": Guard("Cuban guard", (), "lead glove just below the eyes, rear glove by the nose or chin",
                   "AIBA Coaches Manual p. 205"),
    "peekaboo": Guard("Peek-a-boo", (), "both gloves at the cheeks", "weak: a journalist's description on ESPN"),
    "lead-low": Guard("Lead hand low", ("lead",), "lead hand near the waist, rear glove by the chin",
                      "AIBA Coaches Manual p. 148"),
    "half-guard": Guard("Half guard", ("lead",), "lead arm across the stomach, rear glove by the face (matches the "
                        "popular Philly shell)", "USA Boxing coaching manual (2014), p. 82; AIBA Coaches Manual p. 180"),
}


def low_hands(guard: str | None, lead: str | None) -> tuple[str, ...]:
    """The hands ("left"/"right") this Guard style carries low. `lead` is the Lead hand, from the Stance."""
    if guard is None:
        return ()
    if guard not in GUARDS:
        raise ValueError(f"unknown Guard style {guard!r} (have: {', '.join(GUARDS)})")
    if not GUARDS[guard].low:
        return ()
    if lead is None:
        raise ValueError(f"Guard style {guard} needs the boxer's Stance, to know which hand leads")
    return (lead,)


def dropping_hand(habit: str, punching: str) -> str:
    """The hand a Habit is about, for Punches thrown by `punching`."""
    return punching if habit == "return_drop" else ("right" if punching == "left" else "left")
