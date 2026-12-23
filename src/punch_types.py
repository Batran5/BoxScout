"""Punch types: the basic punches, the key that labels each, and which one each named variant is.

Coaching manuals use three families (straight, hook, uppercut), each with the lead or rear hand, to the head or body.
The overhand is a variant with its own type, because sources don't agree on its family.

Sources: docs/research/boxing-styles-and-punches.md. Types come only from hand labels (src/label.py). BoxScout doesn't
detect them: nothing yet shows it could tell a hook from an uppercut on this footage.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PunchType:
    number: int  # the labeller's key only. Numbers differ between manuals, so labels store the name
    label: str
    role: str  # which hand throws it: "lead" or "rear"
    about: str


TYPES: dict[str, PunchType] = {
    "jab": PunchType(1, "jab", "lead", "straight, lead hand"),
    "rear_straight": PunchType(2, "rear straight", "rear", "straight, rear hand (often called the cross)"),
    "lead_hook": PunchType(3, "lead hook", "lead", "sideways arc, elbow bent"),
    "rear_hook": PunchType(4, "rear hook", "rear", "sideways arc, elbow bent"),
    "lead_uppercut": PunchType(5, "lead uppercut", "lead", "rising, no sideways sweep"),
    "rear_uppercut": PunchType(6, "rear uppercut", "rear", "rising, no sideways sweep"),
    "overhand": PunchType(7, "overhand", "rear", "looping over the top and down"),
}

# Named variants -> what to label them as, only where a professional source says so.
VARIANTS: dict[str, str] = {
    "shovel hook": "lead or rear hook",  # Dempsey 1950, ch. 16-17: a hook, not an uppercut
    "corkscrew": "lead or rear hook",  # Dempsey 1950, ch. 16
    "check hook": "lead hook",  # journalism only (ESPN 2007)
    "gazelle punch": "lead hook",  # journalism only (Boxing News 2025)
    "liver shot": "lead hook, to the body",  # Haislet 1940; FM 21-20 (1946)
    "bolo punch": "rear uppercut",  # Dempsey 1950, ch. 17
}

BY_NUMBER = {t.number: name for name, t in TYPES.items()}


def hand_of(punch_type: str, stance: str) -> str:
    """The hand ("left"/"right") that throws this type in this Stance."""
    lead = {"orthodox": "left", "southpaw": "right"}[stance]
    return lead if TYPES[punch_type].role == "lead" else ("right" if lead == "left" else "left")
