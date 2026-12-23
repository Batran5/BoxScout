# BoxScout

Turns a boxing clip into a pose overlay, habit statistics and evidence clips about one boxer, so a coach can see repeatable technical habits backed by counts.

## Language

### People

**Subject**:
The one boxer a clip is analysed for; the report is about them.
_Avoid_: Boxer A, target, athlete

**Opponent**:
The other boxer in the clip, tracked only as context for the Subject (distance, facing).
_Avoid_: Boxer B, sparring partner, enemy

**Stance**:
Which side a boxer leads with: orthodox (left foot and hand forward) or southpaw (right forward). It is given for each boxer in each clip, never guessed; the Subject and Opponent can differ.
_Avoid_: Guard side, footing

**Guard style**:
How a boxer holds their hands on purpose: for example basic guard, high guard, lead hand low or half guard (the popular Philly shell). It is given for each boxer in each clip, never guessed. A hand the style carries low is low by style: that is form, not a drop.
_Avoid_: Fighting style, boxing style (these also cover footwork and tactics)

### Actions

**Punch**:
A thrown attempt: one glove closes on the Opponent's head or torso and moves off again, whether or not it lands. When the hand is hidden, the punching shoulder swinging towards the Opponent and back stands in for the glove.
_Avoid_: Strike, hit, shot (these suggest it connected)

**Punch type**:
Which basic punch it is: jab, rear straight, lead hook, rear hook, lead uppercut, rear uppercut or overhand. It comes only from hand labels. A named variant (shovel hook, bolo) takes the type of the basic punch it is closest to.
_Avoid_: Technique, shot; cross (some manuals mean a hook by it)

**Approach**:
How much closer a glove gets to the Opponent (their head or torso, whichever it ends nearer) during a Punch, measured in Body scales.
_Avoid_: Closing distance (clashes with Distance), reach

**Hidden hand**:
A hand behind the boxer's own body, so nobody can see where it is. It has no position, is never Guard down, and doesn't count as visible.
_Avoid_: Missing hand, occluded wrist

**Lead hand / Rear hand**:
The hand on the forward / back side according to the boxer's Stance. Always derived from left/right plus Stance.
_Avoid_: Jab hand, power hand, front/back hand

**Guard down**:
A hand dropped away from the face: its wrist is more than 0.7 Body scales below the nose (the wrist sits at the base of the glove, so a glove held at the chin keeps the wrist well below the shoulders; that is still a guard).
_Avoid_: Hands low, dropped guard (when used loosely)

**Return drop**:
The punching hand is still Guard down shortly after the Punch comes back. Not checked for a hand that is low by style.
_Avoid_: Lazy return, hand drop (ambiguous)

**Opposite drop**:
The non-punching hand goes Guard down while the Punch is being thrown. Not checked for a hand that is low by style.
_Avoid_: Hand drop (ambiguous), open guard

### Findings

**Habit**:
A yes/no behaviour checked on every Punch (e.g. Return drop), reported as a rate with its count and confidence interval.
_Avoid_: Tendency, flaw, mistake

**Usual rate**:
How often the same check says yes for that boxer and hand at nearby moments when they aren't punching. A Habit's rate only means something next to it: a hand that is always low is not a habit of the Punch.
_Avoid_: Baseline, normal rate, control

**Flag**:
A Habit judged to happen on most of the Subject's Punches, and clearly more often than its Usual rate, with enough Punches across all rounds combined to be confident.
_Avoid_: Alert, warning, issue

**Evidence clip**:
A short excerpt around one instance of a flagged Habit, so a coach can check the claim by eye.
_Avoid_: Highlight, replay

**Body scale**:
A boxer's typical upright torso length around that moment of the clip, used as the unit for distances and heights. It follows the boxer's size on screen as the camera moves or cuts.
_Avoid_: Torso units per frame, pixels

**Visibility coverage**:
For one hand of one boxer, the share of frames where that arm's shoulder, elbow and wrist are all confidently seen. It is reported (a Hidden hand isn't seen) over every frame in the rounds, and over identity-certain frames only.
_Avoid_: Detection rate, confidence

**Identity-uncertain frame**:
A frame where BoxScout can't rely on knowing which boxer is which: the two overlap heavily, one of them is hidden, or their colours don't tell them apart. It is excluded from all findings.
_Avoid_: Clinch frame (a clinch is the cause, not the definition)

**Appearance profile**:
How a boxer looks in a clip (the colours of their torso-to-shorts band and of their head band, i.e. clothing and headguard), learned while they're clearly apart from the Opponent and used to tell the two apart again after they overlap.
_Avoid_: Signature, colour ID, re-ID features

### Evidence

**Capture protocol**:
The filming conditions v0 footage must meet: a fixed camera, side-on to the action, the whole ring in frame, high frame rate.
_Avoid_: Recording guidelines, setup

**Evaluation set**:
Clips whose Punches were labelled by hand, used to measure, tune and train detection. Always split by boxer: a boxer used to tune or train never counts as a test of it.
_Avoid_: Test data, ground truth set, training data
