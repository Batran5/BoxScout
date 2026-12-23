# Guards and punch types used by BoxScout

**Date:** 2026-12-23. Replaces an earlier version that relied on Wikipedia and gym blogs.
**Sources allowed:** boxing federation and military manuals, books by named coaches and boxers, reporting that names its source, and peer-reviewed studies. This page lists what BoxScout uses and why. The [full report](reports/Boxing%20guards%20and%20punch%20types.md) has every citation, and how much of each source was read.

## Guards

| `--guard` | Lead hand | Rear hand | Low by style | Source |
|---|---|---|---|---|
| `basic` | shoulder to eye height (sources differ) | collarbone to cheek (sources differ) | none | [AIBA] p. 34; [ENG1] p. 67; [CAN1] PDF p. 66 |
| `high` | face to eyebrow | same | none | [AIBA] pp. 57, 149, 179; [USA] p. 82 |
| `cuban` | just below the eyes | nose or chin | none | [AIBA] p. 205 |
| `peekaboo` | cheek | cheek | none | weak: a journalist, not a coach ([ESPN 1]) |
| `lead-low` | near the waist | near the chin | **lead** | [AIBA] p. 148 |
| `half-guard` | across the stomach, above the belt | against the face | **lead** | [USA] p. 82; [AIBA] p. 180, which calls it "Double Guard" |

- **No source we read describes a guard with the rear hand low.** So BoxScout always checks a low rear hand.
- **Philly shell, shoulder roll, crab:** no professional source gave hand positions under these names. The half guard matches the popular picture of the Philly shell; that match is our inference.
- **Left out for lack of a professional source:** cross-arm, reverse cross-arm, long guard, mummy guard, "Mexican" guard, and both hands low.
- **Fighting styles** (slugger, counter-fighter, ...): no source tied one to a low hand, so they have no setting.

## Drops

- The manuals agree that the punching hand returns to guard and the other hand stays up. None gives a height or a time limit, so **BoxScout's limits are our own choices.**
- **Checked:** some manuals teach a guard as low as the shoulder or collarbone. BoxScout calls a hand down at 0.7 Body scales below the nose. In our two clips the shoulders sit at 0.15 to 0.28 (median for each boxer) and almost never below 0.7, so a shoulder-height guard isn't called down.
- The one study found that measured guard drops ([DUNN], 26 elite amateurs) compared each boxer with their own starting guard. Time with the guard down didn't separate winners from losers.
- We found no study linking a dropped guard to being hit. BoxScout must not claim it.

## Punch types

The manuals use three families, each with the lead or rear hand, to the head or body ([AIBA] pp. 40-55; [USA]).

| Key | Type | Path |
|---|---|---|
| 1 / 2 | jab / rear straight | straight |
| 3 / 4 | lead / rear hook | sideways arc, elbow bent |
| 5 / 6 | lead / rear uppercut | rising, no sideways sweep |
| 7 | overhand (rear) | looping over and down |

- **"Rear straight", not "cross":** [HAIS] p. 74 uses "right cross" for a hook over the Opponent's jab.
- **The keys are only shortcuts.** No federation or named coach was found for the popular 1 to 6 numbers, and the two manuals that number punches use 4 for the rear uppercut. Labels store names.
- **The overhand is a variant, not a basic punch.** It has its own type because its family is unclear.
- **Judge by the glove's path, not the elbow angle.** Measured angles overlap: a rear straight landed at 137 ± 12 degrees in one study ([CHER], 8 boxers), and a cross and a hook at about 113 and 117 in another ([DINU]).
- **Lead body Punches are a grey area:** sources disagree on whether some are hooks or uppercuts. Use the path: a sideways sweep is a hook.

| Variant | Label as | Source |
|---|---|---|
| shovel hook | hook | [DEMP] ch. 16-17, who says it isn't an uppercut |
| corkscrew | hook | [DEMP] ch. 16 |
| bolo | rear uppercut | [DEMP] ch. 17; AP |
| liver shot | lead hook, body | [HAIS] pp. 74, 82; [FM46] p. 243 |
| check hook, gazelle punch | lead hook | journalism only ([ESPN 2]; [BN]) |

**No professional definition found:** flicker jab, up jab, haymaker, pull counter, casting ("Russian") hook. Label these by their path.

[AIBA]: https://www.iba.sport/wp-content/uploads/2018/07/AIBA-Coach-Regulations-Manual_WEB.pdf
[USA]: https://www.ncbaboxing.org/_files/ugd/22b546_9157f9cf4cce442481d5906947bb271b.pdf
[ENG1]: https://www.englandboxing.org/wp-content/uploads/2022/03/EB_Boxing-Coaching-Handbook-Part-1_v8-002.pdf
[CAN1]: https://www.fqbo.qc.ca/modules/publications/Apprentice%20Coach%20Manual-%20June%2020,%202016.pdf
[HAIS]: https://archive.org/details/Boxing
[DEMP]: https://archive.org/details/championship-fighting-jack-dempsey-1950-1
[FM46]: https://archive.org/details/fm-21-20-1946
[DUNN]: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0188675
[DINU]: https://pmc.ncbi.nlm.nih.gov/articles/PMC7739747/
[CHER]: https://aassjournal.com/article-1-136-en.pdf
[ESPN 1]: https://africa.espn.com/boxing/story/_/id/45268611/making-mike-tyson-mark-kriegel-excerpt
[ESPN 2]: https://www.espn.com/sports/boxing/news/story?id=3147356
[BN]: https://boxingnewsonline.net/its-the-art-not-only-of-throwing-knockout-blows-but-naming-them-too/
