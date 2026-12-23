# BoxScout v0: pipeline plan (revised after review, 2026-12-03)

Terms in **bold** are defined in [GLOSSARY.md](../GLOSSARY.md). Scope decision: [ADR 0001](adr/0001-v0-gym-footage-single-subject.md).

## Goal
One gym clip in → pose overlay video, a per-round + pooled habit stats JSON, and **Evidence clips** for each **Flag** out. Off-the-shelf models only, no training (since 2026-12-23 a small trained Punch model is an option, off by default: [ADR 0005](adr/0005-a-small-trained-model-is-an-option-for-punches.md)). Runs offline on CPU (GPU optional).

## Scope (v0)
- Footage must follow the **Capture protocol**: fixed camera, side-on, whole ring in frame, ≥50 fps. Footage that breaks it still runs, but gets `protocol_warnings` and no Flags.
  - Recommended (not required): the two boxers wear clearly different colours. It makes re-linking after clinches reliable.
- One **Subject** and one **Opponent** per clip, both picked by hand from the track IDs. Nobody else in frame is analysed.
- A **Punch** is a thrown attempt. Not covered: whether it landed, punch type, or out-of-range punches (v1). Expect hooks and uppercuts to be under-counted.
- Events are stored as left/right. **Stance** comes from a CLI flag, and **Lead/Rear hand** is derived from it.

## Stack
- **rtmlib** (ONNX Runtime): YOLOX person detector + RTMPose body (COCO-17, Body7 weights; `--pose s|m|x`, default m at ~40 ms/frame for both boxers on this CPU). Ultralytics is avoided (AGPL) and so is MMPose (Windows build problems).
  - The detector defaults to **YOLOX-tiny** (~85 ms/frame on this CPU, so about 15 min per 3-min round at 60 fps). `--det m` is about 7x slower and more accurate. There's no CUDA GPU on the dev machine.
- **ByteTrack written in-house** (`src/track.py`, numpy + scipy). supervision dropped ByteTrack in 0.32, and the `trackers` package would add yet another OpenCV requirement.
- rtmlib installs both `opencv-contrib-python` and `opencv-python` at the same version. numpy, scipy, pytest. Managed with uv.

## Pipeline & rules
1. **Detect + track**: person boxes go to ByteTrack, giving track IDs.
2. **Select**: `--subject ID --opponent ID [--at TIME]`. Track IDs only mean a person at the moment you read them, so the profiles come from that moment (`--at`). The default is the first moment both are visible and apart.
   - **Appearance profile**: while the two boxers are clearly apart, build a colour profile for each one (an HSV histogram of the torso-to-shorts band of their box, so the background and floor are mostly excluded).
   - **Re-linking**: whenever a track breaks or the boxers separate after an overlap, assign each surviving or new track to Subject/Opponent by closest appearance profile (Bhattacharyya distance). Position continuity only breaks ties. This replaces position-only re-linking, which failed on real footage (see Findings log).
   - **Identity-uncertain frames**: frames where the two boxes overlap heavily are greyed out on the overlay and excluded from findings, as before.
   - If the two profiles are too similar to tell apart (e.g. matching kit), add a `similar_appearance` warning and fall back to position.
3. **Pose**: RTMPose on the two selected boxes. Keypoints with confidence < 0.3 are masked (NaN), not filled in. Identity-uncertain frames are skipped (their boxes may be the wrong boxer).
4. **Normalise**: **Body scale** = the median upright torso length per boxer in a rolling 1 s window ([ADR 0002](adr/0002-approach-punch-rule-and-rolling-body-scale.md)) (torso = hip centre to shoulder centre, upright = within 30° of vertical; fewer than 20 upright frames in the window falls back to the clip-wide value). A frame is unreliable when its torso length is more than 35% off Body scale. **Visibility coverage** is recorded per hand (shoulder, elbow and wrist all visible), per round and pooled, over all frames and over identity-certain frames.
5. **Punch events**: the glove closes on the Opponent's nose or torso centre far and fast enough (in Body scales), ends near it, then moves off (ADR 0002; `--rule extension` scores the earlier arm-straightening rule). Each event stores the hand, its peak frame, reach, and inter-boxer distance.
   - Also required (added 2026-12-04 after real-footage false positives): the arm points towards the Opponent, the torso is within 50° of vertical, the wrist ends above the boxer's own hips, and no frame of the Punch is identity-uncertain, unreliable or missing a pose. Nothing is interpolated across gaps.
   - All thresholds are in `config.py` (`punch_*`, `event_*`) and are tuned with `python -m src.evaluate --tune BOXER`.
6. **Habits for each Punch** (yes/no):
   - **Return drop**: the punching hand is **Guard down** (wrist more than 0.7 Body scales below the nose) for ≥ ~100 ms within 0.5 s after the Punch retracts.
   - **Opposite drop**: the other hand is Guard down during the Punch.
   - Neither is checked for a hand that is low in the boxer's **Guard style** (`--guard`, ADR 0006).
   - Continuous guard height relative to the nose is reported too, as a mean with a CI.
7. **Stats**:
   - Habit rates use a Wilson 95% CI. Means use a block bootstrap (1 s blocks).
   - Flag a Habit only when the pooled rounds give n ≥ 30 for that hand, the Wilson lower bound is ≥ 0.5, that hand's pooled coverage is ≥ 60%, the rate is clearly above the Usual rate (ADR 0003), and there are no blocking protocol warnings.
   - If a Habit doesn't qualify, its result is `insufficient_evidence` or `insufficient_visibility`.
   - Per-round tables are descriptive only.
8. **Distance**: hip midpoints, divided by the mean Body scale. Descriptive only (a distribution per round, plus the value at each Punch).
9. **Evidence clips**: ±1.5 s around each instance of a flagged Habit, at most 10 per Habit.

Rounds come from `--rounds 0:00-3:00,4:00-7:00`. Without it, the whole clip is round 1.

## File layout
```
pyproject.toml
src/
  run.py            # CLI: python -m src.run <clip> --subject --opponent [--stance] [--rounds] [--force] [--device]
  config.py         # every threshold in one dataclass
  artifacts.py      # outputs/<clip_stem>/ paths, JSON I/O, per-stage cache
  video.py          # frame iterator, metadata, writer, clip cutting
  detect.py  track.py  select_boxers.py  pose.py
  keypoints.py      # COCO-17 indices, Body scale, masking, coverage
  events.py         # Punch detection
  guards.py         # Guard styles: which hands are low on purpose
  features.py       # Guard down, Return/Opposite drop, distance
  stats.py          # Wilson, bootstrap, pooling, Flag gating
  render.py         # overlays
  report.py         # stats JSON + Evidence clips
  coach_report.py   # the coach's page (HTML) from the stats and events
  punch_types.py    # the 7 Punch types and which one each named variant is
  label.py          # keyboard labeller for the Evaluation set
  evaluate.py       # precision/recall of Punch events vs labels
  punch_model.py    # optional trained Punch model: python -m src.punch_model <clips> trains it
  eval_tracks.py    # boxes/identities vs true boxes
tests/              # synthetic skeleton/track unit tests; one slow end-to-end smoke test
data/labels/        # Evaluation set CSVs <clip>.<role>.csv: time_s, frame, boxer, role, hand (git-ignored with the rest of data/)
```

Artifacts go in `outputs/<clip_stem>/`: `00_meta.json`, `01_detections.json`, `02_tracks.json/.mp4`, `03_boxers.json/.mp4`, `04_poses.jsonl` + `04_pose_summary.json` + `04_pose_overlay.mp4`, `05_features.jsonl`, `06_events.json` + `06_events.mp4` (the final overlay: identities, skeletons, Punches, Habits), `07_stats.json`, `evidence/<habit>_<hand>/<NN>.mp4`, `08_report.html` + `08_report.mp4` (the coach's page).

## Milestones
- **M0 Scaffold**: finish `uv sync` (it was interrupted, so rtmlib isn't installed yet), CLI skeleton, video I/O. *Done when* `uv run python -m src.run clip.mp4` writes `00_meta.json` (including protocol warnings) plus a re-encoded copy of the clip.
- **M1 Detect + track**: *Done when* `02_tracks.mp4` shows a stable ID on each person.
- **M2 Select**: Subject/Opponent picked by flag, Appearance profiles, re-linking by appearance, identity-uncertain frames. *Done when*, scored with `src.eval_tracks` on the Harmony4D cam16 clip (ignoring Identity-uncertain frames):
  - each fighter is ≥95% one identity
  - zero Subject/Opponent swaps
  - `03_boxers.mp4` shows only the two fighters
- **M3 Pose**: skeleton overlay, Body scale, coverage. Deliverable #1. *Done* (2026-12-04): see Findings log.
- **M3.5 Labeller**: `python -m src.label <clip> --role subject --boxer NAME`: L/R keys mark Punches, space pauses, ← steps back, output goes to CSV. Start building the Evaluation set (≥200 Punches, ≥2 Subjects). *Tool done* (2026-12-04); the Evaluation set itself still needs boxing footage (Harmony4D is MMA at 20 fps with few punches, so it can't be used for this).
- **M4 Events + Habits**: tune thresholds on boxer 1 and report precision/recall on boxer 2. *Done when* both are ≥ 0.7 on the boxer the thresholds weren't tuned on (strict: the hand must match too). *Built* (2026-12-04): `05_features.jsonl`, `06_events.json`, `06_events.mp4`, `--stance`, `src.evaluate` with `--tune`. **Done-test not run yet: it needs Evaluation-set labels on boxing footage.** Deferred until ≥50 fps footage exists (see M6 status); 30 fps results count as development numbers only.
- **M5 Report**: pooled stats, Flags, Evidence clips, warnings. Deliverable #2. *Built* (2026-12-09): `src/stats.py`, `src/report.py`, `report` stage writing `07_stats.json` and Evidence clips. Guard down recalibrated for gloves (2026-12-09). Coach's page added (2026-12-23). **Still not trustworthy on real footage until M4's done-test passes.**
- **M6 Grow the Evaluation set** (chosen 2026-12-09). Today it is one handheld 30 fps clip, about 45 usable labels and 2 boxers, too few to tell detector changes apart (2–3 matched Punches is noise). No public dataset fits (docs/research/sparring-datasets.md), so the footage is our own recordings, or BoxingStudio if the BoxMind authors share it.
  - **Footage:** adults only, with their consent. Filmed to the Capture protocol where possible: fixed camera, side-on, whole ring in frame, ≥50 fps (most phones do 60). One `data/clips/<name>.mp4` per session, never committed.
  - **Labelling:** `python -m src.label <clip> --role subject|opponent --boxer NAME` for both boxers in every clip. Use the same NAME for a boxer across clips, because the split is by boxer, and a different NAME for every different person (the second clip's red boxer is not boxing_clip1's red: call them `red2`). Quit the labeller even for a boxer who throws no Punches: the file then still records their name.
  - *Done when* the set has ≥200 labelled Punches from ≥4 different boxers (so that tuning and held-out groups each have more than one boxer), and the M4 done-test has been rerun on it with the tuning boxers and held-out boxers named in advance (`python -m src.evaluate <clips...> --tune A,B`: thresholds are tuned on the pooled counts of A and B, and the held-out boxers are reported one by one and pooled). Each Punch rule (extension, approach, extension_approach) gets rerun too, since boxing_clip1 alone couldn't separate them.
  - **Status (2026-12-21): 30 fps development set until better footage exists.** Only 30 fps footage is available for now. The next clip is a longer one of two new boxers, white and red2: `sparring_2.mp4`, 9 min, 30 fps, 1080p (both boxers adults, confirmed by the user 2026-12-21). With boxing_clip1 that makes 4 boxers. Proposed groups, to confirm before tuning: tune on green and white, hold out red and red2, so each group spans both clips.
    - Everything runs at 30 fps. Scores and threshold choices on it are **development numbers**: they compare Punch rules and settings, but they don't pass M4 or M6.
    - Every 30 fps clip breaks the Capture protocol (`fps<50` warning), so the report blocks all Flags. That's intended, not a bug.
    - **The M4 and M6 done-tests are deferred** until there is ≥50 fps footage: at least one clip, ideally with boxers not in the development set, used only as the final held-out test. Relaxing the protocol to 30 fps would change ADR 0001. It needs evidence first, such as the same detector scored on 30 fps and 60 fps footage of similar sparring.
    - Work meanwhile: process and tune on the new clip; try 30 fps-specific detection fixes (e.g. sub-frame peak timing) on the bigger set; build things that don't depend on accuracy, such as a coach-facing HTML report.

## Verification
- `uv run pytest`: synthetic tests with known answers (a scripted jab gives 1 Punch; a scripted dropped right hand gives Opposite drop = yes), Wilson bounds checked against reference values, and Flag gating checked at the edges (n = 29 vs 30, coverage 59% vs 60%).
- `uv run pytest -m slow`: end-to-end on a generated clip; every artifact exists and validates.
- `uv run python -m src.evaluate`: precision/recall per boxer against the Evaluation set.
- Manual: watch each stage's mp4 on a real clip, and check that every Evidence clip actually shows the Habit it claims.

## Findings log
- *2026-12-04: the Harmony4D MMA data, `src/import_harmony4d.py` and `src/eval_pose.py` were removed (no boxing strikes in it; recover from git history `055f2b1` if joint ground truth is ever needed). Entries below that used it are kept as history.*
- **2026-12-03, M1 on Harmony4D MMA (test/15_mma4, cam16, 741 frames at 20 fps, 1080p).** Run `python -m src.eval_tracks outputs/h4d_mma4_cam16/02_tracks.json data/clips/h4d_mma4_cam16.gt.json` to reproduce.
  - YOLOX-tiny finds each fighter in 96–97% of frames (27.6 fps on CPU at 1080p).
  - ByteTrack splits each fighter over 4–5 IDs with 5–8 switches, and one ID swaps between the fighters. 9 of 11 switches happen during or right after heavy overlap (box IoU ≥ 0.4).
  - **Cause:** when the fighters fully overlap, the detector returns one merged box (NMS suppresses the second). The tracker follows the merged box, and when they separate, position alone can't tell who is who.
  - **Implication for M2:** re-linking by position only (grilling Q12) isn't enough once the boxers overlap. M2 needs an identity cue that survives overlap. **Decided 2026-12-03:** re-link by Appearance profile (clothing colour), with position only as a tie-break.
  - Caveat: MMA grappling overlaps far more than boxing clinches do.
- **2026-12-03, M2 built and scored** (`python -m src.eval_tracks outputs/<clip>/03_boxers.json data/clips/<clip>.gt.json`, identity-uncertain frames left out):

  | Harmony4D MMA camera | role | one identity (S / O) | swaps | coverage (S / O) | uncertain frames |
  |---|---|---|---|---|---|
  | cam16 | tuned on | 100% / 100% | 0 | 97.6% / 95.3% | 362 / 741 |
  | cam04 | seen while fixing | 100% / 100% | 0 | 99.4% / 97.8% | 248 / 741 |
  | cam09 | seen while fixing | 100% / 100% | 0 | 92.7% / 89.9% | 414 / 741 |
  | cam11 | never used | 98.7% / 98.6% | 1 episode | 94.4% / 92.9% | 346 / 741 |
  | cam17 | never used | 97.6% / 100% | 1 brief | 93.3% / 91.3% | 429 / 741 |

  - **What it took** (each found by tracing failures against ground truth):
    - cut tracks into segments at overlaps
    - a size gate on the typical box diagonal (background bystanders are small)
    - an engagement rule (boxers stay near each other), plus withdrawing a label when the pair drift apart
    - gating new segments against *either* boxer's last position (who came out where is unknown)
    - colour readings only from frames with no overlap
    - profiles taken at the moment the IDs were read, then refined from confident segments
  - **Uncertain share is high (33–58%)** because this is MMA: the fighters are tangled most of the clip. Expect far less in boxing.
  - **Not met:** zero swaps on the two never-used cameras (one short episode each). The M2 done-test was defined on cam16, where it is met. Treat swaps on new footage as possible and keep watching the Evaluation set.
- **2026-12-04, M3 pose on Harmony4D MMA** (cam16 and cam04, RTMPose-m, seeds as in M2):

  | camera | Body scale S / O (px) | arm coverage L/R, all frames (S) | arm coverage L/R, identity-certain (S) | unreliable frames S / O |
  |---|---|---|---|---|
  | cam16 | 104.6 / 115.4 | 50% / 49% | 100% / 97% | 36 / 1 |
  | cam04 | 104.0 / 105.8 | 66% / 65% | 99% / 98% | 38 / 0 |

  - Overlay checked by eye: skeletons follow both fighters; the unreliable frames are the Subject rolling on the floor (torso foreshortened), drawn thin.
  - Speed: RTMPose-m ~40 ms/frame for both boxers (s: ~22 ms), less than half of detection's cost.
  - **Coverage over all frames is low because of identity-uncertain frames** (clinches are skipped), which is MMA-specific.
  - **Caveat: the 0.3 threshold masks only ~1% of joints.** RTMPose stays confident on joints it can't really see, so identity-certain coverage near 100% is optimistic. If M4 shows wrong wrists on occluded arms, raise `pose_kpt_thr` or add a jump check before trusting coverage for Flag gating.
- **2026-12-04, M3.5 labeller decisions:**
  - One boxer per pass (`--role` + `--boxer NAME`). The name must be the same across clips so the Evaluation set can be split by boxer.
  - Shows `03_boxers.mp4` (identity boxes) but **no skeleton**: the labels measure the pose-based detector, so they mustn't be steered by the pose model's idea of left and right.
  - Mark at full extension, using the boxer's own left/right. Default playback 0.5x, with frame stepping. Saved after every change; re-running resumes.
  - Key presses lag what you see, so M4 should match labels to detected Punches within a tolerance window (about ±0.25 s), not by exact frame.
- **2026-12-04, model review + pose evaluation module.** `python -m src.eval_pose <clip>` scores the pipeline's `04_poses.jsonl`; `--model s|m|x --step 3` runs that RTMPose size on the true boxes. Truth from `python -m src.import_harmony4d <zip> --cam camNN` (reproduces the existing `.gt.json` exactly). Arms only, errors in each person's median true torso length, apart vs overlapping true boxes.

  | cam16 / cam04 | wrist PCK@0.2, apart | wrist PCK@0.2, overlap | L/R wrist swaps, overlap | ms/frame |
  |---|---|---|---|---|
  | pipeline (RTMPose-m, own boxes, uncertain frames dropped) | 94.6% / 89.6% | 80.3% / 81.1% | 0.4% / 0.3% | ~40 |
  | RTMPose-m on true boxes | 93.4% / 91.8% | 69.0% / 77.8% | 10.7% / 5.0% | 34 |
  | RTMPose-x on true boxes | 94.9% / 95.4% | 71.9% / 75.8% | 12.0% / 7.9% | ~220 |

  - **Keep RTMPose-m.** RTMPose-x gains 1.5–3.6 points on wrists when the fighters are apart and is mixed when they overlap, at ~6x the cost. RTMO (one-stage) and YOLOX-m were also tried in a one-off benchmark: RTMO had worse wrists and missed 7–11% of people; YOLOX-m found both fighters under heavy overlap no more often than tiny (42–46% vs 47–48%). The overlap limit is NMS merging boxes, so the detector worth trying next is an NMS-free one (RF-DETR, Apache-2.0 for Nano–Large), unmeasured.
  - **The Identity-uncertain rule is also a pose-quality filter:** L/R wrist swaps on overlapping frames fall from 5–12% (every frame) to 0.3–0.4% (frames the pipeline keeps).
  - Pipeline `matched` is 49% / 66% of true person-frames: the rest are identity-uncertain frames (no pose) or missed boxes. For MMA that's expected; it should be much higher on boxing.
  - Truth joints are SMPL, a little inside the body compared with COCO, so absolute numbers carry a small shared bias. Compare models with each other, not with published COCO numbers.
- **2026-12-04, M4 built; sanity run on Harmony4D MMA (no labels, so no precision/recall).** Thresholds are the untuned defaults.
  - cam16: Subject 0, Opponent 1 Punch. cam04: Subject 3, Opponent 1. 20 fps, MMA, so `fps<50` blocks Flags anyway.
  - The first run caught the Opponent **crawling on the floor** as a Punch: its torso length looked normal (horizontal, seen side-on) and the image tilt read 48°. Two rules were added: torso within 50° of vertical, and the wrist ends above the hips. That false positive is gone.
  - The remaining detections look like **hand-fighting reaches** (arm shot out at the opponent, straight elbow, pulled back), not clear strikes. That's exactly what the labels will settle. MMA guards are low, so Opposite drop fires on almost every detection; that's expected and boxing-specific.
  - **Cameras disagree:** cam04's Subject Punches at 6.6 s, 9.95 s and 12.3 s weren't found on cam16. At 12.3 s cam16 had the frames as identity-uncertain. At 9.95 s cam16 sees the same arm already held out (rise ~0.2 Body scale, below the 0.3 threshold). Extension measured in 2D depends on the viewing angle, which is why the Capture protocol insists on side-on footage, and why tuning must use footage filmed that way.
- **2026-12-04, first real boxing clip (`boxing_clip1`, adult gym sparring, 160 s, 30 fps, handheld camera that pans with the action; no labels yet).** Subject = green headguard (seed track 133), Opponent = red headguard (seed 130), seeded at 80 s.
  - Breaks the Capture protocol twice: 30 fps (`fps<50` warning) and a moving camera. Both boxers stay well in frame and are large (Body scale ~250–270 px).
  - 29% of frames are identity-uncertain (1382 / 4799). The two boxers share many track IDs across the clip (23, 31, 75, 99, 101, 130, 133, 300 appear in both), because the panning camera breaks tracks and re-linking hands the new pieces to whoever is nearest. Spot-checks at 22.9 s and 70.7 s had the right person labelled. Before scoring, check `03_boxers.mp4` for swaps.
  - Wrists are seen on 93–98% of certain frames.
  - **Punches: Subject 11, Opponent 5 in 160 s.** That is far too few for sparring. The extension threshold is the likely cause: p95 extension is only 0.87–1.04 Body scales, and the minimum peak is 0.8. A jab at 22.9 s was a real Punch. Precision and recall can't be measured until the clip is labelled.
  - **Guard down is miscalibrated for gloved boxers.** The wrist sits below the shoulder line on 90–97% of certain frames, even with the gloves up at the chin, because the wrist keypoint is at the base of a large glove. So Return drop and Opposite drop say "yes" on almost every Punch. `guard_margin` (now 0) needs tuning on labelled boxing, or the rule should use guard height relative to the nose instead.
- **2026-12-04, first labels and tuning on `boxing_clip1`** (green = Subject, 34 Punches labelled; red = Opponent, 23). `python -m src.evaluate data/clips/boxing_clip1.mp4 [--tune green|red]`, tolerance 0.25 s.
  - **Half the labels fall on identity-uncertain frames** (green 17 of 34, red 14 of 23) and are left out. At sparring range the two boxes overlap most of the time. This, not the thresholds, is the biggest limit on recall.
  - On the remaining labels, defaults (after the body-shot fix below) give strict P/R: green 0.67 / 0.47, red 0.20 / 0.11.
  - `--tune green` → green 0.67 / 0.59, red 0.17 / 0.11 (held out). `--tune red` → red 0.50 / 0.11, green 0.71 / 0.29 (held out). **The tuned values don't carry over between boxers, so config was not changed.** With 17 and 9 usable labels, the grid is fitting noise. **M4 done-test: not met.**
  - Why green's Punches are missed, one rule each: frames missing at the peak because of identity-uncertain or masked joints (4), peak extension 0.70–0.78 just under 0.8 (3), wrist below the hips on **body shots** (3, fixed below), rise too small because the arm was already partly out (1), bent elbow (1).
  - **Fix: body shots count.** The "wrist ends above the hips" rule (added against the MMA floor crawl, wrist 0.74 Body scales below the hips) threw away jabs to the body (wrist 0.01–0.29 below). It is now `punch_min_above_hips = -0.5`, tested both ways.
  - **Red's unmatched detections are defensive movements:** parrying the incoming jab at 106 s, and the arm swinging open at 133.8 s. They are fast, straight and point towards the Opponent, so the current features can't tell them from a Punch.
  - Red's own misses are mostly frames with no usable pose, or gaps in the pose during the movement (masked wrist, glove covering it): 30 fps gives only 3–4 frames for the outward phase.
- **2026-12-04, fewer identity-uncertain frames on `boxing_clip1`.**
  - **Cause.** Only 91 frames were uncertain because the boxes overlapped. 1242 were uncertain because "one boxer is missing". In those frames the missing boxer was detected and tracked right beside the other (box IoU 0.1–0.4) but never assigned, for two reasons:
    - Every frame with overlap > 0.15 became a one-frame segment (3390 of 4171 segments), so the boxer kept losing their label.
    - The colour reading was then mixed with the other boxer (about 0.45 from both profiles) or shifted by the handheld camera, and so failed the 0.42 appearance limit.
  - Simply raising the limit to 0.48 let the in-ring **coach** take the Opponent for 340 frames. Both boxers wear white shirts, so the torso band can't tell the coach from a boxer.
  - **Fix:**
    - The Appearance profile now averages the torso band with a **head band** (top 20% of the box: headguard, often the gloves). Boxers' segments sit ≤ 0.47 from their own profile, the coach and bystanders ≥ 0.54, and the limit stays 0.42.
    - `cut_iou` 0.15 → 0.35 and `uncertain_iou` 0.2 → 0.3: a little overlap is normal at sparring range.
    - The select stage's cache key now includes its params.
    - Two new tests: same-shirt boxers told apart by headguard; IoU-0.2 sparring range keeps identities.
  - **Result:**
    - Uncertain frames 1382 → 702 (29% → 15%). Labels left out 31 → 12 of 57. No coach or bystander track is assigned.
    - The frames where a boxer was on the other's track are all marked uncertain.
    - Spot-checked 46.7 s and 152.7 s, which were missing before: both boxers are correct.
  - **Scores on the larger usable set** (green 26, red 19 labels): defaults give strict P/R green 0.60 / 0.35, red 0.29 / 0.10. Tuned on green: green 0.54 / 0.54, red 0.20 / 0.16 (held out). Tuned on red: red 0.33 / 0.16, green 0.46 / 0.46 (held out).
  - **The punch detector is now the bottleneck,** not identity: most usable labels are still missed. Next: the per-rule misses (gaps in the pose, peak extension just under threshold, small rise), and parries counted as Punches.
- **2026-12-04, punch detector diagnosis on `boxing_clip1` (45 usable labels). No detector change.**
  - **Why usable labels are missed** (first rule that rejects the strongest extension peak near each label):
    - peak extension 0.59–0.80, under 0.8 (14)
    - rise too small (8), because the arm was already partly out, or the label was far from the peak
    - missing pose at the peak (6)
    - elbow 98–135° (5). Foreshortened arms and hooks: a 2D elbow angle shrinks when the arm points at the camera.
    - 8 labels pass every rule.
  - **Unmatched detections:**
    - Red's are guard and parry movements: gloves moving near the face, speed 2.8–3.6.
    - Three of green's are **possible label errors:** a left jab at 78.9 s with no label within 4 s; lefts detected at 70.5 s and 89.2 s, about 8 frames from labels marked *right* at 70.8 s and 88.9 s.
  - **Changes tried, scored on both boxers at once** (strict P / R, green and red):

    | change | green | red |
    |---|---|---|
    | defaults | 0.60 / 0.35 | 0.29 / 0.10 |
    | peak_ext 0.7 | 0.58 / 0.42 | 0.25 / 0.10 |
    | speed 4 | 0.61 / 0.31 | 0.50 / 0.10 |
    | rise 0.2 | 0.65 / 0.42 | 0.25 / 0.10 |
    | bridge pose gaps ≤ 2 frames | 0.62 / 0.39 | 0.40 / 0.21 |
    | bridge ≤ 2 + rise 0.2 | 0.67 / 0.46 | 0.33 / 0.21 |

  - **Conclusion:** thresholds have plateaued well under 0.7. Each label is worth 4–5 points, so these differences are mostly noise. What limits the detector is the footage:
    - a handheld camera at changing angles, so 2D extension and elbow angle depend on where the camera is
    - 30 fps, only 3–4 frames for the outward phase, so one masked wrist breaks a Punch
  - Bridging short gaps would mean filling in masked keypoints. **Decided 2026-12-04: keep the no-fill-in rule**; gaps still break a Punch.
  - **Next:** check the three suspected labels, and film footage that follows the Capture protocol (fixed side-on camera, ≥ 50 fps). M4's thresholds only mean anything on that kind of footage.
- **2026-12-09, M5 built.** `report` stage → `07_stats.json` + `evidence/<habit>_<hand>/NN.mp4`; settings `flag_*`, `stats_*`, `evidence_*` in config.py, all part of its cache key.
  - Per boxer and punching hand, for each Habit: yes / no / unknown counts and rate with a Wilson 95% CI, pooled and per round. Guard height (wrist above the nose) is a mean with a 1 s moving-block bootstrap CI. Distance is a per-round median and IQR.
  - **Flag gate (Subject only), in order:**
    1. Visibility: pooled coverage over all frames is ≥ 60% for every hand the Habit uses (Return drop: the punching hand; Opposite drop: both).
    2. Evidence: n ≥ 30 known answers.
    3. Strength: Wilson lower bound ≥ 0.5.
    4. Protocol: no warnings. A Habit that passes 1–3 on broken-protocol footage is reported as `blocked_by_protocol`, so you can see it *would* be Flagged.
    The Opponent's numbers are descriptive only.
  - Evidence clips: up to 10 per Flag, spread evenly over the clip (not the first 10), from `06_events.mp4`, 1.5 s before the Punch starts and after it ends.
  - Tests check Wilson against published values and every gate at its edge (n 29/30, coverage 59/60%, lower bound either side of 0.5, protocol).
  - **`boxing_clip1`:** 0 Flags, as expected. Subject Punches L 12 / R 3, all `insufficient_evidence` (and `fps<50` would block them anyway). Coverage is now 80–81% per hand (59% before the identity fix).
  - **Risk before trusting any Flag:** Return and Opposite drop are "yes" on 100% of this clip's Punches. Guard height sits 0.7–0.85 Body scales *below* the nose, because the wrist keypoint sits at the base of a raised glove. On protocol footage with ≥ 30 Punches these Habits would Flag falsely. Guard down needs recalibrating (a `guard_margin`, or a nose-relative rule) on labelled guard positions first.
  - Not verified: no real Flag means no real Evidence clip to check by eye. Clip cutting is tested on a synthetic video only.
- **2026-12-09, Guard down recalibrated.** Old rule (wrist below the shoulder line): Guard down on 90–97% of frames, so Return drop and Opposite drop said "yes" on every Punch.
  - **Labels:** 96 crops from `boxing_clip1`, one marked wrist each, sampled across the whole range of wrist heights and shuffled. Each was judged by eye as glove up (at or above the chin) or down (clearly below it). 15 were excluded (mid-punch, glove hidden, keypoint off the glove), leaving 44 green and 37 red. Judged by Claude from images, not by a coach: a second opinion on the same crops would firm this up.
  - **Fitted on green, tested on red** (balanced accuracy):

    | rule | green | red (held out) |
    |---|---|---|
    | old: below the shoulder line | 0.55 | 0.55 |
    | wrist > 0.49 below the shoulder line | 0.85 | 0.74 (0.68 at 0.50: fragile) |
    | **wrist > 0.7 Body scales below the nose** | 0.79 | **0.80** |

    Adopted the nose rule: `guard_below_nose = 0.7` replaces `guard_margin`. No nose means Guard down is unknown (nothing is guessed).
  - **On `boxing_clip1`:** Guard down on 46–73% of certain frames, from 90–97%. Green carries a genuinely low guard: 34 of 44 green crops were judged down. Subject Opposite drop on the lead hand is now 8/12. Return drop is still 14/14, and the spot-check at 70.5 s shows both gloves at the hips after the punch, so that "yes" is real.
  - Note: a boxer whose hands are low most of the time will show Return drop on nearly every Punch. That is what the definition says, but a coach may want it reported next to the boxer's overall Guard-down share.
- **2026-12-09, pose confidence cutoff test (RTMPose-m, raw output cached once and re-masked).** Strict P/R, green / red:

  | `pose_kpt_thr` | green | red | arm coverage |
  |---|---|---|---|
  | 0.3 (current; reproduces the pipeline exactly) | 0.60 / 0.35 | 0.29 / 0.10 | 76–81% |
  | 0.2 | 0.53 / 0.39 | 0.18 / 0.10 | 82–83% |
  | 0.15 and 0.1 | 0.50 / 0.39 | 0.18 / 0.10 | 82–83% |

  - **Kept 0.3.** Lower cutoffs add a punch or two for green but cost precision, and add only false positives for red.
  - **Masked keypoints aren't the cause of the gaps.** In the ±8 frames around labelled punches: green ok 341, uncertain 34, *unreliable 35*, no pose 21, arm keypoint masked 11. Red ok 229, uncertain 40, *unreliable 28*, no pose 20, masked 6. So RTMPose-x (≈ 35 min on CPU) wasn't run: it could only help those 17 frames.
  - **Finding: one Body scale per clip is wrong for a handheld camera.** The median torso length per 10 s window ranges 0.80–1.50× (green) and 0.79–1.77× (red) of the clip-wide Body scale, as the camera moves closer and further. Extension and speed thresholds therefore shift over the clip, and whole stretches get marked unreliable (torso > 35% off). Candidate fix: a rolling Body scale (median upright torso over a window of a few seconds). On fixed-camera footage it reduces to the current constant. This changes a glossary term, so it needs a decision.
- **2026-12-09, rolling Body scale: built, off by default.** `body_scale_window_s > 0` makes each frame's Body scale the median upright torso length within that window (fallback: the clip value when the window has < `body_scale_min_frames` upright torsos). Each pose record stores its `scale_px`, and features use it. The pose cache key now includes the Body-scale settings.
  - On `boxing_clip1` (cached RTMPose-m output, strict P/R green / red):

    | window | unreliable frames S / O | green | red |
    |---|---|---|---|
    | 0 (one per clip, default) | 481 / 845 | 0.60 / 0.35 | 0.29 / 0.10 |
    | 2 s | 10 / 11 | 0.41 / 0.35 | 0.15 / 0.10 |
    | 4 s | 26 / 49 | 0.45 / 0.35 | 0.14 / 0.10 |
    | 8 s | 60 / 94 | 0.45 / 0.35 | 0.17 / 0.10 |

    Tuned on one boxer, held out on the other, 4 s is no better than 0 (green held out 0.44 / 0.42 vs 0.46 / 0.46; red held out 0.12 / 0.10 vs 0.20 / 0.16).
  - **Why it doesn't help:** the frames it newly lets through add no labelled Punches (green 9 → 9 matched, red 2 → 3). 11 of the 12 new unmatched detections, checked by eye, are guard positions, not punches. The "unreliable" rule was mostly filtering noisy poses, not just camera drift. With the scale corrected, ordinary arm movements cross the 0.8 reach threshold more often, and retuning doesn't recover it.
  - **Kept as an option** because the drift is real. Reconsider it together with a detector that doesn't depend on 2D reach, such as the toward-the-opponent idea.
- **2026-12-09, approach Punch rule: built, not adopted (`punch_rule = "extension"` stays).** Design from the grilling the same day. A Punch is the glove closing on the Opponent's nose or torso centre (whichever it ends nearer): Approach ≥ `punch_min_approach`, ending within `punch_max_target_d`, closing at ≥ `punch_min_approach_speed`, then moving off by half the Approach within 0.6 s. Optional elbow check. No Opponent pose means no Punch. The tilt, hips and refractory checks are shared with the extension rule; the facing check is dropped. Feature: `target_d` per hand in `05_features.jsonl`. Run it with `python -m src.evaluate <clip> --rule approach [--tune BOXER]`.
  - Strict P/R on `boxing_clip1`, each rule tuned on one boxer and scored on the other (grids fixed in advance; approach grid 180 combos):

    | held out | extension | approach | matched labels |
    |---|---|---|---|
    | red (tuned on green) | 0.20 / 0.16, F1 0.18 | 0.33 / 0.10, F1 0.15 | 3 → 2 |
    | green (tuned on red) | 0.46 / 0.46, F1 0.46 | 0.82 / 0.35, F1 0.49 | 12 → 9 |

  - **Adoption test (agreed before tuning): held-out F1 up in both directions and ≥ 2 more matched labels each way. It fails on both counts.** The approach rule is much more precise (green held out 0.46 → 0.82: it rejects the guard shuffles and parries that fool the extension rule) but finds fewer Punches. Approach defaults are the green-tuned values: 0.2 / 0.8 / 4.0 / no elbow check.
  - Both tunings picked the smallest Approach (0.2) and no elbow check, and red's pick was the tightest target limit (0.6). So the rule is losing Punches that end further from the target than it allows, probably because the Opponent's torso centre and nose are poor targets when the camera sees the Opponent edge-on or partly hidden behind the Subject.
  - Possible next steps, not started: use Approach as a filter on extension candidates (keep reach-based recall, add approach-based precision), or wait for footage that meets the Capture protocol. With 45 usable labels on one clip, differences of 2–3 matched Punches are within noise.
- **2026-12-09, extension filtered by Approach: built, not adopted.** `punch_rule = "extension_approach"` keeps the extension rule's Punches whose glove closes on the Opponent: Approach from start to peak ≥ `punch_filter_min_approach` and glove-target distance near the peak ≤ `punch_filter_max_target_d`. Without the Opponent's pose, Approach is unknown and the Punch is kept. Tuned jointly with the extension thresholds (1,280 combos; "no filter" is in the grid).

  | held out | extension | extension + filter | matched labels |
  |---|---|---|---|
  | red (tuned on green) | 0.20 / 0.16, F1 0.18 | 0.30 / 0.16, F1 0.24 | 3 → 3 |
  | green (tuned on red) | 0.46 / 0.46, F1 0.46 | 0.65 / 0.42, F1 0.51 | 12 → 11 |

  - **Fails the same adoption test.** Held-out F1 rises both ways, but matched labels don't rise by 2. Both tunings chose no Approach check, only a distance limit (1.5 on green, 0.8 on red). What helps is "the glove ends near the Opponent", not "the glove moved toward them". Defaults: 0.0 / 1.5.
  - **The test doesn't suit a filter.** A filter can only remove detections, so it can't add matched labels (the small changes here come from retuning the extension thresholds alongside it). The test was written for a replacement detector. A fair test for a filter is whether precision rises with recall unchanged, and here it does: strict precision +0.10 (red) and +0.19 (green), recall −0.00 / −0.04. Decided 2026-12-09: keep the test as agreed and leave the filter off.
  - Recall stays the limit (red 0.16 at best). More labelled footage, ideally meeting the Capture protocol, is the way to move it.
- **2026-12-22, second clip (`sparring_2`) labelled; Punches lost before the Punch rule diagnosed.** 378 new labels (white 159, red2 219); 435 in total from 4 boxers. Only 133 of the 378 had a usable pose at the labelled frame.
  - **Visible boxer not selected: fixed.** `max_app_dist` 0.42 was too strict once a cut showed a boxer from another side (it blocked the nearest box on 70 of 85 labelled misses), and nothing else kept ringside people out, so loosening it alone picked coaches and bystanders. New `prominence` rule: a candidate's box must be ≥ 0.4 of the largest box's area, now and over its segment; `max_app_dist` is now 0.5. On 100 hand-marked random frames (7 too tangled to judge): right boxes 123 → 154 of 157, wrong 2 → 2, missed 34 → 3. The settings were chosen on those frames; in a fresh random sample all 28 newly found boxes were right. Some boxes that switched person are still wrong (e.g. a coach around 8:02).
  - **"Unreliable" poses: caused by one Body scale per clip.** Torso length varies 0.67–1.83x of the clip value as the camera changes. A 1–2 s rolling Body scale recovers 42–43 of the 44 labelled Punches lost to it.
  - **Identity-uncertain frames: a rule, not a bug.** With one boxer hidden, the visible one is discarded too: 80 labelled Punches where the puncher was selected. The visible boxer was right in 24 of 24 samples. Not checked: whether the pose picks up the hidden boxer's limbs. Open decision (it changes the glossary term and what is scored).
  - **Scores**, strict, tuned on one pair and scored on the other (30 fps development numbers):

    | selection, Body scale | rule | red + red2 held out: P / R / F1, matched | green + white held out: P / R / F1, matched |
    |---|---|---|---|
    | old, one per clip | extension | 0.39 / 0.18 / 0.25, 26 of 146 | 0.39 / 0.17 / 0.24, 20 of 114 |
    | old, one per clip | approach | 0.66 / 0.23 / 0.34, 33 of 146 | 0.38 / 0.25 / 0.31, 29 of 114 |
    | new, one per clip | approach | 0.67 / 0.30 / 0.41, 42 of 141 | 0.41 / 0.33 / 0.37, 36 of 109 |
    | new, rolling 1 s | extension | 0.36 / 0.28 / 0.32, 40 of 141 | 0.29 / 0.29 / 0.29, 32 of 109 |
    | **new, rolling 1 s** | **approach** | **0.58 / 0.42 / 0.49, 59 of 141** | **0.53 / 0.43 / 0.48, 47 of 109** |

    Totals differ because the selection fix changes which labels fall on Identity-uncertain frames. Windows 1, 2 and 4 s were tried; 1 s had the best F1 on the tuning pair both ways.
  - **The approach rule now passes its adoption test** on held-out pairs, both ways (pooled; the test was written for single boxers). `extension_approach` on the old selection scored between the two (F1 0.26 and 0.25). Both adopted as defaults the same day (user decision, ADR 0002): `punch_rule = "approach"` with the green + white thresholds (0.3 / 0.8 / 4.0 / no elbow check), `body_scale_window_s = 1.0`. On this evidence the rolling Body scale helps the approach rule clearly and the extension rule hardly, which is why it looked useless on 2026-12-09.
- **2026-12-22, trained model instead of Punch rules: not yet** ([research](research/trained-punch-model.md)). 108 of the 134 labels still missed have gaps in the pose readings around the Punch (61 mainly from Identity-uncertain frames), and only 22 have full readings that the rule rejects. Loose candidates reach 133 of 250 labels (0.53), so a filter model can't reach 0.7 recall. Revisit at about 1,000 scorable labels from 10 adult boxers in 5 recordings (a judgement, no source gives a number).
- **2026-12-22, Identity-uncertain rule settled (grilled, user decisions).** Every policy was scored against all 435 labels, with poses computed on the frames the pipeline skips.
  - **Overlap limit 0.3 -> 0.5** (`uncertain_iou`). Right Punches 109 -> 132 of 435, strict precision unchanged (red + red2 0.59, green + white 0.47). A looser test that also kept colour-unclear overlap frames reached 138; those frames stay excluded. Above 0.5 only wrong detections were added (0 of 5 right).
  - **One boxer hidden: still excluded.** Keeping the visible one finds no Punches with the approach rule, which needs the Opponent. Falling back to arm extension found 9 more, not worth a second definition of a Punch.
  - **Reports now show `strict R all`**: recall over every label, excluded ones too, so leaving out more frames can't look like progress. It went from 0.25 to 0.31 (red + red2) and 0.30 (green + white).
  - **Punches in newly kept overlap frames count towards Habits.** Rates for white and red2 moved by 4 points at most in the looser test. Known risk: about 3 of 20 sampled overlap skeletons were tangled with the other boxer.
- **2026-12-22, larger person detector (YOLOX-m): tested, not adopted (`det_model = "tiny"` stays).** Both clips were rerun from detection to features; same thresholds, no retuning. Adoption test, set before the run: both pairs find more of the 435 labels without losing precision. It fails for both pairs.

  | | tiny: strict P / R / R all, found | m: strict P / R / R all, found |
  |---|---|---|
  | red + red2 | 0.59 / 0.46 / 0.31, 74 of 242 | 0.57 / 0.41 / 0.23, 56 of 242 |
  | green + white | 0.48 / 0.47 / 0.30, 58 of 193 | 0.41 / 0.39 / 0.18, 34 of 193 |
  | all four | 0.53 / 0.47 / 0.30, 132 of 435 | 0.50 / 0.40 / 0.21, 90 of 435 |

  - **It didn't recover the missing boxers.** Of 136 labels where a boxer has no selected box with tiny, 12 became usable with m; 84 of the 243 labels usable with tiny stopped being usable.
  - **Most of the new losses come after detection.** On `sparring_2`, where tiny had both boxers and m lost one, 659 of 850 lost boxes were detected and tracked but not selected. The two boxers' boxes also overlap more with m (IoU > 0.3 on 17% of shared frames vs 6%), so more frames are excluded as Identity-uncertain.
  - **Limit of the test:** the selection rules were chosen on tiny's boxes, so this shows m is worse as a drop-in, not that it detects people worse. Retuning selection for m needs new hand-marked frames, and detection is about 7x slower.
  - The start frame moved from 2400 to 2183 (`boxing_clip1`) and from 99 to 98 (`sparring_2`). On `boxing_clip1`, tiny from 2183 keeps nearly the same labels usable, so the start doesn't explain that clip's drop.
- **2026-12-22, "the glove itself moved" check: tested on saved poses, not built.** 115 of the 247 detections don't match a label with the right hand: 48 with nothing labelled near, 35 while the other boxer punched, 22 with an own label 0.25-0.5 s away, 10 wrong hand (current pipeline, before the check). Three measures, fixed in advance, each taken between a Punch's start and peak relative to the boxer's own shoulder centre with the target held still: Approach made by the glove itself ("own"), its share of the Approach, its closing speed.
  - Pass test, set before measuring: on both held-out pairs strict precision +0.05, F1 up, and at most 1 in 20 right Punches lost. **All three pass on precision and F1 and fail on lost Punches.** Existing thresholds unchanged:

    | held out | now: P / R / F1, right | own | share | speed |
    |---|---|---|---|---|
    | red + red2 | 0.59 / 0.46 / 0.516, 74 | 0.68 / 0.43 / 0.527, 69 (>= 0.3) | 0.64 / 0.43 / 0.519, 70 (>= 0.3) | 0.67 / 0.43 / 0.528, 70 (>= 3) |
    | green + white | 0.48 / 0.47 / 0.475, 58 | 0.68 / 0.40 / 0.503, 49 (>= 0.4) | 0.58 / 0.43 / 0.493, 53 (>= 0.4) | 0.60 / 0.41 / 0.483, 50 (>= 4) |

  - Retuning the approach thresholds together with "own" doesn't rescue it: 68 and 48 right, F1 0.515 and 0.500, against 71 and 55 right, F1 0.522 and 0.482, when retuned without it. Both retunings without it pick `punch_min_approach` 0.4 instead of 0.3 (not adopted).
  - At "own" >= 0.3 on all four boxers: 52 of 115 false detections go, and 10 of 132 right ones (P 0.53 -> 0.66, R 0.47 -> 0.43). 0.3 was chosen on green + white, so only the red + red2 part is held out.
  - **False Punches hardly move the pooled Habit rates.** Return drop: 63 of 123 (51%) on right Punches, 51 of 105 (49%) on false ones. Opposite drop: 45 of 121 (37%) vs 42 of 111 (38%). With "own" >= 0.3 the pooled rates move by 2 points at most, so the check wouldn't change what the report says.
  - **Open question:** near-equal rates on right and false Punches suggest the Habits may be measuring where the hands usually are, not what a Punch does to them. Check next: the Guard down threshold (set with the old Body scale), and each Habit's rate at moments with no Punch.
- **2026-12-22, can the Habit numbers be trusted? Partly: the threshold holds, but the rates need a baseline.** Only right Punches used (detected and matching a label by hand). Baseline = the same Habit windows placed at moments of the same boxer within 20 s, at least 1 s from any label or detection of that boxer.

  | Habit | boxer (n) | after / during a Punch | baseline | difference, 95% CI |
  |---|---|---|---|---|
  | Return drop | green (14) | 100% | 79% | +21 [+13, +29] |
  | | red (5) | 60% | 87% | -27 [-69, +10] |
  | | white (38) | 50% | 31% | +19 [+5, +34] |
  | | red2 (66) | 41% | 32% | +9 [-2, +21] |
  | | **pooled (123)** | **51%** | **39%** | **+12 [+4, +20]** |
  | Opposite drop | green (14) | 71% | 68% | +3 [-22, +25] |
  | | red (5) | 60% | 69% | -9 [-40, +22] |
  | | white (38) | 47% | 26% | +21 [+7, +35] |
  | | red2 (64) | 22% | 30% | -8 [-18, +3] |
  | | **pooled (121)** | **37%** | **35%** | **+2 [-6, +10]** |

  - **A rate alone mostly shows how a boxer usually holds their hands.** Green would pass the Flag's strength gate on Return drop with enough Punches, though their hand is down 79% of the time anyway. The pooled conclusions are the same with the threshold at 0.5, 0.6 or 0.8. The intervals resample Punches only, so they are somewhat too narrow.
  - **`guard_below_nose = 0.7` stays.** 128 new crops from all four boxers, sampled evenly over wrist heights, away from labels, judged glove up/down before seeing the heights (by Claude, not a coach). On the 91 that could be judged: balanced accuracy 0.88 at 0.7, 0.89 at 0.6; the best value over resamples is 0.60-0.70. Fitting on one pair picks 0.6 (green + white) or 0.7 (red + red2); 0.7 scores 0.91 and 0.85 on the pairs held out.
  - **Hidden hands are a separate problem.** 37 crops couldn't be judged, mostly because the hand was behind the body or the wrist point was off the glove: white 16 of 32, red2 11, red 9, green 1. The pose model still gives those wrists a position, and 20 of the 37 count as Guard down. The sample is even over heights, so these aren't shares of the clip.
  - Seen in passing: at about 3:56 in `sparring_2` a bystander is selected as white.
  - **Proposed, needs a decision:** report each Habit next to its baseline, and Flag it only when the rate is also clearly above the baseline.
- **2026-12-22, Usual rate built (user decision, [ADR 0003](adr/0003-flags-need-a-rise-over-the-usual-rate.md)).** `src/usual.py` repeats each Habit's check at quiet moments: same round, within 20 s of the Punch, at least 1 s from any detected Punch of that boxer. `07_stats.json` has `usual` per hand and Habit (Usual rate, rise, 95% CI). New Flag status `not_above_usual`; the rate >= 0.5 gate stays.
  - Reports rebuilt from saved stages for both clips: still 0 Flags. All detections count here, right or wrong, as in a real report:

    | Subject | Habit, hand | on Punches (n) | usually | rise, 95% CI | status |
    |---|---|---|---|---|---|
    | green | Return drop, lead | 100% (17) | 81% | +19 [+13, +28] | insufficient_evidence |
    | white | Return drop, lead | 51% (55) | 36% | +15 [+1, +28] | not_flagged (lower bound 0.38) |
    | white | Return drop, rear | 39% (36) | 30% | +9 [-9, +27] | insufficient_visibility |
    | white | Opposite drop, rear Punches | 63% (41) | 35% | +28 [+15, +41] | insufficient_visibility |
    | white | Opposite drop, lead Punches | 28% (53) | 29% | -1 [-22, +18] | insufficient_visibility |

  - **Missed Punches leak into the Usual rate.** Also removing moments near labelled Punches moves it by up to about 4 points. That is enough to change one borderline case: red2's right-hand Return drop is a clear rise as reported (+19 [+2, +33]) and not after cleaning (+15 [-4, +30]).
  - Not covered: hidden hands still get a guessed wrist position, and that counts on Punches and in the Usual rate alike.
- **2026-12-22, hidden hands masked and read from the shoulder (user idea, [ADR 0004](adr/0004-hidden-hands-are-masked-and-the-shoulder-shows-the-punch.md)); both clips fully rerun.**
  - **Finding a Hidden hand:** back to the camera and the wrist inside the torso (`hand_hidden`). Pose confidence can't tell. On 116 crops it was chosen on: 17 of 25 hidden or misplaced wrists found, 2 of 91 in view masked. On 69 fresh crops, judged without seeing the rule's answer (3 couldn't be judged): 29 of 32 masked wrists were right, 2 of 34 others were missed. Judged by Claude, not a coach.
  - **Does the shoulder show a Punch?** How far the punching shoulder gets ahead of the other one separates labelled Punches from quiet moments with AUC 0.89, and the punching hand from the other with 0.82.
  - **Punch rule:** if the hand is hidden at some point of the movement, a shoulder turn of >= 0.4 Body scales, out and back, counts. Each pair on its own also picks 0.4 for this form of the rule. The form itself (hidden at some point, not at the peak) was chosen on all four boxers, so these gains aren't fully held out:

    | strict P / R / R all, right of detections | before | now |
    |---|---|---|
    | green + white | 0.48 / 0.47 / 0.30, 58 of 121 | 0.52 / 0.49 / 0.31, 60 of 116 |
    | red + red2 | 0.59 / 0.46 / 0.31, 74 of 126 | 0.60 / 0.49 / 0.33, 79 of 132 |
    | all four | 0.53 / 0.47 / 0.30, 132 of 247 | 0.56 / 0.49 / 0.32, 139 of 248 |

    By evidence: glove 124 of 213 right, shoulder 15 of 35. As a filter on every Punch, the shoulder turn fails the same test as the "glove moved" check (loses too many right ones).
  - **Usual rate:** moments near a shoulder turn >= 0.5 (either hand) no longer count as quiet. The largest error from missed Punches (against labels, per boxer and hand with >= 10 Punches) fell from about 4 points to 2; most of that comes from masking hidden hands (2.7 without the turn check). Punches with little shoulder turn or no pose still slip in.
  - **Effect on Habits:** guessed wrists inflated Guard down. white's Return drop, lead: 51% vs usually 36% before, 34% vs 21% now, rise +13 [-1, +28], no longer clear. white's visibility is 42% / 48% (was 56% / 60%), so no Flag is possible for white on this clip.
  - **Bystander at 3:56 fixed:** `min_height`, a candidate must be at least half as tall as the tallest prominent box. 15 boxes changed in `sparring_2`, none in `boxing_clip1`; the 100 hand-marked frames score the same.
- **2026-12-23, small trained model combined with the Punch rule: clearly better on held-out boxers, unproven on a new clip. Tested on saved poses, not built.**
  - **Label timing is not the problem:** the median gap between a detection and its label is 0 frames for red, white and red2 and -0.5 for green. No shift of all labels gains more than 3 Punches for any boxer.
  - **Model:** one hidden layer (24 units, numpy), averaged over 6 trainings. Per hand and frame it reads 0.8 s of both boxers' movement (glove, elbow and shoulder against the Opponent, the other hand, the Opponent's gloves). Masked joints stay unknown, never filled in. Training varies scale, speed and missing joints. A Punch found by the rule adds a fixed bonus to the score.
  - **Leak found and removed:** each held-out boxer's sparring partner is in the training pair. Hiding the tested third of both clips from training lowered the first version's F1 from 0.62 to 0.57. All numbers below hide it.
  - Strict scores. Version and cut-off chosen on the training boxers only; intervals resample 20 s blocks:

    | test | model P / R / F1, right of detections | rule P / R / F1 | F1 gain, 95% CI |
    |---|---|---|---|
    | held-out pairs, both ways (284 labels) | 0.69 / 0.63 / 0.66, 178 of 257 | 0.56 / 0.49 / 0.52, 139 of 248 | +0.135 [+0.08, +0.19] |
    | trained on `sparring_2`, tested on `boxing_clip1` (49 labels) | 0.61 / 0.47 / 0.53, 23 of 38 | 0.57 / 0.47 / 0.52, 23 of 40 | +0.01 [-0.21, +0.18] |

    Per boxer, held-out pairs (P / R): red2 0.71 / 0.72, green 0.80 / 0.67, white 0.75 / 0.51, red 0.36 / 0.47.
  - **Limits:** about 12 versions were compared. The best one picked afterwards scores 0.73 / 0.62 on pairs and 0.63 / 0.63 on the new clip, which is optimistic. The rule's thresholds were tuned on green + white, so its bonus isn't fully held out there. These are 30 fps development numbers, so they can't pass M4.
  - **Still missed (pairs):** 106 labels: 68 scored too low, 20 with no usable pose, 18 found with the wrong hand. Reaching 0.7 recall needs 21 more right Punches.
  - **Needs a decision:** v0 was planned without training, and ADR 0002 makes the approach rule the default.
- **2026-12-23, trained Punch model built as an option (user decision, [ADR 0005](adr/0005-a-small-trained-model-is-an-option-for-punches.md)); `punch_rule = "approach"` stays the default.** Train: `python -m src.punch_model <clips>`. Use: `src.run ... --punch-rule model`. Score: `src.evaluate <clips> --rule model --tune green,white` (trains on those, reports the others).
  - **Two mistakes in the test version fixed:** the wrist-height inputs weren't resized with the others in training, and the Opponent's left and right joints didn't swap with the punching hand (found by a mirror test).
  - Strict scores of the built version, trained boxers and tested moments kept apart, 95% intervals from 20 s blocks:

    | test | model P / R / F1, right of detections | rule F1 | F1 gain |
    |---|---|---|---|
    | red + red2 held out (161 labels) | 0.71 / 0.66 / 0.69, 107 of 150 | 0.54 | +0.15 [+0.10, +0.20] |
    | green + white held out (123) | 0.73 / 0.53 / 0.61, 65 of 89 | 0.50 | +0.11 [+0.04, +0.19] |
    | **both, pooled (284)** | **0.72 / 0.61 / 0.66, 172 of 239** | **0.52** | **+0.14 [+0.09, +0.18]** |
    | trained on `sparring_2`, tested on `boxing_clip1` (49) | 0.70 / 0.57 / 0.63, 28 of 40 | 0.52 | +0.11 [-0.03, +0.24] |

  - **How stable is that?** Before the mirror fix the new-clip test gave 31 of 43 right, and the test version 23 of 38. Swings of this size are noise at 49 labels, so no version was picked by that score.
  - **M4 is not met:** precision reaches 0.7 pooled, recall doesn't, and 30 fps clips can't pass it. The design was chosen while looking at these four boxers, so expect somewhat less on new ones.
  - **Next evidence:** label a third clip of new adult boxers (30 fps is fine for this) and score the model on it before training on it. If it beats the rule there, make it the default.
- **2026-12-23, coach's page built (M5), while M4 and M6 wait for footage at 50 fps or more.** `src/coach_report.py`; every run now ends by writing `08_report.html`, one offline file with a playable copy of the events overlay next to it.
  - **What it shows:** Flags, each Habit next to its Usual rate with count and 95% range, a clickable timeline of the Subject's Punches, a round-by-round table and a list of all Punches. "Show these N" picks out the Punches behind a Habit's number.
  - **It claims nothing new.** Each verdict is the Flag gate's status in plain words. It always says that BoxScout misses some Punches and marks some that weren't thrown, and why broken footage can't produce Flags.
  - **The video needs ffmpeg** (OpenCV's mp4v files don't play in browsers). Without it the page is still written and says so. The video is remade only when the events change.
  - **Checked** on both clips. In a browser on `sparring_2`: filtering, playback from a chosen Punch, phone width, dark mode. **Not checked:** a real Flag (no clip can produce one yet), and whether a coach understands the page.
- **2026-12-23, Guard styles (user request, [ADR 0006](adr/0006-guard-style-is-given-and-exempts-low-hands.md)).** BoxScout called hands dropped that were low on purpose. `--guard` and `--opponent-guard` take `basic`, `high`, `cuban`, `peekaboo`, `lead-low` or `half-guard`; a hand the style carries low is no longer checked for drops.
  - **How the four boxers carry their hands** (Guard down share while at least 1 s from a labelled Punch, left / right): green 68% / 52%, red 43% / 59%, white 11% / 19%, red2 23% / 17%. So this matters most on `boxing_clip1`.
  - With no style given, the report asks about any hand that is Guard down 60% of the time or more, over all frames.
  - **Green in `boxing_clip1` uses `lead-low`** (user, 2026-12-23): run that clip with `--guard lead-low`. That removed 17 of green's 30 drops (15 Return, 2 Opposite), all on the lead hand; the 13 left are on the rear hand. Same Punches as before.
  - **Red is southpaw** (user, 2026-12-23): run that clip with `--opponent-stance southpaw`. Until now it was wrongly run as orthodox, which swapped red's lead and rear names; Punches and drops are the same.
  - **Red in `boxing_clip1` uses `half-guard`** (user, 2026-12-23): add `--opponent-guard half-guard`. That removed 12 of red's 19 drops, all on the lead hand. Red also has both hands up 36% of the time and both low 37%, so one guard doesn't fit the whole clip.
  - **Not decided:** the guards of white and red2 (the user or a coach has to say).
  - **Sources:** federation manuals ([research](research/boxing-styles-and-punches.md)). They describe only the Lead hand as low by style, so a low rear hand is always checked. Guards with no professional source were left out.
- **2026-12-23, Punch types in the labels (user request, [research](research/boxing-styles-and-punches.md)).** The labeller takes keys 1 to 7 (jab, rear straight, lead hook, rear hook, lead uppercut, rear uppercut, overhand) and `b` for a body Punch. On an existing label, a number adds the type; `n` jumps to the next label without one. Old label files load as before.
  - `src.evaluate` prints how many of each type were found, once labels have types. That will show whether the misses are mostly hooks and uppercuts, as the scope above expects.
  - **BoxScout doesn't detect the type, and its Punch scores haven't changed.** Fighting styles (out-boxer, swarmer, ...) are in the research file but have no setting, because they don't say where the hands belong.
  - **Next:** add types to the 435 labels.
