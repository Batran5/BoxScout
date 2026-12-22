# Should a small trained model replace the Punch rules?

**Date:** 2026-12-22
**Scope:** Whether to replace the hand-written approach rule (ADR 0002) with a small model trained on 2D pose features, given 435 Punch labels from 4 boxers in 2 clips. If not now, how much data would justify it, and what today's data is good for.
**Method:** Primary sources only: papers, official repositories and docs, dataset records and licence files. No datasets or videos were downloaded, no pipeline was run and no footage was viewed. Some papers were read through a page-reading tool or in part; "What could not be verified" says which. Lines marked **Inference** are my reasoning, not a source's claim.

## Summary

**No, don't replace the rule now. Collect more recordings first.**

- **The approach is sound, the data isn't there yet.** The closest published system, BoxMind, detects punches per hand with a small temporal convolutional network (TCN) on two boxers' poses. It reports precision 0.806 and recall 0.763, above our 0.7 / 0.7 target. It had 80 annotated rounds and 10.9K events ([paper](https://arxiv.org/html/2601.11492v2)). We have about 250 scorable labels.
- **The shortage is recordings and boxers more than labels.** Two clips can't show whether a model works in a third gym. More labels from the same two clips won't fix that.
- **What today's data can support:** a small accept/reject classifier (logistic regression first) on loose rule candidates, as an experiment and not as the new default. Its recall is capped by the share of labels the loose candidates reach, measured since at 0.53, too low (see "Measured on our data").
- **What to do next:** label new adult recordings, each with new boxers and a different camera or gym. They also improve the evaluation of the current rule, so the work isn't wasted if a model never happens.

## Measured on our data (added 2026-12-22)

New default rule (approach, rolling 1 s Body scale), 250 scorable labels, match within 0.25 s:

- **Loose-candidate recall is 0.53** (133 of 250, right hand, one-to-one; approach >= 0.1, end distance <= 1.5, speed >= 1.0). With any same-hand candidate near the label it is 0.58. That is well under the 0.80 bar below, so **the accept/reject classifier isn't worth building yet**.
- **Where labels go:** 109 found, 7 found with the wrong hand, 108 missed with gaps in the glove-to-target reading around the label, 22 missed with full readings, 4 ended too far away.
- **Main cause of the 108 gaps:** Identity-uncertain frames 61, glove or shoulder masked 30, own pose missing or unreliable 14, other 3.
- If the 22 + 4 + 7 were all recovered and the gaps stayed, recall would be 0.57 (142 of 250). A model that tolerates gaps isn't bound by this, but that is untested.

So the next gain is in the readings, first of all the Identity-uncertain rule, which also keeps 185 more labels out of scoring.

## Decision threshold

**This is a judgement. No source gives a minimum for this task.** The figures under each row are what I based it on.

| Step | Scorable labels | Boxers (adults) | Independent recordings | What it allows |
|---|---|---|---|---|
| Today | about 250 | 4 | 2 | Rules only. The candidate-recall check failed (0.53) |
| **A. Consider switching to a small classifier** | **about 1,000 or more** | **10 or more** | **5 or more** | Logistic regression or boosted trees, as a filter or per-window detector |
| **B. Consider a small TCN** | **about 2,000 or more** | **15-20 or more** | **8 or more** | A learned detector that isn't limited by rule candidates |

At steps A and B, set aside a final test group before any tuning: at least 3-4 boxers, 2 recordings and about 300 scorable labels, none of them in the training recordings.

**Switch only if** the model beats the approach rule on that untouched group, on both strict precision and strict recall, and isn't worse on any one recording by more than the noise. Fix the rule for this before training, as was done for the earlier adoption tests.

Why these numbers:

- **300 test labels:** if true recall is 0.70, the Wilson 95% interval is about 0.65-0.75 at 300 labels, 0.61-0.78 at 100. (My calculation. It assumes independent Punches, so the real interval is wider.)
- **About 2,000 for a TCN:** a pose TCN for long and triple jump was trained on 2,167 step events. The same authors used hand-written rules for swim starts, where they had 105 recordings ([Einfalt & Lienhart 2020](https://ar5iv.labs.arxiv.org/html/2004.09776)). One example, in an easier setting, so treat it as an order of magnitude.
- **Boxers and recordings:** the statistics literature on grouped data calls anything below about 20-50 groups "few" ([Cameron & Miller 2015](https://cameron.econ.ucdavis.edu/research/Cameron_Miller_JHR_2015_February.pdf)). We won't reach that soon, so 5-8 recordings is a practical compromise and not a statistically safe number.
- **Scorable, not raw, labels:** about 185 of our 435 labels are lost to Identity-uncertain frames. At that rate, 1,000 scorable labels means labelling about 1,740 Punches.

A better reason to act earlier than any label count: **plot the learning curve.** Train on 1, 2, 3... recordings and score on the held-out ones. If the score is still climbing with each new recording, collect more. If it is flat and below the rule, stop.

## Findings

### 1. Published punch detection

| Work | Input and setting | Data | Split | Reported score | Comparable with ours? |
|---|---|---|---|---|---|
| [BoxMind](https://arxiv.org/html/2601.11492v2) (2026) | 2D + 3D poses of both boxers. Broadcast bouts at 30 fps, plus sparring at 60 fps | 80 rounds, 240 min, 10.9K events. Boxer count not stated | 10 randomly chosen broadcast rounds held out. **Not stated to be boxer-independent** | P 0.806, R 0.763, F1 0.783, at a temporal IoU threshold of 0.5 | **Closest**, but not like for like (see below) |
| [Stefański et al.](https://www.mdpi.com/1099-4300/26/8/617) (2024) | Video frames, static GoPro, 50 fps | 312,774 frames, 11,345 (3.62%) punch frames. Boxer count not stated | 80/20, described as a random sub-sample. **Not stated to be by boxer** | Best punch-frame F1 0.49 (P 0.39, R 0.69) | No: scored per frame, not per punch. Footage is from a junior/cadet/senior league, so it is barred for training |
| [BoxingVI](https://arxiv.org/html/2511.16524v1) (2025) | 2D poses, YouTube shadow boxing, bag work and sparring | 6,915 punch clips, 18 athletes | By subject (S1-S15 / S16-S20) | **None reported** | No score to compare. Clips are pre-segmented |
| [Manoharan et al.](https://doi.org/10.1371/journal.pone.0322490) (2025) | **Wrist IMUs**, 200 Hz, shadow boxing | 8 elite adult boxers, 320 shadow-boxing punches as described | Test punches described as from "unknown boxers" | Punch/no-punch window accuracy about 91-92% | No: wearables, no opponent, scored per window |
| [BoxerSense](https://ipsj.ixsq.nii.ac.jp/records/213082/export/bibtex) (2021, **abstract only**) | **One smartwatch**, shadow boxing | 10 participants aged 17-53 | Both kinds | Detection 98.8%. Punch type 98.9% person-dependent, **91.1% person-independent** | No: wearable, no opponent. Includes a 17-year-old |
| [Worsey et al.](https://www.mdpi.com/2624-831X/1/2/21/htm) (2020) | **Glove IMUs**, 250 Hz, pad work | **1 person**, 250 training and 82 test punches | Same person | Mean accuracy 0.90 and 0.87 for two sensor layouts | No: subject-dependent, and scores punch type, not detection |
| [SPAR](https://arxiv.org/html/2609.30753) (2026) | **IMUs and insoles**, shadow boxing | 17 adults, 4,713 punches | Leave one participant out | AUC 0.842 (95% CI 0.769-0.907) for **skill level** | No: doesn't detect punches (they were segmented by hand) |

How BoxMind differs from us:

- Its match criterion is overlap of start and end times. Ours is a peak within 0.25 s with the correct hand. Either could be harder.
- The held-out rounds were picked at random, and the paper doesn't say whether the same boxer or bout also appears in training. If so, the score is optimistic for new boxers.
- It uses 3D poses too. We only have 2D.
- Even with far more data, it is only moderately above our target. **Inference:** a model trained on 250 labels should not be expected to reach 0.7 / 0.7 on new boxers.

**No published result was found for 2D-pose punch detection in sparring with a stated boxer-independent split.**

### 2. What works with a few hundred events

- **Pose helps when labels are few.** In few-shot detection of tennis swings (trained on five points), average precision at 0.5 temporal overlap was 29.9 from pretrained video features, 43.7 from plain 2D joints and 58.6 from learned pose features ([Video Pose Distillation, Table 4](https://ar5iv.labs.arxiv.org/html/2109.01305)). So a pose-based model is the right family, but the few-label scores are modest. The tests used held-out videos, not necessarily unseen players.
- **Rules are a normal choice at small scale.** Einfalt & Lienhart report F1 above 91% for swim starts with decision rules "despite limited data", and trained a network only where they had "a sufficient set of annotated event occurrences" ([paper](https://ar5iv.labs.arxiv.org/html/2004.09776)).
- **Small TCNs work with thousands of events.** Their jump network has three residual blocks and sees 29 frames. It scored F1 95.5 within one frame at 200 fps. Steps are regular and the athlete is alone, so this is easier than sparring.
- **A new camera can break a TCN.** In table tennis, a TCN on player poses plus ball and table keypoints, trained on 9,803 videos, scored F1 88.3 on the same dataset's test set and **36.1 on footage from other sources**. A small transformer trained with viewpoint and frame-rate augmentation fell less, from 85.9 to 67.6 ([EventNet, Table 2](https://arxiv.org/html/2610.08286), upper-body keypoint set). This is the strongest evidence that recordings matter as well as labels.
- **One unusual athlete can too.** A table-tennis stroke classifier trained on 14 players scored 98.72% on one unseen player and 88.81% on another, and 38% on one of that second player's strokes ([Kulkarni & Shenoy 2021](https://arxiv.org/abs/2104.09907v2)). The clips were pre-segmented, so this shows spread between people, not detection quality.
- **More people help, with diminishing returns.** A study adding subjects one at a time, up to 22, found quick early gains that then taper off ([Matey-Sanz et al. 2023](https://doi.org/10.1007/978-3-031-49018-7_28), **abstract only**, phone and watch sensors).
- **More data helps deep skeleton and video models a lot.** On NTU RGB+D 120, one network went from 40.6% to 62.4% when the training set grew from 20% to 100% ([Liu et al.](https://ar5iv.labs.arxiv.org/html/1905.04757)).

**Inference, for a first model:** use about 5-15 features per candidate that the pipeline already computes (Approach, speed, end distance, reach, elbow angle, time to return, the other hand's motion, share of masked frames). Start with regularised logistic regression, then shallow boosted trees. I found no source comparing these on a few hundred punches from pose. The choice rests on having few parameters to fit.

### 3. Why 2-4 groups can't settle it

- **Random splits flatter a model.** Moving from random to group-based splits cut balanced accuracy by 5.4, 12.2 and 32.9 points on three activity datasets ([paper, Table II](https://arxiv.org/html/2310.11950)). The scikit-learn docs give the same reason for grouped splits: a flexible model can learn person-specific features ([docs](https://scikit-learn.org/stable/modules/cross_validation.html)).
- **Small test sets are noisy.** Expect about ±15% at 30 samples, ±10% at 100 and ±6% at 300, and worse when observations are correlated ([Varoquaux 2017](https://ar5iv.labs.arxiv.org/html/1706.07581)). Punches from one boxer in one clip are correlated.
- **The spread across folds understates the error.** Same source. There is also no universal unbiased estimate of the variance of K-fold cross-validation ([Bengio & Grandvalet 2004](https://jmlr.org/papers/v5/grandvalet04a.html), abstract).
- **Few groups make confidence intervals too narrow.** In regression simulations, a test meant to be wrong 5% of the time was wrong 20.8% of the time with 5 groups ([Cameron & Miller](https://cameron.econ.ucdavis.edu/research/Cameron_Miller_JHR_2015_February.pdf), section VI.A). That is a different statistic from ours, but the problem is the same.

**What this means for our numbers (inference):**

- Held-out strict recall is 59/141 = 0.42 (Wilson 95%: 0.34-0.50) and 47/109 = 0.43 (0.34-0.53). A new model would need a large gain to be distinguishable from the rule, even ignoring correlation.
- **The current pairs share recordings.** Green + white against red + red2 is a valid split by boxer, but each side has one boxer from each clip. A model could learn a clip's camera, scale and pose noise in training and meet them again in the test. The approach rule has only 4 thresholds, so it is less exposed than a trained model.
- **For a trained model, keep both boxers of a recording on the same side**, and every recording of a boxer too. This meets the "split by boxer" rule and is stricter. Today it leaves exactly two folds: train on one clip, test on the other. One of those directions trains on only 57 raw labels.

### 4. Options for today's data

| Option | Verdict | Reason |
|---|---|---|
| **Measure loose-candidate recall** | **Done: 0.53** | Below the 0.80 bar, so the next option can't work yet |
| **Accept/reject classifier on loose candidates** | Not now: the check failed | Few parameters. Can raise precision, but **can't find a Punch the candidates miss** |
| **Left-right mirroring** | Use with any trained model | Standard practice, cheap. It adds no new boxers or cameras |
| **Small scale, rotation, jitter and masking changes** | Try, on training data only | Plausible for a moving camera. Measure each one |
| **Pretrained skeleton encoder** | Not now | Poor fit to our input, heavier dependencies, no evidence at our scale |
| **TCN from scratch** | Not now | See section 2 |
| **Public boxing data** | None usable as is | Licence or age problems (below) |

**Candidate recall comes first.** Final recall = share of labels reached by candidates × share of those the classifier keeps. For 0.70 final recall:

| Labels reached by loose candidates | Share the classifier must keep |
|---|---|
| 0.70 | 100% (not realistic) |
| 0.80 | 88% |
| 0.90 | 78% |

**Inference:** if loose candidates reach less than about 0.80 of scorable labels, skip the classifier. The missing Punches are then being lost earlier (masked wrists, no Opponent pose, NaN gaps), and a classifier can't recover them. A per-frame model could in principle, since it isn't tied to a clean approach-and-return shape, but it needs step B's data. Our measured value is 0.53.

**Mirroring.**

- Swap left and right joints and flip x together, then swap the hand label. The strict score depends on the hand, so getting this wrong would corrupt the labels.
- Skeleton work uses the left/right swap with probability 0.5 ([Guo et al.](https://ar5iv.labs.arxiv.org/html/2112.03590), appendix), but doesn't test its effect alone. In that paper, the full set of extra augmentations lowered accuracy until the loss was changed too, so more augmentation isn't automatically better.
- Mirrored copies must stay in the same fold as the original, and don't count towards the label totals above.
- EventNet found viewpoint augmentation useful for new footage: F1 rose from 61.0 to 70.5 on the other-source set. Frame-rate augmentation helped only on top of that (73.8). Those tests used ball and table keypoints without player poses, and the method needed 3D reconstructions, which we don't have.

**Pretrained skeleton encoders.**

- **[MotionBERT](https://ar5iv.labs.arxiv.org/html/2210.06551):** fine-tuning beat training from scratch in one-shot recognition, but only after also training on 100 labelled action classes. The authors list its focus on single-person sequences as a limitation. It expects the Human3.6M joint layout, so COCO-17 joints must be converted by interpolation. That sits badly with our rule that masked joints are never filled in.
- **[PoseConv3D](https://ar5iv.labs.arxiv.org/html/2104.13586):** Kinetics pretraining raised HMDB51 accuracy from 58.6 to 69.3. It also copes well with missing joints (0.9 points lost when one limb joint is dropped in every frame, against 14.3 for a graph network). It classifies trimmed clips, and costs 15.9 GFLOPs in its main version, though a 0.6 GFLOP version exists.
- Neither has been shown on punch detection from a few hundred labels. Revisit PoseConv3D first if step B is reached and a TCN disappoints.

**Public boxing data.** See [sparring-datasets.md](sparring-datasets.md) for the full survey. Rechecked or new here:

- **BoxingWeb** (BoxMind): the best match on paper, with hand and timing labels. GitHub still reports no licence ([API](https://api.github.com/repos/gouba2333/BoxingWeb)), ages aren't stated, and the README offers no trained punch detector. **Writing to the authors about a licence and athletes' ages is the cheapest route to step B.**
- **BoxingVI:** still no licence ([API](https://api.github.com/repos/Bikudebug/BoxingVI)), and ages aren't stated.
- **Manoharan et al. IMU data:** CC BY 4.0 ([Zenodo](https://zenodo.org/records/14965635)), and the paper says all participants were adults. It is wrist-sensor data with no pose or video, so it can't train our detector.

### 5. Libraries: licence and CPU

| Library | Licence | CPU fit | Use |
|---|---|---|---|
| NumPy / SciPy (already installed) | Not rechecked | Yes | Enough for a regularised logistic regression with no new dependency |
| scikit-learn | [BSD-3-Clause](https://api.github.com/repos/scikit-learn/scikit-learn/license) | Yes | **Recommended at step A.** Grouped splits, logistic regression, boosted trees |
| PyTorch | [BSD-style](https://raw.githubusercontent.com/pytorch/pytorch/main/LICENSE) | A small TCN should train on CPU (inference, not timed) | Only at step B. Could be training-only, with the model exported to the ONNX Runtime the repo already uses |
| MotionBERT | [Apache-2.0](https://api.github.com/repos/Walter0807/MotionBERT/license) (code) | Not checked | Not recommended now |
| PYSKL (PoseConv3D) | [Apache-2.0](https://api.github.com/repos/kennymckormick/pyskl/license) (code) | Not checked | Not recommended now |

None is AGPL. On NaNs, scikit-learn's `HistGradientBoostingClassifier` accepts them directly, which suits our masked joints. The docs also say the older `GradientBoostingClassifier` may be better for small samples ([docs](https://scikit-learn.org/stable/modules/ensemble.html)). For logistic regression, add a "was masked" feature instead of guessing a joint position.

## Suggested next steps

1. **Fix the readings first:** decide the Identity-uncertain rule, then measure loose-candidate recall again.
2. **If it reaches about 0.80,** try logistic regression on the candidates with the two-fold, by-recording split. Report both directions and keep `punch_rule = "approach"` whatever the result.
3. **Collect recordings, not just labels:** new adult boxers, new camera or gym each time, ideally ≥50 fps as the Capture protocol asks. A few minutes each from several sessions is worth more than one long clip (inference from sections 2 and 3).
4. **Reserve the test recordings now,** before anyone tunes on them.
5. **Write to the BoxMind authors** about licence and ages.

## What could not be verified

- **A minimum dataset size.** No source gives one for this task. The threshold table is judgement.
- **BoxMind's details:** whether boxers or bouts overlap between training and test, the number of boxers, and any score on its own sparring set. The paper gives none. I read the 0.5 IoU as the matching criterion; the sentence follows one about removing duplicate detections, so it could refer to that.
- **Stefański et al.:** the abstract says 95% balanced accuracy, but its results table gives 0.95 as plain accuracy and 0.83 as balanced accuracy. I used the table.
- **BoxingVI:** says 18 athletes but numbers its subjects S1-S20.
- **Manoharan et al.:** the punch counts in different sections are hard to reconcile (320 punches, against 120 + 50 per category), and how the "unknown boxers" were separated isn't fully clear.
- **Abstract or summary only:** BoxerSense, Matey-Sanz et al., Bengio & Grandvalet. The numbers behind the subject curve in Matey-Sanz were not seen.
- **Pretrained weights:** the licences above cover code. Whether the datasets behind the weights restrict their use was not checked. Check before using any.
- **CPU timings and the effect of mirroring on our data:** not measured.
- **Search coverage:** not exhaustive. Paywalled papers were not opened, and an unpublished or paywalled boxer-independent sparring result could exist.
