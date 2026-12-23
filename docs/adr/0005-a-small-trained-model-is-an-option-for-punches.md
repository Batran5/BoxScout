---
status: accepted
---

# A small trained model can find the Punches, but the rule stays the default

v0 was planned with no training of our own. The approach rule needs an unbroken glove track, and only about 60% of the usable labels have most of one, so tuning it further couldn't reach the M4 target. A small model that reads a window of both boxers' movement and tolerates gaps is clearly better on held-out boxers (F1 0.66 against 0.52). It is available as `--punch-rule model`. The approach rule stays the default until a clip that neither was built on shows the model works on new footage.

## Considered options

- **Keep only the rule**: simple and explainable, but stuck at about half of the usable Punches.
- **Model alone, without the rule**: worse on an unseen clip. The rule's Punches add a fixed bonus to the model's score instead.
- **Model as the default now**: not yet. On the one test with an unseen clip (49 labels) its gain could still be chance.
- **A larger network or a pretrained one**: not with 284 usable labels from 4 boxers ([research](../research/trained-punch-model.md)).

## Consequences

- It is numpy only: no new dependency, and training takes a few minutes on a CPU.
- A model has no meaningful score on boxers it was trained on. `src.evaluate --rule model` therefore asks which boxers to train on and reports the others. It also hides the tested part of each clip from training, because the two boxers of a clip share the same moments.
- Running it on a clip it was trained on adds a warning to the results.
- Masked joints stay unknown to the model. Nothing is filled in.
- A Punch only the model saw has `by = "model"`, no Approach, and a typical start and end instead of measured ones. Its Habit windows are less exact.
- Trained models are saved in `data/models/`, which is never committed. Train only on footage of adults.
