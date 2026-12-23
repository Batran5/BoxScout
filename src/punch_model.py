"""Trained Punch model: scores every frame of each hand from a window of both boxers' movement (ADR 0005).

    python -m src.punch_model data/clips/a.mp4 data/clips/b.mp4     # train on every labelled boxer and save
    python -m src.evaluate <clips...> --rule model --tune A,B       # honest score: train on A and B, report the rest
    python -m src.run <clip> ... --punch-rule model                 # use it

Only train on footage of adults (CLAUDE.md). The model is saved in data/, which is never committed.

The approach rule needs an unbroken glove track; this doesn't. A joint nobody can see stays unknown: its
inputs are neutral and a "share missing" input says so. Nothing is filled in. A Punch the rule also finds
gets RULE_BONUS added to its score, since the rule carries over better to new footage.

It is a small averaged neural network (one hidden layer, numpy only). Positions are in Body scales, x towards
the Opponent, so left and right hands and both sides of the ring share one model. Training varies size, speed
and missing joints. Don't trust its score on boxers it was trained on, or on moments of footage it has seen:
held_out() hides both.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HANDS = ("left", "right")
VERSION = 1  # raise it when the inputs change: a model trained before that is refused
OFFSETS_S = np.arange(-12, 13, 2) / 30  # the window: 0.4 s either side
HIDDEN, NETS, EPOCHS, BATCH, RATE, DECAY = 24, 6, 18, 256, 0.003, 0.02
NEGATIVES = 8  # frames without a Punch, per frame with one
RULE_BONUS = 0.5
CUTOFFS = np.arange(0.2, 1.5, 0.03)
SAME_HAND_S, OTHER_HAND_S = 0.2, 4 / 30  # two Punches can't peak closer than this
RULE_NEAR_S = 0.1  # a rule Punch this close is the same Punch
OUT_S, BACK_S = 0.2, 4 / 30  # start and end when only the model saw it: the median of the rule's Punches
FOLDS, GUARD_S = 3, 2.0  # held-out parts of each clip, and a margin around them

OWN = ("nose", "left_wrist", "right_wrist", "left_elbow", "right_elbow", "left_shoulder", "right_shoulder",
       "left_hip", "right_hip")
OPP = ("nose", "left_wrist", "right_wrist", "left_shoulder", "right_shoulder", "left_hip", "right_hip")


@dataclass
class Windows:
    """One hand, one row per frame."""
    x: np.ndarray  # (frames, channels, offsets), NaN = unknown
    rule: np.ndarray  # a rule Punch peaks here (within a frame)
    hard: np.ndarray  # ... or close by
    usable: np.ndarray  # enough of the window is visible to say anything


@dataclass
class Example:
    """One labelled boxer in one clip."""
    clip: str
    boxer: str
    fps: float
    windows: dict[str, Windows]
    labels: list[tuple[int, str]]  # scored
    other_labels: list[tuple[int, str]] = field(default_factory=list)  # on frames that aren't scored


def _joints(features: list[dict], ident: str) -> dict[str, dict[str, np.ndarray]]:
    n = len(features)
    out = {"own": {j: np.full((n, 2), np.nan) for j in OWN}, "opp": {j: np.full((n, 2), np.nan) for j in OPP}}
    for f, row in enumerate(features):
        r = row.get(ident)
        if r is None or row["uncertain"] or not r.get("reliable", True):
            continue
        if "joints" not in r:
            raise ValueError("these features were made before the Punch model existed: "
                             "re-run src.run on the clip with --punch-rule model")
        for who, joints in (r["joints"] or {}).items():
            for j, p in joints.items():
                if p is not None:
                    out[who][j][f] = p
    return out


def _channels(a: dict, b: dict, opp: dict, own_j: dict, opp_j: dict, hand: str) -> tuple[list, list[bool]]:
    """(series per channel, is it a length?). a = this hand, b = the other hand, opp = the Opponent's hands."""
    other = "right" if hand == "left" else "left"
    elbow, shoulder = own_j[f"{hand}_elbow"], own_j[f"{hand}_shoulder"]
    torso = sum(opp_j[j] for j in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")) / 4
    to_target = lambda p: np.fmin(np.linalg.norm(p - opp_j["nose"], axis=1),  # noqa: E731
                                  np.linalg.norm(p - torso, axis=1))
    lengths = [a["target_d"], a["ext"], a["lead"], a["guard_h"], a["dx"] * a["facing"],
               b["target_d"], b["ext"], b["guard_h"],
               np.fmin(opp["left"]["target_d"], opp["right"]["target_d"]),
               np.fmax(opp["left"]["ext"], opp["right"]["ext"]),
               to_target(elbow), to_target(shoulder), *(elbow - shoulder).T, np.linalg.norm(elbow - shoulder, axis=1)]
    for p in (own_j[f"{hand}_wrist"], own_j[f"{other}_wrist"], own_j[f"{other}_elbow"], own_j["nose"],
              own_j[f"{hand}_hip"], own_j[f"{other}_hip"], opp_j["nose"], opp_j[f"{hand}_wrist"], opp_j[f"{other}_wrist"],
              opp_j[f"{hand}_shoulder"], opp_j[f"{other}_shoulder"]):  # relative to `hand`, so mirroring changes nothing
        lengths += [*p.T]
    angles = [a["elbow_deg"] / 90, a["tilt"] / 30]
    return lengths + angles, [True] * len(lengths) + [False] * len(angles)


IS_LENGTH = np.array([True] * 37 + [False] * 2)


def windows(features: list[dict], series: dict[str, dict[str, dict]], ident: str, rule: dict[str, list[dict]],
            fps: float) -> dict[str, Windows]:
    """series = {boxer: {hand: hand_series}} for both boxers; rule = this boxer's rule Punches per hand."""
    opponent = "opponent" if ident == "subject" else "subject"
    j = _joints(features, ident)
    n, steps = len(features), np.rint(OFFSETS_S * fps).astype(int)
    pad = int(steps.max())
    frame = max(1, round(fps / 30))
    out = {}
    for hand in HANDS:
        a, b = series[ident][hand], series[ident]["right" if hand == "left" else "left"]
        chans, is_length = _channels(a, b, series[opponent], j["own"], j["opp"], hand)
        assert is_length == IS_LENGTH.tolist()
        padded = np.pad(np.stack(chans), ((0, 0), (pad, pad)), constant_values=np.nan)
        x = np.stack([padded[:, pad + s:pad + s + n] for s in steps], axis=2).transpose(1, 0, 2)
        x = np.clip(x, -3, 3).astype(np.float32)
        seen = (~np.isnan(x)).sum(2)
        usable = ((seen[:, 0] > 0) | (seen[:, 2] >= 5) | (seen[:, 10] >= 5)) & ~np.isnan(a["tilt"])
        near, hard = np.zeros(n, bool), np.zeros(n, bool)
        for p in rule[hand]:
            near[max(p["peak"] - frame, 0):p["peak"] + frame + 1] = True
            hard[max(p["peak"] - 4 * frame, 0):p["peak"] + 4 * frame + 1] = True
        out[hand] = Windows(x, near, hard, usable)
    return out


def _inputs(x: np.ndarray, missing: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    z = (x.reshape(len(x), -1) - mean) / std
    return np.hstack([np.where(np.isnan(z), 0, z), 2 * missing]).astype(np.float32)


def _sigmoid(v: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(v, -60, 60)))


def _varied(x: np.ndarray, rng) -> np.ndarray:
    """Another size, another speed, a little noise, and some joints missing."""
    n, c, w = x.shape
    x = x.copy()
    x[:, IS_LENGTH] *= rng.uniform(0.8, 1.25, (n, 1, 1)).astype(np.float32)
    mid = w // 2
    src = np.clip(np.rint(mid + (np.arange(w) - mid) * rng.uniform(0.8, 1.25, (n, 1))), 0, w - 1).astype(int)
    x = np.take_along_axis(x, np.repeat(src[:, None], c, 1), 2)
    x += rng.normal(0, 0.04, x.shape).astype(np.float32)
    x[rng.random((n, c)) < 0.12] = np.nan
    return x


def _fit(x: np.ndarray, y: np.ndarray, mean: np.ndarray, std: np.ndarray, rng) -> list[np.ndarray]:
    missing = np.isnan(x).mean(2)
    d = x.shape[1] * x.shape[2] + x.shape[1]
    params = [rng.normal(0, 1 / np.sqrt(d), (d, HIDDEN)), np.zeros(HIDDEN), rng.normal(0, 0.1, HIDDEN), np.array(-1.0)]
    params = [p.astype(np.float32) for p in params]
    m, v, t = [0 * p for p in params], [0 * p for p in params], 0
    for _ in range(EPOCHS):
        for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // BATCH)):
            z = _inputs(_varied(x[idx], rng), missing[idx], mean, std)
            z = z * (rng.random(z.shape) > 0.2) / np.float32(0.8)
            h = z @ params[0] + params[1]
            a = np.maximum(h, 0)
            err = _sigmoid(a @ params[2] + params[3]) - y[idx]
            g = (err * np.where(y[idx] > 0, 2, 1) / len(idx)).astype(np.float32)
            back = np.outer(g, params[2]) * (h > 0)
            t += 1
            for i, grad in enumerate((z.T @ back, back.sum(0), a.T @ g, g.sum())):
                m[i] = 0.9 * m[i] + 0.1 * grad
                v[i] = 0.999 * v[i] + 0.001 * grad ** 2
                step = (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
                params[i] = (params[i] - RATE * (step + (DECAY * params[i] if params[i].ndim else 0))).astype(np.float32)
    return params


@dataclass
class PunchModel:
    mean: np.ndarray
    std: np.ndarray
    nets: list[list[np.ndarray]]
    cutoff: float = float("nan")
    trained_on: list[dict] = field(default_factory=list)  # [{clip, boxer, labels}]

    def scores(self, w: Windows, fps: float) -> np.ndarray:
        """Per frame: the averaged probability of a Punch by this hand, plus the bonus where the rule agrees."""
        z = _inputs(w.x, np.isnan(w.x).mean(2), self.mean, self.std)
        p = np.mean([_sigmoid(np.maximum(z @ a + b, 0) @ c + d) * w.usable for a, b, c, d in self.nets], axis=0)
        k = 2 * max(1, round(fps / 30)) + 1
        return np.convolve(p, np.ones(k) / k, "same") + RULE_BONUS * w.rule

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            np.savez(fh, version=VERSION, mean=self.mean, std=self.std, cutoff=self.cutoff, trained_on=json.dumps(self.trained_on),
                     **{f"net{i}_{j}": p for i, net in enumerate(self.nets) for j, p in enumerate(net)})

    @property
    def id(self) -> str:
        h = hashlib.sha1(np.float64(self.cutoff).tobytes())
        for a in (self.mean, self.std, *(p for net in self.nets for p in net)):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:12]


def load(path: Path) -> PunchModel:
    if not Path(path).is_file():
        raise ValueError(f"no trained Punch model at {path}: train one with python -m src.punch_model <labelled clips>")
    with np.load(path, allow_pickle=False) as d:
        if "version" not in d.files or int(d["version"]) != VERSION:
            raise ValueError(f"{path} was trained by another version of src/punch_model.py: train it again")
        n = sum(k.endswith("_0") and k.startswith("net") for k in d.files)
        return PunchModel(d["mean"], d["std"], [[d[f"net{i}_{j}"] for j in range(4)] for i in range(n)],
                          float(d["cutoff"]), json.loads(str(d["trained_on"])))


def peaks(scores: dict[str, np.ndarray], cutoff: float, fps: float) -> list[tuple[int, str]]:
    """Highest first: frames at or above the cut-off, not too close to a higher one."""
    cands = sorted(((float(s[t]), int(t), h) for h, s in scores.items() for t in np.flatnonzero(s >= cutoff)), reverse=True)
    kept: list[tuple[int, str]] = []
    for _, t, h in cands:
        if all(abs(t - u) > (SAME_HAND_S if h == g else OTHER_HAND_S) * fps + 1e-6 for u, g in kept):
            kept.append((t, h))
    return sorted(kept)


def to_punches(found: list[tuple[int, str]], scores: dict[str, np.ndarray], rule: dict[str, list[dict]],
               fps: float) -> dict[str, list[dict]]:
    """Peaks -> Punches per hand. The rule's own Punch is used when it is the same one: its start and end are measured."""
    out: dict[str, list[dict]] = {h: [] for h in HANDS}
    for t, h in found:
        score = round(float(scores[h][t]), 3)
        same = min(rule[h], key=lambda p: abs(p["peak"] - t), default=None)
        if same is not None and abs(same["peak"] - t) <= RULE_NEAR_S * fps + 1e-6:
            out[h].append({**same, "score": score})
        else:
            out[h].append({"start": max(0, t - round(OUT_S * fps)), "peak": t,
                           "end": min(len(scores[h]) - 1, t + max(1, round(BACK_S * fps))),
                           "approach": None, "target_d": None, "speed": None, "elbow_deg": None, "reach": None,
                           "by": "model", "turn": None, "score": score})
    return out


def _hidden(e: Example, part: int | None) -> np.ndarray:
    """Frames training may not see: part `part` of the clip, with a margin."""
    n = len(e.windows["left"].usable)
    out = np.zeros(n, bool)
    if part is not None:
        g = round(GUARD_S * e.fps)
        out[max(part * n // FOLDS - g, 0):(part + 1) * n // FOLDS + g] = True
    return out


def _fit_nets(examples: list[Example], part: int | None) -> PunchModel:
    rows = [(e, h, e.windows[h].usable & ~_hidden(e, part)) for e in examples for h in HANDS]
    seen = np.concatenate([e.windows[h].x[ok][::3] for e, h, ok in rows])
    seen = seen.reshape(len(seen), -1)
    known = np.maximum((~np.isnan(seen)).sum(0), 1)
    mean = (np.nansum(seen, 0) / known).astype(np.float32)
    std = (np.sqrt(np.nansum((seen - mean) ** 2, 0) / known) + 1e-3).astype(np.float32)
    nets = []
    for seed in range(NETS):
        rng = np.random.default_rng(seed)
        xs, ys = [], []
        for e, h, ok in rows:
            w = e.windows[h]
            away = np.full(len(ok), np.inf)  # frames to this hand's nearest label
            for f, hand in e.labels + e.other_labels:
                if hand == h:
                    away = np.minimum(away, np.abs(np.arange(len(ok)) - f))
            unit = e.fps / 30
            pos = np.flatnonzero(ok & (away <= 2 * unit))
            neg = np.flatnonzero(ok & (away > 7 * unit))
            hard = np.flatnonzero(ok & (away > 7 * unit) & w.hard)  # the rule's false Punches, always included
            neg = np.concatenate([rng.choice(neg, min(len(neg), NEGATIVES * max(len(pos), 40)), replace=False), hard])
            xs.append(w.x[np.concatenate([pos, neg])])
            ys += [np.ones(len(pos)), np.zeros(len(neg))]
        nets.append(_fit(np.concatenate(xs), np.concatenate(ys).astype(np.float32), mean, std, rng))
    return PunchModel(mean, std, nets)


def _by_parts(train_on: list[Example], score: list[Example]) -> list[dict[str, np.ndarray]]:
    """Scores for each example of `score`, each part of a clip by a model that never saw that part of any clip."""
    out = [{h: np.zeros(len(e.windows[h].usable)) for h in HANDS} for e in score]
    for part in range(FOLDS):
        m = _fit_nets(train_on, part)
        for e, s in zip(score, out):
            n = len(s["left"])
            sl = slice(part * n // FOLDS, (part + 1) * n // FOLDS)
            for h in HANDS:
                w = e.windows[h]
                s[h][sl] = m.scores(Windows(w.x[sl], w.rule[sl], w.hard[sl], w.usable[sl]), e.fps)
    return out


def _best_cutoff(examples: list[Example], scores: list[dict], tol_s: float) -> float:
    from src.evaluate import match

    def f1(cut):
        right = found = 0
        for e, s in zip(examples, scores):
            dets = peaks(s, cut, e.fps)
            found += len(dets)
            right += sum(dets[i][1] == e.labels[j][1] for i, j in match(dets, e.labels, tol_s * e.fps))
        return 2 * right / max(1, found + sum(len(e.labels) for e in examples))

    return float(max(CUTOFFS, key=f1))


def train(examples: list[Example], tol_s: float = 0.25) -> PunchModel:
    """Train on every example; the cut-off is chosen on parts of the clips hidden from the nets that score them."""
    if not any(e.labels for e in examples):
        raise ValueError("no labelled Punches to train on")
    cutoff = _best_cutoff(examples, _by_parts(examples, examples), tol_s)
    m = _fit_nets(examples, None)
    m.cutoff = cutoff
    m.trained_on = [{"clip": e.clip, "boxer": e.boxer, "labels": len(e.labels)} for e in examples]
    return m


def held_out(examples: list[Example], boxers: list[str], tol_s: float = 0.25) -> tuple[float, list[dict[str, np.ndarray]]]:
    """Train on `boxers` only -> (cut-off, scores for every example). Each part of a clip is scored by nets that
    never saw that part, because the boxers being tested share the ring with the ones trained on."""
    mine = [i for i, e in enumerate(examples) if e.boxer in boxers]
    if not any(examples[i].labels for i in mine):
        raise ValueError("no labelled Punches to train on")
    scores = _by_parts([examples[i] for i in mine], examples)
    return _best_cutoff([examples[i] for i in mine], [scores[i] for i in mine], tol_s), scores


def main(argv: list[str] | None = None) -> int:
    from src.config import Config
    from src.evaluate import examples, load_sequences

    ap = argparse.ArgumentParser(prog="python -m src.punch_model", description="Train the Punch model on every labelled "
                                 "boxer in these clips and save it. Adults only.")
    ap.add_argument("clips", type=Path, nargs="+")
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels"))
    ap.add_argument("--save", type=Path, default=Path(Config.model_path))
    args = ap.parse_args(argv)
    try:
        m = train(examples(load_sequences(args.clips, args.outputs, args.labels), Config()))
    except ValueError as e:
        print(f"error: {e}")
        return 2
    m.save(args.save)
    print(f"trained on {', '.join('{boxer} ({labels} Punches, {clip})'.format(**t) for t in m.trained_on)}; "
          f"cut-off {m.cutoff:.2f} -> {args.save}")
    print("its score on these boxers means nothing: use python -m src.evaluate --rule model --tune BOXER,BOXER")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
