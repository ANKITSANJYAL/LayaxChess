"""Offline metrics on (predicted probs, planner soft label) pairs. Pure numpy; every metric takes
optional per-state weights (the train-time danger upweighting, for the "weighted" view).

Definitions (plain-language versions in docs/03_metrics.md):
- pred      = argmax of p; exact ties broken by a seeded RNG (so a uniform policy picks at random)
- opt       = gold[pred] > 0                      (the chosen move is one of the planner's best)
- fatal     = fatal[pred]                         (dies within H although some move survives H)
- acc       = gold[pred]                          (P(match) vs planner's random tie-broken move)
- nll       = -sum_a gold_a * log p_a             (soft cross-entropy, the training loss; floored p)
- brier     = sum_a (p_a - gold_a)^2              (multi-class, 0 = perfect, 2 = worst)
- conf      = max_a p_a;  ECE = sum_b w_b |mean(opt) - mean(conf)| over equal-width bins
- ece_acc   = the same with correct = gold[pred]; 0 for p = gold even with tied labels
              (ECE with opt penalises a perfect soft-label model on ties: 0.5 conf, opt 1)
- selective@t: coverage = share with conf >= t; opt / fatal rate inside that share
"""

from __future__ import annotations

import numpy as np


def predictions(p: np.ndarray, seed: int) -> np.ndarray:
    """Argmax with seeded uniform tie-breaking among exact maxima."""
    rng = np.random.default_rng(seed)
    is_max = p == p.max(axis=1, keepdims=True)
    noise = rng.random(p.shape)
    return np.where(is_max, noise, -1.0).argmax(axis=1)


def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    return float((x * w).sum() / w.sum()) if w.sum() > 0 else float("nan")


def reliability(conf: np.ndarray, correct: np.ndarray, w: np.ndarray, n_bins: int) -> list[dict]:
    """Per-bin (lo, hi, weight share, mean conf, mean correct); empty bins are kept with n=0."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        out.append(
            {
                "lo": float(edges[b]),
                "hi": float(edges[b + 1]),
                "n": int(m.sum()),
                "share": float(w[m].sum() / w.sum()),
                "conf": _wmean(conf[m], w[m]) if m.any() else None,
                "acc": _wmean(correct[m], w[m]) if m.any() else None,
            }
        )
    return out


def ece(bins: list[dict]) -> float:
    return float(sum(b["share"] * abs(b["acc"] - b["conf"]) for b in bins if b["n"]))


def offline_metrics(
    p: np.ndarray,
    gold: np.ndarray,
    fatal: np.ndarray,
    w: np.ndarray | None,
    *,
    n_bins: int,
    thresholds: list[float],
    prob_floor: float,
    seed: int,
) -> dict:
    n = len(p)
    if n == 0:
        return {"n": 0}
    w = np.ones(n) if w is None else np.asarray(w, dtype=float)
    pred = predictions(p, seed)
    rows = np.arange(n)
    opt = (gold[rows, pred] > 0).astype(float)
    fat = fatal[rows, pred].astype(float)
    conf = p.max(axis=1)
    nll = -(gold * np.log(np.maximum(p, prob_floor))).sum(axis=1)
    brier = ((p - gold) ** 2).sum(axis=1)
    bins = reliability(conf, opt, w, n_bins)
    bins_acc = reliability(conf, gold[rows, pred], w, n_bins)
    sel = {}
    for t in thresholds:
        m = conf >= t
        sel[f"{t:g}"] = {
            "coverage": _wmean(m.astype(float), w),
            "opt": _wmean(opt[m], w[m]) if m.any() else None,
            "fatal": _wmean(fat[m], w[m]) if m.any() else None,
        }
    return {
        "n": n,
        "opt": _wmean(opt, w),
        "fatal": _wmean(fat, w),
        "acc": _wmean(gold[rows, pred], w),
        "nll": _wmean(nll, w),
        "brier": _wmean(brier, w),
        "ece": ece(bins),
        "ece_acc": ece(bins_acc),
        "mean_conf": _wmean(conf, w),
        "selective": sel,
        "reliability": bins,
        "reliability_acc": bins_acc,  # same bins, "correct" = gold prob. of the prediction
    }
