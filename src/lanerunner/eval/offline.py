"""Offline eval: a policy's probabilities on stored, planner-labelled states of one split.

Views: `all` (unweighted, the headline), `weighted` (train-time danger upweighting applied as a
weight, so it matches what training optimises), each tier separately, and `unseen` (windows that
never occur in train).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from lanerunner.data.rollout import TIERS
from lanerunner.eval.metrics import offline_metrics
from lanerunner.obs.window import Window


def load_records(data_dir: Path, split: str, limit: int | None = None) -> list[dict]:
    out = []
    with (data_dir / f"{split}.records.jsonl").open() as f:
        for line in f:
            out.append(json.loads(line))
            if limit is not None and len(out) >= limit:
                break
    return out


def tier_weights(tiers: list[str], oversample: dict[str, int], cap: int) -> np.ndarray:
    return np.array([min(cap, oversample.get(t, 1)) for t in tiers], dtype=float)


def evaluate_offline(policy, records: list[dict], conf: dict[str, Any], data_conf: dict) -> dict:
    windows = [Window.from_dict(r["window"]) for r in records]
    p = np.asarray(policy.probs_batch(windows), dtype=float)
    gold = np.array([r["probs"] for r in records], dtype=float)
    fatal = np.array([r["fatal"] for r in records], dtype=bool)
    tiers = [r["tier"] for r in records]
    w = tier_weights(tiers, data_conf["oversample"], data_conf["oversample_cap"])
    kw = {
        "n_bins": conf["ece_bins"],
        "thresholds": conf["thresholds"],
        "prob_floor": conf["prob_floor"],
        "seed": conf["tie_seed"],
    }

    def run(mask: np.ndarray, weights: np.ndarray | None) -> dict:
        ww = None if weights is None else weights[mask]
        return offline_metrics(p[mask], gold[mask], fatal[mask], ww, **kw)

    every = np.ones(len(records), dtype=bool)
    tarr = np.array(tiers)
    out = {"all": run(every, None), "weighted": run(every, w)}
    out["unseen"] = run(~np.array([r["seen_in_train"] for r in records]), None)
    out["tiers"] = {t: run(tarr == t, None) for t in TIERS}
    for t in TIERS:  # reliability bins only for the headline views; keep metrics.json small
        out["tiers"][t].pop("reliability", None)
    out["unseen"].pop("reliability", None)
    out["weighted"].pop("reliability", None)
    return out
