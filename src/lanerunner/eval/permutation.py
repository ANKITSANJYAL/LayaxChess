"""Option-order check (plan risk 5): does the model's choice depend on the order of the options?

`python -m lanerunner.eval.permutation --config configs/eval/perm_r2.yaml`
For a fixed sample of test rows, ask the same question with the `criteria` dict in several
orders and compare the answers by action NAME. An order-blind model gives identical answers.
Writes runs/<id>/{config.yaml,log.txt,metrics.json,git_hash}.
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Any

import numpy as np

from lanerunner.eval.metrics import predictions
from lanerunner.game.rules import ACTION_NAMES, REPO_ROOT
from lanerunner.obs.encode import QUESTION_ID
from lanerunner.runlog import Run, load_yaml


def permuted_question(q: dict[str, Any], order: list[str]) -> dict[str, Any]:
    """Copy of the question with its criteria (= options) in `order`."""
    inner = dict(q[QUESTION_ID])
    inner["criteria"] = {k: inner["criteria"][k] for k in order}
    return {QUESTION_ID: inner}


def orders(n_random: int, rng: np.random.Generator) -> list[list[str]]:
    """Identity first, then reversed, then `n_random` distinct shuffles (never the identity)."""
    base = list(ACTION_NAMES)
    out = [base, base[::-1]]
    while len(out) < 2 + n_random:
        o = list(rng.permutation(base))
        if o not in out:
            out.append(o)
    return out


def compare(
    p_ref: np.ndarray, p_alt: np.ndarray, gold: np.ndarray, tie_seed: int
) -> dict[str, float]:
    """p_*, gold are (N, 5) in ACTION_NAMES order. Picks use the harness tie-break.

    A flip (picks differ) is "benign" if both picks are gold-optimal, else "harmful"."""
    a, b = predictions(p_ref, tie_seed), predictions(p_alt, tie_seed)
    best = gold == gold.max(1, keepdims=True)
    rows = np.arange(len(gold))
    flip = a != b
    both_opt = best[rows, a] & best[rows, b]
    tv = 0.5 * np.abs(p_ref - p_alt).sum(1)
    return {
        "argmax_agree": float(np.mean(~flip)),
        "flip_benign": float(np.mean(flip & both_opt)),
        "flip_harmful": float(np.mean(flip & ~both_opt)),
        "tv_mean": float(np.mean(tv)),
        "tv_max": float(np.max(tv)),
    }


def opt_rate(p: np.ndarray, gold: np.ndarray, tie_seed: int) -> float:
    """Share of rows whose pick (harness tie-break) is gold-optimal (gold prob == row max)."""
    best = gold == gold.max(1, keepdims=True)
    return float(np.mean(best[np.arange(len(p)), predictions(p, tie_seed)]))


def _probs(agent: Any, states: list, q: dict, batch_size: int) -> np.ndarray:
    res = agent.predict_batch(states, q, batch_size=batch_size)
    rows = []
    for r in res:
        pr = r["answers"][QUESTION_ID]["probabilities"]
        p = np.array([pr[k] for k in ACTION_NAMES], dtype=float)
        rows.append(p / p.sum())
    return np.stack(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    conf = load_yaml(ap.parse_args().config)
    random.seed(conf["seed"])
    np.random.seed(conf["seed"])
    rng = np.random.default_rng(conf["seed"])
    run = Run(conf["name"], conf)

    lines = (REPO_ROOT / conf["data_file"]).read_text().splitlines()
    idx = rng.choice(len(lines), size=min(conf["n_rows"], len(lines)), replace=False)
    recs = [json.loads(lines[i]) for i in sorted(idx)]
    states = [r["state"] for r in recs]
    q0 = recs[0]["questions"]
    gold = np.array(
        [[r["gold"][QUESTION_ID]["probabilities"][k] for k in ACTION_NAMES] for r in recs]
    )

    import laya  # heavyweight; only here

    agent = laya.Agent(conf["model"], device=conf.get("device"), vegaml=False)
    ords = orders(conf["n_random_orders"], rng)
    probs = [_probs(agent, states, permuted_question(q0, o), conf["batch_size"]) for o in ords]
    per_order = []
    for o, p in zip(ords, probs, strict=True):
        ts = conf["tie_seed"]
        row = {"order": o, "opt_rate": opt_rate(p, gold, ts), **compare(probs[0], p, gold, ts)}
        per_order.append(row)
        run.log(json.dumps(row), echo=True)
    alt = per_order[1:]
    metrics = {
        "n_rows": len(recs),
        "per_order": per_order,
        "min_argmax_agree": min(r["argmax_agree"] for r in alt),
        "max_flip_harmful": max(r["flip_harmful"] for r in alt),
        "mean_tv": float(np.mean([r["tv_mean"] for r in alt])),
        "opt_rate_range": [
            min(r["opt_rate"] for r in per_order),
            max(r["opt_rate"] for r in per_order),
        ],
    }
    run.save_metrics(metrics)
    run.log(
        f"summary {json.dumps({k: v for k, v in metrics.items() if k != 'per_order'})}", echo=True
    )
    run.close()


if __name__ == "__main__":
    main()
