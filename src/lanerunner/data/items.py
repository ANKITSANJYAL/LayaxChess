"""Stored record -> laya training row `{id, state, questions, gold}` (laya train.py reads only
state/questions/gold, via .get, so `id` is ignored there).

Option shuffling: laya's slot positions carry a logit bias (docs/00_plan.md finding 5) and our own
training loop does not get laya's `shuffle_options`. We shuffle the criteria order per row. Gold
is keyed by option name, so its probability mass moves with the option automatically.
"""

from __future__ import annotations

import random
from typing import Any

from lanerunner.game.rules import ACTION_NAMES, GameConfig
from lanerunner.obs.encode import QUESTION_ID, REPRESENTATIONS, question
from lanerunner.obs.window import Window


def build_row(
    record: dict[str, Any], rep: str, cfg: GameConfig, rng: random.Random | None = None
) -> dict[str, Any]:
    """`rng` given -> options in a random order; None -> canonical ACTIONS order (inference)."""
    q = question(cfg)
    crit = q[QUESTION_ID]["criteria"]
    keys = list(crit)
    if rng is not None:
        rng.shuffle(keys)
    q[QUESTION_ID]["criteria"] = {k: crit[k] for k in keys}
    probs = dict(zip(ACTION_NAMES, record["probs"], strict=True))
    return {
        "id": record["id"],
        "state": REPRESENTATIONS[rep](Window.from_dict(record["window"])),
        "questions": q,
        "gold": {QUESTION_ID: {"probabilities": {k: probs[k] for k in keys}}},
    }
