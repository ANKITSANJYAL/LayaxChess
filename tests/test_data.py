import copy
import hashlib
import random
from collections import Counter

import pytest

from lanerunner.data.build import game_for, seed_ranges
from lanerunner.data.items import build_row
from lanerunner.data.rollout import rollout_level
from lanerunner.game.levels import generate_level
from lanerunner.game.rules import ACTION_NAMES, REPO_ROOT, Cell, GameConfig
from lanerunner.obs.encode import QUESTION_ID
from lanerunner.runlog import load_yaml

CONF = load_yaml(REPO_ROOT / "configs/data/stage2.yaml")


def test_default_levels_are_unchanged_by_stage2_knobs(cfg):
    """Pins the default game: Stage 1 numbers stay valid after the generator gained new knobs."""
    rows = repr([generate_level(s, cfg).rows for s in range(8)])
    assert hashlib.sha1(rows.encode()).hexdigest() == "d82973cc6133e80bee781b899125a8e3b6b1902b"


def test_generator_stats_do_not_change_the_level(cfg):
    stats: dict[str, int] = {}
    assert generate_level(3, cfg, stats) == generate_level(3, cfg)
    assert stats["attempts"] > 0 and 0 <= stats["fallbacks"] <= stats["attempts"]


def test_unknown_game_override_raises():
    with pytest.raises(ValueError):
        GameConfig.from_yaml(overrides={"no_such_key": 1})


def test_split_seed_ranges_are_disjoint():
    ranges = seed_ranges(CONF)
    assert set(CONF["splits"]) <= set(ranges)
    bad = copy.deepcopy(CONF)
    bad["splits"]["val"]["seed_start"] = CONF["splits"]["train"]["seed_start"] + 1
    with pytest.raises(ValueError):
        seed_ranges(bad)


def _has_held_out(level) -> bool:
    return any(Cell.LOW in r and Cell.TRAIN in r for r in level.rows)


def test_held_out_combo_never_in_distribution_but_present_in_ood():
    _, ind = game_for(CONF, "train")
    _, ood = game_for(CONF, "ood")
    assert not any(_has_held_out(generate_level(s, ind)) for s in range(25))
    assert sum(_has_held_out(generate_level(300_000 + s, ood)) for s in range(5)) >= 4


def _record(probs):
    return {"id": "r", "window": {"rows": ["..."] * 10, "lane": 1, "mode": "run", "timer": 0,
                                  "n_lanes": 3, "tick_rate": 4.0}, "probs": probs}  # fmt: skip


def test_option_shuffle_moves_gold_with_the_option(cfg):
    probs = [0.0, 0.5, 0.0, 0.5, 0.0]  # right and duck
    rng = random.Random(0)
    orders = Counter()
    for _ in range(200):
        row = build_row(_record(probs), "r2", cfg, rng)
        crit = row["questions"][QUESTION_ID]["criteria"]
        gold = row["gold"][QUESTION_ID]["probabilities"]
        assert list(crit) == list(gold)
        assert all(gold[k] == probs[ACTION_NAMES.index(k)] for k in gold)
        orders[tuple(crit)] += 1
    assert len(orders) > 20  # many different slot orders
    first = Counter(o[0] for o in orders.elements())
    assert min(first.values()) > 20  # every option often takes slot 0
    canon = build_row(_record(probs), "r2", cfg)["questions"][QUESTION_ID]["criteria"]
    assert list(canon) == list(ACTION_NAMES)


def test_rollout_is_deterministic_and_labels_are_consistent():
    _, ind = game_for(CONF, "train")
    a, sa = rollout_level(5, ind, CONF["epsilon"], 1.0, 0, "train")
    b, sb = rollout_level(5, ind, CONF["epsilon"], 1.0, 0, "train")
    assert a == b and sa == sb
    assert len(a) == ind.level_rows and sa["deaths"] > 0  # every state kept; deaths respawned
    # flags sit on the state after the move/death: one respawned state per death (a death on the
    # last row ends the level without one), and the random share tracks epsilon
    assert sa["deaths"] - sum(r["respawned"] for r in a) in (0, 1)
    assert not a[0]["respawned"] and not a[0]["after_random"]
    assert abs(sum(r["after_random"] for r in a) / len(a) - CONF["epsilon"]) < 0.08
    for prev, r in zip(a, a[1:], strict=False):
        assert r["tick"] == prev["tick"] + 1  # respawn keeps the death row
    for r in a:
        assert abs(sum(r["probs"]) - 1) < 1e-9 and len(r["window"]["rows"]) == ind.view
        nonfatal = [not f for f in r["fatal"]]
        if r["tier"] == "all_fatal":
            assert not any(r["fatal"])
        else:  # the label never puts mass on a fatal action
            assert all(nonfatal[ACTION_NAMES.index(k)] for k in r["best"])
            n_ok = sum(nonfatal)
            assert (r["tier"] == "single_safe") == (n_ok == 1)
            assert (r["tier"] == "safe") == (n_ok == len(nonfatal))
        if r["respawned"]:  # a respawn pose can always finish the level
            assert r["tier"] != "all_fatal"
