"""Epsilon-random planner play on one level -> labelled states.

Each tick: with prob. epsilon take a uniformly random action, else a planner-best action (seeded
tie-break). Random moves put the runner into recovery and doomed states that a perfect player never
visits. A death would end the level early (most states would then come from the slow start), so the
runner *respawns* on the death row in a pose that the full-level oracle proves can still finish.
Every visited state is labelled by the H-step planner (only rows the model can see); a
`keep_prob` sample is stored, so the data spreads over many levels instead of a few long ones.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from lanerunner.game.engine import RunnerState, all_poses, collides, initial_state, is_done, step
from lanerunner.game.levels import Level, generate_level
from lanerunner.game.rules import ACTION_NAMES, ACTIONS, Cell, GameConfig, Mode
from lanerunner.obs.window import observe
from lanerunner.planner.search import FullLevelPolicy, Plan, plan

TIERS = ("safe", "danger", "single_safe", "all_fatal")


def tier(p: Plan) -> str:
    """safe: no action is fatal. danger: >= 2 non-fatal actions and >= 1 fatal one.
    single_safe: exactly one non-fatal action. all_fatal: no action survives H (doomed)."""
    if max(v[0] for v in p.values) < p.horizon:
        return "all_fatal"
    n_ok = sum(not f for f in p.fatal)
    return "safe" if n_ok == len(p.fatal) else ("single_safe" if n_ok == 1 else "danger")


def respawn(level: Level, oracle: FullLevelPolicy, dead: RunnerState, rng, cfg) -> RunnerState:
    """A pose on the death row that can survive to the end of the level (the oracle's value table
    proves it; the generator guarantees one exists). Row t itself is already resolved, so its cell
    does not constrain the pose; we only prefer a running pose on a free cell (looks natural)."""
    t = dead.tick
    ok = [p for p in all_poses(cfg) if oracle.tables[t][p][0] == level.length - t]
    nice = [p for p in ok if p[1] == Mode.RUN and not collides(level.cell(t, p[0]), Mode.RUN)]
    lane, mode, timer = rng.choice(nice or ok)
    return RunnerState(tick=t, lane=lane, mode=mode, timer=timer, coins=dead.coins)


def held_out_rows(level: Level) -> int:
    """Rows with a low barrier and a train side by side (the OOD-only combination)."""
    return sum(Cell.LOW in r and Cell.TRAIN in r for r in level.rows)


def state_record(
    level: Level,
    s: RunnerState,
    p: Plan,
    cfg: GameConfig,
    split: str,
    seed: int,
    tr: str,
    after_random: bool,
    respawned: bool,
) -> dict[str, Any]:
    """One stored state: the visible window (model input) + the H-step planner's label."""
    return {
        "id": f"{split}-{seed}-{s.tick}",
        "split": split,
        "seed": seed,
        "tick": s.tick,
        "window": observe(level, s, cfg).to_dict(),
        "probs": list(p.probs),
        "fatal": list(p.fatal),
        "values": [list(v) for v in p.values],
        "best": [ACTION_NAMES[a] for a in p.best],
        "tier": tr,
        "after_random": after_random,
        "respawned": respawned,
    }


def rollout_level(
    seed: int, cfg: GameConfig, epsilon: float, keep_prob: float, policy_seed: int, split: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gstats: dict[str, int] = {}
    level = generate_level(seed, cfg, gstats)
    oracle = FullLevelPolicy(level, cfg)
    rng = random.Random(f"{policy_seed}/{seed}")
    visited: Counter = Counter()
    records: list[dict[str, Any]] = []
    s, after_random, respawned, deaths = initial_state(cfg), False, False, 0
    while not is_done(level, s):
        p = plan(level, s, cfg)
        o = oracle.decide(level, s)
        h_best = set(p.best)
        o_best = {a for a, q in enumerate(o.probs) if q > 0}
        o_ok = {a for a in range(len(ACTIONS)) if not o.fatal[a]}
        tr = tier(p)
        visited[tr] += 1
        visited["label_gap"] += h_best != o_best
        visited["survival_gap"] += not h_best <= o_ok
        visited["after_random"] += after_random
        if rng.random() < keep_prob:
            records.append(state_record(level, s, p, cfg, split, seed, tr, after_random, respawned))
        after_random = rng.random() < epsilon
        a = rng.choice(ACTIONS) if after_random else rng.choice(p.best)
        nxt = step(level, s, a, cfg)
        respawned = not nxt.alive
        if respawned:
            deaths += 1
            nxt = respawn(level, oracle, nxt, rng, cfg)
        s = nxt
    stats = {
        "seed": seed,
        "visited": dict(visited),
        "n_visited": sum(visited[t] for t in TIERS),
        "deaths": deaths,
        "rows": level.length,
        "held_out_rows": held_out_rows(level),
        **{f"gen_{k}": v for k, v in gstats.items()},
    }
    return records, stats
