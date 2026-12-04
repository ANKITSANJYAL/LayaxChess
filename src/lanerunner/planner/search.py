"""Exact planner: backward dynamic programming over poses, using the full (hidden) level.

Value of a pose = best (ticks survived, coins) over the remaining rows; Python tuples compare
lexicographically, so survival always dominates coins. Only the planner may read rows beyond
the view window (CLAUDE.md rule 7); model inputs are built elsewhere from the visible window.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from lanerunner.game.engine import Pose, RunnerState, after_row, all_poses, apply_action, collides
from lanerunner.game.levels import Level
from lanerunner.game.rules import ACTIONS, Action, Cell, GameConfig

Value = tuple[int, int]  # (ticks survived, coins collected)
ZERO: Value = (0, 0)


def _q(level: Level, row: int, pose: Pose, a: Action, vnext: dict[Pose, Value], cfg) -> Value:
    """Value of taking `a` in `pose` on `row`, then playing optimally (vnext = values at row+1)."""
    p = apply_action(pose, a, cfg)
    cell = level.cell(row + 1, p[0])
    if collides(cell, p[1]):
        return ZERO
    s, c = vnext[after_row(p)]
    return (s + 1, c + (cell == Cell.COIN))


def value_tables(level: Level, start: int, end: int, cfg: GameConfig) -> list[dict[Pose, Value]]:
    """tables[r - start] = optimal value of every pose on row r, looking ahead to row `end`."""
    poses = all_poses(cfg)
    v = {p: ZERO for p in poses}
    tables = [v]
    for row in range(end - 1, start - 1, -1):
        v = {p: max(_q(level, row, p, a, v, cfg) for a in ACTIONS) for p in poses}
        tables.append(v)
    tables.reverse()
    return tables


@dataclass(frozen=True)
class Plan:
    values: tuple[Value, ...]  # per action, in ACTIONS order
    best: tuple[Action, ...]  # lexicographic argmax set (ties share the label)
    probs: tuple[float, ...]  # soft label: uniform over `best`
    fatal: tuple[bool, ...]  # action dies within H although another action survives H
    horizon: int


def make_plan(values: tuple[Value, ...], horizon: int) -> Plan:
    top = max(values)
    best = tuple(a for a, v in zip(ACTIONS, values, strict=True) if v == top)
    probs = tuple((1.0 / len(best)) if a in best else 0.0 for a in ACTIONS)
    can_survive = max(v[0] for v in values) >= horizon
    fatal = tuple(can_survive and v[0] < horizon for v in values)
    return Plan(values=values, best=best, probs=probs, fatal=fatal, horizon=horizon)


def plan(level: Level, state: RunnerState, cfg: GameConfig, horizon: int | None = None) -> Plan:
    """Label for `state`: look `horizon` rows ahead (default cfg.horizon)."""
    h = cfg.horizon if horizon is None else horizon
    t = state.tick
    vnext = value_tables(level, t + 1, t + h, cfg)[0]
    values = tuple(_q(level, t, state.pose, a, vnext, cfg) for a in ACTIONS)
    return make_plan(values, h)


@dataclass(frozen=True)
class Decision:
    action: Action
    probs: tuple[float, ...] | None = None
    fatal: tuple[bool, ...] | None = None
    latency_s: float = 0.0


class PlannerPolicy:
    """Plays argmax of the H-step planner; ties broken by a seeded RNG (deterministic)."""

    def __init__(self, cfg: GameConfig, horizon: int | None = None, seed: int = 0):
        self.cfg, self.horizon, self.rng = cfg, horizon, random.Random(seed)

    def decide(self, level: Level, state: RunnerState) -> Decision:
        t0 = time.perf_counter()
        p = plan(level, state, self.cfg, self.horizon)
        action = self.rng.choice(p.best)
        return Decision(action, p.probs, p.fatal, time.perf_counter() - t0)


class FullLevelPolicy:
    """Oracle with the whole level as horizon: one backward pass, then table look-ups."""

    def __init__(self, level: Level, cfg: GameConfig):
        self.cfg, self.level = cfg, level
        self.tables = value_tables(level, 0, level.length, cfg)

    def decide(self, level: Level, state: RunnerState) -> Decision:
        t = state.tick
        values = tuple(_q(level, t, state.pose, a, self.tables[t + 1], self.cfg) for a in ACTIONS)
        p = make_plan(values, level.length - t)
        return Decision(p.best[-1], p.probs, p.fatal)
