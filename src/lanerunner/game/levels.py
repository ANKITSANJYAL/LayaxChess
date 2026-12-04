"""Seeded level generator with a survivability guarantee.

The generator tracks the *reachable set*: every pose the runner can be in, alive, at the current
row under some action sequence. A candidate segment that would empty that set is resampled
(fallback: an empty row, which every pose survives). So the set is never empty, and backtracking
predecessors gives a surviving path from the start to the last row: every level is solvable.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from lanerunner.game.engine import Pose, all_poses, initial_state, next_pose
from lanerunner.game.rules import ACTIONS, BLOCKERS, Cell, GameConfig

Row = tuple[Cell, ...]


@dataclass(frozen=True)
class Level:
    seed: int
    rows: tuple[Row, ...]  # rows[0] is the start row; rows[1..length] are played
    length: int

    def cell(self, row: int, lane: int) -> Cell:
        """Rows past the end of the grid are empty (so a look-ahead never runs off the level)."""
        return self.rows[row][lane] if row < len(self.rows) else Cell.EMPTY


def propagate(reach: set[Pose], rows: list[Row], cfg: GameConfig) -> set[Pose]:
    """Reachable alive poses after playing `rows`; empty set = nobody survives."""
    for row in rows:
        reach = {
            q
            for p in reach
            for a in ACTIONS
            if (q := next_pose(p, a, row.__getitem__, cfg)) is not None
        }
        if not reach:
            break
    return reach


def _pick(rng: random.Random, weights: dict[str, float]) -> str:
    keys = sorted(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def _blocker(rng: random.Random, cfg: GameConfig) -> Cell:
    return BLOCKERS[_pick(rng, cfg.blocker_weights)]


def _sample_segment(rng: random.Random, cfg: GameConfig) -> list[Row]:
    n = cfg.n_lanes
    kind = _pick(rng, cfg.segment_weights)
    if kind in ("single", "double", "triple"):
        k = {"single": 1, "double": 2, "triple": 3}[kind]
        row = [Cell.EMPTY] * n
        for lane in rng.sample(range(n), min(k, n)):
            row[lane] = _blocker(rng, cfg)
        return [tuple(row)]
    if kind != "train":
        raise ValueError(f"unknown segment kind {kind!r}")
    length = rng.randint(cfg.train_len_min, cfg.train_len_max)
    lane = rng.randrange(n)
    spans = [(lane, 0, length)]
    if rng.random() < cfg.train_second_prob:
        lane2 = rng.choice([x for x in range(n) if x != lane])
        off = rng.randint(1, length - 1)
        spans.append((lane2, off, off + rng.randint(cfg.train_len_min, cfg.train_len_max)))
    total = max(end for _, _, end in spans)
    grid = [[Cell.EMPTY] * n for _ in range(total)]
    for ln, start, end in spans:
        for r in range(start, end):
            grid[r][ln] = Cell.TRAIN
    for r in range(total):
        for ln in range(n):
            if grid[r][ln] == Cell.EMPTY and rng.random() < cfg.train_side_obstacle_prob:
                grid[r][ln] = rng.choice([BLOCKERS[k] for k in cfg.train_side_cells])
    return [tuple(r) for r in grid]


def survival_depths(rows: list[Row], start: int, cfg: GameConfig) -> list[dict[Pose, int]]:
    """depth[r - start][p] = most rows pose p on row r can survive before rows run out."""
    poses = all_poses(cfg)
    d = {p: 0 for p in poses}
    out = [d]
    for r in range(len(rows) - 2, start - 1, -1):
        row = rows[r + 1]
        d = {
            p: max(
                (1 + d[q] for a in ACTIONS if (q := next_pose(p, a, row.__getitem__, cfg))),
                default=0,
            )
            for p in poses
        }
        out.append(d)
    out.reverse()
    return out


def has_long_trap(rows: list[Row], reach_hist: list[set[Pose]], seg_start: int, cfg) -> bool:
    """True if a reachable pose is doomed (cannot reach the last row) but survives >= H-1 rows.
    The H-step planner would then score it like a safe pose and could walk into the trap.
    Only traps that close inside the new segment can be new, so checking the last H+1 rows
    before it is enough (any longer trap passes through a pose of depth exactly H-1 there)."""
    start = max(0, seg_start - cfg.horizon - 1)
    end = len(rows) - 1
    depths = survival_depths(rows, start, cfg)
    for r in range(start, end + 1):
        need = end - r
        for p in reach_hist[r]:
            dp = depths[r - start][p]
            if dp < need and dp >= cfg.horizon - 1:
                return True
    return False


def _reach_rows(reach: set[Pose], seg: list[Row], cfg: GameConfig) -> list[set[Pose]]:
    out = []
    for row in seg:
        reach = propagate(reach, [row], cfg)
        out.append(reach)
    return out


def generate_level(seed: int, cfg: GameConfig, stats: dict[str, int] | None = None) -> Level:
    """`stats` (optional) counts segment draws: `attempts` (non-gap segments started),
    `resamples` (candidates rejected) and `fallbacks` (attempts that ended as an empty row)."""
    stats = {} if stats is None else stats
    for k in ("attempts", "resamples", "fallbacks"):
        stats.setdefault(k, 0)
    rng = random.Random(seed)
    empty: Row = (Cell.EMPTY,) * cfg.n_lanes
    rows: list[Row] = [empty] * (1 + cfg.safe_start_rows)
    reach_hist = [{initial_state(cfg).pose}]
    reach_hist += _reach_rows(reach_hist[0], rows[1:], cfg)
    while len(rows) <= cfg.level_rows:
        seg = [empty]
        if rng.random() >= cfg.gap_prob(len(rows)):
            stats["attempts"] += 1
            for _ in range(cfg.max_resample):
                cand = _sample_segment(rng, cfg)
                hist = _reach_rows(reach_hist[-1], cand, cfg)
                if hist[-1] and not has_long_trap(rows + cand, reach_hist + hist, len(rows), cfg):
                    seg = cand
                    break
                stats["resamples"] += 1
            else:
                stats["fallbacks"] += 1
        # an empty row never kills and never closes a trap, so the fallback is always valid
        reach_hist += _reach_rows(reach_hist[-1], seg, cfg)
        rows += seg
    rows = rows[: cfg.level_rows + 1]  # a prefix of a survivable level is survivable
    out = []
    for row in rows:
        out.append(
            tuple(Cell.COIN if c == Cell.EMPTY and rng.random() < cfg.coin_prob else c for c in row)
        )
    out[0] = empty
    return Level(seed=seed, rows=tuple(out), length=cfg.level_rows)
