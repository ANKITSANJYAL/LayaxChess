import random

import pytest

from lanerunner.game.engine import initial_state, is_done, step
from lanerunner.game.levels import Level, generate_level
from lanerunner.game.rules import ACTIONS, Cell, GameConfig


@pytest.fixture(scope="session")
def cfg() -> GameConfig:
    return GameConfig.from_yaml()


def make_level(cfg: GameConfig, rows: list[str], seed: int = -1) -> Level:
    """Hand-made level from strings, bottom-up (rows[0] = start row). Symbols: . o _ ^ # T"""
    sym = {".": Cell.EMPTY, "o": Cell.COIN, "_": Cell.LOW, "^": Cell.HIGH, "#": Cell.WALL}
    sym["T"] = Cell.TRAIN
    grid = tuple(tuple(sym[c] for c in r) for r in rows)
    assert all(len(r) == cfg.n_lanes for r in grid)
    return Level(seed=seed, rows=grid, length=len(rows) - 1)


def random_states(cfg: GameConfig, seeds, eps_seed: int = 0, per_level: int = 60):
    """States visited by uniformly random play (restarting on death): (level, state) pairs."""
    rng = random.Random(eps_seed)
    out = []
    for seed in seeds:
        level = generate_level(seed, cfg)
        s = initial_state(cfg)
        for _ in range(per_level):
            if is_done(level, s):
                s = initial_state(cfg)
            out.append((level, s))
            s = step(level, s, rng.choice(ACTIONS), cfg)
    return out
