"""Constants, enums and the GameConfig loaded from configs/game/*.yaml (no defaults in code)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import IntEnum
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GAME_CONFIG = REPO_ROOT / "configs" / "game" / "default.yaml"


class Cell(IntEnum):
    EMPTY = 0
    COIN = 1
    LOW = 2  # barrier_low: must be airborne
    HIGH = 3  # barrier_high: must be ducking
    WALL = 4  # one-row block: must change lane
    TRAIN = 5  # multi-row block: must change lane


class Action(IntEnum):
    LEFT = 0
    RIGHT = 1
    JUMP = 2
    DUCK = 3
    STAY = 4


ACTIONS: tuple[Action, ...] = tuple(Action)
ACTION_NAMES: tuple[str, ...] = tuple(a.name.lower() for a in Action)


class Mode(IntEnum):
    RUN = 0
    AIR = 1
    DUCK = 2


BLOCKERS = {"low": Cell.LOW, "high": Cell.HIGH, "wall": Cell.WALL}


@dataclass(frozen=True)
class GameConfig:
    n_lanes: int
    view: int
    horizon: int
    jump_ticks: int
    duck_ticks: int
    start_lane: int
    level_rows: int
    tick_rate_start: float
    tick_rate_per_100_rows: float
    tick_rate_max: float
    safe_start_rows: int
    gap_prob_start: float
    gap_prob_per_100_rows: float
    gap_prob_min: float
    coin_prob: float
    max_resample: int
    train_len_min: int
    train_len_max: int
    train_second_prob: float
    train_side_obstacle_prob: float
    train_side_cells: list[str]
    segment_weights: dict[str, float]
    blocker_weights: dict[str, float]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GameConfig:
        names = {f.name for f in fields(cls)}
        missing, extra = names - d.keys(), d.keys() - names
        if missing or extra:
            raise ValueError(f"GameConfig keys: missing={sorted(missing)} extra={sorted(extra)}")
        return cls(**d)

    @classmethod
    def from_yaml(
        cls, path: str | Path = DEFAULT_GAME_CONFIG, overrides: dict[str, Any] | None = None
    ) -> GameConfig:
        """Load a full game config; `overrides` may only replace keys that already exist."""
        d = yaml.safe_load(Path(path).read_text())
        unknown = set(overrides or {}) - d.keys()
        if unknown:
            raise ValueError(f"unknown game override keys: {sorted(unknown)}")
        return cls.from_dict({**d, **(overrides or {})})

    def tick_rate(self, row: int) -> float:
        """Real-time speed (ticks/s) at a given row; rises with distance, capped."""
        r = self.tick_rate_start + self.tick_rate_per_100_rows * row / 100
        return min(self.tick_rate_max, r)

    def gap_prob(self, row: int) -> float:
        p = self.gap_prob_start + self.gap_prob_per_100_rows * row / 100
        return max(self.gap_prob_min, p)
