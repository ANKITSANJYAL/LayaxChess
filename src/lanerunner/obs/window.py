"""The visible window: the only thing a model may see (CLAUDE.md rule 7).

`observe` is the single place that reads a Level on behalf of a model. It copies rows
tick+1 .. tick+V and nothing else. R1/R2 renderers and model policies take a `Window`,
never a Level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lanerunner.game.engine import RunnerState
from lanerunner.game.levels import Level
from lanerunner.game.rules import Cell, GameConfig, Mode

SYMBOLS = {
    Cell.EMPTY: ".",
    Cell.COIN: "o",
    Cell.LOW: "_",
    Cell.HIGH: "^",
    Cell.WALL: "#",
    Cell.TRAIN: "T",
}
FROM_SYMBOL = {v: k for k, v in SYMBOLS.items()}


@dataclass(frozen=True)
class Window:
    rows: tuple[str, ...]  # rows[0] = the next row (+1) ... rows[V-1] = +V; one symbol per lane
    lane: int
    mode: Mode
    timer: int  # rows still to spend in `mode` (0 iff running)
    n_lanes: int
    tick_rate: float  # real-time speed (ticks/s) at the current row

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": list(self.rows),
            "lane": self.lane,
            "mode": self.mode.name.lower(),
            "timer": self.timer,
            "n_lanes": self.n_lanes,
            "tick_rate": self.tick_rate,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Window:
        return cls(
            rows=tuple(d["rows"]),
            lane=d["lane"],
            mode=Mode[d["mode"].upper()],
            timer=d["timer"],
            n_lanes=d["n_lanes"],
            tick_rate=d["tick_rate"],
        )


def observe(level: Level, state: RunnerState, cfg: GameConfig) -> Window:
    t = state.tick
    rows = tuple(
        "".join(SYMBOLS[level.cell(t + k, lane)] for lane in range(cfg.n_lanes))
        for k in range(1, cfg.view + 1)
    )
    return Window(
        rows=rows,
        lane=state.lane,
        mode=state.mode,
        timer=state.timer,
        n_lanes=cfg.n_lanes,
        tick_rate=round(cfg.tick_rate(t), 2),
    )


def level_from_window(w: Window, tick: int = 0) -> tuple[Level, RunnerState]:
    """Inverse of `observe` for the visible part: a level whose rows tick+1 .. tick+V are the
    window (all other rows empty) and the runner's state on row `tick` (coins unknown: 0)."""
    empty = (Cell.EMPTY,) * w.n_lanes
    rows = (empty,) * (tick + 1) + tuple(tuple(FROM_SYMBOL[c] for c in r) for r in w.rows)
    level = Level(seed=-1, rows=rows, length=len(rows) - 1)
    return level, RunnerState(tick=tick, lane=w.lane, mode=w.mode, timer=w.timer)


class WindowPolicy:
    """Adapter: lets a model policy with `act(window) -> Decision` play through `episode.play`,
    which calls `decide(level, state)`. The inner policy never receives the Level."""

    def __init__(self, inner, cfg: GameConfig):
        self.inner, self.cfg = inner, cfg

    def decide(self, level: Level, state: RunnerState):
        return self.inner.act(observe(level, state, self.cfg))
