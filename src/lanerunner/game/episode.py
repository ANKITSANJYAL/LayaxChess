"""Play one episode with any policy exposing `decide(level, state) -> Decision`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from lanerunner.game.engine import RunnerState, initial_state, is_done, step
from lanerunner.game.levels import Level
from lanerunner.game.rules import ACTION_NAMES, GameConfig


class Policy(Protocol):
    def decide(self, level: Level, state: RunnerState): ...


@dataclass
class Episode:
    level_seed: int
    states: list[RunnerState] = field(default_factory=list)  # states[i] before decision i
    decisions: list = field(default_factory=list)
    final: RunnerState | None = None

    @property
    def survived(self) -> bool:
        return self.final is not None and self.final.alive

    def summary(self) -> dict:
        f = self.final
        return {"seed": self.level_seed, "distance": f.tick, "coins": f.coins, "alive": f.alive}

    def to_records(self) -> list[dict]:
        """JSON-friendly trajectory (for replay pages and tests)."""
        out = []
        for s, d in zip(self.states, self.decisions, strict=True):
            out.append(
                {
                    "tick": s.tick,
                    "lane": s.lane,
                    "mode": s.mode.name.lower(),
                    "timer": s.timer,
                    "coins": s.coins,
                    "action": ACTION_NAMES[d.action],
                    "probs": d.probs,
                    "fatal": d.fatal,
                    "latency_s": d.latency_s,
                }
            )
        return out


def play(level: Level, policy: Policy, cfg: GameConfig) -> Episode:
    ep = Episode(level_seed=level.seed)
    s = initial_state(cfg)
    while not is_done(level, s):
        d = policy.decide(level, s)
        ep.states.append(s)
        ep.decisions.append(d)
        s = step(level, s, d.action, cfg)
    ep.final = s
    return ep
