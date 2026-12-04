"""Play one level, turn-based or in real time (rules: docs/01_game.md, game/realtime.py).

Real time: the policy sees the window at tick t and thinks for L seconds. `lost_ticks(L)` steps run
with no new input (= stay) while it thinks; then its (now stale) action is applied. Turn-based play
is the same loop with zero lost ticks. The policy is a `WindowPolicy`, so it never sees the Level.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lanerunner.data.rollout import tier
from lanerunner.game.engine import RunnerState, initial_state, is_done, step
from lanerunner.game.levels import Level
from lanerunner.game.realtime import lost_ticks
from lanerunner.game.rules import Action, Cell, GameConfig
from lanerunner.obs.window import WindowPolicy
from lanerunner.planner.search import plan


@dataclass
class PlayResult:
    seed: int
    final: RunnerState
    latencies_s: list[float] = field(default_factory=list)  # one per decision
    lost: list[int] = field(default_factory=list)  # lost ticks per decision
    steps: list[tuple[RunnerState, bool]] = field(default_factory=list)  # (state, stale) per step
    decisions: list = field(default_factory=list)  # one Decision per decision (demo / replay)

    def summary(self, level: Level, cfg: GameConfig) -> dict:
        f = self.final
        out = {
            "seed": self.seed,
            "distance": f.tick,
            "coins": f.coins,
            "alive": f.alive,
            "decisions": len(self.latencies_s),
            "lost_ticks": sum(self.lost),
        }
        if not f.alive:  # evaluator-side analysis: the planner may read the full level here
            out["death_cause"] = Cell(level.cell(f.tick, f.lane)).name.lower()
            out["death_tier"] = tier(plan(level, self.steps[-1][0], cfg))
            # the real mistake: the last step taken from a state that could still survive H rows
            for st, stale in reversed(self.steps):
                t = tier(plan(level, st, cfg))
                if t != "all_fatal":
                    out["mistake_tier"], out["mistake_stale"] = t, stale
                    out["mistake_lag"] = f.tick - st.tick  # rows between mistake and death
                    break
            else:
                out["mistake_tier"], out["mistake_stale"], out["mistake_lag"] = None, False, None
        return out


def play_level(
    level: Level,
    policy: WindowPolicy,
    cfg: GameConfig,
    realtime: bool,
    latency_override_s: float | None = None,
) -> PlayResult:
    s = initial_state(cfg)
    res = PlayResult(seed=level.seed, final=s)
    while not is_done(level, s):
        d = policy.decide(level, s)
        lat = d.latency_s if latency_override_s is None else latency_override_s
        k = lost_ticks(lat, s.tick, cfg) if realtime else 0
        res.latencies_s.append(lat)
        res.decisions.append(d)
        ran = 0
        for _ in range(k):  # the world keeps moving while the policy thinks
            if is_done(level, s):
                break
            res.steps.append((s, True))
            s = step(level, s, Action.STAY, cfg)
            ran += 1
        res.lost.append(ran)  # only lost ticks that actually ran (death can cut them short)
        if is_done(level, s):
            break
        res.steps.append((s, False))
        s = step(level, s, d.action, cfg)
    res.final = s
    return res
