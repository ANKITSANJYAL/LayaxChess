"""Real-time rule: the world keeps ticking while a policy thinks.

Thinking starts at a tick boundary (time 0) when the runner is on row `tick`. Boundary k is at
T_k = sum_{j<k} 1 / tick_rate(tick + j); the step executed at T_k moves the runner to row
tick + k. A decision ready at time L drives the first step with T_k >= L (a decision that is
exactly on the deadline is in time). Every earlier step runs with no new input (= `stay`: an
ongoing jump/duck continues, a lane move is not repeated). So:
    lost ticks = #{k >= 1 : T_k < L}      (L <= one tick period -> 0 lost ticks)
"""

from __future__ import annotations

from lanerunner.game.rules import GameConfig


def lost_ticks(latency_s: float, tick: int, cfg: GameConfig) -> int:
    """Steps that run with no new input while a policy thinks for `latency_s`."""
    if latency_s < 0:
        raise ValueError("latency must be >= 0")
    t, k = 0.0, 0
    while True:
        t += 1.0 / cfg.tick_rate(tick + k)
        if t >= latency_s:
            return k
        k += 1
