"""Stage 5c: the confidence gate routes low-confidence states to the fallback."""

import numpy as np

from lanerunner.eval.gate import GatedPolicy, offline_gate
from lanerunner.game.rules import Action
from lanerunner.obs.window import Window
from lanerunner.planner.search import Decision


class _Fixed:
    def __init__(self, a: int, p: tuple, latency: float = 0.01):
        self.a, self.p, self.latency, self.calls = a, p, latency, 0

    def act(self, w):
        self.calls += 1
        return Decision(Action(self.a), self.p, None, self.latency)


W = Window(rows=("...",) * 3, lane=1, mode=0, timer=0, n_lanes=3, tick_rate=4.0)


def test_gate_threshold_counts_and_cache():
    model, fb = _Fixed(0, (0.6, 0.1, 0.1, 0.1, 0.1)), _Fixed(4, (0, 0, 0, 0, 1.0))
    cache = {}
    hi = GatedPolicy(model, fb, 0.7, cache)
    assert hi.act(W).action == Action(4) and hi.automation == 0.0  # 0.6 < 0.7 -> fallback
    lo = GatedPolicy(model, fb, 0.6, cache)
    assert lo.act(W).action == Action(0) and lo.automation == 1.0  # >= tau -> model
    assert model.calls == 1  # second tau reused the cached model decision
    off = GatedPolicy(model, fb, 1.01)
    off.act(W)
    assert model.calls == 1 and off.automation == 0.0  # tau > 1: model never called


def test_offline_gate_endpoints():
    p_m = np.array([[0.9, 0.1, 0, 0, 0], [0.3, 0.2, 0.2, 0.2, 0.1]])
    p_f = np.array([[0, 0, 0, 0, 1.0], [0, 0, 0, 0, 1.0]])
    gold = np.array([[1.0, 0, 0, 0, 0], [0, 0, 0, 0, 1.0]])
    fatal = np.array([[0, 0, 0, 0, 1], [1, 0, 0, 0, 0]], dtype=bool)
    rows = offline_gate(p_m, p_f, gold, fatal, [0.0, 0.5, 1.01], seed=0)
    assert [r["automation"] for r in rows] == [1.0, 0.5, 0.0]
    assert rows[1]["opt"] == 1.0 and rows[1]["fatal"] == 0.0  # model where sure, fallback else
    assert rows[0]["fatal"] == 0.5 and rows[2]["fatal"] == 0.5
