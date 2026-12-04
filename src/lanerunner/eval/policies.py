"""Baseline policies. Each sees only a `Window` (CLAUDE.md rule 7) through:
    act(window) -> Decision                    (closed-loop / real-time play; latency measured)
    probs_batch(windows) -> np.ndarray (N, 5)  (offline metrics; ACTIONS order)
Play them through `WindowPolicy`, never with a Level.
"""

from __future__ import annotations

import random
import time
from typing import Any

import numpy as np

from lanerunner.game.engine import after_row, apply_action, collides
from lanerunner.game.rules import ACTION_NAMES, ACTIONS, REPO_ROOT, Action, GameConfig
from lanerunner.obs.encode import QUESTION_ID, REPRESENTATIONS, question
from lanerunner.obs.window import FROM_SYMBOL, Window, level_from_window
from lanerunner.planner.search import Decision, plan

N_ACT = len(ACTIONS)


def smoothed_one_hot(a: int, smoothing: float) -> np.ndarray:
    """A deterministic rule still needs finite NLL: put `smoothing` mass uniformly on all moves."""
    p = np.full(N_ACT, smoothing / N_ACT)
    p[a] += 1.0 - smoothing
    return p


class _RulePolicy:
    smoothing: float

    def choose(self, w: Window) -> int:
        raise NotImplementedError

    def probs(self, w: Window) -> np.ndarray:
        return smoothed_one_hot(self.choose(w), self.smoothing)

    def act(self, w: Window) -> Decision:
        t0 = time.perf_counter()
        p = self.probs(w)
        a = Action(self.choose(w))
        return Decision(a, tuple(p.tolist()), None, time.perf_counter() - t0)

    def probs_batch(self, windows: list[Window]) -> np.ndarray:
        return np.stack([self.probs(w) for w in windows])


class StayPolicy(_RulePolicy):
    def __init__(self, cfg: GameConfig, smoothing: float, **_: Any):
        self.smoothing = smoothing

    def choose(self, w: Window) -> int:
        return Action.STAY


class RandomPolicy(_RulePolicy):
    """Uniform probabilities; plays a seeded uniform random move."""

    def __init__(self, cfg: GameConfig, seed: int, **_: Any):
        self.rng = random.Random(seed)
        self.smoothing = 1.0

    def choose(self, w: Window) -> int:
        return self.rng.randrange(N_ACT)

    def act(self, w: Window) -> Decision:
        t0 = time.perf_counter()
        a = Action(self.choose(w))
        p = tuple([1.0 / N_ACT] * N_ACT)
        return Decision(a, p, None, time.perf_counter() - t0)


# preference among equally good moves: keep running, then change lane, then jump/duck
EFFORT = {Action.STAY: 0, Action.LEFT: 1, Action.RIGHT: 1, Action.JUMP: 2, Action.DUCK: 2}


class HeuristicPolicy(_RulePolicy):
    """Hand-written reflexes, two rows deep (no search over the window):
    1. survive the next row; 2. leave some move that survives the row after;
    3. prefer the lane whose first wall/train is farthest; 4. grab a coin on the next row;
    5. least effort (stay > lane change > jump/duck). First tuple element wins."""

    def __init__(self, cfg: GameConfig, smoothing: float, **_: Any):
        self.cfg, self.smoothing = cfg, smoothing

    def _cell(self, w: Window, k: int, lane: int):
        return FROM_SYMBOL[w.rows[k][lane]]

    def _survives(self, w: Window, pose, a: Action, k: int):
        """Pose after row +k+1 (None = dead)."""
        p = apply_action(pose, a, self.cfg)
        return None if collides(self._cell(w, k, p[0]), p[1]) else after_row(p)

    def _clear(self, w: Window, lane: int) -> int:
        for k, row in enumerate(w.rows):
            if row[lane] in "#T":
                return k
        return len(w.rows)

    def score(self, w: Window, a: Action) -> tuple:
        pose = (w.lane, w.mode, w.timer)
        p1 = self._survives(w, pose, a, 0)
        if p1 is None:
            return (0, 0, 0, 0, -EFFORT[a])
        ok2 = any(self._survives(w, p1, b, 1) is not None for b in ACTIONS)
        coin = w.rows[0][p1[0]] == "o"
        return (1, int(ok2), self._clear(w, p1[0]), int(coin), -EFFORT[a])

    def choose(self, w: Window) -> int:
        return max(ACTIONS, key=lambda a: self.score(w, a))  # max keeps the first on ties


class PlannerWindowPolicy:
    """ "System 2" racer: the exact H-step planner run on a mini-level rebuilt from the visible
    window only (rule 7). With H = V it matches the full-level planner (tests/test_eval.py)."""

    def __init__(self, cfg: GameConfig, seed: int = 0, **_: Any):
        if cfg.horizon > cfg.view:
            raise ValueError("a window-only planner needs horizon <= view")
        self.cfg, self.rng = cfg, random.Random(seed)

    def _plan(self, w: Window):
        return plan(*level_from_window(w), self.cfg)

    def probs_batch(self, windows: list[Window]) -> np.ndarray:
        return np.array([self._plan(w).probs for w in windows], dtype=float)

    def act(self, w: Window) -> Decision:
        t0 = time.perf_counter()
        p = self._plan(w)
        a = self.rng.choice(p.best)
        return Decision(a, p.probs, p.fatal, time.perf_counter() - t0)


class LayaPolicy:
    """Zero-shot (or fine-tuned) laya: one forward pass per state, options in ACTIONS order."""

    def __init__(
        self,
        cfg: GameConfig,
        rep: str,
        model: str,
        device: str | None,
        batch_size: int,
        tie_seed: int = 0,
        calibration: str | None = None,
        agent_kwargs: dict[str, Any] | None = None,  # e.g. {fast: true} (CUDA only)
        **_: Any,
    ):
        import laya  # heavyweight; imported only when a laya policy is configured

        self.rep, self.batch_size = rep, batch_size
        self.render = REPRESENTATIONS[rep]
        self.questions = question(cfg)
        self.tie_rng = np.random.default_rng(tie_seed)  # laya rounds to 1e-4, so ties happen
        # calibration: laya JSON (Stage 5 train/calibrate.py) with fitted temperatures
        cal = str(REPO_ROOT / calibration) if calibration else None
        self.agent = laya.Agent(
            model, device=device, vegaml=False, calibration=cal, **(agent_kwargs or {})
        )

    def _to_probs(self, result: dict) -> np.ndarray:
        pr = result["answers"][QUESTION_ID]["probabilities"]
        p = np.array([pr[k] for k in ACTION_NAMES], dtype=float)
        return p / p.sum()  # laya rounds each probability to 4 decimals (agent.py:1514)

    def probs_batch(self, windows: list[Window]) -> np.ndarray:
        states = [self.render(w) for w in windows]
        res = self.agent.predict_batch(states, self.questions, batch_size=self.batch_size)
        return np.stack([self._to_probs(r) for r in res])

    def act(self, w: Window) -> Decision:
        t0 = time.perf_counter()
        p = self._to_probs(self.agent.predict(self.render(w), self.questions))
        top = np.flatnonzero(p == p.max())
        a = Action(int(self.tie_rng.choice(top)))
        return Decision(a, tuple(p.tolist()), None, time.perf_counter() - t0)


KINDS = {
    "stay": StayPolicy,
    "random": RandomPolicy,
    "heuristic": HeuristicPolicy,
    "planner": PlannerWindowPolicy,
    "laya": LayaPolicy,
}


def make_policy(spec: dict[str, Any], cfg: GameConfig):
    """spec = {name, kind, ...kind-specific args from the eval YAML}."""
    args = {k: v for k, v in spec.items() if k not in ("name", "kind")}
    return KINDS[spec["kind"]](cfg, **args)
