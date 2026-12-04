"""Model inputs built from a `Window` only (never a Level).

R1 = the raw grid as text (a screen-like view). R2 = runner-centred features in words.
Both encode lane, mode and the remaining jump/duck timer, plus speed. The question is one fixed
5-option `choice` whose option keys are the action names in ACTIONS order (the inference order).
"""

from __future__ import annotations

from typing import Any

from lanerunner.game.rules import ACTION_NAMES, Action, GameConfig, Mode
from lanerunner.obs.window import Window

QUESTION_ID = "action"

KIND_WORDS = {"o": "coin", "_": "low", "^": "high", "#": "wall", "T": "train"}

R1_LEGEND = (
    "The 10 rows ahead, farthest first; one column per lane, left to right. Row +0 shows only "
    "the runner R. . empty, o coin, _ low barrier (jump over it), ^ high barrier (duck under it), "
    "# wall and T train (change lane)."
)
R2_LEGEND = (
    "Rows ahead; +1 is the next row. low barrier: jump over it; high barrier: duck under it; "
    "wall or train: change lane."
)


def _speed(w: Window) -> str:
    return f"{w.tick_rate:.1f} rows per second"


def _lane_name(lane: int, n_lanes: int) -> str:
    if n_lanes == 3:
        return ("left", "middle", "right")[lane]
    return f"{lane + 1} of {n_lanes}"


def _mode_words(w: Window) -> str:
    if w.mode == Mode.RUN:
        return "running, can jump or duck"
    rows = "row" if w.timer == 1 else "rows"
    what = "in the air" if w.mode == Mode.AIR else "ducking"
    return f"{what} for {w.timer} more {rows}, cannot jump or duck yet"


def r1(w: Window) -> dict[str, Any]:
    grid = [f"+{k} " + " ".join(w.rows[k - 1]) for k in range(len(w.rows), 0, -1)]
    grid.append("+0 " + " ".join("R" if i == w.lane else "." for i in range(w.n_lanes)))
    return {
        "speed": _speed(w),
        "runner": f"{_lane_name(w.lane, w.n_lanes)} lane, {_mode_words(w)}",
        "grid": grid,
        "legend": R1_LEGEND,
    }


def _lane_hazards(w: Window, lane: int) -> str:
    items, k, n = [], 0, len(w.rows)
    while k < n:
        c = w.rows[k][lane]
        if c == "T":  # merge a train into one span
            end = k
            while end + 1 < n and w.rows[end + 1][lane] == "T":
                end += 1
            items.append(f"+{k + 1} train" if end == k else f"+{k + 1} to +{end + 1} train")
            k = end + 1
            continue
        if c != ".":
            items.append(f"+{k + 1} {KIND_WORDS[c]}")
        k += 1
    return ", ".join(items) if items else "clear"


def _rel_name(d: int) -> str:
    if d == 0:
        return "your lane"
    side = "left" if d < 0 else "right"
    return f"{abs(d)} lane{'s' if abs(d) > 1 else ''} {side}"


def r2(w: Window) -> dict[str, Any]:
    edges = []
    if w.lane == 0:
        edges.append("left does nothing (left edge)")
    if w.lane == w.n_lanes - 1:
        edges.append("right does nothing (right edge)")
    return {
        "speed": _speed(w),
        "you": f"{_lane_name(w.lane, w.n_lanes)} lane, {_mode_words(w)}",
        "moves": "; ".join(edges) if edges else "left and right are open",
        "lanes": {_rel_name(ln - w.lane): _lane_hazards(w, ln) for ln in range(w.n_lanes)},
        "legend": R2_LEGEND,
    }


REPRESENTATIONS = {"r1": r1, "r2": r2}


def question(cfg: GameConfig) -> dict[str, Any]:
    crit = {
        Action.LEFT: "move one lane left",
        Action.RIGHT: "move one lane right",
        Action.JUMP: f"jump: in the air for the next {cfg.jump_ticks} rows",
        Action.DUCK: f"duck: low for the next {cfg.duck_ticks} rows",
        Action.STAY: "keep running in this lane",
    }
    return {
        QUESTION_ID: {
            "type": "choice",
            "instructions": (
                f"Which action keeps the runner alive over the next {cfg.horizon} rows "
                "and, among those, collects the most coins?"
            ),
            "criteria": {ACTION_NAMES[a]: crit[a] for a in Action},
        }
    }
