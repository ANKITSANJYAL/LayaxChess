"""Pure game physics. Tick order: apply action -> scroll one row -> collide on the new row.

A *pose* is (lane, mode, timer) between ticks; timer = rows still to spend in mode (0 iff RUN).
The same `next_pose` / `collides` functions drive the engine, the generator and the planner,
so all three agree on the rules by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from lanerunner.game.rules import Action, Cell, GameConfig, Mode

if TYPE_CHECKING:
    from lanerunner.game.levels import Level

Pose = tuple[int, Mode, int]


def all_poses(cfg: GameConfig) -> list[Pose]:
    """Every pose that can exist between ticks (3 lanes x (run + mid-jump + mid-duck))."""
    out: list[Pose] = []
    for lane in range(cfg.n_lanes):
        out.append((lane, Mode.RUN, 0))
        out += [(lane, Mode.AIR, k) for k in range(1, cfg.jump_ticks)]
        out += [(lane, Mode.DUCK, k) for k in range(1, cfg.duck_ticks)]
    return out


def apply_action(pose: Pose, action: Action, cfg: GameConfig) -> Pose:
    """Pose used on the next row. Lane moves are instant (also while airborne/ducking);
    jump/duck start only from RUN (otherwise they act like stay). Timer counts the next row."""
    lane, mode, timer = pose
    if action == Action.LEFT:
        lane = max(0, lane - 1)
    elif action == Action.RIGHT:
        lane = min(cfg.n_lanes - 1, lane + 1)
    elif action == Action.JUMP and mode == Mode.RUN:
        mode, timer = Mode.AIR, cfg.jump_ticks
    elif action == Action.DUCK and mode == Mode.RUN:
        mode, timer = Mode.DUCK, cfg.duck_ticks
    return lane, mode, timer


def collides(cell: Cell, mode: Mode) -> bool:
    if cell in (Cell.EMPTY, Cell.COIN):
        return False
    if cell == Cell.LOW:
        return mode != Mode.AIR
    if cell == Cell.HIGH:
        return mode != Mode.DUCK
    return True  # WALL, TRAIN: fatal in every mode


def after_row(pose: Pose) -> Pose:
    """Spend one row in the current mode; return to RUN when the timer runs out."""
    lane, mode, timer = pose
    if mode == Mode.RUN:
        return pose
    timer -= 1
    return (lane, Mode.RUN, 0) if timer == 0 else (lane, mode, timer)


def next_pose(pose: Pose, action: Action, cell_of_lane, cfg: GameConfig) -> Pose | None:
    """One tick of physics. `cell_of_lane(lane)` gives the next row's cell. None = dead."""
    p = apply_action(pose, action, cfg)
    if collides(cell_of_lane(p[0]), p[1]):
        return None
    return after_row(p)


@dataclass(frozen=True)
class RunnerState:
    tick: int  # row the runner occupies (= distance travelled)
    lane: int
    mode: Mode
    timer: int
    alive: bool = True
    coins: int = 0

    @property
    def pose(self) -> Pose:
        return (self.lane, self.mode, self.timer)


def initial_state(cfg: GameConfig) -> RunnerState:
    return RunnerState(tick=0, lane=cfg.start_lane, mode=Mode.RUN, timer=0)


def is_done(level: Level, state: RunnerState) -> bool:
    return (not state.alive) or state.tick >= level.length


def step(level: Level, state: RunnerState, action: Action, cfg: GameConfig) -> RunnerState:
    """Advance one tick. Death sets alive=False and keeps the pose of the collision."""
    if is_done(level, state):
        raise ValueError("step() on a finished episode")
    row = state.tick + 1
    p = apply_action(state.pose, Action(action), cfg)
    cell = level.cell(row, p[0])
    if collides(cell, p[1]):
        return replace(state, tick=row, lane=p[0], mode=p[1], timer=p[2], alive=False)
    lane, mode, timer = after_row(p)
    coins = state.coins + (1 if cell == Cell.COIN else 0)
    return RunnerState(tick=row, lane=lane, mode=mode, timer=timer, coins=coins)
