from dataclasses import asdict

import pytest
from conftest import make_level

from lanerunner.game.engine import initial_state, step
from lanerunner.game.episode import play
from lanerunner.game.levels import generate_level
from lanerunner.game.rules import Action, GameConfig, Mode
from lanerunner.planner.search import PlannerPolicy

A = Action


def run(level, cfg, actions):
    s = initial_state(cfg)
    for a in actions:
        s = step(level, s, a, cfg)
        if not s.alive:
            break
    return s


def test_config_rejects_unknown_or_missing_keys(cfg):
    d = asdict(cfg)
    with pytest.raises(ValueError):
        GameConfig.from_dict({**d, "typo": 1})
    d.pop("view")
    with pytest.raises(ValueError):
        GameConfig.from_dict(d)


def test_low_barrier_needs_jump_and_jump_lasts_jump_ticks(cfg):
    assert cfg.jump_ticks == 2
    lv = make_level(cfg, ["...", "._.", "._.", "._."])
    assert not run(lv, cfg, [A.STAY]).alive
    assert run(lv, cfg, [A.JUMP, A.STAY]).alive  # airborne over rows 1 and 2
    assert not run(lv, cfg, [A.JUMP, A.STAY, A.STAY]).alive  # landed on row 3
    assert not run(lv, cfg, [A.JUMP, A.JUMP, A.STAY]).alive  # no double jump


def test_high_barrier_needs_duck_and_jump_into_it_is_fatal(cfg):
    lv = make_level(cfg, ["...", ".^.", ".^."])
    assert run(lv, cfg, [A.DUCK, A.STAY]).alive
    assert not run(lv, cfg, [A.JUMP]).alive
    assert not run(lv, cfg, [A.STAY]).alive


def test_cannot_jump_while_ducking(cfg):
    lv = make_level(cfg, ["...", "...", "._.", "..."])
    s = run(lv, cfg, [A.DUCK, A.JUMP])  # jump during duck acts like stay -> still ducking
    assert not s.alive and s.mode == Mode.DUCK


def test_walls_and_trains_kill_in_every_mode(cfg):
    for blk in "#T":
        lv = make_level(cfg, ["...", f".{blk}."])
        for a in (A.STAY, A.JUMP, A.DUCK):
            assert not run(lv, cfg, [a]).alive
        assert run(lv, cfg, [A.LEFT]).alive and run(lv, cfg, [A.RIGHT]).alive


def test_lane_change_while_airborne_and_edges(cfg):
    lv = make_level(cfg, ["...", "_..", "_..", "..."])
    s = run(lv, cfg, [A.JUMP, A.LEFT])  # row 1 lane 1 (air), row 2 lane 0 (air) over low
    assert s.alive and s.lane == 0
    s = run(lv, cfg, [A.RIGHT, A.RIGHT, A.RIGHT])
    assert s.alive and s.lane == cfg.n_lanes - 1  # moving past the edge does nothing


def test_coins_count_on_entry(cfg):
    lv = make_level(cfg, ["...", ".o.", "o.."])
    assert run(lv, cfg, [A.STAY, A.LEFT]).coins == 2


def test_level_is_deterministic_by_seed(cfg):
    assert generate_level(5, cfg) == generate_level(5, cfg)
    assert generate_level(5, cfg).rows != generate_level(6, cfg).rows


def test_episode_is_deterministic_by_seed(cfg):
    lv = generate_level(3, cfg)

    def records():
        return [
            {k: v for k, v in r.items() if k != "latency_s"}
            for r in play(lv, PlannerPolicy(cfg, seed=11), cfg).to_records()
        ]

    assert records() == records()


def test_level_shape_and_safe_start(cfg):
    lv = generate_level(0, cfg)
    assert lv.length == cfg.level_rows and len(lv.rows) == cfg.level_rows + 1
    assert all(c in (0, 1) for r in lv.rows[: cfg.safe_start_rows + 1] for c in r)
