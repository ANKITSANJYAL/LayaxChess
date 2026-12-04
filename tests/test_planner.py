from concurrent.futures import ProcessPoolExecutor
from functools import cache

import pytest
from conftest import make_level, random_states

from lanerunner.game.engine import initial_state, step
from lanerunner.game.episode import play
from lanerunner.game.levels import _reach_rows, generate_level, has_long_trap
from lanerunner.game.rules import ACTIONS, Cell, GameConfig
from lanerunner.planner.search import FullLevelPolicy, PlannerPolicy, plan


def brute_value(level, state, depth, cfg):
    """Independent reference: enumerate all 5^depth action sequences with engine.step."""

    @cache
    def v(s, d):
        if d == 0:
            return (0, 0)
        best = (0, 0)
        for a in ACTIONS:
            n = step(level, s, a, cfg)
            if n.alive:
                sub = v(n, d - 1)
                best = max(best, (1 + sub[0], n.coins - s.coins + sub[1]))
        return best

    out = []
    for a in ACTIONS:
        n = step(level, state, a, cfg)
        if not n.alive:
            out.append((0, 0))
        else:
            sub = v(n, depth - 1)
            out.append((1 + sub[0], n.coins - state.coins + sub[1]))
    return tuple(out)


def test_planner_values_match_brute_force(cfg):
    h = 4
    for level, s in random_states(cfg, range(4), per_level=40):
        assert plan(level, s, cfg, horizon=h).values == brute_value(level, s, h, cfg)


def test_labels_are_uniform_over_ties_and_never_fatal_when_safe_move_exists(cfg):
    n_danger = 0
    for level, s in random_states(cfg, range(10, 16), eps_seed=1, per_level=80):
        p = plan(level, s, cfg)
        assert abs(sum(p.probs) - 1) < 1e-9
        assert {round(x, 9) for x in p.probs} <= {0.0, round(1 / len(p.best), 9)}
        if not all(p.fatal):
            assert not any(p.fatal[a] for a in p.best)
        n_danger += any(p.fatal)
    assert n_danger > 0  # the sample actually contains dangerous states


def _check_seed(args):
    seed, horizon_policy = args
    cfg = GameConfig.from_yaml()
    level = generate_level(seed, cfg)
    pol = PlannerPolicy(cfg, seed=seed) if horizon_policy else FullLevelPolicy(level, cfg)
    return play(level, pol, cfg).survived


def test_every_level_solvable_fast(cfg):
    assert all(_check_seed((s, False)) for s in range(10))
    assert all(_check_seed((s, True)) for s in range(3))


@pytest.mark.slow
@pytest.mark.parametrize("horizon_policy", [False, True], ids=["full_level", "h10_labeller"])
def test_every_level_solvable_1000_seeds(horizon_policy):
    with ProcessPoolExecutor(8) as pool:
        ok = list(pool.map(_check_seed, [(s, horizon_policy) for s in range(1000)], chunksize=10))
    assert all(ok), [s for s, x in enumerate(ok) if not x][:10]


def trap_level(cfg):
    """Lane 1 is a train for 14 rows; lane 0 is a dead end (wall at row 13), lane 2 is free.
    Going left at row 0 dooms the runner, but only 12 rows later: a trap longer than H."""
    rows = ["..."] + [".T."] * 12 + ["#T."] + [".T."] + ["..."]
    return make_level(cfg, rows)


def test_trap_detector_flags_long_traps(cfg):
    lv = trap_level(cfg)
    rows = list(lv.rows)
    hist = [{initial_state(cfg).pose}] + _reach_rows({initial_state(cfg).pose}, rows[1:], cfg)
    assert has_long_trap(rows, hist, 1, cfg)
    # the same trap is invisible to the H-step planner, which rates left and right equally
    p = plan(lv, initial_state(cfg), cfg)
    assert p.values[0][0] == p.values[1][0] == cfg.horizon
    assert play(lv, FullLevelPolicy(lv, cfg), cfg).survived


def test_trap_detector_accepts_short_traps(cfg):
    rows = ["..."] + [".T."] * 4 + ["#T."] + [".T."] + ["..."]
    lv = make_level(cfg, rows)
    hist = [{initial_state(cfg).pose}] + _reach_rows({initial_state(cfg).pose}, lv.rows[1:], cfg)
    assert not has_long_trap(list(lv.rows), hist, 1, cfg)
    assert play(lv, PlannerPolicy(cfg), cfg).survived


def test_planner_reads_beyond_view_only_via_level(cfg):
    """The label at H = V must not change when rows beyond the view are altered."""
    assert cfg.horizon <= cfg.view
    lv = generate_level(2, cfg)
    s = initial_state(cfg)
    for _ in range(40):
        s = step(lv, s, plan(lv, s, cfg).best[0], cfg)
    rows = list(lv.rows)
    far = s.tick + cfg.view + 1
    rows[far : far + 5] = [(Cell.WALL,) * cfg.n_lanes] * 5
    altered = type(lv)(seed=lv.seed, rows=tuple(rows), length=lv.length)
    assert plan(lv, s, cfg) == plan(altered, s, cfg)


def test_h_labels_are_survival_optimal_on_random_play_states(cfg):
    """Off the labeller's path (eps-random states, as in Stage 2), every H-best action must also
    be non-fatal for the full-level oracle whenever the oracle has a surviving action."""
    oracles = {}
    for level, s in random_states(cfg, range(20, 26), eps_seed=2, per_level=80):
        o = oracles.setdefault(level.seed, FullLevelPolicy(level, cfg)).decide(level, s)
        if not all(o.fatal):
            assert not any(o.fatal[a] for a in plan(level, s, cfg).best)
