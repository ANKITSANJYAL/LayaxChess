from dataclasses import replace

import pytest

from lanerunner.game.episode import play
from lanerunner.game.levels import generate_level
from lanerunner.game.realtime import lost_ticks
from lanerunner.planner.search import PlannerPolicy
from lanerunner.render.frames import render_frame, save_gif


def test_lost_ticks_rule(cfg):
    flat = replace(cfg, tick_rate_start=4.0, tick_rate_per_100_rows=0.0)  # period 0.25 s
    assert lost_ticks(0.0, 0, flat) == 0
    assert lost_ticks(0.10, 0, flat) == 0  # faster than one tick: free
    assert lost_ticks(0.25, 0, flat) == 0  # exactly on the deadline: in time
    assert lost_ticks(0.26, 0, flat) == 1
    assert lost_ticks(0.74, 0, flat) == 2
    with pytest.raises(ValueError):
        lost_ticks(-1.0, 0, flat)


def test_lost_ticks_integrates_over_speed_schedule(cfg):
    ramp = replace(cfg, tick_rate_start=4.0, tick_rate_per_100_rows=100.0, tick_rate_max=10.0)
    # rates: row 0 -> 4/s (0.25 s), row 1 -> 5/s (0.2 s), row 2 -> 6/s: T1=.25, T2=.45, T3=.6167
    assert lost_ticks(0.44, 0, ramp) == 1
    assert lost_ticks(0.46, 0, ramp) == 2
    assert lost_ticks(0.62, 0, ramp) == 3
    assert ramp.tick_rate(10_000) == 10.0


def test_frame_and_gif(cfg, tmp_path):
    lv = generate_level(1, cfg)
    ep = play(lv, PlannerPolicy(cfg), cfg)
    cell = 20
    frames = [
        render_frame(lv, s, d, cfg, cell)
        for s, d in zip(ep.states[:5], ep.decisions[:5], strict=True)
    ]
    assert frames[0].size == (cfg.n_lanes * cell + 9 * cell // 2, (cfg.view + 1) * cell)
    save_gif(frames, tmp_path / "x.gif", fps=5)
    assert (tmp_path / "x.gif").stat().st_size > 0
    assert render_frame(lv, ep.final, None, cfg, cell).size == frames[0].size


def test_scene3d_renders_and_freezes_without_next_state(cfg):
    """3D demo frame: right size; frac only matters while moving (no next state = frozen)."""
    from conftest import make_level

    from lanerunner.game.engine import initial_state, step
    from lanerunner.game.rules import Action
    from lanerunner.render.scene3d import render_scene

    level = make_level(cfg, ["...", "o.T", "_.#", "^..", ".T."] + ["..."] * 10)
    s = initial_state(cfg)
    nxt = step(level, s, Action.STAY, cfg)
    hud = {"title": "t", "stale": False, "latency_ms": 1.0, "n_lanes": cfg.n_lanes}
    probs = (0.1, 0.1, 0.1, 0.1, 0.6)
    a = render_scene(level, s, nxt, 0.0, probs, "stay", hud, cfg, (120, 100))
    b = render_scene(level, s, nxt, 0.5, probs, "stay", hud, cfg, (120, 100))
    c = render_scene(level, s, None, 0.5, probs, "stay", hud, cfg, (120, 100))
    assert a.size == (120, 100)
    assert a.tobytes() != b.tobytes()  # the world scrolls between ticks
    assert a.tobytes() == c.tobytes()  # frozen: frac ignored
