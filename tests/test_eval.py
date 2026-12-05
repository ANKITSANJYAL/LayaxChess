import math
import random
from dataclasses import replace

import numpy as np
import pytest
from conftest import make_level, random_states

from lanerunner.eval.closed_loop import evaluate_closed_loop
from lanerunner.eval.metrics import offline_metrics, predictions
from lanerunner.eval.policies import HeuristicPolicy, RandomPolicy, StayPolicy, make_policy
from lanerunner.eval.realtime import play_level
from lanerunner.game.episode import play
from lanerunner.game.rules import ACTIONS, Action, Cell
from lanerunner.obs.window import WindowPolicy, observe

KW = {"n_bins": 15, "thresholds": [0.5, 0.9], "prob_floor": 1e-6, "seed": 0}
GOLD = np.array([[0, 0.5, 0, 0, 0.5], [1.0, 0, 0, 0, 0]])
FATAL = np.array([[True, False, False, False, False], [False] * 5])


def test_metrics_perfect_policy():
    m = offline_metrics(GOLD.copy(), GOLD, FATAL, None, **KW)
    assert m["opt"] == 1 and m["fatal"] == 0
    assert m["acc"] == pytest.approx(0.75)  # tie: P(match a random best move) = 0.5
    assert m["nll"] == pytest.approx(math.log(2) / 2)  # entropy of the soft labels
    assert m["brier"] == pytest.approx(0)
    assert m["ece_acc"] == pytest.approx(0)  # a perfect soft-label model is calibrated
    assert m["ece"] == pytest.approx(0.25)  # ...but opt-based ECE penalises the ties
    assert m["selective"]["0.9"]["coverage"] == pytest.approx(0.5)


def test_metrics_uniform_and_fatal_and_weights():
    p = np.full((2, 5), 0.2)
    m = offline_metrics(p, GOLD, FATAL, None, **KW)
    assert m["nll"] == pytest.approx(math.log(5))
    one_hot_left = np.array([[0.96, 0.01, 0.01, 0.01, 0.01]] * 2)
    m = offline_metrics(one_hot_left, GOLD, FATAL, None, **KW)
    assert m["fatal"] == 0.5 and m["opt"] == 0.5
    assert m["ece"] == pytest.approx(abs(0.96 - 0.5))
    mw = offline_metrics(one_hot_left, GOLD, FATAL, np.array([3.0, 1.0]), **KW)
    assert mw["fatal"] == pytest.approx(0.75)


def test_tie_break_is_seeded_and_uniform():
    p = np.full((5000, 5), 0.2)
    a, b = predictions(p, 1), predictions(p, 1)
    assert (a == b).all()
    counts = np.bincount(a, minlength=5) / len(a)
    assert np.all(np.abs(counts - 0.2) < 0.03)


@pytest.mark.parametrize("kind", ["stay", "random", "heuristic"])
def test_policies_see_only_the_window(cfg, kind):
    """Rule 7: scrambling every row beyond the view must not change any decision."""
    spec = {"name": kind, "kind": kind, "smoothing": 0.05, "seed": 3}
    rng = random.Random(0)
    cells = list(Cell)
    for level, s in random_states(cfg, range(3), per_level=40):
        cut = s.tick + cfg.view
        rows = list(level.rows[: cut + 1])
        rows += [tuple(rng.choice(cells) for _ in r) for r in level.rows[cut + 1 :]]
        other = replace(level, rows=tuple(rows))
        a = WindowPolicy(make_policy(spec, cfg), cfg).decide(level, s)
        b = WindowPolicy(make_policy(spec, cfg), cfg).decide(other, s)
        assert a.action == b.action and a.probs == b.probs


def test_probs_are_distributions(cfg):
    level, s = random_states(cfg, [5], per_level=1)[0]
    w = observe(level, s, cfg)
    for pol in (StayPolicy(cfg, 0.05), RandomPolicy(cfg, 0), HeuristicPolicy(cfg, 0.05)):
        p = pol.probs_batch([w, w])
        assert p.shape == (2, len(ACTIONS)) and np.allclose(p.sum(1), 1)


def test_heuristic_reflexes(cfg):
    # rows bottom-up; the runner starts in the middle lane
    for ahead, want in (("#^#", Action.DUCK), ("#_#", Action.JUMP), ("#.#", Action.STAY)):
        level = make_level(cfg, ["..."] + [ahead] + ["..."] * 12)
        d = WindowPolicy(HeuristicPolicy(cfg, 0.05), cfg).decide(level, play_start(cfg))
        assert d.action == want
    level = make_level(cfg, ["...", ".#.", "#.."] + ["..."] * 12)
    d = WindowPolicy(HeuristicPolicy(cfg, 0.05), cfg).decide(level, play_start(cfg))
    assert d.action == Action.RIGHT  # left lane is blocked on the row after


def play_start(cfg):
    from lanerunner.game.engine import initial_state

    return initial_state(cfg)


def test_turn_based_matches_episode_play(cfg):
    level = random_states(cfg, [7], per_level=1)[0][0]
    wp = WindowPolicy(HeuristicPolicy(cfg, 0.05), cfg)
    a = play_level(level, wp, cfg, realtime=False)
    b = play(level, wp, cfg)
    assert a.final == b.final


def test_realtime_slow_policy_loses_ticks_and_dies(cfg):
    """A wall 2 rows ahead in the middle lane. A fast heuristic dodges it; with 0.6 s of thinking
    (> 2 ticks at 4 ticks/s) the world runs on with `stay` and the runner hits the wall."""
    rows = ["...", "...", ".#."] + ["..."] * 12
    level = make_level(cfg, rows)
    wp = WindowPolicy(HeuristicPolicy(cfg, 0.05), cfg)
    fast = play_level(level, wp, cfg, realtime=True, latency_override_s=0.0)
    assert fast.final.alive and sum(fast.lost) == 0
    slow = play_level(level, wp, cfg, realtime=True, latency_override_s=0.6)
    assert not slow.final.alive and slow.lost[0] == 2
    s = slow.summary(level, cfg)
    assert s["death_cause"] == "wall" and s["mistake_stale"] is True


def test_closed_loop_deterministic_and_death_breakdown(cfg):
    pol = StayPolicy(cfg, 0.05)
    a = evaluate_closed_loop(pol, cfg, [11, 12], realtime=False)
    b = evaluate_closed_loop(pol, cfg, [11, 12], realtime=False)

    def strip(r):  # wall-clock latency is measured, so it differs between runs
        return {k: v for k, v in r["summary"].items() if not k.startswith("latency")}

    assert strip(a) == strip(b) and a["levels"] == b["levels"]
    s = a["summary"]
    n_dead = round(s["death_rate"] * s["n_levels"])
    assert sum(s["deaths_by_cause"].values()) == n_dead
    assert sum(s["deaths_by_mistake_tier"].values()) == n_dead


@pytest.mark.slow
def test_laya_zero_shot_outputs(cfg):
    pytest.importorskip("laya")
    level, s = random_states(cfg, [9], per_level=1)[0]
    w = observe(level, s, cfg)
    spec = {"name": "l", "kind": "laya", "rep": "r2", "model": "convaiinnovations/laya"}
    pol = make_policy({**spec, "device": "cpu", "batch_size": 2}, cfg)
    p = pol.probs_batch([w, w])
    assert p.shape == (2, 5) and np.allclose(p.sum(1), 1)
    d = pol.act(w)
    assert d.probs[int(d.action)] == max(d.probs)


@pytest.mark.slow
def test_token_count_matches_laya_build_sequence(cfg):
    """Our tokenizers-only counter (data build cap) == laya's own sequence builder."""
    pytest.importorskip("laya")
    from laya.common import build_sequence
    from transformers import PreTrainedTokenizerFast

    from lanerunner.game.rules import REPO_ROOT
    from lanerunner.obs.encode import QUESTION_ID, REPRESENTATIONS, question
    from lanerunner.obs.tokens import load_tokenizer, sequence_tokens

    tok_dir = REPO_ROOT / "vendor/laya-hf/tokenizer"
    if not tok_dir.exists():
        pytest.skip("vendor/laya-hf not present")
    hf = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    ours = load_tokenizer(str(tok_dir / "tokenizer.json"))
    q = question(cfg)[QUESTION_ID]
    lq = {"t": q["type"], "ins": q["instructions"], "crit": q["criteria"]}  # agent.py:1267
    for level, s in random_states(cfg, range(4), per_level=25):
        for render in REPRESENTATIONS.values():
            st = render(observe(level, s, cfg))
            assert len(build_sequence(hf, st, lq)[0]) == sequence_tokens(ours, st, q)


def test_window_planner_matches_full_planner_and_ignores_hidden_rows(cfg):
    """The System-2 racer sees only the window (rule 7) yet equals the H-step planner (H = V)."""
    from lanerunner.eval.policies import PlannerWindowPolicy
    from lanerunner.planner.search import plan

    pol = PlannerWindowPolicy(cfg)
    rng = random.Random(1)
    cells = list(Cell)
    for level, s in random_states(cfg, range(3), per_level=30):
        ref = plan(level, s, cfg)
        got = pol._plan(observe(level, s, cfg))
        assert got.values == ref.values and got.best == ref.best
        cut = s.tick + cfg.view
        rows = list(level.rows)
        for r in range(cut + 1, len(rows)):
            rows[r] = tuple(rng.choice(cells) for _ in rows[r])
        scrambled = replace(level, rows=tuple(rows))
        assert pol._plan(observe(scrambled, s, cfg)).values == ref.values


def test_worst_errors_rank_by_confidence_and_skip_correct_moves():
    from lanerunner.eval.worst import find_errors

    base = {"tier": "danger", "values": [[0, 0]] * 5, "fatal": [True, False, False, False, False]}
    recs = [
        {**base, "id": "a", "best": ["stay"]},  # model picks left (fatal) at 0.6
        {**base, "id": "b", "best": ["right"]},  # model picks right: correct, skipped
        {**base, "id": "c", "best": ["stay"]},  # model picks jump at 0.9
    ]
    p = np.array(
        [[0.6, 0.1, 0.1, 0.1, 0.1], [0.1, 0.6, 0.1, 0.1, 0.1], [0.025, 0.025, 0.9, 0.025, 0.025]]
    )
    top, counts = find_errors(recs, p, k=5)
    assert [e["id"] for e in top] == ["c", "a"]
    assert top[1]["fatal"] and not top[0]["fatal"]
    assert counts == {
        "n_states": 3,
        "n_errors": 2,
        "n_fatal_errors": 1,
        "n_errors_conf_ge_0.9": 1,
    }


def test_demo_timeline_marks_stale_ticks_and_uses_applied_latency(cfg):
    """0.6 s thinking at 4 t/s loses 2 ticks per decision: frames go stale, stale, fresh, ..."""
    from lanerunner.render.demo import timeline

    level = make_level(cfg, ["..."] * 12)
    wp = WindowPolicy(StayPolicy(cfg, smoothing=0.05), cfg)
    res = play_level(level, wp, cfg, realtime=True, latency_override_s=0.6)
    tl = timeline(res, cfg)
    assert len(tl) == len(res.steps) + 1 and tl[-1][1] is None
    assert [stale for _, _, stale in tl[:3]] == [True, True, False]
    assert all(d.latency_s == 0.6 for _, d, _ in tl[:-1])


def test_demo_timeline_shows_the_pose_held_on_each_row(cfg):
    """Duck at tick 0 lasts rows 1-2. The raw state after row 2 is RUN (timer spent), but the
    runner passed the row-2 gate ducking, so the displayed pose on row 2 must be DUCK."""
    from lanerunner.game.rules import Mode
    from lanerunner.planner.search import Decision
    from lanerunner.render.demo import timeline

    class DuckOnce:
        def act(self, w):
            return Decision(Action.DUCK if w.rows[1] == "^^^" else Action.STAY, None, None, 0.0)

    level = make_level(cfg, ["...", "...", "^^^"] + ["..."] * 10)
    res = play_level(level, WindowPolicy(DuckOnce(), cfg), cfg, realtime=False)
    assert res.final.alive
    raw = {st.tick: st for st, _ in res.steps}
    assert raw[2].mode == Mode.RUN  # what the replay used to draw on the gate row
    shown = {st.tick: st for st, _, _ in timeline(res, cfg)}
    assert shown[1].mode == Mode.DUCK and shown[2].mode == Mode.DUCK
    assert shown[3].mode == Mode.RUN
