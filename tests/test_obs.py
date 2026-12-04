import json
import random
from dataclasses import replace

import pytest
from conftest import random_states

from lanerunner.data.items import build_row
from lanerunner.game.engine import all_poses
from lanerunner.game.episode import play
from lanerunner.game.levels import generate_level
from lanerunner.game.rules import ACTION_NAMES, ACTIONS, REPO_ROOT, Cell, GameConfig, Mode
from lanerunner.obs.encode import QUESTION_ID, REPRESENTATIONS, question
from lanerunner.obs.tokens import load_tokenizer, sequence_tokens
from lanerunner.obs.window import Window, WindowPolicy, observe
from lanerunner.planner.search import Decision

TOKENIZER = REPO_ROOT / "vendor/laya-hf/tokenizer/tokenizer.json"
MAX_TOKENS = 300  # docs/00_plan.md; also configs/data/stage2.yaml max_tokens


def _scramble_beyond(level, row, rng):
    """Same level up to `row`, random cells after it (the hidden future)."""
    cells = list(Cell)
    rows = list(level.rows[: row + 1])
    rows += [tuple(rng.choice(cells) for _ in r) for r in level.rows[row + 1 :]]
    return replace(level, rows=tuple(rows))


def _inputs(level, s, cfg):
    rec = {"id": "x", "window": observe(level, s, cfg).to_dict(), "probs": [0.2] * 5}
    return [json.dumps(build_row(rec, rep, cfg)["state"]) for rep in REPRESENTATIONS]


def test_model_inputs_ignore_rows_beyond_the_view(cfg):
    """Rule 7: R1/R2 depend only on rows tick+1..tick+V."""
    rng = random.Random(0)
    for level, s in random_states(cfg, range(3), per_level=40):
        other = _scramble_beyond(level, s.tick + cfg.view, rng)
        assert _inputs(level, s, cfg) == _inputs(other, s, cfg)


def test_last_visible_row_is_part_of_the_input(cfg):
    """Sensitivity check for the test above: changing row tick+V does change the input."""
    level = generate_level(0, cfg)
    s = play(level, _Stay(), cfg).states[0]
    rows = list(level.rows)
    rows[s.tick + cfg.view] = (Cell.WALL, Cell.EMPTY, Cell.EMPTY)
    other = replace(level, rows=tuple(rows))
    assert all(a != b for a, b in zip(_inputs(level, s, cfg), _inputs(other, s, cfg), strict=True))


class _Stay:
    def decide(self, level, state):
        return Decision(ACTIONS[-1])


class _Recorder:
    def __init__(self):
        self.seen = []

    def act(self, window):
        self.seen.append(window)
        return Decision(ACTIONS[-1])


def test_window_policy_passes_only_the_window(cfg):
    level = generate_level(1, cfg)
    rec = _Recorder()
    play(level, WindowPolicy(rec, cfg), cfg)
    assert rec.seen and all(type(w) is Window and len(w.rows) == cfg.view for w in rec.seen)


@pytest.mark.parametrize("rep", sorted(REPRESENTATIONS))
def test_representations_encode_lane_mode_and_timer(rep):
    cfg = GameConfig.from_yaml(overrides={"jump_ticks": 3, "duck_ticks": 3})  # timers 1 and 2
    rows = ("...",) * cfg.view
    texts = set()
    poses = all_poses(cfg)
    for lane, mode, timer in poses:
        w = Window(rows, lane, mode, timer, cfg.n_lanes, 4.0)
        texts.add(json.dumps(REPRESENTATIONS[rep](w)))
    assert len(texts) == len(poses)


def test_question_options_are_the_actions_in_order(cfg):
    q = question(cfg)[QUESTION_ID]
    assert q["type"] == "choice" and list(q["criteria"]) == list(ACTION_NAMES)


@pytest.mark.skipif(not TOKENIZER.exists(), reason="vendor tokenizer not downloaded")
def test_worst_case_sequence_fits_the_token_budget(cfg):
    """Every cell filled with a distinct hazard (denser than the generator can make), all poses,
    a two-digit speed: both representations stay within the budget."""
    tok = load_tokenizer(str(TOKENIZER))
    q = question(cfg)[QUESTION_ID]
    rows = ("#_^", "o^_", "_o#") * 3 + ("_^#",)
    for lane, mode, timer in all_poses(cfg) + [(1, Mode.AIR, 2), (1, Mode.DUCK, 2)]:
        w = Window(rows, lane, mode, timer, cfg.n_lanes, 19.5)
        for f in REPRESENTATIONS.values():
            assert sequence_tokens(tok, f(w), q) <= MAX_TOKENS
