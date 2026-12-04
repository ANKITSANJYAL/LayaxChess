"""Stage 5b: DAgger rollouts give the model only visible windows; the planner labels its states."""

from dataclasses import replace

import numpy as np

from lanerunner.data.dagger import model_rollouts, summarize
from lanerunner.data.rollout import TIERS
from lanerunner.obs.window import Window


class _StubModel:
    """Always prefers 'stay' (index 4): makes mistakes, so respawns and fatal picks happen."""

    def __init__(self):
        self.seen: list[Window] = []

    def probs_batch(self, windows):
        self.seen += windows
        return np.tile([0.1, 0.1, 0.1, 0.1, 0.6], (len(windows), 1))


def test_dagger_model_sees_only_windows_and_states_are_planner_labelled(cfg):
    small = replace(cfg, level_rows=40)
    stub = _StubModel()
    recs, stats = model_rollouts(stub, [400000, 400001, 400002], small, 0.5, 0, batch_levels=2)
    assert stub.seen and all(isinstance(w, Window) for w in stub.seen)  # rule 7
    seen = set(stub.seen)
    for r in recs:  # every stored state is one the model was shown, labelled by the planner
        assert Window.from_dict(r["window"]) in seen
        assert abs(sum(r["probs"]) - 1) < 1e-6 and r["tier"] in TIERS
    assert sum(s["decisions"] for s in stats) == len(stub.seen)
    m = summarize(recs, stats)
    assert m["deaths_per_level"] > 0  # always-stay dies, and play continues after respawn
    assert all(s["decisions"] == s["rows"] for s in stats)
