"""Option-order check helpers (plan risk 5). Pure functions only; no model is loaded."""

import numpy as np

from lanerunner.eval.permutation import compare, opt_rate, orders, permuted_question
from lanerunner.game.rules import ACTION_NAMES
from lanerunner.obs.encode import QUESTION_ID, question


def test_permuted_question_reorders_only_criteria(cfg):
    q = question(cfg)
    order = list(ACTION_NAMES)[::-1]
    pq = permuted_question(q, order)
    assert list(pq[QUESTION_ID]["criteria"]) == order
    assert pq[QUESTION_ID]["criteria"] == q[QUESTION_ID]["criteria"]  # same content
    assert list(q[QUESTION_ID]["criteria"]) == list(ACTION_NAMES)  # original untouched


def test_orders_identity_first_and_distinct():
    os_ = orders(3, np.random.default_rng(0))
    assert os_[0] == list(ACTION_NAMES) and os_[1] == list(ACTION_NAMES)[::-1]
    assert len({tuple(o) for o in os_}) == 5


def test_compare_and_opt_rate():
    p = np.array([[0.7, 0.1, 0.1, 0.05, 0.05], [0.1, 0.6, 0.1, 0.1, 0.1]])
    assert compare(p, p) == {"argmax_agree": 1.0, "tv_mean": 0.0, "tv_max": 0.0}
    gold = np.array([[0.5, 0.5, 0, 0, 0], [1.0, 0, 0, 0, 0]])
    assert opt_rate(p, gold) == 0.5
