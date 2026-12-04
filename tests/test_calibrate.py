"""Stage 5a: temperature helpers and laya's fitter on soft targets (no model weights)."""

import numpy as np
import pytest

from lanerunner.train.calibrate import softmax_t, temperature_sweep


def test_softmax_t_sharpens_and_keeps_argmax():
    z = np.array([[2.0, 1.0, 0.0, -1.0, 0.5]])
    p1, p_sharp, p_soft = softmax_t(z, 1.0), softmax_t(z, 0.5), softmax_t(z, 2.0)
    assert np.allclose(p1.sum(1), 1)
    assert p_sharp.max() > p1.max() > p_soft.max()
    assert p1.argmax() == p_sharp.argmax() == p_soft.argmax()


def test_tied_labels_cap_opt_confidence():
    # a model that matches a 2-way tied label exactly: its pick is always optimal (opt = 1),
    # but no temperature moves its top probability off 0.5, so opt-event ECE stays 0.5
    z = np.tile([3.0, 3.0, -2.0, -2.0, -2.0], (200, 1))
    gold = np.tile([0.5, 0.5, 0, 0, 0], (200, 1))
    rows = temperature_sweep(z, gold, [0.25, 1.0, 4.0], n_bins=15, prob_floor=1e-6, seed=0)
    assert all(r["opt"] == 1.0 for r in rows)
    assert rows[0]["ece"] == pytest.approx(0.5, abs=1e-3)


@pytest.mark.slow
def test_laya_fitter_recovers_known_temperature():
    from laya.calibrate import fit_temperature_map

    rng = np.random.default_rng(0)
    t_true = 1.7
    z = rng.normal(0, 2.5, (2500, 5)).astype(np.float32)
    target = softmax_t(z.astype(float), t_true).astype(np.float32)
    target /= target.sum(1, keepdims=True)
    fit = fit_temperature_map([(0, z[i], target[i], 5) for i in range(len(z))])
    assert fit["temperature_by_options"]["choice:3-5"] == pytest.approx(t_true, rel=0.02)
