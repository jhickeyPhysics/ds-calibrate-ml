"""Tests for Brier score and Murphy decomposition."""

import numpy as np

from ds_calibrate_ml.metrics.brier import brier_decomposition, brier_score


def test_perfect_predictions_brier_zero():
    y_true = np.array([0, 1, 1, 0, 1])
    y_prob = np.array([0.0, 1.0, 1.0, 0.0, 1.0])
    assert brier_score(y_true, y_prob) == 0.0


def test_worst_predictions_brier_one():
    y_true = np.array([0, 1, 1, 0, 1])
    y_prob = np.array([1.0, 0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(brier_score(y_true, y_prob), 1.0)


def test_constant_half_balanced():
    n = 1000
    y_true = np.array([0] * 500 + [1] * 500)
    y_prob = np.full(n, 0.5)
    np.testing.assert_allclose(brier_score(y_true, y_prob), 0.25)


def test_murphy_decomposition_sums(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    decomp = brier_decomposition(y_true, y_prob)
    reconstructed = decomp.reliability - decomp.resolution + decomp.uncertainty
    np.testing.assert_allclose(reconstructed, decomp.brier_score, atol=1e-2)


def test_rel_near_zero_calibrated(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    decomp = brier_decomposition(y_true, y_prob)
    assert decomp.reliability < 0.01


def test_unc_depends_only_on_base_rate():
    y_true = np.array([0, 0, 1, 1, 1])
    y_prob1 = np.array([0.1, 0.2, 0.8, 0.9, 0.7])
    y_prob2 = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    d1 = brier_decomposition(y_true, y_prob1)
    d2 = brier_decomposition(y_true, y_prob2)
    np.testing.assert_allclose(d1.uncertainty, d2.uncertainty)
