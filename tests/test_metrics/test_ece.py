"""Tests for ECE family of metrics."""

import numpy as np

from ds_calibrate_ml.metrics.ece import (
    classwise_ece,
    ece_sweep,
    expected_calibration_error,
    smooth_ece,
)


def test_perfectly_calibrated_low_ece(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    ece = expected_calibration_error(y_true, y_prob)
    assert ece < 0.05


def test_constant_prediction_at_base_rate():
    y_true = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1])
    base_rate = y_true.mean()
    y_prob = np.full_like(y_true, base_rate, dtype=float)
    ece = expected_calibration_error(y_true, y_prob)
    assert ece < 1e-10


def test_maximally_miscalibrated():
    y_true = np.zeros(100, dtype=int)
    y_prob = np.ones(100)
    ece = expected_calibration_error(y_true, y_prob)
    np.testing.assert_allclose(ece, 1.0, atol=0.01)


def test_uniform_vs_quantile_differ():
    rng = np.random.default_rng(123)
    # Skewed data: most predictions near 0
    y_prob = rng.beta(0.5, 2.0, 500)
    y_true = (rng.uniform(0, 1, 500) < y_prob).astype(int)
    ece_uniform = expected_calibration_error(y_true, y_prob, strategy="uniform")
    ece_quantile = expected_calibration_error(y_true, y_prob, strategy="quantile")
    assert ece_uniform != ece_quantile


def test_ece_sweep_returns_value(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    val = ece_sweep(y_true, y_prob)
    assert 0 <= val <= 1


def test_classwise_ece_multiclass(multiclass_logits):
    y_true, logits = multiclass_logits
    # Convert logits to probabilities
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    val = classwise_ece(y_true, probs)
    assert val >= 0
    assert np.isfinite(val)


def test_smooth_ece_nonneg(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    val = smooth_ece(y_true, y_prob)
    assert val >= 0
    assert np.isfinite(val)


def test_smooth_ece_multiclass(multiclass_logits):
    y_true, logits = multiclass_logits
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    val = smooth_ece(y_true, probs)
    assert val >= 0
    assert np.isfinite(val)


def test_ece_single_sample():
    ece = expected_calibration_error(np.array([1]), np.array([0.7]))
    assert np.isfinite(ece)


def test_ece_all_same_class():
    y_true = np.ones(50, dtype=int)
    y_prob = np.full(50, 0.8)
    ece = expected_calibration_error(y_true, y_prob)
    assert np.isfinite(ece)


def test_ece_multiclass_2d(multiclass_logits):
    y_true, logits = multiclass_logits
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    ece = expected_calibration_error(y_true, probs)
    assert 0 <= ece <= 1
