"""Tests for Dirichlet calibration."""

import numpy as np

from ds_calibrate_ml.calibrators.beta import DirichletCalibration
from ds_calibrate_ml.metrics.ece import expected_calibration_error


def _logits_to_probs(logits):
    exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def test_improves_ece(multiclass_logits):
    y_true, logits = multiclass_logits
    probs = _logits_to_probs(logits)
    ece_before = expected_calibration_error(y_true, probs)

    cal = DirichletCalibration()
    cal.fit(probs, y_true)
    probs_cal = cal.transform(probs)
    ece_after = expected_calibration_error(y_true, probs_cal)
    assert ece_after < ece_before + 0.01


def test_valid_output(multiclass_logits):
    y_true, logits = multiclass_logits
    probs = _logits_to_probs(logits)
    cal = DirichletCalibration()
    cal.fit(probs, y_true)
    probs_cal = cal.transform(probs)
    assert np.all(probs_cal >= 0)
    np.testing.assert_allclose(probs_cal.sum(axis=1), 1.0, atol=1e-6)


def test_odir_regularization(multiclass_logits):
    y_true, logits = multiclass_logits
    probs = _logits_to_probs(logits)
    cal = DirichletCalibration(reg_lambda=10.0)
    cal.fit(probs, y_true)
    # With high regularization, off-diagonal should be near zero
    k = probs.shape[1]
    off_diag = cal.W_[~np.eye(k, dtype=bool)]
    assert np.max(np.abs(off_diag)) < 1.0
    assert np.max(np.abs(cal.b_)) < 1.0


def test_get_params(multiclass_logits):
    y_true, logits = multiclass_logits
    probs = _logits_to_probs(logits)
    cal = DirichletCalibration()
    cal.fit(probs, y_true)
    params = cal.get_params()
    assert params["W"].shape == (5, 5)
    assert params["b"].shape == (5,)


def test_handles_10_classes():
    rng = np.random.default_rng(42)
    n, k = 500, 10
    logits = rng.standard_normal((n, k))
    probs = _logits_to_probs(logits)
    y_true = np.array([rng.choice(k, p=p) for p in probs])
    cal = DirichletCalibration()
    cal.fit(probs, y_true)
    probs_cal = cal.transform(probs)
    assert probs_cal.shape == (n, k)
    np.testing.assert_allclose(probs_cal.sum(axis=1), 1.0, atol=1e-6)
