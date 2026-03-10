"""Tests for beta calibration."""

import warnings

import numpy as np

from ds_calibrate_ml.calibrators.beta import BetaCalibration
from ds_calibrate_ml.calibrators.platt import PlattScaling
from ds_calibrate_ml.metrics.ece import expected_calibration_error


def test_improves_ece():
    rng = np.random.default_rng(42)
    n = 2000
    true_prob = rng.uniform(0.05, 0.95, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    # Make strongly overconfident
    y_prob = np.where(
        true_prob > 0.5,
        np.clip(true_prob * 1.4, 0, 0.999),
        np.clip(true_prob * 0.6, 0.001, 1),
    )
    ece_before = expected_calibration_error(y_true, y_prob)
    cal = BetaCalibration()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    ece_after = expected_calibration_error(y_true, y_cal)
    assert ece_after < ece_before


def test_preserves_calibration(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    ece_before = expected_calibration_error(y_true, y_prob)
    cal = BetaCalibration()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    ece_after = expected_calibration_error(y_true, y_cal)
    assert ece_after < ece_before + 0.02


def test_valid_probabilities(overconfident_binary):
    y_true, y_prob = overconfident_binary
    cal = BetaCalibration()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    assert np.all(y_cal > 0) and np.all(y_cal < 1)


def test_get_params(overconfident_binary):
    y_true, y_prob = overconfident_binary
    cal = BetaCalibration()
    cal.fit(y_prob, y_true)
    params = cal.get_params()
    assert isinstance(params["a"], float)
    assert isinstance(params["b"], float)
    assert isinstance(params["c"], float)


def test_beats_platt_on_inverse_sigmoid():
    rng = np.random.default_rng(42)
    n = 2000
    true_prob = rng.uniform(0.05, 0.95, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    # Inverse-sigmoid distortion (like Naive Bayes)
    logit_true = np.log(true_prob / (1 - true_prob))
    y_prob = 1 / (1 + np.exp(-logit_true * 0.3))  # Compress toward 0.5

    beta = BetaCalibration()
    beta.fit(y_prob, y_true)
    ece_beta = expected_calibration_error(y_true, beta.transform(y_prob))

    platt = PlattScaling()
    platt.fit(y_prob, y_true)
    ece_platt = expected_calibration_error(y_true, platt.transform(y_prob))

    assert ece_beta <= ece_platt + 0.01  # Beta should be at least as good


def test_boundary_probabilities():
    rng = np.random.default_rng(42)
    y_prob = np.array([1e-10, 0.5, 1 - 1e-10] * 100, dtype=float)
    y_true = rng.integers(0, 2, 300)
    cal = BetaCalibration()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    assert np.all(np.isfinite(y_cal))


def test_small_data_warning():
    rng = np.random.default_rng(42)
    y_prob = rng.uniform(0.1, 0.9, 50)
    y_true = (rng.uniform(0, 1, 50) < y_prob).astype(int)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cal = BetaCalibration()
        cal.fit(y_prob, y_true)
        assert any("BetaCalibration" in str(wi.message) for wi in w)
