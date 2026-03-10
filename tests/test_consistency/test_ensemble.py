"""Tests for ensemble calibration strategies."""

import numpy as np

from ds_calibrate_ml.calibrators.isotonic import IsotonicCalibration
from ds_calibrate_ml.consistency.ensemble import (
    calibrate_then_ensemble,
    ensemble_then_calibrate,
)


def _make_ensemble_data(seed=42):
    rng = np.random.default_rng(seed)
    n = 1000
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    preds = {
        "model_a": np.clip(true_prob + rng.normal(0, 0.1, n), 0.001, 0.999),
        "model_b": np.clip(true_prob + rng.normal(0, 0.15, n), 0.001, 0.999),
        "model_c": np.clip(true_prob * 1.2 - 0.1, 0.001, 0.999),
    }
    return y_true, preds


def test_calibrate_then_ensemble_valid():
    y_true, preds = _make_ensemble_data()
    calibrators = {}
    for name, p in preds.items():
        cal = IsotonicCalibration()
        cal.fit(p, y_true)
        calibrators[name] = cal

    result = calibrate_then_ensemble(calibrators, preds)
    assert len(result) == 1000
    assert np.all(result >= 0) and np.all(result <= 1)


def test_ensemble_then_calibrate_valid():
    y_true, preds = _make_ensemble_data()
    cal, result = ensemble_then_calibrate(preds, y_true)
    assert len(result) == 1000
    assert np.all(result >= 0) and np.all(result <= 1)


def test_uniform_weights():
    y_true, preds = _make_ensemble_data()
    calibrators = {}
    for name, p in preds.items():
        cal = IsotonicCalibration()
        cal.fit(p, y_true)
        calibrators[name] = cal

    result = calibrate_then_ensemble(calibrators, preds)
    # Verify it's an average (manually compute)
    cal_preds = [calibrators[n].transform(preds[n]) for n in preds]
    expected = np.mean(cal_preds, axis=0)
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_custom_weights():
    y_true, preds = _make_ensemble_data()
    calibrators = {}
    for name, p in preds.items():
        cal = IsotonicCalibration()
        cal.fit(p, y_true)
        calibrators[name] = cal

    weights = {"model_a": 0.5, "model_b": 0.3, "model_c": 0.2}
    result = calibrate_then_ensemble(calibrators, preds, weights=weights)
    assert len(result) == 1000
    assert np.all(result >= 0) and np.all(result <= 1)
