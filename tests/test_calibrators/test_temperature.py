"""Tests for temperature scaling calibrator."""

import numpy as np

from ds_calibrate_ml.calibrators.temperature import TemperatureScaling
from ds_calibrate_ml.metrics.ece import expected_calibration_error


def test_overconfident_logits_t_gt_1(multiclass_logits):
    y_true, logits = multiclass_logits
    # Make logits overconfident by scaling up
    logits_oc = logits * 3
    cal = TemperatureScaling()
    cal.fit(logits_oc, y_true)
    assert cal.temperature_ > 1.0


def test_underconfident_logits_t_lt_1(multiclass_logits):
    y_true, logits = multiclass_logits
    # Make logits underconfident by scaling down
    logits_uc = logits * 0.3
    cal = TemperatureScaling()
    cal.fit(logits_uc, y_true)
    assert cal.temperature_ < 1.0


def test_well_calibrated_t_near_1(multiclass_logits):
    y_true, logits = multiclass_logits
    cal = TemperatureScaling()
    cal.fit(logits, y_true)
    assert 0.5 < cal.temperature_ < 2.0


def test_accuracy_preserved(multiclass_logits):
    y_true, logits = multiclass_logits
    logits_oc = logits * 3
    cal = TemperatureScaling()
    cal.fit(logits_oc, y_true)
    probs = cal.transform(logits_oc)
    # argmax should be preserved
    original_preds = np.argmax(logits_oc, axis=1)
    calibrated_preds = np.argmax(probs, axis=1)
    np.testing.assert_array_equal(original_preds, calibrated_preds)


def test_ece_improves(multiclass_logits):
    y_true, logits = multiclass_logits
    logits_oc = logits * 3
    probs_before = np.exp(logits_oc) / np.exp(logits_oc).sum(axis=1, keepdims=True)
    ece_before = expected_calibration_error(y_true, probs_before)

    cal = TemperatureScaling()
    cal.fit(logits_oc, y_true)
    probs_after = cal.transform(logits_oc)
    ece_after = expected_calibration_error(y_true, probs_after)
    assert ece_after < ece_before


def test_valid_probabilities(multiclass_logits):
    y_true, logits = multiclass_logits
    cal = TemperatureScaling()
    cal.fit(logits, y_true)
    probs = cal.transform(logits)
    assert np.all(probs > 0) and np.all(probs < 1)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_binary_logits(binary_logits):
    y_true, logits = binary_logits
    cal = TemperatureScaling()
    cal.fit(logits, y_true)
    probs = cal.transform(logits)
    assert probs.ndim == 1
    assert np.all(probs > 0) and np.all(probs < 1)


def test_vector_scaling(multiclass_logits):
    y_true, logits = multiclass_logits
    cal = TemperatureScaling(mode="vector")
    cal.fit(logits, y_true)
    assert isinstance(cal.temperature_, np.ndarray)
    assert len(cal.temperature_) == 5
    probs = cal.transform(logits)
    assert np.all(probs > 0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_get_params(multiclass_logits):
    y_true, logits = multiclass_logits
    cal = TemperatureScaling()
    cal.fit(logits, y_true)
    params = cal.get_params()
    assert isinstance(params["temperature"], float)


def test_deterministic(multiclass_logits):
    y_true, logits = multiclass_logits
    cal = TemperatureScaling()
    cal.fit(logits, y_true)
    p1 = cal.transform(logits)
    p2 = cal.transform(logits)
    np.testing.assert_array_equal(p1, p2)


def test_uniform_logits():
    logits = np.zeros((100, 5))
    y_true = np.random.default_rng(42).integers(0, 5, 100)
    cal = TemperatureScaling()
    cal.fit(logits, y_true)
    probs = cal.transform(logits)
    np.testing.assert_allclose(probs, 0.2, atol=1e-6)
