"""Tests for Platt scaling calibrator."""

import warnings

import numpy as np
from scipy.stats import spearmanr

from ds_calibrate_ml.calibrators.platt import PlattScaling
from ds_calibrate_ml.metrics.ece import expected_calibration_error


def test_fits_without_error(overconfident_binary):
    y_true, y_prob = overconfident_binary
    cal = PlattScaling()
    cal.fit(y_prob, y_true)
    assert cal.A_ is not None
    assert cal.B_ is not None


def test_improves_ece(binary_logits):
    y_true, logits = binary_logits
    # Convert logits to bad probabilities (overconfident sigmoid)
    raw_probs = 1 / (1 + np.exp(-logits * 3))  # exaggerate confidence
    ece_before = expected_calibration_error(y_true, raw_probs)
    cal = PlattScaling()
    cal.fit(raw_probs, y_true)
    y_cal = cal.transform(raw_probs)
    ece_after = expected_calibration_error(y_true, y_cal)
    assert ece_after < ece_before


def test_get_params(overconfident_binary):
    y_true, y_prob = overconfident_binary
    cal = PlattScaling()
    cal.fit(y_prob, y_true)
    params = cal.get_params()
    assert isinstance(params["A"], float)
    assert isinstance(params["B"], float)


def test_valid_probabilities(overconfident_binary):
    y_true, y_prob = overconfident_binary
    cal = PlattScaling()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    assert np.all(y_cal > 0) and np.all(y_cal < 1)


def test_fit_transform_matches(overconfident_binary):
    y_true, y_prob = overconfident_binary
    cal1 = PlattScaling()
    cal1.fit(y_prob, y_true)
    y_cal1 = cal1.transform(y_prob)

    cal2 = PlattScaling()
    y_cal2 = cal2.fit_transform(y_prob, y_true)

    np.testing.assert_allclose(y_cal1, y_cal2)


def test_preserves_ranking(overconfident_binary):
    y_true, y_prob = overconfident_binary
    cal = PlattScaling()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    corr, _ = spearmanr(y_prob, y_cal)
    assert abs(corr) > 0.99


def test_small_data_warning():
    rng = np.random.default_rng(42)
    y_prob = rng.uniform(0, 1, 50)
    y_true = (rng.uniform(0, 1, 50) < y_prob).astype(int)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cal = PlattScaling()
        cal.fit(y_prob, y_true)
        assert any("PlattScaling" in str(wi.message) for wi in w)


def test_constant_scores():
    y_prob = np.full(100, 0.5)
    y_true = np.array([0] * 50 + [1] * 50)
    cal = PlattScaling()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    assert np.all(np.isfinite(y_cal))


def test_all_same_label():
    y_prob = np.linspace(0.1, 0.9, 100)
    y_true = np.ones(100, dtype=int)
    cal = PlattScaling()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    assert np.all(np.isfinite(y_cal))
