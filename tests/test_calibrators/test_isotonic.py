"""Tests for isotonic regression calibration."""

import warnings

import numpy as np

from ds_calibrate_ml.calibrators.isotonic import IsotonicCalibration
from ds_calibrate_ml.calibrators.platt import PlattScaling
from ds_calibrate_ml.metrics.ece import expected_calibration_error


def test_improves_ece(overconfident_binary):
    y_true, y_prob = overconfident_binary
    ece_before = expected_calibration_error(y_true, y_prob)
    cal = IsotonicCalibration()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    ece_after = expected_calibration_error(y_true, y_cal)
    assert ece_after < ece_before


def test_preserves_good_calibration(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    ece_before = expected_calibration_error(y_true, y_prob)
    cal = IsotonicCalibration()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    ece_after = expected_calibration_error(y_true, y_cal)
    # Should not worsen significantly
    assert ece_after < ece_before + 0.02


def test_valid_output(overconfident_binary):
    y_true, y_prob = overconfident_binary
    cal = IsotonicCalibration()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    assert np.all(y_cal >= 0) and np.all(y_cal <= 1)


def test_monotonicity(overconfident_binary):
    y_true, y_prob = overconfident_binary
    cal = IsotonicCalibration()
    cal.fit(y_prob, y_true)
    sorted_scores = np.sort(y_prob)
    y_cal = cal.transform(sorted_scores)
    assert np.all(np.diff(y_cal) >= -1e-10)


def test_warning_small_data():
    rng = np.random.default_rng(42)
    y_prob = rng.uniform(0, 1, 100)
    y_true = (rng.uniform(0, 1, 100) < y_prob).astype(int)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cal = IsotonicCalibration()
        cal.fit(y_prob, y_true)
        assert any("IsotonicCalibration" in str(wi.message) for wi in w)


def test_no_warning_sufficient_data(overconfident_binary):
    y_true, y_prob = overconfident_binary
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cal = IsotonicCalibration()
        cal.fit(y_prob, y_true)
        assert not any("IsotonicCalibration" in str(wi.message) for wi in w)


def test_out_of_bounds_clip(overconfident_binary):
    y_true, y_prob = overconfident_binary
    cal = IsotonicCalibration(out_of_bounds="clip")
    cal.fit(y_prob, y_true)
    # Test with values outside training range
    extreme = np.array([-0.5, 1.5])
    y_cal = cal.transform(extreme)
    assert np.all(y_cal >= 0) and np.all(y_cal <= 1)


def test_get_params(overconfident_binary):
    y_true, y_prob = overconfident_binary
    cal = IsotonicCalibration()
    cal.fit(y_prob, y_true)
    params = cal.get_params()
    assert isinstance(params["n_train"], int)
    assert isinstance(params["n_breakpoints"], int)
    assert params["n_train"] == 1000


def test_outperforms_platt_on_complex_distortion():
    rng = np.random.default_rng(42)
    n = 2000
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    # Non-sigmoid distortion: sinusoidal
    y_prob = np.clip(true_prob + 0.15 * np.sin(4 * np.pi * true_prob), 0.001, 0.999)

    iso = IsotonicCalibration()
    iso.fit(y_prob, y_true)
    ece_iso = expected_calibration_error(y_true, iso.transform(y_prob))

    platt = PlattScaling()
    platt.fit(y_prob, y_true)
    ece_platt = expected_calibration_error(y_true, platt.transform(y_prob))

    assert ece_iso < ece_platt


def test_duplicate_scores():
    y_prob = np.array([0.5] * 50 + [0.8] * 50, dtype=float)
    y_true = np.array([0] * 25 + [1] * 25 + [0] * 10 + [1] * 40, dtype=int)
    cal = IsotonicCalibration()
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    assert np.all(np.isfinite(y_cal))
