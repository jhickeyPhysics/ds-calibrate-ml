"""Tests for calibration_summary."""

import numpy as np

from ds_calibrate_ml.metrics.summary import calibration_summary

EXPECTED_KEYS = {
    "ece",
    "ece_sweep",
    "smooth_ece",
    "mce",
    "brier_score",
    "brier_reliability",
    "brier_resolution",
    "brier_uncertainty",
    "log_loss",
    "n_samples",
}


def test_returns_all_keys(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    result = calibration_summary(y_true, y_prob)
    assert set(result.keys()) == EXPECTED_KEYS


def test_all_values_finite(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    result = calibration_summary(y_true, y_prob)
    for key, val in result.items():
        assert np.isfinite(val), f"{key} is not finite: {val}"


def test_n_samples(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    result = calibration_summary(y_true, y_prob)
    assert result["n_samples"] == len(y_true)
