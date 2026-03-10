"""Tests for Maximum Calibration Error."""

import numpy as np

from ds_calibrate_ml.metrics.ece import expected_calibration_error
from ds_calibrate_ml.metrics.mce import maximum_calibration_error


def test_mce_geq_ece(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    ece = expected_calibration_error(y_true, y_prob)
    mce = maximum_calibration_error(y_true, y_prob)
    assert mce >= ece - 1e-10


def test_perfectly_calibrated_low_mce(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    mce = maximum_calibration_error(y_true, y_prob)
    assert mce < 0.1


def test_mce_overconfident(overconfident_binary):
    y_true, y_prob = overconfident_binary
    mce = maximum_calibration_error(y_true, y_prob)
    assert 0 <= mce <= 1
    assert np.isfinite(mce)
