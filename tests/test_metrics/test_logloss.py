"""Tests for log loss."""

import numpy as np

from ds_calibrate_ml.metrics.brier import brier_score
from ds_calibrate_ml.metrics.logloss import log_loss


def test_perfect_predictions_near_zero():
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([0.001, 0.999, 0.999, 0.001])
    val = log_loss(y_true, y_prob)
    assert val < 0.01


def test_handles_zero_and_one():
    y_true = np.array([0, 1])
    y_prob = np.array([0.0, 1.0])
    val = log_loss(y_true, y_prob)
    assert np.isfinite(val)


def test_logloss_gt_brier_confident_wrong():
    y_true = np.array([0, 0, 0, 0, 0])
    y_prob = np.array([0.99, 0.95, 0.98, 0.97, 0.96])
    ll = log_loss(y_true, y_prob)
    bs = brier_score(y_true, y_prob)
    assert ll > bs
