"""Tests for auto_calibrate and suggest_calibrator."""

import numpy as np

from ds_calibrate_ml.auto import auto_calibrate, suggest_calibrator
from ds_calibrate_ml.calibrators.beta import BetaCalibration
from ds_calibrate_ml.calibrators.isotonic import IsotonicCalibration
from ds_calibrate_ml.calibrators.platt import PlattScaling
from ds_calibrate_ml.calibrators.temperature import TemperatureScaling


def test_logits_selects_temperature(multiclass_logits):
    y_true, logits = multiclass_logits
    cal_class, _ = suggest_calibrator(len(y_true), input_type="logits")
    assert cal_class is TemperatureScaling


def test_small_data_selects_platt():
    cal_class, _ = suggest_calibrator(200, input_type="probabilities")
    assert cal_class is PlattScaling


def test_large_data_selects_isotonic():
    cal_class, _ = suggest_calibrator(2000, input_type="probabilities")
    assert cal_class is IsotonicCalibration


def test_nb_hint_selects_beta():
    cal_class, _ = suggest_calibrator(500, model_hint="naive_bayes")
    assert cal_class is BetaCalibration


def test_safe_strategy_selects_beta():
    cal_class, _ = suggest_calibrator(500, strategy="safe")
    assert cal_class is BetaCalibration


def test_fast_strategy_selects_platt():
    cal_class, _ = suggest_calibrator(500, strategy="fast")
    assert cal_class is PlattScaling


def test_return_info_keys(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    cal, info = auto_calibrate(y_prob, y_true, return_info=True)
    assert "method" in info
    assert "reason" in info
    assert "n_calibration" in info
    assert "ece_before" in info
    assert "ece_after" in info


def test_ece_improves():
    rng = np.random.default_rng(42)
    n = 2000
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    y_prob = np.clip(true_prob + 0.15 * np.sin(4 * np.pi * true_prob), 0.001, 0.999)

    _, info = auto_calibrate(y_prob, y_true, return_info=True)
    assert info["ece_after"] < info["ece_before"]


def test_suggest_matches_auto(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    cal_class, _ = suggest_calibrator(len(y_true), input_type="probabilities")
    cal, info = auto_calibrate(y_prob, y_true, return_info=True)
    assert info["method"] == cal_class.__name__


def test_tiny_data():
    rng = np.random.default_rng(42)
    y_prob = rng.uniform(0, 1, 50)
    y_true = (rng.uniform(0, 1, 50) < y_prob).astype(int)
    cal = auto_calibrate(y_prob, y_true)
    result = cal.transform(y_prob)
    assert np.all(np.isfinite(result))


def test_auto_with_logits(multiclass_logits):
    y_true, logits = multiclass_logits
    cal, info = auto_calibrate(logits, y_true, input_type="logits", return_info=True)
    assert info["method"] == "TemperatureScaling"
    assert np.isfinite(info["ece_before"])
    assert np.isfinite(info["ece_after"])
