"""Tests for calibration comparison and drift detection."""

import numpy as np
import pytest

from ds_calibrate_ml.consistency.comparison import calibration_drift, compare_calibration


def test_compare_three_models(perfectly_calibrated_binary, overconfident_binary):
    y_true1, y_prob1 = perfectly_calibrated_binary
    _, y_prob2 = overconfident_binary
    rng = np.random.default_rng(99)
    y_prob3 = rng.uniform(0, 1, 1000)

    models = {
        "calibrated": (y_true1, y_prob1),
        "overconfident": (y_true1, y_prob2),
        "random": (y_true1, y_prob3),
    }
    result = compare_calibration(models)

    assert set(result.keys()) == {"calibrated", "overconfident", "random"}
    for name in result:
        assert "ece" in result[name]
        assert "brier_score" in result[name]
        assert "log_loss" in result[name]


def test_validates_shared_test_set():
    y_true1 = np.array([0, 1, 1, 0])
    y_true2 = np.array([1, 0, 1, 0])
    y_prob = np.array([0.2, 0.8, 0.7, 0.3])

    models = {
        "model_a": (y_true1, y_prob),
        "model_b": (y_true2, y_prob),
    }
    with pytest.raises(ValueError, match="differs"):
        compare_calibration(models)


def test_calibrated_model_lower_ece(perfectly_calibrated_binary, overconfident_binary):
    y_true, y_prob_good = perfectly_calibrated_binary
    _, y_prob_bad = overconfident_binary

    models = {
        "good": (y_true, y_prob_good),
        "bad": (y_true, y_prob_bad),
    }
    result = compare_calibration(models)
    # Perfectly calibrated should have lower or equal ECE
    assert result["good"]["ece"] <= result["bad"]["ece"] + 0.01


def test_drift_detection():
    rng = np.random.default_rng(42)
    # Window 1: well calibrated
    y_true1 = (rng.uniform(0, 1, 500) < 0.5).astype(int)
    y_prob1 = np.where(y_true1, rng.uniform(0.4, 0.6, 500), rng.uniform(0.4, 0.6, 500))

    # Window 2: drifted (overconfident)
    y_true2 = (rng.uniform(0, 1, 500) < 0.5).astype(int)
    y_prob2 = np.where(y_true2, rng.uniform(0.8, 1.0, 500), rng.uniform(0.0, 0.2, 500))

    result = calibration_drift(
        [y_true1, y_true2],
        [y_prob1, y_prob2],
        window_labels=["Q1", "Q2"],
    )
    assert len(result["ece_per_window"]) == 2
    assert result["window_labels"] == ["Q1", "Q2"]
