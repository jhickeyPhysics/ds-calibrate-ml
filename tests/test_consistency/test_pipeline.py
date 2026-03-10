"""Tests for SharedCalibrationPipeline."""

import numpy as np

from ds_calibrate_ml.calibrators.isotonic import IsotonicCalibration
from ds_calibrate_ml.consistency.pipeline import SharedCalibrationPipeline


def test_fit_and_transform(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    rng = np.random.default_rng(99)

    preds = {
        "model_a": y_prob,
        "model_b": np.clip(y_prob + rng.normal(0, 0.1, 1000), 0.001, 0.999),
        "model_c": np.clip(y_prob * 0.8 + 0.1, 0.001, 0.999),
    }

    pipeline = SharedCalibrationPipeline(IsotonicCalibration)
    pipeline.fit(preds, y_true)
    calibrated = pipeline.transform(preds)

    assert set(calibrated.keys()) == {"model_a", "model_b", "model_c"}
    for name in calibrated:
        assert len(calibrated[name]) == 1000
        assert np.all(calibrated[name] >= 0) and np.all(calibrated[name] <= 1)


def test_compare_returns_metrics(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    rng = np.random.default_rng(99)

    preds = {
        "model_a": y_prob,
        "model_b": np.clip(y_prob + rng.normal(0, 0.1, 1000), 0.001, 0.999),
    }

    pipeline = SharedCalibrationPipeline(IsotonicCalibration)
    pipeline.fit(preds, y_true)
    result = pipeline.compare(preds, y_true)

    assert "model_a" in result
    assert "model_b" in result
    assert "ece" in result["model_a"]
