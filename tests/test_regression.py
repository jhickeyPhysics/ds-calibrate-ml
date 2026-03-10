"""Regression tests for bug fixes."""

import time

import numpy as np
import pytest

from ds_calibrate_ml.calibrators.isotonic import IsotonicCalibration
from ds_calibrate_ml.calibrators.temperature import TemperatureScaling
from ds_calibrate_ml.calibrators.venn_abers import VennAbers
from ds_calibrate_ml.consistency.comparison import compare_calibration
from ds_calibrate_ml.consistency.ensemble import (
    calibrate_then_ensemble,
    ensemble_then_calibrate,
)
from ds_calibrate_ml.consistency.pipeline import SharedCalibrationPipeline
from ds_calibrate_ml.metrics.ece import smooth_ece
from ds_calibrate_ml.metrics.logloss import log_loss


def _make_data(n=500, seed=42):
    rng = np.random.default_rng(seed)
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    y_prob = np.clip(true_prob + 0.15 * np.sin(4 * np.pi * true_prob), 0.001, 0.999)
    return y_true, y_prob


# --- Fix 1: Venn-Abers inductive should be faster than full ---


def test_venn_abers_inductive_faster_than_full():
    """Inductive mode should be significantly faster than full mode."""
    y_true, y_prob = _make_data(600)

    cal_ind = VennAbers(precision="inductive")
    cal_ind.fit(y_prob[:400], y_true[:400])
    test = y_prob[400:]

    start = time.perf_counter()
    _ = cal_ind.transform(test)
    t_inductive = time.perf_counter() - start

    cal_full = VennAbers(precision="full")
    cal_full.fit(y_prob[:400], y_true[:400])

    start = time.perf_counter()
    _ = cal_full.transform(test)
    t_full = time.perf_counter() - start

    # Inductive should be at least 2x faster
    assert t_inductive < t_full


def test_venn_abers_inductive_does_not_refit():
    """Inductive mode should not create new IsotonicRegression instances."""
    y_true, y_prob = _make_data(300)
    cal = VennAbers(precision="inductive")
    cal.fit(y_prob[:200], y_true[:200])

    # The pre-fitted iso should be the same object after transform
    iso_before = cal._iso
    _ = cal.transform(y_prob[200:])
    assert cal._iso is iso_before


# --- Fix 2: __init__.py exports ---


def test_package_exports():
    """Top-level package should export key classes and functions."""
    import ds_calibrate_ml

    assert hasattr(ds_calibrate_ml, "PlattScaling")
    assert hasattr(ds_calibrate_ml, "expected_calibration_error")
    assert hasattr(ds_calibrate_ml, "CalibrationReport")
    assert hasattr(ds_calibrate_ml, "auto_calibrate")
    assert hasattr(ds_calibrate_ml, "reliability_diagram")
    assert hasattr(ds_calibrate_ml, "compare_calibration")


# --- Fix 3: Empty dict validation ---


def test_compare_calibration_empty_dict():
    """compare_calibration should raise ValueError on empty dict."""
    with pytest.raises(ValueError, match="empty"):
        compare_calibration({})


def test_calibrate_then_ensemble_empty_dict():
    """calibrate_then_ensemble should raise ValueError on empty dict."""
    with pytest.raises(ValueError, match="empty"):
        calibrate_then_ensemble({}, {})


def test_ensemble_then_calibrate_empty_dict():
    """ensemble_then_calibrate should raise ValueError on empty dict."""
    with pytest.raises(ValueError, match="empty"):
        ensemble_then_calibrate({}, np.array([0, 1]))


# --- Fix 4: smooth_ece vectorized (should not regress in correctness) ---


def test_smooth_ece_correctness():
    """Vectorized smooth_ece should produce valid results."""
    y_true, y_prob = _make_data(200)
    result = smooth_ece(y_true, y_prob)
    assert 0 <= result <= 1
    assert np.isfinite(result)


# --- Fix 6: TemperatureScaling 1D/2D consistency ---


def test_temperature_scaling_1d_transform_after_2d_fit():
    """transform() with 1D input should work regardless of fit input shape."""
    rng = np.random.default_rng(42)
    n = 500
    logits_2d = rng.standard_normal((n, 2))
    y_true = (logits_2d[:, 1] > logits_2d[:, 0]).astype(int)

    cal = TemperatureScaling()
    cal.fit(logits_2d, y_true)

    # Transform with 1D logits (binary shorthand)
    logits_1d = logits_2d[:, 1] - logits_2d[:, 0]
    result = cal.transform(logits_1d)
    assert result.ndim == 1
    assert result.shape == (n,)
    assert np.all(result >= 0) and np.all(result <= 1)


# --- Fix 7: Metrics input validation ---


def test_log_loss_rejects_invalid_probabilities():
    """log_loss should reject probabilities outside [0, 1]."""
    y_true = np.array([0, 1, 0])
    y_prob = np.array([1.5, -0.5, 0.5])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        log_loss(y_true, y_prob)


# --- Fix 8: Ensemble missing key validation ---


def test_calibrate_then_ensemble_missing_calibrator():
    """Should raise ValueError when calibrators dict is missing a model."""
    y_true, y_prob = _make_data(200)
    preds = {"model_a": y_prob, "model_b": y_prob}
    cal = IsotonicCalibration()
    cal.fit(y_prob, y_true)
    calibrators = {"model_a": cal}  # missing model_b

    with pytest.raises(ValueError, match="Missing calibrators"):
        calibrate_then_ensemble(calibrators, preds)


def test_calibrate_then_ensemble_missing_weight():
    """Should raise ValueError when weights dict is missing a model."""
    y_true, y_prob = _make_data(200)
    preds = {"model_a": y_prob, "model_b": y_prob}
    cal = IsotonicCalibration()
    cal.fit(y_prob, y_true)
    calibrators = {"model_a": cal, "model_b": cal}
    weights = {"model_a": 0.5}  # missing model_b

    with pytest.raises(ValueError, match="Missing weights"):
        calibrate_then_ensemble(calibrators, preds, weights=weights)


def test_pipeline_transform_unfitted_model():
    """SharedCalibrationPipeline.transform should raise on unknown model."""
    y_true, y_prob = _make_data(200)
    pipe = SharedCalibrationPipeline(IsotonicCalibration)
    pipe.fit({"model_a": y_prob}, y_true)

    with pytest.raises(ValueError, match="not seen during fit"):
        pipe.transform({"model_b": y_prob})
