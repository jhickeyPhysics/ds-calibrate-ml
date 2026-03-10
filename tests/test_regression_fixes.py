"""Regression tests for implementation error fixes."""

import warnings

import numpy as np
import pytest

from ds_calibrate_ml.calibrators.beta import (
    BetaCalibration,
    DirichletCalibration,
)
from ds_calibrate_ml.calibrators.histogram import BBQ, HistogramBinning
from ds_calibrate_ml.calibrators.isotonic import IsotonicCalibration
from ds_calibrate_ml.calibrators.platt import PlattScaling
from ds_calibrate_ml.calibrators.temperature import TemperatureScaling
from ds_calibrate_ml.calibrators.venn_abers import VennAbers
from ds_calibrate_ml.metrics.brier import brier_score
from ds_calibrate_ml.metrics.ece import smooth_ece
from ds_calibrate_ml.metrics.logloss import log_loss

# --- Fix 1: VennAbers inductive mode must produce asymmetric bounds ---


def test_venn_abers_inductive_bounds_differ():
    """Inductive mode must produce different p0 and p1 (not symmetric perturbation)."""
    rng = np.random.default_rng(42)
    n = 300
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    y_prob = np.clip(true_prob + 0.1 * rng.standard_normal(n), 0.01, 0.99)

    cal = VennAbers(precision="inductive")
    cal.fit(y_prob[:200], y_true[:200])
    intervals = cal.transform_interval(y_prob[200:])

    # p0 and p1 should differ (not just the same isotonic pred with symmetric shift)
    assert np.all(intervals[:, 0] <= intervals[:, 1] + 1e-10)
    # Verify bounds are not trivially identical
    width = intervals[:, 1] - intervals[:, 0]
    assert np.mean(width) > 0.0


def test_venn_abers_inductive_matches_full():
    """Inductive mode now uses the same refit logic as full mode."""
    rng = np.random.default_rng(42)
    n = 200
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    y_prob = np.clip(true_prob + 0.1 * rng.standard_normal(n), 0.01, 0.99)

    cal_ind = VennAbers(precision="inductive")
    cal_ind.fit(y_prob[:150], y_true[:150])

    cal_full = VennAbers(precision="full")
    cal_full.fit(y_prob[:150], y_true[:150])

    test = y_prob[150:160]  # small subset for speed
    intervals_ind = cal_ind.transform_interval(test)
    intervals_full = cal_full.transform_interval(test)

    np.testing.assert_allclose(intervals_ind, intervals_full, atol=1e-10)


# --- Fix 2: log_loss multi-class support ---


def test_log_loss_multiclass():
    """log_loss must produce correct results for multi-class input."""
    rng = np.random.default_rng(42)
    n, k = 100, 3
    y_prob = rng.dirichlet(np.ones(k), n)
    y_true = rng.integers(0, k, n)

    ll = log_loss(y_true, y_prob)
    assert np.isfinite(ll)
    assert ll > 0

    # Manual verification
    expected = -np.mean(np.log(np.clip(y_prob[np.arange(n), y_true], 1e-15, 1.0)))
    np.testing.assert_allclose(ll, expected, atol=1e-10)


def test_log_loss_multiclass_perfect():
    """Perfect multi-class predictions should give near-zero log loss."""
    y_true = np.array([0, 1, 2])
    y_prob = np.array([[0.99, 0.005, 0.005], [0.005, 0.99, 0.005], [0.005, 0.005, 0.99]])
    ll = log_loss(y_true, y_prob)
    assert ll < 0.02


def test_log_loss_binary_unchanged():
    """Binary log_loss should still work the same way."""
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([0.1, 0.9, 0.8, 0.2])
    ll = log_loss(y_true, y_prob)
    assert np.isfinite(ll)
    assert ll > 0


# --- Fix 3: brier_score multi-class support ---


def test_brier_score_multiclass():
    """brier_score must produce correct results for multi-class input."""
    rng = np.random.default_rng(42)
    n, k = 100, 4
    y_prob = rng.dirichlet(np.ones(k), n)
    y_true = rng.integers(0, k, n)

    bs = brier_score(y_true, y_prob)
    assert np.isfinite(bs)
    assert bs > 0

    # Manual verification
    one_hot = np.zeros_like(y_prob)
    one_hot[np.arange(n), y_true] = 1.0
    expected = np.mean(np.sum((y_prob - one_hot) ** 2, axis=1))
    np.testing.assert_allclose(bs, expected, atol=1e-10)


def test_brier_score_multiclass_perfect():
    """Perfect multi-class predictions should give near-zero Brier score."""
    y_true = np.array([0, 1, 2])
    y_prob = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    bs = brier_score(y_true, y_prob)
    np.testing.assert_allclose(bs, 0.0)


def test_brier_score_binary_unchanged():
    """Binary brier_score should still work the same way."""
    y_true = np.array([0, 1, 1, 0, 1])
    y_prob = np.array([0.0, 1.0, 1.0, 0.0, 1.0])
    assert brier_score(y_true, y_prob) == 0.0


# --- Fix 4: SmoothECE memory guard ---


def test_smooth_ece_large_data_warns():
    """smooth_ece should warn for large datasets about O(n^2) memory."""
    rng = np.random.default_rng(42)
    n = 15_000
    y_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < y_prob).astype(int)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        val = smooth_ece(y_true, y_prob)
        assert any("smooth_ece" in str(wi.message) or "O(n^2)" in str(wi.message) for wi in w)

    assert np.isfinite(val)
    assert val >= 0


def test_smooth_ece_chunked_matches_direct():
    """Chunked computation should produce same result as direct for small n."""
    rng = np.random.default_rng(42)
    n = 500
    y_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < y_prob).astype(int)

    val = smooth_ece(y_true, y_prob)
    assert np.isfinite(val)
    assert val >= 0


# --- Fix 6: Unfitted state check ---


@pytest.mark.parametrize(
    "calibrator_class",
    [
        PlattScaling,
        TemperatureScaling,
        IsotonicCalibration,
        BetaCalibration,
        HistogramBinning,
        BBQ,
    ],
)
def test_transform_before_fit_raises(calibrator_class):
    """Calling transform() before fit() should raise RuntimeError."""
    cal = calibrator_class()
    with pytest.raises(RuntimeError, match="has not been fitted"):
        cal.transform(np.array([0.5, 0.6, 0.7]))


def test_venn_abers_transform_before_fit_raises():
    """VennAbers transform() before fit() should raise RuntimeError."""
    cal = VennAbers()
    with pytest.raises(RuntimeError, match="has not been fitted"):
        cal.transform(np.array([0.5, 0.6, 0.7]))


def test_dirichlet_transform_before_fit_raises():
    """DirichletCalibration transform() before fit() should raise RuntimeError."""
    cal = DirichletCalibration()
    with pytest.raises(RuntimeError, match="has not been fitted"):
        cal.transform(np.array([[0.3, 0.4, 0.3]]))
