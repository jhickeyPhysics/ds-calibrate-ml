"""Tests for histogram binning calibration."""

import numpy as np

from ds_calibrate_ml.calibrators.histogram import HistogramBinning
from ds_calibrate_ml.metrics.ece import expected_calibration_error


def test_improves_ece():
    rng = np.random.default_rng(42)
    n = 3000
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    y_prob = np.clip(true_prob + 0.15 * np.sin(4 * np.pi * true_prob), 0.001, 0.999)

    ece_before = expected_calibration_error(y_true, y_prob)
    cal = HistogramBinning(n_bins=15)
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    ece_after = expected_calibration_error(y_true, y_cal)
    assert ece_after < ece_before


def test_discrete_output():
    rng = np.random.default_rng(42)
    y_prob = rng.uniform(0, 1, 1000)
    y_true = (rng.uniform(0, 1, 1000) < y_prob).astype(int)
    cal = HistogramBinning(n_bins=10)
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    assert len(np.unique(y_cal)) <= 10


def test_quantile_equal_frequency():
    rng = np.random.default_rng(42)
    y_prob = rng.uniform(0, 1, 1000)
    y_true = (rng.uniform(0, 1, 1000) < y_prob).astype(int)
    cal = HistogramBinning(n_bins=10, strategy="quantile")
    cal.fit(y_prob, y_true)

    # Check bin counts are approximately equal
    bin_indices = np.digitize(y_prob, cal.bin_edges_[1:-1], right=False)
    counts = np.bincount(bin_indices, minlength=10)
    assert np.std(counts) < np.mean(counts) * 0.5


def test_get_params():
    rng = np.random.default_rng(42)
    y_prob = rng.uniform(0, 1, 500)
    y_true = (rng.uniform(0, 1, 500) < y_prob).astype(int)
    cal = HistogramBinning(n_bins=10)
    cal.fit(y_prob, y_true)
    params = cal.get_params()
    assert params["n_bins"] == 10
    assert len(params["bin_edges"]) == 11
    assert len(params["bin_values"]) == 10
