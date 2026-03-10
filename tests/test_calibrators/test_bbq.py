"""Tests for BBQ (Bayesian Binning into Quantiles)."""

import numpy as np

from ds_calibrate_ml.calibrators.histogram import BBQ, HistogramBinning
from ds_calibrate_ml.metrics.ece import expected_calibration_error


def test_improves_ece():
    rng = np.random.default_rng(42)
    n = 2000
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    y_prob = np.clip(true_prob + 0.15 * np.sin(4 * np.pi * true_prob), 0.001, 0.999)

    ece_before = expected_calibration_error(y_true, y_prob)
    cal = BBQ(max_bins=20)
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    ece_after = expected_calibration_error(y_true, y_cal)
    assert ece_after < ece_before


def test_outperforms_single_histogram():
    rng = np.random.default_rng(42)
    n = 2000
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    y_prob = np.clip(true_prob + 0.2 * np.sin(6 * np.pi * true_prob), 0.001, 0.999)

    bbq = BBQ(max_bins=20)
    bbq.fit(y_prob, y_true)
    ece_bbq = expected_calibration_error(y_true, bbq.transform(y_prob))

    hist = HistogramBinning(n_bins=10)
    hist.fit(y_prob, y_true)
    ece_hist = expected_calibration_error(y_true, hist.transform(y_prob))

    # BBQ should be at least competitive
    assert ece_bbq <= ece_hist + 0.01


def test_weights_sum_to_one():
    rng = np.random.default_rng(42)
    y_prob = rng.uniform(0, 1, 500)
    y_true = (rng.uniform(0, 1, 500) < y_prob).astype(int)
    cal = BBQ(max_bins=10)
    cal.fit(y_prob, y_true)
    np.testing.assert_allclose(cal.weights_.sum(), 1.0, atol=1e-10)


def test_fewer_models_with_small_max_bins():
    rng = np.random.default_rng(42)
    y_prob = rng.uniform(0, 1, 500)
    y_true = (rng.uniform(0, 1, 500) < y_prob).astype(int)

    bbq5 = BBQ(max_bins=5)
    bbq5.fit(y_prob, y_true)
    bbq20 = BBQ(max_bins=20)
    bbq20.fit(y_prob, y_true)

    assert len(bbq5.models_) < len(bbq20.models_)


def test_valid_output():
    rng = np.random.default_rng(42)
    y_prob = rng.uniform(0, 1, 500)
    y_true = (rng.uniform(0, 1, 500) < y_prob).astype(int)
    cal = BBQ(max_bins=10)
    cal.fit(y_prob, y_true)
    y_cal = cal.transform(y_prob)
    assert np.all(y_cal >= 0) and np.all(y_cal <= 1)
