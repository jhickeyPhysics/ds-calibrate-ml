"""Tests for Venn-Abers calibration."""

import numpy as np

from ds_calibrate_ml.calibrators.venn_abers import VennAbers
from ds_calibrate_ml.metrics.ece import expected_calibration_error


def _make_data(n=500, seed=42):
    rng = np.random.default_rng(seed)
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    y_prob = np.clip(true_prob + 0.15 * np.sin(4 * np.pi * true_prob), 0.001, 0.999)
    return y_true, y_prob


def test_interval_valid():
    y_true, y_prob = _make_data(300)
    cal = VennAbers()
    cal.fit(y_prob[:200], y_true[:200])
    intervals = cal.transform_interval(y_prob[200:])
    assert np.all(intervals[:, 0] <= intervals[:, 1] + 1e-10)


def test_interval_contains_point():
    y_true, y_prob = _make_data(300)
    cal = VennAbers()
    cal.fit(y_prob[:200], y_true[:200])
    test_scores = y_prob[200:]
    intervals = cal.transform_interval(test_scores)
    points = cal.transform(test_scores)
    assert np.all(points >= intervals[:, 0] - 1e-10)
    assert np.all(points <= intervals[:, 1] + 1e-10)


def test_point_predictions_valid():
    y_true, y_prob = _make_data(300)
    cal = VennAbers()
    cal.fit(y_prob[:200], y_true[:200])
    points = cal.transform(y_prob[200:])
    assert np.all(points >= 0) and np.all(points <= 1)


def test_wider_intervals_with_less_data():
    y_true, y_prob = _make_data(500)
    test = y_prob[400:]

    cal_small = VennAbers()
    cal_small.fit(y_prob[:50], y_true[:50])
    intervals_small = cal_small.transform_interval(test)

    cal_large = VennAbers()
    cal_large.fit(y_prob[:400], y_true[:400])
    intervals_large = cal_large.transform_interval(test)

    width_small = np.mean(intervals_small[:, 1] - intervals_small[:, 0])
    width_large = np.mean(intervals_large[:, 1] - intervals_large[:, 0])
    assert width_small > width_large


def test_improves_ece():
    y_true, y_prob = _make_data(1000)
    ece_before = expected_calibration_error(y_true[500:], y_prob[500:])
    cal = VennAbers()
    cal.fit(y_prob[:500], y_true[:500])
    y_cal = cal.transform(y_prob[500:])
    ece_after = expected_calibration_error(y_true[500:], y_cal)
    assert ece_after < ece_before


def test_get_params():
    y_true, y_prob = _make_data(200)
    cal = VennAbers()
    cal.fit(y_prob, y_true)
    params = cal.get_params()
    assert params["n_calibration"] == 200
    assert params["precision"] == "inductive"


def test_out_of_range():
    y_true, y_prob = _make_data(300)
    cal = VennAbers()
    cal.fit(y_prob[:200], y_true[:200])
    extreme = np.array([-0.5, 1.5])
    intervals = cal.transform_interval(extreme)
    assert np.all(np.isfinite(intervals))
    assert np.all(intervals >= 0) and np.all(intervals <= 1)
