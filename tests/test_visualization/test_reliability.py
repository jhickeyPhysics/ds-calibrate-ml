"""Tests for reliability diagram visualization."""

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pytest

from ds_calibrate_ml.metrics._binning import compute_bins
from ds_calibrate_ml.visualization.reliability import (
    reliability_diagram,
    reliability_diagram_comparison,
)


@pytest.fixture(autouse=True)
def close_figures():
    """Close all matplotlib figures after each test."""
    yield
    plt.close("all")


def test_smoke_returns_figure(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    fig = reliability_diagram(y_true, y_prob)
    assert isinstance(fig, matplotlib.figure.Figure)


def test_with_histogram_has_two_axes(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    fig = reliability_diagram(y_true, y_prob, show_histogram=True)
    assert len(fig.axes) == 2


def test_without_histogram_has_one_axes(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    fig = reliability_diagram(y_true, y_prob, show_histogram=False)
    assert len(fig.axes) == 1


def test_custom_axes(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    fig, ax = plt.subplots()
    result_fig = reliability_diagram(y_true, y_prob, ax=ax)
    assert result_fig is fig


def test_comparison_plot(perfectly_calibrated_binary, overconfident_binary):
    y_true1, y_prob1 = perfectly_calibrated_binary
    y_true2, y_prob2 = overconfident_binary
    rng = np.random.default_rng(99)
    y_prob3 = rng.uniform(0, 1, 1000)
    y_true3 = (rng.uniform(0, 1, 1000) < y_prob3).astype(int)

    results = [
        {"y_true": y_true1, "y_prob": y_prob1, "label": "Model A"},
        {"y_true": y_true2, "y_prob": y_prob2, "label": "Model B"},
        {"y_true": y_true3, "y_prob": y_prob3, "label": "Model C"},
    ]
    fig = reliability_diagram_comparison(results)
    assert isinstance(fig, matplotlib.figure.Figure)
    # Check legend has entries for the 3 models + perfect calibration
    ax_rel = fig.axes[0]
    legend = ax_rel.get_legend()
    assert legend is not None
    assert len(legend.get_texts()) >= 3


def test_ece_annotation(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    fig = reliability_diagram(y_true, y_prob, show_ece=True, show_histogram=False)
    ax = fig.axes[0]
    texts = [t.get_text() for t in ax.texts]
    assert any("ECE" in t for t in texts)


def test_bin_count_matches(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    _, bin_confs, _ = compute_bins(y_true, y_prob, n_bins=10, strategy="uniform")
    fig = reliability_diagram(y_true, y_prob, n_bins=10, show_histogram=False)
    ax = fig.axes[0]
    # Lines include the calibration curve and the diagonal
    lines = ax.get_lines()
    # First line is the calibration curve
    cal_line = lines[0]
    assert len(cal_line.get_xdata()) == len(bin_confs)
