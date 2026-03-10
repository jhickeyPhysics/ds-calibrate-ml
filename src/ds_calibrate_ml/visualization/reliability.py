"""Reliability diagram visualization for calibration diagnostics."""

from __future__ import annotations

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from ds_calibrate_ml.metrics._binning import compute_bins
from ds_calibrate_ml.metrics.ece import expected_calibration_error


def reliability_diagram(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
    show_histogram: bool = True,
    show_ece: bool = True,
    title: str | None = None,
    ax: matplotlib.axes.Axes | None = None,
    color: str | None = None,
    label: str | None = None,
) -> matplotlib.figure.Figure:
    """Plot a reliability diagram with optional confidence histogram.

    The reliability diagram plots mean predicted probability (x-axis) vs
    observed frequency (y-axis) per bin. The diagonal represents perfect
    calibration.

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True labels.
    y_prob : array-like of shape (n,)
        Predicted P(y=1) for binary classification.
    n_bins : int, default=15
        Number of bins.
    strategy : {"uniform", "quantile"}
        Binning strategy.
    show_histogram : bool, default=True
        If True, add a subplot below showing sample counts per bin.
    show_ece : bool, default=True
        If True, annotate the plot with the ECE value.
    title : str, optional
        Plot title.
    ax : Axes, optional
        If provided, plot on this axes (no histogram subplot).
    color : str, optional
        Color for the calibration curve.
    label : str, optional
        Legend label for multi-model overlays.

    Returns
    -------
    matplotlib.figure.Figure
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)

    bin_accs, bin_confs, bin_counts = compute_bins(
        y_true, y_prob, n_bins=n_bins, strategy=strategy
    )

    if ax is not None:
        # Plot on provided axes, no histogram
        _plot_reliability(ax, bin_accs, bin_confs, color=color, label=label)
        if show_ece:
            ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins, strategy=strategy)
            ax.text(
                0.05,
                0.95,
                f"ECE = {ece:.4f}",
                transform=ax.transAxes,
                verticalalignment="top",
                bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.5},
            )
        if title:
            ax.set_title(title)
        return ax.get_figure()

    if show_histogram:
        fig, (ax_rel, ax_hist) = plt.subplots(
            2,
            1,
            figsize=(7, 7),
            gridspec_kw={"height_ratios": [3, 1]},
            sharex=True,
            layout="constrained",
        )
    else:
        fig, ax_rel = plt.subplots(1, 1, figsize=(7, 5), layout="constrained")

    _plot_reliability(ax_rel, bin_accs, bin_confs, color=color, label=label)

    if show_ece:
        ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins, strategy=strategy)
        ax_rel.text(
            0.05,
            0.95,
            f"ECE = {ece:.4f}",
            transform=ax_rel.transAxes,
            verticalalignment="top",
            bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.5},
        )

    if title:
        ax_rel.set_title(title)
    else:
        ax_rel.set_title("Reliability Diagram")

    if show_histogram:
        bar_width = 1.0 / n_bins * 0.8
        ax_hist.bar(bin_confs, bin_counts, width=bar_width, color="steelblue", alpha=0.7)
        ax_hist.set_xlabel("Mean Predicted Probability")
        ax_hist.set_ylabel("Count")
        ax_hist.set_xlim(0, 1)
    else:
        ax_rel.set_xlabel("Mean Predicted Probability")

    return fig


def reliability_diagram_comparison(
    results: list[dict],
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
    show_histogram: bool = True,
    title: str = "Calibration Comparison",
) -> matplotlib.figure.Figure:
    """Overlay reliability diagrams for multiple models.

    Parameters
    ----------
    results : list of dict
        Each dict has keys: "y_true", "y_prob", "label", and optionally "color".
    n_bins : int, default=15
        Number of bins.
    strategy : {"uniform", "quantile"}
        Binning strategy.
    show_histogram : bool, default=True
        If True, add a histogram subplot.
    title : str, default="Calibration Comparison"
        Plot title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if show_histogram:
        fig, (ax_rel, ax_hist) = plt.subplots(
            2,
            1,
            figsize=(7, 7),
            gridspec_kw={"height_ratios": [3, 1]},
            sharex=True,
            layout="constrained",
        )
    else:
        fig, ax_rel = plt.subplots(1, 1, figsize=(7, 5), layout="constrained")

    for entry in results:
        y_true = np.asarray(entry["y_true"])
        y_prob = np.asarray(entry["y_prob"], dtype=float)
        lbl = entry.get("label", None)
        clr = entry.get("color", None)

        bin_accs, bin_confs, bin_counts = compute_bins(
            y_true, y_prob, n_bins=n_bins, strategy=strategy
        )
        _plot_reliability(ax_rel, bin_accs, bin_confs, color=clr, label=lbl, draw_diagonal=False)

    # Draw diagonal once
    ax_rel.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax_rel.set_xlim(0, 1)
    ax_rel.set_ylim(0, 1)
    ax_rel.set_ylabel("Observed Frequency")
    ax_rel.legend(loc="lower right")
    ax_rel.set_title(title)

    if show_histogram:
        # Show histogram for the first model only
        y_prob_first = np.asarray(results[0]["y_prob"], dtype=float)
        y_true_first = np.asarray(results[0]["y_true"])
        _, bin_confs_first, bin_counts_first = compute_bins(
            y_true_first, y_prob_first, n_bins=n_bins, strategy=strategy
        )
        bar_width = 1.0 / n_bins * 0.8
        ax_hist.bar(
            bin_confs_first,
            bin_counts_first,
            width=bar_width,
            color="steelblue",
            alpha=0.7,
        )
        ax_hist.set_xlabel("Mean Predicted Probability")
        ax_hist.set_ylabel("Count")
        ax_hist.set_xlim(0, 1)
    else:
        ax_rel.set_xlabel("Mean Predicted Probability")

    return fig


def _plot_reliability(
    ax: matplotlib.axes.Axes,
    bin_accs: np.ndarray,
    bin_confs: np.ndarray,
    *,
    color: str | None = None,
    label: str | None = None,
    draw_diagonal: bool = True,
) -> None:
    """Plot reliability curve on axes."""
    kwargs: dict = {}
    if color is not None:
        kwargs["color"] = color

    ax.plot(bin_confs, bin_accs, "o-", label=label, **kwargs)

    if draw_diagonal:
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")

    # Shade overconfident (below diagonal) and underconfident (above diagonal) regions
    for i in range(len(bin_accs)):
        clr = "salmon" if bin_accs[i] < bin_confs[i] else "lightskyblue"
        ax.fill_between(
            [bin_confs[i] - 0.01, bin_confs[i] + 0.01],
            bin_accs[i],
            bin_confs[i],
            alpha=0.15,
            color=clr,
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Observed Frequency")
    if label:
        ax.legend(loc="lower right")
