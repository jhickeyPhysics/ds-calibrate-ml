"""Shared binning utilities for calibration metrics."""

import numpy as np

from ds_calibrate_ml._validation import validate_probabilities


def compute_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin predictions and compute per-bin accuracy, confidence, and count.

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True binary labels.
    y_prob : array-like of shape (n,)
        Predicted P(y=1) for binary classification.
    n_bins : int
        Number of bins.
    strategy : {"uniform", "quantile"}
        "uniform" = equal-width bins, "quantile" = equal-mass bins.

    Returns
    -------
    bin_accs : ndarray of shape (n_bins_actual,)
        Mean accuracy per non-empty bin.
    bin_confs : ndarray of shape (n_bins_actual,)
        Mean confidence per non-empty bin.
    bin_counts : ndarray of shape (n_bins_actual,)
        Sample count per non-empty bin.
    """
    y_prob = np.asarray(y_prob, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    y_prob = validate_probabilities(y_prob)

    if strategy == "uniform":
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bin_edges = np.quantile(y_prob, quantiles)
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0
    else:
        raise ValueError(f"strategy must be 'uniform' or 'quantile', got '{strategy}'")

    bin_accs = []
    bin_confs = []
    bin_counts = []

    for i in range(len(bin_edges) - 1):
        if i == len(bin_edges) - 2:
            # Last bin is inclusive on both sides
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])
        else:
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])

        count = mask.sum()
        if count == 0:
            continue

        bin_accs.append(y_true[mask].mean())
        bin_confs.append(y_prob[mask].mean())
        bin_counts.append(count)

    return (
        np.array(bin_accs),
        np.array(bin_confs),
        np.array(bin_counts, dtype=int),
    )
