"""Brier score and Murphy decomposition."""

from collections import namedtuple

import numpy as np

from ds_calibrate_ml.metrics._binning import compute_bins

BrierDecomposition = namedtuple(
    "BrierDecomposition", ["reliability", "resolution", "uncertainty", "brier_score"]
)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score: mean squared error of probability estimates.

    BS = (1/N) sum_i (p_hat_i - y_i)^2

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True binary labels (0 or 1).
    y_prob : array-like of shape (n,)
        Predicted probabilities of positive class.

    Returns
    -------
    float
        Brier score in [0, 1]. Lower is better.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    return float(np.mean((y_prob - y_true) ** 2))


def brier_decomposition(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15
) -> BrierDecomposition:
    """Murphy decomposition (1973) of Brier score.

    BS = REL - RES + UNC

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True binary labels.
    y_prob : array-like of shape (n,)
        Predicted probabilities.
    n_bins : int, default=15
        Number of bins for decomposition.

    Returns
    -------
    BrierDecomposition
        Namedtuple with fields: reliability, resolution, uncertainty, brier_score.

    Notes
    -----
    REL = (1/N) sum_b n_b * (o_bar_b - p_bar_b)^2  (calibration error)
    RES = (1/N) sum_b n_b * (o_bar_b - o_bar)^2     (resolution)
    UNC = o_bar * (1 - o_bar)                         (uncertainty)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    n = len(y_true)
    o_bar = y_true.mean()  # Overall positive rate

    bin_accs, bin_confs, bin_counts = compute_bins(
        y_true, y_prob, n_bins=n_bins, strategy="uniform"
    )

    rel = float(np.sum(bin_counts * (bin_accs - bin_confs) ** 2) / n)
    res = float(np.sum(bin_counts * (bin_accs - o_bar) ** 2) / n)
    unc = float(o_bar * (1 - o_bar))
    bs = brier_score(y_true, y_prob)

    return BrierDecomposition(reliability=rel, resolution=res, uncertainty=unc, brier_score=bs)
