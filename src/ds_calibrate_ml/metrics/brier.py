"""Brier score and Murphy decomposition."""

from collections import namedtuple

import numpy as np

from ds_calibrate_ml.metrics._binning import compute_bins

BrierDecomposition = namedtuple(
    "BrierDecomposition", ["reliability", "resolution", "uncertainty", "brier_score"]
)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score: mean squared error of probability estimates.

    Binary: BS = (1/N) sum_i (p_hat_i - y_i)^2
    Multi-class: BS = (1/N) sum_i sum_k (p_ik - 1[y_i=k])^2

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True labels. Binary (0/1) for 1D y_prob, integer class labels
        for 2D y_prob.
    y_prob : array-like of shape (n,) or (n, k)
        Predicted probabilities. 1D for binary, 2D for multi-class.

    Returns
    -------
    float
        Brier score. Lower is better.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    if y_prob.ndim == 2:
        # Multi-class Brier: (1/N) sum_i sum_k (p_ik - 1[y_i=k])^2
        n, k = y_prob.shape
        one_hot = np.zeros_like(y_prob)
        one_hot[np.arange(n), y_true] = 1.0
        return float(np.mean(np.sum((y_prob - one_hot) ** 2, axis=1)))

    # Binary
    return float(np.mean((y_prob - y_true.astype(float)) ** 2))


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
