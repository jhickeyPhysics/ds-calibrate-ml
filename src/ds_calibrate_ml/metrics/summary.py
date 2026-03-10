"""Calibration summary combining all metrics."""

import numpy as np

from ds_calibrate_ml.metrics.brier import brier_decomposition, brier_score
from ds_calibrate_ml.metrics.ece import ece_sweep, expected_calibration_error, smooth_ece
from ds_calibrate_ml.metrics.logloss import log_loss
from ds_calibrate_ml.metrics.mce import maximum_calibration_error


def calibration_summary(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> dict:
    """Compute all calibration metrics in one call.

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True labels.
    y_prob : array-like of shape (n,)
        Predicted probabilities.
    n_bins : int, default=15
        Number of bins for binned metrics.

    Returns
    -------
    dict
        Keys: ece, ece_sweep, smooth_ece, mce, brier_score,
        brier_reliability, brier_resolution, brier_uncertainty,
        log_loss, n_samples.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)

    decomp = brier_decomposition(y_true, y_prob, n_bins=n_bins)

    return {
        "ece": expected_calibration_error(y_true, y_prob, n_bins=n_bins),
        "ece_sweep": ece_sweep(y_true, y_prob),
        "smooth_ece": smooth_ece(y_true, y_prob),
        "mce": maximum_calibration_error(y_true, y_prob, n_bins=n_bins),
        "brier_score": brier_score(y_true, y_prob),
        "brier_reliability": decomp.reliability,
        "brier_resolution": decomp.resolution,
        "brier_uncertainty": decomp.uncertainty,
        "log_loss": log_loss(y_true, y_prob),
        "n_samples": len(y_true),
    }
