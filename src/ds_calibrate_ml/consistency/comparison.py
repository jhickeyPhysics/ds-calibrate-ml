"""Compare calibration across models and detect drift."""

import numpy as np

from ds_calibrate_ml.metrics.brier import brier_decomposition, brier_score
from ds_calibrate_ml.metrics.ece import ece_sweep, expected_calibration_error
from ds_calibrate_ml.metrics.logloss import log_loss
from ds_calibrate_ml.metrics.mce import maximum_calibration_error


def compare_calibration(
    models: dict[str, tuple[np.ndarray, np.ndarray]],
    n_bins: int = 15,
) -> dict[str, dict]:
    """Compare calibration metrics across multiple models.

    Parameters
    ----------
    models : dict
        Mapping model_name -> (y_true, y_prob).
        All models should be evaluated on the SAME test set.
    n_bins : int, default=15
        Number of bins for binned metrics.

    Returns
    -------
    dict[str, dict]
        Per-model metrics.

    Raises
    ------
    ValueError
        If y_true arrays differ across models.
    """
    if not models:
        raise ValueError("models dict cannot be empty")

    # Validate same test set
    y_trues = list(models.values())
    ref_y_true = np.asarray(y_trues[0][0])
    for name, (y_true, _) in models.items():
        if not np.array_equal(np.asarray(y_true), ref_y_true):
            raise ValueError(
                f"y_true for model '{name}' differs from other models. "
                "All models must be evaluated on the same test set."
            )

    results = {}
    for name, (y_true, y_prob) in models.items():
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob, dtype=float)
        decomp = brier_decomposition(y_true, y_prob, n_bins=n_bins)
        results[name] = {
            "ece": expected_calibration_error(y_true, y_prob, n_bins=n_bins),
            "ece_sweep": ece_sweep(y_true, y_prob),
            "mce": maximum_calibration_error(y_true, y_prob, n_bins=n_bins),
            "brier_score": brier_score(y_true, y_prob),
            "brier_reliability": decomp.reliability,
            "brier_resolution": decomp.resolution,
            "log_loss": log_loss(y_true, y_prob),
            "n_samples": len(y_true),
        }

    return results


def calibration_drift(
    y_true_windows: list[np.ndarray],
    y_prob_windows: list[np.ndarray],
    window_labels: list[str] | None = None,
) -> dict:
    """Track calibration metrics across time windows for drift detection.

    Parameters
    ----------
    y_true_windows : list of arrays
        Labels per time window.
    y_prob_windows : list of arrays
        Predictions per time window.
    window_labels : list of str, optional
        Window names (e.g., ["2024-Q1", "2024-Q2"]).

    Returns
    -------
    dict
        Keys: ece_per_window, brier_per_window, window_labels.
    """
    n_windows = len(y_true_windows)
    if window_labels is None:
        window_labels = [f"window_{i}" for i in range(n_windows)]

    ece_per_window = []
    brier_per_window = []

    for yt, yp in zip(y_true_windows, y_prob_windows):
        yt = np.asarray(yt)
        yp = np.asarray(yp, dtype=float)
        ece_per_window.append(expected_calibration_error(yt, yp))
        brier_per_window.append(brier_score(yt, yp))

    return {
        "ece_per_window": ece_per_window,
        "brier_per_window": brier_per_window,
        "window_labels": window_labels,
    }
