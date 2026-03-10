"""Log loss (cross-entropy) metric."""

import numpy as np

from ds_calibrate_ml._validation import clamp_probabilities, validate_probabilities


def log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Negative log-likelihood / cross-entropy loss.

    Strictly proper scoring rule. Penalizes confident wrong predictions
    far more severely than Brier (logarithmic vs. quadratic penalty).

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True binary labels (0 or 1).
    y_prob : array-like of shape (n,)
        Predicted probabilities of positive class.

    Returns
    -------
    float
        Log loss value. Lower is better.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    y_prob = validate_probabilities(y_prob)
    y_prob = clamp_probabilities(y_prob)

    return float(-np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)))
