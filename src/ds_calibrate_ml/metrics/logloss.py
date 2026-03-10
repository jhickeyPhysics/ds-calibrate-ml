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
        True labels. Binary (0/1) for 1D y_prob, integer class labels
        for 2D y_prob.
    y_prob : array-like of shape (n,) or (n, k)
        Predicted probabilities. 1D for binary, 2D for multi-class.

    Returns
    -------
    float
        Log loss value. Lower is better.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_prob = validate_probabilities(y_prob)
    y_prob = clamp_probabilities(y_prob)

    if y_prob.ndim == 2:
        # Multi-class: -mean(log(p_{true_class}))
        n = len(y_true)
        return float(-np.mean(np.log(y_prob[np.arange(n), y_true])))

    # Binary
    y_true_f = y_true.astype(float)
    return float(-np.mean(y_true_f * np.log(y_prob) + (1 - y_true_f) * np.log(1 - y_prob)))
