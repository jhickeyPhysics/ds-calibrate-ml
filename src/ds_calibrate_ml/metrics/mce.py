"""Maximum Calibration Error."""

import numpy as np

from ds_calibrate_ml.metrics._binning import compute_bins


def maximum_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> float:
    """MCE: worst-case bin calibration gap.

    MCE = max_b |acc(b) - conf(b)|

    Critical for safety-critical applications (medical, autonomous driving).

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True labels.
    y_prob : array-like of shape (n,) or (n, k)
        Predicted probabilities.
    n_bins : int, default=15
        Number of bins.
    strategy : {"uniform", "quantile"}, default="uniform"
        Binning strategy.

    Returns
    -------
    float
        MCE value in [0, 1].
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)

    if y_prob.ndim == 2:
        y_pred_class = np.argmax(y_prob, axis=1)
        y_conf = np.max(y_prob, axis=1)
        y_binary = (y_pred_class == y_true).astype(int)
        bin_accs, bin_confs, bin_counts = compute_bins(
            y_binary, y_conf, n_bins=n_bins, strategy=strategy
        )
    else:
        bin_accs, bin_confs, bin_counts = compute_bins(
            y_true, y_prob, n_bins=n_bins, strategy=strategy
        )

    if len(bin_accs) == 0:
        return 0.0
    return float(np.max(np.abs(bin_accs - bin_confs)))
