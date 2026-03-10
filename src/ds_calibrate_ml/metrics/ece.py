"""Expected Calibration Error family of metrics."""

import warnings

import numpy as np

from ds_calibrate_ml.metrics._binning import compute_bins


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> float:
    """Standard ECE: weighted average of |acc(b) - conf(b)| across bins.

    ECE = sum_b (n_b / N) * |acc(b) - conf(b)|

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True labels.
    y_prob : array-like of shape (n,) or (n, k) for multi-class
        If 2D, uses top-class confidence (confidence calibration).
    n_bins : int, default=15
        Number of bins.
    strategy : {"uniform", "quantile"}, default="uniform"
        Binning strategy.

    Returns
    -------
    float
        ECE value in [0, 1].

    Notes
    -----
    Known pitfalls (Nixon et al. 2019, Roelofs et al. 2022):
    - Sensitive to bin count and strategy
    - Finite-sample bias (overestimates error for calibrated models)
    - Not a proper scoring rule
    Use `ece_sweep` or `smooth_ece` for more robust estimation.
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

    n_total = bin_counts.sum()
    if n_total == 0:
        return 0.0
    return float(np.sum((bin_counts / n_total) * np.abs(bin_accs - bin_confs)))


def ece_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_bins: int = 5,
    max_bins: int = 50,
) -> float:
    """ECE_sweep (Roelofs et al. 2022): equal-mass bins with adaptive bin count.

    Tries bin counts from min_bins to max_bins using quantile strategy,
    selects the count that preserves monotonicity of the reliability curve.

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True labels.
    y_prob : array-like of shape (n,) or (n, k)
        Predicted probabilities.
    min_bins : int, default=5
        Minimum number of bins to try.
    max_bins : int, default=50
        Maximum number of bins to try.

    Returns
    -------
    float
        ECE_sweep value.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)

    best_ece = float("inf")
    best_violation = float("inf")

    for nb in range(min_bins, max_bins + 1):
        if y_prob.ndim == 2:
            y_pred_class = np.argmax(y_prob, axis=1)
            y_conf = np.max(y_prob, axis=1)
            y_binary = (y_pred_class == y_true).astype(int)
            bin_accs, bin_confs, bin_counts = compute_bins(
                y_binary, y_conf, n_bins=nb, strategy="quantile"
            )
        else:
            bin_accs, bin_confs, bin_counts = compute_bins(
                y_true, y_prob, n_bins=nb, strategy="quantile"
            )

        if len(bin_accs) < 2:
            continue

        # Monotonicity violation: sum of negative differences in bin accuracies
        diffs = np.diff(bin_accs)
        violation = float(np.sum(np.maximum(-diffs, 0)))

        n_total = bin_counts.sum()
        ece_val = float(np.sum((bin_counts / n_total) * np.abs(bin_accs - bin_confs)))

        if violation < best_violation or (violation == best_violation and ece_val < best_ece):
            best_violation = violation
            best_ece = ece_val

    if best_ece == float("inf"):
        return expected_calibration_error(y_true, y_prob, n_bins=min_bins, strategy="quantile")
    return best_ece


def classwise_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> float:
    """Classwise ECE for multi-class: average ECE across all K classes.

    For each class k, treats P(y=k) as a binary calibration problem.

    Parameters
    ----------
    y_true : array-like of shape (n,)
        Integer class labels.
    y_prob : array-like of shape (n, k)
        Predicted class probabilities.
    n_bins : int, default=15
        Number of bins.
    strategy : {"uniform", "quantile"}, default="uniform"
        Binning strategy.

    Returns
    -------
    float
        Average classwise ECE.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)

    if y_prob.ndim != 2:
        raise ValueError("classwise_ece requires 2D y_prob of shape (n, k)")

    k = y_prob.shape[1]
    class_eces = []

    for c in range(k):
        y_binary = (y_true == c).astype(int)
        y_prob_c = y_prob[:, c]
        ece_c = expected_calibration_error(y_binary, y_prob_c, n_bins=n_bins, strategy=strategy)
        class_eces.append(ece_c)

    return float(np.mean(class_eces))


def smooth_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    bandwidth: float | None = None,
) -> float:
    """SmoothECE: kernel-smoothed calibration error.

    Replaces hard binning with Gaussian kernel smoothing.

    Parameters
    ----------
    y_true : array-like of shape (n,)
        True labels.
    y_prob : array-like of shape (n,) or (n, k)
        Predicted probabilities.
    bandwidth : float or None
        Kernel bandwidth. If None, uses Silverman's rule.

    Returns
    -------
    float
        SmoothECE value (>= 0).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    if y_prob.ndim == 2:
        y_pred_class = np.argmax(y_prob, axis=1)
        y_conf = np.max(y_prob, axis=1)
        y_binary = (y_pred_class == y_true).astype(float)
        return _smooth_ece_binary(y_binary, y_conf, bandwidth)

    return _smooth_ece_binary(y_true, y_prob, bandwidth)


def _smooth_ece_binary(y_true: np.ndarray, y_prob: np.ndarray, bandwidth: float | None) -> float:
    """Compute SmoothECE for binary case using kernel smoothing."""
    n = len(y_prob)
    if n == 0:
        return 0.0

    if bandwidth is None:
        std = np.std(y_prob)
        if std == 0:
            return float(np.abs(np.mean(y_true) - np.mean(y_prob)))
        bandwidth = 1.06 * std * n ** (-1 / 5)  # Silverman's rule

    # Guard against O(n^2) memory blowup for large datasets
    _CHUNK_THRESHOLD = 10_000
    if n > _CHUNK_THRESHOLD:
        warnings.warn(
            f"smooth_ece with n={n} uses O(n^2) memory. Processing in chunks "
            f"to limit memory usage.",
            UserWarning,
            stacklevel=3,
        )
        return _smooth_ece_chunked(y_true, y_prob, bandwidth, _CHUNK_THRESHOLD)

    # Vectorized kernel-weighted calibration error
    # distances shape: (n, n) — pairwise differences
    diffs = (y_prob[:, None] - y_prob[None, :]) / bandwidth  # (n, n)
    weights = np.exp(-0.5 * diffs**2)  # (n, n)
    weights /= weights.sum(axis=1, keepdims=True)  # normalize each row
    local_accs = weights @ y_true  # (n,)
    total_error = np.sum(np.abs(local_accs - y_prob))

    return float(total_error / n)


def _smooth_ece_chunked(
    y_true: np.ndarray, y_prob: np.ndarray, bandwidth: float, chunk_size: int
) -> float:
    """Chunked SmoothECE computation to limit memory to O(chunk_size * n)."""
    n = len(y_prob)
    total_error = 0.0

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        # (chunk, n) pairwise distances
        diffs = (y_prob[start:end, None] - y_prob[None, :]) / bandwidth
        weights = np.exp(-0.5 * diffs**2)
        weights /= weights.sum(axis=1, keepdims=True)
        local_accs = weights @ y_true
        total_error += np.sum(np.abs(local_accs - y_prob[start:end]))

    return float(total_error / n)
