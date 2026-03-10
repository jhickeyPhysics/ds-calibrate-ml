"""Input validation helpers used by all modules."""

import warnings

import numpy as np


def validate_probabilities(y_prob: np.ndarray) -> np.ndarray:
    """Ensure y_prob is a valid probability array in [0, 1].

    Parameters
    ----------
    y_prob : array-like
        Predicted probabilities. 1D for binary, 2D for multi-class.

    Returns
    -------
    np.ndarray
        Validated probability array.

    Raises
    ------
    ValueError
        If values are outside [0, 1], contain NaN, or have wrong dimensionality.
    """
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim not in (1, 2):
        raise ValueError(f"y_prob must be 1D (binary) or 2D (multi-class), got {y_prob.ndim}D")
    if np.any(np.isnan(y_prob)):
        raise ValueError("y_prob contains NaN values")
    if np.any(y_prob < 0) or np.any(y_prob > 1):
        raise ValueError("y_prob values must be in [0, 1]")
    return y_prob


def validate_labels(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """Ensure y_true has correct shape relative to y_prob.

    Parameters
    ----------
    y_true : array-like
        True labels. 1D integer array.
    y_prob : array-like
        Predicted probabilities. 1D for binary, 2D for multi-class.

    Returns
    -------
    np.ndarray
        Validated labels array.

    Raises
    ------
    ValueError
        If shapes are incompatible or labels are invalid.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob)

    if y_true.ndim != 1:
        raise ValueError(f"y_true must be 1D, got {y_true.ndim}D")

    if y_prob.ndim == 1:
        if y_true.shape[0] != y_prob.shape[0]:
            raise ValueError(
                f"y_true length ({y_true.shape[0]}) != y_prob length ({y_prob.shape[0]})"
            )
        unique = np.unique(y_true)
        if not np.all(np.isin(unique, [0, 1])):
            raise ValueError(f"Binary y_true must contain only 0 and 1, got {unique}")
    elif y_prob.ndim == 2:
        if y_true.shape[0] != y_prob.shape[0]:
            raise ValueError(
                f"y_true length ({y_true.shape[0]}) != y_prob rows ({y_prob.shape[0]})"
            )
        if np.any(y_true < 0):
            raise ValueError("y_true contains negative labels")
        if np.any(y_true >= y_prob.shape[1]):
            raise ValueError(
                f"max(y_true)={y_true.max()} >= number of classes ({y_prob.shape[1]})"
            )

    return y_true


def clamp_probabilities(y_prob: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """Clamp probabilities to [eps, 1-eps] to avoid log(0).

    Parameters
    ----------
    y_prob : array-like
        Probability values.
    eps : float
        Small value for clamping.

    Returns
    -------
    np.ndarray
        Clamped probability array.
    """
    y_prob = np.asarray(y_prob, dtype=float)
    return np.clip(y_prob, eps, 1 - eps)


def check_n_samples(n: int, min_required: int, method_name: str) -> None:
    """Issue a UserWarning if n < min_required.

    Parameters
    ----------
    n : int
        Number of samples available.
    min_required : int
        Minimum recommended number of samples.
    method_name : str
        Name of the method for the warning message.
    """
    if n < min_required:
        warnings.warn(
            f"{method_name} has {n} samples, which is below the recommended "
            f"minimum of {min_required}. Results may be unreliable.",
            UserWarning,
            stacklevel=2,
        )
