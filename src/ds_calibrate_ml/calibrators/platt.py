"""Platt scaling (logistic calibration)."""

import numpy as np
from scipy.optimize import minimize

from ds_calibrate_ml._validation import check_n_samples, clamp_probabilities
from ds_calibrate_ml.calibrators._base import BaseCalibrator


class PlattScaling(BaseCalibrator):
    """Platt scaling (logistic calibration).

    Fits p(y=1|s) = sigma(A*s + B) on a held-out calibration set using
    NLL with Platt's label smoothing.

    Parameters
    ----------
    use_label_smoothing : bool, default=True
        Use Platt's soft targets t_+=(N_+ +1)/(N_+ +2), t_-=1/(N_- +2).
        Prevents overfitting when calibration set is small.

    Attributes
    ----------
    A_ : float
        Fitted slope.
    B_ : float
        Fitted intercept.

    Notes
    -----
    Platt scaling cannot represent the identity function, so it can
    degrade already well-calibrated models. Consider BetaCalibration
    (which includes identity as a special case) if this is a concern.

    References
    ----------
    Platt (1999). Probabilistic Outputs for SVMs.
    """

    def __init__(self, use_label_smoothing: bool = True) -> None:
        self.use_label_smoothing = use_label_smoothing
        self.A_: float | None = None
        self.B_: float | None = None

    def fit(self, scores: np.ndarray, y_true: np.ndarray) -> "PlattScaling":
        """Fit A, B via NLL minimization.

        Parameters
        ----------
        scores : array of shape (n,)
            Raw model scores or logits.
        y_true : array of shape (n,)
            Binary labels {0, 1}.

        Returns
        -------
        self
        """
        scores = np.asarray(scores, dtype=float)
        y_true = np.asarray(y_true, dtype=int)

        check_n_samples(len(scores), 200, "PlattScaling")

        n_pos = np.sum(y_true == 1)
        n_neg = np.sum(y_true == 0)

        if self.use_label_smoothing:
            targets = np.where(
                y_true == 1,
                (n_pos + 1) / (n_pos + 2),
                1 / (n_neg + 2),
            )
        else:
            targets = y_true.astype(float)

        # Initial values
        a_init = 0.0
        b_init = np.log((n_neg + 1) / (n_pos + 1)) if n_pos > 0 else 0.0

        def objective(params: np.ndarray) -> float:
            a, b = params
            p = 1.0 / (1.0 + np.exp(-(a * scores + b)))
            p = clamp_probabilities(p)
            return -np.sum(targets * np.log(p) + (1 - targets) * np.log(1 - p))

        result = minimize(objective, x0=[a_init, b_init], method="L-BFGS-B")
        self.A_ = float(result.x[0])
        self.B_ = float(result.x[1])
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        """Apply calibration: return sigma(A*scores + B).

        Parameters
        ----------
        scores : array of shape (n,)
            Raw scores.

        Returns
        -------
        np.ndarray of shape (n,)
            Calibrated probabilities in (0, 1).
        """
        self._check_is_fitted()
        scores = np.asarray(scores, dtype=float)
        p = 1.0 / (1.0 + np.exp(-(self.A_ * scores + self.B_)))
        return clamp_probabilities(p)

    def get_params(self) -> dict:
        """Return fitted parameters.

        Returns
        -------
        dict
            {"A": self.A_, "B": self.B_}
        """
        return {"A": self.A_, "B": self.B_}
