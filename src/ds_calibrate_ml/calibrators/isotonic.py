"""Non-parametric isotonic regression calibration."""

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ds_calibrate_ml._validation import check_n_samples
from ds_calibrate_ml.calibrators._base import BaseCalibrator


class IsotonicCalibration(BaseCalibrator):
    """Non-parametric isotonic regression calibration.

    Fits a monotonically non-decreasing step function mapping raw scores
    to calibrated probabilities using the PAV algorithm.

    Parameters
    ----------
    out_of_bounds : {"clip", "nan"}, default="clip"
        How to handle test scores outside the training range.

    Attributes
    ----------
    isotonic_ : sklearn.isotonic.IsotonicRegression
        Fitted isotonic regression model.
    n_train_ : int
        Number of calibration samples used.

    Notes
    -----
    Overfits with fewer than ~1,000 calibration samples. A UserWarning
    is issued if fit is called with fewer samples. For small datasets,
    prefer PlattScaling or BetaCalibration.

    References
    ----------
    Niculescu-Mizil & Caruana (2005). Predicting Good Probabilities. ICML.
    """

    _fitted_attr = "isotonic_"

    def __init__(self, out_of_bounds: str = "clip") -> None:
        self.out_of_bounds = out_of_bounds
        self.isotonic_: IsotonicRegression | None = None
        self.n_train_: int = 0

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> "IsotonicCalibration":
        """Fit isotonic regression.

        Parameters
        ----------
        y_prob : array of shape (n,)
            Predicted probabilities or scores.
        y_true : array of shape (n,)
            Binary labels.

        Returns
        -------
        self

        Warns
        -----
        UserWarning if n < 1000.
        """
        y_prob = np.asarray(y_prob, dtype=float)
        y_true = np.asarray(y_true, dtype=int)

        self.n_train_ = len(y_prob)
        check_n_samples(self.n_train_, 1000, "IsotonicCalibration")

        self.isotonic_ = IsotonicRegression(y_min=0, y_max=1, out_of_bounds=self.out_of_bounds)
        self.isotonic_.fit(y_prob, y_true)
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        """Apply isotonic calibration.

        Parameters
        ----------
        y_prob : array of shape (n,)
            Predicted probabilities or scores.

        Returns
        -------
        np.ndarray of shape (n,)
            Calibrated probabilities.
        """
        self._check_is_fitted()
        y_prob = np.asarray(y_prob, dtype=float)
        return self.isotonic_.predict(y_prob)

    def get_params(self) -> dict:
        """Return fitted parameters.

        Returns
        -------
        dict
            {"n_train": self.n_train_, "n_breakpoints": int}
        """
        n_bp = len(self.isotonic_.X_thresholds_) if self.isotonic_ is not None else 0
        return {"n_train": self.n_train_, "n_breakpoints": n_bp}
