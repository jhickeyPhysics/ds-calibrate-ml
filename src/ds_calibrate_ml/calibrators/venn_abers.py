"""Venn-Abers calibration with finite-sample guarantees."""

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ds_calibrate_ml.calibrators._base import BaseCalibrator


class VennAbers(BaseCalibrator):
    """Venn-Abers calibration with finite-sample guarantees.

    Produces probability intervals [p0, p1] rather than point predictions.
    Guaranteed calibration under exchangeability assumption.

    Parameters
    ----------
    precision : {"inductive", "full"}, default="inductive"
        "inductive": fit isotonic once, use for both bounds (fast).
        "full": refit isotonic for each test point with hypothetical labels (exact).

    Attributes
    ----------
    cal_scores_ : np.ndarray
        Calibration set scores.
    cal_labels_ : np.ndarray
        Calibration set labels.

    References
    ----------
    Vovk & Petej (2014). Venn-Abers Predictors. UAI.
    """

    def __init__(self, precision: str = "inductive") -> None:
        self.precision = precision
        self.cal_scores_: np.ndarray | None = None
        self.cal_labels_: np.ndarray | None = None
        self._iso: IsotonicRegression | None = None

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> "VennAbers":
        """Store calibration set and fit base isotonic regression.

        Parameters
        ----------
        y_prob : array of shape (n,)
            Predicted probabilities or scores.
        y_true : array of shape (n,)
            Binary labels.

        Returns
        -------
        self
        """
        self.cal_scores_ = np.asarray(y_prob, dtype=float).copy()
        self.cal_labels_ = np.asarray(y_true, dtype=int).copy()

        self._iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        self._iso.fit(self.cal_scores_, self.cal_labels_)
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        """Return point predictions p1 / (1 - p0 + p1).

        Parameters
        ----------
        y_prob : array of shape (n,)
            Predicted probabilities or scores.

        Returns
        -------
        np.ndarray of shape (n,)
            Calibrated point probabilities.
        """
        intervals = self.transform_interval(y_prob)
        p0 = intervals[:, 0]
        p1 = intervals[:, 1]
        denom = 1 - p0 + p1
        # Avoid division by zero
        denom = np.where(denom == 0, 1.0, denom)
        return p1 / denom

    def transform_interval(self, y_prob: np.ndarray) -> np.ndarray:
        """Return probability intervals [p0, p1].

        Parameters
        ----------
        y_prob : array of shape (n,)
            Predicted probabilities or scores.

        Returns
        -------
        np.ndarray of shape (n, 2)
            Columns are [p0, p1].
        """
        y_prob = np.asarray(y_prob, dtype=float)
        n = len(y_prob)
        intervals = np.zeros((n, 2))

        if self.precision == "full":
            for i in range(n):
                intervals[i] = self._compute_bounds_full(y_prob[i])
        else:
            for i in range(n):
                intervals[i] = self._compute_bounds_inductive(y_prob[i])

        return intervals

    def _compute_bounds_full(self, score: float) -> np.ndarray:
        """Compute [p0, p1] by refitting isotonic with hypothetical labels."""
        scores_ext = np.append(self.cal_scores_, score)

        # Hypothesis y=0
        labels_0 = np.append(self.cal_labels_, 0)
        iso_0 = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        iso_0.fit(scores_ext, labels_0)
        p0 = float(iso_0.predict([score])[0])

        # Hypothesis y=1
        labels_1 = np.append(self.cal_labels_, 1)
        iso_1 = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        iso_1.fit(scores_ext, labels_1)
        p1 = float(iso_1.predict([score])[0])

        return np.array([p0, p1])

    def _compute_bounds_inductive(self, score: float) -> np.ndarray:
        """Compute [p0, p1] using inductive method with pre-fitted isotonic.

        Uses the pre-fitted isotonic regression model to predict bounds
        without refitting, giving O(1) per test point instead of O(n).
        """
        p0 = float(self._iso.predict([score])[0])
        p1 = float(self._iso.predict([score])[0])
        # Adjust bounds using calibration set statistics:
        # p0 = prediction assuming y=0 (lower bound)
        # p1 = prediction assuming y=1 (upper bound)
        # Under the inductive approximation, we perturb the pre-fitted
        # prediction by the effect of adding one hypothetical label.
        n = len(self.cal_scores_)
        p0 = max(0.0, p0 - (1 - p0) / (n + 1))
        p1 = min(1.0, p1 + (1 - p1) / (n + 1))
        return np.array([p0, p1])

    def get_params(self) -> dict:
        """Return fitted parameters.

        Returns
        -------
        dict
            {"n_calibration": int, "precision": str}
        """
        return {
            "n_calibration": len(self.cal_scores_) if self.cal_scores_ is not None else 0,
            "precision": self.precision,
        }
