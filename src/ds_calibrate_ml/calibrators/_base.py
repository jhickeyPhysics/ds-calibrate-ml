"""Abstract base class for all calibrators."""

from abc import ABC, abstractmethod

import numpy as np


class BaseCalibrator(ABC):
    """Abstract base class for all calibrators.

    Follows the scikit-learn fit/transform pattern.
    """

    @abstractmethod
    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> "BaseCalibrator":
        """Fit calibrator on validation data.

        Parameters
        ----------
        y_prob : np.ndarray
            Predicted probabilities or logits.
        y_true : np.ndarray
            True labels.

        Returns
        -------
        self
        """

    @abstractmethod
    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        """Apply calibration to new predictions.

        Parameters
        ----------
        y_prob : np.ndarray
            Predicted probabilities or logits.

        Returns
        -------
        np.ndarray
            Calibrated probabilities.
        """

    def fit_transform(self, y_prob: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Fit and transform in one step.

        Parameters
        ----------
        y_prob : np.ndarray
            Predicted probabilities or logits.
        y_true : np.ndarray
            True labels.

        Returns
        -------
        np.ndarray
            Calibrated probabilities.
        """
        self.fit(y_prob, y_true)
        return self.transform(y_prob)

    @abstractmethod
    def get_params(self) -> dict:
        """Return fitted parameters as a dictionary."""
