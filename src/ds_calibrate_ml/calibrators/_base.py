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

    def _check_is_fitted(self) -> None:
        """Raise RuntimeError if the calibrator has not been fitted.

        Subclasses can override ``_fitted_attr`` to name the attribute
        that is set to a non-None value by ``fit()``.
        """
        attr = getattr(self, "_fitted_attr", None)
        if attr is not None:
            if getattr(self, attr) is None:
                raise RuntimeError(
                    f"{self.__class__.__name__} has not been fitted. Call fit() first."
                )
            return

        # Fallback: check any trailing-underscore attribute
        fitted_attrs = [
            a
            for a in dir(self)
            if a.endswith("_") and not a.startswith("_") and not callable(getattr(self, a))
        ]
        if all(getattr(self, a) is None for a in fitted_attrs):
            raise RuntimeError(f"{self.__class__.__name__} has not been fitted. Call fit() first.")

    @abstractmethod
    def get_params(self) -> dict:
        """Return fitted parameters as a dictionary."""
