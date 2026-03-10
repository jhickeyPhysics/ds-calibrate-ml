"""Shared calibration pipeline for fair cross-model comparison."""

import numpy as np

from ds_calibrate_ml.calibrators._base import BaseCalibrator
from ds_calibrate_ml.consistency.comparison import compare_calibration


class SharedCalibrationPipeline:
    """Apply calibration to multiple models using a shared calibration dataset.

    Ensures all models are calibrated on the same held-out data,
    enabling fair cross-model comparison.

    Parameters
    ----------
    calibrator_class : type
        Calibrator class (e.g., TemperatureScaling).
    calibrator_kwargs : dict, optional
        Arguments passed to calibrator constructor.

    Notes
    -----
    Critical practice: use the same calibration dataset for all models.
    Different calibration sets introduce confounding variation that
    makes cross-model comparison unreliable (Rahaman & Thiery, 2021).
    """

    def __init__(self, calibrator_class: type, calibrator_kwargs: dict | None = None) -> None:
        self.calibrator_class = calibrator_class
        self.calibrator_kwargs = calibrator_kwargs or {}
        self.calibrators_: dict[str, BaseCalibrator] = {}

    def fit(
        self, model_predictions: dict[str, np.ndarray], y_true: np.ndarray
    ) -> "SharedCalibrationPipeline":
        """Fit a separate calibrator for each model on shared data.

        Parameters
        ----------
        model_predictions : dict
            Mapping model_name -> predicted probabilities/logits.
        y_true : array
            Shared labels (same for all models).

        Returns
        -------
        self
        """
        y_true = np.asarray(y_true)
        self.calibrators_ = {}

        for name, preds in model_predictions.items():
            cal = self.calibrator_class(**self.calibrator_kwargs)
            cal.fit(np.asarray(preds, dtype=float), y_true)
            self.calibrators_[name] = cal

        return self

    def transform(self, model_predictions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Apply each model's fitted calibrator.

        Parameters
        ----------
        model_predictions : dict
            Mapping model_name -> predicted probabilities/logits.

        Returns
        -------
        dict
            Mapping model_name -> calibrated probabilities.
        """
        results = {}
        for name, preds in model_predictions.items():
            if name not in self.calibrators_:
                raise ValueError(
                    f"Model '{name}' was not seen during fit(). "
                    f"Fitted models: {list(self.calibrators_.keys())}"
                )
            results[name] = self.calibrators_[name].transform(np.asarray(preds, dtype=float))
        return results

    def compare(
        self, model_predictions: dict[str, np.ndarray], y_true: np.ndarray
    ) -> dict[str, dict]:
        """Calibrate and then compare all models' metrics.

        Parameters
        ----------
        model_predictions : dict
            Mapping model_name -> predicted probabilities/logits.
        y_true : array
            True labels.

        Returns
        -------
        dict[str, dict]
            Per-model calibration metrics.
        """
        calibrated = self.transform(model_predictions)
        models = {name: (y_true, cal_probs) for name, cal_probs in calibrated.items()}
        return compare_calibration(models)
