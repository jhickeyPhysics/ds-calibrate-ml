"""Ensemble calibration strategies."""

from __future__ import annotations

import numpy as np

from ds_calibrate_ml.calibrators._base import BaseCalibrator
from ds_calibrate_ml.calibrators.isotonic import IsotonicCalibration


def calibrate_then_ensemble(
    calibrators: dict[str, BaseCalibrator],
    model_predictions: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Strategy 1: calibrate each model, then average predictions.

    Parameters
    ----------
    calibrators : dict
        Mapping model_name -> fitted calibrator.
    model_predictions : dict
        Mapping model_name -> raw predictions.
    weights : dict, optional
        Model weights (uniform if None).

    Returns
    -------
    np.ndarray
        Ensemble calibrated probabilities.
    """
    names = list(model_predictions.keys())
    n = len(np.asarray(list(model_predictions.values())[0]))

    if weights is None:
        w = {name: 1.0 / len(names) for name in names}
    else:
        total = sum(weights.values())
        w = {name: weights[name] / total for name in names}

    result = np.zeros(n, dtype=float)
    for name in names:
        preds = np.asarray(model_predictions[name], dtype=float)
        cal_preds = calibrators[name].transform(preds)
        result += w[name] * cal_preds

    return result


def ensemble_then_calibrate(
    model_predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
    calibrator_class: type | None = None,
    weights: dict[str, float] | None = None,
) -> tuple[BaseCalibrator, np.ndarray]:
    """Strategy 2: average raw predictions, then calibrate.

    Parameters
    ----------
    model_predictions : dict
        Mapping model_name -> raw predictions.
    y_true : array
        True labels for calibration.
    calibrator_class : type, optional
        Calibrator class to use. Defaults to IsotonicCalibration.
    weights : dict, optional
        Model weights (uniform if None).

    Returns
    -------
    tuple
        (fitted_calibrator, ensemble_calibrated_probabilities)
    """
    if calibrator_class is None:
        calibrator_class = IsotonicCalibration

    names = list(model_predictions.keys())
    n = len(np.asarray(list(model_predictions.values())[0]))

    if weights is None:
        w = {name: 1.0 / len(names) for name in names}
    else:
        total = sum(weights.values())
        w = {name: weights[name] / total for name in names}

    ensemble_raw = np.zeros(n, dtype=float)
    for name in names:
        preds = np.asarray(model_predictions[name], dtype=float)
        ensemble_raw += w[name] * preds

    y_true = np.asarray(y_true)
    cal = calibrator_class()
    cal.fit(ensemble_raw, y_true)
    ensemble_cal = cal.transform(ensemble_raw)

    return cal, ensemble_cal
