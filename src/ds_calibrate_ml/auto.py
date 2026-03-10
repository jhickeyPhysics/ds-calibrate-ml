"""Automatic calibrator selection."""

from __future__ import annotations

import numpy as np

from ds_calibrate_ml.calibrators._base import BaseCalibrator
from ds_calibrate_ml.calibrators.beta import BetaCalibration
from ds_calibrate_ml.calibrators.isotonic import IsotonicCalibration
from ds_calibrate_ml.calibrators.platt import PlattScaling
from ds_calibrate_ml.calibrators.temperature import TemperatureScaling
from ds_calibrate_ml.metrics.ece import expected_calibration_error


def suggest_calibrator(
    n_samples: int,
    *,
    input_type: str = "probabilities",
    model_hint: str | None = None,
    strategy: str = "auto",
) -> tuple[type, str]:
    """Suggest a calibrator class without fitting.

    Parameters
    ----------
    n_samples : int
        Number of calibration samples.
    input_type : {"probabilities", "logits"}
        Type of input data.
    model_hint : str, optional
        Hint about the source model type.
    strategy : {"auto", "safe", "fast"}
        Selection strategy.

    Returns
    -------
    tuple
        (calibrator_class, reason_string)
    """
    if strategy == "safe":
        if input_type == "logits":
            return (
                TemperatureScaling,
                "Safe strategy with logits: TemperatureScaling preserves accuracy",
            )
        return (
            BetaCalibration,
            "Safe strategy: BetaCalibration includes identity, won't damage calibrated models",
        )

    if strategy == "fast":
        if input_type == "logits":
            return TemperatureScaling, "Fast strategy: TemperatureScaling (1 parameter)"
        return PlattScaling, "Fast strategy: PlattScaling (2 parameters)"

    # strategy == "auto"
    if input_type == "logits":
        return (
            TemperatureScaling,
            "Logits available: TemperatureScaling (1 param, preserves accuracy)",
        )

    if model_hint in ("naive_bayes", "adaboost"):
        return (
            BetaCalibration,
            f"Model hint '{model_hint}': BetaCalibration handles inverse-sigmoid",
        )

    if model_hint == "svm":
        if n_samples < 1000:
            return PlattScaling, "SVM with small data: PlattScaling (designed for SVMs)"
        return IsotonicCalibration, "SVM with sufficient data: IsotonicCalibration"

    # General case
    if n_samples < 500:
        return PlattScaling, f"n={n_samples}: PlattScaling (most data-efficient)"
    elif n_samples < 1000:
        return (
            BetaCalibration,
            f"n={n_samples}: BetaCalibration (flexible, includes identity)",
        )
    else:
        return (
            IsotonicCalibration,
            f"n={n_samples}: IsotonicCalibration (non-parametric)",
        )


def auto_calibrate(
    y_prob_or_logits: np.ndarray,
    y_true: np.ndarray,
    *,
    input_type: str = "probabilities",
    model_hint: str | None = None,
    strategy: str = "auto",
    return_info: bool = False,
) -> BaseCalibrator | tuple[BaseCalibrator, dict]:
    """Automatically select and fit the best calibration method.

    Parameters
    ----------
    y_prob_or_logits : array
        Predicted probabilities or raw logits.
    y_true : array
        True labels.
    input_type : {"probabilities", "logits"}
        "logits" will use TemperatureScaling.
    model_hint : str, optional
        Hint about the source model type.
    strategy : {"auto", "safe", "fast"}
        Selection strategy.
    return_info : bool, default=False
        If True, also return a dict with selection rationale.

    Returns
    -------
    calibrator : BaseCalibrator
        Fitted calibrator.
    info : dict (only if return_info=True)
        Selection rationale and metrics.
    """
    y_prob_or_logits = np.asarray(y_prob_or_logits, dtype=float)
    y_true = np.asarray(y_true)
    n = len(y_true)

    cal_class, reason = suggest_calibrator(
        n, input_type=input_type, model_hint=model_hint, strategy=strategy
    )

    calibrator = cal_class()
    calibrator.fit(y_prob_or_logits, y_true)

    if return_info:
        calibrated = calibrator.transform(y_prob_or_logits)

        # Compute ECE — need probabilities for ECE
        if input_type == "logits":
            if y_prob_or_logits.ndim == 1:
                probs_before = 1 / (1 + np.exp(-y_prob_or_logits))
            else:
                exp_l = np.exp(y_prob_or_logits - np.max(y_prob_or_logits, axis=1, keepdims=True))
                probs_before = exp_l / exp_l.sum(axis=1, keepdims=True)
        else:
            probs_before = y_prob_or_logits

        ece_before = expected_calibration_error(y_true, probs_before)
        ece_after = expected_calibration_error(y_true, calibrated)

        info = {
            "method": cal_class.__name__,
            "reason": reason,
            "n_calibration": n,
            "ece_before": ece_before,
            "ece_after": ece_after,
        }
        return calibrator, info

    return calibrator
