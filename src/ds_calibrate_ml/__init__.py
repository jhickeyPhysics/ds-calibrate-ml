"""ds-calibrate-ml: Post-hoc calibration methods, metrics, and diagnostics for ML models."""

from ds_calibrate_ml.auto import auto_calibrate, suggest_calibrator
from ds_calibrate_ml.calibrators import (
    BBQ,
    BaseCalibrator,
    BetaCalibration,
    DirichletCalibration,
    HistogramBinning,
    IsotonicCalibration,
    PlattScaling,
    TemperatureScaling,
    VennAbers,
)
from ds_calibrate_ml.consistency import (
    SharedCalibrationPipeline,
    calibrate_then_ensemble,
    calibration_drift,
    compare_calibration,
    ensemble_then_calibrate,
)
from ds_calibrate_ml.metrics import (
    BrierDecomposition,
    brier_decomposition,
    brier_score,
    calibration_summary,
    classwise_ece,
    ece_sweep,
    expected_calibration_error,
    log_loss,
    maximum_calibration_error,
    smooth_ece,
)
from ds_calibrate_ml.report import CalibrationReport
from ds_calibrate_ml.visualization import reliability_diagram, reliability_diagram_comparison

__version__ = "0.1.0"

__all__ = [
    # Calibrators
    "BaseCalibrator",
    "PlattScaling",
    "TemperatureScaling",
    "IsotonicCalibration",
    "BetaCalibration",
    "DirichletCalibration",
    "HistogramBinning",
    "BBQ",
    "VennAbers",
    # Metrics
    "expected_calibration_error",
    "ece_sweep",
    "smooth_ece",
    "classwise_ece",
    "maximum_calibration_error",
    "brier_score",
    "brier_decomposition",
    "BrierDecomposition",
    "log_loss",
    "calibration_summary",
    # Visualization
    "reliability_diagram",
    "reliability_diagram_comparison",
    # Consistency
    "compare_calibration",
    "calibration_drift",
    "SharedCalibrationPipeline",
    "calibrate_then_ensemble",
    "ensemble_then_calibrate",
    # Auto & Report
    "auto_calibrate",
    "suggest_calibrator",
    "CalibrationReport",
]
