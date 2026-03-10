# Feature 10 — Multi-Model Calibration Consistency

**Branch**: `feature/10-multi-model-consistency`  
**Depends on**: Features 01–09

## Goal

Provide tools for ensuring calibration consistency across multiple models — the most operationally challenging aspect of calibration (Rahaman & Thiery, 2021). Covers shared calibration pipelines, cross-model comparison, and ensemble calibration strategies.

## Background

### The ensemble calibration paradox (Rahaman & Thiery, 2021)

- Well-calibrated ensemble members do NOT necessarily yield a well-calibrated ensemble
- If the ensemble IS well-calibrated, its performance cannot exceed the average of its calibrated members
- Naive averaging of individually calibrated models can degrade overall calibration

### Three strategies

1. **Calibrate → Ensemble**: calibrate each model individually, then combine predictions
2. **Ensemble → Calibrate**: combine raw predictions first, then calibrate the aggregate
3. **Joint calibration (ETS)**: learn weighted combination of multiple calibration maps (Zhang et al., ICML 2020)

### Critical practice

Use the SAME held-out calibration dataset for all models. Different calibration sets introduce confounding variation.

## Module Structure

```
src/ds_calibrate_ml/consistency/
├── __init__.py
├── comparison.py    # Compare calibration across models
├── pipeline.py      # Shared calibration pipeline
└── ensemble.py      # Ensemble calibration strategies
```

## Functions to Implement

### `comparison.py`

```python
def compare_calibration(
    models: dict[str, tuple[np.ndarray, np.ndarray]],
    n_bins: int = 15,
) -> pd.DataFrame | dict:
    """Compare calibration metrics across multiple models.
    
    Parameters
    ----------
    models : dict mapping model_name → (y_true, y_prob)
        All models should be evaluated on the SAME test set (y_true 
        should be identical across models for valid comparison).
    n_bins : int
    
    Returns
    -------
    dict[str, dict] — per-model metrics including:
        ece, ece_sweep, mce, brier_score, brier_reliability, 
        brier_resolution, log_loss, n_samples
    
    Raises
    ------
    ValueError if y_true arrays differ across models (different test sets).
    """

def calibration_drift(
    y_true_windows: list[np.ndarray],
    y_prob_windows: list[np.ndarray],
    window_labels: list[str] | None = None,
) -> dict:
    """Track calibration metrics across time windows for drift detection.
    
    Parameters
    ----------
    y_true_windows : list of arrays — labels per time window
    y_prob_windows : list of arrays — predictions per time window  
    window_labels : list of str — e.g., ["2024-Q1", "2024-Q2", ...]
    
    Returns
    -------
    dict with keys: ece_per_window, brier_per_window, window_labels
    """
```

### `pipeline.py`

```python
class SharedCalibrationPipeline:
    """Apply calibration to multiple models using a shared calibration dataset.
    
    Ensures all models are calibrated on the same held-out data, 
    enabling fair cross-model comparison.
    
    Parameters
    ----------
    calibrator_class : type — calibrator class (e.g., TemperatureScaling)
    calibrator_kwargs : dict — arguments passed to calibrator constructor
    
    Notes
    -----
    Critical practice: use the same calibration dataset for all models.
    Different calibration sets introduce confounding variation that 
    makes cross-model comparison unreliable (Rahaman & Thiery, 2021).
    """
    
    def fit(self, model_predictions: dict[str, np.ndarray], y_true: np.ndarray):
        """Fit a separate calibrator for each model on shared data.
        
        Parameters
        ----------
        model_predictions : dict mapping model_name → predicted probabilities/logits
        y_true : array — shared labels (same for all models)
        """
    
    def transform(self, model_predictions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Apply each model's fitted calibrator.
        
        Returns
        -------
        dict mapping model_name → calibrated probabilities
        """
    
    def compare(self, model_predictions: dict[str, np.ndarray], y_true: np.ndarray) -> dict:
        """Calibrate and then compare all models' metrics."""
```

### `ensemble.py`

```python
def calibrate_then_ensemble(
    calibrators: dict[str, BaseCalibrator],
    model_predictions: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Strategy 1: calibrate each model, then average predictions.
    
    Parameters
    ----------
    calibrators : dict mapping model_name → fitted calibrator
    model_predictions : dict mapping model_name → raw predictions
    weights : optional model weights (uniform if None)
    
    Returns
    -------
    ndarray — ensemble calibrated probabilities
    """

def ensemble_then_calibrate(
    model_predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
    calibrator_class: type = None,
    weights: dict[str, float] | None = None,
) -> tuple[BaseCalibrator, np.ndarray]:
    """Strategy 2: average raw predictions, then calibrate.
    
    Returns
    -------
    (fitted_calibrator, ensemble_calibrated_probabilities)
    """
```

## Tests

File: `tests/test_consistency/test_comparison.py`

- **Compare 3 models**: returns metrics dict with correct keys for each model
- **Validates shared test set**: raises ValueError when y_true arrays differ
- **Better model has lower ECE**: a calibrated model ranks above an overconfident one
- **Drift detection**: ECE increases across windows when injecting synthetic drift

File: `tests/test_consistency/test_pipeline.py`

- **SharedCalibrationPipeline fits and transforms** 3 models without error
- **All models calibrated on same data**: output calibrators share the same y_true
- **Compare method returns metrics** for all models

File: `tests/test_consistency/test_ensemble.py`

- **Calibrate-then-ensemble**: output is valid probabilities
- **Ensemble-then-calibrate**: output is valid probabilities
- **Both strategies improve over uncalibrated ensemble** (lower ECE)
- **Uniform weights**: all models weighted equally by default
- **Custom weights**: weighted average is correct

## Acceptance Criteria

- Comparison validates that models are evaluated on the same test set
- SharedCalibrationPipeline enforces shared calibration data
- Both ensemble strategies produce valid calibrated probabilities
- `uv run pytest tests/test_consistency/` passes
