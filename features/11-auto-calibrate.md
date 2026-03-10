# Feature 11 — Auto-Calibrate (Method Selection Heuristic)

**Branch**: `feature/11-auto-calibrate`  
**Depends on**: Features 01–09

## Goal

Implement an automatic calibrator selection function that chooses the best method based on model type, data characteristics, and calibration set size — following the decision guide from the research.

## Decision Logic

Based on the research's data efficiency hierarchy and method suitability:

```
IF logits are available (neural network):
    IF n_cal >= 200:
        → TemperatureScaling (1 param, preserves accuracy, rarely overfits)
    ELSE:
        → TemperatureScaling with warning about small data

ELIF model_type == "svm" or distortion looks sigmoid-shaped:
    IF n_cal < 1000:
        → PlattScaling (2 params, ~200 samples sufficient)
    ELSE:
        → IsotonicCalibration

ELIF model_type in ("naive_bayes", "adaboost") or distortion is inverse-sigmoid:
    → BetaCalibration (handles inverse-sigmoid, 3 params)

ELSE (general case):
    IF n_cal < 500:
        → PlattScaling (most data-efficient parametric)
    ELIF n_cal < 1000:
        → BetaCalibration (more flexible, includes identity)
    ELSE:
        → IsotonicCalibration (non-parametric, needs ≥1000)
```

Additionally, if `strategy="safe"`, use BetaCalibration as default (can represent identity, won't damage calibrated models).

## Implementation

File: `src/ds_calibrate_ml/auto.py`

```python
def auto_calibrate(
    y_prob_or_logits,
    y_true,
    *,
    input_type: str = "probabilities",
    model_hint: str | None = None,
    strategy: str = "auto",
    return_info: bool = False,
):
    """Automatically select and fit the best calibration method.
    
    Parameters
    ----------
    y_prob_or_logits : array — predicted probabilities or raw logits
    y_true : array — true labels
    input_type : {"probabilities", "logits"}
        "logits": will use TemperatureScaling
        "probabilities": will select based on data characteristics
    model_hint : str, optional
        Hint about the source model: "neural_network", "svm", 
        "naive_bayes", "adaboost", "random_forest", "xgboost", etc.
        Helps select the appropriate calibrator.
    strategy : {"auto", "safe", "fast"}
        "auto": use the full decision tree above
        "safe": prefer BetaCalibration (won't damage calibrated models)
        "fast": prefer TemperatureScaling or PlattScaling (fewest params)
    return_info : bool, default=False
        If True, also return a dict with selection rationale.
    
    Returns
    -------
    calibrator : BaseCalibrator — fitted calibrator
    info : dict (only if return_info=True) — contains:
        - "method": str — name of selected calibrator
        - "reason": str — why this method was chosen
        - "n_calibration": int — calibration set size
        - "ece_before": float
        - "ece_after": float
    """

def suggest_calibrator(
    n_samples: int,
    *,
    input_type: str = "probabilities",
    model_hint: str | None = None,
    strategy: str = "auto",
) -> tuple[type, str]:
    """Suggest a calibrator class without fitting.
    
    Returns
    -------
    (calibrator_class, reason_string)
    """
```

## Tests

File: `tests/test_auto.py`

- **Logits input → TemperatureScaling**: `input_type="logits"` always selects TemperatureScaling
- **Small data → PlattScaling**: n=200 with `input_type="probabilities"` → Platt
- **Large data → IsotonicCalibration**: n=2000 → Isotonic
- **NB hint → BetaCalibration**: `model_hint="naive_bayes"` → Beta
- **Safe strategy → BetaCalibration**: `strategy="safe"` → Beta
- **Fast strategy → Platt or Temperature**: `strategy="fast"` picks minimal-param method
- **return_info provides rationale**: info dict has all expected keys
- **ECE improves**: `ece_after < ece_before` in info dict
- **suggest_calibrator matches auto_calibrate**: suggested class matches what auto_calibrate uses
- **Edge case: tiny data (n=50)** → still works, emits warning

## Acceptance Criteria

- auto_calibrate selects appropriate methods based on documented decision logic
- Selection rationale is transparent via return_info
- ECE improves in all test cases
- `uv run pytest tests/test_auto.py` passes
