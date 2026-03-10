# ds-calibrate-ml

Post-hoc calibration methods, metrics, and diagnostics for ML models.

A confident prediction is only useful if it's *accurate*. A model that says "90% chance of rain" should be right about 90% of the time. `ds-calibrate-ml` helps you measure and fix calibration — the alignment between predicted probabilities and observed frequencies.

## Installation

```bash
pip install ds-calibrate-ml
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv add ds-calibrate-ml
```

**Requires Python >= 3.10.** Dependencies: numpy, scipy, scikit-learn, matplotlib.

## Quick Start

### One-call diagnostic

```python
from ds_calibrate_ml.report import CalibrationReport

report = CalibrationReport()
result = report.generate(y_true, y_prob, model_name="XGBoost v2")
result.print()
# Outputs: ECE, Brier score, Murphy decomposition, recommended calibrator
# result.figure → reliability diagram (matplotlib Figure)
```

### Measure calibration

```python
from ds_calibrate_ml.metrics import (
    expected_calibration_error,
    brier_score,
    brier_decomposition,
    calibration_summary,
)

ece = expected_calibration_error(y_true, y_prob)
bs = brier_score(y_true, y_prob)

# Murphy decomposition: separate calibration error from discrimination
decomp = brier_decomposition(y_true, y_prob)
print(f"Reliability: {decomp.reliability:.4f}")  # calibration error component
print(f"Resolution:  {decomp.resolution:.4f}")   # discrimination component
print(f"REL - RES + UNC = Brier: {decomp.reliability - decomp.resolution + decomp.uncertainty:.4f}")

# Everything at once
summary = calibration_summary(y_true, y_prob)
# → dict with ece, ece_sweep, smooth_ece, mce, brier_score, log_loss, ...
```

### Calibrate a model

All calibrators follow a scikit-learn-style `fit`/`transform` API:

```python
from ds_calibrate_ml.calibrators import TemperatureScaling

# For neural networks — pass pre-softmax logits
cal = TemperatureScaling()
cal.fit(val_logits, val_labels)
calibrated_probs = cal.transform(test_logits)
print(f"Temperature: {cal.temperature_:.2f}")  # T > 1 means overconfident
```

```python
from ds_calibrate_ml.calibrators import IsotonicCalibration

# For any model — pass predicted probabilities
cal = IsotonicCalibration()
cal.fit(val_probs, val_labels)
calibrated_probs = cal.transform(test_probs)
```

### Let the library choose

```python
from ds_calibrate_ml.auto import auto_calibrate

# Automatic method selection based on data size and model type
calibrator, info = auto_calibrate(
    val_probs, val_labels,
    model_hint="random_forest",
    return_info=True,
)
print(info["method"])      # e.g., "IsotonicCalibration"
print(info["reason"])      # why it was chosen
print(info["ece_before"])  # ECE before calibration
print(info["ece_after"])   # ECE after calibration

test_calibrated = calibrator.transform(test_probs)
```

### Visualize

```python
from ds_calibrate_ml.visualization import reliability_diagram

fig = reliability_diagram(y_true, y_prob, show_histogram=True, show_ece=True)
fig.savefig("reliability.png")
```

## Calibrators

| Calibrator | Parameters | Min Data | Best For | Key Property |
|---|---|---|---|---|
| `PlattScaling` | 2 (A, B) | ~200 | SVMs, sigmoid distortions | Cannot represent identity — may harm calibrated models |
| `TemperatureScaling` | 1 (T) | ~200 | Neural networks (logits) | Preserves classification accuracy |
| `IsotonicCalibration` | ~N | ~1,000 | Any model with enough data | Non-parametric, handles arbitrary monotonic distortions |
| `BetaCalibration` | 3 (a, b, c) | ~500 | General purpose, Naive Bayes | Includes identity — safe for already-calibrated models |
| `DirichletCalibration` | K²+K | ~500 | Multi-class | Extends beta calibration with ODIR regularization |
| `HistogramBinning` | B bins | ~2,900 | Non-monotonic distortions | Simple, discrete output |
| `BBQ` | Ensemble | ~500 | Robust binning | Bayesian model averaging over bin counts |
| `VennAbers` | ~N | ~200 | Uncertainty quantification | Produces calibrated probability *intervals* |

### Choosing a method

**Don't know? Use `auto_calibrate`** — it applies the decision logic below automatically.

- **Neural network with logits?** Use `TemperatureScaling`. One parameter, preserves accuracy.
- **< 500 calibration samples?** Use `PlattScaling` (most data-efficient) or `BetaCalibration` (safer).
- **>= 1,000 samples, any model?** Use `IsotonicCalibration`.
- **Worried about damaging a model that might already be calibrated?** Use `BetaCalibration` — it includes the identity function as a special case (a=1, b=1, c=0), so it won't make things worse.
- **Need uncertainty intervals, not just point predictions?** Use `VennAbers` — it gives you `[p0, p1]` intervals with finite-sample calibration guarantees.

## Metrics

| Metric | Function | Range | Proper? | Notes |
|---|---|---|---|---|
| ECE | `expected_calibration_error` | [0, 1] | No | Sensitive to bin count; use `ece_sweep` for robustness |
| ECE sweep | `ece_sweep` | [0, 1] | No | Adaptive bin count, more stable than standard ECE |
| Smooth ECE | `smooth_ece` | [0, +inf) | No | Kernel-smoothed, avoids binning artifacts |
| Classwise ECE | `classwise_ece` | [0, 1] | No | Per-class ECE averaged (multi-class) |
| MCE | `maximum_calibration_error` | [0, 1] | No | Worst-case bin — important for safety-critical applications |
| Brier score | `brier_score` | [0, 1] | Yes | Mean squared error of probabilities |
| Brier decomp | `brier_decomposition` | — | — | Separates calibration (REL) from discrimination (RES) |
| Log loss | `log_loss` | [0, +inf) | Yes | Penalizes confident wrong predictions severely |

**Tip:** ECE alone is not enough. A model can have low ECE but poor discrimination. Use `brier_decomposition` to see both calibration (reliability) and discrimination (resolution) separately.

## Multi-Model Comparison

```python
from ds_calibrate_ml.consistency import compare_calibration

# All models must be evaluated on the same test set
results = compare_calibration({
    "XGBoost":       (y_true, xgb_probs),
    "LightGBM":      (y_true, lgb_probs),
    "Neural Net":    (y_true, nn_probs),
})
# → dict per model with ece, brier_score, log_loss, etc.
```

### Shared calibration pipeline

Calibrate multiple models on the *same* held-out data for fair comparison:

```python
from ds_calibrate_ml.consistency import SharedCalibrationPipeline
from ds_calibrate_ml.calibrators import IsotonicCalibration

pipeline = SharedCalibrationPipeline(IsotonicCalibration)
pipeline.fit({"xgb": xgb_val, "lgb": lgb_val}, y_val)
calibrated = pipeline.transform({"xgb": xgb_test, "lgb": lgb_test})
```

### Ensemble calibration

```python
from ds_calibrate_ml.consistency import calibrate_then_ensemble, ensemble_then_calibrate

# Strategy 1: calibrate each model, then average
ensemble_probs = calibrate_then_ensemble(fitted_calibrators, model_preds)

# Strategy 2: average raw predictions, then calibrate
calibrator, ensemble_probs = ensemble_then_calibrate(model_preds, y_true)
```

**Warning:** Individually calibrated ensemble members do NOT guarantee a calibrated ensemble (Rahaman & Thiery, 2021). Strategy 2 is often more reliable.

### Drift detection

```python
from ds_calibrate_ml.consistency import calibration_drift

drift = calibration_drift(
    [y_true_q1, y_true_q2, y_true_q3],
    [y_prob_q1, y_prob_q2, y_prob_q3],
    window_labels=["2024-Q1", "2024-Q2", "2024-Q3"],
)
# drift["ece_per_window"] → [0.02, 0.04, 0.11]  # degrading!
```

## Common Pitfalls

1. **Platt scaling on already-calibrated models.** Platt cannot represent the identity function. It *will* change predictions even if they're already calibrated. Use `BetaCalibration` instead.

2. **Isotonic regression with < 1,000 samples.** It overfits. The library warns you, but switch to `PlattScaling` or `BetaCalibration` for small datasets.

3. **Using ECE alone to evaluate calibration.** ECE is sensitive to bin count, biased in finite samples, and not a proper scoring rule. Always check Brier decomposition too.

4. **Different calibration sets for different models.** When comparing models, calibrate all of them on the *same* held-out set. Use `SharedCalibrationPipeline`.

5. **Forgetting to clamp before log.** The library handles this internally, but if you compute log loss manually, clamp probabilities to `[eps, 1-eps]` first.

## Development

```bash
uv sync --all-extras                # Install all dependencies
uv run pytest                       # Run all 144 tests
uv run ruff check .                 # Lint
uv run ruff format --check .        # Check formatting
uv run mypy src/                    # Type check
```

## Project Structure

```
src/ds_calibrate_ml/
├── metrics/          # ECE, Brier, log loss, summary
├── calibrators/      # Platt, temperature, isotonic, beta, histogram, BBQ, Venn-Abers
├── visualization/    # Reliability diagrams
├── consistency/      # Multi-model comparison, ensemble strategies, drift detection
├── auto.py           # Automatic calibrator selection
└── report.py         # One-call diagnostic reports
```

## References

- Platt (1999). *Probabilistic Outputs for SVMs.*
- Niculescu-Mizil & Caruana (2005). *Predicting Good Probabilities.* ICML.
- Guo et al. (2017). *On Calibration of Modern Neural Networks.* ICML.
- Kull et al. (2017). *Beta calibration.* AISTATS.
- Kull et al. (2019). *Beyond temperature scaling.* NeurIPS.
- Naeini et al. (2015). *Obtaining Well Calibrated Probabilities Using Bayesian Binning.* AAAI.
- Vovk & Petej (2014). *Venn-Abers Predictors.* UAI.
- Roelofs et al. (2022). *Mitigating bias in calibration error estimation.*
- Rahaman & Thiery (2021). *Uncertainty quantification and deep ensembles.*

## License

MIT
