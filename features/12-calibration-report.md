# Feature 12 — Calibration Report

**Branch**: `feature/12-calibration-report`  
**Depends on**: Features 01–03, 11

## Goal

Generate a comprehensive calibration report combining all metrics, reliability diagrams, and actionable recommendations. Designed for data scientists who need a one-call diagnostic of their model's calibration quality.

## Implementation

File: `src/ds_calibrate_ml/report.py`

```python
class CalibrationReport:
    """Comprehensive calibration diagnostic report.
    
    Generates metrics, visualizations, and recommendations in one call.
    
    Parameters
    ----------
    n_bins : int, default=15
    strategy : str, default="uniform"
    """
    
    def __init__(self, n_bins=15, strategy="uniform"):
        self.n_bins = n_bins
        self.strategy = strategy
    
    def generate(
        self,
        y_true,
        y_prob,
        *,
        model_name: str = "Model",
        input_type: str = "probabilities",
        model_hint: str | None = None,
    ) -> "ReportResult":
        """Generate full calibration report.
        
        Parameters
        ----------
        y_true : array of shape (n,)
        y_prob : array of shape (n,) or (n, k)
        model_name : str
        input_type : {"probabilities", "logits"}
        model_hint : str, optional
        
        Returns
        -------
        ReportResult with attributes:
            metrics : dict — all calibration metrics
            recommendation : str — suggested calibration method and reasoning
            suggested_calibrator : type — recommended calibrator class
            figure : matplotlib.Figure — reliability diagram
            summary_text : str — human-readable summary
        """
    
    def compare(
        self,
        models: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> "ComparisonResult":
        """Generate comparison report for multiple models.
        
        Parameters
        ----------
        models : dict mapping model_name → (y_true, y_prob)
        
        Returns
        -------
        ComparisonResult with attributes:
            metrics : dict[str, dict] — per-model metrics
            ranking : list[str] — models ranked by ECE (best first)
            figure : matplotlib.Figure — comparison reliability diagram
            summary_text : str
        """


class ReportResult:
    """Container for single-model report results."""
    
    def __init__(self, metrics, recommendation, suggested_calibrator, 
                 figure, summary_text):
        self.metrics = metrics
        self.recommendation = recommendation
        self.suggested_calibrator = suggested_calibrator
        self.figure = figure
        self.summary_text = summary_text
    
    def _repr_html_(self):
        """Jupyter notebook display."""
        return self.summary_text
    
    def print(self):
        """Print summary to stdout."""
        print(self.summary_text)


class ComparisonResult:
    """Container for multi-model comparison results."""
    
    def __init__(self, metrics, ranking, figure, summary_text):
        self.metrics = metrics
        self.ranking = ranking
        self.figure = figure
        self.summary_text = summary_text
```

### Summary text format

```
╔══════════════════════════════════════════════════╗
║          Calibration Report: {model_name}        ║
╠══════════════════════════════════════════════════╣
║ Samples:        {n:,}                            ║
║ ECE:            {ece:.4f}  ({interpretation})     ║
║ ECE (sweep):    {ece_sweep:.4f}                  ║
║ MCE:            {mce:.4f}                        ║
║ Brier Score:    {brier:.4f}                      ║
║   Reliability:  {rel:.4f}                        ║
║   Resolution:   {res:.4f}                        ║
║   Uncertainty:  {unc:.4f}                        ║
║ Log Loss:       {logloss:.4f}                    ║
╠══════════════════════════════════════════════════╣
║ Recommendation: {method}                         ║
║ Reason: {reason}                                 ║
╚══════════════════════════════════════════════════╝
```

ECE interpretation thresholds:
- ECE < 0.02: "well-calibrated"
- ECE < 0.05: "acceptable"
- ECE < 0.10: "moderate miscalibration"
- ECE < 0.20: "poor calibration"
- ECE ≥ 0.20: "severely miscalibrated"

### Recommendation logic

Use `suggest_calibrator` from `auto.py` to generate the recommendation.

## Tests

File: `tests/test_report.py`

- **Single model report**: returns ReportResult with all fields populated
- **Metrics match standalone**: report metrics match calling `calibration_summary` directly
- **Figure is valid**: report.figure is a matplotlib Figure with axes
- **Recommendation is a calibrator class**: `issubclass(result.suggested_calibrator, BaseCalibrator)`
- **Summary text is non-empty** and contains model name
- **ECE interpretation is correct**: well-calibrated data → "well-calibrated" in text
- **Comparison report**: ComparisonResult has ranking list sorted by ECE
- **Comparison ranking**: best-calibrated model is first in ranking
- **Comparison figure**: overlay diagram with correct number of models

## Acceptance Criteria

- `CalibrationReport().generate()` produces a complete diagnostic in one call
- Report includes metrics, visualization, and actionable recommendation
- Comparison mode ranks models and provides overlay visualization
- `uv run pytest tests/test_report.py` passes
