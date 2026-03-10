# Feature 02 — Calibration Metrics

**Branch**: `feature/02-calibration-metrics`  
**Depends on**: Feature 01

## Goal

Implement all standard and modern calibration metrics in `src/ds_calibrate_ml/metrics/`. These are pure functions (no fitting), accepting numpy arrays of true labels and predicted probabilities.

## Module Structure

```
src/ds_calibrate_ml/metrics/
├── __init__.py          # Re-export all public functions
├── _binning.py          # Shared binning logic (equal-width, equal-mass)
├── ece.py               # ECE, ECE_sweep, classwise ECE, SmoothECE
├── mce.py               # Maximum Calibration Error
├── brier.py             # Brier score + Murphy decomposition
├── logloss.py           # Log loss (cross-entropy)
└── summary.py           # calibration_summary() returning all metrics as dict
```

## Functions to Implement

### `_binning.py` — Shared binning utilities

```python
def compute_bins(y_true, y_prob, n_bins=15, strategy="uniform"):
    """Bin predictions and compute per-bin accuracy, confidence, and count.
    
    Parameters
    ----------
    y_true : array-like of shape (n,)
    y_prob : array-like of shape (n,)  — predicted P(y=1) for binary
    n_bins : int
    strategy : {"uniform", "quantile"}
        "uniform" = equal-width bins (standard ECE)
        "quantile" = equal-mass bins (ECE_sweep / adaptive)
    
    Returns
    -------
    bin_accs : ndarray of shape (n_bins_actual,) — mean accuracy per bin
    bin_confs : ndarray of shape (n_bins_actual,) — mean confidence per bin
    bin_counts : ndarray of shape (n_bins_actual,) — sample count per bin
    """
```

Note: empty bins must be excluded from returned arrays. The number of actual bins may be < n_bins.

### `ece.py` — Expected Calibration Error family

```python
def expected_calibration_error(y_true, y_prob, n_bins=15, strategy="uniform"):
    """Standard ECE: weighted average of |acc(b) - conf(b)| across bins.
    
    ECE = Σ_b (n_b / N) · |acc(b) − conf(b)|
    
    Parameters
    ----------
    y_true : array-like of shape (n,)
    y_prob : array-like of shape (n,) or (n, k) for multi-class
        If 2D, uses top-class confidence (confidence calibration).
    n_bins : int, default=15
    strategy : {"uniform", "quantile"}, default="uniform"
    
    Returns
    -------
    float — ECE value in [0, 1]
    
    Notes
    -----
    Known pitfalls (Nixon et al. 2019, Roelofs et al. 2022):
    - Sensitive to bin count and strategy
    - Finite-sample bias (overestimates error for calibrated models)
    - Not a proper scoring rule
    Use `ece_sweep` or `smooth_ece` for more robust estimation.
    """

def ece_sweep(y_true, y_prob, min_bins=5, max_bins=50):
    """ECE_sweep (Roelofs et al. 2022): equal-mass bins with adaptive bin count.
    
    Tries bin counts from min_bins to max_bins using quantile strategy,
    selects the count that preserves monotonicity of the reliability curve.
    
    Returns
    -------
    float — ECE_sweep value
    """

def classwise_ece(y_true, y_prob, n_bins=15, strategy="uniform"):
    """Classwise ECE for multi-class: average ECE across all K classes.
    
    For each class k, treats P(y=k) as a binary calibration problem.
    
    Parameters
    ----------
    y_true : array of shape (n,) — integer class labels
    y_prob : array of shape (n, k) — predicted class probabilities
    
    Returns
    -------
    float — average classwise ECE
    """

def smooth_ece(y_true, y_prob, bandwidth=None):
    """SmoothECE (Błasiok & Nakkiran, ICLR 2024): kernel-smoothed calibration error.
    
    Replaces hard binning with Gaussian kernel smoothing.
    If bandwidth is None, use Silverman's rule.
    
    Returns
    -------
    float — SmoothECE value
    """
```

### `mce.py` — Maximum Calibration Error

```python
def maximum_calibration_error(y_true, y_prob, n_bins=15, strategy="uniform"):
    """MCE: worst-case bin calibration gap.
    
    MCE = max_b |acc(b) − conf(b)|
    
    Critical for safety-critical applications (medical, autonomous driving).
    """
```

### `brier.py` — Brier Score and Murphy Decomposition

```python
def brier_score(y_true, y_prob):
    """Brier score: mean squared error of probability estimates.
    
    BS = (1/N) Σ_i (p̂_i − y_i)²
    
    Range [0, 1], lower is better. Strictly proper scoring rule.
    """

def brier_decomposition(y_true, y_prob, n_bins=15):
    """Murphy decomposition (1973) of Brier score.
    
    BS = REL − RES + UNC
    
    where:
      REL = (1/N) Σ_b n_b · (ō_b − p̄_b)²    (reliability / calibration error)
      RES = (1/N) Σ_b n_b · (ō_b − ō)²        (resolution / informativeness)  
      UNC = ō · (1 − ō)                         (uncertainty / inherent difficulty)
    
    ō_b = fraction of positives in bin b
    p̄_b = mean predicted probability in bin b
    ō   = overall positive rate
    
    Returns
    -------
    BrierDecomposition (namedtuple with fields: reliability, resolution, uncertainty, brier_score)
    
    Notes
    -----
    Two models with identical Brier scores may differ dramatically in 
    calibration (REL) vs. discrimination (RES). This decomposition reveals 
    whether improvements come from better calibration or sharper predictions.
    """
```

### `logloss.py`

```python
def log_loss(y_true, y_prob):
    """Negative log-likelihood / cross-entropy loss.
    
    Strictly proper scoring rule. Penalizes confident wrong predictions
    far more severely than Brier (logarithmic vs. quadratic penalty).
    Clamp probabilities to [eps, 1-eps] to avoid log(0).
    """
```

### `summary.py`

```python
def calibration_summary(y_true, y_prob, n_bins=15):
    """Compute all calibration metrics in one call.
    
    Returns
    -------
    dict with keys: ece, ece_sweep, smooth_ece, mce, brier_score,
                    brier_reliability, brier_resolution, brier_uncertainty,
                    log_loss, n_samples
    """
```

## Tests

File: `tests/test_metrics/test_ece.py`

- **Perfectly calibrated data → ECE near 0** (use `perfectly_calibrated_binary` fixture, assert ECE < 0.05)
- **Constant prediction at base rate → ECE = 0** (predict ō for all samples)
- **Maximally miscalibrated → ECE near 1** (predict 1.0 for all but all labels are 0)
- **Equal-width vs equal-mass bins give different values** on skewed data
- **ECE_sweep returns a value ≤ standard ECE** on well-calibrated data (generally true)
- **Classwise ECE works with 2D probabilities** (shape (n, k))
- **SmoothECE returns finite value** and is ≥ 0
- **Edge case: single sample** — should not raise
- **Edge case: all same class** — should not raise

File: `tests/test_metrics/test_mce.py`

- MCE ≥ ECE always (MCE is max, ECE is weighted average)
- Perfectly calibrated → MCE < 0.1

File: `tests/test_metrics/test_brier.py`

- **Brier score of perfect predictions is 0** (predict exactly y_true)
- **Brier score of worst predictions is 1** (predict 1-y_true)
- **Brier score = 0.25 for constant 0.5 prediction with balanced classes**
- **Murphy decomposition sums correctly**: `REL - RES + UNC ≈ brier_score` (within tolerance)
- **REL = 0 for perfectly calibrated data** (approximately)
- **UNC depends only on base rate**, not predictions

File: `tests/test_metrics/test_logloss.py`

- Log loss of perfect predictions is near 0
- Log loss handles probabilities at 0 and 1 (clamping)
- Log loss > Brier score for confident wrong predictions

File: `tests/test_metrics/test_summary.py`

- Returns all expected keys
- All values are finite floats

## Acceptance Criteria

- All metric functions match the mathematical definitions from the research
- `uv run pytest tests/test_metrics/` passes
- Murphy decomposition identity holds to within 1e-6 tolerance
- All functions handle both 1D binary and 2D multi-class inputs where applicable
