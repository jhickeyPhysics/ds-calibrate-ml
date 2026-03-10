# Feature 06 — Isotonic Regression Calibration

**Branch**: `feature/06-isotonic-calibration`  
**Depends on**: Features 01, 02

## Goal

Implement isotonic regression calibration — the non-parametric method that handles arbitrary monotonic distortions, wrapping scikit-learn's isotonic regression with our BaseCalibrator API and adding warnings.

## Mathematical Specification

### Optimization problem

```
min  Σ_i (y_i − m(f_i))²   subject to:  m(f_i) ≤ m(f_j) whenever f_i ≤ f_j
```

Solved via the Pool Adjacent Violators (PAV) algorithm in O(N log N):
1. Sort samples by predicted probability
2. Scan left to right; if adjacent pair violates monotonicity, pool them
3. Replace pooled group with their weighted average
4. Repeat until fully monotone

### Key properties

- **Parameters**: ~N (non-parametric)
- **Min data**: ~1,000 calibration samples (overfits below this)
- **Convergence rate**: O(n^{−1/3}) — slower than parametric methods
- **No parametric assumptions** — handles any monotonic distortion
- **Output**: step function (discontinuous)
- **Outperforms Platt scaling** when calibration data ≥ 1,000 samples (Niculescu-Mizil & Caruana, 2005)

## Implementation

File: `src/ds_calibrate_ml/calibrators/isotonic.py`

```python
class IsotonicCalibration(BaseCalibrator):
    """Non-parametric isotonic regression calibration.
    
    Fits a monotonically non-decreasing step function mapping raw scores 
    to calibrated probabilities using the PAV algorithm.
    
    Parameters
    ----------
    out_of_bounds : {"clip", "nan"}, default="clip"
        How to handle test scores outside the training range.
    
    Attributes
    ----------
    isotonic_ : sklearn.isotonic.IsotonicRegression — fitted model
    n_train_ : int — number of calibration samples used
    
    Notes
    -----
    Overfits with fewer than ~1,000 calibration samples. A UserWarning 
    is issued if fit is called with fewer samples. For small datasets, 
    prefer PlattScaling or BetaCalibration.
    
    References
    ----------
    Niculescu-Mizil & Caruana (2005). Predicting Good Probabilities. ICML.
    """
    
    def fit(self, y_prob, y_true):
        """Fit isotonic regression.
        
        Parameters
        ----------
        y_prob : array of shape (n,) — predicted probabilities or scores
        y_true : array of shape (n,) — binary labels
        
        Warns
        -----
        UserWarning if n < 1000.
        """
    
    def transform(self, y_prob):
        """Apply isotonic calibration.
        
        Returns
        -------
        array of shape (n,) — calibrated probabilities
        """
    
    def get_params(self):
        """Return {"n_train": self.n_train_, "n_breakpoints": len(self.isotonic_.X_thresholds_)}."""
```

### Implementation notes

- Delegate to `sklearn.isotonic.IsotonicRegression(y_min=0, y_max=1, out_of_bounds=...)` 
- Emit `UserWarning` via `check_n_samples(n, 1000, "IsotonicCalibration")` in `fit()`
- Store `n_train_` for downstream diagnostics
- Output is clipped to [0, 1]

## Tests

File: `tests/test_calibrators/test_isotonic.py`

- **Improves ECE** on `overconfident_binary` fixture (n=1000)
- **Preserves good calibration**: on `perfectly_calibrated_binary`, ECE does not significantly worsen
- **Transform output is valid**: all values in [0, 1]
- **Monotonicity**: if input scores are sorted ascending, output is non-decreasing
- **Warning on small data**: fitting with n=100 emits UserWarning
- **No warning on sufficient data**: fitting with n=1000 does not warn
- **Out-of-bounds clip**: scores outside training range are clipped to [0, 1]
- **get_params** returns n_train and n_breakpoints as integers
- **Outperforms Platt on complex distortion**: create a non-sigmoid distortion (e.g., sinusoidal), verify isotonic achieves lower ECE than Platt
- **Edge case: duplicate scores** — should not raise

## Acceptance Criteria

- Follows BaseCalibrator interface
- Issues data-size warning appropriately
- Isotonic calibration is genuinely non-parametric (outperforms Platt on non-sigmoid distortions)
- `uv run pytest tests/test_calibrators/test_isotonic.py` passes
