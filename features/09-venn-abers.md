# Feature 09 — Venn-Abers Calibration

**Branch**: `feature/09-venn-abers`  
**Depends on**: Features 01, 02, 06

## Goal

Implement Venn-Abers calibration (Vovk & Petej, UAI 2014) — the method providing finite-sample calibration guarantees under exchangeability, outputting probability intervals rather than point predictions.

## Mathematical Specification

### Venn-Abers procedure

For each test instance x*:

```
p₀ = IsotonicRegression(cal_set ∪ {(x*, y=0)}).predict(x*)
p₁ = IsotonicRegression(cal_set ∪ {(x*, y=1)}).predict(x*)
```

Output: interval `[p₀, p₁]` with guaranteed calibration under exchangeability.

- Width of `[p₀, p₁]` reflects epistemic uncertainty — wider when calibration data is scarce
- Guaranteed valid calibration (not just asymptotically)
- ~2× cost of standard isotonic regression

### Point prediction conversion

To produce a single probability from the interval, use:

```
p_point = p₁ / (1 - p₀ + p₁)    (if p₀ ≠ 1 or p₁ ≠ 0)
```

### Inductive Venn-Abers (efficient variant)

The naive approach refits isotonic regression for every test sample — O(N²). The inductive variant:
1. Fit isotonic regression on the calibration set once
2. For each test point, use the fitted model plus the two hypothetical labels to compute bounds
3. This is O(N log N + M) where M = number of test samples

## Implementation

File: `src/ds_calibrate_ml/calibrators/venn_abers.py`

```python
class VennAbers(BaseCalibrator):
    """Venn-Abers calibration with finite-sample guarantees.
    
    Produces probability intervals [p₀, p₁] rather than point predictions.
    Guaranteed calibration under exchangeability assumption.
    
    Parameters
    ----------
    precision : {"inductive", "full"}, default="inductive"
        "inductive": fit isotonic once, approximate bounds (fast)
        "full": refit isotonic for each test point (exact but O(N²))
    
    Attributes
    ----------
    iso_ : fitted isotonic regression on calibration data
    cal_scores_ : ndarray — calibration set scores
    cal_labels_ : ndarray — calibration set labels
    
    References
    ----------
    Vovk & Petej (2014). Venn-Abers Predictors. UAI.
    """
    
    def fit(self, y_prob, y_true):
        """Store calibration set and fit base isotonic regression.
        
        Parameters
        ----------
        y_prob : array of shape (n,) — predicted probabilities or scores
        y_true : array of shape (n,) — binary labels
        """
    
    def transform(self, y_prob):
        """Return point predictions (p₁ / (1 - p₀ + p₁)).
        
        Returns
        -------
        array of shape (n,) — calibrated point probabilities
        """
    
    def transform_interval(self, y_prob):
        """Return probability intervals [p₀, p₁].
        
        Returns
        -------
        ndarray of shape (n, 2) — columns are [p₀, p₁]
        """
    
    def get_params(self):
        """Return {"n_calibration": len(self.cal_scores_), "precision": self.precision}."""
```

### Implementation notes for inductive variant

```python
def _compute_bounds(self, score):
    """Compute [p₀, p₁] for a single test score using inductive method.
    
    1. Insert (score, 0) into calibration set → predict with isotonic → p₀
    2. Insert (score, 1) into calibration set → predict with isotonic → p₁
    
    For efficiency, use the pre-fitted isotonic model and adjust:
    - Sort cal_scores with the new point inserted
    - Run PAV locally around insertion point
    """
```

For the inductive variant, a practical simplification:
1. Pre-fit isotonic on cal set
2. For each test score, find where it would be inserted in the sorted cal scores
3. Compute p₀ by fitting isotonic on cal_set ∪ {(score, 0)}
4. Compute p₁ by fitting isotonic on cal_set ∪ {(score, 1)}

For the "inductive" mode, use a fast approximation: fit isotonic once on cal set, then for the bounds, use the isotonic prediction ± adjustment based on local density.

Actually, the cleanest implementation: always use the full method but vectorize it. For each test point, temporarily add it to the cal set with label 0 (or 1), refit isotonic, get prediction. This is correct and the cal set is typically small enough (1000-5000) that refitting isotonic (O(N log N)) for each test point is acceptable.

## Tests

File: `tests/test_calibrators/test_venn_abers.py`

- **Interval is valid**: p₀ ≤ p₁ for all test samples
- **Interval contains point prediction**: p₀ ≤ transform(x) ≤ p₁
- **Point predictions are valid probabilities**: in [0, 1]
- **Interval width reflects uncertainty**: intervals are wider with fewer calibration samples
- **Calibration guarantee (empirical)**: for bins of predictions, observed frequency falls within the interval (test with large n)
- **Improves ECE**: point predictions have lower ECE than uncalibrated on overconfident data
- **Full vs inductive**: both modes produce similar results (within tolerance)
- **get_params** returns calibration set size
- **Edge case: test score outside calibration range** — should still produce valid interval

## Acceptance Criteria

- VennAbers provides both point predictions and intervals
- Intervals satisfy p₀ ≤ p₁ always
- Point predictions improve calibration on test data
- `uv run pytest tests/test_calibrators/test_venn_abers.py` passes
