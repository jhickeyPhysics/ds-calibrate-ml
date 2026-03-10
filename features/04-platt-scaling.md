# Feature 04 — Platt Scaling

**Branch**: `feature/04-platt-scaling`  
**Depends on**: Features 01, 02

## Goal

Implement Platt scaling (logistic calibration) as a calibrator following the BaseCalibrator interface. This is a 2-parameter post-hoc method originally developed for SVMs (Platt, 1999).

## Mathematical Specification

### Calibration map

```
p(y=1 | f(x)) = σ(A · f(x) + B) = 1 / (1 + exp(−(A · f(x) + B)))
```

Where `f(x)` is the raw model score/logit and `A, B` are learned parameters.

### Optimization objective (NLL with Platt's label smoothing)

```
min_{A,B}  −Σ_i [ t_i · log(p_i) + (1 − t_i) · log(1 − p_i) ]
```

With soft targets to prevent overfitting on small calibration sets:
```
t₊ = (N₊ + 1) / (N₊ + 2)    (for positive samples)
t₋ = 1 / (N₋ + 2)            (for negative samples)
```

Where `N₊` = number of positive samples, `N₋` = number of negative samples.

### Key properties

- **Parameters**: 2 (A, B) — very resistant to overfitting
- **Min data**: ~200 calibration samples
- **Best for**: SVMs, models with sigmoid-shaped miscalibration
- **Critical weakness**: rigid sigmoid assumption, CANNOT represent the identity function — can un-calibrate already well-calibrated models
- **Fails for**: Naive Bayes / AdaBoost distortions (inverse-sigmoid shape)

## Implementation

File: `src/ds_calibrate_ml/calibrators/platt.py`

```python
class PlattScaling(BaseCalibrator):
    """Platt scaling (logistic calibration).
    
    Fits p(y=1|s) = σ(A·s + B) on a held-out calibration set using
    NLL with Platt's label smoothing.
    
    Parameters
    ----------
    use_label_smoothing : bool, default=True
        Use Platt's soft targets t₊=(N₊+1)/(N₊+2), t₋=1/(N₋+2).
        Prevents overfitting when calibration set is small.
    
    Attributes
    ----------
    A_ : float — fitted slope
    B_ : float — fitted intercept
    
    Notes
    -----
    Platt scaling cannot represent the identity function, so it can 
    degrade already well-calibrated models. Consider BetaCalibration 
    (which includes identity as a special case) if this is a concern.
    
    References
    ----------
    Platt (1999). Probabilistic Outputs for SVMs.
    """
    
    def fit(self, scores, y_true):
        """Fit A, B via NLL minimization.
        
        Parameters
        ----------
        scores : array of shape (n,) — raw model scores or logits
        y_true : array of shape (n,) — binary labels {0, 1}
        """
        # Use scipy.optimize.minimize with L-BFGS-B
        # Initialize A=0, B=log((N₋+1)/(N₊+1))
    
    def transform(self, scores):
        """Apply calibration: return σ(A·scores + B).
        
        Parameters
        ----------
        scores : array of shape (n,) — raw scores
        
        Returns
        -------
        array of shape (n,) — calibrated probabilities in (0, 1)
        """
    
    def get_params(self):
        """Return {"A": self.A_, "B": self.B_}."""
```

### Optimization details

- Use `scipy.optimize.minimize` with method `"L-BFGS-B"`
- Objective function: NLL with soft targets
- Initial values: `A_init = 0`, `B_init = log((N₋ + 1) / (N₊ + 1))`
- No bounds needed on A, B

## Tests

File: `tests/test_calibrators/test_platt.py`

- **Fits without error** on `overconfident_binary` fixture
- **Improves ECE**: ECE after PlattScaling < ECE before on overconfident data
- **get_params returns A and B** as floats
- **Transform outputs valid probabilities**: all in (0, 1)
- **fit_transform matches fit + transform** separately
- **Label smoothing effect**: with smoothing=True, soft targets differ from hard {0,1}
- **Preserves ranking**: Spearman correlation between input scores and output probs ≈ 1.0 (Platt scaling is monotonic)
- **Cannot represent identity**: fit on already-calibrated data, verify ECE does not significantly improve (may even slightly worsen) — document this as expected behavior
- **Small data warning**: fitting on <200 samples triggers UserWarning via `check_n_samples`
- **Edge case: constant scores** — should not raise, returns constant probabilities
- **Edge case: all same label** — should handle gracefully

## Acceptance Criteria

- PlattScaling follows BaseCalibrator interface (fit/transform/fit_transform/get_params)
- ECE improves on synthetic overconfident data
- All tests pass: `uv run pytest tests/test_calibrators/test_platt.py`
- Platt's label smoothing is correctly implemented per the original paper
