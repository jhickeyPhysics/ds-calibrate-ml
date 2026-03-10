# Feature 05 — Temperature Scaling

**Branch**: `feature/05-temperature-scaling`  
**Depends on**: Features 01, 02

## Goal

Implement temperature scaling — the pragmatic default for neural network calibration (Guo et al., ICML 2017). A single scalar parameter T applied to logits before softmax.

## Mathematical Specification

### Softmax with temperature

```
p̂(k) = exp(z_k / T) / Σ_j exp(z_j / T)
```

- `T > 1` → softens distribution (reduces overconfidence)
- `T < 1` → sharpens distribution (increases confidence)  
- `T = 1` → original softmax (no change)

### Optimization

```
T* = argmin_T  −Σ_i Σ_k y_ik · log(softmax(z_i / T)_k)    (NLL on validation set)
```

Single scalar parameter — well-behaved unimodal landscape. Use `scipy.optimize.minimize_scalar` with bounds `[0.01, 20]`.

### Key properties

- **Parameters**: 1 (T)
- **Min data**: ~200-500 validation samples
- **Does NOT change accuracy**: uniformly rescales logits without altering argmax ordering
- **Outperforms** vector scaling (K·2 params) and matrix scaling (K²+K params) on most benchmarks
- **Requires**: access to pre-softmax logits
- **Limitation**: global-only correction, cannot fix class-specific miscalibration

### Extensions

- **Vector scaling**: per-class temperature T_k — `K` parameters
- **Matrix scaling**: full linear transform W·z + b on logits — `K² + K` parameters

## Implementation

File: `src/ds_calibrate_ml/calibrators/temperature.py`

```python
class TemperatureScaling(BaseCalibrator):
    """Temperature scaling for neural network logits.
    
    Divides logits by a learned temperature T before softmax.
    Does NOT change classification accuracy — only calibrates probabilities.
    
    Parameters
    ----------
    mode : {"single", "vector"}, default="single"
        "single": one T for all classes (standard temperature scaling)
        "vector": per-class T_k (vector scaling, more parameters)
    max_iter : int, default=100
        Maximum iterations for optimization.
    
    Attributes
    ----------
    temperature_ : float or ndarray
        Fitted temperature(s). T > 1 means model was overconfident.
    
    References
    ----------
    Guo et al. (2017). On Calibration of Modern Neural Networks. ICML.
    """
    
    def fit(self, logits, y_true):
        """Fit temperature by minimizing NLL on validation logits.
        
        Parameters
        ----------
        logits : array of shape (n, k) — pre-softmax logits
            For binary: shape (n,) or (n, 2)
        y_true : array of shape (n,) — integer class labels
        """
    
    def transform(self, logits):
        """Apply temperature scaling: softmax(logits / T).
        
        Returns
        -------
        array of shape (n, k) — calibrated probabilities
            For binary input (n,): returns (n,) of P(y=1)
        """
    
    def get_params(self):
        """Return {"temperature": self.temperature_}."""
```

### Implementation notes

- For `mode="single"`: use `scipy.optimize.minimize_scalar(method="bounded", bounds=(0.01, 20))`
- For `mode="vector"`: use `scipy.optimize.minimize` with L-BFGS-B, initial T_k = 1.0 for all k
- NLL objective must use log-softmax for numerical stability: `log_softmax(z/T) = z/T - logsumexp(z/T)`
- Handle binary input: if logits is 1D, treat as single logit (sigmoid), convert internally
- If logits is (n, 2) for binary, use full softmax

## Tests

File: `tests/test_calibrators/test_temperature.py`

- **Overconfident logits → T > 1**: fit on overconfident data, verify `temperature_ > 1.0`
- **Underconfident logits → T < 1**: fit on underconfident data, verify `temperature_ < 1.0`
- **Already calibrated → T ≈ 1**: fit on well-calibrated data, verify T is near 1.0
- **Accuracy preserved**: argmax of calibrated probs == argmax of original logits for all samples
- **ECE improves**: ECE(calibrated) < ECE(original) on overconfident multiclass logits
- **Transform outputs valid probabilities**: all in (0, 1), rows sum to 1 for multi-class
- **Binary logits**: accepts 1D input, returns 1D probabilities
- **Vector scaling**: `mode="vector"` fits K temperatures, produces valid probabilities
- **get_params** returns temperature as float (single) or array (vector)
- **Deterministic**: same input → same output across two calls
- **Edge case: uniform logits** (all zeros) — T should stay near 1, probs should be uniform

## Acceptance Criteria

- Temperature scaling follows BaseCalibrator interface
- Fitted T reflects direction of miscalibration (T>1 for overconfident)
- Classification accuracy is exactly preserved after calibration
- All tests pass: `uv run pytest tests/test_calibrators/test_temperature.py`
