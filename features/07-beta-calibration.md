# Feature 07 — Beta Calibration & Dirichlet Extension

**Branch**: `feature/07-beta-calibration`  
**Depends on**: Features 01, 02

## Goal

Implement beta calibration (Kull et al., AISTATS 2017) — a 3-parameter method that strictly improves on Platt scaling — and its multi-class extension, Dirichlet calibration (Kull et al., NeurIPS 2019).

## Mathematical Specification

### Beta calibration map (binary, 3 parameters)

```
p = σ(a · ln(s) − b · ln(1 − s) + c)
```

Equivalent to logistic regression on log-odds-transformed scores.

**Critical property**: when `a=1, b=1, c=0`, this is the identity function. This means beta calibration cannot damage already-calibrated models — a key advantage over Platt scaling which cannot represent identity.

- Handles inverse-sigmoid distortions from Naive Bayes and AdaBoost
- Only 1 extra parameter vs. Platt, but much more flexible
- Min data: ~500 calibration samples

### Dirichlet calibration (multi-class extension)

```
p̂_cal = softmax(W · ln(p̂) + b)
```

Where `W ∈ ℝ^{K×K}` is a linear transform in log-probability space.

With ODIR regularization (off-diagonal and intercept regularization):
- Off-diagonal elements of W are penalized toward 0
- Intercept b is penalized toward 0
- This prevents overfitting and scales to ImageNet-level class counts (1000+)

### Why Beta > Platt

- Platt: `p = σ(As + B)` — cannot represent identity, can un-calibrate good models
- Beta: `p = σ(a·ln(s) − b·ln(1−s) + c)` — includes identity (a=1,b=1,c=0)
- Beta handles both sigmoid AND inverse-sigmoid distortions

## Implementation

File: `src/ds_calibrate_ml/calibrators/beta.py`

```python
class BetaCalibration(BaseCalibrator):
    """Beta calibration for binary classification.
    
    Fits p = σ(a·ln(s) − b·ln(1−s) + c) using logistic regression 
    on log-transformed scores.
    
    Parameters
    ----------
    regularization : float, default=0.0
        L2 penalty on parameters. Increase for small datasets.
    
    Attributes
    ----------
    a_ : float — exponent for ln(s)
    b_ : float — exponent for ln(1-s)
    c_ : float — intercept
    
    Notes
    -----
    At a=1, b=1, c=0 this reduces to the identity function, meaning 
    beta calibration cannot damage already-calibrated models. This is 
    the key advantage over Platt scaling which cannot represent identity.
    
    References
    ----------
    Kull et al. (2017). Beta calibration: a well-founded and easily 
    implemented improvement on logistic calibration for binary classifiers. AISTATS.
    """
    
    def fit(self, y_prob, y_true):
        """Fit a, b, c by logistic regression on [ln(s), -ln(1-s)].
        
        Parameters
        ----------
        y_prob : array of shape (n,) — predicted probabilities in (0, 1)
        y_true : array of shape (n,) — binary labels {0, 1}
        """
        # 1. Clamp y_prob to [eps, 1-eps]
        # 2. Compute features: X = [ln(s), -ln(1-s)]
        # 3. Fit sklearn LogisticRegression on X, y_true
        # 4. Extract a_, b_ from coef_, c_ from intercept_
    
    def transform(self, y_prob):
        """Apply beta calibration.
        
        Returns calibrated probabilities σ(a·ln(s) − b·ln(1−s) + c).
        """
    
    def get_params(self):
        """Return {"a": self.a_, "b": self.b_, "c": self.c_}."""


class DirichletCalibration(BaseCalibrator):
    """Dirichlet calibration for multi-class classification.
    
    Fits p̂_cal = softmax(W · ln(p̂) + b) with optional ODIR regularization.
    
    Parameters
    ----------
    reg_lambda : float, default=0.01
        ODIR regularization strength. Penalizes off-diagonal W elements 
        and intercept b toward zero. Increase for many classes or small data.
    
    Attributes
    ----------
    W_ : ndarray of shape (k, k) — weight matrix
    b_ : ndarray of shape (k,) — bias vector
    
    References
    ----------
    Kull et al. (2019). Beyond temperature scaling: Obtaining well-calibrated 
    multi-class probabilities with Dirichlet calibration. NeurIPS.
    """
    
    def fit(self, y_prob, y_true):
        """Fit W, b via NLL minimization with ODIR regularization.
        
        Parameters
        ----------
        y_prob : array of shape (n, k) — predicted class probabilities
        y_true : array of shape (n,) — integer class labels
        """
    
    def transform(self, y_prob):
        """Apply Dirichlet calibration.
        
        Returns
        -------
        array of shape (n, k) — calibrated probabilities (rows sum to 1)
        """
    
    def get_params(self):
        """Return {"W": self.W_, "b": self.b_}."""
```

### Implementation notes

- BetaCalibration: use `sklearn.linear_model.LogisticRegression` with features `[ln(s), -ln(1-s)]`
- Clamp input probabilities to `[1e-15, 1-1e-15]` before log transform
- DirichletCalibration: use `scipy.optimize.minimize` with L-BFGS-B
  - ODIR loss = NLL + reg_lambda * (Σ W_ij² for i≠j + Σ b_k²)
  - Use log-softmax for numerical stability

## Tests

File: `tests/test_calibrators/test_beta.py`

- **Improves ECE** on `overconfident_binary` fixture
- **Preserves calibration**: on `perfectly_calibrated_binary`, ECE does not significantly worsen
- **Identity check**: when fed perfectly calibrated data, fitted a≈1, b≈1, c≈0
- **Output valid probabilities**: all in (0, 1)
- **Beats Platt on inverse-sigmoid distortion**: create data with inverse-sigmoid miscalibration (e.g., Naive Bayes), verify BetaCalibration achieves lower ECE than PlattScaling
- **get_params** returns a, b, c as floats
- **Edge case: probabilities at boundary** (very near 0 or 1) — no NaN or Inf
- **Small data warning**: fitting with <500 samples emits warning

File: `tests/test_calibrators/test_dirichlet.py`

- **Improves ECE** on `multiclass_logits` fixture (convert logits to probs first via softmax)
- **Output is valid**: rows sum to 1, all values ≥ 0
- **ODIR regularization**: with high reg_lambda, W is near-diagonal and b is near-zero
- **get_params** returns W (matrix) and b (vector) of correct shapes
- **Handles 5-class and 10-class problems** without error

## Acceptance Criteria

- BetaCalibration can represent identity (does not harm calibrated models)
- BetaCalibration outperforms PlattScaling on inverse-sigmoid distortions
- DirichletCalibration produces valid multi-class probabilities
- `uv run pytest tests/test_calibrators/test_beta.py tests/test_calibrators/test_dirichlet.py` passes
