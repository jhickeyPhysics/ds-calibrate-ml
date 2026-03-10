# Feature 08 — Histogram Binning & BBQ

**Branch**: `feature/08-histogram-binning`  
**Depends on**: Features 01, 02

## Goal

Implement histogram binning (Zadrozny & Elkan, 2001) and Bayesian Binning into Quantiles (BBQ, Naeini et al., AAAI 2015).

## Mathematical Specification

### Histogram binning

```
θ_b = (1/n_b) Σ_{i∈B_b} y_i        (empirical positive fraction in bin b)
p̂(x) = θ_b   where f(x) ∈ B_b      (output = bin's fraction)
```

- Partition predictions into B equal-width bins
- Each bin's calibrated output = fraction of positives in that bin
- **No parametric assumptions**, can handle non-monotonic distortions
- **Produces discontinuities** at bin boundaries
- **Data hungry**: needs ~2,900 samples for ECE < 0.1 with 10 bins (Gupta & Ramdas, 2021)

### Bayesian Binning into Quantiles (BBQ)

```
p̂(x) = Σ_M w_M · p̂_M(x)
w_M = Score(M) / Σ Score(M')
```

- Bayesian model averaging over multiple equal-frequency (quantile) binning schemes
- Tries multiple bin counts (e.g., 2 to max_bins)
- Scores each scheme using the BDeu Bayesian score
- Averages predictions from top models weighted by score
- More robust than histogram binning; competitive with isotonic regression
- ~10× slower than temperature scaling

## Implementation

File: `src/ds_calibrate_ml/calibrators/histogram.py`

```python
class HistogramBinning(BaseCalibrator):
    """Histogram binning calibration.
    
    Parameters
    ----------
    n_bins : int, default=15
    strategy : {"uniform", "quantile"}, default="uniform"
    
    Attributes
    ----------
    bin_edges_ : ndarray — bin boundaries
    bin_values_ : ndarray — calibrated probability per bin (empirical positive rate)
    
    Notes
    -----
    Very data-hungry: Gupta & Ramdas (2021) showed that achieving 
    ECE < 0.1 with 10 bins requires ~2,900 samples. Produces 
    discontinuous calibration maps.
    """
    
    def fit(self, y_prob, y_true):
        """Compute bin boundaries and per-bin positive fractions."""
    
    def transform(self, y_prob):
        """Map each prediction to its bin's calibrated value."""
    
    def get_params(self):
        """Return {"n_bins": ..., "bin_edges": ..., "bin_values": ...}."""


class BBQ(BaseCalibrator):
    """Bayesian Binning into Quantiles (BBQ).
    
    Bayesian model averaging over multiple equal-frequency binning 
    schemes. More robust than HistogramBinning.
    
    Parameters
    ----------
    max_bins : int, default=20
        Maximum number of bins to try.
    
    Attributes
    ----------
    models_ : list[HistogramBinning] — component models
    weights_ : ndarray — Bayesian model weights
    
    References
    ----------
    Naeini et al. (2015). Obtaining Well Calibrated Probabilities 
    Using Bayesian Binning. AAAI.
    """
    
    def fit(self, y_prob, y_true):
        """Fit multiple quantile binning schemes and compute weights.
        
        For each bin count b in [2, max_bins]:
          1. Fit HistogramBinning(n_bins=b, strategy="quantile")
          2. Compute BDeu score for the binning
          3. Store model and score
        Normalize scores to get weights.
        """
    
    def transform(self, y_prob):
        """Weighted average of all binning models' predictions."""
    
    def get_params(self):
        """Return {"n_models": ..., "weights": ..., "best_n_bins": ...}."""
```

### BDeu score computation

```python
def _bdeu_score(y_true, bin_assignments, n_bins):
    """Compute BDeu (Bayesian Dirichlet equivalent uniform) score.
    
    For each bin: log P(data | bin) using Beta-Binomial conjugate model
    with uniform prior (alpha=1).
    
    Score = Σ_b [log Γ(α_b) - log Γ(α_b + n_b) + 
                  log Γ(α_b/2 + n_b+) + log Γ(α_b/2 + n_b-) - 
                  2·log Γ(α_b/2)]
    
    where α_b = 2/n_bins (BDeu equivalent sample size = 2).
    """
```

## Tests

File: `tests/test_calibrators/test_histogram.py`

- **Improves ECE** on overconfident data with n≥2000
- **Discrete output**: calibrated probabilities take at most n_bins distinct values
- **Quantile strategy produces equal-frequency bins**: bin counts are approximately equal
- **Large data warning**: fitting with <2900 samples for 10 bins notes data may be insufficient
- **get_params returns bin structure**

File: `tests/test_calibrators/test_bbq.py`

- **Improves ECE** on overconfident data
- **Outperforms single histogram binning** (lower ECE) — BBQ averages away bin-selection sensitivity
- **Weights sum to 1**
- **More models with small max_bins** → fewer component models
- **Output probabilities are valid**: in [0, 1]

## Acceptance Criteria

- HistogramBinning produces discrete calibrated outputs
- BBQ performs Bayesian model averaging and outperforms single binning
- `uv run pytest tests/test_calibrators/test_histogram.py tests/test_calibrators/test_bbq.py` passes
