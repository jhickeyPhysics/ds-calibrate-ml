# CLAUDE.md — calibrate-ml

## Project Overview

`ds-calibrate-ml` is a Python package for ML model calibration targeting data scientists. It provides post-hoc calibration methods (Platt, temperature, isotonic, beta, histogram binning, BBQ, Venn-Abers), calibration metrics (ECE, ECE_sweep, SmoothECE, MCE, Brier score with Murphy decomposition, log loss), reliability diagram visualization, multi-model calibration consistency tools, automatic method selection, and one-call diagnostic reports.

The API follows scikit-learn conventions (fit/transform) and supports both binary and multi-class classification.

## Tech Stack

- **Package manager**: `uv` — use `uv init`, `uv add`, `uv run`, `uv sync`
- **Python**: >=3.10
- **Core deps**: numpy, scipy, scikit-learn, matplotlib
- **Dev deps**: pytest, pytest-cov, ruff, mypy
- **Build**: hatchling

## Commands

```bash
uv sync                          # Install all dependencies
uv run pytest                    # Run all tests
uv run pytest tests/test_X.py   # Run specific test file
uv run ruff check .              # Lint
uv run ruff format .             # Format
uv run ruff format --check .     # Check formatting without changing
uv run mypy src/                 # Type check
```

## Project Structure

```
ds-calibrate-ml/
├── CLAUDE.md                    # This file — read first
├── README.md
├── pyproject.toml
├── features/                    # Feature specs (read-only reference)
│   ├── 01-project-setup.md
│   ├── 02-calibration-metrics.md
│   ├── 03-reliability-diagrams.md
│   ├── 04-platt-scaling.md
│   ├── 05-temperature-scaling.md
│   ├── 06-isotonic-calibration.md
│   ├── 07-beta-calibration.md
│   ├── 08-histogram-binning.md
│   ├── 09-venn-abers.md
│   ├── 10-multi-model-consistency.md
│   ├── 11-auto-calibrate.md
│   └── 12-calibration-report.md
├── src/
│   └── ds_calibrate_ml/
│       ├── __init__.py          # __version__, top-level imports
│       ├── _types.py            # ArrayLike type alias
│       ├── _validation.py       # Input validation helpers
│       ├── metrics/
│       │   ├── __init__.py      # Re-export all metric functions
│       │   ├── _binning.py      # Shared binning (equal-width, equal-mass)
│       │   ├── ece.py           # ECE, ECE_sweep, classwise_ece, smooth_ece
│       │   ├── mce.py           # Maximum Calibration Error
│       │   ├── brier.py         # Brier score + Murphy decomposition
│       │   ├── logloss.py       # Log loss
│       │   └── summary.py       # calibration_summary() → dict
│       ├── calibrators/
│       │   ├── __init__.py      # Re-export all calibrator classes
│       │   ├── _base.py         # BaseCalibrator ABC
│       │   ├── platt.py         # PlattScaling
│       │   ├── temperature.py   # TemperatureScaling
│       │   ├── isotonic.py      # IsotonicCalibration
│       │   ├── beta.py          # BetaCalibration, DirichletCalibration
│       │   ├── histogram.py     # HistogramBinning, BBQ
│       │   └── venn_abers.py    # VennAbers
│       ├── visualization/
│       │   ├── __init__.py
│       │   └── reliability.py   # reliability_diagram, comparison
│       ├── consistency/
│       │   ├── __init__.py
│       │   ├── comparison.py    # compare_calibration, calibration_drift
│       │   ├── pipeline.py      # SharedCalibrationPipeline
│       │   └── ensemble.py      # calibrate_then_ensemble, ensemble_then_calibrate
│       ├── auto.py              # auto_calibrate, suggest_calibrator
│       └── report.py            # CalibrationReport
└── tests/
    ├── conftest.py              # Shared fixtures
    ├── test_setup.py
    ├── test_metrics/
    │   ├── test_ece.py
    │   ├── test_mce.py
    │   ├── test_brier.py
    │   ├── test_logloss.py
    │   └── test_summary.py
    ├── test_calibrators/
    │   ├── test_platt.py
    │   ├── test_temperature.py
    │   ├── test_isotonic.py
    │   ├── test_beta.py
    │   ├── test_dirichlet.py
    │   ├── test_histogram.py
    │   ├── test_bbq.py
    │   └── test_venn_abers.py
    ├── test_visualization/
    │   └── test_reliability.py
    ├── test_consistency/
    │   ├── test_comparison.py
    │   ├── test_pipeline.py
    │   └── test_ensemble.py
    ├── test_auto.py
    └── test_report.py
```

## Git Workflow

**Every feature is developed on its own branch and merged to main via merge commit.**

### Implementing a feature

```bash
# 1. Read the feature spec first
cat features/XX-feature-name.md

# 2. Create branch from main
git checkout main
git checkout -b feature/XX-feature-name

# 3. Implement with tests (tests go in first or alongside code)
# ... write code ...

# 4. Verify
uv run pytest                     # All tests pass
uv run ruff check .               # No lint errors
uv run ruff format --check .      # Formatting correct

# 5. Commit
git add -A
git commit -m "feat: short description of feature"

# 6. Merge to main
git checkout main
git merge feature/XX-feature-name

# 7. Clean up
git branch -d feature/XX-feature-name
```

### Fixing a bug

```bash
# 1. Create branch
git checkout main
git checkout -b fix/description-of-bug

# 2. Write a regression test FIRST that reproduces the bug
#    This test MUST FAIL before the fix
uv run pytest tests/path/to/test.py -k test_regression_name  # should FAIL

# 3. Fix the bug
# ... edit code ...

# 4. Verify the regression test now passes
uv run pytest tests/path/to/test.py -k test_regression_name  # should PASS
uv run pytest                                                  # all tests pass

# 5. Commit and merge
git add -A
git commit -m "fix: description of what was wrong"
git checkout main
git merge fix/description-of-bug
git branch -d fix/description-of-bug
```

## Implementation Order

Features MUST be implemented in order — later features depend on earlier ones:

| # | Feature | Branch | Key Deliverables |
|---|---------|--------|------------------|
| 01 | Project Setup | `feature/01-project-setup` | pyproject.toml, package skeleton, BaseCalibrator, conftest fixtures, validation utils |
| 02 | Calibration Metrics | `feature/02-calibration-metrics` | ECE, ECE_sweep, SmoothECE, MCE, Brier (Murphy decomp), log loss, calibration_summary |
| 03 | Reliability Diagrams | `feature/03-reliability-diagrams` | reliability_diagram, reliability_diagram_comparison |
| 04 | Platt Scaling | `feature/04-platt-scaling` | PlattScaling calibrator with label smoothing |
| 05 | Temperature Scaling | `feature/05-temperature-scaling` | TemperatureScaling (single T, vector mode) |
| 06 | Isotonic Calibration | `feature/06-isotonic-calibration` | IsotonicCalibration with data-size warnings |
| 07 | Beta Calibration | `feature/07-beta-calibration` | BetaCalibration + DirichletCalibration |
| 08 | Histogram Binning | `feature/08-histogram-binning` | HistogramBinning + BBQ |
| 09 | Venn-Abers | `feature/09-venn-abers` | VennAbers with interval and point predictions |
| 10 | Multi-Model Consistency | `feature/10-multi-model-consistency` | compare_calibration, SharedCalibrationPipeline, ensemble strategies |
| 11 | Auto-Calibrate | `feature/11-auto-calibrate` | auto_calibrate, suggest_calibrator |
| 12 | Calibration Report | `feature/12-calibration-report` | CalibrationReport with metrics + plots + recommendations |

## Calibrator API Contract

All calibrators inherit from `BaseCalibrator` and implement:

```python
class BaseCalibrator(ABC):
    def fit(self, y_prob_or_logits, y_true) -> self:       # Fit on validation data
    def transform(self, y_prob_or_logits) -> np.ndarray:   # Apply calibration
    def fit_transform(self, y_prob_or_logits, y_true) -> np.ndarray:
    def get_params(self) -> dict:                           # Return fitted parameters
```

Input/output conventions:
- **Binary**: input shape `(n,)`, output shape `(n,)` of P(y=1)
- **Multi-class**: input shape `(n, k)`, output shape `(n, k)` where rows sum to 1
- **Logits** (temperature scaling): pre-softmax values, can be any real number
- **Probabilities** (all others): values in [0, 1]

## Metrics API Contract

All metric functions are stateless and accept numpy arrays:

```python
def metric_name(y_true: np.ndarray, y_prob: np.ndarray, **kwargs) -> float | namedtuple
```

- `y_true`: integer labels, shape `(n,)`
- `y_prob`: predicted probabilities, shape `(n,)` for binary or `(n, k)` for multi-class
- Return float for scalar metrics, namedtuple for decompositions

## Coding Standards

- **Docstrings**: numpy-style on all public functions and classes
- **Type hints**: on all function signatures
- **No bare except**: always catch specific exceptions
- **Array operations**: use numpy, avoid Python loops on data
- **Probability clamping**: use `clamp_probabilities(p, eps=1e-15)` before any log operation
- **Input coercion**: use `np.asarray()` at function entry to accept lists
- **Line length**: 99 chars (configured in ruff)

## Testing Standards

- Every public function has at least one test
- Use `conftest.py` fixtures: `perfectly_calibrated_binary`, `overconfident_binary`, `underconfident_binary`, `multiclass_logits`, `binary_logits`
- Test known mathematical identities (e.g., Murphy decomposition sums to Brier score)
- Test edge cases: n=1, all same class, probabilities at 0/1
- Float comparison: `np.testing.assert_allclose(actual, expected, atol=1e-6)`
- Bug fixes MUST include a regression test
- Close matplotlib figures in test teardown: `plt.close("all")`

## Key Mathematical Formulas

These must be implemented exactly:

| Formula | Definition |
|---------|-----------|
| ECE | `Σ_b (n_b/N) · \|acc(b) − conf(b)\|` |
| MCE | `max_b \|acc(b) − conf(b)\|` |
| Brier Score | `(1/N) Σ (p̂_i − y_i)²` |
| Murphy REL | `(1/N) Σ_b n_b·(ō_b − p̄_b)²` |
| Murphy RES | `(1/N) Σ_b n_b·(ō_b − ō)²` |
| Murphy UNC | `ō·(1 − ō)` |
| Platt | `σ(A·f(x) + B)`, soft targets: `t₊=(N₊+1)/(N₊+2)`, `t₋=1/(N₋+2)` |
| Temperature | `softmax(z / T)`, optimize T via NLL with bounded scalar search |
| Beta | `σ(a·ln(s) − b·ln(1−s) + c)`, identity at a=1,b=1,c=0 |
| Histogram | `θ_b = (1/n_b) Σ_{i∈B_b} y_i` |
| Venn-Abers | Isotonic on `cal∪{(x*,0)}` → p₀; Isotonic on `cal∪{(x*,1)}` → p₁ |

## Common Pitfalls — Avoid These

1. **ECE bias**: equal-width bins overestimate error — always offer `strategy="quantile"` too
2. **Temperature optimization**: NLL w.r.t. T is not provably convex — use `scipy.optimize.minimize_scalar` with bounds `[0.01, 20]`, not unbounded gradient descent
3. **Platt can't represent identity**: it will damage already-calibrated models — document this clearly; suggest BetaCalibration as safer alternative
4. **Isotonic overfits below 1000 samples**: emit `UserWarning` via `check_n_samples`
5. **Log of zero**: always clamp probabilities to `[eps, 1-eps]` before `np.log`
6. **Beta calibration boundary**: `ln(0)` and `ln(1-1)` — clamp inputs before log transform
7. **Venn-Abers naive is O(N²)**: use inductive variant for efficiency
8. **Ensemble paradox**: individually calibrated members ≠ calibrated ensemble — the consistency module must handle this
9. **Multi-class ECE**: default uses top-class confidence only (confidence calibration), not full classwise calibration — document which variant is being used
10. **Murphy decomposition bins**: use same binning as ECE for consistency; verify `REL - RES + UNC ≈ BS` as a correctness check
