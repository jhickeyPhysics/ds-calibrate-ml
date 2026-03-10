# Feature 01 — Project Setup & Scaffolding

**Branch**: `feature/01-project-setup`

## Goal

Initialize the `ds-calibrate-ml` Python package using `uv`, establish the package structure, configure tooling, and create shared test fixtures that all subsequent features depend on.

## Tasks

### 1. Initialize the uv project

```bash
uv init ds-calibrate-ml
cd ds-calibrate-ml
```

Edit `pyproject.toml`:

```toml
[project]
name = "ds-calibrate-ml"
version = "0.1.0"
description = "Post-hoc calibration methods, metrics, and diagnostics for ML models"
readme = "README.md"
requires-python = ">=3.10"
license = { text = "MIT" }
dependencies = [
    "numpy>=1.24",
    "scipy>=1.10",
    "scikit-learn>=1.3",
    "matplotlib>=3.7",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
    "pytest-cov>=4.0",
    "ruff>=0.4",
    "mypy>=1.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/ds_calibrate_ml"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v --tb=short"

[tool.ruff]
line-length = 99
src = ["src"]

[tool.ruff.lint]
select = ["E", "F", "I", "W", "UP"]

[tool.mypy]
python_version = "3.10"
warn_return_any = true
warn_unused_configs = true
```

### 2. Create the package skeleton

```
src/ds_calibrate_ml/
├── __init__.py            # Package version, top-level imports
├── _types.py              # Type aliases (ArrayLike, etc.)
├── _validation.py         # Input validation helpers
├── metrics/
│   └── __init__.py
├── calibrators/
│   ├── __init__.py
│   └── _base.py           # Abstract BaseCalibrator class
├── visualization/
│   └── __init__.py
├── consistency/
│   └── __init__.py
├── auto.py                # Placeholder
└── report.py              # Placeholder
```

### 3. Implement `_validation.py`

Shared validation utilities used by all modules:

```python
def validate_probabilities(y_prob: np.ndarray) -> np.ndarray:
    """Ensure y_prob is a valid probability array in [0, 1]. 
    Accept 1D (binary) or 2D (multi-class). Convert lists to arrays."""

def validate_labels(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """Ensure y_true has correct shape relative to y_prob.
    For binary: y_true is 1D with values in {0, 1}.
    For multi-class: y_true is 1D integer labels, max(y_true) < y_prob.shape[1]."""

def clamp_probabilities(y_prob: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """Clamp to [eps, 1-eps] to avoid log(0)."""

def check_n_samples(n: int, min_required: int, method_name: str) -> None:
    """Issue a UserWarning if n < min_required."""
```

### 4. Implement `_base.py` — Abstract calibrator

```python
from abc import ABC, abstractmethod

class BaseCalibrator(ABC):
    """Abstract base class for all calibrators.
    
    Follows the scikit-learn fit/transform pattern.
    """

    @abstractmethod
    def fit(self, y_prob, y_true):
        """Fit calibrator on validation data."""

    @abstractmethod
    def transform(self, y_prob):
        """Apply calibration to new predictions."""

    def fit_transform(self, y_prob, y_true):
        """Fit and transform in one step."""
        self.fit(y_prob, y_true)
        return self.transform(y_prob)

    @abstractmethod
    def get_params(self) -> dict:
        """Return fitted parameters as a dictionary."""
```

### 5. Create test fixtures in `tests/conftest.py`

These fixtures generate synthetic calibration data used by all test modules:

```python
import pytest
import numpy as np

@pytest.fixture
def rng():
    return np.random.default_rng(42)

@pytest.fixture
def perfectly_calibrated_binary(rng):
    """1000 samples where P(y=1|p) ≈ p."""
    n = 1000
    y_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < y_prob).astype(int)
    return y_true, y_prob

@pytest.fixture
def overconfident_binary(rng):
    """1000 samples: probabilities pushed toward 0/1 beyond true accuracy.
    Simulates typical DNN overconfidence."""
    n = 1000
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    # Push probabilities toward extremes
    y_prob = np.where(true_prob > 0.5,
                      0.5 + (true_prob - 0.5) ** 0.5 * 0.5,
                      0.5 - (0.5 - true_prob) ** 0.5 * 0.5)
    y_prob = np.clip(y_prob, 1e-6, 1 - 1e-6)
    return y_true, y_prob

@pytest.fixture
def underconfident_binary(rng):
    """1000 samples: probabilities compressed toward 0.5.
    Simulates typical Random Forest underconfidence."""
    n = 1000
    true_prob = rng.uniform(0, 1, n)
    y_true = (rng.uniform(0, 1, n) < true_prob).astype(int)
    # Compress toward 0.5
    y_prob = 0.5 + (true_prob - 0.5) * 0.4
    return y_true, y_prob

@pytest.fixture
def multiclass_logits(rng):
    """500 samples, 5 classes, with known labels and raw logits."""
    n, k = 500, 5
    logits = rng.standard_normal((n, k))
    # Assign labels from argmax + some noise
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y_true = np.array([rng.choice(k, p=p) for p in probs])
    return y_true, logits

@pytest.fixture
def binary_logits(rng):
    """1000 binary logits (single column) with labels."""
    n = 1000
    logits = rng.standard_normal(n) * 2
    probs = 1 / (1 + np.exp(-logits))
    y_true = (rng.uniform(0, 1, n) < probs).astype(int)
    return y_true, logits
```

### 6. Write setup tests

File: `tests/test_setup.py`

- Test that `import ds_calibrate_ml` works and exposes `__version__`
- Test that `BaseCalibrator` cannot be instantiated directly
- Test `validate_probabilities` with valid/invalid inputs (negative, >1, NaN, 2D)
- Test `validate_labels` shape mismatch detection
- Test `clamp_probabilities` output range
- Test `check_n_samples` emits warning when data is small
- Test that all conftest fixtures produce arrays of correct shape and valid values

## Acceptance Criteria

- `uv sync` installs all deps without error
- `uv run pytest tests/test_setup.py` passes
- `uv run ruff check .` is clean
- Package is importable: `uv run python -c "import ds_calibrate_ml"`
- All fixtures produce deterministic output (seeded RNG)
