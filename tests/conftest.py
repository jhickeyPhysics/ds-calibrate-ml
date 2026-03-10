"""Shared test fixtures for ds-calibrate-ml."""

import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def perfectly_calibrated_binary(rng):
    """1000 samples where P(y=1|p) ~ p."""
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
    y_prob = np.where(
        true_prob > 0.5,
        0.5 + (true_prob - 0.5) ** 0.5 * 0.5,
        0.5 - (0.5 - true_prob) ** 0.5 * 0.5,
    )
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
