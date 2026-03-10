"""Tests for project setup: package import, validation, base calibrator, fixtures."""

import warnings

import numpy as np
import pytest

from ds_calibrate_ml import __version__
from ds_calibrate_ml._validation import (
    check_n_samples,
    clamp_probabilities,
    validate_labels,
    validate_probabilities,
)
from ds_calibrate_ml.calibrators._base import BaseCalibrator

# --- Package import ---


def test_version():
    assert __version__ == "0.1.0"


# --- BaseCalibrator ---


def test_base_calibrator_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BaseCalibrator()


class _DummyCalibrator(BaseCalibrator):
    def fit(self, y_prob, y_true):
        return self

    def transform(self, y_prob):
        return y_prob

    def get_params(self):
        return {}


def test_fit_transform():
    cal = _DummyCalibrator()
    y_prob = np.array([0.2, 0.8])
    y_true = np.array([0, 1])
    result = cal.fit_transform(y_prob, y_true)
    np.testing.assert_array_equal(result, y_prob)


# --- validate_probabilities ---


def test_validate_probabilities_valid_1d():
    result = validate_probabilities([0.1, 0.5, 0.9])
    assert result.shape == (3,)


def test_validate_probabilities_valid_2d():
    result = validate_probabilities([[0.1, 0.9], [0.4, 0.6]])
    assert result.shape == (2, 2)


def test_validate_probabilities_negative():
    with pytest.raises(ValueError, match="must be in"):
        validate_probabilities([-0.1, 0.5])


def test_validate_probabilities_greater_than_one():
    with pytest.raises(ValueError, match="must be in"):
        validate_probabilities([0.5, 1.1])


def test_validate_probabilities_nan():
    with pytest.raises(ValueError, match="NaN"):
        validate_probabilities([0.5, float("nan")])


def test_validate_probabilities_wrong_ndim():
    with pytest.raises(ValueError, match="1D.*or 2D"):
        validate_probabilities([[[0.1]]])


# --- validate_labels ---


def test_validate_labels_binary_valid():
    y_true = validate_labels([0, 1, 1, 0], [0.2, 0.8, 0.7, 0.3])
    assert y_true.shape == (4,)


def test_validate_labels_shape_mismatch():
    with pytest.raises(ValueError, match="length"):
        validate_labels([0, 1], [0.2, 0.8, 0.7])


def test_validate_labels_invalid_binary_values():
    with pytest.raises(ValueError, match="only 0 and 1"):
        validate_labels([0, 2], [0.2, 0.8])


def test_validate_labels_multiclass_valid():
    y_prob = np.array([[0.1, 0.9], [0.4, 0.6]])
    y_true = validate_labels([0, 1], y_prob)
    assert y_true.shape == (2,)


def test_validate_labels_multiclass_out_of_range():
    y_prob = np.array([[0.1, 0.9], [0.4, 0.6]])
    with pytest.raises(ValueError, match="max"):
        validate_labels([0, 2], y_prob)


# --- clamp_probabilities ---


def test_clamp_probabilities():
    result = clamp_probabilities([0.0, 0.5, 1.0])
    assert result[0] > 0
    assert result[2] < 1
    np.testing.assert_allclose(result[1], 0.5)


def test_clamp_probabilities_custom_eps():
    result = clamp_probabilities([0.0, 1.0], eps=0.01)
    np.testing.assert_allclose(result[0], 0.01)
    np.testing.assert_allclose(result[1], 0.99)


# --- check_n_samples ---


def test_check_n_samples_warns():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        check_n_samples(50, 1000, "TestMethod")
        assert len(w) == 1
        assert "TestMethod" in str(w[0].message)
        assert "50" in str(w[0].message)


def test_check_n_samples_no_warn():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        check_n_samples(1000, 1000, "TestMethod")
        assert len(w) == 0


# --- Fixture validation ---


def test_perfectly_calibrated_fixture(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    assert y_true.shape == (1000,)
    assert y_prob.shape == (1000,)
    assert set(np.unique(y_true)).issubset({0, 1})
    assert np.all((y_prob >= 0) & (y_prob <= 1))


def test_overconfident_fixture(overconfident_binary):
    y_true, y_prob = overconfident_binary
    assert y_true.shape == (1000,)
    assert y_prob.shape == (1000,)
    assert np.all((y_prob > 0) & (y_prob < 1))


def test_underconfident_fixture(underconfident_binary):
    y_true, y_prob = underconfident_binary
    assert y_true.shape == (1000,)
    assert y_prob.shape == (1000,)


def test_multiclass_logits_fixture(multiclass_logits):
    y_true, logits = multiclass_logits
    assert y_true.shape == (500,)
    assert logits.shape == (500, 5)
    assert np.all(y_true >= 0) and np.all(y_true < 5)


def test_binary_logits_fixture(binary_logits):
    y_true, logits = binary_logits
    assert y_true.shape == (1000,)
    assert logits.shape == (1000,)
    assert set(np.unique(y_true)).issubset({0, 1})


def test_fixtures_are_deterministic(rng):
    """Verify that the seeded RNG produces consistent values."""
    rng2 = np.random.default_rng(42)
    val1 = rng.uniform(0, 1)
    val2 = rng2.uniform(0, 1)
    assert val1 == val2
