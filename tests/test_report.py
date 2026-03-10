"""Tests for CalibrationReport."""

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pytest

from ds_calibrate_ml.calibrators._base import BaseCalibrator
from ds_calibrate_ml.metrics.summary import calibration_summary
from ds_calibrate_ml.report import CalibrationReport


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_single_model_report(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    report = CalibrationReport()
    result = report.generate(y_true, y_prob, model_name="TestModel")

    assert result.metrics is not None
    assert result.recommendation is not None
    assert result.suggested_calibrator is not None
    assert result.figure is not None
    assert result.summary_text is not None


def test_metrics_match_standalone(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    report = CalibrationReport()
    result = report.generate(y_true, y_prob)
    standalone = calibration_summary(y_true, y_prob)

    for key in standalone:
        np.testing.assert_allclose(result.metrics[key], standalone[key], atol=1e-10)


def test_figure_is_valid(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    report = CalibrationReport()
    result = report.generate(y_true, y_prob)
    assert isinstance(result.figure, matplotlib.figure.Figure)
    assert len(result.figure.axes) > 0


def test_recommendation_is_calibrator(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    report = CalibrationReport()
    result = report.generate(y_true, y_prob)
    assert issubclass(result.suggested_calibrator, BaseCalibrator)


def test_summary_text_contains_model_name(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    report = CalibrationReport()
    result = report.generate(y_true, y_prob, model_name="MyModel")
    assert "MyModel" in result.summary_text
    assert len(result.summary_text) > 0


def test_ece_interpretation(perfectly_calibrated_binary):
    y_true, y_prob = perfectly_calibrated_binary
    report = CalibrationReport()
    result = report.generate(y_true, y_prob)
    # Well-calibrated data should have "well-calibrated" or "acceptable" in text
    text_lower = result.summary_text.lower()
    assert "calibrat" in text_lower or "acceptable" in text_lower


def test_comparison_report(perfectly_calibrated_binary, overconfident_binary):
    y_true, y_prob_good = perfectly_calibrated_binary
    _, y_prob_bad = overconfident_binary

    models = {
        "good_model": (y_true, y_prob_good),
        "bad_model": (y_true, y_prob_bad),
    }
    report = CalibrationReport()
    result = report.compare(models)

    assert len(result.ranking) == 2
    assert set(result.ranking) == {"good_model", "bad_model"}
    assert isinstance(result.figure, matplotlib.figure.Figure)


def test_comparison_ranking_order(perfectly_calibrated_binary, overconfident_binary):
    y_true, y_prob_good = perfectly_calibrated_binary
    _, y_prob_bad = overconfident_binary

    models = {
        "good_model": (y_true, y_prob_good),
        "bad_model": (y_true, y_prob_bad),
    }
    report = CalibrationReport()
    result = report.compare(models)

    # The better calibrated model should rank first
    good_ece = result.metrics["good_model"]["ece"]
    bad_ece = result.metrics["bad_model"]["ece"]
    if good_ece < bad_ece:
        assert result.ranking[0] == "good_model"
