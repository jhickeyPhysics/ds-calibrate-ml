"""Calibration diagnostic reports."""

from __future__ import annotations

import matplotlib.figure
import numpy as np

from ds_calibrate_ml.auto import suggest_calibrator
from ds_calibrate_ml.consistency.comparison import compare_calibration
from ds_calibrate_ml.metrics.summary import calibration_summary
from ds_calibrate_ml.visualization.reliability import (
    reliability_diagram,
    reliability_diagram_comparison,
)


def _interpret_ece(ece: float) -> str:
    """Interpret ECE value."""
    if ece < 0.02:
        return "well-calibrated"
    elif ece < 0.05:
        return "acceptable"
    elif ece < 0.10:
        return "moderate miscalibration"
    elif ece < 0.20:
        return "poor calibration"
    else:
        return "severely miscalibrated"


class ReportResult:
    """Container for single-model report results."""

    def __init__(
        self,
        metrics: dict,
        recommendation: str,
        suggested_calibrator: type,
        figure: matplotlib.figure.Figure,
        summary_text: str,
    ) -> None:
        self.metrics = metrics
        self.recommendation = recommendation
        self.suggested_calibrator = suggested_calibrator
        self.figure = figure
        self.summary_text = summary_text

    def _repr_html_(self) -> str:
        """Jupyter notebook display."""
        return self.summary_text

    def print(self) -> None:
        """Print summary to stdout."""
        print(self.summary_text)  # noqa: T201


class ComparisonResult:
    """Container for multi-model comparison results."""

    def __init__(
        self,
        metrics: dict[str, dict],
        ranking: list[str],
        figure: matplotlib.figure.Figure,
        summary_text: str,
    ) -> None:
        self.metrics = metrics
        self.ranking = ranking
        self.figure = figure
        self.summary_text = summary_text


class CalibrationReport:
    """Comprehensive calibration diagnostic report.

    Generates metrics, visualizations, and recommendations in one call.

    Parameters
    ----------
    n_bins : int, default=15
        Number of bins for binned metrics.
    strategy : str, default="uniform"
        Binning strategy.
    """

    def __init__(self, n_bins: int = 15, strategy: str = "uniform") -> None:
        self.n_bins = n_bins
        self.strategy = strategy

    def generate(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        *,
        model_name: str = "Model",
        input_type: str = "probabilities",
        model_hint: str | None = None,
    ) -> ReportResult:
        """Generate full calibration report.

        Parameters
        ----------
        y_true : array of shape (n,)
            True labels.
        y_prob : array of shape (n,) or (n, k)
            Predicted probabilities or logits.
        model_name : str
            Name of the model.
        input_type : {"probabilities", "logits"}
            Type of input.
        model_hint : str, optional
            Hint about the source model type.

        Returns
        -------
        ReportResult
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob, dtype=float)

        metrics = calibration_summary(y_true, y_prob, n_bins=self.n_bins)

        cal_class, reason = suggest_calibrator(
            len(y_true),
            input_type=input_type,
            model_hint=model_hint,
        )

        fig = reliability_diagram(
            y_true,
            y_prob,
            n_bins=self.n_bins,
            strategy=self.strategy,
            title=f"Reliability Diagram: {model_name}",
        )

        interpretation = _interpret_ece(metrics["ece"])
        summary = self._format_summary(model_name, metrics, interpretation, cal_class, reason)

        return ReportResult(
            metrics=metrics,
            recommendation=reason,
            suggested_calibrator=cal_class,
            figure=fig,
            summary_text=summary,
        )

    def compare(
        self,
        models: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> ComparisonResult:
        """Generate comparison report for multiple models.

        Parameters
        ----------
        models : dict
            Mapping model_name -> (y_true, y_prob).

        Returns
        -------
        ComparisonResult
        """
        metrics = compare_calibration(models, n_bins=self.n_bins)

        ranking = sorted(metrics.keys(), key=lambda m: metrics[m]["ece"])

        results_list = [
            {"y_true": np.asarray(yt), "y_prob": np.asarray(yp), "label": name}
            for name, (yt, yp) in models.items()
        ]
        fig = reliability_diagram_comparison(
            results_list,
            n_bins=self.n_bins,
            strategy=self.strategy,
        )

        lines = [f"Calibration Comparison ({len(models)} models)", "=" * 50]
        for rank, name in enumerate(ranking, 1):
            m = metrics[name]
            interp = _interpret_ece(m["ece"])
            lines.append(f"  {rank}. {name}: ECE={m['ece']:.4f} ({interp})")
        summary = "\n".join(lines)

        return ComparisonResult(
            metrics=metrics,
            ranking=ranking,
            figure=fig,
            summary_text=summary,
        )

    @staticmethod
    def _format_summary(
        model_name: str,
        metrics: dict,
        interpretation: str,
        cal_class: type,
        reason: str,
    ) -> str:
        """Format the summary text."""
        lines = [
            f"Calibration Report: {model_name}",
            "=" * 50,
            f"  Samples:        {metrics['n_samples']:,}",
            f"  ECE:            {metrics['ece']:.4f}  ({interpretation})",
            f"  ECE (sweep):    {metrics['ece_sweep']:.4f}",
            f"  Smooth ECE:     {metrics['smooth_ece']:.4f}",
            f"  MCE:            {metrics['mce']:.4f}",
            f"  Brier Score:    {metrics['brier_score']:.4f}",
            f"    Reliability:  {metrics['brier_reliability']:.4f}",
            f"    Resolution:   {metrics['brier_resolution']:.4f}",
            f"    Uncertainty:  {metrics['brier_uncertainty']:.4f}",
            f"  Log Loss:       {metrics['log_loss']:.4f}",
            "-" * 50,
            f"  Recommendation: {cal_class.__name__}",
            f"  Reason: {reason}",
        ]
        return "\n".join(lines)
