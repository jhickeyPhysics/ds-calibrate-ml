"""Histogram binning and Bayesian Binning into Quantiles (BBQ)."""

import numpy as np
from scipy.special import gammaln

from ds_calibrate_ml._validation import check_n_samples
from ds_calibrate_ml.calibrators._base import BaseCalibrator


class HistogramBinning(BaseCalibrator):
    """Histogram binning calibration.

    Parameters
    ----------
    n_bins : int, default=15
        Number of bins.
    strategy : {"uniform", "quantile"}, default="uniform"
        Binning strategy.

    Attributes
    ----------
    bin_edges_ : np.ndarray
        Bin boundaries.
    bin_values_ : np.ndarray
        Calibrated probability per bin (empirical positive rate).

    Notes
    -----
    Very data-hungry: Gupta & Ramdas (2021) showed that achieving
    ECE < 0.1 with 10 bins requires ~2,900 samples.
    """

    def __init__(self, n_bins: int = 15, strategy: str = "uniform") -> None:
        self.n_bins = n_bins
        self.strategy = strategy
        self.bin_edges_: np.ndarray | None = None
        self.bin_values_: np.ndarray | None = None

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> "HistogramBinning":
        """Compute bin boundaries and per-bin positive fractions.

        Parameters
        ----------
        y_prob : array of shape (n,)
            Predicted probabilities.
        y_true : array of shape (n,)
            Binary labels.

        Returns
        -------
        self
        """
        y_prob = np.asarray(y_prob, dtype=float)
        y_true = np.asarray(y_true, dtype=float)

        if self.strategy == "uniform":
            self.bin_edges_ = np.linspace(0.0, 1.0, self.n_bins + 1)
        elif self.strategy == "quantile":
            quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
            self.bin_edges_ = np.quantile(y_prob, quantiles)
            self.bin_edges_[0] = 0.0
            self.bin_edges_[-1] = 1.0
        else:
            raise ValueError(f"strategy must be 'uniform' or 'quantile', got '{self.strategy}'")

        self.bin_values_ = np.zeros(self.n_bins)
        for i in range(self.n_bins):
            if i == self.n_bins - 1:
                mask = (y_prob >= self.bin_edges_[i]) & (y_prob <= self.bin_edges_[i + 1])
            else:
                mask = (y_prob >= self.bin_edges_[i]) & (y_prob < self.bin_edges_[i + 1])
            if mask.sum() > 0:
                self.bin_values_[i] = y_true[mask].mean()
            else:
                self.bin_values_[i] = (self.bin_edges_[i] + self.bin_edges_[i + 1]) / 2

        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        """Map each prediction to its bin's calibrated value.

        Parameters
        ----------
        y_prob : array of shape (n,)
            Predicted probabilities.

        Returns
        -------
        np.ndarray of shape (n,)
            Calibrated probabilities.
        """
        self._check_is_fitted()
        y_prob = np.asarray(y_prob, dtype=float)
        bin_indices = np.digitize(y_prob, self.bin_edges_[1:-1], right=False)
        bin_indices = np.clip(bin_indices, 0, self.n_bins - 1)
        return self.bin_values_[bin_indices]

    def get_params(self) -> dict:
        """Return fitted parameters."""
        return {
            "n_bins": self.n_bins,
            "bin_edges": self.bin_edges_,
            "bin_values": self.bin_values_,
        }


def _bdeu_score(y_true: np.ndarray, bin_assignments: np.ndarray, n_bins: int) -> float:
    """Compute BDeu (Bayesian Dirichlet equivalent uniform) score.

    Parameters
    ----------
    y_true : array of shape (n,)
        Binary labels.
    bin_assignments : array of shape (n,)
        Bin index for each sample.
    n_bins : int
        Number of bins.

    Returns
    -------
    float
        Log BDeu score.
    """
    alpha = 2.0 / n_bins  # BDeu equivalent sample size = 2
    score = 0.0

    for b in range(n_bins):
        mask = bin_assignments == b
        n_b = mask.sum()
        if n_b == 0:
            continue
        n_pos = y_true[mask].sum()
        n_neg = n_b - n_pos

        score += (
            gammaln(alpha)
            - gammaln(alpha + n_b)
            + gammaln(alpha / 2 + n_pos)
            + gammaln(alpha / 2 + n_neg)
            - 2 * gammaln(alpha / 2)
        )

    return float(score)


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
    models_ : list[HistogramBinning]
        Component models.
    weights_ : np.ndarray
        Bayesian model weights.

    References
    ----------
    Naeini et al. (2015). Obtaining Well Calibrated Probabilities
    Using Bayesian Binning. AAAI.
    """

    _fitted_attr = "weights_"

    def __init__(self, max_bins: int = 20) -> None:
        self.max_bins = max_bins
        self.models_: list[HistogramBinning] = []
        self.weights_: np.ndarray | None = None

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> "BBQ":
        """Fit multiple quantile binning schemes and compute weights.

        Parameters
        ----------
        y_prob : array of shape (n,)
            Predicted probabilities.
        y_true : array of shape (n,)
            Binary labels.

        Returns
        -------
        self
        """
        y_prob = np.asarray(y_prob, dtype=float)
        y_true = np.asarray(y_true, dtype=float)

        check_n_samples(len(y_prob), 500, "BBQ")

        self.models_ = []
        log_scores = []

        for nb in range(2, self.max_bins + 1):
            model = HistogramBinning(n_bins=nb, strategy="quantile")
            model.fit(y_prob, y_true)
            self.models_.append(model)

            # Compute bin assignments for scoring
            bin_indices = np.digitize(y_prob, model.bin_edges_[1:-1], right=False)
            bin_indices = np.clip(bin_indices, 0, nb - 1)
            log_scores.append(_bdeu_score(y_true, bin_indices, nb))

        # Convert log scores to weights via softmax
        log_scores = np.array(log_scores)
        log_scores -= log_scores.max()  # numerical stability
        scores = np.exp(log_scores)
        self.weights_ = scores / scores.sum()

        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        """Weighted average of all binning models' predictions.

        Parameters
        ----------
        y_prob : array of shape (n,)
            Predicted probabilities.

        Returns
        -------
        np.ndarray of shape (n,)
            Calibrated probabilities.
        """
        self._check_is_fitted()
        y_prob = np.asarray(y_prob, dtype=float)
        result = np.zeros(len(y_prob))
        for model, weight in zip(self.models_, self.weights_):
            result += weight * model.transform(y_prob)
        return result

    def get_params(self) -> dict:
        """Return fitted parameters."""
        best_idx = int(np.argmax(self.weights_))
        return {
            "n_models": len(self.models_),
            "weights": self.weights_,
            "best_n_bins": self.models_[best_idx].n_bins,
        }
