"""Temperature scaling for neural network logits."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax

from ds_calibrate_ml._validation import check_n_samples
from ds_calibrate_ml.calibrators._base import BaseCalibrator


class TemperatureScaling(BaseCalibrator):
    """Temperature scaling for neural network logits.

    Divides logits by a learned temperature T before softmax.
    Does NOT change classification accuracy -- only calibrates probabilities.

    Parameters
    ----------
    mode : {"single", "vector"}, default="single"
        "single": one T for all classes (standard temperature scaling).
        "vector": per-class T_k (vector scaling, more parameters).
    max_iter : int, default=100
        Maximum iterations for optimization.

    Attributes
    ----------
    temperature_ : float or np.ndarray
        Fitted temperature(s). T > 1 means model was overconfident.

    References
    ----------
    Guo et al. (2017). On Calibration of Modern Neural Networks. ICML.
    """

    def __init__(self, mode: str = "single", max_iter: int = 100) -> None:
        self.mode = mode
        self.max_iter = max_iter
        self.temperature_: float | np.ndarray | None = None
        self._is_binary_1d = False

    def fit(self, logits: np.ndarray, y_true: np.ndarray) -> "TemperatureScaling":
        """Fit temperature by minimizing NLL on validation logits.

        Parameters
        ----------
        logits : array of shape (n, k) or (n,) for binary
            Pre-softmax logits.
        y_true : array of shape (n,)
            Integer class labels.

        Returns
        -------
        self
        """
        logits = np.asarray(logits, dtype=float)
        y_true = np.asarray(y_true, dtype=int)

        check_n_samples(len(logits), 200, "TemperatureScaling")

        # Handle binary 1D input
        if logits.ndim == 1:
            self._is_binary_1d = True
            logits = np.column_stack([-logits / 2, logits / 2])

        n, k = logits.shape

        if self.mode == "single":

            def nll(t: float) -> float:
                ls = log_softmax(logits / t, axis=1)
                return -np.sum(ls[np.arange(n), y_true])

            result = minimize_scalar(nll, bounds=(0.01, 20), method="bounded")
            self.temperature_ = float(result.x)

        elif self.mode == "vector":

            def nll_vec(temps: np.ndarray) -> float:
                scaled = logits / temps
                ls = log_softmax(scaled, axis=1)
                return -np.sum(ls[np.arange(n), y_true])

            t_init = np.ones(k)
            result = minimize(
                nll_vec,
                t_init,
                method="L-BFGS-B",
                bounds=[(0.01, 20)] * k,
                options={"maxiter": self.max_iter},
            )
            self.temperature_ = result.x.copy()
        else:
            raise ValueError(f"mode must be 'single' or 'vector', got '{self.mode}'")

        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        """Apply temperature scaling: softmax(logits / T).

        Parameters
        ----------
        logits : array of shape (n, k) or (n,) for binary
            Pre-softmax logits.

        Returns
        -------
        np.ndarray
            Calibrated probabilities. Shape (n, k) for multi-class,
            (n,) for binary 1D input.
        """
        logits = np.asarray(logits, dtype=float)
        was_1d = logits.ndim == 1

        if was_1d:
            logits = np.column_stack([-logits / 2, logits / 2])

        scaled = logits / self.temperature_
        # Numerically stable softmax
        exp_scaled = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
        probs = exp_scaled / exp_scaled.sum(axis=1, keepdims=True)

        if was_1d and self._is_binary_1d:
            return probs[:, 1]
        return probs

    def get_params(self) -> dict:
        """Return fitted parameters.

        Returns
        -------
        dict
            {"temperature": self.temperature_}
        """
        return {"temperature": self.temperature_}
