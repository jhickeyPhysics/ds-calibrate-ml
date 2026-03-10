"""Beta calibration and Dirichlet calibration."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression

from ds_calibrate_ml._validation import check_n_samples, clamp_probabilities
from ds_calibrate_ml.calibrators._base import BaseCalibrator


class BetaCalibration(BaseCalibrator):
    """Beta calibration for binary classification.

    Fits p = sigma(a*ln(s) - b*ln(1-s) + c) using logistic regression
    on log-transformed scores.

    Parameters
    ----------
    regularization : float, default=0.0
        L2 penalty on parameters. Increase for small datasets.

    Attributes
    ----------
    a_ : float
        Exponent for ln(s).
    b_ : float
        Exponent for ln(1-s).
    c_ : float
        Intercept.

    Notes
    -----
    At a=1, b=1, c=0 this reduces to the identity function, meaning
    beta calibration cannot damage already-calibrated models. This is
    the key advantage over Platt scaling which cannot represent identity.

    References
    ----------
    Kull et al. (2017). Beta calibration. AISTATS.
    """

    def __init__(self, regularization: float = 0.0) -> None:
        self.regularization = regularization
        self.a_: float | None = None
        self.b_: float | None = None
        self.c_: float | None = None

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> "BetaCalibration":
        """Fit a, b, c by logistic regression on [ln(s), -ln(1-s)].

        Parameters
        ----------
        y_prob : array of shape (n,)
            Predicted probabilities in (0, 1).
        y_true : array of shape (n,)
            Binary labels {0, 1}.

        Returns
        -------
        self
        """
        y_prob = np.asarray(y_prob, dtype=float)
        y_true = np.asarray(y_true, dtype=int)

        check_n_samples(len(y_prob), 500, "BetaCalibration")

        s = clamp_probabilities(y_prob)
        X = np.column_stack([np.log(s), -np.log(1 - s)])

        C = 1.0 / self.regularization if self.regularization > 0 else 1e10
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
        lr.fit(X, y_true)

        self.a_ = float(lr.coef_[0, 0])
        self.b_ = float(lr.coef_[0, 1])
        self.c_ = float(lr.intercept_[0])
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        """Apply beta calibration.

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
        s = clamp_probabilities(y_prob)
        logit = self.a_ * np.log(s) - self.b_ * np.log(1 - s) + self.c_
        return 1.0 / (1.0 + np.exp(-logit))

    def get_params(self) -> dict:
        """Return fitted parameters.

        Returns
        -------
        dict
            {"a": self.a_, "b": self.b_, "c": self.c_}
        """
        return {"a": self.a_, "b": self.b_, "c": self.c_}


class DirichletCalibration(BaseCalibrator):
    """Dirichlet calibration for multi-class classification.

    Fits p_cal = softmax(W * ln(p) + b) with optional ODIR regularization.

    Parameters
    ----------
    reg_lambda : float, default=0.01
        ODIR regularization strength. Penalizes off-diagonal W elements
        and intercept b toward zero.

    Attributes
    ----------
    W_ : np.ndarray of shape (k, k)
        Weight matrix.
    b_ : np.ndarray of shape (k,)
        Bias vector.

    References
    ----------
    Kull et al. (2019). Beyond temperature scaling. NeurIPS.
    """

    def __init__(self, reg_lambda: float = 0.01) -> None:
        self.reg_lambda = reg_lambda
        self.W_: np.ndarray | None = None
        self.b_: np.ndarray | None = None

    def fit(self, y_prob: np.ndarray, y_true: np.ndarray) -> "DirichletCalibration":
        """Fit W, b via NLL minimization with ODIR regularization.

        Parameters
        ----------
        y_prob : array of shape (n, k)
            Predicted class probabilities.
        y_true : array of shape (n,)
            Integer class labels.

        Returns
        -------
        self
        """
        y_prob = np.asarray(y_prob, dtype=float)
        y_true = np.asarray(y_true, dtype=int)
        n, k = y_prob.shape

        check_n_samples(n, 500, "DirichletCalibration")

        log_probs = np.log(clamp_probabilities(y_prob))

        # Initialize W as identity, b as zeros
        w_init = np.eye(k).ravel()
        b_init = np.zeros(k)
        x0 = np.concatenate([w_init, b_init])

        def objective(params: np.ndarray) -> float:
            W = params[: k * k].reshape(k, k)
            b = params[k * k :]

            logits = log_probs @ W.T + b
            ls = log_softmax(logits, axis=1)
            nll = -np.sum(ls[np.arange(n), y_true]) / n

            # ODIR: penalize off-diagonal W and intercept b
            off_diag_mask = ~np.eye(k, dtype=bool)
            odir = self.reg_lambda * (np.sum(W[off_diag_mask] ** 2) + np.sum(b**2))

            return nll + odir

        result = minimize(objective, x0, method="L-BFGS-B", options={"maxiter": 500})
        self.W_ = result.x[: k * k].reshape(k, k)
        self.b_ = result.x[k * k :]
        return self

    def transform(self, y_prob: np.ndarray) -> np.ndarray:
        """Apply Dirichlet calibration.

        Parameters
        ----------
        y_prob : array of shape (n, k)
            Predicted class probabilities.

        Returns
        -------
        np.ndarray of shape (n, k)
            Calibrated probabilities (rows sum to 1).
        """
        self._check_is_fitted()
        y_prob = np.asarray(y_prob, dtype=float)
        log_probs = np.log(clamp_probabilities(y_prob))
        logits = log_probs @ self.W_.T + self.b_
        # Stable softmax
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    def get_params(self) -> dict:
        """Return fitted parameters.

        Returns
        -------
        dict
            {"W": self.W_, "b": self.b_}
        """
        return {"W": self.W_, "b": self.b_}
