import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

SCORE_EQ_TOL = 1e-6


class SeparationError(RuntimeError):
    pass


class NotConverged(RuntimeError):
    pass


def is_separated(X, y, tol=1e-7):
    """Complete or quasi-complete separation: some b != 0 has (2y-1) * [1 x]b >= 0 for all records, not all zero."""
    A = (2 * np.asarray(y) - 1)[:, None] * np.c_[np.ones(len(X)), np.asarray(X, float)]
    A = A / np.abs(A).max(0)
    res = linprog(-A.sum(0), A_ub=-A, b_ub=np.zeros(len(A)), bounds=[(-1, 1)] * A.shape[1], method="highs")
    if not res.success:
        raise RuntimeError(f"separation check failed: {res.message}")
    return bool(-res.fun > tol)


@dataclass(frozen=True, eq=False)
class LogisticFit:
    intercept: float
    coef: np.ndarray
    residual: float

    def predict(self, X):
        return 1.0 / (1.0 + np.exp(-(self.intercept + np.asarray(X, float) @ self.coef)))


def fit_logistic(X, y):
    X, y = np.asarray(X, float), np.asarray(y).astype(int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("both classes must be present")
    D = np.c_[np.ones(len(X)), X]
    if np.linalg.matrix_rank(D / np.abs(D).max(0)) < D.shape[1]:
        raise ValueError("design matrix is rank deficient")
    if is_separated(X, y):
        raise SeparationError("classes are separated; the unpenalised estimate does not exist")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            m = LogisticRegression(C=np.inf, solver="newton-cholesky", tol=1e-10, max_iter=200).fit(X, y)
        except ConvergenceWarning as e:
            raise NotConverged(str(e)) from e
    fit = LogisticFit(float(m.intercept_[0]), m.coef_[0].copy(), 0.0)
    r = float(np.abs((D / np.abs(D).max(0)).T @ (fit.predict(X) - y)).max())
    if not r <= SCORE_EQ_TOL:
        raise NotConverged(f"score equations not solved (max residual {r:.1e})")
    return LogisticFit(fit.intercept, fit.coef, r)
