"""Test of DeLong, DeLong and Clarke-Pearson (1988, Biometrics 44:837-845) for AUCs of correlated ROC curves.

The structural components are computed from midranks, so tied scores count one half. Both classes are needed; the
curves must come from the same records.
"""
import numpy as np
from scipy.stats import norm, rankdata


def components(y, s):
    """AUC, one component per diseased record (V10) and one per healthy record (V01)."""
    y, s = np.asarray(y).astype(bool), np.asarray(s, float)
    if y.shape != s.shape or not np.isfinite(s).all() or y.all() or not y.any():
        raise ValueError("finite scores of both classes are needed")
    a, b = s[y], s[~y]
    r = rankdata(np.r_[a, b])
    v10 = (r[:len(a)] - rankdata(a)) / len(b)
    v01 = 1 - (r[len(a):] - rankdata(b)) / len(a)
    return float(v10.mean()), v10, v01


def covariance(y, scores):
    """AUCs and their estimated covariance matrix. scores: one column per model."""
    parts = [components(y, s) for s in np.asarray(scores, float).T]
    v10, v01 = np.array([p[1] for p in parts]), np.array([p[2] for p in parts])
    return np.array([p[0] for p in parts]), np.atleast_2d(np.cov(v10)) / v10.shape[1] + np.atleast_2d(np.cov(v01)) / v01.shape[1]


def single(y, s, level=0.95):
    a, c = covariance(y, np.asarray(s, float)[:, None])
    se = float(np.sqrt(c[0, 0]))
    z = norm.ppf(0.5 + level / 2)
    return {"auc": float(a[0]), "se": se, "ci_low": float(a[0] - z * se), "ci_high": float(a[0] + z * se)}


def paired(y, s1, s2, level=0.95):
    """Difference AUC(s1) - AUC(s2), its interval and the two-sided p value. Identical curves give p = 1."""
    a, c = covariance(y, np.c_[s1, s2])
    d, v = float(a[0] - a[1]), float(c[0, 0] + c[1, 1] - 2 * c[0, 1])
    se = float(np.sqrt(max(v, 0.0)))
    if se < 1e-12:
        if abs(d) > 1e-12:
            raise ValueError("the variance of the difference is zero")
        return {"difference": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "z": 0.0, "p": 1.0}
    q = norm.ppf(0.5 + level / 2)
    return {"difference": d, "se": se, "ci_low": d - q * se, "ci_high": d + q * se, "z": d / se, "p": float(2 * norm.sf(abs(d) / se))}
