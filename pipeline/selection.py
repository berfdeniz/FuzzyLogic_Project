import numpy as np
from sklearn.metrics import roc_auc_score

AUC_TIE_MARGIN = 0.005
J_TIE_TOL = 1e-12
PREFERRED = {"mamdani_m": 2.0, "anfis_epochs": 10}


def mean_inner_auc(folds):
    aucs = [roc_auc_score(np.asarray(y), np.asarray(s)) for y, s in folds]
    return float(np.mean(aucs)), aucs


def select_candidate(mean_auc, preferred, margin=AUC_TIE_MARGIN):
    if len(mean_auc) != 2 or preferred not in mean_auc:
        raise ValueError("exactly two candidates, one of them the preferred one")
    other = next(c for c in mean_auc if c != preferred)
    return other if mean_auc[other] - mean_auc[preferred] >= margin else preferred


def youden_threshold(y, s, tol=J_TIE_TOL):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    if not np.isfinite(s).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("scores must be finite and both classes present")
    t = np.unique(s)
    pos, neg = s[y == 1], s[y == 0]
    sens = (pos[None, :] >= t[:, None]).mean(1)
    spec = (neg[None, :] < t[:, None]).mean(1)
    J = sens + spec - 1
    best = J.max()
    i = int(np.flatnonzero(J >= best - tol)[0])
    return float(t[i]), float(J[i]), int(np.sum(J >= best - tol))
