"""Stage 7: machine learning models, ranking measure and input importance for the comparison with the fuzzy system.

Every setting is read from data/freeze/stage7_ml_protocol.json, which was fixed before the first real run; the file is
checked against its hash. The frozen functions of the earlier stages (folds, threshold, metrics) are used unchanged.
"""
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pipeline.data import sha256_file
from pipeline.folds import derived_seed
from pipeline.metrics import SCORE_DECIMALS, RoundingAlert, auc, rounding_audit
from pipeline.selection import mean_inner_auc, youden_threshold

PROTOCOL_FILE = Path(__file__).resolve().parents[1] / "data/freeze/stage7_ml_protocol.json"
PROTOCOL_SHA256 = "7bcf92794476c734b055a17c1ce08e82ffc6ce7c9fd5f9ee69672a9633331a3a"
PROTOCOL = json.loads(PROTOCOL_FILE.read_bytes())
ML = ("rf", "svm", "gb")
SCALE = {"rf": 100.0, "svm": 1.0, "gb": 100.0}
CANDIDATES = {m: PROTOCOL["models"][m]["candidates_from_simplest"] for m in ML}
MARGIN = PROTOCOL["selection"]["margin"]
SHARES = tuple(PROTOCOL["ranking"]["shares"])


def verify_protocol():
    if sha256_file(PROTOCOL_FILE) != PROTOCOL_SHA256:
        raise ValueError("the protocol of stage 7 changed")


def seed(code, *key):
    return derived_seed(PROTOCOL["seeds"]["base"], PROTOCOL["seeds"]["model_codes"][code], *key)


def fit(model, candidate, X, y, random_state):
    """One model on one training set. Any warning of scikit-learn is an error."""
    s = {**PROTOCOL["models"][model]["fixed"], **CANDIDATES[model][candidate]}
    if model == "rf":
        m = RandomForestClassifier(**s, random_state=random_state)
    elif model == "gb":
        m = GradientBoostingClassifier(**s, random_state=random_state)
    else:
        m = make_pipeline(StandardScaler(), SVC(**s))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return m.fit(np.asarray(X, float), np.asarray(y).astype(int))


def raw_score(model, fitted, X):
    """Scores before rounding: 0-100 for the tree models, value of the decision function for the SVM."""
    X = np.asarray(X, float)
    s = fitted.decision_function(X) if model == "svm" else fitted.predict_proba(X)[:, 1]
    if not np.isfinite(s).all():
        raise ValueError(f"{model}: scores must be finite")
    return s * SCALE[model]


def rounded(model, s):
    """Rounding and stop rule of pipeline/metrics.py for the new models."""
    a = rounding_audit(s)
    if a["ambiguous"]:
        raise RoundingAlert(f"{model}: {a}")
    return np.round(s, SCORE_DECIMALS) + 0.0


def choose(means):
    """First candidate, from the simplest, that is less than the margin below the best one."""
    best = max(means)
    return next(i for i, a in enumerate(means) if not best - a >= MARGIN)


def select(inner):
    """inner[c]: list of (y, score) per inner fold for candidate c. Candidate and threshold from inner scores only."""
    parts = [mean_inner_auc(f) for f in inner]
    c = choose([p[0] for p in parts])
    t, j, tied = youden_threshold(*(np.concatenate(v) for v in zip(*inner[c])))
    return {"candidate": c, "threshold": t, "youden_j": j, "n_thresholds_tied": tied, "mean_inner_auc": [p[0] for p in parts], "inner_aucs": [[float(a) for a in p[1]] for p in parts]}


def holm(p):
    """Holm (1979) adjusted p values in the order of the input."""
    p = np.asarray(p, float)
    if not np.isfinite(p).all():
        raise ValueError("p values must be finite")
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty(len(p))
    out[order] = adjusted
    return out


def captured(y, s, share):
    """Share of the diseased records among the first share x n records in descending order of the score. A group of equal
    scores that does not fit completely counts with its expected number under random order."""
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    if not y.any() or not np.isfinite(s).all():
        raise ValueError("finite scores and at least one diseased record are needed")
    left, found = share * len(y), 0.0
    for v in np.unique(s)[::-1]:
        g = s == v
        part = min(1.0, left / g.sum())
        found += part * y[g].sum()
        left -= part * g.sum()
        if left <= 1e-12:
            break
    return float(found / y.sum())


def permutations(n, repeats, *key):
    """Permutations of n records: array (inputs, repeats, n). The same for every model."""
    rng = np.random.default_rng(seed("permutation", *key))
    return np.stack([[rng.permutation(n) for _ in range(repeats)] for _ in PROTOCOL["data"]["inputs"]])


def auc_decrease(score, X, y, order):
    """AUC with the original inputs minus the mean AUC when the values of one input are exchanged, for every input."""
    X = np.asarray(X, float)
    base, out = auc(y, np.round(score(X), SCORE_DECIMALS)), []
    for j, perms in enumerate(order):
        Z = np.tile(X, (len(perms), 1))
        Z[:, j] = X[perms, j].ravel()
        s = np.round(score(Z), SCORE_DECIMALS).reshape(len(perms), -1)
        if not np.isfinite(s).all():
            raise ValueError("scores must be finite")
        out.append(base - float(np.mean([auc(y, v) for v in s])))
    return base, out


def shares(v):
    """Positive part as shares of 100%."""
    v = np.maximum(np.asarray(v, float), 0)
    return 100 * v / v.sum()


def class_change(labels, levels=(3, 2, 3, 3, 2), directions=(1, 1, -1, 1, 1)):
    """Own weight of an input in the rule base: mean change of the output class from its lowest-risk to its highest-risk
    set over all combinations of the other inputs."""
    t = np.asarray(labels, float).reshape(levels)
    return [float(d * (np.take(t, -1, j) - np.take(t, 0, j)).mean()) for j, d in enumerate(directions)]
