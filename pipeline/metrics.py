import numpy as np
from scipy.stats import t as t_dist
from sklearn.metrics import roc_auc_score

SCORE_DECIMALS = 9
ROUNDING_AMBIGUOUS = 1e-8
SCALE = {"mamdani": 1.0, "anfis": 100.0, "logreg": 100.0}
THRESHOLD_METRICS = ("accuracy", "sensitivity", "specificity", "precision", "f1")


class RoundingAlert(RuntimeError):
    pass


def rounding_audit(s, decimals=SCORE_DECIMALS, ambiguous=ROUNDING_AMBIGUOUS):
    """Neighbouring sorted scores. merged: became equal. ambiguous: closer than 1e-8 but still different after
    rounding, so a real tie may have been left broken."""
    u = np.unique(np.asarray(s, float))
    gap, same = np.diff(u), np.diff(np.round(u, decimals)) == 0
    return {"merged": int(same.sum()), "max_merged_gap": float(gap[same].max()) if same.any() else 0.0,
            "ambiguous": int((~same & (gap < ambiguous)).sum()),
            "min_kept_gap": float(gap[~same].min()) if (~same).any() else np.inf}


def to_score(model, raw, decimals=SCORE_DECIMALS):
    """Common 0-100 scale, then rounding. decimals=None is used only to study the effect of rounding."""
    raw = np.asarray(raw, float)
    if not np.isfinite(raw).all():
        raise ValueError(f"{model}: scores must be finite")
    s = raw * SCALE[model]
    if decimals is None:
        return s
    a = rounding_audit(s, decimals)
    if a["ambiguous"]:
        raise RoundingAlert(f"{model}: scores closer than {ROUNDING_AMBIGUOUS:g} remain different after rounding to "
                            f"{decimals} decimals: {a}")
    return np.round(s, decimals) + 0.0


def auc(y, s):
    return float(roc_auc_score(np.asarray(y).astype(int), np.asarray(s, float)))


def confusion(y, positive):
    y, p = np.asarray(y).astype(bool), np.asarray(positive).astype(bool)
    return {"tp": int((y & p).sum()), "fp": int((~y & p).sum()), "tn": int((~y & ~p).sum()), "fn": int((y & ~p).sum())}


def threshold_metrics(cm):
    tp, fp, tn, fn = (cm[k] for k in ("tp", "fp", "tn", "fn"))
    if tp + fn == 0 or tn + fp == 0:
        raise ValueError("both classes must be present")
    return {"accuracy": (tp + tn) / (tp + fp + tn + fn), "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "precision": tp / (tp + fp) if tp + fp else np.nan, "f1": 2 * tp / (2 * tp + fp + fn)}


def summarise(values):
    v = np.asarray(values, float)
    d = v[~np.isnan(v)]
    out = {"n_defined": len(d), "n_undefined": int(np.isnan(v).sum())}
    if len(d) == 0:
        return out | dict.fromkeys(("mean", "sd", "p2_5", "p97_5"), np.nan)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return out | {"mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                  "p2_5": float(lo), "p97_5": float(hi)}


def corrected_t(d, test_train_ratio):
    d = np.asarray(d, float)
    if not np.isfinite(d).all() or len(d) < 2:
        raise ValueError("paired differences must be finite")
    var = d.var(ddof=1)
    if var == 0:
        return {"mean_difference": float(d.mean()), "t": np.nan, "df": len(d) - 1, "p": np.nan}
    t = d.mean() / np.sqrt((1 / len(d) + test_train_ratio) * var)
    return {"mean_difference": float(d.mean()), "t": float(t), "df": len(d) - 1,
            "p": float(2 * t_dist.sf(abs(t), len(d) - 1))}
