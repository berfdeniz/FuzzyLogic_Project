import numpy as np

from pipeline.mf import FINAL_MF, fuzzify, trapmf, trimf
from pipeline.rules import CELLS, DIRS, SUPPORT_MIN, firing_matrix

NUM_SAMPLES = 101
CATEGORY_CUTS = (35.0, 65.0)
OUTPUT_SETS = (("Low", "trapmf", (0, 0, 20, 50)), ("Medium", "trimf", (20, 50, 80)),
               ("High", "trapmf", (50, 80, 100, 100)))
OPERATORS = ("min", "prod")
FIRING_TIE_TOL = 1e-9
MONOTONE_TOL = 1e-9
_SHAPES = {"trapmf": trapmf, "trimf": trimf}


class NoRuleFired(RuntimeError):
    pass


def output_grid(samples=NUM_SAMPLES):
    z = np.linspace(0.0, 100.0, samples)
    return z, np.stack([_SHAPES[shape](z, *p) for _, shape, p in OUTPUT_SETS])


def firing_strengths(X, op="min", spec=FINAL_MF):
    if op == "min":
        return firing_matrix(spec, X)
    if op == "prod":
        mus = fuzzify(spec, X)
        return np.stack([np.prod([mus[j][:, c[j]] for j in range(len(c))], axis=0) for c in CELLS], 1)
    raise ValueError(f"unknown operator {op!r}")


def infer(W, labels, op="min", samples=NUM_SAMPLES):
    """op sets AND (through W) and implication together; aggregation is always max, defuzzification centroid."""
    if op not in OPERATORS:
        raise ValueError(f"unknown operator {op!r}")
    W, labels = np.asarray(W, float), np.asarray(labels)
    if labels.shape != (len(CELLS),) or not set(np.unique(labels)) <= {0, 1, 2}:
        raise ValueError("labels must be 108 values in {0, 1, 2}")
    if not np.isfinite(W).all():
        raise ValueError("firing strengths must be finite")
    silent = np.flatnonzero(W.max(1) <= 0)
    if len(silent):
        raise NoRuleFired(f"no rule fires for rows {silent[:5].tolist()} ({len(silent)} in total)")
    z, sets = output_grid(samples)
    agg = np.zeros((len(W), samples))
    for k in range(3):
        if np.any(labels == k):
            a = W[:, labels == k].max(1)[:, None]
            agg = np.maximum(agg, a * sets[k] if op == "prod" else np.minimum(a, sets[k]))
    return agg @ z / agg.sum(1)


def mamdani_score(X, labels, op="min", samples=NUM_SAMPLES, spec=FINAL_MF):
    return infer(firing_strengths(X, op, spec), labels, op, samples)


def category(score):
    return np.where(np.asarray(score) < CATEGORY_CUTS[0], 0, np.where(np.asarray(score) <= CATEGORY_CUTS[1], 1, 2))


def strongest_rules(W, tol=FIRING_TIE_TOL):
    W = np.asarray(W, float)
    return W >= W.max(1, keepdims=True) - tol


def support_summary(W, S, tol=FIRING_TIE_TOL):
    """Every rule tied for the highest firing strength is examined; one low-support rule among them flags the record."""
    top, S = strongest_rules(W, tol), np.asarray(S, float)
    return {"n_tied": top.sum(1), "low_support": (top & (S < SUPPORT_MIN)).any(1), "empty": (top & (S == 0)).any(1)}


def monotonicity(scores, shape, tol=MONOTONE_TOL):
    """Scores on a full input grid: share of neighbouring pairs that move against the risk direction, largest
    single step and largest cumulative drop."""
    s = np.asarray(scores, float).reshape(shape)
    bad = total = 0
    step = drop = 0.0
    for j, d in enumerate(DIRS):
        if d:
            t = np.moveaxis(s if d > 0 else np.flip(s, j), j, 0)
            back = -np.diff(t, axis=0)
            bad += int((back > tol).sum())
            total += back.size
            step = max(step, float(back.max()))
            drop = max(drop, float((np.maximum.accumulate(t, 0) - t).max()))
    return {"violating_pairs": bad, "pairs": total, "share": bad / total, "max_step": step, "max_drop": drop}
