"""Mamdani system of analysis G (protocol 5.7, version 1.1): chest pain with four categories, 3 x 4 x 3 x 3 x 2 = 216 rules.

Same method as pipeline/rules.py and pipeline/mamdani.py, which stay unchanged: weights from the min of the memberships,
shrinkage towards the prevalence with m, isotonic regression, labels at 0.35 and 0.65, min-min-max-centroid. Different is
only the second input: the raw category cp (1 to 4) with four crisp sets and no constraint between the categories, so
there are 540 neighbouring pairs instead of 270. The isotonic solver is the frozen one.
"""
import itertools

import numpy as np
import pandas as pd

from pipeline.mamdani import NoRuleFired, output_grid
from pipeline.mf import FINAL_MF, trapmf
from pipeline.nested import OUT_LABELS, positions
from pipeline.rules import CHANGE_FLAG, DIRS, M_CANDIDATES, SUPPORT_MIN, constraint_matrix, order_edges, risk_labels, solve_isotonic

CP_SETS = ((0, 0.5, 1.4, 1.6), (1.4, 1.6, 2.4, 2.6), (2.4, 2.6, 3.4, 3.6), (3.4, 3.6, 4.5, 5))
CELLS = list(itertools.product(range(3), range(4), range(3), range(3), range(2)))
EDGES = order_edges(CELLS, DIRS)
A_FULL = constraint_matrix(EDGES, len(CELLS))
assert len(CELLS) == 216 and len(EDGES) == 540


def firing(X):
    """X: age, cp (1 to 4), hr_pct, oldpeak, exang."""
    X = np.asarray(X, float)
    if not np.isfinite(X).all() or not np.isin(X[:, 1], (1, 2, 3, 4)).all() or not np.isin(X[:, 4], (0, 1)).all():
        raise ValueError("inputs must be finite, cp from 1 to 4 and exang 0 or 1")
    mu = [np.stack([trapmf(X[:, 1], *p) for p in CP_SETS], 1) if j == 1 else
          np.stack([trapmf(X[:, j], *(p if len(p) == 4 else (p[0], p[1], p[1], p[2]))) for _, p in mfs], 1) for j, (_, mfs) in enumerate(FINAL_MF.sets)]
    return np.stack([np.min(np.stack([mu[j][:, c[j]] for j in range(5)], 1), 1) for c in CELLS], 1)


def infer(W, labels):
    W, labels = np.asarray(W, float), np.asarray(labels)
    if labels.shape != (216,) or not set(np.unique(labels)) <= {0, 1, 2}:
        raise ValueError("labels must be 216 values in {0, 1, 2}")
    if (W.max(1) <= 0).any():
        raise NoRuleFired("no rule fires for a record")
    z, sets = output_grid()
    strength = np.stack([W[:, labels == k].max(1) if (labels == k).any() else np.zeros(len(W)) for k in range(3)], 1)
    agg = np.minimum(strength[:, :, None], sets[None]).max(1)
    return agg @ z / agg.sum(1)


def rule_tables(plan, X, y, lines):
    """Tables of every training set and both m, each from the training records of its split only."""
    frames, mf = [], np.array(CELLS) + 1
    for s in plan.splits():
        i = positions(lines, s.train_lines)
        W, t = firing(X[i]), np.asarray(y)[i].astype(float)
        S, Y, p0 = W.sum(0), W.T @ t, float(t.mean())
        for m in M_CANDIDATES:
            v = S + m
            p = (Y + m * p0) / v
            q, residual, solver = solve_isotonic(p, v, EDGES, A_FULL)
            label = risk_labels(q)
            frames.append(pd.DataFrame({"repeat": s.repeat, "outer_fold": s.outer_fold, "inner_fold": s.inner_fold, "m": m, "rule": np.arange(1, 217), "age_mf": mf[:, 0], "cp_mf": mf[:, 1], "hr_mf": mf[:, 2],
                                        "op_mf": mf[:, 3], "ex_mf": mf[:, 4], "n_train": len(i), "p0": p0, "S": S, "Y": Y, "p_tilde": p, "v": v, "p_star": q, "out_mf": label + 1, "label": np.array(OUT_LABELS)[label],
                                        "supported": (S >= SUPPORT_MIN).astype(int), "changed": (np.abs(p - q) > CHANGE_FLAG).astype(int), "kkt": residual, "solver": solver}))
    return pd.concat(frames, ignore_index=True).sort_values(["repeat", "outer_fold", "inner_fold", "m", "rule"], ignore_index=True)
