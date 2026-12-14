"""Shared parts of the tests and checks of packages 4 and 5. Everything here is written separately from pipeline/: rule
tables (the isotonic step with another solver), product-free Mamdani inference for any number of chest pain sets, metrics,
selection and the measures of decision 7. Nothing from pipeline/ is imported.
"""
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, lsq_linear

SHAPES = {"age": [([45, 55], [1, 0]), ([45, 55, 65, 75], [0, 1, 1, 0]), ([65, 75], [0, 1])], "hr": [([65, 75], [1, 0]), ([65, 75, 80, 90], [0, 1, 1, 0]), ([80, 90], [0, 1])],
          "op": [([.5, 1.5], [1, 0]), ([.5, 1.5, 2.5], [0, 1, 0]), ([1.5, 2.5], [0, 1])]}
z = np.arange(101.0)
OUT = np.array([np.interp(z, [20, 50], [1, 0]), np.interp(z, [20, 50, 80], [0, 1, 0]), np.interp(z, [50, 80], [0, 1])])
METRICS = ("auc", "accuracy", "sensitivity", "specificity", "precision", "f1")


def cells(n_cp):
    return np.array(list(itertools.product(range(3), range(n_cp), range(3), range(3), range(2))))


def firing(X, n_cp):
    """Minimum of the five memberships; cp_asym 0/1 (n_cp = 2) or the raw category 1 to 4 (n_cp = 4)."""
    c, first = cells(n_cp), 0 if n_cp == 2 else 1
    mu = [np.array([np.interp(X[:, 0], *s) for s in SHAPES["age"]]).T, (X[:, 1][:, None] == np.arange(first, first + n_cp)).astype(float),
          np.array([np.interp(X[:, 2], *s) for s in SHAPES["hr"]]).T, np.array([np.interp(X[:, 3], *s) for s in SHAPES["op"]]).T, (X[:, 4][:, None] == np.arange(2)).astype(float)]
    return np.min([mu[j][:, c[:, j]] for j in range(5)], axis=0)


def scores(W, out_mf):
    a = np.stack([W[:, out_mf == k].max(1) if (out_mf == k).any() else np.zeros(len(W)) for k in (1, 2, 3)], 1)
    g = np.minimum(a[:, :, None], OUT[None]).max(1)
    return (g * z).sum(1) / g.sum(1)


def pairs(n_cp):
    """Neighbouring rules, lower expected risk first: age, oldpeak and exang rising, HR% falling; none between cp sets."""
    index = {tuple(c): i for i, c in enumerate(cells(n_cp).tolist())}
    out = []
    for c, i in index.items():
        for j, sign in ((0, 1), (2, -1), (3, 1), (4, 1)):
            d = list(c)
            d[j] += 1
            if tuple(d) in index:
                out.append((i, index[tuple(d)]) if sign > 0 else (index[tuple(d)], i))
    return out


def table(W, y, m, n_cp):
    """p_tilde and p_star of one training set. The isotonic step is solved through its dual with bounded least squares."""
    S, Y = W.sum(0), W.T @ y
    v = S + m
    p = (Y + m * y.mean()) / v
    e = pairs(n_cp)
    A = np.zeros((len(e), len(v)))
    for k, (lo, hi) in enumerate(e):
        A[k, lo], A[k, hi] = -1, 1
    try:
        x = lsq_linear((A / np.sqrt(v)).T, -np.sqrt(v) * p, bounds=(0, np.inf), method="bvls", tol=1e-14, max_iter=5000).x
    except np.linalg.LinAlgError:  # the singular value decomposition inside bvls can fail to converge: no solution given
        return S, p, np.full(len(v), np.nan)
    return S, p, p + A.T @ x / v


def optimality(q, p, v, n_cp):
    """Proof that q is the isotonic solution: q keeps the order, and v(q - p) is a non-negative combination of the
    order constraints that hold with equality (found by linear programming). The problem is strictly convex, so these
    conditions are necessary and sufficient. Returns the largest violation of the order and the largest residual."""
    e = np.array(pairs(n_cp))
    tied = e[np.abs(q[e[:, 1]] - q[e[:, 0]]) < 1e-9]
    n, k = len(q), len(tied)
    B = np.zeros((n, k + 2 * n))
    B[tied[:, 1], np.arange(k)] += 1
    B[tied[:, 0], np.arange(k)] -= 1
    B[:, k:k + n], B[:, k + n:] = np.eye(n), -np.eye(n)
    r = linprog(np.r_[np.zeros(k), np.ones(2 * n)], A_eq=B, b_eq=v * (q - p), bounds=(0, None), method="highs")
    if not r.success:
        return np.inf, np.inf
    return max(0.0, (q[e[:, 0]] - q[e[:, 1]]).max()), np.abs(v * (q - p) - B[:, :k] @ r.x[:k]).max()


def rd(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def block(r):
    return int(r["repeat"]), int(r["outer_fold"])


def auc(pairs_):
    a, b = np.array([s for y, s in pairs_ if y]), np.array([s for y, s in pairs_ if not y])
    return ((a[:, None] > b).sum() + 0.5 * (a[:, None] == b).sum()) / (len(a) * len(b))


def choose(rows, outcome, scale, preferred):
    """Candidate (preferred unless the other is at least 0.005 better) and lowest Youden threshold of every block."""
    g = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        g[block(r)][r["candidate"]][int(r["inner_fold"])].append((outcome[int(r["line"])], round(float(r["score"]) * scale, 9)))
    out = {}
    for b, h in g.items():
        mean = {c: np.mean([auc(v) for v in f.values()]) for c, f in h.items()}
        best = preferred
        for c in mean:
            if c != preferred and mean[c] - mean[preferred] >= 0.005:
                best = c
        pool = [p for v in h[best].values() for p in v]
        y, s = np.array([a for a, _ in pool]), np.array([a for _, a in pool])
        J = {t: (s[y == 1] >= t).mean() + (s[y == 0] < t).mean() - 1 for t in np.unique(s)}
        out[b] = (best, min(t for t, v in J.items() if v >= max(J.values()) - 1e-12))
    return out


def fold_metrics(pairs_, t):
    tp = sum(y and s >= t for y, s in pairs_)
    fp = sum((not y) and s >= t for y, s in pairs_)
    fn = sum(y and s < t for y, s in pairs_)
    tn = len(pairs_) - tp - fp - fn
    return {"auc": auc(pairs_), "accuracy": (tp + tn) / len(pairs_), "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "precision": tp / (tp + fp) if tp + fp else math.nan, "f1": 2 * tp / (2 * tp + fp + fn)}


def lock(path):
    return {(b["repeat"], b["outer_fold"]): {m: (v["candidate"], v["threshold"]) for m, v in b["models"].items()} for b in json.loads(Path(path).read_text())["blocks"]}


def check_measures(folder, letter, raw, locked, locked_main, main_folder, outcome, scale):
    """Recomputes every number of the measure files of one analysis. raw: model -> outer score rows. Returns the list of
    what differs (empty: all equal) and the main figures."""
    wrong, figures = [], {}
    F = {(r["model"], *block(r)): r for r in rd(folder / f"{letter}_folds.csv")}
    S = {(r["model"], r["metric"]): r for r in rd(folder / f"{letter}_metrics_summary.csv")}
    D = {r["model"]: r for r in rd(folder / f"{letter}_auc_differences.csv")}
    P = {(r["model"], *block(r), int(r["line"])): r for r in rd(folder / f"{letter}_predictions.csv")}
    T = json.loads((folder / f"{letter}_summary.json").read_text())
    MF = {(r["model"], *block(r)): r for r in rd(main_folder / "metrics_folds.csv")}
    MP = {(r["model"], *block(r), int(r["line"])): r for r in rd(main_folder / "predictions.csv")}
    if not (len(F) == 50 * len(raw) and len(P) == 3030 * len(raw) and set(D) == set(T) == set(raw)):
        wrong.append("size")
    for model, rows in raw.items():
        g = defaultdict(dict)
        for r in rows:
            g[block(r)][int(r["line"])] = round(float(r["score"]) * scale[model], 9)
        values, diff, moved = defaultdict(list), [], []
        for b, h in g.items():
            t, t0 = locked[b][model][1], locked_main[b][model][1]
            new, f, old = fold_metrics([(outcome[i], s) for i, s in h.items()], t), F[(model, *b)], MF[(model, *b)]
            changed = 0
            for i, s in h.items():
                p, q = P[(model, *b, i)], MP[(model, *b, i)]
                c = int((s >= t) != (float(q["score"]) >= t0))
                changed += c
                if c:
                    moved.append((i, s >= t))
                if (float(p["score_variant"]), int(p["positive_variant"]), float(p["score_main"]), int(p["positive_main"]), int(p["class_changed"]), int(p["y"])) != (s, int(s >= t), float(q["score"]), int(float(q["score"]) >= t0), c, outcome[i]):
                    wrong.append(f"{model} prediction {b} {i}")
            for q in METRICS:
                a = float(f[f"{q}_variant"]) if f[f"{q}_variant"] else math.nan
                if not (abs(a - new[q]) < 1e-12 or (math.isnan(a) and math.isnan(new[q]))) or f[f"{q}_main"] != old[q]:
                    wrong.append(f"{model} {q} {b}")
                values[q].append((float(old[q]) if old[q] else math.nan, new[q]))
            if (f["candidate_main"], float(f["threshold_main"]), f["candidate_variant"], float(f["threshold_variant"]), int(f["classes_changed"])) != (*locked_main[b][model], *locked[b][model], changed):
                wrong.append(f"{model} selection {b}")
            diff.append(new["auc"] - float(old["auc"]))
        for q, v in values.items():
            for k, side in enumerate(("main", "variant")):
                x = np.array([a[k] for a in v])
                x = x[~np.isnan(x)]
                if not np.allclose([float(S[(model, q)][f"{side}_{n}"]) for n in ("mean", "sd", "p2_5", "p97_5")], [x.mean(), x.std(ddof=1), *np.percentile(x, [2.5, 97.5])], atol=1e-12):
                    wrong.append(f"{model} {q} {side} summary")
        d = np.array(diff)
        if not np.allclose([float(D[model][f"difference_{n}"]) for n in ("mean", "sd", "p2_5", "p97_5")] + [abs(float(D[model]["largest_absolute_fold_difference"]))], [d.mean(), d.std(ddof=1), *np.percentile(d, [2.5, 97.5]), np.abs(d).max()], atol=1e-12):
            wrong.append(f"{model} difference")
        c, s = T[model]["classes"], T[model]["selection"]
        if (c["predictions"], c["predictions_changed"], c["to_positive"], c["to_negative"], c["records"], c["records_changed_at_least_once"]) != (3030, len(moved), sum(p for _, p in moved), sum(not p for _, p in moved), 303, len({i for i, _ in moved})) \
                or abs(c["share_of_predictions"] - len(moved) / 3030) > 1e-15 or abs(c["share_of_records"] - len({i for i, _ in moved}) / 303) > 1e-15:
            wrong.append(f"{model} classes")
        gap = [abs(locked[b][model][1] - locked_main[b][model][1]) for b in g]
        if s["blocks_with_another_candidate"] != sum(locked[b][model][0] != locked_main[b][model][0] for b in g) or not np.allclose([s["threshold_absolute_difference"]["median"], s["threshold_absolute_difference"]["max"]], [np.median(gap), max(gap)], atol=1e-12):
            wrong.append(f"{model} selection summary")
        figures[model] = {"mean AUC": float(np.mean([a[1] for a in values["auc"]])), "difference": float(d.mean()), "classes changed": len(moved), "records": len({i for i, _ in moved})}
    return wrong, figures
