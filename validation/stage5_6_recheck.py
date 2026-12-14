"""Stage 5.6: recalculation of every outer-test metric from the saved score files, without code from pipeline/.

Used by stage5_6_outer_synthetic.py and stage5_6_outer_real_check.py. recheck returns the list of differences.
"""
import json
import math
from pathlib import Path

import pandas as pd

MODELS = ("mamdani", "anfis", "logreg")
METRICS = ("auc", "accuracy", "sensitivity", "specificity", "precision", "f1")


def percentile(v, p):
    v = sorted(v)
    h = (len(v) - 1) * p / 100
    i = int(h)
    return v[i] + (h - i) * (v[min(i + 1, len(v) - 1)] - v[i])


def t_tail(t, df, steps=200000):
    """Two-sided p of Student's t by integration (t = tan u)."""
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    a, b = math.atan(abs(t) / math.sqrt(df)), math.pi / 2
    h = (b - a) / steps
    return 2 * c * math.sqrt(df) * h * sum(math.cos(a + (i + 0.5) * h) ** (df - 1) for i in range(steps))


def recheck(folder, lock_file, y, folds, tol=1e-12):
    """y: record line -> 0/1; folds: the fold plan table. Compares with the files written by pipeline/run_outer.py."""
    folder, bad, auc, total = Path(folder), [], {}, {}
    lock = {(b["repeat"], b["outer_fold"]): b["models"] for b in json.loads(Path(lock_file).read_text())["blocks"]}
    test = {k: sorted(g["line"]) for k, g in folds[folds["set"] == "test"].groupby(["repeat", "outer_fold"])}
    table = pd.read_csv(folder / "metrics_folds.csv", dtype={"candidate": str}).set_index(["model", "repeat", "outer_fold"])
    summary = pd.read_csv(folder / "metrics_summary.csv").set_index(["model", "metric"])
    confusion = json.loads((folder / "confusion.json").read_text())
    differences = pd.read_csv(folder / "auc_differences.csv").set_index(["a", "b"])
    pred = pd.read_csv(folder / "predictions.csv").set_index(["model", "repeat", "outer_fold", "line"])

    def same(a, b, what):
        if not (a == b or (isinstance(a, float) and (math.isnan(a) and math.isnan(b) or abs(a - b) <= tol * max(1, abs(a))))):
            bad.append((what, a, b))

    same(len(table), 150, "rows of the fold table")
    same(len(pred), 3 * sum(map(len, test.values())), "number of predictions")
    for m in MODELS:
        s = pd.read_csv(folder / f"{m}_outer.csv", dtype={"candidate": str})
        groups, values, total[m] = dict(list(s.groupby(["repeat", "outer_fold"]))), {q: [] for q in METRICS}, [0, 0, 0, 0]
        same(sorted(groups), sorted(test), f"{m}: blocks")
        for k in sorted(test):
            g, sel = groups[k], lock[k][m]
            same(sorted(g["line"]), test[k], f"{m} {k}: test records")
            same(set(g["candidate"]), {sel["candidate"]}, f"{m} {k}: candidate of the lock file")
            rows = [(y[int(v)], round(x * (1.0 if m == "mamdani" else 100.0), 9)) for v, x in zip(g["line"], g["score"])]
            pos, neg = [x for c, x in rows if c == 1], [x for c, x in rows if c == 0]
            t = sel["threshold"]
            tp, fp = sum(x >= t for x in pos), sum(x >= t for x in neg)
            tn, fn = len(neg) - fp, len(pos) - tp
            v = {"auc": sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg)), "accuracy": (tp + tn) / len(rows), "sensitivity": tp / len(pos),
                 "specificity": tn / len(neg), "precision": tp / (tp + fp) if tp + fp else math.nan, "f1": 2 * tp / (2 * tp + fp + fn)}
            w = table.loc[(m, *k)]
            for q, x in (v | {"threshold": t, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "n_test": len(rows), "outside_0_100": sum(x < 0 or x > 100 for _, x in rows)}).items():
                same(float(x), float(w[q]), f"{m} {k}: {q}")
            for line, (c, x) in zip(g["line"], rows):
                p = pred.loc[(m, *k, line)]
                same((float(c), float(x >= t)), (float(p["y"]), float(p["positive"])), f"{m} {k}: class of record {line}")
                same(float(x), float(p["score"]), f"{m} {k}: score of record {line}")
            for q in METRICS:
                values[q].append(v[q])
            total[m] = [a + b for a, b in zip(total[m], (tp, fp, tn, fn))]
        auc[m] = values["auc"]
        for q, v in values.items():
            d = [x for x in v if not math.isnan(x)]
            mean = sum(d) / len(d)
            sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1))
            w = summary.loc[(m, q)]
            for name, x in (("n_defined", len(d)), ("n_undefined", len(v) - len(d)), ("mean", mean), ("sd", sd), ("p2_5", percentile(d, 2.5)), ("p97_5", percentile(d, 97.5))):
                same(float(x), float(w[name]), f"{m}: {q} {name}")
        for i, c in enumerate(("tp", "fp", "tn", "fn")):
            same(total[m][i], confusion[m]["total"][c], f"{m}: total {c}")
            same(total[m][i] / 10, confusion[m]["average"][c], f"{m}: average {c}")
    n = len(y)
    ratio = (n / 5) / (n - n / 5)
    for a, b in (("mamdani", "anfis"), ("mamdani", "logreg"), ("anfis", "logreg")):
        d = [x - z for x, z in zip(auc[a], auc[b])]
        mean = sum(d) / 50
        t = mean / math.sqrt((1 / 50 + ratio) * sum((x - mean) ** 2 for x in d) / 49)
        w = differences.loc[(a, b)]
        same(mean, float(w["mean_difference"]), f"{a} - {b}: mean")
        same(t, float(w["t"]), f"{a} - {b}: t")
        if abs(t_tail(t, 49) - w["p"]) > 1e-8:
            bad.append((f"{a} - {b}: p", t_tail(t, 49), w["p"]))
    return bad
