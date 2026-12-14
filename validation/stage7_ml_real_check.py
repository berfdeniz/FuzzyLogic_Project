"""Stage 7: check of the stored results of pipeline/run_ml.py with separately written calculations.

  python -I validation/stage7_ml_real_check.py cleveland | final | external

Nothing is selected or tuned. Models are trained again only to confirm the stored scores; no file is changed.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage5_7_synthetic_tools import I, ROOT, normalised, own_scores

from pipeline.data import sha256_file

OUT, OLD, EXT, FIN = ROOT / "results/stage7_ml", ROOT / "results/stage5_6", ROOT / "results/external_hungarian", ROOT / "results/final_models"
INPUTS, ML, SIX = ["age", "cp_asym", "hr_pct", "oldpeak", "exang"], ("rf", "svm", "gb"), ("mamdani", "anfis", "logreg", "rf", "svm", "gb")
CODE = {"rf": 1, "svm": 2, "gb": 3, "permutation": 9}
LEAF, SV, BOOST = [(20, 1), (20, 2), (5, 1), (5, 2), (1, 1), (1, 2)], [(.1, .05), (.1, .2), (1, .05), (1, .2), (10, .05), (10, .2)], [(1, 50), (1, 100), (2, 50), (2, 100), (3, 50), (3, 100)]
BLOCK, COUNT = ["repeat", "outer_fold"], [0, 0]


def check(name, ok, detail=""):
    COUNT[0 if ok else 1] += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def seed(code, *key):
    return int(np.random.SeedSequence([20261214, CODE[code], *key]).generate_state(1)[0])


def model(m, c, X, y, s):
    """Score function of a model set up directly with scikit-learn, scaling done by hand."""
    if m == "svm":
        a, b = X.mean(0), X.std(0)
        f = SVC(C=SV[c][0], gamma=SV[c][1], tol=1e-6).fit((X - a) / b, y)
        return lambda Z: f.decision_function((Z - a) / b)
    f = (RandomForestClassifier(n_estimators=500, min_samples_leaf=LEAF[c][0], max_features=LEAF[c][1], random_state=s) if m == "rf" else GradientBoostingClassifier(max_depth=BOOST[c][0], n_estimators=BOOST[c][1], random_state=s)).fit(X, y)
    return lambda Z: 100 * f.predict_proba(Z)[:, 1]


def auc(y, s):
    a, b = s[y == 1][:, None], s[y == 0][None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def two_sided_t(t, df):
    c = math.gamma((df + 1) / 2) / math.sqrt(df * math.pi) / math.gamma(df / 2)
    return 2 * quad(lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2), abs(t), np.inf, epsabs=1e-13)[0]


def holm3(p):
    p, i = np.asarray(p), np.argsort(p)
    a = min(1, 3 * p[i[0]])
    b = min(1, max(a, 2 * p[i[1]]))
    out = np.empty(3)
    out[i] = [a, b, min(1, max(b, p[i[2]]))]
    return out


def captured(y, s, q):
    """Every record counts with its probability of being among the first q x n."""
    n = q * len(y)
    above, same = (s[:, None] < s[None, :]).sum(1), (s[:, None] == s[None, :]).sum(1)
    return float((np.clip((n - above) / same, 0, 1) * y).sum() / y.sum())


def hashes(folder):
    man = json.loads((folder / "manifest.json").read_bytes())
    tracked = subprocess.run(["git", "-C", str(ROOT), "log", "--format=%H", "--", "data/freeze/stage7_ml_protocol.json"], capture_output=True, text=True).stdout.split()
    check(f"{folder.name}: every file equals its hash; protocol unchanged and committed once", {p.name for p in folder.iterdir()} == {*man["files_sha256"], "manifest.json", "run_log.txt"} and all(sha256_file(folder / f) == h for f, h in man["files_sha256"].items()) and man["protocol_sha256"] == sha256_file(ROOT / "data/freeze/stage7_ml_protocol.json") and len(tracked) == 1)


def records():
    d = pd.read_csv(OLD / "inputs.csv")
    return d[INPUTS].to_numpy(float), d["y"].to_numpy(int), d["line"].to_numpy()


def cleveland():
    F = OUT / "cleveland"
    hashes(F)
    X, y, lines = records()
    at, plan = {v: i for i, v in enumerate(lines)}, pd.read_csv(ROOT / "data/splits/cleveland_nested_cv_folds.csv")
    inner, pred = pd.read_csv(F / "ml_inner.csv"), pd.read_csv(F / "predictions.csv")
    lock = {(b["repeat"], b["outer_fold"]): b["models"] for b in json.loads((F / "selection_locked.json").read_bytes())["blocks"]}
    role = plan.set_index([*BLOCK, "line"])["inner_fold"]
    k = pd.MultiIndex.from_frame(inner[[*BLOCK, "line"]])
    check("inner scores: each record exactly once per block and model, in its own fold, never an outer test record", len(inner) == 3 * (role > 0).sum() and np.array_equal(role.loc[k], inner["inner_fold"]) and not inner.duplicated(["model", *BLOCK, "line"]).any())
    ok, close = True, 1.0
    for (m, r, o), g in inner.groupby(["model", *BLOCK]):
        yy = y[[at[v] for v in g["line"]]]
        means = np.array([np.mean([auc(yy[g["inner_fold"] == j], g.loc[g["inner_fold"] == j, f"candidate_{c}"].to_numpy()) for j in range(1, 6)]) for c in range(1, 7)])
        gaps = means.max() - means
        close = min(close, np.abs(gaps - 0.005).min())
        c = int(np.flatnonzero(gaps < 0.005)[0])
        s = g[f"candidate_{c + 1}"].to_numpy()
        J = np.array([(s[yy == 1] >= v).mean() + (s[yy == 0] < v).mean() for v in np.sort(np.unique(s))])
        ok &= lock[(r, o)][m]["candidate"] == c and lock[(r, o)][m]["threshold"] == np.sort(np.unique(s))[np.flatnonzero(J >= J.max() - 1e-12)[0]]
    check("candidate and threshold of 153 blocks", bool(ok), f"smallest distance of a mean AUC to the margin {close:.1e}")

    train = {b: g.loc[g["set"] == "train", "line"].map(at).to_numpy() for b, g in plan.groupby(BLOCK)}
    worst, imp, dec = 0.0, pd.read_csv(F / "importance_folds.csv").set_index(["model", *BLOCK, "input"]), 0.0
    labels = I.rule_labels(I.RULES)
    old_lock = {(b["repeat"], b["outer_fold"]): b["models"] for b in json.loads((ROOT / "results/stage5_5/selection_locked.json").read_bytes())["blocks"]}
    P, B = (pd.read_csv(OLD / f"{n}_outer_models.csv").set_index(BLOCK) for n in ("anfis", "logreg"))
    for b in sorted(lock):
        if b == (0, 0):
            continue
        te = np.setdiff1d(np.arange(303), train[b])
        Z, t = X[te], y[te]
        f = {m: model(m, lock[b][m]["candidate"], X[train[b]], y[train[b]], seed(m, *b, 0)) for m in ML}
        for m in ML:
            g = pred[(pred["model"] == m) & (pred["repeat"] == b[0]) & (pred["outer_fold"] == b[1])]
            worst = max(worst, np.abs(f[m](Z) - g["score"]).max()) if np.array_equal(g["line"], lines[te]) else 1
        if b[1] == 1:
            p, w = P.loc[b].to_numpy(float)[2:], B.loc[b, ["intercept", *INPUTS]].to_numpy(float)
            f |= {"mamdani": lambda V: own_scores(V, labels[(*b, 0, float(old_lock[b]["mamdani"]["candidate"]))], "min"), "anfis": lambda V: 100 * normalised(V, p[:18]) @ p[18:], "logreg": lambda V: 100 / (1 + np.exp(-w[0] - V @ w[1:]))}
            rng = np.random.default_rng(seed("permutation", *b))
            for j, v in enumerate(INPUTS):
                order = [rng.permutation(len(te)) for _ in range(50)]
                for m in SIX:
                    a = []
                    for o in order:
                        V = Z.copy()
                        V[:, j] = Z[o, j]
                        a.append(auc(t, np.round(f[m](V), 9)))
                    dec = max(dec, abs(auc(t, np.round(f[m](Z), 9)) - np.mean(a) - imp.loc[(m, *b, v), "decrease"]))
    check("150 outer models trained again with scikit-learn directly: stored scores", worst < 1e-8, f"largest difference {worst:.1e}")
    check("input importance of six models in the first fold of each repeat (10 of 50 blocks), one permutation at a time", dec < 1e-9, f"largest difference {dec:.1e}")

    folds, old = pd.read_csv(F / "metrics_folds.csv"), pd.read_csv(OLD / "predictions.csv")
    ok, A, R = True, {}, []
    for (m, r, o), g in pd.concat([old, pred]).groupby(["model", *BLOCK]):
        t, s, p = g["y"].to_numpy(), g["score"].to_numpy(), g["positive"].to_numpy()
        A[(m, r, o)] = auc(t, s)
        R += [(m, r, o, q, captured(t, s, q)) for q in (.1, .2, .3)]
        if m in ML:
            tp, fp, tn, fn = (int((p[t == c] == d).sum()) for c, d in ((1, 1), (0, 1), (0, 0), (1, 0)))
            v = folds[(folds["model"] == m) & (folds["repeat"] == r) & (folds["outer_fold"] == o)].iloc[0]
            ok &= np.array_equal(p, s >= lock[(r, o)][m]["threshold"]) and (v.tp, v.fp, v.tn, v.fn) == (tp, fp, tn, fn) and np.allclose([v.auc, v.sensitivity, v.specificity, v.accuracy, v.precision, v.f1], [A[(m, r, o)], tp / (tp + fn), tn / (tn + fp), (tp + tn) / len(t), tp / (tp + fp), 2 * tp / (2 * tp + fp + fn)], atol=1e-12)
    check("classes and measures of 150 folds", bool(ok))
    s = pd.read_csv(F / "metrics_summary.csv").set_index(["model", "metric"])
    check("means over the folds", all(abs(s.loc[(m, q), "mean"] - folds.loc[folds["model"] == m, q].mean()) < 1e-12 for m in ML for q in ("auc", "accuracy", "sensitivity", "specificity", "precision", "f1")))
    A = pd.Series(A)
    T = pd.read_csv(F / "auc_differences.csv").set_index("second")
    p, ok = [], True
    for m in ML:
        d = (A["mamdani"] - A[m]).to_numpy()
        t = d.mean() / math.sqrt((1 / 50 + 60.6 / 242.4) * d.var(ddof=1))
        p.append(two_sided_t(t, 49))
        ok &= abs(T.loc[m, "mean_difference"] - d.mean()) < 1e-12 and abs(T.loc[m, "p"] - p[-1]) < 1e-9
    check("Nadeau-Bengio tests by numerical integration of the t density; Holm by hand", bool(ok) and np.allclose(T.loc[list(ML), "p_holm"], holm3(p), atol=1e-9), ", ".join(f"{m} p {v:.4f}" for m, v in zip(ML, p)))
    R = pd.DataFrame(R, columns=["model", *BLOCK, "share_seen", "captured"])
    a, b = R.set_index(["model", *BLOCK, "share_seen"])["captured"], pd.read_csv(F / "ranking_folds.csv").set_index(["model", *BLOCK, "share_seen"])["captured"]
    c = pd.read_csv(F / "ranking_summary.csv").set_index(["model", "share_seen"])["captured"]
    check("patients captured, 900 values from the probability of every record; means", np.abs(a - b.loc[a.index]).max() < 1e-12 and np.abs(a.groupby(["model", "share_seen"]).mean() - c).max() < 1e-12)
    q = imp["decrease"].groupby(["model", "input"]).mean().unstack()[INPUTS]
    c = pd.read_csv(F / "importance_summary.csv").pivot(index="model", columns="input", values="share_percent")[INPUTS]
    check("importance: means over 50 folds and shares", np.allclose(c, (100 * q.clip(lower=0).div(q.clip(lower=0).sum(axis=1), axis=0)).loc[c.index]))


def grid():
    return np.array([[a, c, h, o, e] for a in np.linspace(25, 80, 34) for c in (0., 1.) for h in np.linspace(40, 130, 37) for o in np.linspace(0, 6.5, 27) for e in (0., 1.)])


def final():
    F = OUT / "final"
    hashes(F)
    X, y, _ = records()
    d = json.loads((F / "final_models.json").read_bytes())
    b = json.loads((OUT / "cleveland/selection_locked.json").read_bytes())["blocks"][0]
    check("candidates and thresholds are those of the final-model block", (b["repeat"], b["outer_fold"]) == (0, 0) and all((d[m]["candidate"], d[m]["threshold"]) == (b["models"][m]["candidate"], b["models"][m]["threshold"]) for m in ML))
    G, rules = grid(), pd.read_csv(FIN / "mamdani_rules.csv").sort_values("rule")
    p, w = pd.read_csv(FIN / "anfis_parameters.csv").to_numpy(float)[0, 1:], pd.read_csv(FIN / "logreg_coefficients.csv").to_numpy(float)[0]
    f = {m: model(m, d[m]["candidate"], X, y, seed(m, 0, 0, 0)) for m in ML}
    f |= {"mamdani": lambda V: own_scores(V, rules["out_mf"].to_numpy() - 1, "min"), "anfis": lambda V: 100 * normalised(V, p[:18]) @ p[18:], "logreg": lambda V: 100 / (1 + np.exp(-w[0] - V @ w[1:6]))}
    mono, ok, text = pd.read_csv(F / "monotonicity.csv").set_index("model"), True, []
    for m in SIX:
        s, bad = f[m](G).reshape(34, 2, 37, 27, 2), 0
        for j, sign in ((0, 1), (2, -1), (3, 1), (4, 1)):
            bad += int((sign * np.diff(s, axis=j) < -1e-9).sum())
        ok &= bad == mono.loc[m, "violating_pairs"]
        text.append(f"{m} {100 * bad / 462824:.2f}%")
    check("monotonicity of six final models counted again", bool(ok), ", ".join(text))
    own = pd.read_csv(F / "own_weights.csv").pivot(index="model", columns="input", values="weight")[INPUTS]
    t = rules.set_index(["age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf"])["out_mf"].unstack
    want = [(t(v)[hi] - t(v)[lo]).mean() for v, lo, hi in (("age_mf", 1, 3), ("cp_mf", 1, 2), ("hr_mf", 3, 1), ("op_mf", 1, 3), ("ex_mf", 1, 2))]
    check("own weights: rule base and logistic regression calculated again", np.allclose(own.loc["mamdani"], want) and np.allclose(own.loc["logreg"], w[1:6] * X.std(0, ddof=1)), f"rule base {np.round(want, 3).tolist()}")


def external():
    F = OUT / "external"
    hashes(F)
    X, y, _ = records()
    raw = pd.read_csv(ROOT / "data/raw/processed.hungarian.data", header=None, na_values=["?", "-9", "-9.0"])
    k = raw[[0, 2, 7, 8, 9]].notna().all(axis=1)
    h = raw[k].astype(float)
    Z, t = np.c_[h[0], h[2] == 4, 100 * h[7] / (208 - 0.7 * h[0]), h[9], h[8]], (h[13] > 0).to_numpy().astype(int)
    d, new, old = json.loads((OUT / "final/final_models.json").read_bytes()), pd.read_csv(F / "scores.csv"), pd.read_csv(EXT / "scores.csv")
    check("293 records, the same lines as in the stored external test", len(Z) == 293 and np.array_equal(new["line"], np.flatnonzero(k) + 1) and np.array_equal(new["line"], old["line"]))
    gap = {m: float(np.abs(model(m, d[m]["candidate"], X, y, seed(m, 0, 0, 0))(Z) - new[f"score_{m}"]).max()) for m in ML}
    check("scores from models trained again with scikit-learn directly and inputs taken from the raw columns", max(gap.values()) < 1e-8, str(gap))
    s = {m: (old if m in ("mamdani", "anfis", "logreg") else new)[f"score_{m}"].to_numpy() for m in SIX}
    M, D, R = (pd.read_csv(F / f"{n}.csv") for n in ("metrics", "delong", "ranking"))
    twice = raw.duplicated(list(range(13)), keep="first")[k].to_numpy()
    ok, okd, okr = True, True, True
    for name, keep in (("main", np.ones(293, bool)), ("without_duplicate", ~twice)):
        u = t[keep]
        K = {m: (lambda a, b: (a > b) + 0.5 * (a == b))(s[m][keep][u == 1][:, None], s[m][keep][u == 0][None, :]) for m in SIX}
        for m in ML:
            v, c = M[(M["analysis"] == name) & (M["model"] == m)].iloc[0], s[m][keep] >= d[m]["threshold"]
            se = math.sqrt(K[m].mean(1).var(ddof=1) / (u == 1).sum() + K[m].mean(0).var(ddof=1) / (u == 0).sum())
            ok &= np.allclose([v.auc, v.auc_se, v.auc_ci_low, v.auc_ci_high, v.sensitivity, v.specificity, v.accuracy], [K[m].mean(), se, K[m].mean() - 1.959963984540054 * se, K[m].mean() + 1.959963984540054 * se, c[u == 1].mean(), 1 - c[u == 0].mean(), (c == u).mean()], atol=1e-10)
        p = []
        for m in ML:
            q = K["mamdani"] - K[m]
            se = math.sqrt(q.mean(1).var(ddof=1) / (u == 1).sum() + q.mean(0).var(ddof=1) / (u == 0).sum())
            p.append(math.erfc(abs(q.mean()) / se / math.sqrt(2)))
            v = D[(D["analysis"] == name) & (D["second"] == m)].iloc[0]
            okd &= np.allclose([v.difference, v.se, v.ci_low, v.ci_high, v.p], [q.mean(), se, q.mean() - 1.959963984540054 * se, q.mean() + 1.959963984540054 * se, p[-1]], atol=1e-10)
        okd &= np.allclose(D.loc[D["analysis"] == name, "p_holm"], holm3(p), atol=1e-10)
        okr &= all(abs(v.captured - captured(u, s[v.model][keep], v.share_seen)) < 1e-12 for v in R[R["analysis"] == name].itertuples()) and len(R) == 36
    check("AUC, intervals and measures of both analyses", bool(ok), f"{(~twice).sum()} records without the second of two equal ones")
    check("DeLong tests from the pairwise differences, Holm by hand", bool(okd))
    check("patients captured, six models", bool(okr))


if __name__ == "__main__":
    step = sys.argv[1]
    print(f"Stage 7, {step}: stored results against separate calculations")
    {"cleveland": cleveland, "final": final, "external": external}[step]()
    check("67 frozen files unchanged", I.verify_frozen() == 67)
    print(f"{COUNT[0]} passed, {COUNT[1]} failed")
    sys.exit(COUNT[1] > 0)
