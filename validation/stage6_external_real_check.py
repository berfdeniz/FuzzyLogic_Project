"""Stage 6: independent check of the real results in results/final_models and results/external_hungarian.

Imports nothing from pipeline/ and does not start MATLAB. Both raw files are read again; rules, scores of the three
models, metrics, DeLong tests (from the definition, all pairs of records), rule support and case mix are calculated again.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_7_package45_tools as K

R = Path(__file__).resolve().parents[1]
F, D = R / "results/final_models", R / "results/external_hungarian"
IN, Z95 = ("age", "cp_asym", "hr_pct", "oldpeak", "exang"), 1.959963984540054
n = [0, 0]


def ck(name, ok, d=""):
    n[0] += 1
    n[1] += bool(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({d})" if d else ""), flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def normal_tail(x):
    from math import erfc, sqrt
    return erfc(x / sqrt(2))


def covariance(y, S):
    k = [(a[:, None] > b).astype(float) + 0.5 * (a[:, None] == b) for a, b in ((s[y], s[~y]) for s in S)]
    t, m, h = np.array([v.mean() for v in k]), y.sum(), (~y).sum()
    a, b = np.array([v.mean(1) for v in k]) - t[:, None], np.array([v.mean(0) for v in k]) - t[:, None]
    return t, a @ a.T / (m - 1) / m + b @ b.T / (h - 1) / h


def read(name):
    raw = [line.strip().split(",") for line in (R / "data/raw" / name).read_text().splitlines() if line.strip()]
    v = np.array([[np.nan if c in ("?", "-9", "-9.0") else float(c) for c in r] for r in raw])
    age, cp, thalach, exang, oldpeak, num = (v[:, i] for i in (0, 2, 7, 8, 9, 13))
    return v, cp, thalach, np.c_[age, np.where(cp == 4, 1.0, 0.0), 100 * thalach / (208 - 0.7 * age), oldpeak, exang], (num > 0).astype(int)


print("Stage 6: independent check of the final models and the external test (stored files only, MATLAB not started)")
for name, d in (("final models", F), ("external test", D)):
    m = json.loads((d / "manifest.json").read_text())
    ck(f"{name}: file list and hashes; no local path", {p.name for p in d.iterdir()} == {*m["files_sha256"], "manifest.json", "run_log.txt"} and all(sha(d / f) == h for f, h in m["files_sha256"].items()) and not any(str(Path.home()) in p.read_text() for p in d.iterdir()), f"{len(list(d.iterdir()))} files")
mf, md = (json.loads((d / "manifest.json").read_text()) for d in (F, D))
ck("the external test used exactly these final models and the registered Hungarian file", md["final_models_manifest_sha256"] == sha(F / "manifest.json") and md["file_sha256"] == sha(R / "data/raw/processed.hungarian.data") and md["file_sha256"].startswith("d1ad108f") and md["tuning"] == "none")
ck("final models: frozen rules, folds and lock file", all(mf["inputs_sha256"][k] == sha(p) and sha(p).startswith(h) for k, p, h in (("rules", R / "data/rules/cleveland_rule_tables.csv", "b38d6bbd"), ("folds", R / "data/splits/cleveland_nested_cv_folds.csv", "6ad79ef6"), ("lock", R / "results/stage5_5/selection_locked.json", "74ea1fd2"))))
th = json.loads((F / "thresholds.json").read_text())
ck("candidates and thresholds of the final-model block", {m: (v["candidate"], v["threshold"]) for m, v in th.items()} == K.lock(R / "results/stage5_5/selection_locked.json")[(0, 0)], "; ".join(f"{m} {v['candidate']}, {v['threshold']}" for m, v in th.items()))

_, cp0, hr0, X0, y0 = read("processed.cleveland.data")
rules = K.rd(F / "mamdani_rules.csv")
S, out_mf = (np.array([float(r[c]) for r in rules]) for c in ("S", "out_mf"))
SS, p, q = K.table(K.firing(X0, 2), y0.astype(float), float(th["mamdani"]["candidate"]), 2)
ck("Mamdani rules made again from the 303 Cleveland records", np.abs(SS - S).max() < 1e-9 and np.array_equal(np.where(q < 0.35, 1, np.where(q > 0.65, 3, 2)), out_mf), f"Low {(out_mf == 1).sum()}, Medium {(out_mf == 2).sum()}, High {(out_mf == 3).sum()}; supported {(S >= 3).sum()}, empty {(S == 0).sum()}")
b = np.array([float(v) for k, v in K.rd(F / "logreg_coefficients.csv")[0].items() if k != "score_equation_residual"])
A0 = np.c_[np.ones(303), X0]
res = np.abs(A0.T @ (1 / (1 + np.exp(-A0 @ b)) - y0) / np.abs(A0).max(0)).max()
ck("logistic regression solves the score equations on the 303 records", res < 1e-6, f"{res:.1e}; intercept {b[0]:.4f}, " + ", ".join(f"{c} {v:.4f}" for c, v in zip(IN, b[1:])))
par = [float(v) for v in next(csv.reader(list((F / "anfis_parameters.csv").open())[1:]))]
g, c = np.array(par[1:19]).reshape(3, 2, 3), np.array(par[19:])

v, cp, hr, X, y = read("processed.hungarian.data")
ok = np.isfinite(np.c_[X, cp]).all(1)
lines = np.flatnonzero(ok) + 1
X, y, cp, hr = X[ok], y[ok], cp[ok], hr[ok]
t = K.rd(D / "scores.csv")
ck("records: only those with a missing model input are left out", len(v) == 294 and len(X) == 293 and [int(r["line"]) for r in t] == lines.tolist(), f"line {(np.flatnonzero(~ok) + 1).tolist()} left out")
lo, hi = np.array([25, 40, 0]), np.array([80, 130, 6.5])
ck("no value outside the model ranges", ((X[:, [0, 2, 3]] >= lo) & (X[:, [0, 2, 3]] <= hi)).all() and json.loads((D / "summary.json").read_text())["records"]["outside_model_range"] == {"age": 0, "hr_pct": 0, "oldpeak": 0})
W = K.firing(X, 2)
mu = [1 / (1 + (((X[:, j] - g[k, :, 2][:, None]) / g[k, :, 0][:, None]) ** 2) ** g[k, :, 1][:, None]) for k, j in enumerate((0, 2, 3))]
mu = [mu[0], np.array([1 - X[:, 1], X[:, 1]]), mu[1], mu[2], np.array([1 - X[:, 4], X[:, 4]])]
N = np.array([np.prod([mu[j][u[j]] for j in range(5)], 0) for u in np.ndindex(2, 2, 2, 2, 2)]).T
raw_anfis = N @ c / N.sum(1)
own = {"mamdani": K.scores(W, out_mf), "anfis": 100 * raw_anfis, "logreg": 100 / (1 + np.exp(-np.c_[np.ones(293), X] @ b))}
got = {m: np.array([float(r[f"score_{m}"]) for r in t]) for m in own}
gap = {m: np.abs(own[m] - got[m]).max() for m in own}
ck("scores of three models calculated again from the raw file", max(gap.values()) < 1e-6, ", ".join(f"{m} {d:.1e}" for m, d in gap.items()))
ck("outcome equals the raw file", [int(r["y"]) for r in K.rd(D / "outcome.csv")] == y.tolist(), f"{y.sum()} of {len(y)} with disease")
first = {}
again = [i + 1 for i, r in enumerate(v[:, :13]) if first.setdefault(tuple(np.nan_to_num(r, nan=-9)), i) != i]
ck("records equal to an earlier record in all 13 features", again == json.loads((D / "summary.json").read_text())["records"]["lines_equal_to_an_earlier_line"] and len(again) == 1, f"line {again}; outcome of the pair {[int(v[i - 1, 13] > 0) for i in (first[tuple(np.nan_to_num(v[again[0] - 1, :13], nan=-9))] + 1, again[0])]}")

M, T = K.rd(D / "metrics.csv"), K.rd(D / "delong.csv")
good, text = len(M) == len(T) == 6, []
for name, keep in (("main", np.ones(293, bool)), ("without_duplicate", ~np.isin(lines, again))):
    yy = y[keep].astype(bool)
    for r in (r for r in M if r["analysis"] == name):
        s = got[r["model"]][keep]
        e, (a, cv) = K.fold_metrics(list(zip(yy.astype(int), s)), th[r["model"]]["threshold"]), covariance(yy, [s])
        good &= int(r["n"]) == keep.sum() and all(abs(float(r[k]) - e[k]) < 1e-12 for k in K.METRICS) and np.allclose([float(r["auc_ci_low"]), float(r["auc_ci_high"])], [a[0] - Z95 * cv[0, 0] ** .5, a[0] + Z95 * cv[0, 0] ** .5], atol=1e-12)
        text.append(f"{name} {r['model']} AUC {a[0]:.4f}")
    for r in (r for r in T if r["analysis"] == name):
        a, cv = covariance(yy, [got[r["first"]][keep], got[r["second"]][keep]])
        d, se = a[0] - a[1], (cv[0, 0] + cv[1, 1] - 2 * cv[0, 1]) ** .5
        good &= np.allclose([float(r[k]) for k in ("difference", "ci_low", "ci_high", "p")], [d, d - Z95 * se, d + Z95 * se, normal_tail(abs(d) / se)], atol=1e-12)
ck("metrics, intervals and DeLong tests of both analyses calculated again", good, "; ".join(text))
top = W >= W.max(1, keepdims=True) - 1e-9
low, empty = (top & (S < 3)).any(1), (top & (S == 0)).any(1)
s = json.loads((D / "summary.json").read_text())
ck("rule support counted again", np.array_equal(low, [int(r["low_support"]) for r in t]) and (s["rule_support"]["low_support"], s["rule_support"]["with_an_empty_rule"], s["rule_support"]["more_than_one_strongest_rule"]) == (low.sum(), empty.sum(), (top.sum(1) > 1).sum()), f"{low.sum()} of 293 low support, {empty.sum()} with an empty rule, {(top.sum(1) > 1).sum()} with several strongest rules")
W0 = K.firing(X0, 2)
low0 = ((W0 >= W0.max(1, keepdims=True) - 1e-9) & (S < 3)).any(1)
print(f"        for comparison, the same share in the 303 Cleveland records: {low0.sum()} ({low0.mean():.1%})")
outside = (raw_anfis < 0) | (raw_anfis > 1)
ck("raw ANFIS predictions outside [0, 1]", s["anfis_outside_0_1"]["records"] == outside.sum(), f"{outside.sum()} of 293, from {raw_anfis.min():.3f} to {raw_anfis.max():.3f}")
cm = {(r["data"], r["variable"]): r for r in K.rd(D / "case_mix.csv")}
good = len(cm) == 24
for name, x, kind, rate in (("cleveland", X0, cp0, hr0), ("hungarian", X, cp, hr)):
    for k, u in (("age", x[:, 0]), ("thalach", rate), ("hr_pct", x[:, 2]), ("oldpeak", x[:, 3])):
        good &= np.allclose([float(cm[(name, k)][q]) for q in ("mean", "sd", "min", "p25", "median", "p75", "max")], [u.mean(), u.std(ddof=1), *np.percentile(u, [0, 25, 50, 75, 100])], atol=1e-12)
    for k, u in (*((f"cp = {i}", kind == i) for i in (1, 2, 3, 4)), ("exang = 1", x[:, 4] == 1), ("oldpeak = 0", x[:, 3] == 0), ("hr_pct < 70", x[:, 2] < 70), ("hr_pct < 85", x[:, 2] < 85)):
        good &= abs(float(cm[(name, k)]["share"]) - u.mean()) < 1e-12
ck("case mix of both data sets calculated again", good)
settings = json.loads((R / "data/freeze/stage5_settings.json").read_text())["files_sha256"]
ck("67 frozen files unchanged", len(settings) == 67 and all(sha(R / f) == h for f, h in settings.items()))
print(f"\n{n[1]} of {n[0]} checks passed" + ("" if n[0] == n[1] else " - NOT ALL PASSED"))
sys.exit(0 if n[0] == n[1] else 1)
