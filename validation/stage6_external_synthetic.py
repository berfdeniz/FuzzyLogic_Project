"""Stage 6: tests of pipeline/run_final_models.py, pipeline/run_external.py, pipeline/delong.py and of
matlab/train_final_anfis.m and matlab/score_final_models.m. STARTS MATLAB.

Synthetic records only: no real external record is read. The test stops at the first failed check.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_7_package45_tools as K
import stage5_7_synthetic_tools as T
from stage5_7_synthetic_tools import E, I, ROOT

from pipeline import delong as D
from pipeline import run_external as X6
from pipeline import run_final_models as FM
from pipeline import variant_measures as M
from pipeline.data import COLS, derive_inputs, sha256_file
from pipeline.run_outer import table_bytes

COUNT = [0]
TMP = Path(tempfile.mkdtemp(prefix="stage6_"))


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        print(f"\nSTOPPED at the first failed check, after {COUNT[0]} passed checks")
        sys.exit(1)
    COUNT[0] += 1


def message(fn, exc=Exception):
    try:
        fn()
    except exc as e:
        return f"{type(e).__name__}: {e}"
    return ""


def forbidden(*a, **k):
    raise AssertionError("not allowed in this test")


def brute(y, S):
    """DeLong covariance from the definition: every pair of a diseased and a healthy record."""
    y = np.asarray(y).astype(bool)
    k = [(a[:, None] > b).astype(float) + 0.5 * (a[:, None] == b) for a, b in ((s[y], s[~y]) for s in np.asarray(S, float).T)]
    t, m, n = np.array([v.mean() for v in k]), y.sum(), (~y).sum()
    a, b = np.array([v.mean(1) for v in k]), np.array([v.mean(0) for v in k])
    return t, ((a - t[:, None]) @ (a - t[:, None]).T) / (m - 1) / m + ((b - t[:, None]) @ (b - t[:, None]).T) / (n - 1) / n


def brute_pair(y, s1, s2):
    t, c = brute(y, np.c_[s1, s2])
    d, se = t[0] - t[1], np.sqrt(c[0, 0] + c[1, 1] - 2 * c[0, 1])
    return [d, se, d - 1.959963984540054 * se, d + 1.959963984540054 * se, 2 * (1 - norm.cdf(abs(d) / se))]


print("Stage 6: final models and external test with MATLAB, synthetic records only")
X6.load_cleveland = FM.load_cleveland = forbidden
check("67 frozen files unchanged before the run", I.verify_frozen() == 67)

print("1. DeLong")
rng = np.random.default_rng(6)
worst = 0.0
for _ in range(200):
    n = rng.integers(12, 120)
    y = np.r_[1, 1, 0, 0, rng.integers(0, 2, n)]
    S = np.round(rng.normal(size=(len(y), 3)) + y[:, None] * [0.5, 1, 0], rng.integers(0, 4))
    (a, c), (t, v) = D.covariance(y, S), brute(y, S)
    worst = max(worst, np.abs(a - t).max(), np.abs(c - v).max())
check("AUCs and covariance matrices of 200 data sets with many ties against the definition (all pairs)", worst < 1e-12, f"largest difference {worst:.1e}")
y = np.r_[np.ones(100), np.zeros(190)]
rejected = covered = 0
for _ in range(3000):
    common = rng.normal(size=290)
    S = np.c_[common + rng.normal(size=290), common + rng.normal(size=290)] + y[:, None] * 1.5
    r = D.paired(y, S[:, 0], S[:, 1])
    rejected += r["p"] < 0.05
    one = D.single(y, S[:, 0])
    covered += one["ci_low"] <= norm.cdf(1.5 / 2) <= one["ci_high"]
check("equal true AUCs, 3,000 simulations: about 5% p values below 0.05; about 95% of the intervals hold the true AUC", 0.038 < rejected / 3000 < 0.062 and 0.935 < covered / 3000 < 0.965, f"{rejected / 30:.1f}%, {covered / 30:.1f}%")
a, b = D.paired(y, S[:, 0], S[:, 1]), D.paired(y, S[:, 1], S[:, 0])
check("order of the two curves: only the sign changes", a["p"] == b["p"] and a["difference"] == -b["difference"] and a["ci_low"] == -b["ci_high"])
check("identical curves: difference 0, p 1", D.paired(y, S[:, 0], S[:, 0])["p"] == 1 and D.paired(y, S[:, 0], 3 * S[:, 0] + 1)["difference"] == 0)
check("one class only or missing scores: refused", all("ValueError" in message(f) for f in (lambda: D.single(np.ones(5), np.arange(5.0)), lambda: D.single([0, 1, 1], [1, np.nan, 2]))))

print("2. final models")
(Z, y, lines), S0 = T.main_results(55, TMP)
SRC = M.Sources(S0.rules, S0.folds, TMP / "inner", sha256_file(TMP / "inner/manifest.json"), TMP / "outer", sha256_file(TMP / "outer/manifest.json"))
FM.execute(Z, y, lines, "synthetic", SRC, TMP / "models", lambda s: print(f"    {s}", flush=True))
F = TMP / "models"
man, th = json.loads((F / "manifest.json").read_text()), json.loads((F / "thresholds.json").read_text())
check("every file hashed; no performance in the files", all(sha256_file(F / f) == h for f, h in man["files_sha256"].items()) and len(list(F.iterdir())) == 6 and man["performance"] == "not computed" and not any("auc" in p.read_text().lower() for p in F.iterdir()))
check("candidates and thresholds are those of the final-model block of the lock file", {m: (v["candidate"], v["threshold"]) for m, v in th.items()} == K.lock(SRC.lock)[(0, 0)], str(th))
r = pd.read_csv(F / "mamdani_rules.csv")
i = np.arange(len(Z))
SS, p, q = K.table(K.firing(Z, 2), y.astype(float), float(th["mamdani"]["candidate"]), 2)
check("Mamdani rules made again from the 303 records with another isotonic solver", np.abs(SS - r["S"]).max() < 1e-9 and np.abs(q - r["p_star"]).max() < 1e-6 and np.array_equal(r["out_mf"], np.where(q < 0.35, 1, np.where(q > 0.65, 3, 2))))
b = pd.read_csv(F / "logreg_coefficients.csv").to_numpy()[0]
G = np.c_[np.ones(len(Z)), Z]
check("logistic regression solves the score equations", np.abs(G.T @ (1 / (1 + np.exp(-G @ b[:6])) - y) / np.abs(G).max(0)).max() < 1e-5)
FM.execute(Z, y, lines, "synthetic", SRC, TMP / "models2", lambda s: None)
check("second MATLAB training: byte-identical files", all((F / n).read_bytes() == (TMP / "models2" / n).read_bytes() for n in man["files_sha256"]))
shutil.rmtree(TMP / "models2")
check("an existing folder is refused", "only once" in message(lambda: FM.execute(Z, y, lines, "synthetic", SRC, F, lambda s: None)))
check("other records are refused", "records differ" in message(lambda: FM.execute(Z + [1, 0, 0, 0, 0], y, lines, "synthetic", SRC, TMP / "no", lambda s: None)))

print("3. faulty inputs: MATLAB must stop, name the reason and leave no result file")
good = pd.DataFrame(Z, columns=list(I.INPUTS)).assign(line=lines)[["line", *I.INPUTS]]
par = pd.read_csv(F / "anfis_parameters.csv")


def train(x=good.assign(y=y), epochs=10):
    d = Path(tempfile.mkdtemp(dir=TMP))
    (d / "x.csv").write_bytes(table_bytes(x))
    code, text = FM.call_train(d / "x.csv", epochs, d)
    return code, (d / "matlab_error.txt").read_text() if (d / "matlab_error.txt").exists() else text, (d / "anfis_parameters.csv").exists()


def score(x=good, rules=r, par=par):
    d = Path(tempfile.mkdtemp(dir=TMP))
    for n, t in (("x", x), ("r", rules), ("p", par)):
        (d / f"{n}.csv").write_bytes(table_bytes(t))
    code, text = X6.call_matlab(d / "x.csv", d / "r.csv", d / "p.csv", d)
    return code, (d / "matlab_error.txt").read_text() if (d / "matlab_error.txt").exists() else text, (d / "scores.csv").exists()


for name, reason, fn in (
        ("training without the outcome", "other columns", lambda: train(good)),
        ("training with 11 epochs", "unknown number of epochs", lambda: train(epochs=11)),
        ("training with a missing value", "records rejected", lambda: train(good.assign(y=y, age=good.age.where(good.line != 9)))),
        ("outcome handed over for scoring", "the line numbers and the five inputs only", lambda: score(good.assign(y=y))),
        ("107 rules", "the rule table is not complete", lambda: score(rules=r[r.rule < 108])),
        ("output label 4", "member", lambda: score(rules=r.assign(out_mf=r.out_mf.where(r.rule != 5, 4)))),
        ("missing ANFIS parameter", "parameters are not complete", lambda: score(par=par.drop(columns="c32"))),
        ("missing input value", "rejected by input validation", lambda: score(good.assign(oldpeak=good.oldpeak.where(good.line != 9)))),
        ("a real MATLAB warning (a column name that readtable has to change)", "score_final_models:warning", lambda: score(rules=r.assign(**{"my note": 1})))):
    code, text, left = fn()
    check(name, code != 0 and reason in text and not left, " ".join(text.split())[:130])

print("4. external test on a synthetic file in the format of the UCI file")
n = 294
raw = pd.DataFrame({c: 0 for c in COLS}, index=range(n)).astype(object)
raw["age"], raw["cp"], raw["thalach"] = rng.integers(28, 67, n), rng.choice([1, 2, 3, 4], n, p=[0.05, 0.35, 0.2, 0.4]), rng.integers(82, 191, n)
raw["oldpeak"], raw["exang"], raw["chol"] = rng.choice([0, 0, 0, 1, 1.5, 2, 3], n), rng.integers(0, 2, n), rng.integers(150, 400, n)
lin = -1.2 + 1.2 * (raw["cp"] == 4) + 0.8 * raw["exang"].astype(float) + 0.5 * raw["oldpeak"].astype(float) - 0.02 * (raw["thalach"].astype(float) - 140)
raw["num"] = (rng.random(n) < 1 / (1 + np.exp(-lin.astype(float)))).astype(int)
raw = raw.astype(object)
raw.loc[101, COLS[:-1]] = raw.loc[100, COLS[:-1]]
raw.loc[90, ["thalach", "exang"]] = "?"
raw.loc[5, "age"] = 81
DATA = raw.to_csv(header=False, index=False).encode()
CLE = {"raw": pd.DataFrame({"cp": np.where(Z[:, 1] == 1, 4, 3), "thalach": Z[:, 2] * (208 - 0.7 * Z[:, 0]) / 100}), "X": Z, "y": y}
SHA = sha256_file(F / "manifest.json")
OUT = TMP / "external"


def external(out, data=DATA, models=F, sha=SHA, log=lambda s: None):
    return X6.execute(data, CLE, models, sha, "synthetic", out, log)


external(OUT, log=lambda s: print(f"    {s[:230]}", flush=True))
man = json.loads((OUT / "manifest.json").read_text())
check("every file hashed", {p.name for p in OUT.iterdir()} == {*man["files_sha256"], "manifest.json"} and all(sha256_file(OUT / f) == h for f, h in man["files_sha256"].items()), ", ".join(man["files_sha256"]))
txt, t = json.loads((OUT / "summary.json").read_text()), pd.read_csv(OUT / "scores.csv")
check("record with missing inputs left out, equal pair found, value outside the range counted and not clipped", txt["records"] == {"file_records": 294, "lines_with_missing_input": [91], "records": 293, "lines_equal_to_an_earlier_line": [102], "outside_model_range": {"age": 1, "hr_pct": txt["records"]["outside_model_range"]["hr_pct"], "oldpeak": 0}, "clipped": 0} and t["line"].tolist() == [v for v in range(1, 295) if v != 91])
keep = raw.drop(index=90)
A = np.c_[keep["age"].astype(float), (keep["cp"] == 4).astype(float), 100 * keep["thalach"].astype(float) / (208 - 0.7 * keep["age"].astype(float)), keep["oldpeak"].astype(float), keep["exang"].astype(float)]
out = keep["num"].to_numpy(int)
W = K.firing(A, 2)
g, c = par.to_numpy(float)[0, 1:19].reshape(3, 2, 3), par.to_numpy(float)[0, 19:]
mu = [1 / (1 + (((A[:, j] - g[k, :, 2][:, None]) / g[k, :, 0][:, None]) ** 2) ** g[k, :, 1][:, None]) for k, j in enumerate((0, 2, 3))]
mu = [mu[0], np.array([1 - A[:, 1], A[:, 1]]), mu[1], mu[2], np.array([1 - A[:, 4], A[:, 4]])]
N = np.array([np.prod([mu[j][v[j]] for j in range(5)], 0) for v in np.ndindex(2, 2, 2, 2, 2)]).T
own = {"mamdani": K.scores(W, r["out_mf"].to_numpy()), "anfis": 100 * (N @ c) / N.sum(1), "logreg": 100 / (1 + np.exp(-np.c_[np.ones(293), A] @ b[:6]))}
check("scores of three models against a separate calculation from the raw columns", all(np.abs(t[f"score_{m}"] - s).max() < 2e-9 for m, s in own.items()), ", ".join(f"{m} {np.abs(t[f'score_{m}'] - s).max():.1e}" for m, s in own.items()))
top = W >= W.max(1, keepdims=True) - 1e-9
low = (top & (r["S"].to_numpy() < 3)).any(1)
check("rule support counted again, ties included", np.array_equal(t["low_support"], low) and np.array_equal(t["strongest_rules"], top.sum(1)) and txt["rule_support"]["low_support"] == low.sum(), f"{low.sum()} of 293, {(top.sum(1) > 1).sum()} with more than one strongest rule")
met, tst = pd.read_csv(OUT / "metrics.csv"), pd.read_csv(OUT / "delong.csv")
ok = len(met) == len(tst) == 6
for name, k in (("main", np.ones(293, bool)), ("without_duplicate", t["line"].to_numpy() != 102)):
    for v in met[met.analysis == name].itertuples():
        s = t[f"score_{v.model}"].to_numpy()[k]
        e = K.fold_metrics(list(zip(out[k], s)), th[v.model]["threshold"])
        se = np.sqrt(brute(out[k], s[:, None])[1][0, 0])
        ok &= v.n == k.sum() and all(abs(getattr(v, q) - e[q]) < 1e-12 for q in K.METRICS) and abs(v.auc_se - se) < 1e-12 and abs(v.auc_ci_low - (e["auc"] - 1.959963984540054 * se)) < 1e-12 and v.tp + v.fp + v.tn + v.fn == k.sum()
    for v in tst[tst.analysis == name].itertuples():
        ok &= np.allclose([v.difference, v.se, v.ci_low, v.ci_high, v.p], brute_pair(out[k], t[f"score_{v.first}"][k], t[f"score_{v.second}"][k]), atol=1e-12)
check("metrics, intervals and DeLong tests of both analyses calculated again (293 and 292 records)", ok)
cm = pd.read_csv(OUT / "case_mix.csv")
h = cm[cm.data == "hungarian"].set_index("variable")
check("case mix: shares and quartiles", abs(h.loc["cp = 4", "share"] - A[:, 1].mean()) < 1e-12 and abs(h.loc["oldpeak = 0", "share"] - (A[:, 3] == 0).mean()) < 1e-12 and h.loc["age", "median"] == np.median(A[:, 0]) and abs(h.loc["hr_pct", "sd"] - A[:, 2].std(ddof=1)) < 1e-12 and len(cm) == 24)
flip = raw.assign(num=1 - raw["num"])
external(TMP / "flip", flip.to_csv(header=False, index=False).encode())
check("with the opposite outcome the scores and the case mix stay byte-identical", all((OUT / f).read_bytes() == (TMP / "flip" / f).read_bytes() for f in ("scores.csv", "case_mix.csv")) and (OUT / "metrics.csv").read_bytes() != (TMP / "flip/metrics.csv").read_bytes())
keep_fn, X6.read_outcome = X6.read_outcome, forbidden
q = message(lambda: external(TMP / "order"), AssertionError)
X6.read_outcome = keep_fn
check("the scores are on disk before the outcome is read", "not allowed" in q and (TMP / "order/scores.csv").read_bytes() == (OUT / "scores.csv").read_bytes() and not (TMP / "order/metrics.csv").exists())
external(TMP / "again")
check("second run: byte-identical files", all((OUT / p.name).read_bytes() == p.read_bytes() for p in (TMP / "again").iterdir()))

print("5. problems stop the external test")
call = X6.call_matlab


def broken(fault):
    def f(inputs, rules, anfis, out):
        code, text = call(inputs, rules, anfis, out)
        p = Path(out) / "scores.csv"
        rows = p.read_text().splitlines()
        if fault == "one score":
            h_, v = rows[300].rsplit(",", 1)
            rows[300] = f"{h_},{float(v) + 1e-5:.17g}"
        if fault == "NaN":
            rows[300] = rows[300].rsplit(",", 1)[0] + ",NaN"
        if fault == "row missing":
            rows.pop(300)
        p.write_text("\n".join(rows) + "\n")
        return code, "Warning: something\n" + text if fault == "warning" else text
    return f


for fault, reason in (("one score", "scores differ"), ("NaN", "not complete"), ("row missing", "not complete"), ("warning", "printed a warning")):
    X6.call_matlab = broken(fault)
    shutil.rmtree(TMP / "now", ignore_errors=True)
    q = message(lambda: external(TMP / "now"))
    check(fault, reason in q and not (TMP / "now/scores.csv").exists() and not (TMP / "now/metrics.csv").exists(), q[:120])
X6.call_matlab = forbidden
shutil.rmtree(TMP / "now", ignore_errors=True)
bad = raw.copy()
bad.loc[7, "cp"] = 5
check("unknown chest pain category: stopped, record not left out silently", "rejected by input validation" in message(lambda: external(TMP / "now", bad.to_csv(header=False, index=False).encode())) and not (TMP / "now").exists())
shutil.copytree(F, TMP / "changed")
(TMP / "changed/logreg_coefficients.csv").write_bytes((F / "logreg_coefficients.csv").read_bytes() + b"\n")
check("changed model file or another manifest: refused", "a file of the final models changed" in message(lambda: external(TMP / "now", models=TMP / "changed")) and "manifest of the final models changed" in message(lambda: external(TMP / "now", sha="0" * 64)))
check("an existing folder is refused", "only once" in message(lambda: external(OUT)))

print("6. guards of the real runs (no real record is opened)")
argv, outs = sys.argv, (FM.OUT, X6.OUT)
FM.OUT, X6.OUT = TMP / "real_models", TMP / "real_external"
for mod in (FM, X6):
    for args in ([], ["--approved", "yes"]):
        sys.argv = ["x.py", *args]
        check(f"{mod.__name__.split('.')[1]}, no valid approval date {args}: refused", mod.main() == 2 and not mod.OUT.exists())
sys.argv = ["x.py", "--approved", "2000-01-01"]
q = message(X6.main)
check("external test without final models: stopped, record written without local paths", "the final models do not exist" in q and (X6.OUT / "FAILED.txt").exists() and str(ROOT) not in (X6.OUT / "FAILED.txt").read_text())
check("an existing result folder, also one of a failed run, blocks a second run", X6.main() == 1)
(FM.OUT, X6.OUT), sys.argv = outs, argv
check("67 frozen files unchanged", I.verify_frozen() == 67)
shutil.rmtree(TMP)
print(f"\nall {COUNT[0]} checks passed")
