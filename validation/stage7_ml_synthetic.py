"""Stage 7: tests of pipeline/ml_models.py and pipeline/run_ml.py on synthetic records. No MATLAB, no real record.

The stored results of the earlier models are made by the labelled stand-ins of stage5_7_synthetic_tools.py. The test
stops at the first failed check.
"""
import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_7_synthetic_tools as T
from stage5_7_synthetic_tools import E, I

from pipeline import ml_models as L
from pipeline import run_external as X6
from pipeline import run_final_models as FM
from pipeline import run_ml as R
from pipeline import variant_measures as M
from pipeline.data import COLS, sha256_file
from pipeline.logreg import fit_logistic
from pipeline.metrics import auc, to_score
from pipeline.run_outer import json_bytes, table_bytes
from pipeline.selection import select_candidate

COUNT, TMP, QUIET = [0], Path(tempfile.mkdtemp(prefix="stage7_")), lambda s: None


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        print(f"\nSTOPPED at the first failed check, after {COUNT[0]} passed checks")
        sys.exit(1)
    COUNT[0] += 1


def message(fn):
    try:
        fn()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return ""


def forbidden(*a, **k):
    raise AssertionError("not allowed in this test")


def tree(folder):
    return {p.name: p.read_bytes() for p in sorted(Path(folder).iterdir())}


print("Stage 7: machine learning comparison, synthetic records only")
R.load_cleveland = X6.load_cleveland = FM.load_cleveland = FM.matlab = forbidden
check("67 frozen files and the protocol unchanged before the run", I.verify_frozen() == 67 and L.verify_protocol() is None)
rng = np.random.default_rng(8)

print("1. single functions against their definitions")
ok = True
for _ in range(2000):
    a, b = np.round(rng.uniform(0.7, 0.9, 2), 3)
    ok &= [0, 1][L.choose([a, b])] == select_candidate({0: a, 1: b}, 0)
check("selection rule with two candidates: equal to the frozen rule of the earlier models (2,000 cases)", ok)
check("selection rule with six candidates", [L.choose(v) for v in ([.8] * 6, [.79, .796, .80, .7, .7, .7], [.7, .7, .7, .7, .7, .8], [.8, .7, .9, .896, .897, .7])] == [0, 1, 5, 2])


def holm_by_definition(p):
    out = []
    for i in range(len(p)):
        before = [j for j in range(len(p)) if (p[j], j) <= (p[i], i)]
        out.append(min(1, max((len(p) - sum((p[k], k) < (p[j], j) for k in range(len(p)))) * p[j] for j in before)))
    return out


check("Holm correction against its definition (500 cases); known example", all(np.allclose(L.holm(p), holm_by_definition(p)) for p in (np.round(rng.uniform(0, 0.6, 3), 2) for _ in range(500))) and np.allclose(L.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]))

worst = 0.0
for _ in range(60):
    n = int(rng.integers(4, 8))
    y, s, q = np.r_[1, rng.integers(0, 2, n - 1)], rng.integers(0, 3, n), rng.choice([0.1, 0.2, 0.3, 0.55])
    cap, found, orders = q * n, 0.0, 0
    for p in itertools.permutations(range(n)):
        if all(s[p[i]] >= s[p[i + 1]] for i in range(n - 1)):
            whole = int(cap + 1e-12)
            found += y[list(p[:whole])].sum() + (cap - whole) * y[p[whole]]
            orders += 1
    worst = max(worst, abs(L.captured(y, s, q) - found / orders / y.sum()))
check("patients captured: mean over every possible order of tied records (60 small data sets)", worst < 1e-12, f"largest difference {worst:.1e}")
y = np.r_[np.ones(40), np.zeros(60)]
check("perfect order, constant score, reversed order", np.allclose([L.captured(y, y, .2), L.captured(y, 0 * y, .2), L.captured(y, -y, .2), L.captured(y, y, .5)], [.5, .2, 0, 1]))

lab = rng.integers(0, 3, 108)
cells = list(itertools.product(range(3), range(2), range(3), range(3), range(2)))
value, want = dict(zip(cells, lab)), []
for j, (lo, hi) in enumerate(((0, 2), (0, 1), (2, 0), (0, 2), (0, 1))):
    want.append(np.mean([value[c[:j] + (hi,) + c[j + 1:]] - v for c, v in value.items() if c[j] == lo]))
check("own weight of the rule base: every pair of rules compared one by one", np.allclose(L.class_change(lab), want))

P = L.permutations(61, 50, 3, 2)
check("permutations: complete, reproducible, different per input, repeat and fold", P.shape == (5, 50, 61) and (np.sort(P, 2) == np.arange(61)).all() and np.array_equal(P, L.permutations(61, 50, 3, 2)) and len({p.tobytes() for p in P.reshape(-1, 61)}) == 250 and not np.array_equal(P, L.permutations(61, 50, 3, 3)))
Z = np.c_[rng.uniform(30, 75, 61), rng.integers(0, 2, 61), rng.uniform(60, 110, 61), rng.uniform(0, 4, 61), rng.integers(0, 2, 61)]
t = (Z[:, 2] + rng.normal(0, 8, 61) < 85).astype(int)
base, d = L.auc_decrease(lambda V: -V[:, 2], Z, t, P)
slow = [np.mean([auc(t, np.round(-np.where(np.arange(5) == j, Z[p], Z)[:, 2], 9)) for p in P[j]]) for j in range(5)]
check("input importance: inputs that a model does not use have 0; the used one equals a separate loop", np.abs(np.delete(d, 2)).max() < 1e-12 and abs(d[2] - (base - slow[2])) < 1e-12 and abs(base - d[2] - 0.5) < 0.05, f"AUC {base:.3f}, decrease {d[2]:.3f}")

print("2. models")
(X, y, lines), S0 = T.main_results(55, TMP)
SRC = M.Sources(S0.rules, S0.folds, TMP / "inner", sha256_file(TMP / "inner/manifest.json"), TMP / "outer", sha256_file(TMP / "outer/manifest.json"))
tr, te = np.arange(0, 240), np.arange(240, len(X))
mean, sd = X[tr].mean(0), X[tr].std(0)
own = {"rf": RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features=2, random_state=7).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] * 100,
       "svm": SVC(C=1.0, gamma=0.2, tol=1e-6).fit((X[tr] - mean) / sd, y[tr]).decision_function((X[te] - mean) / sd),
       "gb": GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=7).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] * 100}
got = {m: L.raw_score(m, L.fit(m, 3, X[tr], y[tr], 7), X[te]) for m in L.ML}
check("fourth candidate of each model equals a model set up by hand; SVM scaling from the training records only", all(np.abs(got[m] - own[m]).max() < 1e-9 for m in L.ML), ", ".join(f"{m} {np.abs(got[m] - own[m]).max():.0e}" for m in L.ML))
ok = True
for m in L.ML:
    for c, s in enumerate(L.CANDIDATES[m]):
        f = L.fit(m, c, X[tr], y[tr], 1)
        used = (f[-1] if m == "svm" else f).get_params()
        ok &= all(used[k] == v for k, v in {**L.PROTOCOL["models"][m]["fixed"], **s}.items())
check("all 18 candidates train without a warning and have the settings of the protocol", ok and [len(v) for v in L.CANDIDATES.values()] == [6, 6, 6])
check("two scores closer than 1e-8 that stay different: the run stops", "RoundingAlert" in message(lambda: L.rounded("rf", np.array([10.0, 10.0 + 6e-9, 50.0]))))
check("missing score: refused", "finite" in message(lambda: L.captured([0, 1], [1, np.nan], 0.5)))

print("3. Cleveland step on synthetic records")
log = []
R.cleveland(X, y, lines, "synthetic", SRC, TMP / "ml", log.append)
print("\n".join(f"    {s}" for s in log if s[:2] in ("rf", "sv", "gb", "ma", "an", "lo", "in", "st")))
F = TMP / "ml"
man = json.loads((F / "manifest.json").read_bytes())
names = [s.split(":")[0] for s in log]
check("every file hashed; lock file written before the outer scores, scores before the measures", all(sha256_file(F / f) == h for f, h in man["files_sha256"].items()) and names.index("ml_inner.csv") < names.index("selection_locked.json") < names.index("predictions.csv") < names.index("metrics_folds.csv"))
inner, pred, folds = (pd.read_csv(F / f"{n}.csv") for n in ("ml_inner", "predictions", "metrics_folds"))
blocks = {(b["repeat"], b["outer_fold"]): b["models"] for b in json.loads((F / "selection_locked.json").read_bytes())["blocks"]}
yl = dict(zip(lines, y))
ok = len(blocks) == 51
for (m, r, k), g in inner.groupby(["model", "repeat", "outer_fold"]):
    held = set(lines) - set(g["line"])
    b = blocks[(r, k)][m]
    means = [np.mean([auc(h["line"].map(yl), h[f"candidate_{c}"]) for _, h in g.groupby("inner_fold")]) for c in range(1, 7)]
    c = next(i for i in range(6) if max(means) - means[i] < 0.005)
    s, t = g[f"candidate_{c + 1}"].to_numpy(), g["line"].map(yl).to_numpy()
    J = {v: (s[t == 1] >= v).mean() + (s[t == 0] < v).mean() for v in np.unique(s)}
    ok &= c == b["candidate"] and b["threshold"] == min(v for v in J if J[v] >= max(J.values()) - 1e-12) and g["line"].is_unique and (len(held) == 0) == (r == 0) and (r == 0 or held == set(pred.loc[(pred["model"] == m) & (pred["repeat"] == r) & (pred["outer_fold"] == k), "line"]))
check("candidates and thresholds of 153 blocks made again from the inner scores; inner scores never hold an outer test record", bool(ok))
i = next(s for s in T.PLAN.splits() if s.key == (4, 3, 0))
a, b = np.searchsorted(lines, i.train_lines), np.searchsorted(lines, i.eval_lines)
ok = True
for m in L.ML:
    v = L.rounded(m, L.raw_score(m, L.fit(m, blocks[(4, 3)][m]["candidate"], X[a], y[a], int(np.random.SeedSequence([20261214, {"rf": 1, "svm": 2, "gb": 3}[m], 4, 3, 0]).generate_state(1)[0])), X[b]))
    ok &= np.array_equal(v, pred[(pred["model"] == m) & (pred["repeat"] == 4) & (pred["outer_fold"] == 3)]["score"])
check("outer scores of one block made again with the seed of the protocol: identical", bool(ok))
mean = pred.groupby(["model", "repeat", "outer_fold"]).apply(lambda g: pd.Series({"auc": auc(g["y"], g["score"]), "sensitivity": g.loc[g["y"] == 1, "positive"].mean(), "specificity": 1 - g.loc[g["y"] == 0, "positive"].mean(), "accuracy": (g["y"] == g["positive"]).mean()}))
check("measures made again from the predictions", np.abs(mean - folds.set_index(["model", "repeat", "outer_fold"])[mean.columns]).to_numpy().max() < 1e-12)
R.cleveland(X, y, lines, "synthetic", SRC, TMP / "again", QUIET)
check("second run: byte-identical files", tree(F) == tree(TMP / "again"))
shutil.rmtree(TMP / "again")

print("4. leakage")
y2 = y.copy()
y2[b] = 1 - y2[b]
v = {m: [L.raw_score(m, L.fit(m, 2, X[a], z[a], 5), X[b]) for z in (y, y2)] for m in L.ML}
check("other outcomes in the test fold: scores unchanged", all(np.array_equal(*p) for p in v.values()))
auc0 = []
for s in range(20):
    z = rng.permutation(y)
    auc0.append([auc(z[b], L.raw_score(m, L.fit(m, 5, X[a], z[a], s), X[b])) for m in L.ML])
check("outcome without any relation to the inputs: mean test AUC near 0.5", np.abs(np.mean(auc0, 0) - 0.5).max() < 0.06, ", ".join(f"{m} {x:.3f}" for m, x in zip(L.ML, np.mean(auc0, 0))))

print("5. faults")
check("existing folder", "only once" in message(lambda: R.cleveland(X, y, lines, "synthetic", SRC, F, QUIET)))
check("other records", "records differ" in message(lambda: R.cleveland(X + [1, 0, 0, 0, 0], y, lines, "synthetic", SRC, TMP / "no", QUIET)))
good = L.PROTOCOL_SHA256
L.PROTOCOL_SHA256 = "0" * 64
check("changed protocol", "protocol" in message(lambda: R.cleveland(X, y, lines, "synthetic", SRC, TMP / "no", QUIET)))
L.PROTOCOL_SHA256 = good

print("6. final models and external test on a synthetic file in the format of the UCI file")
MODELS, STORED = TMP / "models", TMP / "stored"
MODELS.mkdir(), STORED.mkdir()
r = pd.read_csv(SRC.rules)
r = r[(r[["repeat", "outer_fold", "inner_fold"]] == 0).all(axis=1) & (r["m"] == 2)]
p = pd.read_csv(TMP / "outer/anfis_outer_models.csv").iloc[[0], 3:]
f = fit_logistic(X, y)
(MODELS / "mamdani_rules.csv").write_bytes(table_bytes(r[FM.RULE_COLUMNS]))
(MODELS / "anfis_parameters.csv").write_bytes(table_bytes(p))
(MODELS / "logreg_coefficients.csv").write_bytes(table_bytes(pd.DataFrame([[f.intercept, *f.coef, f.residual]], columns=["intercept", *I.INPUTS, "r"])))
sha = sha256_file(F / "manifest.json")
R.final(X, y, lines, "synthetic", SRC, F, sha, MODELS, TMP / "final", log.append)
w = pd.read_csv(TMP / "final/own_weights.csv").pivot(index="model", columns="input", values="share_percent")[list(I.INPUTS)]
mono = pd.read_csv(TMP / "final/monotonicity.csv").set_index("model")["share"]
check("own weights add up to 100%; logistic regression as calculated by hand", np.allclose(w.sum(axis=1), 100) and np.allclose(w.loc["logreg"], 100 * np.abs(f.coef * X.std(0, ddof=1)) / np.abs(f.coef * X.std(0, ddof=1)).sum()) and sorted(w.index) == ["gb", "logreg", "mamdani", "rf"])
k = [j for j in (0, 2, 3, 4) if f.coef[j] * (-1 if j == 2 else 1) < 0]
check("monotonicity of logistic regression follows from its signs", (mono["logreg"] == 0) == (not k), f"shares {mono.round(4).to_dict()}")
check("changed file of the step before: refused", "changed" in message(lambda: R.final(X, y, lines, "synthetic", SRC, F, "0" * 64, MODELS, TMP / "no", QUIET)))

n = 120
raw = pd.DataFrame({"age": rng.integers(30, 70, n), "sex": 1, "cp": rng.integers(1, 5, n), "trestbps": 130, "chol": 200, "fbs": 0, "restecg": 0, "thalach": rng.integers(90, 185, n), "exang": rng.integers(0, 2, n), "oldpeak": rng.integers(0, 9, n) / 2}).reindex(columns=COLS)
raw["num"] = (rng.random(n) < 1 / (1 + np.exp(-(-3 + 1.5 * (raw["cp"] == 4) + raw["exang"] + 0.8 * raw["oldpeak"])))).astype(int) * rng.integers(1, 5, n)
raw = raw.astype(object)
raw.loc[10, "thalach"] = "?"
raw.loc[50] = raw.loc[40]
data = raw.fillna("?").to_csv(index=False, header=False).encode()
seen = X6.read_features(data)
kept = seen[~seen[X6.NEEDED].isna().any(axis=1)]
V, where, t = X6.derive_inputs(kept), kept["line"].to_numpy(), X6.read_outcome(data)[kept["line"] - 1]
q = p.to_numpy(float)[0]
ref = {"mamdani": R.infer(R.firing_strengths(V), r.sort_values("rule")["out_mf"].to_numpy() - 1), "anfis": R.anfis_from_parameters(V, q[1:19], q[19:]), "logreg": f.predict(V)}
(STORED / "scores.csv").write_bytes(table_bytes(pd.DataFrame({"line": where, **{f"score_{m}": to_score(m, s) for m, s in ref.items()}})))
(STORED / "outcome.csv").write_bytes(table_bytes(pd.DataFrame({"line": where, "y": t})))
(STORED / "manifest.json").write_bytes(json_bytes({"files_sha256": {g: sha256_file(STORED / g) for g in ("scores.csv", "outcome.csv")}}))
sha2 = sha256_file(TMP / "final/manifest.json")
log.clear()
R.external(X, y, lines, "synthetic", SRC, data, TMP / "final", sha2, STORED, TMP / "external", log.append)
names = [s.split(":")[0] for s in log]
met, dl, rk = (pd.read_csv(TMP / f"external/{g}.csv") for g in ("metrics", "delong", "ranking"))
check("scores written before the outcome is used; 119 and 118 records", names.index("scores.csv") < names.index("metrics.csv") and met.groupby("analysis")["n_test"].first().to_dict() == {"main": 119, "without_duplicate": 118})
locked = json.loads((TMP / "final/final_models.json").read_bytes())
sc = {m: np.round(L.raw_score(m, L.fit(m, locked[m]["candidate"], X, y, locked[m]["seed"] or 0), V), 9) for m in L.ML}
main = met[met["analysis"] == "main"].set_index("model")
check("scores, AUC and classes of the new models made again", all(abs(auc(t, sc[m]) - main.loc[m, "auc"]) < 1e-12 and main.loc[m, "tp"] == ((sc[m] >= locked[m]["threshold"]) & (t == 1)).sum() for m in L.ML))
check("DeLong: Mamdani minus each new model, Holm over three; difference equals the difference of the AUCs", dl["first"].eq("mamdani").all() and list(dl["second"]) == ["rf", "svm", "gb"] * 2 and all(abs(x.difference - (auc(t, np.round(ref["mamdani"], 9)) - main.loc[x.second, "auc"])) < 1e-12 for x in dl[dl["analysis"] == "main"].itertuples()) and np.allclose(dl["p_holm"], np.r_[holm_by_definition(list(dl["p"][:3])), holm_by_definition(list(dl["p"][3:]))]))
check("ranking: six models, three shares, two analyses; never above the perfect order", len(rk) == 36 and (rk["captured"] <= rk["perfect"] + 1e-12).all())
check("other Hungarian records than in the stored test: refused", "other records" in message(lambda: R.external(X, y, lines, "synthetic", SRC, b"\n".join(data.splitlines()[1:]), TMP / "final", sha2, STORED, TMP / "no", QUIET)))
d = json.loads((TMP / "final/final_models.json").read_bytes())
shutil.copytree(TMP / "final", TMP / "other")
d["gb"]["candidate"] = 5 - d["gb"]["candidate"]
(TMP / "other/final_models.json").write_bytes(json_bytes(d))
m2 = json.loads((TMP / "other/manifest.json").read_bytes())
m2["files_sha256"]["final_models.json"] = sha256_file(TMP / "other/final_models.json")
(TMP / "other/manifest.json").write_bytes(json_bytes(m2))
check("another final model than the locked one: refused before the external file is scored", "not those of the step before" in message(lambda: R.external(X, y, lines, "synthetic", SRC, data, TMP / "other", sha256_file(TMP / "other/manifest.json"), STORED, TMP / "no", QUIET)))
check("67 frozen files and the protocol unchanged after the run", I.verify_frozen() == 67 and L.verify_protocol() is None)
shutil.rmtree(TMP)
print(f"\nALL {COUNT[0]} CHECKS PASSED (synthetic records only)")
