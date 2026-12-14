"""Stage 5.1: tests of the evaluation infrastructure. Synthetic records only; no real record is read.

The saved fold plan is used read-only (record identifiers 1..303). Rule tables for the synthetic records exist in
memory only. The ANFIS scores come from a labelled stand-in (fixed membership functions, least-squares constants);
it is NOT an ANFIS and only exercises the score-file import path.
"""
import sys
import tempfile
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

from pipeline import evaluate as E
from pipeline import metrics as M
from pipeline.data import CLEVELAND_FILE, INPUT_LIMIT
from pipeline.folds import FoldPlan, load_plan
from pipeline.logreg import SeparationError, fit_logistic, is_separated
from pipeline.mamdani import (NoRuleFired, category, firing_strengths, infer, mamdani_score, monotonicity,
                              output_grid, strongest_rules, support_summary)
from pipeline.mf import FINAL_MF
from pipeline.nested import RuleGenerationJob, run_consumer
from pipeline.rules import CELLS, generate_rules
from pipeline.selection import youden_threshold

RESULTS = []
SEEDS = (11, 12, 13)
MANIFEST = ROOT / "data/splits/cleveland_nested_cv_manifest.json"


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


def synthetic_raw(seed, n=303):
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(54, 9, n), 29, 77).round().astype(int)
    cp = rng.binomial(1, 0.48, n)
    thalach = np.round(np.clip(rng.normal(88, 12, n), 44, 115) * (208 - 0.7 * age) / 100).astype(int)
    op10 = np.round(10 * np.where(rng.uniform(size=n) < 0.33, 0, np.clip(rng.exponential(1.3, n), 0, 6.2))).astype(int)
    ex = rng.binomial(1, 0.15 + 0.35 * cp)
    hr = 100.0 * thalach / (208.0 - 0.7 * age)
    eta = -1.3 + 0.05 * (age - 54) + 1.3 * cp - 0.04 * (hr - 88) + 0.06 * op10 + 0.9 * ex
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    X = np.c_[age, cp, hr, op10 / 10, ex].astype(float)
    exact = [(Q(int(a)), Q(int(c)), Q(1000 * int(t), 2080 - 7 * int(a)), Q(int(o), 10), Q(int(e)))
             for a, c, t, o, e in zip(age, cp, thalach, op10, ex)]
    return E.Records(X, y, np.arange(1, n + 1), "synthetic"), exact


# --- ANFIS stand-in -------------------------------------------------------------------------------------------------
GBELL = {0: (25, 80), 2: (40, 130), 3: (Q(0), Q(13, 2))}
POWER = {"10": 2, "50": 3}


def standin_weights(row, b):
    mus = []
    for j, x in enumerate(row):
        if j in GBELL:
            lo, hi = GBELL[j]
            a = Q(hi - lo) / 2
            mus.append([1 / (1 + ((x - c) / a) ** (2 * b)) for c in (lo, hi)])
        else:
            mus.append([1 - x, x])
    w = [mus[0][i] * mus[1][j] * mus[2][k] * mus[3][m] * mus[4][e]
         for i in range(2) for j in range(2) for k in range(2) for m in range(2) for e in range(2)]
    s = sum(w)
    return [v / s for v in w]


class StandIn:
    name = "anfis"

    def __init__(self, exact):
        self.wq = {c: [standin_weights(r, b) for r in exact] for c, b in POWER.items()}
        self.w = {c: np.array([[float(v) for v in r] for r in rows]) for c, rows in self.wq.items()}
        self.block = np.array([2 * int(r[1]) + int(r[4]) for r in exact])
        self.train, self._fit = {}, {}

    def scores(self, split, candidate, records):
        y = records.take(split.train_lines)[1]
        W = self.w[candidate]
        self.train[split.key] = (split.train_lines - 1, y)
        return W[split.eval_lines - 1] @ np.linalg.lstsq(W[split.train_lines - 1], y.astype(float), rcond=None)[0]

    def exact_score(self, key, candidate, i):
        """100 x prediction of the same least-squares problem solved in rational arithmetic (one binary block)."""
        b = self.block[i]
        if (key, candidate, b) not in self._fit:
            rows, y = self.train[key]
            y, rows = y[self.block[rows] == b], rows[self.block[rows] == b]
            cols = np.flatnonzero(self.w[candidate][rows].max(0) > 0)
            if y.min() == y.max():
                th = [Q(int(y[0]))] * len(cols)
            else:
                W = [[self.wq[candidate][t][j] for j in cols] for t in rows]
                th = solve_exact([[sum(w[p] * w[q] for w in W) for q in range(len(cols))] for p in range(len(cols))],
                                 [sum((w[p] for w, v in zip(W, y) if v), Q(0)) for p in range(len(cols))])
            self._fit[key, candidate, b] = cols, th
        cols, th = self._fit[key, candidate, b]
        return 100 * sum(self.wq[candidate][i][j] * v for j, v in zip(cols, th))


def solve_exact(A, b):
    n, M_ = len(A), [row + [v] for row, v in zip(A, b)]
    for c in range(n):
        p = next((i for i in range(c, n) if M_[i][c] != 0), None)
        if p is None:
            raise ValueError("rank-deficient block")
        M_[c], M_[p] = M_[p], M_[c]
        M_[c] = [v / M_[c][c] for v in M_[c]]
        for i in range(n):
            if i != c and M_[i][c] != 0:
                f = M_[i][c]
                M_[i] = [u - f * w for u, w in zip(M_[i], M_[c])]
    return [row[n] for row in M_]


NEAR = 1e-6


def true_ranks(raw, exact_of):
    """Dense ranks of the real scores: float order, with every neighbouring pair closer than NEAR resolved exactly."""
    o = np.argsort(raw, kind="stable")
    rank, r, near = np.zeros(len(raw), int), 0, []
    for a, b in zip(o[:-1], o[1:]):
        gap = raw[b] - raw[a]
        if gap >= NEAR:
            r += 1
        else:
            d = exact_of(b) - exact_of(a)
            if d < 0:
                raise RuntimeError("float order contradicts the exact order; resolve by hand")
            if gap > 0:
                near.append((float(gap), d == 0))
            r += d != 0
        rank[b] = r
    return rank, near


# --- exact rational reference ---------------------------------------------------------------------------------------
def exact_mf(shape, p, x):
    p = [Q(v) for v in p]
    a, b, c, d = p if shape == "trapmf" else (p[0], p[1], p[1], p[2])
    left = Q(1) if x >= b else Q(0) if x < a else (x - a) / (b - a)
    right = Q(1) if x <= c else Q(0) if x > d else (d - x) / (d - c)
    return min(left, right)


Z_EXACT = [Q(z) for z in range(101)]
OUT_EXACT = [[exact_mf(s, p, z) for z in Z_EXACT] for s, p in
             (("trapmf", (0, 0, 20, 50)), ("trimf", (20, 50, 80)), ("trapmf", (50, 80, 100, 100)))]


def exact_firing(row, op="min"):
    mus = [[exact_mf(s, p, x) for s, p in mfs] for x, (_, mfs) in zip(row, FINAL_MF.sets)]
    out = []
    for c in CELLS:
        v = [mus[j][c[j]] for j in range(5)]
        out.append(min(v) if op == "min" else v[0] * v[1] * v[2] * v[3] * v[4])
    return out


_CENTROID = {}


def exact_centroid(firing, labels, op="min"):
    alpha = tuple(max((f for f, l in zip(firing, labels) if l == k), default=Q(0)) for k in range(3))
    if (alpha, op) not in _CENTROID:
        agg = [max(min(alpha[k], OUT_EXACT[k][i]) if op == "min" else alpha[k] * OUT_EXACT[k][i] for k in range(3))
               for i in range(101)]
        _CENTROID[alpha, op] = sum(z * a for z, a in zip(Z_EXACT, agg)) / sum(agg)
    return _CENTROID[alpha, op]


def dense_rank(values):
    order = {v: i for i, v in enumerate(sorted(set(values)))}
    return np.array([order[v] for v in values])


def section_mamdani():
    print("A) Mamdani inference (pipeline/mamdani.py)")
    single = [infer(np.eye(108)[:1], np.full(108, k))[0] for k in range(3)]
    exact = [float(exact_centroid([Q(1)] + [Q(0)] * 107, [k] * 108)) for k in range(3)]
    check("one fully firing rule: Low / Medium / High scores equal the exact centroids",
          np.allclose(single, exact, atol=1e-12), " / ".join(f"{v:.4f}" for v in single))
    rec, ex = synthetic_raw(1, 120)
    worst = {}
    for op in ("min", "prod"):
        t = generate_rules(rec.X, rec.y, 2.0, FINAL_MF)
        s = mamdani_score(rec.X, t.label, op)
        worst[op] = max(abs(v - float(exact_centroid(exact_firing(r, op), t.label, op))) for v, r in zip(s, ex))
    check("120 records: scores equal an independent exact rational implementation (min and product)",
          max(worst.values()) < 1e-11, f"max difference min {worst['min']:.1e}, product {worst['prod']:.1e}")
    from stage3_review_synthetic import mamdani_from_firing
    from stage3_review_synthetic import monotonicity as mono3
    ax = [np.linspace(25, 80, 12), [0., 1.], np.linspace(40, 130, 19), np.linspace(0, 6.5, 14), [0., 1.]]
    shape = tuple(map(len, ax))
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 5)
    ok, same = True, True
    for op in ("min", "prod"):
        W = firing_strengths(G, op)
        s = infer(W, t.label, op)
        ok &= bool(np.abs(s - mamdani_from_firing(W, t.label, product=op == "prod")).max() < 1e-11)
        d = monotonicity(s, shape)
        same &= np.allclose((d["share"], d["max_step"], d["max_drop"]), mono3(s, shape))
    check("grid scores and monotonicity measures equal the Stage 3 review script", ok and same)
    W0 = np.zeros((2, 108))
    W0[0, 0] = 1
    check("a record for which no rule fires stops the run (no silent mid-range value)",
          raises(lambda: infer(W0, np.zeros(108, int)), NoRuleFired))
    check("non-finite firing strengths and malformed labels are rejected",
          raises(lambda: infer(np.full((1, 108), np.nan), np.zeros(108, int)), ValueError)
          and raises(lambda: infer(W0[:1], np.zeros(107, int)), ValueError)
          and raises(lambda: infer(W0[:1], np.full(108, 3)), ValueError))
    check("category limits: 34.999 Low, 35 and 65 Medium, 65.001 High",
          category([34.999, 35, 65, 65.001]).tolist() == [0, 1, 1, 2])

    print("\n   Ties for the highest firing strength (approved rule: examine all tied rules)")
    row = np.array([[50., 1., 70., 1.0, 1.]])
    W = firing_strengths(row)
    tied = np.flatnonzero(strongest_rules(W)[0])
    print(f"   age 50, cp_asym 1, HR% 70, oldpeak 1.0, exang 1: {len(tied)} rules tied at firing strength {W.max():.2f}")
    res = {}
    for name, vals in (("all supported", [9.0] * len(tied)), ("one low-support", [9.0] * (len(tied) - 1) + [1.0]),
                       ("one empty", [0.0] + [9.0] * (len(tied) - 1))):
        S = np.full(108, 50.0)
        S[tied] = vals
        u = support_summary(W, S)
        res[name] = (int(u["n_tied"][0]), bool(u["low_support"][0]), bool(u["empty"][0]))
    S = np.zeros(108)
    S[tied] = 9.0
    res["untied empty cells ignored"] = support_summary(W, S)["low_support"][0]
    check("flagged if at least one tied rule is low-support, not flagged if all are supported",
          len(tied) == 8 and res["all supported"] == (8, False, False) and res["one low-support"] == (8, True, False)
          and res["one empty"] == (8, True, True) and not res["untied empty cells ignored"])
    S = np.random.default_rng(0).uniform(0, 8, 108)
    W = firing_strengths(G)
    slow = []
    for w in W[:400]:
        top = [r for r in range(108) if w[r] >= max(w) - 1e-9]
        slow.append(any(S[r] < 3 for r in top))
    check("support flag equals a record-by-record loop", support_summary(W[:400], S)["low_support"].tolist() == slow)


def section_logreg():
    print("\nB) Logistic regression (pipeline/logreg.py)")
    worst, res = 0.0, 0.0
    for seed in range(5):
        rec, _ = synthetic_raw(20 + seed, 194)
        f = fit_logistic(rec.X, rec.y)
        mu, sd = rec.X.mean(0), rec.X.std(0)
        D = np.c_[np.ones(194), (rec.X - mu) / sd]

        def nll(b):
            e = D @ b
            return np.sum(np.logaddexp(0, e) - rec.y * e)
        r = minimize(nll, np.zeros(6), jac=lambda b: D.T @ (1 / (1 + np.exp(-D @ b)) - rec.y), method="BFGS",
                     options={"gtol": 1e-9})
        worst = max(worst, np.abs(f.predict(rec.X) - 1 / (1 + np.exp(-D @ r.x))).max())
        res = max(res, f.residual)
    check("5 data sets: predictions equal direct likelihood maximisation; score equations solved",
          worst < 1e-6 and res < 1e-6, f"max difference {worst:.1e}, max residual {res:.1e}")
    x = np.arange(10.)[:, None]
    y = (x[:, 0] > 4).astype(int)
    y_quasi = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    x_quasi = np.array([0, 1, 2, 3, 4, 4, 5, 6, 7, 8.])[:, None]
    y_over = np.array([0, 0, 1, 0, 0, 1, 0, 1, 1, 1])
    check("complete and quasi-complete separation detected, overlapping data accepted",
          is_separated(x, y) and is_separated(x_quasi, y_quasi) and not is_separated(x, y_over))
    check("separated data, one-class data and a rank-deficient design stop the fit",
          raises(lambda: fit_logistic(x, y), SeparationError) and raises(lambda: fit_logistic(x, np.ones(10, int)), ValueError)
          and raises(lambda: fit_logistic(np.c_[x, 2 * x], y_over), ValueError))


def section_metrics():
    print("\nC) Metrics (pipeline/metrics.py)")
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(200):
        y = np.r_[0, 1, rng.binomial(1, 0.45, 59)]
        s = rng.integers(0, 8, 61) * 12.5
        pos, neg = s[y == 1], s[y == 0]
        worst = max(worst, abs(M.auc(y, s) - np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])))
    check("AUC equals the pair count with ties as one half (200 tied data sets)", worst < 1e-12, f"max difference {worst:.1e}")
    y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    cm = M.confusion(y, [1, 1, 0, 1, 0, 0, 0, 0])
    q = M.threshold_metrics(cm)
    check("hand example: TP 2, FP 1, TN 3, FN 2 and all five metrics", cm == {"tp": 2, "fp": 1, "tn": 3, "fn": 2}
          and np.allclose([q[k] for k in M.THRESHOLD_METRICS], [5 / 8, 1 / 2, 3 / 4, 2 / 3, 4 / 7]))
    q0 = M.threshold_metrics(M.confusion(y, np.zeros(8)))
    s = M.summarise([0.5, np.nan, 0.7])
    check("no positive prediction: precision undefined (not 0); the mean uses defined folds and counts the rest",
          np.isnan(q0["precision"]) and q0["f1"] == 0 and np.isclose(s["mean"], 0.6) and (s["n_defined"], s["n_undefined"]) == (2, 1))
    d = np.array([0.02, -0.01, 0.03, 0.01, 0.00])
    c = M.corrected_t(d, 0.25)
    by_hand = 0.01 / np.sqrt((1 / 5 + 1 / 4) * 0.00025)
    check("corrected t statistic equals the hand calculation; zero variance gives an undefined t",
          np.isclose(c["t"], by_hand) and c["df"] == 4 and np.isnan(M.corrected_t(np.full(5, .1), .25)["t"]), f"t = {c['t']:.4f}")
    check("rounding audit stops when near-equal scores stay different after rounding; float variants of 50 become one",
          raises(lambda: M.to_score("mamdani", [50.0, 50.0 + 2e-9]), M.RoundingAlert)
          and raises(lambda: M.to_score("mamdani", [0.0000000005 - 1e-13, 0.0000000005 + 1e-13]), M.RoundingAlert)
          and len(np.unique(M.to_score("mamdani", [49.999999999999986, 49.99999999999999, 50.0, 50.00000000000001]))) == 1)


def make_models(records, exact, plan):
    job = RuleGenerationJob(records.X, records.y, records.lines, FINAL_MF)
    run_consumer(plan, job)
    return [E.MamdaniModel({k: t.label for k, t in job.tables.items()}), StandIn(exact), E.LogisticModel()], job.tables


def run_inner(plan, records, models, folder):
    inner = {}
    for m in models:
        df = E.produce(plan, records, m, "inner")
        path = folder / f"inner_{m.name}.csv"
        E.write_once(path, E.scores_csv_bytes(df))
        inner[m.name] = E.read_scores(path, plan, m.name, "inner")
    return inner


def run_outer(plan, records, models, selection, folder):
    outer = {}
    for m in models:
        df = E.produce(plan, records, m, "outer", selection)
        path = folder / f"outer_{m.name}.csv"
        E.write_once(path, E.scores_csv_bytes(df))
        outer[m.name] = E.read_scores(path, plan, m.name, "outer", selection)
    return outer


def full_run(plan, seed, folder):
    records, exact = synthetic_raw(seed)
    models, _ = make_models(records, exact, plan)
    inner = run_inner(plan, records, models, folder)
    sha = E.lock_selection(folder / "selection.json", E.select(records, inner), inner)
    selection = E.read_selection(folder / "selection.json", sha)
    outer = run_outer(plan, records, models, selection, folder)
    return {"records": records, "exact": exact, "models": {m.name: m for m in models}, "inner": inner,
            "selection": selection, "sha": sha, "outer": outer, "result": E.evaluate(plan, records, selection, outer)}


def section_pipeline(plan, run, folder):
    print("\nD) Two-pass dry run on the saved fold plan (synthetic records; ANFIS column is a stand-in)")
    inner, outer, res = run["inner"], run["outer"], run["result"]
    sizes = {m: (len(inner[m]), len(outer[m])) for m in E.MODELS}
    check("score files complete: candidates x (10 x 5 x 4 x 303 / 5 + 303) inner rows and 3030 outer rows per model",
          sizes == {"mamdani": (2 * 12423, 3030), "anfis": (2 * 12423, 3030), "logreg": (12423, 3030)}, str(sizes))
    check("51 locked blocks (50 outer + final model); outer rows contain the selected candidate only",
          len(run["selection"]) == 51 and all((outer[m].groupby(["repeat", "outer_fold"])["candidate"].nunique() == 1).all()
                                              for m in E.MODELS))
    cm = res["confusion"]
    check("total confusion matrix sums to 3030 and the average to 303; total = 10 x average",
          all(sum(cm[m]["total"].values()) == 3030 and abs(sum(cm[m]["average"].values()) - 303) < 1e-9
              and all(abs(cm[m]["total"][c] - 10 * cm[m]["average"][c]) < 1e-9 for c in ("tp", "fp", "tn", "fn")) for m in E.MODELS))
    p = res["predictions"]
    check("every record is predicted once per repeat by every model",
          (p.groupby(["model", "repeat", "line"]).size() == 1).all() and len(p) == 3 * 3030)
    worst = 0.0
    for (m, r, k), g in p.groupby(["model", "repeat", "outer_fold"]):
        a = np.mean([(u > v) + 0.5 * (u == v) for u in g.loc[g.y == 1, "score"] for v in g.loc[g.y == 0, "score"]])
        f = res["folds"].query("model == @m and repeat == @r and outer_fold == @k").iloc[0]
        worst = max(worst, abs(a - f["auc"]), abs(np.mean(g["positive"] == g["y"]) - f["accuracy"]))
    check("fold AUC and accuracy recomputed independently from the stored predictions", worst < 1e-12)
    with tempfile.TemporaryDirectory() as d2:
        again = full_run(plan, SEEDS[0], Path(d2))
        same = all((Path(d2) / f.name).read_bytes() == f.read_bytes() for f in sorted(folder.iterdir()))
    check("second run: score files, selection file and metrics are byte-identical",
          same and again["sha"] == run["sha"] and again["result"]["folds"].equals(res["folds"]))


def section_files(plan, run, folder):
    print("\nE) Score-file checks and locking")
    good, sel = run["inner"]["anfis"], run["selection"]
    o = run["outer"]["anfis"]
    other = {"10": "50", "50": "10"}
    cases = {
        "missing row": good.iloc[1:], "duplicated row": pd.concat([good, good.iloc[:1]]),
        "NaN score": good.assign(score=good["score"].where(good.index != 5)),
        "Inf score": good.assign(score=good["score"].where(good.index != 5, np.inf)),
        "unknown candidate": good.assign(candidate=good["candidate"].where(good.index != 5, "20")),
        "record from another fold": good.assign(line=good["line"].where(good.index != 5, 303)),
        "wrong columns": good.rename(columns={"line": "record"})}
    bad = [n for n, df in cases.items() if not raises(lambda: E.check_scores(df, plan, "anfis", "inner"), E.ScoreFileError)]
    check(f"rejected: {', '.join(cases)}", not bad, f"accepted: {bad}" if bad else "")
    text = E.scores_csv_bytes(good).decode("ascii").splitlines()
    files = {}
    for n, v in (("intact", None), ("NaN", "NaN"), ("empty", ""), ("text", "abc")):
        lines = list(text)
        if v is not None:
            lines[6] = ",".join(lines[6].split(",")[:-1] + [v])
        (folder / "import_test.csv").write_text("\n".join(lines) + "\n")
        files[n] = raises(lambda: E.read_scores(folder / "import_test.csv", plan, "anfis", "inner"), E.ScoreFileError)
    (folder / "import_test.csv").unlink()
    check("file import: intact file accepted; a NaN, empty or text score in the file is rejected",
          files == {"intact": False, "NaN": True, "empty": True, "text": True})
    swapped = o.assign(candidate=[other[c] if (r, k) == (1, 1) else c for r, k, c in zip(o.repeat, o.outer_fold, o.candidate)])
    check("outer scores of a candidate that was not selected are rejected",
          raises(lambda: E.check_scores(swapped, plan, "anfis", "outer", sel), E.ScoreFileError))
    two = {m: run["outer"][m] for m in ("mamdani", "logreg")}
    check("no outer metric is computed while one model's outer scores are missing",
          raises(lambda: E.evaluate(plan, run["records"], sel, two), E.ScoreFileError))
    check("no selection is made while one model's inner scores are missing",
          raises(lambda: E.select(run["records"], {m: run["inner"][m] for m in ("mamdani", "logreg")}), E.ScoreFileError))
    path = folder / "selection.json"
    data = path.read_bytes()
    overwrite = raises(lambda: E.write_once(path, data + b" "), FileExistsError)
    path.write_bytes(data.replace(b'"candidate": "2"', b'"candidate": "0.5"', 1))
    tampered = raises(lambda: E.read_selection(path, run["sha"]), ValueError)
    path.write_bytes(data)
    check("locked selection file: overwriting refused, later change detected", overwrite and tampered)


def section_leakage(plan):
    print("\nF) Leakage (repeat 1 of the saved plan, 5 outer folds)")
    sub = FoldPlan(plan.df[plan.df["repeat"] == 1])
    records, exact = synthetic_raw(SEEDS[0])
    other, other_exact = synthetic_raw(999)

    def state(rec, ex):
        models, tables = make_models(rec, ex, sub)
        inner = {m.name: E.produce(sub, rec, m, "inner") for m in models}
        sel = E.select(rec, inner)
        E.produce(sub, rec, models[2], "outer", sel)
        out = {}
        for b in sub.blocks:
            g = {m: E.scores_csv_bytes(df[df["outer_fold"] == b[1]]) for m, df in inner.items()}
            fit = models[2].fits[b + (0,)]
            refit = (tables[b + (0, 0.5)].label.tobytes(), tables[b + (0, 2.0)].label.tobytes(), fit.intercept, fit.coef.tobytes())
            test = sub.blocks[b].query("set == 'test'")["line"].to_numpy()
            X, y = rec.take(test)
            leaky = youden_threshold(y, M.to_score("logreg", fit.predict(X)))[0]
            out[b] = (g, repr(sel[b]), refit, leaky)
        return out

    base = state(records, exact)
    clean = changed = caught = 0
    for b, g in sub.blocks.items():
        test = g.loc[g["set"] == "test", "line"].to_numpy() - 1
        X, y, ex = records.X.copy(), records.y.copy(), list(exact)
        X[test], y[test] = other.X[test], 1 - y[test]
        for i in test:
            ex[i] = other_exact[i]
        new = state(E.Records(X, y, records.lines, "synthetic"), ex)
        clean += new[b][:3] == base[b][:3]
        changed += sum(new[c][0] != base[c][0] and new[c][2] != base[c][2] for c in sub.blocks if c != b)
        caught += new[b][3] != base[b][3]
    check("changing the outer test records (inputs and labels) leaves that fold's inner scores, selection and refit unchanged",
          clean == 5, f"{clean}/5 folds")
    check("positive control: the same change alters every fold that trains on those records", changed == 20, f"{changed}/20")
    check("negative control: a deliberately leaky threshold (chosen on the outer test fold) is caught", caught == 5, f"{caught}/5")


def section_guard():
    print("\nG) Real-data block and input validation")
    rec, _ = synthetic_raw(1, 10)
    check("records with any source other than 'synthetic' are refused",
          all(raises(lambda: E.Records(rec.X, rec.y, rec.lines, s), E.RealDataBlocked) for s in ("cleveland", "hungarian", "")))
    ok = True
    for j, v in ((0, np.nan), (2, np.inf), (0, INPUT_LIMIT + 1), (1, 0.5), (4, 3.0)):
        X = rec.X.copy()
        X[0, j] = v
        ok &= raises(lambda: E.Records(X, rec.y, rec.lines, "synthetic"), ValueError)
    check("NaN, Inf, |x| > 1000 and non-binary codes are refused for all models at the same point", ok)
    src = Path(__file__).read_text() + "".join((ROOT / "pipeline" / f).read_text()
                                               for f in ("evaluate.py", "mamdani.py", "logreg.py", "metrics.py"))
    check("neither this script nor the new modules call the real-data loader",
          ("load_" + "cleveland") not in src and src.count("data/" + "raw") == 0 and CLEVELAND_FILE not in src)


def section_rounding(plan, runs):
    print("\nH) Rounding to 9 decimals (conditions of the approval)")
    print("   'real' ties and differences are decided in rational arithmetic, including the fit of the ANFIS stand-in")
    keys = ("sets", "auc_changed", "auc_wrong", "merged", "split", "raw_wrong", "blocks", "cand", "cand_wrong", "thr",
            "cls", "cls_wrong", "folds", "n")
    tot = {m: dict.fromkeys(keys, 0) | {"auc_max": 0.0, "kept": np.inf, "noise": 0.0} for m in E.MODELS}
    for run in runs:
        rec, exact, models = run["records"], run["exact"], run["models"]
        fire = [exact_firing(r) for r in exact]
        raw_sel = E.select(rec, run["inner"], decimals=None)

        def exact_of(model, f):
            keys_ = list(zip(f["repeat"], f["outer_fold"], f["inner_fold"]))
            cand, idx = f["candidate"].tolist(), f["line"].to_numpy() - 1
            if model == "mamdani":
                return lambda i: exact_centroid(fire[idx[i]], models[model].labels[keys_[i] + (float(cand[i]),)])
            if model == "anfis":
                return lambda i: models[model].exact_score(keys_[i], cand[i], idx[i])
            fits = models[model].fits
            return lambda i: Q(fits[keys_[i]].intercept) + sum(Q(float(v)) * x for v, x in zip(fits[keys_[i]].coef, exact[idx[i]]))

        def compare(model, f):
            t, y = tot[model], rec.y[f["line"].to_numpy() - 1]
            full, rnd = M.to_score(model, f["score"], None), M.to_score(model, f["score"])
            real, near = true_ranks(full, exact_of(model, f))
            o = np.argsort(full, kind="stable")
            same_real, same_rnd, same_full = (np.diff(v[o]) == 0 for v in (real, rnd, full))
            t["sets"] += 1
            t["merged"] += int((same_rnd & ~same_real).sum())
            t["split"] += int((~same_rnd & same_real).sum())
            t["raw_wrong"] += bool((same_full != same_real).any())
            gaps = np.diff(full[o])
            t["kept"] = min(t["kept"], float(gaps[~same_real].min()))
            t["noise"] = max(t["noise"], float(gaps[same_real].max(initial=0)))
            a0, a1, a2 = M.auc(y, full), M.auc(y, rnd), M.auc(y, real)
            t["auc_changed"] += abs(a0 - a1) > 1e-12
            t["auc_max"] = max(t["auc_max"], abs(a0 - a1))
            t["auc_wrong"] += abs(a1 - a2) > 1e-12
            return y, real

        for model in E.MODELS:
            t = tot[model]
            for (r, k), g in run["inner"][model].groupby(["repeat", "outer_fold"]):
                sel, rs = run["selection"][(r, k)][model], raw_sel[(r, k)][model]
                means, real_thr = {}, {}
                for c, h in g.groupby("candidate"):
                    means[c] = np.mean([M.auc(*compare(model, f)) for _, f in h.groupby("inner_fold")])
                    y, rank = compare(model, h)
                    pooled = M.to_score(model, h["score"])
                    real_thr[c] = pooled[rank == int(youden_threshold(y, rank)[0])].min()
                best = E.PREFERRED_CANDIDATE[model]
                best = E.select_candidate(means, best) if len(means) == 2 else best
                same = rs["candidate"] == sel["candidate"]
                t["blocks"] += 1
                t["cand"] += not same
                t["cand_wrong"] += best != sel["candidate"] or real_thr[best] != sel["threshold"]
                t["thr"] += same and rs["threshold"] != sel["threshold"] and abs(rs["threshold"] - sel["threshold"]) > 1e-9
                if (r, k) == E.FINAL_BLOCK:
                    continue
                f = run["outer"][model].query("repeat == @r and outer_fold == @k")
                compare(model, f)
                pos = M.to_score(model, f["score"]) >= sel["threshold"]
                if same:
                    d = int((pos != (M.to_score(model, f["score"], None) >= rs["threshold"])).sum())
                    t["cls"] += d
                    t["folds"] += d > 0
                t["n"] += len(f)
    print(f"   {len(runs)} synthetic data sets x 306 splits. Score sets = inner folds, pooled inner scores, outer test folds")
    print("\n   (a) AUC")
    print("   model    | score sets | changed by rounding | largest change | after rounding differs from the AUC of the real ranks")
    for m, t in tot.items():
        print(f"   {m:8s} | {t['sets']:10d} | {t['auc_changed']:19d} | {t['auc_max']:14.4f} | {t['auc_wrong']:d}")
    print("\n   (b) Ties")
    print("   model    | sets with a tie broken by float error | largest float gap inside a real tie | smallest gap between really different scores "
          "| different merged | equal left split")
    for m, t in tot.items():
        print(f"   {m:8s} | {t['raw_wrong']:37d} | {t['noise']:35.1e} | {t['kept']:45.1e} | {t['merged']:16d} | {t['split']:d}")
    print("\n   (c) Selection, threshold and classification: unrounded vs rounded scores")
    print("   model    | blocks | candidate changed | threshold changed (same candidate) | outer predictions changed | affected folds "
          "| rounded selection differs from the real ranks")
    for m, t in tot.items():
        print(f"   {m:8s} | {t['blocks']:6d} | {t['cand']:17d} | {t['thr']:34d} | {t['cls']:17d} / {t['n']:d} | {t['folds']:14d} | {t['cand_wrong']}")
    print()
    v = list(tot.values())
    check("(a) after rounding every AUC equals the AUC of the real ranks, for all models", all(t["auc_wrong"] == 0 for t in v))
    check("(b) no genuinely different scores merged, for all models", all(t["merged"] == 0 for t in v))
    check("(b) no equal scores left split in these data sets", all(t["split"] == 0 for t in v))
    check("(b) smallest gap between different scores is at least 100 rounding steps", min(t["kept"] for t in v) >= 1e-7,
          f"{min(t['kept'] for t in v):.1e} vs step 1e-9")
    check("(c) candidate and threshold from rounded scores equal those from the real ranks, for all models",
          all(t["cand_wrong"] == 0 for t in v))
    ok = True
    for run in runs:
        p = run["result"]["predictions"]
        ok &= bool((p["score"] == p["score"].round(M.SCORE_DECIMALS)).all()) and set(p["model"]) == set(E.MODELS) == set(M.SCALE)
        ok &= all(s[m]["threshold"] == round(s[m]["threshold"], M.SCORE_DECIMALS) for s in run["selection"].values() for m in E.MODELS)
    check("(d) the same rounding rule was applied to scores and thresholds of every model", ok)


def section_standin_noise(plan):
    print("\nI) Least-squares noise in a 32-constant Sugeno system (stand-in, 20 data sets, not a MATLAB result)")
    print("   When all training records of a binary block (or of its oldpeak = 0 part) share one class, the exact least-squares")
    print("   prediction is exactly 0 or 100 for every such record. The solver returns it with an error, which breaks the tie.")
    sets, near, cases, alerts, kept = 0, [], [], 0, np.inf
    for seed in range(11, 31):
        rec, exact = synthetic_raw(seed)
        model = StandIn(exact)
        for s in plan.splits():
            if not len(s.eval_lines):
                continue
            for c in POWER:
                raw = model.scores(s, c, rec)
                full = M.to_score("anfis", raw, None)
                rank, pairs = true_ranks(full, lambda i: model.exact_score(s.key, c, s.eval_lines[i] - 1))
                sets += 1
                near += pairs
                g = np.diff(np.sort(full))
                kept = min([kept] + [v for v in g if v >= NEAR] + [v for v, tie in pairs if not tie])
                rnd = np.round(full, M.SCORE_DECIMALS)
                o = np.argsort(full, kind="stable")
                if ((np.diff(rank[o]) == 0) & (np.diff(rnd[o]) != 0)).any():
                    y = rec.y[s.eval_lines - 1]
                    cases.append((seed, s.key, c, M.auc(y, full), M.auc(y, rnd), M.auc(y, np.round(full, 8)), M.auc(y, rank)))
                    alerts += raises(lambda: M.to_score("anfis", raw), M.RoundingAlert)
    ties = [v for v, tie in near if tie]
    print(f"   {sets} score sets: {len(ties)} real ties broken by solver error, largest gap {max(ties):.1e}; "
          f"smallest gap between different scores {kept:.1e}")
    for seed, key, c, a0, a9, a8, ar in cases:
        print(f"   FINDING: data set {seed}, split {key}, candidate {c}: 9 decimals do not restore the tie. "
              f"AUC unrounded {a0:.4f}, 9 decimals {a9:.4f}, 8 decimals {a8:.4f}, real ranks {ar:.4f}")
    check("every neighbouring pair closer than 1e-6 was a real tie (nothing different would be merged at 8 or 9 decimals)",
          all(tie for _, tie in near) and kept > 1e-7)
    check("where 9 decimals are not enough, the rounding audit stops the evaluation", len(cases) == alerts, f"{alerts}/{len(cases)}")


def print_dry_run(run):
    print("\nDry-run output (synthetic records; these numbers say nothing about the real data or about ANFIS)")
    s = run["result"]["summary"]
    for m in E.MODELS:
        g = s[s["model"] == m].set_index("metric")
        print(f"   {m:8s} " + "  ".join(f"{q} {g.loc[q, 'mean']:.3f}" for q in ("auc",) + M.THRESHOLD_METRICS)
              + f"  undefined precision folds: {int(g.loc['precision', 'n_undefined'])}")
    for r in run["result"]["differences"].itertuples():
        print(f"   AUC {r.a} - {r.b}: mean {r.mean_difference:+.3f}, corrected t {r.t:+.2f} (df {r.df})")


if __name__ == "__main__":
    print("Stage 5.1 evaluation infrastructure. Synthetic data only. No real record, no MATLAB.\n")
    plan, _ = load_plan(MANIFEST)
    section_mamdani()
    section_logreg()
    section_metrics()
    with tempfile.TemporaryDirectory() as tmp:
        runs = []
        for s in SEEDS:
            folder = Path(tmp) / str(s)
            folder.mkdir()
            runs.append(full_run(plan, s, folder))
        section_pipeline(plan, runs[0], Path(tmp) / str(SEEDS[0]))
        section_files(plan, runs[0], Path(tmp) / str(SEEDS[0]))
        section_leakage(plan)
        section_guard()
        section_rounding(plan, runs)
        section_standin_noise(plan)
        print_dry_run(runs[0])
    print(f"\nchecks passed: {sum(RESULTS)}/{len(RESULTS)}")
    sys.exit(0 if all(RESULTS) else 1)
