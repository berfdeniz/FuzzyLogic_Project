"""Stage 3 final review: synthetic checks of methodological claims (no real data, no nested CV, no MATLAB).

A) p* is the solution of one explicit penalised least-squares problem
B) soft support S_r is not a patient count
C) does a monotone rule table give a monotone Mamdani output?
D) unclipped out-of-range inputs in Mamdani, ANFIS A (initial MFs) and logistic regression
E) ties in the Mamdani score
"""
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anfis108_stability_synthetic import design
from pipeline.data import RANGES
from pipeline.mf import FINAL_MF, fuzzify, trapmf, trimf
from pipeline.rules import A_FULL, CELLS, DIRS, EDGES, LEVELS, firing_matrix, generate_rules

Z = np.linspace(0, 100, 101)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def synthetic(seed, n):
    rng = np.random.default_rng(seed)
    X = np.c_[np.clip(rng.normal(54, 9, n), 29, 77).round(), rng.binomial(1, .48, n),
              np.clip(rng.normal(88, 12, n), 44, 115),
              np.where(rng.uniform(size=n) < .33, 0, np.clip(rng.exponential(1.3, n), 0, 6.2)).round(1),
              rng.binomial(1, .3, n)].astype(float)
    eta = -1.6 + 0.05 * (X[:, 0] - 54) + 1.3 * X[:, 1] - 0.04 * (X[:, 2] - 88) + 0.6 * X[:, 3] + 0.9 * X[:, 4]
    return X, rng.binomial(1, 1 / (1 + np.exp(-eta)))


def output_sets(z):
    return np.stack([trapmf(z, 0, 0, 20, 50), trimf(z, 20, 50, 80), trapmf(z, 50, 80, 100, 100)])


def mamdani_from_firing(W, labels, z=Z, product=False):
    out = output_sets(z)
    alpha = np.stack([W[:, labels == k].max(1) if np.any(labels == k) else np.zeros(len(W)) for k in range(3)], 1)
    agg = np.zeros((len(W), len(z)))
    for k in range(3):
        a = alpha[:, k:k + 1]
        agg = np.maximum(agg, a * out[k][None] if product else np.minimum(a, out[k][None]))
    return agg @ z / agg.sum(1)


def product_firing(X):
    mus = fuzzify(FINAL_MF, X)
    return np.stack([np.prod(np.stack([mus[j][:, c[j]] for j in range(5)], 1), 1) for c in CELLS], 1)


def review_a():
    print("A) p* = argmin sum_r S_r (q_r - Y_r/S_r)^2 + m sum_r (q_r - p0)^2 under the order constraints")
    worst_const, worst_sol = 0.0, 0.0
    rng = np.random.default_rng(1)
    for seed in range(5):
        X, y = synthetic(seed, 240)
        for m in (0.5, 2.0):
            t = generate_rules(X, y, m, FINAL_MF)
            raw = np.divide(t.Y, t.S, out=np.zeros_like(t.Y), where=t.S > 0)

            def two_term(q):
                return np.sum(t.S * (q - raw) ** 2) + m * np.sum((q - t.p0) ** 2)

            def one_term(q):
                return np.sum(t.v * (q - t.p_tilde) ** 2)
            d = [two_term(q) - one_term(q) for q in rng.uniform(size=(50, len(CELLS)))]
            worst_const = max(worst_const, np.ptp(d))
            if m == 2.0 and seed < 3:
                r = minimize(two_term, np.full(len(CELLS), t.p0),
                             jac=lambda q: 2 * t.S * (q - raw) + 2 * m * (q - t.p0), method="SLSQP",
                             constraints={"type": "ineq", "fun": lambda q: A_FULL @ q, "jac": lambda q: A_FULL},
                             options={"maxiter": 1000, "ftol": 1e-15})
                worst_sol = max(worst_sol, np.abs(r.x - t.p_star).max())
    check("the two objectives differ by a constant only", worst_const < 1e-9, f"max spread {worst_const:.1e}")
    check("direct minimisation of the two-term objective gives the same p*", worst_sol < 1e-6, f"max diff {worst_sol:.1e}")


def review_b():
    print("\nB) Sum of soft supports over the 108 cells relative to the number of records")
    ratio, share = [], []
    for seed in range(20):
        X, y = synthetic(seed, 240)
        W = firing_matrix(FINAL_MF, X)
        ratio.append(W.sum() / len(X))
        share.append(np.mean(W.sum(1) > 1 + 1e-12))
    print(f"   sum_r S_r / n: mean {np.mean(ratio):.3f}, range {min(ratio):.3f}-{max(ratio):.3f}; "
          f"records counted more than once in total weight: {100 * np.mean(share):.1f}%")
    check("sum of S_r exceeds n, so S_r and m are soft weights, not patient counts", min(ratio) > 1)


def monotonicity(scores, shape):
    """share of neighbouring grid pairs, largest step and largest cumulative drop against the risk direction"""
    s = scores.reshape(shape)
    bad = tot = 0
    step = drop = 0.0
    for j, d in enumerate(DIRS):
        if d:
            t = np.moveaxis(s if d > 0 else np.flip(s, j), j, 0)
            back = -np.diff(t, axis=0)
            bad += int((back > 1e-9).sum())
            tot += back.size
            step = max(step, float(back.max()))
            drop = max(drop, float((np.maximum.accumulate(t, 0) - t).max()))
    return bad / tot, step, drop


def review_c():
    print("\nC) Monotonicity of the Mamdani output (FINAL_MF, 20 synthetic training sets x m in {0.5, 2})")
    ax = [np.linspace(25, 80, 34), np.array([0., 1.]), np.linspace(40, 130, 37), np.linspace(0, 6.5, 27), np.array([0., 1.])]
    shape = tuple(map(len, ax))
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 5)
    W_min, W_prod = firing_matrix(FINAL_MF, G), product_firing(G)
    print(f"   grid {shape} = {len(G)} points; violation = score change > 1e-9 against the risk direction between neighbours")
    print("   m   | operators (AND, implication) | samples | tables with a violation | pairs violating (mean) | max step | max cumulative drop")
    table_bad, min_bad, jumps = 0, 0, {0.5: [], 2.0: []}
    for m in (0.5, 2.0):
        tables = [generate_rules(*synthetic(seed, 240), m, FINAL_MF) for seed in range(20)]
        for t in tables:
            table_bad += sum(t.label[lo] > t.label[hi] for lo, hi in EDGES)
            jumps[m].append(sum(t.label[hi] - t.label[lo] == 2 for lo, hi in EDGES))
        for ops, W, samples, n_tab in (("min, min (approved)", W_min, 101, 20), ("min, min (approved)", W_min, 1001, 3),
                                       ("product, product (reference)", W_prod, 101, 20)):
            z = np.linspace(0, 100, samples)
            r = np.array([monotonicity(mamdani_from_firing(W, t.label, z, ops.startswith("product")), shape)
                          for t in tables[:n_tab]])
            bad = int((r[:, 0] > 0).sum())
            min_bad += bad if samples == 101 and ops.startswith("min") else 0
            print(f"   {m:<3g} | {ops:28s} | {samples:7d} | {bad:2d}/{n_tab:<2d}                   | "
                  f"{100 * r[:, 0].mean():20.2f} % | {r[:, 1].max():8.2f} | {r[:, 2].max():8.2f}")
        print(f"         Low->High jumps between neighbouring rules (non-smooth rule base): mean {np.mean(jumps[m]):.1f}, max {max(jumps[m])}")
    check("rule tables are monotone (labels never violate the order)", table_bad == 0)
    print(f"   RESULT: a monotone rule table does NOT guarantee a monotone min-max-centroid output: {min_bad}/40 tables show violations"
          if min_bad else "   RESULT: no violation found on this grid")
    t = generate_rules(*synthetic(0, 240), 2.0, FINAL_MF)
    Q = np.array([[80 / 3, 0, 72.5, v, 0] for v in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)])
    W = firing_matrix(FINAL_MF, Q)
    print("   Traceable example (synthetic table seed 0, m=2): age 26.7, cp_asym 0, HR% 72.5, exang 0, only oldpeak changes")
    print("   oldpeak | score (101 samples) | score (100001 samples) | strongest firing Low / Medium / High")
    s1, s2 = mamdani_from_firing(W, t.label), mamdani_from_firing(W, t.label, np.linspace(0, 100, 100001))
    for q, a1, a2, w in zip(Q, s1, s2, W):
        print(f"   {q[3]:7.2f} | {a1:19.2f} | {a2:22.2f} | " + " / ".join(
            f"{w[t.label == k].max() if np.any(t.label == k) else 0:.2f}" for k in range(3)))


def review_d():
    print("\nD) Out-of-range inputs, not clipped, vs the same input clipped to the model range")
    X, y = synthetic(0, 303)
    t = generate_rules(X, y, 2.0, FINAL_MF)
    Wn, _ = design(X, (2, 2, 2))
    theta = np.linalg.lstsq(Wn, y.astype(float), rcond=None)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = LogisticRegression(C=np.inf, max_iter=5000, tol=1e-10).fit(X, y)
    models = {
        "Mamdani": lambda Q: mamdani_from_firing(firing_matrix(FINAL_MF, Q), t.label),
        "ANFIS A": lambda Q: 100 * (design(Q, (2, 2, 2))[0] @ theta),
        "LR": lambda Q: 100 * lr.predict_proba(Q)[:, 1],
    }
    base = synthetic(99, 400)[0]
    lo = np.array([RANGES["age"][0], 0, RANGES["hr_pct"][0], RANGES["oldpeak"][0], 0])
    hi = np.array([RANGES["age"][1], 1, RANGES["hr_pct"][1], RANGES["oldpeak"][1], 1])
    print("   max |output(unclipped) - output(clipped)| over 400 synthetic records with one input replaced (0-100 scale)")
    print("   input     value | " + " | ".join(f"{k:>8s}" for k in models))
    mam = 0.0
    for name, j, vals in (("age", 0, (20, 24, 81, 85, 95)), ("hr_pct", 2, (30, 38, 132, 145)), ("oldpeak", 3, (6.6, 7, 9))):
        for v in vals:
            Q = base.copy()
            Q[:, j] = v
            row = [np.abs(f(Q) - f(np.clip(Q, lo, hi))).max() for f in models.values()]
            mam = max(mam, row[0])
            print(f"   {name:8s} {v:6g} | " + " | ".join(f"{r:8.3f}" for r in row))
    check("Mamdani: unclipped output equals clipped output exactly", mam == 0.0)
    hung = {"age": (28.0, 66.0), "hr_pct": (47.8, 104.4), "oldpeak": (0.0, 5.0)}
    check("published Hungarian min/max (hungarian_compat_output.txt, inputs only) lie inside the model ranges",
          all(RANGES[k][0] <= a and b <= RANGES[k][1] for k, (a, b) in hung.items()))


def review_e():
    print("\nE) Ties in the Mamdani score (synthetic test sets, n=61 like an outer test fold)")
    for m in (0.5, 2.0):
        distinct, tied = [], []
        for seed in range(20):
            X, y = synthetic(seed, 242)
            Xt, _ = synthetic(500 + seed, 61)
            s = mamdani_from_firing(firing_matrix(FINAL_MF, Xt), generate_rules(X, y, m, FINAL_MF).label).round(9)
            _, c = np.unique(s, return_counts=True)
            distinct.append(len(c))
            tied.append(c[c > 1].sum() / len(s))
        print(f"   m={m:g}: distinct scores among 61 records: mean {np.mean(distinct):.1f}; "
              f"records sharing their score with another record: {100 * np.mean(tied):.0f}%")


if __name__ == "__main__":
    print("Stage 3 final review. Synthetic data only, FINAL_MF, no nested CV, no MATLAB.\n")
    assert LEVELS == (3, 2, 3, 3, 2) and len(EDGES) == 270
    review_a()
    review_b()
    review_c()
    review_d()
    review_e()
    print(f"\nchecks passed: {sum(RESULTS)}/{len(RESULTS)}")
    sys.exit(0 if all(RESULTS) else 1)
