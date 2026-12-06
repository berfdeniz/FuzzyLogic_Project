import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isotonic_synthetic import cells, edges, labels
from mf_coverage_synthetic import fuzzify, mamdani, placeholder_mamdani_mfs
from pipeline.rules import A_FULL, EDGES, solve_isotonic


def gen(rng, n):
    X = np.c_[np.clip(rng.normal(54, 9, n), 29, 77), rng.binomial(1, .48, n), np.clip(rng.normal(88, 12, n), 44, 115),
              np.where(rng.uniform(size=n) < .33, 0, np.clip(rng.exponential(1.3, n), 0, 6.2)), rng.binomial(1, .3, n)]
    eta = -1.6 + 0.05 * (X[:, 0] - 54) + 1.3 * X[:, 1] - 0.04 * (X[:, 2] - 88) + 0.6 * X[:, 3] + 0.9 * X[:, 4]
    return X.astype(float), rng.binomial(1, 1 / (1 + np.exp(-eta))), eta


if __name__ == "__main__":
    C = cells()
    assert edges(C) == EDGES
    spec = placeholder_mamdani_mfs(True)
    print("Synthetic only, placeholder MFs. n_train=240, test n=2000, 20 replicates per setting.")
    print("Mamdani output depends only on the 3 rule labels; p* is not used at inference.")
    print("Isotonic solutions are KKT-certified (nnls, exact partition fallback when nnls fails the certificate).\n")
    print(" m  | mean support S_r | labels Low/Med/High (mean) | Mamdani AUC | p* AUC (cell-level, reference) | oracle AUC")
    fallbacks, worst = 0, 0.0
    for m in (0.5, 2, 5):
        res = []
        for r in range(20):
            rng = np.random.default_rng(r)
            X, y, _ = gen(rng, 240)
            Xt, yt, et = gen(rng, 2000)
            mus = fuzzify(spec, X)
            W = np.stack([np.min(np.stack([mus[j][:, c[j]] for j in range(5)], 1), 1) for c in C], 1)
            S, Y = W.sum(0), (W * y[:, None]).sum(0)
            q, kkt, solver = solve_isotonic((Y + m * y.mean()) / (S + m), S + m, EDGES, A_FULL)
            fallbacks += solver != "nnls"
            worst = max(worst, kkt)
            L = labels(q)
            yhat, _, _ = mamdani(spec, Xt, L, C)
            mt = fuzzify(spec, Xt)
            Wt = np.stack([np.min(np.stack([mt[j][:, c[j]] for j in range(5)], 1), 1) for c in C], 1)
            pq = (Wt * q).sum(1) / Wt.sum(1)
            res.append((S.mean(), *np.bincount(L, minlength=3), roc_auc_score(yt, yhat), roc_auc_score(yt, pq),
                        roc_auc_score(yt, et)))
        a = np.array(res).mean(0)
        print(f" {m:<3} | {a[0]:16.2f} | {a[1]:6.1f} / {a[2]:5.1f} / {a[3]:5.1f}       | {a[4]:11.3f} | {a[5]:30.3f} | {a[6]:.3f}")
    print(f"\nisotonic solves: 60; max KKT residual {worst:.1e}; solved by the exact fallback: {fallbacks}")
