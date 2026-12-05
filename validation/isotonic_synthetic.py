import itertools
import sys

import numpy as np
from scipy.optimize import minimize, nnls
from sklearn.isotonic import IsotonicRegression

LEVELS = (3, 2, 3, 3, 2)
NAMES = ("age", "cp", "hr", "oldpeak", "exang")
DIRS = (1, 0, -1, 1, 1)
LOW, HIGH = 0.35, 0.65
TOL = 1e-8


def cells():
    return list(itertools.product(*[range(n) for n in LEVELS]))


def edges(cell_list, dirs=DIRS):
    idx = {c: i for i, c in enumerate(cell_list)}
    out = []
    for c in cell_list:
        for j, d in enumerate(dirs):
            if d == 0 or c[j] + 1 >= LEVELS[j]:
                continue
            nb = list(c)
            nb[j] += 1
            lo, hi = (idx[c], idx[tuple(nb)]) if d > 0 else (idx[tuple(nb)], idx[c])
            out.append((lo, hi))
    return out


def iso_nnls(p, v, E):
    n = len(p)
    if not E:
        return p.copy(), np.zeros(0)
    A = np.zeros((len(E), n))
    for k, (lo, hi) in enumerate(E):
        A[k, hi], A[k, lo] = 1.0, -1.0
    M = (A / np.sqrt(v)).T
    lam, _ = nnls(M, -np.sqrt(v) * p, maxiter=50 * len(E))
    return p + (A.T @ lam) / v, lam


def iso_slsqp(p, v, E):
    cons = [{"type": "ineq", "fun": (lambda q, a=a, b=b: q[b] - q[a])} for a, b in E]
    r = minimize(lambda q: np.sum(v * (q - p) ** 2), p.copy(),
                 jac=lambda q: 2 * v * (q - p), constraints=cons, method="SLSQP",
                 options={"ftol": 1e-15, "maxiter": 2000})
    return r.x


def kkt(p, v, E, q, lam):
    A = np.zeros((len(E), len(p)))
    for k, (lo, hi) in enumerate(E):
        A[k, hi], A[k, lo] = 1.0, -1.0
    g = A @ q
    return {"stationarity": np.abs(v * (q - p) - A.T @ lam).max(),
            "primal_violation": max(0.0, -g.min()),
            "dual_min": lam.min(),
            "complementarity": np.abs(lam * g).max()}


def labels(q):
    return np.where(q < LOW, 0, np.where(q > HIGH, 2, 1))


def check(name, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return ok


def toy_tests():
    print("1) Hand-solvable toy cases")
    res = []
    p, v = np.array([0.6, 0.3, 0.8]), np.array([2.0, 1.0, 1.0])
    q, _ = iso_nnls(p, v, [(0, 1), (1, 2)])
    sk = IsotonicRegression().fit_transform(np.arange(3), p, sample_weight=v)
    print(f"   chain p~={p}, v={v} -> q={q.round(6)}  (hand: [0.5 0.5 0.8], sklearn: {sk.round(6)})")
    res.append(check("chain equals hand solution and sklearn PAV",
                     np.allclose(q, [0.5, 0.5, 0.8], atol=TOL) and np.allclose(q, sk, atol=TOL)))
    p, v = np.array([0.5, 0.2, 0.6, 0.9]), np.ones(4)
    q, _ = iso_nnls(p, v, [(0, 1), (0, 2), (1, 3), (2, 3)])
    print(f"   2x2 grid p~={p} -> q={q.round(6)}  (hand: [0.35 0.35 0.6 0.9])")
    res.append(check("2x2 partial order equals hand solution", np.allclose(q, [0.35, 0.35, 0.6, 0.9], atol=TOL)))
    p, v = np.array([0.2, 0.45, 0.3]), np.array([10.0, 2.0, 10.0])
    q, _ = iso_nnls(p, v, [(0, 1), (1, 2)])
    print(f"   empty middle cell (p~=p0=0.45, v=m=2) -> q={q.round(6)}  (hand: [0.2 0.325 0.325])")
    res.append(check("empty cell is pulled to its supported neighbour", np.allclose(q, [0.2, 0.325, 0.325], atol=TOL)))
    return all(res)


def ruspini3(x, lo, mid, hi):
    left = np.clip((mid - x) / (mid - lo), 0, 1)
    right = np.clip((x - mid) / (hi - mid), 0, 1)
    return np.stack([left, 1 - left - right, right], axis=1)


def synthetic_dataset(rng, n=240):
    age = rng.uniform(30, 77, n)
    cp = rng.binomial(1, 0.5, n)
    hr = rng.uniform(55, 110, n)
    op = np.clip(rng.exponential(1.0, n), 0, 5)
    ex = rng.binomial(1, 0.3 + 0.3 * cp, n)
    eta = -1.0 + 0.04 * (age - 55) + 1.2 * cp - 0.04 * (hr - 85) + 0.6 * op + 0.8 * ex
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    mus = [ruspini3(age, 40, 55, 70), np.stack([1 - cp, cp], 1), ruspini3(hr, 65, 80, 95),
           ruspini3(op, 0.5, 1.5, 2.5), np.stack([1 - ex, ex], 1)]
    return mus, y


def rule_estimates(mus, y, m, cell_list):
    W = np.stack([np.min(np.stack([mus[j][:, c[j]] for j in range(5)], 1), 1) for c in cell_list], 1)
    S, Y = W.sum(0), (W * y[:, None]).sum(0)
    p0 = y.mean()
    return (Y + m * p0) / (S + m), S + m, S


def lattice_tests(seeds=range(20)):
    print("\n2) Full 108-cell lattice on synthetic data (placeholder MFs, NOT the final MFs)")
    C = cells()
    E = edges(C)
    print(f"   cells={len(C)}, adjacency constraints={len(E)} (expected 72+72+72+54=270)")
    cross_cp = sum(C[a][1] != C[b][1] for a, b in E)
    ok = [check("no constraint links cp=0 and cp=1 sub-lattices", cross_cp == 0 and len(E) == 270)]
    worst = {"kkt": 0.0, "perm": 0.0, "split": 0.0, "slsqp": 0.0, "near_thr": 0, "viol_raw": 0, "empty": 0,
             "label_viol": 0, "changed": 0}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        mus, y = synthetic_dataset(rng)
        for m in (2, 5):
            p, v, S = rule_estimates(mus, y, m, C)
            if seed == 0 and m == 2:
                p = p.copy()
                k = C.index((2, 1, 0, 2, 1))
                p[k] = 0.05
            q, lam = iso_nnls(p, v, E)
            K = kkt(p, v, E, q, lam)
            worst["kkt"] = max(worst["kkt"], K["stationarity"], K["primal_violation"], -min(0, K["dual_min"]),
                               K["complementarity"])
            perm = rng.permutation(len(C))
            Cp = [C[i] for i in perm]
            qp, _ = iso_nnls(p[perm], v[perm], edges(Cp))
            back = np.empty_like(qp)
            back[perm] = qp
            worst["perm"] = max(worst["perm"], np.abs(back - q).max())
            qs = np.empty_like(q)
            for val in (0, 1):
                ids = [i for i, c in enumerate(C) if c[1] == val]
                sub = [C[i] for i in ids]
                qs[ids], _ = iso_nnls(p[ids], v[ids], edges(sub))
            worst["split"] = max(worst["split"], np.abs(qs - q).max())
            if seed < 3:
                worst["slsqp"] = max(worst["slsqp"], np.abs(iso_slsqp(p, v, E) - q).max())
            L = labels(q)
            worst["label_viol"] += sum(L[a] > L[b] for a, b in E)
            worst["viol_raw"] += sum(p[a] > p[b] + TOL for a, b in E)
            worst["near_thr"] += int(np.sum(np.minimum(np.abs(q - LOW), np.abs(q - HIGH)) < 1e-6))
            worst["empty"] += int(np.sum(S < 1e-12))
            worst["changed"] += int(np.sum(np.abs(q - p) > 0.05))
            if seed == 0 and m == 2:
                print(f"   injected violation: cell (age=High,cp=asym,hr=Low,op=High,ex=1) p~ set to 0.05 "
                      f"-> p*={q[k]:.4f}")
                ok.append(check("injected violation corrected (p* >= all lower neighbours)",
                                all(q[a] <= q[k] + TOL for a, b in E if b == k)))
    n_runs = 2 * len(list(seeds))
    print(f"   runs: {n_runs} (20 synthetic datasets x m in {{2,5}}), n=240 each")
    print(f"   raw p~ order violations (before isotonic), total: {worst['viol_raw']}")
    print(f"   empty cells (S=0), total over runs: {worst['empty']};  cells moved >0.05 by isotonic: {worst['changed']}")
    print(f"   max KKT residual: {worst['kkt']:.2e}")
    print(f"   max |q - q(permuted cell order)|: {worst['perm']:.2e}")
    print(f"   max |q - q(cp sub-lattices solved separately)|: {worst['split']:.2e}")
    print(f"   max |q_NNLS - q_SLSQP| (independent solver, 6 runs): {worst['slsqp']:.2e}")
    print(f"   p* within 1e-6 of a label threshold: {worst['near_thr']}")
    ok.append(check("KKT optimality conditions hold (<1e-8) -> unique global optimum", worst["kkt"] < TOL))
    ok.append(check("solution invariant to cell ordering (<1e-8)", worst["perm"] < TOL))
    ok.append(check("joint solve == separate cp sub-lattice solves (<1e-8)", worst["split"] < TOL))
    ok.append(check("independent solver agrees (<1e-6)", worst["slsqp"] < 1e-6))
    ok.append(check("labels (unrounded p*) never violate the order", worst["label_viol"] == 0))
    return all(ok)


if __name__ == "__main__":
    a = toy_tests()
    b = lattice_tests()
    print(f"\nOVERALL: {'PASS' if a and b else 'FAIL'}")
    sys.exit(0 if a and b else 1)
