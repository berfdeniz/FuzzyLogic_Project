import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, nnls

from pipeline.data import INPUTS, validation_reasons
from pipeline.mf import fuzzify

LEVELS = (3, 2, 3, 3, 2)
DIRS = (1, 0, -1, 1, 1)
LOW, HIGH = 0.35, 0.65
M_CANDIDATES = (0.5, 2.0)
SUPPORT_MIN = 3.0
CHANGE_FLAG = 0.05
NEAR_THRESHOLD = 1e-6
KKT_TOL = 1e-8

CELLS = list(itertools.product(*[range(n) for n in LEVELS]))


def order_edges(cells=CELLS, dirs=DIRS):
    idx = {c: i for i, c in enumerate(cells)}
    out = []
    for c in cells:
        for j, d in enumerate(dirs):
            if d == 0 or c[j] + 1 >= LEVELS[j]:
                continue
            nb = list(c)
            nb[j] += 1
            lo, hi = (idx[c], idx[tuple(nb)]) if d > 0 else (idx[tuple(nb)], idx[c])
            out.append((lo, hi))
    return out


def constraint_matrix(edges, n):
    A = np.zeros((len(edges), n))
    for k, (lo, hi) in enumerate(edges):
        A[k, hi], A[k, lo] = 1.0, -1.0
    return A


EDGES = order_edges()
A_FULL = constraint_matrix(EDGES, len(CELLS))


def isotonic(p, v, A):
    lam, _ = nnls((A / np.sqrt(v)).T, -np.sqrt(v) * p, maxiter=50 * A.shape[0])
    return p + (A.T @ lam) / v, lam


def kkt_residual(p, v, A, q, lam):
    g = A @ q
    return float(max(np.abs(v * (q - p) - A.T @ lam).max(), max(0.0, -g.min()),
                     max(0.0, -lam.min()), np.abs(lam * g).max()))


def _upper_closure(w, edges):
    if not edges:
        return w > 0
    A_ub = np.zeros((len(edges), len(w)))
    for k, (lo, hi) in enumerate(edges):
        A_ub[k, lo], A_ub[k, hi] = 1.0, -1.0
    r = linprog(-w, A_ub=A_ub, b_ub=np.zeros(len(edges)), bounds=(0, 1), method="highs-ds")
    if r.status != 0:
        raise RuntimeError(f"closure LP failed: {r.message}")
    return r.x > 0.5


def isotonic_partition(p, v, edges):
    q = np.empty(len(p))
    stack = [np.arange(len(p))]
    while stack:
        B = stack.pop()
        mu = float(np.sum(v[B] * p[B]) / np.sum(v[B]))
        if len(B) > 1:
            loc = {int(g): i for i, g in enumerate(B)}
            local = [(loc[a], loc[b]) for a, b in edges if a in loc and b in loc]
            w = v[B] * (p[B] - mu)
            U = _upper_closure(w, local)
            if U.any() and not U.all() and w[U].sum() > 1e-12 * max(1.0, np.abs(w).sum()):
                stack.extend([B[~U], B[U]])
                continue
        q[B] = mu
    return q


def kkt_multipliers(p, v, A, q, tol=1e-12):
    active = np.abs(A @ q) <= tol
    r = linprog(np.zeros(A.shape[0]), A_eq=A.T, b_eq=v * (q - p),
                bounds=[(0, None) if a else (0, 0) for a in active], method="highs",
                options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    if r.status != 0:
        raise RuntimeError(f"no KKT multipliers found: {r.message}")
    return np.maximum(r.x, 0.0)


def solve_isotonic(p, v, edges, A):
    try:
        q, lam = isotonic(p, v, A)
        res = kkt_residual(p, v, A, q, lam)
        if res <= KKT_TOL:
            return q, res, "nnls"
    except RuntimeError:
        pass
    q = isotonic_partition(p, v, edges)
    res = kkt_residual(p, v, A, q, kkt_multipliers(p, v, A, q))
    if res > KKT_TOL:
        raise RuntimeError(f"isotonic solution failed the KKT check (residual {res:.2e})")
    return q, res, "partition"


def risk_labels(q):
    return np.where(q < LOW, 0, np.where(q > HIGH, 2, 1))


def firing_matrix(spec, X):
    mus = fuzzify(spec, X)
    return np.stack([np.min(np.stack([mus[j][:, c[j]] for j in range(len(LEVELS))], 1), 1) for c in CELLS], 1)


@dataclass(frozen=True, eq=False)
class RuleTable:
    m: float
    n_train: int
    p0: float
    S: np.ndarray
    Y: np.ndarray
    p_tilde: np.ndarray
    v: np.ndarray
    p_star: np.ndarray
    label: np.ndarray
    kkt: float
    solver: str

    @property
    def supported(self):
        return self.S >= SUPPORT_MIN

    @property
    def changed(self):
        return np.abs(self.p_tilde - self.p_star) > CHANGE_FLAG

    @property
    def near_threshold(self):
        return np.minimum(np.abs(self.p_star - LOW), np.abs(self.p_star - HIGH)) < NEAR_THRESHOLD


def check_spec(spec):
    names = tuple(name for name, _ in spec.sets)
    levels = tuple(len(mfs) for _, mfs in spec.sets)
    if names != INPUTS or levels != LEVELS:
        raise ValueError(f"MF spec must define {INPUTS} with {LEVELS} sets, got {names} {levels}")


def generate_rules(X_train, y_train, m, spec):
    X_train = np.asarray(X_train, float)
    y_train = np.asarray(y_train)
    if X_train.ndim != 2 or X_train.shape[1] != len(INPUTS) or len(X_train) != len(y_train) or len(y_train) == 0:
        raise ValueError("training data must be a non-empty (n, 5) array with n labels")
    bad = [(i, r) for i, r in enumerate(validation_reasons(X_train)) if r]
    if bad:
        raise ValueError(f"{len(bad)} invalid training records, first: row {bad[0][0]} {bad[0][1]}")
    if not np.isin(y_train, (0, 1)).all():
        raise ValueError("training labels must be 0/1")
    if not (np.isfinite(m) and m > 0):
        raise ValueError("m must be a positive finite number")
    check_spec(spec)
    W = firing_matrix(spec, X_train)
    y = y_train.astype(float)
    S = W.sum(0)
    Y = W.T @ y
    p0 = float(y.mean())
    v = S + m
    p_tilde = (Y + m * p0) / v
    q, res, solver = solve_isotonic(p_tilde, v, EDGES, A_FULL)
    return RuleTable(float(m), len(y), p0, S, Y, p_tilde, v, q, risk_labels(q), res, solver)
