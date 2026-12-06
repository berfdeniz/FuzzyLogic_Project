import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.data import INPUTS, RANGES, validation_reasons
from pipeline.mf import CANDIDATE_V2, FAR, MFSpec, fuzzify, trapmf, trimf
from pipeline.nested import RuleGenerationJob
from pipeline.rules import CELLS, DIRS, KKT_TOL, LEVELS, check_spec, firing_matrix, generate_rules

RESULTS = []
TOL = 1e-12


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


EXPECTED = {
    "age": (("trapmf", (-FAR, -FAR, 45, 55)), ("trapmf", (45, 55, 65, 75)), ("trapmf", (65, 75, FAR, FAR))),
    "cp_asym": (("trapmf", (-1, -0.5, 0.4, 0.6)), ("trapmf", (0.4, 0.6, 1.5, 2))),
    "hr_pct": (("trapmf", (-FAR, -FAR, 65, 75)), ("trapmf", (65, 75, 80, 90)), ("trapmf", (80, 90, FAR, FAR))),
    "oldpeak": (("trapmf", (-FAR, -FAR, 0.5, 1.5)), ("trimf", (0.5, 1.5, 2.5)), ("trapmf", (1.5, 2.5, FAR, FAR))),
    "exang": (("trapmf", (-1, -0.5, 0.4, 0.6)), ("trapmf", (0.4, 0.6, 1.5, 2))),
}
NAMES = {
    "age": ("Genc", "Orta", "Ileri"),
    "cp_asym": ("Semptomatik", "Asemptomatik"),
    "hr_pct": ("Dusuk", "Azalmis", "Yeterli"),
    "oldpeak": ("Normal", "Sinirda", "Belirgin"),
    "exang": ("Yok", "Var"),
}
CONT = {"age": (50.0, 70.0, 5.0), "hr_pct": (70.0, 85.0, 5.0), "oldpeak": (1.0, 2.0, 0.5)}
CORES = {"age": ((-FAR, 45.0), (55.0, 65.0), (75.0, FAR)),
         "hr_pct": ((-FAR, 65.0), (75.0, 80.0), (90.0, FAR)),
         "oldpeak": ((-FAR, 0.5), (1.5, 1.5), (2.5, FAR))}
RISK_UP = {"age": 2, "hr_pct": 0, "oldpeak": 2}


def mus_1d(var, x):
    j = INPUTS.index(var)
    X = np.zeros((len(x), 5))
    X[:, 1] = X[:, 4] = 0
    X[:, j] = x
    return fuzzify(CANDIDATE_V2, X)[j]


def grid(var, ext=0.5):
    lo, hi = RANGES[var]
    w = hi - lo
    pts = [np.linspace(lo - ext * w, hi + ext * w, 20001), [lo, hi]]
    for _, p in EXPECTED[var]:
        pts.append([q for q in p if abs(q) < FAR])
    base = np.unique(np.concatenate([np.ravel(np.asarray(a, float)) for a in pts]))
    return np.unique(np.concatenate([base, np.nextafter(base, -np.inf), np.nextafter(base, np.inf)]))


def mamdani(spec, X, labels):
    Z = np.linspace(0, 100, 101)
    out = np.stack([trapmf(Z, 0, 0, 20, 50), trimf(Z, 20, 50, 80), trapmf(Z, 50, 80, 100, 100)])
    W = firing_matrix(spec, X)
    agg = np.zeros((len(X), len(Z)))
    for r, lab in enumerate(labels):
        agg = np.maximum(agg, np.minimum(W[:, r:r + 1], out[lab][None, :]))
    s = agg.sum(1)
    return np.where(s > 0, (agg * Z).sum(1) / np.where(s > 0, s, 1), np.nan), W


def synthetic(n, seed):
    rng = np.random.default_rng(seed)
    age = rng.uniform(29, 77, n)
    cp = rng.integers(0, 2, n).astype(float)
    hr = rng.uniform(55, 115, n)
    op = np.round(rng.exponential(1.0, n), 1)
    ex = rng.integers(0, 2, n).astype(float)
    eta = -1.5 + 0.04 * (age - 55) + 1.2 * cp - 0.03 * (hr - 85) + 0.6 * op + 0.8 * ex
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(int)
    return np.column_stack([age, cp, hr, op, ex]), y


def main():
    print("Stage 4b synthetic validation of candidate v2 membership functions (NOT FINAL).")
    print("No real data is read. No MATLAB. Rules are generated on synthetic data only.\n")

    print("A) Parameter table (MATLAB type and parameters; -/+1000 = open shoulder)")
    for var, mfs in CANDIDATE_V2.sets:
        for name, (shape, p) in zip(NAMES[var], mfs):
            print(f"  {var:8s} {name:13s} {shape:7s} [{' '.join(f'{q:g}' for q in p)}]")
    check("candidate equals the reported table", dict(CANDIDATE_V2.sets) == EXPECTED)
    check("parameters ordered a <= b <= c <= d in every set",
          all(all(np.diff(p) >= 0) for _, mfs in CANDIDATE_V2.sets for _, p in mfs))
    check("candidate is marked NOT final", CANDIDATE_V2.is_final is False)
    try:
        check_spec(CANDIDATE_V2)
        ok = True
    except ValueError:
        ok = False
    check("check_spec accepts the candidate (5 inputs, levels 3-2-3-3-2)", ok)
    try:
        RuleGenerationJob(np.zeros((1, 5)), np.zeros(1), np.array([1]), CANDIDATE_V2)
        blocked = False
    except RuntimeError:
        blocked = True
    check("real-data rule generation job still refuses the non-final candidate", blocked)

    print("\nB) Continuous inputs: coverage, overlap, crossovers, cores, boundaries")
    for var, (c1, c2, h) in CONT.items():
        x = grid(var)
        mu = mus_1d(var, x)
        nz = mu > 0
        idx = [np.flatnonzero(r) for r in nz]
        check(f"{var}: memberships in [0,1]", (mu >= 0).all() and (mu <= 1).all())
        check(f"{var}: sum of memberships = 1 (Ruspini)", np.abs(mu.sum(1) - 1).max() <= TOL,
              f"max dev {np.abs(mu.sum(1) - 1).max():.1e}, {len(x)} points")
        check(f"{var}: max membership >= 0.5 everywhere", mu.max(1).min() >= 0.5 - TOL)
        check(f"{var}: at most 2 sets overlap, and only adjacent ones",
              all(len(i) <= 2 and (len(i) < 2 or i[1] - i[0] == 1) for i in idx))
        m1, m2 = mus_1d(var, np.array([c1, c2]))
        check(f"{var}: crossovers {c1:g} and {c2:g} give 0.5 / 0.5",
              np.allclose(m1, [0.5, 0.5, 0]) and np.allclose(m2, [0, 0.5, 0.5]))
        crisp = np.where(x < c1, 0, np.where(x < c2, 1, 2))
        away = (x != c1) & (x != c2)
        check(f"{var}: argmax set = crisp category (<{c1:g} / {c1:g}-{c2:g} / >{c2:g})",
              (mu.argmax(1)[away] == crisp[away]).all())
        full = np.stack([(x >= a) & (x <= b) for a, b in CORES[var]], 1)
        check(f"{var}: membership 1 exactly on the cores {CORES[var]}", ((mu == 1) == full).all())
        ov = (x > c1 - h) & (x < c1 + h) | (x > c2 - h) & (x < c2 + h)
        check(f"{var}: two sets overlap exactly on (c-h, c+h), h = {h:g}", ((nz.sum(1) == 2) == ov).all())
        order = np.argsort(x)
        down = np.diff(mu[order, 0]) <= TOL
        up = np.diff(mu[order, 2]) >= -TOL
        hi_set = NAMES[var][RISK_UP[var]]
        check(f"{var}: lower set non-increasing and upper set non-decreasing in x (higher-risk set: {hi_set})",
              up.all() and down.all())
        lo, hi = RANGES[var]
        mlo, mhi = mus_1d(var, np.array([lo, hi]))
        check(f"{var}: at domain bounds {lo:g} / {hi:g} the outer set is 1",
              np.array_equal(mlo, np.eye(3)[0]) and np.array_equal(mhi, np.eye(3)[2]))
        out = (x < lo) | (x > hi)
        ref = np.where(x[out, None] < lo, mlo, mhi)
        check(f"{var}: out-of-range finite values = membership at nearest bound", np.array_equal(mu[out], ref),
              f"{out.sum()} points")
        far = mus_1d(var, np.array([-FAR, FAR, -FAR - 1, FAR + 1, -1e6, 1e6]))
        print(f"  INFO {var}: membership sum at -1000 / +1000 = {far[0].sum():g} / {far[1].sum():g}; "
              f"at -1001 / +1001 / -1e6 / +1e6 = {' / '.join(f'{v:g}' for v in far[2:].sum(1))}")

    print("\nC) Binary inputs (cp_asym, exang): crisp trapmf")
    for var in ("cp_asym", "exang"):
        m = mus_1d(var, np.array([0.0, 1.0]))
        check(f"{var}: value 0 -> ({NAMES[var][0]} 1, {NAMES[var][1]} 0), value 1 -> (0, 1), exactly",
              np.array_equal(m, np.eye(2)))
        tri = np.stack([trimf(np.array([0.0, 1.0]), -1, 0, 1), trimf(np.array([0.0, 1.0]), 0, 1, 2)], 1)
        check(f"{var}: identical to the trimf [-1 0 1]/[0 1 2] form used so far at 0 and 1", np.array_equal(m, tri))
    probe = np.array([0.4, 0.45, 0.5, 0.55, 0.6])
    print("  INFO why invalid values must be rejected: trapmf at "
          + ", ".join(f"{p:g} -> ({a:g}, {b:g})" for p, (a, b) in zip(probe, mus_1d("cp_asym", probe))))
    bad = [0.5, 0.4, 0.6, 1e-9, 1 - 1e-12, 1 + 1e-12, -1.0, 2.0, 3.0, 4.0, np.nan, np.inf, -np.inf]
    for j in (1, 4):
        X = np.tile([55.0, 0.0, 85.0, 1.0, 0.0], (len(bad), 1))
        X[:, j] = bad
        reasons = validation_reasons(X)
        check(f"{INPUTS[j]}: {len(bad)} invalid values rejected with a reason (0.5, 0.4, 0.6, 1e-9, 1+-1e-12, -1, 2, 3, 4, NaN, +-Inf)",
              all(any(INPUTS[j] in r for r in rs) for rs in reasons))
    Xok = np.array([[a, c, h, o, e] for a in (25, 80, 20, 200) for c in (0, 1) for h in (40, 130) for o in (0, 6.5, 9) for e in (0, 1)], float)
    check("valid binary 0/1 with in- and out-of-range finite continuous values are accepted",
          not any(validation_reasons(Xok)))
    Xc = np.tile([55.0, 0.0, 85.0, 1.0, 0.0], (3, 1))
    Xc[0, 0], Xc[1, 2], Xc[2, 3] = np.nan, np.inf, -np.inf
    check("non-finite continuous values are rejected", all(validation_reasons(Xc)))

    print("\nD) Whole system on a full-factorial grid")
    g = {v: np.linspace(RANGES[v][0] - 0.5 * np.ptp(RANGES[v]), RANGES[v][1] + 0.5 * np.ptp(RANGES[v]), 29)
         for v in CONT}
    for v, (c1, c2, h) in CONT.items():
        g[v] = np.unique(np.concatenate([g[v], [c1 - h, c1, c1 + h, c2 - h, c2, c2 + h]]))
    mesh = np.meshgrid(g["age"], [0.0, 1.0], g["hr_pct"], g["oldpeak"], [0.0, 1.0], indexing="ij")
    X = np.column_stack([a.ravel() for a in mesh])
    W = firing_matrix(CANDIDATE_V2, X)
    check("strongest rule firing >= 0.5 at every grid point", W.max(1).min() >= 0.5 - TOL, f"{len(X)} points")
    check("at most 8 rules fire at any point (2 x 1 x 2 x 2 x 1)", (W > 0).sum(1).max() <= 8)
    check("points where no rule fires: 0", int((W.max(1) == 0).sum()) == 0)

    print("\nE) Rule generation and Mamdani output on synthetic data")
    Xs, ys = synthetic(600, 20261206)
    trimf_bin = MFSpec("trimf-binary variant", False, tuple(
        (v, (("trimf", (-1, 0, 1)), ("trimf", (0, 1, 2))) if v in ("cp_asym", "exang") else mfs)
        for v, mfs in CANDIDATE_V2.sets))
    for m in (0.5, 2.0):
        t = generate_rules(Xs, ys, m, CANDIDATE_V2)
        u = generate_rules(Xs, ys, m, trimf_bin)
        check(f"m={m:g}: KKT residual <= {KKT_TOL:g}", t.kkt <= KKT_TOL, f"{t.kkt:.1e}, solver {t.solver}")
        check(f"m={m:g}: trapmf and trimf binary forms give identical rule tables",
              np.array_equal(t.S, u.S) and np.array_equal(t.Y, u.Y) and np.array_equal(t.p_star, u.p_star))
        P = t.p_star.reshape(LEVELS)
        mono = True
        for j, d in enumerate(DIRS):
            if d:
                diff = np.diff(P, axis=j) * d
                mono &= bool((diff >= -1e-9).all())
        check(f"m={m:g}: rule table monotone in age(+), HR%(-), oldpeak(+), exang(+)", mono)
        if m == 2.0:
            labels = t.label
            print(f"  INFO m=2 label counts (Low/Medium/High): {np.bincount(labels, minlength=3).tolist()}")
    y_out, Wg = mamdani(CANDIDATE_V2, X, labels)
    check("Mamdani output finite at every grid point", np.isfinite(y_out).all())
    check("Mamdani output inside [0, 100]", (y_out >= 0).all() and (y_out <= 100).all(),
          f"range {np.nanmin(y_out):.2f}-{np.nanmax(y_out):.2f}")
    Xb = X.copy()
    for v in CONT:
        j = INPUTS.index(v)
        Xb[:, j] = np.clip(Xb[:, j], *RANGES[v])
    yb, _ = mamdani(CANDIDATE_V2, Xb, labels)
    check("out-of-range points give the same output as the clipped point", np.abs(y_out - yb).max() == 0,
          f"max diff {np.abs(y_out - yb).max():.1e}")

    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
