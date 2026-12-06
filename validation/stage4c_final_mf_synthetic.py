import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import folds as F
from pipeline.data import INPUT_LIMIT, INPUTS, RANGES, validation_reasons
from pipeline.mf import CANDIDATE_V2, FAR, FINAL_MF, PLACEHOLDER, fuzzify, trapmf, trimf
from pipeline.nested import RuleGenerationJob, run_consumer
from pipeline.rules import CELLS, DIRS, KKT_TOL, LEVELS, check_spec, firing_matrix, generate_rules

RESULTS = []
TOL = 1e-12
LIM = INPUT_LIMIT


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def raises(f, exc):
    try:
        f()
    except exc:
        return True
    return False


EXPECTED = {
    "age": (("trapmf", (-FAR, -FAR, 45, 55)), ("trapmf", (45, 55, 65, 75)), ("trapmf", (65, 75, FAR, FAR))),
    "cp_asym": (("trapmf", (-1, -0.5, 0.4, 0.6)), ("trapmf", (0.4, 0.6, 1.5, 2))),
    "hr_pct": (("trapmf", (-FAR, -FAR, 65, 75)), ("trapmf", (65, 75, 80, 90)), ("trapmf", (80, 90, FAR, FAR))),
    "oldpeak": (("trapmf", (-FAR, -FAR, 0.5, 1.5)), ("trimf", (0.5, 1.5, 2.5)), ("trapmf", (1.5, 2.5, FAR, FAR))),
    "exang": (("trapmf", (-1, -0.5, 0.4, 0.6)), ("trapmf", (0.4, 0.6, 1.5, 2))),
}
ANFIS_BINARY_STAGE3 = (("trapmf", (-1, -0.5, 0.4, 0.6)), ("trapmf", (0.4, 0.6, 1.5, 2)))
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
CORE_POINT = {"age": (25.0, 60.0, 80.0), "hr_pct": (40.0, 77.5, 130.0), "oldpeak": (0.0, 1.5, 6.5)}


def mus_1d(var, x):
    j = INPUTS.index(var)
    X = np.zeros((len(x), 5))
    X[:, j] = x
    return fuzzify(FINAL_MF, X)[j]


def edge_values():
    inside = [-LIM, LIM, np.nextafter(-LIM, 0), np.nextafter(LIM, 0), -999.5, 999.5]
    outside = [np.nextafter(-LIM, -np.inf), np.nextafter(LIM, np.inf), -1000.5, 1000.5, -1e6, 1e6, 1e300]
    return np.array(inside), np.array(outside)


def grid(var, ext=0.5):
    lo, hi = RANGES[var]
    w = hi - lo
    pts = [np.linspace(lo - ext * w, hi + ext * w, 20001), [lo, hi], edge_values()[0],
           np.linspace(-LIM, LIM, 4001)]
    for _, p in EXPECTED[var]:
        pts.append([q for q in p if abs(q) < FAR])
    base = np.unique(np.concatenate([np.ravel(np.asarray(a, float)) for a in pts]))
    base = np.unique(np.concatenate([base, np.nextafter(base, -np.inf), np.nextafter(base, np.inf)]))
    return base[np.abs(base) <= LIM]


def mamdani(spec, X, labels):
    Z = np.linspace(0, 100, 101)
    out = np.stack([trapmf(Z, 0, 0, 20, 50), trimf(Z, 20, 50, 80), trapmf(Z, 50, 80, 100, 100)])
    W = firing_matrix(spec, X)
    agg = np.zeros((len(X), len(Z)))
    for r, lab in enumerate(labels):
        agg = np.maximum(agg, np.minimum(W[:, r:r + 1], out[lab][None, :]))
    s = agg.sum(1)
    return np.where(s > 0, (agg * Z).sum(1) / np.where(s > 0, s, 1), np.nan)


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


class Recorder:
    def __init__(self, name):
        self.name = name
        self.lines = set()

    def __call__(self, split):
        self.lines.update(split.train_lines.tolist())
        self.lines.update(split.eval_lines.tolist())


def main():
    print("Stage 4c synthetic validation of the FINAL membership functions and the updated input validation.")
    print("No real data is read. No MATLAB. Rules are generated on synthetic data only.\n")

    print("A) Final definition")
    for var, mfs in FINAL_MF.sets:
        for name, (shape, p) in zip(NAMES[var], mfs):
            print(f"  {var:8s} {name:13s} {shape:7s} [{' '.join(f'{q:g}' for q in p)}]")
    check("FINAL_MF is marked final", FINAL_MF.is_final is True)
    check("FINAL_MF equals the approved table (report 0.1)", dict(FINAL_MF.sets) == EXPECTED)
    check("FINAL_MF sets are identical to the validated candidate v2", FINAL_MF.sets == CANDIDATE_V2.sets)
    check("Mamdani binary MFs = Stage 3 ANFIS binary trapmf (cp_asym and exang)",
          dict(FINAL_MF.sets)["cp_asym"] == ANFIS_BINARY_STAGE3 == dict(FINAL_MF.sets)["exang"])
    check("parameters ordered a <= b <= c <= d", all(all(np.diff(p) >= 0) for _, mfs in FINAL_MF.sets for _, p in mfs))
    check("check_spec accepts FINAL_MF", not raises(lambda: check_spec(FINAL_MF), ValueError))
    check("input acceptance limit equals the open-shoulder end (1000)", LIM == FAR == 1000.0)
    Xs, ys = synthetic(60, 1)
    check("rule generation job accepts FINAL_MF",
          not raises(lambda: RuleGenerationJob(Xs, ys, np.arange(1, 61), FINAL_MF), RuntimeError))
    check("placeholder and candidate specs are still refused",
          raises(lambda: RuleGenerationJob(Xs, ys, np.arange(1, 61), PLACEHOLDER), RuntimeError)
          and raises(lambda: RuleGenerationJob(Xs, ys, np.arange(1, 61), CANDIDATE_V2), RuntimeError))

    print("\nB) Continuous inputs on [-1000, 1000]: coverage, overlap, crossovers, cores, boundaries")
    for var, (c1, c2, h) in CONT.items():
        x = grid(var)
        mu = mus_1d(var, x)
        nz = mu > 0
        idx = [np.flatnonzero(r) for r in nz]
        check(f"{var}: memberships in [0,1], sum = 1 (Ruspini)",
              (mu >= 0).all() and (mu <= 1).all() and np.abs(mu.sum(1) - 1).max() <= TOL,
              f"max dev {np.abs(mu.sum(1) - 1).max():.1e}, {len(x)} points incl. +-1000 and +-1 ulp")
        check(f"{var}: max membership >= 0.5 everywhere", mu.max(1).min() >= 0.5 - TOL)
        check(f"{var}: at most 2 adjacent sets overlap, exactly on (c-h, c+h)",
              all(len(i) <= 2 and (len(i) < 2 or i[1] - i[0] == 1) for i in idx)
              and ((nz.sum(1) == 2) == ((x > c1 - h) & (x < c1 + h) | (x > c2 - h) & (x < c2 + h))).all())
        m1, m2 = mus_1d(var, np.array([c1, c2]))
        crisp = np.where(x < c1, 0, np.where(x < c2, 1, 2))
        away = (x != c1) & (x != c2)
        check(f"{var}: 0.5/0.5 at {c1:g} and {c2:g}; argmax set = crisp category elsewhere",
              np.allclose(m1, [0.5, 0.5, 0]) and np.allclose(m2, [0, 0.5, 0.5])
              and (mu.argmax(1)[away] == crisp[away]).all())
        full = np.stack([(x >= a) & (x <= b) for a, b in CORES[var]], 1)
        check(f"{var}: membership 1 exactly on the cores", ((mu == 1) == full).all())
        order = np.argsort(x)
        check(f"{var}: lower set non-increasing, upper set non-decreasing",
              (np.diff(mu[order, 0]) <= TOL).all() and (np.diff(mu[order, 2]) >= -TOL).all())
        inside, _ = edge_values()
        me = mus_1d(var, inside)
        check(f"{var}: at -1000, +1000 and just inside: outer set = 1, others 0",
              np.array_equal(me[inside < 0], np.tile([1.0, 0, 0], ((inside < 0).sum(), 1)))
              and np.array_equal(me[inside > 0], np.tile([0, 0, 1.0], ((inside > 0).sum(), 1))))
        lo, hi = RANGES[var]
        mlo, mhi = mus_1d(var, np.array([lo, hi]))
        out = (x < lo) | (x > hi)
        check(f"{var}: values between the model range and +-1000 = membership at nearest bound",
              np.array_equal(mu[out], np.where(x[out, None] < lo, mlo, mhi)), f"{out.sum()} points")

    print("\nC) Input validation (shared by all models): continuous limits")
    inside, outside = edge_values()
    for var in CONT:
        j = INPUTS.index(var)
        base = np.array([55.0, 0.0, 85.0, 1.0, 0.0])
        Xi = np.tile(base, (len(inside), 1))
        Xi[:, j] = inside
        Xo = np.tile(base, (len(outside), 1))
        Xo[:, j] = outside
        Xn = np.tile(base, (3, 1))
        Xn[:, j] = [np.nan, np.inf, -np.inf]
        ri, ro, rn = validation_reasons(Xi), validation_reasons(Xo), validation_reasons(Xn)
        check(f"{var}: -1000, 1000 and values just inside are accepted", not any(ri))
        check(f"{var}: values just outside (+-1 ulp), +-1000.5, +-1e6, 1e300 are rejected with reason 'outside'",
              all(r == [f"{var} outside [-1000, 1000]"] for r in ro), f"e.g. '{ro[0][0]}'")
        check(f"{var}: NaN, +Inf, -Inf are rejected with reason 'not finite'",
              all(r == [f"{var} not finite"] for r in rn))
        Xcopy = Xo.copy()
        validation_reasons(Xo)
        check(f"{var}: validation does not clip or modify the data", np.array_equal(Xo, Xcopy))
    Xm = np.array([[1000.0, 1.0, -1000.0, 1000.0, 0.0], [1001.0, 0.5, np.nan, -1e9, 2.0]])
    rm = validation_reasons(Xm)
    check("several invalid fields in one record: every reason is reported",
          rm[0] == [] and rm[1] == ["age outside [-1000, 1000]", "hr_pct not finite", "oldpeak outside [-1000, 1000]",
                                    "cp_asym not in {0,1}", "exang not in {0,1}"], f"{rm[1]}")

    print("\nD) Binary inputs: crisp trapmf")
    for var in ("cp_asym", "exang"):
        check(f"{var}: 0 -> ({NAMES[var][0]} 1, {NAMES[var][1]} 0), 1 -> (0, 1), exactly",
              np.array_equal(mus_1d(var, np.array([0.0, 1.0])), np.eye(2)))
    bad = [0.5, 0.4, 0.45, 0.55, 0.6, 1e-9, 1 - 1e-12, 1 + 1e-12, -1.0, 2.0, 3.0, 4.0, np.nan, np.inf, -np.inf]
    for j in (1, 4):
        X = np.tile([55.0, 0.0, 85.0, 1.0, 0.0], (len(bad), 1))
        X[:, j] = bad
        check(f"{INPUTS[j]}: {len(bad)} intermediate/invalid values rejected (0.4-0.6, 1e-9, 1+-1e-12, -1, 2-4, NaN, +-Inf)",
              all(r == [f"{INPUTS[j]} not in {{0,1}}"] for r in validation_reasons(X)))

    print("\nE) One validation path for Mamdani, ANFIS and logistic regression")
    Xs, ys = synthetic(200, 7)
    lines = np.arange(1, 201)
    Xs[3, 0], Xs[10, 2], Xs[20, 3], Xs[30, 1], Xs[40, 4], Xs[50, 0] = 1000.5, np.nan, -1e6, 0.5, 3.0, 1000.0
    reasons = validation_reasons(Xs)
    valid = np.array([not r for r in reasons])
    rejected = [(int(l), r) for l, r in zip(lines, reasons) if r]
    for l, r in rejected:
        print(f"  rejected line {l}: {', '.join(r)}")
    check("rejected records are listed with line number and reason", [l for l, _ in rejected] == [4, 11, 21, 31, 41])
    check("value exactly 1000 is kept (line 51)", bool(valid[50]))
    df, _ = F.make_plan(ys[valid], lines[valid], repeats=2)
    plan = F.FoldPlan(df)
    recs = [Recorder(n) for n in ("mamdani", "anfis", "logistic-regression")]
    logs = [run_consumer(plan, r) for r in recs]
    check("the fold plan contains only validated records", set(df["line"]) == set(lines[valid].tolist()))
    check("the three model slots receive identical splits and the same record set",
          logs[0].entries == logs[1].entries == logs[2].entries and recs[0].lines == recs[1].lines == recs[2].lines
          and not recs[0].lines & {4, 11, 21, 31, 41})
    check("rule generation refuses any training set containing a rejected record (never used silently)",
          all(raises(lambda i=i: generate_rules(Xs[[i, 0, 1, 2]], ys[[i, 0, 1, 2]], 2.0, FINAL_MF), ValueError)
              for i in np.flatnonzero(~valid)))
    check("rule generation accepts a training set with a value exactly at 1000",
          not raises(lambda: generate_rules(Xs[valid], ys[valid], 2.0, FINAL_MF), ValueError))

    print("\nF) All 108 rules on valid synthetic inputs")
    g = {v: np.unique(np.concatenate([np.linspace(*RANGES[v], 23), CORE_POINT[v], [-LIM, LIM, c1 - h, c1, c1 + h, c2 - h, c2, c2 + h]]))
         for v, (c1, c2, h) in CONT.items()}
    mesh = np.meshgrid(g["age"], [0.0, 1.0], g["hr_pct"], g["oldpeak"], [0.0, 1.0], indexing="ij")
    X = np.column_stack([a.ravel() for a in mesh])
    check("grid points all pass input validation", not any(validation_reasons(X)), f"{len(X)} points")
    W = firing_matrix(FINAL_MF, X)
    check("strongest rule firing >= 0.5 at every grid point; no point without a firing rule",
          W.max(1).min() >= 0.5 - TOL and int((W.max(1) == 0).sum()) == 0)
    check("each of the 108 rules reaches firing strength 1 somewhere on the grid",
          W.shape[1] == 108 and (W.max(0) == 1).all())
    core = np.array([[CORE_POINT["age"][c[0]], c[1], CORE_POINT["hr_pct"][c[2]], CORE_POINT["oldpeak"][c[3]], c[4]]
                     for c in CELLS])
    Wc = firing_matrix(FINAL_MF, core)
    check("at each rule's core point that rule alone fires with strength 1", np.array_equal(Wc, np.eye(108)))
    rng = np.random.default_rng(20261206)
    Xr = np.column_stack([rng.uniform(-LIM, LIM, 200000), rng.integers(0, 2, 200000), rng.uniform(-LIM, LIM, 200000),
                          rng.uniform(-LIM, LIM, 200000), rng.integers(0, 2, 200000)]).astype(float)
    Xr[:100000, 0] = rng.uniform(25, 80, 100000)
    Xr[:100000, 2] = rng.uniform(40, 130, 100000)
    Xr[:100000, 3] = rng.uniform(0, 6.5, 100000)
    Wr = firing_matrix(FINAL_MF, Xr)
    check("200,000 random valid inputs: strongest firing >= 0.5, at most 8 rules fire",
          not any(validation_reasons(Xr)) and Wr.max(1).min() >= 0.5 - TOL and (Wr > 0).sum(1).max() <= 8)

    print("\nG) Rule generation and Mamdani output with FINAL_MF (synthetic)")
    Xs, ys = synthetic(600, 20261206)
    for m in (0.5, 2.0):
        t = generate_rules(Xs, ys, m, FINAL_MF)
        P = t.p_star.reshape(LEVELS)
        mono = all(bool((np.diff(P, axis=j) * d >= -1e-9).all()) for j, d in enumerate(DIRS) if d)
        check(f"m={m:g}: KKT <= {KKT_TOL:g} and table monotone in age(+), HR%(-), oldpeak(+), exang(+)",
              t.kkt <= KKT_TOL and mono, f"KKT {t.kkt:.1e}, solver {t.solver}")
    y_out = mamdani(FINAL_MF, X, t.label)
    check("Mamdani output finite and inside [0, 100] on the grid",
          np.isfinite(y_out).all() and (y_out >= 0).all() and (y_out <= 100).all(),
          f"range {y_out.min():.2f}-{y_out.max():.2f}")
    Xb = X.copy()
    for v in CONT:
        Xb[:, INPUTS.index(v)] = np.clip(Xb[:, INPUTS.index(v)], *RANGES[v])
    check("output at +-1000 equals output at the model-range bound", np.abs(y_out - mamdani(FINAL_MF, Xb, t.label)).max() == 0)

    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
