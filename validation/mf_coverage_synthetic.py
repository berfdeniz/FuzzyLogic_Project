import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isotonic_synthetic import cells, edges, iso_nnls, labels
from out_of_range_mf_synthetic import gbellmf, trapmf, trimf

RANGES = {"age": (25.0, 80.0), "hr": (40.0, 130.0), "op": (0.0, 6.5)}
FAR = 1000.0
Z = np.linspace(0, 100, 101)
OUT_MF = np.stack([trapmf(Z, 0, 0, 20, 50), trimf(Z, 20, 50, 80), trapmf(Z, 50, 80, 100, 100)])


def placeholder_mamdani_mfs(open_shoulder=True):
    def lo(v): return -FAR if open_shoulder else RANGES[v][0]
    def hi(v): return FAR if open_shoulder else RANGES[v][1]
    return {
        "age": [(trapmf, (lo("age"), lo("age"), 40, 50)), (trapmf, (40, 50, 55, 65)), (trapmf, (55, 65, hi("age"), hi("age")))],
        "cp": [(trimf, (-1, 0, 1)), (trimf, (0, 1, 2))],
        "hr": [(trapmf, (lo("hr"), lo("hr"), 65, 75)), (trapmf, (65, 75, 80, 90)), (trapmf, (80, 90, hi("hr"), hi("hr")))],
        "op": [(trapmf, (lo("op"), lo("op"), 0.5, 1.5)), (trimf, (0.5, 1.5, 2.5)), (trapmf, (1.5, 2.5, hi("op"), hi("op")))],
        "ex": [(trimf, (-1, 0, 1)), (trimf, (0, 1, 2))],
    }


ORDER = ("age", "cp", "hr", "op", "ex")


def fuzzify(spec, X):
    return [np.stack([f(X[:, j], *p) for f, p in spec[v]], 1) for j, v in enumerate(ORDER)]


def validation_reasons(X):
    reasons = []
    for row in X:
        r = []
        for k, v in ((0, "age"), (2, "hr"), (3, "op")):
            if not np.isfinite(row[k]):
                r.append(f"{v} not finite")
        for k, v in ((1, "cp_asym"), (4, "exang")):
            if row[k] not in (0.0, 1.0):
                r.append(f"{v} not in {{0,1}}")
        reasons.append(r)
    return reasons


def validate_inputs(X):
    return np.array([not r for r in validation_reasons(X)])


def mamdani(spec, X, rule_labels, C):
    mus = fuzzify(spec, X)
    F = np.stack([np.min(np.stack([mus[j][:, c[j]] for j in range(5)], 1), 1) for c in C], 1)
    alpha = np.stack([F[:, rule_labels == k].max(1) if np.any(rule_labels == k) else np.zeros(len(X)) for k in range(3)], 1)
    agg = np.max(np.minimum(alpha[:, :, None], OUT_MF[None]), 1)
    area = agg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = (agg * Z).sum(1) / area
    return y, F.max(1), area == 0


def synthetic_rule_labels(spec, C, seed=0, n=240, m=5):
    rng = np.random.default_rng(seed)
    X = np.c_[np.clip(rng.normal(54, 9, n), 29, 77), rng.binomial(1, .48, n), np.clip(rng.normal(88, 12, n), 44, 115),
              np.where(rng.uniform(size=n) < .33, 0, np.clip(rng.exponential(1.3, n), 0, 6.2)), rng.binomial(1, .3, n)]
    eta = -1.6 + 0.05 * (X[:, 0] - 54) + 1.3 * X[:, 1] - 0.04 * (X[:, 2] - 88) + 0.6 * X[:, 3] + 0.9 * X[:, 4]
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    mus = fuzzify(spec, X)
    W = np.stack([np.min(np.stack([mus[j][:, c[j]] for j in range(5)], 1), 1) for c in C], 1)
    S, Y = W.sum(0), (W * y[:, None]).sum(0)
    p = (Y + m * y.mean()) / (S + m)
    q, _ = iso_nnls(p, S + m, edges(C))
    return labels(q), X, y


def test_grid(points=25, ext=0.5):
    axes = []
    for v in ("age", "hr", "op"):
        lo, hi = RANGES[v]
        span = hi - lo
        brk = {"age": [40, 45, 50, 55, 60, 65], "hr": [65, 70, 75, 80, 85, 90], "op": [0.5, 1, 1.5, 2, 2.5]}[v]
        axes.append(np.unique(np.r_[np.linspace(lo - ext * span, hi + ext * span, points), lo, hi, brk,
                                    np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)]))
    a, h, o = axes
    return np.array([(x1, x2, x3, x4, x5) for x1, x3, x4 in itertools.product(a, h, o) for x2 in (0., 1.) for x5 in (0., 1.)])


def anfis_a(X, theta):
    mats = []
    for j, v in enumerate(ORDER):
        x = X[:, j]
        if v in RANGES:
            lo, hi = RANGES[v]
            mats.append(np.stack([gbellmf(x, (hi - lo) / 2, 2, c) for c in (lo, hi)], 1))
        else:
            mats.append(np.stack([trapmf(x, -1, -0.5, 0.4, 0.6), trapmf(x, 0.4, 0.6, 1.5, 2.0)], 1))
    cols = []
    for combo in itertools.product(*[range(2)] * 5):
        w = np.ones(len(X))
        for mtx, k in zip(mats, combo):
            w = w * mtx[:, k]
        cols.append(w)
    W = np.stack(cols, 1)
    s = W.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W / s[:, None]) @ theta, s


def check(name, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return bool(ok)


if __name__ == "__main__":
    C = cells()
    G = test_grid()
    ok = []
    print("PLACEHOLDER MFs (not final): crossovers age 45/60, HR% 70/85, oldpeak 1/2; Ruspini partitions;")
    print(f"open outer shoulders extend to +/-{FAR:g}. Model ranges: {RANGES}")
    print(f"test grid: {len(G)} points, continuous inputs from range_lo-50% to range_hi+50%, incl. exact bounds,")
    print("bounds +/- 1 ulp and all MF breakpoints; binary inputs in {0,1}.\n")

    print("1) Per-input fuzzification (Mamdani, open shoulders)")
    spec = placeholder_mamdani_mfs(True)
    mus = fuzzify(spec, G)
    for j, v in enumerate(ORDER):
        s, mx = mus[j].sum(1), mus[j].max(1)
        print(f"   {v:3s}: sum(mu) in [{s.min():.6f}, {s.max():.6f}], min over points of max(mu) = {mx.min():.3f}")
        ok.append(check(f"{v}: every value belongs to >=1 MF (max mu >= 0.5) and partition sums to 1",
                        mx.min() >= 0.5 and np.allclose(s, 1)))

    print("\n2) Full 108-rule Mamdani (rule labels from the isotonic algorithm on synthetic data)")
    rl, _, _ = synthetic_rule_labels(spec, C)
    print(f"   rule labels: Low={int((rl == 0).sum())} Medium={int((rl == 1).sum())} High={int((rl == 2).sum())}")
    y, fmax, nofire = mamdani(spec, G, rl, C)
    lo_c = float((OUT_MF[0] * Z).sum() / OUT_MF[0].sum())
    hi_c = float((OUT_MF[2] * Z).sum() / OUT_MF[2].sum())
    print(f"   min over points of strongest rule firing = {fmax.min():.3f}; no-rule-fired points = {int(nofire.sum())}")
    print(f"   output range on grid = [{np.nanmin(y):.2f}, {np.nanmax(y):.2f}]; theoretical centroid bounds "
          f"(101 sample points) = [{lo_c:.2f}, {hi_c:.2f}]; NaN = {int(np.isnan(y).sum())}")
    ok.append(check("at least one rule fires at every point (strongest firing >= 0.5)", fmax.min() >= 0.5 and not nofire.any()))
    ok.append(check("output finite and within centroid bounds everywhere", np.isfinite(y).all()
                    and y.min() >= lo_c - 1e-9 and y.max() <= hi_c + 1e-9))
    rng = np.random.default_rng(7)
    lo_seen, hi_seen, nan_seen, fire_min = np.inf, -np.inf, 0, np.inf
    for _ in range(20):
        rr = rng.integers(0, 3, len(C))
        yr, fr, nfr = mamdani(spec, G, rr, C)
        lo_seen, hi_seen = min(lo_seen, np.nanmin(yr)), max(hi_seen, np.nanmax(yr))
        nan_seen += int(np.isnan(yr).sum() + nfr.sum())
        fire_min = min(fire_min, fr.min())
    print(f"   stress test, 20 random rule tables (all three labels): output range = [{lo_seen:.2f}, {hi_seen:.2f}], "
          f"NaN/no-rule-fired = {nan_seen}, min strongest firing = {fire_min:.3f}")
    ok.append(check("random rule tables: valid output within centroid bounds everywhere", nan_seen == 0
                    and lo_seen >= lo_c - 1e-9 and hi_seen <= hi_c + 1e-9))
    zc = np.linspace(0, 100, 200001)
    mc = trapmf(zc, 0, 0, 20, 50)
    print(f"   centroid of Low alone: {lo_c:.2f} with 101 sample points vs {(mc * zc).sum() / mc.sum():.2f} continuous")
    inside = np.all([(G[:, k] >= RANGES[v][0]) & (G[:, k] <= RANGES[v][1]) for k, v in ((0, "age"), (2, "hr"), (3, "op"))], 0)
    Gc = G.copy()
    for k, v in ((0, "age"), (2, "hr"), (3, "op")):
        Gc[:, k] = np.clip(Gc[:, k], *RANGES[v])
    yc, _, _ = mamdani(spec, Gc, rl, C)
    print(f"   points outside model ranges: {int((~inside).sum())}; max |y(original) - y(clipped)| = {np.abs(y - yc).max():.2e}")
    ok.append(check("outside the ranges, output equals output at the range bound (no clipping needed)",
                    np.abs(y - yc).max() < 1e-12))

    print("\n3) Same rules, CLOSED shoulders (outer MFs end at the range bound) - for contrast")
    yb, _, nf = mamdani(placeholder_mamdani_mfs(False), G, rl, C)
    print(f"   no-rule-fired points: inside ranges {int((nf & inside).sum())}, outside ranges {int((nf & ~inside).sum())}"
          f"  -> MATLAB would return 50 (or error with NoRuleFiredMessage='error')")

    print("\n4) ANFIS candidate A (32 rules; gbell on model ranges, zero-gradient trapmf binary)")
    _, Xs, ys = synthetic_rule_labels(spec, C, seed=1)
    Xs = Xs.astype(float)
    Wtr, _ = anfis_a(Xs, np.eye(32))
    theta = np.linalg.lstsq(Wtr, ys.astype(float), rcond=None)[0]
    ya, s = anfis_a(G, theta)
    print(f"   min total raw firing = {s.min():.2e}; NaN/Inf outputs = {int((~np.isfinite(ya)).sum())}; "
          f"raw outputs outside [0,1] = {100 * np.mean((ya < 0) | (ya > 1)):.1f}% (diagnostic, reported)")
    ok.append(check("ANFIS A: total firing > 0 and finite output at every grid point", s.min() > 0 and np.isfinite(ya).all()))

    print("\n5) Input validation (same rule for Mamdani, ANFIS and logistic regression)")
    bad = np.array([[55, 0.5, 85, 1, 0], [55, 3, 85, 1, 0], [55, 1, 85, 1, -1], [55, 1, np.nan, 1, 0],
                    [np.inf, 1, 85, 1, 0], [55, 0, 85, -np.inf, 1], [55, np.nan, 85, 1, 0]], float)
    ya_bad, s_bad = anfis_a(bad[:3], theta)
    print(f"   cp=0.5 -> Mamdani cp memberships {fuzzify(spec, bad[:1])[1].round(2).tolist()} (meaningless partial value)")
    print(f"   ANFIS raw firing for cp=0.5 / cp=3 / exang=-1: {s_bad.round(4).tolist()} -> outputs {np.round(ya_bad, 3).tolist()}")
    v = validate_inputs(bad)
    for row, r in zip(bad, validation_reasons(bad)):
        print(f"   {np.round(row, 2).tolist()} -> rejected: {r}")
    ok.append(check("rejects non-{0,1} binary values, NaN and +/-Inf (with reason)", not v.any()))
    oor = np.array([[120, 1, 160, 8.0, 1], [-5, 0, 10, 0.0, 0], [18, 1, 150, 7.5, 0]], float)
    score = np.array([c[0] + c[1] + (2 - c[2]) + c[3] + c[4] for c in C])
    rl_mono = np.digitize(score, [3, 6])
    y_oor, _, nf_oor = mamdani(spec, oor, rl_mono, C)
    y_bnd, _, _ = mamdani(spec, np.c_[np.clip(oor[:, 0], 25, 80), oor[:, 1], np.clip(oor[:, 2], 40, 130),
                                       np.clip(oor[:, 3], 0, 6.5), oor[:, 4]], rl_mono, C)
    print(f"   (monotone rule table with all labels: Low={int((rl_mono == 0).sum())} "
          f"Medium={int((rl_mono == 1).sum())} High={int((rl_mono == 2).sum())})")
    print(f"   finite values outside model ranges {oor.tolist()} -> accepted: {validate_inputs(oor).tolist()}, "
          f"Mamdani output {np.round(y_oor, 2).tolist()} (at range bound: {np.round(y_bnd, 2).tolist()}), "
          f"no-rule-fired {int(nf_oor.sum())}")
    ok.append(check("finite out-of-range continuous values are accepted and give valid output",
                    validate_inputs(oor).all() and np.isfinite(y_oor).all() and not nf_oor.any()
                    and np.allclose(y_oor, y_bnd)))
    ok.append(check("input validation accepts every grid point", validate_inputs(G).all()))

    print(f"\nOVERALL: {'PASS' if all(ok) else 'FAIL'}")
    sys.exit(0 if all(ok) else 1)
