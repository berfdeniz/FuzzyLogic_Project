"""Stage 5.2: write the synthetic fixtures read by the MATLAB check scripts in matlab/, and test them in Python.

Synthetic records only. The one project file read is the saved fold plan (record identifiers, no patient values).
Nothing here runs MATLAB: agreement with MATLAB is unknown until the scripts are executed (Stage 5.3).
"""
import io
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

from pipeline.data import INPUTS, RANGES, validation_reasons
from pipeline.evaluate import write_once
from pipeline.folds import load_plan
from pipeline.mamdani import OUTPUT_SETS, firing_strengths, mamdani_score
from pipeline.mf import BINARY_TRAP, FINAL_MF, trapmf
from pipeline.rules import CELLS, generate_rules
from stage5_1_evaluation_synthetic import StandIn, exact_centroid, synthetic_raw

OUT = ROOT / "matlab" / "fixtures"
RESULTS = []
RANGE5 = [RANGES["age"], (0.0, 1.0), RANGES["hr_pct"], RANGES["oldpeak"], (0.0, 1.0)]
SET_NAMES = {"age": ("Young", "Middle", "Old"), "cp_asym": ("NonAsymptomatic", "Asymptomatic"),
             "hr_pct": ("Low", "Reduced", "Adequate"), "oldpeak": ("Normal", "Borderline", "Marked"),
             "exang": ("No", "Yes")}
RULES32 = list(itertools.product(range(2), repeat=5))


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def save(name, df):
    data = df.to_csv(index=False, lineterminator="\n", float_format="%.17g", na_rep="NaN").encode("ascii")
    return write_once(OUT / f"{name}.csv", data)


def load(name):
    return pd.read_csv(OUT / f"{name}.csv")


def pad(p):
    return list(map(float, p)) + [np.nan] * (4 - len(p))


def mf_table():
    rows = []
    for (var, mfs), (lo, hi) in zip(FINAL_MF.sets, RANGE5):
        rows += [(var, lo, hi, i, SET_NAMES[var][i - 1], s, *pad(p)) for i, (s, p) in enumerate(mfs, 1)]
    rows += [("risk", 0.0, 100.0, i, n, s, *pad(p)) for i, (n, s, p) in enumerate(OUTPUT_SETS, 1)]
    return pd.DataFrame(rows, columns=["variable", "range_lo", "range_hi", "mf", "name", "type", "p1", "p2", "p3", "p4"])


def points():
    rng = np.random.default_rng(52)
    rows = []
    for c in CELLS:
        rows.append(("rule_centre", (30., 60., 78.)[c[0]], c[1], (55., 77.5, 100.)[c[2]], (0.2, 1.5, 4.)[c[3]], c[4]))

    def inside():
        return [float(rng.integers(25, 81)), float(rng.integers(0, 2)), rng.uniform(40, 130),
                float(rng.integers(0, 66)) / 10, float(rng.integers(0, 2))]
    rows += [("inside", *inside()) for _ in range(300)]
    corners = {0: (25, 45, 50, 55, 65, 70, 75, 80), 2: (40, 65, 70, 75, 80, 85, 90, 130), 3: (0, .5, 1, 1.5, 2, 2.5, 6.5)}
    for j, vals in corners.items():
        for v in vals:
            for w in (np.nextafter(v, -np.inf), float(v), np.nextafter(v, np.inf)):
                r = inside()
                r[j] = w
                rows.append(("corner_ulp", *r))
    for j in (0, 2, 3):
        lo, hi = RANGE5[j]
        for f in (0.01, 0.1, 0.25, 0.5):
            for v in (lo - f * (hi - lo), hi + f * (hi - lo)):
                for _ in range(3):
                    r = inside()
                    r[j] = v
                    rows.append(("outside", *r))
    df = pd.DataFrame(rows, columns=["kind", *INPUTS])
    df.insert(0, "point", np.arange(1, len(df) + 1))
    return df.astype({v: float for v in INPUTS})


def rule_tables():
    out = {f"low_medium_high_{n}": np.full(108, k) for k, n in enumerate(("all_low", "all_medium", "all_high"))}
    for seed in (1, 2):
        rec, _ = synthetic_raw(seed, 242)
        for m in (0.5, 2.0):
            out[f"seed{seed}_m{m:g}"] = generate_rules(rec.X, rec.y, m, FINAL_MF).label
    return {k.replace("low_medium_high_", ""): v for k, v in out.items()}


def gbell(x, a, b, c):
    return 1 / (1 + np.abs((x - c) / a) ** (2 * b))


def sugeno_weights(X, mfs):
    mu = [[(gbell if s == "gbellmf" else trapmf)(X[:, j], *p) for s, p in mfs[j]] for j in range(5)]
    W = np.stack([np.prod([mu[j][r[j]] for j in range(5)], axis=0) for r in RULES32], 1)
    return W / W.sum(1, keepdims=True)


def anfis_sets():
    def cont(j):
        lo, hi = RANGE5[j]
        return [("gbellmf", ((hi - lo) / 2, 2.0, c)) for c in (lo, hi)]
    initial = [cont(0), BINARY_TRAP, cont(2), cont(3), BINARY_TRAP]
    rng = np.random.default_rng(16)
    moved = [list(m) for m in initial]
    for j in (0, 2, 3):
        moved[j] = [("gbellmf", (p[0] * rng.uniform(.8, 1.2), p[1] * rng.uniform(.7, 1.4), p[2] + p[0] * rng.uniform(-.2, .2)))
                    for _, p in initial[j]]
    soft = [list(m) for m in initial]
    soft[1] = soft[4] = [("gbellmf", (0.5, 2.0, 0.0)), ("gbellmf", (0.5, 2.0, 1.0))]
    rec, _ = synthetic_raw(7)
    out = {}
    for name, mfs in (("initial", initial), ("moved", moved), ("binary_gbell", soft)):
        out[name] = mfs, np.linalg.lstsq(sugeno_weights(rec.X, mfs), rec.y.astype(float), rcond=None)[0]
    return out


def anfis_parameter_table(sets):
    rows = []
    for name, (mfs, theta) in sets.items():
        for j, var in enumerate(INPUTS):
            rows += [(name, var, i, s, *pad(p)) for i, (s, p) in enumerate(mfs[j], 1)]
        rows += [(name, "risk", r, "constant", *pad((v,))) for r, v in enumerate(theta, 1)]
    return pd.DataFrame(rows, columns=["set_id", "variable", "mf", "type", "p1", "p2", "p3", "p4"])


def tie_records(seed, n, kind):
    """Training data in which one binary block has predictions known exactly: zero (all y = 0, score 0), one (all
    y = 1, score 100), mix (y = 0 at oldpeak 0 plus four y = 1 records above 0; score 0 at oldpeak 0)."""
    rec, exact = synthetic_raw(seed, n)
    y, keep = rec.y.copy(), np.ones(n, bool)
    block = (rec.X[:, 1] == 0) & (rec.X[:, 4] == 1)
    if kind == "mix":
        above = np.flatnonzero(block & (rec.X[:, 3] > 0))
        keep[above[4:]] = False
        y[block] = 0
        y[above[:4]] = 1
    elif kind:
        y[block] = int(kind == "one")
    return rec.X[keep], y[keep], block[keep], [r for r, k in zip(exact, keep) if k]


TIE_SETS = (("zero194", 35, 194, "zero"), ("zero303", 36, 303, "zero"), ("one194", 35, 194, "one"),
            ("one303", 36, 303, "one"), ("mix303", 38, 303, "mix"))
TIE_SCORE = {"zero": 0, "one": 100, "mix": 0}


def training_sets():
    frames = []
    for name, seed, n, kind in (("n194", 31, 194, ""), ("n242", 32, 242, ""), ("n303", 33, 303, ""), ("test", 34, 303, ""),
                                *TIE_SETS, ("tietest", 37, 303, "")):
        X, y, block, _ = tie_records(seed, n, kind)
        f = pd.DataFrame(X, columns=INPUTS)
        f.insert(0, "dataset", name)
        f["y"], f["tie_block"] = y, block.astype(int)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def recursive_least_squares(A, y, gamma=1e6):
    """Sequential least squares started from S = gamma I. Whether MATLAB works this way is unknown."""
    S, t = gamma * np.eye(A.shape[1]), np.zeros(A.shape[1])
    for a, b in zip(A, y):
        Sa = S @ a
        S = S - np.outer(Sa, Sa) / (1 + a @ Sa)
        t = t + S @ a * (b - a @ t)
    return t


def test_ties(sets):
    print("\n   K19 data sets: deviation from the exact score (0-100) for three least-squares methods in Python")
    mfs = sets["initial"][0]
    Xt, _, block, exact_test = tie_records(37, 303, "")
    exact_ok, worst = True, {}
    for name, seed, n, kind in TIE_SETS:
        X, y, b, exact = tie_records(seed, n, kind)
        rows = np.flatnonzero(block & ((Xt[:, 3] == 0) | (kind != "mix")))
        model = StandIn(exact + [exact_test[i] for i in rows])
        model.train["k"] = np.arange(len(y)), y
        exact_ok &= all(model.exact_score("k", "10", len(y) + i) == TIE_SCORE[kind] for i in range(len(rows)))
        A, B = sugeno_weights(X, mfs), sugeno_weights(Xt[rows], mfs)
        dev = [np.abs(100 * B @ t - TIE_SCORE[kind]).max() for t in (
            np.linalg.lstsq(A, y.astype(float), rcond=None)[0], np.linalg.solve(A.T @ A, A.T @ y),
            recursive_least_squares(A, y))]
        worst[name] = dev
        print(f"   {name:8s} {int(b.sum()):2d} block records, {len(rows)} test records: SVD {dev[0]:.1e}, "
              f"normal equations {dev[1]:.1e}, recursive (1e6) {dev[2]:.1e}")
    check("exact score of every K19 test record is 0 or 100 in rational least squares", exact_ok)
    check("the data sets can reveal a solver for which no rounding rule would restore ties",
          max(v[2] for v in worst.values()) > 1e-6 and max(v[0] for v in worst.values()) < 1e-9)


def validation_cases():
    ok = [54., 1., 88., 1.2, 0.]
    rows = [("valid", *ok)]
    for j, vals in ((0, (np.nan, np.inf, -np.inf, 1000.5, -1000.5, 1000., -1000., 85.)), (1, (0.5, 3., -1., np.nan)),
                    (2, (np.nan, np.inf, 1001., 140.)), (3, (np.nan, -np.inf, 1e6, 7.)), (4, (0.5, 3., -1., np.nan))):
        for v in vals:
            r = list(ok)
            r[j] = v
            rows.append((INPUTS[j], *r))
    rows.append(("two_inputs", np.nan, 2., 88., 1.2, 0.))
    df = pd.DataFrame(rows, columns=["changed", *INPUTS])
    reasons = validation_reasons(df[list(INPUTS)].to_numpy())
    df["valid"] = [int(not r) for r in reasons]
    df["n_reasons"] = [len(r) for r in reasons]
    return df


def split_table(plan):
    rows = []
    for s in plan.splits():
        rows.append((*s.key, len(s.train_lines), len(s.eval_lines), " ".join(map(str, sorted(s.train_lines.tolist()))),
                     " ".join(map(str, sorted(s.eval_lines.tolist()))) or "none"))
    return pd.DataFrame(rows, columns=["repeat", "outer_fold", "inner_fold", "n_train", "n_eval", "train_lines", "eval_lines"])


def write_all():
    pts, tables, sets = points(), rule_tables(), anfis_sets()
    X = pts[list(INPUTS)].to_numpy()
    mf = np.array(CELLS) + 1
    rules = pd.concat([pd.DataFrame({"table_id": t, "rule": np.arange(1, 109), "age_mf": mf[:, 0], "cp_mf": mf[:, 1],
                                     "hr_mf": mf[:, 2], "op_mf": mf[:, 3], "ex_mf": mf[:, 4], "out_mf": lab + 1})
                       for t, lab in tables.items()])
    expected = pd.concat([pd.DataFrame({"table_id": t, "op": op, "point": pts["point"], "score": mamdani_score(X, lab, op)})
                          for t, lab in tables.items() for op in ("min", "prod")])
    anfis_exp = pd.concat([pd.DataFrame({"set_id": n, "point": pts["point"], "output": sugeno_weights(X, mfs) @ th})
                           for n, (mfs, th) in sets.items()])
    plan, _ = load_plan(ROOT / "data/splits/cleveland_nested_cv_manifest.json")
    files = {"mf_parameters": mf_table(), "points": pts, "mamdani_rules": rules, "mamdani_expected": expected,
             "anfis_parameters": anfis_parameter_table(sets), "anfis_expected": anfis_exp, "anfis_data": training_sets(),
             "input_validation": validation_cases(), "split_lines": split_table(plan)}
    print("Fixtures (synthetic; split_lines holds record identifiers of the saved fold plan)")
    for n, df in files.items():
        print(f"   matlab/fixtures/{n}.csv: {len(df)} rows, {save(n, df)}")
    return sets, tables


def crispify(mfs, theta):
    """F0: replace binary membership functions by crisp ones; constants are the matching weighted averages."""
    f = [(gbell if s == "gbellmf" else trapmf, p) for s, p in mfs[1]], [(gbell if s == "gbellmf" else trapmf, p) for s, p in mfs[4]]
    b = np.array([[[g(np.array([v]), *p)[0] for v in (0., 1.)] for g, p in q] for q in f])
    T = theta.reshape(2, 2, 2, 2, 2)
    num = np.einsum("aihoj,iu,jv->auhov", T, b[0], b[1])
    den = np.einsum("iu,jv->uv", b[0], b[1])
    return [mfs[0], BINARY_TRAP, mfs[2], mfs[3], BINARY_TRAP], (num / den[None, :, None, None, :]).ravel()


def test_fixtures(sets, tables):
    print("\nPython checks of the fixtures (not MATLAB verification)")
    mf, pts, rules, exp = load("mf_parameters"), load("points"), load("mamdani_rules"), load("mamdani_expected")
    back = tuple((v, tuple((r.type, tuple(p for p in (r.p1, r.p2, r.p3, r.p4) if not np.isnan(p)))
                           for r in mf[mf["variable"] == v].itertuples())) for v in INPUTS)
    want = tuple((v, tuple((s, tuple(map(float, p))) for s, p in mfs)) for v, mfs in FINAL_MF.sets)
    check("mf_parameters.csv reproduces FINAL_MF exactly", back == want)
    X = pts[list(INPUTS)].to_numpy()
    W = firing_strengths(X)
    centre = (pts["kind"] == "rule_centre").to_numpy()
    check("108 centre points fire exactly one rule with strength 1; some rule fires at every point",
          np.array_equal(W[centre], np.eye(108)) and W.max(1).min() > 0 and firing_strengths(X, "prod").max(1).min() > 0,
          f"{len(pts)} points; weakest strongest-rule firing: min {W.max(1).min():.2f}, product {firing_strengths(X, 'prod').max(1).min():.3f}")
    worst = 0.0
    for (t, op), g in exp.groupby(["table_id", "op"]):
        lab = rules[rules["table_id"] == t].sort_values("rule")["out_mf"].to_numpy() - 1
        worst = max(worst, np.abs(mamdani_score(X, lab, op) - g["score"].to_numpy()).max())
    ends = [exp.query("table_id == @t and op == 'min' and point == 1")["score"].iloc[0] for t in ("all_low", "all_high")]
    one = [1.0] + [0.0] * 107
    from fractions import Fraction
    check("expected Mamdani scores are recomputed from the files; end values equal the exact centroids", worst == 0
          and np.allclose(ends, [float(exact_centroid([Fraction(v) for v in one], [k] * 108)) for k in (0, 2)], atol=1e-12),
          f"all Low {ends[0]:.4f}, all High {ends[1]:.4f}")
    test, _ = synthetic_raw(34)
    mfs, th = sets["binary_gbell"]
    cm, ct = crispify(mfs, th)
    d = np.abs(sugeno_weights(test.X, mfs) @ th - sugeno_weights(test.X, cm) @ ct).max()
    check("F0 conversion formula keeps the predictions (non-crisp binary functions, 303 records)", d < 1e-12, f"max difference {d:.1e}")
    v = load("input_validation")
    check("input validation cases: expected decisions include both outcomes; +/-1000, 85, 140 and 7 are accepted",
          v["valid"].sum() == 6 and len(v) == 26, f"{int(v['valid'].sum())} accepted, {int((1 - v['valid']).sum())} rejected")
    s = load("split_lines")
    fp = pd.read_csv(ROOT / "data/splits/cleveland_nested_cv_fingerprints.csv")
    from pipeline.folds import lines_sha256
    ok = len(s) == len(fp) == 306
    for a, b in zip(s.itertuples(), fp.sort_values(["repeat", "outer_fold", "inner_fold"]).itertuples()):
        ok &= lines_sha256(map(int, a.train_lines.split())) == b.train_sha256
        ok &= lines_sha256([] if a.eval_lines == "none" else map(int, a.eval_lines.split())) == b.eval_sha256
    check("split_lines.csv matches all 306 saved fingerprints", ok)


def test_scripts():
    print("\nText checks of the .m files (no MATLAB parser available, so this is not a syntax check)")
    files = {p.stem: p.read_text() for p in sorted((ROOT / "matlab").glob("*.m"))}
    code = {n: "\n".join(line for line in t.splitlines() if not line.lstrip().startswith("%")) for n, t in files.items()}
    check("every .m file is marked NOT YET EXECUTED", bool(files) and all("NOT YET EXECUTED" in t for t in files.values()),
          f"{len(files)} files")
    text = "\n".join(code.values())
    ids = [f"K{i}" for i in range(1, 20)] + [f"M{i}" for i in range(1, 7)] + ["P1"]
    missing = [i for i in ids if not re.search(rf'result_row\("{i}[a-z]?"', text)]
    check("checks K1-K19, M1-M6 and P1 each write a result row", not missing, f"missing: {missing}" if missing else "")
    used = set(re.findall(r'load_fixture\("(\w+)"', text))
    have = {p.stem for p in OUT.glob("*.csv")}
    check("every fixture that is read exists, and every fixture is read", used == have, f"{sorted(used ^ have)}" if used != have else "")
    reads = re.findall(r"[\"'][^\"'\n]*(?:\.data|data/|splits)[^\"'\n]*[\"']", text)
    check("no script reads patient records; the only project data path is the fold plan",
          "processed." not in text and not re.search(r"data[/\\\"', ]+(raw|rules)", text), f"paths: {sorted(set(reads))}")


if __name__ == "__main__":
    print("Stage 5.2 fixtures for the MATLAB checks. Synthetic data only. MATLAB was not run.\n")
    sets, tables = write_all()
    test_fixtures(sets, tables)
    test_ties(sets)
    test_scripts()
    print(f"\nchecks passed: {sum(RESULTS)}/{len(RESULTS)}")
    sys.exit(0 if all(RESULTS) else 1)
