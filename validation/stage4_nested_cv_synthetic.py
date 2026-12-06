import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

import isotonic_synthetic as validated_iso
import mf_coverage_synthetic as validated_mf
from pipeline import folds as F
from pipeline.data import COLS, derive_inputs, sha256_bytes, validation_reasons
from pipeline.mf import PLACEHOLDER, fuzzify
from pipeline.nested import RuleGenerationJob, positions, read_rule_tables, run_consumer, write_rule_tables
from pipeline.rules import (A_FULL, CELLS, EDGES, M_CANDIDATES, constraint_matrix, generate_rules, isotonic,
                            order_edges, solve_isotonic)

RESULTS = []


def check(name, ok, detail=""):
    ok = bool(ok)
    RESULTS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return ok


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


def synthetic(seed, n=303):
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(54, 9, n), 29, 77)
    cp = rng.binomial(1, 0.48, n).astype(float)
    hr = np.clip(rng.normal(88, 12, n), 44, 115)
    op = np.where(rng.uniform(size=n) < 0.33, 0.0, np.clip(rng.exponential(1.3, n), 0, 6.2))
    ex = rng.binomial(1, 0.3, n).astype(float)
    eta = -1.2 + 0.05 * (age - 54) + 1.3 * cp - 0.04 * (hr - 88) + 0.6 * op + 0.9 * ex
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    return np.c_[age, cp, hr, op, ex], y, np.arange(1, n + 1)


def random_valid_rows(rng, n):
    return np.c_[rng.uniform(25, 80, n), rng.integers(0, 2, n), rng.uniform(40, 130, n),
                 rng.uniform(0, 6.5, n), rng.integers(0, 2, n)].astype(float)


def same_table(a, b):
    return (a.p0 == b.p0 and a.n_train == b.n_train and np.array_equal(a.S, b.S) and np.array_equal(a.Y, b.Y)
            and np.array_equal(a.p_tilde, b.p_tilde) and np.array_equal(a.p_star, b.p_star)
            and np.array_equal(a.label, b.label) and a.solver == b.solver)


class Recorder:
    def __init__(self, name):
        self.name = name

    def __call__(self, split):
        pass


def test_fold_plan(y, lines):
    print("1) Fold plan (synthetic labels)")
    plan_df, info = F.make_plan(y, lines)
    again, _ = F.make_plan(y, lines)
    b1 = F.plan_csv_bytes(plan_df)
    check("same seeds -> byte-identical fold file", b1 == F.plan_csv_bytes(again), f"SHA-256 {sha256_bytes(b1)[:16]}...")
    other, _ = F.make_plan(y, lines, base_seed=F.BASE_SEED + 1)
    check("different base seed -> different folds", F.plan_csv_bytes(other) != b1)
    for name, ok, detail in F.check_plan(plan_df, lines, y):
        check(name, ok, detail)
    return plan_df, info


def test_save_load(plan_df, info, y, lines):
    print("\n2) Saving, reloading, immutability and tamper detection")
    data_sha = "0" * 64
    with tempfile.TemporaryDirectory() as td:
        _, paths = F.save_plan(plan_df, info, td, "synthetic", "synthetic", data_sha, generated_by="test")
        plan, _ = F.load_plan(paths["manifest"], data_sha256=data_sha)
        check("saved fold file reloads byte-identical", F.plan_csv_bytes(plan.df) == F.plan_csv_bytes(plan_df))
        check("saving the same folds again is accepted (no change)",
              not raises(lambda: F.save_plan(plan_df, info, td, "synthetic", "synthetic", data_sha,
                                             generated_by="test"), Exception))
        other, other_info = F.make_plan(y, lines, base_seed=F.BASE_SEED + 1)
        check("saving different folds over existing ones is refused",
              raises(lambda: F.save_plan(other, other_info, td, "synthetic", "synthetic", data_sha,
                                         generated_by="test"), FileExistsError))
        original_csv = paths["plan"].read_bytes()
        original_manifest = paths["manifest"].read_bytes()
        rows = original_csv.decode("ascii").split("\n")
        i = next(i for i, t in enumerate(rows) if t.startswith("1,1,") and t.endswith(",train,1"))
        rows[i] = rows[i][:-1] + "2"
        tampered = "\n".join(rows).encode("ascii")
        paths["plan"].write_bytes(tampered)
        check("edited fold file is rejected (SHA-256 mismatch)",
              raises(lambda: F.load_plan(paths["manifest"]), ValueError))
        manifest = json.loads(original_manifest)
        manifest["plan_csv_sha256"] = sha256_bytes(tampered)
        paths["manifest"].write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        check("edited fold file with a re-computed hash is rejected (fingerprint mismatch)",
              raises(lambda: F.load_plan(paths["manifest"]), ValueError))
        paths["plan"].write_bytes(original_csv)
        paths["manifest"].write_bytes(original_manifest)
        check("fold file bound to the data: wrong data SHA-256 is rejected",
              raises(lambda: F.load_plan(paths["manifest"], data_sha256="1" * 64), ValueError))
        plan2, _ = F.load_plan(paths["manifest"], data_sha256=data_sha)
        return plan2


def test_same_folds(plan_df, reloaded, X, y, lines):
    print("\n3) All models use the same folds")
    plan = F.FoldPlan(plan_df)
    job = RuleGenerationJob(X, y, lines, PLACEHOLDER, allow_placeholder=True)
    logs = [run_consumer(plan, job), run_consumer(plan, Recorder("anfis-stub")),
            run_consumer(plan, Recorder("lr-stub")), run_consumer(reloaded, Recorder("lr-stub-reloaded"))]
    n_exp = 1 + F.K_INNER + F.REPEATS * F.K_OUTER * (1 + F.K_INNER)
    check(f"every consumer received {n_exp} splits (final block 1+5, 50 outer, 250 inner)",
          all(len(log.entries) == n_exp for log in logs))
    check("Mamdani rule generation, ANFIS stub and LR stub received identical splits (SHA-256 fingerprints)",
          logs[0].entries == logs[1].entries == logs[2].entries)
    check("a consumer reading the saved file receives the same splits", logs[3].entries == logs[0].entries)
    fp = F.fingerprint_table(plan)
    saved = [((int(a), int(b), int(c)), d, e) for a, b, c, d, e in
             fp[["repeat", "outer_fold", "inner_fold", "train_sha256", "eval_sha256"]].itertuples(index=False)]
    check("consumer fingerprints equal the saved fingerprint table", saved == logs[0].entries)
    return job


def test_rules(job, plan_df, X, y, lines):
    print("\n4) Per-fold isotonic rule generation (placeholder MFs, NOT final)")
    T = job.tables
    split_of = {s.key: s for s in F.FoldPlan(plan_df).splits()}
    lo, hi = np.array([e[0] for e in EDGES]), np.array([e[1] for e in EDGES])
    print(f"   tables: {len(T)} = {len(split_of)} training sets x m in {M_CANDIDATES}; 108 rules each")
    mus_new = fuzzify(PLACEHOLDER, X)
    mus_val = validated_mf.fuzzify(validated_mf.placeholder_mamdani_mfs(True), X)
    check("pipeline memberships == Stage 3 validated placeholder memberships",
          all(np.array_equal(a, b) for a, b in zip(mus_new, mus_val)))
    check("constraint set == Stage 3 validated set (270 adjacency constraints, none across cp groups)",
          EDGES == validated_iso.edges(validated_iso.cells()) and len(EDGES) == 270
          and sum(CELLS[a][1] != CELLS[b][1] for a, b in EDGES) == 0)
    kkt = max(t.kkt for t in T.values())
    viol = max(float(np.max(t.p_star[lo] - t.p_star[hi])) for t in T.values())
    lab_viol = sum(int(np.sum(t.label[lo] > t.label[hi])) for t in T.values())
    check("KKT optimality holds in every table (unique optimum)", kkt < 1e-8, f"max residual {kkt:.1e}")
    check("p* respects every order constraint; labels from unrounded p* never violate the order",
          viol <= 1e-12 and lab_viol == 0, f"max violation {viol:.1e}, label violations {lab_viol}")
    p0_ok = all(t.p0 == y[positions(lines, split_of[key[:3]].train_lines)].mean() for key, t in T.items())
    n_ok = all(t.n_train == len(split_of[key[:3]].train_lines) for key, t in T.items())
    v_ok = all(np.array_equal(t.v, t.S + key[3]) for key, t in T.items())
    check("p0 = disease rate of that training set only; n_train = training size; v = S + m", p0_ok and n_ok and v_ok)
    loop_err = 0.0
    for key in ((1, 1, 0, 0.5), (5, 3, 2, 2.0), (0, 0, 0, 2.0)):
        tr = positions(lines, split_of[key[:3]].train_lines)
        mus = fuzzify(PLACEHOLDER, X[tr])
        S, Yv = np.zeros(len(CELLS)), np.zeros(len(CELLS))
        for i in range(len(tr)):
            for c, cell in enumerate(CELLS):
                w = min(mus[j][i, cell[j]] for j in range(5))
                S[c] += w
                Yv[c] += w * y[tr][i]
        loop_err = max(loop_err, np.abs(S - T[key].S).max(), np.abs(Yv - T[key].Y).max())
    check("S_r and Y_r equal an explicit record-by-record loop (3 tables)", loop_err < 1e-12, f"max diff {loop_err:.1e}")
    subs = []
    for val in (0, 1):
        idx = [i for i, c in enumerate(CELLS) if c[1] == val]
        e = order_edges([CELLS[i] for i in idx])
        subs.append((np.array(idx), e, constraint_matrix(e, len(idx))))
    split_err = 0.0
    for t in T.values():
        q = np.empty(len(CELLS))
        for idx, e, A in subs:
            q[idx] = solve_isotonic(t.p_tilde[idx], t.v[idx], e, A)[0]
        split_err = max(split_err, np.abs(q - t.p_star).max())
    check("cp groups independent: joint solve == two separate cp sub-lattice solves", split_err < 1e-10,
          f"max diff {split_err:.1e}")
    E_val = validated_iso.edges(validated_iso.cells())
    nn = [t for t in T.values() if t.solver == "nnls"]
    fb = [(key, t) for key, t in T.items() if t.solver != "nnls"]
    val_err = max(np.abs(validated_iso.iso_nnls(t.p_tilde, t.v, E_val)[0] - t.p_star).max() for t in nn)
    check("pipeline == Stage 3 validated nnls solver wherever nnls passes the KKT check", val_err < 1e-12,
          f"{len(nn)} tables, max diff {val_err:.1e}")
    fb_ok, fb_diff = True, 0.0
    for key, t in fb:
        qv, lam = validated_iso.iso_nnls(t.p_tilde, t.v, E_val)
        K = validated_iso.kkt(t.p_tilde, t.v, E_val, qv, lam)
        nnls_bad = max(K["stationarity"], K["primal_violation"], -min(0, K["dual_min"]), K["complementarity"]) > 1e-8
        d = float(np.abs(validated_iso.iso_slsqp(t.p_tilde, t.v, E_val) - t.p_star).max())
        fb_diff = max(fb_diff, d)
        fb_ok &= nnls_bad and d < 1e-6 and t.kkt < 1e-8
    print(f"   scipy nnls returned a non-optimal solution without any warning in {len(fb)} of {len(T)} tables "
          f"{[k for k, _ in fb]}")
    check("those tables were solved by the exact partition fallback: KKT holds, independent SLSQP agrees", fb_ok,
          f"max |fallback - SLSQP| {fb_diff:.1e}")
    rng = np.random.default_rng(5)
    perm_err, perm_lab = 0.0, 0
    for key, t in T.items():
        if key[2] != 0:
            continue
        pt = rng.permutation(positions(lines, split_of[key[:3]].train_lines))
        t2 = generate_rules(X[pt], y[pt], key[3], PLACEHOLDER)
        perm_err = max(perm_err, np.abs(t2.p_star - t.p_star).max())
        perm_lab += int(np.sum(t2.label != t.label))
    check("training-row order does not change p* or labels (102 tables)", perm_err < 1e-12 and perm_lab == 0,
          f"max diff {perm_err:.1e}, label changes {perm_lab}")
    rerun = RuleGenerationJob(X, y, lines, PLACEHOLDER, allow_placeholder=True)
    run_consumer(F.FoldPlan(plan_df), rerun)
    check("re-running the whole job gives bit-identical tables", rerun.tables.keys() == T.keys()
          and all(same_table(rerun.tables[k], T[k]) for k in T))
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "rules.csv"
        write_rule_tables(T, path)
        df = read_rule_tables(path)
        rt_ok = len(df) == len(T) * len(CELLS)
        for (r, k, j, m), g in df.groupby(["repeat", "outer_fold", "inner_fold", "m"]):
            t = T[(r, k, j, m)]
            g = g.sort_values("rule")
            rt_ok &= (np.array_equal(g["p_star"].to_numpy(), t.p_star) and np.array_equal(g["S"].to_numpy(), t.S)
                      and np.array_equal(g["out_mf"].to_numpy() - 1, t.label) and g["p0"].iloc[0] == t.p0)
    check("rule tables exported to CSV and read back exactly (unrounded p*, 17 significant digits)", rt_ok)
    outer = {key: t for key, t in T.items() if key[0] > 0 and key[2] == 0}
    for m in M_CANDIDATES:
        ts = [t for key, t in outer.items() if key[3] == m]
        dist = np.mean([np.bincount(t.label, minlength=3) for t in ts], 0)
        print(f"   m={m:g}: 50 outer training sets, mean labels Low/Medium/High = "
              f"{dist[0]:.1f}/{dist[1]:.1f}/{dist[2]:.1f}; mean data-supported cells (S>=3) = "
              f"{np.mean([t.supported.sum() for t in ts]):.1f}; mean cells moved >0.05 by isotonic = "
              f"{np.mean([t.changed.sum() for t in ts]):.1f}; p* within 1e-6 of a threshold = "
              f"{sum(int(t.near_threshold.sum()) for t in ts)}")
    print(f"   mean empty cells (S=0) per outer training set: {np.mean([np.sum(t.S == 0) for t in outer.values()]):.1f}")


class LeakyJob(RuleGenerationJob):
    name = "leaky-negative-control"

    def __call__(self, split):
        tr = positions(self.lines, split.train_lines)
        for m in self.ms:
            t = generate_rules(self.X[tr], self.y[tr], m, self.spec)
            p0_all = float(self.y.mean())
            q, _ = isotonic((t.Y + m * p0_all) / (t.S + m), t.S + m, A_FULL)
            self.tables[split.key + (m,)] = q


def perturbed(X, y, rows, rng):
    Xp, yp = X.copy(), y.copy()
    Xp[rows] = random_valid_rows(rng, len(rows))
    yp[rows] = 1 - yp[rows]
    return Xp, yp


def test_leakage(job, plan_df, X, y, lines):
    print("\n5) Leakage tests: held-out records must not influence any rule table")
    by_block = {}
    for s in F.FoldPlan(plan_df).splits():
        by_block.setdefault(s.key[:2], []).append(s)
    rng = np.random.default_rng(99)
    same, total = 0, 0
    for (r, k), ss in by_block.items():
        if r == 0:
            continue
        Xp, yp = perturbed(X, y, positions(lines, ss[0].eval_lines), rng)
        probe = RuleGenerationJob(Xp, yp, lines, PLACEHOLDER, allow_placeholder=True)
        for s in ss:
            probe(s)
        for key, t in probe.tables.items():
            total += 1
            same += same_table(t, job.tables[key])
    check("outer test records replaced (random X, flipped y): every table of that outer fold unchanged",
          same == total, f"{same}/{total} tables bit-identical")
    same_in, total_in, changed_out = 0, 0, 0
    for (r, k), ss in by_block.items():
        outer = ss[0]
        for s in ss[1:]:
            Xp, yp = perturbed(X, y, positions(lines, s.eval_lines), rng)
            probe = RuleGenerationJob(Xp, yp, lines, PLACEHOLDER, allow_placeholder=True)
            probe(s)
            probe(outer)
            for m in M_CANDIDATES:
                total_in += 1
                same_in += same_table(probe.tables[s.key + (m,)], job.tables[s.key + (m,)])
                changed_out += not same_table(probe.tables[outer.key + (m,)], job.tables[outer.key + (m,)])
    check("inner validation records replaced: that inner table unchanged", same_in == total_in,
          f"{same_in}/{total_in} tables bit-identical")
    check("positive control: the same change alters the outer table that trains on those records",
          changed_out == total_in, f"{changed_out}/{total_in} outer tables changed")
    base = LeakyJob(X, y, lines, PLACEHOLDER, allow_placeholder=True)
    detected, n_blocks = 0, 0
    for (r, k), ss in by_block.items():
        if r == 0:
            continue
        n_blocks += 1
        base(ss[0])
        Xp, yp = perturbed(X, y, positions(lines, ss[0].eval_lines), rng)
        probe = LeakyJob(Xp, yp, lines, PLACEHOLDER, allow_placeholder=True)
        probe(ss[0])
        detected += any(not np.array_equal(probe.tables[ss[0].key + (m,)], base.tables[ss[0].key + (m,)])
                        for m in M_CANDIDATES)
    check("negative control: a deliberately leaky variant (p0 from all records) is detected by the same test",
          detected == n_blocks, f"leak flagged in {detected}/{n_blocks} outer folds")


def test_edges():
    print("\n6) Edge cases and guards")
    rng = np.random.default_rng(3)
    Xe = random_valid_rows(rng, 60)
    t0 = generate_rules(Xe, np.zeros(60, int), 2.0, PLACEHOLDER)
    t1 = generate_rules(Xe, np.ones(60, int), 2.0, PLACEHOLDER)
    check("all-negative training set: p0 = 0, every rule Low, finite",
          t0.p0 == 0 and (t0.label == 0).all() and np.isfinite(t0.p_star).all())
    check("all-positive training set: p0 = 1, every rule High, finite",
          t1.p0 == 1 and (t1.label == 2).all() and np.isfinite(t1.p_star).all())
    Xs, ys = random_valid_rows(rng, 12), rng.integers(0, 2, 12)
    ts = generate_rules(Xs, ys, 0.5, PLACEHOLDER)
    empty = ts.S == 0
    check("tiny training set (n=12): empty cells get p~ = p0, KKT holds, output finite",
          empty.sum() > 0 and np.allclose(ts.p_tilde[empty], ts.p0) and ts.kkt < 1e-8 and np.isfinite(ts.p_star).all(),
          f"{int(empty.sum())} empty cells")
    bad = Xe.copy()
    bad[0, 1] = 0.5
    check("invalid training record (cp_asym = 0.5) is refused, never used silently",
          raises(lambda: generate_rules(bad, np.zeros(60, int), 2.0, PLACEHOLDER), ValueError))
    check("non-binary training label is refused",
          raises(lambda: generate_rules(Xe, np.full(60, 2), 2.0, PLACEHOLDER), ValueError))
    raw = pd.DataFrame({c: [55.0] * 6 for c in COLS})
    raw["cp"] = [1, 2, 3, 4, 5, np.nan]
    raw["thalach"], raw["exang"], raw["oldpeak"] = 150.0, 0.0, 1.0
    Xr = derive_inputs(raw)
    reasons = validation_reasons(Xr)
    check("cp coding: 1-3 -> 0, 4 -> 1; cp = 5 or missing -> rejected with reason",
          Xr[:4, 1].tolist() == [0.0, 0.0, 0.0, 1.0] and np.isnan(Xr[4:, 1]).all()
          and [bool(r) for r in reasons] == [False] * 4 + [True] * 2, f"reasons: {reasons[4]}, {reasons[5]}")
    check("placeholder MFs are refused for rule generation unless explicitly allowed (synthetic tests only)",
          raises(lambda: RuleGenerationJob(Xe, np.zeros(60, int), np.arange(1, 61), PLACEHOLDER), RuntimeError))


def test_solver_stress(n_datasets=10):
    print(f"\n7) Isotonic solver robustness: {n_datasets} further synthetic datasets x 306 training sets x 2 m")
    E_val = validated_iso.edges(validated_iso.cells())
    n, fb, worst, slsqp = 0, 0, 0.0, 0.0
    for seed in range(n_datasets):
        X, y, lines = synthetic(1000 + seed)
        job = RuleGenerationJob(X, y, lines, PLACEHOLDER, allow_placeholder=True)
        run_consumer(F.FoldPlan(F.make_plan(y, lines)[0]), job)
        for t in job.tables.values():
            n += 1
            worst = max(worst, t.kkt)
            if t.solver != "nnls":
                fb += 1
                slsqp = max(slsqp, float(np.abs(validated_iso.iso_slsqp(t.p_tilde, t.v, E_val) - t.p_star).max()))
    print(f"   {n} isotonic solves; nnls rejected by the KKT check in {fb} ({100 * fb / n:.2f}%), "
          f"all of them solved by the exact partition fallback")
    check("every rule table passes the KKT check (nnls or exact fallback)", worst < 1e-8, f"max residual {worst:.1e}")
    check("fallback solutions agree with independent SLSQP", slsqp < 1e-6, f"{fb} cases, max diff {slsqp:.1e}")


if __name__ == "__main__":
    print("Stage 4 synthetic validation: nested CV infrastructure and per-fold rule generation")
    print("Synthetic data only. Placeholder MFs (NOT final). No model is trained or evaluated.\n")
    X, y, lines = synthetic(11)
    print(f"synthetic data: n={len(y)}, positives={int(y.sum())} ({100 * y.mean():.1f}%)\n")
    plan_df, info = test_fold_plan(y, lines)
    reloaded = test_save_load(plan_df, info, y, lines)
    job = test_same_folds(plan_df, reloaded, X, y, lines)
    test_rules(job, plan_df, X, y, lines)
    test_leakage(job, plan_df, X, y, lines)
    test_edges()
    test_solver_stress()
    print(f"\nchecks passed: {sum(RESULTS)}/{len(RESULTS)}")
    print(f"OVERALL: {'PASS' if all(RESULTS) else 'FAIL'}")
    sys.exit(0 if all(RESULTS) else 1)
