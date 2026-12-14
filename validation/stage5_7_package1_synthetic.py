"""Stage 5.7, package 1: tests of pipeline/run_package1.py (A fold diagnostics, B monotonicity).

Synthetic records and synthetic rule tables only. MATLAB IS NOT STARTED: wherever the pipeline calls MATLAB, a labelled
stand-in in Python writes files of the same format. These tests therefore check the Python side and the file exchange;
they do NOT verify matlab/score_grid.m. The ANFIS stand-in (fixed membership functions, least-squares constants) is
not an ANFIS and only fills the files that analysis A reads.
"""
import csv
import functools
import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

from pipeline import evaluate as E
from pipeline import run_inner as I
from pipeline import run_outer as R
from pipeline import run_package1 as P
from pipeline.data import sha256_file
from pipeline.folds import FoldPlan
from pipeline.make_rules import summary_frame
from pipeline.mamdani import firing_strengths, infer, monotonicity
from pipeline.mf import BINARY_TRAP, FINAL_MF, trapmf
from pipeline.nested import RuleGenerationJob, run_consumer, write_rule_tables
from stage3_review_synthetic import mamdani_from_firing
from stage3_review_synthetic import monotonicity as mono3

RESULTS, OPENED = [], []
TMP = Path(tempfile.mkdtemp(prefix="stage5_7_1_"))
FOLDS = pd.read_csv(R.FOLDS)
PLAN = FoldPlan(FOLDS)
FROZEN = json.loads(I.FREEZE.read_bytes())["environment"]
original_read_csv = pd.read_csv


def recorded_read_csv(path, *a, **k):
    OPENED.append(str(path))
    return original_read_csv(path, *a, **k)


pd.read_csv = recorded_read_csv


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def message(fn, exc=Exception):
    try:
        fn()
    except exc as e:
        return f"{type(e).__name__}: {e}"
    return ""


# --- stand-ins for MATLAB -------------------------------------------------------------------------------------------
def normalised(X, g):
    mu, q = {}, 0
    for j in range(5):
        if j in (1, 4):
            mu[j] = [trapmf(X[:, j], *p) for _, p in BINARY_TRAP]
        else:
            mu[j] = [1 / (1 + np.abs((X[:, j] - g[q + 3 * i + 2]) / g[q + 3 * i]) ** (2 * g[q + 3 * i + 1])) for i in range(2)]
            q += 6
    W = np.stack([np.prod([mu[j][r[j]] for j in range(5)], axis=0) for r in np.ndindex(2, 2, 2, 2, 2)], 1)
    return W / W.sum(1, keepdims=True)


def standin_run(inputs, rules, folds, out, stage, chosen=None):
    d = original_read_csv(inputs)
    X, y, lines = d[list(I.INPUTS)].to_numpy(float), d["y"].to_numpy(float), d["line"].to_numpy()
    labels = I.rule_labels(rules)
    mam, anf, models, diag = [], [], [], []
    for s in PLAN.splits():
        r, k, j = s.key
        if (j > 0) != (stage == "inner") or (stage == "outer" and (r, k) == E.FINAL_BLOCK):
            continue
        tr, ev = np.searchsorted(lines, s.train_lines), np.searchsorted(lines, s.eval_lines)
        for m in ((0.5, 2.0) if stage == "inner" else (chosen[(r, k)][0],)):
            mam += [f"{r},{k},{j},mamdani,{m:g},{v},{x:.17g}" for v, x in zip(s.eval_lines, infer(firing_strengths(X[ev]), labels[(r, k, j, m)]))]
        for e in ((10, 50) if stage == "inner" else (chosen[(r, k)][1],)):
            b = 2 if e == 10 else 3
            g = np.array([27.5, b, 25, 27.5, b, 80, 45, b, 40, 45, b, 130, 3.25, b, 0, 3.25, b, 6.5])
            N = normalised(X[tr], g)
            c = np.linalg.solve(N.T @ N + 1e-6 * np.eye(32), N.T @ y[tr])
            p = normalised(X[ev], g) @ c
            anf += [f"{r},{k},{j},anfis,{e},{v},{x:.17g}" for v, x in zip(s.eval_lines, p)]
            models.append(f"{r},{k},{j},{e}," + ",".join(f"{v:.17g}" for v in [*g, *c]))
            diag.append(f"{r},{k},{j},{e},{len(tr)},{len(ev)},0,0,{int(((p < 0) | (p > 1)).sum())},{100 * p.min():.17g},{100 * p.max():.17g},{np.abs(c).max():.17g},{np.linalg.matrix_rank(N)},{np.linalg.cond(N):.17g},0.3,0.3,{e}")
    head = "repeat,outer_fold,inner_fold,"
    n = "n_eval" if stage == "inner" else "n_test"
    for name, h, rows in ((f"mamdani_{stage}", head + "model,candidate,line,score", mam), (f"anfis_{stage}", head + "model,candidate,line,score", anf),
                          (f"anfis_{stage}_models", head + "epochs," + ",".join([f"g{i}" for i in range(1, 19)] + [f"c{i}" for i in range(1, 33)]), models),
                          (f"anfis_{stage}_diagnostics", head + f"epochs,n_train,{n},warnings,nonfinite_scores,scores_outside_0_100,min_score_100,max_score_100,max_abs_constant,rank,condition,first_training_error,last_training_error,epochs_run", diag),
                          ("matlab_info", "item,value", [f"matlab,{FROZEN['matlab']}", f"fuzzy_logic_toolbox,{FROZEN['fuzzy_logic_toolbox']}", "complete,yes"])):
        (Path(out) / f"{name}.csv").write_text("\n".join([h, *rows]) + "\n")
    return 0, "STAND-IN, not MATLAB\n"


def standin_inner(inputs, rules, folds, out):
    return standin_run(inputs, rules, folds, out, "inner")


def standin_outer(inputs, rules, folds, selection, out):
    return standin_run(inputs, rules, folds, out, "outer", {(r.repeat, r.outer_fold): (float(r.m), int(r.epochs)) for r in original_read_csv(selection).itertuples()})


def standin_grid(axes, tables, op, out, fault=None):
    """Reads the two exchange files like matlab/score_grid.m; own firing strengths, inference from the Stage 3 review script."""
    a, t = original_read_csv(axes), original_read_csv(tables)
    v = [a[a.variable == n].sort_values("point")["value"].to_numpy() for n in I.INPUTS]
    X = np.stack([g.ravel() for g in np.meshgrid(*v, indexing="ij")], 1)
    mu = [np.stack([np.interp(X[:, j], *shape) for shape in s], 1) for j, s in enumerate(SHAPES)]
    W = None
    S = []
    for i in range(1, t["table"].max() + 1):
        g = t[t["table"] == i].sort_values("rule")
        if W is None:
            parts = [mu[j][:, g[c].to_numpy() - 1] for j, c in enumerate(P.MF_COLUMNS)]
            W = functools.reduce(np.minimum if op == "min" else np.multiply, parts)
        S.append(mamdani_from_firing(W, g["out_mf"].to_numpy() - 1, product=op == "prod"))
    S = np.array(S)
    info = {"matlab": FROZEN["matlab"], "fuzzy_logic_toolbox": FROZEN["fuzzy_logic_toolbox"], "operator": op, "tables": len(S), "points": len(X), "warnings": 0, "complete": "yes"}
    if fault == "error":
        (Path(out) / "matlab_error.txt").write_text("stopped at: table 3\n\ninvalid Mamdani score\n")
        return 1, "STOPPED at: table 3\n"
    if fault == "nan":
        S[4, 77] = np.nan
    if fault == "one score":
        S[4, 77] += 1e-5
    if fault == "tables swapped":
        i = next(i for i in range(2, len(S)) if not np.allclose(S[1], S[i]))
        S[[1, i]] = S[[i, 1]]
    if fault == "warning recorded":
        info["warnings"] = 1
    if fault == "other operator":
        info["operator"] = "prod"
    if fault == "other version":
        info["matlab"] = "25.1"
    (S[:-1] if fault == "short file" else S).astype("<f8").tofile(Path(out) / "scores.bin")
    (Path(out) / "matlab_info.csv").write_text("item,value\n" + "".join(f"{k},{v}\n" for k, v in info.items()))
    return 0, ("Warning: something\n" if fault == "warning printed" else "") + "STAND-IN, not MATLAB\n"


SHAPES = [[((45, 55), (1, 0)), ((45, 55, 65, 75), (0, 1, 1, 0)), ((65, 75), (0, 1))], [((0.4, 0.6), (1, 0)), ((0.4, 0.6), (0, 1))],
          [((65, 75), (1, 0)), ((65, 75, 80, 90), (0, 1, 1, 0)), ((80, 90), (0, 1))], [((0.5, 1.5), (1, 0)), ((0.5, 1.5, 2.5), (0, 1, 0)), ((1.5, 2.5), (0, 1))],
          [((0.4, 0.6), (1, 0)), ((0.4, 0.6), (0, 1))]]

print("Stage 5.7 package 1 tests: synthetic records and tables only, MATLAB not started (Python stand-ins)")
print("1. synthetic results in the format of steps 5.5 and 5.6, seed 51")
d = original_read_csv(ROOT / "matlab/fixtures/k19_impact_data.csv")
d = d[(d.seed == 51) & (d.kind == "normal")]
X, y, lines = d[list(I.INPUTS)].to_numpy(float), d["y"].to_numpy(int), d["line"].to_numpy(int)
job = RuleGenerationJob(X, y, lines, FINAL_MF)
run_consumer(PLAN, job)
RULES = TMP / "rules.csv"
write_rule_tables(job.tables, RULES)
I.call_matlab, R.call_matlab = standin_inner, standin_outer
SEL = I.execute(X, y, lines, "synthetic", RULES, R.FOLDS, TMP / "inner", lambda s: None)
LOCK = TMP / "inner/selection_locked.json"
R.execute(X, y, lines, "synthetic", RULES, R.FOLDS, LOCK, sha256_file(LOCK), TMP / "outer", lambda s: None)
check("synthetic lock file and outer results written", len(SEL) == 51 and (TMP / "outer/manifest.json").exists(), str({m: pd.Series([SEL[b][m]["candidate"] for b in SEL]).value_counts().to_dict() for m in ("mamdani", "anfis")}))


def forbidden(*a, **k):
    raise AssertionError("evaluate() computes p values and must not be called")


E.evaluate = R.E.evaluate = forbidden
P.call_matlab = standin_grid
OPENED.clear()
LOG = []
LOCK_SHA, MAN_SHA = sha256_file(LOCK), sha256_file(TMP / "outer/manifest.json")


def execute(out, log=lambda s: None, rules=RULES, outer=TMP / "outer", lock=LOCK):
    P.execute("synthetic", rules, lock, LOCK_SHA, outer, MAN_SHA, out, log)


execute(TMP / "a", LOG.append)
A = TMP / "a"
print("".join(f"    {s}\n" for s in LOG), end="")
files = sorted(p.relative_to(A).as_posix() for p in A.rglob("*") if p.is_file())
man = json.loads((A / "manifest.json").read_text())
check("all files written and hashed", set(files) == {*man["files_sha256"], "manifest.json"} and all(sha256_file(A / f) == h for f, h in man["files_sha256"].items()), f"{len(files)} files")
check("only synthetic tables were opened (no file of data/raw, data/rules or results)", OPENED and all(str(TMP) in p for p in OPENED), f"{len(OPENED)} files read")
heads = {c for f in files if f.endswith(".csv") for c in (A / f).read_text().splitlines()[0].split(",")}
check("no p value and no t statistic in any file; evaluate() not called", not heads & {"p", "t", "p_value", "df"} and man["p_values"] == "not computed" and man["folds_scored"] == 0)

print("2. A against a separate count in plain Python")
rows = list(csv.DictReader(open(RULES)))
stored = summary_frame(job.tables).set_index(["repeat", "outer_fold", "inner_fold", "m"])
got = {(int(r["repeat"]), int(r["outer_fold"])): r for r in csv.DictReader(open(A / "A_mamdani_folds.csv"))}
table = {}
for r in rows:
    if r["inner_fold"] == "0":
        table.setdefault((int(r["repeat"]), int(r["outer_fold"]), float(r["m"])), []).append(r)
scores = {}
for r in csv.DictReader(open(TMP / "outer/mamdani_outer.csv")):
    scores.setdefault((int(r["repeat"]), int(r["outer_fold"])), set()).add(round(float(r["score"]), 9))
bad = []
for b, r in got.items():
    m = float(SEL[b]["mamdani"]["candidate"])
    t = table[(*b, m)]
    S = [float(x["S"]) for x in t]
    want = [sum(x["label"] == v for x in t) for v in ("Low", "Medium", "High")] + [sum(v == 0 for v in S), sum(0 < v < 3 for v in S), sum(v >= 3 for v in S), sum(x["near_threshold"] == "1" for x in t), len(scores[b])]
    have = [int(r[c]) for c in ("rules_low", "rules_medium", "rules_high", "rules_empty", "rules_low_support", "rules_supported", "cells_near_threshold", "distinct_scores")]
    z = stored.loc[(*b, 0, m)]
    if want != have or float(r["m"]) != m or sum(have[:3]) != 108 or sum(have[3:6]) != 108 or have[:5:4][0] != z.n_low or (have[1], have[2], have[3], have[5]) != (z.n_medium, z.n_high, z.empty_cells, z.supported_cells):
        bad.append(b)
check("50 outer blocks: labels, empty, low-support and supported rules, distinct scores; same as the table summary", not bad and len(got) == 50, str(bad[:3]) if bad else "")
check("the final-model block is not in A", (0, 0) not in got and all(len(original_read_csv(A / f)) == 50 and (original_read_csv(A / f)["repeat"] > 0).all() for f in ("A_mamdani_folds.csv", "A_anfis_folds.csv", "A_logreg_folds.csv")))
z = original_read_csv(TMP / "outer/anfis_outer.csv")
w = original_read_csv(A / "A_anfis_folds.csv")
out = z.assign(o=(z.score < 0) | (z.score > 1)).groupby(["repeat", "outer_fold"])["o"].agg(["sum", "size"]).reset_index()
check("ANFIS: epochs of the lock file, share outside 0-100", (w.scores_outside_0_100.to_numpy() == out["sum"].to_numpy()).all() and np.allclose(w.share_outside_0_100, out["sum"] / out["size"]) and w.scores_outside_0_100.sum() > 0
      and all(str(r.epochs) == SEL[(r.repeat, r.outer_fold)]["anfis"]["candidate"] for r in w.itertuples()), f"{w.scores_outside_0_100.sum()} of 3030 stand-in scores outside")
lr = list(csv.DictReader(open(TMP / "outer/logreg_outer_models.csv")))
ok = True
for r in csv.DictReader(open(A / "A_logreg_coefficients.csv")):
    v = sorted(float(x[r["input"]]) for x in lr)
    mean = math.fsum(v) / 50
    ok &= (int(r["folds_positive"]), int(r["folds_negative"]), int(r["folds_zero"])) == (sum(x > 0 for x in v), sum(x < 0 for x in v), 0) and np.allclose(
        [float(r[c]) for c in P.STATISTICS], [v[0], (v[24] + v[25]) / 2, v[-1], mean, math.sqrt(math.fsum((x - mean) ** 2 for x in v) / 49)], rtol=1e-12)
check("logistic regression: direction counts and spread of 5 coefficients", ok)
c = json.loads((A / "A_common.json").read_text())
check("common counts", c["records"] == 303 and c["records_rejected"] == 0 and sum(c["selected"]["mamdani_m"].values()) == sum(c["selected"]["anfis_epochs"].values()) == 50 and c["anfis"]["trainings"] == c["logreg"]["fits"] == 50)

print("3. B: known answers for the measures")
G, shape = P.grid()
idx = np.stack(np.unravel_index(np.arange(len(G)), shape), 1)
base = (idx[:, 0] - idx[:, 2] + idx[:, 3] + idx[:, 4]).astype(float)
r = monotonicity(base, shape)
check("grid 34 x 2 x 37 x 27 x 2 = 135,864 points, 462,824 pairs", len(G) == 135864 and r["pairs"] == 462824 == sum(len(G) // shape[j] * (shape[j] - 1) for j in (0, 2, 3, 4)))
check("scores that follow every risk direction: no violation", r["violating_pairs"] == 0 and r["max_drop"] == 0)
dip = base.copy()
dip[np.ravel_multi_index((10, 1, 20, 12, 1), shape)] -= 2.5
r = monotonicity(dip, shape)
check("one point lowered by 2.5: exactly 4 violating pairs, step and drop 1.5", (r["violating_pairs"], r["max_step"], r["max_drop"]) == (4, 1.5, 1.5))
r = monotonicity(-base, shape)
check("reversed scores: every pair violates, largest step 1, largest drop 36", (r["share"], r["max_step"], r["max_drop"]) == (1.0, 1.0, 36.0))
check("a difference between the two cp values is not a violation", monotonicity(base - 50 * idx[:, 1], shape)["violating_pairs"] == 0)
check("changes up to 1e-9 are not counted", monotonicity(-1e-10 * idx[:, 0], shape)["violating_pairs"] == 0)
check("a table with only Medium rules gives a constant score of 50", np.ptp(infer(firing_strengths(G), np.ones(108, int))) < 1e-12 and abs(infer(firing_strengths(G[:1]), np.ones(108, int))[0] - 50) < 1e-9)

print("4. B: synthetic tables")
t = original_read_csv(A / "B_tables.csv")
check("51 tables: the final-model table (m of the lock file) and 50 outer tables", len(t) == 51 and t.role.value_counts().to_dict() == {"outer block": 50, "final model": 1} and t.iloc[0].role == "final model"
      and all(f"{r.m:g}" == SEL[(r.repeat, r.outer_fold)]["mamdani"]["candidate"] for r in t.itertuples()) and (t.operator == "min").all())


def plain(s):
    """violating pairs, largest step, largest cumulative drop: loops over single lines of the grid"""
    s, n, step, drop = s.reshape(shape).tolist(), 0, 0.0, 0.0
    for axis, sign in ((0, 1), (2, -1), (3, 1), (4, 1)):
        others = [range(shape[j]) for j in range(5) if j != axis]
        for a in others[0]:
            for b in others[1]:
                for c in others[2]:
                    for e in others[3]:
                        line = []
                        for q in range(shape[axis]):
                            i = [a, b, c, e]
                            i.insert(axis, q)
                            line.append(s[i[0]][i[1]][i[2]][i[3]][i[4]])
                        if sign < 0:
                            line.reverse()
                        top = line[0]
                        for u, v in zip(line, line[1:]):
                            n += u - v > 1e-9
                            step = max(step, u - v)
                            top = max(top, v)
                            drop = max(drop, top - v)
    return n, step, drop


tables = P.selected_tables(RULES, SEL)
W = firing_strengths(G)
ok, ok3 = [], []
for r in t.itertuples():
    s = infer(W, tables[(r.repeat, r.outer_fold)]["out_mf"].to_numpy() - 1)
    ok3.append(np.allclose((r.share, r.max_step, r.max_drop), mono3(s, shape), atol=1e-9))
    if r.Index in (0, 1, 25, 50):
        n, step, drop = plain(s)
        ok.append(n == r.violating_pairs and abs(step - r.max_step) < 1e-9 and abs(drop - r.max_drop) < 1e-9)
check("violations, step and drop equal a plain loop over every grid line (4 tables)", len(ok) == 4 and all(ok))
check("and equal the Stage 3 review function (51 tables)", all(ok3), f"final-model table: {100 * t.share[0]:.2f}% of pairs, largest drop {t.max_drop[0]:.2f} points (synthetic)")
m = original_read_csv(A / "B_summary_outer_blocks.csv").set_index("measure")
f = t[t.role == "outer block"]
check("summary covers the 50 outer tables only", (m.tables == 50).all() and (m.tables_with_violation == (f.violating_pairs > 0).sum()).all() and all(np.isclose(m.loc[q, "median"], f[q].median()) and np.isclose(m.loc[q, "max"], f[q].max()) for q in m.index))
raw = {r.scores_file: np.frombuffer((A / r.scores_file).read_bytes(), "<f8") for r in t.itertuples()}
total = sum((A / f).stat().st_size for f in raw)
check("raw scores kept: 51 files of 135,864 finite values, hash in B_tables.csv and in the manifest", len(raw) == 51 and all(len(s) == 135864 and np.isfinite(s).all() for s in raw.values())
      and sorted(raw) == [f for f in files if f.endswith(".bin")] and all(sha256_file(A / r.scores_file) == r.scores_sha256 == man["files_sha256"][r.scores_file] and r.scores_bytes == 1086912 for r in t.itertuples()), f"{total:,} bytes")
check("measures recomputed from the stored raw files equal B_tables.csv", all((q["violating_pairs"], q["share"], q["max_step"], q["max_drop"]) == (r.violating_pairs, r.share, r.max_step, r.max_drop) for r in t.itertuples() for q in [monotonicity(raw[r.scores_file], shape)]))


def rule_text(b):
    g = sorted(table[(*b, float(SEL[b]["mamdani"]["candidate"]))], key=lambda x: int(x["rule"]))
    cols = ["rule", "age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf", "out_mf"]
    return ("\n".join([",".join(cols), *(",".join(x[c] for c in cols) for x in g)]) + "\n").encode()


table |= {(0, 0, v): [r for r in rows if r["repeat"] == r["outer_fold"] == r["inner_fold"] == "0" and float(r["m"]) == v] for v in (0.5, 2.0)}
check("rule table hash of each raw file, recomputed from the rule file in plain Python", all(hashlib.sha256(rule_text((r.repeat, r.outer_fold))).hexdigest() == r.rule_table_sha256 for r in t.itertuples()))
check("grid axes kept with the raw scores", [len(g) for _, g in original_read_csv(A / "B_grid_axes.csv").groupby("variable", sort=False)] == list(shape))
p, _ = P.grid_monotonicity({b: tables[b] for b in list(tables)[:3]}, lambda s: None, op="prod")
check("the same code accepts the product operator (needed later for analysis C; not part of package 1)", b",prod," in p["B_tables.csv"] and sha256_file(A / "B_tables.csv") == man["files_sha256"]["B_tables.csv"])

print("5. repeated run")
execute(TMP / "b")
check("byte-identical files", files == sorted(q.relative_to(TMP / "b").as_posix() for q in (TMP / "b").rglob("*") if q.is_file()) and all((A / n).read_bytes() == (TMP / "b" / n).read_bytes() for n in files), f"{len(files)} files")

print("6. problems stop the run and leave no result file")
for fault, text in (("error", "stopped at: table 3"), ("nan", "invalid Mamdani score"), ("short file", "not complete"), ("one score", "scores differ"), ("tables swapped", "scores differ"),
                    ("other operator", "another operator"), ("other version", "version differs"),
                    ("warning printed", "printed a warning"), ("warning recorded", "not complete")):
    P.call_matlab = functools.partial(standin_grid, fault=fault)
    q = message(lambda: execute(TMP / "x"), I.RunStopped)
    check(f"MATLAB side: {fault}", text in q and not (TMP / "x").exists())
P.call_matlab = standin_grid


def damaged(name, change):
    """The change must stop the complete run by its hash, and analysis A alone by its own comparison (text returned)."""
    folder = TMP / "damaged"
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(TMP / "outer", folder)
    change(original_read_csv(folder / name, dtype={"candidate": str})).to_csv(folder / name, index=False)
    q = message(lambda: execute(TMP / "x", outer=folder), I.RunStopped)
    return message(lambda: P.fold_diagnostics(tables, SEL, folder), I.RunStopped) if f"changed: ['{name}']" in q and not (TMP / "x").exists() else ""


z = original_read_csv(TMP / "outer/mamdani_outer.csv")
twin = z[z.duplicated(["repeat", "outer_fold", "score"], keep=False)].index[0]
single = z[~z.assign(score=z.score.round(9)).duplicated(["repeat", "outer_fold", "score"], keep=False)].index[0]


check("outer scores without one block", "different blocks" in damaged("mamdani_outer.csv", lambda d: d[~((d.repeat == 3) & (d.outer_fold == 2))]))
check("a changed Mamdani score (one of several equal scores): hash and own comparison", "distinct scores differs" in damaged("mamdani_outer.csv", lambda d: d.assign(score=d.score.where(d.index != twin, 33.333))))
damaged("mamdani_outer.csv", lambda d: d.assign(score=d.score.where(d.index != single, 33.333)))
check("a changed Mamdani score that keeps the number of distinct scores: stopped by the hash", "mamdani_outer.csv" in message(lambda: execute(TMP / "x", outer=TMP / "damaged"), I.RunStopped) and not (TMP / "x").exists())
check("a changed ANFIS score", "outside 0-100 differ" in damaged("anfis_outer.csv", lambda d: d.assign(score=d.score.where(d.index != d.score.sub(0.5).abs().idxmin(), 7.0))))
check("epochs that are not the locked ones", "epochs differ" in damaged("anfis_outer_diagnostics.csv", lambda d: d.assign(epochs=60 - d.epochs)))
check("a logistic fit that did not converge", "did not converge" in damaged("logreg_outer_models.csv", lambda d: d.assign(score_equation_residual=1e-3)))
t0 = original_read_csv(RULES)
m1 = float(SEL[(1, 1)]["mamdani"]["candidate"])
for name, d0, text in (("missing rule table", t0[~((t0.repeat == 1) & (t0.outer_fold == 1) & (t0.inner_fold == 0) & (t0.m == m1))], "missing or not complete"),
                       ("rule table without one rule", t0[~((t0.repeat == 1) & (t0.outer_fold == 1) & (t0.inner_fold == 0) & (t0.rule == 7))], "missing or not complete"),
                       ("another rule order", t0.assign(age_mf=t0.ex_mf), "another rule order")):
    d0.to_csv(TMP / "bad_rules.csv", index=False)
    check(name + ": hash and own comparison", text in message(lambda: P.selected_tables(TMP / "bad_rules.csv", SEL), I.RunStopped) and "other rule tables" in message(lambda: execute(TMP / "x", rules=TMP / "bad_rules.csv"), I.RunStopped) and not (TMP / "x").exists())
check("lock file without one block", "instead of 50" in message(lambda: P.selected_tables(RULES, {b: v for b, v in SEL.items() if b != (4, 4)}), I.RunStopped))
(TMP / "lock2.json").write_bytes(LOCK.read_bytes().replace(b'"candidate": "2"', b'"candidate": "0.5"', 1))
check("a changed lock file is refused", "changed after it was locked" in message(lambda: execute(TMP / "x", lock=TMP / "lock2.json")) and not (TMP / "x").exists())
check("an existing output folder is refused", "only once" in message(lambda: execute(A), I.RunStopped))

print("7. guards of the real run (the real tables are not opened)")
OPENED.clear()
argv, real_out = sys.argv, P.OUT
P.OUT = TMP / "real_out"
for args in ([], ["--approved", "yes"]):
    sys.argv = ["run_package1.py", *args]
    check(f"no valid approval date {args}: refused", P.main() == 2 and not P.OUT.exists())
keep, P.PROTOCOL_SHA256 = P.PROTOCOL_SHA256, "0" * 64
sys.argv = ["run_package1.py", "--approved", "2000-01-01"]
check("another protocol text: stopped before any table is read", "differs from the approved version" in message(P.main, I.RunStopped) and (P.OUT / "FAILED.txt").exists() and not OPENED)
P.PROTOCOL_SHA256, P.OUT, sys.argv = keep, real_out, argv
check("the protocol file is the approved version 1.1", sha256_file(P.PROTOCOL) == P.PROTOCOL_SHA256)
folder = TMP / "outer_copy"
shutil.copytree(TMP / "outer", folder)
h = sha256_file(folder / "manifest.json")
n = P.verify_outer(folder, h)
(folder / "metrics_folds.csv").write_bytes((folder / "metrics_folds.csv").read_bytes() + b"\n")
check("a changed file or manifest of step 5.6 is detected", n == 16 and "metrics_folds.csv" in message(lambda: P.verify_outer(folder, h), I.RunStopped) and "manifest" in message(lambda: P.verify_outer(folder, "0" * 64), I.RunStopped))
check("frozen files unchanged; no real result of step 5.7 exists", I.verify_frozen() == 67 and not (ROOT / "results/stage5_7").exists())

shutil.rmtree(TMP)
print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed" + ("" if all(RESULTS) else " - NOT ALL PASSED"))
print("matlab/score_grid.m: NOT EXECUTED, not verified by these tests")
sys.exit(0 if all(RESULTS) else 1)
