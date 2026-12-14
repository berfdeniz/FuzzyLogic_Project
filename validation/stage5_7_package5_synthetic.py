"""Stage 5.7, package 5: tests of pipeline/run_package5.py and pipeline/rules216.py (analysis G, 216 rules).

Synthetic records and rule tables only. MATLAB IS NOT STARTED: a labelled Python stand-in writes files of the same
format, so these tests do not verify a MATLAB file; validation/stage5_7_package45_matlab_synthetic.py does.
"""
import functools
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_7_package45_tools as K
import stage5_7_synthetic_tools as T
from stage5_7_synthetic_tools import E, I, P1, R, ROOT

from pipeline import rules216 as G
from pipeline import run_package5 as P5
from pipeline import variant_measures as M
from pipeline.data import sha256_file
from pipeline.folds import FoldPlan
from pipeline.mf import BINARY_TRAP, trapmf

RESULTS, OPENED, CALLS = [], [], []
TMP = Path(tempfile.mkdtemp(prefix="stage5_7_5_"))


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def message(fn, exc=Exception):
    try:
        fn()
    except exc as e:
        return f"{type(e).__name__}: {e}"
    return ""


def forbidden(*a, **k):
    raise AssertionError("not allowed in these tests")


def recorded(path, *a, **k):
    OPENED.append(str(path))
    return T.read_csv(path, *a, **k)


def standin(inputs, rules, folds, jobs, out, fault=None, stage=None):
    """Stands in for matlab/score_mamdani216.m. fault: a defect, applied only in the given stage."""
    x, q = T.read_csv(inputs), T.read_csv(jobs)
    here = "inner" if (q.inner_fold > 0).all() else "outer" if (q.inner_fold == 0).all() else "mixed"
    CALLS.append((here, x, q, [p.parent.name for p in TMP.glob("*/selection_locked.json")]))
    fault = fault if stage == here else None
    W, lines = K.firing(x[P5.INPUTS4].to_numpy(float), 4), x["line"].to_numpy()
    labels = {k: g.sort_values("rule")["out_mf"].to_numpy() for k, g in T.read_csv(rules).groupby(["repeat", "outer_fold", "inner_fold", "m"])}
    ev = {s.key: s.eval_lines for s in FoldPlan(T.read_csv(folds)).splits()}
    rows = [[r, k, j, f"{m:g}", v, s] for r, k, j, m in q.itertuples(index=False, name=None) for v, s in zip(ev[(r, k, j)], K.scores(W[np.searchsorted(lines, ev[(r, k, j)])], labels[(r, k, j, m)]))]
    info = {"matlab": T.FROZEN["matlab"], "fuzzy_logic_toolbox": T.FROZEN["fuzzy_logic_toolbox"], "rules": 216, "jobs": len(q), "scores": len(rows), "warnings": 0, "complete": "yes"}
    if fault == "error":
        (Path(out) / "matlab_error.txt").write_text("stopped at: repeat 3, outer fold 2\n\ninvalid Mamdani score\n")
        return 1, "STOPPED\n"
    if fault == "nan":
        rows[77][5] = float("nan")
    if fault == "one score":
        rows[77][5] += 1e-5
    if fault == "row missing":
        rows.pop(77)
    if fault == "split tie":
        first = {}
        for i, v in enumerate(rows):
            if first.setdefault((*v[:4], round(v[5], 9)), i) != i:
                rows[i][5] += 6e-9
                break
    info.update({"other version": {"matlab": "25.1"}, "108 rules": {"rules": 108}, "warning recorded": {"warnings": 1}}.get(fault, {}))
    (Path(out) / "scores.csv").write_text("repeat,outer_fold,inner_fold,model,candidate,line,score\n" + "".join(f"{r},{k},{j},mamdani,{m},{v},{s:.17g}\n" for r, k, j, m, v, s in rows))
    (Path(out) / "matlab_info.csv").write_text("item,value\n" + "".join(f"{a},{b}\n" for a, b in info.items()))
    return 0, ("Warning: something\n" if fault == "warning printed" else "") + "STAND-IN, not MATLAB\n"


print("Stage 5.7 package 5 tests: synthetic records and tables only, MATLAB not started (Python stand-in)")
(X, y, lines), S = T.main_results(53, TMP)
SRC = M.Sources(S.rules, S.folds, TMP / "inner", sha256_file(TMP / "inner/manifest.json"), TMP / "outer", sha256_file(TMP / "outer/manifest.json"))
cp = np.where(X[:, 1] == 1, 4, np.random.default_rng(53).choice([1, 2, 3], len(X), p=[0.15, 0.3, 0.55])).astype(float)
outcome = dict(zip(lines.tolist(), y.tolist()))
MAIN = {b: v for b, v in K.lock(SRC.lock).items() if b != (0, 0)}
E.evaluate = R.E.evaluate = M.load_cleveland = forbidden
pd.read_csv = recorded
P5.call_matlab = standin


def run(out, log=lambda s: None, src=SRC, X=X, cp=cp):
    return P5.execute(X, cp, y, lines, "synthetic", src, out, log)


print("1. the 216-rule system")
check("216 rules, first input slowest; 540 neighbouring pairs, none between the categories", np.array_equal(np.array(G.CELLS), K.cells(4)) and sorted(map(tuple, G.EDGES)) == sorted(K.pairs(4)) and len(G.EDGES) == 540 and len(K.pairs(2)) == 270)
check("each category belongs to exactly one set with degree 1", np.array_equal(np.array([trapmf(np.arange(1, 5.0), *p) for p in G.CP_SETS]), np.eye(4)) and len(BINARY_TRAP) == 2)
rng = np.random.default_rng(1)
Z = np.c_[rng.uniform(25, 80, 3000), rng.integers(1, 5, 3000), rng.uniform(40, 130, 3000), rng.uniform(0, 6.5, 3000), rng.integers(0, 2, 3000)]
lab = rng.integers(0, 3, 216)
check("firing strengths and scores of 3,000 random inputs against a separate inference", np.abs(G.firing(Z) - K.firing(Z, 4)).max() < 1e-12 and np.abs(G.infer(G.firing(Z), lab) - K.scores(K.firing(Z, 4), lab + 1)).max() < 1e-9)
check("faulty values refused: cp 0, 5, 2.5, missing; label 3", all("ValueError" in message(lambda v=v: G.firing(np.array([[50, v, 80, 1, 0.0]]))) for v in (0, 5, 2.5, np.nan)) and "ValueError" in message(lambda: G.infer(G.firing(Z), np.full(216, 3))))

print("2. complete analysis")
CALLS.clear()
LOG = []
A = TMP / "G"
run(A, LOG.append)
man = json.loads((A / "manifest.json").read_text())
check("all files written and hashed; no p value", {p.name for p in A.iterdir()} == {*man["files_sha256"], "manifest.json"} and all(sha256_file(A / f) == h for f, h in man["files_sha256"].items()) and man["p_values"] == "not computed", f"{len(man['files_sha256']) + 1} files")
check("no column with a p or t value", not {c for f in A.glob("*.csv") for c in f.read_text().splitlines()[0].split(",")} & {"p", "t", "p_value", "df"})
check("two MATLAB runs: 500 inner jobs and 50 outer jobs, each test fold once; inputs without the outcome", [c[0] for c in CALLS] == ["inner", "outer"] and [len(c[2]) for c in CALLS] == [500, 50] and len(CALLS[1][2][["repeat", "outer_fold"]].drop_duplicates()) == 50 and all(list(c[1].columns) == ["line", *P5.INPUTS4] for c in CALLS))
check("only the chest pain column differs from the main inputs", np.array_equal(CALLS[0][1]["cp"], cp) and np.array_equal(CALLS[0][1][["age", "hr_pct", "oldpeak", "exang"]], np.delete(X, 1, 1)))
check("the selection is locked after the inner run and before the outer run", "G" not in CALLS[0][3] and "G" in CALLS[1][3])
X4 = X.copy()
X4[:, 1] = cp
W = K.firing(X4, 4)
index = {v: i for i, v in enumerate(lines.tolist())}
role, tab = {}, {}
for r in K.rd(SRC.folds):
    role.setdefault(K.block(r), {})[int(r["line"])] = (r["set"], int(r["inner_fold"]))
for r in K.rd(A / "G_rule_tables.csv"):
    tab.setdefault((*K.block(r), int(r["inner_fold"]), float(r["m"])), []).append(r)
gap, good = 0.0, all(len(t) == 216 for t in tab.values())
some = sorted(tab)[::25]
for k in some:
    i = [index[v] for v, (s, f) in sorted(role[k[:2]].items()) if s == "train" and f != k[2]]
    SS, p, q = K.table(W[i], y[i].astype(float), k[3], 4)
    t = tab[k]
    gap = max(gap, np.abs(SS - [float(r["S"]) for r in t]).max(), np.abs(p - [float(r["p_tilde"]) for r in t]).max(), np.abs(q - [float(r["p_star"]) for r in t]).max())
    good &= all(int(r["out_mf"]) == (1 if a < 0.35 else 3 if a > 0.65 else 2) or min(abs(a - 0.35), abs(a - 0.65)) < 1e-6 for r, a in zip(t, q)) and all(int(r["n_train"]) == len(i) for r in t)
check(f"600 tables of 216 rules; {len(some)} of them made again with another isotonic solver", len(tab) == 600 and good and gap < 1e-6, f"largest difference {gap:.1e}")
sup = K.rd(A / "G_support.csv")
old = {}
for r in K.rd(SRC.rules):
    if r["inner_fold"] == "0" and r["m"] == "2" or r["m"] == "2.0" and r["inner_fold"] == "0":
        old.setdefault(K.block(r), []).append(float(r["S"]))
ok = len(sup) == 50
for r in sup:
    s, s0 = [(float(v["S"]), v["cp_mf"]) for v in tab[(*K.block(r), 0, 2.0)]], old[K.block(r)]
    ok &= (int(r["empty"]), int(r["supported"]), int(r["empty_main"]), int(r["supported_main"])) == (sum(v == 0 for v, _ in s), sum(v >= 3 for v, _ in s), sum(v == 0 for v in s0), sum(v >= 3 for v in s0)) and [int(r[f"supported_cp{c}"]) for c in (1, 2, 3, 4)] == [sum(v >= 3 and d == str(c) for v, d in s) for c in (1, 2, 3, 4)]
check("data support of 50 training sets counted again", ok)
inn, out = K.rd(A / "G_inner_scores.csv"), K.rd(A / "G_outer_scores.csv")
worst = 0.0
for part in (inn, out):
    h = {}
    for r in part:
        h.setdefault((*K.block(r), int(r["inner_fold"]), float(r["candidate"])), []).append((index[int(r["line"])], float(r["score"])))
    worst = max(worst, max(np.abs(K.scores(W[[i for i, _ in v]], np.array([int(r["out_mf"]) for r in tab[k]])) - [s for _, s in v]).max() for k, v in h.items()))
check("27,270 scores with the stored tables", len(inn) == 24240 and len(out) == 3030 and worst < 1e-9, f"largest difference {worst:.1e}")
L = K.lock(A / "selection_locked.json")
check("m and threshold of 50 blocks chosen again in plain Python", {b: v["mamdani"] for b, v in L.items()} == K.choose(inn, outcome, 1, "2"))
wrong, fig = K.check_measures(A, "G", {"mamdani": out}, L, MAIN, SRC.outer, outcome, {"mamdani": 1})
check("all measures recomputed", not wrong, str(wrong[:3]) if wrong else f"synthetic, not a finding: {fig}")
_, text = run(TMP / "G0", cp=np.where(X[:, 1] == 1, 4.0, 3.0))
d = K.rd(TMP / "G0/G_auc_differences.csv")[0]
check("null test: with two categories only the main analysis comes out again", text["mamdani"]["classes"]["predictions_changed"] == 0 == text["mamdani"]["selection"]["blocks_with_another_candidate"] and text["mamdani"]["selection"]["threshold_absolute_difference"]["max"] == 0 == float(d["largest_absolute_fold_difference"]))
run(TMP / "G1")
check("second run: byte-identical files", all((A / p.name).read_bytes() == p.read_bytes() for p in (TMP / "G1").iterdir()) and len(list(A.iterdir())) == len(list((TMP / "G1").iterdir())))
check("only synthetic files and the saved fold plan were read", {p for p in OPENED if str(ROOT) in p} <= {str(R.FOLDS)} and not any("data/raw" in p for p in OPENED))

print("3. problems stop the run; nothing after the problem is written")
N = TMP / "now"
tables = P5.G.rule_tables
saved = tables(M.V.outer_plan(SRC.folds), X4, y, lines)
P5.G.rule_tables = lambda *a: saved.copy()


def stopped(fn):
    q = message(fn)
    left = {p.name for p in N.iterdir()} if N.exists() else set()
    shutil.rmtree(N, ignore_errors=True)
    return q, left


for stage in ("inner", "outer"):
    for fault, reason in (("error", "stopped at: repeat 3"), ("nan", "NaN"), ("row missing", "1 expected rows missing"), ("one score", "scores differ by"), ("split tie", "rounding stop rule"), ("other version", "version differs"),
                          ("108 rules", "another rule base"), ("warning recorded", "not complete"), ("warning printed", "printed a warning")):
        P5.call_matlab = functools.partial(standin, fault=fault, stage=stage)
        q, left = stopped(lambda: run(N))
        ok = reason in q and not left & {"G_outer_scores.csv", "G_folds.csv", "manifest.json"} and ("selection_locked.json" in left) == (stage == "outer")
        check(f"{stage} run, {fault}", ok, "" if ok else q[:200])
P5.call_matlab = standin
P5.G.rule_tables = tables
n = len(CALLS)
for name, value in (("category 5", 5.0), ("missing category", np.nan), ("category against the binary input", 4.0 if cp[7] != 4 else 1.0)):
    c = cp.copy()
    c[7] = value
    q, left = stopped(lambda: run(N, cp=c))
    check(f"{name}: stopped before any table", "does not agree with the binary input" in q and not left, "" if "agree" in q else q[:200])
q, left = stopped(lambda: run(N, X=X + np.array([1.0, 0, 0, 0, 0])))
check("other records refused", "records differ" in q and not left)
check("an existing output folder is refused", "only once" in message(lambda: run(A)))
check("nothing was scored in these cases", len(CALLS) == n)

print("4. guards of the real run (no real record is opened)")
OPENED.clear()
argv, real_out = sys.argv, P5.OUT
P5.OUT = TMP / "real"
for args in ([], ["--approved", "yes"]):
    sys.argv = ["run_package5.py", *args]
    check(f"no valid approval date {args}: refused", P5.main() == 2 and not P5.OUT.exists())
sys.argv = ["run_package5.py", "--approved", "2000-01-01"]
keep, P1.PROTOCOL_SHA256 = P1.PROTOCOL_SHA256, "0" * 64
q = message(P5.main, I.RunStopped)
P1.PROTOCOL_SHA256 = keep
check("another protocol text: stopped before any record is read", "differs from the approved version" in q and str(ROOT) not in (P5.OUT / "FAILED.txt").read_text())
check("an existing result folder, also one of a failed run, blocks a second run", P5.main() == 1)
P5.OUT, sys.argv = real_out, argv
check("no real record was opened", not any("data/raw" in p for p in OPENED))
check("67 frozen files unchanged", I.verify_frozen() == 67)
shutil.rmtree(TMP)
print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed" + ("" if all(RESULTS) else " - NOT ALL PASSED"))
print("MATLAB files: NOT EXECUTED, not verified by these tests")
sys.exit(0 if all(RESULTS) else 1)
