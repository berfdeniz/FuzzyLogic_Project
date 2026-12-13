"""Stage 5.7, package 2: test of matlab/score_mamdani.m and of the complete analysis C with MATLAB. STARTS MATLAB.

Synthetic records and rule tables only (seed 52). The main analysis that C is compared with comes from Python stand-ins.
The test stops at the first problem. Faulty inputs and real MATLAB warnings are tried first, then the complete run.
"""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_7_synthetic_tools as T
from stage5_7_synthetic_tools import E, I, P1, P2, R, ROOT

from pipeline import variants as V
from pipeline.data import sha256_file
from pipeline.run_outer import table_bytes

COUNT = [0]
TMP = Path(tempfile.mkdtemp(prefix="stage5_7_2m_"))


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        print(f"\nSTOPPED at the first failed check, after {COUNT[0]} passed checks")
        sys.exit(1)
    COUNT[0] += 1


def forbidden(*a, **k):
    raise AssertionError("not allowed in this test")


print("Stage 5.7 package 2: matlab/score_mamdani.m and analysis C with MATLAB, synthetic records only")
(X, y, lines), SRC = T.main_results(52, TMP)
P2.load_cleveland = E.evaluate = R.E.evaluate = forbidden
check("67 frozen files unchanged before the run", I.verify_frozen() == 67)

print("1. faulty inputs: MATLAB must stop, name the reason and leave no score file")
x = pd.DataFrame(X, columns=list(I.INPUTS)).assign(line=lines)[["line", *I.INPUTS]]
rules = pd.read_csv(SRC.rules)
rules = rules[(rules.repeat == 1) & (rules.outer_fold == 1) & (rules.inner_fold <= 1)]
jobs = pd.DataFrame([(1, 1, 1, 0.5), (1, 1, 1, 2.0)], columns=V.JOB)


def run(x=x, rules=rules, jobs=jobs, op="prod"):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, t in (("x", x), ("rules", rules), ("jobs", jobs)):
            (tmp / f"{name}.csv").write_bytes(table_bytes(t))
        code, text = V.call_matlab(tmp / "x.csv", tmp / "rules.csv", SRC.folds, tmp / "jobs.csv", op, tmp)
        error = (tmp / "matlab_error.txt").read_text().strip().splitlines() if (tmp / "matlab_error.txt").exists() else []
        return code, text, error, (tmp / "scores.csv").exists() or (tmp / "matlab_info.csv").exists()


code, text, error, left = run()
check("correct input for comparison: complete", code == 0 and not error and left and "complete: 2 jobs" in text, text.strip().splitlines()[-1])


def job(*rows):
    return pd.DataFrame(list(rows), columns=V.JOB)


for name, reason, change in (
        ("outcome column handed over", "the line numbers and the five inputs only", {"x": x.assign(y=y)}),
        ("job of the final-model block", "the final-model block is not scored", {"jobs": job((0, 0, 1, 2.0))}),
        ("inner and outer jobs in one call", "must not be mixed", {"jobs": job((1, 1, 1, 2.0), (1, 1, 0, 2.0))}),
        ("one job twice", "a job is listed twice", {"jobs": job((1, 1, 1, 2.0), (1, 1, 1, 2.0))}),
        ("one outer test fold twice with different m", "an outer test fold is listed twice", {"jobs": job((1, 1, 0, 0.5), (1, 1, 0, 2.0))}),
        ("one rule missing", "rule table is missing or has another rule order", {"rules": rules[~((rules.inner_fold == 1) & (rules.rule == 7))]}),
        ("another rule order", "rule table is missing or has another rule order", {"rules": rules.assign(age_mf=rules.ex_mf)}),
        ("rule table of another training set", "belongs to another training set", {"rules": rules.assign(n_train=rules.n_train - 1)}),
        ("output label 4", "member", {"rules": rules.assign(out_mf=rules.out_mf.where(rules.rule != 5, 4))}),
        ("age 2000", "rejected by input validation", {"x": x.assign(age=x.age.where(x.line != 9, 2000.0))}),
        ("one record missing", "records that are not in the data", {"x": x[x.line != 9]}),
        ("unknown operator", "member", {"op": "max"})):
    code, text, error, left = run(**change)
    ok = code != 0 and error and reason in " ".join(error[1:]) and not left
    check(name, ok, f"{error[0]}; {' '.join(error[1:]).strip()[:90]}" if ok else f"exit {code}; {error}; {text[-500:]}")

print("2. a real MATLAB warning (a column name that readtable has to change)")
code, text, error, left = run(rules=rules.assign(**{"my note": 1}))
ok = code != 0 and "Warning:" in text and len(error) > 1 and error[1] == "score_mamdani:warning" and not left
check("score_mamdani.m stops", ok, f"{error[0]}; {' '.join(error[1:]).strip()[:120]}" if ok else f"exit {code}; {error}; {text[-500:]}")
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "axes.csv").write_bytes(P1.axes_bytes())
    g = rules[(rules.inner_fold == 0) & (rules.m == 2)]
    (tmp / "tables.csv").write_bytes(table_bytes(g[["rule", *P1.MF_COLUMNS, "out_mf"]].assign(table=1, **{"my note": 1})))
    code, text = P1.call_matlab(tmp / "axes.csv", tmp / "tables.csv", "min", tmp)
    error = (tmp / "matlab_error.txt").read_text().strip().splitlines() if (tmp / "matlab_error.txt").exists() else []
    ok = code != 0 and "Warning:" in text and len(error) > 1 and error[1] == "score_grid:warning" and not (tmp / "scores.bin").exists()
    check("score_grid.m of package 1 stops", ok, f"{error[0]}; {' '.join(error[1:]).strip()[:120]}" if ok else f"exit {code}; {error}; {text[-500:]}")

print("3. complete analysis C with MATLAB")
t0 = time.time()
A = TMP / "matlab"
SEL = P2.execute(X, y, lines, "synthetic", SRC, A, lambda s: print(f"    {s}", flush=True))
check("complete, MATLAB and toolbox version of the freeze", True, f"{time.time() - t0:.0f} s")
man = json.loads((A / "manifest.json").read_text())
t = pd.read_csv(A / "C_monotonicity_tables.csv")
check("MATLAB against Python at most 1e-6: grid, inner scores, outer scores", max(t.matlab_python_difference.max(), man["agreement"]["inner"], man["agreement"]["outer"]) <= 1e-6 and len(t) == 51,
      f"{t.matlab_python_difference.max():.2e}, {man['agreement']['inner']:.2e}, {man['agreement']['outer']:.2e}")
z = {s: pd.read_csv(A / f"C_{s}_scores.csv", dtype={"candidate": str}) for s in ("inner", "outer")}
labels, line = I.rule_labels(SRC.rules), dict(zip(lines.tolist(), range(len(lines))))
own = [np.abs(g["score"].to_numpy() - T.own_scores(X[[line[v] for v in g["line"]]], labels[(r, k, j, float(c))], "prod")).max() for d in z.values() for (r, k, j, c), g in d.groupby(["repeat", "outer_fold", "inner_fold", "candidate"])]
check("all 550 score sets against a separately written product inference", len(own) == 550 and max(own) <= 1e-6, f"largest difference {max(own):.2e}")
check("no NaN or Inf, scores from 0 to 100", all(np.isfinite(d.score).all() and d.score.between(0, 100).all() for d in z.values()), f"{len(z['inner']):,} inner and {len(z['outer']):,} outer scores")

print("4. the same analysis with the Python stand-ins, and a second MATLAB run of the score sets")
calls = V.call_matlab, P1.call_matlab
V.call_matlab, P1.call_matlab = T.standin_mamdani, T.standin_grid
B = TMP / "standin"
other = P2.execute(X, y, lines, "synthetic", SRC, B, lambda s: None)
V.call_matlab, P1.call_matlab = calls
check("same m and threshold in 50 blocks", {b: (v["mamdani"]["candidate"], v["mamdani"]["threshold"]) for b, v in SEL.items()} == {b: (v["mamdani"]["candidate"], v["mamdani"]["threshold"]) for b, v in other.items()})
same = ["C_folds.csv", "C_auc_difference.csv", "C_predictions.csv", "C_category_changes.json"]
check("byte-identical measures", all((A / f).read_bytes() == (B / f).read_bytes() for f in same), ", ".join(same))
u = pd.read_csv(B / "C_monotonicity_tables.csv")
check("same violating pairs, step and drop in 51 tables", t.violating_pairs.equals(u.violating_pairs) and np.abs(t.max_step - u.max_step).max() < 1e-9 and np.abs(t.max_drop - u.max_drop).max() < 1e-9)
rec, plan = E.Records(X, y, lines, "synthetic"), V.outer_plan(SRC.folds)
for stage, sel in (("inner", None), ("outer", SEL)):
    d, _, _ = V.matlab_scores(rec, plan, SRC.rules, SRC.folds, labels, "prod", lambda s: None, sel)
    check(f"second MATLAB run, {stage} scores: identical file", E.scores_csv_bytes(d) == (A / f"C_{stage}_scores.csv").read_bytes())

print("5. after the run")
check("67 frozen files unchanged; no real result of package 2 exists", I.verify_frozen() == 67 and not P2.OUT.exists())
check("stored results of package 1 unchanged", sha256_file(P1.OUT / "manifest.json") == P2.PACKAGE1_MANIFEST_SHA256)
shutil.rmtree(TMP)
print(f"\nall {COUNT[0]} checks passed")
