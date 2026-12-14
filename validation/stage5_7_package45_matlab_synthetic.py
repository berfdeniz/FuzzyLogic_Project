"""Stage 5.7, packages 4 and 5: test of matlab/score_mamdani216.m and of the complete analyses E, F and G with MATLAB.
STARTS MATLAB.

Synthetic records and rule tables only (seed 54). The main analysis is made here with MATLAB as well (the code of steps
5.5 and 5.6), so the null tests compare MATLAB with MATLAB. The test stops at the first problem.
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
import stage5_7_package45_tools as K
import stage5_7_synthetic_tools as T
from stage5_7_synthetic_tools import I, R, ROOT

from pipeline import rules216 as G
from pipeline import run_package4 as P4
from pipeline import run_package5 as P5
from pipeline import variant_measures as M
from pipeline import variants as V
from pipeline.data import sha256_file
from pipeline.mf import FINAL_MF
from pipeline.nested import RuleGenerationJob, run_consumer, write_rule_tables
from pipeline.run_outer import table_bytes

COUNT, T0 = [0], time.time()
TMP = Path(tempfile.mkdtemp(prefix="stage5_7_45m_"))


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        print(f"\nSTOPPED at the first failed check, after {COUNT[0]} passed checks")
        sys.exit(1)
    COUNT[0] += 1


def forbidden(*a, **k):
    raise AssertionError("not allowed in this test")


def quiet(text):
    if "MATLAB" in text or "complete" in text:
        print(f"    {text}", flush=True)


print("Stage 5.7 packages 4 and 5 with MATLAB, synthetic records only")
check("67 frozen files unchanged before the run", I.verify_frozen() == 67)
X, y, lines = T.records(54) if len(T.records(54)[0]) == 303 else T.records(51)
M.load_cleveland = forbidden
cp = np.where(X[:, 1] == 1, 4, np.random.default_rng(54).choice([1, 2, 3], len(X), p=[0.15, 0.3, 0.55])).astype(float)
X4 = X.copy()
X4[:, 1] = cp
thalach = X[:, 2] * (208 - 0.7 * X[:, 0]) / 100
outcome = dict(zip(lines.tolist(), y.tolist()))
index = {v: i for i, v in enumerate(lines.tolist())}

print("1. matlab/score_mamdani216.m, faulty inputs: MATLAB must stop, name the reason and leave no score file")
plan = V.outer_plan(R.FOLDS)
x = pd.DataFrame(X4, columns=P5.INPUTS4).assign(line=lines)[["line", *P5.INPUTS4]]


class Part:
    """Two splits are enough for the faulty inputs."""
    def splits(self):
        return [s for s in plan.splits() if s.key in ((1, 1, 1), (1, 1, 0))]


rules = G.rule_tables(Part(), X4, y, lines)
jobs = pd.DataFrame([(1, 1, 1, 0.5), (1, 1, 1, 2.0)], columns=V.JOB)


def run(x=x, rules=rules, jobs=jobs):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, t in (("x", x), ("rules", rules), ("jobs", jobs)):
            (tmp / f"{name}.csv").write_bytes(table_bytes(t))
        code, text = P5.call_matlab(tmp / "x.csv", tmp / "rules.csv", R.FOLDS, tmp / "jobs.csv", tmp)
        error = (tmp / "matlab_error.txt").read_text().strip().splitlines() if (tmp / "matlab_error.txt").exists() else []
        return code, text, error, (tmp / "scores.csv").exists() or (tmp / "matlab_info.csv").exists()


def job(*rows):
    return pd.DataFrame(list(rows), columns=V.JOB)


code, text, error, left = run()
check("correct input for comparison: complete", code == 0 and not error and left and "complete: 2 jobs" in text and "warning" not in text.lower(), text.strip().splitlines()[-1])
for name, reason, change in (
        ("outcome column handed over", "the line numbers and the five inputs only", {"x": x.assign(y=y)}),
        ("binary column instead of the category", "the line numbers and the five inputs only", {"x": x.rename(columns={"cp": "cp_asym"})}),
        ("category 5", "rejected by input validation", {"x": x.assign(cp=x.cp.where(x.line != 9, 5.0))}),
        ("category 2.5", "rejected by input validation", {"x": x.assign(cp=x.cp.where(x.line != 9, 2.5))}),
        ("category missing", "rejected by input validation", {"x": x.assign(cp=x.cp.where(x.line != 9))}),
        ("age 2000", "rejected by input validation", {"x": x.assign(age=x.age.where(x.line != 9, 2000.0))}),
        ("job of the final-model block", "the final-model block is not scored", {"jobs": job((0, 0, 1, 2.0))}),
        ("inner and outer jobs in one call", "must not be mixed", {"jobs": job((1, 1, 1, 2.0), (1, 1, 0, 2.0))}),
        ("one job twice", "a job is listed twice", {"jobs": job((1, 1, 1, 2.0), (1, 1, 1, 2.0))}),
        ("one outer test fold twice with different m", "an outer test fold is listed twice", {"jobs": job((1, 1, 0, 0.5), (1, 1, 0, 2.0))}),
        ("table with 108 rules", "rule table is missing or has another rule order", {"rules": rules[rules.rule <= 108]}),
        ("another rule order", "rule table is missing or has another rule order", {"rules": rules.assign(age_mf=rules.ex_mf)}),
        ("rule table of another training set", "belongs to another training set", {"rules": rules.assign(n_train=rules.n_train - 1)}),
        ("output label 4", "member", {"rules": rules.assign(out_mf=rules.out_mf.where(rules.rule != 5, 4))}),
        ("one record missing", "records that are not in the data", {"x": x[x.line != 9]}),
        ("a real MATLAB warning (a column name that readtable has to change)", "score_mamdani216:warning", {"rules": rules.assign(**{"my note": 1})})):
    code, text, error, left = run(**change)
    ok = code != 0 and error and reason in " ".join(error[1:]) and not left
    check(name, ok, f"{error[0]}; {' '.join(error[1:]).strip()[:90]}" if ok else f"exit {code}; {error}; {text[-500:]}")

print("2. main analysis on the synthetic records with MATLAB (code of steps 5.5 and 5.6)")
job_ = RuleGenerationJob(X, y, lines, FINAL_MF)
run_consumer(T.PLAN, job_)
write_rule_tables(job_.tables, TMP / "rules.csv")
t = time.time()
I.execute(X, y, lines, "synthetic", TMP / "rules.csv", R.FOLDS, TMP / "inner", quiet)
lock = TMP / "inner/selection_locked.json"
R.execute(X, y, lines, "synthetic", TMP / "rules.csv", R.FOLDS, lock, sha256_file(lock), TMP / "outer", lambda s: None)
R.E.evaluate = forbidden
SRC = M.Sources(TMP / "rules.csv", R.FOLDS, TMP / "inner", sha256_file(TMP / "inner/manifest.json"), TMP / "outer", sha256_file(TMP / "outer/manifest.json"))
MAIN = {b: v for b, v in K.lock(SRC.lock).items() if b != (0, 0)}
check("complete", SRC.verify() is not None, f"{time.time() - t:.0f} s")


def null(folder, letter, models):
    d, s = K.rd(folder / f"{letter}_auc_differences.csv"), json.loads((folder / f"{letter}_summary.json").read_text())
    return {r["model"] for r in d} == set(models) == set(s) and all(float(r["largest_absolute_fold_difference"]) == 0 for r in d) and all(v["classes"]["predictions_changed"] == 0 == v["selection"]["blocks_with_another_candidate"] and v["selection"]["threshold_absolute_difference"]["max"] == 0 for v in s.values())


def separate(folder, letter, X, n_cp):
    """Largest difference between the stored Mamdani scores and the separate inference, with the stored tables."""
    W = K.firing(X, n_cp)
    lab = {k: g.sort_values("rule")["out_mf"].to_numpy() for k, g in pd.read_csv(folder / f"{letter}_rule_tables.csv").groupby(P5.KEY)}
    files = (folder / "inner/mamdani_inner.csv", folder / "F_mamdani_outer.csv") if letter == "F" else (folder / f"{letter}_inner_scores.csv", folder / f"{letter}_outer_scores.csv")
    z = [pd.read_csv(f) for f in files]
    return max(np.abs(K.scores(W[[index[v] for v in g["line"]]], lab[k]) - g["score"]).max() for d in z for k, g in d.groupby(["repeat", "outer_fold", "inner_fold", "candidate"])), [len(d) for d in z]


def measures(folder, letter, raw, locked):
    wrong, _ = K.check_measures(folder, letter, {m: K.rd(p) for m, p in raw.items()}, locked, MAIN, SRC.outer, outcome, {"mamdani": 1, "anfis": 100, "logreg": 100})
    return not wrong, str(wrong[:3]) if wrong else ""


print("3. analysis E with MATLAB")
t = time.time()
P4.execute_E(X, y, lines, "synthetic", SRC, TMP / "E", quiet)
gap, n = separate(TMP / "E", "E", X, 2)
check("complete; 27,270 scores against a separate inference", n == [24240, 3030] and gap <= 1e-6, f"{time.time() - t:.0f} s, largest difference {gap:.1e}")
L = K.lock(TMP / "E/selection_locked.json")
check("selection chosen again in plain Python", {b: v["mamdani"] for b, v in L.items()} == K.choose(K.rd(TMP / "E/E_inner_scores.csv"), outcome, 1, "2"))
check("all measures recomputed", *measures(TMP / "E", "E", {"mamdani": TMP / "E/E_outer_scores.csv"}, L))
keep = P4.unconstrained_tables
P4.unconstrained_tables = lambda p: (lambda t: t.assign(out_mf=t["out_mf_main"]))(keep(p))
P4.execute_E(X, y, lines, "synthetic", SRC, TMP / "E0", quiet)
P4.unconstrained_tables = keep
check("null test: with the constrained labels exactly the main analysis", null(TMP / "E0", "E", ["mamdani"]))

print("4. analysis F with MATLAB")
t = time.time()
P4.execute_F(X, thalach, y, lines, "synthetic", SRC, TMP / "F", quiet)
XF = X.copy()
XF[:, 2] = 100 * thalach / (220 - X[:, 0])
gap, n = separate(TMP / "F", "F", XF, 2)
check("complete; 27,270 Mamdani scores against a separate inference", n == [24240, 3030] and gap <= 1e-6, f"{time.time() - t:.0f} s, largest difference {gap:.1e}")
man = json.loads((TMP / "F/manifest.json").read_text())
check("500 inner and 50 outer ANFIS trainings; scores recomputed from the stored parameters within 1e-6", man["new_work"]["anfis_trainings"] == {"inner": 500, "outer": 50} and man["agreement"]["outer"]["anfis"] <= 1e-6, f"{man['agreement']['outer']['anfis']:.1e}")
L = K.lock(TMP / "F/inner/selection_locked.json")
check("selection of three models chosen again in plain Python", all({b: v[m] for b, v in L.items()} == K.choose(K.rd(TMP / f"F/inner/{m}_inner.csv"), outcome, s, c) for m, s, c in (("mamdani", 1, "2"), ("anfis", 100, "10"), ("logreg", 100, "none"))))
check("all measures of three models recomputed", *measures(TMP / "F", "F", {m: TMP / f"F/F_{m}_outer.csv" for m in ("mamdani", "anfis", "logreg")}, L))
P4.execute_F(X, thalach, y, lines, "synthetic", SRC, TMP / "F0", quiet, formula=lambda a, h: X[:, 2])
check("null test: with the HR% of the main analysis all three models are exactly the main analysis, ANFIS too", null(TMP / "F0", "F", ["mamdani", "anfis", "logreg"]))
same = [f for f in ("mamdani_inner.csv", "anfis_inner.csv", "logreg_inner.csv", "anfis_inner_models.csv") if (TMP / "inner" / f).exists()]
a, b = ({f: {r for r in (TMP / d / f).read_text().splitlines() if not r.startswith("0,")} for f in same} for d in ("inner", "F0/inner"))
check("null test: identical rows in the inner files of step 5.5", len(same) == 4 and a == b, ", ".join(same))

print("5. analysis G with MATLAB")
t = time.time()
P5.execute(X, cp, y, lines, "synthetic", SRC, TMP / "G", quiet)
gap, n = separate(TMP / "G", "G", X4, 4)
check("complete; 27,270 scores against a separate inference", n == [24240, 3030] and gap <= 1e-6, f"{time.time() - t:.0f} s, largest difference {gap:.1e}")
L = K.lock(TMP / "G/selection_locked.json")
check("selection chosen again in plain Python", {b: v["mamdani"] for b, v in L.items()} == K.choose(K.rd(TMP / "G/G_inner_scores.csv"), outcome, 1, "2"))
check("all measures recomputed", *measures(TMP / "G", "G", {"mamdani": TMP / "G/G_outer_scores.csv"}, L))
P5.execute(X, np.where(X[:, 1] == 1, 4.0, 3.0), y, lines, "synthetic", SRC, TMP / "G0", quiet)
check("null test: with two categories only exactly the main analysis", null(TMP / "G0", "G", ["mamdani"]))

print("6. after the run")
check("67 frozen files unchanged; no real result of packages 4 and 5 was touched", I.verify_frozen() == 67 and not any(p.exists() for p in (*P4.OUT.values(), P5.OUT)))
check("stored results of steps 5.5 and 5.6 unchanged", all(sha256_file(d / "manifest.json") == h for d, h in ((M.REAL.inner, M.REAL.inner_manifest_sha256), (M.REAL.outer, M.REAL.outer_manifest_sha256))))
shutil.rmtree(TMP)
print(f"\nall {COUNT[0]} checks passed in {(time.time() - T0) / 60:.0f} minutes")
