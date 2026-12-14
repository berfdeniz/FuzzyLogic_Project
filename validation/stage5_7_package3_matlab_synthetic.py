"""Stage 5.7, package 3: test of matlab/score_anfis_starts.m and of the complete analysis D with MATLAB. STARTS MATLAB.

Synthetic records only (seed 52). The main analysis (start 0) is made with the MATLAB code of steps 5.5 and 5.6. The
test stops at the first problem. Faulty inputs and real MATLAB warnings come first, then the null test with start 0,
then the complete analysis with 6,000 trainings.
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
from stage5_7_synthetic_tools import E, I, R

from pipeline import run_package3 as P3
from pipeline import variants as V
from pipeline.data import sha256_file
from pipeline.mf import FINAL_MF
from pipeline.nested import RuleGenerationJob, run_consumer, write_rule_tables
from pipeline.run_outer import table_bytes

COUNT = [0]
TMP = Path(tempfile.mkdtemp(prefix="stage5_7_3m_"))


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        print(f"\nSTOPPED at the first failed check, after {COUNT[0]} passed checks")
        sys.exit(1)
    COUNT[0] += 1


def forbidden(*a, **k):
    raise AssertionError("not allowed in this test")


def files_of(folder):
    """Hashes of stored files of the real runs. Their content is not used here."""
    return {p.name: sha256_file(p) for p in sorted(folder.iterdir())} if folder.exists() else {}


def show(text):
    print(f"    {text}", flush=True)


print("Stage 5.7 package 3: matlab/score_anfis_starts.m and analysis D with MATLAB, synthetic records only")
REAL, STOPPED = P3.OUT, P3.OUT.with_name("package3_stopped_run")  # stopped real run of 2026-12-14, kept as evidence
BEFORE = files_of(REAL), files_of(STOPPED)
X, y, lines = T.records(52)
P3.load_cleveland = forbidden
check("67 frozen files unchanged before the run", I.verify_frozen() == 67)

print("1. faulty inputs: MATLAB must stop, name the reason and leave no score file")
x = pd.DataFrame(X, columns=list(I.INPUTS)).assign(line=lines, y=y)[["line", *I.INPUTS, "y"]]
folds = pd.read_csv(R.FOLDS)


def run(*jobs, x=x, folds=folds, purpose="analysis", cwd=None):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, t in (("x", x), ("folds", folds), ("jobs", pd.DataFrame(list(jobs), columns=P3.JOB))):
            (tmp / f"{name}.csv").write_bytes(table_bytes(t))
        code, text = P3.call_matlab(tmp / "x.csv", tmp / "folds.csv", tmp / "jobs.csv", tmp, purpose, **({"cwd": cwd} if cwd else {}))
        error = (tmp / "matlab_error.txt").read_text().strip().splitlines() if (tmp / "matlab_error.txt").exists() else []
        return code, text, error, any((tmp / f).exists() for f in ("scores.csv", "models.csv", "diagnostics.csv", "matlab_info.csv"))


def stopped(name, reason, *jobs, where="reading the files", **k):
    code, text, error, left = run(*jobs, **k)
    ok = code != 0 and error and error[0] == f"stopped at: {where}" and reason in " ".join(error[1:]) and not left
    check(name, ok, f"{error[0]}; {' '.join(error[1:]).strip()[:110]}" if ok else f"exit {code}; {error}; {text[-600:]}")
    return text


ONE = (3, 1, 1, 1, 10)
PLACE = "start 3, repeat 1, outer fold 1, inner fold 1, 10 epochs"
code, text, error, left = run(ONE, (20, 1, 1, 1, 10))
check("correct input for comparison: complete", code == 0 and not error and left and "complete: 2 trainings" in text, text.strip().splitlines()[-1])
stopped("start 0 in the analysis", "only the starts 1 to 20", (0, 1, 1, 1, 10))
stopped("start 21", "only the starts 1 to 20", (21, 1, 1, 1, 10))
stopped("final-model block", "final-model block is not trained", (3, 0, 0, 1, 10))
stopped("inner and outer jobs in one call", "must not be mixed", ONE, (3, 1, 1, 0, 10))
stopped("one outer test fold twice for one start", "a job is listed twice", (3, 1, 1, 0, 10), (3, 1, 1, 0, 10))
stopped("two numbers of epochs in one block", "two numbers of epochs", ONE, (4, 1, 1, 1, 50))
stopped("20 epochs", "unknown number of epochs", (3, 1, 1, 1, 20))
stopped("age 2000", "rejected by input validation", ONE, x=x.assign(age=x.age.where(x.line != 9, 2000.0)))
stopped("outcome 2", "y must be 0 or 1", ONE, x=x.assign(y=x.y.where(x.line != 9, 2)))
stopped("one record missing", "records that are not in the data", ONE, x=x[x.line != 9], where="repeat 1, outer fold 1, inner fold 1")

print("2. real MATLAB warnings and failed trainings")
text = stopped("a column name that readtable has to change", "score_anfis_starts:warning MATLAB warning: MATLAB:table:ModifiedAndSavedVarnames", ONE, folds=folds.assign(**{"my note": 1}))
check("   the warning was also printed", "Warning:" in text)
body = {"a warning during a training that the training function does not report": ("warning('fake:train', 'Matrix is close to singular');", "score_anfis_starts:warning MATLAB warning: fake:train"),
        "a warning reported by the training function": ("info.warnings = 1; info.lastWarning = \"Matrix is singular\";", "MATLAB warning during training: Matrix is singular"),
        "an error during a training": ("error('fake:train', 'training failed');", "training failed"), "Inf training error": ("info.trainError(end) = Inf;", "training returned NaN or Inf"),
        "NaN constant (MATLAB itself refuses it)": ("fis.Outputs(1).MembershipFunctions(5).Parameters = NaN;", "fuzzy:general:errFismf_InvalidParameters"),
        "a changed binary function": ("fis.Inputs(2).MembershipFunctions(1).Parameters = [-1 -0.5 0.3 0.6];", "binary-input function changed")}
for n, (name, (code, reason)) in enumerate(body.items()):
    cwd = TMP / f"fake{n}"
    cwd.mkdir()
    (cwd / "train_anfis.m").write_text("function [fis, info] = train_anfis(fis0, X, y, epochs)\npersistent n\nif isempty(n), n = 0; end\nn = n + 1;\nfis = fis0;\n"
                                       f"info = struct('warnings', 0, 'lastWarning', \"\", 'trainError', zeros(epochs, 1));\nif n == 2\n{code}\nend\nend\n")
    stopped(name, reason, (2, 1, 1, 1, 10), ONE, where=PLACE, cwd=cwd)

print("3. main analysis of the synthetic records with the MATLAB code of steps 5.5 and 5.6")
job = RuleGenerationJob(X, y, lines, FINAL_MF)
run_consumer(T.PLAN, job)
write_rule_tables(job.tables, TMP / "rules.csv")
t0 = time.time()
I.execute(X, y, lines, "synthetic", TMP / "rules.csv", R.FOLDS, TMP / "inner", lambda s: None)
lock = TMP / "inner/selection_locked.json"
R.execute(X, y, lines, "synthetic", TMP / "rules.csv", R.FOLDS, lock, sha256_file(lock), TMP / "outer", lambda s: None)
E.evaluate = R.E.evaluate = forbidden
SRC = P3.Sources(R.FOLDS, TMP / "inner", sha256_file(TMP / "inner/manifest.json"), TMP / "outer", sha256_file(TMP / "outer/manifest.json"))
epochs = {b: int(v["anfis"]["candidate"]) for b, v in E.read_selection(lock, sha256_file(lock)).items() if b != E.FINAL_BLOCK}
check("complete", len(epochs) == 50, f"{time.time() - t0:.0f} s; 10 epochs in {sum(e == 10 for e in epochs.values())} blocks, 50 in {sum(e == 50 for e in epochs.values())}")

print("4. null test: start 0 through score_anfis_starts.m")
rec, plan = E.Records(X, y, lines, "synthetic"), V.outer_plan(SRC.folds)
for stage in ("inner", "outer"):
    s, m, d, _, _ = P3.train_and_score(rec, plan, SRC.folds, epochs, (0,), stage, show)
    old_s, old_m, old_d = (pd.read_csv(TMP / stage / f"anfis_{stage}{n}.csv") for n in ("", "_models", "_diagnostics"))
    key = ["repeat", "outer_fold", "inner_fold"]
    old_s = old_s[[epochs.get((r, k)) == c for r, k, c in zip(old_s.repeat, old_s.outer_fold, old_s.candidate)]].sort_values([*key, "line"], ignore_index=True)
    old_m, old_d = (t[[epochs.get((r, k)) == c for r, k, c in zip(t.repeat, t.outer_fold, t.epochs)]].sort_values(key, ignore_index=True) for t in (old_m, old_d))
    ok = s[[*key, "line"]].equals(old_s[[*key, "line"]]) and np.array_equal(s.score, old_s.score) and np.array_equal(m.iloc[:, 5:].to_numpy(), old_m.iloc[:, 4:].to_numpy()) and np.array_equal(d.iloc[:, 5:].to_numpy(), old_d.iloc[:, 4:].to_numpy())
    check(f"{stage}: scores, 50 parameters and diagnostics bit-identical to step {'5.5' if stage == 'inner' else '5.6'}", ok, f"{len(m)} trainings, {len(s):,} scores")

print("5. complete analysis D with MATLAB, starts 1 to 20")
t0 = time.time()
A = TMP / "matlab"
SUM = P3.execute(X, y, lines, "synthetic", SRC, A, show)
man = json.loads((A / "manifest.json").read_text())
check("6,000 trainings complete", man["new_trainings"] == {"inner": 5000, "outer": 1000}, f"{time.time() - t0:.0f} s")
check("scores against the exported parameters at most 1e-6", max(man["agreement"]["inner"], man["agreement"]["outer"]) <= 1e-6, f"{man['agreement']['inner']:.2e}, {man['agreement']['outer']:.2e}")
z = {s: {n: pd.read_csv(A / f"D_{s}_{n}.csv") for n in ("scores", "models", "diagnostics")} for s in ("inner", "outer")}
check("no warning, no NaN or Inf", all((t["diagnostics"].warnings == 0).all() and (t["diagnostics"].nonfinite_scores == 0).all() and np.isfinite(t["scores"].score).all() and np.isfinite(t["models"].to_numpy(float)).all() for t in z.values()),
      f"{len(z['inner']['scores']):,} inner and {len(z['outer']['scores']):,} outer scores; smallest rank {min(t['diagnostics']['rank'].min() for t in z.values())}")
check("every start gives other parameters than start 0 and than every other start", len({tuple(g.iloc[0, 5:23]) for _, g in z["outer"]["models"].groupby("start")} | {tuple(m.iloc[0, 5:23])}) == 21)
show("synthetic results, not a finding: " + json.dumps({"D-2 own": SUM["classes"]["own_threshold"]["D-2"], "mean AUC": SUM["auc"]["mean_auc_of_each_start"]}))

print("6. second MATLAB run of two starts")
for stage in ("inner", "outer"):
    s, m, d, _, _ = P3.train_and_score(rec, plan, SRC.folds, epochs, (7, 20), stage, lambda s: None)
    check(f"{stage}: starts 7 and 20 identical", all(table_bytes(a) == table_bytes(b[b.start.isin((7, 20))]) for a, b in ((s, z[stage]["scores"]), (m, z[stage]["models"]), (d, z[stage]["diagnostics"]))), f"{len(m)} trainings")

print("7. after the run")
check("67 frozen files unchanged; files of the stopped real run unchanged, no measure among them", I.verify_frozen() == 67 and files_of(STOPPED) == BEFORE[1] and not set(BEFORE[1]) & {"manifest.json", "D_starts.csv", "D_folds.csv", "D_predictions.csv", "D_summary.json"}, f"{len(BEFORE[1])} files")
check("real results of package 3 unchanged", files_of(REAL) == BEFORE[0], f"{len(BEFORE[0])} files")
shutil.rmtree(TMP)
print(f"\nall {COUNT[0]} checks passed")
