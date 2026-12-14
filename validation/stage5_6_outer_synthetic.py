"""Stage 5.6: tests of the outer-test run (pipeline/run_outer.py, matlab/score_outer.m).

Synthetic records only; the Cleveland file is not read. The saved fold plan is used read-only. The lock file of every
test comes from an inner run on the same synthetic records (step 5.5 code). MATLAB really runs in every test.
"""
import functools
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

from pipeline import evaluate as E
from pipeline import run_inner as I
from pipeline import run_outer as R
from pipeline.data import sha256_file
from pipeline.folds import FoldPlan
from pipeline.mf import FINAL_MF
from pipeline.nested import RuleGenerationJob, run_consumer, write_rule_tables
from stage5_6_recheck import recheck

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def message(fn, exc=Exception):
    try:
        fn()
    except exc as e:
        return f"{type(e).__name__}: {e}"
    return ""


def dataset(seed, kind):
    d = pd.read_csv(ROOT / "matlab/fixtures/k19_impact_data.csv")
    d = d[(d.seed == seed) & (d.kind == kind)]
    return d[list(I.INPUTS)].to_numpy(float), d["y"].to_numpy(int), d["line"].to_numpy(int)


def make_rules(X, y, lines, path):
    job = RuleGenerationJob(X, y, lines, FINAL_MF)
    run_consumer(PLAN, job)
    write_rule_tables(job.tables, path)
    return path


def run(X, y, lines, rules, lock, out, quiet=True):
    log = []
    res = R.execute(X, y, lines, "synthetic", rules, R.FOLDS, lock, sha256_file(lock), out, log.append)
    if not quiet:
        print("".join(f"    {s}\n" for s in log), end="")
    return res


FOLDS = pd.read_csv(R.FOLDS)
PLAN = FoldPlan(FOLDS)
TEST = {s.key[:2]: s for s in PLAN.splits() if s.inner_fold == 0 and s.key[:2] != E.FINAL_BLOCK}
TMP = Path(tempfile.mkdtemp(prefix="stage5_6_"))
print("Stage 5.6 tests, synthetic records only")

print("1. complete run, seed 51")
X, y, lines = dataset(51, "normal")
rules = make_rules(X, y, lines, TMP / "rules.csv")
sel = I.execute(X, y, lines, "synthetic", rules, R.FOLDS, TMP / "inner", lambda s: None)
lock = TMP / "inner/selection_locked.json"
t0 = time.time()
res = run(X, y, lines, rules, lock, TMP / "a", quiet=False)
seconds = time.time() - t0
A = {m: pd.read_csv(TMP / "a" / f"{m}_outer.csv", dtype={"candidate": str}) for m in E.MODELS}
models, diag = (pd.read_csv(TMP / "a" / f"anfis_outer_{n}.csv") for n in ("models", "diagnostics"))
check("50 outer test folds, 3030 scores per model, every record once per repeat", all(len(A[m]) == 3030 and (A[m].groupby(["repeat", "line"]).size() == 1).all() and A[m]["line"].nunique() == 303 for m in E.MODELS), f"{seconds:.0f} s")
check("record identifiers equal the outer test folds of the plan; block 0/0 is not scored", all(set(A[m].groupby(["repeat", "outer_fold"]).groups) == set(TEST)
      and all(set(g["line"]) == set(TEST[k].eval_lines) and not set(g["line"]) & set(TEST[k].train_lines) for k, g in A[m].groupby(["repeat", "outer_fold"])) for m in E.MODELS))
check("only the locked candidate is scored", all(set(g["candidate"]) == {sel[k][m]["candidate"]} for m in E.MODELS for k, g in A[m].groupby(["repeat", "outer_fold"])),
      str({m: pd.Series([sel[k][m]["candidate"] for k in TEST]).value_counts().to_dict() for m in ("mamdani", "anfis")}))
check("50 trainings with the locked epoch number, no warning", len(models) == len(diag) == 50 and (diag.epochs == diag.epochs_run).all() and all(str(d.epochs) == sel[(d.repeat, d.outer_fold)]["anfis"]["candidate"] for d in diag.itertuples()) and (diag.warnings == 0).all())
f = res["folds"]
check("the thresholds are the locked ones, to the last digit", all(r.threshold == sel[(r.repeat, r.outer_fold)][r.model]["threshold"] for r in f.itertuples()))
p = res["predictions"]
a = p[p.model == "anfis"]
check("ANFIS scores are neither clipped nor rescaled", np.array_equal(a["score"].to_numpy(), np.round(100 * A["anfis"].sort_values(E.KEY)["score"].to_numpy(), 9)) and ((a.score < 0) | (a.score > 100)).any(), f"range {a.score.min():.0f} to {a.score.max():.0f}")
man, first = (json.loads((TMP / "a" / n).read_text()) for n in ("manifest.json", "scores_manifest.json"))
check("manifest hashes equal the files; score hashes were recorded before the metrics", all(sha256_file(TMP / "a" / n) == h for n, h in man["files_sha256"].items())
      and first["files_sha256"].items() <= man["files_sha256"].items() and not any("metrics" in n or "confusion" in n for n in first["files_sha256"]), f"{len(man['files_sha256'])} files")

print("2. all metrics recalculated from the score files with separate code")
yl = dict(zip(lines.tolist(), y.tolist()))
bad = recheck(TMP / "a", lock, yl, FOLDS)
check("fold metrics, summary, confusion matrices, differences and 9090 classes agree", not bad, str(bad[:3]) if bad else "")
wrong = pd.read_csv(TMP / "a/metrics_folds.csv", dtype={"candidate": str})
wrong.loc[60, "auc"] += 1e-6
keep = (TMP / "a/metrics_folds.csv").read_bytes()
(TMP / "a/metrics_folds.csv").write_bytes(R.table_bytes(wrong))
check("the recalculation notices one changed value", len(recheck(TMP / "a", lock, yl, FOLDS)) == 1)
(TMP / "a/metrics_folds.csv").write_bytes(keep)

print("3. repeated run (synthetic only)")
run(X, y, lines, rules, lock, TMP / "b")
names = sorted(q.name for q in (TMP / "a").iterdir())
check("byte-identical files", names == sorted(q.name for q in (TMP / "b").iterdir()) and all((TMP / "a" / n).read_bytes() == (TMP / "b" / n).read_bytes() for n in names), f"{len(names)} files")

print("4. leakage: the label of one record is flipped, rule tables are made again, the lock file stays")
i = 99
y2 = y.copy()
y2[i] = 1 - y2[i]
rules2 = make_rules(X, y2, lines, TMP / "rules2.csv")
res2 = run(X, y2, lines, rules2, lock, TMP / "c")
C = {m: pd.read_csv(TMP / "c" / f"{m}_outer.csv") for m in E.MODELS}
for m in E.MODELS:
    same = {k: np.array_equal(g["score"].to_numpy(), C[m].loc[g.index, "score"].to_numpy()) for k, g in A[m].groupby(["repeat", "outer_fold"])}
    held = [k for k in same if lines[i] in TEST[k].eval_lines]
    check(f"{m}: scores unchanged in every block that tests the record", len(held) == 10 and all(same[k] for k in held), f"10 blocks; changed in {sum(not same[k] for k in same if k not in held)} of 40 blocks that train on it")

print("5. wrong files are detected")
rec, labels = E.Records(X, y, lines, "synthetic"), I.rule_labels(rules)
mam, anf = (E.read_scores(TMP / "a" / f"{m}_outer.csv", PLAN, m, "outer", sel) for m in ("mamdani", "anfis"))


def altered(d, how, scale):
    d = d.copy()
    if how == "records":
        d["score"] = d.groupby(["repeat", "outer_fold"])["score"].transform(lambda s: np.roll(s, 1))
    else:
        d.loc[1234, "score"] += 1e-5 * scale
    return d


for how in ("records", "one score"):
    check(f"altered {how}: stopped for Mamdani and ANFIS", message(lambda: R.cross_check(PLAN, rec, sel, altered(mam, how, 1), anf, models, diag, labels), I.RunStopped)
          and message(lambda: R.cross_check(PLAN, rec, sel, mam, altered(anf, how, 0.01), models, diag, labels), I.RunStopped))
other = {**labels, **{(*k, 0, m): labels[(*k, 0, 2.5 - m)] for k in TEST for m in (0.5, 2.0)}}
check("scores made with the other m: stopped", message(lambda: R.cross_check(PLAN, rec, sel, mam, anf, models, diag, other), I.RunStopped))
check("another epoch number in the model file: stopped", "epochs differ" in message(lambda: R.cross_check(PLAN, rec, sel, mam, anf, models.assign(epochs=60 - models.epochs), diag, labels), I.RunStopped))
check("model parameters of another block: stopped", message(lambda: R.cross_check(PLAN, rec, sel, mam, anf, models.assign(**{c: np.roll(models[c], 1) for c in models.columns[4:]}), diag, labels), I.RunStopped))
swapped = {k: {**v, "anfis": {**v["anfis"], "candidate": "50" if v["anfis"]["candidate"] == "10" else "10"}} for k, v in sel.items()}
check("scores of a candidate that is not the locked one: refused", message(lambda: E.check_scores(anf, PLAN, "anfis", "outer", swapped), E.ScoreFileError))
for what, d in (("missing row", anf.drop(index=7)), ("duplicated row", pd.concat([anf, anf.iloc[[7]]])), ("NaN score", anf.assign(score=anf["score"].where(anf.index != 7)))):
    check(f"{what}: refused", message(lambda: E.check_scores(d, PLAN, "anfis", "outer", sel), E.ScoreFileError))
check("metrics refused while one model is missing", message(lambda: E.evaluate(PLAN, rec, sel, {"mamdani": mam, "anfis": anf}), E.ScoreFileError))

print("6. MATLAB problems stop the run: no score, no metric, the fold is named")
body = {"error in training": "error('fake:train', 'training failed');", "warning in training": "info.warnings = 1; info.lastWarning = \"Matrix is singular\";",
        "Inf training error": "info.trainError(end) = Inf;", "NaN constant": "fis.Outputs(1).MembershipFunctions(5).Parameters = NaN;",
        "changed binary function": "fis.Inputs(2).MembershipFunctions(1).Parameters = [-1 -0.5 0.3 0.6];"}
original = R.call_matlab
left = ["inputs.csv", "selection_used.csv"]
for n, (name, code) in enumerate(body.items()):
    cwd = TMP / f"fake{n}"
    cwd.mkdir()
    (cwd / "train_anfis.m").write_text("function [fis, info] = train_anfis(fis0, X, y, epochs)\npersistent n\nif isempty(n), n = 0; end\nn = n + 1;\nfis = fis0;\n"
                                       "info = struct('warnings', 0, 'lastWarning', \"\", 'trainError', zeros(epochs, 1));\n" f"if n == 7\n{code}\nend\nend\n")
    R.call_matlab = functools.partial(original, cwd=cwd)
    text = message(lambda: run(X, y, lines, rules, lock, TMP / f"stop{n}"), I.RunStopped)
    R.call_matlab = original
    check(name, "repeat 2, outer fold 2" in text and sorted(q.name for q in (TMP / f"stop{n}").iterdir()) == left, " | ".join(text.splitlines()[1:4])[:150])
t = pd.read_csv(rules)
m0 = float(sel[(1, 1)]["mamdani"]["candidate"])
for name, d in (("missing rule table", t[~((t.repeat == 1) & (t.outer_fold == 1) & (t.inner_fold == 0) & (t.m == m0))]), ("table of another training set", t.assign(n_train=t.n_train + (t.inner_fold == 0)))):
    d.to_csv(TMP / "bad_rules.csv", index=False)
    out = TMP / ("bad_" + name.split()[0])
    text = message(lambda: run(X, y, lines, TMP / "bad_rules.csv", lock, out), I.RunStopped)
    check(name, "repeat 1, outer fold 1" in text and "rule table" in text and sorted(q.name for q in out.iterdir()) == left, " | ".join(text.splitlines()[1:4])[:150])
original_bytes = R.selection_used_bytes
R.selection_used_bytes = lambda s: b"\n".join(original_bytes(s).splitlines()[:-1]) + b"\n"
text = message(lambda: run(X, y, lines, rules, lock, TMP / "short"), I.RunStopped)
R.selection_used_bytes = original_bytes
check("selection with a missing block", "each of the 50 outer blocks once" in text)

print("7. guards")
check("a second run into the same folder is refused", "only once" in message(lambda: run(X, y, lines, rules, lock, TMP / "a"), I.RunStopped))
(TMP / "lock2.json").write_bytes(lock.read_bytes().replace(b'"candidate": "10"', b'"candidate": "50"', 1))
check("a changed lock file is refused before anything is scored", "changed after it was locked" in message(lambda: R.execute(X, y, lines, "synthetic", rules, R.FOLDS, TMP / "lock2.json", sha256_file(lock), TMP / "z", print)) and not (TMP / "z").exists())
Xn = X.copy()
Xn[5, 3] = np.nan
check("NaN input refused before MATLAB starts", "rejected by input validation" in message(lambda: run(Xn, y, lines, rules, lock, TMP / "nan")) and not (TMP / "nan").exists())
check("pipeline/evaluate.py still refuses records that are not synthetic; the new class accepts only cleveland", message(lambda: E.Records(X, y, lines, "cleveland"), E.RealDataBlocked) and message(lambda: R.OuterRecords(X, y, lines, "synthetic"), ValueError))
check("frozen files and step 5.5 files unchanged; no real outer result exists", I.verify_frozen() == 67 and R.verify_inner() == 10 and not R.OUT.exists())

print("8. second data set, with rank-deficient inner trainings (seed 54)")
X4, y4, lines4 = dataset(54, "normal")
rules4 = make_rules(X4, y4, lines4, TMP / "rules4.csv")
I.execute(X4, y4, lines4, "synthetic", rules4, R.FOLDS, TMP / "inner4", lambda s: None)
run(X4, y4, lines4, rules4, TMP / "inner4/selection_locked.json", TMP / "d")
d4 = pd.read_csv(TMP / "d/anfis_outer_diagnostics.csv")
bad = recheck(TMP / "d", TMP / "inner4/selection_locked.json", dict(zip(lines4.tolist(), y4.tolist())), FOLDS)
check("complete; all metrics confirmed by the separate code", not bad and len(d4) == 50, f"smallest rank {d4['rank'].min()}, scores {d4.min_score_100.min():.0f} to {d4.max_score_100.max():.0f}")

if len(sys.argv) > 1:
    print("9. regression against the outer scores of the K19 analysis (synthetic file from step 5.3, optional)")
    k = pd.read_csv(sys.argv[1])
    k = k[(k.seed == 51) & (k.kind == "normal") & (k.inner_fold == 0)].assign(candidate=lambda d: d.epochs.astype(str))
    j = A["anfis"].merge(k, on=["repeat", "outer_fold", "inner_fold", "candidate", "line"], validate="one_to_one")
    d = (100 * j["score"] - j["matlab"]).abs().max()
    check("same ANFIS scores as in step 5.3", len(j) == 3030 and d <= 1e-9, f"{len(j)} scores, largest difference {d:.1e}")

print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed" + ("" if all(RESULTS) else " - NOT ALL PASSED"))
sys.exit(0 if all(RESULTS) else 1)
