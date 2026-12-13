"""Stage 5.5: tests of the inner cross-validation run (pipeline/run_inner.py, matlab/score_inner.m).

Synthetic records only; the Cleveland file is not read. The saved fold plan is used read-only (record identifiers
1..303). Rule tables of the synthetic records are made in a temporary folder. MATLAB really runs in every test.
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

from pipeline import evaluate as E
from pipeline import run_inner as R
from pipeline.data import sha256_bytes, sha256_file
from pipeline.folds import FoldPlan
from pipeline.metrics import auc
from pipeline.mf import FINAL_MF
from pipeline.nested import RuleGenerationJob, run_consumer, write_rule_tables

RESULTS = []
KEY = ["repeat", "outer_fold", "inner_fold", "candidate", "line"]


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
    return d[list(R.INPUTS)].to_numpy(float), d["y"].to_numpy(int), d["line"].to_numpy(int)


def make_rules(X, y, lines, path):
    job = RuleGenerationJob(X, y, lines, FINAL_MF)
    run_consumer(PLAN, job)
    write_rule_tables(job.tables, path)
    return path


def run(X, y, lines, rules, out, quiet=True):
    log = []
    t = time.time()
    selection = R.execute(X, y, lines, "synthetic", rules, R.FOLDS, out, log.append)
    if not quiet:
        print("".join(f"    {s}\n" for s in log), end="")
    return selection, time.time() - t


PLAN = FoldPlan(pd.read_csv(R.FOLDS))
SPLITS = {s.key: s for s in PLAN.splits()}
TMP = Path(tempfile.mkdtemp(prefix="stage5_5_"))
print("Stage 5.5 tests, synthetic records only")

print("1. complete run, seed 51")
X, y, lines = dataset(51, "normal")
rules = make_rules(X, y, lines, TMP / "rules.csv")
sel, seconds = run(X, y, lines, rules, TMP / "a", quiet=False)
A = {m: E.read_scores(TMP / "a" / f"{m}_inner.csv", PLAN, m, "inner") for m in E.MODELS}
models, diag = (pd.read_csv(TMP / "a" / f"anfis_inner_{n}.csv") for n in ("models", "diagnostics"))
n_inner = sum(len(s.eval_lines) for k, s in SPLITS.items() if k[2] > 0)
check("255 inner splits, both candidates, one score per record", [len(A[m]) for m in E.MODELS] == [2 * n_inner, 2 * n_inner, n_inner], f"{[len(A[m]) for m in E.MODELS]} scores, {seconds:.0f} s")
check("record identifiers equal the fold plan in every split and candidate", all(set(g["line"]) == set(SPLITS[k[:3]].eval_lines) and len(g) == len(SPLITS[k[:3]].eval_lines)
      for m in E.MODELS for k, g in A[m].groupby(["repeat", "outer_fold", "inner_fold", "candidate"])))
check("no outer test record among the scores, no row with inner fold 0", all((A[m]["inner_fold"] > 0).all() and not any(set(g["line"]) & set(SPLITS[(*k, 0)].eval_lines)
      for k, g in A[m].groupby(["repeat", "outer_fold"])) for m in E.MODELS))
check("510 trainings, each with 50 parameters and diagnostics", len(models) == len(diag) == 510 and models.shape[1] == 54 and np.isfinite(models.to_numpy()).all() and np.isfinite(diag.to_numpy()).all())
check("epochs run equal epochs requested; no warning", (diag.epochs == diag.epochs_run).all() and (diag.warnings == 0).all(), f"rank {diag['rank'].min()}-{diag['rank'].max()}, largest condition number {diag.condition.max():.1e}")
check("training sizes equal the fold plan", all((r.n_train, r.n_eval) == (len(SPLITS[(r.repeat, r.outer_fold, r.inner_fold)].train_lines), len(SPLITS[(r.repeat, r.outer_fold, r.inner_fold)].eval_lines)) for r in diag.itertuples()))
man = json.loads((TMP / "a/manifest.json").read_text())
check("manifest hashes equal the files", all(sha256_file(TMP / "a" / f) == h for f, h in man["files_sha256"].items()), f"{len(man['files_sha256'])} files")

print("2. selection recomputed independently")
yl = dict(zip(lines, y))
bad = []
for (r, k), s in sel.items():
    for m in E.MODELS:
        g = A[m][(A[m].repeat == r) & (A[m].outer_fold == k)]
        v = {c: np.round(h["score"].to_numpy() * (1 if m == "mamdani" else 100), 9) for c, h in g.groupby("candidate")}
        t = {c: h["line"].map(yl).to_numpy() for c, h in g.groupby("candidate")}
        f = {c: h["inner_fold"].to_numpy() for c, h in g.groupby("candidate")}
        mean = {c: np.mean([auc(t[c][f[c] == j], v[c][f[c] == j]) for j in range(1, 6)]) for c in v}
        pref, other = {"mamdani": ("2", "0.5"), "anfis": ("10", "50"), "logreg": ("none", "none")}[m]
        c = other if mean[other] - mean[pref] >= 0.005 - 1e-12 else pref
        u = np.unique(v[c])
        J = np.array([(v[c][t[c] == 1] >= q).mean() + (v[c][t[c] == 0] < q).mean() - 1 for q in u])
        if (c, u[np.flatnonzero(J >= J.max() - 1e-12)[0]]) != (s[m]["candidate"], s[m]["threshold"]):
            bad.append((r, k, m))
check("candidate and threshold of 51 blocks x 3 models equal a separate calculation", not bad and len(sel) == 51, str(bad[:3]) if bad else "")
counts = {m: pd.Series([s[m]["candidate"] for s in sel.values()]).value_counts().to_dict() for m in ("mamdani", "anfis")}
check("both candidates occur (the choice is exercised)", all(len(c) == 2 for c in counts.values()), str(counts))

print("3. repeated run")
run(X, y, lines, rules, TMP / "b")
names = sorted(p.name for p in (TMP / "a").iterdir())
check("second MATLAB run gives byte-identical files", names == sorted(p.name for p in (TMP / "b").iterdir()) and all((TMP / "a" / n).read_bytes() == (TMP / "b" / n).read_bytes() for n in names), f"{len(names)} files")

print("4. leakage: the label of one record is flipped, rule tables are made again")
i = 99
y2 = y.copy()
y2[i] = 1 - y2[i]
sel2, _ = run(X, y2, lines, make_rules(X, y2, lines, TMP / "rules2.csv"), TMP / "c")
C = {m: E.read_scores(TMP / "c" / f"{m}_inner.csv", PLAN, m, "inner") for m in E.MODELS}
for m in E.MODELS:
    same = {k: np.array_equal(g["score"].to_numpy(), C[m].loc[g.index, "score"].to_numpy()) for k, g in A[m].groupby(["repeat", "outer_fold", "inner_fold"])}
    unseen = [k for k in same if lines[i] not in SPLITS[k].train_lines]
    seen = [k for k in same if k not in unseen]
    check(f"{m}: scores unchanged where the record is not in the training set", all(same[k] for k in unseen), f"{len(unseen)} splits; changed in {sum(not same[k] for k in seen)} of {len(seen)} splits that train on it")
held = [b for b in sel if b[0] > 0 and lines[i] in SPLITS[(*b, 0)].eval_lines]
check("selection unchanged in every block whose outer test fold holds the record", len(held) == 10 and all(sel[b] == sel2[b] for b in held), f"{len(held)} blocks; changed in {sum(sel[b] != sel2[b] for b in sel if b not in held)} of {len(sel) - len(held)} others")

print("5. the comparison of MATLAB and Python detects wrong files")
rec, labels = E.Records(X, y, lines, "synthetic"), R.rule_labels(rules)
swap = {"0.5": "2", "2": "0.5", "10": "50", "50": "10"}


def altered(m, how):
    d = A[m].copy()
    if how == "records":
        d["score"] = d.groupby(KEY[:4])["score"].transform(lambda s: np.roll(s, 1))
    elif how == "candidates":
        d = d.assign(candidate=d["candidate"].map(swap)).sort_values(E.KEY, kind="stable").reset_index(drop=True)
    else:
        d.loc[1234, "score"] += 1e-5 * (1 if m == "mamdani" else 0.01)
    return d


for how in ("records", "candidates", "one score"):
    r = [message(lambda: R.cross_check(PLAN, rec, altered("mamdani", how), A["anfis"], models, labels), R.RunStopped),
         message(lambda: R.cross_check(PLAN, rec, A["mamdani"], altered("anfis", how), models, labels), R.RunStopped)]
    check(f"altered {how}: stopped for Mamdani and ANFIS", all(r))
check("rule tables of other labels: stopped", message(lambda: R.cross_check(PLAN, rec, A["mamdani"], A["anfis"], models, R.rule_labels(TMP / "rules2.csv")), R.RunStopped))
for what, d in (("missing row", A["anfis"].drop(index=7)), ("duplicated row", pd.concat([A["anfis"], A["anfis"].iloc[[7]]]))):
    check(f"{what}: refused", message(lambda: E.check_scores(d, PLAN, "anfis", "inner"), E.ScoreFileError))

print("6. MATLAB problems stop the run: no score file, no selection, the split is named")
body = {"error in training": "error('fake:train', 'training failed');", "warning in training": "info.warnings = 1; info.lastWarning = \"Matrix is singular\";",
        "NaN constant": "fis.Outputs(1).MembershipFunctions(5).Parameters = NaN;", "Inf training error": "info.trainError(end) = Inf;",
        "changed binary function": "fis.Inputs(2).MembershipFunctions(1).Parameters = [-1 -0.5 0.3 0.6];"}
original = R.call_matlab
for n, (name, code) in enumerate(body.items()):
    cwd = TMP / f"fake{n}"
    cwd.mkdir()
    (cwd / "train_anfis.m").write_text("function [fis, info] = train_anfis(fis0, X, y, epochs)\npersistent n\nif isempty(n), n = 0; end\nn = n + 1;\nfis = fis0;\n"
                                       "info = struct('warnings', 0, 'lastWarning', \"\", 'trainError', zeros(epochs, 1));\n" f"if n == 4\n{code}\nend\nend\n")
    R.call_matlab = functools.partial(original, cwd=cwd)
    out = TMP / f"stop{n}"
    text = message(lambda: run(X, y, lines, rules, out), R.RunStopped)
    R.call_matlab = original
    check(f"{name}", "repeat 0, outer fold 0, inner fold 2" in text and [p.name for p in out.iterdir()] == ["inputs.csv"], " | ".join(text.splitlines()[1:4])[:170])
t = pd.read_csv(rules)
for name, d in (("missing rule table", t[~((t.repeat == 0) & (t.inner_fold == 1) & (t.m == 2))]), ("table of another training set", t.assign(n_train=t.n_train + (t.inner_fold == 1)))):
    d.to_csv(TMP / "bad_rules.csv", index=False)
    out = TMP / ("bad_" + name.split()[0])
    text = message(lambda: run(X, y, lines, TMP / "bad_rules.csv", out), R.RunStopped)
    check(name, "rule table" in text and [p.name for p in out.iterdir()] == ["inputs.csv"], " | ".join(text.splitlines()[1:4])[:170])

print("7. guards")
Xn = X.copy()
Xn[5, 3] = np.nan
check("NaN input refused before MATLAB starts", "rejected by input validation" in message(lambda: run(Xn, y, lines, rules, TMP / "nan")) and not (TMP / "nan/inputs.csv").exists())
check("pipeline/evaluate.py still refuses records that are not synthetic", message(lambda: E.Records(X, y, lines, "cleveland"), E.RealDataBlocked))
check("the inner-only record class refuses another source and bad input", message(lambda: R.InnerRecords(X, y, lines, "synthetic"), ValueError) and message(lambda: R.InnerRecords(Xn, y, lines, "cleveland"), ValueError))
lock = TMP / "a/selection_locked.json"
digest = sha256_file(lock)
data = lock.read_bytes()
check("lock file: writing other content refused", message(lambda: E.write_once(lock, data + b" "), FileExistsError) and sha256_file(lock) == digest)
(TMP / "tampered.json").write_bytes(data.replace(b'"candidate": "10"', b'"candidate": "50"', 1))
check("lock file: a changed choice is detected", message(lambda: E.read_selection(TMP / "tampered.json", digest), ValueError))
f = json.loads(R.FREEZE.read_bytes())
f["files_sha256"]["pipeline/selection.py"] = "0" * 64
(TMP / "freeze.json").write_text(json.dumps(f))
keep = R.FREEZE, R.FREEZE_SHA256
R.FREEZE = TMP / "freeze.json"
a = message(R.verify_frozen, R.RunStopped)
R.FREEZE_SHA256 = sha256_file(R.FREEZE)
b = message(R.verify_frozen, R.RunStopped)
R.FREEZE, R.FREEZE_SHA256 = keep
check("changed settings record and changed frozen file are detected", "settings file changed" in a and "pipeline/selection.py" in b)
check("frozen files unchanged after all tests", R.verify_frozen() == 67)

print("8. complete run on the data set with the most rank-deficient trainings (seed 54)")
X4, y4, lines4 = dataset(54, "normal")
sel4, _ = run(X4, y4, lines4, make_rules(X4, y4, lines4, TMP / "rules4.csv"), TMP / "d", quiet=False)
d4 = pd.read_csv(TMP / "d/anfis_inner_diagnostics.csv")
check("complete without a warning although some trainings are rank-deficient", len(sel4) == 51 and (d4["rank"] < 32).any() and (d4.warnings == 0).all(),
      f"{(d4['rank'] < 32).sum()} of 510 trainings with rank below 32, smallest {d4['rank'].min()}")

if len(sys.argv) > 1:
    print("9. regression against the inner scores of the K19 analysis (file from step 5.3, optional)")
    k = pd.read_csv(sys.argv[1])
    k = k[(k.seed == 51) & (k.kind == "normal") & (k.inner_fold > 0)].assign(candidate=lambda d: d.epochs.astype(str))
    j = A["anfis"].merge(k, on=KEY, validate="one_to_one")
    d = (100 * j["score"] - j["matlab"]).abs().max()
    check("same ANFIS scores as in step 5.3", len(j) == len(k) > 0 and d <= 1e-9, f"{len(j)} scores, largest difference {d:.1e}")

print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed" + ("" if all(RESULTS) else " - NOT ALL PASSED"))
sys.exit(0 if all(RESULTS) else 1)
