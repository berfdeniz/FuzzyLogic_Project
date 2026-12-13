"""Stage 5.7, package 2: tests of pipeline/run_package2.py and pipeline/variants.py (analysis C, product operator).

Synthetic records and rule tables only. MATLAB IS NOT STARTED: labelled Python stand-ins write files of the same format.
These tests do NOT verify matlab/score_mamdani.m; validation/stage5_7_package2_matlab_synthetic.py does.
"""
import csv
import dataclasses
import functools
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_7_synthetic_tools as T
from stage5_7_synthetic_tools import E, I, P1, P2, R, ROOT

from pipeline import variants as V
from pipeline.data import sha256_file
from pipeline.mamdani import NoRuleFired, category, infer
from pipeline.metrics import to_score
from stage3_review_synthetic import monotonicity as mono3

RESULTS, OPENED, CALLS = [], [], []
TMP = Path(tempfile.mkdtemp(prefix="stage5_7_2_"))


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def message(fn, exc=Exception):
    try:
        fn()
    except exc as e:
        return f"{type(e).__name__}: {e}"
    return ""


def recorded_read_csv(path, *a, **k):
    OPENED.append(str(path))
    return T.read_csv(path, *a, **k)


def rows(path):
    return list(csv.DictReader(open(path)))


def forbidden(*a, **k):
    raise AssertionError("not allowed in these tests")


def grid_call(axes, tables, op, out):
    CALLS.append(("grid", op, None))
    return T.standin_grid(axes, tables, op, out)


def mamdani_call(inputs, rules, folds, jobs, op, out, **k):
    q = T.read_csv(jobs)
    CALLS.append(("inner" if (q.inner_fold > 0).all() else "outer" if (q.inner_fold == 0).all() else "mixed", op, (T.read_csv(inputs).columns.tolist(), q, (TMP / "now/selection_locked.json").exists())))
    return T.standin_mamdani(inputs, rules, folds, jobs, op, out, **k)


print("Stage 5.7 package 2 tests: synthetic records and tables only, MATLAB not started (Python stand-ins)")
print("1. synthetic main analysis (5.5, 5.6, package 1) and analysis C, seed 51")
(X, y, lines), SRC = T.main_results(51, TMP)
MAIN = E.read_selection(SRC.lock, SRC.lock_sha256)
E.evaluate = R.E.evaluate = P2.load_cleveland = forbidden
P1.call_matlab, V.call_matlab = grid_call, mamdani_call
pd.read_csv = recorded_read_csv
LOG = []


def execute(out, log=lambda s: None, src=SRC, data=(X, y, lines), **k):
    return P2.execute(*data, "synthetic", src, out, log, **k)


SEL = execute(TMP / "now", LOG.append)
C = TMP / "now"
print("".join(f"    {s}\n" for s in LOG), end="")
files = sorted(p.relative_to(C).as_posix() for p in C.rglob("*") if p.is_file())
man = json.loads((C / "manifest.json").read_text())
check("all files written and hashed", set(files) == {*man["files_sha256"], "manifest.json"} and all(sha256_file(C / f) == h for f, h in man["files_sha256"].items()), f"{len(files)} files, 51 of them raw grid scores")
real = [p for p in OPENED if not p.startswith(str(TMP)) and "BytesIO" not in p and not Path(p).name.startswith("scores")]
check("only synthetic files and the fold plan were opened", set(p for p in real if str(ROOT) in p) <= {str(R.FOLDS)} and not any("data/raw" in p or "data/rules" in p or "/results/" in p for p in OPENED), f"{len(OPENED)} files read")
heads = {c for f in files if f.endswith(".csv") for c in (C / f).read_text().splitlines()[0].split(",")}
check("no p value, no t statistic, evaluate() not called", not heads & {"p", "t", "p_value", "df"} and man["p_values"] == "not computed")
check("only the measures of the protocol: no accuracy, sensitivity, specificity, precision or F1", not heads & {"accuracy", "sensitivity", "specificity", "precision", "f1", "positive", "tp"})

print("2. order and number of the score runs")
check("one grid run, one inner run, one outer run, all with the product", [c[:2] for c in CALLS] == [("grid", "prod"), ("inner", "prod"), ("outer", "prod")])
inner_jobs, outer_jobs = CALLS[1][2][1], CALLS[2][2][1]
check("inner: 500 jobs = 50 blocks x 5 folds x 2 m; outer: 50 jobs, each test fold once; no final-model block", len(inner_jobs) == 500 and len(inner_jobs.drop_duplicates()) == 500 and len(outer_jobs) == 50
      and len(outer_jobs[["repeat", "outer_fold"]].drop_duplicates()) == 50 and (inner_jobs.repeat > 0).all() and (outer_jobs.repeat > 0).all())
check("the lock file exists before the outer run and not before the inner run", not CALLS[1][2][2] and CALLS[2][2][2] and [s[:9] for s in LOG if s.startswith(("selection of", "3. outer"))] == ["selection", "3. outer "])
check("MATLAB receives no outcome: line and five inputs only", all(c[2][0] == ["line", *I.INPUTS] for c in CALLS[1:]))
check("outer jobs use the m of the new lock file", all(f"{q.m:g}" == SEL[(q.repeat, q.outer_fold)]["mamdani"]["candidate"] for q in outer_jobs.itertuples()))
inn, out = rows(C / "C_inner_scores.csv"), rows(C / "C_outer_scores.csv")
test = {(s.repeat, s.outer_fold): set(s.eval_lines) for s in T.PLAN.splits() if s.inner_fold == 0}
check("no outer test record in any inner score of its block", len(inn) == 24240 and len(out) == 3030 and not any(int(r["line"]) in test[(int(r["repeat"]), int(r["outer_fold"]))] for r in inn), f"{len(inn):,} inner and {len(out):,} outer scores")

print("3. selection against the frozen code and against plain Python")
plan = V.outer_plan(R.FOLDS)
rec = E.Records(X, y, lines, "synthetic")
df = {m: T.read_csv(SRC.lock.parent / f"{m}_inner.csv", dtype={"candidate": str}, keep_default_na=False) for m in ("mamdani", "anfis", "logreg")}
df = {m: d[d["repeat"] > 0] for m, d in df.items()}
new = E.read_scores(C / "C_inner_scores.csv", plan, "mamdani", "inner")
want = E.select(rec, df | {"mamdani": new})
check("equal to select() of pipeline/evaluate.py for the product scores (50 blocks)", {b: {"mamdani": v["mamdani"]} for b, v in want.items()} == SEL)
check("and for the main scores: the 5.5 lock file comes out again (50 blocks)", V.select_model(rec, "mamdani", df["mamdani"]) == {b: {"mamdani": v["mamdani"]} for b, v in MAIN.items() if b != E.FINAL_BLOCK})
Y = dict(zip(lines.tolist(), y.tolist()))


def plain_auc(pairs):
    pos, neg = [s for a, s in pairs if a], [s for a, s in pairs if not a]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


group = {}
for r in inn:
    group.setdefault((int(r["repeat"]), int(r["outer_fold"])), {}).setdefault(r["candidate"], {}).setdefault(int(r["inner_fold"]), []).append((Y[int(r["line"])], round(float(r["score"]), 9)))
bad = []
for b, g in group.items():
    mean = {c: sum(plain_auc(v) for v in h.values()) / 5 for c, h in g.items()}
    best = "0.5" if mean["0.5"] - mean["2"] >= 0.005 else "2"
    pool = [p for v in g[best].values() for p in v]
    n1 = sum(a for a, _ in pool)
    J = {t: sum(a for a, s in pool if s >= t) / n1 + sum(1 - a for a, s in pool if s < t) / (len(pool) - n1) - 1 for t in {s for _, s in pool}}
    top = min(t for t, v in J.items() if v >= max(J.values()) - 1e-12)
    if (best, top) != (SEL[b]["mamdani"]["candidate"], SEL[b]["mamdani"]["threshold"]):
        bad.append(b)
check("m and threshold of 50 blocks: own AUC, 0.005 rule, Youden index, lowest of equal thresholds", len(group) == 50 and not bad, f"m = 2 in {sum(SEL[b]['mamdani']['candidate'] == '2' for b in SEL)} blocks (synthetic)")

print("4. AUC difference")
group = {}
for r in out:
    group.setdefault((int(r["repeat"]), int(r["outer_fold"])), []).append((Y[int(r["line"])], round(float(r["score"]), 9)))
F = {(int(r["repeat"]), int(r["outer_fold"])): r for r in rows(C / "C_folds.csv")}
M = {(int(r["repeat"]), int(r["outer_fold"])): r for r in rows(SRC.outer / "metrics_folds.csv") if r["model"] == "mamdani"}
check("50 fold AUCs equal a plain count over all pairs; main AUC taken from step 5.6", len(F) == 50 and all(abs(float(F[b]["auc_variant"]) - plain_auc(g)) < 1e-12 and float(F[b]["auc_main"]) == float(M[b]["auc"]) for b, g in group.items()))
diff = {b: float(F[b]["auc_variant"]) - float(M[b]["auc"]) for b in F}
s = rows(C / "C_auc_difference.csv")[0]
v = sorted(diff.values())
mean = math.fsum(v) / 50
pct = [v[int(q)] + (q - int(q)) * (v[int(q) + 1] - v[int(q)]) for q in (0.025 * 49, 0.975 * 49)]
worst = max(diff, key=lambda b: abs(diff[b]))
check("mean, standard deviation, 2.5 and 97.5 percentiles and largest fold difference, product minus min", np.allclose([float(s[f"difference_{q}"]) for q in ("mean", "sd", "p2_5", "p97_5")], [mean, math.sqrt(math.fsum((x - mean) ** 2 for x in v) / 49), *pct], atol=1e-12)
      and abs(abs(float(s["largest_absolute_fold_difference"])) - abs(diff[worst])) < 1e-12 and int(s["folds"]) == 50, f"mean {mean:+.4f}, largest {diff[worst]:+.4f} (synthetic)")
check("m and thresholds of both analyses listed next to each other", all((F[b]["m_main"], float(F[b]["threshold_main"]), F[b]["m_variant"], float(F[b]["threshold_variant"])) == (MAIN[b]["mamdani"]["candidate"], MAIN[b]["mamdani"]["threshold"], SEL[b]["mamdani"]["candidate"], SEL[b]["mamdani"]["threshold"]) for b in F))

print("5. category changes")


def cat(s):
    return "Low" if s < 35 else "High" if s > 65 else "Medium"


main = {(r["repeat"], r["outer_fold"], r["line"]): float(r["score"]) for r in rows(SRC.outer / "predictions.csv") if r["model"] == "mamdani"}
var = {(r["repeat"], r["outer_fold"], r["line"]): round(float(r["score"]), 9) for r in out}
moved = [k for k in var if cat(var[k]) != cat(main[k])]
c = json.loads((C / "C_category_changes.json").read_text())
trans = {a: {b: sum(cat(main[k]) == a and cat(var[k]) == b for k in var) for b in P2.CATEGORIES} for a in P2.CATEGORIES}
check("changed predictions of 3,030, changed records of 303 and all transitions equal a plain count", set(main) == set(var) and (c["predictions"], c["predictions_changed"], c["records"], c["records_changed_at_least_once"]) == (3030, len(moved), 303, len({k[2] for k in moved}))
      and c["from_main_to_variant"] == trans and abs(c["share_of_predictions"] - len(moved) / 3030) < 1e-15 and abs(c["share_of_records"] - len({k[2] for k in moved}) / 303) < 1e-15, f"{len(moved)} predictions, {len({k[2] for k in moved})} records (synthetic)")
check("limits: 35 and 65 are Medium, the next 9-decimal values are Low and High", [int(category(to_score("mamdani", [v]))[0]) for v in (34.999999999, 34.9999999999, 35, 65, 65.0000000001, 65.000000001)] == [0, 1, 1, 1, 1, 2])
small = pd.DataFrame({"repeat": [1, 1, 2, 2], "outer_fold": 1, "line": [1, 2, 1, 2], "y": 0, "score": [30.0, 50, 30, 50]})
k = P2.category_changes(small, small.assign(score=[30.0, 70, 40, 70]))[1]
check("known answer: 3 of 4 predictions, 2 of 2 records", (k["predictions_changed"], k["records_changed_at_least_once"], k["from_main_to_variant"]["Medium"]["High"], k["from_main_to_variant"]["Low"]["Medium"]) == (3, 2, 2, 1))
k = P2.category_changes(small, small.assign(score=[30.0, 70, 30, 50]))[1]
check("known answer: one change in one repeat counts the record once", (k["predictions_changed"], k["records_changed_at_least_once"], k["share_of_records"]) == (1, 1, 0.5))

print("6. monotonicity on the tables of package 1")
t, b1 = T.read_csv(C / "C_monotonicity_tables.csv"), T.read_csv(SRC.package1 / "B_tables.csv")
check("the same 51 tables; min columns are the stored values of package 1", len(t) == 51 and t.rule_table_sha256.equals(b1.rule_table_sha256) and t.share_min.equals(b1.share) and t.max_drop_min.equals(b1.max_drop) and (t.operator == "prod").all())
G, shape = P1.grid()
W, labels, ok = T.own_firing(G, "prod"), I.rule_labels(SRC.rules), []
for r in t.itertuples():
    raw = np.fromfile(C / r.scores_file, "<f8")
    own = T.mamdani_from_firing(W, labels[(r.repeat, r.outer_fold, 0, float(r.m))], product=True)
    ok.append(sha256_file(C / r.scores_file) == r.scores_sha256 and np.abs(raw - own).max() < 1e-9 and np.allclose((r.share, r.max_step, r.max_drop), mono3(raw, shape), atol=1e-9))
check("raw scores and measures of 51 tables equal a separate product inference and the Stage 3 function", all(ok), f"final-model table: min {100 * t.share_min[0]:.2f}%, product {100 * t.share[0]:.2f}% of pairs (synthetic)")
q = T.read_csv(C / "C_monotonicity_summary.csv").set_index(["measure", "operator"])
o = t[t.role == "outer block"]
check("summary: final-model table and 50 outer tables, min, product and paired difference", len(q) == 6 and (q.outer_tables == 50).all() and all(np.isclose(q.loc[(a, "prod"), "median"], o[a].median()) and np.isclose(q.loc[(a, "min (package 1)"), "median"], o[a + "_min"].median())
      and np.isclose(q.loc[(a, "prod - min"), "median"], (o[a] - o[a + "_min"]).median()) and np.isclose(q.loc[(a, "prod - min"), "final_model_table"], t[a][0] - t[a + "_min"][0]) for a in ("share", "max_drop")))

print("7. null test: the same code with min must give back the main analysis")
shutil.move(C, TMP / "a")
C = TMP / "a"
null = execute(TMP / "now", op="min")
N = TMP / "now"
z = rows(N / "C_folds.csv")
check("m and thresholds of step 5.5 in all 50 blocks", null == {b: {"mamdani": v["mamdani"]} for b, v in MAIN.items() if b != E.FINAL_BLOCK})
check("every AUC difference is exactly 0", len(z) == 50 and all(float(r["auc_difference"]) == 0 for r in z))
check("no category change", json.loads((N / "C_category_changes.json").read_text())["predictions_changed"] == 0)
w = T.read_csv(N / "C_monotonicity_tables.csv")
check("monotonicity measures of package 1 in all 51 tables", np.abs(w.share - w.share_min).max() == 0 and np.abs(w.max_drop - w.max_drop_min).max() < 1e-9)
shutil.rmtree(N)

print("8. repeated run")
execute(TMP / "now")
check("byte-identical files", files == sorted(p.relative_to(N).as_posix() for p in N.rglob("*") if p.is_file()) and all((C / f).read_bytes() == (N / f).read_bytes() for f in files), f"{len(files)} files")
shutil.rmtree(N)

print("9. problems stop the run")
P1.call_matlab = lambda axes, tables, op, out: (shutil.copy(TMP / "grid.bin", Path(out) / "scores.bin"), shutil.copy(TMP / "grid_info.csv", Path(out) / "matlab_info.csv"), (0, "STAND-IN, not MATLAB\n"))[2]
np.concatenate([np.fromfile(C / f, "<f8") for f in t.scores_file]).astype("<f8").tofile(TMP / "grid.bin")
(TMP / "grid_info.csv").write_text("item,value\n" + "".join(f"{k},{v}\n" for k, v in man["matlab"]["grid"].items()))
MEASURES = {"C_folds.csv", "C_auc_difference.csv", "C_predictions.csv", "C_category_changes.json", "manifest.json"}


def failed(fault, stage):
    V.call_matlab = functools.partial(mamdani_call, fault=fault, stage=stage)
    q = message(lambda: execute(N))
    left = {p.name for p in N.iterdir()}
    shutil.rmtree(N)
    V.call_matlab = mamdani_call
    return q, left


for stage in ("inner", "outer"):
    for fault, text in (("error", "stopped at: repeat 3"), ("nan", "NaN"), ("row missing", "1 expected rows missing"), ("row twice", "duplicated"), ("one score", "scores differ by"), ("split tie", "rounding stop rule"),
                        ("other operator", "another operator"), ("other version", "version differs"), ("warning printed", "printed a warning"), ("warning recorded", "not complete")):
        q, left = failed(fault, stage)
        none = not left & MEASURES and "C_outer_scores.csv" not in left and ("selection_locked.json" in left) == (stage == "outer")
        check(f"{stage} run, {fault}: " + ("no lock file, no outer score, no measure" if stage == "inner" else "outer scores not kept, no measure"), text in q and none, "" if text in q and none else q[:200])


def tampering(*a):
    r = mamdani_call(*a)
    if CALLS[-1][0] == "outer":
        (N / "selection_locked.json").write_bytes((N / "selection_locked.json").read_bytes() + b" ")
    return r


V.call_matlab = tampering
q = message(lambda: execute(N), I.RunStopped)
check("lock file changed during the outer run: no manifest", "changed during the run" in q and not (N / "manifest.json").exists())
shutil.rmtree(N)
V.call_matlab = mamdani_call
check("no rule fires: the Python reference stops", "no rule fires" in message(lambda: infer(np.zeros((2, 108)), np.ones(108, int), "prod"), NoRuleFired))

print("10. changed input files are refused before anything is scored")
n_calls = len(CALLS)


def refused(name, text, **change):
    q = message(lambda: execute(N, src=dataclasses.replace(SRC, **change)))
    check(name, text in q and not N.exists(), "" if text in q else q[:200])


def copy_of(folder, name, edit):
    d = TMP / "copy"
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(folder, d)
    (d / name).write_bytes(edit((d / name).read_bytes()))
    return d


def altered(path):
    (TMP / ("altered_" + path.name)).write_bytes(path.read_bytes() + b"\n")
    return TMP / ("altered_" + path.name)


refused("predictions of step 5.6", "predictions.csv", outer=copy_of(SRC.outer, "predictions.csv", lambda b: b.replace(b"1", b"2", 1)))
refused("result table of package 1", "files of package 1 changed", package1=copy_of(SRC.package1, "B_tables.csv", lambda b: b + b"\n"))
refused("raw grid scores of package 1", "files of package 1 changed", package1=copy_of(SRC.package1, "B_grid_scores/min_00_00.bin", lambda b: b[:-8] + b"\0" * 8))
refused("rule tables", "other rule tables", rules=altered(SRC.rules))
refused("fold plan", "other rule tables, folds", folds=altered(SRC.folds))
refused("lock file of step 5.5", "another lock file", lock=altered(SRC.lock))
q = message(lambda: execute(N, data=(X + np.array([1.0, 0, 0, 0, 0]), y, lines)), I.RunStopped)
check("other records", "records differ" in q and not N.exists())
q = message(lambda: execute(N, data=(X, 1 - y, lines)), I.RunStopped)
check("other outcomes", "records differ" in q and not N.exists())
check("an existing output folder", "only once" in message(lambda: execute(C), I.RunStopped))
check("nothing was scored in these cases", len(CALLS) == n_calls)

print("11. guards of the real run (no real record is opened)")
OPENED.clear()
argv, real_out = sys.argv, P2.OUT
P2.OUT = TMP / "real_out"
for args in ([], ["--approved", "yes"]):
    sys.argv = ["run_package2.py", *args]
    check(f"no valid approval date {args}: refused", P2.main() == 2 and not P2.OUT.exists())
keep, P1.PROTOCOL_SHA256 = P1.PROTOCOL_SHA256, "0" * 64
sys.argv = ["run_package2.py", "--approved", "2000-01-01"]
check("another protocol text: stopped before any record is read", "differs from the approved version" in message(P2.main, I.RunStopped) and (P2.OUT / "FAILED.txt").exists() and not OPENED)
check("an existing result folder, also one of a failed run, blocks a second run", P2.main() == 1)
P1.PROTOCOL_SHA256, P2.OUT, sys.argv = keep, real_out, argv
check("the real run is bound to the stored manifests of steps 5.6 and package 1", sha256_file(P1.OUTER / "manifest.json") == P1.OUTER_MANIFEST_SHA256 and sha256_file(P1.OUT / "manifest.json") == P2.PACKAGE1_MANIFEST_SHA256)
check("records other than synthetic ones need the source name 'cleveland'", "only for the Cleveland data" in message(lambda: V.VariantRecords(X, y, lines, "other")) and "RealDataBlocked" in message(lambda: E.Records(X, y, lines, "cleveland")))
check("frozen files unchanged; no real result of package 2 exists", I.verify_frozen() == 67 and not P2.OUT.exists())

shutil.rmtree(TMP)
print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed" + ("" if all(RESULTS) else " - NOT ALL PASSED"))
print("matlab/score_mamdani.m: NOT EXECUTED, not verified by these tests")
sys.exit(0 if all(RESULTS) else 1)
