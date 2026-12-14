"""Stage 5.7, package 4: tests of pipeline/run_package4.py and pipeline/variant_measures.py (analyses E and F).

Synthetic records and rule tables only. MATLAB IS NOT STARTED: labelled Python stand-ins write files of the same format,
so these tests do not verify a MATLAB file; validation/stage5_7_package45_matlab_synthetic.py does.
"""
import dataclasses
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

from pipeline import run_package4 as P4
from pipeline import variant_measures as M
from pipeline import variants as V
from pipeline.data import sha256_file

RESULTS, OPENED, CALLS = [], [], []
TMP = Path(tempfile.mkdtemp(prefix="stage5_7_4_"))
SCALE = {"mamdani": 1, "anfis": 100, "logreg": 100}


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


def same_files(a, b):
    f = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    return f == sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file()) and all((a / x).read_bytes() == (b / x).read_bytes() for x in f)


print("Stage 5.7 package 4 tests: synthetic records and tables only, MATLAB not started (Python stand-ins)")
(X, y, lines), S = T.main_results(51, TMP)
SRC = M.Sources(S.rules, S.folds, TMP / "inner", sha256_file(TMP / "inner/manifest.json"), TMP / "outer", sha256_file(TMP / "outer/manifest.json"))
thalach = X[:, 2] * (208 - 0.7 * X[:, 0]) / 100
outcome = dict(zip(lines.tolist(), y.tolist()))
MAIN = K.lock(SRC.lock)
MAIN = {b: v for b, v in MAIN.items() if b != (0, 0)}
E.evaluate = R.E.evaluate = M.load_cleveland = forbidden
pd.read_csv = recorded
T.PLAN = V.outer_plan(S.folds)


def mamdani(inputs, rules, folds, jobs, op, out, **k):
    q = T.read_csv(jobs)
    CALLS.append(("E", "inner" if (q.inner_fold > 0).all() else "outer" if (q.inner_fold == 0).all() else "mixed", op, q, [p.parent.name for p in TMP.glob("*/selection_locked.json")], T.read_csv(inputs).columns.tolist()))
    return T.standin_mamdani(inputs, rules, folds, jobs, op, out, **k)


def chosen(path):
    return {(r.repeat, r.outer_fold): (float(r.m), int(r.epochs)) for r in T.read_csv(path).itertuples()}


def main_code(inputs, rules, out, stage, selection=None, fault=None, where=None):
    CALLS.append(("F", stage, T.read_csv(inputs), [p.parent.parent.name for p in TMP.glob("*/inner/selection_locked.json")], selection))
    code, text = T.main_run(inputs, rules, out, stage, selection)
    if fault and where == stage:
        for name in ("mamdani", "anfis"):
            f = Path(out) / f"{name}_{stage}.csv"
            rows = f.read_text().splitlines()
            if fault == f"{name} nan":
                rows[40] = rows[40].rsplit(",", 1)[0] + ",NaN"
            if fault == f"{name} one score":
                a, b = rows[40].rsplit(",", 1)
                rows[40] = f"{a},{float(b) + 1e-5:.17g}"
            if fault == f"{name} row missing":
                rows.pop(40)
            f.write_text("\n".join(rows) + "\n")
        if fault == "other version":
            f = Path(out) / "matlab_info.csv"
            f.write_text(f.read_text().replace(T.FROZEN["matlab"], "25.1"))
        if fault == "warning printed":
            text = "Warning: something\n" + text
        if fault == "error":
            (Path(out) / "matlab_error.txt").write_text("stopped at: repeat 3\n\ntraining returned NaN or Inf\n")
            code = 1
    return code, text


def set_f(fault=None, where=None):
    I.call_matlab = lambda inputs, rules, folds, out: main_code(inputs, rules, out, "inner", None, fault, where)
    R.call_matlab = lambda inputs, rules, folds, sel, out: main_code(inputs, rules, out, "outer", chosen(sel), fault, where)


V.call_matlab = mamdani
set_f()


def run_e(out, log=lambda s: None, src=SRC, data=(X, y, lines)):
    return P4.execute_E(*data, "synthetic", src, out, log)


def run_f(out, log=lambda s: None, src=SRC, th=thalach, **k):
    return P4.execute_F(X, th, y, lines, "synthetic", src, out, log, **k)


print("1. analysis E: direction constraints off")
LOG = []
run_e(TMP / "E", LOG.append)
e = TMP / "E"
man = json.loads((e / "manifest.json").read_text())
check("all files written and hashed; no p value", {p.name for p in e.iterdir()} == {*man["files_sha256"], "manifest.json"} and all(sha256_file(e / f) == h for f, h in man["files_sha256"].items()) and man["p_values"] == "not computed", f"{len(man['files_sha256']) + 1} files")
heads = {c for f in e.glob("*.csv") for c in f.read_text().splitlines()[0].split(",")}
check("no column with a p or t value", not heads & {"p", "t", "p_value", "df"})
old = [r for r in K.rd(SRC.rules) if r["repeat"] != "0"]
new = K.rd(e / "E_rule_tables.csv")
want = [1 if float(r["p_tilde"]) < 0.35 else 3 if float(r["p_tilde"]) > 0.65 else 2 for r in old]
key = ("repeat", "outer_fold", "inner_fold", "m", "rule")
check("labels of 64,800 rules: p_tilde with the limits 0.35 and 0.65, same order as the stored tables", [int(r["out_mf"]) for r in new] == want and all(a[k] == b[k] for a, b in zip(old, new) for k in key) and len(new) == 64800)
check("every empty rule is Medium", all(int(r["out_mf"]) == 2 for r in new if float(r["S"]) == 0), f"{sum(float(r['S']) == 0 for r in new):,} empty rules")
ch = K.rd(e / "E_label_changes.csv")
pr = K.pairs(2)
g = {}
for r in new:
    if r["inner_fold"] == "0":
        g.setdefault((r["repeat"], r["outer_fold"], r["m"]), []).append((int(r["out_mf"]), int(r["out_mf_main"]), float(r["S"])))
ok = len(ch) == len(g) == 100
for r in ch:
    v = g[(r["repeat"], r["outer_fold"], r["m"])]
    ok &= (int(r["labels_changed"]), int(r["changed_with_support"]), int(r["neighbours_against_direction"]), int(r["neighbours_against_direction_main"])) == (sum(a != b for a, b, _ in v), sum(a != b and s >= 3 for a, b, s in v), sum(v[i][0] > v[j][0] for i, j in pr), sum(v[i][1] > v[j][1] for i, j in pr))
check("changed labels and neighbours against the direction in 100 tables; none in the main tables", ok and all(r["neighbours_against_direction_main"] == "0" for r in ch))
c = [q for q in CALLS if q[0] == "E"]
check("one inner run (500 jobs, both m) and one outer run (50 jobs, each test fold once), operator min, no outcome handed over", [q[1] for q in c] == ["inner", "outer"] and len(c[0][3]) == 500 and len(c[1][3]) == 50 == len(c[1][3][["repeat", "outer_fold"]].drop_duplicates())
      and all(q[2] == "min" and q[5] == ["line", *I.INPUTS] and (q[3].repeat > 0).all() for q in c))
check("the selection is locked after the inner run and before the outer run", "E" not in c[0][4] and "E" in c[1][4])
inn, out = K.rd(e / "E_inner_scores.csv"), K.rd(e / "E_outer_scores.csv")
lab = {}
for r in new:
    lab.setdefault((*K.block(r), int(r["inner_fold"]), float(r["m"])), []).append(int(r["out_mf"]))
index = {v: i for i, v in enumerate(lines.tolist())}
worst = 0.0
for part in (inn, out):
    h = {}
    for r in part:
        h.setdefault((*K.block(r), int(r["inner_fold"]), float(r["candidate"])), []).append((index[int(r["line"])], float(r["score"])))
    worst = max(worst, max(np.abs(K.scores(K.firing(X[[i for i, _ in v]], 2), np.array(lab[k])) - [s for _, s in v]).max() for k, v in h.items()))
check("27,270 scores against a separate inference", len(inn) == 24240 and len(out) == 3030 and worst < 1e-9, f"largest difference {worst:.1e}")
LE = K.lock(e / "selection_locked.json")
check("m and threshold of 50 blocks chosen again in plain Python", {b: v["mamdani"] for b, v in LE.items()} == K.choose(inn, outcome, 1, "2"))
wrong, fig = K.check_measures(e, "E", {"mamdani": out}, LE, MAIN, SRC.outer, outcome, SCALE)
check("all measures recomputed: 6 metrics, AUC difference, selections, changed classes", not wrong, str(wrong[:3]) if wrong else f"synthetic, not a finding: {fig}")
keep = P4.unconstrained_tables
P4.unconstrained_tables = lambda p: (lambda t: t.assign(out_mf=t["out_mf_main"]))(keep(p))
_, text = run_e(TMP / "E0")
P4.unconstrained_tables = keep
d = K.rd(TMP / "E0/E_auc_differences.csv")[0]
check("null test: with the constrained labels the main analysis comes out again", text["mamdani"]["classes"]["predictions_changed"] == 0 == text["mamdani"]["selection"]["blocks_with_another_candidate"] and text["mamdani"]["selection"]["threshold_absolute_difference"]["max"] == 0 == float(d["largest_absolute_fold_difference"]))
run_e(TMP / "E1")
check("second run: byte-identical files", same_files(e, TMP / "E1"))

print("2. analysis F: HR% with 220 - age")
CALLS.clear()
LOG = []
run_f(TMP / "F", LOG.append)
f = TMP / "F"
man = json.loads((f / "manifest.json").read_text())
disk = {p.relative_to(f).as_posix() for p in f.rglob("*") if p.is_file()}
check("all files written and hashed, the files of the inner step too; no p value", disk == {*man["files_sha256"], "manifest.json"} and all(sha256_file(f / a) == h for a, h in man["files_sha256"].items()), f"{len(disk)} files")
heads = {c for a in f.rglob("*.csv") for c in a.read_text().splitlines()[0].split(",")}
check("no column with a p or t value", not heads & {"p", "t", "p_value", "df"})
XF = X.copy()
XF[:, 2] = [100 * h / (220 - a) for h, a in zip(thalach, X[:, 0])]
got = T.read_csv(f / "inner/inputs.csv")
check("only HR% changes: 100 * thalach / (220 - age); the other inputs, lines and outcomes are the stored ones", np.allclose(got[list(I.INPUTS)], XF, atol=1e-12) and np.array_equal(np.delete(got[list(I.INPUTS)].to_numpy(), 2, 1), np.delete(X, 2, 1)) and np.array_equal(got["y"], y) and np.array_equal(got["line"], lines))
check("both MATLAB runs received these inputs", len(CALLS) == 2 and all(q[2].equals(got) for q in CALLS))
tab = {}
for r in K.rd(f / "F_rule_tables.csv"):
    tab.setdefault((*K.block(r), int(r["inner_fold"]), float(r["m"])), []).append(r)
role = {}
for r in K.rd(SRC.folds):
    role.setdefault(K.block(r), {})[int(r["line"])] = (r["set"], int(r["inner_fold"]))
WF = K.firing(XF, 2)


def training(b, j):
    return [index[i] for i, (s, k) in sorted(role[b].items()) if s == "train" and k != j]


gap, labels_ok = 0.0, True
some = [k for i, k in enumerate(sorted(tab)) if i % 12 == 0]
for k in some:
    i = training(k[:2], k[2])
    SS, p, q = K.table(WF[i], y[i].astype(float), k[3], 2)
    t = tab[k]
    gap = max(gap, np.abs(SS - [float(r["S"]) for r in t]).max(), np.abs(p - [float(r["p_tilde"]) for r in t]).max(), np.abs(q - [float(r["p_star"]) for r in t]).max())
    labels_ok &= all(int(r["out_mf"]) == (1 if a < 0.35 else 3 if a > 0.65 else 2) or min(abs(a - 0.35), abs(a - 0.65)) < 1e-6 for r, a in zip(t, q))
check(f"600 tables; {len(some)} of them made again with another isotonic solver", len(tab) == 600 and gap < 1e-6 and labels_ok, f"largest difference {gap:.1e}")
check("fold plan without the final-model block, otherwise the saved plan", K.rd(f / "F_fold_plan.csv") == [r for r in K.rd(SRC.folds) if r["repeat"] != "0"])
check("the selection is locked after the inner run and before the outer run", "F" not in CALLS[0][3] and "F" in CALLS[1][3])
LF = K.lock(f / "inner/selection_locked.json")
check("the outer run uses the new selection, not the one of step 5.5", CALLS[1][4] == {b: (float(v["mamdani"][0]), int(v["anfis"][0])) for b, v in LF.items()} and LF != MAIN)
ok = all({b: v[m] for b, v in LF.items()} == K.choose(K.rd(f / f"inner/{m}_inner.csv"), outcome, SCALE[m], pre) for m, pre in (("mamdani", "2"), ("anfis", "10"), ("logreg", "none")))
check("m, epochs and thresholds of 50 blocks and three models chosen again in plain Python", ok and len(LF) == 50)
raw = {m: K.rd(f / f"F_{m}_outer.csv") for m in SCALE}
wrong, fig = K.check_measures(f, "F", raw, LF, MAIN, SRC.outer, outcome, SCALE)
check("all measures of three models recomputed", not wrong, str(wrong[:3]) if wrong else f"synthetic, not a finding: {fig}")
worst = 0.0
for r in K.rd(f / "F_logreg_outer_models.csv"):
    b = K.block(r)
    beta = np.array([float(r["intercept"]), *(float(r[c]) for c in I.INPUTS)])
    i = training(b, 0)
    D = np.c_[np.ones(303), XF]
    worst = max(worst, np.abs(D[i].T @ (1 / (1 + np.exp(-D[i] @ beta)) - y[i]) / np.abs(D).max(0)).max())
check("logistic regression: 50 outer fits solve the score equations on the new inputs", worst < 1e-5, f"largest residual {worst:.1e}")
_, text = run_f(TMP / "F0", formula=lambda a, h: X[:, 2])
check("null test: with the HR% of the main analysis all three models come out again", all(v["classes"]["predictions_changed"] == 0 == v["selection"]["blocks_with_another_candidate"] and v["selection"]["threshold_absolute_difference"]["max"] == 0 for v in text.values())
      and all(float(r["largest_absolute_fold_difference"]) == 0 for r in K.rd(TMP / "F0/F_auc_differences.csv")))
run_f(TMP / "F1")
check("second run: byte-identical files", same_files(f, TMP / "F1"))
for a in ("E0", "E1", "F0", "F1"):
    shutil.rmtree(TMP / a)
real = {p for p in OPENED if str(ROOT) in p}
check("only synthetic files and the saved fold plan were read", real <= {str(R.FOLDS)} and not any("data/raw" in p or "/results/" in p for p in OPENED), f"{len(OPENED)} files read")

print("3. problems stop the run; nothing after the problem is written")
N = TMP / "now"


def stopped(fn):
    q = message(fn)
    left = {p.relative_to(N).as_posix() for p in N.rglob("*") if p.is_file()} if N.exists() else set()
    shutil.rmtree(N, ignore_errors=True)
    return q, left


for stage in ("inner", "outer"):
    for fault, reason in (("error", "stopped at: repeat 3"), ("nan", "NaN"), ("row missing", "1 expected rows missing"), ("one score", "scores differ by"), ("split tie", "rounding stop rule"), ("other version", "version differs"), ("warning printed", "printed a warning")):
        V.call_matlab = functools.partial(mamdani, fault=fault, stage=stage)
        q, left = stopped(lambda: run_e(N))
        ok = reason in q and not left & {"E_outer_scores.csv", "E_folds.csv", "manifest.json"} and ("selection_locked.json" in left) == (stage == "outer")
        check(f"E, {stage} run, {fault}", ok, "" if ok else q[:200])
V.call_matlab = mamdani
job = P4.RuleGenerationJob
cache = {}


class Cached(job):
    """The same tables again; only the repeated computation is saved."""
    def __call__(self, split):
        if split.key not in cache:
            super().__call__(split)
            cache[split.key] = {k: v for k, v in self.tables.items() if k[:3] == split.key}
        self.tables.update(cache[split.key])


P4.RuleGenerationJob = Cached
for stage in ("inner", "outer"):
    for fault, reason in (("error", "stopped at: repeat 3"), ("anfis nan", "NaN"), ("mamdani row missing", "1 expected rows missing"), ("anfis one score", "scores differ"), ("mamdani one score", "scores differ"), ("other version", "version differs"), ("warning printed", "printed a warning")):
        set_f(fault, stage)
        q, left = stopped(lambda: run_f(N))
        ok = reason in q and not any(a.startswith("F_") and ("outer" in a or "folds.csv" in a) for a in left) and "manifest.json" not in left and ("inner/selection_locked.json" in left) == (stage == "outer")
        check(f"F, {stage} run, {fault}", ok, "" if ok else q[:200])
set_f()
n = len(CALLS)
for name, value in (("HR% above 130", 178.0), ("HR% below 40", 50.0), ("missing heart rate", np.nan), ("infinite heart rate", np.inf)):
    th = thalach.copy()
    th[7] = value * (1.35 if value == 178.0 else 1)
    q, left = stopped(lambda: run_f(N, th=th))
    check(f"F, {name}: stopped before any table", "no table was made" in q and not left, "" if "no table" in q else q[:200])
check("nothing was scored in these cases", len(CALLS) == n)

print("4. changed inputs are refused before anything is scored")


def altered(folder, name):
    d = TMP / "copy"
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(folder, d)
    (d / name).write_bytes((d / name).read_bytes() + b"\n")
    return d


def changed(path):
    (TMP / path.name).with_suffix(".changed").write_bytes(path.read_bytes() + b"\n")
    return (TMP / path.name).with_suffix(".changed")


for name, reason, change in (("rule tables", "other rule tables or folds", lambda: {"rules": changed(SRC.rules)}), ("fold plan", "other rule tables or folds", lambda: {"folds": changed(Path(SRC.folds))}),
                             ("lock file of step 5.5", "files of step 5.5 changed", lambda: {"inner": altered(SRC.inner, "selection_locked.json")}), ("predictions of step 5.6", "files of step 5.6 changed", lambda: {"outer": altered(SRC.outer, "predictions.csv")})):
    src = dataclasses.replace(SRC, **change())
    q = [stopped(lambda fn=fn: fn(N, src=src)) for fn in (run_e, run_f)]
    check(name, all(reason in a and not b for a, b in q), "" if all(reason in a for a, _ in q) else q[0][0][:200])
q = stopped(lambda: run_e(N, data=(X + np.array([1.0, 0, 0, 0, 0]), y, lines)))
check("other records", "records differ" in q[0] and not q[1])
check("an existing output folder", "only once" in message(lambda: run_e(e)) and "only once" in message(lambda: run_f(f)))
q = stopped(lambda: P4.execute_F(X, thalach, y, lines, "cleveland", SRC, N, lambda s: None, formula=lambda a, h: X[:, 2]))
check("another formula in a run marked as real", "the analysis uses 220 - age" in q[0] and not q[1])
check("nothing was scored in these cases", len(CALLS) == n)

print("5. guards of the real run (no real record is opened)")
OPENED.clear()
argv, real_out = sys.argv, dict(P4.OUT)
for letter in "EF":
    P4.OUT[letter] = TMP / f"real_{letter}"
    for args in ([], ["--approved", "yes"]):
        sys.argv = ["run_package4.py", letter, *args]
        check(f"{letter}, no valid approval date {args}: refused", P4.main() == 2 and not P4.OUT[letter].exists())
    keep, P1.PROTOCOL_SHA256 = P1.PROTOCOL_SHA256, "0" * 64
    sys.argv = ["run_package4.py", letter, "--approved", "2000-01-01"]
    q = message(P4.main, I.RunStopped)
    P1.PROTOCOL_SHA256 = keep
    check(f"{letter}, another protocol text: stopped before any record is read", "differs from the approved version" in q and (P4.OUT[letter] / "FAILED.txt").exists() and str(ROOT) not in (P4.OUT[letter] / "FAILED.txt").read_text())
    sys.argv = ["run_package4.py", letter, "--approved", "2000-01-01"]
    check(f"{letter}, an existing result folder, also one of a failed run, blocks a second run", P4.main() == 1)
sys.argv = ["run_package4.py"]
check("no analysis named: refused", P4.main() == 2)
P4.OUT, sys.argv = real_out, argv
check("no real record was opened", not any("data/raw" in p for p in OPENED))
check("the real run is bound to the stored manifests of steps 5.5 and 5.6", sha256_file(M.REAL.inner / "manifest.json") == M.REAL.inner_manifest_sha256 and sha256_file(M.REAL.outer / "manifest.json") == M.REAL.outer_manifest_sha256)
check("67 frozen files unchanged", I.verify_frozen() == 67)
shutil.rmtree(TMP)
print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed" + ("" if all(RESULTS) else " - NOT ALL PASSED"))
print("MATLAB files: NOT EXECUTED, not verified by these tests")
sys.exit(0 if all(RESULTS) else 1)
