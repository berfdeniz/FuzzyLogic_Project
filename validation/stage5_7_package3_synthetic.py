"""Stage 5.7, package 3: tests of pipeline/run_package3.py (analysis D, 20 further ANFIS starting points).

Synthetic records only. MATLAB IS NOT STARTED: a labelled Python stand-in writes files of the same format. The stand-in
is not an ANFIS (fixed membership functions, least-squares constants). These tests do NOT verify
matlab/score_anfis_starts.m; validation/stage5_7_package3_matlab_synthetic.py does.
"""
import csv
import dataclasses
import functools
import json
import math
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_7_synthetic_tools as T
from stage5_7_synthetic_tools import E, I, P1, R, ROOT

from pipeline import run_package3 as P3
from pipeline.data import sha256_file
from pipeline.folds import FoldPlan

RESULTS, OPENED, CALLS, CLOSE = [], [], [], []
TMP = Path(tempfile.mkdtemp(prefix="stage5_7_3_"))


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


def files_of(folder):
    """Hashes of stored files of the real runs. Their content is not used here."""
    return {p.name: sha256_file(p) for p in sorted(folder.iterdir())} if folder.exists() else {}


def rows(path):
    return list(csv.DictReader(open(path)))


def forbidden(*a, **k):
    raise AssertionError("not allowed in these tests")


def standin(inputs, folds, jobs, out, purpose, fault=None, stage=None):
    """Reads the exchange files like matlab/score_anfis_starts.m; the least-squares model of the shared test tools."""
    d, q = T.read_csv(inputs), T.read_csv(jobs)
    here = "inner" if (q["inner_fold"] > 0).all() else "outer"
    CALLS.append((here, purpose, q, (TMP / "now/thresholds_locked.json").exists()))
    fault = fault if stage in (None, here) else None
    X, y, lines = d[list(I.INPUTS)].to_numpy(float), d["y"].to_numpy(float), d["line"].to_numpy()
    starts = {k: g[["a", "b", "c"]].to_numpy(float).ravel() for k, g in T.read_csv(P3.STARTS_FILE).groupby("start")}
    split = {s.key: s for s in FoldPlan(T.read_csv(folds)).splits()}
    cache, scores, models, diag = {}, [], [], []
    for k, r, f, j, e in q.itertuples(index=False, name=None):
        if (k, e) not in cache:
            g = starts[k].copy()
            g[1::3] = 2 if e == 10 else 3
            cache[(k, e)] = g, T.normalised(X, g)
        g, N = cache[(k, e)]
        tr, ev = (np.searchsorted(lines, v) for v in (split[(r, f, j)].train_lines, split[(r, f, j)].eval_lines))
        c = np.linalg.solve(N[tr].T @ N[tr] + 1e-6 * np.eye(32), N[tr].T @ y[tr])
        p = N[ev] @ c
        scores += [[k, r, f, j, e, v, x] for v, x in zip(lines[ev], p)]
        models.append([k, r, f, j, e, *g, *c])
        sv = np.linalg.svd(N[tr], compute_uv=False)
        diag.append([k, r, f, j, e, len(tr), len(ev), 0, 0, int(((p < 0) | (p > 1)).sum()), 100 * p.min(), 100 * p.max(), np.abs(c).max(), int((sv > sv[0] * len(tr) * np.finfo(float).eps).sum()), sv[0] / sv[-1], 0.3, 0.3, e])
    used = [[k, *starts[k]] for k in sorted(set(q["start"]))]
    info = {"matlab": T.FROZEN["matlab"], "fuzzy_logic_toolbox": T.FROZEN["fuzzy_logic_toolbox"], "trainings": len(q), "scores": len(scores), "warnings": 0, "complete": "yes"}
    if fault == "error":
        (Path(out) / "matlab_error.txt").write_text("stopped at: start 2, repeat 3, outer fold 2, inner fold 0, 10 epochs\n\ntraining returned NaN or Inf\n")
        return 1, "STOPPED\n"
    if fault == "nan":
        scores[77][6] = float("nan")
    if fault == "one score":
        scores[77][6] += 1e-7
    if fault == "row missing":
        scores.pop(77)
        info["scores"] -= 1
    if fault == "row twice":
        scores.append(scores[77])
        info["scores"] += 1
    if fault == "split tie":
        scores[78][6] = scores[77][6] + 6e-11
    if fault == "close scores in different folds":
        v = sorted(scores, key=lambda t: t[6])
        a, b = next((a, b) for a, b in zip(v, v[1:]) if b[6] - a[6] < 5e-9 and a[0] != b[0] and a[1:3] != b[1:3])
        b[6] = a[6] + 3e-11
        CLOSE.append((a, b))
    if fault == "two starts exchanged":
        n = len(scores) // len(set(q["start"]))
        for a, b in zip(scores[:n], scores[n:2 * n]):
            a[6], b[6] = b[6], a[6]
    if fault == "one training missing":
        models.pop(5)
    if fault == "warning in one training":
        diag[5][7] = 1
    if fault == "fewer epochs run":
        diag[5][17] -= 1
    if fault == "other starting point":
        used[1][3] += 1e-9
    if fault == "other version":
        info["matlab"] = "25.1"
    if fault == "warning recorded":
        info["warnings"] = 1

    def write(name, head, table):
        (Path(out) / name).write_text("\n".join([",".join(P3.JOB[:1] if name == "starts_used.csv" else P3.JOB) + "," + head, *(",".join(f"{v:.17g}" for v in t) for t in table)]) + "\n")

    g = ",".join(f"g{i}" for i in range(1, 19))
    write("scores.csv", "line,score", scores)
    write("models.csv", g + "," + ",".join(f"c{i}" for i in range(1, 33)), models)
    write("diagnostics.csv", "n_train,n_eval,warnings,nonfinite_scores,scores_outside_0_100,min_score_100,max_score_100,max_abs_constant,rank,condition,first_training_error,last_training_error,epochs_run", diag)
    write("starts_used.csv", g, used)
    (Path(out) / "matlab_info.csv").write_text("item,value\n" + "".join(f"{k},{v}\n" for k, v in info.items()))
    return 0, ("Warning: something\n" if fault == "warning printed" else "") + "STAND-IN, not MATLAB\n"


print("Stage 5.7 package 3 tests: synthetic records only, MATLAB not started (Python stand-in, not an ANFIS)")
REAL, STOPPED = P3.OUT, P3.OUT.with_name("package3_stopped_run")  # stopped real run of 2026-12-14, kept as evidence
BEFORE = files_of(REAL), files_of(STOPPED)
print("1. synthetic main analysis (5.5, 5.6) and analysis D, seed 51")
(X, y, lines), src = T.main_results(51, TMP)
SRC = P3.Sources(R.FOLDS, TMP / "inner", sha256_file(TMP / "inner/manifest.json"), TMP / "outer", sha256_file(TMP / "outer/manifest.json"))
MAIN = {b: v["anfis"] for b, v in E.read_selection(src.lock, src.lock_sha256).items() if b != E.FINAL_BLOCK}
E.evaluate = R.E.evaluate = P3.load_cleveland = forbidden
P3.call_matlab = standin
pd.read_csv = recorded_read_csv
LOG = []


def execute(out, log=lambda s: None, src=SRC, data=(X, y, lines), **k):
    return P3.execute(*data, "synthetic", src, out, log, **k)


SUM = execute(TMP / "now", LOG.append)
D = TMP / "now"
print("".join(f"    {s}\n" for s in LOG), end="")
files = sorted(p.name for p in D.iterdir())
man = json.loads((D / "manifest.json").read_text())
check("all files written and hashed", set(files) == {*man["files_sha256"], "manifest.json"} and all(sha256_file(D / f) == h for f, h in man["files_sha256"].items()), f"{len(files)} files, {sum((D / f).stat().st_size for f in files) / 1e6:.0f} MB")
check("only synthetic files, the fold plan and the frozen starting points were opened", {p for p in OPENED if str(ROOT) in p} == {str(R.FOLDS), str(P3.STARTS_FILE)})
heads = {c for f in files if f.endswith(".csv") for c in (D / f).read_text().split("\n", 1)[0].split(",")}
check("no p value, t statistic, sensitivity, specificity or accuracy; evaluate() not called", not heads & {"p", "t", "p_value", "df", "sensitivity", "specificity", "accuracy", "precision", "f1"} and man["p_values"] == "not computed")

print("2. trainings and their order")
check("one inner and one outer MATLAB run, both for the analysis", [c[:2] for c in CALLS] == [("inner", "analysis"), ("outer", "analysis")])
a, b = CALLS[0][2], CALLS[1][2]
check("5,000 inner jobs = 20 starts x 50 blocks x 5 folds; 1,000 outer jobs = 20 x 50; no job twice", len(a) == 5000 and len(b) == 1000 and all(not j[["start", "repeat", "outer_fold", "inner_fold"]].duplicated().any() and set(j["start"]) == set(range(1, 21)) and (j["repeat"] > 0).all() for j in (a, b)) and (b["inner_fold"] == 0).all())
check("start 0 and the final-model block are not trained", not (pd.concat([a, b])["start"] == 0).any() and man["start_0"] == "not trained and not scored again")
check("epochs of the 5.5 lock file in every training", all(str(q.epochs) == MAIN[(q.repeat, q.outer_fold)]["candidate"] for j in (a, b) for q in j.itertuples()), f"{sum(v['candidate'] == '10' for v in MAIN.values())} blocks with 10 epochs")
check("thresholds are locked before the outer run", not CALLS[0][3] and CALLS[1][3])
inn, out = rows(D / "D_inner_scores.csv"), rows(D / "D_outer_scores.csv")
test = {(s.repeat, s.outer_fold): set(s.eval_lines) for s in T.PLAN.splits() if s.inner_fold == 0}
check("no outer test record in any inner score of its block; every test record once per start and repeat", len(inn) == 242400 and len(out) == 60600 == len({(r["start"], r["repeat"], r["line"]) for r in out}) and not any(int(r["line"]) in test[(int(r["repeat"]), int(r["outer_fold"]))] for r in inn), f"{len(inn):,} inner and {len(out):,} outer scores")

print("3. thresholds in plain Python")
Y = dict(zip(lines.tolist(), y.tolist()))
pool = defaultdict(list)
for r in inn:
    pool[(int(r["start"]), int(r["repeat"]), int(r["outer_fold"]))].append((Y[int(r["line"])], round(100 * float(r["score"]), 9)))
lock = {(t["start"], t["repeat"], t["outer_fold"]): t for t in json.loads((D / "thresholds_locked.json").read_text())["thresholds"]}
bad = []
for k, v in pool.items():
    s, c = np.array([x for _, x in v]), np.array([x for x, _ in v])
    J = {t: (s[c == 1] >= t).mean() + (s[c == 0] < t).mean() - 1 for t in np.unique(s)}
    if lock[k]["threshold"] != min(t for t, q in J.items() if q >= max(J.values()) - 1e-12):
        bad.append(k)
check("1,000 Youden thresholds, lowest of equal ones", len(pool) == len(lock) == 1000 and not bad)

print("4. measures in plain Python")
M = {(r["repeat"], r["outer_fold"], r["line"]): (float(r["score"]), int(r["positive"])) for r in rows(TMP / "outer/predictions.csv") if r["model"] == "anfis"}
changed, diffs, series = {"own": defaultdict(list), "main": defaultdict(list)}, defaultdict(list), defaultdict(list)
fold = defaultdict(list)
for r in out:
    k, b = int(r["start"]), (int(r["repeat"]), int(r["outer_fold"]))
    s, (s0, c0) = round(100 * float(r["score"]), 9), M[(r["repeat"], r["outer_fold"], r["line"])]
    changed["own"][k].append((int(r["line"]), (s >= lock[(k, *b)]["threshold"]) != bool(c0)))
    changed["main"][k].append((int(r["line"]), (s >= MAIN[b]["threshold"]) != bool(c0)))
    diffs[k].append(abs(s - s0))
    series[(*b, r["line"])].append(s)
    fold[(k, *b)].append((Y[int(r["line"])], s))
S = {int(r["start"]): r for r in rows(D / "D_starts.csv")}
check("20 rows, starts 1 to 20; start 0 only in its own file", sorted(S) == list(range(1, 21)) and [r["start"] for r in rows(D / "D_reference_start0.csv")] == ["0"] and SUM["starts"] == list(range(1, 21)))
for name in ("own", "main"):
    c = changed[name]
    n1 = {k: sum(x for _, x in v) for k, v in c.items()}
    n4 = {k: len({i for i, x in v if x}) for k, v in c.items()}
    q, share = SUM["classes"][f"{name}_threshold"], sorted(n / 3030 for n in n1.values())
    check(f"{name} threshold: D-1 (of 3,030) and D-4a (of 303) for every start", all(int(S[k][f"D1_changed_{name}_threshold"]) == n1[k] and abs(float(S[k][f"D1_share_{name}_threshold"]) - n1[k] / 3030) < 1e-15 and int(S[k][f"D4a_records_{name}_threshold"]) == n4[k] and abs(float(S[k][f"D4a_share_{name}_threshold"]) - n4[k] / 303) < 1e-15 for k in S), f"D-1 {min(n1.values())} to {max(n1.values())} (synthetic stand-in)")
    check(f"{name} threshold: D-2 (20 shares), D-3 (of 60,600), D-4b (of 303, 200 comparisons)", q["D-2"]["shares"] == 20 and np.allclose([q["D-2"][m] for m in ("min", "median", "max")], [share[0], (share[9] + share[10]) / 2, share[-1]], atol=1e-15)
          and (q["D-3"]["changed"], q["D-3"]["of"]) == (sum(n1.values()), 60600) and (q["D-4b"]["records"], q["D-4b"]["of"], q["D-4b"]["comparisons_per_record"]) == (len({i for v in c.values() for i, x in v if x}), 303, 200))


def plain_auc(v):
    p, n = np.array([s for c, s in v if c]), np.array([s for c, s in v if not c])
    return float(((p[:, None] > n).sum() + 0.5 * (p[:, None] == n).sum()) / (len(p) * len(n)))


def percentile(v, q):
    v, h = sorted(v), q / 100 * (len(v) - 1)
    return v[int(h)] + (h - int(h)) * (v[min(int(h) + 1, len(v) - 1)] - v[int(h)])


A0 = {(int(r["repeat"]), int(r["outer_fold"])): float(r["auc"]) for r in rows(TMP / "outer/metrics_folds.csv") if r["model"] == "anfis"}
auc = {k: plain_auc(v) for k, v in fold.items()}
F = {(int(r["start"]), int(r["repeat"]), int(r["outer_fold"])): r for r in rows(D / "D_folds.csv")}
check("1,000 fold AUCs and differences from the stored AUC of start 0", len(F) == 1000 and all(abs(float(F[k]["auc"]) - auc[k]) < 1e-12 and abs(float(F[k]["auc_difference"]) - (auc[k] - A0[k[1:]])) < 1e-12 for k in F))
mean = {k: math.fsum(auc[(k, *b)] for b in A0) / 50 for k in S}
worst = max(F, key=lambda k: abs(auc[k] - A0[k[1:]]))
q, v = SUM["auc"], sorted(mean.values())
check("mean AUC of every start, its spread over 20 starts and the largest of 1,000 fold differences", all(abs(float(S[k]["mean_auc_variant"]) - mean[k]) < 1e-12 and abs(float(S[k]["difference_mean"]) - (mean[k] - math.fsum(A0.values()) / 50)) < 1e-12 for k in S)
      and np.allclose([q["mean_auc_of_each_start"][m] for m in ("min", "median", "max")], [v[0], (v[9] + v[10]) / 2, v[-1]], atol=1e-12) and q["largest_absolute_fold_difference"]["of"] == 1000 and abs(abs(q["largest_absolute_fold_difference"]["difference"]) - abs(auc[worst] - A0[worst[1:]])) < 1e-12)
v = [abs(t["threshold"] - MAIN[k[1:]]["threshold"]) for k, t in lock.items()]
q = SUM["threshold_absolute_difference"]
check("threshold difference: median and largest of 1,000", q["of"] == 1000 and abs(q["median"] - percentile(v, 50)) < 1e-12 and q["max"] == max(v))
every = [x for v in diffs.values() for x in v]
q = SUM["score_absolute_difference"]
check("score difference: median, 95th percentile and largest, per start (3,030) and in all (60,600)", q["of"] == 60600 and np.allclose([q["median"], q["p95"], q["max"]], [percentile(every, 50), percentile(every, 95), max(every)], rtol=1e-12)
      and all(np.allclose([float(S[k][f"score_difference_{m}"]) for m in ("median", "p95", "max")], [percentile(diffs[k], 50), percentile(diffs[k], 95), max(diffs[k])], rtol=1e-12) for k in S))
w = [max(v) - min(v) for v in series.values()]
q = SUM["score_range_over_starts"]
check("range of each of 3,030 predictions over the 20 starts, without start 0", all(len(v) == 20 for v in series.values()) and q["of"] == 3030 == len(w) and abs(q["median"] - percentile(w, 50)) < 1e-12 and q["above_10_points"] == sum(x > 10 for x in w))

print("5. known answer: 4 records, 2 repeats, 2 starts")
rec = E.Records(X[:4], np.array([0, 0, 1, 1]), lines[:4], "synthetic")
grid = [(r, 1, int(v)) for r in (1, 2) for v in lines[:4]]
main = pd.DataFrame(grid, columns=["repeat", "outer_fold", "line"]).assign(y=[0, 0, 1, 1] * 2, score=[20.0, 40, 60, 80] * 2, positive=[0, 0, 1, 1] * 2, threshold_main=50.0)
o = pd.concat([main[["repeat", "outer_fold", "line"]].assign(start=k, inner_fold=0, epochs=10, score=v) for k, v in ((1, [.2, .4, .45, .8, .2, .4, .6, .8]), (2, [.2, .4, .6, .8] * 2))])
t = [{"start": k, "repeat": r, "outer_fold": 1, "threshold": v} for k, v in ((1, 50.0), (2, 30.0)) for r in (1, 2)]
_, r, p0, s = P3.compare(rec, o, t, pd.Series([1.0, 1.0], index=pd.MultiIndex.from_tuples([(1, 1), (2, 1)])), main, (1, 2))
r_scores = p0["score"].nunique()
own, ref = s["classes"]["own_threshold"], s["classes"]["main_threshold"]
check("D-1: 1 and 2 of 8 with the own threshold, 1 and 0 of 8 with the main threshold", list(r["D1_changed_own_threshold"]) == [1, 2] and list(r["D1_changed_main_threshold"]) == [1, 0] and list(r["D1_share_own_threshold"]) == [1 / 8, 2 / 8])
check("D-3: 3 and 1 of 16; D-4a: 1 record per start; D-4b: 2 and 1 of 4 records", (own["D-3"]["changed"], ref["D-3"]["changed"], own["D-3"]["of"]) == (3, 1, 16) and list(r["D4a_records_own_threshold"]) == [1, 1] and (own["D-4b"]["records"], ref["D-4b"]["records"], own["D-4b"]["of"], own["D-4b"]["comparisons_per_record"]) == (2, 1, 4, 4))
check("range over the starts: one prediction of 8 moves by 15 points", (s["score_range_over_starts"]["above_10_points"], s["score_range_over_starts"]["median"]) == (1, 0.0) and abs(s["score_absolute_difference"]["max"] - 15) < 1e-9)

print("   the 1e-8 rule applies within the predictions of one start on one outer fold")
auc1 = pd.Series([1.0, 1.0], index=pd.MultiIndex.from_tuples([(1, 1), (2, 1)]))


def close(place, gap=3e-11):
    """Sets the score at place = (start, repeat, position) just above the score .2 of start 1, repeat 1, position 0."""
    q = o.reset_index(drop=True)
    q.loc[8 * (place[0] - 1) + 4 * (place[1] - 1) + place[2], "score"] = .2 + gap
    return lambda: P3.compare(rec, q, t, auc1, main, (1, 2))


for name, place in (("another start and another fold", (2, 2, 0)), ("another start, same fold", (2, 1, 0)), ("same start, another fold", (1, 2, 0))):
    check(f"two scores 3e-9 apart, {name}: no stop, both values kept", message(close(place)) == "" and close(place)()[2]["score"].nunique() == r_scores + 1)
check("two scores 3e-9 apart, same start and same fold: stopped", "RoundingAlert" in message(close((1, 1, 1))))
check("same start and fold, 2e-8 apart: no stop (limit 1e-8 unchanged); equal after rounding: no stop", message(close((1, 1, 1), 2e-10)) == "" and message(close((1, 1, 1), 1e-15)) == "")
main9 = pd.DataFrame({"repeat": [1, 1, 2, 2], "outer_fold": 1, "score": [.2, .4, .2 + 3e-11, .8]})
check("the same for start 0: between folds no stop, within a fold stopped", message(lambda: P3.rounded(main9, ["repeat", "outer_fold"])) == "" and "RoundingAlert" in message(lambda: P3.rounded(main9.assign(repeat=1), ["repeat", "outer_fold"])))

print("6. null test: start 0 through the same code must give back the main analysis")
shutil.move(D, TMP / "a")
D = TMP / "a"
CALLS.clear()
s = execute(TMP / "now", starts=(0,))
check("no difference in any AUC, threshold, class or score", all(v["D-3"]["changed"] == v["D-4b"]["records"] == 0 for v in s["classes"].values()) and s["auc"]["largest_absolute_fold_difference"]["difference"] == 0 and s["threshold_absolute_difference"]["max"] == 0 and s["score_absolute_difference"]["max"] == 0)
check("start 0 is sent to MATLAB only with the purpose 'test'", {c[1] for c in CALLS} == {"test"})
check("the analysis of real records refuses start 0 and any other set of starts", all("uses the starts 1 to 20" in message(lambda: P3.execute(X, y, lines, "cleveland", SRC, TMP / "x", lambda s: None, starts=v), I.RunStopped) for v in ((0,), (1, 2), tuple(range(21)))) and not (TMP / "x").exists())
shutil.rmtree(TMP / "now")

print("7. repeated run")
N = TMP / "now"
execute(N)
check("byte-identical files", files == sorted(p.name for p in N.iterdir()) and all((D / f).read_bytes() == (N / f).read_bytes() for f in files), f"{len(files)} files")
shutil.rmtree(N)

print("   complete run in which two outer scores of different starts and folds lie 3e-9 apart")
P3.call_matlab = functools.partial(standin, fault="close scores in different folds", stage="outer")
q = message(lambda: execute(N))
P3.call_matlab = standin
(a, b), w = CLOSE[0], rows(N / "D_predictions.csv") if (N / "D_predictions.csv").exists() else []
got = [float(next((r["score"] for r in w if (int(r["start"]), int(r["repeat"]), int(r["outer_fold"]), int(r["line"])) == (v[0], v[1], v[2], v[5])), "nan")) for v in (a, b)]
check("the run is complete and keeps both scores", q == "" and (N / "manifest.json").exists() and 0 < got[1] - got[0] < 1e-8, f"start {a[0]}, fold {a[1]}/{a[2]} and start {b[0]}, fold {b[1]}/{b[2]}" if q == "" else q[:200])
pooled = [p for p in (N / "D_summary.json", N / "D_starts.csv") if p.exists()]
check("all measures are written", len(pooled) == 2 and len(rows(N / "D_starts.csv")) == 20)
shutil.rmtree(N)

print("8. problems stop the run (three starts)")
MEASURES = {"D_starts.csv", "D_folds.csv", "D_predictions.csv", "D_summary.json", "manifest.json", "D_outer_scores.csv"}
for stage in ("inner", "outer"):
    for fault, text in (("error", "stopped at: start 2, repeat 3"), ("nan", "NaN or Inf"), ("row missing", "rows missing, repeated"), ("row twice", "rows missing, repeated"), ("one score", "exported parameters differ"), ("split tie", "rounding stop rule"),
                        ("two starts exchanged", "exported parameters differ"), ("one training missing", "models or diagnostics"), ("warning in one training", "warning or NaN"), ("fewer epochs run", "number of epochs"),
                        ("other starting point", "other starting points"), ("other version", "version differs"), ("warning printed", "printed a warning"), ("warning recorded", "not complete")):
        P3.call_matlab = functools.partial(standin, fault=fault, stage=stage)
        q = message(lambda: execute(N, starts=(1, 2, 3)))
        left = {p.name for p in N.iterdir()}
        shutil.rmtree(N)
        ok = text in q and not left & MEASURES and ("thresholds_locked.json" in left) == (stage == "outer")
        check(f"{stage} run, {fault}: " + ("no threshold, no outer training" if stage == "inner" else "outer scores not kept, no measure"), ok, "" if ok else q[:250])


def tampering(*a):
    r = standin(*a)
    if CALLS[-1][0] == "outer":
        (N / "thresholds_locked.json").write_bytes((N / "thresholds_locked.json").read_bytes() + b" ")
    return r


P3.call_matlab = tampering
q = message(lambda: execute(N, starts=(1, 2, 3)), I.RunStopped)
check("threshold file changed during the outer run: no manifest", "changed during the run" in q and not (N / "manifest.json").exists())
shutil.rmtree(N)
P3.call_matlab = standin

print("9. changed input files are refused before anything is trained")
n_calls = len(CALLS)


def copy_of(folder, name, edit, new_manifest=False):
    d = TMP / "copy"
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(folder, d)
    (d / name).write_bytes(edit((d / name).read_bytes()))
    if new_manifest:
        m = json.loads((d / "manifest.json").read_text())
        m["files_sha256"][name] = sha256_file(d / name)
        (d / "manifest.json").write_text(json.dumps(m))
    return d


def refused(name, text, **change):
    q = message(lambda: execute(N, src=dataclasses.replace(SRC, **change)))
    check(name, text in q and not N.exists(), "" if text in q else q[:200])


refused("inner scores of step 5.5", "anfis_inner.csv", inner=copy_of(SRC.inner, "anfis_inner.csv", lambda b: b + b"\n"))
refused("lock file of step 5.5", "selection_locked.json", inner=copy_of(SRC.inner, "selection_locked.json", lambda b: b + b"\n"))
refused("predictions of step 5.6", "predictions.csv", outer=copy_of(SRC.outer, "predictions.csv", lambda b: b + b"\n"))
(TMP / "folds.csv").write_bytes(R.FOLDS.read_bytes() + b"\n")
refused("fold plan", "another fold plan", folds=TMP / "folds.csv")


def flip(b):
    t = b.decode().splitlines()
    i = next(i for i, x in enumerate(t) if x.startswith("anfis,"))
    t[i] = t[i][:-1] + str(1 - int(t[i][-1]))
    return ("\n".join(t) + "\n").encode()


d = copy_of(SRC.outer, "predictions.csv", flip, new_manifest=True)
refused("a main class that does not follow from the stored score and threshold, with a matching manifest", "do not belong together", outer=d, outer_manifest_sha256=sha256_file(d / "manifest.json"))
check("other outcomes", "records differ" in message(lambda: execute(N, data=(X, 1 - y, lines)), I.RunStopped) and not N.exists())
keep, P3.STARTS_FILE = P3.STARTS_FILE, TMP / "starts.csv"
P3.STARTS_FILE.write_bytes(keep.read_bytes().replace(b"27.5", b"27.6", 1))
refused("file of the starting points", "starting points changed")
P3.STARTS_FILE = keep
check("an existing output folder", "only once" in message(lambda: execute(D), I.RunStopped))
check("nothing was trained in these cases", len(CALLS) == n_calls)

print("10. guards of the real run (no real record is opened)")
OPENED.clear()
argv, real_out = sys.argv, P3.OUT
P3.OUT = TMP / "real_out"
for args in ([], ["--approved", "yes"]):
    sys.argv = ["run_package3.py", *args]
    check(f"no valid approval date {args}: refused", P3.main() == 2 and not P3.OUT.exists())
keep, P1.PROTOCOL_SHA256 = P1.PROTOCOL_SHA256, "0" * 64
sys.argv = ["run_package3.py", "--approved", "2000-01-01"]
check("another protocol text: stopped before any record is read", "differs from the approved version" in message(P3.main, I.RunStopped) and (P3.OUT / "FAILED.txt").exists() and not OPENED)
check("an existing result folder, also one of a failed run, blocks a second run", P3.main() == 1)
P1.PROTOCOL_SHA256, P3.OUT, sys.argv = keep, real_out, argv
check("the starting points are the frozen file", sha256_file(P3.STARTS_FILE) == P3.STARTS_SHA256 == json.loads(I.FREEZE.read_bytes())["files_sha256"]["data/freeze/anfis_starts.csv"])
check("frozen files unchanged; files of the stopped real run unchanged, no measure among them", I.verify_frozen() == 67 and files_of(STOPPED) == BEFORE[1] and not set(BEFORE[1]) & {*MEASURES - {"D_outer_scores.csv"}}, f"{len(BEFORE[1])} files")
check("real results of package 3 unchanged", files_of(REAL) == BEFORE[0], f"{len(BEFORE[0])} files")

shutil.rmtree(TMP)
print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed" + ("" if all(RESULTS) else " - NOT ALL PASSED"))
print("matlab/score_anfis_starts.m: NOT EXECUTED, not verified by these tests")
sys.exit(0 if all(RESULTS) else 1)
