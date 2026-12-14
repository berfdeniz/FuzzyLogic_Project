"""Stage 5.7, package 3: independent check of the real results in results/stage5_7/package3 (analysis D).

Imports nothing from pipeline/ and does not start MATLAB. The ANFIS output is recomputed from the exported parameters;
thresholds, AUC, class changes D-1 to D-4b and the score measures are written again here and compared with the stored
files. The trainings themselves are not repeated.
"""
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

R = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
D, M5, M6 = (R / "results" / f for f in ("stage5_7/package3", "stage5_5", "stage5_6"))
n = [0, 0]


def ck(name, ok, d=""):
    n[0] += 1
    n[1] += bool(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({d})" if d else ""), flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rd(p):
    return list(csv.DictReader(open(p)))


def block(r):
    return int(r["repeat"]), int(r["outer_fold"])


print("Stage 5.7 package 3: independent check of the real results (stored files only, MATLAB not started)")
man = json.loads((D / "manifest.json").read_text())
disk = {p.name for p in D.iterdir()}
ck("file list and hashes", disk == {*man["files_sha256"], "manifest.json", "run_log.txt"} and all(sha(D / f) == h for f, h in man["files_sha256"].items()), f"{len(disk)} files")
src = {"starts": (R / "data/freeze/anfis_starts.csv", "570f531a"), "folds": (R / "data/splits/cleveland_nested_cv_folds.csv", "6ad79ef6"), "lock": (M5 / "selection_locked.json", "74ea1fd2"), "inner_manifest": (M5 / "manifest.json", "c7f0987e"), "outer_manifest": (M6 / "manifest.json", "71626c17")}
ck("inputs are the frozen starting points and folds and the stored results of start 0", all(man["inputs_sha256"][k] == sha(p) and sha(p).startswith(h) for k, (p, h) in src.items()) and man["source"] == "cleveland")
heads = {c for f in disk if f.endswith(".csv") for c in open(D / f).readline().strip().split(",")}
ck("no p value, sensitivity, specificity or other threshold metric", man["p_values"] == "not computed" and not heads & {"p", "t", "p_value", "sensitivity", "specificity", "accuracy", "precision", "f1"})

role = {(*block(r), int(r["line"])): (r["set"], int(r["inner_fold"])) for r in rd(src["folds"][0])}
rec = {int(r["line"]): ([float(r[k]) for k in ("age", "cp_asym", "hr_pct", "oldpeak", "exang")], int(r["y"])) for r in rd(M6 / "inputs.csv")}
old = {(b["repeat"], b["outer_fold"]): b["models"]["anfis"] for b in json.loads(src["lock"][0].read_text())["blocks"] if b["repeat"] > 0}
S = {s: rd(D / f"D_{s}_scores.csv") for s in ("inner", "outer")}
P = {s: {(int(r["start"]), *block(r), int(r["inner_fold"])): r for r in rd(D / f"D_{s}_models.csv")} for s in S}
G = {s: rd(D / f"D_{s}_diagnostics.csv") for s in S}
ALL = set(range(1, 21))
ck("5,000 inner and 1,000 outer trainings: starts 1 to 20, 50 blocks, no start 0, no final-model block", set(P["inner"]) == {(k, *b, j) for k in ALL for b in old for j in range(1, 6)} and set(P["outer"]) == {(k, *b, 0) for k in ALL for b in old} and len(G["inner"]) == 5000 and len(G["outer"]) == 1000)
ck("every training ran the epochs locked in step 5.5, without warning, NaN or Inf", all(r["epochs"] == r["epochs_run"] == old[block(r)]["candidate"] and r["warnings"] == r["nonfinite_scores"] == "0" for g in G.values() for r in g)
   and all(math.isfinite(float(v)) for p in P.values() for r in p.values() for v in r.values()) and all(math.isfinite(float(r["score"])) for s in S.values() for r in s))
ck("inner scores: each training record of a block in its own inner fold; outer scores: each test record once per start",
   len(S["inner"]) == 242400 and {(int(r["start"]), *block(r), int(r["inner_fold"]), int(r["line"])) for r in S["inner"]} == {(k, a, b, j, i) for (a, b, i), (s, j) in role.items() if a > 0 and s == "train" for k in ALL}
   and len(S["outer"]) == 60600 and {(int(r["start"]), *block(r), int(r["line"])) for r in S["outer"]} == {(k, a, b, i) for (a, b, i), (s, _) in role.items() if s == "test" for k in ALL})


def anfis(X, r):
    g, c = [float(r[f"g{i}"]) for i in range(1, 19)], np.array([float(r[f"c{i}"]) for i in range(1, 33)])
    bell = [[1 / (1 + np.abs((X[:, v] - g[q + 2]) / g[q]) ** (2 * g[q + 1])) for q in (6 * u, 6 * u + 3)] for u, v in enumerate((0, 2, 3))]
    two = {v: [1 - X[:, v], X[:, v]] for v in (1, 4)}
    W = np.array([bell[0][a] * two[1][b] * bell[1][e] * bell[2][f] * two[4][h] for a in (0, 1) for b in (0, 1) for e in (0, 1) for f in (0, 1) for h in (0, 1)])
    return c @ W / W.sum(0)


worst = 0.0
for s, rows in S.items():
    g = defaultdict(list)
    for r in rows:
        g[(int(r["start"]), *block(r), int(r["inner_fold"]))].append((int(r["line"]), float(r["score"])))
    for k, v in g.items():
        worst = max(worst, 100 * np.abs(anfis(np.array([rec[i][0] for i, _ in v]), P[s][k]) - [x for _, x in v]).max())
ck("all 303,000 scores recomputed from the exported parameters", worst <= 1e-6, f"largest difference {worst:.2e} on the 0-100 scale; in the run {man['agreement']['inner']:.2e} and {man['agreement']['outer']:.2e}")

lock = {(t["start"], t["repeat"], t["outer_fold"]): t["threshold"] for t in json.loads((D / "thresholds_locked.json").read_text())["thresholds"]}
pool = defaultdict(list)
for r in S["inner"]:
    pool[(int(r["start"]), *block(r))].append((rec[int(r["line"])][1], round(100 * float(r["score"]), 9)))
ok = len(pool) == len(lock) == 1000
for k, v in pool.items():
    y, s = np.array([a for a, _ in v]), np.array([a for _, a in v])
    t = np.unique(s)
    J = (s[y == 1][None] >= t[:, None]).mean(1) + (s[y == 0][None] < t[:, None]).mean(1) - 1
    ok &= lock[k] == t[np.flatnonzero(J >= J.max() - 1e-12)[0]]
ck("1,000 thresholds chosen again from the inner scores", ok)


def auc(v):
    a, b = np.array([s for y, s in v if y]), np.array([s for y, s in v if not y])
    return ((a[:, None] > b).sum() + 0.5 * (a[:, None] == b).sum()) / (len(a) * len(b))


main = {(*block(r), int(r["line"])): (float(r["score"]), int(r["positive"])) for r in rd(M6 / "predictions.csv") if r["model"] == "anfis"}
A0 = {block(r): float(r["auc"]) for r in rd(M6 / "metrics_folds.csv") if r["model"] == "anfis"}
T, SUM = {int(r["start"]): r for r in rd(D / "D_starts.csv")}, json.loads((D / "D_summary.json").read_text())
F = {(int(r["start"]), *block(r)): r for r in rd(D / "D_folds.csv")}
fold, moved, diff, series = defaultdict(list), {"own": defaultdict(list), "main": defaultdict(list)}, defaultdict(list), defaultdict(list)
for r in S["outer"]:
    k, b, i, s = int(r["start"]), block(r), int(r["line"]), round(100 * float(r["score"]), 9)
    s0, c0 = main[(*b, i)]
    fold[(k, *b)].append((rec[i][1], s))
    moved["own"][k].append((i, (s >= lock[(k, *b)]) != bool(c0)))
    moved["main"][k].append((i, (s >= old[b]["threshold"]) != bool(c0)))
    diff[k].append(abs(s - s0))
    series[(*b, i)].append(s)
ck("20 rows, starts 1 to 20; start 0 only as a separate reference", set(T) == ALL and [r["start"] for r in rd(D / "D_reference_start0.csv")] == ["0"] and SUM["starts"] == sorted(ALL))
a = {k: auc(v) for k, v in fold.items()}
d = {k: a[k] - A0[k[1:]] for k in a}
mean = {k: np.mean([a[(k, *b)] for b in A0]) for k in T}
q = SUM["auc"]
ck("AUC: 1,000 fold values, 20 means, their spread, largest fold difference", all(abs(float(F[k]["auc"]) - a[k]) < 1e-12 and abs(float(F[k]["auc_difference"]) - d[k]) < 1e-12 for k in F) and len(F) == 1000 and all(abs(float(T[k]["mean_auc_variant"]) - mean[k]) < 1e-12 for k in T)
   and np.allclose([q["mean_auc_of_each_start"][m] for m in ("min", "median", "max")], [min(mean.values()), np.median(list(mean.values())), max(mean.values())], atol=1e-12) and abs(abs(q["largest_absolute_fold_difference"]["difference"]) - max(map(abs, d.values()))) < 1e-12)
for name, c in moved.items():
    one, rec4 = {k: sum(x for _, x in v) for k, v in c.items()}, {k: len({i for i, x in v if x}) for k, v in c.items()}
    s, q = np.array(list(one.values())) / 3030, SUM["classes"][f"{name}_threshold"]
    ck(f"class changes, {name} threshold: D-1 and D-4a of 20 starts, D-2, D-3, D-4b", all((int(T[k][f"D1_changed_{name}_threshold"]), int(T[k][f"D4a_records_{name}_threshold"])) == (one[k], rec4[k]) for k in T) and np.allclose([q["D-2"][m] for m in ("min", "median", "max")], [s.min(), np.median(s), s.max()], atol=1e-15)
       and (q["D-3"]["changed"], q["D-3"]["of"], q["D-4b"]["records"], q["D-4b"]["of"]) == (sum(one.values()), 60600, len({i for v in c.values() for i, x in v if x}), 303), f"D-3 {sum(one.values())} of 60,600; D-4b {len({i for v in c.values() for i, x in v if x})} of 303")
t = np.abs([lock[k] - old[k[1:]]["threshold"] for k in lock])
every, w = np.concatenate([diff[k] for k in sorted(diff)]), np.array([max(v) - min(v) for v in series.values()])
q = SUM["score_absolute_difference"]
ck("threshold difference (1,000), score difference (60,600) and range over the starts (3,030)", np.allclose([SUM["threshold_absolute_difference"]["median"], SUM["threshold_absolute_difference"]["max"], q["median"], q["p95"], q["max"]], [np.median(t), t.max(), np.median(every), np.percentile(every, 95), every.max()], rtol=1e-12)
   and len(w) == 3030 and all(len(v) == 20 for v in series.values()) and abs(SUM["score_range_over_starts"]["median"] - np.median(w)) < 1e-9 and SUM["score_range_over_starts"]["above_10_points"] == int((w > 10).sum()))
rank = {s: Counter(int(r["rank"]) for r in g) for s, g in G.items()}
print(f"  recorded, no stop reason: rank of the trainings, inner {dict(sorted(rank['inner'].items()))}, outer {dict(sorted(rank['outer'].items()))}; blocks with rank below 32: " + (", ".join(sorted({f"{r['repeat']}/{r['outer_fold']}/{r['inner_fold']}" for g in G.values() for r in g if int(r["rank"]) < 32})) or "none"))
print(f"\n{n[1]} of {n[0]} checks passed")
sys.exit(n[0] != n[1])
