"""Stage 5.7, package 2: independent check of the real results in results/stage5_7/package2 (analysis C).

Imports nothing from pipeline/ and does not start MATLAB. Membership functions, product inference, AUC, selection of m
and threshold, category changes and monotonicity measures are written again here and compared with the stored files.
"""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
D, P1, M5, M6 = (R / "results" / f for f in ("stage5_7/package2", "stage5_7/package1", "stage5_5", "stage5_6"))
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


print("Stage 5.7 package 2: independent check of the real results (stored files only, MATLAB not started)")
man = json.loads((D / "manifest.json").read_text())
disk = {p.relative_to(D).as_posix() for p in D.rglob("*") if p.is_file()}
ck("file list and hashes", disk == {*man["files_sha256"], "manifest.json", "run_log.txt"} and all(sha(D / f) == h for f, h in man["files_sha256"].items()), f"{len(disk)} files")
src = {"rules": R / "data/rules/cleveland_rule_tables.csv", "folds": R / "data/splits/cleveland_nested_cv_folds.csv", "lock": M5 / "selection_locked.json", "outer_manifest": M6 / "manifest.json", "package1_manifest": P1 / "manifest.json"}
start = {"rules": "b38d6bbd", "folds": "6ad79ef6", "lock": "74ea1fd2", "outer_manifest": "71626c17", "package1_manifest": "85fd13f9"}
ck("inputs are the frozen rule tables and folds and the stored results", all(man["inputs_sha256"][k] == sha(p) and sha(p).startswith(start[k]) for k, p in src.items()) and man["source"] == "cleveland" and man["operator"] == "prod")
heads = {c for f in disk if f.endswith(".csv") for c in open(D / f).readline().strip().split(",")}
ck("no p value, no sensitivity, specificity or other threshold metric", man["p_values"] == "not computed" and not heads & {"p", "t", "p_value", "sensitivity", "specificity", "accuracy", "precision", "f1", "positive"})

SHAPES = {"age": [([45, 55], [1, 0]), ([45, 55, 65, 75], [0, 1, 1, 0]), ([65, 75], [0, 1])], "cp_asym": [([.4, .6], [1, 0]), ([.4, .6], [0, 1])], "hr_pct": [([65, 75], [1, 0]), ([65, 75, 80, 90], [0, 1, 1, 0]), ([80, 90], [0, 1])],
          "oldpeak": [([.5, 1.5], [1, 0]), ([.5, 1.5, 2.5], [0, 1, 0]), ([1.5, 2.5], [0, 1])], "exang": [([.4, .6], [1, 0]), ([.4, .6], [0, 1])]}
CELLS = np.array([(a, b, c, d, e) for a in range(3) for b in range(2) for c in range(3) for d in range(3) for e in range(2)])
z = np.arange(101.0)
OUT = np.array([np.interp(z, [20, 50], [1, 0]), np.interp(z, [20, 50, 80], [0, 1, 0]), np.interp(z, [50, 80], [0, 1])])


def firing(X):
    W = np.ones((len(X), 108))
    for j, k in enumerate(SHAPES):
        mu = np.array([np.interp(X[:, j], *s) for s in SHAPES[k]]).T
        W *= mu[:, CELLS[:, j]]
    return W


def product_scores(W, out_mf):
    a = np.stack([W[:, out_mf == k].max(1) if (out_mf == k).any() else np.zeros(len(W)) for k in (1, 2, 3)], 1)
    g = np.max(a[:, :, None] * OUT[None], 1)
    return (g * z).sum(1) / g.sum(1)


tab = defaultdict(dict)
for r in rd(src["rules"]):
    tab[(*block(r), int(r["inner_fold"]), float(r["m"]))][int(r["rule"])] = r
tab = {k: [t[i] for i in range(1, 109)] for k, t in tab.items()}
label = {k: np.array([int(r["out_mf"]) for r in t]) for k, t in tab.items()}
rec = {int(r["line"]): ([float(r[k]) for k in SHAPES], int(r["y"])) for r in rd(M6 / "inputs.csv")}
role = {(*block(r), int(r["line"])): (r["set"], int(r["inner_fold"])) for r in rd(src["folds"])}

inn, out = rd(D / "C_inner_scores.csv"), rd(D / "C_outer_scores.csv")
worst, silent = 0.0, 0
for rows in (inn, out):
    g = defaultdict(list)
    for r in rows:
        g[(*block(r), int(r["inner_fold"]), float(r["candidate"]))].append((int(r["line"]), float(r["score"])))
    for k, v in g.items():
        W = firing(np.array([rec[i][0] for i, _ in v]))
        silent += int((W.max(1) <= 0).sum())
        worst = max(worst, np.abs(product_scores(W, label[k]) - [s for _, s in v]).max())
ck("every stored score against an own product inference", worst <= 1e-6 and silent == 0, f"{len(inn) + len(out):,} scores, largest difference {worst:.2e}; a rule fires for every record")
keys_i = {(*block(r), int(r["inner_fold"]), r["candidate"], int(r["line"])) for r in inn}
want_i = {(a, b, j, c, i) for (a, b, i), (s, j) in role.items() if a > 0 and s == "train" for c in ("0.5", "2")}
keys_o = {(*block(r), int(r["line"])) for r in out}
ck("inner scores: every training record, both m, its own inner fold; outer scores: every test record once", keys_i == want_i and len(inn) == len(want_i) == 24240 and len(out) == 3030 and keys_o == {(a, b, i) for (a, b, i), (s, _) in role.items() if s == "test"})


def auc(p):
    a, b = np.array([s for y, s in p if y]), np.array([s for y, s in p if not y])
    return ((a[:, None] > b).sum() + 0.5 * (a[:, None] == b).sum()) / (len(a) * len(b))


lock = {(b["repeat"], b["outer_fold"]): b["models"]["mamdani"] for b in json.loads((D / "selection_locked.json").read_text())["blocks"]}
old = {(b["repeat"], b["outer_fold"]): b["models"]["mamdani"] for b in json.loads(src["lock"].read_text())["blocks"]}
g = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for r in inn:
    g[block(r)][r["candidate"]][int(r["inner_fold"])].append((rec[int(r["line"])][1], round(float(r["score"]), 9)))
ok = len(lock) == 50
for b, h in g.items():
    mean = {c: np.mean([auc(v) for v in f.values()]) for c, f in h.items()}
    best = "0.5" if mean["0.5"] - mean["2"] >= 0.005 else "2"
    pool = [p for v in h[best].values() for p in v]
    y, s = np.array([a for a, _ in pool]), np.array([a for _, a in pool])
    J = {t: (s[y == 1] >= t).mean() + (s[y == 0] < t).mean() - 1 for t in np.unique(s)}
    ok &= (lock[b]["candidate"], lock[b]["threshold"]) == (best, min(t for t, v in J.items() if v >= max(J.values()) - 1e-12))
ck("m and threshold of 50 blocks chosen again from the inner scores", ok)
ck("outer scores use the locked m", all(lock[block(r)]["candidate"] == r["candidate"] for r in out))

F = {block(r): r for r in rd(D / "C_folds.csv")}
MF = {block(r): r for r in rd(M6 / "metrics_folds.csv") if r["model"] == "mamdani"}
h = defaultdict(list)
for r in out:
    h[block(r)].append((rec[int(r["line"])][1], round(float(r["score"]), 9)))
d = np.array([auc(h[b]) - float(MF[b]["auc"]) for b in sorted(F)])
S = rd(D / "C_auc_difference.csv")[0]
ck("50 fold AUCs and differences to step 5.6", len(F) == 50 and all(abs(auc(h[b]) - float(F[b]["auc_variant"])) < 1e-12 and F[b]["auc_main"] == MF[b]["auc"] for b in F))
ck("summary of the AUC difference", np.allclose([float(S[f"difference_{k}"]) for k in ("mean", "sd", "p2_5", "p97_5")], [d.mean(), d.std(ddof=1), *np.percentile(d, [2.5, 97.5])], atol=1e-12) and abs(abs(float(S["largest_absolute_fold_difference"])) - np.abs(d).max()) < 1e-12,
   f"mean {d.mean():+.5f}")
ck("m and thresholds listed as in the two lock files", all((F[b]["m_main"], float(F[b]["threshold_main"]), F[b]["m_variant"], float(F[b]["threshold_variant"])) == (old[b]["candidate"], old[b]["threshold"], lock[b]["candidate"], lock[b]["threshold"]) for b in F))


def cat(s):
    return "Low" if s < 35 else "High" if s > 65 else "Medium"


a = {(*block(r), int(r["line"])): cat(float(r["score"])) for r in rd(M6 / "predictions.csv") if r["model"] == "mamdani"}
b = {(*block(r), int(r["line"])): cat(round(float(r["score"]), 9)) for r in out}
moved = [k for k in a if a[k] != b[k]]
C = json.loads((D / "C_category_changes.json").read_text())
ck("category changes and transitions", set(a) == set(b) and (C["predictions"], C["predictions_changed"], C["records"], C["records_changed_at_least_once"]) == (3030, len(moved), 303, len({k[2] for k in moved}))
   and all(C["from_main_to_variant"][u][v] == sum(a[k] == u and b[k] == v for k in a) for u in ("Low", "Medium", "High") for v in ("Low", "Medium", "High")), f"{len(moved)} predictions, {len({k[2] for k in moved})} records")

A = {k: np.array([float(r["value"]) for r in rd(D / "C_grid_axes.csv") if r["variable"] == k]) for k in SHAPES}
shape = tuple(len(v) for v in A.values())
W = firing(np.stack([v.ravel() for v in np.meshgrid(*A.values(), indexing="ij")], 1))
T, B = rd(D / "C_monotonicity_tables.csv"), rd(P1 / "B_tables.csv")
ok_raw, ok_mono, worst = len(T) == len(B) == 51 and shape == (34, 2, 37, 27, 2), True, 0.0
COL = ["rule", "age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf", "out_mf"]
for r, q in zip(T, B):
    k = (*block(r), 0, float(r["m"]))
    s = np.fromfile(D / r["scores_file"], "<f8")
    text = "\n".join([",".join(COL), *(",".join(x[c] for c in COL) for x in tab[k])]) + "\n"
    ok_raw &= s.size == 135864 and bool(np.isfinite(s).all()) and 0 <= s.min() and s.max() <= 100 and sha(D / r["scores_file"]) == r["scores_sha256"] and hashlib.sha256(text.encode()).hexdigest() == r["rule_table_sha256"] == q["rule_table_sha256"]
    worst = max(worst, np.abs(s - product_scores(W, label[k])).max())
    for raw, share, top in ((s, r["share"], r["max_drop"]), (np.fromfile(P1 / q["scores_file"], "<f8"), r["share_min"], r["max_drop_min"])):
        cnt, pairs, drop = 0, 0, 0.0
        for ax, sign in ((0, 1), (2, -1), (3, 1), (4, 1)):
            v = np.moveaxis(raw.reshape(shape), ax, 0)[::sign]
            cnt += int((v[:-1] - v[1:] > 1e-9).sum())
            pairs += v[1:].size
            drop = max(drop, (np.maximum.accumulate(v, 0) - v).max())
        ok_mono &= pairs == 462824 and math.isclose(cnt / pairs, float(share), abs_tol=1e-12) and abs(drop - float(top)) < 1e-9
ck("51 raw files: size, finite values, hashes, same rule tables as package 1", ok_raw, f"{sum((D / r['scores_file']).stat().st_size for r in T):,} bytes")
ck("raw grid scores against the own product inference", worst <= 1e-6, f"largest difference {worst:.2e}")
ck("share of violations and largest drop, product and min, recomputed from the raw scores", ok_mono)
ck("MATLAB against Python in the run at most 1e-6", max([float(r["matlab_python_difference"]) for r in T] + [man["agreement"]["inner"], man["agreement"]["outer"]]) <= 1e-6, f"grid {max(float(r['matlab_python_difference']) for r in T):.2e}, inner {man['agreement']['inner']:.2e}, outer {man['agreement']['outer']:.2e}")
print(f"\n{n[1]} of {n[0]} checks passed")
sys.exit(n[0] != n[1])
