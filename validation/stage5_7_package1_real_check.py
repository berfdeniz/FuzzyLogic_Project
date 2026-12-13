"""Stage 5.7, package 1: independent check of the real results in results/stage5_7/package1.

Imports nothing from pipeline/ and does not start MATLAB. Only stored files are read: every hash, the measures of
analysis B (recomputed from the raw MATLAB scores) and the counts of analysis A are computed again here. The MATLAB
scores themselves are not recomputed; their agreement with Python was checked during the run and is read from B_tables.csv.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
D = R / "results/stage5_7/package1"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rd = lambda p: list(csv.DictReader(open(p)))
n = [0, 0]
print("Stage 5.7 package 1: independent check of the real results (stored files only, MATLAB not started)")
def ck(name, ok, d=""):
    n[0] += 1; n[1] += bool(ok); print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({d})" if d else ""))
man = json.loads((D / "manifest.json").read_text())
disk = {p.relative_to(D).as_posix() for p in D.rglob("*") if p.is_file()}
ck("file list and hashes", disk == {*man["files_sha256"], "manifest.json"} and all(sha(D / f) == h for f, h in man["files_sha256"].items()), f"{len(disk)} files")
rules_path = R / "data/rules/cleveland_rule_tables.csv"
ck("inputs are the frozen rules, the lock and the 5.6 manifest", man["inputs_sha256"] == {"rules": sha(rules_path), "lock": sha(R / "results/stage5_5/selection_locked.json"), "outer_manifest": sha(R / "results/stage5_6/manifest.json")}
   and man["inputs_sha256"]["rules"].startswith("b38d6bbd") and man["inputs_sha256"]["lock"].startswith("74ea1fd2") and man["inputs_sha256"]["outer_manifest"].startswith("71626c17"))
ck("no p value, no fold scored", man["p_values"] == "not computed" and man["folds_scored"] == 0 and not any({"p", "t", "p_value"} & set(open(D / f).readline().strip().split(",")) for f in disk if f.endswith(".csv")))
B = rd(D / "B_tables.csv")
tab = {}
for r in rd(rules_path):
    if r["inner_fold"] == "0": tab.setdefault((int(r["repeat"]), int(r["outer_fold"]), float(r["m"])), []).append(r)
sel = {(int(s["repeat"]), int(s["outer_fold"])): s for s in rd(R / "results/stage5_7/package1/A_mamdani_folds.csv")}
COL = ["rule", "age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf", "out_mf"]
A = {k: np.array([float(r["value"]) for r in rd(D / "B_grid_axes.csv") if r["variable"] == k]) for k in ("age", "cp_asym", "hr_pct", "oldpeak", "exang")}
shape = tuple(map(len, A.values()))
ck("grid 34 x 2 x 37 x 27 x 2 and end points", shape == (34, 2, 37, 27, 2) and [(a[0], a[-1]) for a in A.values()] == [(25, 80), (0, 1), (40, 130), (0, 6.5), (0, 1)])
# membership degrees and min/min/max/centroid written again here
tri = {"age": [([45, 55], [1, 0]), ([45, 55, 65, 75], [0, 1, 1, 0]), ([65, 75], [0, 1])], "cp_asym": [([.4, .6], [1, 0]), ([.4, .6], [0, 1])], "hr_pct": [([65, 75], [1, 0]), ([65, 75, 80, 90], [0, 1, 1, 0]), ([80, 90], [0, 1])],
       "oldpeak": [([.5, 1.5], [1, 0]), ([.5, 1.5, 2.5], [0, 1, 0]), ([1.5, 2.5], [0, 1])], "exang": [([.4, .6], [1, 0]), ([.4, .6], [0, 1])]}
mu = [np.array([np.interp(A[k], *s) for s in tri[k]]) for k in A]
cells = np.array(list(np.ndindex(3, 2, 3, 3, 2)))
fire = np.full((108, *shape), np.inf)
for j in range(5):
    sh = [108, 1, 1, 1, 1, 1]; sh[j + 1] = shape[j]
    fire = np.minimum(fire, mu[j][cells[:, j]].reshape(sh))
fire = fire.reshape(108, -1)
mx = fire.max(0)
ck("at least one rule fires at every grid point", mx.min() > 0, f"smallest largest firing strength {mx.min():.3f}")
bad, meas, rows_ok, tot = 0, True, True, 0
lo = hi = None
for r in B:
    key = (int(r["repeat"]), int(r["outer_fold"])); m = float(r["m"])
    g = sorted(tab[(*key, m)], key=lambda x: int(x["rule"]))
    txt = "\n".join([",".join(COL), *(",".join(x[c] for c in COL) for x in g)]) + "\n"
    s = np.fromfile(D / r["scores_file"], "<f8"); tot += s.size
    rows_ok &= len(g) == 108 and hashlib.sha256(txt.encode()).hexdigest() == r["rule_table_sha256"] and sha(D / r["scores_file"]) == r["scores_sha256"] and s.size == 135864 and bool(np.isfinite(s).all()) and s.min() >= 0 and s.max() <= 100
    if key != (0, 0): rows_ok &= float(sel[key]["m"]) == m
    lo = s.min() if lo is None else min(lo, s.min()); hi = s.max() if hi is None else max(hi, s.max())
    q = s.reshape(shape); cnt = pairs = 0; step = drop = 0.0
    for ax, sg in ((0, 1), (2, -1), (3, 1), (4, 1)):
        z = np.moveaxis(q, ax, 0); z = z if sg > 0 else z[::-1]
        f = z[:-1] - z[1:]; cnt += int((f > 1e-9).sum()); pairs += f.size; step = max(step, f.max())
        drop = max(drop, (np.maximum.accumulate(z, 0) - z).max())
    if not (cnt == int(r["violating_pairs"]) and pairs == 462824 == int(r["pairs"]) and abs(cnt / pairs - float(r["share"])) < 1e-12 and abs(step - float(r["max_step"])) < 1e-9 and abs(drop - float(r["max_drop"])) < 1e-9):
        meas = False; print("   differs:", key, cnt, r["violating_pairs"], step, r["max_step"], drop, r["max_drop"])
ck("51 tables: final model first, 50 outer blocks, hashes, finite scores in 0-100", rows_ok and len(B) == 51 and B[0]["role"] == "final model" and {(int(r["repeat"]), int(r["outer_fold"])) for r in B[1:]} == {(i, j) for i in range(1, 11) for j in range(1, 6)}, f"{tot:,} scores, {lo:.2f} to {hi:.2f}")
ck("violating pairs, largest step, largest drop recomputed from the raw scores", meas)
ck("MATLAB against Python at most 1e-6 in every table", max(float(r["matlab_python_difference"]) for r in B) <= 1e-6, f"largest {max(float(r['matlab_python_difference']) for r in B):.3e}")
# A
ok = True
sc = {}
for r in rd(R / "results/stage5_6/mamdani_outer.csv"): sc.setdefault((int(r["repeat"]), int(r["outer_fold"])), []).append(round(float(r["score"]), 9))
for k, r in sel.items():
    t = tab[(*k, float(r["m"]))]; S = [float(x["S"]) for x in t]
    w = [sum(x["label"] == v for x in t) for v in ("Low", "Medium", "High")] + [sum(v == 0 for v in S), sum(0 < v < 3 for v in S), sum(v >= 3 for v in S), len(sc[k]), len(set(sc[k]))]
    ok &= w == [int(r[c]) for c in ("rules_low", "rules_medium", "rules_high", "rules_empty", "rules_low_support", "rules_supported", "n_test", "distinct_scores")] and sum(w[:3]) == 108 == sum(w[3:6])
ck("A Mamdani: 50 blocks counted again", ok and len(sel) == 50)
an = {}
for r in rd(R / "results/stage5_6/anfis_outer.csv"): an.setdefault((int(r["repeat"]), int(r["outer_fold"])), []).append(float(r["score"]))
F = rd(D / "A_anfis_folds.csv")
ck("A ANFIS: scores outside 0-100 counted again", len(F) == 50 and all(int(r["scores_outside_0_100"]) == sum(not 0 <= round(100 * v, 9) <= 100 for v in an[(int(r["repeat"]), int(r["outer_fold"]))]) for r in F), f"{sum(int(r['scores_outside_0_100']) for r in F)} of {sum(map(len, an.values()))}")
L = rd(R / "results/stage5_6/logreg_outer_models.csv"); ok = len(L) == 50
for r in rd(D / "A_logreg_coefficients.csv"):
    v = np.array([float(x[r["input"]]) for x in L])
    ok &= (int(r["folds_positive"]), int(r["folds_negative"])) == ((v > 0).sum(), (v < 0).sum()) and np.allclose([float(r[c]) for c in ("min", "median", "max", "mean", "sd")], [v.min(), np.median(v), v.max(), v.mean(), v.std(ddof=1)], rtol=1e-10)
ck("A logistic regression: signs and spread counted again", ok)
print(f"\n{n[1]} of {n[0]} checks passed")
sys.exit(n[0] != n[1])
