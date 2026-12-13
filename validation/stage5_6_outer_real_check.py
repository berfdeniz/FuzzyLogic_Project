"""Stage 5.6: check of the finished outer-test run on the Cleveland data, and the tables of the report.

Reads the saved files only. No model is trained and no fold is scored again: the metrics are recalculated from the
score files with separate code (stage5_6_recheck.py), and the scores from the exported model parameters.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

from pipeline import run_outer as R
from pipeline.data import load_cleveland, sha256_file
from pipeline.run_inner import anfis_from_parameters, verify_frozen
from stage5_6_recheck import METRICS, MODELS, recheck

OK = []
O = R.OUT


def check(name, ok, detail=""):
    OK.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


print("1. files")
man, first = (json.loads((O / n).read_text()) for n in ("manifest.json", "scores_manifest.json"))
check("every file equals its hash in the manifest", all(sha256_file(O / f) == h for f, h in man["files_sha256"].items()), f"{len(man['files_sha256'])} files")
check("score files are the ones hashed before any metric was computed", first["files_sha256"].items() <= man["files_sha256"].items() and not any("metrics" in f for f in first["files_sha256"]))
check("lock file, step 5.5 files, frozen settings, fold plan and rule tables unchanged", verify_frozen() == 67 and R.verify_inner() == 10 and man["lock_sha256"] == first["lock_sha256"] == R.LOCK_SHA256
      and (man["rules_sha256"], man["folds_sha256"]) == (sha256_file(R.RULES), sha256_file(R.FOLDS)))
check("no error file; only expected files", sorted(p.name for p in O.iterdir()) == sorted([*man["files_sha256"], "manifest.json", "run_log.txt"]))

print("2. scores and metrics")
d = load_cleveland(ROOT / "data/raw")
y = dict(zip(d["lines"].tolist(), d["y"].tolist()))
bad = recheck(O, R.INNER / "selection_locked.json", y, pd.read_csv(R.FOLDS))
check("records, locked candidates and thresholds, classes, fold metrics, summary, confusion matrices and differences are reproduced", not bad, str(bad[:5]) if bad else "9090 classes")
S = {m: pd.read_csv(O / f"{m}_outer.csv", dtype={"candidate": str}) for m in MODELS}
par = pd.read_csv(O / "anfis_outer_models.csv").set_index(["repeat", "outer_fold"])
lr = pd.read_csv(O / "logreg_outer_models.csv").set_index(["repeat", "outer_fold"])
e = {"anfis": 0.0, "logreg": 0.0}
for k in par.index:
    for m in e:
        g = S[m][(S[m].repeat == k[0]) & (S[m].outer_fold == k[1])]
        X = d["X"][g["line"].to_numpy() - 1]
        p = par.loc[k].to_numpy(float)[2:]
        q = anfis_from_parameters(X, p[:18], p[18:]) if m == "anfis" else 1 / (1 + np.exp(-(lr.loc[k, "intercept"] + X @ lr.loc[k].to_numpy(float)[3:])))
        e[m] = max(e[m], 100 * np.abs(q - g["score"].to_numpy()).max())
check("ANFIS and logistic regression scores follow from the saved parameters", max(e.values()) < 1e-6, f"largest difference {max(e.values()):.1e}")

print("3. performance on the 50 outer test folds: mean, SD, 2.5th and 97.5th percentile over the folds (not confidence intervals)")
s = pd.read_csv(O / "metrics_summary.csv").set_index(["metric", "model"])
for q in METRICS:
    print(f"  {q:<12}" + "   ".join(f"{m} {s.loc[(q, m), 'mean']:.4f} ({s.loc[(q, m), 'sd']:.4f}) [{s.loc[(q, m), 'p2_5']:.4f}, {s.loc[(q, m), 'p97_5']:.4f}]" for m in MODELS))
print(f"  undefined values (precision): {int(s['n_undefined'].sum())}")
print("  confusion matrices: total of 3030 predictions (303 records x 10 repeats) and average per repeat")
for m, c in json.loads((O / "confusion.json").read_text()).items():
    print(f"    {m:<8} " + "  ".join(f"{q.upper()} {c['total'][q]} / {c['average'][q]:.1f}" for q in ("tp", "fn", "tn", "fp")))
print("  paired AUC differences, corrected resampled t-test (approximate)")
for r in pd.read_csv(O / "auc_differences.csv").itertuples():
    print(f"    {r.a} - {r.b}: {r.mean_difference:+.4f}, t = {r.t:.3f}, df = {r.df}, p = {r.p:.4f}")

print("4. ANFIS diagnostics, 50 trainings")
g = pd.read_csv(O / "anfis_outer_diagnostics.csv")
check("no warning, NaN or Inf; all epochs run", (g.warnings == 0).all() and (g.nonfinite_scores == 0).all() and (g.epochs == g.epochs_run).all() and np.isfinite(g.to_numpy()).all())
a = S["anfis"].assign(s=100 * S["anfis"]["score"])
print(f"  raw scores {a.s.min():.0f} to {a.s.max():.0f}; outside 0-100: {((a.s < 0) | (a.s > 100)).sum()} of {len(a)}, in {(g.scores_outside_0_100 > 0).sum()} of 50 folds")
print("  distance outside 0-100: " + "; ".join(f"more than {v}: {((a.s < -v) | (a.s > 100 + v)).sum()} scores of {a[(a.s < -v) | (a.s > 100 + v)].line.nunique()} records" for v in (0, 10, 100, 1000)))
print(f"  rank {g['rank'].min()} to {g['rank'].max()}; condition number median {g.condition.median():.1e}, largest {g.condition.max():.1e}; largest |constant| median {g.max_abs_constant.median():.1f}, maximum {g.max_abs_constant.max():.1f}")
for m in ("mamdani", "logreg"):
    v = S[m].score * (1 if m == "mamdani" else 100)
    print(f"  {m} scores: {v.min():.2f} to {v.max():.2f}")
f = pd.read_csv(O / "metrics_folds.csv")
print("  lowest and highest fold AUC: " + "; ".join(f"{m} {h.auc.min():.4f}, {h.auc.max():.4f}" for m, h in f.groupby("model", sort=False)))
print(f"  logistic regression: largest score-equation residual {lr.score_equation_residual.max():.1e}")
print(f"\n{sum(OK)} of {len(OK)} checks passed" + ("" if all(OK) else " - NOT ALL PASSED"))
sys.exit(0 if all(OK) else 1)
