"""Stage 5.5: checks of the finished inner cross-validation on the Cleveland data, and the tables of the report.

Reads results/stage5_5 and repeats the whole run in a temporary folder. Inner validation scores only: nothing is
computed for outer test folds. Inner AUC values are criteria of the candidate choice, not performance estimates, and
are therefore compared only within a model.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import evaluate as E
from pipeline import run_inner as R
from pipeline.data import load_cleveland, sha256_file

LOCK_SHA256 = "74ea1fd209b692692800735702575da3d716133cdc1648dfd67fc3d33a9b3a66"
OK = []


def check(name, ok, detail=""):
    OK.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def wins(y, s):
    d = s[y == 1][:, None] - s[y == 0][None, :]
    return ((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size


man = json.loads((R.OUT / "manifest.json").read_text())
lock = E.read_selection(R.OUT / "selection_locked.json", LOCK_SHA256)
print("1. files")
check("every file equals its hash in the manifest", all(sha256_file(R.OUT / f) == h for f, h in man["files_sha256"].items()), f"{len(man['files_sha256'])} files")
check("rule tables, fold plan and settings are the frozen ones", R.verify_frozen() == 67 and (man["rules_sha256"], man["folds_sha256"]) == (sha256_file(R.RULES), sha256_file(R.FOLDS)))
check("no error file; only expected files", sorted(p.name for p in R.OUT.iterdir()) == sorted([*man["files_sha256"], "manifest.json", "run_log.txt"]))

print("2. scores and selection against the raw files, with separate code")
d = load_cleveland(ROOT / "data/raw")
inp = pd.read_csv(R.OUT / "inputs.csv")
check("inputs given to MATLAB equal the raw data", np.array_equal(inp[list(R.INPUTS)].to_numpy(), d["X"]) and np.array_equal(inp["y"], d["y"]) and np.array_equal(inp["line"], d["lines"]), f"{len(inp)} records, {int(inp.y.sum())} with num > 0")
folds = pd.read_csv(R.FOLDS)
val = folds[folds.inner_fold > 0]
y = dict(zip(d["lines"], d["y"]))
S, bad = {}, []
for m, pref, other in (("mamdani", "2", "0.5"), ("anfis", "10", "50"), ("logreg", "none", "none")):
    s = S[m] = pd.read_csv(R.OUT / f"{m}_inner.csv", dtype={"candidate": str})
    for c, g in s.groupby("candidate"):
        a, b = (t.sort_values(["repeat", "outer_fold", "inner_fold", "line"])[["repeat", "outer_fold", "inner_fold", "line"]].to_numpy() for t in (g, val))
        check(f"{m}, candidate {c}: records are exactly the inner validation records of the plan", np.array_equal(a, b), f"{len(g)} scores")
    for (r, k), g in s.groupby(["repeat", "outer_fold"]):
        v = {c: (h["line"].map(y).to_numpy(), np.round(h["score"].to_numpy() * (1 if m == "mamdani" else 100), 9), h["inner_fold"].to_numpy()) for c, h in g.groupby("candidate")}
        mean = {c: np.mean([wins(t[f == j], q[f == j]) for j in range(1, 6)]) for c, (t, q, f) in v.items()}
        c = other if mean[other] - mean[pref] >= 0.005 - 1e-12 else pref
        t, q, _ = v[c]
        u = np.unique(q)
        J = np.array([(q[t == 1] >= x).mean() + (q[t == 0] < x).mean() - 1 for x in u])
        w = lock[(r, k)][m]
        if (c, u[np.flatnonzero(J >= J.max() - 1e-12)[0]]) != (w["candidate"], w["threshold"]) or max(abs(mean[x] - w["mean_inner_auc"][x]) for x in mean) > 1e-12:
            bad.append((r, k, m))
check("candidate, threshold and inner AUC of 51 blocks x 3 models are reproduced", not bad and len(lock) == 51, str(bad[:5]) if bad else "")

print("3. the whole run repeated in a temporary folder")
with tempfile.TemporaryDirectory(prefix="stage5_5_repeat_") as tmp:
    R.execute(d["X"], d["y"], d["lines"], "cleveland", R.RULES, R.FOLDS, tmp, lambda s: None)
    names = [*man["files_sha256"], "manifest.json"]
    check("byte-identical files", all((Path(tmp) / n).read_bytes() == (R.OUT / n).read_bytes() for n in names), f"{len(names)} files")

print("4. ANFIS diagnostics, 510 trainings")
g = pd.read_csv(R.OUT / "anfis_inner_diagnostics.csv")
check("no warning, no NaN or Inf, all epochs run", (g.warnings == 0).all() and (g.nonfinite_scores == 0).all() and (g.epochs == g.epochs_run).all() and np.isfinite(g.to_numpy()).all())
for e, h in g.groupby("epochs"):
    print(f"  {e} epochs: rank below 32 in {(h['rank'] < 32).sum()} of {len(h)} (smallest {h['rank'].min()}); condition number median {h.condition.median():.1e}, largest {h.condition.max():.1e}; "
          f"largest |constant| median {h.max_abs_constant.median():.1f}, maximum {h.max_abs_constant.max():.1f}")
    print(f"     scores outside 0-100: {h.scores_outside_0_100.sum()} of {h.n_eval.sum()} ({100 * h.scores_outside_0_100.sum() / h.n_eval.sum():.1f}%), in {(h.scores_outside_0_100 > 0).sum()} of {len(h)} trainings; range {h.min_score_100.min():.0f} to {h.max_score_100.max():.0f}")
w = g.assign(size=np.maximum(-g.min_score_100, g.max_score_100 - 100)).nlargest(5, "size")
print("  five most extreme trainings:\n" + w[["repeat", "outer_fold", "inner_fold", "epochs", "min_score_100", "max_score_100", "rank", "condition", "max_abs_constant"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
chosen = g[[lock[(r, k)]["anfis"]["candidate"] == str(e) for r, k, e in zip(g["repeat"], g["outer_fold"], g["epochs"])]]
z = g[g["rank"] < 32]
print("  rank-deficient trainings:\n" + z[["repeat", "outer_fold", "inner_fold", "epochs", "n_train", "rank", "condition", "max_abs_constant", "min_score_100", "max_score_100"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
q = S["anfis"].assign(s=100 * S["anfis"]["score"], chosen=[lock[b]["anfis"]["candidate"] for b in zip(S["anfis"]["repeat"], S["anfis"]["outer_fold"])])
q = q[q.candidate == q.chosen]
print("  chosen candidates, distance outside 0-100: " + "; ".join(f"more than {v}: {int(((q.s < -v) | (q.s > 100 + v)).sum())} scores of {q[(q.s < -v) | (q.s > 100 + v)].line.nunique()} records" for v in (0, 10, 100, 1000)))
print(f"  chosen candidates only: {chosen.scores_outside_0_100.sum()} of {chosen.n_eval.sum()} scores outside 0-100")
mam = S["mamdani"].score
print(f"  Mamdani scores: range {mam.min():.2f} to {mam.max():.2f}")
lr = pd.read_csv(R.OUT / "logreg_inner_diagnostics.csv")
print(f"  logistic regression: {len(lr)} fits, largest score-equation residual {lr.score_equation_residual.max():.1e}")

print("5. selections (the final-model block 0/0 is listed separately)")
rows = []
for (r, k), b in sorted(lock.items()):
    a, m, l = b["anfis"], b["mamdani"], b["logreg"]
    rows.append((r, k, m["candidate"], m["mean_inner_auc"]["0.5"] - m["mean_inner_auc"]["2"], m["threshold"], a["candidate"], a["mean_inner_auc"]["50"] - a["mean_inner_auc"]["10"], a["threshold"], l["threshold"]))
t = pd.DataFrame(rows, columns=["repeat", "outer", "m", "dAUC_m", "thr_mamdani", "epochs", "dAUC_epochs", "thr_anfis", "thr_logreg"])
print(t.to_string(index=False, formatters={c: f.format for c, f in {"dAUC_m": "{:+.4f}", "dAUC_epochs": "{:+.4f}", "thr_mamdani": "{:.4f}", "thr_anfis": "{:.4f}", "thr_logreg": "{:.4f}"}.items()}))
n = t[t.repeat > 0]
print(f"  blocks in which several thresholds share the largest Youden index: {sum(b[m]['n_thresholds_tied'] > 1 for b in lock.values() for m in E.MODELS)} of {3 * len(lock)}")
print(f"  50 outer blocks: m {n.m.value_counts().to_dict()}, epochs {n.epochs.value_counts().to_dict()}")
for c in ("thr_mamdani", "thr_anfis", "thr_logreg"):
    print(f"  {c}: median {n[c].median():.2f}, range {n[c].min():.2f} to {n[c].max():.2f}; thresholds shared by several blocks: {len(n) - n[c].nunique()}")
for c in ("dAUC_m", "dAUC_epochs"):
    print(f"  {c}: median {n[c].median():+.4f}, range {n[c].min():+.4f} to {n[c].max():+.4f}; at least 0.005 in {(n[c] >= 0.005).sum()}; within 0.001 of the limit in {(abs(n[c] - 0.005) < 0.001).sum()}")
check("no candidate decision depends on the last digits (distance to the 0.005 limit)", min(abs(t[c] - 0.005).min() for c in ("dAUC_m", "dAUC_epochs")) > 1e-9, f"smallest distance {min(abs(t[c] - 0.005).min() for c in ('dAUC_m', 'dAUC_epochs')):.1e}")
check("frozen files unchanged at the end", R.verify_frozen() == 67)
print(f"\n{sum(OK)} of {len(OK)} checks passed" + ("" if all(OK) else " - NOT ALL PASSED"))
sys.exit(0 if all(OK) else 1)
