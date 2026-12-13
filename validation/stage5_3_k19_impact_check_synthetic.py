"""Stage 5.3, K19 impact analysis: independent check in Python and summary tables. Synthetic data only.

Usage: python validation/stage5_3_k19_impact_check_synthetic.py <raw scores written by matlab/k19_impact.m>
Recomputes AUC, Youden thresholds, class changes and the epoch choice from the unrounded MATLAB scores with the
functions of the evaluation pipeline, compares them with the MATLAB tables and prints the summary used in the report.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.metrics import auc, rounding_audit  # noqa: E402
from pipeline.selection import mean_inner_auc, select_candidate, youden_threshold  # noqa: E402

RES = ROOT / "matlab" / "results"
KEY = ["seed", "kind", "epochs", "repeat", "outer_fold"]
raw = pd.read_csv(sys.argv[1])
nested = pd.read_csv(RES / "k19_impact_nested.csv")
splits = pd.read_csv(RES / "k19_impact_nested_splits.csv")
failed = 0


def check(name, ok, info=""):
    global failed
    failed += not ok
    print(f" [{'PASS' if ok else 'FAIL'}] {name}{'  (' + info + ')' if info else ''}")


def r9(s):
    return np.round(np.asarray(s, float), 9) + 0.0


rows = []
for key, g in raw.groupby(KEY, sort=True):
    inner, test = g[g.inner_fold > 0], g[g.inner_fold == 0]
    row = dict(zip(KEY, key))
    s, t = {}, {}
    for col in ("matlab", "expected"):
        parts = [(f.y.to_numpy(), r9(f[col])) for _, f in inner.groupby("inner_fold", sort=True)]
        row[f"inner_auc_{col}"] = mean_inner_auc(parts)[0]
        t[col] = youden_threshold(*(np.concatenate(v) for v in zip(*parts)))[0]
        s[col] = r9(test[col])
        row[f"threshold_{col}"], row[f"auc_{col}"] = t[col], auc(test.y, s[col])
        row[f"accuracy_{col}"] = float(((s[col] >= t[col]) == (test.y == 1)).mean())
    row["n_test"] = len(test)
    row["changed_at_matlab_threshold"] = int(((s["matlab"] >= t["matlab"]) != (s["expected"] >= t["matlab"])).sum())
    row["changed_at_expected_threshold"] = int(((s["matlab"] >= t["expected"]) != (s["expected"] >= t["expected"])).sum())
    row["changed_at_own_thresholds"] = int(((s["matlab"] >= t["matlab"]) != (s["expected"] >= t["expected"])).sum())
    row["max_diff"] = float((test.matlab - test.expected).abs().max())
    rows.append(row)
py = pd.DataFrame(rows)
m = py.merge(nested, on=KEY, suffixes=("", "_ml"), validate="one_to_one")

print("1. Independent check of the MATLAB tables")
check("1000 outer blocks: 10 synthetic data sets x 2 epoch settings x 50 blocks", len(py) == len(nested) == len(m) == 1000)
check("6000 trained models", len(splits) == 6000)
check("every test record once per repeat", (raw[raw.inner_fold == 0].groupby(["seed", "kind", "epochs", "repeat", "line"]).size() == 1).all()
      and len(raw[raw.inner_fold == 0]) == 10 * 2 * 303 * raw.repeat.nunique())
for c in [c for c in py.columns if c not in KEY]:
    tol = 1e-12 if c.startswith(("auc", "inner", "acc")) else 0 if c.startswith(("changed", "n_")) else 1e-8
    d = float((m[c] - m[c + "_ml"]).abs().max())
    check(f"{c}: Python equals MATLAB", d <= tol, f"max difference {d:.1e}")

print("\n2. Effect in the simulated nested CV (MATLAB minus expected; scores 0-100)")
py["d_auc"], py["d_thr"] = py.auc_matlab - py.auc_expected, py.threshold_matlab - py.threshold_expected
for (kind, ep), g in py.groupby(["kind", "epochs"], sort=True):
    a, t = g.d_auc.abs(), g.d_thr.abs()
    print(f" {kind:6s} {ep} epochs: AUC mean {g.auc_matlab.mean():.4f} / {g.auc_expected.mean():.4f}, mean difference {g.d_auc.mean():+.5f}; "
          f"|difference| median {a.median():.5f}, 95% {a.quantile(.95):.4f}, max {a.max():.4f}; identical in {int((a == 0).sum())} of {len(g)}")
    print(f"        threshold |difference| median {t.median():.2g}, 95% {t.quantile(.95):.2g}, max {t.max():.3g}; above 1 point in {int((t > 1).sum())} blocks")
    n = g.n_test.sum()
    print(f"        classes changed, same (MATLAB) threshold {g.changed_at_matlab_threshold.sum()} of {n} ({100 * g.changed_at_matlab_threshold.sum() / n:.2f}%), max per block "
          f"{g.changed_at_matlab_threshold.max()}; expected threshold {g.changed_at_expected_threshold.sum()}; own thresholds {g.changed_at_own_thresholds.sum()} "
          f"({100 * g.changed_at_own_thresholds.sum() / n:.2f}%)")
    print(f"        accuracy {g.accuracy_matlab.mean():.4f} / {g.accuracy_expected.mean():.4f}")

print("\n3. Score deviation per test record (0-100)")
test = raw[raw.inner_fold == 0].assign(d=lambda x: (x.matlab - x.expected).abs())
for (kind, ep), g in test.groupby(["kind", "epochs"]):
    out = [(100 * (np.maximum(-g[c], g[c] - 100) > 0).mean()) for c in ("matlab", "expected")]
    far = [(np.maximum(-g[c], g[c] - 100) > 100).sum() for c in ("matlab", "expected")]
    print(f" {kind:6s} {ep} epochs: median {g.d.median():.1e}, 95% {g.d.quantile(.95):.3f}, 99% {g.d.quantile(.99):.2f}, max {g.d.max():.3g}; above 1 point "
          f"{100 * (g.d > 1).mean():.2f}%, above 10 {100 * (g.d > 10).mean():.2f}%; outside 0-100: {out[0]:.1f}% / {out[1]:.1f}%; "
          f"more than 100 points outside: {far[0]} / {far[1]}; score range {g.matlab.min():.0f} to {g.matlab.max():.0f} / {g.expected.min():.3g} to {g.expected.max():.3g}")

print("\n4. Epoch choice (10 or 50, margin 0.005)")
p = py.pivot(index=["seed", "kind", "repeat", "outer_fold"], columns="epochs", values=["inner_auc_matlab", "inner_auc_expected"])
pick = {c: [select_candidate({"10": a, "50": b}, "10") for a, b in p[f"inner_auc_{c}"].to_numpy()] for c in ("matlab", "expected")}
same = np.array(pick["matlab"]) == np.array(pick["expected"])
kinds = p.index.get_level_values("kind")
for k in ("normal", "one"):
    print(f" {k:6s}: a different epoch number is chosen in {int((~same[kinds == k]).sum())} of {int((kinds == k).sum())} blocks; 50 epochs chosen by MATLAB scores in "
          f"{int((np.array(pick['matlab'])[kinds == k] == '50').sum())}")

print("\n   Whole pipeline: each version uses its own epoch number, threshold and scores")
test["key"] = list(test[["seed", "kind", "repeat", "outer_fold"]].itertuples(index=False, name=None))
blocks = {(k, e): g for (k, e), g in test.groupby(["key", "epochs"])}
tab = py.set_index(KEY)
full = []
for i, idx in enumerate(p.index):
    ep = {c: int(pick[c][i]) for c in pick}
    pos, r = {}, dict(zip(p.index.names, idx))
    for c in pick:
        q = tab.loc[(idx[0], idx[1], ep[c], idx[2], idx[3])]
        r[f"auc_{c}"], r[f"threshold_{c}"], r[f"accuracy_{c}"] = q[f"auc_{c}"], q[f"threshold_{c}"], q[f"accuracy_{c}"]
        pos[c] = r9(blocks[idx, ep[c]][c]) >= q[f"threshold_{c}"]
    r["changed"], r["n"] = int((pos["matlab"] != pos["expected"]).sum()), len(pos["matlab"])
    full.append(r)
full = pd.DataFrame(full)
for k, g in full.groupby("kind"):
    d = g.auc_matlab - g.auc_expected
    print(f" {k:6s}: AUC mean {g.auc_matlab.mean():.4f} / {g.auc_expected.mean():.4f}; |difference| per block 95% {d.abs().quantile(.95):.4f}, max {d.abs().max():.4f}; "
          f"threshold |difference| 95% {(g.threshold_matlab - g.threshold_expected).abs().quantile(.95):.2f}, max {(g.threshold_matlab - g.threshold_expected).abs().max():.1f}; "
          f"classes changed {g.changed.sum()} of {g.n.sum()} ({100 * g.changed.sum() / g.n.sum():.2f}%), max per block {g.changed.max()}")
m50 = full.groupby(["kind", "seed"])[["auc_matlab", "auc_expected", "accuracy_matlab", "accuracy_expected"]].mean()
print(f" mean over the 50 blocks (the quantity a paper would report), 10 data sets: largest AUC difference {(m50.auc_matlab - m50.auc_expected).abs().max():.4f}, "
      f"largest accuracy difference {(m50.accuracy_matlab - m50.accuracy_expected).abs().max():.4f}")

print("\n   Where the large AUC differences come from (fixed epoch number)")
bad = splits.assign(low=splits["rank"] < 32, ill=splits.cond > 1e4)
outer = bad[bad.inner_fold == 0].set_index(KEY)
w = py.set_index(KEY).join(outer[["low", "ill", "cond"]])
for name, g in (("outer model: rank below 32 (expected score not unique)", w[w.low]), ("outer model: rank 32, condition above 1e4", w[~w.low & w.ill]),
                ("outer model: rank 32, condition up to 1e4", w[~w.low & ~w.ill])):
    a = (g.auc_matlab - g.auc_expected).abs()
    print(f"   {name}: {len(g)} blocks" + (f", |AUC difference| max {a.max():.4f}, above 0.005 in {int((a > .005).sum())}; classes changed at the same threshold {int(g.changed_at_matlab_threshold.sum())}" if len(g) else ""))
print("   models with rank below 32 by kind and training stage:", splits[splits["rank"] < 32].groupby(["kind", splits.inner_fold > 0]).size().to_dict())

print("\n5. Systems and shrinkage formula (6000 trained models)")
low = splits["rank"] < 32
print(f" rank below 32: {int(low.sum())}; condition number median {splits.cond.median():.3g}, 95% {splits.cond.quantile(.95):.3g}, max {splits.cond.max():.3g}")
print(f" largest score gap between MATLAB and the formula with lambda 1e-6: {splits.score_gap_to_shrunk.max():.2e}; MATLAB constants smaller in norm: {int((splits.norm_ratio < 1).sum())} of {len(splits)}")
print(f" Spearman correlation between condition number and largest deviation: {splits[['cond', 'max_diff']].corr('spearman').iloc[0, 1]:.2f}")
for lo, hi in ((0, 1e3), (1e3, 1e4), (1e4, np.inf)):
    g = splits[(splits.cond >= lo) & (splits.cond < hi)]
    if len(g):
        print(f"   condition {lo:g} to {hi:g}: {len(g)} models, largest deviation median {g.max_diff.median():.3g}, max {g.max_diff.max():.3g}")

print("\n6. Rounding audit of the pipeline (it stops if scores closer than 1e-8 stay different)")
hits = {}
for col in ("matlab", "expected"):
    hits[col] = sum(rounding_audit(g[col])["ambiguous"] > 0 for _, g in raw.groupby(KEY + ["inner_fold"], sort=False))
print(f" score sets that would stop the run: MATLAB {hits['matlab']}, expected {hits['expected']} of 6000")
print(f"\n{'ALL CHECKS PASSED' if not failed else str(failed) + ' CHECK(S) FAILED'}")
sys.exit(failed > 0)
