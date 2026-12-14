"""Stage 5.6: check of the test behind the p values of the AUC differences (Nadeau and Bengio, corrected resampled t-test).

  t = mean(d) / sqrt((1/J + n_test/n_train) * var(d)),  df = J - 1,  J = 50 paired fold differences

Uses the saved fold AUCs and the saved fold plan only; no fold is scored and no model is trained. The uncorrected test
is computed only to show that it is not the one in the results file; it is not valid for these dependent folds.
"""
import math
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/stage5_6"
OK = []


def check(name, ok, detail=""):
    OK.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


plan = pd.read_csv(ROOT / "data/splits/cleveland_nested_cv_folds.csv")
n = plan[plan.repeat > 0].groupby(["repeat", "outer_fold"])["set"].value_counts().unstack()
auc = pd.read_csv(OUT / "metrics_folds.csv").pivot(index=["repeat", "outer_fold"], columns="model", values="auc")
saved = pd.read_csv(OUT / "auc_differences.csv").set_index(["a", "b"])
ratio = n["test"].mean() / n["train"].mean()
J = len(auc)
print(f"J = {J} folds; n_test {n['test'].min()}-{n['test'].max()}, n_train {n['train'].min()}-{n['train'].max()}; n_test/n_train = {ratio:.6f}; variance factor 1/J + n_test/n_train = {1 / J + ratio:.6f}")
check("50 paired folds, same folds for all models", J == 50 and not auc.isna().any().any() and list(auc.index) == list(n.index))
for (a, b), w in saved.iterrows():
    d = (auc[a] - auc[b]).to_numpy()
    mean = math.fsum(d) / J
    var = math.fsum((x - mean) ** 2 for x in d) / (J - 1)
    t = mean / math.sqrt((1 / J + ratio) * var)
    p = 2 * stats.t.sf(abs(t), J - 1)
    t0, p0 = stats.ttest_rel(auc[a], auc[b])
    check(f"{a} - {b}: saved values are those of the corrected test", max(abs(mean - w.mean_difference), abs(t - w.t), abs(p - w.p)) < 1e-12 and w.df == J - 1, f"mean {mean:+.6f}, t = {t:.6f}, p = {p:.6f}")
    check("   and not those of the ordinary paired t-test", abs(t0 - w.t) > 1e-3 and abs(t0 / t - math.sqrt((1 / J + ratio) * J)) < 1e-9, f"uncorrected t = {t0:.3f}, p = {p0:.2g}; its t is {t0 / t:.3f} times larger, the factor sqrt(1 + J * n_test/n_train)")
print(f"\n{sum(OK)} of {len(OK)} checks passed" + ("" if all(OK) else " - NOT ALL PASSED"))
sys.exit(0 if all(OK) else 1)
