import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.selection import AUC_TIE_MARGIN, J_TIE_TOL, PREFERRED, mean_inner_auc, select_candidate, youden_threshold

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


if __name__ == "__main__":
    print("Stage 4 selection rules (approved 2026-12-06), hand-checkable synthetic cases only.")
    print(f"AUC tie margin = {AUC_TIE_MARGIN}; Youden J tie tolerance = {J_TIE_TOL:g}; preferred on tie = {PREFERRED}\n")

    print("1) Mean inner-fold AUC")
    rng = np.random.default_rng(0)
    folds = [(rng.integers(0, 2, 48), rng.normal(size=48)) for _ in range(5)]
    folds = [(np.r_[y, 0, 1], np.r_[s, 0.0, 0.0]) for y, s in folds]
    mean, aucs = mean_inner_auc(folds)
    pooled = roc_auc_score(np.concatenate([f[0] for f in folds]), np.concatenate([f[1] for f in folds]))
    check("mean of the five per-fold AUCs (not the pooled AUC)",
          np.isclose(mean, np.mean([roc_auc_score(y, s) for y, s in folds])) and len(aucs) == 5,
          f"mean {mean:.4f}, pooled {pooled:.4f}")

    print("\n2) Candidate selection with tie margin")
    m = PREFERRED["mamdani_m"]
    cases = [({0.5: 0.800, 2.0: 0.800}, 2.0), ({0.5: 0.804, 2.0: 0.800}, 2.0), ({0.5: 0.806, 2.0: 0.800}, 0.5),
             ({0.5: 0.790, 2.0: 0.800}, 2.0), ({0.5: 0.805, 2.0: 0.800}, 0.5)]
    for auc, exp in cases:
        got = select_candidate(auc, m)
        check(f"m: AUC(0.5)={auc[0.5]:.3f}, AUC(2)={auc[2.0]:.3f} -> m={got:g}", got == exp, f"expected {exp:g}")
    e = PREFERRED["anfis_epochs"]
    check("epochs: AUC(50) - AUC(10) = 0.004 -> 10 (tie)", select_candidate({10: 0.75, 50: 0.754}, e) == 10)
    check("epochs: AUC(50) - AUC(10) = 0.010 -> 50", select_candidate({10: 0.75, 50: 0.76}, e) == 50)

    print("\n3) Youden threshold (positive if score >= threshold; lowest threshold among J ties)")
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    t, J, n = youden_threshold(y, s)
    check("hand case: J = 0.5 at thresholds 0.35 and 0.8 -> 0.35", t == 0.35 and np.isclose(J, 0.5) and n == 2,
          f"t={t}, J={J}, tied={n}")
    y2 = np.array([0, 0, 0, 1, 1, 1])
    s2 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    t2, J2, n2 = youden_threshold(y2, s2)
    check("perfect separation: threshold = lowest positive score", t2 == 4.0 and J2 == 1.0 and n2 == 1)
    y4 = np.array([0, 1, 0, 1, 0, 1, 1, 0])
    s4 = np.array([0.2, 0.3, 0.3, 0.6, 0.5, 0.9, 0.6, 0.1])
    t4, J4, _ = youden_threshold(y4, s4)
    brute = max(((s4[y4 == 1] >= c).mean() + (s4[y4 == 0] < c).mean() - 1, -c) for c in np.unique(s4))
    check("matches a brute-force search (max J, then lowest threshold)", np.isclose(J4, brute[0]) and t4 == -brute[1],
          f"t={t4}, J={J4:.3f}")
    try:
        youden_threshold(y, np.array([0.1, np.nan, 0.3, 0.4]))
        bad = False
    except ValueError:
        bad = True
    check("non-finite scores are refused", bad)

    print(f"\nchecks passed: {sum(RESULTS)}/{len(RESULTS)}")
    print(f"OVERALL: {'PASS' if all(RESULTS) else 'FAIL'}")
    sys.exit(0 if all(RESULTS) else 1)
