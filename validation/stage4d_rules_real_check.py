import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import folds as F
from pipeline.data import CLEVELAND_SHA256, load_cleveland, sha256_file, validation_reasons
from pipeline.mf import FINAL_MF
from pipeline.rules import A_FULL, KKT_TOL, generate_rules, kkt_multipliers, kkt_residual, solve_isotonic, EDGES

FOLD_MANIFEST = ROOT / "data/splits/cleveland_nested_cv_manifest.json"
RULE_MANIFEST = ROOT / "data/rules/cleveland_rule_tables_manifest.json"
RESULTS = []

CROSS = {0: (50.0, 70.0, 5.0), 2: (70.0, 85.0, 5.0), 3: (1.0, 2.0, 0.5)}
LEVELS = (3, 2, 3, 3, 2)
DIRS = (1, 0, -1, 1, 1)


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def memberships(X):
    out = []
    for j in range(5):
        x = X[:, j]
        if j in CROSS:
            c1, c2, h = CROSS[j]
            low = np.clip((c1 + h - x) / (2 * h), 0, 1)
            high = np.clip((x - (c2 - h)) / (2 * h), 0, 1)
            out.append(np.column_stack([low, 1 - low - high, high]))
        else:
            out.append(np.column_stack([(x == 0).astype(float), (x == 1).astype(float)]))
    return out


CELLS = list(itertools.product(*[range(n) for n in LEVELS]))


def edges():
    idx = {c: i for i, c in enumerate(CELLS)}
    e = []
    for c in CELLS:
        for j, d in enumerate(DIRS):
            if d and c[j] + 1 < LEVELS[j]:
                nb = c[:j] + (c[j] + 1,) + c[j + 1:]
                e.append((idx[c], idx[nb]) if d > 0 else (idx[nb], idx[c]))
    return e


def firing(X):
    mu = memberships(X)
    return np.stack([np.min(np.column_stack([mu[j][:, c[j]] for j in range(5)]), 1) for c in CELLS], 1)


def kind(r, j):
    return ("final" if r == 0 else "outer") + ("-train" if j == 0 else "-inner")


def main():
    print("Stage 4 check of the fold-wise rule tables on the Cleveland data.")
    print("Recomputes every table independently. No model, no prediction and no performance metric is computed.\n")

    print("1) Files, hashes and parameter source")
    d = load_cleveland(ROOT / "data" / "raw")
    check("raw data file unchanged", sha256_file(d["path"]) == CLEVELAND_SHA256)
    plan, fman = F.load_plan(FOLD_MANIFEST, data_sha256=d["sha256"])
    man = json.loads(RULE_MANIFEST.read_text())
    files_ok = all(sha256_file(RULE_MANIFEST.parent / man[k]) == man[k + "_sha256"]
                   for k in ("rules_csv", "summary_csv", "fold_log_csv"))
    check("rule CSV, summary CSV and fold log hashes match the rule manifest", files_ok)
    check("rule manifest refers to the same data file and fold plan",
          man["data_sha256"] == d["sha256"] and man["fold_plan_csv_sha256"] == fman["plan_csv_sha256"]
          and man["fold_fingerprints_csv_sha256"] == fman["fingerprints_csv_sha256"])
    mf_saved = [[v, [[s, list(p)] for s, p in mfs]] for v, mfs in FINAL_MF.sets]
    check("membership functions in the manifest = FINAL_MF (is_final=True); candidate spec not used",
          man["membership_functions"]["sets"] == json.loads(json.dumps(mf_saved))
          and man["membership_functions"]["is_final"] is True and man["membership_functions"]["name"] == FINAL_MF.name
          and "candidate" not in man["membership_functions"]["name"])
    rules = pd.read_csv(RULE_MANIFEST.parent / man["rules_csv"])
    summ = pd.read_csv(RULE_MANIFEST.parent / man["summary_csv"])
    flog = pd.read_csv(RULE_MANIFEST.parent / man["fold_log_csv"])
    fp = pd.read_csv(FOLD_MANIFEST.parent / fman["fingerprints_csv"])
    check("fold log of the rule run = saved fold fingerprints (306 training sets)",
          flog.equals(fp[["repeat", "outer_fold", "inner_fold", "train_sha256", "eval_sha256"]]) and len(flog) == 306)

    print("\n2) Table structure")
    valid = np.array([not r for r in validation_reasons(d["X"])])
    X, y, lines = d["X"][valid], d["y"][valid], d["lines"][valid]
    pos = {int(l): i for i, l in enumerate(lines)}
    splits = {s.key: s for s in plan.splits()}
    keys = sorted((*k, m) for k in splits for m in man["m_candidates"])
    groups = {k: g.reset_index(drop=True) for k, g in rules.groupby(["repeat", "outer_fold", "inner_fold", "m"])}
    check("612 tables = 306 training sets x 2 m candidates (0.5, 2)",
          len(groups) == 612 and sorted(groups) == keys and man["m_candidates"] == [0.5, 2.0])
    check("66,096 cell rows; every table has rules 1..108", len(rules) == 66096
          and all(np.array_equal(g["rule"], np.arange(1, 109)) for g in groups.values()))
    mfidx = np.array(CELLS) + 1
    check("cell order (age, cp, HR%, oldpeak, exang set indices) identical in every table",
          all(np.array_equal(g[["age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf"]].to_numpy(), mfidx) for g in groups.values()))
    E = edges()
    check("270 adjacency constraints (rebuilt independently) = pipeline constraints", len(E) == 270 and E == EDGES)

    print("\n3) Training data only: split integrity")
    outer_train = {k[:2]: set(s.train_lines.tolist()) for k, s in splits.items() if k[2] == 0}
    outer_test = {k[:2]: set(s.eval_lines.tolist()) for k, s in splits.items() if k[2] == 0}
    ok_disjoint = all(not set(s.train_lines.tolist()) & set(s.eval_lines.tolist()) for s in splits.values())
    check("in every split, training and evaluation records are disjoint", ok_disjoint)
    check("outer tables: outer test fold never in the training set",
          all(not outer_train[b] & outer_test[b] for b in outer_train))
    inner_ok = all(set(s.train_lines.tolist()) <= outer_train[k[:2]] and not set(s.train_lines.tolist()) & outer_test[k[:2]]
                   for k, s in splits.items() if k[2] > 0)
    check("inner tables: training set inside the outer training set; no outer test or inner validation record", inner_ok)
    check("final block: all-record table uses all 303 records; its 5 CV tables exclude their validation fold",
          len(splits[(0, 0, 0)].train_lines) == 303
          and all(len(splits[(0, 0, j)].train_lines) + len(splits[(0, 0, j)].eval_lines) == 303 for j in range(1, 6)))

    print("\n4) Independent recomputation of every table")
    worst = {"S": 0.0, "Y": 0.0, "p_tilde": 0.0, "p0": 0.0, "kkt": 0.0}
    n_bad = {"n_train": 0, "p0": 0, "S": 0, "Y": 0, "pt": 0, "v": 0, "cons": 0, "kkt": 0, "stored_kkt": 0,
             "resolve": 0, "range": 0, "label": 0, "flags": 0, "leak": 0, "summary": 0}
    min_slack = np.inf
    rng = np.random.default_rng(0)
    for (r, k, j, m), g in groups.items():
        s = splits[(r, k, j)]
        tr = np.array([pos[int(l)] for l in s.train_lines])
        W = firing(X[tr])
        S, Y = W.sum(0), W.T @ y[tr].astype(float)
        p0 = y[tr].mean()
        pt = (Y + m * p0) / (S + m)
        n_bad["n_train"] += int((g["n_train"] != len(tr)).any())
        worst["p0"] = max(worst["p0"], float(np.abs(g["p0"] - p0).max()))
        n_bad["p0"] += int(np.abs(g["p0"] - p0).max() > 1e-15)
        for name, ref in (("S", S), ("Y", Y), ("p_tilde", pt)):
            err = float(np.abs(g[name].to_numpy() - ref).max())
            worst[name] = max(worst[name], err)
        n_bad["S"] += int(np.abs(g["S"] - S).max() > 1e-9)
        n_bad["Y"] += int(np.abs(g["Y"] - Y).max() > 1e-9)
        n_bad["pt"] += int(np.abs(g["p_tilde"] - pt).max() > 1e-12)
        n_bad["v"] += int(not np.array_equal(g["v"].to_numpy(), g["S"].to_numpy() + m))
        q = g["p_star"].to_numpy()
        slack = np.array([q[hi] - q[lo] for lo, hi in E])
        min_slack = min(min_slack, slack.min())
        n_bad["cons"] += int(slack.min() < -1e-12)
        pts, v = g["p_tilde"].to_numpy(), g["v"].to_numpy()
        res = kkt_residual(pts, v, A_FULL, q, kkt_multipliers(pts, v, A_FULL, q))
        worst["kkt"] = max(worst["kkt"], res)
        n_bad["kkt"] += int(res > KKT_TOL)
        n_bad["stored_kkt"] += int(g["kkt"].max() > KKT_TOL)
        q2, _, _ = solve_isotonic(pts, v, EDGES, A_FULL)
        n_bad["resolve"] += int(not np.array_equal(q2, q))
        n_bad["range"] += int(q.min() < 0 or q.max() > 1)
        lab = np.where(q < 0.35, 1, np.where(q > 0.65, 3, 2))
        n_bad["label"] += int(not (np.array_equal(lab, g["out_mf"]) and
                                   np.array_equal(np.array(["Low", "Medium", "High"])[lab - 1], g["label"])))
        flags = (np.array_equal(g["supported"], (g["S"] >= 3).astype(int))
                 and np.array_equal(g["changed"], (np.abs(g["p_tilde"] - q) > 0.05).astype(int))
                 and np.array_equal(g["near_threshold"],
                                    (np.minimum(np.abs(q - 0.35), np.abs(q - 0.65)) < 1e-6).astype(int)))
        n_bad["flags"] += int(not flags)
        Xp, yp = X.copy(), y.copy()
        other = np.setdiff1d(np.arange(len(y)), tr)
        yp[other] = 1 - yp[other]
        Xp[other, 0] = rng.uniform(25, 80, len(other))
        Xp[other, 2] = rng.uniform(40, 130, len(other))
        Xp[other, 3] = rng.uniform(0, 6.5, len(other))
        Xp[other, 1] = 1 - Xp[other, 1]
        Xp[other, 4] = 1 - Xp[other, 4]
        t = generate_rules(Xp[np.sort(tr)], yp[np.sort(tr)], m, FINAL_MF)
        n_bad["leak"] += int(not (np.array_equal(t.p_star, q) and np.array_equal(t.S, g["S"].to_numpy())))
        row = summ[(summ.repeat == r) & (summ.outer_fold == k) & (summ.inner_fold == j) & (summ.m == m)].iloc[0]
        cnt = np.bincount(lab - 1, minlength=3)
        n_bad["summary"] += int(not (row.cells == 108 and row.constraints == 270 and row.n_low == cnt[0]
                                     and row.n_medium == cnt[1] and row.n_high == cnt[2]
                                     and row.supported_cells == (g["S"] >= 3).sum()
                                     and row.empty_cells == (g["S"] == 0).sum()))
    check("n_train = size of the split's training set (all 612)", n_bad["n_train"] == 0)
    check("p0 = disease prevalence of the split's training records", n_bad["p0"] == 0, f"max diff {worst['p0']:.1e}")
    check("cell supports S and Y recomputed independently", n_bad["S"] == 0 and n_bad["Y"] == 0,
          f"max diff S {worst['S']:.1e}, Y {worst['Y']:.1e}")
    check("p~ = (Y + m p0)/(S + m) and v = S + m", n_bad["pt"] == 0 and n_bad["v"] == 0, f"max diff {worst['p_tilde']:.1e}")
    check("all 270 adjacency constraints hold in every table (monotonicity)", n_bad["cons"] == 0,
          f"smallest slack {min_slack:.1e}")
    check("KKT optimality certificate recomputed <= 1e-8 for every table", n_bad["kkt"] == 0 and n_bad["stored_kkt"] == 0,
          f"max {worst['kkt']:.1e}")
    check("re-solving gives bit-identical p*", n_bad["resolve"] == 0)
    check("p* inside [0, 1]", n_bad["range"] == 0)
    check("labels from unrounded p* (< 0.35 Low, 0.35-0.65 Medium, > 0.65 High)", n_bad["label"] == 0)
    check("supported / changed / near-threshold flags consistent", n_bad["flags"] == 0)
    check("changing labels and inputs of all non-training records leaves every table bit-identical",
          n_bad["leak"] == 0, "612 tables")
    check("summary CSV consistent with the rule tables", n_bad["summary"] == 0)

    print("\n5) Report (descriptive; no performance)")
    summ["kind"] = [kind(r, j) for r, j in zip(summ.repeat, summ.inner_fold)]
    for (kd, m), g in summ.groupby(["kind", "m"]):
        def rng_(c):
            return f"{g[c].min():g}-{g[c].max():g}" if g[c].min() != g[c].max() else f"{g[c].min():g}"
        print(f"  {kd:12s} m={m:<3g} tables {len(g):3d} | n_train {rng_('n_train')} | p0 {g.p0.min():.3f}-{g.p0.max():.3f}"
              f" | empty cells {rng_('empty_cells')} | supported (S>=3) {rng_('supported_cells')}"
              f" | changed {rng_('changed_cells')} | near-threshold {int(g.near_threshold_cells.sum())}"
              f" | Low {rng_('n_low')} Medium {rng_('n_medium')} High {rng_('n_high')}"
              f" | fallback solver {int((g.solver != 'nnls').sum())} | max KKT {g.kkt.max():.1e}")
    for m, g in rules.groupby("m"):
        ch = g[g.changed == 1]
        print(f"  m={m:g}: changed cells {len(ch)}/{len(g)} ({len(ch) / len(g):.1%}); of these S<3 {(ch.S < 3).mean():.1%},"
              f" S=0 {(ch.S == 0).mean():.1%}; supported cells (S>=3) changed {(g[g.S >= 3].changed == 1).mean():.1%}")
    for m in man["m_candidates"]:
        g = groups[(0, 0, 0, m)]
        print(f"\n  Final-model table (all 303 records), m = {m:g}: p0 = {g.p0[0]:.4f}")
        print("  rule age cp hr op ex        S      Y   p_tilde    p_star  label   changed")
        for row in g.itertuples(index=False):
            print(f"  {row.rule:4d} {row.age_mf:3d} {row.cp_mf:2d} {row.hr_mf:2d} {row.op_mf:2d} {row.ex_mf:2d}"
                  f" {row.S:8.3f} {row.Y:6.3f} {row.p_tilde:9.4f} {row.p_star:9.4f}  {row.label:6s} {row.changed:5d}")

    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
