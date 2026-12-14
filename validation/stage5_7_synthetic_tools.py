"""Shared parts of the Stage 5.7 tests: synthetic records, synthetic results in the format of steps 5.5, 5.6 and
package 1, and labelled Python stand-ins for the MATLAB calls. A stand-in never verifies a MATLAB file. The ANFIS
stand-in is not an ANFIS; it only fills files that the pipeline expects.
"""
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

from pipeline import evaluate as E
from pipeline import run_inner as I
from pipeline import run_outer as R
from pipeline import run_package1 as P1
from pipeline import run_package2 as P2
from pipeline.data import sha256_file
from pipeline.folds import FoldPlan
from pipeline.mamdani import firing_strengths, infer
from pipeline.mf import BINARY_TRAP, FINAL_MF, trapmf
from pipeline.nested import RuleGenerationJob, run_consumer, write_rule_tables
from stage3_review_synthetic import mamdani_from_firing

read_csv = pd.read_csv
PLAN = FoldPlan(read_csv(R.FOLDS))
FROZEN = json.loads(I.FREEZE.read_bytes())["environment"]
SHAPES = [[((45, 55), (1, 0)), ((45, 55, 65, 75), (0, 1, 1, 0)), ((65, 75), (0, 1))], [((0.4, 0.6), (1, 0)), ((0.4, 0.6), (0, 1))],
          [((65, 75), (1, 0)), ((65, 75, 80, 90), (0, 1, 1, 0)), ((80, 90), (0, 1))], [((0.5, 1.5), (1, 0)), ((0.5, 1.5, 2.5), (0, 1, 0)), ((1.5, 2.5), (0, 1))],
          [((0.4, 0.6), (1, 0)), ((0.4, 0.6), (0, 1))]]
CELLS = np.array(list(np.ndindex(3, 2, 3, 3, 2)))


def records(seed):
    d = read_csv(ROOT / "matlab/fixtures/k19_impact_data.csv")
    d = d[(d.seed == seed) & (d.kind == "normal")]
    return d[list(I.INPUTS)].to_numpy(float), d["y"].to_numpy(int), d["line"].to_numpy(int)


def own_firing(X, op, cells=CELLS):
    """Firing strengths written separately from pipeline/mamdani.py."""
    parts = [np.stack([np.interp(X[:, j], *shape) for shape in s], 1)[:, cells[:, j]] for j, s in enumerate(SHAPES)]
    return functools.reduce(np.minimum if op == "min" else np.multiply, parts)


def own_scores(X, labels, op):
    return mamdani_from_firing(own_firing(X, op), labels, product=op == "prod")


def normalised(X, g):
    mu, q = {}, 0
    for j in range(5):
        if j in (1, 4):
            mu[j] = [trapmf(X[:, j], *p) for _, p in BINARY_TRAP]
        else:
            mu[j] = [1 / (1 + np.abs((X[:, j] - g[q + 3 * i + 2]) / g[q + 3 * i]) ** (2 * g[q + 3 * i + 1])) for i in range(2)]
            q += 6
    W = np.stack([np.prod([mu[j][r[j]] for j in range(5)], axis=0) for r in np.ndindex(2, 2, 2, 2, 2)], 1)
    return W / W.sum(1, keepdims=True)


def main_run(inputs, rules, out, stage, chosen=None):
    """Stands in for matlab/score_inner.m and matlab/score_outer.m (main analysis, operator min)."""
    d = read_csv(inputs)
    X, y, lines = d[list(I.INPUTS)].to_numpy(float), d["y"].to_numpy(float), d["line"].to_numpy()
    labels = I.rule_labels(rules)
    mam, anf, models, diag = [], [], [], []
    for s in PLAN.splits():
        r, k, j = s.key
        if (j > 0) != (stage == "inner") or (stage == "outer" and (r, k) == E.FINAL_BLOCK):
            continue
        tr, ev = np.searchsorted(lines, s.train_lines), np.searchsorted(lines, s.eval_lines)
        for m in ((0.5, 2.0) if stage == "inner" else (chosen[(r, k)][0],)):
            mam += [f"{r},{k},{j},mamdani,{m:g},{v},{x:.17g}" for v, x in zip(s.eval_lines, infer(firing_strengths(X[ev]), labels[(r, k, j, m)]))]
        for e in ((10, 50) if stage == "inner" else (chosen[(r, k)][1],)):
            b = 2 if e == 10 else 3
            g = np.array([27.5, b, 25, 27.5, b, 80, 45, b, 40, 45, b, 130, 3.25, b, 0, 3.25, b, 6.5])
            N = normalised(X[tr], g)
            c = np.linalg.solve(N.T @ N + 1e-6 * np.eye(32), N.T @ y[tr])
            p = normalised(X[ev], g) @ c
            anf += [f"{r},{k},{j},anfis,{e},{v},{x:.17g}" for v, x in zip(s.eval_lines, p)]
            models.append(f"{r},{k},{j},{e}," + ",".join(f"{v:.17g}" for v in [*g, *c]))
            diag.append(f"{r},{k},{j},{e},{len(tr)},{len(ev)},0,0,{int(((p < 0) | (p > 1)).sum())},{100 * p.min():.17g},{100 * p.max():.17g},{np.abs(c).max():.17g},{np.linalg.matrix_rank(N)},{np.linalg.cond(N):.17g},0.3,0.3,{e}")
    head = "repeat,outer_fold,inner_fold,"
    n = "n_eval" if stage == "inner" else "n_test"
    for name, h, rows in ((f"mamdani_{stage}", head + "model,candidate,line,score", mam), (f"anfis_{stage}", head + "model,candidate,line,score", anf),
                          (f"anfis_{stage}_models", head + "epochs," + ",".join([f"g{i}" for i in range(1, 19)] + [f"c{i}" for i in range(1, 33)]), models),
                          (f"anfis_{stage}_diagnostics", head + f"epochs,n_train,{n},warnings,nonfinite_scores,scores_outside_0_100,min_score_100,max_score_100,max_abs_constant,rank,condition,first_training_error,last_training_error,epochs_run", diag),
                          ("matlab_info", "item,value", [f"matlab,{FROZEN['matlab']}", f"fuzzy_logic_toolbox,{FROZEN['fuzzy_logic_toolbox']}", "complete,yes"])):
        (Path(out) / f"{name}.csv").write_text("\n".join([h, *rows]) + "\n")
    return 0, "STAND-IN, not MATLAB\n"


def standin_grid(axes, tables, op, out):
    """Stands in for matlab/score_grid.m."""
    a, t = read_csv(axes), read_csv(tables)
    X = np.stack([g.ravel() for g in np.meshgrid(*(a[a.variable == n].sort_values("point")["value"].to_numpy() for n in I.INPUTS), indexing="ij")], 1)
    W = own_firing(X, op)
    S = np.array([mamdani_from_firing(W, t[t["table"] == i].sort_values("rule")["out_mf"].to_numpy() - 1, product=op == "prod") for i in range(1, t["table"].max() + 1)])
    S.astype("<f8").tofile(Path(out) / "scores.bin")
    info = {"matlab": FROZEN["matlab"], "fuzzy_logic_toolbox": FROZEN["fuzzy_logic_toolbox"], "operator": op, "tables": len(S), "points": len(X), "warnings": 0, "complete": "yes"}
    (Path(out) / "matlab_info.csv").write_text("item,value\n" + "".join(f"{k},{v}\n" for k, v in info.items()))
    return 0, "STAND-IN, not MATLAB\n"


def standin_mamdani(inputs, rules, folds, jobs, op, out, fault=None, stage=None):
    """Stands in for matlab/score_mamdani.m. fault: a defect, applied only in the given stage (None: in both)."""
    d, q, labels = read_csv(inputs), read_csv(jobs), I.rule_labels(rules)
    here = "inner" if (q["inner_fold"] > 0).all() else "outer"
    fault = fault if stage in (None, here) else None
    X, lines = d[list(I.INPUTS)].to_numpy(float), d["line"].to_numpy()
    ev = {s.key: s.eval_lines for s in FoldPlan(read_csv(folds)).splits()}
    rows = []
    for r, k, j, m in q.itertuples(index=False, name=None):
        v = ev[(r, k, j)]
        rows += [[r, k, j, f"{m:g}", line, x] for line, x in zip(v, own_scores(X[np.searchsorted(lines, v)], labels[(r, k, j, m)], op))]
    info = {"matlab": FROZEN["matlab"], "fuzzy_logic_toolbox": FROZEN["fuzzy_logic_toolbox"], "operator": op, "jobs": len(q), "scores": len(rows), "warnings": 0, "complete": "yes"}
    if fault == "error":
        (Path(out) / "matlab_error.txt").write_text("stopped at: repeat 3, outer fold 2\n\ninvalid Mamdani score\n")
        return 1, "STOPPED\n"
    if fault == "nan":
        rows[77][5] = float("nan")
    if fault == "one score":
        rows[77][5] += 1e-5
    if fault == "row missing":
        rows.pop(77)
    if fault == "row twice":
        rows.append(rows[77])
    if fault == "split tie":
        first = {}
        for i, x in enumerate(rows):
            twin = first.setdefault((*x[:4], round(x[5], 9)), i)
            if twin != i:
                rows[i][5] += 6e-9
                break
    if fault == "other operator":
        info["operator"] = "min" if op == "prod" else "prod"
    if fault == "other version":
        info["matlab"] = "25.1"
    if fault == "warning recorded":
        info["warnings"] = 1
    (Path(out) / "scores.csv").write_text("repeat,outer_fold,inner_fold,model,candidate,line,score\n" + "".join(f"{r},{k},{j},mamdani,{m},{v},{x:.17g}\n" for r, k, j, m, v, x in rows))
    (Path(out) / "matlab_info.csv").write_text("item,value\n" + "".join(f"{k},{v}\n" for k, v in info.items()))
    return 0, ("Warning: something\n" if fault == "warning printed" else "") + "STAND-IN, not MATLAB\n"


def main_results(seed, folder):
    """Rule tables and the results of steps 5.5, 5.6 and package 1 for synthetic records, all from stand-ins."""
    X, y, lines = records(seed)
    job = RuleGenerationJob(X, y, lines, FINAL_MF)
    run_consumer(PLAN, job)
    rules = folder / "rules.csv"
    write_rule_tables(job.tables, rules)
    calls = I.call_matlab, R.call_matlab, P1.call_matlab
    I.call_matlab = lambda inputs, rules, folds, out: main_run(inputs, rules, out, "inner")
    R.call_matlab = lambda inputs, rules, folds, sel, out: main_run(inputs, rules, out, "outer", {(r.repeat, r.outer_fold): (float(r.m), int(r.epochs)) for r in read_csv(sel).itertuples()})
    P1.call_matlab = standin_grid
    try:
        I.execute(X, y, lines, "synthetic", rules, R.FOLDS, folder / "inner", lambda s: None)
        lock = folder / "inner/selection_locked.json"
        R.execute(X, y, lines, "synthetic", rules, R.FOLDS, lock, sha256_file(lock), folder / "outer", lambda s: None)
        P1.execute("synthetic", rules, lock, sha256_file(lock), folder / "outer", sha256_file(folder / "outer/manifest.json"), folder / "package1", lambda s: None)
    finally:
        I.call_matlab, R.call_matlab, P1.call_matlab = calls
    return (X, y, lines), P2.Sources(rules, R.FOLDS, lock, sha256_file(lock), folder / "outer", sha256_file(folder / "outer/manifest.json"), folder / "package1", sha256_file(folder / "package1/manifest.json"))
