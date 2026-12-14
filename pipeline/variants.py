"""Common parts of the Stage 5.7 analyses that score a changed Mamdani system (protocol 1.1, section 4).

Candidate, threshold and rounding rules are the frozen functions of pipeline/selection.py and pipeline/metrics.py.
evaluate() of pipeline/evaluate.py is not used, because it computes p values; nothing here computes one.
"""
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import evaluate as E
from pipeline.data import INPUTS
from pipeline.folds import FoldPlan
from pipeline.metrics import auc, rounding_audit, summarise, to_score
from pipeline.run_inner import AGREEMENT, FREEZE, MATLAB, ROOT, require
from pipeline.run_outer import table_bytes
from pipeline.selection import mean_inner_auc, select_candidate, youden_threshold

JOB = ["repeat", "outer_fold", "inner_fold", "m"]
MODEL = "mamdani"


@dataclass(frozen=True, eq=False)
class VariantRecords(E.Records):
    """Cleveland records for step 5.7. pipeline/evaluate.py is frozen and still refuses real records; the checks of its
    Records class are applied here without changing it. The run on real records needs the user's approval (main())."""

    def __post_init__(self):
        if self.source != "cleveland":
            raise ValueError("VariantRecords is only for the Cleveland data")
        E.Records(self.X, self.y, self.lines, "synthetic")


def outer_plan(folds):
    """The saved fold plan without the final-model block: 50 outer blocks."""
    f = pd.read_csv(folds)
    plan = FoldPlan(f[f["repeat"] > 0])
    require(len(plan.blocks) == 50 and E.FINAL_BLOCK not in plan.blocks, "the fold plan does not hold 50 outer blocks")
    return plan


def call_matlab(inputs, rules, folds, jobs, op, out, cwd=ROOT / "matlab", timeout=7200):
    q = ", ".join("'" + str(p).replace("'", "''") + "'" for p in (inputs, rules, folds, jobs, op, out))
    r = subprocess.run([MATLAB, "-batch", f"addpath('{ROOT / 'matlab'}'); score_mamdani({q});"], cwd=cwd,
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return r.returncode, r.stdout


def job_list(plan, selection=None):
    """Without selection: both m candidates on every inner fold. With selection: the selected m on every outer test fold."""
    if selection is None:
        return pd.DataFrame([(*s.key, float(c)) for s in plan.splits() if s.inner_fold > 0 for c in E.CANDIDATES[MODEL]], columns=JOB)
    return pd.DataFrame([(r, k, 0, float(selection[(r, k)][MODEL]["candidate"])) for r, k in sorted(plan.blocks)], columns=JOB)


def matlab_scores(rec, plan, rules, folds, labels, op, log, selection=None):
    """Scores of the changed Mamdani system from MATLAB, complete and equal to the Python reference within 1e-6."""
    stage, jobs = "inner" if selection is None else "outer", job_list(plan, selection)
    tmp = Path(tempfile.mkdtemp(prefix=f"{stage}_"))
    try:
        (tmp / "x.csv").write_bytes(table_bytes(pd.DataFrame(rec.X, columns=list(INPUTS)).assign(line=rec.lines)[["line", *INPUTS]]))
        (tmp / "jobs.csv").write_bytes(table_bytes(jobs))
        code, text = call_matlab(tmp / "x.csv", rules, folds, tmp / "jobs.csv", op, tmp)
        error = (tmp / "matlab_error.txt").read_text() if (tmp / "matlab_error.txt").exists() else ""
        require(code == 0 and not error and (tmp / "scores.csv").exists() and (tmp / "matlab_info.csv").exists(), f"MATLAB stopped (exit {code})\n{error or text[-3000:]}")
        require("warning" not in text.lower(), f"MATLAB printed a warning\n{text[-3000:]}")
        info = dict(line.split(",", 1) for line in (tmp / "matlab_info.csv").read_text().splitlines()[1:])
        raw = (tmp / "scores.csv").read_bytes()
        df = E.read_scores(tmp / "scores.csv", plan, MODEL, stage, selection)
    finally:
        shutil.rmtree(tmp)
    log(text.strip().splitlines()[-1])
    frozen = json.loads(FREEZE.read_bytes())["environment"]
    require(info["matlab"] == frozen["matlab"] and info["fuzzy_logic_toolbox"] == frozen["fuzzy_logic_toolbox"], f"MATLAB version differs from the frozen one: {info}")
    require(info["complete"] == "yes" and info["warnings"] == "0" and info["operator"] == op and int(info["jobs"]) == len(jobs) and int(info["scores"]) == len(df), "MATLAB scores are not complete or use another operator")
    require(sorted(E.scores_csv_bytes(df).splitlines()) == sorted(raw.splitlines()), "scores changed while being read")
    ref = E.produce(plan, rec, E.MamdaniModel(labels, op), stage, selection)
    require(df[E.KEY].equals(ref[E.KEY]), "score keys differ between MATLAB and Python")
    gap = float(np.abs(df["score"] - ref["score"]).max())
    require(gap <= AGREEMENT, f"MATLAB and Python scores differ by {gap:.2e}")
    audit = [rounding_audit(to_score(MODEL, g["score"], None)) for _, g in df.groupby(["repeat", "outer_fold", "inner_fold", "candidate"])]
    require(not sum(a["ambiguous"] for a in audit), "rounding stop rule")
    log(f"{stage}: {len(jobs)} score sets, {len(df)} scores; MATLAB against Python, largest difference {gap:.1e} (limit {AGREEMENT:g}); no gap that would stop the rounding")
    return df, info, gap


def select_model(records, model, df):
    """Candidate and Youden threshold per outer block from inner scores: select() of pipeline/evaluate.py for one model."""
    out = {}
    for (r, k), g in df.groupby(["repeat", "outer_fold"], sort=True):
        pooled, means, folds = {}, {}, {}
        for c, h in g.groupby("candidate", sort=True):
            parts = [(records.take(f["line"].to_numpy())[1], to_score(model, f["score"])) for _, f in h.groupby("inner_fold", sort=True)]
            means[c], folds[c] = mean_inner_auc(parts)
            pooled[c] = tuple(np.concatenate(v) for v in zip(*parts))
        best = select_candidate(means, E.PREFERRED_CANDIDATE[model])
        t, j, n_tied = youden_threshold(*pooled[best])
        out[(int(r), int(k))] = {model: {"candidate": best, "threshold": t, "youden_j": j, "n_thresholds_tied": n_tied,
                                         "mean_inner_auc": means, "inner_aucs": {c: [float(a) for a in v] for c, v in folds.items()}}}
    return out


def fold_auc(records, model, df):
    """AUC of every outer test fold, scores rounded like in the main analysis."""
    return pd.Series({(int(r), int(k)): auc(records.take(g["line"].to_numpy())[1], to_score(model, g["score"])) for (r, k), g in df.groupby(["repeat", "outer_fold"], sort=True)})


def difference_summary(variant, main):
    """Variant minus main analysis over the same folds. The percentiles are not a confidence interval."""
    require(list(variant.index) == list(main.index) and np.isfinite(variant).all() and np.isfinite(main).all(), "the two analyses do not cover the same folds")
    d = variant - main
    worst = d.abs().idxmax()
    return {"folds": len(d), "mean_auc_main": float(main.mean()), "mean_auc_variant": float(variant.mean()),
            **{f"difference_{k}": v for k, v in summarise(d).items() if not k.startswith("n_")},
            "largest_absolute_fold_difference": float(d[worst]), "largest_at_repeat": worst[0], "largest_at_outer_fold": worst[1]}
