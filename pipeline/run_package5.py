"""Stage 5.7, package 5 (reports/stage5_7_protocol_tr.md, version 1.1): analysis G, chest pain with four categories.

Mamdani only, 216 rules (pipeline/rules216.py, matlab/score_mamdani216.m). Everything else is that of the main analysis:
folds, membership functions of the other inputs, m candidates, operators, selection rules. Order: 600 rule tables, inner
scores, selection (written and hashed), outer test folds once, measures, data support of the rules.

  python -I pipeline/run_package5.py --approved YYYY-MM-DD      results in results/stage5_7/package5_G/

An existing output folder is refused. The main model keeps the binary input whatever the result. A lower performance alone
does not show that four categories are unnecessary; the data support of the rules is reported with the result.
validation/stage5_7_package5_synthetic.py runs the same code on synthetic records.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import evaluate as E  # noqa: E402
from pipeline import rules216 as G  # noqa: E402
from pipeline import variant_measures as M  # noqa: E402
from pipeline import variants as V  # noqa: E402
from pipeline.metrics import rounding_audit, to_score  # noqa: E402
from pipeline.nested import positions  # noqa: E402
from pipeline.rules import SUPPORT_MIN  # noqa: E402
from pipeline.run_inner import AGREEMENT, FREEZE, MATLAB, require  # noqa: E402
from pipeline.run_outer import table_bytes  # noqa: E402

OUT = ROOT / "results/stage5_7/package5_G"
INPUTS4 = ["age", "cp", "hr_pct", "oldpeak", "exang"]
KEY = ["repeat", "outer_fold", "inner_fold", "m"]


class Model216:
    """Python reference of the 216-rule system; labels come from the stored tables."""
    name = V.MODEL

    def __init__(self, X4, lines, tables):
        self.X4, self.lines = X4, lines
        self.labels = {(int(r), int(k), int(j), float(m)): g.sort_values("rule")["out_mf"].to_numpy() - 1 for (r, k, j, m), g in tables.groupby(KEY)}

    def scores(self, split, candidate, records):
        return G.infer(G.firing(self.X4[positions(self.lines, split.eval_lines)]), self.labels[split.key + (float(candidate),)])


def call_matlab(inputs, rules, folds, jobs, out, cwd=ROOT / "matlab", timeout=7200):
    q = ", ".join("'" + str(p).replace("'", "''") + "'" for p in (inputs, rules, folds, jobs, out))
    r = subprocess.run([MATLAB, "-batch", f"addpath('{ROOT / 'matlab'}'); score_mamdani216({q});"], cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return r.returncode, r.stdout


def matlab_scores(rec, X4, plan, rules, folds, model, log, selection=None):
    """Scores of the 216-rule system from MATLAB, complete and equal to the Python reference within 1e-6."""
    stage, jobs = "inner" if selection is None else "outer", V.job_list(plan, selection)
    tmp = Path(tempfile.mkdtemp(prefix=f"{stage}_"))
    try:
        (tmp / "x.csv").write_bytes(table_bytes(pd.DataFrame(X4, columns=INPUTS4).assign(line=rec.lines)[["line", *INPUTS4]]))
        (tmp / "jobs.csv").write_bytes(table_bytes(jobs))
        code, text = call_matlab(tmp / "x.csv", rules, folds, tmp / "jobs.csv", tmp)
        error = (tmp / "matlab_error.txt").read_text() if (tmp / "matlab_error.txt").exists() else ""
        require(code == 0 and not error and (tmp / "scores.csv").exists() and (tmp / "matlab_info.csv").exists(), f"MATLAB stopped (exit {code})\n{error or text[-3000:]}")
        require("warning" not in text.lower(), f"MATLAB printed a warning\n{text[-3000:]}")
        info = dict(line.split(",", 1) for line in (tmp / "matlab_info.csv").read_text().splitlines()[1:])
        raw = (tmp / "scores.csv").read_bytes()
        df = E.read_scores(tmp / "scores.csv", plan, V.MODEL, stage, selection)
    finally:
        shutil.rmtree(tmp)
    log(text.strip().splitlines()[-1])
    frozen = json.loads(FREEZE.read_bytes())["environment"]
    require(info["matlab"] == frozen["matlab"] and info["fuzzy_logic_toolbox"] == frozen["fuzzy_logic_toolbox"], f"MATLAB version differs from the frozen one: {info}")
    require(info["complete"] == "yes" and info["warnings"] == "0" and info["rules"] == "216" and int(info["jobs"]) == len(jobs) and int(info["scores"]) == len(df), "MATLAB scores are not complete or use another rule base")
    require(sorted(E.scores_csv_bytes(df).splitlines()) == sorted(raw.splitlines()), "scores changed while being read")
    ref = E.produce(plan, rec, model, stage, selection)
    require(df[E.KEY].equals(ref[E.KEY]), "score keys differ between MATLAB and Python")
    gap = float(np.abs(df["score"] - ref["score"]).max())
    require(gap <= AGREEMENT, f"MATLAB and Python scores differ by {gap:.2e}")
    require(not sum(rounding_audit(to_score(V.MODEL, g["score"], None))["ambiguous"] for _, g in df.groupby(["repeat", "outer_fold", "inner_fold", "candidate"])), "rounding stop rule")
    log(f"{stage}: {len(jobs)} score sets, {len(df)} scores; MATLAB against Python, largest difference {gap:.1e} (limit {AGREEMENT:g}); no gap that would stop the rounding")
    return df, info, gap


def support(t, main_rules):
    """Empty and supported (S >= 3) rules and labels of the 50 outer training sets, next to the 108-rule tables. S does not depend on m."""
    old = pd.read_csv(main_rules, usecols=[*KEY, "rule", "S"])
    rows = []
    for (r, k), g in t[(t["inner_fold"] == 0) & (t["m"] == 2)].groupby(M.BLOCK, sort=True):
        S, S0 = g["S"], old[(old["repeat"] == r) & (old["outer_fold"] == k) & (old["inner_fold"] == 0) & (old["m"] == 2)]["S"]
        require(len(S) == 216 and len(S0) == 108, "a rule table is missing")
        rows.append({"repeat": r, "outer_fold": k, "rules": 216, "empty": int((S == 0).sum()), "supported": int((S >= SUPPORT_MIN).sum()), "rules_main": 108, "empty_main": int((S0 == 0).sum()), "supported_main": int((S0 >= SUPPORT_MIN).sum()),
                     **{f"supported_cp{c}": int(((g["S"] >= SUPPORT_MIN) & (g["cp_mf"] == c)).sum()) for c in (1, 2, 3, 4)}})
    return pd.DataFrame(rows)


def execute(X, cp, y, lines, source, src, out, log):
    run = M.Run(X, y, lines, source, src, out, log)
    cp = np.asarray(cp, float)
    require(np.isin(cp, (1, 2, 3, 4)).all() and np.array_equal((cp == 4).astype(float), run.main.X[:, 1]), "cp is not 1 to 4 or does not agree with the binary input")
    X4 = np.array(run.main.X)
    X4[:, 1] = cp
    log("1. rule tables with 216 rules; records per category: " + ", ".join(f"cp {c}: {int((cp == c).sum())}" for c in (1, 2, 3, 4)))
    t = G.rule_tables(run.plan, X4, run.main.y, run.main.lines)
    size = t.groupby(KEY)["rule"].agg(["size", "nunique"])
    require(len(size) == 600 and (size == 216).all(axis=None), "the rule tables are not 600 tables of 216 rules")
    run.save("G_rule_tables.csv", table_bytes(t))
    s = support(t, src.rules)
    run.save("G_support.csv", table_bytes(s))
    rules, model = run.out / "G_rule_tables.csv", Model216(X4, run.main.lines, pd.read_csv(run.out / "G_rule_tables.csv"))
    log("2. inner folds")
    inner, info, gap_inner = matlab_scores(run.main, X4, run.plan, rules, src.folds, model, log)
    run.save("G_inner_scores.csv", E.scores_csv_bytes(inner))
    selection = run.lock(V.select_model(run.main, V.MODEL, inner), {V.MODEL: inner})
    log("3. outer test folds, once")
    outer, info_outer, gap_outer = matlab_scores(run.main, X4, run.plan, rules, src.folds, model, log, selection)
    require(info_outer["matlab"] == info["matlab"], "MATLAB version changed during the run")
    run.save("G_outer_scores.csv", E.scores_csv_bytes(outer))
    log("4. measures")
    text = M.save_measures(run, "G", selection, {V.MODEL: outer})
    log(f"median over 50 training sets: {s['supported'].median():g} of 216 rules supported, {s['empty'].median():g} empty; main analysis {s['supported_main'].median():g} of 108 supported, {s['empty_main'].median():g} empty")
    run.finish({"step": "5.7 package 5 (G): chest pain with four categories, 216 rules", "matlab": {"inner": info, "outer": info_outer}, "agreement": {"inner": gap_inner, "outer": gap_outer, "limit": AGREEMENT}})
    return selection, text


def main():
    def analysis(d, out, log):
        execute(d["X"], d["raw"]["cp"].to_numpy(float), d["y"], d["lines"], "cleveland", M.REAL, out, log)

    return M.real_run(OUT, analysis, "Stage 5.7, analysis G")


if __name__ == "__main__":
    sys.exit(main())
