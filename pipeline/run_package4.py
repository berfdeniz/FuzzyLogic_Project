"""Stage 5.7, package 4 (reports/stage5_7_protocol_tr.md, version 1.1): analyses E and F.

E, direction constraints off: Mamdani only, 108 rules. The labels come from the stored p_tilde with the same limits 0.35
and 0.65 (p* = p_tilde); an empty cell has p_tilde = p0 and is Medium. All constraints are off together, so the result
must not be attributed to age alone.
F, HR% with 220 - age: Mamdani, ANFIS and logistic regression. Only HR% = 100 * thalach / (220 - age) changes; rule tables,
m, epochs and thresholds are made again inside the folds. The inner step is the code of step 5.5 on the 50 outer blocks.

  python -I pipeline/run_package4.py E --approved YYYY-MM-DD      results in results/stage5_7/package4_E/
  python -I pipeline/run_package4.py F --approved YYYY-MM-DD      results in results/stage5_7/package4_F/

Order in both: inner scores, selection (written and hashed), outer test folds once, measures. An existing output folder
is refused. The main analysis stays unchanged whatever the result, and the models are not ranked by a variant.
validation/stage5_7_package4_synthetic.py runs the same code on synthetic records.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import evaluate as E  # noqa: E402
from pipeline import run_inner as I  # noqa: E402
from pipeline import run_outer as R  # noqa: E402
from pipeline import variant_measures as M  # noqa: E402
from pipeline import variants as V  # noqa: E402
from pipeline.data import RANGES, sha256_file  # noqa: E402
from pipeline.metrics import rounding_audit, to_score  # noqa: E402
from pipeline.mf import FINAL_MF  # noqa: E402
from pipeline.nested import OUT_LABELS, RuleGenerationJob, rule_tables_frame, run_consumer  # noqa: E402
from pipeline.rules import EDGES, M_CANDIDATES, SUPPORT_MIN, risk_labels  # noqa: E402
from pipeline.run_inner import AGREEMENT, FREEZE, inputs_bytes, require, rule_labels  # noqa: E402
from pipeline.run_outer import json_bytes, table_bytes  # noqa: E402

OUT = {k: ROOT / f"results/stage5_7/package4_{k}" for k in "EF"}
KEY = ["repeat", "outer_fold", "inner_fold", "m"]
TABLES = 600


def complete(t, rules):
    size = t.groupby(KEY)["rule"].agg(["size", "nunique"])
    require(len(size) == TABLES and (size == rules).all(axis=None) and (t["repeat"] > 0).all(), f"the rule tables are not {TABLES} tables of {rules} rules")


def unconstrained_tables(path):
    """Labels from p_tilde for the 600 stored tables of the 50 outer blocks. The stored file is not changed."""
    t = pd.read_csv(path)
    t = t[t["repeat"] > 0].reset_index(drop=True)
    new = risk_labels(t["p_tilde"].to_numpy())
    require((new[t["S"] == 0] == 1).all(), "an empty cell is not Medium")
    out = t[[*KEY, "rule", "age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf", "n_train", "S", "p_tilde"]].assign(out_mf_main=t["out_mf"], out_mf=new + 1, label=np.array(OUT_LABELS)[new])
    complete(out, 108)
    return out


def label_changes(t):
    """Rules whose label differs from the main table, and neighbouring rules whose labels run against the risk direction.
    Only the 100 tables of the complete outer training sets."""
    rows = []
    for k, g in t[t["inner_fold"] == 0].groupby(KEY, sort=True):
        g = g.sort_values("rule")
        new, old, S = (g[c].to_numpy() for c in ("out_mf", "out_mf_main", "S"))
        rows.append({"repeat": k[0], "outer_fold": k[1], "m": k[3], "labels_changed": int((new != old).sum()), "changed_with_support": int(((new != old) & (S >= SUPPORT_MIN)).sum()), "changed_without_support": int(((new != old) & (S < SUPPORT_MIN)).sum()),
                     "empty_rules": int((S == 0).sum()), "neighbours_against_direction": int(sum(new[lo] > new[hi] for lo, hi in EDGES)), "neighbours_against_direction_main": int(sum(old[lo] > old[hi] for lo, hi in EDGES)), "neighbours": len(EDGES)})
    return pd.DataFrame(rows)


def execute_E(X, y, lines, source, src, out, log):
    run = M.Run(X, y, lines, source, src, out, log)
    log("1. labels without the direction constraints")
    t = unconstrained_tables(src.rules)
    run.save("E_rule_tables.csv", table_bytes(t))
    run.save("E_label_changes.csv", table_bytes(label_changes(t)))
    rules = run.out / "E_rule_tables.csv"
    labels = rule_labels(rules)
    log("2. inner folds")
    inner, info, gap_inner = V.matlab_scores(run.main, run.plan, rules, src.folds, labels, "min", log)
    run.save("E_inner_scores.csv", E.scores_csv_bytes(inner))
    selection = run.lock(V.select_model(run.main, V.MODEL, inner), {V.MODEL: inner})
    log("3. outer test folds, once")
    outer, info_outer, gap_outer = V.matlab_scores(run.main, run.plan, rules, src.folds, labels, "min", log, selection)
    require(info_outer["matlab"] == info["matlab"], "MATLAB version changed during the run")
    run.save("E_outer_scores.csv", E.scores_csv_bytes(outer))
    log("4. measures")
    text = M.save_measures(run, "E", selection, {V.MODEL: outer})
    run.finish({"step": "5.7 package 4 (E): direction constraints off", "matlab": {"inner": info, "outer": info_outer}, "agreement": {"inner": gap_inner, "outer": gap_outer, "limit": AGREEMENT}})
    return selection, text


def hr_220(age, thalach):
    """HR% with the formula 220 - age. Values must be finite and inside the model range; otherwise nothing is made."""
    hr = 100.0 * np.asarray(thalach, float) / (220.0 - np.asarray(age, float))
    lo, hi = RANGES["hr_pct"]
    bad = ~(np.isfinite(hr) & (hr >= lo) & (hr <= hi))
    require(not bad.any(), f"{int(bad.sum())} values of HR% with 220 - age are not finite or outside {lo:g} to {hi:g}; no table was made")
    return hr


def inner_step(rec, source, rules, folds, out, log):
    """execute() of step 5.5 unchanged. Step 5.5 stops on warnings during a training; here any printed warning stops."""
    call = I.call_matlab

    def strict(*args):
        code, text = call(*args)
        require("warning" not in text.lower(), f"MATLAB printed a warning\n{text[-3000:]}")
        return code, text

    I.call_matlab = strict
    try:
        I.execute(rec.X, rec.y, rec.lines, source, rules, folds, out, log)
    finally:
        I.call_matlab = call


def outer_scores(rec, plan, rules, folds, selection, log):
    """Step 5.6 without its metrics: MATLAB scores of Mamdani and ANFIS, logistic regression in Python."""
    tmp = Path(tempfile.mkdtemp(prefix="outer_"))
    try:
        (tmp / "inputs.csv").write_bytes(inputs_bytes(rec.X, rec.y, rec.lines))
        (tmp / "selection_used.csv").write_bytes(R.selection_used_bytes(selection))
        code, text = R.call_matlab(tmp / "inputs.csv", rules, folds, tmp / "selection_used.csv", tmp)
        error = (tmp / "matlab_error.txt").read_text() if (tmp / "matlab_error.txt").exists() else ""
        require(code == 0 and not error and all((tmp / f).exists() for f in R.MATLAB_FILES), f"MATLAB stopped (exit {code})\n{error or text[-3000:]}")
        require("warning" not in text.lower(), f"MATLAB printed a warning\n{text[-3000:]}")
        raw = {f: (tmp / f).read_bytes() for f in R.MATLAB_FILES}
        outer = {}
        for model in ("mamdani", "anfis"):
            outer[model] = E.read_scores(tmp / f"{model}_outer.csv", plan, model, "outer", selection)
            require(sorted(E.scores_csv_bytes(outer[model]).splitlines()) == sorted(raw[f"{model}_outer.csv"].splitlines()), f"{model}: scores changed while being read")
        models, diagnostics = (pd.read_csv(tmp / f"anfis_outer_{n}.csv") for n in ("models", "diagnostics"))
    finally:
        shutil.rmtree(tmp)
    log(text.strip().splitlines()[-1])
    info, frozen = dict(line.split(",", 1) for line in raw["matlab_info.csv"].decode().splitlines()[1:]), json.loads(FREEZE.read_bytes())["environment"]
    require(info["matlab"] == frozen["matlab"] and info["fuzzy_logic_toolbox"] == frozen["fuzzy_logic_toolbox"] and info["complete"] == "yes", f"MATLAB version differs from the frozen one or the run is not complete: {info}")
    gaps = R.cross_check(plan, rec, selection, outer["mamdani"], outer["anfis"], models, diagnostics, rule_labels(rules))
    log(f"MATLAB against Python, largest score difference (0-100): Mamdani {gaps[0]:.1e}, ANFIS recomputed from its parameters {gaps[1]:.1e} (limit {AGREEMENT:g})")
    lr = E.LogisticModel()
    outer["logreg"] = E.produce(plan, rec, lr, "outer", selection)
    log(f"logistic regression: {len(lr.fits)} fits converged, none separated")
    for m, df in outer.items():
        require(not sum(rounding_audit(to_score(m, g["score"], None))["ambiguous"] for _, g in df.groupby(M.BLOCK)), f"rounding stop rule: {m}")
    fits = pd.DataFrame([(*k, f.residual, f.intercept, *f.coef) for k, f in sorted(lr.fits.items())], columns=["repeat", "outer_fold", "inner_fold", "score_equation_residual", "intercept", *I.INPUTS])
    return outer, models, diagnostics, fits, info, gaps


def execute_F(X, thalach, y, lines, source, src, out, log, formula=hr_220):
    """formula is replaced only by the null test (main formula), which must give back the main analysis."""
    run = M.Run(X, y, lines, source, src, out, log)
    require(formula is hr_220 or source == "synthetic", "the analysis uses 220 - age")
    log("1. check of HR% before any table is made")
    new = np.array(run.main.X)
    new[:, 2] = formula(run.main.X[:, 0], thalach)
    rec = (E.Records if source == "synthetic" else V.VariantRecords)(new, run.main.y, run.main.lines, source)
    d = new[:, 2] - run.main.X[:, 2]
    check = {"formula": "100 * thalach / (220 - age)", "records": len(d), "not_finite_or_outside_40_130": 0, "min": float(new[:, 2].min()), "max": float(new[:, 2].max()), "min_main": float(run.main.X[:, 2].min()), "max_main": float(run.main.X[:, 2].max()),
             "difference_min": float(d.min()), "difference_mean": float(d.mean()), "difference_max": float(d.max()), "records_below_85": int((new[:, 2] < 85).sum()), "records_below_85_main": int((run.main.X[:, 2] < 85).sum())}
    run.save("F_input_check.json", json_bytes(check))
    log(f"HR% from {check['min']:.1f} to {check['max']:.1f}, {len(d)} of {len(d)} inside 40 to 130")
    log("2. rule tables")
    job = RuleGenerationJob(rec.X, rec.y, rec.lines, FINAL_MF)
    run_consumer(run.plan, job)
    t = rule_tables_frame(job.tables)
    complete(t, 108)
    run.save("F_rule_tables.csv", table_bytes(t))
    f = pd.read_csv(src.folds)
    run.save("F_fold_plan.csv", f[f["repeat"] > 0].to_csv(index=False, lineterminator="\n").encode("ascii"))
    rules, folds = run.out / "F_rule_tables.csv", run.out / "F_fold_plan.csv"
    log(f"{len(job.tables)} tables = {len(job.tables) // len(M_CANDIDATES)} training sets x {len(M_CANDIDATES)} m; fold plan without the final-model block")
    log("3. inner folds with the code of step 5.5")
    inner_step(rec, source, rules, folds, run.out / "inner", log)
    for p in sorted((run.out / "inner").iterdir()):
        run.hashes[f"inner/{p.name}"] = sha256_file(p)
    inner = json.loads((run.out / "inner/manifest.json").read_bytes())
    sha = inner["files_sha256"]["selection_locked.json"]
    selection = E.read_selection(run.out / "inner/selection_locked.json", sha)
    require(set(selection) == set(run.plan.blocks), "selection is not complete")
    log(f"selection of {len(selection)} blocks locked before any outer score: SHA-256 {sha}")
    log("4. outer test folds, once per model")
    outer, models, diagnostics, fits, info, gaps = outer_scores(rec, run.plan, rules, folds, selection, log)
    for m, df in outer.items():
        run.save(f"F_{m}_outer.csv", E.scores_csv_bytes(df))
    for name, table in (("anfis_outer_models", models), ("anfis_outer_diagnostics", diagnostics), ("logreg_outer_models", fits)):
        run.save(f"F_{name}.csv", table_bytes(table))
    log("5. measures")
    text = M.save_measures(run, "F", selection, outer)
    run.finish({"step": "5.7 package 4 (F): HR% with 220 - age", "inner_step": "inner/ was made by the code of step 5.5 (pipeline/run_inner.py) from F_rule_tables.csv and F_fold_plan.csv",
                "matlab": {"inner": inner["matlab"], "outer": info}, "agreement": {"inner": inner["agreement"], "outer": {"mamdani": gaps[0], "anfis": gaps[1], "limit": AGREEMENT}},
                "new_work": {"rule_tables": len(job.tables), "anfis_trainings": {"inner": 500, "outer": len(models)}, "logistic_fits": {"inner": 250, "outer": len(fits)}}})
    return selection, text


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in OUT:
        print("name the analysis: E or F")
        return 2
    letter = sys.argv.pop(1)

    def analysis(d, out, log):
        if letter == "E":
            execute_E(d["X"], d["y"], d["lines"], "cleveland", M.REAL, out, log)
        else:
            execute_F(d["X"], d["raw"]["thalach"].to_numpy(float), d["y"], d["lines"], "cleveland", M.REAL, out, log)

    return M.real_run(OUT[letter], analysis, f"Stage 5.7, analysis {letter}")


if __name__ == "__main__":
    sys.exit(main())
