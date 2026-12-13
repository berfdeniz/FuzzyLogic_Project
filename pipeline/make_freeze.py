"""Stage 5.4: freezes every setting and the SHA-256 of every file the real-data evaluation depends on.

First run writes data/freeze/stage5_settings.json. Later runs only verify: an existing file is never overwritten, and
any difference between the frozen record and the current code or files is reported as FAIL. Files of the Cleveland
data are read for hashing and structural counts only; no model is trained and no prediction or metric is computed.
"""
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import evaluate, folds, logreg, mamdani, metrics, rules, selection  # noqa: E402
from pipeline.data import CLEVELAND_SHA256, INPUT_LIMIT, INPUTS, RANGES, sha256_file  # noqa: E402
from pipeline.mf import FINAL_MF  # noqa: E402

OUT = "data/freeze/stage5_settings.json"
STARTS = "data/freeze/anfis_starts.csv"
FILES = ("data/raw/processed.cleveland.data", "data/raw/processed.hungarian.data", "data/splits/*.csv", "data/splits/*.json",
         "data/rules/*.csv", "data/rules/*.json", STARTS, "pipeline/*.py", "matlab/*.m", "matlab/fixtures/*.csv",
         "matlab/results/*.csv")
STAGE4 = ["data/raw", "data/splits", "data/rules", "pipeline/mf.py", "pipeline/rules.py", "pipeline/data.py", "pipeline/folds.py",
          "pipeline/nested.py", "pipeline/selection.py", "pipeline/make_folds.py", "pipeline/make_rules.py"]


def sets(spec):
    return [{"variable": v, "sets": [{"type": s, "parameters": [float(x) for x in p]} for s, p in mfs]} for v, mfs in spec]


def matlab_options():
    text = (ROOT / "matlab/train_anfis.m").read_text()
    out = {k: v for k, v in re.findall(r"^o\.(\w+) = (.+);$", text, re.M)}
    out["default stepSize"] = re.search(r"stepSize \(1, 1\) double = ([\d.]+)", text).group(1)
    out["default method"] = re.search(r'method .*= "(\w+)"$', text, re.M).group(1)
    return out


def anfis_initial():
    p = pd.read_csv(ROOT / "matlab/fixtures/anfis_parameters.csv")
    p = p[(p.set_id == "initial") & (p.variable != "risk")]
    return [{"variable": r.variable, "mf": int(r.mf), "type": r.type, "parameters": [float(x) for x in (r.p1, r.p2, r.p3, r.p4) if np.isfinite(x)]}
            for r in p.itertuples()]


def settings():
    checks = pd.read_csv(ROOT / "matlab/results/checks.csv", dtype=str, keep_default_na=False)
    k1 = checks[checks.id == "K1"].set_index("item")["value"]
    k19 = checks[(checks.id == "K19") & (checks.status == "FAIL")]
    return {
        "stage": "5.4 settings freeze",
        "frozen_on": "2026-12-13",
        "real_data_use_in_this_step": "hashes and structural counts only; no training, prediction or performance metric",
        "environment": {
            "python": platform.python_version(),
            "packages": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
            "matlab": k1["MATLAB release"], "fuzzy_logic_toolbox": k1["Fuzzy Logic Toolbox release"],
            "platform": "macOS 15.5, Apple silicon",
            "rule": "no version is changed until all real-data scores are complete"},
        "inputs": {"order": list(INPUTS), "ranges": {k: list(v) for k, v in RANGES.items()}, "hr_pct": "100 * thalach / (208 - 0.7 * age)",
                   "cp_asym": "1 if cp = 4, 0 if cp is 1, 2 or 3", "validation": f"continuous inputs finite and |x| <= {INPUT_LIMIT:g}; binary inputs 0 or 1; no clipping or imputation",
                   "target": "num > 0"},
        "models": {
            "mamdani": {
                "structure": {"rules": len(rules.CELLS), "levels": list(rules.LEVELS), "input_sets": sets(FINAL_MF.sets),
                              "output_sets": [{"name": n, "type": s, "parameters": [float(x) for x in p]} for n, s, p in mamdani.OUTPUT_SETS],
                              "output_samples": mamdani.NUM_SAMPLES},
                "main_method": {"and": "min", "implication": "min", "aggregation": "max", "defuzzification": "centroid"},
                "rule_tables": "stored tables only (data/rules); none is regenerated",
                "categories": {"cuts": list(mamdani.CATEGORY_CUTS), "meaning": "operational, not clinical limits"}, "supported_rule_min_S": rules.SUPPORT_MIN,
                "rule_labels": "unrounded p*: below 0.35 Low, 0.35 to 0.65 Medium, above 0.65 High",
                "environment": "scores from MATLAB (build_mamdani.m, evalfis); Python reference (pipeline/mamdani.py) must agree within 1e-6, otherwise stop",
                "candidates_m": list(rules.M_CANDIDATES), "preferred_m": selection.PREFERRED["mamdani_m"]},
            "anfis": {
                "structure": "zero-order Sugeno, 2 sets per input, 32 rules, one constant per rule; gbellmf for age, hr_pct and oldpeak; trapmf for cp_asym and exang",
                "initial_functions": anfis_initial(),
                "training": {"function": "tunefis(fis, [], X, y, tunefisOptions(Method=\"anfis\"))", "options": matlab_options(),
                             "record_order": "ascending line number", "validation_data": "none",
                             "result": "MATLAB output is used as returned; constants are never recomputed"},
                "binary_inputs": "trapmf (check K6 passed); fallbacks F0 and F3 are not used",
                "environment": "MATLAB only",
                "candidates_epochs": [int(c) for c in evaluate.CANDIDATES["anfis"]], "preferred_epochs": selection.PREFERRED["anfis_epochs"],
                "diagnostics_per_training": ["warnings", "NaN or Inf", "share of scores outside 0-100", "largest absolute constant",
                                             "rank and condition number of the normalised firing matrix", "binary functions unchanged"],
                "interpretation": ["raw output is used for AUC, threshold and classification metrics only",
                                   "not a personal risk score, not a probability, not a clinical risk level",
                                   "outputs below 0 or above 100 are reported as such and never shown as values of a 0-100 risk scale"]},
            "logistic_regression": {"structure": "intercept and 5 coefficients, no penalty", "solver": "scikit-learn LogisticRegression(C=inf, solver=newton-cholesky, tol=1e-10, max_iter=200)",
                                    "score_equation_tolerance": logreg.SCORE_EQ_TOL, "separation": "checked in every training set; stop if separated",
                                    "environment": "Python (pipeline/logreg.py)", "candidates": "none"}},
        "evaluation": {
            "plan": {"repeats": folds.REPEATS, "outer_folds": folds.K_OUTER, "inner_folds": folds.K_INNER, "splits": 306, "base_seed": folds.BASE_SEED},
            "candidate_choice": {"criterion": "mean AUC of the 5 inner folds", "margin": selection.AUC_TIE_MARGIN,
                                 "rule": "the preferred candidate is replaced only if the other is better by at least the margin"},
            "threshold": {"method": "Youden index on pooled inner validation scores of the chosen candidate", "ties": "lowest threshold", "tie_tolerance": selection.J_TIE_TOL,
                          "positive": "score >= threshold"},
            "rounding": {"scale": metrics.SCALE, "decimals": metrics.SCORE_DECIMALS, "models": list(evaluate.MODELS), "when": "before AUC and before threshold selection",
                         "stop_rule": f"stop if scores closer than {metrics.ROUNDING_AMBIGUOUS:g} stay different after rounding", "ambiguous_gap": metrics.ROUNDING_AMBIGUOUS,
                         "change": "not changed on the basis of results"},
            "primary_metric": "mean AUC over the 50 outer test folds, tied pairs count one half",
            "secondary_metrics": list(metrics.THRESHOLD_METRICS),
            "undefined_precision": "reported as undefined, never as 0; number of such folds is given",
            "summary": ["standard deviation and 2.5th-97.5th percentiles over the 50 folds, not called confidence intervals",
                        "two confusion matrices: average of the 10 repeats (303) and total (3030 predictions, 303 patients)",
                        "paired AUC differences on the same folds; corrected resampled t-test, approximate"],
            "final_model_block": "same selection procedure on all 303 records (repeat 0); used for the rule base, figures and later external test, not for performance claims",
            "external_test": "Hungarian data once, with frozen final models and thresholds, after a separate approval; never used for tuning",
            "order": ["inner scores of all models", "selection written and locked by hash", "outer scores of the selected candidate only",
                      "metrics after all three outer score files are complete"]},
        "sensitivity_product_operator": {
            "change": "AND and implication use the product; aggregation max and centroid unchanged", "folds_and_rule_tables": "same stored files",
            "selection": "m and threshold chosen again on the inner folds with product scores",
            "report": ["paired AUC difference", "share of monotonicity violations", "largest drop", "share of patients whose category changes"],
            "main_model": "stays min/max whatever the result"},
        "sensitivity_anfis_start": {
            "when": "after the main scores of all three models are complete",
            "starts": {"number": 20, "file": STARTS, "rule": "a * (1 + u1), c + a * u2, u1 and u2 uniform in [-0.1, 0.1]; b, binary functions and starting constants unchanged",
                       "same_start_in_every_split": True},
            "protocol": ["each start is run on the same 50 outer blocks with the same 5 inner folds (20 x 50 x 6 = 6000 trainings); the final-model block is not included",
                         "the epoch number of a block is the one locked in the main analysis, so that only the start differs",
                         "threshold: Youden on the pooled inner scores of that start; then training on the outer training set and scoring of the outer test fold",
                         "rounding, metrics and stop rules as in the main analysis"],
            "report": {"auc": "mean AUC over 50 blocks for each start and its difference from the main analysis; minimum, median and maximum over the 20 starts; largest difference in one block",
                       "threshold": "difference from the main threshold per block: median and maximum of the absolute value",
                       "classes": "number and share of the 3030 outer predictions whose class changes, with the threshold of the start (primary) and with the main threshold; number of the 303 patients affected at least once",
                       "scores": "absolute difference from the main score: median, 95th percentile, maximum; range over the 20 starts per prediction: median and share above 10 points"},
            "rules": ["all 20 starts are reported", "no start is selected or preferred; the main result always comes from start 0",
                      "a start that fails is not dropped: stop and report", "no acceptance limit; descriptive analysis"]},
        "k19": {"status": "FAIL", "failed_rows": len(k19), "rows": [{"item": r.item, "value": r.value} for r in k19.itertuples()],
                "limit": "maximum deviation below 5e-10 on the 0-100 scale; not changed afterwards",
                "exception": "Stage 5.3 required no FAIL. The user kept ANFIS in the comparison on 2026-12-13 with K19 recorded as failed.",
                "reports": ["reports/stage5_3_report_tr.md", "reports/stage5_3_k19_impact_tr.md"]},
        "anfis_limitations": ["MATLAB constants deviate from the exact least-squares solution (K19, 6 FAIL); numerically consistent with shrinkage towards zero with lambda = 1e-6",
                              "single predictions are unstable where few records determine the rules; synthetic scores reached -1193 and 2117 on the 0-100 scale",
                              "sensitivity to the starting functions: synthetic AUC almost constant while thresholds and classes changed",
                              "staying in the comparison does not mean clinical reliability"],
        "other_frozen_sensitivity_analyses": ["four chest pain categories (216 cells)", "HR% with 220 - age", "no order constraints", "Hungarian data without the duplicated record (n = 292)"],
        "stop_rules": ["hash, fold or rule-table mismatch", "NaN or Inf", "no rule fires", "MATLAB error or singularity warning", "logistic regression not converged or separated",
                       "rounding stop rule", "a fold is never skipped; no setting changes after a result is seen"],
        "open_before_step_5_5": ["separate approval of the user", "MATLAB driver that writes the real-data scores: to be written and tested on synthetic data",
                                 "pipeline/evaluate.py blocks non-synthetic records; lifting this block is the only planned change to a frozen file",
                                 "check M6 (108 rules visible in Fuzzy Logic Designer) is still to be done by eye"]}


def file_hashes():
    paths = sorted({p.relative_to(ROOT).as_posix() for g in FILES for p in ROOT.glob(g)})
    return {p: sha256_file(ROOT / p) for p in paths}


class Report:
    failed = 0

    def __call__(self, name, ok, info=""):
        self.failed += not ok
        print(f" [{'PASS' if ok else 'FAIL'}] {name}{'  (' + str(info) + ')' if info != '' else ''}")


def approved_decisions(check, s):
    m, a, e = s["models"]["mamdani"], s["models"]["anfis"], s["evaluation"]
    print("\n1. Approved decisions (written out here) against the code")
    check("Mamdani 5 inputs, 108 rules, min / min / max / centroid, 101 samples", m["structure"]["rules"] == 108 and m["structure"]["output_samples"] == 101
          and tuple(m["main_method"].values()) == ("min", "min", "max", "centroid") and mamdani.firing_strengths.__defaults__[0] == "min" and mamdani.infer.__defaults__[0] == "min")
    text = (ROOT / "matlab/build_mamdani.m").read_text()
    check("MATLAB builder: same operators, default min", all(t in text for t in ("'AndMethod', op, 'ImplicationMethod', op", "'AggregationMethod', \"max\"",
                                                                                 "'DefuzzificationMethod', \"centroid\"", '= "min"')))
    check("m candidates {0.5, 2}, tie -> 2", m["candidates_m"] == [0.5, 2.0] and m["preferred_m"] == 2.0)
    check("ANFIS epoch candidates {10, 50}, tie -> 10", a["candidates_epochs"] == [10, 50] and a["preferred_epochs"] == 10)
    check("ANFIS training options", a["training"]["options"] == {"EpochNumber": "epochs", "ErrorGoal": "0", "InitialStepSize": "stepSize", "StepSizeDecreaseRate": "0.9",
                                                                 "StepSizeIncreaseRate": "1.1", "OptimizationMethod": "1", "ValidationData": "[]", "default stepSize": "0.01", "default method": "tunefis"},
          "tunefis with method anfis, hybrid, step 0.01, 0.9, 1.1")
    types = {(i["variable"], i["type"]) for i in a["initial_functions"]}
    check("ANFIS input functions: trapmf for the binary inputs, gbellmf for the others",
          types == {("age", "gbellmf"), ("hr_pct", "gbellmf"), ("oldpeak", "gbellmf"), ("cp_asym", "trapmf"), ("exang", "trapmf")})
    check("rounding: 9 decimals, all three models, stop rule 1e-8", e["rounding"]["decimals"] == 9 and e["rounding"]["ambiguous_gap"] == 1e-8 and e["rounding"]["models"] == ["mamdani", "anfis", "logreg"]
          and metrics.to_score.__defaults__[0] == 9 and evaluate.select.__defaults__[0] == 9 and evaluate.evaluate.__defaults__[0] == 9)
    try:
        metrics.to_score("mamdani", [50.0, 50.0 + 6e-9])
        stopped = False
    except metrics.RoundingAlert:
        stopped = True
    check("the rounding stop rule really stops (two test numbers)", stopped)
    check("AUC margin 0.005; lowest threshold among ties", selection.AUC_TIE_MARGIN == 0.005 and selection.youden_threshold([0, 1, 0, 1], [1.0, 2.0, 3.0, 4.0])[0] == 2.0)


def stage4_unchanged(check):
    print("\n2. Stage 4 outputs")
    r = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *STAGE4], cwd=ROOT)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    check("raw data, fold plan, rule tables, FINAL_MF and their code are identical to the commit", r.returncode == 0, head)
    fm = json.loads((ROOT / "data/splits/cleveland_nested_cv_manifest.json").read_text())
    rm = json.loads((ROOT / "data/rules/cleveland_rule_tables_manifest.json").read_text())
    h = {p: sha256_file(ROOT / "data" / p) for p in ("raw/processed.cleveland.data", "splits/cleveland_nested_cv_folds.csv", "splits/cleveland_nested_cv_fingerprints.csv",
                                                     "rules/cleveland_rule_tables.csv", "rules/cleveland_rule_tables_fold_log.csv", "rules/cleveland_rule_tables_summary.csv")}
    check("data, fold plan and fingerprints match the fold manifest", (h["raw/processed.cleveland.data"], h["splits/cleveland_nested_cv_folds.csv"], h["splits/cleveland_nested_cv_fingerprints.csv"])
          == (fm["data_sha256"], fm["plan_csv_sha256"], fm["fingerprints_csv_sha256"]) and fm["data_sha256"] == CLEVELAND_SHA256)
    check("rule tables, log and summary match the rule manifest, and the manifest names the same fold plan",
          (h["rules/cleveland_rule_tables.csv"], h["rules/cleveland_rule_tables_fold_log.csv"], h["rules/cleveland_rule_tables_summary.csv"], rm["fold_plan_csv_sha256"])
          == (rm["rules_csv_sha256"], rm["fold_log_csv_sha256"], rm["summary_csv_sha256"], fm["plan_csv_sha256"]))
    plan_df = pd.read_csv(ROOT / "data/splits/cleveland_nested_cv_folds.csv")
    plan = folds.FoldPlan(plan_df)
    keys = {s.key for s in plan.splits()}
    check("306 splits; fingerprints recomputed", len(keys) == 306 and folds.sha256_bytes(folds.fingerprints_csv_bytes(plan)) == fm["fingerprints_csv_sha256"])
    check("records are stored in ascending line order in every block", all(g["line"].is_monotonic_increasing for _, g in plan_df.groupby(["repeat", "outer_fold"])))
    t = pd.read_csv(ROOT / "data/rules/cleveland_rule_tables.csv", usecols=["repeat", "outer_fold", "inner_fold", "m", "rule", "out_mf"])
    size = t.groupby(["repeat", "outer_fold", "inner_fold", "m"]).agg(n=("rule", "size"), u=("rule", "nunique"))
    check("612 tables of 108 rules, one per split and m", len(size) == 612 and (size.n == 108).all() and (size.u == 108).all() and set(size.index) == {k + (v,) for k in keys for v in (0.5, 2.0)}, f"{len(t)} rows")
    f = pd.read_csv(ROOT / "matlab/fixtures/mf_parameters.csv")
    got = [[(r.type, [x for x in (r.p1, r.p2, r.p3, r.p4) if np.isfinite(x)]) for r in f[f.variable == v].itertuples()] for v, _ in FINAL_MF.sets]
    check("membership functions read by MATLAB equal FINAL_MF", got == [[(s, [float(x) for x in p]) for s, p in mfs] for _, mfs in FINAL_MF.sets])


def stage5_records(check):
    print("\n3. Stage 5.3 record and start-sensitivity file")
    c = pd.read_csv(ROOT / "matlab/results/checks.csv", dtype=str, keep_default_na=False)
    n = c.status.value_counts().to_dict()
    check("checks.csv: 85 PASS, 6 FAIL, 30 INFO, 1 MANUAL, as reported", n == {"PASS": 85, "INFO": 30, "FAIL": 6, "MANUAL": 1}, n)
    check("all 6 FAIL rows belong to K19 and stay on record", set(c[c.status == "FAIL"].id) == {"K19"})
    check("K6 passed in all trainings (trapmf kept, no fallback)", len(c[c.id == "K6"]) == 12 and (c[c.id == "K6"].status == "PASS").all())
    s = pd.read_csv(ROOT / STARTS)
    base = s[s.start == 0].reset_index(drop=True)
    init = {(i["variable"], i["mf"]): i["parameters"] for i in anfis_initial()}
    check("start 0 equals the starting functions of the main analysis", all([r.a, r.b, r.c] == init[r.variable, r.mf] for r in base.itertuples()))
    d = s[s.start > 0].merge(base, on=["variable", "mf"], suffixes=("", "0"))
    check("20 different starts of 6 functions; a within 10%, c within 10% of a, b unchanged", sorted(s.start.unique()) == list(range(21)) and len(s) == 126 and not s.duplicated(["start", "variable", "mf"]).any()
          and ((d.a / d.a0 - 1).abs() <= .1 + 1e-12).all() and (((d.c - d.c0) / d.a0).abs() <= .1 + 1e-12).all() and (d.b == d.b0).all() and d.a.nunique() == 120)


def still_blocked(check):
    print("\n4. No real-data evaluation so far")
    try:
        evaluate.Records(np.array([[50., 0., 80., 1., 0.]]), np.array([0]), np.array([1]), "cleveland")
        blocked = False
    except evaluate.RealDataBlocked:
        blocked = True
    check("pipeline/evaluate.py still refuses non-synthetic records (one invented record)", blocked)
    check("no score or selection file of a real-data run exists", not [p for p in (ROOT / "data").rglob("*") if re.search("score|selection|prediction", p.name)])


def main():
    check = Report()
    now = settings()
    approved_decisions(check, now)
    stage4_unchanged(check)
    stage5_records(check)
    still_blocked(check)
    print("\n5. Frozen file")
    if check.failed:
        print(f"\n{check.failed} CHECK(S) FAILED; nothing written")
        return 1
    path = ROOT / OUT
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((json.dumps(now | {"files_sha256": file_hashes()}, indent=1, ensure_ascii=True) + "\n").encode("ascii"))
        print(f" {OUT}: written")
    frozen = json.loads(path.read_bytes())
    want, have = frozen.pop("files_sha256"), file_hashes()
    check("settings in the code equal the frozen settings", frozen == json.loads(json.dumps(now)))
    changed = sorted(p for p in want if have.get(p) != want[p])
    check(f"{len(want)} frozen files unchanged", not changed, ", ".join(changed))
    new = sorted(set(have) - set(want))
    print(f" files added after the freeze: {', '.join(new) if new else 'none'}")
    print(f" SHA-256 of {OUT}: {sha256_file(path)}")
    print(f"\n{'ALL CHECKS PASSED' if not check.failed else str(check.failed) + ' CHECK(S) FAILED'}")
    return int(check.failed > 0)


if __name__ == "__main__":
    sys.exit(main())
