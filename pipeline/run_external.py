"""External test: the final models are applied once to the Hungarian records (rules fixed in Stage 3, before this code).

1. Records: processed.hungarian.data; a record with a missing model input is left out of all three models. The inputs are
   read without the outcome column. cp is reduced to asymptomatic yes/no and HR% uses the same formula (208 - 0.7 age).
   Nothing is clipped; the number of values outside the model ranges is reported.
2. Case mix: the input distributions of both data sets are compared before any performance is computed.
3. Scores of the three final models (results/final_models/, unchanged) are written and hashed. A model that gives no valid
   score for a record stops the run. Only then is the outcome column read.
4. AUC (main measure) with DeLong intervals and DeLong's test for the three pairs; accuracy, sensitivity, specificity,
   precision and F1 at the locked thresholds; the same without the second of two records with 13 equal features; share of
   records whose strongest rule has low support in the Cleveland data (S < 3; all rules tied for the highest firing
   strength are examined); share of raw ANFIS predictions outside [0, 1].

Nothing is tuned, selected or repeated with other settings. This is a test of transportability, not a clinical validation.

  python -I pipeline/run_external.py --approved YYYY-MM-DD      results in results/external_hungarian/
"""
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import run_final_models as FM  # noqa: E402
from pipeline.data import COLS, derive_inputs, load_cleveland, out_of_range_counts, sha256_bytes, sha256_file, validation_reasons  # noqa: E402
from pipeline.delong import paired, single  # noqa: E402
from pipeline.evaluate import MODELS  # noqa: E402
from pipeline.mamdani import firing_strengths, infer, support_summary  # noqa: E402
from pipeline.metrics import auc, confusion, threshold_metrics, to_score  # noqa: E402
from pipeline.run_inner import AGREEMENT, INPUTS, anfis_from_parameters, require, verify_frozen  # noqa: E402
from pipeline.run_outer import json_bytes, table_bytes  # noqa: E402

OUT = ROOT / "results/external_hungarian"
FILE = ROOT / "data/raw/processed.hungarian.data"
FILE_SHA256 = "d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796"
NEEDED = ["age", "cp", "thalach", "oldpeak", "exang"]
PAIRS = (("mamdani", "anfis"), ("mamdani", "logreg"), ("anfis", "logreg"))
MODEL_FILES = ("mamdani_rules.csv", "anfis_parameters.csv", "logreg_coefficients.csv", "thresholds.json")


def read_features(data):
    """All columns except the outcome, with the line numbers of the file."""
    raw = pd.read_csv(io.BytesIO(data), header=None, names=COLS, na_values=["?", "-9", "-9.0"], usecols=COLS[:-1])
    raw.insert(0, "line", np.arange(1, len(raw) + 1))
    return raw


def read_outcome(data):
    num = pd.read_csv(io.BytesIO(data), header=None, names=COLS, na_values=["?", "-9", "-9.0"], usecols=["num"])["num"].to_numpy(float)
    require(np.isfinite(num).all() and (num >= 0).all(), "the outcome has missing or negative values")
    return (num > 0).astype(int)


def duplicates(raw):
    """Lines whose 13 features equal those of an earlier line."""
    return raw.loc[raw.duplicated(COLS[:-1], keep="first"), "line"].tolist()


def case_mix(name, raw, X):
    cp, rows = raw["cp"].to_numpy(float), []
    for v, x in (("age", X[:, 0]), ("thalach", raw["thalach"].to_numpy(float)), ("hr_pct", X[:, 2]), ("oldpeak", X[:, 3])):
        q = np.percentile(x, [0, 25, 50, 75, 100])
        rows.append({"data": name, "variable": v, "n": len(x), "mean": x.mean(), "sd": x.std(ddof=1), **dict(zip(("min", "p25", "median", "p75", "max"), q)), "share": np.nan})
    for v, x in (*((f"cp = {c}", cp == c) for c in (1, 2, 3, 4)), ("exang = 1", X[:, 4] == 1), ("oldpeak = 0", X[:, 3] == 0), ("hr_pct < 70", X[:, 2] < 70), ("hr_pct < 85", X[:, 2] < 85)):
        rows.append({"data": name, "variable": v, "n": len(x), **dict.fromkeys(("mean", "sd", "min", "p25", "median", "p75", "max"), np.nan), "share": float(np.mean(x))})
    return pd.DataFrame(rows)


def call_matlab(inputs, rules, anfis, out):
    return FM.matlab(f"score_final_models({', '.join(FM.quoted(inputs, rules, anfis, out))})")


def final_scores(X, lines, models, log):
    """Scores of the three final models. MATLAB gives Mamdani and ANFIS and must agree with Python within 1e-6."""
    tmp = Path(tempfile.mkdtemp(prefix="external_"))
    try:
        (tmp / "x.csv").write_bytes(table_bytes(pd.DataFrame(X, columns=list(INPUTS)).assign(line=lines)[["line", *INPUTS]]))
        code, text = call_matlab(tmp / "x.csv", models / "mamdani_rules.csv", models / "anfis_parameters.csv", tmp)
        info = FM.finished(code, text, tmp, ("scores.csv",))
        s = pd.read_csv(tmp / "scores.csv")
    finally:
        shutil.rmtree(tmp)
    log(text.strip().splitlines()[-1])
    require(info["records"] == str(len(X)) and s["model"].tolist() == ["mamdani"] * len(X) + ["anfis"] * len(X) and np.array_equal(s["line"], np.r_[lines, lines]) and np.isfinite(s["score"]).all(), "MATLAB scores are not complete")
    raw = {m: s.loc[s["model"] == m, "score"].to_numpy() for m in ("mamdani", "anfis")}
    p, b = (pd.read_csv(models / f).to_numpy(float)[0] for f in ("anfis_parameters.csv", "logreg_coefficients.csv"))
    labels = pd.read_csv(models / "mamdani_rules.csv")["out_mf"].to_numpy() - 1
    gaps = {"mamdani": float(np.abs(infer(firing_strengths(X), labels) - raw["mamdani"]).max()), "anfis": float(100 * np.abs(anfis_from_parameters(X, p[1:19], p[19:]) - raw["anfis"]).max())}
    require(max(gaps.values()) <= AGREEMENT, f"MATLAB and Python scores differ: {gaps}")
    log(f"MATLAB against Python, largest score difference (0-100): Mamdani {gaps['mamdani']:.1e}, ANFIS {gaps['anfis']:.1e} (limit {AGREEMENT:g})")
    raw["logreg"] = 1 / (1 + np.exp(-(b[0] + X @ b[1:6])))
    return raw, {m: to_score(m, raw[m]) for m in MODELS}, info, gaps


def performance(y, scores, thresholds):
    rows, tests = [], []
    for m in MODELS:
        cm = confusion(y, scores[m] >= thresholds[m]["threshold"])
        a = single(y, scores[m])
        require(abs(a["auc"] - auc(y, scores[m])) < 1e-12, "two ways to compute the AUC differ")
        rows.append({"model": m, "n": len(y), "diseased": int(y.sum()), "auc": a["auc"], "auc_se": a["se"], "auc_ci_low": a["ci_low"], "auc_ci_high": a["ci_high"], "threshold": thresholds[m]["threshold"], **threshold_metrics(cm), **cm, "distinct_scores": len(np.unique(scores[m]))})
    for a, b in PAIRS:
        tests.append({"first": a, "second": b, "n": len(y), **paired(y, scores[a], scores[b])})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def support(X, rules):
    s = support_summary(firing_strengths(X), rules["S"].to_numpy())
    return s, {"records": len(X), "low_support": int(s["low_support"].sum()), "share_low_support": float(s["low_support"].mean()), "with_an_empty_rule": int(s["empty"].sum()), "low_support_not_empty": int((s["low_support"] & ~s["empty"]).sum()), "more_than_one_strongest_rule": int((s["n_tied"] > 1).sum())}


def execute(data, cleveland, models, models_manifest_sha256, source, out, log):
    """data: bytes of the external file. cleveland: raw table and inputs of the development records."""
    folder, models = FM.Folder(out, log), Path(models)
    log(f"frozen settings and {verify_frozen()} frozen files unchanged before the run")
    require(sha256_file(models / "manifest.json") == models_manifest_sha256, "the manifest of the final models changed")
    stored = json.loads((models / "manifest.json").read_bytes())["files_sha256"]
    require(all(sha256_file(models / f) == h for f, h in stored.items()) and set(MODEL_FILES) <= set(stored), "a file of the final models changed")
    log(f"final models unchanged: manifest SHA-256 {models_manifest_sha256}")

    log("1. records, read without the outcome")
    raw = read_features(data)
    missing = raw[NEEDED].isna().any(axis=1)
    kept = raw[~missing]
    X, lines = derive_inputs(kept), kept["line"].to_numpy()
    bad = {int(v): r for v, r in zip(lines, validation_reasons(X)) if r}
    require(not bad, f"records rejected by input validation: {bad}")
    again = [v for v in duplicates(raw) if v in set(lines.tolist())]
    records = {"file_records": len(raw), "lines_with_missing_input": raw.loc[missing, "line"].tolist(), "records": len(X), "lines_equal_to_an_earlier_line": again, "outside_model_range": out_of_range_counts(X), "clipped": 0}
    log(f"{records}")

    log("2. case mix, before any performance")
    folder.save("case_mix.csv", table_bytes(pd.concat([case_mix("cleveland", cleveland["raw"], cleveland["X"]), case_mix("hungarian", kept, X)])))

    log("3. scores of the final models, once; the outcome has not been read yet")
    thresholds = json.loads((models / "thresholds.json").read_bytes())
    unrounded, scores, info, gaps = final_scores(X, lines, models, log)
    rules = pd.read_csv(models / "mamdani_rules.csv")
    s, summary = support(X, rules)
    table = pd.DataFrame({"line": lines, **{f"score_{m}": scores[m] for m in MODELS}, **{f"positive_{m}": (scores[m] >= thresholds[m]["threshold"]).astype(int) for m in MODELS}, "strongest_rules": s["n_tied"], "low_support": s["low_support"].astype(int), "empty_rule": s["empty"].astype(int)})
    folder.save("scores.csv", table_bytes(table))

    log("4. outcome and performance")
    y = read_outcome(data)
    require(len(y) == len(raw), "outcome and features have another number of records")
    y = y[~missing.to_numpy()]
    folder.save("outcome.csv", table_bytes(pd.DataFrame({"line": lines, "y": y})))
    parts = {"main": np.ones(len(y), bool), "without_duplicate": ~np.isin(lines, again)}
    metrics, tests = [], []
    for name, keep in parts.items():
        a, b = performance(y[keep], {m: scores[m][keep] for m in MODELS}, thresholds)
        metrics.append(a.assign(analysis=name)[["analysis", *a.columns]])
        tests.append(b.assign(analysis=name)[["analysis", *b.columns]])
    metrics, tests = pd.concat(metrics), pd.concat(tests)
    folder.save("metrics.csv", table_bytes(metrics))
    folder.save("delong.csv", table_bytes(tests))
    outside = (unrounded["anfis"] < 0) | (unrounded["anfis"] > 1)
    folder.save("summary.json", json_bytes({"records": records, "rule_support": summary, "rules_supported_empty": [int((rules["S"] >= 3).sum()), int((rules["S"] == 0).sum())],
                                            "anfis_outside_0_1": {"records": int(outside.sum()), "share": float(outside.mean()), "min": float(unrounded["anfis"].min()), "max": float(unrounded["anfis"].max())},
                                            "disease": {"cleveland": [int(cleveland["y"].sum()), len(cleveland["y"])], "hungarian": [int(y.sum()), len(y)]},
                                            "outcome_of_equal_records": {str(v): int(y[lines == v][0]) for v in again}}))
    for r in metrics.itertuples():
        log(f"{r.analysis}, {r.model}: AUC {r.auc:.4f} ({r.auc_ci_low:.4f} to {r.auc_ci_high:.4f}), sensitivity {r.sensitivity:.4f}, specificity {r.specificity:.4f}, accuracy {r.accuracy:.4f}, n {r.n}")
    for r in tests.itertuples():
        log(f"{r.analysis}, {r.first} - {r.second}: difference {r.difference:+.4f} ({r.ci_low:+.4f} to {r.ci_high:+.4f}), p {r.p:.4f}")
    require(sha256_file(models / "manifest.json") == models_manifest_sha256 and all(sha256_file(models / f) == h for f, h in stored.items()), "the final models changed during the run")
    log(f"frozen settings and {verify_frozen()} frozen files and the final models unchanged after the run; every record scored once per model, none skipped")
    folder.finish({"step": "external test on the Hungarian records", "source": source, "file_sha256": sha256_bytes(data), "final_models_manifest_sha256": models_manifest_sha256, "matlab": info, "agreement": {**gaps, "limit": AGREEMENT}, "tuning": "none"})
    return metrics, tests


def main():
    def analysis(out, log):
        require(sha256_file(FILE) == FILE_SHA256, "the Hungarian file changed")
        require((FM.OUT / "manifest.json").exists() and not (FM.OUT / "FAILED.txt").exists(), "the final models do not exist")
        execute(FILE.read_bytes(), load_cleveland(ROOT / "data/raw"), FM.OUT, sha256_file(FM.OUT / "manifest.json"), "hungarian", out, log)

    return FM.run_once(OUT, analysis, "External test on the Hungarian records")


if __name__ == "__main__":
    sys.exit(main())
