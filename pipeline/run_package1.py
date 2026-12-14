"""Stage 5.7, package 1 (reports/stage5_7_protocol_tr.md, version 1.1).

A: diagnostics of the 50 outer blocks from the stored rule tables and the stored results of steps 5.5 and 5.6.
B: monotonicity of the main Mamdani model (AND, implication min) on an artificial grid of 135,864 points, for the table
   of the final-model block (main result) and for the selected tables of the 50 outer blocks (spread). The scores come
   from MATLAB (matlab/score_grid.m) and must agree with pipeline/mamdani.py within 1e-6. The raw MATLAB scores of each
   table are kept (B_grid_scores/, about 55 MB for 51 tables); B_tables.csv holds their hash, the hash of the rule
   table and the measures side by side.

  python -I pipeline/run_package1.py --approved YYYY-MM-DD      real tables, results in results/stage5_7/package1/

No fold is scored, no model is trained and no p value is computed. The date of the user's approval is required for the
real tables. Files are written only after A and B are complete; an existing output folder is refused.
validation/stage5_7_package1_synthetic.py runs the same code on synthetic tables.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import evaluate as E  # noqa: E402
from pipeline.data import INPUTS, out_of_range_counts, sha256_bytes, sha256_file, validation_reasons  # noqa: E402
from pipeline.logreg import SCORE_EQ_TOL  # noqa: E402
from pipeline.mamdani import firing_strengths, infer, monotonicity  # noqa: E402
from pipeline.metrics import to_score  # noqa: E402
from pipeline.rules import CELLS, SUPPORT_MIN  # noqa: E402
from pipeline.run_inner import AGREEMENT, FREEZE, MATLAB, RULES, require, verify_frozen  # noqa: E402
from pipeline.run_outer import INNER, LOCK_SHA256, json_bytes, table_bytes, verify_inner  # noqa: E402

PROTOCOL = ROOT / "reports/stage5_7_protocol_tr.md"
PROTOCOL_SHA256 = "39bc113c3fddc8dbf4e6cfde9f9b82399cadf3b7aa5d441630a7ec971550e3d1"
OUTER = ROOT / "results/stage5_6"
OUTER_MANIFEST_SHA256 = "71626c174d3c1753689ab8c1b59720e94cc66992901432891f410b2d2072cdd5"
OUT = ROOT / "results/stage5_7/package1"
AXES = {"age": np.linspace(25, 80, 34), "cp_asym": np.array([0.0, 1.0]), "hr_pct": np.linspace(40, 130, 37),
        "oldpeak": np.linspace(0, 6.5, 27), "exang": np.array([0.0, 1.0])}
GRID_POINTS, GRID_PAIRS = 135_864, 462_824
MF_COLUMNS = ["age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf"]
SCORE_FORMAT = "B_grid_scores/*.bin: raw MATLAB scores of one rule table, float64 little endian, 135,864 values; grid points of B_grid_axes.csv, age slowest, then cp_asym, hr_pct, oldpeak, exang"
STATISTICS = ("min", "median", "max", "mean", "sd")


def verify_outer(folder=OUTER, manifest_sha256=OUTER_MANIFEST_SHA256):
    require(sha256_file(folder / "manifest.json") == manifest_sha256, "the manifest of step 5.6 changed")
    files = json.loads((folder / "manifest.json").read_bytes())["files_sha256"]
    changed = [f for f, h in files.items() if sha256_file(folder / f) != h]
    require(not changed, f"files of step 5.6 changed: {changed}")
    return len(files) + 1


def linked(folder, rules, lock):
    """Step 5.6 must have used the same rule tables and the same lock file."""
    man = json.loads((folder / "manifest.json").read_bytes())
    return man["rules_sha256"] == sha256_file(rules) and man["lock_sha256"] == sha256_file(lock)


def selected_tables(path, selection):
    """Rule table of the selected m, made from the complete training set of each block (inner_fold 0)."""
    t = pd.read_csv(path)
    t = t[t["inner_fold"] == 0]
    groups = dict(list(t.groupby(["repeat", "outer_fold", "m"])))
    out = {}
    for block in sorted(selection):
        m = float(selection[block]["mamdani"]["candidate"])
        g = groups.get((*block, m))
        require(g is not None and len(g) == len(CELLS), f"block {block}: rule table for m = {m:g} is missing or not complete")
        g = g.sort_values("rule").reset_index(drop=True)
        require(np.array_equal(g["rule"], np.arange(1, len(CELLS) + 1)) and np.array_equal(g[MF_COLUMNS], np.array(CELLS) + 1), f"block {block}: another rule order")
        out[block] = g
    require(E.FINAL_BLOCK in out and len(out) == 51, f"{len(out)} blocks instead of 50 outer blocks and the final-model block")
    return out


def describe(v):
    v = np.asarray(v, float)
    require(np.isfinite(v).all(), "a diagnostic value is missing")
    return dict(zip(STATISTICS, (v.min(), np.median(v), v.max(), v.mean(), v.std(ddof=1))))


def fold_diagnostics(tables, selection, outer):
    """Analysis A. outer: folder of step 5.6. The final-model block is not included."""
    blocks = [b for b in sorted(selection) if b != E.FINAL_BLOCK]
    folds = pd.read_csv(outer / "metrics_folds.csv").set_index(["model", "repeat", "outer_fold"]).sort_index()
    scores = {m: pd.read_csv(outer / f"{m}_outer.csv", dtype={"candidate": str}) for m in ("mamdani", "anfis")}
    groups = {m: dict(list(s.groupby(["repeat", "outer_fold"]))) for m, s in scores.items()}
    require(all(sorted(g) == blocks for g in groups.values()) and len(folds) == 3 * len(blocks), "outer scores and lock file name different blocks")

    rows = []
    for b in blocks:
        g, n = tables[b], np.bincount(tables[b]["out_mf"], minlength=4)
        distinct = len(np.unique(to_score("mamdani", groups["mamdani"][b]["score"])))
        require(distinct == folds.loc[("mamdani", *b), "distinct_scores"], f"block {b}: number of distinct scores differs from step 5.6")
        rows.append((*b, selection[b]["mamdani"]["candidate"], *n[1:], int((g["S"] == 0).sum()), int(((g["S"] > 0) & (g["S"] < SUPPORT_MIN)).sum()),
                     int((g["S"] >= SUPPORT_MIN).sum()), int(g["near_threshold"].sum()), len(groups["mamdani"][b]), distinct))
    mamdani = pd.DataFrame(rows, columns=["repeat", "outer_fold", "m", "rules_low", "rules_medium", "rules_high", "rules_empty", "rules_low_support",
                                          "rules_supported", "cells_near_threshold", "n_test", "distinct_scores"])

    d = pd.read_csv(outer / "anfis_outer_diagnostics.csv").set_index(["repeat", "outer_fold"])
    require(list(d.index) == blocks, "ANFIS diagnostics: other blocks")
    rows = []
    for b in blocks:
        s = to_score("anfis", groups["anfis"][b]["score"])
        outside = int(((s < 0) | (s > 100)).sum())
        require(outside == d.loc[b, "scores_outside_0_100"] == folds.loc[("anfis", *b), "outside_0_100"], f"block {b}: scores outside 0-100 differ from step 5.6")
        require(str(int(d.loc[b, "epochs"])) == selection[b]["anfis"]["candidate"], f"block {b}: epochs differ from the lock file")
        rows.append((*b, int(d.loc[b, "epochs"]), len(s), outside, outside / len(s), int(d.loc[b, "warnings"]), int(d.loc[b, "nonfinite_scores"]), d.loc[b, "max_abs_constant"]))
    anfis = pd.DataFrame(rows, columns=["repeat", "outer_fold", "epochs", "n_test", "scores_outside_0_100", "share_outside_0_100", "warnings", "nonfinite_scores", "max_abs_constant"])

    logreg = pd.read_csv(outer / "logreg_outer_models.csv").drop(columns="inner_fold")
    require(list(logreg[["repeat", "outer_fold"]].itertuples(index=False, name=None)) == blocks, "logistic regression: other blocks")
    require((logreg["score_equation_residual"] <= SCORE_EQ_TOL).all(), "logistic regression: a fit did not converge")
    coefficients = pd.DataFrame([{"input": c, "folds_positive": int((logreg[c] > 0).sum()), "folds_negative": int((logreg[c] < 0).sum()), "folds_zero": int((logreg[c] == 0).sum()),
                                  **describe(logreg[c])} for c in INPUTS])

    summary = [{"model": m, "quantity": q, "folds": len(f), **describe(f[q])} for m, f, qs in (
        ("mamdani", mamdani, ("rules_low", "rules_medium", "rules_high", "rules_empty", "rules_low_support", "rules_supported", "cells_near_threshold", "distinct_scores")),
        ("anfis", anfis, ("scores_outside_0_100", "share_outside_0_100", "max_abs_constant"))) for q in qs]
    X = pd.read_csv(outer / "inputs.csv")[list(INPUTS)].to_numpy(float)
    common = {"records": len(X), "records_rejected": sum(bool(r) for r in validation_reasons(X)), "values_outside_model_ranges": out_of_range_counts(X),
              "folds_with_undefined_precision": {m: int(folds.loc[m, "precision"].isna().sum()) for m in E.MODELS},
              "selected": {"mamdani_m": mamdani["m"].value_counts().sort_index().to_dict(), "anfis_epochs": {str(k): int(v) for k, v in anfis["epochs"].value_counts().sort_index().items()}},
              "anfis": {"trainings": len(anfis), "warnings": int(anfis["warnings"].sum()), "nonfinite_scores": int(anfis["nonfinite_scores"].sum()),
                        "binary_functions": "unchanged in all trainings: matlab/score_outer.m stops otherwise"},
              "logreg": {"fits": len(logreg), "largest_score_equation_residual": float(logreg["score_equation_residual"].max()), "separated": "none: pipeline/logreg.py stops otherwise"}}
    return {"A_mamdani_folds.csv": table_bytes(mamdani), "A_anfis_folds.csv": table_bytes(anfis), "A_logreg_folds.csv": table_bytes(logreg),
            "A_logreg_coefficients.csv": table_bytes(coefficients), "A_summary.csv": table_bytes(pd.DataFrame(summary)), "A_common.json": json_bytes(common)}


def grid():
    G = np.stack(np.meshgrid(*AXES.values(), indexing="ij"), -1).reshape(-1, len(AXES))
    require(tuple(AXES) == INPUTS and len(G) == GRID_POINTS, "the grid differs from the protocol")
    return G, tuple(len(v) for v in AXES.values())


def axes_bytes():
    return table_bytes(pd.DataFrame([(v, i, x) for v, a in AXES.items() for i, x in enumerate(a, 1)], columns=["variable", "point", "value"]))


def rule_bytes(g):
    """The rule table as MATLAB receives it (rule, antecedents, output set), without the running table number."""
    return table_bytes(g[["rule", *MF_COLUMNS, "out_mf"]])


def call_matlab(axes, tables, op, out, cwd=ROOT / "matlab", timeout=7200):
    q = ", ".join("'" + str(p).replace("'", "''") + "'" for p in (axes, tables, op, out))
    r = subprocess.run([MATLAB, "-batch", f"addpath('{ROOT / 'matlab'}'); score_grid({q});"], cwd=cwd,
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return r.returncode, r.stdout


def matlab_scores(tables, op, log):
    """Scores of all tables on the grid: array (tables, grid points), and the MATLAB version record."""
    tmp = Path(tempfile.mkdtemp(prefix="grid_"))
    try:
        (tmp / "axes.csv").write_bytes(axes_bytes())
        (tmp / "tables.csv").write_bytes(table_bytes(pd.concat([g[["rule", *MF_COLUMNS, "out_mf"]].assign(table=i) for i, g in enumerate(tables.values(), 1)], ignore_index=True)))
        code, text = call_matlab(tmp / "axes.csv", tmp / "tables.csv", op, tmp)
        error = (tmp / "matlab_error.txt").read_text() if (tmp / "matlab_error.txt").exists() else ""
        require(code == 0 and not error and (tmp / "scores.bin").exists() and (tmp / "matlab_info.csv").exists(), f"MATLAB stopped (exit {code})\n{error or text[-3000:]}")
        require("warning" not in text.lower(), f"MATLAB printed a warning\n{text[-3000:]}")
        info = dict(line.split(",", 1) for line in (tmp / "matlab_info.csv").read_text().splitlines()[1:])
        S = np.fromfile(tmp / "scores.bin", "<f8")
    finally:
        shutil.rmtree(tmp)
    log(text.strip().splitlines()[-1])
    frozen = json.loads(FREEZE.read_bytes())["environment"]
    require(info["matlab"] == frozen["matlab"] and info["fuzzy_logic_toolbox"] == frozen["fuzzy_logic_toolbox"], f"MATLAB version differs from the frozen one: {info}")
    require(info["complete"] == "yes" and info["warnings"] == "0" and info["operator"] == op and S.size == len(tables) * GRID_POINTS, "MATLAB scores are not complete or use another operator")
    S = S.reshape(len(tables), GRID_POINTS)
    require(np.isfinite(S).all() and S.min() >= 0 and S.max() <= 100, "invalid Mamdani score")
    return S, info


def grid_monotonicity(tables, log, op="min"):
    """Analysis B. Measures of pipeline/mamdani.py: violation = change of more than 1e-9 against the risk direction between neighbouring grid points."""
    G, shape = grid()
    W = firing_strengths(G, op)
    S, info = matlab_scores(tables, op, log)
    rows, raw = [], {}
    for s, (b, g) in zip(S, tables.items()):
        gap = float(np.abs(s - infer(W, g["out_mf"].to_numpy() - 1, op)).max())
        require(gap <= AGREEMENT, f"block {b}: MATLAB and Python scores differ by {gap:.2e}")
        r = monotonicity(s, shape)
        require(r["pairs"] == GRID_PAIRS, "number of neighbouring pairs differs from the protocol")
        name = f"B_grid_scores/{op}_{b[0]:02d}_{b[1]:02d}.bin"
        raw[name] = s.astype("<f8").tobytes()
        rows.append({"role": "final model" if b == E.FINAL_BLOCK else "outer block", "repeat": b[0], "outer_fold": b[1], "m": f"{g['m'].iloc[0]:g}", "operator": op,
                     **r, "matlab_python_difference": gap, "rule_table_sha256": sha256_bytes(rule_bytes(g)),
                     "scores_file": name, "scores_bytes": len(raw[name]), "scores_sha256": sha256_bytes(raw[name])})
    t = pd.DataFrame(rows)
    f = t[t["role"] == "outer block"]
    log(f"B: {len(t)} tables; MATLAB against Python, largest score difference {t['matlab_python_difference'].max():.1e} (limit {AGREEMENT:g})")
    summary = pd.DataFrame([{"tables": len(f), "tables_with_violation": int((f["violating_pairs"] > 0).sum()), "measure": q, **describe(f[q])} for q in ("share", "max_step", "max_drop")])
    return {"B_tables.csv": table_bytes(t), "B_summary_outer_blocks.csv": table_bytes(summary), "B_grid_axes.csv": axes_bytes(), **raw}, info


def save(files, out, log):
    """Writes all files into a new folder and reads them back."""
    out.mkdir(parents=True)
    (out / "B_grid_scores").mkdir()
    for f, x in files.items():
        state = E.write_once(out / f, x)
        if not f.endswith(".bin"):
            log(f"{f}: {state}")
    require(all(sha256_file(out / f) == sha256_bytes(x) for f, x in files.items()), "a written file differs from the computed content")
    raw = [x for f, x in files.items() if f.endswith(".bin")]
    log(f"B_grid_scores: raw scores of {len(raw)} tables written and read back, {sum(map(len, raw)):,} bytes")


def execute(source, rules, lock, lock_sha256, outer, outer_manifest_sha256, out, log):
    out = Path(out)
    require(not out.exists(), f"{out.name} exists: results are written only once")
    log(f"frozen settings and {verify_frozen()} frozen files unchanged before the run")
    log(f"{verify_outer(outer, outer_manifest_sha256)} files of the outer test unchanged")
    selection = E.read_selection(lock, lock_sha256)
    require(linked(outer, rules, lock), "the outer test used other rule tables or another lock file")
    tables = selected_tables(rules, selection)
    files = fold_diagnostics(tables, selection, outer)
    log("A: diagnostics of 50 outer blocks complete")
    b, info = grid_monotonicity(tables, log)
    files |= b
    verify_outer(outer, outer_manifest_sha256)
    require(linked(outer, rules, lock), "an input file changed during the run")
    log(f"frozen settings and {verify_frozen()} frozen files unchanged after the run")
    files["manifest.json"] = json_bytes({"step": "5.7 package 1 (A, B)", "source": source, "protocol_sha256": PROTOCOL_SHA256, "inputs_sha256": {"rules": sha256_file(rules), "lock": lock_sha256, "outer_manifest": outer_manifest_sha256}, "matlab": info, "grid_scores": SCORE_FORMAT,
                                         "p_values": "not computed", "folds_scored": 0, "files_sha256": {f: sha256_bytes(x) for f, x in files.items()}})
    save(files, out, log)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--approved", help="date on which the user approved the run on the real tables (YYYY-MM-DD)")
    date = a.parse_args().approved
    if not date or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        print("real rule tables are blocked: give the date of the user's approval with --approved YYYY-MM-DD")
        return 2
    if OUT.exists():
        print("results/stage5_7/package1 exists: results are written only once")
        return 1
    lines = []

    def log(text):
        lines.append(text)
        print(text, flush=True)

    try:
        log(f"run on the real rule tables approved by the user on {date}")
        require(sha256_file(PROTOCOL) == PROTOCOL_SHA256, "the protocol differs from the approved version 1.1")
        log(f"{verify_inner()} files of step 5.5 unchanged")
        execute("cleveland", RULES, INNER / "selection_locked.json", LOCK_SHA256, OUTER, OUTER_MANIFEST_SHA256, OUT, log)
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "FAILED.txt").write_text("\n".join(lines) + "\n\n" + traceback.format_exc())
        raise
    log("no error")
    return 0


if __name__ == "__main__":
    sys.exit(main())
