"""Stage 5.7, package 2 (reports/stage5_7_protocol_tr.md, version 1.1): analysis C, product instead of min.

AND and implication use the product; aggregation (max), centroid, folds and stored rule tables are those of the main
analysis. Order: monotonicity on the artificial grid for the 51 tables of package 1, inner scores, selection of m and
threshold (written and hashed), outer test folds once, then the four measures of the protocol: AUC difference, share of
monotonicity violations, largest drop, category changes. No other performance metric and no p value is computed.

  python -I pipeline/run_package2.py --approved YYYY-MM-DD      real data, results in results/stage5_7/package2/

The date of the user's approval is required. An existing output folder is refused: the outer folds are scored once.
The main model stays min/max whatever the result. validation/stage5_7_package2_synthetic.py runs the same code on
synthetic records.
"""
import argparse
import io
import json
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import evaluate as E  # noqa: E402
from pipeline import run_package1 as P1  # noqa: E402
from pipeline import variants as V  # noqa: E402
from pipeline.data import load_cleveland, sha256_bytes, sha256_file  # noqa: E402
from pipeline.mamdani import category  # noqa: E402
from pipeline.metrics import to_score  # noqa: E402
from pipeline.run_inner import AGREEMENT, FOLDS, RULES, inputs_bytes, require, rule_labels, verify_frozen  # noqa: E402
from pipeline.run_outer import INNER, LOCK_SHA256, json_bytes, table_bytes, verify_inner  # noqa: E402

OUT = ROOT / "results/stage5_7/package2"
PACKAGE1_MANIFEST_SHA256 = "85fd13f9298365859617433d69eaed6544bc4bea873b8b2d05aae79cbd14b1df"
CATEGORIES = ("Low", "Medium", "High")


@dataclass(frozen=True)
class Sources:
    """Stored results that analysis C reads. Nothing in them is changed."""
    rules: Path
    folds: Path
    lock: Path
    lock_sha256: str
    outer: Path
    outer_manifest_sha256: str
    package1: Path
    package1_manifest_sha256: str

    def verify(self):
        """Every file against its manifest, and all manifests against the same rule tables, folds and lock file."""
        n = P1.verify_outer(self.outer, self.outer_manifest_sha256)
        require(sha256_file(self.package1 / "manifest.json") == self.package1_manifest_sha256, "the manifest of package 1 changed")
        p1 = json.loads((self.package1 / "manifest.json").read_bytes())
        changed = [f for f, h in p1["files_sha256"].items() if sha256_file(self.package1 / f) != h]
        require(not changed, f"files of package 1 changed: {changed}")
        main = json.loads((self.outer / "manifest.json").read_bytes())
        now = {"rules": sha256_file(self.rules), "folds": sha256_file(self.folds), "lock": sha256_file(self.lock)}
        require(now["lock"] == self.lock_sha256 and now == {k: main[f"{k}_sha256"] for k in now}, "step 5.6 used other rule tables, folds or another lock file")
        require(p1["inputs_sha256"] == {"rules": now["rules"], "lock": now["lock"], "outer_manifest": self.outer_manifest_sha256}, "package 1 used other rule tables, another lock file or another outer test")
        return n, len(p1["files_sha256"]) + 1


def grid_comparison(tables, package1, op, log):
    """Monotonicity with the product on the tables of package 1, next to the stored min result of the same tables."""
    files, info = P1.grid_monotonicity(tables, log, op)
    t = pd.read_csv(io.BytesIO(files["B_tables.csv"]))
    m = pd.read_csv(package1 / "B_tables.csv")
    key = ["role", "repeat", "outer_fold", "m", "pairs", "rule_table_sha256"]
    require((m["operator"] == "min").all() and t[key].equals(m[key]) and sha256_bytes(files["B_grid_axes.csv"]) == sha256_file(package1 / "B_grid_axes.csv"), "package 1 used other tables or another grid")
    t["scores_file"] = t["scores_file"].str.replace("B_grid_scores", "C_grid_scores", regex=False)
    t.insert(5, "share_min", m["share"])
    t.insert(6, "max_drop_min", m["max_drop"])
    f = t[t["role"] == "outer block"]
    rows = []
    for q in ("share", "max_drop"):
        for name, v in (("min (package 1)", f[f"{q}_min"]), (op, f[q]), (f"{op} - min", f[q] - f[f"{q}_min"])):
            rows.append({"measure": q, "operator": name, "final_model_table": {"min (package 1)": t.loc[0, f"{q}_min"], op: t.loc[0, q]}.get(name, t.loc[0, q] - t.loc[0, f"{q}_min"]), "outer_tables": len(f), **P1.describe(v)})
    summary = pd.DataFrame(rows)
    summary.insert(4, "outer_tables_with_violation", [int((f["share_min"] > 0).sum()), int((f["share"] > 0).sum()), None] * 2)
    raw = {n.replace("B_grid_scores", "C_grid_scores"): x for n, x in files.items() if n.endswith(".bin")}
    return {"C_monotonicity_tables.csv": table_bytes(t), "C_monotonicity_summary.csv": table_bytes(summary), "C_grid_axes.csv": files["B_grid_axes.csv"], **raw}, info


def category_changes(main, variant):
    """Categories below 35, 35 to 65, above 65 of the rounded scores: operational limits, not clinical ones."""
    key = ["repeat", "outer_fold", "line"]
    p = main[[*key, "y", "score"]].merge(variant[[*key, "score"]], on=key, suffixes=("_main", "_variant"), validate="one_to_one").sort_values(key, ignore_index=True)
    require(len(p) == len(main) == len(variant), "the two analyses do not hold the same predictions")
    a, b = category(p["score_main"]), category(p["score_variant"])
    p["category_main"], p["category_variant"] = np.array(CATEGORIES)[a], np.array(CATEGORIES)[b]
    p["category_changed"] = (a != b).astype(int)
    per_record = p.groupby("line")["category_changed"].max()
    table = np.bincount(3 * a + b, minlength=9).reshape(3, 3)
    return p, {"limits": "Low below 35, Medium 35 to 65, High above 65; operational, not clinical", "predictions": len(p), "predictions_changed": int(p["category_changed"].sum()),
               "share_of_predictions": float(p["category_changed"].mean()), "records": len(per_record), "records_changed_at_least_once": int(per_record.sum()),
               "share_of_records": float(per_record.mean()), "from_main_to_variant": {CATEGORIES[i]: {CATEGORIES[j]: int(table[i, j]) for j in range(3)} for i in range(3)}}


def execute(X, y, lines, source, src, out, log, op="prod"):
    out = Path(out)
    require(not out.exists(), f"{out.name} exists: the outer test folds are scored only once")
    log(f"frozen settings and {verify_frozen()} frozen files unchanged before the run")
    log("{} files of the outer test and {} files of package 1 unchanged; same rule tables, folds and lock file".format(*src.verify()))
    rec = (E.Records if source == "synthetic" else V.VariantRecords)(np.asarray(X, float), np.asarray(y).astype(int), np.asarray(lines), source)
    require(inputs_bytes(rec.X, rec.y, rec.lines) == (src.outer / "inputs.csv").read_bytes(), "records differ from those of step 5.6")
    plan, main_selection = V.outer_plan(src.folds), E.read_selection(src.lock, src.lock_sha256)
    require(set(plan.blocks) == set(main_selection) - {E.FINAL_BLOCK}, "lock file and fold plan name different blocks")
    labels, hashes = rule_labels(src.rules), {}
    out.mkdir(parents=True)
    (out / "C_grid_scores").mkdir()

    def save(name, data):
        state = E.write_once(out / name, data)
        hashes[name] = sha256_bytes(data)
        require(sha256_file(out / name) == hashes[name], f"{name} was not written correctly")
        if not name.endswith(".bin"):
            log(f"{name}: {state}")

    log("1. monotonicity on the artificial grid (no record)")
    files, grid_info = grid_comparison(P1.selected_tables(src.rules, main_selection), src.package1, op, log)
    for name, data in files.items():
        save(name, data)
    raw = [len(x) for n, x in files.items() if n.endswith(".bin")]
    log(f"C_grid_scores: raw scores of {len(raw)} tables written and read back, {sum(raw):,} bytes")

    log("2. inner folds")
    inner, info, gap_inner = V.matlab_scores(rec, plan, src.rules, src.folds, labels, op, log)
    save("C_inner_scores.csv", E.scores_csv_bytes(inner))
    scored = {V.MODEL: inner}
    save("selection_locked.json", E.selection_bytes(V.select_model(rec, V.MODEL, inner), scored))
    lock = hashes["selection_locked.json"]
    selection = E.read_selection(out / "selection_locked.json", lock)
    log(f"selection of {len(selection)} blocks locked before any outer score: SHA-256 {lock}")

    log("3. outer test folds, once")
    outer, info_outer, gap_outer = V.matlab_scores(rec, plan, src.rules, src.folds, labels, op, log, selection)
    require(info_outer["matlab"] == info["matlab"] == grid_info["matlab"], "MATLAB version changed during the run")
    save("C_outer_scores.csv", E.scores_csv_bytes(outer))

    log("4. measures")
    main = pd.read_csv(src.outer / "metrics_folds.csv")
    main = main[main["model"] == V.MODEL].set_index(["repeat", "outer_fold"]).sort_index()
    auc = V.fold_auc(rec, V.MODEL, outer)
    predictions = pd.read_csv(src.outer / "predictions.csv")
    pairs, changes = category_changes(predictions[predictions["model"] == V.MODEL], outer.assign(score=to_score(V.MODEL, outer["score"])))
    require(np.array_equal(pairs["y"], rec.take(pairs["line"].to_numpy())[1]), "outcomes differ from step 5.6")
    folds = pd.DataFrame([{"repeat": b[0], "outer_fold": b[1], "n_test": int(main.loc[b, "n_test"]), "m_main": main_selection[b][V.MODEL]["candidate"], "m_variant": selection[b][V.MODEL]["candidate"],
                           "threshold_main": main_selection[b][V.MODEL]["threshold"], "threshold_variant": selection[b][V.MODEL]["threshold"],
                           "auc_main": main.loc[b, "auc"], "auc_variant": auc[b], "auc_difference": auc[b] - main.loc[b, "auc"]} for b in sorted(plan.blocks)])
    save("C_folds.csv", table_bytes(folds))
    save("C_auc_difference.csv", table_bytes(pd.DataFrame([V.difference_summary(auc, main["auc"])])))
    save("C_predictions.csv", table_bytes(pairs))
    save("C_category_changes.json", json_bytes(changes))
    src.verify()
    require(sha256_file(out / "selection_locked.json") == lock and all(sha256_file(out / f) == h for f, h in hashes.items()), "a file changed during the run")
    log(f"frozen settings and {verify_frozen()} frozen files unchanged after the run; stored results unchanged")
    save("manifest.json", json_bytes({"step": "5.7 package 2 (C)", "source": source, "operator": op, "protocol_sha256": P1.PROTOCOL_SHA256, "inputs_sha256": {"rules": sha256_file(src.rules), "folds": sha256_file(src.folds), "lock": src.lock_sha256,
                                      "outer_manifest": src.outer_manifest_sha256, "package1_manifest": src.package1_manifest_sha256}, "matlab": {"grid": grid_info, "inner": info, "outer": info_outer},
                                      "agreement": {"inner": gap_inner, "outer": gap_outer, "limit": AGREEMENT}, "outer_folds_scored": f"{len(plan.blocks)}, each once", "p_values": "not computed",
                                      "grid_scores": P1.SCORE_FORMAT.replace("B_grid", "C_grid"), "files_sha256": dict(hashes)}))
    return selection


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--approved", help="date on which the user approved the run on the real data (YYYY-MM-DD)")
    date = a.parse_args().approved
    if not date or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        print("real data are blocked: give the date of the user's approval with --approved YYYY-MM-DD")
        return 2
    if OUT.exists():
        print("results/stage5_7/package2 exists: the outer test folds are scored only once")
        return 1
    lines = []

    def log(text):
        lines.append(text)
        print(text, flush=True)

    try:
        log(f"run on the real data approved by the user on {date}")
        require(sha256_file(P1.PROTOCOL) == P1.PROTOCOL_SHA256, "the protocol differs from the approved version 1.1")
        log(f"{verify_inner()} files of step 5.5 unchanged")
        d = load_cleveland(ROOT / "data/raw")
        execute(d["X"], d["y"], d["lines"], "cleveland", Sources(RULES, FOLDS, INNER / "selection_locked.json", LOCK_SHA256, P1.OUTER, P1.OUTER_MANIFEST_SHA256, P1.OUT, PACKAGE1_MANIFEST_SHA256), OUT, log)
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "FAILED.txt").write_text("\n".join(lines) + "\n\n" + traceback.format_exc())
        raise
    log("no error; every outer test fold scored once")
    (OUT / "run_log.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
