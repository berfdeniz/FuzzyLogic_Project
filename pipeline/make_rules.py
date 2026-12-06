import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import folds as F
from pipeline.data import CLEVELAND_FILE, INPUT_LIMIT, load_cleveland, sha256_bytes, validation_reasons
from pipeline.mf import FINAL_MF
from pipeline.nested import RuleGenerationJob, rule_tables_frame, run_consumer
from pipeline.rules import CELLS, EDGES, KKT_TOL, M_CANDIDATES

RAW_DIR = "data/raw"
FOLD_MANIFEST = "data/splits/cleveland_nested_cv_manifest.json"
OUT_DIR = "data/rules"
STEM = "cleveland_rule_tables"


def summary_frame(tables):
    rows = []
    for (r, k, j, m), t in sorted(tables.items()):
        g = np.array([t.p_star[hi] - t.p_star[lo] for lo, hi in EDGES])
        lab = np.bincount(t.label, minlength=3)
        rows.append({"repeat": r, "outer_fold": k, "inner_fold": j, "m": m, "n_train": t.n_train, "p0": t.p0,
                     "cells": len(t.S), "constraints": len(EDGES), "min_constraint_slack": g.min(),
                     "empty_cells": int((t.S == 0).sum()), "supported_cells": int(t.supported.sum()),
                     "changed_cells": int(t.changed.sum()), "near_threshold_cells": int(t.near_threshold.sum()),
                     "n_low": int(lab[0]), "n_medium": int(lab[1]), "n_high": int(lab[2]),
                     "kkt": t.kkt, "solver": t.solver})
    return pd.DataFrame(rows)


def write_once(path, data):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"{path} exists with different content; refusing to overwrite")
        return "unchanged"
    path.write_bytes(data)
    return "written"


def main():
    if not FINAL_MF.is_final:
        raise RuntimeError("FINAL_MF is not marked final")
    d = load_cleveland(ROOT / RAW_DIR)
    plan, fmanifest = F.load_plan(ROOT / FOLD_MANIFEST, data_sha256=d["sha256"])
    reasons = validation_reasons(d["X"])
    valid = np.array([not r for r in reasons])
    X, y, lines = d["X"][valid], d["y"][valid], d["lines"][valid]
    if sorted(plan.df["line"].unique().tolist()) != lines.tolist():
        raise RuntimeError("fold plan records differ from the records that pass input validation")

    print("Stage 4: fold-wise isotonic rule tables on the Cleveland data (no model, no prediction, no performance)")
    print(f"data file: {RAW_DIR}/{CLEVELAND_FILE}  SHA-256 {d['sha256']}")
    print(f"fold plan: {FOLD_MANIFEST}  fold CSV SHA-256 {fmanifest['plan_csv_sha256']}")
    print(f"records: {len(valid)}; rejected by input validation (finite, |x| <= {INPUT_LIMIT:g}, binary 0/1): "
          f"{int((~valid).sum())}")
    for line, r in zip(d["lines"], reasons):
        if r:
            print(f"  line {line}: {', '.join(r)}")
    print(f"membership functions: FINAL_MF '{FINAL_MF.name}' (is_final={FINAL_MF.is_final})")
    print(f"m candidates: {M_CANDIDATES}; cells per table: {len(CELLS)}; adjacency constraints: {len(EDGES)}")

    job = RuleGenerationJob(X, y, lines, FINAL_MF)
    log = run_consumer(plan, job)
    tables = job.tables
    print(f"training sets: {len(log.entries)}; tables: {len(tables)}")

    out = ROOT / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    rules_bytes = rule_tables_frame(tables).to_csv(index=False, lineterminator="\n",
                                                   float_format="%.17g").encode("ascii")
    summary_bytes = summary_frame(tables).to_csv(index=False, lineterminator="\n",
                                                 float_format="%.17g").encode("ascii")
    log_bytes = pd.DataFrame([(*k, a, b) for k, a, b in log.entries],
                             columns=["repeat", "outer_fold", "inner_fold", "train_sha256", "eval_sha256"]
                             ).to_csv(index=False, lineterminator="\n").encode("ascii")
    names = {"rules": f"{STEM}.csv", "summary": f"{STEM}_summary.csv", "log": f"{STEM}_fold_log.csv",
             "manifest": f"{STEM}_manifest.json"}
    manifest = {
        "description": "Fold-wise isotonic Mamdani rule tables; each table uses only the training records of its split",
        "generated_by": "pipeline/make_rules.py",
        "data_file": f"{RAW_DIR}/{CLEVELAND_FILE}",
        "data_sha256": d["sha256"],
        "fold_manifest": FOLD_MANIFEST,
        "fold_plan_csv_sha256": fmanifest["plan_csv_sha256"],
        "fold_fingerprints_csv_sha256": fmanifest["fingerprints_csv_sha256"],
        "membership_functions": {"name": FINAL_MF.name, "is_final": FINAL_MF.is_final,
                                 "sets": [[v, [[s, list(p)] for s, p in mfs]] for v, mfs in FINAL_MF.sets]},
        "m_candidates": list(M_CANDIDATES),
        "p0": "disease prevalence of the training records of the split",
        "cells_per_table": len(CELLS),
        "adjacency_constraints": len(EDGES),
        "kkt_tolerance": KKT_TOL,
        "n_tables": len(tables),
        "rules_csv": names["rules"], "rules_csv_sha256": sha256_bytes(rules_bytes),
        "summary_csv": names["summary"], "summary_csv_sha256": sha256_bytes(summary_bytes),
        "fold_log_csv": names["log"], "fold_log_csv_sha256": sha256_bytes(log_bytes),
        "versions": F.versions(),
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("ascii")
    status = {n: write_once(out / names[n], b) for n, b in
              (("rules", rules_bytes), ("summary", summary_bytes), ("log", log_bytes), ("manifest", manifest_bytes))}
    for n in names:
        print(f"{OUT_DIR}/{names[n]}: {status[n]}")
    print(f"rules CSV SHA-256: {manifest['rules_csv_sha256']}")
    print(f"summary CSV SHA-256: {manifest['summary_csv_sha256']}")
    print(f"manifest SHA-256: {sha256_bytes(manifest_bytes)}")


if __name__ == "__main__":
    main()
