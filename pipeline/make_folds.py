import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline import folds as F
from pipeline.data import CLEVELAND_FILE, load_cleveland, out_of_range_counts, validation_reasons

RAW_DIR = "data/raw"
OUT_DIR = "data/splits"
STEM = "cleveland_nested_cv"


def main():
    d = load_cleveland(ROOT / RAW_DIR)
    reasons = validation_reasons(d["X"])
    valid = np.array([not r for r in reasons])
    print("Stage 4: deterministic nested CV folds for the Cleveland data (no model, no rule generation)")
    print(f"data file: {RAW_DIR}/{CLEVELAND_FILE}")
    print(f"SHA-256: {d['sha256']} (matches the Stage 3 report)")
    print(f"records: {len(valid)}; rejected by input validation: {int((~valid).sum())}")
    for line, r in zip(d["lines"], reasons):
        if r:
            print(f"  line {line}: {', '.join(r)}")
    print(f"finite values outside the model ranges (kept, evaluated with open shoulders): "
          f"{out_of_range_counts(d['X'][valid])}")
    y, lines = d["y"][valid], d["lines"][valid]
    plan, info = F.make_plan(y, lines)
    manifest, paths = F.save_plan(plan, info, ROOT / OUT_DIR, STEM, f"{RAW_DIR}/{CLEVELAND_FILE}", d["sha256"])
    print(f"\nrecords in the plan: {len(lines)} (class counts {np.bincount(y).tolist()})")
    print(f"design: {info['repeats']} repeats x stratified {info['k_outer']}-fold outer CV, "
          f"stratified {info['k_inner']}-fold inner CV; plus the final-model block (all records, "
          f"{info['k_inner']} inner folds)")
    print(f"base seed {info['base_seed']}; {len(info['seeds'])} derived seeds listed in the manifest")
    for key, p in paths.items():
        print(f"saved {key}: {p.relative_to(ROOT)}")
    print(f"fold file SHA-256: {manifest['plan_csv_sha256']}")
    print(f"fingerprint file SHA-256: {manifest['fingerprints_csv_sha256']}")
    print(f"library versions: {manifest['versions']}")


if __name__ == "__main__":
    main()
