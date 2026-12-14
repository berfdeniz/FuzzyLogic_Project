"""Stage 5.3, K19 impact analysis: synthetic records for the simulated nested CV. No patient record is read.

Five generated data sets of 303 records (seeds fixed before any result was seen), each in two versions:
  normal  labels as generated
  one     every record with cp_asym = 0 and exang = 1 has y = 1 (the structure for which K19 failed)
The identifiers 1..303 only link the records to the saved fold plan. Output: matlab/fixtures/k19_impact_data.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "validation")]
from stage5_1_evaluation_synthetic import synthetic_raw  # noqa: E402

SEEDS = (51, 52, 53, 54, 55)
INPUTS = ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]
OUT = ROOT / "matlab" / "fixtures" / "k19_impact_data.csv"

frames = []
for seed in SEEDS:
    rec, _ = synthetic_raw(seed, 303)
    block = (rec.X[:, 1] == 0) & (rec.X[:, 4] == 1)
    for kind in ("normal", "one"):
        f = pd.DataFrame(rec.X, columns=INPUTS)
        f.insert(0, "line", rec.lines)
        f.insert(0, "kind", kind)
        f.insert(0, "seed", seed)
        f["y"] = np.where(block & (kind == "one"), 1, rec.y)
        frames.append(f)
        print(f"seed {seed} {kind:6s}: {len(f)} records, {int(f.y.sum())} positive, {int(block.sum())} in the block")
data = pd.concat(frames, ignore_index=True).to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("ascii")
if OUT.exists() and OUT.read_bytes() != data:
    raise FileExistsError(f"{OUT} exists with different content")
OUT.write_bytes(data)
