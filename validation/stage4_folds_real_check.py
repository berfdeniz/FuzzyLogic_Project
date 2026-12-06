import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline import folds as F
from pipeline.data import CLEVELAND_SHA256, load_cleveland, sha256_file, validation_reasons
from pipeline.nested import run_consumer

MANIFEST = ROOT / "data" / "splits" / "cleveland_nested_cv_manifest.json"
RESULTS = []


def check(name, ok, detail=""):
    ok = bool(ok)
    RESULTS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


class Recorder:
    def __init__(self, name):
        self.name = name

    def __call__(self, split):
        pass


def size_range(values):
    return f"{min(values)}-{max(values)}"


if __name__ == "__main__":
    print("Stage 4 check of the saved Cleveland fold plan.")
    print("Uses record identities and class labels for the split checks only. No rule generation, no model,")
    print("no prediction and no performance metric is computed.\n")
    d = load_cleveland(ROOT / "data" / "raw")
    check("raw data file unchanged (SHA-256 equals the Stage 3 report value)",
          sha256_file(d["path"]) == CLEVELAND_SHA256, d["sha256"][:16] + "...")
    try:
        plan, manifest = F.load_plan(MANIFEST, data_sha256=d["sha256"])
        loaded = True
    except ValueError as e:
        loaded = False
        print(f"  load error: {e}")
    check("fold file, fingerprint file and data file hashes match the manifest", loaded)
    if not loaded:
        print("OVERALL: FAIL")
        sys.exit(1)
    valid = np.array([not r for r in validation_reasons(d["X"])])
    y, lines = d["y"][valid], d["lines"][valid]
    check("plan covers exactly the records that pass input validation",
          sorted(plan.df["line"].unique().tolist()) == lines.tolist(), f"{len(lines)} records, {int((~valid).sum())} rejected")
    for name, ok, detail in F.check_plan(plan.df, lines, y, manifest["repeats"], manifest["k_outer"],
                                         manifest["k_inner"]):
        check(name, ok, detail)
    regenerated, _ = F.make_plan(y, lines, manifest["base_seed"], manifest["repeats"], manifest["k_outer"],
                                 manifest["k_inner"])
    check("folds regenerate byte-identically from the recorded seeds with the installed libraries",
          F.plan_csv_bytes(regenerated) == F.plan_csv_bytes(plan.df),
          f"installed {F.versions()} vs manifest {manifest['versions']}")
    logs = [run_consumer(plan, Recorder(name)) for name in ("mamdani", "anfis", "logistic-regression")]
    check("the three model slots receive identical splits (306 per model)",
          logs[0].entries == logs[1].entries == logs[2].entries and len(logs[0].entries) == 306)
    fp = F.fingerprint_table(plan)
    saved = [((int(a), int(b), int(c)), e, f) for a, b, c, e, f in
             fp[["repeat", "outer_fold", "inner_fold", "train_sha256", "eval_sha256"]].itertuples(index=False)]
    check("model slots' fingerprints equal the saved fingerprint file", saved == logs[0].entries)
    outer = fp[(fp.repeat > 0) & (fp.inner_fold == 0)]
    inner = fp[(fp.repeat > 0) & (fp.inner_fold > 0)]
    final = fp[fp.repeat == 0]
    yl = dict(zip(lines.tolist(), y.tolist()))
    pos = [sum(yl[v] for v in s.eval_lines) for s in plan.splits() if s.repeat > 0 and s.inner_fold == 0]
    print(f"\n  outer folds: {len(outer)}; training size {size_range(outer.n_train.tolist())}, "
          f"test size {size_range(outer.n_eval.tolist())}, positives per test fold {size_range(pos)}")
    print(f"  inner splits: {len(inner)}; inner training size {size_range(inner.n_train.tolist())}, "
          f"inner validation size {size_range(inner.n_eval.tolist())}")
    print(f"  final-model block: training size {int(final.n_train.iloc[0])}; inner validation size "
          f"{size_range(final[final.inner_fold > 0].n_eval.tolist())}")
    print(f"\nchecks passed: {sum(RESULTS)}/{len(RESULTS)}")
    print(f"OVERALL: {'PASS' if all(RESULTS) else 'FAIL'}")
    sys.exit(0 if all(RESULTS) else 1)
