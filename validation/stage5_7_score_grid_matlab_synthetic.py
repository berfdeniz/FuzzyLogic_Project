"""Stage 5.7, package 1: test of matlab/score_grid.m with synthetic rule tables. STARTS MATLAB (nine times).

Approved by the user on 2026-12-13 for synthetic tables only. 10 rule tables made from synthetic records, each scored
with min and with prod on the grid of 135,864 points. Every MATLAB run uses its own new folder. The test stops at the
first problem: a MATLAB warning, NaN or Inf, an unexpected error, or a difference above 1e-6. The raw scores are
kept in validation/stage5_7_score_grid_matlab_synthetic/, which must not exist before the run.
No real rule table and no patient record is read.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

from pipeline import run_package1 as P
from pipeline.data import sha256_bytes, sha256_file
from pipeline.mamdani import firing_strengths, infer, monotonicity
from pipeline.mf import FINAL_MF
from pipeline.rules import CELLS, generate_rules
from pipeline.run_inner import INPUTS, verify_frozen
from stage3_review_synthetic import mamdani_from_firing

OUT = ROOT / "validation/stage5_7_score_grid_matlab_synthetic"
OPENED, COUNT = [], [0]
original_read_csv = pd.read_csv


def recorded_read_csv(path, *a, **k):
    OPENED.append(str(path))
    return original_read_csv(path, *a, **k)


pd.read_csv = recorded_read_csv


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        print(f"\nSTOPPED at the first failed check, after {COUNT[0]} passed checks")
        sys.exit(1)
    COUNT[0] += 1


def log(text):
    print(f"    {text}", flush=True)


print("Stage 5.7: matlab/score_grid.m with synthetic rule tables (MATLAB is started)")
print("1. before the run")
check("the output folder does not exist", not OUT.exists())
check("67 frozen files unchanged", verify_frozen() == 67)
d = pd.read_csv(ROOT / "matlab/fixtures/k19_impact_data.csv")
tables = {}
for seed in (51, 52, 53, 54, 55):
    g = d[(d.seed == seed) & (d.kind == "normal")]
    for i, m in enumerate((0.5, 2.0), 1):
        t = pd.DataFrame(np.array(CELLS) + 1, columns=P.MF_COLUMNS)
        t.insert(0, "rule", np.arange(1, len(CELLS) + 1))
        t["out_mf"] = generate_rules(g[list(INPUTS)].to_numpy(float), g["y"].to_numpy(int), m, FINAL_MF).label + 1
        tables[(seed, i)] = t.assign(m=m)
labels = {tuple(t["out_mf"]) for t in tables.values()}
check("10 synthetic rule tables of 108 rules, all different", len(tables) == len(labels) == 10 and all(len(t) == 108 for t in tables.values()), "seeds 51 to 55, m = 0.5 and 2")

G, shape = P.grid()
kept, infos, largest = {}, {}, {}
for number, op in enumerate(("min", "prod"), 2):
    print(f"{number}. operator {op}")
    t0 = time.time()
    files, info = P.grid_monotonicity(tables, log, op)
    seconds = time.time() - t0
    raw = {f: np.frombuffer(x, "<f8") for f, x in files.items() if f.endswith(".bin")}
    S = np.array(list(raw.values()))
    check("MATLAB run complete, version of the freeze, no warning", info["complete"] == "yes" and info["warnings"] == "0" and (info["operator"], info["tables"], info["points"]) == (op, "10", "135864"),
          f"MATLAB {info['matlab']}, Fuzzy Logic Toolbox {info['fuzzy_logic_toolbox']}, {seconds:.0f} s")
    check("10 x 135,864 scores, no NaN or Inf, all from 0 to 100", S.shape == (10, 135864) and np.isfinite(S).all() and S.min() >= 0 and S.max() <= 100, f"{S.min():.2f} to {S.max():.2f}")
    W = firing_strengths(G, op)
    python = np.array([infer(W, t["out_mf"].to_numpy() - 1, op) for t in tables.values()])
    review = np.array([mamdani_from_firing(W, t["out_mf"].to_numpy() - 1, product=op == "prod") for t in tables.values()])
    largest[op] = {"pipeline": float(np.abs(S - python).max()), "stage3_review": float(np.abs(S - review).max())}
    check("largest absolute difference, MATLAB against pipeline/mamdani.py, at most 1e-6", largest[op]["pipeline"] <= 1e-6, f"{largest[op]['pipeline']:.2e}; by table " + " ".join(f"{x:.1e}" for x in np.abs(S - python).max(1)))
    check("and against the separate Stage 3 inference", largest[op]["stage3_review"] <= 1e-6, f"{largest[op]['stage3_review']:.2e}")
    a, b = ([monotonicity(s, shape) for s in v] for v in (S, python))
    check("same violating pairs, largest step and largest drop from both score sets", all(x["violating_pairs"] == z["violating_pairs"] and abs(x["max_step"] - z["max_step"]) <= 1e-6 and abs(x["max_drop"] - z["max_drop"]) <= 1e-6 for x, z in zip(a, b)),
          f"violating pairs {min(x['violating_pairs'] for x in a):,} to {max(x['violating_pairs'] for x in a):,} of {P.GRID_PAIRS:,} (synthetic tables)")
    again, _ = P.grid_monotonicity(tables, lambda s: None, op)
    check("second MATLAB run in another new folder: all files byte-identical", files == again, f"{len(files)} files")
    kept |= {f if f.endswith(".bin") or f == "B_grid_axes.csv" else f.replace(".csv", f"_{op}.csv"): x for f, x in files.items()}
    infos[op] = info
check("the two operators give different scores", any(kept[f] != kept[f.replace("/min_", "/prod_")] for f in kept if "/min_" in f))

print("4. five faulty inputs: MATLAB must stop, name the place and the reason, and leave no score file")
axes = pd.DataFrame([(v, i, x) for v, a in P.AXES.items() for i, x in enumerate(a, 1)], columns=["variable", "point", "value"])
good = pd.concat([t[["rule", *P.MF_COLUMNS, "out_mf"]].assign(table=i) for i, t in enumerate(list(tables.values())[:2], 1)], ignore_index=True)
order = "rule table is missing or has another rule order"
faults = []
for name, ax, tb, place, reason in (
        ("one rule missing in table 2", axes, good.drop(index=120), "table 2", order),
        ("another rule order", axes, good.assign(age_mf=good["ex_mf"]), "table 1", order),
        ("output label 4 in table 2", axes, good.assign(out_mf=good["out_mf"].where(good.index != 150, 4)), "table 2", "member"),
        ("oldpeak axis missing", axes[axes.variable != "oldpeak"], good, "reading the files", "grid axis is missing, incomplete or not increasing"),
        ("age value 2000, outside the valid input range", axes.assign(value=axes["value"].where(axes.index != 33, 2000.0)), good, "reading the files", "grid points rejected by input validation")):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ax.to_csv(tmp / "axes.csv", index=False)
        tb.to_csv(tmp / "tables.csv", index=False)
        code, text = P.call_matlab(tmp / "axes.csv", tmp / "tables.csv", "min", tmp)
        error = (tmp / "matlab_error.txt").read_text().strip().splitlines() if (tmp / "matlab_error.txt").exists() else ["no matlab_error.txt"]
        left = sorted(p.name for p in tmp.iterdir())
    ok = code != 0 and error[0] == f"stopped at: {place}" and reason in " ".join(error[1:]) and left == ["axes.csv", "matlab_error.txt", "tables.csv"] and "warning" not in text.lower()
    check(name, ok, f"exit {code}; {error[0]}; {' '.join(error[1:])[:110]}" + ("" if ok else f"; files {left}; {text[-600:]}"))
    faults.append({"fault": name, "exit": code, "stopped_at": place, "message": " ".join(error[1:]).strip(), "score_file_left": False})

print("5. raw scores kept, and state after the run")
kept["rule_tables.csv"] = P.table_bytes(pd.concat([t.assign(seed=k[0], number=k[1])[["seed", "number", "m", "rule", *P.MF_COLUMNS, "out_mf"]] for k, t in tables.items()], ignore_index=True))
kept["faulty_inputs.csv"] = P.table_bytes(pd.DataFrame(faults))
kept["manifest.json"] = P.json_bytes({"step": "5.7 package 1, test of matlab/score_grid.m", "source": "synthetic rule tables only", "matlab": infos, "largest_difference": largest, "limit": P.AGREEMENT, "grid_scores": P.SCORE_FORMAT,
                                      "score_grid_sha256": sha256_file(ROOT / "matlab/score_grid.m"), "files_sha256": {f: sha256_bytes(x) for f, x in kept.items()}})
P.save(kept, OUT, log)
man = json.loads((OUT / "manifest.json").read_bytes())
on_disk = [p for p in OUT.rglob("*") if p.is_file()]
raw_files = [p for p in on_disk if p.suffix == ".bin"]
check("every stored file has the hash of the manifest", {p.relative_to(OUT).as_posix() for p in on_disk} == {*man["files_sha256"], "manifest.json"} and all(sha256_file(OUT / f) == h for f, h in man["files_sha256"].items()), f"{len(on_disk)} files")
ok = len(raw_files) == 20
for op in ("min", "prod"):
    t = original_read_csv(OUT / f"B_tables_{op}.csv")
    for r, g in zip(t.itertuples(), tables.values()):
        s = np.fromfile(OUT / r.scores_file, "<f8")
        q = monotonicity(s, shape)
        ok &= sha256_file(OUT / r.scores_file) == r.scores_sha256 and sha256_bytes(P.rule_bytes(g)) == r.rule_table_sha256 and (q["violating_pairs"], q["max_step"], q["max_drop"]) == (r.violating_pairs, r.max_step, r.max_drop)
check("20 raw files: score hash, rule table hash and measures agree with B_tables_min.csv and B_tables_prod.csv", ok, f"{sum(p.stat().st_size for p in raw_files):,} bytes of raw scores, {sum(p.stat().st_size for p in on_disk):,} bytes in all")
check("only the synthetic records were opened as input", OPENED == [str(ROOT / "matlab/fixtures/k19_impact_data.csv")])
check("67 frozen files unchanged; no real result of step 5.7 exists", verify_frozen() == 67 and not (ROOT / "results/stage5_7").exists())
print(f"\nall {COUNT[0]} checks passed")
