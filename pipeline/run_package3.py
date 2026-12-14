"""Stage 5.7, package 3 (reports/stage5_7_protocol_tr.md, version 1.1): analysis D, 20 further ANFIS starting points.

Start 0 is the main analysis. It is not trained or scored again; its stored results of steps 5.5 and 5.6 are read after
a hash check and serve as the reference. Starts 1 to 20 (data/freeze/anfis_starts.csv) use the epochs locked in step 5.5.
Order: 5,000 inner trainings, 1,000 thresholds (written and hashed), 1,000 outer trainings with one scoring of every
outer test fold per start, comparison with start 0.

  python -I pipeline/run_package3.py --approved YYYY-MM-DD      real data, results in results/stage5_7/package3/

The date of the user's approval is required. An existing output folder is refused. All 20 starts are reported, none is
selected; a start that fails stops the run. No p value, sensitivity or specificity is computed, no score is clipped.
validation/stage5_7_package3_synthetic.py runs the same code on synthetic records.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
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
from pipeline.metrics import rounding_audit, to_score  # noqa: E402
from pipeline.run_inner import AGREEMENT, FOLDS, FREEZE, MATLAB, anfis_from_parameters, inputs_bytes, require, verify_frozen  # noqa: E402
from pipeline.run_outer import INNER, INNER_MANIFEST_SHA256, json_bytes, table_bytes, verify_inner  # noqa: E402
from pipeline.selection import youden_threshold  # noqa: E402

OUT = ROOT / "results/stage5_7/package3"
STARTS_FILE = ROOT / "data/freeze/anfis_starts.csv"
STARTS_SHA256 = "570f531a88714b2a9d1ae66c812d33217b77989d533132fe33feff1a76919f4f"
STARTS = tuple(range(1, 21))
MODEL = "anfis"
JOB = ["start", "repeat", "outer_fold", "inner_fold", "epochs"]
MATLAB_FILES = ("scores.csv", "models.csv", "diagnostics.csv", "starts_used.csv", "matlab_info.csv")
VOLATILE = 10.0


@dataclass(frozen=True)
class Sources:
    """Stored results of the main analysis (start 0). Nothing in them is changed."""
    folds: Path
    inner: Path
    inner_manifest_sha256: str
    outer: Path
    outer_manifest_sha256: str

    @property
    def lock(self):
        return self.inner / "selection_locked.json"

    def verify(self):
        n = verify_inner(self.inner, self.inner_manifest_sha256), P1.verify_outer(self.outer, self.outer_manifest_sha256)
        a, b = (json.loads((f / "manifest.json").read_bytes()) for f in (self.inner, self.outer))
        require(sha256_file(self.folds) == a["folds_sha256"] == b["folds_sha256"], "steps 5.5 and 5.6 used another fold plan")
        require(sha256_file(self.lock) == a["files_sha256"]["selection_locked.json"] == b["lock_sha256"], "step 5.6 used another lock file")
        require(a["files_sha256"]["inputs.csv"] == b["files_sha256"]["inputs.csv"], "steps 5.5 and 5.6 used other records")
        require(sha256_file(STARTS_FILE) == STARTS_SHA256, "the file of the starting points changed")
        return n


def start_table():
    """The 18 values a, b, c of every starting point, in the order of matlab/score_anfis_starts.m."""
    t = pd.read_csv(STARTS_FILE)
    out = {int(k): g[["a", "b", "c"]].to_numpy(float).ravel() for k, g in t.groupby("start")}
    order = [(v, i) for v in ("age", "hr_pct", "oldpeak") for i in (1, 2)]
    require(sorted(out) == [0, *STARTS] and all(list(g[["variable", "mf"]].itertuples(index=False, name=None)) == order for _, g in t.groupby("start")), "the file of the starting points is not complete")
    return out


def call_matlab(inputs, folds, jobs, out, purpose="analysis", cwd=ROOT / "matlab", timeout=14400):
    q = ", ".join("'" + str(p).replace("'", "''") + "'" for p in (inputs, folds, jobs, out, purpose))
    r = subprocess.run([MATLAB, "-batch", f"addpath('{ROOT / 'matlab'}'); score_anfis_starts({q});"], cwd=cwd,
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return r.returncode, r.stdout


def train_and_score(rec, plan, folds, epochs, starts, stage, log):
    """All trainings of one stage in MATLAB, checked for completeness and against the exported parameters."""
    splits = {s.key: s for s in plan.splits() if (s.inner_fold > 0) == (stage == "inner")}
    jobs = pd.DataFrame([(k, *s, epochs[s[:2]]) for k in starts for s in sorted(splits)], columns=JOB)
    tmp = Path(tempfile.mkdtemp(prefix=f"starts_{stage}_"))
    try:
        (tmp / "inputs.csv").write_bytes(inputs_bytes(rec.X, rec.y, rec.lines))
        (tmp / "jobs.csv").write_bytes(table_bytes(jobs))
        code, text = call_matlab(tmp / "inputs.csv", folds, tmp / "jobs.csv", tmp, "test" if 0 in starts else "analysis")
        error = (tmp / "matlab_error.txt").read_text() if (tmp / "matlab_error.txt").exists() else ""
        require(code == 0 and not error and all((tmp / f).exists() for f in MATLAB_FILES), f"MATLAB stopped (exit {code})\n{error or text[-3000:]}")
        require("warning" not in text.lower(), f"MATLAB printed a warning\n{text[-3000:]}")
        info = dict(line.split(",", 1) for line in (tmp / "matlab_info.csv").read_text().splitlines()[1:])
        raw = {f: (tmp / f).read_bytes() for f in MATLAB_FILES[:4]}
        scores, models, diagnostics, used = (pd.read_csv(tmp / f) for f in MATLAB_FILES[:4])
    finally:
        shutil.rmtree(tmp)
    log(text.strip().splitlines()[-1])
    frozen = json.loads(FREEZE.read_bytes())["environment"]
    require(info["matlab"] == frozen["matlab"] and info["fuzzy_logic_toolbox"] == frozen["fuzzy_logic_toolbox"], f"MATLAB version differs from the frozen one: {info}")
    require(info["complete"] == "yes" and info["warnings"] == "0" and int(info["trainings"]) == len(jobs) and int(info["scores"]) == len(scores), "MATLAB output is not complete")
    require(np.isfinite(scores["score"]).all(), "NaN or Inf score")
    scores = scores.sort_values([*JOB[:4], "line"], ignore_index=True)
    models, diagnostics = (t.sort_values(JOB[:4], ignore_index=True) for t in (models, diagnostics))
    for f, t in zip(MATLAB_FILES, (scores, models, diagnostics)):
        require(sorted(table_bytes(t).splitlines()) == sorted(raw[f].splitlines()), f"{f} changed while being read")
    want = [(*j, int(v)) for j in jobs.itertuples(index=False, name=None) for v in splits[j[1:4]].eval_lines]
    require(list(scores[[*JOB, "line"]].itertuples(index=False, name=None)) == want, f"{stage} scores: rows missing, repeated or unexpected")
    require(models[JOB].equals(jobs) and diagnostics[JOB].equals(jobs) and np.isfinite(models.to_numpy(float)).all(), "models or diagnostics are not complete")
    require(all((d.n_train, d.n_eval) == (len(splits[(d.repeat, d.outer_fold, d.inner_fold)].train_lines), len(splits[(d.repeat, d.outer_fold, d.inner_fold)].eval_lines)) and d.epochs_run == d.epochs
                and d.warnings == 0 and d.nonfinite_scores == 0 for d in diagnostics.itertuples()), "diagnostics: wrong training size, number of epochs, warning or NaN")
    start = start_table()
    require(list(used["start"]) == list(starts) and all(np.array_equal(u[1:], start[int(u[0])]) for u in used.to_numpy(float)), "MATLAB used other starting points")
    gap, outside = 0.0, []
    for p, (_, g) in zip(models.drop(columns=JOB).to_numpy(float), scores.groupby(JOB[:4], sort=True)):
        s = g["score"].to_numpy()
        gap = max(gap, float(np.abs(100 * (anfis_from_parameters(rec.take(g["line"].to_numpy())[0], p[:18], p[18:]) - s)).max()))
        outside.append(int(((s < 0) | (s > 1)).sum()))
        require(not rounding_audit(to_score(MODEL, s, None))["ambiguous"], "rounding stop rule")
    require(gap <= AGREEMENT, f"MATLAB scores and scores recomputed from the exported parameters differ by {gap:.2e}")
    require(list(diagnostics["scores_outside_0_100"]) == outside, "diagnostics: number of scores outside 0-100 differs")
    log(f"{stage}: {len(jobs)} trainings, {len(scores)} scores; recomputed from the exported parameters, largest difference {gap:.1e} (limit {AGREEMENT:g}); "
        f"smallest rank {diagnostics['rank'].min()}, largest condition number {diagnostics['condition'].max():.1e}; no gap that would stop the rounding")
    return scores, models, diagnostics, info, gap


def thresholds(rec, inner):
    """Youden threshold of every start and outer block from the pooled inner scores of that start."""
    out = []
    for (k, r, f), g in inner.groupby(JOB[:3], sort=True):
        parts = [(rec.take(h["line"].to_numpy())[1], to_score(MODEL, h["score"])) for _, h in g.groupby("inner_fold", sort=True)]
        t, j, n_tied = youden_threshold(*(np.concatenate(v) for v in zip(*parts)))
        out.append({"start": int(k), "repeat": int(r), "outer_fold": int(f), "epochs": int(g["epochs"].iloc[0]), "threshold": t, "youden_j": j, "n_thresholds_tied": n_tied})
    return out


def rounded(df, sets):
    """Scores on the common scale, rounded like in the main analysis. The stop rule for scores closer than 1e-8 applies
    within one score set (the predictions of one start on one outer fold), not between sets that are never compared."""
    return df.groupby(sets)["score"].transform(lambda s: to_score(MODEL, s))


def reference(rec, src, selection):
    """Stored results of start 0. The stored inner scores must give back the locked thresholds; nothing is trained or scored."""
    locked = {b: (int(v[MODEL]["candidate"]), v[MODEL]["threshold"]) for b, v in selection.items() if b != E.FINAL_BLOCK}
    inner = pd.read_csv(src.inner / "anfis_inner.csv")
    inner = inner[[(r, f) in locked and locked[(r, f)][0] == c for r, f, c in zip(inner["repeat"], inner["outer_fold"], inner["candidate"])]]
    again = {(t["repeat"], t["outer_fold"]): (t["epochs"], t["threshold"]) for t in thresholds(rec, inner.rename(columns={"candidate": "epochs"}).assign(start=0))}
    require(again == locked, "the stored inner scores of start 0 do not give back the locked thresholds")
    folds = pd.read_csv(src.outer / "metrics_folds.csv")
    auc = folds[folds["model"] == MODEL].set_index(["repeat", "outer_fold"])["auc"].sort_index()
    key = ["repeat", "outer_fold", "line"]
    p = pd.read_csv(src.outer / "predictions.csv")
    p = p[p["model"] == MODEL].sort_values(key, ignore_index=True)
    raw = pd.read_csv(src.outer / "anfis_outer.csv").sort_values(key, ignore_index=True)
    t = np.array([locked[b][1] for b in zip(p["repeat"], p["outer_fold"])])
    require(p[key].equals(raw[key]) and np.array_equal(rounded(raw, ["repeat", "outer_fold"]), p["score"]) and np.array_equal((p["score"] >= t).astype(int), p["positive"]) and np.array_equal(p["y"], rec.take(p["line"].to_numpy())[1]),
            "stored scores, thresholds and classes of start 0 do not belong together")
    return {b: v[0] for b, v in locked.items()}, {b: v[1] for b, v in locked.items()}, auc, p.assign(threshold_main=t)


def spread(v):
    v = np.asarray(v, float)
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def absolute(v):
    v = np.abs(np.asarray(v, float))
    return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def compare(rec, outer, locked, auc_main, main, starts):
    """Measures of protocol section 5.1. Start 0 is the reference only and enters no count and no distribution."""
    key = ["repeat", "outer_fold", "line"]
    p = outer.assign(score=rounded(outer, JOB[:3])).merge(main[[*key, "y", "score", "positive", "threshold_main"]], on=key, suffixes=("", "_main"), validate="many_to_one").sort_values(["start", *key], ignore_index=True)
    require(len(p) == len(starts) * len(main), "the starts do not hold the predictions of the main analysis")
    own = {(t["start"], t["repeat"], t["outer_fold"]): t["threshold"] for t in locked}
    p["threshold"] = [own[b] for b in zip(p["start"], p["repeat"], p["outer_fold"])]
    p["changed_own_threshold"] = ((p["score"] >= p["threshold"]).astype(int) != p["positive"]).astype(int)
    p["changed_main_threshold"] = ((p["score"] >= p["threshold_main"]).astype(int) != p["positive"]).astype(int)
    folds, rows = [], []
    records = p["line"].nunique()
    for k, g in p.groupby("start", sort=True):
        auc = V.fold_auc(rec, MODEL, outer[outer["start"] == k])
        folds.append(pd.DataFrame({"start": k, "repeat": [b[0] for b in auc.index], "outer_fold": [b[1] for b in auc.index], "epochs": outer[outer["start"] == k].groupby(["repeat", "outer_fold"])["epochs"].first().to_numpy(),
                                   "auc": auc.to_numpy(), "auc_main": auc_main.to_numpy(), "auc_difference": (auc - auc_main).to_numpy(),
                                   "threshold": [own[(k, *b)] for b in auc.index], "threshold_main": g.groupby(["repeat", "outer_fold"])["threshold_main"].first().to_numpy()}))
        row = {"start": k, **V.difference_summary(auc, auc_main)}
        for name in ("own", "main"):
            c = g[f"changed_{name}_threshold"]
            hit = int(g.groupby("line")[c.name].max().sum())
            row |= {f"D1_changed_{name}_threshold": int(c.sum()), f"D1_share_{name}_threshold": float(c.mean()), f"D4a_records_{name}_threshold": hit, f"D4a_share_{name}_threshold": hit / records}
        rows.append(row | {f"score_difference_{q}": v for q, v in absolute(g["score"] - g["score_main"]).items()})
    folds, rows = pd.concat(folds, ignore_index=True), pd.DataFrame(rows)
    worst = folds.loc[folds["auc_difference"].abs().idxmax()]
    wide = p.pivot(index=key, columns="start", values="score")
    width = (wide.max(axis=1) - wide.min(axis=1)).to_numpy()
    classes = {}
    for name in ("own", "main"):
        c = p[f"changed_{name}_threshold"]
        hit = int(p.groupby("line")[c.name].max().sum())
        classes[f"{name}_threshold"] = {"D-2": {"shares": len(rows), **spread(rows[f"D1_share_{name}_threshold"])}, "D-3": {"changed": int(c.sum()), "of": len(p), "share": float(c.mean())},
                                        "D-4b": {"records": hit, "of": records, "share": hit / records, "comparisons_per_record": len(starts) * main["repeat"].nunique()}}
    t = absolute(folds["threshold"] - folds["threshold_main"])
    summary = {"starts": list(map(int, starts)), "reference": "start 0 (main analysis), not part of any count or distribution", "classes": classes,
               "auc": {"mean_auc_of_each_start": {"starts": len(rows), **spread(rows["mean_auc_variant"])}, "largest_absolute_fold_difference": {"of": len(folds), "difference": float(worst["auc_difference"]), "start": int(worst["start"]), "repeat": int(worst["repeat"]), "outer_fold": int(worst["outer_fold"])}},
               "threshold_absolute_difference": {"of": len(folds), "median": t["median"], "max": t["max"]},
               "score_absolute_difference": {"of": len(p), **absolute(p["score"] - p["score_main"])},
               "score_range_over_starts": {"of": len(width), "median": float(np.median(width)), "above_10_points": int((width > VOLATILE).sum()), "share_above_10_points": float((width > VOLATILE).mean())}}
    return folds, rows, p.drop(columns=["inner_fold", "epochs"]), summary


def execute(X, y, lines, source, src, out, log, starts=STARTS):
    out = Path(out)
    require(not out.exists(), f"{out.name} exists: every start scores the outer test folds only once")
    require(tuple(starts) == STARTS or source == "synthetic", "the analysis uses the starts 1 to 20")
    log(f"frozen settings and {verify_frozen()} frozen files unchanged before the run")
    log("{} files of step 5.5 and {} files of step 5.6 unchanged; same records, folds and lock file".format(*src.verify()))
    rec = (E.Records if source == "synthetic" else V.VariantRecords)(np.asarray(X, float), np.asarray(y).astype(int), np.asarray(lines), source)
    require(inputs_bytes(rec.X, rec.y, rec.lines) == (src.outer / "inputs.csv").read_bytes(), "records differ from those of step 5.6")
    plan, lock_main = V.outer_plan(src.folds), sha256_file(src.lock)
    selection = E.read_selection(src.lock, lock_main)
    require(set(plan.blocks) == set(selection) - {E.FINAL_BLOCK}, "lock file and fold plan name different blocks")
    epochs, threshold_main, auc_main, main = reference(rec, src, selection)
    log(f"1. start 0 read from the stored results: {len(auc_main)} folds, {len(main)} predictions; its inner scores give back the locked thresholds")
    out.mkdir(parents=True)
    hashes = {}

    def save(name, data):
        state = E.write_once(out / name, data)
        hashes[name] = sha256_bytes(data)
        require(sha256_file(out / name) == hashes[name], f"{name} was not written correctly")
        log(f"{name}: {state}")

    def save_stage(stage, scores, models, diagnostics):
        save(f"D_{stage}_scores.csv", table_bytes(scores))
        save(f"D_{stage}_models.csv", table_bytes(models))
        save(f"D_{stage}_diagnostics.csv", table_bytes(diagnostics))

    log(f"2. inner folds, starts {starts[0]} to {starts[-1]}")
    inner, models, diagnostics, info, gap_inner = train_and_score(rec, plan, src.folds, epochs, starts, "inner", log)
    save_stage("inner", inner, models, diagnostics)
    log("3. thresholds")
    save("thresholds_locked.json", json_bytes({"rule": "Youden on the pooled inner scores of the start; epochs locked in step 5.5", "main_lock_sha256": lock_main, "inner_scores_sha256": hashes["D_inner_scores.csv"], "thresholds": thresholds(rec, inner)}))
    lock = hashes["thresholds_locked.json"]
    locked = json.loads((out / "thresholds_locked.json").read_bytes())["thresholds"]
    require(len(locked) == len(starts) * len(plan.blocks), "thresholds are not complete")
    log(f"{len(locked)} thresholds locked before any outer training: SHA-256 {lock}")
    log("4. outer training sets and outer test folds, once per start")
    outer, models, diagnostics, info_outer, gap_outer = train_and_score(rec, plan, src.folds, epochs, starts, "outer", log)
    require(info_outer["matlab"] == info["matlab"], "MATLAB version changed during the run")
    save_stage("outer", outer, models, diagnostics)
    log("5. comparison with start 0")
    folds, rows, predictions, summary = compare(rec, outer, locked, auc_main, main, starts)
    save("D_starts.csv", table_bytes(rows))
    save("D_reference_start0.csv", table_bytes(pd.DataFrame([{"start": 0, "folds": len(auc_main), "mean_auc": float(auc_main.mean()), "sd_auc": float(auc_main.std(ddof=1)), **{f"threshold_{q}": v for q, v in spread(list(threshold_main.values())).items()}, "source": "steps 5.5 and 5.6"}])))
    save("D_folds.csv", table_bytes(folds))
    save("D_predictions.csv", table_bytes(predictions))
    save("D_summary.json", json_bytes(summary))
    src.verify()
    require(sha256_file(src.lock) == lock_main and all(sha256_file(out / f) == h for f, h in hashes.items()), "a file changed during the run")
    log(f"frozen settings and {verify_frozen()} frozen files unchanged after the run; stored results unchanged")
    save("manifest.json", json_bytes({"step": "5.7 package 3 (D)", "source": source, "protocol_sha256": P1.PROTOCOL_SHA256, "inputs_sha256": {"starts": STARTS_SHA256, "folds": sha256_file(src.folds), "lock": lock_main, "inner_manifest": src.inner_manifest_sha256, "outer_manifest": src.outer_manifest_sha256},
                                      "matlab": {"inner": info, "outer": info_outer}, "agreement": {"inner": gap_inner, "outer": gap_outer, "limit": AGREEMENT}, "new_trainings": {"inner": len(starts) * 5 * len(plan.blocks), "outer": len(starts) * len(plan.blocks)},
                                      "start_0": "not trained and not scored again", "outer_folds_scored": f"{len(plan.blocks)} per start, each once", "p_values": "not computed", "files_sha256": dict(hashes)}))
    return summary


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--approved", help="date on which the user approved the run on the real data (YYYY-MM-DD)")
    date = a.parse_args().approved
    if not date or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        print("real data are blocked: give the date of the user's approval with --approved YYYY-MM-DD")
        return 2
    if OUT.exists():
        print("results/stage5_7/package3 exists: every start scores the outer test folds only once")
        return 1
    lines = []

    def log(text):
        lines.append(text)
        print(text, flush=True)

    try:
        log(f"run on the real data approved by the user on {date}")
        require(sha256_file(P1.PROTOCOL) == P1.PROTOCOL_SHA256, "the protocol differs from the approved version 1.1")
        d = load_cleveland(ROOT / "data/raw")
        execute(d["X"], d["y"], d["lines"], "cleveland", Sources(FOLDS, INNER, INNER_MANIFEST_SHA256, P1.OUTER, P1.OUTER_MANIFEST_SHA256), OUT, log)
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "FAILED.txt").write_text("\n".join(lines) + "\n\n" + traceback.format_exc())
        raise
    log("no error; no start or fold skipped; every outer test fold scored once per start")
    (OUT / "run_log.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
