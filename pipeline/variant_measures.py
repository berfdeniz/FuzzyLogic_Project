"""Common parts of the Stage 5.7 analyses E, F and G (protocol 1.1, decision 7): stored main results, output folder,
measures and the start of a real run.

Every variant is compared with the stored results of step 5.6 of the same model on the same 50 outer folds; each side
uses its own locked threshold. The metric functions are the frozen ones of pipeline/metrics.py. evaluate() is not used,
because it computes p values; nothing here computes one. No variant is ranked or selected.
"""
import argparse
import json
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import evaluate as E
from pipeline import run_package1 as P1
from pipeline import variants as V
from pipeline.data import load_cleveland, sha256_bytes, sha256_file
from pipeline.metrics import THRESHOLD_METRICS, auc, confusion, summarise, threshold_metrics, to_score
from pipeline.run_inner import FOLDS, ROOT, RULES, inputs_bytes, require, verify_frozen
from pipeline.run_outer import INNER, INNER_MANIFEST_SHA256, table_bytes, verify_inner

METRICS = ("auc",) + THRESHOLD_METRICS
BLOCK = ["repeat", "outer_fold"]


@dataclass(frozen=True)
class Sources:
    """Rule tables, folds and stored results of the main analysis. Nothing in them is changed."""
    rules: Path
    folds: Path
    inner: Path
    inner_manifest_sha256: str
    outer: Path
    outer_manifest_sha256: str

    @property
    def lock(self):
        return self.inner / "selection_locked.json"

    def verify(self):
        """Every file against its manifest, and both steps against the same rule tables, folds, records and lock file."""
        n = verify_inner(self.inner, self.inner_manifest_sha256), P1.verify_outer(self.outer, self.outer_manifest_sha256)
        a, b = (json.loads((f / "manifest.json").read_bytes()) for f in (self.inner, self.outer))
        require(all(sha256_file(getattr(self, k)) == a[f"{k}_sha256"] == b[f"{k}_sha256"] for k in ("rules", "folds")), "steps 5.5 and 5.6 used other rule tables or folds")
        require(sha256_file(self.lock) == a["files_sha256"]["selection_locked.json"] == b["lock_sha256"], "step 5.6 used another lock file")
        require(a["files_sha256"]["inputs.csv"] == b["files_sha256"]["inputs.csv"], "steps 5.5 and 5.6 used other records")
        return n

    def hashes(self):
        return {"rules": sha256_file(self.rules), "folds": sha256_file(self.folds), "lock": sha256_file(self.lock),
                "inner_manifest": self.inner_manifest_sha256, "outer_manifest": self.outer_manifest_sha256}


REAL = Sources(RULES, FOLDS, INNER, INNER_MANIFEST_SHA256, P1.OUTER, P1.OUTER_MANIFEST_SHA256)


class Run:
    """One analysis: checks before the start, output folder that must not exist, every file written once and hashed."""

    def __init__(self, X, y, lines, source, src, out, log):
        self.out, self.src, self.log, self.hashes, self.source = Path(out), src, log, {}, source
        require(not self.out.exists(), f"{self.out.name} exists: the outer test folds are scored only once")
        log(f"frozen settings and {verify_frozen()} frozen files unchanged before the run")
        log("{} files of step 5.5 and {} files of step 5.6 unchanged; same rule tables, folds and lock file".format(*src.verify()))
        self.main = (E.Records if source == "synthetic" else V.VariantRecords)(np.asarray(X, float), np.asarray(y).astype(int), np.asarray(lines), source)
        require(inputs_bytes(self.main.X, self.main.y, self.main.lines) == (src.outer / "inputs.csv").read_bytes(), "records differ from those of step 5.6")
        self.plan, self.lock_main = V.outer_plan(src.folds), E.read_selection(src.lock, sha256_file(src.lock))
        require(set(self.plan.blocks) == set(self.lock_main) - {E.FINAL_BLOCK}, "lock file and fold plan name different blocks")
        self.before = src.hashes()
        self.out.mkdir(parents=True)

    def save(self, name, data):
        state = E.write_once(self.out / name, data)
        self.hashes[name] = sha256_bytes(data)
        require(sha256_file(self.out / name) == self.hashes[name], f"{name} was not written correctly")
        self.log(f"{name}: {state}")

    def lock(self, selection, inner):
        """Selection written and hashed before any outer score, then read back."""
        self.save("selection_locked.json", E.selection_bytes(selection, inner))
        sha = self.hashes["selection_locked.json"]
        selection = E.read_selection(self.out / "selection_locked.json", sha)
        require(set(selection) == set(self.plan.blocks), "selection is not complete")
        self.log(f"selection of {len(selection)} blocks locked before any outer score: SHA-256 {sha}")
        return selection

    def finish(self, manifest):
        self.src.verify()
        require(self.src.hashes() == self.before and all(sha256_file(self.out / f) == h for f, h in self.hashes.items()), "a file changed during the run")
        self.log(f"frozen settings and {verify_frozen()} frozen files unchanged after the run; stored results unchanged")
        doc = {"source": self.source, "protocol_sha256": P1.PROTOCOL_SHA256, "inputs_sha256": self.before, "outer_folds_scored": f"{len(self.plan.blocks)} per model, each once",
               "p_values": "not computed", "files_sha256": dict(self.hashes), **manifest}
        self.save("manifest.json", (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("ascii"))


def compare(run, selection, outer):
    """Measures of decision 7 for every model in outer. Returns tables for the folds, the metrics, the AUC differences and
    the predictions, and a dictionary with the selections and the changed classes."""
    main_folds, main_predictions = (pd.read_csv(run.src.outer / f, dtype={"candidate": str}) for f in ("metrics_folds.csv", "predictions.csv"))
    folds, predictions, summary, differences, text = [], [], [], [], {}
    for model, df in outer.items():
        old = main_folds[main_folds["model"] == model].set_index(BLOCK).sort_index()
        p0 = main_predictions[main_predictions["model"] == model].set_index([*BLOCK, "line"]).sort_index()
        require(list(old.index) == sorted(run.plan.blocks) and all((old.loc[b, "candidate"], old.loc[b, "threshold"]) == (run.lock_main[b][model]["candidate"], run.lock_main[b][model]["threshold"]) for b in old.index),
                f"{model}: step 5.6 and the lock file do not belong together")
        rows, parts = [], []
        for b, g in df.groupby(BLOCK, sort=True):
            line, t = g["line"].to_numpy(), selection[b][model]["threshold"]
            y, s = run.main.take(line)[1], to_score(model, g["score"])
            cm = confusion(y, s >= t)
            part = pd.DataFrame({"model": model, "repeat": b[0], "outer_fold": b[1], "line": line, "y": y, "score_variant": s, "positive_variant": (s >= t).astype(int)}).sort_values("line", ignore_index=True)
            ref = p0.loc[b]
            require(np.array_equal(ref.index, part["line"]) and np.array_equal(ref["y"], part["y"]), f"{model}: the two analyses do not hold the same predictions")
            part.insert(5, "score_main", ref["score"].to_numpy())
            part.insert(6, "positive_main", ref["positive"].to_numpy())
            part["class_changed"] = (part["positive_main"] != part["positive_variant"]).astype(int)
            new = {"auc": auc(y, s), **threshold_metrics(cm)}
            rows.append({"model": model, "repeat": b[0], "outer_fold": b[1], "n_test": len(y), "candidate_main": run.lock_main[b][model]["candidate"], "candidate_variant": selection[b][model]["candidate"],
                         "threshold_main": run.lock_main[b][model]["threshold"], "threshold_variant": t, **{f"{q}_{side}": v for q in METRICS for side, v in (("main", old.loc[b, q]), ("variant", new[q]))},
                         "auc_difference": new["auc"] - old.loc[b, "auc"], **{f"{k}_variant": v for k, v in cm.items()}, "classes_changed": int(part["class_changed"].sum())})
            parts.append(part)
        f, p = pd.DataFrame(rows), pd.concat(parts, ignore_index=True)
        require(len(f) == len(run.plan.blocks) and len(p) == len(p0) == len(df), f"{model}: outer predictions are not complete")
        folds.append(f)
        predictions.append(p)
        summary += [{"model": model, "metric": q, **{f"{side}_{k}": v for side in ("main", "variant") for k, v in summarise(f[f"{q}_{side}"]).items() if k != "n_defined"}} for q in METRICS]
        differences.append({"model": model, **V.difference_summary(f.set_index(BLOCK)["auc_variant"], f.set_index(BLOCK)["auc_main"])})
        hit, gap = p.groupby("line")["class_changed"].max(), (f["threshold_variant"] - f["threshold_main"]).abs()
        text[model] = {"selection": {"main": f["candidate_main"].value_counts().to_dict(), "variant": f["candidate_variant"].value_counts().to_dict(), "blocks_with_another_candidate": int((f["candidate_main"] != f["candidate_variant"]).sum()), "blocks": len(f),
                                     "threshold_absolute_difference": {"median": float(gap.median()), "max": float(gap.max())}},
                       "classes": {"thresholds": "each side with its own locked threshold", "predictions": len(p), "predictions_changed": int(p["class_changed"].sum()), "share_of_predictions": float(p["class_changed"].mean()),
                                   "to_positive": int((p["positive_variant"] > p["positive_main"]).sum()), "to_negative": int((p["positive_variant"] < p["positive_main"]).sum()),
                                   "records": len(hit), "records_changed_at_least_once": int(hit.sum()), "share_of_records": float(hit.mean())}}
    return pd.concat(folds, ignore_index=True), pd.DataFrame(summary), pd.DataFrame(differences), pd.concat(predictions, ignore_index=True), text


def save_measures(run, letter, selection, outer):
    folds, summary, differences, predictions, text = compare(run, selection, outer)
    for name, t in (("folds", folds), ("metrics_summary", summary), ("auc_differences", differences), ("predictions", predictions)):
        run.save(f"{letter}_{name}.csv", table_bytes(t))
    run.save(f"{letter}_summary.json", (json.dumps(text, indent=1, sort_keys=True) + "\n").encode("ascii"))
    for m, d in zip(outer, differences.itertuples()):
        run.log(f"{m}: mean AUC {d.mean_auc_variant:.4f} (main analysis {d.mean_auc_main:.4f}), {text[m]['classes']['predictions_changed']} of {text[m]['classes']['predictions']} classes changed")
    return text


def real_run(out, analysis, description):
    """Command line of a real run: approval date, protocol hash, one run per output folder, error record."""
    a = argparse.ArgumentParser(description=description)
    a.add_argument("--approved", help="date on which the user approved the run on the real data (YYYY-MM-DD)")
    date = a.parse_args().approved
    if not date or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        print("real data are blocked: give the date of the user's approval with --approved YYYY-MM-DD")
        return 2
    if out.exists():
        print(f"{out.name} exists: the outer test folds are scored only once")
        return 1
    lines = []

    def log(text):
        lines.append(text)
        print(text, flush=True)

    try:
        log(f"run on the real data approved by the user on {date}")
        require(sha256_file(P1.PROTOCOL) == P1.PROTOCOL_SHA256, "the protocol differs from the approved version 1.1")
        analysis(load_cleveland(ROOT / "data/raw"), out, log)
    except Exception:
        out.mkdir(parents=True, exist_ok=True)
        (out / "FAILED.txt").write_text(("\n".join(lines) + "\n\n" + traceback.format_exc()).replace(f"{ROOT}/", ""))
        raise
    log("no error; no fold skipped; every outer test fold scored once per model")
    (out / "run_log.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit("this file only holds common parts")
