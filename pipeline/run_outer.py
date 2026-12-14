"""Stage 5.6: outer-test scores with the selections locked in step 5.5, then the performance metrics.

  python -I pipeline/run_outer.py        Cleveland data, results in results/stage5_6/

The outer test folds are scored once: the run refuses to start if its output folder exists. m, epochs and thresholds
come only from the lock file and are never changed here. Metrics are computed only after the score files of all three
models are complete and hashed (scores_manifest.json). Any problem stops the run; no fold is skipped.
validation/stage5_6_outer_synthetic.py runs the same code on synthetic records.
"""
import json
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
from pipeline.data import INPUTS, load_cleveland, sha256_bytes, sha256_file  # noqa: E402
from pipeline.folds import FoldPlan  # noqa: E402
from pipeline.metrics import rounding_audit, to_score  # noqa: E402
from pipeline.run_inner import (AGREEMENT, FOLDS, FREEZE, FREEZE_SHA256, MATLAB, RULES, RunStopped, anfis_from_parameters,  # noqa: E402
                                inputs_bytes, require, rule_labels, verify_frozen)

INNER = ROOT / "results/stage5_5"
INNER_MANIFEST_SHA256 = "c7f0987e48e6ca8097efe87000b2e5e141a83ca7f6ec25de64eba526be68a875"
LOCK_SHA256 = "74ea1fd209b692692800735702575da3d716133cdc1648dfd67fc3d33a9b3a66"
OUT = ROOT / "results/stage5_6"
MATLAB_FILES = ("mamdani_outer.csv", "anfis_outer.csv", "anfis_outer_models.csv", "anfis_outer_diagnostics.csv", "matlab_info.csv")


@dataclass(frozen=True, eq=False)
class OuterRecords(E.Records):
    """Cleveland records for step 5.6 (outer test folds, approved 2026-12-13). pipeline/evaluate.py is frozen and still
    refuses real records; the checks of its Records class are applied here without changing it."""

    def __post_init__(self):
        if self.source != "cleveland":
            raise ValueError("OuterRecords is only for the Cleveland data")
        E.Records(self.X, self.y, self.lines, "synthetic")


def verify_inner(folder=INNER, manifest_sha256=INNER_MANIFEST_SHA256):
    require(sha256_file(folder / "manifest.json") == manifest_sha256, "the manifest of step 5.5 changed")
    files = json.loads((folder / "manifest.json").read_bytes())["files_sha256"]
    changed = [f for f, h in files.items() if sha256_file(folder / f) != h]
    require(not changed, f"files of step 5.5 changed: {changed}")
    return len(files) + 1


def call_matlab(inputs, rules, folds, selection, out, cwd=ROOT / "matlab", timeout=7200):
    q = ", ".join("'" + str(p).replace("'", "''") + "'" for p in (inputs, rules, folds, selection, out))
    r = subprocess.run([MATLAB, "-batch", f"addpath('{ROOT / 'matlab'}'); score_outer({q});"], cwd=cwd,
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return r.returncode, r.stdout


def selection_used_bytes(selection):
    rows = [(r, k, b["mamdani"]["candidate"], b["anfis"]["candidate"], *(repr(b[m]["threshold"]) for m in E.MODELS))
            for (r, k), b in sorted(selection.items()) if (r, k) != E.FINAL_BLOCK]
    return pd.DataFrame(rows, columns=["repeat", "outer_fold", "m", "epochs", *(f"threshold_{m}" for m in E.MODELS)]).to_csv(index=False, lineterminator="\n").encode("ascii")


def cross_check(plan, rec, selection, mam, anf, models, diagnostics, labels):
    """Scores against the Python reference (Mamdani) and against the exported model parameters (ANFIS)."""
    ref = E.produce(plan, rec, E.MamdaniModel(labels), "outer", selection)
    require(mam[E.KEY].equals(ref[E.KEY]), "Mamdani keys differ between MATLAB and Python")
    d_m = float(np.abs(mam["score"] - ref["score"]).max())
    want = [(r, k, 0, int(b["anfis"]["candidate"])) for (r, k), b in sorted(selection.items()) if (r, k) != E.FINAL_BLOCK]
    key = ["repeat", "outer_fold", "inner_fold", "epochs"]
    for name, t in (("models", models), ("diagnostics", diagnostics)):
        require(list(t[key].itertuples(index=False, name=None)) == want, f"ANFIS {name}: blocks or epochs differ from the lock file")
    sizes = {s.key[:2]: (len(s.train_lines), len(s.eval_lines)) for s in plan.splits() if s.inner_fold == 0}
    require(all((d.n_train, d.n_test) == sizes[(d.repeat, d.outer_fold)] and d.epochs_run == d.epochs and d.warnings == 0 and d.nonfinite_scores == 0
                for d in diagnostics.itertuples()), "ANFIS diagnostics: wrong training size, epoch number, warning or NaN")
    par, d_a = models.set_index(key), 0.0
    for (r, k, j, c), h in anf.groupby(["repeat", "outer_fold", "inner_fold", "candidate"]):
        p = par.loc[(r, k, j, int(c))].to_numpy(float)
        d_a = max(d_a, float(np.abs(100 * (anfis_from_parameters(rec.take(h["line"].to_numpy())[0], p[:18], p[18:]) - h["score"].to_numpy())).max()))
    require(d_m <= AGREEMENT and d_a <= AGREEMENT, f"MATLAB and Python scores differ: Mamdani {d_m:.2e}, ANFIS {d_a:.2e}")
    return d_m, d_a


def table_bytes(df):
    return df.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("ascii")


def json_bytes(doc):
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("ascii")


def execute(X, y, lines, source, rules, folds, lock, lock_sha256, out, log):
    """Scores every outer test fold once with the locked selection, then computes the metrics. out must not exist."""
    out = Path(out)
    require(not out.exists(), f"{out.name} exists: the outer test folds are scored only once")
    rec = (E.Records if source == "synthetic" else OuterRecords)(np.asarray(X, float), np.asarray(y).astype(int), np.asarray(lines), source)
    plan = FoldPlan(pd.read_csv(folds))
    selection = E.read_selection(lock, lock_sha256)
    require(set(selection) == set(plan.blocks), "lock file and fold plan name different blocks")
    log(f"frozen settings and {verify_frozen()} frozen files unchanged before the run")
    before = {"rules": sha256_file(rules), "folds": sha256_file(folds), "lock": sha256_file(lock)}
    log(f"lock file of step 5.5: SHA-256 {before['lock']}")
    out.mkdir(parents=True)
    hashes = {}

    def save(name, data):
        log(f"{name}: {E.write_once(out / name, data)}")
        hashes[name] = sha256_bytes(data)

    save("inputs.csv", inputs_bytes(rec.X, rec.y, rec.lines))
    save("selection_used.csv", selection_used_bytes(selection))
    tmp = Path(tempfile.mkdtemp(prefix="outer_"))
    try:
        code, text = call_matlab(out / "inputs.csv", rules, folds, out / "selection_used.csv", tmp)
        error = (tmp / "matlab_error.txt").read_text() if (tmp / "matlab_error.txt").exists() else ""
        require(code == 0 and not error and all((tmp / f).exists() for f in MATLAB_FILES), f"MATLAB stopped (exit {code})\n{error or text[-3000:]}")
        raw = {f: (tmp / f).read_bytes() for f in MATLAB_FILES}
        log(text.strip().splitlines()[-1])
        frozen = json.loads(FREEZE.read_bytes())["environment"]
        info = dict(line.split(",", 1) for line in raw["matlab_info.csv"].decode().splitlines()[1:])
        require(info["matlab"] == frozen["matlab"] and info["fuzzy_logic_toolbox"] == frozen["fuzzy_logic_toolbox"], f"MATLAB version differs from the frozen one: {info}")
        require(before == {"rules": sha256_file(rules), "folds": sha256_file(folds), "lock": sha256_file(lock)}
                and all(sha256_file(out / f) == h for f, h in hashes.items()), "an input file changed during the run")
        outer = {}
        for model in ("mamdani", "anfis"):
            outer[model] = E.read_scores(tmp / f"{model}_outer.csv", plan, model, "outer", selection)
            require(sorted(E.scores_csv_bytes(outer[model]).splitlines()) == sorted(raw[f"{model}_outer.csv"].splitlines()), f"{model}: scores changed while being read")
        models, diagnostics = (pd.read_csv(tmp / f"anfis_outer_{n}.csv") for n in ("models", "diagnostics"))
    finally:
        shutil.rmtree(tmp)
    d_m, d_a = cross_check(plan, rec, selection, outer["mamdani"], outer["anfis"], models, diagnostics, rule_labels(rules))
    log(f"MATLAB against Python, largest score difference (0-100): Mamdani {d_m:.1e}, ANFIS recomputed from its parameters {d_a:.1e} (limit {AGREEMENT:g})")
    lr = E.LogisticModel()
    outer["logreg"] = E.produce(plan, rec, lr, "outer", selection)
    log(f"logistic regression: {len(lr.fits)} fits converged, none separated")
    for m, df in outer.items():
        a = [rounding_audit(to_score(m, g["score"], None)) for _, g in df.groupby(["repeat", "outer_fold"])]
        require(not sum(x["ambiguous"] for x in a), f"rounding stop rule: {m}")
        log(f"rounding audit {m}: {len(a)} score sets, 0 gaps that would stop the run, largest merged gap {max(x['max_merged_gap'] for x in a):.1e}")
        save(f"{m}_outer.csv", E.scores_csv_bytes(df))
    for f in MATLAB_FILES[2:]:
        save(f, raw[f])
    save("logreg_outer_models.csv", table_bytes(pd.DataFrame([(*k, f.residual, f.intercept, *f.coef) for k, f in sorted(lr.fits.items())],
                                                             columns=["repeat", "outer_fold", "inner_fold", "score_equation_residual", "intercept", *INPUTS])))
    save("scores_manifest.json", json_bytes({"state": "scores of all three models complete; no metric computed yet", "lock_sha256": before["lock"], "files_sha256": dict(hashes)}))

    res = E.evaluate(plan, rec, selection, outer)
    save("metrics_folds.csv", table_bytes(res["folds"]))
    save("metrics_summary.csv", table_bytes(res["summary"]))
    save("confusion.json", json_bytes(res["confusion"]))
    save("auc_differences.csv", table_bytes(res["differences"]))
    save("predictions.csv", table_bytes(res["predictions"]))
    require(sha256_file(lock) == before["lock"] and all(sha256_file(out / f) == h for f, h in hashes.items()), "a file changed while the metrics were computed")
    log(f"frozen settings and {verify_frozen()} frozen files unchanged after the run; lock file unchanged")
    save("manifest.json", json_bytes({"step": "5.6 outer test", "source": source, "freeze_sha256": FREEZE_SHA256, "lock_sha256": before["lock"], "rules_sha256": before["rules"], "folds_sha256": before["folds"],
                                      "matlab": info, "agreement": {"mamdani": d_m, "anfis": d_a, "limit": AGREEMENT}, "files_sha256": dict(hashes)}))
    return res


def main():
    lines = []

    def log(text):
        lines.append(text)
        print(text, flush=True)

    if OUT.exists():
        print("results/stage5_6 exists: the outer test folds are scored only once")
        return 1
    try:
        log(f"{verify_inner()} files of step 5.5 unchanged")
        d = load_cleveland(ROOT / "data/raw")
        require(sha256_bytes(inputs_bytes(d["X"], d["y"], d["lines"])) == sha256_file(INNER / "inputs.csv"), "records differ from those of step 5.5")
        execute(d["X"], d["y"], d["lines"], "cleveland", RULES, FOLDS, INNER / "selection_locked.json", LOCK_SHA256, OUT, log)
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "FAILED.txt").write_text("\n".join(lines) + "\n\n" + traceback.format_exc())
        raise
    log("no error; no fold skipped; every outer test fold scored once")
    return 0


if __name__ == "__main__":
    sys.exit(main())
