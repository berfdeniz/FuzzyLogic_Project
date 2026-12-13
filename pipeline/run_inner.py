"""Stage 5.5: inner-fold scores of the three models, candidate and threshold selection, and the lock file.

  python -I pipeline/run_inner.py        Cleveland data, results in results/stage5_5/

Outer test folds are not scored and no performance metric is computed. Every output is written once: a second run must
reproduce identical files, otherwise it stops. validation/stage5_5_inner_synthetic.py runs the same code on synthetic
records. Any problem stops the run; no fold is skipped.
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
from pipeline.mf import BINARY_TRAP, trapmf  # noqa: E402

MATLAB = "/Applications/MATLAB_R2026b.app/bin/matlab"
FREEZE = ROOT / "data/freeze/stage5_settings.json"
FREEZE_SHA256 = "a917b66542538b64c8af913de2d993699d71fd026601510e06f089769d3adae2"
RULES, FOLDS = ROOT / "data/rules/cleveland_rule_tables.csv", ROOT / "data/splits/cleveland_nested_cv_folds.csv"
OUT = ROOT / "results/stage5_5"
AGREEMENT = 1e-6
MATLAB_FILES = ("mamdani_inner.csv", "anfis_inner.csv", "anfis_inner_models.csv", "anfis_inner_diagnostics.csv", "matlab_info.csv")


class RunStopped(RuntimeError):
    pass


@dataclass(frozen=True, eq=False)
class InnerRecords(E.Records):
    """Cleveland records for step 5.5 (inner folds only, approved 2026-12-13). pipeline/evaluate.py is frozen and still
    refuses real records; the checks of its Records class are applied here without changing it."""

    def __post_init__(self):
        if self.source != "cleveland":
            raise ValueError("InnerRecords is only for the Cleveland data")
        E.Records(self.X, self.y, self.lines, "synthetic")


def require(ok, message):
    if not ok:
        raise RunStopped(message)


def verify_frozen():
    require(sha256_file(FREEZE) == FREEZE_SHA256, "the frozen settings file changed")
    files = json.loads(FREEZE.read_bytes())["files_sha256"]
    changed = [p for p, h in files.items() if not (ROOT / p).exists() or sha256_file(ROOT / p) != h]
    require(not changed, f"frozen files changed: {changed}")
    return len(files)


def inputs_bytes(X, y, lines):
    f = pd.DataFrame(X, columns=list(INPUTS))
    f.insert(0, "line", lines)
    f["y"] = y
    return f.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("ascii")


def call_matlab(inputs, rules, folds, out, cwd=ROOT / "matlab", timeout=7200):
    q = [str(p).replace("'", "''") for p in (inputs, rules, folds, out)]
    r = subprocess.run([MATLAB, "-batch", f"addpath('{ROOT / 'matlab'}'); score_inner('{q[0]}', '{q[1]}', '{q[2]}', '{q[3]}');"], cwd=cwd,
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return r.returncode, r.stdout


def rule_labels(path):
    t = pd.read_csv(path, usecols=["repeat", "outer_fold", "inner_fold", "m", "rule", "out_mf"])
    return {(int(r), int(k), int(j), float(m)): g.sort_values("rule")["out_mf"].to_numpy() - 1
            for (r, k, j, m), g in t.groupby(["repeat", "outer_fold", "inner_fold", "m"])}


def anfis_from_parameters(X, g, c):
    """Prediction of a trained ANFIS recomputed from its exported parameters (18 gbell values, 32 constants)."""
    mu, q = {}, 0
    for j in range(5):
        if j in (1, 4):
            mu[j] = [trapmf(X[:, j], *p) for _, p in BINARY_TRAP]
        else:
            mu[j] = [1 / (1 + np.abs((X[:, j] - g[q + 3 * i + 2]) / g[q + 3 * i]) ** (2 * g[q + 3 * i + 1])) for i in range(2)]
            q += 6
    W = np.stack([np.prod([mu[j][r[j]] for j in range(5)], axis=0) for r in np.ndindex(2, 2, 2, 2, 2)], 1)
    return W @ c / W.sum(1)


def cross_check(plan, rec, mam, anf, models, labels):
    ref = E.produce(plan, rec, E.MamdaniModel(labels), "inner")
    require(mam[E.KEY].equals(ref[E.KEY]), "Mamdani keys differ between MATLAB and Python")
    d_m = float(np.abs(mam["score"] - ref["score"]).max())
    key = ["repeat", "outer_fold", "inner_fold", "epochs"]
    par = models.set_index(key)
    require(par.index.is_unique and len(par) == anf[["repeat", "outer_fold", "inner_fold", "candidate"]].drop_duplicates().shape[0], "ANFIS models are not complete")
    d_a = 0.0
    for (r, k, j, c), h in anf.groupby(["repeat", "outer_fold", "inner_fold", "candidate"]):
        p = par.loc[(r, k, j, int(c))].to_numpy(float)
        d_a = max(d_a, float(np.abs(100 * (anfis_from_parameters(rec.take(h["line"].to_numpy())[0], p[:18], p[18:]) - h["score"].to_numpy())).max()))
    require(d_m <= AGREEMENT and d_a <= AGREEMENT, f"MATLAB and Python scores differ: Mamdani {d_m:.2e}, ANFIS {d_a:.2e}")
    return d_m, d_a


def execute(X, y, lines, source, rules, folds, out, log):
    """The complete step for one data set. Returns the selection. Files go to out (written once)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = (E.Records if source == "synthetic" else InnerRecords)(np.asarray(X, float), np.asarray(y).astype(int), np.asarray(lines), source)
    plan = FoldPlan(pd.read_csv(folds))
    hashes = {}

    def save(name, data):
        log(f"{name}: {E.write_once(out / name, data)}")
        hashes[name] = sha256_bytes(data)

    n = verify_frozen()
    log(f"frozen settings and {n} frozen files unchanged before the run")
    before = {"rules": sha256_file(rules), "folds": sha256_file(folds)}
    save("inputs.csv", inputs_bytes(rec.X, rec.y, rec.lines))
    tmp = Path(tempfile.mkdtemp(prefix="inner_"))
    try:
        code, text = call_matlab(out / "inputs.csv", rules, folds, tmp)
        error = (tmp / "matlab_error.txt").read_text() if (tmp / "matlab_error.txt").exists() else ""
        require(code == 0 and not error and all((tmp / f).exists() for f in MATLAB_FILES), f"MATLAB stopped (exit {code})\n{error or text[-3000:]}")
        raw = {f: (tmp / f).read_bytes() for f in MATLAB_FILES}
    finally:
        shutil.rmtree(tmp)
    log(text.strip().splitlines()[-1])
    frozen = json.loads(FREEZE.read_bytes())["environment"]
    info = dict(line.split(",", 1) for line in raw["matlab_info.csv"].decode().splitlines()[1:])
    require(info["matlab"] == frozen["matlab"] and info["fuzzy_logic_toolbox"] == frozen["fuzzy_logic_toolbox"], f"MATLAB version differs from the frozen one: {info}")
    require(before == {"rules": sha256_file(rules), "folds": sha256_file(folds)} and sha256_file(out / "inputs.csv") == hashes["inputs.csv"], "an input file changed during the run")

    inner = {}
    for model in ("mamdani", "anfis"):
        (out / "_check.csv").write_bytes(raw[f"{model}_inner.csv"])
        inner[model] = E.read_scores(out / "_check.csv", plan, model, "inner")
        (out / "_check.csv").unlink()
        data = E.scores_csv_bytes(inner[model])
        require(sorted(data.splitlines()) == sorted(raw[f"{model}_inner.csv"].splitlines()), f"{model}: scores changed while being read")
        save(f"{model}_inner.csv", data)
    for f in MATLAB_FILES[2:]:
        save(f, raw[f])
    models = pd.read_csv(out / "anfis_inner_models.csv")
    d_m, d_a = cross_check(plan, rec, inner["mamdani"], inner["anfis"], models, rule_labels(rules))
    log(f"MATLAB against Python, largest score difference (0-100): Mamdani {d_m:.1e}, ANFIS recomputed from its parameters {d_a:.1e} (limit {AGREEMENT:g})")

    lr = E.LogisticModel()
    inner["logreg"] = E.produce(plan, rec, lr, "inner")
    save("logreg_inner.csv", E.scores_csv_bytes(inner["logreg"]))
    fits = pd.DataFrame([(*k, f.residual, f.intercept, *f.coef) for k, f in sorted(lr.fits.items())], columns=["repeat", "outer_fold", "inner_fold", "score_equation_residual", "intercept", *INPUTS])
    save("logreg_inner_diagnostics.csv", fits.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("ascii"))
    log(f"logistic regression: {len(fits)} fits converged, none separated")

    audit = {m: [rounding_audit(to_score(m, g["score"], None)) for _, g in df.groupby(["repeat", "outer_fold", "inner_fold", "candidate"])] for m, df in inner.items()}
    for m, a in audit.items():
        log(f"rounding audit {m}: {len(a)} score sets, {sum(x['ambiguous'] for x in a)} gaps that would stop the run, largest merged gap {max(x['max_merged_gap'] for x in a):.1e}")
    selection = E.select(rec, inner)
    data = E.selection_bytes(selection, inner)
    E.lock_selection(out / "selection_locked.json", selection, inner)
    hashes["selection_locked.json"] = sha256_bytes(data)
    require(E.read_selection(out / "selection_locked.json", hashes["selection_locked.json"]).keys() == selection.keys(), "lock file cannot be read back")
    log(f"selection of {len(selection)} blocks locked: SHA-256 {hashes['selection_locked.json']}")
    n = verify_frozen()
    log(f"frozen settings and {n} frozen files unchanged after the run")
    save("manifest.json", (json.dumps({"step": "5.5 inner cross-validation", "source": source, "outer_test_scores": "not produced", "freeze_sha256": FREEZE_SHA256, "rules_sha256": before["rules"],
                                       "folds_sha256": before["folds"], "matlab": info, "agreement": {"mamdani": d_m, "anfis": d_a, "limit": AGREEMENT}, "files_sha256": hashes}, indent=1, sort_keys=True) + "\n").encode("ascii"))
    return selection


def main():
    lines = []

    def log(text):
        lines.append(text)
        print(text, flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    try:
        d = load_cleveland(ROOT / "data/raw")
        execute(d["X"], d["y"], d["lines"], "cleveland", RULES, FOLDS, OUT, log)
    except Exception:
        (OUT / "FAILED.txt").write_text("\n".join(lines) + "\n\n" + traceback.format_exc())
        raise
    log("no error; no fold skipped; outer test folds not scored")
    return 0


if __name__ == "__main__":
    sys.exit(main())
