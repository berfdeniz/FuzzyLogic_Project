"""Final models on all 303 Cleveland records, for the figures and the external test.

Nothing is selected here: m, the number of epochs and the thresholds are those of the final-model block (0/0) in the
lock file of step 5.5. Mamdani: the stored rule table of that block. ANFIS: one training in MATLAB from the frozen
starting point 0. Logistic regression: one fit in Python. No performance is computed, because the records are the
training records; the performance estimate of the study is the nested cross-validation of step 5.6.

  python -I pipeline/run_final_models.py --approved YYYY-MM-DD      results in results/final_models/

An existing output folder is refused. validation/stage6_external_synthetic.py runs the same code on synthetic records.
"""
import argparse
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import evaluate as E  # noqa: E402
from pipeline import variant_measures as M  # noqa: E402
from pipeline.data import load_cleveland, sha256_bytes, sha256_file, validation_reasons  # noqa: E402
from pipeline.logreg import fit_logistic  # noqa: E402
from pipeline.run_inner import AGREEMENT, FREEZE, INPUTS, MATLAB, anfis_from_parameters, inputs_bytes, require, verify_frozen  # noqa: E402
from pipeline.run_outer import json_bytes, table_bytes  # noqa: E402

OUT = ROOT / "results/final_models"
RULE_COLUMNS = ["rule", "age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf", "S", "p_tilde", "p_star", "out_mf", "label"]


def matlab(call, cwd=ROOT / "matlab", timeout=3600):
    r = subprocess.run([MATLAB, "-batch", f"addpath('{ROOT / 'matlab'}'); {call};"], cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return r.returncode, r.stdout


def quoted(*paths):
    return ["'" + str(p).replace("'", "''") + "'" for p in paths]


def call_train(inputs, epochs, out):
    a, b = quoted(inputs, out)
    return matlab(f"train_final_anfis({a}, {int(epochs)}, {b})")


def finished(code, text, folder, needed):
    """MATLAB ended without error or warning, wrote every file and has the frozen version. Returns its information."""
    error = (folder / "matlab_error.txt").read_text() if (folder / "matlab_error.txt").exists() else ""
    require(code == 0 and not error and all((folder / f).exists() for f in (*needed, "matlab_info.csv")), f"MATLAB stopped (exit {code})\n{error or text[-3000:]}")
    require("warning" not in text.lower(), f"MATLAB printed a warning\n{text[-3000:]}")
    info, frozen = dict(line.split(",", 1) for line in (folder / "matlab_info.csv").read_text().splitlines()[1:]), json.loads(FREEZE.read_bytes())["environment"]
    require(info["matlab"] == frozen["matlab"] and info["fuzzy_logic_toolbox"] == frozen["fuzzy_logic_toolbox"] and info["warnings"] == "0" and info["complete"] == "yes", f"MATLAB version differs from the frozen one or the run is not complete: {info}")
    return info


class Folder:
    """Output folder that must not exist; every file is written once and hashed."""

    def __init__(self, out, log):
        self.out, self.log, self.hashes = Path(out), log, {}
        require(not self.out.exists(), f"{self.out.name} exists: this step runs only once")

    def save(self, name, data):
        self.out.mkdir(parents=True, exist_ok=True)
        E.write_once(self.out / name, data)
        self.hashes[name] = sha256_bytes(data)
        require(sha256_file(self.out / name) == self.hashes[name], f"{name} was not written correctly")
        self.log(f"{name}: SHA-256 {self.hashes[name]}")

    def finish(self, manifest):
        require(all(sha256_file(self.out / f) == h for f, h in self.hashes.items()), "an output file changed during the run")
        self.save("manifest.json", json_bytes({"files_sha256": dict(self.hashes), **manifest}))


def execute(X, y, lines, source, src, out, log):
    X, y, lines, folder = np.asarray(X, float), np.asarray(y).astype(int), np.asarray(lines), Folder(out, log)
    log(f"frozen settings and {verify_frozen()} frozen files unchanged before the run")
    src.verify()
    require(inputs_bytes(X, y, lines) == (src.outer / "inputs.csv").read_bytes() and not any(validation_reasons(X)), "records differ from those of steps 5.5 and 5.6")
    lock = E.read_selection(src.lock, sha256_file(src.lock))[E.FINAL_BLOCK]
    chosen = {m: {"candidate": lock[m]["candidate"], "threshold": lock[m]["threshold"]} for m in E.MODELS}
    log(f"locked choices of the final-model block: {chosen}")

    t = pd.read_csv(src.rules)
    t = t[(t["repeat"] == 0) & (t["outer_fold"] == 0) & (t["inner_fold"] == 0) & (t["m"] == float(chosen["mamdani"]["candidate"]))].sort_values("rule")
    require(len(t) == 108 and t["rule"].tolist() == list(range(1, 109)) and (t["n_train"] == len(X)).all(), "the stored rule table of the final-model block is not complete")

    tmp = Path(tempfile.mkdtemp(prefix="final_"))
    try:
        (tmp / "train.csv").write_bytes(inputs_bytes(X, y, lines))
        code, text = call_train(tmp / "train.csv", chosen["anfis"]["candidate"], tmp)
        info = finished(code, text, tmp, ("anfis_parameters.csv", "anfis_training_scores.csv", "heart_risk_anfis_final.fis"))
        parameters, fis = (tmp / "anfis_parameters.csv").read_bytes(), (tmp / "heart_risk_anfis_final.fis").read_bytes()
        p, s = pd.read_csv(io.BytesIO(parameters)), pd.read_csv(tmp / "anfis_training_scores.csv")
    finally:
        shutil.rmtree(tmp)
    log(text.strip().splitlines()[-1])
    require(info["records"] == str(len(X)) and info["epochs_run"] == chosen["anfis"]["candidate"] == str(p["epochs"][0]) and p.shape == (1, 51) and np.isfinite(p.to_numpy(float)).all(), "the ANFIS training is not complete")
    v = p.to_numpy(float)[0, 1:]
    require(np.array_equal(s["line"], lines), "ANFIS training scores are not complete")
    gap = float(100 * np.abs(anfis_from_parameters(X, v[:18], v[18:]) - s["score"]).max())
    require(gap <= AGREEMENT, f"MATLAB and Python ANFIS scores differ by {gap:.2e}")
    log(f"ANFIS recomputed from its 50 parameters in Python: largest difference {gap:.1e} (0-100, limit {AGREEMENT:g}); .fis file against the model {float(info['largest_difference_fis_file']):.1e}")

    fit = fit_logistic(X, y)
    log(f"logistic regression: converged, classes not separated, largest residual of the score equations {fit.residual:.1e}")

    folder.save("mamdani_rules.csv", table_bytes(t[RULE_COLUMNS]))
    folder.save("anfis_parameters.csv", parameters)
    folder.save("heart_risk_anfis_final.fis", fis)
    folder.save("logreg_coefficients.csv", table_bytes(pd.DataFrame([[fit.intercept, *fit.coef, fit.residual]], columns=["intercept", *INPUTS, "score_equation_residual"])))
    folder.save("thresholds.json", json_bytes(chosen))
    src.verify()
    log(f"frozen settings and {verify_frozen()} frozen files unchanged after the run")
    folder.finish({"step": "final models on all Cleveland records", "source": source, "records": len(X), "performance": "not computed", "inputs_sha256": src.hashes(), "matlab": info, "agreement_anfis": gap})
    return chosen


def run_once(out, analysis, description):
    """Command line of a real run: approval date, one run per output folder, error record without local paths."""
    a = argparse.ArgumentParser(description=description)
    a.add_argument("--approved", help="date on which the user approved the run on the real data (YYYY-MM-DD)")
    date = a.parse_args().approved
    if not date or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        print("real data are blocked: give the date of the user's approval with --approved YYYY-MM-DD")
        return 2
    if out.exists():
        print(f"{out.name} exists: this step runs only once")
        return 1
    lines = []

    def log(text):
        lines.append(text)
        print(text, flush=True)

    try:
        log(f"run on the real data approved by the user on {date}")
        analysis(out, log)
    except Exception:
        out.mkdir(parents=True, exist_ok=True)
        (out / "FAILED.txt").write_text(("\n".join(lines) + "\n\n" + traceback.format_exc()).replace(f"{ROOT}/", ""))
        raise
    (out / "run_log.txt").write_text("\n".join(lines) + "\n")
    return 0


def main():
    def analysis(out, log):
        d = load_cleveland(ROOT / "data/raw")
        execute(d["X"], d["y"], d["lines"], "cleveland", M.REAL, out, log)

    return run_once(OUT, analysis, "Final models on all Cleveland records")


if __name__ == "__main__":
    sys.exit(main())
