import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.mf import FAR

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
INPUTS = ("age", "cp_asym", "hr_pct", "oldpeak", "exang")
CONTINUOUS = (("age", 0), ("hr_pct", 2), ("oldpeak", 3))
BINARY = (("cp_asym", 1), ("exang", 4))
RANGES = {"age": (25.0, 80.0), "hr_pct": (40.0, 130.0), "oldpeak": (0.0, 6.5)}
INPUT_LIMIT = FAR
CLEVELAND_FILE = "processed.cleveland.data"
CLEVELAND_SHA256 = "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def derive_inputs(raw):
    age = raw["age"].to_numpy(float)
    cp = raw["cp"].to_numpy(float)
    cp_asym = np.where(cp == 4, 1.0, np.where(np.isin(cp, (1.0, 2.0, 3.0)), 0.0, np.nan))
    with np.errstate(divide="ignore", invalid="ignore"):
        hr_pct = 100.0 * raw["thalach"].to_numpy(float) / (208.0 - 0.7 * age)
    return np.c_[age, cp_asym, hr_pct, raw["oldpeak"].to_numpy(float), raw["exang"].to_numpy(float)]


def validation_reasons(X):
    X = np.asarray(X, float)
    out = []
    for row in X:
        r = [f"{v} not finite" if not np.isfinite(row[k]) else f"{v} outside [-{INPUT_LIMIT:g}, {INPUT_LIMIT:g}]"
             for v, k in CONTINUOUS if not (np.isfinite(row[k]) and abs(row[k]) <= INPUT_LIMIT)]
        r += [f"{v} not in {{0,1}}" for v, k in BINARY if row[k] not in (0.0, 1.0)]
        out.append(r)
    return out


def out_of_range_counts(X):
    X = np.asarray(X, float)
    return {v: int(np.sum(np.isfinite(X[:, k]) & ((X[:, k] < RANGES[v][0]) | (X[:, k] > RANGES[v][1]))))
            for v, k in CONTINUOUS}


def load_cleveland(raw_dir, expected_sha256=CLEVELAND_SHA256):
    path = Path(raw_dir) / CLEVELAND_FILE
    data = path.read_bytes()
    digest = sha256_bytes(data)
    if digest != expected_sha256:
        raise ValueError(f"{path}: SHA-256 {digest} does not match {expected_sha256}")
    raw = pd.read_csv(io.BytesIO(data), header=None, names=COLS, na_values=["?", "-9", "-9.0"])
    num = raw["num"].to_numpy(float)
    if not np.all(np.isfinite(num) & (num >= 0)):
        raise ValueError("target column num has missing or negative values")
    return {"path": path, "sha256": digest, "raw": raw, "X": derive_inputs(raw),
            "y": (num > 0).astype(int), "lines": np.arange(1, len(raw) + 1)}
