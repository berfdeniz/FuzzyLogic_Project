from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.data import sha256_bytes
from pipeline.rules import CELLS, M_CANDIDATES, generate_rules

OUT_LABELS = ("Low", "Medium", "High")


def positions(lines_all, lines_subset):
    lines_all = np.asarray(lines_all)
    lines_subset = np.asarray(lines_subset)
    pos = np.searchsorted(lines_all, lines_subset)
    if np.any(pos >= len(lines_all)) or not np.array_equal(lines_all[pos], lines_subset):
        raise KeyError("split refers to records that are not in the data")
    return pos


class FoldLog:
    def __init__(self, name):
        self.name = name
        self.entries = []


def run_consumer(plan, consumer):
    log = FoldLog(consumer.name)
    for split in plan.splits():
        log.entries.append((split.key, *split.fingerprint()))
        consumer(split)
    return log


class RuleGenerationJob:
    name = "mamdani-rule-generation"

    def __init__(self, X, y, lines, spec, ms=M_CANDIDATES, allow_placeholder=False):
        if not spec.is_final and not allow_placeholder:
            raise RuntimeError(f"membership functions '{spec.name}' are not final; rule generation is blocked")
        lines = np.asarray(lines)
        if np.any(np.diff(lines) <= 0):
            raise ValueError("lines must be strictly increasing")
        self.X = np.asarray(X, float)
        self.y = np.asarray(y)
        self.lines = lines
        self.spec = spec
        self.ms = tuple(ms)
        self.tables = {}

    def __call__(self, split):
        tr = positions(self.lines, split.train_lines)
        for m in self.ms:
            self.tables[split.key + (m,)] = generate_rules(self.X[tr], self.y[tr], m, self.spec)


def rule_tables_frame(tables):
    mf = np.array(CELLS) + 1
    frames = []
    for (r, k, j, m), t in sorted(tables.items()):
        frames.append(pd.DataFrame({
            "repeat": r, "outer_fold": k, "inner_fold": j, "m": m, "rule": np.arange(1, len(CELLS) + 1),
            "age_mf": mf[:, 0], "cp_mf": mf[:, 1], "hr_mf": mf[:, 2], "op_mf": mf[:, 3], "ex_mf": mf[:, 4],
            "n_train": t.n_train, "p0": t.p0, "S": t.S, "Y": t.Y, "p_tilde": t.p_tilde, "v": t.v,
            "p_star": t.p_star, "out_mf": t.label + 1, "label": np.array(OUT_LABELS)[t.label],
            "supported": t.supported.astype(int), "changed": t.changed.astype(int),
            "near_threshold": t.near_threshold.astype(int), "kkt": t.kkt, "solver": t.solver}))
    return pd.concat(frames, ignore_index=True)


def write_rule_tables(tables, path):
    data = rule_tables_frame(tables).to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("ascii")
    Path(path).write_bytes(data)
    return sha256_bytes(data)


def read_rule_tables(path):
    return pd.read_csv(path)
