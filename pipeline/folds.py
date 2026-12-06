import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import StratifiedKFold

from pipeline.data import sha256_bytes

BASE_SEED = 20261205
REPEATS, K_OUTER, K_INNER = 10, 5, 5
COLUMNS = ["repeat", "outer_fold", "line", "set", "inner_fold"]


def derived_seed(base_seed, *key):
    return int(np.random.SeedSequence([base_seed, *key]).generate_state(1)[0])


def _inner_folds(y, k_inner, seed):
    fold = np.zeros(len(y), int)
    skf = StratifiedKFold(n_splits=k_inner, shuffle=True, random_state=seed)
    for j, (_, va) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
        fold[va] = j
    return fold


def make_plan(y, lines, base_seed=BASE_SEED, repeats=REPEATS, k_outer=K_OUTER, k_inner=K_INNER):
    y = np.asarray(y).astype(int)
    lines = np.asarray(lines).astype(int)
    n = len(y)
    seed0 = derived_seed(base_seed, 0)
    blocks = [pd.DataFrame({"repeat": 0, "outer_fold": 0, "line": lines, "set": "train",
                            "inner_fold": _inner_folds(y, k_inner, seed0)})]
    seeds = [{"repeat": 0, "outer_fold": 0, "use": "inner folds of the final-model block", "seed": seed0}]
    for r in range(1, repeats + 1):
        so = derived_seed(base_seed, r)
        seeds.append({"repeat": r, "outer_fold": None, "use": "outer split", "seed": so})
        skf = StratifiedKFold(n_splits=k_outer, shuffle=True, random_state=so)
        for k, (tr, te) in enumerate(skf.split(np.zeros(n), y), start=1):
            si = derived_seed(base_seed, r, k)
            seeds.append({"repeat": r, "outer_fold": k, "use": "inner split", "seed": si})
            inner = np.zeros(n, int)
            inner[tr] = _inner_folds(y[tr], k_inner, si)
            role = np.full(n, "train", dtype=object)
            role[te] = "test"
            blocks.append(pd.DataFrame({"repeat": r, "outer_fold": k, "line": lines, "set": role,
                                        "inner_fold": inner}))
    plan = pd.concat(blocks, ignore_index=True)[COLUMNS]
    plan = plan.sort_values(["repeat", "outer_fold", "line"], kind="stable").reset_index(drop=True)
    info = {"base_seed": base_seed, "repeats": repeats, "k_outer": k_outer, "k_inner": k_inner, "seeds": seeds}
    return plan, info


def plan_csv_bytes(plan):
    return plan[COLUMNS].to_csv(index=False, lineterminator="\n").encode("ascii")


def lines_sha256(lines):
    return sha256_bytes(",".join(str(int(v)) for v in sorted(lines)).encode("ascii"))


@dataclass(frozen=True, eq=False)
class Split:
    repeat: int
    outer_fold: int
    inner_fold: int
    train_lines: np.ndarray
    eval_lines: np.ndarray

    @property
    def key(self):
        return (self.repeat, self.outer_fold, self.inner_fold)

    def fingerprint(self):
        return lines_sha256(self.train_lines), lines_sha256(self.eval_lines)


class FoldPlan:
    def __init__(self, df):
        self.df = df[COLUMNS].sort_values(["repeat", "outer_fold", "line"], kind="stable").reset_index(drop=True)
        self.blocks = {(int(r), int(k)): g for (r, k), g in self.df.groupby(["repeat", "outer_fold"], sort=True)}

    def splits(self):
        for key in sorted(self.blocks):
            g = self.blocks[key]
            train = g[g["set"] == "train"]
            yield Split(key[0], key[1], 0, train["line"].to_numpy(), g.loc[g["set"] == "test", "line"].to_numpy())
            for j in sorted(int(v) for v in train["inner_fold"].unique()):
                yield Split(key[0], key[1], j, train.loc[train["inner_fold"] != j, "line"].to_numpy(),
                            train.loc[train["inner_fold"] == j, "line"].to_numpy())


def fingerprint_table(plan):
    rows = []
    for s in plan.splits():
        a, b = s.fingerprint()
        rows.append({"repeat": s.repeat, "outer_fold": s.outer_fold, "inner_fold": s.inner_fold,
                     "n_train": len(s.train_lines), "n_eval": len(s.eval_lines), "train_sha256": a, "eval_sha256": b})
    return pd.DataFrame(rows)


def fingerprints_csv_bytes(plan):
    return fingerprint_table(plan).to_csv(index=False, lineterminator="\n").encode("ascii")


def _balanced(counts, total, k):
    return all(total // k <= c <= -(-total // k) for c in counts)


def check_plan(df, lines, y=None, repeats=REPEATS, k_outer=K_OUTER, k_inner=K_INNER):
    res = []
    everyone = sorted(np.asarray(lines).astype(int).tolist())
    blocks = {(int(r), int(k)): g for (r, k), g in df.groupby(["repeat", "outer_fold"])}
    expected = {(0, 0)} | {(r, k) for r in range(1, repeats + 1) for k in range(1, k_outer + 1)}
    res.append(("blocks: final-model block + repeats x outer folds, nothing else", set(blocks) == expected,
                f"{len(blocks)} blocks"))
    res.append(("columns and codes well-formed", list(df.columns) == COLUMNS
                and set(df["set"]) <= {"train", "test"} and bool(df["inner_fold"].between(0, k_inner).all()), ""))
    res.append(("every block lists every record exactly once",
                all(sorted(g["line"].tolist()) == everyone for g in blocks.values()), f"n={len(everyone)}"))
    g0 = blocks.get((0, 0))
    res.append(("final-model block: all records in training, inner folds 1..k_inner", g0 is not None
                and bool((g0["set"] == "train").all()) and set(g0["inner_fold"]) == set(range(1, k_inner + 1)), ""))
    outer_ok, inner_ok, partitions = True, True, []
    for r in range(1, repeats + 1):
        tests = [frozenset(blocks[(r, k)].loc[blocks[(r, k)]["set"] == "test", "line"].tolist())
                 for k in range(1, k_outer + 1)]
        outer_ok &= sum(map(len, tests)) == len(everyone) and frozenset().union(*tests) == frozenset(everyone)
        partitions.append(frozenset(tests))
        for k in range(1, k_outer + 1):
            g = blocks[(r, k)]
            inner_ok &= bool(((g["inner_fold"] == 0) == (g["set"] == "test")).all()) \
                and set(g.loc[g["set"] == "train", "inner_fold"]) == set(range(1, k_inner + 1))
    res.append(("outer test folds partition the records in every repeat", outer_ok, ""))
    res.append(("inner folds cover exactly the outer training set (test records: inner_fold 0)", inner_ok, ""))
    res.append(("all repeats have different outer partitions", len(set(partitions)) == repeats, ""))
    n_splits, disjoint, cover, nested = 0, True, True, True
    for s in FoldPlan(df).splits():
        n_splits += 1
        tr, ev = set(s.train_lines.tolist()), set(s.eval_lines.tolist())
        disjoint &= not (tr & ev)
        g = blocks[(s.repeat, s.outer_fold)]
        if s.inner_fold == 0:
            cover &= sorted(tr | ev) == everyone
        else:
            cover &= (tr | ev) == set(g.loc[g["set"] == "train", "line"].tolist())
            nested &= not ((tr | ev) & set(g.loc[g["set"] == "test", "line"].tolist()))
    n_exp = 1 + k_inner + repeats * k_outer * (1 + k_inner)
    res.append(("training and evaluation records disjoint in every split", n_splits == n_exp and disjoint,
                f"{n_splits} splits"))
    res.append(("training + evaluation = all records (outer) or the outer training set (inner)", cover, ""))
    res.append(("outer test records never enter an inner split", nested, ""))
    if y is not None:
        yl = dict(zip(np.asarray(lines).astype(int).tolist(), np.asarray(y).astype(int).tolist()))
        tot = np.bincount([yl[v] for v in everyone], minlength=2)
        strat_out, strat_in = True, True
        for (r, k), g in blocks.items():
            lab = np.array([yl[v] for v in g["line"]])
            trm = (g["set"] == "train").to_numpy()
            inner = g["inner_fold"].to_numpy()
            for c in (0, 1):
                if r > 0:
                    strat_out &= _balanced([int(np.sum((lab == c) & ~trm))], int(tot[c]), k_outer)
                strat_in &= _balanced([int(np.sum((lab == c) & trm & (inner == j))) for j in range(1, k_inner + 1)],
                                      int(np.sum((lab == c) & trm)), k_inner)
        res.append(("outer folds stratified: per-class test counts differ by at most 1", strat_out,
                    f"class totals {tot.tolist()}"))
        res.append(("inner folds stratified within every training set (incl. final-model block)", strat_in, ""))
    return res


def versions():
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "pandas": pd.__version__}


def save_plan(plan, info, out_dir, stem, data_file, data_sha256, generated_by="pipeline/make_folds.py"):
    out_dir = Path(out_dir)
    plan_bytes = plan_csv_bytes(plan)
    fp_bytes = fingerprints_csv_bytes(FoldPlan(plan))
    names = {"plan": f"{stem}_folds.csv", "fingerprints": f"{stem}_fingerprints.csv",
             "manifest": f"{stem}_manifest.json"}
    manifest = {
        "description": "Repeated nested cross-validation folds shared by all models "
                       "(Mamdani, ANFIS, logistic regression)",
        "data_file": data_file,
        "data_sha256": data_sha256,
        "n_records": int(plan["line"].nunique()),
        "repeats": info["repeats"],
        "k_outer": info["k_outer"],
        "k_inner": info["k_inner"],
        "splitter": "sklearn.model_selection.StratifiedKFold(shuffle=True) for outer and inner folds",
        "base_seed": info["base_seed"],
        "seed_derivation": "int(numpy.random.SeedSequence(key).generate_state(1)[0]) with key "
                           "[base_seed, repeat] for outer splits, [base_seed, repeat, outer_fold] for inner splits, "
                           "[base_seed, 0] for the final-model block",
        "seeds": info["seeds"],
        "columns": {
            "repeat": "0 = final-model block (all records); 1..repeats = nested CV repeat",
            "outer_fold": "0 = final-model block; 1..k_outer = outer fold whose test set this block holds out",
            "line": "1-based line number of the record in data_file",
            "set": "train = outer training set, test = outer test fold",
            "inner_fold": "0 = outer test record; 1..k_inner = inner validation fold of an outer training record",
        },
        "fingerprint_definition": "SHA-256 of the ASCII string of the sorted 1-based line numbers joined by ','. "
                                  "inner_fold 0: train = outer training set, eval = outer test fold; "
                                  "inner_fold j > 0: train = outer training set without inner fold j, "
                                  "eval = inner fold j",
        "plan_csv": names["plan"],
        "plan_csv_sha256": sha256_bytes(plan_bytes),
        "fingerprints_csv": names["fingerprints"],
        "fingerprints_csv_sha256": sha256_bytes(fp_bytes),
        "versions": versions(),
        "generated_by": generated_by,
    }
    man_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    payload = {names["plan"]: plan_bytes, names["fingerprints"]: fp_bytes, names["manifest"]: man_bytes}
    for name, data in payload.items():
        p = out_dir / name
        if p.exists() and p.read_bytes() != data:
            raise FileExistsError(f"{p} already exists with different content; saved folds are never overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in payload.items():
        (out_dir / name).write_bytes(data)
    return manifest, {key: out_dir / name for key, name in names.items()}


def load_plan(manifest_path, data_sha256=None):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    plan_bytes = (manifest_path.parent / manifest["plan_csv"]).read_bytes()
    if sha256_bytes(plan_bytes) != manifest["plan_csv_sha256"]:
        raise ValueError("fold file SHA-256 does not match the manifest")
    if data_sha256 is not None and data_sha256 != manifest["data_sha256"]:
        raise ValueError("data file SHA-256 does not match the manifest")
    fp_bytes = (manifest_path.parent / manifest["fingerprints_csv"]).read_bytes()
    if sha256_bytes(fp_bytes) != manifest["fingerprints_csv_sha256"]:
        raise ValueError("fingerprint file SHA-256 does not match the manifest")
    df = pd.read_csv(io.BytesIO(plan_bytes), dtype={"repeat": int, "outer_fold": int, "line": int,
                                                     "set": str, "inner_fold": int})
    plan = FoldPlan(df)
    if fingerprints_csv_bytes(plan) != fp_bytes:
        raise ValueError("fingerprints recomputed from the fold file differ from the saved fingerprints")
    return plan, manifest
