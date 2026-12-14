import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.data import sha256_bytes, validation_reasons
from pipeline.logreg import fit_logistic
from pipeline.mamdani import firing_strengths, infer
from pipeline.metrics import (SCORE_DECIMALS, THRESHOLD_METRICS, auc, confusion, corrected_t, rounding_audit,
                              summarise, threshold_metrics, to_score)
from pipeline.nested import positions
from pipeline.rules import M_CANDIDATES
from pipeline.selection import AUC_TIE_MARGIN, PREFERRED, mean_inner_auc, select_candidate, youden_threshold

SCORE_COLUMNS = ["repeat", "outer_fold", "inner_fold", "model", "candidate", "line", "score"]
KEY = SCORE_COLUMNS[:-1]
CANDIDATES = {"mamdani": tuple(f"{m:g}" for m in M_CANDIDATES), "anfis": ("10", "50"), "logreg": ("none",)}
PREFERRED_CANDIDATE = {"mamdani": f"{PREFERRED['mamdani_m']:g}", "anfis": str(PREFERRED["anfis_epochs"]),
                       "logreg": "none"}
MODELS = tuple(CANDIDATES)
FINAL_BLOCK = (0, 0)


class RealDataBlocked(RuntimeError):
    pass


class ScoreFileError(ValueError):
    pass


@dataclass(frozen=True, eq=False)
class Records:
    X: np.ndarray
    y: np.ndarray
    lines: np.ndarray
    source: str

    def __post_init__(self):
        if self.source != "synthetic":
            raise RealDataBlocked("evaluation of non-synthetic records is blocked until the settings are frozen "
                                  "and approved (Stage 5, step 5.4)")
        if np.any(np.diff(self.lines) <= 0):
            raise ValueError("lines must be strictly increasing")
        if not set(np.unique(self.y)) <= {0, 1}:
            raise ValueError("y must be 0/1")
        bad = {int(v): r for v, r in zip(self.lines, validation_reasons(self.X)) if r}
        if bad:
            raise ValueError(f"records rejected by input validation: {bad}")

    def take(self, lines):
        i = positions(self.lines, lines)
        return self.X[i], self.y[i]


class LogisticModel:
    name = "logreg"

    def __init__(self):
        self.fits = {}

    def scores(self, split, candidate, records):
        fit = fit_logistic(*records.take(split.train_lines))
        self.fits[split.key] = fit
        return fit.predict(records.take(split.eval_lines)[0])


class MamdaniModel:
    """Rule labels come from stored tables keyed by (repeat, outer_fold, inner_fold, m); nothing is regenerated."""
    name = "mamdani"

    def __init__(self, labels, op="min"):
        self.labels, self.op = labels, op

    def scores(self, split, candidate, records):
        W = firing_strengths(records.take(split.eval_lines)[0], self.op)
        return infer(W, self.labels[split.key + (float(candidate),)], self.op)


def expected_keys(plan, model, stage, selection=None):
    """inner: every candidate on every inner validation fold; outer: only the selected candidate on outer test folds"""
    rows = []
    for s in plan.splits():
        if stage == "inner" and s.inner_fold > 0:
            cands = CANDIDATES[model]
        elif stage == "outer" and s.inner_fold == 0 and s.key[:2] != FINAL_BLOCK:
            cands = (selection[s.key[:2]][model]["candidate"],)
        else:
            continue
        rows += [(*s.key, model, c, int(v)) for c in cands for v in s.eval_lines]
    return rows


def produce(plan, records, model, stage, selection=None):
    frames = []
    for s in plan.splits():
        if (s.inner_fold > 0) != (stage == "inner") or (stage == "outer" and s.key[:2] == FINAL_BLOCK):
            continue
        cands = CANDIDATES[model.name] if stage == "inner" else (selection[s.key[:2]][model.name]["candidate"],)
        for c in cands:
            frames.append(pd.DataFrame({"repeat": s.repeat, "outer_fold": s.outer_fold, "inner_fold": s.inner_fold,
                                        "model": model.name, "candidate": c, "line": s.eval_lines,
                                        "score": model.scores(s, c, records)}))
    return check_scores(pd.concat(frames, ignore_index=True), plan, model.name, stage, selection)


def check_scores(df, plan, model, stage, selection=None):
    if list(df.columns) != SCORE_COLUMNS:
        raise ScoreFileError(f"columns must be {SCORE_COLUMNS}")
    score = pd.to_numeric(df["score"], errors="coerce").to_numpy(float)
    if not np.isfinite(score).all():
        raise ScoreFileError(f"{model}: {int((~np.isfinite(score)).sum())} scores are missing, NaN or Inf")
    df = df.assign(score=score, candidate=df["candidate"].astype(str))
    got = list(df[KEY].itertuples(index=False, name=None))
    if len(set(got)) != len(got):
        raise ScoreFileError(f"{model}: duplicated rows")
    want = set(expected_keys(plan, model, stage, selection))
    missing, extra = want - set(got), set(got) - want
    if missing or extra:
        raise ScoreFileError(f"{model} {stage}: {len(missing)} expected rows missing, {len(extra)} unexpected rows")
    return df.sort_values(KEY, kind="stable").reset_index(drop=True)


def read_scores(path, plan, model, stage, selection=None):
    df = pd.read_csv(path, dtype={"candidate": str}, keep_default_na=False)
    return check_scores(df, plan, model, stage, selection)


def scores_csv_bytes(df):
    return df[SCORE_COLUMNS].to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("ascii")


def write_once(path, data):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"{path} exists with different content; refusing to overwrite")
        return "unchanged"
    path.write_bytes(data)
    return "written"


def _labels(records, lines):
    return records.y[positions(records.lines, lines)]


def select(records, inner, decimals=SCORE_DECIMALS):
    """Candidate and Youden threshold per outer block, from inner validation scores only."""
    if set(inner) != set(MODELS):
        raise ScoreFileError("inner scores of all models are required")
    out = {}
    for model, df in inner.items():
        for (r, k), g in df.groupby(["repeat", "outer_fold"], sort=True):
            pooled, means, folds = {}, {}, {}
            for c, h in g.groupby("candidate", sort=True):
                parts = [(_labels(records, f["line"].to_numpy()), to_score(model, f["score"], decimals))
                         for _, f in h.groupby("inner_fold", sort=True)]
                means[c], folds[c] = mean_inner_auc(parts)
                pooled[c] = tuple(np.concatenate(v) for v in zip(*parts))
            best = PREFERRED_CANDIDATE[model]
            if len(means) == 2:
                best = select_candidate(means, best)
            t, j, n_tied = youden_threshold(*pooled[best])
            out.setdefault((int(r), int(k)), {})[model] = {
                "candidate": best, "threshold": t, "youden_j": j, "n_thresholds_tied": n_tied,
                "mean_inner_auc": means, "inner_aucs": {c: [float(a) for a in v] for c, v in folds.items()}}
    return out


def selection_bytes(selection, inner):
    doc = {"score_decimals": SCORE_DECIMALS, "auc_margin": AUC_TIE_MARGIN, "preferred": PREFERRED_CANDIDATE,
           "inner_scores_sha256": {m: sha256_bytes(scores_csv_bytes(df)) for m, df in sorted(inner.items())},
           "blocks": [{"repeat": r, "outer_fold": k, "models": v} for (r, k), v in sorted(selection.items())]}
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("ascii")


def lock_selection(path, selection, inner):
    data = selection_bytes(selection, inner)
    write_once(path, data)
    return sha256_bytes(data)


def read_selection(path, expected_sha256):
    data = Path(path).read_bytes()
    if sha256_bytes(data) != expected_sha256:
        raise ValueError("selection file changed after it was locked")
    return {(b["repeat"], b["outer_fold"]): b["models"] for b in json.loads(data)["blocks"]}


def evaluate(plan, records, selection, outer, decimals=SCORE_DECIMALS):
    """Outer metrics for all models at once. Refuses to run unless every model has complete outer scores."""
    if set(outer) != set(MODELS):
        raise ScoreFileError("outer scores of all models are required before any outer metric is computed")
    outer = {m: check_scores(df, plan, m, "outer", selection) for m, df in outer.items()}
    rows, preds = [], []
    for model, df in outer.items():
        for (r, k), g in df.groupby(["repeat", "outer_fold"], sort=True):
            sel = selection[(int(r), int(k))][model]
            y, s = _labels(records, g["line"].to_numpy()), to_score(model, g["score"], decimals)
            pos = s >= sel["threshold"]
            cm = confusion(y, pos)
            rows.append({"model": model, "repeat": int(r), "outer_fold": int(k), "n_test": len(y),
                         "candidate": sel["candidate"], "threshold": sel["threshold"], "auc": auc(y, s),
                         **threshold_metrics(cm), **cm, "distinct_scores": len(np.unique(s)),
                         "max_merged_gap": rounding_audit(to_score(model, g["score"], None))["max_merged_gap"],
                         "outside_0_100": int(((s < 0) | (s > 100)).sum())})
            preds.append(pd.DataFrame({"model": model, "repeat": int(r), "outer_fold": int(k), "line": g["line"],
                                       "y": y, "score": s, "positive": pos.astype(int)}))
    folds = pd.DataFrame(rows)
    repeats = folds["repeat"].nunique()
    summary, matrices = [], {}
    for model, g in folds.groupby("model", sort=False):
        summary += [{"model": model, "metric": q, **summarise(g[q])} for q in ("auc",) + THRESHOLD_METRICS]
        total = {c: int(g[c].sum()) for c in ("tp", "fp", "tn", "fn")}
        if sum(total.values()) != len(records.y) * repeats:
            raise RuntimeError("total confusion matrix does not add up to records x repeats")
        matrices[model] = {"total": total, "average": {c: v / repeats for c, v in total.items()}}
    wide = folds.pivot(index=["repeat", "outer_fold"], columns="model", values="auc")
    n_test = folds[folds["model"] == MODELS[0]]["n_test"].to_numpy()
    ratio = n_test.mean() / (len(records.y) - n_test.mean())
    diffs = [{"a": a, "b": b, **corrected_t((wide[a] - wide[b]).to_numpy(), ratio)}
             for i, a in enumerate(MODELS) for b in MODELS[i + 1:]]
    return {"folds": folds, "summary": pd.DataFrame(summary), "confusion": matrices,
            "differences": pd.DataFrame(diffs), "predictions": pd.concat(preds, ignore_index=True)}
