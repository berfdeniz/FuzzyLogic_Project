"""Stage 7: random forest, SVM and gradient boosting against the stored results of the Mamdani system, ANFIS and logistic
regression. All settings: data/freeze/stage7_ml_protocol.json, fixed before the first real run.

  python -I pipeline/run_ml.py cleveland --approved YYYY-MM-DD   inner folds, lock file, outer folds, ranking, importance
  python -I pipeline/run_ml.py final     --approved YYYY-MM-DD   final models on all 303 records, own weights, monotonicity
  python -I pipeline/run_ml.py external  --approved YYYY-MM-DD   the new final models once on the 293 Hungarian records

Results in results/stage7_ml/<step>/. Every step runs once; an existing output folder is refused. The earlier models are
not trained or scored again: their stored scores are read. For the input importance their stored rule tables and
parameters are used, after the stored scores of the outer folds have been reproduced.
validation/stage7_ml_synthetic.py runs the same code on synthetic records.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import evaluate as E  # noqa: E402
from pipeline import ml_models as L  # noqa: E402
from pipeline import run_external as X6  # noqa: E402
from pipeline import run_final_models as FM  # noqa: E402
from pipeline import run_package1 as P1  # noqa: E402
from pipeline import variant_measures as M  # noqa: E402
from pipeline.data import INPUTS, derive_inputs, load_cleveland, sha256_bytes, sha256_file, validation_reasons  # noqa: E402
from pipeline.delong import paired, single  # noqa: E402
from pipeline.folds import FoldPlan  # noqa: E402
from pipeline.mamdani import firing_strengths, infer, monotonicity  # noqa: E402
from pipeline.metrics import THRESHOLD_METRICS, auc, confusion, corrected_t, summarise, threshold_metrics  # noqa: E402
from pipeline.nested import positions  # noqa: E402
from pipeline.run_inner import AGREEMENT, anfis_from_parameters, inputs_bytes, require, rule_labels, verify_frozen  # noqa: E402
from pipeline.run_outer import json_bytes, table_bytes  # noqa: E402

OUT = ROOT / "results/stage7_ml"
BLOCK = ["repeat", "outer_fold"]
ALL = (*E.MODELS, *L.ML)
JOBS = 8


def parallel(fn, tasks):
    return joblib.Parallel(n_jobs=JOBS)(joblib.delayed(fn)(*t) for t in tasks)


def inner_scores(model, key, X, y, Z):
    """Scores of one inner validation fold for all candidates: one column per candidate."""
    s = L.seed(model, *key)
    return np.stack([L.rounded(model, L.raw_score(model, L.fit(model, c, X, y, s), Z)) for c in range(len(L.CANDIDATES[model]))], 1)


def outer_model(model, candidate, key, X, y, Z):
    f = L.fit(model, candidate, X, y, L.seed(model, *key))
    return f, L.rounded(model, L.raw_score(model, f, Z))


def start(X, y, lines, src, out, log):
    X, y, lines, folder = np.asarray(X, float), np.asarray(y).astype(int), np.asarray(lines), FM.Folder(out, log)
    L.verify_protocol()
    log(f"protocol unchanged: SHA-256 {L.PROTOCOL_SHA256}")
    log(f"frozen settings and {verify_frozen()} frozen files unchanged before the run")
    src.verify()
    require(inputs_bytes(X, y, lines) == (src.outer / "inputs.csv").read_bytes() and not any(validation_reasons(X)), "records differ from those of steps 5.5 and 5.6")
    return X, y, lines, folder


def finish(folder, src, log, manifest):
    L.verify_protocol()
    src.verify()
    log(f"protocol, frozen settings, {verify_frozen()} frozen files and the stored results of the earlier models unchanged after the run")
    folder.finish({"protocol_sha256": L.PROTOCOL_SHA256, "inputs_sha256": src.hashes(), **manifest})


def fold_measures(model, y, s, threshold):
    cm = confusion(y, s >= threshold)
    return {"model": model, "n_test": len(y), "threshold": threshold, "auc": auc(y, s), **threshold_metrics(cm), **cm, "distinct_scores": len(np.unique(s))}


def old_block_models(src, lock):
    """The locked outer models of the earlier analysis as functions of the inputs (0-100), from stored tables and parameters."""
    labels, key = rule_labels(src.rules), ["repeat", "outer_fold", "inner_fold"]
    a, b = (pd.read_csv(src.outer / f"{n}_outer_models.csv").set_index(key) for n in ("anfis", "logreg"))

    def functions(r, k):
        lab, p, w = labels[(r, k, 0, float(lock[(r, k)]["mamdani"]["candidate"]))], a.loc[(r, k, 0)].to_numpy(float), b.loc[(r, k, 0), ["intercept", *INPUTS]].to_numpy(float)
        require(p[0] == int(lock[(r, k)]["anfis"]["candidate"]), "stored ANFIS model and lock file differ")
        return {"mamdani": lambda Z: infer(firing_strengths(Z), lab), "anfis": lambda Z: 100 * anfis_from_parameters(Z, p[1:19], p[19:]), "logreg": lambda Z: 100 / (1 + np.exp(-(w[0] + Z @ w[1:])))}

    return functions


def importance_of(model, key, score, X, y, order):
    base, d = L.auc_decrease(score, X, y, order)
    return [{"model": model, "repeat": key[0], "outer_fold": key[1], "input": v, "auc": base, "decrease": x} for v, x in zip(INPUTS, d)]


def ml_importance(model, key, fitted, X, y, order):
    return importance_of(model, key, lambda Z: L.raw_score(model, fitted, Z), X, y, order)


def importance_summary(t):
    rows = []
    for model in ALL:
        g = t[t["model"] == model]
        means = [float(g.loc[g["input"] == v, "decrease"].mean()) for v in INPUTS]
        share, rank = L.shares(means), pd.Series(means).rank(ascending=False, method="min").astype(int)
        for i, v in enumerate(INPUTS):
            d = summarise(g.loc[g["input"] == v, "decrease"])
            rows.append({"model": model, "input": v, **{k: d[k] for k in ("mean", "sd", "p2_5", "p97_5")}, "share_percent": share[i], "rank": int(rank[i])})
    return pd.DataFrame(rows)


def ranking_rows(model, y, s, where):
    n = len(y)
    return [{**where, "model": model, "share_seen": q, "captured": L.captured(y, s, q), "perfect": min(1.0, q * n / int(np.sum(y)))} for q in L.SHARES]


def cleveland(X, y, lines, source, src, out, log):
    X, y, lines, folder = start(X, y, lines, src, out, log)
    plan, lock = FoldPlan(pd.read_csv(src.folds)), E.read_selection(src.lock, sha256_file(src.lock))
    splits = [(s, positions(lines, s.train_lines), positions(lines, s.eval_lines)) for s in plan.splits()]

    log("1. inner folds: scores of all candidates")
    inner = [(m, s, tr, ev) for m in L.ML for s, tr, ev in splits if s.inner_fold > 0]
    scores = parallel(inner_scores, [(m, s.key, X[tr], y[tr], X[ev]) for m, s, tr, ev in inner])
    table, grouped = [], {}
    for (m, s, _, ev), v in zip(inner, scores):
        table.append(pd.DataFrame({"model": m, "repeat": s.repeat, "outer_fold": s.outer_fold, "inner_fold": s.inner_fold, "line": s.eval_lines, **{f"candidate_{c + 1}": v[:, c] for c in range(v.shape[1])}}))
        grouped.setdefault((m, *s.key[:2]), []).append((y[ev], v))
    folder.save("ml_inner.csv", table_bytes(pd.concat(table)))
    log(f"{len(inner)} inner folds x {len(L.CANDIDATES['rf'])} candidates trained and scored without a warning")

    log("2. selection, locked before any outer score")
    chosen = {k: L.select([[(a, v[:, c]) for a, v in parts] for c in range(parts[0][1].shape[1])]) for k, parts in grouped.items()}
    folder.save("selection_locked.json", json_bytes({"protocol_sha256": L.PROTOCOL_SHA256, "inner_scores_sha256": folder.hashes["ml_inner.csv"],
                                                     "blocks": [{"repeat": r, "outer_fold": k, "models": {m: {**chosen[(m, r, k)], "settings": L.CANDIDATES[m][chosen[(m, r, k)]["candidate"]]} for m in L.ML}} for r, k in sorted(plan.blocks)]}))
    for m in L.ML:
        c = [chosen[(m, *b)]["candidate"] for b in sorted(plan.blocks) if b != E.FINAL_BLOCK]
        log(f"{m}: number of outer blocks per candidate (from the simplest) {np.bincount(c, minlength=len(L.CANDIDATES[m])).tolist()}; final-model block {chosen[(m, 0, 0)]['candidate'] + 1}")

    log("3. outer folds, each scored once per new model")
    outer = [(m, s, tr, ev) for m in L.ML for s, tr, ev in splits if s.inner_fold == 0 and s.key[:2] != E.FINAL_BLOCK]
    fitted = parallel(outer_model, [(m, chosen[(m, *s.key[:2])]["candidate"], s.key, X[tr], y[tr], X[ev]) for m, s, tr, ev in outer])
    frame = pd.concat([pd.DataFrame({"model": m, "repeat": s.repeat, "outer_fold": s.outer_fold, "line": s.eval_lines, "y": y[ev], "score": f[1], "positive": (f[1] >= chosen[(m, *s.key[:2])]["threshold"]).astype(int)}) for (m, s, _, ev), f in zip(outer, fitted)])
    require(len(frame) == 10 * len(X) * len(L.ML) and np.isfinite(frame["score"]).all() and not frame.duplicated(["model", *BLOCK, "line"]).any(), "outer scores are not complete")
    folder.save("predictions.csv", table_bytes(frame))

    log("4. measures and comparison with the stored results of the Mamdani system")
    new = pd.DataFrame([{"repeat": s.repeat, "outer_fold": s.outer_fold, **fold_measures(m, y[ev], f[1], chosen[(m, *s.key[:2])]["threshold"]), "candidate": chosen[(m, *s.key[:2])]["candidate"] + 1} for (m, s, _, ev), f in zip(outer, fitted)])
    old = pd.read_csv(src.outer / "metrics_folds.csv")
    folder.save("metrics_folds.csv", table_bytes(new))
    folder.save("metrics_summary.csv", table_bytes(pd.DataFrame([{"model": m, "metric": q, **summarise(new.loc[new["model"] == m, q])} for m in L.ML for q in ("auc", *THRESHOLD_METRICS)])))
    folder.save("confusion.json", json_bytes({m: {c: int(new.loc[new["model"] == m, c].sum()) for c in ("tp", "fp", "tn", "fn")} for m in L.ML}))
    wide = pd.concat([old, new]).pivot(index=BLOCK, columns="model", values="auc")
    require(wide.shape == (50, 6) and wide.notna().all().all(), "the folds of the new and the earlier models do not match")
    n = new.loc[new["model"] == "rf", "n_test"].mean()
    tests = [{"first": a, "second": b, **corrected_t((wide[a] - wide[b]).to_numpy(), n / (len(X) - n))} for a, b in L.PROTOCOL["cleveland_comparison"]["pairs"]]
    tests = pd.DataFrame(tests).assign(p_holm=L.holm([t["p"] for t in tests]))
    folder.save("auc_differences.csv", table_bytes(tests))

    log("5. ranking of the patients, six models")
    stored = pd.read_csv(src.outer / "predictions.csv")
    both = pd.concat([stored, frame])
    rank = pd.DataFrame([r for (m, a, k), g in both.groupby(["model", *BLOCK], sort=False) for r in ranking_rows(m, g["y"], g["score"], {"repeat": a, "outer_fold": k})])
    folder.save("ranking_folds.csv", table_bytes(rank))
    rank_mean = rank.groupby(["model", "share_seen"], sort=False)[["captured", "perfect"]].mean().reset_index()
    folder.save("ranking_summary.csv", table_bytes(rank_mean))

    log("6. input importance, six models, locked outer models")
    functions, orders, tasks, rows, gap = old_block_models(src, lock), {}, [], [], dict.fromkeys(E.MODELS, 0.0)
    held = stored.set_index(["model", *BLOCK])
    for (m, s, _, ev), f in zip(outer, fitted):
        b = s.key[:2]
        if b not in orders:
            orders[b] = L.permutations(len(ev), L.PROTOCOL["input_importance"]["repeats"], *b)
            for o, fn in functions(*b).items():
                h = held.loc[(o, *b)].sort_values("line")
                require(np.array_equal(h["line"], s.eval_lines), "stored predictions of other records")
                gap[o] = max(gap[o], float(np.abs(fn(X[ev]) - h["score"].to_numpy()).max()))
                rows += importance_of(o, b, fn, X[ev], y[ev], orders[b])
        tasks.append((m, b, f[0], X[ev], y[ev], orders[b]))
    require(max(gap.values()) <= AGREEMENT, f"stored scores of the earlier models not reproduced: {gap}")
    log(f"stored outer scores of the earlier models reproduced from their stored parameters, largest difference (0-100): {', '.join(f'{m} {v:.1e}' for m, v in gap.items())}")
    rows += [r for part in parallel(ml_importance, tasks) for r in part]
    imp = pd.DataFrame(rows)
    check = imp.drop_duplicates(["model", *BLOCK]).pivot(index=BLOCK, columns="model", values="auc")
    require(len(imp) == 50 * 6 * 5 and np.abs(check[list(ALL)] - wide[list(ALL)]).to_numpy().max() < 1e-12, "the AUC with the original inputs differs from the stored one")
    folder.save("importance_folds.csv", table_bytes(imp))
    summary = importance_summary(imp)
    folder.save("importance_summary.csv", table_bytes(summary))

    for m in ALL:
        g = wide[m]
        log(f"{m}: mean AUC {g.mean():.4f} (SD {g.std(ddof=1):.4f}); captured in the first 10/20/30%: {', '.join(f'{v:.3f}' for v in rank_mean.loc[rank_mean['model'] == m, 'captured'])}; importance {', '.join(f'{v} {x:.3f}' for v, x in zip(INPUTS, summary.loc[summary['model'] == m, 'mean']))}")
    for r in tests.itertuples():
        log(f"{r.first} - {r.second}: difference {r.mean_difference:+.4f}, p {r.p:.4f}, Holm {r.p_holm:.4f}")
    finish(folder, src, log, {"step": "7 Cleveland, new models", "source": source, "outer_folds_scored": "50 per new model, each once", "reproduced_earlier_scores": {**gap, "limit": AGREEMENT}, "earlier_models": "not trained or scored again"})
    return tests


def final_fits(X, y, locked):
    G = P1.grid()[0]
    fits = {m: L.fit(m, locked[m]["candidate"], X, y, L.seed(m, 0, 0, 0)) for m in L.ML}
    grid = {m: np.round(L.raw_score(m, f, G), 9) + 0.0 for m, f in fits.items()}
    return fits, grid, {m: sha256_bytes(g.astype("<f8").tobytes()) for m, g in grid.items()}


def final_lock(folder, manifest_sha256):
    require(sha256_file(folder / "manifest.json") == manifest_sha256, "the manifest of the step before changed")
    files = json.loads((folder / "manifest.json").read_bytes())["files_sha256"]
    require(all(sha256_file(folder / f) == h for f, h in files.items()), "a file of the step before changed")


def final(X, y, lines, source, src, step1, step1_sha256, old_models, out, log):
    X, y, lines, folder = start(X, y, lines, src, out, log)
    final_lock(step1, step1_sha256)
    block = next(b for b in json.loads((step1 / "selection_locked.json").read_bytes())["blocks"] if (b["repeat"], b["outer_fold"]) == E.FINAL_BLOCK)["models"]
    locked = {m: {k: block[m][k] for k in ("candidate", "settings", "threshold")} for m in L.ML}
    log(f"locked choices of the final-model block: {locked}")
    fits, grid, hashes = final_fits(X, y, locked)
    require(final_fits(X, y, locked)[2] == hashes, "a second training gives other models")
    log("every final model trained twice with identical scores on the grid")
    folder.save("final_models.json", json_bytes({m: {**locked[m], "seed": L.seed(m, 0, 0, 0) if m != "svm" else None, "grid_scores_sha256": hashes[m]} for m in L.ML}))

    labels = pd.read_csv(old_models / "mamdani_rules.csv").sort_values("rule")["out_mf"].to_numpy() - 1
    p, b = (pd.read_csv(old_models / f).to_numpy(float)[0] for f in ("anfis_parameters.csv", "logreg_coefficients.csv"))
    own = {"mamdani": L.class_change(labels), "logreg": list(b[1:6] * X.std(axis=0, ddof=1)), "rf": fits["rf"].feature_importances_, "gb": fits["gb"].feature_importances_}
    folder.save("own_weights.csv", table_bytes(pd.DataFrame([{"model": m, "input": v, "weight": w, "share_percent": s} for m, x in own.items() for v, w, s in zip(INPUTS, x, L.shares(np.abs(x)))])))

    G, shape = P1.grid()
    grid |= {"mamdani": infer(firing_strengths(G), labels), "anfis": 100 * anfis_from_parameters(G, p[1:19], p[19:]), "logreg": 100 / (1 + np.exp(-(b[0] + G @ b[1:6])))}
    mono = pd.DataFrame([{"model": m, **{k: v for k, v in monotonicity(grid[m], shape).items() if k in ("violating_pairs", "pairs", "share")}} for m in ALL])
    folder.save("monotonicity.csv", table_bytes(mono))
    for r in mono.itertuples():
        log(f"{r.model}: share of neighbouring grid pairs against the risk direction {100 * r.share:.2f}%")
    finish(folder, src, log, {"step": "7 final new models", "source": source, "records": len(X), "performance": "not computed", "cleveland_manifest_sha256": step1_sha256})
    return locked


def external(X, y, lines, source, src, data, step2, step2_sha256, stored, out, log):
    X, y, lines, folder = start(X, y, lines, src, out, log)
    final_lock(step2, step2_sha256)
    locked = json.loads((step2 / "final_models.json").read_bytes())
    fits, _, hashes = final_fits(X, y, locked)
    require(all(hashes[m] == locked[m]["grid_scores_sha256"] for m in L.ML), "the new final models are not those of the step before")
    log("new final models trained again from the locked settings; identical to the locked ones on the grid")

    raw = X6.read_features(data)
    kept = raw[~raw[X6.NEEDED].isna().any(axis=1)]
    Z, where, old = derive_inputs(kept), kept["line"].to_numpy(), pd.read_csv(stored / "scores.csv")
    require(not any(validation_reasons(Z)) and np.array_equal(where, old["line"]), "other records than in the stored external test")
    log(f"{len(Z)} records, the same as in the stored external test; outcome not read yet")
    scores = {m: L.rounded(m, L.raw_score(m, fits[m], Z)) for m in L.ML}
    folder.save("scores.csv", table_bytes(pd.DataFrame({"line": where, **{f"score_{m}": s for m, s in scores.items()}, **{f"positive_{m}": (s >= locked[m]["threshold"]).astype(int) for m, s in scores.items()}})))

    t = X6.read_outcome(data)[where - 1]
    held = pd.read_csv(stored / "outcome.csv")
    require(np.array_equal(held["line"], where) and np.array_equal(held["y"], t), "outcome differs from the stored external test")
    every = {m: old[f"score_{m}"].to_numpy() for m in E.MODELS} | scores
    again = [v for v in X6.duplicates(raw) if v in set(where.tolist())]
    metrics, tests, rank = [], [], []
    for name, keep in {"main": np.ones(len(t), bool), "without_duplicate": ~np.isin(where, again)}.items():
        for m in L.ML:
            a, f = single(t[keep], scores[m][keep]), fold_measures(m, t[keep], scores[m][keep], locked[m]["threshold"])
            require(abs(a["auc"] - f["auc"]) < 1e-12, "two ways to compute the AUC differ")
            metrics.append({"analysis": name, **f, "auc_se": a["se"], "auc_ci_low": a["ci_low"], "auc_ci_high": a["ci_high"]})
        part = pd.DataFrame([{"analysis": name, "first": a, "second": b, "n": int(keep.sum()), **paired(t[keep], every[a][keep], every[b][keep])} for a, b in L.PROTOCOL["cleveland_comparison"]["pairs"]])
        tests.append(part.assign(p_holm=L.holm(part["p"])))
        rank += [r for m in ALL for r in ranking_rows(m, t[keep], every[m][keep], {"analysis": name})]
    metrics, tests = pd.DataFrame(metrics), pd.concat(tests)
    folder.save("metrics.csv", table_bytes(metrics))
    folder.save("delong.csv", table_bytes(tests))
    folder.save("ranking.csv", table_bytes(pd.DataFrame(rank)))
    for r in metrics.itertuples():
        log(f"{r.analysis}, {r.model}: AUC {r.auc:.4f} ({r.auc_ci_low:.4f} to {r.auc_ci_high:.4f}), sensitivity {r.sensitivity:.4f}, specificity {r.specificity:.4f}, accuracy {r.accuracy:.4f}, n {r.n_test}")
    for r in tests.itertuples():
        log(f"{r.analysis}, {r.first} - {r.second}: difference {r.difference:+.4f} ({r.ci_low:+.4f} to {r.ci_high:+.4f}), p {r.p:.4f}, Holm {r.p_holm:.4f}")
    final_lock(step2, step2_sha256)
    finish(folder, src, log, {"step": "7 external test of the new models", "source": source, "file_sha256": sha256_bytes(data), "final_manifest_sha256": step2_sha256, "earlier_models": "stored scores read, not scored again", "tuning": "none"})
    return tests


def main():
    step = sys.argv.pop(1) if len(sys.argv) > 1 else ""
    d = lambda: [load_cleveland(ROOT / "data/raw")[k] for k in ("X", "y", "lines")]  # noqa: E731

    def complete(folder):
        require((folder / "manifest.json").exists() and not (folder / "FAILED.txt").exists(), f"step {folder.name} is not complete")
        return folder, sha256_file(folder / "manifest.json")

    def run_external(out, log):
        require(sha256_file(X6.FILE) == X6.FILE_SHA256, "the Hungarian file changed")
        final_lock(*complete(X6.OUT))
        external(*d(), "hungarian", M.REAL, X6.FILE.read_bytes(), *complete(OUT / "final"), X6.OUT, out, log)

    def run_final(out, log):
        final_lock(*complete(FM.OUT))
        final(*d(), "cleveland", M.REAL, *complete(OUT / "cleveland"), FM.OUT, out, log)

    steps = {"cleveland": lambda out, log: cleveland(*d(), "cleveland", M.REAL, out, log), "final": run_final, "external": run_external}
    if step not in steps:
        print("give a step: cleveland, final or external")
        return 2
    return FM.run_once(OUT / step, steps[step], f"Stage 7, step {step}")


if __name__ == "__main__":
    sys.exit(main())
