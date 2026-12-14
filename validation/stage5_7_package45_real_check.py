"""Stage 5.7, packages 4 and 5: independent check of the real results of analysis E, F or G (argument: the letter).

Imports nothing from pipeline/ and does not start MATLAB. Inputs are derived again from the raw file; rule tables,
inference, ANFIS outputs, selections, metrics and changed classes are calculated again with
validation/stage5_7_package45_tools.py and compared with the stored files.
"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage5_7_package45_tools as K

R = Path(__file__).resolve().parents[1]
L = sys.argv[1]
D, M5, M6 = R / f"results/stage5_7/package{5 if L == 'G' else 4}_{L}", R / "results/stage5_5", R / "results/stage5_6"
IN = ("age", "cp_asym", "hr_pct", "oldpeak", "exang")
n = [0, 0]


def ck(name, ok, d=""):
    n[0] += 1
    n[1] += bool(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({d})" if d else ""), flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


print(f"Stage 5.7, analysis {L}: independent check of the real results (stored files only, MATLAB not started)")
man = json.loads((D / "manifest.json").read_text())
disk = {p.relative_to(D).as_posix() for p in D.rglob("*") if p.is_file()}
ck("file list and hashes", disk == {*man["files_sha256"], "manifest.json", "run_log.txt"} and all(sha(D / f) == h for f, h in man["files_sha256"].items()), f"{len(disk)} files")
src = {"rules": R / "data/rules/cleveland_rule_tables.csv", "folds": R / "data/splits/cleveland_nested_cv_folds.csv", "lock": M5 / "selection_locked.json", "inner_manifest": M5 / "manifest.json", "outer_manifest": M6 / "manifest.json"}
start = {"rules": "b38d6bbd", "folds": "6ad79ef6", "lock": "74ea1fd2", "inner_manifest": "c7f0987e", "outer_manifest": "71626c17"}
ck("inputs are the frozen rule tables and folds and the stored results of steps 5.5 and 5.6", all(man["inputs_sha256"][k] == sha(p) and sha(p).startswith(start[k]) for k, p in src.items()) and man["source"] == "cleveland")
heads = {c for f in disk if f.endswith(".csv") for c in (D / f).open().readline().strip().split(",")}
ck("no p value; no local path in the files", man["p_values"] == "not computed" and not heads & {"p", "t", "p_value", "df"} and not any(str(Path.home()) in (D / f).read_text() for f in disk))

raw = [line.strip().split(",") for line in (R / "data/raw/processed.cleveland.data").read_text().splitlines() if line.strip()]
age, cp, thalach, exang, oldpeak, num = (np.array([float(r[i]) for r in raw]) for i in (0, 2, 7, 8, 9, 13))
y = (num > 0).astype(int)
den = 220 - age if L == "F" else 208 - 0.7 * age
X = np.c_[age, cp if L == "G" else (cp == 4).astype(float), 100 * thalach / den, oldpeak, exang]
n_cp = 4 if L == "G" else 2
W = K.firing(X, n_cp)
outcome = {i + 1: int(v) for i, v in enumerate(y)}
ck("303 raw records; every record fires at least one rule", len(raw) == 303 and W.max(1).min() > 0)
role = defaultdict(dict)
for r in K.rd(src["folds"]):
    role[K.block(r)][int(r["line"])] = (r["set"], int(r["inner_fold"]))
tab = defaultdict(list)
for r in K.rd(D / f"{L}_rule_tables.csv"):
    tab[(*K.block(r), int(r["inner_fold"]), float(r["m"]))].append(r)


def training(b, j):
    return np.array([i - 1 for i, (s, k) in sorted(role[b].items()) if s == "train" and k != j])


def stored(t, c):
    return np.array([float(r[c]) for r in t])


size, gap, near, other, unsolved, order, residual = n_cp * 54, 0.0, 0, 0, 0, 0.0, 0.0
for k, t in tab.items():
    i = training(k[:2], k[2])
    S, p, q = K.table(W[i], y[i].astype(float), k[3], n_cp)
    gap = max(gap, np.abs(S - stored(t, "S")).max(), np.abs(p - stored(t, "p_tilde")).max())
    if L != "E":
        o = K.optimality(stored(t, "p_star"), p, S + k[3], n_cp)
        order, residual = max(order, o[0]), max(residual, o[1])
        if np.isnan(q).any():
            unsolved, q = unsolved + 1, stored(t, "p_star")
        gap = max(gap, np.abs(q - stored(t, "p_star")).max())
    a = p if L == "E" else q
    want = np.where(a < 0.35, 1, np.where(a > 0.65, 3, 2))
    d = want != stored(t, "out_mf")
    near += int((d & (np.minimum(abs(a - 0.35), abs(a - 0.65)) < 1e-9)).sum())
    other += int(d.sum())
    size = size if len(t) == size and [int(r["rule"]) for r in t] == list(range(1, size + 1)) else 0
ck(f"600 tables of {size} rules made again from the raw records" + (" (without order constraints)" if L == "E" else " with another isotonic solver"), len(tab) == 600 and size and gap < 1e-6 and other == near,
   f"largest difference {gap:.1e}; labels that differ: {other}" + (f"; the other solver did not converge for {unsolved} tables, see the next line" if unsolved else ""))
if L != "E":
    ck("every stored isotonic solution is proved optimal (order kept, optimality conditions solved by linear programming)", order < 1e-12 and residual < 1e-9, f"600 tables, largest violation {order:.1e}, largest residual {residual:.1e}")

lab = {k: np.array([int(r["out_mf"]) for r in t]) for k, t in tab.items()}
names = {"inner": D / ("inner/mamdani_inner.csv" if L == "F" else f"{L}_inner_scores.csv"), "outer": D / ("F_mamdani_outer.csv" if L == "F" else f"{L}_outer_scores.csv")}
part, worst = {s: K.rd(f) for s, f in names.items()}, 0.0
for rows in part.values():
    h = defaultdict(list)
    for r in rows:
        h[(*K.block(r), int(r["inner_fold"]), float(r["candidate"]))].append((int(r["line"]) - 1, float(r["score"])))
    worst = max(worst, max(np.abs(K.scores(W[[i for i, _ in v]], lab[k]) - [s for _, s in v]).max() for k, v in h.items()))
ck("MATLAB Mamdani scores against a separate inference", len(part["inner"]) == 24240 and len(part["outer"]) == 3030 and worst <= 1e-6, f"largest difference {worst:.1e}")
seen = defaultdict(int)
for r in part["outer"]:
    seen[(r["repeat"], r["line"])] += 1
    if role[K.block(r)][int(r["line"])][0] != "test":
        seen["wrong"] += 1
ck("each record tested once per repeat, only in its outer test fold", len(seen) == 3030 and set(seen.values()) == {1})

lock = K.lock(D / ("inner/selection_locked.json" if L == "F" else "selection_locked.json"))
MAIN = {b: v for b, v in K.lock(src["lock"]).items() if b != (0, 0)}
scale, out = {"mamdani": 1, "anfis": 100, "logreg": 100}, {"mamdani": part["outer"]}
ck("Mamdani: m and threshold of 50 blocks chosen again", {b: v["mamdani"] for b, v in lock.items()} == K.choose(part["inner"], outcome, 1, "2"))

if L == "F":
    for m, preferred in (("anfis", "10"), ("logreg", "none")):
        ck(f"{m}: candidate and threshold of 50 blocks chosen again", {b: v[m] for b, v in lock.items()} == K.choose(K.rd(D / f"inner/{m}_inner.csv"), outcome, 100, preferred))
        out[m] = K.rd(D / f"F_{m}_outer.csv")

    def anfis(x, g, c):
        g = g.reshape(3, 2, 3)
        mu = [1 / (1 + (((x[:, j] - g[k, :, 2][:, None]) / g[k, :, 0][:, None]) ** 2) ** g[k, :, 1][:, None]) for k, j in enumerate((0, 2, 3))]
        mu = [mu[0], np.array([1 - x[:, 1], x[:, 1]]), mu[1], mu[2], np.array([1 - x[:, 4], x[:, 4]])]
        N = np.array([np.prod([mu[j][v[j]] for j in range(5)], 0) for v in np.ndindex(2, 2, 2, 2, 2)]).T
        return N @ c / N.sum(1)

    worst = 0.0
    for models, rows in ((D / "inner/anfis_inner_models.csv", K.rd(D / "inner/anfis_inner.csv")), (D / "F_anfis_outer_models.csv", out["anfis"])):
        par = {(*K.block(r), int(r["inner_fold"]), r["epochs"]): np.array([float(r[f"g{i}"]) for i in range(1, 19)] + [float(r[f"c{i}"]) for i in range(1, 33)]) for r in K.rd(models)}
        h = defaultdict(list)
        for r in rows:
            h[(*K.block(r), int(r["inner_fold"]), r["candidate"])].append((int(r["line"]) - 1, float(r["score"])))
        worst = max(worst, max(100 * np.abs(anfis(X[[i for i, _ in v]], par[k][:18], par[k][18:]) - [s for _, s in v]).max() for k, v in h.items()))
        ck(f"{len(par)} ANFIS models, {len(rows)} scores calculated again from the 50 parameters", set(par) == set(h) and worst <= 1e-6, f"largest difference {worst:.1e}")
    beta = {K.block(r): np.array([float(r["intercept"]), *(float(r[c]) for c in IN)]) for r in K.rd(D / "F_logreg_outer_models.csv")}
    A, res, far = np.c_[np.ones(303), X], 0.0, 0.0
    for b, v in beta.items():
        i = training(b, 0)
        res = max(res, np.abs(A[i].T @ (1 / (1 + np.exp(-A[i] @ v)) - y[i]) / np.abs(A).max(0)).max())
        far = max(far, max(abs(1 / (1 + np.exp(-A[int(r["line"]) - 1] @ v)) - float(r["score"])) for r in out["logreg"] if K.block(r) == b))
    ck("50 logistic models solve the score equations and give the stored scores", len(beta) == 50 and res < 1e-5 and far < 1e-9, f"{res:.1e}, {far:.1e}")
    c = json.loads((D / "F_input_check.json").read_text())
    ck("HR% with 220 - age: all values finite and from 40 to 130", np.isfinite(X).all() and X[:, 2].min() >= 40 and X[:, 2].max() <= 130 and abs(c["min"] - X[:, 2].min()) < 1e-9 and abs(c["max"] - X[:, 2].max()) < 1e-9, f"{X[:, 2].min():.1f} to {X[:, 2].max():.1f}")

wrong, figures = K.check_measures(D, L, out, lock, MAIN, M6, outcome, scale)
ck("6 metrics per fold, summaries, AUC differences, selections and changed classes calculated again", not wrong, str(wrong[:3]) if wrong else "; ".join(f"{m}: mean AUC {v['mean AUC']:.4f}, difference {v['difference']:+.4f}, {v['classes changed']} of 3,030 classes, {v['records']} of 303 records" for m, v in figures.items()))

if L == "E":
    pr, ok = K.pairs(2), True
    main_tab = defaultdict(list)
    for r in K.rd(src["rules"]):
        if r["inner_fold"] == "0" and r["repeat"] != "0":
            main_tab[(*K.block(r), 0, float(r["m"]))].append(int(r["out_mf"]))
    ch = K.rd(D / "E_label_changes.csv")
    for r in ch:
        k = (*K.block(r), 0, float(r["m"]))
        a, b, S = lab[k], np.array(main_tab[k]), stored(tab[k], "S")
        ok &= (int(r["labels_changed"]), int(r["changed_with_support"]), int(r["neighbours_against_direction"]), int(r["neighbours_against_direction_main"])) == ((a != b).sum(), ((a != b) & (S >= 3)).sum(), sum(a[i] > a[j] for i, j in pr), sum(b[i] > b[j] for i, j in pr))
    two = [r for r in ch if float(r["m"]) == 2]
    ck("changed labels and neighbours against the risk direction, 100 tables", ok and len(ch) == 100, f"m = 2: median {np.median([int(r['labels_changed']) for r in two]):g} of 108 labels changed, {np.median([int(r['neighbours_against_direction']) for r in two]):g} of 270 neighbours against the direction (main analysis: 0)")
if L == "G":
    ok, rows = True, K.rd(D / "G_support.csv")
    for r in rows:
        S, c = stored(tab[(*K.block(r), 0, 2.0)], "S"), stored(tab[(*K.block(r), 0, 2.0)], "cp_mf")
        S0 = K.firing(np.c_[age, cp == 4, X[:, 2:]].astype(float), 2)[training(K.block(r), 0)].sum(0)
        ok &= [int(r[k]) for k in ("empty", "supported", "empty_main", "supported_main", *(f"supported_cp{v}" for v in (1, 2, 3, 4)))] == [(S == 0).sum(), (S >= 3).sum(), (S0 == 0).sum(), (S0 >= 3).sum(), *(((S >= 3) & (c == v)).sum() for v in (1, 2, 3, 4))]
    med = {k: np.median([int(r[k]) for r in rows]) for k in ("supported", "empty", "supported_main", "empty_main")}
    ck("data support of the rules counted again, 50 training sets", ok and len(rows) == 50, f"median {med['supported']:g} of 216 supported, {med['empty']:g} empty; main analysis {med['supported_main']:g} of 108, {med['empty_main']:g} empty")
settings = json.loads((R / "data/freeze/stage5_settings.json").read_text())["files_sha256"]
ck("67 frozen files unchanged", len(settings) == 67 and all(sha(R / f) == h for f, h in settings.items()))
print(f"\n{n[1]} of {n[0]} checks passed" + ("" if n[0] == n[1] else " - NOT ALL PASSED"))
sys.exit(0 if n[0] == n[1] else 1)
