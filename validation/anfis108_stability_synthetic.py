import itertools
import sys
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score

UNIV = {"age": (25, 80), "hr": (40, 130), "op": (0, 6.5)}
BIN_MF = [(-1, -0.5, 0.4, 0.6), (0.4, 0.6, 1.5, 2.0)]
CANDIDATES = {"A: [2 2 2 2 2] 32 rules": (2, 2, 2), "B': [3 2 3 3 2] 108 rules": (3, 3, 3)}


def gbell(x, a, b, c):
    return 1.0 / (1.0 + np.abs((x - c) / a) ** (2 * b))


def trap(x, a, b, c, d):
    return np.clip(np.minimum((x - a) / (b - a), (d - x) / (d - c)), 0, 1).clip(max=1)


def cont_mfs(x, lo, hi, n):
    a = (hi - lo) / (2 * (n - 1))
    return np.stack([gbell(x, a, 2, c) for c in np.linspace(lo, hi, n)], 1)


def bin_mfs(x):
    return np.stack([trap(x, *p) for p in BIN_MF], 1)


def design(X, nmf):
    age, cp, hr, op, ex = X.T
    mats = [cont_mfs(age, *UNIV["age"], nmf[0]), bin_mfs(cp), cont_mfs(hr, *UNIV["hr"], nmf[1]),
            cont_mfs(op, *UNIV["op"], nmf[2]), bin_mfs(ex)]
    cols = []
    for combo in itertools.product(*[range(m.shape[1]) for m in mats]):
        w = np.ones(len(X))
        for m, k in zip(mats, combo):
            w = w * m[:, k]
        cols.append(w)
    W = np.stack(cols, 1)
    s = W.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return W / s, W


def generate(rng, n):
    age = np.clip(rng.normal(54, 9, n), 29, 77).round()
    cp = rng.binomial(1, 0.48, n).astype(float)
    hr = np.clip(rng.normal(88, 12, n), 44, 115)
    op = np.where(rng.uniform(size=n) < 0.33, 0.0, np.clip(rng.exponential(1.3, n), 0, 6.2)).round(1)
    ex = rng.binomial(1, 0.15 + 0.35 * cp).astype(float)
    eta = -0.3 + 0.05 * (age - 54) + 1.3 * cp - 0.04 * (hr - 88) + 0.6 * op + 0.9 * ex
    y = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    return np.c_[age, cp, hr, op, ex], y


def rlse(Wn, y, gamma=1e6):
    P = Wn.shape[1]
    S, th = gamma * np.eye(P), np.zeros(P)
    for a, t in zip(Wn, y):
        Sa = S @ a
        S -= np.outer(Sa, Sa) / (1 + a @ Sa)
        th += S @ a * (t - a @ th)
    return th


def solvers(Wn, y):
    out = {}
    out["min-norm (SVD)"] = np.linalg.lstsq(Wn, y, rcond=None)[0]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["normal equations"] = np.linalg.solve(Wn.T @ Wn, Wn.T @ y)
    except np.linalg.LinAlgError:
        out["normal equations"] = np.full(Wn.shape[1], np.nan)
    out["recursive LSE (gamma=1e6)"] = rlse(Wn, y)
    p0 = y.mean()
    out["centered min-norm (+p0)"] = np.linalg.lstsq(Wn, y - p0, rcond=None)[0] + p0
    return out


def coverage_grid():
    g = [np.linspace(*UNIV["age"], 8), [0.0, 1.0], np.linspace(*UNIV["hr"], 8), np.linspace(*UNIV["op"], 8), [0.0, 1.0]]
    return np.array(list(itertools.product(*g)))


if __name__ == "__main__":
    R = 50
    G = coverage_grid()
    print("Synthetic stability test of the LSE (consequent) step of grid ANFIS, constant consequents.")
    print("gbell MFs on clinical universes (genfis-like init), binary inputs: zero-gradient trapmf.")
    print("Synthetic data only; MF gradient phase not simulated; MATLAB's own LSE routine is NOT reproduced.")
    print(f"{R} replicates per cell; test n=2000; coverage grid = {len(G)} points spanning the universes.\n")
    for cname, nmf in CANDIDATES.items():
        for n in (194, 242, 303):
            agg = {}
            stats = {"rank_def": [], "cond": [], "empty05": [], "empty005": [], "nan_firing": 0}
            for r in range(R):
                rng = np.random.default_rng(1000 * r + n)
                X, y = generate(rng, n)
                Xt, yt = generate(rng, 2000)
                Wn, W = design(X, nmf)
                stats["nan_firing"] += int(np.isnan(Wn).any())
                sv = np.linalg.svd(Wn, compute_uv=False)
                rank = int((sv > sv[0] * max(Wn.shape) * np.finfo(float).eps).sum())
                stats["rank_def"].append(Wn.shape[1] - rank)
                stats["cond"].append(sv[0] / sv[-1])
                stats["empty05"].append(int((Wn.sum(0) < 0.5).sum()))
                stats["empty005"].append(int((Wn.sum(0) < 0.05).sum()))
                Wt, _ = design(Xt, nmf)
                Wg, _ = design(G, nmf)
                for sname, th in solvers(Wn, y).items():
                    d = agg.setdefault(sname, {"nan": 0, "maxth": [], "out_t": [], "out_g": [], "auc": [], "range_g": []})
                    pt, pg = Wt @ th, Wg @ th
                    if not np.all(np.isfinite(th)):
                        d["nan"] += 1
                        continue
                    d["maxth"].append(np.abs(th).max())
                    d["out_t"].append(np.mean((pt < 0) | (pt > 1)))
                    d["out_g"].append(np.mean((pg < 0) | (pg > 1)))
                    d["range_g"].append((pg.min(), pg.max()))
                    d["auc"].append(roc_auc_score(yt, pt))
            P = Wn.shape[1]
            print(f"== {cname}, n_train={n} (params={P}, params/n={P / n:.2f})")
            print(f"   numerical rank deficiency: median {np.median(stats['rank_def']):.0f}, max {max(stats['rank_def'])};"
                  f"  condition number: median {np.median(stats['cond']):.1e}, max {max(stats['cond']):.1e}")
            print(f"   rules with total normalized firing <0.5: median {np.median(stats['empty05']):.0f}; "
                  f"<0.05: median {np.median(stats['empty005']):.0f};  NaN firing rows: {stats['nan_firing']}")
            for sname, d in agg.items():
                if not d["maxth"]:
                    print(f"   {sname:27s} failed in all runs")
                    continue
                lo = min(r[0] for r in d["range_g"])
                hi = max(r[1] for r in d["range_g"])
                print(f"   {sname:27s} fail={d['nan']:2d}  max|theta| med={np.median(d['maxth']):9.2e}  "
                      f"test out[0,1]={100 * np.mean(d['out_t']):5.1f}%  grid out[0,1]={100 * np.mean(d['out_g']):5.1f}%  "
                      f"grid range=[{lo:9.2e},{hi:9.2e}]  test AUC={np.mean(d['auc']):.3f}")
            print()
    sys.exit(0)
