import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from stage2_eda import load, section


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def entropy(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def mi(x, y):
    ct = pd.crosstab(x, y).values / len(x)
    return entropy(ct.sum(1)) + entropy(ct.sum(0)) - entropy(ct.ravel())


def cmi(x, y, z):
    return sum((z == v).mean() * mi(x[z == v], y[z == v]) for v in np.unique(z))


def cramers_v(x, y):
    ct = pd.crosstab(x, y)
    chi2, p, dof, _ = stats.chi2_contingency(ct, correction=False)
    return chi2, p, dof, np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))


def grouped_ll(g, y):
    ll = 0.0
    for v in np.unique(g):
        yy = y[g == v]
        k, n = yy.sum(), len(yy)
        for c in (k, n - k):
            if c:
                ll += c * np.log(c / n)
    return ll


def logit_dev(X, y):
    m = LogisticRegression(penalty=None, max_iter=5000).fit(X, y)
    return 2 * log_loss(y, m.predict_proba(X)[:, 1], normalize=False), m


def rate_table(df, col):
    rows = []
    for v, g in df.groupby(col):
        k, n = g.target.sum(), len(g)
        lo, hi = wilson(k, n)
        rows.append({col: v, "n": n, "disease": k, "rate_%": 100 * k / n,
                     "ci95_lo": 100 * lo, "ci95_hi": 100 * hi})
    return pd.DataFrame(rows).round(1)


def cp_analysis(df):
    section("A. CHEST PAIN: 4-level vs 2-level coding")
    y = df.target.values
    print(rate_table(df, "cp").to_string(index=False))
    print()
    print(rate_table(df, "cp2").to_string(index=False))
    for name, col in (("cp 4-level", "cp"), ("cp 2-level", "cp2")):
        chi2, p, dof, v = cramers_v(df[col], df.target)
        print(f"\n{name}: chi2={chi2:.2f} dof={dof} p={p:.2e} CramerV={v:.3f} "
              f"MI={mi(df[col].values, y):.4f} bits")
    sub = df[df.cp < 4]
    chi2, p, dof, v = cramers_v(sub.cp, sub.target)
    fisher = stats.fisher_exact(pd.crosstab(sub.cp == 1, sub.target).values)
    print(f"\nhomogeneity among cp=1,2,3 (n={len(sub)}): chi2={chi2:.2f} dof={dof} p={p:.3f} V={v:.3f}")
    print(f" typical(1) vs atypical+nonanginal(2,3), Fisher p={fisher.pvalue:.3f}")
    i4, i2 = mi(df.cp.values, y), mi(df.cp2.values, y)
    print(f"\ninformation retained by 2-level: {100 * i2 / i4:.1f}%  (loss {100 * (1 - i2 / i4):.1f}%)")
    lr = 2 * (grouped_ll(df.cp.values, y) - grouped_ll(df.cp2.values, y))
    print(f"likelihood-ratio test 4-level vs 2-level: LR={lr:.2f}, df=2, p={stats.chi2.sf(lr, 2):.3f}")
    print(f"AIC 4-level={-2 * grouped_ll(df.cp.values, y) + 2 * 4:.1f}  "
          f"AIC 2-level={-2 * grouped_ll(df.cp2.values, y) + 2 * 2:.1f}")


def hr_analysis(df):
    section("B. HR% (220-age) vs Tanaka (208-0.7*age) vs raw thalach")
    cols = {"thalach": "thalach", "HRpct_220": "hrp", "HRpct_Tanaka": "hrp_t"}
    rows = {}
    for lab, c in cols.items():
        s = df[c]
        auc = roc_auc_score(df.target, -s)
        rows[lab] = {"mean": s.mean(), "std": s.std(), "min": s.min(), "p5": s.quantile(.05),
                     "p25": s.quantile(.25), "median": s.median(), "p75": s.quantile(.75),
                     "p95": s.quantile(.95), "max": s.max(), "skew": stats.skew(s),
                     "AUC(lower=risk)": auc,
                     "rho_age": stats.spearmanr(s, df.age)[0],
                     "rho_oldpeak": stats.spearmanr(s, df.oldpeak)[0]}
    print(pd.DataFrame(rows).T.round(3).to_string())
    print(f"\nHRpct_220 >= 100%: {(df.hrp >= 100).sum()} rows; >= 110%: {(df.hrp >= 110).sum()}; "
          f"< 60%: {(df.hrp < 60).sum()}")
    print(f"below 85% (220-age): {(df.hrp < 85).sum()} ({100 * (df.hrp < 85).mean():.1f}%); "
          f"below 85% (Tanaka): {(df.hrp_t < 85).sum()} ({100 * (df.hrp_t < 85).mean():.1f}%)")
    print("\nlowest 5 HRpct_220:")
    print(df.nsmallest(5, "hrp")[["age", "thalach", "hrp", "target"]].round(1).to_string(index=False))
    print("highest 5 HRpct_220:")
    print(df.nlargest(5, "hrp")[["age", "thalach", "hrp", "target"]].round(1).to_string(index=False))
    for c in ("hrp", "hrp_t"):
        g = pd.cut(df[c], [0, 70, 85, 100, 200], labels=["<70", "70-84", "85-99", ">=100"], right=False)
        t = df.groupby(g, observed=False).target.agg(["count", "mean"])
        t["mean"] = (100 * t["mean"]).round(1)
        print(f"\n{c} disease rate by band\n{t.to_string()}")
    print("\nin-sample logistic AUC (descriptive only, not model selection):")
    z = (df - df.mean()) / df.std()
    for lab, X in (("age+thalach", z[["age", "thalach"]]), ("age+HRpct_220", z[["age", "hrp"]]),
                   ("HRpct_220 alone", z[["hrp"]]), ("thalach alone", z[["thalach"]])):
        dev, m = logit_dev(X.values, df.target.values)
        print(f" {lab:16s} AUC={roc_auc_score(df.target, m.predict_proba(X.values)[:, 1]):.3f} "
              f"deviance={dev:.1f} coef={np.round(m.coef_[0], 3).tolist()}")


def cp_exang(df):
    section("C. CP - EXANG ASSOCIATION")
    print(pd.crosstab(df.cp, df.exang, margins=True).to_string())
    for name, col in (("cp 4-level", "cp"), ("cp 2-level", "cp2")):
        chi2, p, dof, v = cramers_v(df[col], df.exang)
        print(f"\n{name} x exang: chi2={chi2:.2f} dof={dof} p={p:.2e} CramerV/phi={v:.3f}")
    ct = pd.crosstab(df.cp2, df.exang).values
    a, b, c, d = ct[1, 1], ct[1, 0], ct[0, 1], ct[0, 0]
    orr = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    print(f"OR(exang | asymptomatic vs symptomatic) = {orr:.2f} "
          f"[{np.exp(np.log(orr) - 1.96 * se):.2f}, {np.exp(np.log(orr) + 1.96 * se):.2f}]")
    print(f"P(exang=1 | asym)={a / (a + b):.3f}  P(exang=1 | sympt)={c / (c + d):.3f}")
    print("\ndisease rate by cp2 x exang:")
    t = df.groupby(["cp2", "exang"]).target.agg(["count", "sum", "mean"])
    t["mean"] = (100 * t["mean"]).round(1)
    t.columns = ["n", "disease", "rate_%"]
    print(t.to_string())
    y, e, c2, c4 = df.target.values, df.exang.values, df.cp2.values, df.cp.values
    print(f"\nI(Y;exang)={mi(e, y):.4f}  I(Y;exang|cp2)={cmi(e, y, c2):.4f}  "
          f"I(Y;exang|cp4)={cmi(e, y, c4):.4f}")
    print(f"I(Y;cp2)={mi(c2, y):.4f}  I(Y;cp2|exang)={cmi(c2, y, e):.4f}")
    print(f"I(Y;cp4)={mi(c4, y):.4f}  I(Y;cp4|exang)={cmi(c4, y, e):.4f}")
    print(f"I(Y;cp2,exang) joint={mi(c2 * 2 + e, y):.4f}")
    d1, _ = logit_dev(c2.reshape(-1, 1), y)
    d2, _ = logit_dev(np.c_[c2, e], y)
    d3, _ = logit_dev(e.reshape(-1, 1), y)
    print(f"\nLR test add exang to cp2: LR={d1 - d2:.2f} p={stats.chi2.sf(d1 - d2, 1):.2e}")
    print(f"LR test add cp2 to exang: LR={d3 - d2:.2f} p={stats.chi2.sf(d3 - d2, 1):.2e}")
    mh = stats.contingency.odds_ratio
    for v in (0, 1):
        s = df[df.cp2 == v]
        r = mh(pd.crosstab(s.exang, s.target).values)
        ci = r.confidence_interval()
        print(f" OR(disease | exang) within cp2={v}: {r.statistic:.2f} [{ci.low:.2f}, {ci.high:.2f}]")


def cell_occupancy(df):
    section("D. RULE-CELL OCCUPANCY (crisp approximation of fuzzy cells)")
    a = pd.cut(df.age, [0, 45, 60, 200], labels=False, right=False)
    h = pd.cut(df.hrp, [0, 70, 85, 300], labels=False, right=False)
    o = pd.cut(df.oldpeak, [-1, 1, 2, 10], labels=False, right=False)
    for name, cpcol, ncp in (("2-level cp", "cp2", 2), ("4-level cp", "cp", 4)):
        key = pd.DataFrame({"a": a, "c": df[cpcol], "h": h, "o": o, "e": df.exang})
        cnt = key.value_counts()
        total = 3 * ncp * 3 * 3 * 2
        for frac, lab in ((1.0, "full n=303"), (0.7, "expected train n~212")):
            c = cnt * frac
            print(f"{name} ({total} cells), {lab}: non-empty={int((c > 0).sum())} "
                  f"({100 * (c > 0).sum() / total:.0f}%), >=3={int((c >= 3).sum())}, "
                  f">=5={int((c >= 5).sum())}, empty={total - int((c > 0).sum())}")


def main(raw_dir):
    df = load(Path(raw_dir) / "processed.cleveland.data")
    df = df[["age", "sex", "cp", "thalach", "exang", "oldpeak", "target"]].copy()
    df["cp2"] = (df.cp == 4).astype(int)
    df["hrp"] = 100 * df.thalach / (220 - df.age)
    df["hrp_t"] = 100 * df.thalach / (208 - 0.7 * df.age)
    pd.set_option("display.width", 200)
    print("NOTE: exploratory analysis on the FULL dataset (n=303); no split exists yet.")
    cp_analysis(df)
    hr_analysis(df)
    cp_exang(df)
    cell_occupancy(df)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
