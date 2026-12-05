import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
CONT = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope"]
SCOPE = CONT + CAT


def load(path):
    df = pd.read_csv(path, header=None, names=COLS, na_values=["?", "-9", "-9.0"])
    df["target"] = (df["num"] > 0).astype(int)
    return df


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def describe_continuous(df):
    rows = {}
    for c in CONT:
        s = df[c].dropna()
        rows[c] = {
            "n": s.size, "mean": s.mean(), "std": s.std(), "var": s.var(),
            "min": s.min(), "p5": s.quantile(.05), "p25": s.quantile(.25),
            "median": s.median(), "p75": s.quantile(.75), "p95": s.quantile(.95),
            "max": s.max(), "skew": stats.skew(s), "shapiro_p": stats.shapiro(s).pvalue,
        }
    return pd.DataFrame(rows).T


def association(df):
    y = df["target"]
    out = []
    for c in CONT:
        a, b = df.loc[y == 0, c], df.loc[y == 1, c]
        u = stats.mannwhitneyu(a, b)
        auc = roc_auc_score(y, df[c])
        out.append({"var": c, "type": "cont", "mean_y0": a.mean(), "mean_y1": b.mean(),
                    "median_y0": a.median(), "median_y1": b.median(),
                    "test": "Mann-Whitney", "p": u.pvalue,
                    "effect": f"AUC={max(auc, 1 - auc):.3f} ({'+' if auc >= .5 else '-'})"})
    for c in CAT:
        ct = pd.crosstab(df[c], y)
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        out.append({"var": c, "type": "cat", "test": "Chi-square", "p": p,
                    "effect": f"CramerV={v:.3f}"})
    res = pd.DataFrame(out)
    mi = mutual_info_classif(df[SCOPE], y,
                             discrete_features=[c in CAT for c in SCOPE],
                             random_state=0, n_neighbors=5)
    res["mutual_info"] = res["var"].map(dict(zip(SCOPE, mi)))
    return res.sort_values("mutual_info", ascending=False)


def binned_rates(df):
    d = df.copy()
    d["hr_pct_pred"] = 100 * d["thalach"] / (220 - d["age"])
    bins = {
        "age": ([0, 45, 55, 65, 120], ["<45", "45-54", "55-64", ">=65"]),
        "trestbps": ([0, 120, 130, 140, 160, 300], ["<120", "120-129", "130-139", "140-159", ">=160"]),
        "chol": ([0, 200, 240, 300, 1000], ["<200", "200-239", "240-299", ">=300"]),
        "hr_pct_pred": ([0, 70, 85, 100, 200], ["<70%", "70-84%", "85-99%", ">=100%"]),
        "oldpeak": ([-1, 0, 1, 2, 10], ["0", "(0,1]", "(1,2]", ">2"]),
    }
    for c, (edges, labels) in bins.items():
        g = pd.cut(d[c], bins=edges, labels=labels, right=c == "oldpeak")
        t = d.groupby(g, observed=False)["target"].agg(["count", "mean"])
        t["mean"] = (100 * t["mean"]).round(1)
        t.columns = ["n", "disease_%"]
        print(f"\n{c}\n{t.to_string()}")


def main(raw_dir):
    raw_dir = Path(raw_dir)
    df = load(raw_dir / "processed.cleveland.data")

    section("1. SHAPE / MISSING / DUPLICATES (Cleveland processed)")
    print("shape:", df.shape)
    print("missing per column:\n", df[COLS].isna().sum()[lambda s: s > 0].to_string())
    print("rows with any missing (all 13 features):", df[COLS].isna().any(axis=1).sum())
    print("rows with any missing (scope B, 11 features):", df[SCOPE].isna().any(axis=1).sum())
    print("exact duplicate rows:", df[COLS].duplicated().sum())

    section("2. TARGET DISTRIBUTION")
    print(df["num"].value_counts().sort_index().to_string())
    print("binary (num>0):\n", df["target"].value_counts().sort_index().to_string())

    section("3. CONTINUOUS VARIABLES (scope B)")
    pd.set_option("display.width", 200)
    print(describe_continuous(df).round(3).to_string())
    print("\nvalues to check:")
    print(" chol > 400:", df.loc[df.chol > 400, "chol"].tolist())
    print(" trestbps >= 180:", sorted(df.loc[df.trestbps >= 180, "trestbps"].tolist()))
    print(" oldpeak == 0 share: %.1f%%" % (100 * (df.oldpeak == 0).mean()))
    print(" thalach < 100:", sorted(df.loc[df.thalach < 100, "thalach"].tolist()))

    section("4. CATEGORICAL VARIABLES: counts and disease rate (%)")
    for c in CAT:
        t = df.groupby(c)["target"].agg(["count", "mean"])
        t["mean"] = (100 * t["mean"]).round(1)
        t.columns = ["n", "disease_%"]
        print(f"\n{c}\n{t.to_string()}")

    section("5. ASSOCIATION WITH TARGET (num>0), ranked by mutual information")
    print(association(df).round(4).to_string(index=False))

    section("6. SPEARMAN CORRELATION AMONG CONTINUOUS INPUTS")
    print(df[CONT].corr(method="spearman").round(3).to_string())

    section("7. DISEASE RATE BY CLINICAL BINS (descriptive only)")
    binned_rates(df)

    section("8. OTHER SITES: missingness of scope-B variables (external validation check)")
    for f in ["processed.hungarian.data", "processed.switzerland.data", "processed.va.data"]:
        o = load(raw_dir / f)
        miss = (100 * o[SCOPE].isna().mean()).round(1)
        zero_chol = int((o["chol"] == 0).sum())
        complete = int((~o[SCOPE].isna().any(axis=1)).sum())
        print(f"\n{f}: n={len(o)}, complete scope-B rows={complete}, chol==0 rows={zero_chol}, "
              f"disease%={100 * o['target'].mean():.1f}")
        print(" missing %:", miss[miss > 0].to_dict())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
