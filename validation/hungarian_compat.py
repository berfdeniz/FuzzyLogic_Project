import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
from stage2_eda import COLS, load, section

INPUTS = ["age", "cp", "thalach", "oldpeak", "exang"]


def raw76(path):
    tok = Path(path).read_text().split()
    recs, cur = [], []
    for t in tok:
        cur.append(t)
        if t == "name":
            recs.append(cur)
            cur = []
    return recs


def profile(df, label):
    d = df[INPUTS].copy()
    d["hrp_t"] = 100 * d.thalach / (208 - 0.7 * d.age)
    out = {"site": label, "n": len(d), "complete_5": int(d[INPUTS].notna().all(axis=1).sum())}
    for c in INPUTS:
        out[f"miss_{c}"] = int(d[c].isna().sum())
    return out, d


def main(raw):
    raw = Path(raw)
    cle, hun = load(raw / "processed.cleveland.data"), load(raw / "processed.hungarian.data")
    print("NOTE: coding / measurement / missingness only. The target column is NOT used anywhere below.")
    section("1. MISSINGNESS OF THE 5 MODEL INPUTS")
    rows, data = [], {}
    for df, lab in ((cle, "Cleveland"), (hun, "Hungarian")):
        r, d = profile(df, lab)
        rows.append(r)
        data[lab] = d
    print(pd.DataFrame(rows).to_string(index=False))
    h = data["Hungarian"]
    print("\nHungarian rows with any missing input:")
    print(hun.loc[h[INPUTS].isna().any(axis=1), INPUTS].to_string())

    section("2. VALUE SETS / CODING OF CATEGORICAL INPUTS")
    for c in ("cp", "exang"):
        for lab, d in data.items():
            print(f"{lab:9s} {c}: {d[c].value_counts(dropna=False).sort_index().to_dict()}")

    section("3. RANGES / MEASUREMENT PROPERTIES OF CONTINUOUS INPUTS")
    for c in ("age", "thalach", "oldpeak", "hrp_t"):
        for lab, d in data.items():
            s = d[c].dropna()
            q = s.quantile([0, .05, .25, .5, .75, .95, 1]).round(1).tolist()
            print(f"{lab:9s} {c:8s} n={s.size:3d} min/p5/p25/med/p75/p95/max={q}")
    for lab, d in data.items():
        s = d.oldpeak.dropna()
        print(f"{lab:9s} oldpeak: zero={100 * (s == 0).mean():.1f}%  negative={int((s < 0).sum())}  "
              f"non-multiple-of-0.1={int((np.abs(s * 10 - np.round(s * 10)) > 1e-9).sum())}  "
              f"non-integer={int((s % 1 != 0).sum())}  distinct={s.nunique()}")
        if lab == "Hungarian":
            print(f"          oldpeak value counts: {s.value_counts().sort_index().to_dict()}")
        print(f"{lab:9s} age integer: {bool((d.age.dropna() % 1 == 0).all())}; "
              f"thalach integer: {bool((d.thalach.dropna() % 1 == 0).all())}; "
              f"HR%(Tanaka)>=100: {int((d.hrp_t >= 100).sum())}")

    section("4. DUPLICATES AND PROCESSED vs REPROCESSED FILE")
    print(f"Hungarian exact duplicate rows (13 features): {int(hun[COLS[:-1]].duplicated().sum())}")
    rep = pd.read_csv(raw / "reprocessed.hungarian.data", sep=r"\s+", header=None, names=COLS,
                      na_values=["?", "-9", "-9.0"])
    print(f"processed rows={len(hun)}, reprocessed rows={len(rep)}")
    a = hun[COLS[:-1]].fillna(-9).round(3).astype(str).agg(" ".join, axis=1)
    b = rep[COLS[:-1]].fillna(-9).round(3).astype(str).agg(" ".join, axis=1)
    print(f"feature rows in reprocessed not in processed: {int((~b.isin(set(a))).sum())}; "
          f"in processed not in reprocessed: {int((~a.isin(set(b))).sum())}")
    ka = sorted(map(tuple, hun[INPUTS].fillna(-9).values.tolist()))
    kb = sorted(map(tuple, rep[INPUTS].fillna(-9).values.tolist()))
    print(f"5 model inputs identical as a multiset in both files: {ka == kb}")
    for c in ("slope", "ca", "thal"):
        print(f" {c}: missing processed={int(hun[c].isna().sum())}, reprocessed={int(rep[c].isna().sum())}")

    section("5. MEASUREMENT CONTEXT FROM THE 76-ATTRIBUTE RAW FILE (hungarian.data)")
    recs = raw76(raw / "hungarian.data")
    lens = pd.Series([len(r) for r in recs]).value_counts().to_dict()
    print(f"records parsed: {len(recs)}, tokens per record: {lens}")
    if lens == {76: len(recs)}:
        R = pd.DataFrame([[float(x) for x in r[:75]] for r in recs])
        names = {23: "dig", 24: "prop", 25: "nitr", 26: "pro", 28: "proto", 29: "thaldur", 32: "thalach_raw",
                 38: "exang_raw", 40: "oldpeak_raw", 3: "age_raw", 9: "cp_raw"}
        for i, nm in names.items():
            col = R[i - 1].replace(-9, np.nan)
            if nm in ("proto", "prop", "dig", "nitr", "pro"):
                print(f" {nm:8s}: {col.value_counts(dropna=False).sort_index().to_dict()}")
        proc = hun[["age", "cp", "thalach", "exang", "oldpeak"]].fillna(-9).values
        rawk = R[[2, 8, 31, 37, 39]].values
        ps = {tuple(np.round(x, 3)) for x in proc}
        print(f" raw records whose (age,cp,thalach,exang,oldpeak) appear in processed file: "
              f"{sum(tuple(np.round(x, 3)) in ps for x in rawk)}/{len(rawk)}")
    print("\nCleveland raw 76-attribute file is documented as corrupted (data/raw/WARNING); "
          "protocol / medication cannot be compared from it.")

    section("6. HUNGARIAN VALUES vs PROPOSED UNIVERSES AND vs CLEVELAND OBSERVED RANGE")
    universes = {"age": (25, 80), "hrp_t": (40, 130), "oldpeak": (0, 6.5)}
    c, hd = data["Cleveland"], data["Hungarian"]
    for col, (lo, hi) in universes.items():
        s = hd[col].dropna()
        cmin, cmax = c[col].min(), c[col].max()
        print(f"{col:8s} universe [{lo}, {hi}]: outside={int(((s < lo) | (s > hi)).sum())};  "
              f"Cleveland range [{cmin:.1f}, {cmax:.1f}]: below={int((s < cmin).sum())}, above={int((s > cmax).sum())}")
    dup = hun[COLS[:-1]].duplicated(keep=False)
    print(f"\nduplicated feature rows (both copies): index {hun.index[dup].tolist()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
