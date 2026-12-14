"""Which chest pain does code 4 of the UCI heart disease files mark?

The UCI documentation says 1 = typical angina ... 4 = asymptomatic. Pattabhi (2026, arXiv:2611.33248, preprint) reports
that the codes are stored in reverse. The raw files with 76 attributes also record the three features of typical angina
(attributes 5-7: substernal, provoked by exertion, relieved by rest). This script counts them per stored code.
The outcome is not read. In the raw Cleveland file the three fields are empty (-9).

  python -I validation/chest_pain_code_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data/raw"


def records(name):
    out, now = [], []
    for token in (RAW / name).read_text(encoding="latin-1").split():
        now.append(token)
        if token == "name":
            out.append(now)
            now = []
    return out


def main():
    ok = True
    for site, raw, processed in (("Hungary", "hungarian.data", "processed.hungarian.data"), ("Long Beach", "long-beach-va.data", "processed.va.data"), ("Switzerland", "switzerland.data", "processed.switzerland.data")):
        r = [x for x in records(raw) if len(x) == 76]
        t = pd.DataFrame([[float(v) for v in x[4:7]] + [float(x[8])] for x in r], columns=["painloc", "painexer", "relrest", "cp"])
        p = pd.read_csv(RAW / processed, header=None, na_values="?")[2]
        same = t["cp"].value_counts().sort_index().to_dict() == p.value_counts().sort_index().to_dict()
        known = t[(t[["painloc", "painexer", "relrest"]] >= 0).all(axis=1)]
        n = known[["painloc", "painexer", "relrest"]].sum(axis=1).astype(int)
        table = pd.crosstab(known["cp"].astype(int), n).reindex(index=[1, 2, 3, 4], columns=[0, 1, 2, 3], fill_value=0)
        means = n.groupby(known["cp"]).mean().to_numpy()
        share = table.loc[4, 3] / table.loc[4].sum()
        good = same and share > 0.9 and bool(np.all(np.diff(means) >= 0))
        ok &= good
        print(f"{site}: {len(r)} raw records, code counts equal to the processed file: {same}")
        print("  code | records with 0, 1, 2, 3 features of typical angina")
        for c in (1, 2, 3, 4):
            print(f"  {c}    | {', '.join(str(v) for v in table.loc[c])}")
        print(f"  [{'PASS' if good else 'FAIL'}] code 4: {table.loc[4, 3]} of {table.loc[4].sum()} have all three; the mean number never falls from code 1 to 4: {', '.join(f'{m:.2f}' for m in means)}")
    c = [x for x in records("cleveland.data") if len(x) == 76]
    empty = all(x[4:7] == ["-9"] * 3 for x in c)
    print(f"Cleveland: {len(c)} readable raw records, the three fields are empty in all: {empty}; not testable here")
    return 0 if ok and empty else 1


if __name__ == "__main__":
    sys.exit(main())
