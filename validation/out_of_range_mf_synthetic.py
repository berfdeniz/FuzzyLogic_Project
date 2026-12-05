import sys

import numpy as np

OUT = np.linspace(0, 100, 1001)


def trapmf(x, a, b, c, d):
    x = np.asarray(x, float)
    y1 = np.where(x >= b, 1.0, np.where(x < a, 0.0, (x - a) / np.where(b > a, b - a, 1)))
    y2 = np.where(x <= c, 1.0, np.where(x > d, 0.0, (d - x) / np.where(d > c, d - c, 1)))
    return np.minimum(y1, y2)


def trimf(x, a, b, c):
    return trapmf(x, a, b, b, c)


def gbellmf(x, a, b, c):
    return 1.0 / (1.0 + np.abs((np.asarray(x, float) - c) / a) ** (2 * b))


OUT_MF = [lambda z: trapmf(z, 0, 0, 20, 50), lambda z: trimf(z, 20, 50, 80), lambda z: trapmf(z, 50, 80, 100, 100)]


def age_sets(open_shoulder):
    hi = 200 if open_shoulder else 80
    lo = -100 if open_shoulder else 25
    return [lambda x: trapmf(x, lo, lo, 40, 50), lambda x: trimf(x, 40, 52.5, 65), lambda x: trapmf(x, 55, 65, hi, hi)]


def op_sets(open_shoulder):
    hi = 50 if open_shoulder else 6.5
    lo = -50 if open_shoulder else 0
    return [lambda x: trapmf(x, lo, lo, 0.5, 1.0), lambda x: trimf(x, 0.5, 1.5, 2.5), lambda x: trapmf(x, 2.0, 2.5, hi, hi)]


RULES = {(i, j): min(2, (i + j + 1) // 2) for i in range(3) for j in range(3)}


def mamdani(age, op, open_shoulder):
    ma = [f(age) for f in age_sets(open_shoulder)]
    mo = [f(op) for f in op_sets(open_shoulder)]
    agg = np.zeros_like(OUT)
    for (i, j), k in RULES.items():
        w = min(float(ma[i]), float(mo[j]))
        agg = np.maximum(agg, np.minimum(w, OUT_MF[k](OUT)))
    if agg.sum() == 0:
        return 50.0, True
    return float((agg * OUT).sum() / agg.sum()), False


if __name__ == "__main__":
    print("A) Mamdani, MATLAB trapmf/trimf formulas, age universe [25 80], oldpeak universe [0 6.5]")
    print("   closed shoulders: outer MF ends exactly at the universe bound (c = d = 80)")
    print("   open shoulders:   outer MF core extends far beyond the universe (c = d = 200)")
    print("   no rule fired -> output = midpoint of output range (documented evalfis behaviour)\n")
    print("   age   oldpeak | closed: output (no-rule-fired) | open: output | open, input clipped to universe")
    ok = True
    for age, op in [(28, 1.2), (60, 3.0), (80, 3.0), (81, 3.0), (90, 3.0), (20, 0.0), (60, 7.0)]:
        yc, nf = mamdani(age, op, False)
        yo, _ = mamdani(age, op, True)
        yclip, _ = mamdani(np.clip(age, 25, 80), np.clip(op, 0, 6.5), True)
        print(f"   {age:4.0f}  {op:6.1f}   | {yc:8.3f}  ({'YES' if nf else 'no '})             | {yo:8.3f}    | {yclip:8.3f}")
        ok &= abs(yo - yclip) < 1e-12
    print(f"\n   open shoulders: output for out-of-range input == output for clipped input: {'PASS' if ok else 'FAIL'}")

    print("\nB) ANFIS-style gbell grid (3 MFs, genfis-like init a=(hi-lo)/4, b=2) on age universe [25 80]")
    c = np.linspace(25, 80, 3)
    a = (80 - 25) / 4
    print("   age   normalized weight of [Young, Middle, Old]")
    for x in (25, 28, 52.5, 80, 85, 100, 150, 400, 2000):
        m = np.array([gbellmf(x, a, 2, ci) for ci in c])
        print(f"   {x:6.0f}  {np.round(m / m.sum(), 3)}")
    sys.exit(0 if ok else 1)
