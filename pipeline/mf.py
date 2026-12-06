from dataclasses import dataclass

import numpy as np


def trapmf(x, a, b, c, d):
    x = np.asarray(x, float)
    y1 = np.where(x >= b, 1.0, np.where(x < a, 0.0, (x - a) / np.where(b > a, b - a, 1)))
    y2 = np.where(x <= c, 1.0, np.where(x > d, 0.0, (d - x) / np.where(d > c, d - c, 1)))
    return np.minimum(y1, y2)


def trimf(x, a, b, c):
    return trapmf(x, a, b, b, c)


SHAPES = {"trapmf": trapmf, "trimf": trimf}


@dataclass(frozen=True)
class MFSpec:
    name: str
    is_final: bool
    sets: tuple


def fuzzify(spec, X):
    X = np.asarray(X, float)
    return [np.stack([SHAPES[shape](X[:, j], *params) for shape, params in mfs], 1)
            for j, (_, mfs) in enumerate(spec.sets)]


FAR = 1000.0

PLACEHOLDER = MFSpec(
    name="placeholder, NOT FINAL (crossovers age 45/60, HR% 70/85, oldpeak 1/2; open shoulders +/-1000)",
    is_final=False,
    sets=(
        ("age", (("trapmf", (-FAR, -FAR, 40, 50)), ("trapmf", (40, 50, 55, 65)), ("trapmf", (55, 65, FAR, FAR)))),
        ("cp_asym", (("trimf", (-1, 0, 1)), ("trimf", (0, 1, 2)))),
        ("hr_pct", (("trapmf", (-FAR, -FAR, 65, 75)), ("trapmf", (65, 75, 80, 90)), ("trapmf", (80, 90, FAR, FAR)))),
        ("oldpeak", (("trapmf", (-FAR, -FAR, 0.5, 1.5)), ("trimf", (0.5, 1.5, 2.5)), ("trapmf", (1.5, 2.5, FAR, FAR)))),
        ("exang", (("trimf", (-1, 0, 1)), ("trimf", (0, 1, 2)))),
    ),
)

BINARY_TRAP = (("trapmf", (-1, -0.5, 0.4, 0.6)), ("trapmf", (0.4, 0.6, 1.5, 2)))

FINAL_MF = MFSpec(
    name="final v1 (age 50/70 h=5, HR% 70/85 h=5, oldpeak 1/2 h=0.5, binary crisp trapmf; open shoulders +/-1000)",
    is_final=True,
    sets=(
        ("age", (("trapmf", (-FAR, -FAR, 45, 55)), ("trapmf", (45, 55, 65, 75)), ("trapmf", (65, 75, FAR, FAR)))),
        ("cp_asym", BINARY_TRAP),
        ("hr_pct", (("trapmf", (-FAR, -FAR, 65, 75)), ("trapmf", (65, 75, 80, 90)), ("trapmf", (80, 90, FAR, FAR)))),
        ("oldpeak", (("trapmf", (-FAR, -FAR, 0.5, 1.5)), ("trimf", (0.5, 1.5, 2.5)), ("trapmf", (1.5, 2.5, FAR, FAR)))),
        ("exang", BINARY_TRAP),
    ),
)

CANDIDATE_V2 = MFSpec(
    name="candidate v2 (superseded by FINAL_MF, identical sets; kept for the Stage 4b record)",
    is_final=False,
    sets=FINAL_MF.sets,
)
