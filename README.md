# Heart Disease Risk Assessment Using Fuzzy Logic

An academic project on interpretable, pre-test heart disease risk assessment
with a Mamdani fuzzy inference system (5 inputs, 1 output), compared with ANFIS
and logistic regression.

This is an academic prototype, not a clinically validated diagnostic system.

## Status

The study is at the end of Stage 3 (methodology). No model has been trained on
real data yet, and the MATLAB implementation has not started. All test results
in this repository come from synthetic data. The one exception is a
compatibility check of the Hungarian data, which does not use the target
variable.

## Contents

| Folder | Contents |
|---|---|
| `reports/` | Stage 3 methodology report, version 4 (working document, in Turkish) |
| `validation/` | Synthetic validation scripts and their saved outputs (`*_output.txt`) |
| `analysis/` | Exploratory data analysis from Stages 2–3 and its outputs |
| `data/raw/` | Original UCI Heart Disease files, unmodified |

## Running

Python 3.11 with numpy, pandas, scipy and scikit-learn:

```
python -I validation/<script>.py
python -I validation/hungarian_compat.py data/raw
python -I analysis/stage2_eda.py data/raw
```

## Data

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease*
[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

The dataset is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in
`data/raw/` are redistributed unmodified.
