# Heart Disease Risk Assessment Using Fuzzy Logic

An academic project on interpretable, pre-test heart disease risk assessment
with a Mamdani fuzzy inference system (5 inputs, 1 output), compared with ANFIS
and logistic regression.

This is an academic prototype, not a clinically validated diagnostic system.

## Status

The study is at the end of Stage 4 (nested cross-validation infrastructure).

- The fold plan for the Cleveland data is saved in `data/splits/`: 306 splits.
  These are 10 repeats x 5 outer folds, each with 5 inner folds, plus a
  final-model block.
- The membership functions are final (`FINAL_MF` in `pipeline/mf.py`). Their
  parameter justification is in `reports/stage4b_mf_parameter_justification_tr.md`.
- Fold-wise isotonic rule tables were generated on the real data
  (`data/rules/`):
  - 612 tables = 306 training sets x 2 m candidates (0.5 and 2);
  - 66,096 cell rows.
- The tables were checked independently: 25/25 checks passed.

Not done yet:

- selection of m and of the decision threshold;
- training and evaluation of any model (Mamdani, ANFIS, logistic regression);
- any MATLAB work.

The next stage is the selection of m on the inner folds, followed by the
evaluation.

All test results in this repository come from synthetic data, with three
exceptions:

- a compatibility check of the Hungarian data, which does not use the target
  variable;
- structural checks of the saved fold plan;
- an independent check of the fold-wise rule tables (no prediction, no
  performance metric).

## Contents

| Folder | Contents |
|---|---|
| `reports/` | Stage 3 methodology report (version 4.3), Stage 4 infrastructure report and Stage 4b membership-function parameter justification (working documents, in Turkish) |
| `pipeline/` | Nested cross-validation infrastructure: data loading, fold plan, membership functions, per-fold rule generation |
| `validation/` | Validation scripts and their saved outputs (`*_output.txt`) |
| `analysis/` | Exploratory data analysis from Stages 2–3 and its outputs |
| `data/raw/` | Original UCI Heart Disease files, unmodified |
| `data/splits/` | Saved nested cross-validation folds shared by all models, with SHA-256 manifest and per-split fingerprints |
| `data/rules/` | Fold-wise isotonic rule tables (612 tables = 306 training sets x 2 m candidates), summary, fold log and SHA-256 manifest |

## Running

Python 3.11 with numpy, pandas, scipy and scikit-learn:

```
python -I validation/<script>.py
python -I validation/hungarian_compat.py data/raw
python -I analysis/stage2_eda.py data/raw
python -I pipeline/make_folds.py
python -I pipeline/make_rules.py
```

`pipeline/make_folds.py` and `pipeline/make_rules.py` never overwrite saved
files. If the files already exist, they only confirm that they are unchanged.

## Data

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease*
[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

The dataset is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in
`data/raw/` are redistributed unmodified.
