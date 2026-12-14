# Heart Disease Risk Assessment Using Fuzzy Logic

An academic project on interpretable, pre-test heart disease risk assessment
with a Mamdani fuzzy inference system (5 inputs, 1 output), compared with ANFIS
and logistic regression.

This is an academic prototype, not a clinically validated diagnostic system.

## Status

All settings of the evaluation are frozen (Stage 5.4). The inner
cross-validation (Stage 5.5) and the outer test (Stage 5.6) on the Cleveland data
are complete.

- The fold plan for the Cleveland data is saved in `data/splits/`: 306 splits.
  These are 10 repeats x 5 outer folds, each with 5 inner folds, plus a
  final-model block.
- The membership functions are final (`FINAL_MF` in `pipeline/mf.py`). Their
  parameter justification is in Appendix C of `reports/project_status_tr.md`.
- Fold-wise isotonic rule tables were generated on the real data
  (`data/rules/`):
  - 612 tables = 306 training sets x 2 m candidates (0.5 and 2);
  - 66,096 cell rows.
- The tables were checked independently: 25/25 checks passed.

- The MATLAB checks were run on synthetic data only. All passed except K19 (the
  accuracy of the ANFIS solver, 6 failed rows), which stays on record as failed.
  `matlab/results/checks_public.csv` is the record. The frozen original
  `checks.csv` is not in this repository, because two of its cells contain a
  local folder path; nothing else was removed from the copy. The freeze check
  `pipeline/make_freeze.py` needs the original file, so it does not run in a
  clone; the other 66 hashes can be compared with
  `data/freeze/stage5_settings.json`.
- The settings and the SHA-256 of 67 files were frozen before any real-data
  result: `data/freeze/stage5_settings.json`.
- Inner cross-validation: 255 inner splits were scored for all three models. The
  choices of m, epochs and Youden threshold for each of the 51 blocks are locked
  in `results/stage5_5/selection_locked.json`.
- Outer test: the 50 outer test folds were scored once with the locked choices.
  Mean AUC (SD over the folds): logistic regression 0.853 (0.041), Mamdani 0.829
  (0.053), ANFIS 0.826 (0.053). No AUC difference between the models was shown
  statistically (Nadeau-Bengio corrected resampled t-test, approximate). ANFIS
  scores are not risk scores or probabilities. Details:
  `results/stage5_6/`.
- Stage 5.7, package 1 (diagnostics and monotonicity), package 2 (product
  operator) and package 3 (20 further ANFIS starting points) are complete. The
  first run of package 3 stopped because of a coding error before any measure was
  computed; the whole analysis was repeated, so its outer folds were scored a
  second time, with byte-identical scores
  (`results/stage5_7/package3_stopped_run_record.txt`).

Not done yet:

- the remaining prespecified sensitivity analyses (Stage 5.7, packages 4 and 5);
- external test on the Hungarian data.

All test results in this repository come from synthetic data, with these
exceptions:

- a compatibility check of the Hungarian data, which does not use the target
  variable;
- structural checks of the saved fold plan;
- an independent check of the fold-wise rule tables (no prediction, no
  performance metric);
- the inner cross-validation of Stage 5.5 and its check (selection only, no outer
  test prediction);
- the outer test of Stage 5.6 and its check;
- the analyses of Stage 5.7 and their checks.

## Contents

| Folder | Contents |
|---|---|
| `reports/` | `project_status_tr.md`: the working report (methods, results, decisions, plan; in Turkish). `stage5_7_protocol_tr.md`: approved protocol of Stage 5.7. Earlier stage reports were merged into the working report; their full text is in the git history |
| `pipeline/` | Nested cross-validation infrastructure: data loading, fold plan, membership functions, per-fold rule generation |
| `validation/` | Validation scripts and their saved outputs (`*_output.txt`) |
| `analysis/` | Exploratory data analysis from Stages 2–3 and its outputs |
| `data/raw/` | Original UCI Heart Disease files, unmodified |
| `matlab/` | MATLAB implementation of the fuzzy models, checks on synthetic data and their results |
| `results/stage5_5/` | Inner validation scores, locked selections, diagnostics and hashes of Stage 5.5 |
| `results/stage5_6/` | Outer test scores, metrics, predictions and hashes of Stage 5.6 |
| `results/stage5_7/` | Diagnostics and sensitivity analyses of Stage 5.7, one folder per package |
| `data/freeze/` | Frozen settings, file hashes and ANFIS starting points of the sensitivity analysis |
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
python -I pipeline/make_freeze.py
```

`pipeline/make_folds.py` and `pipeline/make_rules.py` never overwrite saved
files. If the files already exist, they only confirm that they are unchanged.

## Data

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease*
[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

The dataset is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in
`data/raw/` are redistributed unmodified.
