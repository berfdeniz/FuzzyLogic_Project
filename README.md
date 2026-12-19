# Heart Disease Risk Assessment Using Fuzzy Logic

An academic project on interpretable, pre-test heart disease risk assessment
with a Mamdani fuzzy inference system (5 inputs, 1 output), compared with ANFIS,
logistic regression, random forest, SVM and gradient boosting.

This is an academic prototype, not a clinically validated diagnostic system.

## Status

All analyses are complete: the nested cross-validation on the Cleveland data (the
main result), the prespecified sensitivity analyses, one external test on the
Hungarian data, and a comparison with three machine learning models. The course
report is written; it is not part of this repository.

| AUC | Cleveland, mean of 50 outer test folds (SD) | Hungary, 293 records (95% CI) |
|---|---|---|
| **Mamdani** | 0.829 (0.053) | 0.858 (0.813-0.903) |
| ANFIS | 0.826 (0.053) | 0.848 (0.796-0.900) |
| Logistic regression | 0.853 (0.041) | 0.883 (0.841-0.926) |
| Random forest | 0.851 (0.042) | 0.875 (0.832-0.918) |
| SVM (RBF) | 0.848 (0.041) | 0.873 (0.828-0.917) |
| Gradient boosting | 0.844 (0.042) | 0.883 (0.842-0.924) |

No AUC difference was shown statistically on the Cleveland data, which does not
prove that the models are equivalent. On the Hungarian data, logistic regression
discriminated better than the Mamdani system (difference 0.025, DeLong p = 0.008;
three comparisons, no correction planned beforehand).

The last three models were added after the results of the first three were known, at
the request of the course instructor. Their settings, seeds and tests were fixed
before they were trained (`data/freeze/stage7_ml_protocol.json`). Against the Mamdani
system, only gradient boosting on the Hungarian data discriminated better (difference
0.025, p = 0.041 after the Holm correction over three comparisons). None of the more
complex models had a higher AUC than logistic regression. The Mamdani system offers rules that
can be read in clinical terms, at a measured cost in discrimination.

**Chest pain input:** the input called `cp_asym` in the code and in the frozen files is
code 4 of the UCI attribute `cp`. The UCI documentation names this code asymptomatic,
but the raw files show that it marks typical angina
(`validation/chest_pain_code_check.py`). The model for use and presentation,
`matlab/models/heart_risk_mamdani.fis`, therefore names the input `typical_angina`.
All numbers are the same.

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
- Stage 5.7, packages 4 and 5: Mamdani without order constraints (mean AUC
  difference from the main analysis +0.005), HR% with 220 - age (Mamdani -0.005,
  ANFIS +0.001, logistic regression 0.000) and four chest pain categories with 216
  rules (-0.001). The mean AUC hardly changes, but 5-12% of the Mamdani class
  predictions do. No variant was selected.
- Final models: trained on all 303 Cleveland records and fixed, with their
  thresholds, before the external test (`results/final_models/`).
- External test: 293 Hungarian records, scored once with the fixed models and
  thresholds (`results/external_hungarian/`). It is a test of transportability, not
  a clinical validation. The case mix differs, and for 30.4% of the records the
  strongest rule of the Mamdani system has little support in the Cleveland data.
- Machine learning comparison: 765 inner folds, then 150 outer models with locked
  settings, then one external test of the three locked final models
  (`results/stage7_ml/`). It also holds a ranking measure and an input importance that
  is the same for all six models.
- Figures: screenshots of the real final model in the MATLAB Fuzzy Logic Designer
  and seven result figures (`results/figures/`).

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
- the analyses of Stage 5.7 and their checks;
- the final models, the external test and their check;
- the machine learning comparison of Stage 7 and its check;
- the check of the chest pain code in the raw UCI files (the outcome is not read).

## Contents

| Folder | Contents |
|---|---|
| `reports/` | `project_status_tr.md`: the working report (methods, results, decisions, plan; in Turkish). `stage5_7_protocol_tr.md`: approved protocol of Stage 5.7. Earlier stage reports were merged into the working report; their full text is in the git history |
| `pipeline/` | Data loading, fold plan, membership functions, rule generation, nested cross-validation, sensitivity analyses, final models, external test and machine learning comparison |
| `validation/` | Validation scripts and their saved outputs (`*_output.txt`) |
| `analysis/` | Exploratory data analysis from Stages 2–3 and its outputs |
| `data/raw/` | Original UCI Heart Disease files, unmodified |
| `matlab/` | MATLAB implementation of the fuzzy models, checks on synthetic data and their results |
| `results/stage5_5/` | Inner validation scores, locked selections, diagnostics and hashes of Stage 5.5 |
| `results/stage5_6/` | Outer test scores, metrics, predictions and hashes of Stage 5.6 |
| `results/stage5_7/` | Diagnostics and sensitivity analyses of Stage 5.7, one folder per package |
| `results/final_models/` | The three final models, their thresholds and hashes |
| `results/external_hungarian/` | External test: scores, metrics, DeLong tests, case mix and hashes |
| `results/stage7_ml/` | Machine learning comparison: `cleveland`, `final` and `external` |
| `results/figures/` | Figures for the paper, with their own README |
| `data/freeze/` | Frozen settings, file hashes, ANFIS starting points of the sensitivity analysis and the protocol of the machine learning comparison |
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
