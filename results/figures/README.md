# Figures

## Final Mamdani model

The pictures in `app/` show the real final model (303 Cleveland records, m = 2, 108 rules). The file shown is
`matlab/models/heart_risk_mamdani.fis`: a copy of `heart_risk_mamdani_final.fis` in which only the name of the chest pain
input is corrected, from `cp_asym` to `typical_angina` (`matlab/make_submission_fis.m` checks that all scores are equal).
Earlier pictures with the old name are in the git history. No picture was edited.

`app/` holds screenshots of the MATLAB Fuzzy Logic Designer (R2026b Update 3), taken by the app window itself with
`matlab/app_screenshots.m`. The light theme was set for the session; the views `app_2` and `app_5` use a page zoom of 75%.

| File | Content |
|---|---|
| `app_1_overview.png` | App window with the operators: min, max, min, max, centroid; 5 inputs, 1 output, 108 rules |
| `app_2_fis_plot.png` | System plot: 5 inputs and 1 output (Figure 3 of the paper) |
| `app_3_mf_*.png` | Membership Function Editor, one picture per variable |
| `app_4_rules_*.png` | Rule Editor: rules 1-27, 28-54, 55-81 and 82-108 |
| `app_4_rule_list.txt` | The 108 rule texts as listed by the Rule Editor |
| `app_5_rule_inference_*.png` | Rule Inference view (the former Rule Viewer; Figure 5 of the paper), first and last rules |
| `app_6_surface.png` | Control surface of hr_pct and oldpeak for age 60, typical_angina 1, exang 0 |

The inputs of the Rule Inference view, [68 1 83 1.8 0], are invented and belong to no patient. The score is 58.16 in
the app and in the Python reference. typical_angina and exang take only the values 0 and 1; the slopes between 0.4 and 0.6 are
never used. The small dips of the surface are real: the score is not fully monotone (Stage 5.7, package 1).

Check M6: the Rule Editor lists all 108 rules; every text and weight equals the stored table (compared by the script),
and all rules were also looked at in the pictures.

## Results

Drawn by `matlab/result_figures.m` from the stored result files only. The script scores and selects nothing, and it
stops if an AUC read from a ROC curve differs from the stored one.

| File | Content | Source |
|---|---|---|
| `results_1_outer_auc.png` | AUC of the 50 outer test folds. Dot and number: mean. Bar: 2.5th to 97.5th percentile of the folds | `results/stage5_6/metrics_folds.csv` |
| `results_2_external_roc.png` | ROC curves of the external test on 293 Hungarian records. Dots: the thresholds fixed on the Cleveland data | `results/external_hungarian/` |
| `results_3_sensitivity.png` | Change of the mean AUC in the sensitivity analyses C, E, F and G. Bar: 2.5th to 97.5th percentile of the 50 paired fold differences | `results/stage5_7/` |
| `results_4_case_mix.png` | Distribution of age, HR% and oldpeak in the Cleveland and the Hungarian records | `results/external_hungarian/case_mix.csv` and `data/raw/` |
| `results_5_ml_auc.png` | AUC of all six models in both data sets. Left bar: 2.5th to 97.5th percentile of the folds. Right bar: 95% confidence interval | `results/stage5_6/`, `results/external_hungarian/`, `results/stage7_ml/` |
| `results_6_ranking.png` | Share of the diseased patients among the first 10%, 20% and 30% of the ranking | `results/stage7_ml/` |
| `results_7_input_importance.png` | Mean decrease of the outer-fold AUC when the values of one input are exchanged at random among the records | `results/stage7_ml/cleveland/importance_summary.csv` |

- The percentile bars are not confidence intervals, because the folds share patients.
- The long straight parts of the Mamdani ROC curve are real: the 293 records have only 106 different scores.
- Analysis D (20 ANFIS starting points) is not in `results_3_sensitivity.png`, because its measure is a range over
  starting points, not one difference.
