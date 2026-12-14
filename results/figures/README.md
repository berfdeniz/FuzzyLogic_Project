# Figures of the final Mamdani model

All pictures show the real final model: `matlab/models/heart_risk_mamdani_final.fis` (303 Cleveland records, m = 2,
108 rules), written by `matlab/make_final_fis.m` from the stored rule table. No picture was edited.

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
| `app_6_surface.png` | Control surface of hr_pct and oldpeak for age 60, cp_asym 1, exang 0 |

The inputs of the Rule Inference view, [68 1 83 1.8 0], are invented and belong to no patient. The score is 58.16 in
the app and in the Python reference. cp_asym and exang take only the values 0 and 1; the slopes between 0.4 and 0.6 are
never used. The small dips of the surface are real: the score is not fully monotone (Stage 5.7, package 1).

Check M6: the Rule Editor lists all 108 rules; every text and weight equals the stored table (compared by the script),
and all rules were also looked at in the pictures.
