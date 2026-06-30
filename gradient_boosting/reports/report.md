# Gradient Boosting Report: Home Credit Default Risk

## Objective

This project builds a supervised machine-learning workflow for the Kaggle Home Credit Default
Risk competition. The modelling goal is ROC-AUC ranking: applicants with higher predicted
scores should rank as higher default risk. The result is a usable ranking model and a
Kaggle-style submission, but not a calibrated default-probability model.

## Dataset

The data are the Kaggle Home Credit Default Risk files under
`data/raw/home-credit-default-risk/` (`application_train.csv`, `application_test.csv`,
`bureau.csv`, `bureau_balance.csv`, `previous_application.csv`, `POS_CASH_balance.csv`,
`installments_payments.csv`, `credit_card_balance.csv`). They are not committed; see
`data/README.md`. No Kaggle leaderboard score is claimed.

## Target and class imbalance

The training set has 307,511 rows with a positive (`TARGET = 1`) rate of about 8.07%, so the
task is heavily imbalanced. That is why ROC AUC and average precision are the right ranking
metrics, and it means threshold-based classification and probability interpretation both need
care.

## Feature engineering

The pipeline uses application-only features plus enhanced features aggregated from the secondary
tables (`bureau`, `bureau_balance`, `previous_application`, `POS_CASH`,
`installments_payments`, `credit_card_balance`) by `SK_ID_CURR`. The sanitised feature-name
mappings are saved in `outputs/tables/feature_name_mapping_application_only.csv` and
`outputs/tables/feature_name_mapping_enhanced.csv`.

## Models and cross-validation

`outputs/tables/model_comparison_table.csv` compares LogisticRegression, RandomForest,
LightGBM, XGBoost, and CatBoost across the application-only and enhanced feature sets with
stratified K-fold cross-validation. The enhanced features lift the LightGBM mean ROC AUC from
about 0.765 (application-only) to about 0.783, the best result in the comparison. LightGBM
clearly beats logistic regression, and the per-fold AUC standard deviation is small, so the
folds are stable.

The Optuna-tuned, full-data, 5-fold LightGBM (`src/optuna_5fold_error_analysis.py`, results in
`outputs/tuned_lightgbm/`) reaches an out-of-fold ROC AUC of about 0.786, with fold AUCs in the
0.783-0.793 range.

## Interpretation

Feature importance (`outputs/figures/feature_importance.png`,
`outputs/tables/feature_importance.csv`) and the SHAP summary
(`outputs/figures/shap_summary.png`) both point to the `EXT_SOURCE_*` family as dominant. The
feature-source audit (`outputs/tuned_lightgbm/tables/feature_source_audit.csv`) confirms the
secondary-table aggregates matter: `previous_application` contributes 410 features (319 with
non-zero importance) and `credit_card_balance` contributes 140 (117 non-zero). These describe
the fitted model, not causal credit-risk drivers.

The misclassification analysis
(`outputs/tuned_lightgbm/tables/misclassification_by_customer_segment.csv`,
`outputs/tuned_lightgbm/figures/misclassification_segments.png`) breaks errors down by gender,
income type, education, and `EXT_SOURCE` missingness. Younger applicants and those with a
missing `EXT_SOURCE_3` show higher error rates, which is descriptive rather than causal.

Leakage is handled on purpose: the target is dropped before preprocessing, the categorical
encoding is fit on the combined train and test data, and the EDA correlation heatmap is
restricted so it does not leak signal.

## Calibration

The calibration diagnostics (`outputs/diagnostics/tables/calibration_table.csv`,
`outputs/diagnostics/figures/calibration_curve.png`, and the calibration-analysis outputs in
`outputs/diagnostics/`) show heavy overprediction: the mean predicted probability across deciles
averages about 0.40 against an observed default rate of about 0.08. On a held-out out-of-fold
split, isotonic calibration gives the lowest Brier and log-loss (Brier around 0.067 against
around 0.188 raw). Because class-weighted training pushes the scores away from event
probabilities, the raw scores are ranking scores, not calibrated probabilities.

## Submissions

All files in `outputs/submissions/` have 48,744 rows and the required `SK_ID_CURR,TARGET`
columns:

- `submission.csv`: baseline enhanced-LightGBM ranking submission.
- `submission_lightgbm_focused.csv`: the primary focused-LightGBM ranking submission.
- `submission_optuna_lightgbm.csv`: the Optuna-tuned 5-fold LightGBM submission.
- `submission_lightgbm_focused_calibrated.csv`: optional isotonic-calibrated probabilities
  (mean around 0.08), for interpreting probabilities only. It does not replace the ranking
  submission and claims no leaderboard score.

## Conclusion

This is a valid, AUC-oriented Home Credit ranking workflow with a full model comparison, stable
cross-validation, secondary-table feature engineering, Optuna tuning, SHAP interpretation,
segment-level error analysis, and calibration diagnostics. The main caveat is the one worth
repeating: the raw class-weighted LightGBM scores are not calibrated default probabilities, and
they should be used for ranking under the ROC-AUC metric.
