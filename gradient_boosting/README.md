# Gradient Boosting (Home Credit Default Risk)

A supervised machine-learning pipeline for the Kaggle **Home Credit Default Risk**
competition. The target is binary and the metric being optimised is **ROC AUC**. The
pipeline runs through EDA, feature engineering from the secondary tables, a five-model
comparison, cross-validation, hyperparameter tuning, model interpretation (feature
importance and SHAP), calibration diagnostics, and a Kaggle submission file.

## Project objective

Produce a strong AUC-ranking model and a valid Kaggle-style submission, and be clear about
where it stops: the class-weighted scores are good for ranking but are **not** calibrated
default probabilities.

## Data

The Kaggle dataset is **not committed** (it is large and the competition terms apply). See
[`data/README.md`](data/README.md) for the expected layout and download steps. If the data
is missing, the notebook stops with a `FileNotFoundError` that lists the missing files.

## Environment setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Folder structure

```text
gradient_boosting/
  data/         # Kaggle CSVs (not committed; download from Kaggle)
  notebooks/    # 01 main pipeline, 02 robustness + calibration diagnostics
  src/          # reusable scripts (Optuna 5-fold + error analysis, calibration)
  outputs/      # figures, tables, submissions, and extended-run results
  reports/      # written report
  README.md
  requirements.txt
```

## How to run

1. Put the Kaggle files under `data/raw/home-credit-default-risk/`.
2. Open `notebooks/01_home_credit_gradient_boosting.ipynb`, select the project kernel, and
   run it top to bottom: EDA, then an application-only baseline, then enhanced features from
   the secondary tables, then a five-model cross-validated comparison (LogisticRegression,
   RandomForest, LightGBM, XGBoost, CatBoost), then evaluation (ROC, PR, confusion matrix),
   then feature importance and SHAP, then the submission. The run can be tuned with
   `HOME_CREDIT_N_SPLITS`, `HOME_CREDIT_GBDT_ESTIMATORS`, `HOME_CREDIT_RF_ESTIMATORS`,
   `HOME_CREDIT_LOGISTIC_MAX_ITER`, and `HOME_CREDIT_MAX_TRAIN_ROWS`.
3. Run `notebooks/02_home_credit_diagnostics.ipynb` for the focused LightGBM calibration and
   robustness diagnostics.
4. `python src/optuna_5fold_error_analysis.py` runs the full-data, Optuna-tuned, 5-fold
   LightGBM with a feature-source audit and a customer-segment error analysis.
5. `python src/calibration_analysis.py` fits Platt and isotonic calibration on held-out
   out-of-fold predictions and writes the optional calibrated submission.

## Outputs

- `figures/`, `tables/`: the main EDA and five-model comparison results (missing-value
  summary, target distribution, correlation heatmap, model comparison table, cross-validation
  results, feature importance, ROC/PR/confusion-matrix, SHAP).
- `submissions/`: the Kaggle submission files:
  - `submission.csv`: baseline enhanced-LightGBM submission.
  - `submission_lightgbm_focused.csv`: the primary focused-LightGBM ranking submission.
  - `submission_optuna_lightgbm.csv`: the Optuna-tuned 5-fold LightGBM submission.
  - `submission_lightgbm_focused_calibrated.csv`: optional isotonic-calibrated probabilities,
    for interpreting probabilities rather than for a better leaderboard score.
- `diagnostics/`: calibration tables and curves, threshold diagnostics, and a proxy
  walk-forward robustness check.
- `tuned_lightgbm/`: the Optuna 5-fold run (best params, fold AUCs, feature-source audit,
  misclassification-by-segment analysis).

Every submission file has 48,744 rows and the required `SK_ID_CURR,TARGET` columns.

## Key findings

- Adding features from the secondary tables lifts the LightGBM mean ROC AUC from about 0.765
  (application-only) to about 0.783; the Optuna 5-fold LightGBM reaches an OOF AUC of about
  0.786.
- LightGBM clearly beats logistic regression, and the folds are stable (low AUC standard
  deviation).
- The `EXT_SOURCE_*` features dominate, and the secondary-table aggregates
  (`previous_application`, `credit_card_balance`) contribute a meaningful amount.
- The raw class-weighted scores overestimate the default rate, so they are best used as
  ranking scores rather than calibrated probabilities. The full write-up is in
  [`reports/report.md`](reports/report.md).

## Limitations

No Kaggle leaderboard score is claimed. Full-data training is heavy. The proxy walk-forward
is exactly that: the application table has no real event timestamp, so it cannot support
genuine time-series validation.
