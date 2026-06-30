from __future__ import annotations

import os
import random
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_DIR / "data" / "raw" / "home-credit-default-risk"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "tuned_lightgbm"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
SUBMISSIONS_DIR = PROJECT_DIR / "outputs" / "submissions"

RANDOM_SEED = 42
N_SPLITS = int(os.getenv("HOME_CREDIT_N_SPLITS", "5"))
N_TRIALS = int(os.getenv("HOME_CREDIT_OPTUNA_TRIALS", "10"))
MAX_TRAIN_ROWS_ENV = os.getenv("HOME_CREDIT_MAX_TRAIN_ROWS")
MAX_TRAIN_ROWS = int(MAX_TRAIN_ROWS_ENV) if MAX_TRAIN_ROWS_ENV not in [None, ""] else None
N_JOBS = int(os.getenv("HOME_CREDIT_N_JOBS", "-1"))
MIN_SEGMENT_COUNT = int(os.getenv("HOME_CREDIT_MIN_SEGMENT_COUNT", "500"))

REQUIRED_DATA_FILES = [
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "previous_application.csv",
    "POS_CASH_balance.csv",
    "installments_payments.csv",
    "credit_card_balance.csv",
]

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
optuna.logging.set_verbosity(optuna.logging.WARNING)
sns.set_theme(style="whitegrid")


def require_files() -> None:
    missing = [name for name in REQUIRED_DATA_FILES if not (DATA_RAW_DIR / name).exists()]
    if missing:
        raise FileNotFoundError("Missing Home Credit files: " + ", ".join(missing))


def add_application_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(result.columns):
        result["CREDIT_INCOME_RATIO"] = result["AMT_CREDIT"] / result["AMT_INCOME_TOTAL"].replace(0, np.nan)
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(result.columns):
        result["ANNUITY_INCOME_RATIO"] = result["AMT_ANNUITY"] / result["AMT_INCOME_TOTAL"].replace(0, np.nan)
    if {"AMT_ANNUITY", "AMT_CREDIT"}.issubset(result.columns):
        result["CREDIT_TERM"] = result["AMT_ANNUITY"] / result["AMT_CREDIT"].replace(0, np.nan)
    if "DAYS_BIRTH" in result.columns:
        result["AGE_YEARS"] = -result["DAYS_BIRTH"] / 365.25
    if "DAYS_EMPLOYED" in result.columns:
        result["EMPLOYED_YEARS"] = -result["DAYS_EMPLOYED"].replace(365243, np.nan) / 365.25
    return result


def aggregate_by_key(frame: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    if key not in frame.columns:
        raise ValueError(f"{key} is missing from secondary table for prefix {prefix}.")
    numeric_columns = frame.select_dtypes(include=[np.number]).columns.drop(key, errors="ignore").tolist()
    categorical_columns = frame.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    aggregations = {column: ["count", "mean", "min", "max", "sum", "std"] for column in numeric_columns}
    numeric_agg = frame.groupby(key).agg(aggregations) if aggregations else pd.DataFrame(index=frame[key].drop_duplicates())
    if not numeric_agg.empty:
        numeric_agg.columns = [f"{prefix}_{column}_{stat}" for column, stat in numeric_agg.columns]

    categorical_parts = []
    for column in categorical_columns:
        dummies = pd.get_dummies(
            frame[[key, column]].fillna("Missing"),
            columns=[column],
            prefix=f"{prefix}_{column}",
            dtype=np.uint8,
        )
        categorical_agg = dummies.groupby(key).agg(["mean", "sum"])
        categorical_agg.columns = [f"{name}_{stat}" for name, stat in categorical_agg.columns]
        categorical_parts.append(categorical_agg)

    parts = [part for part in [numeric_agg] + categorical_parts if not part.empty]
    if not parts:
        raise ValueError(f"No aggregatable columns were found for prefix {prefix}.")
    return pd.concat(parts, axis=1).reset_index()


def sanitize_feature_name(name: object) -> str:
    clean_name = re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_")
    if clean_name == "":
        clean_name = "feature"
    if clean_name[0].isdigit():
        clean_name = "feature_" + clean_name
    return clean_name


def sanitize_columns(columns: list[str]) -> tuple[list[str], pd.DataFrame]:
    used_names: dict[str, int] = {}
    sanitized_columns = []
    mapping_rows = []
    for original_name in columns:
        base_name = sanitize_feature_name(original_name)
        count = used_names.get(base_name, 0)
        sanitized_name = base_name if count == 0 else f"{base_name}_{count}"
        used_names[base_name] = count + 1
        sanitized_columns.append(sanitized_name)
        mapping_rows.append({"original_feature": original_name, "sanitized_feature": sanitized_name})
    return sanitized_columns, pd.DataFrame(mapping_rows)


def source_for_feature(original_feature: str) -> str:
    for prefix, source in [
        ("PREV_", "previous_application"),
        ("CC_", "credit_card_balance"),
        ("BUREAU_", "bureau_and_bureau_balance"),
        ("POS_", "POS_CASH_balance"),
        ("INST_", "installments_payments"),
    ]:
        if original_feature.startswith(prefix):
            return source
    return "application"


def build_feature_matrix() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    require_files()
    application_train = pd.read_csv(DATA_RAW_DIR / "application_train.csv")
    application_test = pd.read_csv(DATA_RAW_DIR / "application_test.csv")
    if "TARGET" not in application_train.columns:
        raise ValueError("application_train.csv is missing TARGET.")
    y_full = application_train["TARGET"].astype(int)

    bureau = pd.read_csv(DATA_RAW_DIR / "bureau.csv")
    bureau_balance = pd.read_csv(DATA_RAW_DIR / "bureau_balance.csv")
    previous_application = pd.read_csv(DATA_RAW_DIR / "previous_application.csv")
    pos_cash = pd.read_csv(DATA_RAW_DIR / "POS_CASH_balance.csv")
    installments = pd.read_csv(DATA_RAW_DIR / "installments_payments.csv")
    credit_card = pd.read_csv(DATA_RAW_DIR / "credit_card_balance.csv")

    if not {"SK_ID_CURR", "SK_ID_BUREAU"}.issubset(bureau.columns):
        raise ValueError("bureau.csv must contain SK_ID_CURR and SK_ID_BUREAU.")
    if "SK_ID_BUREAU" not in bureau_balance.columns:
        raise ValueError("bureau_balance.csv must contain SK_ID_BUREAU.")

    bureau_balance_agg = aggregate_by_key(bureau_balance, "SK_ID_BUREAU", "BB")
    bureau_with_balance = bureau.merge(bureau_balance_agg, on="SK_ID_BUREAU", how="left")
    aggregate_frames = [
        aggregate_by_key(bureau_with_balance, "SK_ID_CURR", "BUREAU"),
        aggregate_by_key(previous_application, "SK_ID_CURR", "PREV"),
        aggregate_by_key(pos_cash, "SK_ID_CURR", "POS"),
        aggregate_by_key(installments, "SK_ID_CURR", "INST"),
        aggregate_by_key(credit_card, "SK_ID_CURR", "CC"),
    ]

    train_features = application_train.drop(columns=["TARGET"]).copy()
    test_features = application_test.copy()
    train_features["__is_train"] = 1
    test_features["__is_train"] = 0
    combined = pd.concat([train_features, test_features], axis=0, ignore_index=True)
    combined = add_application_ratios(combined)

    for aggregate_frame in aggregate_frames:
        combined = combined.merge(aggregate_frame, on="SK_ID_CURR", how="left")

    id_values = combined["SK_ID_CURR"].copy()
    is_train = combined["__is_train"].copy()
    combined = combined.drop(columns=["SK_ID_CURR", "__is_train"])
    categorical_columns = combined.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_columns = [column for column in combined.columns if column not in categorical_columns]

    for column in categorical_columns:
        combined[column] = combined[column].astype("object").fillna("Missing")

    all_missing_numeric = [column for column in numeric_columns if combined[column].isna().all()]
    if all_missing_numeric:
        pd.Series(all_missing_numeric, name="feature").to_csv(TABLES_DIR / "all_missing_numeric_features.csv", index=False)
        combined = combined.drop(columns=all_missing_numeric)
        numeric_columns = [column for column in numeric_columns if column not in all_missing_numeric]

    imputer = SimpleImputer(strategy="median")
    combined[numeric_columns] = imputer.fit_transform(combined[numeric_columns])
    encoded = pd.get_dummies(combined, columns=categorical_columns, dummy_na=False, dtype=np.uint8)
    sanitized_columns, mapping = sanitize_columns(encoded.columns.tolist())
    mapping["source_table"] = mapping["original_feature"].map(source_for_feature)
    mapping.to_csv(TABLES_DIR / "feature_name_mapping.csv", index=False)
    encoded.columns = sanitized_columns
    encoded["SK_ID_CURR"] = id_values.values
    encoded["__is_train"] = is_train.values

    x_train_full = encoded[encoded["__is_train"] == 1].drop(columns=["SK_ID_CURR", "__is_train"]).reset_index(drop=True)
    x_test = encoded[encoded["__is_train"] == 0].drop(columns=["SK_ID_CURR", "__is_train"]).reset_index(drop=True)
    id_train_full = application_train["SK_ID_CURR"].reset_index(drop=True)

    if list(x_train_full.columns) != list(x_test.columns):
        raise ValueError("Train and test feature columns are not aligned.")

    x_train_full = x_train_full.astype(np.float32)
    x_test = x_test.astype(np.float32)

    if MAX_TRAIN_ROWS is not None:
        if MAX_TRAIN_ROWS < N_SPLITS * 100:
            raise ValueError("HOME_CREDIT_MAX_TRAIN_ROWS is too small for 5-fold validation.")
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=MAX_TRAIN_ROWS, random_state=RANDOM_SEED)
        sample_index, _ = next(splitter.split(x_train_full, y_full))
        sample_index = np.sort(sample_index)
        x_train = x_train_full.iloc[sample_index].reset_index(drop=True)
        y = y_full.iloc[sample_index].reset_index(drop=True)
        id_train = id_train_full.iloc[sample_index].reset_index(drop=True)
        application_train_used = application_train.iloc[sample_index].reset_index(drop=True)
    else:
        x_train = x_train_full
        y = y_full.reset_index(drop=True)
        id_train = id_train_full
        application_train_used = application_train.reset_index(drop=True)

    return x_train, x_test, y, id_train, application_train_used, mapping


def build_params(trial: optuna.Trial, positive_weight: float) -> dict[str, object]:
    return {
        "objective": "binary",
        "n_estimators": trial.suggest_int("n_estimators", 250, 900),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 16, 96),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 3, 4, 5, 6, 7, 8, 9, 10]),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 220),
        "subsample": trial.suggest_float("subsample", 0.60, 1.00),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.00),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 20.0, log=True),
        "scale_pos_weight": positive_weight,
        "random_state": RANDOM_SEED,
        "n_jobs": N_JOBS,
        "verbosity": -1,
    }


def fit_predict_fold(
    params: dict[str, object],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> tuple[LGBMClassifier, np.ndarray]:
    model = LGBMClassifier(**params)
    model.fit(x_train, y_train)
    valid_pred = model.predict_proba(x_valid)[:, 1]
    return model, valid_pred


def tune_lightgbm(x: pd.DataFrame, y: pd.Series) -> tuple[optuna.Study, dict[str, object]]:
    negative_count = int((y == 0).sum())
    positive_count = int((y == 1).sum())
    if positive_count == 0:
        raise ValueError("The training target contains no positive class observations.")
    positive_weight = negative_count / positive_count
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

    def objective(trial: optuna.Trial) -> float:
        params = build_params(trial, positive_weight)
        fold_scores = []
        for fold, (train_index, valid_index) in enumerate(cv.split(x, y), start=1):
            x_train = x.iloc[train_index]
            x_valid = x.iloc[valid_index]
            y_train = y.iloc[train_index]
            y_valid = y.iloc[valid_index]
            _, valid_pred = fit_predict_fold(params, x_train, y_train, x_valid, y_valid)
            auc = roc_auc_score(y_valid, valid_pred)
            fold_scores.append(float(auc))
            trial.report(float(np.mean(fold_scores)), step=fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=2),
    )
    study.enqueue_trial(
        {
            "n_estimators": 500,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "max_depth": -1,
            "min_child_samples": 20,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 1e-8,
            "reg_lambda": 1e-8,
        }
    )
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    trials = study.trials_dataframe()
    trials.to_csv(TABLES_DIR / "optuna_trials.csv", index=False)
    best_params = build_params(study.best_trial, positive_weight)
    pd.DataFrame([best_params | {"best_cv_auc": study.best_value}]).to_csv(
        TABLES_DIR / "optuna_best_params.csv",
        index=False,
    )
    return study, best_params


def run_final_cv(
    x: pd.DataFrame,
    x_test: pd.DataFrame,
    y: pd.Series,
    id_train: pd.Series,
    best_params: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    oof_predictions = np.zeros(len(x), dtype=float)
    test_predictions = np.zeros(len(x_test), dtype=float)
    fold_rows = []
    importance_accumulator = np.zeros(x.shape[1], dtype=float)

    for fold, (train_index, valid_index) in enumerate(cv.split(x, y), start=1):
        params = best_params.copy()
        params["random_state"] = RANDOM_SEED + fold
        x_train = x.iloc[train_index]
        x_valid = x.iloc[valid_index]
        y_train = y.iloc[train_index]
        y_valid = y.iloc[valid_index]
        model, valid_pred = fit_predict_fold(params, x_train, y_train, x_valid, y_valid)
        test_pred = model.predict_proba(x_test)[:, 1]
        oof_predictions[valid_index] = valid_pred
        test_predictions += test_pred / N_SPLITS
        importance_accumulator += model.feature_importances_
        predicted_class = (valid_pred >= 0.5).astype(int)
        fold_rows.append(
            {
                "fold": fold,
                "roc_auc": float(roc_auc_score(y_valid, valid_pred)),
                "average_precision": float(average_precision_score(y_valid, valid_pred)),
                "positive_rate": float(y_valid.mean()),
                "predicted_positive_rate_at_0_50": float(predicted_class.mean()),
                "best_iteration": int(model.best_iteration_ or params["n_estimators"]),
            }
        )

    cv_results = pd.DataFrame(fold_rows)
    cv_results.to_csv(TABLES_DIR / "lightgbm_5fold_cv_results.csv", index=False)
    oof = pd.DataFrame({"SK_ID_CURR": id_train, "TARGET": y, "oof_prediction": oof_predictions})
    oof.to_csv(TABLES_DIR / "lightgbm_oof_predictions.csv", index=False)
    feature_importance = (
        pd.DataFrame({"feature": x.columns, "importance": importance_accumulator / N_SPLITS})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    feature_importance["importance_rank"] = np.arange(1, len(feature_importance) + 1)
    feature_importance.to_csv(TABLES_DIR / "feature_importance.csv", index=False)
    return cv_results, oof, feature_importance, test_predictions


def write_feature_source_audit(mapping: pd.DataFrame, feature_importance: pd.DataFrame) -> pd.DataFrame:
    feature_source = mapping.set_index("sanitized_feature")["source_table"].to_dict()
    audited = feature_importance.copy()
    audited["source_table"] = audited["feature"].map(feature_source).fillna("unknown")
    audited.to_csv(TABLES_DIR / "feature_importance_with_source.csv", index=False)
    rows = []
    for source in sorted(audited["source_table"].unique()):
        one = audited[audited["source_table"] == source].copy()
        nonzero = one[one["importance"] > 0]
        rows.append(
            {
                "source_table": source,
                "feature_count": int(len(one)),
                "nonzero_importance_feature_count": int(len(nonzero)),
                "max_importance": float(one["importance"].max()) if not one.empty else np.nan,
                "best_importance_rank": int(one["importance_rank"].min()) if not one.empty else np.nan,
                "top_feature": one.sort_values("importance", ascending=False)["feature"].iloc[0] if not one.empty else "",
            }
        )
    audit = pd.DataFrame(rows).sort_values("best_importance_rank")
    audit.to_csv(TABLES_DIR / "feature_source_audit.csv", index=False)

    required_sources = {"previous_application", "credit_card_balance"}
    missing_sources = required_sources.difference(set(audit["source_table"]))
    if missing_sources:
        raise ValueError(f"Required aggregate feature sources are missing: {sorted(missing_sources)}")
    zero_sources = audit[
        audit["source_table"].isin(required_sources) & (audit["feature_count"] <= 0)
    ]["source_table"].tolist()
    if zero_sources:
        raise ValueError(f"Required aggregate feature sources have zero features: {zero_sources}")
    return audit


def choose_error_threshold(y: pd.Series, scores: np.ndarray) -> tuple[float, pd.DataFrame]:
    fpr, tpr, thresholds = roc_curve(y, scores)
    finite_mask = np.isfinite(thresholds)
    if not finite_mask.any():
        raise ValueError("ROC thresholds are all non-finite.")
    fpr = fpr[finite_mask]
    tpr = tpr[finite_mask]
    thresholds = thresholds[finite_mask]
    youden = tpr - fpr
    best_idx = int(np.argmax(youden))
    threshold = float(thresholds[best_idx])
    threshold_table = pd.DataFrame(
        {
            "threshold": thresholds,
            "tpr": tpr,
            "fpr": fpr,
            "youden_j": youden,
        }
    ).sort_values("youden_j", ascending=False)
    threshold_table.to_csv(TABLES_DIR / "threshold_candidates.csv", index=False)
    return threshold, threshold_table


def add_segment_columns(application_train: pd.DataFrame) -> pd.DataFrame:
    segments = application_train.copy()
    if "DAYS_BIRTH" in segments.columns:
        age_years = -segments["DAYS_BIRTH"] / 365.25
        segments["AGE_BAND"] = pd.cut(
            age_years,
            bins=[0, 30, 40, 50, 60, 120],
            labels=["under_30", "30_39", "40_49", "50_59", "60_plus"],
            include_lowest=True,
        ).astype("object").fillna("Missing")
    if "AMT_INCOME_TOTAL" in segments.columns:
        segments["INCOME_QUINTILE"] = pd.qcut(
            segments["AMT_INCOME_TOTAL"].rank(method="first"),
            5,
            labels=["Q1_lowest", "Q2", "Q3", "Q4", "Q5_highest"],
        ).astype("object")
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(segments.columns):
        ratio = segments["AMT_CREDIT"] / segments["AMT_INCOME_TOTAL"].replace(0, np.nan)
        segments["CREDIT_INCOME_QUINTILE"] = pd.qcut(
            ratio.rank(method="first"),
            5,
            labels=["Q1_lowest", "Q2", "Q3", "Q4", "Q5_highest"],
        ).astype("object").fillna("Missing")
    for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
        if col in segments.columns:
            segments[f"{col}_MISSING"] = np.where(segments[col].isna(), "missing", "observed")
    return segments


def run_error_analysis(application_train: pd.DataFrame, y: pd.Series, scores: np.ndarray) -> tuple[pd.DataFrame, float]:
    threshold, _ = choose_error_threshold(y, scores)
    predicted = (scores >= threshold).astype(int)
    analysis = add_segment_columns(application_train)
    analysis["TARGET"] = y.to_numpy()
    analysis["oof_prediction"] = scores
    analysis["predicted_class"] = predicted
    analysis["misclassified"] = analysis["TARGET"] != analysis["predicted_class"]
    analysis["false_negative"] = (analysis["TARGET"] == 1) & (analysis["predicted_class"] == 0)
    analysis["false_positive"] = (analysis["TARGET"] == 0) & (analysis["predicted_class"] == 1)

    segment_columns = [
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_CONTRACT_TYPE",
        "CODE_GENDER",
        "AGE_BAND",
        "INCOME_QUINTILE",
        "CREDIT_INCOME_QUINTILE",
        "EXT_SOURCE_1_MISSING",
        "EXT_SOURCE_2_MISSING",
        "EXT_SOURCE_3_MISSING",
    ]
    segment_columns = [col for col in segment_columns if col in analysis.columns]
    rows = []
    for segment_column in segment_columns:
        grouped = analysis.groupby(segment_column, dropna=False)
        for segment_value, group in grouped:
            if len(group) < MIN_SEGMENT_COUNT:
                continue
            actual_positive = int((group["TARGET"] == 1).sum())
            actual_negative = int((group["TARGET"] == 0).sum())
            rows.append(
                {
                    "segment_variable": segment_column,
                    "segment_value": str(segment_value),
                    "count": int(len(group)),
                    "error_count": int(group["misclassified"].sum()),
                    "error_rate": float(group["misclassified"].mean()),
                    "share_of_all_errors": float(group["misclassified"].sum() / analysis["misclassified"].sum()),
                    "actual_default_rate": float(group["TARGET"].mean()),
                    "predicted_default_rate": float(group["predicted_class"].mean()),
                    "false_negative_count": int(group["false_negative"].sum()),
                    "false_negative_rate_within_actual_defaults": float(group["false_negative"].sum() / actual_positive)
                    if actual_positive > 0
                    else np.nan,
                    "false_positive_count": int(group["false_positive"].sum()),
                    "false_positive_rate_within_actual_nondefaults": float(group["false_positive"].sum() / actual_negative)
                    if actual_negative > 0
                    else np.nan,
                }
            )

    if not rows:
        raise ValueError("No segment groups met the minimum count threshold for error analysis.")
    error_table = pd.DataFrame(rows).sort_values(["error_count", "error_rate"], ascending=False)
    error_table.to_csv(TABLES_DIR / "misclassification_by_customer_segment.csv", index=False)
    analysis[["SK_ID_CURR", "TARGET", "oof_prediction", "predicted_class", "misclassified", "false_negative", "false_positive"]].to_csv(
        TABLES_DIR / "customer_level_error_flags.csv",
        index=False,
    )
    return error_table, threshold


def plot_diagnostics(
    y: pd.Series,
    scores: np.ndarray,
    threshold: float,
    feature_importance: pd.DataFrame,
    error_table: pd.DataFrame,
) -> None:
    predicted = (scores >= threshold).astype(int)
    cm = confusion_matrix(y, predicted)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix at Threshold {threshold:.4f}")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC AUC = {roc_auc_score(y, scores):.4f}")
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray")
    ax.set_title("Optuna LightGBM ROC Curve")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"AP = {average_precision_score(y, scores):.4f}")
    ax.set_title("Optuna LightGBM Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pr_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 8))
    sns.barplot(data=feature_importance.head(30), x="importance", y="feature", ax=ax)
    ax.set_title("Top Feature Importances")
    ax.set_xlabel("Mean fold importance")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)

    top_errors = error_table.head(15).copy()
    top_errors["segment"] = top_errors["segment_variable"] + "=" + top_errors["segment_value"]
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=top_errors, x="error_count", y="segment", ax=ax)
    ax.set_title("Customer Segments with Most Misclassifications")
    ax.set_xlabel("Misclassified customers")
    ax.set_ylabel("Segment")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "misclassification_segments.png", dpi=160)
    plt.close(fig)


def write_summary(
    cv_results: pd.DataFrame,
    oof: pd.DataFrame,
    feature_audit: pd.DataFrame,
    error_table: pd.DataFrame,
    threshold: float,
    best_value: float,
) -> None:
    y = oof["TARGET"].astype(int)
    scores = oof["oof_prediction"].astype(float)
    summary = pd.DataFrame(
        [
            {
                "n_splits": N_SPLITS,
                "optuna_trials": N_TRIALS,
                "max_train_rows_used": MAX_TRAIN_ROWS if MAX_TRAIN_ROWS is not None else "",
                "best_optuna_cv_auc": float(best_value),
                "final_oof_roc_auc": float(roc_auc_score(y, scores)),
                "final_oof_average_precision": float(average_precision_score(y, scores)),
                "threshold_for_error_analysis": threshold,
                "fold_auc_mean": float(cv_results["roc_auc"].mean()),
                "fold_auc_std": float(cv_results["roc_auc"].std(ddof=1)),
            }
        ]
    )
    summary.to_csv(TABLES_DIR / "tuned_lightgbm_summary.csv", index=False)
    prev_row = feature_audit[feature_audit["source_table"] == "previous_application"].iloc[0]
    cc_row = feature_audit[feature_audit["source_table"] == "credit_card_balance"].iloc[0]
    top_error = error_table.iloc[0]
    (OUTPUT_DIR / "tuned_lightgbm_summary.md").write_text(
        "\n".join(
            [
                "# Optuna 5-Fold LightGBM Summary",
                "",
                f"Optuna trials: {N_TRIALS}.",
                f"CV folds: {N_SPLITS}.",
                f"Final OOF ROC AUC: {roc_auc_score(y, scores):.6f}.",
                f"Error-analysis threshold: {threshold:.6f}.",
                "",
                "Secondary-table aggregation audit:",
                f"- previous_application feature count: {int(prev_row['feature_count'])}; best rank: {int(prev_row['best_importance_rank'])}; top feature: {prev_row['top_feature']}.",
                f"- credit_card_balance feature count: {int(cc_row['feature_count'])}; best rank: {int(cc_row['best_importance_rank'])}; top feature: {cc_row['top_feature']}.",
                "",
                "Most frequent misclassification segment:",
                f"- {top_error['segment_variable']} = {top_error['segment_value']}; error_count = {int(top_error['error_count'])}; error_rate = {top_error['error_rate']:.6f}.",
                "",
                "If max_train_rows_used is non-empty in the CSV summary, this was a sampled validation run and should not be reported as full-data training.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    for path in [OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, SUBMISSIONS_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    x, x_test, y, id_train, application_train_used, mapping = build_feature_matrix()
    print(f"feature shape: train={x.shape}, test={x_test.shape}")
    print(f"Target positive rate: {y.mean():.6f}")

    study, best_params = tune_lightgbm(x, y)
    cv_results, oof, feature_importance, test_predictions = run_final_cv(x, x_test, y, id_train, best_params)
    feature_audit = write_feature_source_audit(mapping, feature_importance)
    error_table, threshold = run_error_analysis(application_train_used, y, oof["oof_prediction"].to_numpy())

    submission_ids = pd.read_csv(DATA_RAW_DIR / "application_test.csv", usecols=["SK_ID_CURR"])
    submission = pd.DataFrame({"SK_ID_CURR": submission_ids["SK_ID_CURR"], "TARGET": test_predictions})
    if submission["TARGET"].isna().any():
        raise ValueError("submission contains missing TARGET scores.")
    if not ((submission["TARGET"] >= 0) & (submission["TARGET"] <= 1)).all():
        raise ValueError("submission TARGET scores are outside [0, 1].")
    submission.to_csv(SUBMISSIONS_DIR / "submission_optuna_lightgbm.csv", index=False)

    plot_diagnostics(y, oof["oof_prediction"].to_numpy(), threshold, feature_importance, error_table)
    write_summary(cv_results, oof, feature_audit, error_table, threshold, study.best_value)
    print("Optuna 5-fold LightGBM workflow completed.")


if __name__ == "__main__":
    main()
