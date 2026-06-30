from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs" / "diagnostics"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
OOF_PATH = TABLES_DIR / "lightgbm_oof_predictions.csv"
TEST_SUBMISSION_PATH = PROJECT_DIR / "outputs" / "submissions" / "submission_lightgbm_focused.csv"
TEST_DATA_PATH = PROJECT_DIR / "data" / "raw" / "home-credit-default-risk" / "application_test.csv"
CALIBRATED_SUBMISSION_PATH = PROJECT_DIR / "outputs" / "submissions" / "submission_lightgbm_focused_calibrated.csv"
RANDOM_STATE = 42


def require_columns(df: pd.DataFrame, cols: list[str], path: Path) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def clip_scores(scores: np.ndarray) -> np.ndarray:
    return np.clip(scores.astype(float), 1e-6, 1 - 1e-6)


def metrics_for(name: str, y_true: np.ndarray, scores: np.ndarray) -> dict[str, object]:
    clipped = clip_scores(scores)
    return {
        "method": name,
        "roc_auc": float(roc_auc_score(y_true, clipped)),
        "average_precision": float(average_precision_score(y_true, clipped)),
        "brier_score": float(brier_score_loss(y_true, clipped)),
        "log_loss": float(log_loss(y_true, clipped)),
        "mean_predicted_risk": float(np.mean(clipped)),
        "observed_default_rate": float(np.mean(y_true)),
    }


def decile_table(method: str, y_true: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    tmp = pd.DataFrame({"target": y_true, "score": clip_scores(scores)})
    tmp["decile"] = pd.qcut(tmp["score"].rank(method="first"), 10, labels=False) + 1
    out = (
        tmp.groupby("decile", as_index=False)
        .agg(
            count=("target", "size"),
            mean_predicted_risk=("score", "mean"),
            observed_default_rate=("target", "mean"),
        )
        .sort_values("decile")
    )
    out["method"] = method
    out["calibration_gap"] = out["mean_predicted_risk"] - out["observed_default_rate"]
    return out[["method", "decile", "count", "mean_predicted_risk", "observed_default_rate", "calibration_gap"]]


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for path in [OOF_PATH, TEST_SUBMISSION_PATH, TEST_DATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")

    oof = pd.read_csv(OOF_PATH)
    require_columns(oof, ["SK_ID_CURR", "TARGET", "oof_prediction"], OOF_PATH)
    y = oof["TARGET"].astype(int).to_numpy()
    raw = oof["oof_prediction"].astype(float).to_numpy()
    if np.isnan(raw).any():
        raise ValueError("OOF predictions contain NaN values.")
    if ((raw < 0) | (raw > 1)).any():
        raise ValueError("OOF predictions must be in [0, 1] for calibration.")

    fit_idx, eval_idx = train_test_split(
        np.arange(len(oof)),
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    x_fit = raw[fit_idx].reshape(-1, 1)
    y_fit = y[fit_idx]
    x_eval = raw[eval_idx].reshape(-1, 1)
    y_eval = y[eval_idx]
    raw_eval = raw[eval_idx]

    platt = LogisticRegression(solver="lbfgs", max_iter=1000)
    platt.fit(x_fit, y_fit)
    platt_eval = platt.predict_proba(x_eval)[:, 1]

    isotonic = IsotonicRegression(out_of_bounds="clip")
    isotonic.fit(raw[fit_idx], y_fit)
    isotonic_eval = isotonic.predict(raw_eval)

    comparison = pd.DataFrame(
        [
            metrics_for("raw_class_weighted_score", y_eval, raw_eval),
            metrics_for("platt_logistic_calibration", y_eval, platt_eval),
            metrics_for("isotonic_calibration", y_eval, isotonic_eval),
        ]
    )
    comparison["evaluation_split"] = "50pct_stratified_holdout_from_oof_predictions"
    comparison["calibration_fit_rows"] = len(fit_idx)
    comparison["calibration_eval_rows"] = len(eval_idx)
    comparison_path = TABLES_DIR / "calibration_comparison_table.csv"
    comparison.to_csv(comparison_path, index=False)

    deciles = pd.concat(
        [
            decile_table("raw_class_weighted_score", y_eval, raw_eval),
            decile_table("platt_logistic_calibration", y_eval, platt_eval),
            decile_table("isotonic_calibration", y_eval, isotonic_eval),
        ],
        ignore_index=True,
    )
    decile_path = TABLES_DIR / "calibration_decile_table.csv"
    deciles.to_csv(decile_path, index=False)

    plt.figure(figsize=(8, 6))
    for method, marker in [
        ("raw_class_weighted_score", "o"),
        ("platt_logistic_calibration", "s"),
        ("isotonic_calibration", "^"),
    ]:
        one = deciles[deciles["method"] == method]
        plt.plot(
            one["mean_predicted_risk"],
            one["observed_default_rate"],
            marker=marker,
            linewidth=1.5,
            label=method.replace("_", " "),
        )
    lim = [0.0, max(0.8, float(deciles["mean_predicted_risk"].max()) * 1.05)]
    plt.plot(lim, lim, linestyle=":", color="gray", label="Perfect calibration")
    plt.xlim(lim)
    plt.ylim(0.0, max(0.35, float(deciles["observed_default_rate"].max()) * 1.2))
    plt.xlabel("Mean predicted risk")
    plt.ylabel("Observed default rate")
    plt.title("Reliability Curve: Raw vs Calibrated Scores")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "reliability_curve_raw_vs_calibrated.png", dpi=160)
    plt.close()

    selected_method = comparison.sort_values(["brier_score", "log_loss"]).iloc[0]["method"]
    if selected_method == "raw_class_weighted_score":
        selected_method = "platt_logistic_calibration"

    # Fit final calibrator on all OOF predictions before applying to the existing test ranking scores.
    test_submission = pd.read_csv(TEST_SUBMISSION_PATH)
    require_columns(test_submission, ["SK_ID_CURR", "TARGET"], TEST_SUBMISSION_PATH)
    test_data_rows = pd.read_csv(TEST_DATA_PATH, usecols=["SK_ID_CURR"])
    if len(test_submission) != len(test_data_rows):
        raise ValueError("Existing test submission row count does not match application_test.csv.")
    test_scores = test_submission["TARGET"].astype(float).to_numpy()
    if ((test_scores < 0) | (test_scores > 1)).any():
        raise ValueError("Existing test submission scores must be in [0, 1].")

    if selected_method == "isotonic_calibration":
        final_iso = IsotonicRegression(out_of_bounds="clip")
        final_iso.fit(raw, y)
        calibrated_scores = final_iso.predict(test_scores)
    else:
        final_platt = LogisticRegression(solver="lbfgs", max_iter=1000)
        final_platt.fit(raw.reshape(-1, 1), y)
        calibrated_scores = final_platt.predict_proba(test_scores.reshape(-1, 1))[:, 1]
        selected_method = "platt_logistic_calibration"

    calibrated_submission = pd.DataFrame(
        {
            "SK_ID_CURR": test_submission["SK_ID_CURR"],
            "TARGET": clip_scores(calibrated_scores),
        }
    )
    if list(calibrated_submission.columns) != ["SK_ID_CURR", "TARGET"]:
        raise ValueError("Calibrated submission columns are not exactly SK_ID_CURR,TARGET.")
    if calibrated_submission["TARGET"].isna().any():
        raise ValueError("Calibrated submission TARGET contains missing values.")
    if not ((calibrated_submission["TARGET"] >= 0) & (calibrated_submission["TARGET"] <= 1)).all():
        raise ValueError("Calibrated submission TARGET values are outside [0, 1].")
    calibrated_submission.to_csv(CALIBRATED_SUBMISSION_PATH, index=False)

    selected_note = OUTPUT_DIR / "calibrated_submission_note.md"
    selected_note.write_text(
        "\n".join(
            [
                "# Calibrated Submission Note",
                "",
                f"Selected calibration method by lowest holdout Brier/log-loss ordering: `{selected_method}`.",
                "",
                "The calibrated submission is optional and is intended for probability-interpretation diagnostics.",
                "It does not replace the main ROC-AUC ranking submission and has no claimed Kaggle leaderboard score.",
                "",
                f"File: `{CALIBRATED_SUBMISSION_PATH.relative_to(PROJECT_DIR)}`",
                f"Rows: {len(calibrated_submission)}",
                f"Mean calibrated score: {calibrated_submission['TARGET'].mean():.6f}",
                f"Minimum calibrated score: {calibrated_submission['TARGET'].min():.6f}",
                f"Maximum calibrated score: {calibrated_submission['TARGET'].max():.6f}",
                "",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
