from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs" / "diagnostics"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
EXCESS_RETURNS_PATH = PROJECT_DIR / "data" / "processed" / "daily_excess_returns.csv"
FF3_PATH = PROJECT_DIR / "data" / "raw" / "kenneth_french_ff3_daily.csv"
FF5_PATH = PROJECT_DIR / "data" / "raw" / "kenneth_french_ff5_daily.csv"
HAC_MAXLAGS = 5


def bh_adjust(pvalues: pd.Series) -> pd.Series:
    values = pd.to_numeric(pvalues, errors="coerce").to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError("Cannot BH-adjust p-values containing NaN.")
    n = len(values)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.empty(n, dtype=float)
    running_min = 1.0
    for idx in range(n - 1, -1, -1):
        rank = idx + 1
        candidate = ranked[idx] * n / rank
        running_min = min(running_min, candidate)
        adjusted[order[idx]] = min(running_min, 1.0)
    return pd.Series(adjusted, index=pvalues.index)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for path in [EXCESS_RETURNS_PATH, FF3_PATH, FF5_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")
    excess = pd.read_csv(EXCESS_RETURNS_PATH)
    ff3 = pd.read_csv(FF3_PATH)
    ff5 = pd.read_csv(FF5_PATH)
    for name, df in [("daily_excess_returns", excess), ("ff3", ff3), ("ff5", ff5)]:
        if "Date" not in df.columns:
            raise ValueError(f"{name} is missing Date column.")
        df["Date"] = pd.to_datetime(df["Date"])
    return excess, ff3, ff5


def fit_model(data: pd.DataFrame, asset: str, factors: list[str], model_name: str) -> dict[str, object]:
    needed = [asset] + factors
    model_data = data[needed].dropna()
    if len(model_data) < 100:
        raise ValueError(f"Too few observations for {asset} {model_name}: {len(model_data)}")
    y = model_data[asset]
    x = sm.add_constant(model_data[factors])
    ols = sm.OLS(y, x).fit()
    hac = ols.get_robustcov_results(cov_type="HAC", maxlags=HAC_MAXLAGS)
    param_names = list(ols.params.index)
    alpha_idx = param_names.index("const")
    return {
        "asset": asset,
        "model": model_name,
        "observations": int(len(model_data)),
        "hac_maxlags": HAC_MAXLAGS,
        "alpha": float(ols.params["const"]),
        "ols_alpha_se": float(ols.bse["const"]),
        "ols_alpha_tstat": float(ols.tvalues["const"]),
        "ols_alpha_pvalue": float(ols.pvalues["const"]),
        "hac_alpha_se": float(hac.bse[alpha_idx]),
        "hac_alpha_tstat": float(hac.tvalues[alpha_idx]),
        "hac_alpha_pvalue": float(hac.pvalues[alpha_idx]),
        "raw_alpha_pvalue": float(hac.pvalues[alpha_idx]),
        "r_squared": float(ols.rsquared),
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    excess, ff3, ff5 = load_inputs()
    assets = [c for c in excess.columns if c != "Date"]
    ff3_data = excess.merge(ff3[["Date", "Mkt-RF", "SMB", "HML"]], on="Date", how="inner")
    ff5_data = excess.merge(ff5[["Date", "Mkt-RF", "SMB", "HML", "RMW", "CMA"]], on="Date", how="inner")

    rows: list[dict[str, object]] = []
    for asset in assets:
        rows.append(fit_model(ff3_data, asset, ["Mkt-RF"], "CAPM"))
        rows.append(fit_model(ff3_data, asset, ["Mkt-RF", "SMB", "HML"], "FF3"))
        rows.append(fit_model(ff5_data, asset, ["Mkt-RF", "SMB", "HML", "RMW", "CMA"], "FF5"))

    table = pd.DataFrame(rows)
    table["alpha_qvalue_bh"] = bh_adjust(table["raw_alpha_pvalue"])
    table["alpha_significant_raw_5pct"] = table["raw_alpha_pvalue"] < 0.05
    table["alpha_significant_bh_10pct"] = table["alpha_qvalue_bh"] < 0.10
    table = table.sort_values(["raw_alpha_pvalue", "asset", "model"]).reset_index(drop=True)
    table_path = TABLES_DIR / "hac_alpha_inference_table.csv"
    table.to_csv(table_path, index=False)

    summary = pd.DataFrame(
        [
            {
                "hac_maxlags": HAC_MAXLAGS,
                "models": "CAPM,FF3,FF5",
                "asset_count": len(assets),
                "test_count": len(table),
                "raw_5pct_alpha_count_hac": int(table["alpha_significant_raw_5pct"].sum()),
                "bh_10pct_alpha_count_hac": int(table["alpha_significant_bh_10pct"].sum()),
                "min_hac_alpha_pvalue": float(table["raw_alpha_pvalue"].min()),
                "min_hac_alpha_qvalue_bh": float(table["alpha_qvalue_bh"].min()),
                "lag_choice_note": "Daily returns use HAC maxlags=5 as a simple one-trading-week Newey-West lag choice.",
            }
        ]
    )
    summary_path = TABLES_DIR / "hac_alpha_inference_summary.csv"
    summary.to_csv(summary_path, index=False)

    plt.figure(figsize=(8, 6))
    plt.scatter(table["ols_alpha_pvalue"], table["hac_alpha_pvalue"], alpha=0.75)
    plt.axhline(0.05, color="tab:red", linestyle="--", linewidth=1, label="5% raw threshold")
    plt.axvline(0.05, color="tab:red", linestyle="--", linewidth=1)
    plt.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1, label="Equal p-values")
    plt.xlabel("Conventional OLS alpha p-value")
    plt.ylabel("HAC/Newey-West alpha p-value")
    plt.title("HAC vs OLS Alpha P-values")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "hac_vs_ols_alpha_pvalues.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    main()
