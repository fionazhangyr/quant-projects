"""Correlation vs cointegration analysis.

Checks whether highly correlated S&P 500 stocks tend to be cointegrated. It lines
up each tested pair's daily-return correlation against its Engle-Granger
cointegration p-value, and the answer is no: high correlation does not imply
cointegration.

Inputs (produced by ``full_sp500_parameter_portfolio.py``):
  - outputs/full_universe/tables/cointegration_table.csv.gz
  - outputs/full_universe/tables/full_universe_clean_adjusted_close_prices.csv
    (the cleaned wide price panel; regenerate it by running the full-universe
    script, which downloads and cleans the prices and writes this file)

Outputs:
  - outputs/tables/correlation_vs_cointegration.csv   (pass-rate by correlation bucket)
  - outputs/figures/correlation_vs_cointegration.png  (scatter + bucket bar chart)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
FULL = PROJECT_DIR / "outputs" / "full_universe" / "tables"
PRICE_PATH = FULL / "full_universe_clean_adjusted_close_prices.csv"
COINT_PATH = FULL / "cointegration_table.csv.gz"
TABLES_DIR = PROJECT_DIR / "outputs" / "tables"
FIGURES_DIR = PROJECT_DIR / "outputs" / "figures"


def main() -> None:
    if not PRICE_PATH.exists():
        raise FileNotFoundError(
            f"Missing {PRICE_PATH}. Run full_sp500_parameter_portfolio.py first to "
            "regenerate the cleaned price panel."
        )
    prices = pd.read_csv(PRICE_PATH, index_col=0, parse_dates=True)
    coint = pd.read_csv(COINT_PATH)  # pandas reads the .gz transparently

    # Daily log returns and the full pairwise return-correlation matrix.
    log_ret = np.log(prices).diff().dropna(how="all")
    corr = log_ret.corr()

    idx = {t: i for i, t in enumerate(corr.columns)}
    cm = corr.to_numpy()
    t1 = coint["ticker_1"].map(idx)
    t2 = coint["ticker_2"].map(idx)
    ok = t1.notna() & t2.notna()
    coint = coint.loc[ok].copy()
    coint["return_correlation"] = cm[t1[ok].astype(int).to_numpy(),
                                     t2[ok].astype(int).to_numpy()]
    coint["abs_correlation"] = coint["return_correlation"].abs()

    # Headline statistic: relationship between absolute correlation and cointegration.
    spearman = coint["abs_correlation"].corr(coint["coint_pvalue"], method="spearman")

    coint["correlation_bucket"] = pd.cut(
        coint["return_correlation"],
        bins=[-1.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        include_lowest=True,
    )
    summary = (
        coint.groupby("correlation_bucket", observed=True)
        .agg(
            pairs=("coint_pvalue", "size"),
            mean_return_correlation=("return_correlation", "mean"),
            mean_coint_pvalue=("coint_pvalue", "mean"),
            pct_passing_raw_5pct=("passes_raw_5pct", "mean"),
            pct_passing_bh_10pct=("passes_bh_10pct", "mean"),
        )
        .reset_index()
    )
    summary["pct_passing_raw_5pct"] = (summary["pct_passing_raw_5pct"] * 100).round(2)
    summary["pct_passing_bh_10pct"] = (summary["pct_passing_bh_10pct"] * 100).round(2)
    summary["correlation_bucket"] = summary["correlation_bucket"].astype(str)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES_DIR / "correlation_vs_cointegration.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sample = coint.sample(n=min(8000, len(coint)), random_state=42)
    axes[0].scatter(sample["return_correlation"], sample["coint_pvalue"],
                    s=6, alpha=0.25, color="#3b6fb6")
    axes[0].axhline(0.05, color="red", ls="--", lw=1, label="5% significance")
    axes[0].set_xlabel("Return correlation")
    axes[0].set_ylabel("Cointegration p-value (Engle-Granger)")
    axes[0].set_title("Correlation vs cointegration p-value\n(sampled S&P 500 pairs)")
    axes[0].legend(loc="upper right")
    axes[1].bar(summary["correlation_bucket"], summary["pct_passing_raw_5pct"],
                color="#3b6fb6")
    axes[1].set_xlabel("Return-correlation bucket")
    axes[1].set_ylabel("% of pairs passing raw 5% cointegration")
    axes[1].set_title("Cointegration pass-rate by correlation bucket")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "correlation_vs_cointegration.png", dpi=160)
    plt.close(fig)

    print(f"Tested pairs with correlation: {len(coint):,}")
    print(f"Spearman(abs correlation, coint p-value): {spearman:.4f}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
