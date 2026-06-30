"""Out-of-sample test for the constructed cross-sectional momentum factor.

Checks whether the factor's performance holds up out of sample. It splits the
constructed long-short momentum factor's daily return series into a first-half
(in-sample) and second-half (out-of-sample) window and reports annualised return,
volatility, Sharpe ratio, and maximum drawdown for each.

Input (produced by ``cross_sectional_momentum_carhart.py``):
  - outputs/momentum_factor/tables/cross_sectional_momentum_factor_returns.csv

Output:
  - outputs/momentum_factor/tables/momentum_factor_oos_split.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_DIR / "outputs" / "momentum_factor" / "tables"
RETURNS_PATH = TABLES_DIR / "cross_sectional_momentum_factor_returns.csv"


def _stats(seg: pd.DataFrame) -> dict:
    r = seg["cross_sectional_momentum_return"]
    equity = (1 + r).cumprod()
    mdd = (equity / equity.cummax() - 1).min()
    ann_ret = (1 + r.mean()) ** 252 - 1
    ann_vol = r.std() * np.sqrt(252)
    return {
        "start": seg["Date"].iloc[0].date(),
        "end": seg["Date"].iloc[-1].date(),
        "days": len(seg),
        "annualized_return": ann_ret,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": ann_ret / ann_vol if ann_vol > 0 else np.nan,
        "max_drawdown": mdd,
        "final_equity": equity.iloc[-1],
    }


def main() -> None:
    df = (pd.read_csv(RETURNS_PATH, parse_dates=["Date"])
          .sort_values("Date").reset_index(drop=True))
    split = len(df) // 2
    rows = [
        {"segment": "in_sample (first half)", **_stats(df.iloc[:split])},
        {"segment": "out_of_sample (second half)", **_stats(df.iloc[split:])},
        {"segment": "full_sample", **_stats(df)},
    ]
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "momentum_factor_oos_split.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
