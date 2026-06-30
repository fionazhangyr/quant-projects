from __future__ import annotations

import os
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
import yfinance as yf
from pandas_datareader import data as pdr


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "momentum_factor"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
LOCAL_UNIVERSE_FILE = DATA_RAW_DIR / "sp500_tickers.csv"
UNIVERSE_FILE_ENV = os.getenv("FF_UNIVERSE_FILE")
PRICE_FILE_ENV = os.getenv("FF_PRICE_FILE")
FF3_FILE_ENV = os.getenv("FF_FF3_FILE")
FF5_FILE_ENV = os.getenv("FF_FF5_FILE")
UMD_FILE_ENV = os.getenv("FF_UMD_FILE")

START_DATE = os.getenv("FF_START_DATE", "2015-01-01")
END_DATE = os.getenv("FF_END_DATE", "2024-12-31")
MAX_TICKERS_ENV = os.getenv("FF_MAX_TICKERS")
MAX_TICKERS = int(MAX_TICKERS_ENV) if MAX_TICKERS_ENV not in [None, ""] else None
MIN_ASSETS = int(os.getenv("FF_MIN_ASSETS", "50"))
MISSINGNESS_THRESHOLD = float(os.getenv("FF_MISSINGNESS_THRESHOLD", "0.10"))
MAX_FORWARD_FILL_DAYS = int(os.getenv("FF_MAX_FORWARD_FILL_DAYS", "5"))
TRADING_DAYS_PER_YEAR = 252
MOMENTUM_LOOKBACK_DAYS = int(os.getenv("FF_MOMENTUM_LOOKBACK_DAYS", "252"))
MOMENTUM_SKIP_DAYS = int(os.getenv("FF_MOMENTUM_SKIP_DAYS", "21"))
DECILE_FRACTION = float(os.getenv("FF_DECILE_FRACTION", "0.10"))
TRANSACTION_COST_BPS = float(os.getenv("FF_TRANSACTION_COST_BPS", "5.0"))
REBALANCE_FREQUENCY = os.getenv("FF_REBALANCE_FREQUENCY", "M")
BENCHMARK_TICKER = os.getenv("FF_BENCHMARK_TICKER", "SPY")


def normalise_yahoo_ticker(symbol: object) -> str:
    return str(symbol).strip().replace(".", "-")


def configure_yfinance_cache() -> None:
    cache_dir = OUTPUT_DIR / "yfinance_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(yf, "set_tz_cache_location"):
        yf.set_tz_cache_location(str(cache_dir))


def load_sp500_universe() -> tuple[list[str], str]:
    explicit_universe_file = Path(UNIVERSE_FILE_ENV) if UNIVERSE_FILE_ENV not in [None, ""] else None
    if explicit_universe_file is not None:
        if not explicit_universe_file.exists():
            raise FileNotFoundError(f"Explicit universe file does not exist: {explicit_universe_file}")
        universe = pd.read_csv(explicit_universe_file)
        source = f"explicit local file: {explicit_universe_file}"
    elif LOCAL_UNIVERSE_FILE.exists():
        universe = pd.read_csv(LOCAL_UNIVERSE_FILE)
        source = f"local file: {LOCAL_UNIVERSE_FILE.relative_to(PROJECT_DIR)}"
    else:
        response = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers={"User-Agent": "Mozilla/5.0 (compatible; finance-student-project/1.0)"},
            timeout=30,
        )
        response.raise_for_status()
        tables = pd.read_html(StringIO(response.text))
        if not tables:
            raise RuntimeError("Wikipedia returned no S&P 500 constituent tables.")
        universe = tables[0]
        source = "Wikipedia S&P 500 constituents"

    symbol_column = "Symbol" if "Symbol" in universe.columns else "ticker" if "ticker" in universe.columns else None
    if symbol_column is None:
        raise ValueError("The S&P 500 universe table must contain a Symbol or ticker column.")
    tickers = universe[symbol_column].dropna().map(normalise_yahoo_ticker).drop_duplicates().tolist()
    if BENCHMARK_TICKER not in tickers:
        tickers = [BENCHMARK_TICKER] + tickers
    if MAX_TICKERS is not None:
        if MAX_TICKERS <= MIN_ASSETS:
            raise ValueError("FF_MAX_TICKERS must exceed FF_MIN_ASSETS.")
        tickers = tickers[:MAX_TICKERS]
        if BENCHMARK_TICKER not in tickers:
            tickers = [BENCHMARK_TICKER] + tickers[:-1]
    return tickers, source


def load_french_dataset(name: str, start_date: str, end_date: str) -> pd.DataFrame:
    dataset = pdr.DataReader(name, "famafrench", start=start_date, end=end_date)
    factors = dataset[0].copy()
    factors.index = pd.to_datetime(factors.index)
    factors = factors.sort_index()
    factors.columns = [str(column).strip() for column in factors.columns]
    return factors / 100.0


def load_local_factor_file(path: Path, required_columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Local factor file does not exist: {path}")
    factors = pd.read_csv(path)
    if "Date" not in factors.columns:
        raise ValueError(f"Local factor file is missing Date column: {path}")
    factors["Date"] = pd.to_datetime(factors["Date"])
    factors = factors.set_index("Date").sort_index()
    factors.columns = [str(column).strip() for column in factors.columns]
    if "Mom" in factors.columns and "UMD" in required_columns:
        factors = factors.rename(columns={"Mom": "UMD"})
    missing = [column for column in required_columns if column not in factors.columns]
    if missing:
        raise ValueError(f"Local factor file {path} is missing required columns: {missing}")
    if factors[required_columns].abs().max().max() > 1.0:
        factors[required_columns] = factors[required_columns] / 100.0
    return factors[required_columns]


def load_factor_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ff3_path = Path(FF3_FILE_ENV) if FF3_FILE_ENV not in [None, ""] else DATA_RAW_DIR / "kenneth_french_ff3_daily.csv"
    ff5_path = Path(FF5_FILE_ENV) if FF5_FILE_ENV not in [None, ""] else DATA_RAW_DIR / "kenneth_french_ff5_daily.csv"
    umd_path = Path(UMD_FILE_ENV) if UMD_FILE_ENV not in [None, ""] else DATA_RAW_DIR / "kenneth_french_umd_daily.csv"

    ff3 = (
        load_local_factor_file(ff3_path, ["Mkt-RF", "SMB", "HML", "RF"])
        if ff3_path.exists()
        else load_french_dataset("F-F_Research_Data_Factors_daily", START_DATE, END_DATE)
    )
    ff5 = (
        load_local_factor_file(ff5_path, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
        if ff5_path.exists()
        else load_french_dataset("F-F_Research_Data_5_Factors_2x3_daily", START_DATE, END_DATE)
    )
    momentum = (
        load_local_factor_file(umd_path, ["UMD"])
        if umd_path.exists()
        else load_french_dataset("F-F_Momentum_Factor_daily", START_DATE, END_DATE)
    )
    if "Mom" in momentum.columns:
        momentum = momentum.rename(columns={"Mom": "UMD"})
    if "UMD" not in momentum.columns:
        raise ValueError(f"Momentum dataset columns do not contain Mom/UMD: {list(momentum.columns)}")

    ff3.to_csv(TABLES_DIR / "kenneth_french_ff3_daily.csv")
    ff5.to_csv(TABLES_DIR / "kenneth_french_ff5_daily.csv")
    momentum.to_csv(TABLES_DIR / "kenneth_french_umd_daily.csv")
    return ff3, ff5, momentum[["UMD"]]


def download_price_panel(tickers: list[str]) -> pd.DataFrame:
    explicit_price_file = Path(PRICE_FILE_ENV) if PRICE_FILE_ENV not in [None, ""] else None
    if explicit_price_file is not None:
        if not explicit_price_file.exists():
            raise FileNotFoundError(f"Explicit price file does not exist: {explicit_price_file}")
        cached = pd.read_csv(explicit_price_file)
        if "Date" not in cached.columns:
            raise ValueError(f"Explicit price file is missing Date column: {explicit_price_file}")
        cached["Date"] = pd.to_datetime(cached["Date"])
        prices = cached.set_index("Date").sort_index()
        start_date = pd.to_datetime(START_DATE)
        end_date = pd.to_datetime(END_DATE)
        prices = prices.loc[(prices.index >= start_date) & (prices.index <= end_date)].copy()
        if prices.empty:
            raise ValueError(
                f"Explicit price file has no rows within {START_DATE} to {END_DATE}: {explicit_price_file}"
            )
        numeric_tickers = [column for column in prices.columns if pd.api.types.is_numeric_dtype(prices[column])]
        selected_tickers = [ticker for ticker in tickers if ticker in numeric_tickers]
        if BENCHMARK_TICKER in numeric_tickers and BENCHMARK_TICKER not in selected_tickers:
            selected_tickers = [BENCHMARK_TICKER] + selected_tickers
        if BENCHMARK_TICKER not in selected_tickers:
            raise ValueError(f"{BENCHMARK_TICKER} is required as benchmark but is missing from the explicit price file.")
        if len(selected_tickers) < MIN_ASSETS:
            raise ValueError(
                f"Explicit price file provides only {len(selected_tickers)} selected tickers, "
                f"below FF_MIN_ASSETS={MIN_ASSETS}."
            )
        prices = prices[selected_tickers].sort_index().dropna(how="all")
        missingness = prices.isna().mean().sort_values().rename("missing_fraction").reset_index()
        missingness = missingness.rename(columns={"index": "ticker"})
        missingness.to_csv(TABLES_DIR / "price_missingness.csv", index=False)
        keep_tickers = missingness.loc[
            missingness["missing_fraction"] <= MISSINGNESS_THRESHOLD, "ticker"
        ].tolist()
        if BENCHMARK_TICKER not in keep_tickers:
            raise ValueError(f"{BENCHMARK_TICKER} is required as benchmark but failed the missingness filter.")
        if len(keep_tickers) < MIN_ASSETS:
            raise ValueError(
                f"Only {len(keep_tickers)} explicit-file assets pass cleaning, below required minimum {MIN_ASSETS}."
            )
        clean_prices = prices[keep_tickers].ffill(limit=MAX_FORWARD_FILL_DAYS).dropna(axis=0, how="any")
        clean_prices = clean_prices.loc[:, clean_prices.nunique() > 1]
        if clean_prices.shape[1] < MIN_ASSETS:
            raise ValueError(f"Only {clean_prices.shape[1]} non-constant explicit-file assets remain after cleaning.")
        clean_prices.to_csv(TABLES_DIR / "sp500_stock_clean_adjusted_close_prices.csv")
        return clean_prices

    raw_prices = yf.download(
        tickers=tickers,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw_prices.empty:
        raise RuntimeError("Yahoo Finance returned an empty price dataset.")

    if isinstance(raw_prices.columns, pd.MultiIndex):
        if "Close" not in raw_prices.columns.get_level_values(0):
            raise ValueError("Downloaded yfinance data does not include auto-adjusted Close prices.")
        prices = raw_prices["Close"].copy()
    else:
        if "Close" not in raw_prices.columns:
            raise ValueError("Downloaded yfinance data does not include a Close column.")
        prices = raw_prices[["Close"]].copy()
        prices.columns = tickers[:1]

    prices = prices.sort_index().dropna(how="all")
    missingness = prices.isna().mean().sort_values().rename("missing_fraction").reset_index()
    missingness = missingness.rename(columns={"index": "ticker"})
    missingness.to_csv(TABLES_DIR / "price_missingness.csv", index=False)
    keep_tickers = missingness.loc[
        missingness["missing_fraction"] <= MISSINGNESS_THRESHOLD, "ticker"
    ].tolist()
    if BENCHMARK_TICKER not in keep_tickers:
        raise ValueError(f"{BENCHMARK_TICKER} is required as benchmark but failed the missingness filter.")
    if len(keep_tickers) < MIN_ASSETS:
        raise ValueError(f"Only {len(keep_tickers)} assets pass cleaning, below required minimum {MIN_ASSETS}.")

    clean_prices = prices[keep_tickers].ffill(limit=MAX_FORWARD_FILL_DAYS).dropna(axis=0, how="any")
    clean_prices = clean_prices.loc[:, clean_prices.nunique() > 1]
    if clean_prices.shape[1] < MIN_ASSETS:
        raise ValueError(f"Only {clean_prices.shape[1]} non-constant assets remain after cleaning.")

    clean_prices.to_csv(TABLES_DIR / "sp500_stock_clean_adjusted_close_prices.csv")
    return clean_prices


def fit_factor_model(asset: str, y: pd.Series, factors: pd.DataFrame, model_name: str) -> dict[str, object]:
    model_data = pd.concat([y.rename("excess_return"), factors], axis=1).dropna()
    if len(model_data) < 252:
        raise ValueError(f"Too few observations for {asset} {model_name}: {len(model_data)}")
    x = sm.add_constant(model_data[factors.columns])
    model = sm.OLS(model_data["excess_return"], x).fit()
    row: dict[str, object] = {
        "asset": asset,
        "model": model_name,
        "alpha": float(model.params["const"]),
        "alpha_tstat": float(model.tvalues["const"]),
        "alpha_pvalue": float(model.pvalues["const"]),
        "r_squared": float(model.rsquared),
        "observations": int(model.nobs),
    }
    for factor_name in factors.columns:
        row[f"beta_{factor_name}"] = float(model.params[factor_name])
        row[f"tstat_{factor_name}"] = float(model.tvalues[factor_name])
        row[f"pvalue_{factor_name}"] = float(model.pvalues[factor_name])
    return row


def run_asset_regressions(
    excess_returns: pd.DataFrame,
    ff3: pd.DataFrame,
    ff5: pd.DataFrame,
    umd: pd.DataFrame,
) -> pd.DataFrame:
    common_index = excess_returns.index.intersection(ff3.index).intersection(ff5.index).intersection(umd.index)
    if len(common_index) < 252:
        raise ValueError("Aligned factor sample is too short for regressions.")
    excess = excess_returns.loc[common_index]
    capm_factors = ff3.loc[common_index, ["Mkt-RF"]]
    ff3_factors = ff3.loc[common_index, ["Mkt-RF", "SMB", "HML"]]
    carhart_factors = pd.concat([ff3_factors, umd.loc[common_index, ["UMD"]]], axis=1)
    ff5_factors = ff5.loc[common_index, ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]]

    rows: list[dict[str, object]] = []
    for asset in excess.columns:
        rows.append(fit_factor_model(asset, excess[asset], capm_factors, "CAPM"))
        rows.append(fit_factor_model(asset, excess[asset], ff3_factors, "FF3"))
        rows.append(fit_factor_model(asset, excess[asset], carhart_factors, "Carhart4_UMD"))
        rows.append(fit_factor_model(asset, excess[asset], ff5_factors, "FF5"))

    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "stock_factor_regression_table.csv", index=False)
    carhart = table[table["model"] == "Carhart4_UMD"].copy()
    carhart.to_csv(TABLES_DIR / "carhart_umd_regression_table.csv", index=False)
    comparison = (
        table.groupby("model", as_index=False)
        .agg(
            asset_count=("asset", "nunique"),
            mean_r_squared=("r_squared", "mean"),
            median_r_squared=("r_squared", "median"),
            mean_alpha_abs=("alpha", lambda values: float(np.mean(np.abs(values)))),
        )
        .sort_values("mean_r_squared", ascending=False)
    )
    comparison.to_csv(TABLES_DIR / "model_comparison_table.csv", index=False)
    return table


def strategy_metrics(returns: pd.Series, label: str) -> dict[str, object]:
    returns = returns.dropna()
    if returns.empty:
        raise ValueError(f"No returns are available for {label}.")
    equity = (1 + returns).cumprod()
    drawdown = equity / equity.cummax() - 1
    annualized_return = equity.iloc[-1] ** (TRADING_DAYS_PER_YEAR / len(returns)) - 1
    annualized_volatility = returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe_ratio = annualized_return / annualized_volatility if annualized_volatility > 0 else np.nan
    return {
        "portfolio": label,
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(annualized_volatility),
        "sharpe_ratio": float(sharpe_ratio) if not np.isnan(sharpe_ratio) else np.nan,
        "max_drawdown": float(drawdown.min()),
        "final_equity": float(equity.iloc[-1]),
        "observations": int(len(returns)),
    }


def construct_cross_sectional_momentum_factor(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    stock_assets = [ticker for ticker in returns.columns if ticker != BENCHMARK_TICKER]
    if len(stock_assets) < MIN_ASSETS - 1:
        raise ValueError("Too few non-benchmark stocks for cross-sectional momentum sorting.")

    month_end_dates = returns.groupby(pd.Grouper(freq=REBALANCE_FREQUENCY)).apply(lambda frame: frame.index.max())
    month_end_dates = pd.DatetimeIndex(month_end_dates.dropna().unique()).sort_values()
    all_dates = returns.index
    factor_returns = pd.Series(0.0, index=all_dates, name="cross_sectional_momentum_return")
    turnover_series = pd.Series(0.0, index=all_dates, name="turnover")
    active_mask = pd.Series(False, index=all_dates)
    previous_weights = pd.Series(0.0, index=stock_assets)
    signal_rows: list[dict[str, object]] = []

    for rebalance_date in month_end_dates:
        if rebalance_date not in all_dates:
            continue
        end_position = all_dates.get_loc(rebalance_date)
        score_end = end_position - MOMENTUM_SKIP_DAYS
        score_start = score_end - MOMENTUM_LOOKBACK_DAYS
        if score_start < 0:
            continue

        start_prices = prices.loc[all_dates[score_start], stock_assets]
        end_prices = prices.loc[all_dates[score_end], stock_assets]
        momentum_scores = (end_prices / start_prices - 1).replace([np.inf, -np.inf], np.nan).dropna()
        if len(momentum_scores) < MIN_ASSETS - 1:
            continue

        momentum_scores = momentum_scores.sort_values()
        leg_size = max(1, int(np.floor(len(momentum_scores) * DECILE_FRACTION)))
        short_assets = momentum_scores.head(leg_size).index.tolist()
        long_assets = momentum_scores.tail(leg_size).index.tolist()

        weights = pd.Series(0.0, index=stock_assets)
        weights.loc[long_assets] = 1.0 / len(long_assets)
        weights.loc[short_assets] = -1.0 / len(short_assets)

        next_dates = all_dates[all_dates > rebalance_date]
        future_rebalances = month_end_dates[month_end_dates > rebalance_date]
        if next_dates.empty:
            continue
        next_rebalance_date = future_rebalances[0] if len(future_rebalances) > 0 else all_dates[-1]
        holding_dates = all_dates[(all_dates > rebalance_date) & (all_dates <= next_rebalance_date)]
        if holding_dates.empty:
            continue

        turnover = float((weights - previous_weights).abs().sum())
        period_returns = returns.loc[holding_dates, stock_assets].dot(weights)
        period_returns.iloc[0] = period_returns.iloc[0] - turnover * (TRANSACTION_COST_BPS / 10000)
        factor_returns.loc[holding_dates] = period_returns
        turnover_series.loc[holding_dates[0]] = turnover
        active_mask.loc[holding_dates] = True

        ranks = momentum_scores.rank(pct=True)
        for asset, score in momentum_scores.items():
            signal_rows.append(
                {
                    "rebalance_date": rebalance_date,
                    "asset": asset,
                    "momentum_score": float(score),
                    "cross_sectional_percentile": float(ranks.loc[asset]),
                    "weight": float(weights.loc[asset]),
                    "leg": "long" if asset in long_assets else "short" if asset in short_assets else "middle",
                }
            )

        previous_weights = weights

    factor_returns = factor_returns.loc[active_mask]
    turnover_series = turnover_series.loc[factor_returns.index]
    if factor_returns.empty:
        raise ValueError("No active momentum-factor returns were generated.")

    signal_table = pd.DataFrame(signal_rows)
    if signal_table.empty:
        raise ValueError("No momentum signal rows were generated.")

    factor_table = pd.DataFrame(
        {
            "cross_sectional_momentum_return": factor_returns,
            "turnover": turnover_series,
        }
    )
    factor_table["cumulative_equity"] = (1 + factor_table["cross_sectional_momentum_return"]).cumprod()
    return factor_table, signal_table, factor_returns


def regress_constructed_factor(factor_returns: pd.Series, ff3: pd.DataFrame, umd: pd.DataFrame) -> pd.DataFrame:
    aligned_index = factor_returns.index.intersection(ff3.index).intersection(umd.index)
    data = pd.concat(
        [
            factor_returns.loc[aligned_index].rename("constructed_momentum"),
            ff3.loc[aligned_index, ["Mkt-RF", "SMB", "HML"]],
            umd.loc[aligned_index, ["UMD"]],
        ],
        axis=1,
    ).dropna()
    if len(data) < 252:
        raise ValueError("Constructed factor regression sample is too short.")
    models = {
        "FF3_explaining_constructed_momentum": ["Mkt-RF", "SMB", "HML"],
        "Carhart4_explaining_constructed_momentum": ["Mkt-RF", "SMB", "HML", "UMD"],
    }
    rows: list[dict[str, object]] = []
    for model_name, factors in models.items():
        fit = sm.OLS(data["constructed_momentum"], sm.add_constant(data[factors])).fit()
        row: dict[str, object] = {
            "model": model_name,
            "alpha": float(fit.params["const"]),
            "alpha_tstat": float(fit.tvalues["const"]),
            "alpha_pvalue": float(fit.pvalues["const"]),
            "r_squared": float(fit.rsquared),
            "observations": int(fit.nobs),
        }
        for factor in factors:
            row[f"beta_{factor}"] = float(fit.params[factor])
            row[f"tstat_{factor}"] = float(fit.tvalues[factor])
            row[f"pvalue_{factor}"] = float(fit.pvalues[factor])
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "constructed_momentum_factor_regression.csv", index=False)
    corr = pd.DataFrame(
        [
            {
                "constructed_factor": "cross_sectional_momentum_return",
                "kenneth_french_factor": "UMD",
                "correlation": float(data["constructed_momentum"].corr(data["UMD"])),
                "observations": int(len(data)),
            }
        ]
    )
    corr.to_csv(TABLES_DIR / "constructed_momentum_vs_umd_correlation.csv", index=False)
    return out


def plot_outputs(factor_table: pd.DataFrame, benchmark_returns: pd.Series) -> None:
    benchmark_returns = benchmark_returns.reindex(factor_table.index).fillna(0)
    benchmark_equity = (1 + benchmark_returns).cumprod()
    factor_equity = factor_table["cumulative_equity"]
    drawdown = factor_equity / factor_equity.cummax() - 1

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(factor_equity.index, factor_equity.values, label="Cross-sectional momentum factor")
    ax.plot(benchmark_equity.index, benchmark_equity.values, label=BENCHMARK_TICKER)
    ax.set_title("Cross-Sectional Momentum Factor vs Benchmark")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative equity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cross_sectional_momentum_equity.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(drawdown.index, drawdown.values, 0, color="tab:red", alpha=0.35)
    ax.set_title("Cross-Sectional Momentum Factor Drawdown")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cross_sectional_momentum_drawdown.png", dpi=160)
    plt.close(fig)

    monthly = factor_table["cross_sectional_momentum_return"].resample("M").apply(lambda values: (1 + values).prod() - 1)
    monthly_table = monthly.to_frame("monthly_return")
    monthly_table["year"] = monthly_table.index.year
    monthly_table["month"] = monthly_table.index.month
    monthly_table.to_csv(TABLES_DIR / "cross_sectional_momentum_monthly_returns.csv")
    heatmap = monthly_table.pivot(index="year", columns="month", values="monthly_return")
    fig, ax = plt.subplots(figsize=(11, 5))
    import seaborn as sns

    sns.heatmap(heatmap, annot=True, fmt=".2%", cmap="RdYlGn", center=0, ax=ax)
    ax.set_title("Monthly Returns of Cross-Sectional Momentum Factor")
    ax.set_xlabel("Month")
    ax.set_ylabel("Year")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cross_sectional_momentum_monthly_heatmap.png", dpi=160)
    plt.close(fig)


def cost_stress_factor(factor_table: pd.DataFrame) -> pd.DataFrame:
    """Stress the momentum factor across a range of transaction costs.

    The factor return already nets the baseline cost (TRANSACTION_COST_BPS) on each
    rebalance via the turnover column, so gross = net + turnover * baseline, and each
    cost level is re-applied from gross.
    """
    net = factor_table["cross_sectional_momentum_return"]
    turnover = factor_table["turnover"]
    gross = net + turnover * (TRANSACTION_COST_BPS / 10000.0)
    rows: list[dict[str, object]] = []
    for cost_bps in [0, 5, 10, 25, 50]:
        net_cost = gross - turnover * (cost_bps / 10000.0)
        metrics = strategy_metrics(net_cost, f"momentum_cost_{cost_bps}_bps")
        metrics["transaction_cost_bps"] = cost_bps
        metrics["average_turnover_per_rebalance"] = float(turnover[turnover > 0].mean())
        rows.append(metrics)
    cost_table = pd.DataFrame(rows)[
        [
            "transaction_cost_bps",
            "annualized_return",
            "annualized_volatility",
            "sharpe_ratio",
            "max_drawdown",
            "final_equity",
            "average_turnover_per_rebalance",
        ]
    ]
    cost_table.to_csv(TABLES_DIR / "momentum_factor_cost_stress.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(cost_table["transaction_cost_bps"], cost_table["sharpe_ratio"], marker="o")
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set_title("Cross-Sectional Momentum Factor Sharpe Under Cost Stress")
    ax.set_xlabel("Transaction cost per unit turnover (bps)")
    ax.set_ylabel("Sharpe ratio")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "momentum_factor_cost_stress.png", dpi=160)
    plt.close(fig)
    return cost_table


def load_sector_map(tickers: list[str]):
    """Return a ticker -> GICS sector Series, or None if no source is available.

    Tries a local data/raw/sp500_sectors.csv, then a sector column on the ticker file,
    then the Wikipedia constituent table. Returning None lets the caller skip the
    sector check rather than fail the whole run when offline.
    """
    sector_file = DATA_RAW_DIR / "sp500_sectors.csv"
    for candidate in [sector_file, LOCAL_UNIVERSE_FILE]:
        if candidate.exists():
            table = pd.read_csv(candidate)
            ticker_col = next((c for c in table.columns if str(c).lower() in {"ticker", "symbol"}), None)
            sector_col = next((c for c in table.columns if "sector" in str(c).lower()), None)
            if ticker_col and sector_col:
                mapping = table[[ticker_col, sector_col]].dropna().copy()
                mapping[ticker_col] = mapping[ticker_col].map(normalise_yahoo_ticker)
                return mapping.set_index(ticker_col)[sector_col]

    try:
        response = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers={"User-Agent": "Mozilla/5.0 (compatible; finance-student-project/1.0)"},
            timeout=30,
        )
        response.raise_for_status()
        constituents = pd.read_html(StringIO(response.text))[0]
        sector_col = next((c for c in constituents.columns if "sector" in str(c).lower()), None)
        if sector_col is None or "Symbol" not in constituents.columns:
            return None
        mapping = constituents[["Symbol", sector_col]].dropna().copy()
        mapping["Symbol"] = mapping["Symbol"].map(normalise_yahoo_ticker)
        return mapping.set_index("Symbol")[sector_col]
    except Exception:
        return None


def _sector_momentum_returns(prices: pd.DataFrame, returns: pd.DataFrame, stocks: list[str]) -> pd.Series:
    """Long/short decile momentum return series built from one subset of stocks."""
    stocks = [s for s in stocks if s in returns.columns and s != BENCHMARK_TICKER]
    if len(stocks) < 6:
        return pd.Series(dtype=float)
    month_end_dates = returns.groupby(pd.Grouper(freq=REBALANCE_FREQUENCY)).apply(lambda frame: frame.index.max())
    month_end_dates = pd.DatetimeIndex(month_end_dates.dropna().unique()).sort_values()
    all_dates = returns.index
    factor_returns = pd.Series(0.0, index=all_dates)
    active = pd.Series(False, index=all_dates)
    for rebalance_date in month_end_dates:
        if rebalance_date not in all_dates:
            continue
        end_position = all_dates.get_loc(rebalance_date)
        score_end = end_position - MOMENTUM_SKIP_DAYS
        score_start = score_end - MOMENTUM_LOOKBACK_DAYS
        if score_start < 0:
            continue
        start_prices = prices.loc[all_dates[score_start], stocks]
        end_prices = prices.loc[all_dates[score_end], stocks]
        scores = (end_prices / start_prices - 1).replace([np.inf, -np.inf], np.nan).dropna()
        if len(scores) < 6:
            continue
        scores = scores.sort_values()
        leg_size = max(1, int(np.floor(len(scores) * DECILE_FRACTION)))
        short_assets = scores.head(leg_size).index.tolist()
        long_assets = scores.tail(leg_size).index.tolist()
        weights = pd.Series(0.0, index=stocks)
        weights.loc[long_assets] = 1.0 / len(long_assets)
        weights.loc[short_assets] = -1.0 / len(short_assets)
        future_rebalances = month_end_dates[month_end_dates > rebalance_date]
        next_rebalance_date = future_rebalances[0] if len(future_rebalances) > 0 else all_dates[-1]
        holding_dates = all_dates[(all_dates > rebalance_date) & (all_dates <= next_rebalance_date)]
        if holding_dates.empty:
            continue
        factor_returns.loc[holding_dates] = returns.loc[holding_dates, stocks].dot(weights)
        active.loc[holding_dates] = True
    return factor_returns.loc[active]


def sector_robustness(prices: pd.DataFrame, returns: pd.DataFrame):
    """Build the long/short momentum factor inside each GICS sector and compare Sharpe.

    This is the 'robust across sectors?' check: it shows whether the momentum effect is
    broad-based or concentrated in a few sectors. Skipped (without failing) if no
    ticker-to-sector mapping is available.
    """
    sector_map = load_sector_map(list(returns.columns))
    if sector_map is None:
        print(
            "Sector robustness skipped: no ticker-to-sector source available. Add "
            "data/raw/sp500_sectors.csv (ticker,sector) to run this check offline."
        )
        return None
    rows: list[dict[str, object]] = []
    for sector, group in sector_map.groupby(sector_map):
        stocks = [t for t in group.index if t in returns.columns and t != BENCHMARK_TICKER]
        if len(stocks) < 6:
            continue
        sector_returns = _sector_momentum_returns(prices, returns, stocks)
        if sector_returns.empty:
            continue
        metrics = strategy_metrics(sector_returns, str(sector))
        metrics["sector"] = str(sector)
        metrics["stock_count"] = len(stocks)
        rows.append(metrics)
    if not rows:
        print("Sector robustness skipped: no sector had enough stocks for a long/short build.")
        return None
    table = pd.DataFrame(rows)[
        ["sector", "stock_count", "annualized_return", "annualized_volatility",
         "sharpe_ratio", "max_drawdown", "observations"]
    ].sort_values("sharpe_ratio", ascending=False)
    table.to_csv(TABLES_DIR / "sector_robustness.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(table["sector"], table["sharpe_ratio"], color="tab:blue")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title("Within-Sector Momentum Long/Short Sharpe Ratio")
    ax.set_xlabel("Sharpe ratio")
    ax.set_ylabel("GICS sector")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sector_robustness.png", dpi=160)
    plt.close(fig)
    return table


def main() -> None:
    for path in [DATA_RAW_DIR, DATA_PROCESSED_DIR, FIGURES_DIR, TABLES_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    configure_yfinance_cache()

    tickers, universe_source = load_sp500_universe()
    pd.Series(tickers, name="ticker").to_csv(TABLES_DIR / "sp500_stock_universe_used.csv", index=False)
    print(f"Universe source: {universe_source}")
    print(f"Requested ticker count: {len(tickers)}")

    ff3, ff5, umd = load_factor_data()
    prices = download_price_panel(tickers)
    returns = prices.pct_change().dropna()
    returns.to_csv(TABLES_DIR / "sp500_stock_daily_returns.csv")

    common_index = returns.index.intersection(ff3.index)
    returns_aligned = returns.loc[common_index].copy()
    excess_returns = returns_aligned.sub(ff3.loc[common_index, "RF"], axis=0)
    excess_returns.to_csv(TABLES_DIR / "sp500_stock_daily_excess_returns.csv")

    regression_table = run_asset_regressions(excess_returns, ff3, ff5, umd)
    factor_table, signal_table, factor_returns = construct_cross_sectional_momentum_factor(prices, returns)
    factor_table.to_csv(TABLES_DIR / "cross_sectional_momentum_factor_returns.csv")
    signal_table.to_csv(TABLES_DIR / "cross_sectional_momentum_signal_table.csv", index=False)
    factor_regression = regress_constructed_factor(factor_returns, ff3, umd)

    benchmark_returns = returns[BENCHMARK_TICKER]
    plot_outputs(factor_table, benchmark_returns)

    performance = pd.DataFrame(
        [
            strategy_metrics(factor_table["cross_sectional_momentum_return"], "cross_sectional_momentum_factor"),
            strategy_metrics(benchmark_returns.reindex(factor_table.index).fillna(0), BENCHMARK_TICKER),
        ]
    )
    performance.to_csv(TABLES_DIR / "cross_sectional_momentum_performance.csv", index=False)

    cost_stress_table = cost_stress_factor(factor_table)
    print("Momentum factor cost stress (Sharpe by bps):")
    print(cost_stress_table[["transaction_cost_bps", "sharpe_ratio"]].to_string(index=False))

    sector_table = sector_robustness(prices, returns)
    if sector_table is not None:
        print(f"Sector robustness computed for {len(sector_table)} sectors.")

    summary = pd.DataFrame(
        [
            {
                "universe_source": universe_source,
                "requested_ticker_count": len(tickers),
                "usable_stock_count": prices.shape[1],
                "individual_asset_regression_rows": len(regression_table),
                "carhart_regression_asset_count": regression_table.loc[
                    regression_table["model"] == "Carhart4_UMD", "asset"
                ].nunique(),
                "momentum_signal_rows": len(signal_table),
                "momentum_factor_observations": len(factor_table),
                "max_tickers_cap_used": MAX_TICKERS if MAX_TICKERS is not None else "",
                "constructed_factor_carhart_r_squared": float(
                    factor_regression.loc[
                        factor_regression["model"] == "Carhart4_explaining_constructed_momentum", "r_squared"
                    ].iloc[0]
                ),
            }
        ]
    )
    summary.to_csv(TABLES_DIR / "momentum_factor_summary.csv", index=False)
    (OUTPUT_DIR / "momentum_factor_summary.md").write_text(
        "\n".join(
            [
                "# Cross-Sectional Momentum and Carhart UMD Summary",
                "",
                f"Universe source: {universe_source}.",
                f"Requested ticker count: {len(tickers)}.",
                f"Usable stock count after cleaning: {prices.shape[1]}.",
                f"Carhart UMD regression asset count: {summary['carhart_regression_asset_count'].iloc[0]}.",
                "Stage 2 now constructs a true cross-sectional momentum factor by sorting stocks on trailing returns, not rolling regression alpha.",
                "Regressions include a Carhart four-factor model with UMD.",
                "",
                "Important: if max_tickers_cap_used is non-empty in the CSV summary, that run is capped and should not be described as an uncapped S&P 500 run.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print("Fama-French cross-sectional factor workflow completed.")


if __name__ == "__main__":
    main()
