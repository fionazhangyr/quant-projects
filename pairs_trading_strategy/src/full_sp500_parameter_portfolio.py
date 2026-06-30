from __future__ import annotations

import itertools
import os
import time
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
from statsmodels.tsa.stattools import adfuller, coint


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "full_universe"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
LOCAL_UNIVERSE_FILE = DATA_RAW_DIR / "sp500_tickers.csv"
UNIVERSE_FILE_ENV = os.getenv("PAIRS_UNIVERSE_FILE")
PRICE_FILE_ENV = os.getenv("PAIRS_PRICE_FILE")

START_DATE = os.getenv("PAIRS_START_DATE", "2018-01-01")
END_DATE = os.getenv("PAIRS_END_DATE", "2024-12-31")
TRAIN_END_DATE = os.getenv("PAIRS_TRAIN_END_DATE", "2022-12-31")
MAX_TICKERS_ENV = os.getenv("PAIRS_MAX_TICKERS")
MAX_TICKERS = int(MAX_TICKERS_ENV) if MAX_TICKERS_ENV not in [None, ""] else None
MAX_PAIR_TESTS_ENV = os.getenv("PAIRS_MAX_PAIR_TESTS")
MAX_PAIR_TESTS = int(MAX_PAIR_TESTS_ENV) if MAX_PAIR_TESTS_ENV not in [None, ""] else None

MISSINGNESS_THRESHOLD = float(os.getenv("PAIRS_MISSINGNESS_THRESHOLD", "0.10"))
MAX_FORWARD_FILL_DAYS = int(os.getenv("PAIRS_MAX_FORWARD_FILL_DAYS", "5"))
MIN_TRAIN_OBSERVATIONS = int(os.getenv("PAIRS_MIN_TRAIN_OBSERVATIONS", "500"))
MIN_TEST_OBSERVATIONS = int(os.getenv("PAIRS_MIN_TEST_OBSERVATIONS", "250"))
TOP_N_PAIRS = int(os.getenv("PAIRS_TOP_N", "10"))
ADF_PVALUE_THRESHOLD = float(os.getenv("PAIRS_ADF_PVALUE_THRESHOLD", "0.05"))
TRANSACTION_COST_BPS = float(os.getenv("PAIRS_TRANSACTION_COST_BPS", "5.0"))
TRADING_DAYS_PER_YEAR = 252


def parse_float_grid(env_name: str, default_value: str) -> list[float]:
    raw = os.getenv(env_name, default_value)
    values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError(f"{env_name} produced an empty grid.")
    return values


def parse_int_grid(env_name: str, default_value: str) -> list[int]:
    raw = os.getenv(env_name, default_value)
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError(f"{env_name} produced an empty grid.")
    return values


LOOKBACK_GRID = parse_int_grid("PAIRS_LOOKBACK_GRID", "40,60,90")
ENTRY_GRID = parse_float_grid("PAIRS_ENTRY_GRID", "1.5,2.0,2.5")
EXIT_GRID = parse_float_grid("PAIRS_EXIT_GRID", "0.0,0.25,0.5")
STOP_ZSCORE_GRID = parse_float_grid("PAIRS_STOP_ZSCORE_GRID", "3.0,4.0,5.0")
MAX_HOLDING_GRID = parse_int_grid("PAIRS_MAX_HOLDING_GRID", "20,40,60")
COINTEGRATION_PVALUE_GRID = parse_float_grid("PAIRS_COINTEGRATION_PVALUE_GRID", "0.01,0.05,0.10")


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
    if MAX_TICKERS is not None:
        if MAX_TICKERS <= 1:
            raise ValueError("PAIRS_MAX_TICKERS must be greater than 1.")
        tickers = tickers[:MAX_TICKERS]
    if len(tickers) < 2:
        raise ValueError("At least two tickers are required.")
    return tickers, source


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
        if len(numeric_tickers) < 2:
            raise ValueError("Explicit price file has fewer than two numeric ticker columns.")
        selected_tickers = [ticker for ticker in tickers if ticker in numeric_tickers]
        if len(selected_tickers) < 2:
            raise ValueError("Explicit price file has fewer than two columns matching the requested universe.")
        prices = prices[selected_tickers].sort_index().dropna(how="all")
        missingness = prices.isna().mean().sort_values().rename("missing_fraction").reset_index()
        missingness = missingness.rename(columns={"index": "ticker"})
        missingness.to_csv(TABLES_DIR / "price_missingness.csv", index=False)
        keep_tickers = missingness.loc[
            missingness["missing_fraction"] <= MISSINGNESS_THRESHOLD, "ticker"
        ].tolist()
        if len(keep_tickers) < 2:
            raise ValueError(
                "Fewer than two explicit-file tickers pass the missingness filter. "
                "Review outputs/full_universe/tables/price_missingness.csv."
            )
        clean_prices = prices[keep_tickers].ffill(limit=MAX_FORWARD_FILL_DAYS).dropna(axis=0, how="any")
        clean_prices = clean_prices.loc[:, clean_prices.nunique() > 1]
        if clean_prices.shape[1] < 2:
            raise ValueError("Fewer than two non-constant explicit-file price series remain after cleaning.")
        if len(clean_prices) < MIN_TRAIN_OBSERVATIONS + MIN_TEST_OBSERVATIONS:
            raise ValueError(f"Clean explicit-file price panel is too short: {len(clean_prices)} rows.")
        clean_prices.to_csv(TABLES_DIR / "full_universe_clean_adjusted_close_prices.csv")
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
    if len(keep_tickers) < 2:
        raise ValueError(
            "Fewer than two tickers pass the missingness filter. "
            "Review outputs/full_universe/tables/price_missingness.csv."
        )

    clean_prices = prices[keep_tickers].ffill(limit=MAX_FORWARD_FILL_DAYS).dropna(axis=0, how="any")
    clean_prices = clean_prices.loc[:, clean_prices.nunique() > 1]
    if clean_prices.shape[1] < 2:
        raise ValueError("Fewer than two non-constant price series remain after cleaning.")
    if len(clean_prices) < MIN_TRAIN_OBSERVATIONS + MIN_TEST_OBSERVATIONS:
        raise ValueError(f"Clean price panel is too short: {len(clean_prices)} rows.")

    clean_prices.to_csv(TABLES_DIR / "full_universe_clean_adjusted_close_prices.csv")
    return clean_prices


def estimate_half_life(spread: pd.Series) -> float:
    spread_lag = spread.shift(1).dropna()
    spread_delta = spread.diff().dropna()
    aligned_lag, aligned_delta = spread_lag.align(spread_delta, join="inner")
    if len(aligned_lag) < 30:
        return np.nan
    model = sm.OLS(aligned_delta, sm.add_constant(aligned_lag)).fit()
    beta = model.params.iloc[1]
    if beta >= 0:
        return np.nan
    return float(-np.log(2) / beta)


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


def compute_cointegration_table(log_train_prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    candidate_pairs = list(itertools.combinations(log_train_prices.columns, 2))
    if MAX_PAIR_TESTS is not None:
        if MAX_PAIR_TESTS <= 0:
            raise ValueError("PAIRS_MAX_PAIR_TESTS must be positive.")
        candidate_pairs = candidate_pairs[:MAX_PAIR_TESTS]

    print(f"Testing {len(candidate_pairs)} candidate pairs.")
    for pair_number, (ticker_x, ticker_y) in enumerate(candidate_pairs, start=1):
        pair_data = log_train_prices[[ticker_x, ticker_y]].dropna()
        if len(pair_data) < MIN_TRAIN_OBSERVATIONS:
            failures.append(
                {
                    "ticker_1": ticker_x,
                    "ticker_2": ticker_y,
                    "reason": "too_few_train_observations",
                    "observations": int(len(pair_data)),
                }
            )
            continue

        x = pair_data[ticker_x]
        y = pair_data[ticker_y]
        if x.nunique() <= 1 or y.nunique() <= 1:
            failures.append(
                {
                    "ticker_1": ticker_x,
                    "ticker_2": ticker_y,
                    "reason": "constant_price_series",
                    "observations": int(len(pair_data)),
                }
            )
            continue

        try:
            ols_model = sm.OLS(y, sm.add_constant(x)).fit()
            intercept = float(ols_model.params["const"])
            hedge_ratio = float(ols_model.params[ticker_x])
            spread = y - intercept - hedge_ratio * x
            if not np.isfinite(spread).all() or spread.std(ddof=1) <= 0:
                raise ValueError("non-finite or zero-variance spread")
            coint_stat, coint_pvalue, _ = coint(y, x)
            adf_stat, adf_pvalue, *_ = adfuller(spread.dropna(), autolag="AIC")
        except (ValueError, np.linalg.LinAlgError) as exc:
            failures.append(
                {
                    "ticker_1": ticker_x,
                    "ticker_2": ticker_y,
                    "reason": type(exc).__name__,
                    "message": str(exc),
                    "observations": int(len(pair_data)),
                }
            )
            continue

        rows.append(
            {
                "ticker_1": ticker_x,
                "ticker_2": ticker_y,
                "intercept": intercept,
                "hedge_ratio": hedge_ratio,
                "coint_stat": float(coint_stat),
                "coint_pvalue": float(coint_pvalue),
                "adf_stat": float(adf_stat),
                "adf_pvalue": float(adf_pvalue),
                "spread_mean": float(spread.mean()),
                "spread_std": float(spread.std(ddof=1)),
                "half_life": estimate_half_life(spread),
                "observations": int(len(pair_data)),
            }
        )
        if pair_number % 1000 == 0:
            print(f"Processed {pair_number} pairs; valid rows={len(rows)}; failures={len(failures)}")

    if not rows:
        raise ValueError("No pair-level cointegration rows were computed.")

    table = pd.DataFrame(rows).sort_values(["coint_pvalue", "adf_pvalue"]).reset_index(drop=True)
    table["coint_qvalue_bh"] = bh_adjust(table["coint_pvalue"])
    table["adf_qvalue_bh"] = bh_adjust(table["adf_pvalue"])
    table["passes_raw_5pct"] = (table["coint_pvalue"] <= 0.05) & (table["adf_pvalue"] <= ADF_PVALUE_THRESHOLD)
    table["passes_bh_10pct"] = (table["coint_qvalue_bh"] <= 0.10) & (table["adf_qvalue_bh"] <= 0.10)
    failure_table = pd.DataFrame(failures)
    return table, failure_table


def pair_spread_from_row(log_prices: pd.DataFrame, pair_row: pd.Series) -> pd.Series:
    ticker_x = pair_row["ticker_1"]
    ticker_y = pair_row["ticker_2"]
    pair_log_prices = log_prices[[ticker_x, ticker_y]].dropna()
    spread = pair_log_prices[ticker_y] - pair_row["intercept"] - pair_row["hedge_ratio"] * pair_log_prices[ticker_x]
    return spread


def performance_metrics(returns: pd.Series, trade_log: pd.DataFrame, label: str) -> dict[str, object]:
    returns = returns.dropna()
    if returns.empty:
        raise ValueError(f"No returns are available for {label}.")
    equity = (1 + returns).cumprod()
    drawdown = equity / equity.cummax() - 1
    annualized_return = equity.iloc[-1] ** (TRADING_DAYS_PER_YEAR / len(returns)) - 1
    annualized_volatility = returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe_ratio = annualized_return / annualized_volatility if annualized_volatility > 0 else np.nan
    completed_trades = trade_log[trade_log["exit_date"].notna()].copy() if not trade_log.empty else pd.DataFrame()
    return {
        "sample": label,
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(annualized_volatility),
        "sharpe_ratio": float(sharpe_ratio) if not np.isnan(sharpe_ratio) else np.nan,
        "max_drawdown": float(drawdown.min()),
        "win_rate": float((completed_trades["net_return"] > 0).mean()) if not completed_trades.empty else np.nan,
        "number_of_trades": int(len(completed_trades)),
        "average_holding_period": float(completed_trades["holding_days"].mean()) if not completed_trades.empty else np.nan,
        "final_equity": float(equity.iloc[-1]),
    }


def backtest_pair(
    log_prices: pd.DataFrame,
    pair_row: pd.Series,
    lookback: int,
    entry_z: float,
    exit_z: float,
    stop_zscore: float,
    max_holding_days: int,
    label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if exit_z >= entry_z:
        raise ValueError("exit_z must be smaller than entry_z.")
    if stop_zscore <= entry_z:
        raise ValueError("stop_zscore must be larger than entry_z.")
    if max_holding_days <= 0:
        raise ValueError("max_holding_days must be positive.")

    spread = pair_spread_from_row(log_prices, pair_row)
    rolling_mean = spread.rolling(lookback).mean()
    rolling_std = spread.rolling(lookback).std(ddof=1)
    zscore_raw = (spread - rolling_mean) / rolling_std
    zscore_signal = zscore_raw.shift(1)

    ticker_x = pair_row["ticker_1"]
    ticker_y = pair_row["ticker_2"]
    hedge_ratio = pair_row["hedge_ratio"]
    pair_log_prices = log_prices[[ticker_x, ticker_y]].dropna()
    log_returns = pair_log_prices.diff().fillna(0)

    position = pd.Series(0.0, index=spread.index)
    current_position = 0.0
    holding_days = 0
    open_trade: dict[str, object] | None = None
    trade_rows: list[dict[str, object]] = []

    for current_date, z_value in zscore_signal.items():
        if np.isnan(z_value):
            position.loc[current_date] = current_position
            continue

        if current_position == 0.0:
            if z_value > entry_z:
                current_position = -1.0
                holding_days = 0
                open_trade = {
                    "pair": f"{ticker_y}/{ticker_x}",
                    "entry_date": current_date,
                    "direction": "short_spread",
                    "entry_zscore": float(z_value),
                }
            elif z_value < -entry_z:
                current_position = 1.0
                holding_days = 0
                open_trade = {
                    "pair": f"{ticker_y}/{ticker_x}",
                    "entry_date": current_date,
                    "direction": "long_spread",
                    "entry_zscore": float(z_value),
                }
        else:
            holding_days += 1
            should_exit = abs(z_value) <= exit_z
            stop_triggered = abs(z_value) >= stop_zscore
            max_holding_triggered = holding_days >= max_holding_days
            if should_exit or stop_triggered or max_holding_triggered:
                if open_trade is not None:
                    open_trade["exit_date"] = current_date
                    open_trade["exit_zscore"] = float(z_value)
                    open_trade["exit_reason"] = (
                        "mean_reversion" if should_exit else "stop_loss" if stop_triggered else "max_holding_days"
                    )
                    open_trade["holding_days"] = holding_days
                    trade_rows.append(open_trade)
                current_position = 0.0
                holding_days = 0
                open_trade = None

        position.loc[current_date] = current_position

    spread_return = (log_returns[ticker_y] - hedge_ratio * log_returns[ticker_x]) / (1 + abs(hedge_ratio))
    gross_strategy_return = position.shift(1).fillna(0) * spread_return
    daily_turnover = position.diff().abs().fillna(position.abs())
    transaction_cost = daily_turnover * (TRANSACTION_COST_BPS / 10000)
    net_strategy_return = gross_strategy_return - transaction_cost

    trade_log = pd.DataFrame(trade_rows)
    if not trade_log.empty:
        trade_returns = []
        for _, trade in trade_log.iterrows():
            trade_slice = net_strategy_return.loc[trade["entry_date"] : trade["exit_date"]]
            trade_returns.append(float((1 + trade_slice).prod() - 1))
        trade_log["net_return"] = trade_returns
        trade_log["turnover"] = 2.0
    else:
        trade_log = pd.DataFrame(
            columns=[
                "pair",
                "entry_date",
                "direction",
                "entry_zscore",
                "exit_date",
                "exit_zscore",
                "exit_reason",
                "holding_days",
                "net_return",
                "turnover",
            ]
        )

    result = pd.DataFrame(
        {
            "spread": spread,
            "zscore": zscore_raw,
            "position": position,
            "gross_return": gross_strategy_return,
            "transaction_cost": transaction_cost,
            "net_return": net_strategy_return,
        }
    )
    result["pair"] = f"{ticker_y}/{ticker_x}"
    result["sample"] = label
    return result, trade_log


def backtest_portfolio(
    log_prices: pd.DataFrame,
    selected_pairs: pd.DataFrame,
    lookback: int,
    entry_z: float,
    exit_z: float,
    stop_zscore: float,
    max_holding_days: int,
    label: str,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    pair_results = []
    trade_logs = []
    for pair_index, pair_row in selected_pairs.reset_index(drop=True).iterrows():
        pair_result, pair_trade_log = backtest_pair(
            log_prices,
            pair_row,
            lookback=lookback,
            entry_z=entry_z,
            exit_z=exit_z,
            stop_zscore=stop_zscore,
            max_holding_days=max_holding_days,
            label=label,
        )
        pair_result["pair_index"] = pair_index
        pair_results.append(pair_result)
        if not pair_trade_log.empty:
            pair_trade_log["pair_index"] = pair_index
            pair_trade_log["sample"] = label
            trade_logs.append(pair_trade_log)

    all_pair_results = pd.concat(pair_results)
    portfolio_returns = all_pair_results.groupby(level=0)["net_return"].mean()
    portfolio_returns.name = "portfolio_net_return"
    portfolio_trade_log = pd.concat(trade_logs, ignore_index=True) if trade_logs else pd.DataFrame()
    return portfolio_returns, all_pair_results, portfolio_trade_log


def select_top_pairs(cointegration_table: pd.DataFrame, coint_threshold: float) -> pd.DataFrame:
    selected = cointegration_table[
        (cointegration_table["coint_pvalue"] <= coint_threshold)
        & (cointegration_table["adf_pvalue"] <= ADF_PVALUE_THRESHOLD)
        & (cointegration_table["spread_std"] > 0)
    ].sort_values(["coint_pvalue", "adf_pvalue"])
    return selected.head(TOP_N_PAIRS).copy()


def optimise_parameters(log_train_prices: pd.DataFrame, cointegration_table: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for coint_threshold in COINTEGRATION_PVALUE_GRID:
        selected_pairs = select_top_pairs(cointegration_table, coint_threshold)
        if selected_pairs.empty:
            continue
        for lookback in LOOKBACK_GRID:
            for entry_z in ENTRY_GRID:
                for exit_z in EXIT_GRID:
                    if exit_z >= entry_z:
                        continue
                    for stop_zscore in STOP_ZSCORE_GRID:
                        if stop_zscore <= entry_z:
                            continue
                        for max_holding_days in MAX_HOLDING_GRID:
                            returns, _, trades = backtest_portfolio(
                                log_train_prices,
                                selected_pairs,
                                lookback=lookback,
                                entry_z=entry_z,
                                exit_z=exit_z,
                                stop_zscore=stop_zscore,
                                max_holding_days=max_holding_days,
                                label="train",
                            )
                            metrics = performance_metrics(returns, trades, "train")
                            metrics.update(
                                {
                                    "cointegration_pvalue_threshold": coint_threshold,
                                    "selected_pair_count": len(selected_pairs),
                                    "lookback": lookback,
                                    "entry_z": entry_z,
                                    "exit_z": exit_z,
                                    "stop_zscore": stop_zscore,
                                    "max_holding_days": max_holding_days,
                                }
                            )
                            rows.append(metrics)
    if not rows:
        raise ValueError("The parameter grid produced no valid pair portfolio backtests.")
    return pd.DataFrame(rows).sort_values("sharpe_ratio", ascending=False).reset_index(drop=True)


def plot_equity_curves(test_pair_results: pd.DataFrame, test_returns: pd.Series) -> None:
    pair_returns = test_pair_results.pivot_table(
        index=test_pair_results.index,
        columns="pair",
        values="net_return",
        aggfunc="first",
    ).fillna(0)
    pair_equity = (1 + pair_returns).cumprod()
    pair_equity.to_csv(TABLES_DIR / "selected_pair_cumulative_returns.csv")
    portfolio_equity = (1 + test_returns.fillna(0)).cumprod()

    fig, ax = plt.subplots(figsize=(12, 6))
    for column in pair_equity.columns:
        ax.plot(pair_equity.index, pair_equity[column], linewidth=1, alpha=0.7, label=column)
    ax.plot(portfolio_equity.index, portfolio_equity.values, color="black", linewidth=2.2, label="Top-N portfolio")
    ax.set_title("Cumulative Returns for All Top-N Selected Pairs")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative equity")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "all_selected_pair_cumulative_returns.png", dpi=160)
    plt.close(fig)

    drawdown = portfolio_equity / portfolio_equity.cummax() - 1
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(portfolio_equity.index, portfolio_equity.values, color="black")
    ax.set_title("Top-N Pair Portfolio Equity Curve")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative equity")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "top_n_portfolio_equity_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(drawdown.index, drawdown.values, 0, color="tab:red", alpha=0.35)
    ax.set_title("Top-N Pair Portfolio Drawdown")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "top_n_portfolio_drawdown.png", dpi=160)
    plt.close(fig)


def write_summary(
    universe_source: str,
    tickers_requested: int,
    prices: pd.DataFrame,
    cointegration_table: pd.DataFrame,
    selected_pairs: pd.DataFrame,
    performance_table: pd.DataFrame,
    elapsed_seconds: float,
) -> None:
    summary = pd.DataFrame(
        [
            {
                "universe_source": universe_source,
                "requested_ticker_count": tickers_requested,
                "usable_ticker_count_after_cleaning": prices.shape[1],
                "price_observations": prices.shape[0],
                "tested_pairs": len(cointegration_table),
                "raw_5pct_pair_count": int(cointegration_table["passes_raw_5pct"].sum()),
                "bh_10pct_pair_count": int(cointegration_table["passes_bh_10pct"].sum()),
                "top_n_pair_count": len(selected_pairs),
                "max_tickers_cap_used": MAX_TICKERS if MAX_TICKERS is not None else "",
                "pair_test_limit_used": MAX_PAIR_TESTS if MAX_PAIR_TESTS is not None else "",
                "runtime_seconds": round(elapsed_seconds, 3),
            }
        ]
    )
    summary.to_csv(TABLES_DIR / "full_sp500_summary.csv", index=False)

    test_row = performance_table[performance_table["sample"] == "test"].iloc[0]
    lines = [
        "# Full S&P 500 Pairs Trading Summary",
        "",
        f"Universe source: {universe_source}.",
        f"Requested ticker count: {tickers_requested}.",
        f"Usable ticker count after cleaning: {prices.shape[1]}.",
        f"Tested pairs: {len(cointegration_table)}.",
        f"Top-N portfolio pair count: {len(selected_pairs)}.",
        f"Test annualized return: {test_row['annualized_return']:.6f}.",
        f"Test Sharpe ratio: {test_row['sharpe_ratio']:.6f}.",
        f"Test max drawdown: {test_row['max_drawdown']:.6f}.",
        "",
        "Parameter optimisation includes lookback, entry z-score, exit z-score, stop-loss z-score, maximum holding days, and cointegration p-value threshold.",
        "",
    ]
    if MAX_TICKERS is not None or MAX_PAIR_TESTS is not None:
        lines.extend(
            [
                "Important execution note:",
                "",
                "This run used an explicit environment cap or pair-test limit and must not be reported as a full uncapped S&P 500 result.",
                "",
            ]
        )
    (TABLES_DIR / "full_sp500_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    for path in [DATA_RAW_DIR, DATA_PROCESSED_DIR, FIGURES_DIR, TABLES_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    configure_yfinance_cache()
    start = time.perf_counter()

    tickers, universe_source = load_sp500_universe()
    pd.Series(tickers, name="ticker").to_csv(TABLES_DIR / "sp500_universe_used.csv", index=False)
    print(f"Universe source: {universe_source}")
    print(f"Ticker count requested: {len(tickers)}")

    prices = download_price_panel(tickers)
    train_prices = prices.loc[prices.index <= TRAIN_END_DATE].copy()
    test_prices = prices.loc[prices.index > TRAIN_END_DATE].copy()
    if len(train_prices) < MIN_TRAIN_OBSERVATIONS:
        raise ValueError(f"Training sample is too short: {len(train_prices)} rows.")
    if len(test_prices) < MIN_TEST_OBSERVATIONS:
        raise ValueError(f"Test sample is too short: {len(test_prices)} rows.")

    log_train_prices = np.log(train_prices)
    log_test_prices = np.log(test_prices)
    cointegration_table, failure_table = compute_cointegration_table(log_train_prices)
    cointegration_table.to_csv(TABLES_DIR / "cointegration_table.csv.gz", index=False)
    failure_table.to_csv(TABLES_DIR / "pair_test_failures.csv", index=False)

    optimisation_table = optimise_parameters(log_train_prices, cointegration_table)
    optimisation_table.to_csv(TABLES_DIR / "parameter_optimisation.csv", index=False)
    best = optimisation_table.iloc[0]
    selected_pairs = select_top_pairs(cointegration_table, float(best["cointegration_pvalue_threshold"]))
    selected_pairs.to_csv(TABLES_DIR / "selected_top_n_pairs.csv", index=False)

    best_parameters = {
        "lookback": int(best["lookback"]),
        "entry_z": float(best["entry_z"]),
        "exit_z": float(best["exit_z"]),
        "stop_zscore": float(best["stop_zscore"]),
        "max_holding_days": int(best["max_holding_days"]),
    }

    train_returns, train_pair_results, train_trade_log = backtest_portfolio(
        log_train_prices, selected_pairs, label="train", **best_parameters
    )
    test_returns, test_pair_results, test_trade_log = backtest_portfolio(
        log_test_prices, selected_pairs, label="test", **best_parameters
    )

    performance_table = pd.DataFrame(
        [
            performance_metrics(train_returns, train_trade_log, "train"),
            performance_metrics(test_returns, test_trade_log, "test"),
        ]
    )
    for key, value in best_parameters.items():
        performance_table[key] = value
    performance_table["cointegration_pvalue_threshold"] = float(best["cointegration_pvalue_threshold"])
    performance_table["top_n_pairs"] = len(selected_pairs)
    performance_table.to_csv(TABLES_DIR / "top_n_portfolio_performance.csv", index=False)

    all_trades = pd.concat([train_trade_log, test_trade_log], ignore_index=True)
    all_trades.to_csv(TABLES_DIR / "trade_log.csv", index=False)
    train_pair_results.to_csv(TABLES_DIR / "train_pair_daily_results.csv")
    test_pair_results.to_csv(TABLES_DIR / "test_pair_daily_results.csv")
    plot_equity_curves(test_pair_results, test_returns)

    elapsed = time.perf_counter() - start
    write_summary(
        universe_source=universe_source,
        tickers_requested=len(tickers),
        prices=prices,
        cointegration_table=cointegration_table,
        selected_pairs=selected_pairs,
        performance_table=performance_table,
        elapsed_seconds=elapsed,
    )
    print(f"pairs trading completed in {elapsed:.1f} seconds.")


if __name__ == "__main__":
    main()
