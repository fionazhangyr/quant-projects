# Pairs Trading Strategy (Cointegration)

A statistical-arbitrage workflow on S&P 500 stocks. It screens for cointegrated pairs,
builds spread and z-score mean-reversion signals, optimises the parameters on a training
sample, and then evaluates the chosen rules out of sample with transaction costs,
a multiple-testing correction, and walk-forward validation.

## Project objective

Build a pairs trading strategy and put it through the checks that usually decide whether
something like this is real. One of the more useful results here is a negative one: no pair
survives the multiple-testing correction.

## Data

Data is downloaded at run time and is **not committed** (see [`data/README.md`](data/README.md)):

- **S&P 500 universe** from Wikipedia via `pandas.read_html`, or a local
  `data/raw/sp500_tickers.csv`.
- **Historical prices** from Yahoo Finance via `yfinance`.

## Environment setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Folder structure

```text
pairs_trading_strategy/
  data/         # raw + processed data (downloaded at run time; not committed)
  notebooks/    # 01 main analysis, 02 robustness diagnostics
  src/          # reusable scripts (full-universe run, correlation analysis)
  outputs/      # figures, tables, trades, and extended-run results
  reports/      # written report
  README.md
  requirements.txt
```

## How to run

1. Open `notebooks/01_pairs_trading_strategy.ipynb`, select the project kernel, and run it
   top to bottom. It downloads and cleans prices, screens for cointegrated pairs, optimises
   the parameters on the training period, and backtests out of sample with costs. The
   `PAIRS_MAX_TICKERS` environment variable caps the universe for a quick run; the committed
   results use `PAIRS_MAX_TICKERS=60`, which leaves 40 usable tickers after cleaning.
2. Run `notebooks/02_pairs_trading_strategy_diagnostics.ipynb` for the robustness work
   (Benjamini-Hochberg multiple-testing adjustment, transaction-cost stress, walk-forward).
3. For the full uncapped S&P 500 run (502 requested tickers, 472 usable after cleaning,
   111,156 tested pairs), run `python src/full_sp500_parameter_portfolio.py`. That script also
   optimises the cointegration p-value threshold, the stop-loss, and the maximum holding
   period, and builds a Top-N pair portfolio.
4. `python src/correlation_vs_cointegration.py` reproduces the correlation-vs-cointegration
   analysis (it reads the full-universe price panel).

## Outputs

`outputs/` is organised as:

- `figures/`, `tables/`, `trades/`: the main backtest results from notebook 01
  (cointegration table, in-sample and out-of-sample performance metrics with average trade
  return, sensitivity analysis, trade log, spread/z-score, equity, drawdown, and the
  correlation-vs-cointegration analysis).
- `diagnostics/`: the robustness checks from notebook 02 (Benjamini-Hochberg multiple
  testing, transaction-cost stress, walk-forward results).
- `full_universe/`: the full uncapped S&P 500 run (cointegration table over 111,156 pairs in
  `cointegration_table.csv.gz`, parameter optimisation, the Top-N portfolio, per-pair
  cumulative returns).

## Key findings

- High correlation does **not** imply cointegration. The Spearman correlation between
  absolute return correlation and the cointegration p-value is about -0.06.
- Almost nothing survives the Benjamini-Hochberg 10% correction: none of the 780 pairs in
  the 60-ticker validation, and only 11 of the 111,156 pairs in the full-universe run. The
  selected pairs are illustrative rather than validated.
- The small in-sample edge erodes once realistic transaction costs are applied, and it is
  unstable from year to year in the walk-forward.

So this is a complete, careful research and backtesting workflow, not a deployable
statistical-arbitrage strategy. See [`reports/report.md`](reports/report.md) for the details.

## Limitations

The S&P 500 constituent list is taken as of the download date, which introduces
survivorship bias; this is not a point-in-time membership study. Cointegration screening runs
a large number of tests, so any candidate needs out-of-sample validation before it means
much.
