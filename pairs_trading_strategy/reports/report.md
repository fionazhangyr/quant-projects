# Pairs Trading Strategy: Report

## Objective

This project builds a pairs trading workflow around cointegration among S&P 500 stocks. It
screens candidate pairs, estimates hedge ratios, builds spread and z-score signals, backtests
mean-reversion trades, and then checks whether the apparent strategy survives multiple-testing,
transaction-cost, and walk-forward tests. The point is to follow the evidence rather than to
land on a profitable strategy.

## Data and universe

The workflow uses S&P 500 tickers and Yahoo Finance adjusted-close prices. The committed
validation results were run with `PAIRS_MAX_TICKERS=60`; after the price-history and cleaning
filters, the processed panel has 40 usable tickers, which gives 780 tested pairs.

The full-universe run (`src/full_sp500_parameter_portfolio.py`, results in
`outputs/full_universe/`) reads 502 S&P 500 tickers and a Yahoo Finance panel covering
2018-2024. After a 10% missingness filter, 472 stocks remain usable, giving 111,156 tested
pairs. This is a current-constituent universe, so it still carries survivorship bias and is not
a point-in-time membership study.

## Pair selection methodology

Candidate pairs are screened on log prices. For each pair the workflow estimates a linear hedge
ratio, builds the spread, and runs the Engle-Granger cointegration test plus an ADF test on the
spread. The candidate table (`outputs/tables/cointegration_table.csv`, with the full-universe
version in `outputs/full_universe/tables/cointegration_table.csv.gz`) records `coint_stat`,
`coint_pvalue`, `adf_stat`, `adf_pvalue`, the intercept, the hedge ratio, the spread statistics,
and the half-life. The smallest raw cointegration p-value in the full-universe screen is around
1.5e-06.

## Does high correlation imply cointegration?

A separate analysis (`src/correlation_vs_cointegration.py`;
`outputs/figures/correlation_vs_cointegration.png`;
`outputs/tables/correlation_vs_cointegration.csv`) lines up each tested pair's daily-return
correlation against its cointegration p-value across all 111,156 full-universe pairs.

The relationship is basically flat. The Spearman correlation between absolute return
correlation and the cointegration p-value is only about -0.06, and the share of pairs that pass
the raw 5% cointegration test stays in a narrow 4-10% band across every correlation bucket.
Several of the most correlated pairs fail cointegration outright, for instance UDR/EQR
(corr 0.93, p = 0.38), REG/FRT (corr 0.93, p = 0.91), and LRCX/AMAT (corr 0.92, p = 0.48). So
high correlation does not imply cointegration: correlation measures short-term co-movement of
returns, whereas cointegration needs a stationary long-run spread between price levels.

## Multiple-testing correction

The Benjamini-Hochberg results are in
`outputs/diagnostics/tables/multiple_testing_adjustment.csv` and
`outputs/diagnostics/tables/multiple_testing_summary.csv`. In the executed 60-ticker
validation, 780 pairs are tested, 28 pass the raw 5% test, and 0 pass Benjamini-Hochberg at
10%. The full S&P 500 screen tells the same story: only 11 of the 111,156 tested pairs pass
Benjamini-Hochberg at 10% (`outputs/full_universe/tables/full_sp500_summary.csv`), a tiny
fraction. After correction, no pair should be called statistically validated, so the selected
pairs are illustrative.

## Backtest design and parameter optimisation

The backtest enters a long or short spread position when the z-score moves past the entry
threshold, and exits on mean reversion, a stop-loss, or a maximum holding period. All of the
parameters the brief asks about are optimised: the lookback window, the entry z-score, the exit
z-score, the stop-loss z-score, the maximum holding period, and (in the full-universe run) the
cointegration p-value threshold. Transaction cost is treated as a stress variable rather than
something to tune. The sensitivity results are in `outputs/tables/sensitivity_analysis.csv`
(27 combinations) and `outputs/full_universe/tables/parameter_optimisation.csv`
(729 combinations).

## Performance

Out-of-sample (test) performance of the committed run
(`outputs/tables/performance_metrics.csv`):

- Annualised return around 2.19%, volatility around 5.97%, Sharpe around 0.37, max drawdown
  around -4.81%.
- 17 test trades; average trade return around 0.79% (train around 3.27%); win rate around 65%.

The training Sharpe (around 1.65) is far above the test Sharpe (around 0.37), which is a clear
sign the in-sample edge does not carry over. The optimised Top-N full-universe portfolio is
also weak out of sample (Sharpe around 0.04).

## Transaction-cost sensitivity

`outputs/diagnostics/tables/transaction_cost_stress.csv` sweeps 0, 5, 10, 20, and 50 bps. At
50 bps the test-period annualised return turns negative (about -0.48%, Sharpe about -0.08). The
strategy should not be described as profitable once realistic costs are applied.

## Walk-forward / out-of-sample evidence

`outputs/diagnostics/tables/walk_forward_results.csv` shows unstable year-to-year behaviour:
the Sharpe is around 1.55 in 2021, 0.69 in 2022, -0.28 in 2023, and -0.12 in 2024. The
deterioration in 2023-2024 is the important negative result.

## Conclusion

The project runs the full pairs trading workflow end to end: data collection and cleaning,
cointegration screening, the correlation-vs-cointegration diagnostic, z-score signal
construction, parameter optimisation, sensitivity analysis, transaction-cost stress, the
multiple-testing correction, and walk-forward validation. What it does not show is a robust or
tradeable strategy: almost nothing survives the multiple-testing correction (0 of 780 in the
validation run, 11 of 111,156 across the full universe), the small in-sample edge erodes under
realistic costs, and the later walk-forward years are negative. Read it as a careful piece of
research rather than as a deployable strategy.
