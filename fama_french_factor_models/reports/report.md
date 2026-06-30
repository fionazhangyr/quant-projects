# Fama-French Multi-Factor Model and Factor Strategy: Report

## Objective

This project runs a Fama-French asset-pricing workflow (Stage 1) and then a couple of factor
strategies (Stage 2). Stage 1 estimates CAPM, Fama-French 3-factor, Fama-French 5-factor, and
Carhart 4-factor exposures for a transparent asset universe. Stage 2 designs factor strategies
and tests whether they actually have investment value. Throughout, the report keeps the
model-explanation question separate from the strategy-performance question.

## Data and alignment

The workflow uses the Kenneth French factor returns (committed under `data/raw/`) and Yahoo
Finance asset prices (downloaded at run time). The asset and factor returns are aligned by
date, and the factor returns are converted from percent to decimal units before the regressions.

## Stage 1: CAPM / FF3 / FF5 / Carhart replication

The regression tables are saved in `outputs/tables/capm_regression_table.csv`,
`ff3_regression_table.csv`, `ff5_regression_table.csv`, and `model_comparison_table.csv`
(12 ETF rows each), with a Carhart 4-factor (UMD) table over 465 individual stocks in
`outputs/momentum_factor/tables/carhart_umd_regression_table.csv`. Each row reports the alpha,
its t-stat and p-value, the per-factor betas with their t-stats and p-values, the R-squared, and
the observation count.

The mean explanatory fit improves as factors are added: CAPM R-squared around 0.596, then FF3
around 0.672, then FF5 around 0.684. The extra factors improve the fit, which is not the same as
producing a profitable strategy.

## Regression inference and multiple testing

The HAC/Newey-West alpha inference (`src/hac_inference.py`, outputs in `outputs/diagnostics/`,
`maxlags = 5`) reports the OLS and HAC alpha standard errors and p-values side by side. The
multiple-testing results (`outputs/diagnostics/tables/alpha_multiple_testing.csv` and the HAC
tables) line up: at most one or two alphas pass the raw 5% test, and none pass Benjamini-Hochberg
at 10% (the minimum q-value is around 0.30). After correction, there is no significant stock or
ETF alpha to claim.

## Rolling exposures

The rolling FF3 exposures and the FF5 exposure heatmap
(`outputs/figures/rolling_exposures.png`, `factor_exposure_heatmap.png`,
`outputs/tables/rolling_exposures.csv`), together with the beta-instability diagnostic
(`outputs/diagnostics/figures/market_beta_instability.png`), show that the factor exposures
move around over time. That is a useful asset-pricing observation, and it is separate from
whether a strategy is profitable.

## Stage 2: factor strategies

Two strategies are evaluated.

1. **Rolling-alpha long-short on ETFs** (notebook 01,
   `outputs/tables/long_short_performance.csv`,
   `outputs/figures/long_short_equity_curve.png`): annualised return around -2.9%, Sharpe around
   -0.12, max drawdown around -57.5%, average monthly turnover around 1.49. Over the same window
   SPY returns about 15.3% (Sharpe about 0.86), so the strategy underperforms SPY.

2. **Cross-sectional momentum factor** (`src/cross_sectional_momentum_carhart.py`,
   `outputs/momentum_factor/`): a genuine stock-level factor that sorts 465 stocks on trailing
   returns into long/short deciles with monthly rebalancing.
   `outputs/momentum_factor/tables/cross_sectional_momentum_performance.csv` reports a weak
   standalone result (Sharpe around -0.07, max drawdown around -50.5%).

### Is the factor just repackaged momentum?

Yes. The constructed factor correlates about 0.88 with the Kenneth French UMD factor, and a
Carhart regression gives an R-squared around 0.80 with a UMD beta around 1.15
(`outputs/momentum_factor/tables/constructed_momentum_vs_umd_correlation.csv`,
`constructed_momentum_factor_regression.csv`). It is essentially repackaged momentum.

### Does the factor work out of sample?

No. Splitting the factor's return series in half
(`src/momentum_factor_oos.py`, `outputs/momentum_factor/tables/momentum_factor_oos_split.csv`)
shows the Sharpe ratio dropping from about 0.10 in-sample (first half) to about 0.00 out of
sample (second half).

## Transaction cost and yearly robustness

There are two cost-stress checks, one per strategy. For the rolling-alpha ETF strategy,
`outputs/diagnostics/tables/strategy_cost_stress.csv` shows performance getting worse as costs
rise; at 50 bps it reaches a Sharpe around -0.35. For the cross-sectional momentum factor,
`outputs/momentum_factor/tables/momentum_factor_cost_stress.csv` (figure
`outputs/momentum_factor/figures/momentum_factor_cost_stress.png`) sweeps 0 to 50 bps: the factor
Sharpe is already negative before costs (about -0.04 at 0 bps, -0.07 at the baseline 5 bps) and
falls to about -0.31 at 50 bps. The momentum factor does not make money even gross of costs, and
costs only deepen the loss. The yearly performance
(`outputs/diagnostics/tables/yearly_strategy_performance.csv`) is unstable, with some strongly
negative years.

## Sector robustness

`src/cross_sectional_momentum_carhart.py` also rebuilds the long/short momentum factor inside each
GICS sector and compares the per-sector Sharpe ratios, which checks whether the momentum effect is
broad-based or concentrated in a handful of sectors. This needs the constituent sector labels, so
the script writes `outputs/momentum_factor/tables/sector_robustness.csv` and
`outputs/momentum_factor/figures/sector_robustness.png` whenever a sector mapping is available,
either from the live constituent list or from a `data/raw/sp500_sectors.csv` (ticker, sector)
dropped in for an offline run.

## Conclusion

The Fama-French regression and factor-exposure analysis is a solid empirical asset-pricing
exercise: the multi-factor models explain returns better than CAPM, but no alpha survives the
multiple-testing correction. The factor strategies do not show investment value: the
rolling-alpha rule underperforms SPY, and the cross-sectional momentum factor is essentially
repackaged UMD with no out-of-sample edge. Read it as factor research, not as a successful
trading strategy.
