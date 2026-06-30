# Fama-French Multi-Factor Model and Factor Strategy

A two-stage equity-research project:

- **Stage 1, replication:** estimate CAPM, Fama-French 3-factor, Fama-French 5-factor, and
  Carhart 4-factor (UMD) regressions and see how well they explain asset returns (alpha,
  betas, t-stats, R-squared, rolling exposures, HAC/Newey-West inference, and a
  multiple-testing correction).
- **Stage 2, factor strategy:** design a factor and backtest a long-short portfolio, looking
  at Sharpe ratio, drawdown, turnover, transaction costs, and robustness.

## Project objective

Connect the academic asset-pricing replication to a practical backtest, and keep the two
questions separate: how well a model *explains* returns is not the same as whether a strategy
built on it *makes money*.

## Data

See [`data/README.md`](data/README.md). The small Kenneth French factor files and the ticker
universe are committed under `data/raw/`; the price and return panels come from Yahoo Finance
at run time and are not committed.

## Environment setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Folder structure

```text
fama_french_factor_models/
  data/         # Kenneth French factors + ticker universe (raw); prices regenerated
  notebooks/    # 01 main analysis, 02 robustness diagnostics
  src/          # reusable scripts (cross-sectional momentum + Carhart, HAC, OOS)
  outputs/      # figures, tables, and extended-run results
  reports/      # written report
  README.md
  requirements.txt
```

## How to run

1. Open `notebooks/01_fama_french_factor_models.ipynb`, select the project kernel, and run it
   top to bottom: load the Kenneth French factors and the asset prices, align the returns, run
   the CAPM/FF3/FF5 regressions, compute rolling exposures, draw the factor charts, and run a
   rolling-alpha long-short strategy against SPY.
2. Run `notebooks/02_fama_french_diagnostics.ipynb` for the robustness diagnostics (alpha
   multiple-testing, rolling-exposure instability, cost stress, calendar-year performance).
3. `python src/cross_sectional_momentum_carhart.py` builds the Stage-2 stock-level
   cross-sectional momentum factor (sort 465 stocks on trailing returns, long/short the
   deciles, rebalance monthly), adds the Carhart 4-factor (UMD) regressions, stresses the
   factor across transaction-cost levels, and (when sector labels are available) compares the
   long/short Sharpe within each GICS sector.
4. `python src/hac_inference.py` adds the HAC/Newey-West alpha inference, and
   `python src/momentum_factor_oos.py` adds the out-of-sample split of the momentum factor.

## Outputs

- `figures/`, `tables/`: the Stage-1 regression tables (CAPM/FF3/FF5), the model comparison,
  rolling exposures, factor cumulative returns, the factor correlation matrix, and the
  rolling-alpha long-short backtest (equity, drawdown, turnover, monthly heatmap, comparison
  against SPY).
- `diagnostics/`: alpha multiple-testing, rolling-exposure instability, cost stress, yearly
  performance, and the HAC/Newey-West alpha inference.
- `momentum_factor/`: the Stage-2 cross-sectional momentum factor (performance, monthly
  returns, the Carhart/UMD regressions, the momentum-vs-UMD correlation, the out-of-sample
  split, the transaction-cost stress, and the within-sector robustness check).

## Key findings

- The multi-factor models explain returns better than CAPM (mean R-squared rises from 0.60
  for CAPM to 0.67 for FF3 to 0.68 for FF5).
- No alpha survives the Benjamini-Hochberg 10% correction, and the HAC inference agrees.
- The constructed momentum factor is about 0.88 correlated with the Kenneth French UMD factor
  (Carhart R-squared about 0.80), so it is essentially repackaged momentum, and its Sharpe
  ratio collapses from about 0.10 in-sample to about 0.00 out of sample.

The regression and factor-exposure analysis holds up; the strategies built on top of it do
**not** show investment value. See [`reports/report.md`](reports/report.md).

## Limitations

The Stage-1 universe is 12 ETFs, and the stock universe is transparent but not a point-in-time
investable universe (so there is survivorship bias). The strategies are factor-research
exercises, not production systems.
