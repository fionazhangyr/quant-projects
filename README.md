# Quant Projects

Three quantitative-finance projects, each in its own folder. They share the same layout
(`data/`, `notebooks/`, `src/`, `outputs/`, `reports/`, `README.md`,
`requirements.txt`), and each ships executed notebooks, the figures and tables they
produce, and a short written report. Each project has its own virtual environment and
`requirements.txt`.

| Project | Focus | Key methods |
|---|---|---|
| [`pairs_trading_strategy/`](pairs_trading_strategy/) | Statistical arbitrage on S&P 500 pairs | Engle-Granger cointegration, z-score mean reversion, parameter optimisation, transaction-cost stress, walk-forward validation |
| [`gradient_boosting/`](gradient_boosting/) | Home Credit Default Risk (Kaggle), ROC-AUC ranking | LightGBM/XGBoost/CatBoost against logistic regression and random forest, cross-validation, Optuna tuning, SHAP, calibration |
| [`fama_french_factor_models/`](fama_french_factor_models/) | Asset-pricing replication and a factor strategy | CAPM/FF3/FF5/Carhart regressions, HAC inference, cross-sectional momentum long-short backtest |

## Getting started

Pick a project, create its environment, and run the notebooks top to bottom:

```bash
cd pairs_trading_strategy          # or gradient_boosting / fama_french_factor_models
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then open the notebooks in `notebooks/` and select the project's `.venv` kernel. Each
project's `README.md` covers how to get the data, and `reports/report.md` writes up the
findings.

## Data

The datasets are pulled at run time and are not committed to the repo (yfinance, the
Kenneth French Data Library, and the Kaggle Home Credit competition). Each project's
`data/README.md` explains how to obtain them. The small redistributable inputs, namely
the Kenneth French factor files and the ticker universes, are committed where it makes
sense.

## What the conclusions say

These are research exercises, not trading systems. The pairs and factor strategies are
written up that way on purpose, and the credit model is a ranking model rather than a
calibrated-probability one. A lot of the work is in the robustness checks (multiple-testing
correction, transaction-cost stress, out-of-sample and walk-forward tests, calibration),
and those checks are where the interesting negative results show up.
