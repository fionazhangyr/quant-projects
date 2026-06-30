# Data

This folder holds the raw and processed data for the project. The data is **not
committed to the repository** because it is downloaded from public sources at run
time. The notebooks and scripts create these folders automatically and fail with a
clear message if the data is unavailable.

```text
data/
  raw/          # downloaded inputs (S&P 500 ticker list, raw price panel)
  processed/    # cleaned adjusted-close price panel used by the analysis
```

## How to obtain the data

- **S&P 500 universe**: read from Wikipedia via `pandas.read_html`, or supplied as a
  local `data/raw/sp500_tickers.csv` file (one ticker per row, committed here).
- **Historical prices**: downloaded from Yahoo Finance via the `yfinance` package.

Internet access is required for the first run. After the first run, the cleaned price
panel is cached under `data/processed/` so the analysis can be re-run offline.
