# Data

This folder holds the Kaggle **Home Credit Default Risk** dataset. The data is **not
committed to the repository** because of its size and the competition's terms. The
notebook stops with a clear `FileNotFoundError` (listing the missing files) if the data
is not present.

```text
data/
  raw/
    home-credit-default-risk/
      application_train.csv
      application_test.csv
      bureau.csv
      bureau_balance.csv
      previous_application.csv
      POS_CASH_balance.csv
      installments_payments.csv
      credit_card_balance.csv
```

## How to obtain the data

Download the competition files from Kaggle and unzip them into
`data/raw/home-credit-default-risk/`:

- Web: https://www.kaggle.com/competitions/home-credit-default-risk/data
- Kaggle CLI (requires an API token configured):

  ```bash
  kaggle competitions download -c home-credit-default-risk -p data/raw/home-credit-default-risk
  unzip data/raw/home-credit-default-risk/home-credit-default-risk.zip -d data/raw/home-credit-default-risk
  ```

`HomeCredit_columns_description.csv` is optional.
