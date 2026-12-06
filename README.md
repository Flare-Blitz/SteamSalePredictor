# SteamSalePredictor

This project collects Steam game metadata and sale history, builds a training
dataset, and trains a regression model to estimate how many days pass between
qualifying sales. The prediction workflow can also estimate when a searched
Steam game may go on sale again.

## Use the predictor

From the repository root, run:

```bash
python game_sale_predictor.py
```

Enter a game's name when prompted. The program searches the Steam store, fetches
the game's current metadata and IsThereAnyDeal sale history, and prints the
predicted sale interval and (when a previous sale end is available) an expected
sale date and days remaining. If the expected date has already passed, it
reports how many days ago it was. When there is no exact Steam search match,
the first search result is used, so check the selected app ID printed in the
terminal.

The predictor can also be called from Python:

```python
from game_sale_predictor import predict_sale, predict_sale_details

# The predicted interval between sales, in days.
interval_days = predict_sale("Hollow Knight")
print(interval_days)

# Detailed information, including the previous sale end and expected date.
details = predict_sale_details("Hollow Knight")
print(details.expected_sale_date)
print(details.expected_days_remaining)
```

`predict_sale()` returns the predicted interval in days. The detailed function
returns a `SalePrediction` with `predicted_interval_days`, `current_date`,
`previous_sale_end`, `expected_sale_date`, and `expected_days_remaining`.
Expected date and days remaining are `None` when a previous qualifying sale end
cannot be found.

### Predictor requirements

The predictor needs:

- The model artifact at
  `MachineLearning/ModelRunning/xgboost_regressor_charges.pkl`.
- The sample game list at `CompileDataset/CreateGameList/grouped_sample.csv`,
  used to look up publisher game counts for sampled games.
- An IsThereAnyDeal API key in the root `.env` file. Copy `.env.example` to
  `.env` and set `ITAD_API_KEY` to your key.
- Network access to the Steam Store and IsThereAnyDeal APIs.

The model artifact is created by the model-testing notebook described below.
The `.env` file and large source/generated datasets are local files and are not
included in the repository. If the model or sample file is missing, complete
the corresponding data/model workflow before using the predictor.

## Setup

Use Python 3.10 or later. Create and activate a virtual environment from the
repository root:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

There is not currently a dependency manifest in the repository. Install the
packages used by the data pipeline and predictor with:

```bash
python -m pip install numpy pandas requests python-dotenv joblib scikit-learn xgboost
```

To run `model_testing.ipynb`, also install its notebook and visualization/model
comparison dependencies:

```bash
python -m pip install jupyter matplotlib lightgbm
```

## Project layout

```text
.
├── CompileDataset/
│   ├── CreateGameList/
│   │   ├── compile_game_list.py
│   │   ├── grouped_sample.csv
│   │   └── test_compile_game_list.py
│   ├── FetchGameMetadata/
│   │   ├── fetch_game_metadata.py
│   │   └── game_metadata.json
│   └── FetchSaleHistory/
│       ├── fetch_sale_data.py
│       ├── sale_history.json
│       └── sale_history_example.json
├── GameListDataset/
│   └── steam_games.csv
├── MachineLearning/
│   ├── CreateDataset/
│   │   ├── create_dataset.py
│   │   └── sale_dataset.csv
│   └── ModelRunning/
│       ├── model_testing.ipynb
│       └── xgboost_regressor_charges.pkl
├── game_sale_predictor.py
└── test_game_sale_predictor.py
```

`GameListDataset/steam_games.csv`, `FetchSaleHistory/sale_history.json`, the
trained model, and other generated files may be local or generated artifacts;
their presence and tracking can vary by checkout. The `sale_history_example.json`
file is a small example of the sale-history data format.

## Build the data and model

The stages below run from the repository root unless a different working
directory is specified.

### 1. Prepare the source game list

Download the Steam games CSV from the
[Kaggle Steam Games Dataset](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset)
and place it at `GameListDataset/steam_games.csv`. The source dataset is large
and is not included in this repository.

Generate a diverse, stratified sample of 1,000 games:

```bash
python CompileDataset/CreateGameList/compile_game_list.py
```

The script filters the source data and samples across release-date, price, and
publisher-size groups. It writes `CompileDataset/CreateGameList/grouped_sample.csv`,
which includes Steam app IDs and publisher game counts.

### 2. Fetch Steam metadata

```bash
python CompileDataset/FetchGameMetadata/fetch_game_metadata.py
```

This fetches app details for the sampled games and writes
`CompileDataset/FetchGameMetadata/game_metadata.json`. Requests are spaced to
reduce rate limiting; failed records are retained with a `fetch_error` field,
and free games remain in the output with null price/currency.

### 3. Fetch sale history

Set `ITAD_API_KEY` in `.env`, then run:

```bash
python CompileDataset/FetchSaleHistory/fetch_sale_data.py
```

The script maps each Steam app to an IsThereAnyDeal game and collects Steam
price history for the US from January 1, 2022 onward. It writes
`CompileDataset/FetchSaleHistory/sale_history.json`. This file can be large and
is excluded from version control.

### 4. Create the model dataset

```bash
python MachineLearning/CreateDataset/create_dataset.py
```

This combines the Steam metadata and sale history into
`MachineLearning/CreateDataset/sale_dataset.csv`. It creates one row for each
qualifying sale event (discount of at least 20%), with game metadata and sale
history features. `target_days` is the target interval in days.

### 5. Explore, evaluate, and save the model

Run the notebook with its working directory set to `MachineLearning/ModelRunning`.
For example:

```bash
cd MachineLearning/ModelRunning
jupyter notebook model_testing.ipynb
```

`model_testing.ipynb` reads `../CreateDataset/sale_dataset.csv`. It explores
target and feature distributions, inspects missing values, removes rows without
a price and infrequent category/genre features, then compares several
regressors against baseline models. It groups train/validation/test splits by
`app_id` so a game's rows do not leak across splits, imputes missing numeric
features, evaluates the selected XGBoost model, and plots its results.

Run all cells in order. The final cell saves the fitted preprocessing and
XGBoost estimator together as
`MachineLearning/ModelRunning/xgboost_regressor_charges.pkl`. The predictor
loads this artifact, so rerun the notebook's final cell whenever the model or
dataset changes.

## Tests

Run the project's unit tests from the repository root:

```bash
python -m unittest test_game_sale_predictor CompileDataset.CreateGameList.test_compile_game_list -v
```

The tests cover game-list sampling and the predictor's result and model-input
behavior. They do not make real Steam or IsThereAnyDeal requests.

## Additional scripts and data notes

- `FetchPriceHistory.py` is an earlier, standalone IsThereAnyDeal API helper.
  The main collection workflow uses `CompileDataset/FetchSaleHistory/fetch_sale_data.py`.
- `GameListDataset/steam_games.csv` comes from Kaggle; validate its entries
  before relying on them as Steam metadata.
- `CompileDataset/FetchGameMetadata/fetch_game_metadata.py` uses Steam's
  appdetails endpoint. See the
  [Steam Web API terms](https://steamcommunity.com/dev/apiterms).
- Sale-history collection and live predictions use the
  [IsThereAnyDeal API](https://docs.isthereanydeal.com/).
