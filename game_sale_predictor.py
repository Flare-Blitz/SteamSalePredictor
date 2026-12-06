"""Takes the name of a game, fetches the game metadata, and predicts its sales."""

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import joblib
import pandas as pd

from CompileDataset.FetchGameMetadata.fetch_game_metadata import (
    SteamAppDetailsClient,
    normalize_game,
)
from CompileDataset.FetchSaleHistory.fetch_sale_data import ITADClient
from MachineLearning.CreateDataset.create_dataset import calculate_game_data


PROJECT_ROOT = Path(__file__).resolve().parent
GAME_LIST_PATH = PROJECT_ROOT / "CompileDataset" / "CreateGameList" / "grouped_sample.csv"
MODEL_PATH = (
    PROJECT_ROOT
    / "MachineLearning"
    / "ModelRunning"
    / "xgboost_regressor_charges.pkl"
)
STEAM_STORE_SEARCH_URL = "https://store.steampowered.com/api/storesearch/"
REQUEST_TIMEOUT_SECONDS = 15


@dataclass(frozen=True)
class SalePrediction:
    predicted_interval_days: float
    current_date: date
    previous_sale_end: date | None
    expected_sale_date: date | None
    expected_days_remaining: float | None


def _find_app_id(game_name: str) -> int:
    """Find a Steam app ID by searching the Steam store."""
    game_name = game_name.strip()
    query = urlencode({"term": game_name, "l": "english", "cc": "us"})
    request = Request(
        f"{STEAM_STORE_SEARCH_URL}?{query}",
        headers={"User-Agent": "SteamSalePredictor/1.0"},
    )
    # Find all games that match the search term
    with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        payload = json.loads(response.read().decode("utf-8"))
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items:
        raise LookupError(f"No Steam app found for game {game_name!r}")

    exact_match = next(
        (
            item
            for item in items
            if isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and item["name"].casefold() == game_name.casefold()
        ),
        None,
    )
    if exact_match is None:
        print(f"No exact match found for {game_name!r}, using first result instead.")
    result = exact_match or items[0]
    app_id = result.get("id") if isinstance(result, dict) else None
    name = result.get("name") if isinstance(result, dict) else None
    if isinstance(app_id, bool) or not isinstance(app_id, int) or app_id <= 0:
        raise ValueError(f"Steam returned an invalid app ID for {game_name!r}")
    print(f"Selected Steam app ID {app_id} for game {name}")
    return app_id


def _parse_sale_timestamp(sale: dict[str, Any]) -> datetime | None:
    timestamp = sale.get("timestamp")
    if not isinstance(timestamp, str):
        return None
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _sale_timestamp(sale: dict[str, Any]) -> float:
    """Convert a sale timestamp to a sortable value, placing invalid dates last."""
    parsed = _parse_sale_timestamp(sale)
    return parsed.timestamp() if parsed is not None else float("-inf")


def _discount_cut(sale: dict[str, Any]) -> float | None:
    deal = sale.get("deal")
    if not isinstance(deal, dict):
        return None
    cut = deal.get("cut")
    if isinstance(cut, bool) or not isinstance(cut, (int, float)):
        return None
    return float(cut)


def _latest_sale_end_date(sale_history: list[dict[str, Any]]) -> date | None:
    """Find the most recent known end of a discount of at least 20%."""
    for sale_index, sale in enumerate(sale_history):
        cut = _discount_cut(sale)
        if cut is None or cut < 20:
            continue

        for end_index in range(sale_index - 1, -1, -1):
            ending_cut = _discount_cut(sale_history[end_index])
            if ending_cut is None:
                break
            if ending_cut < 20:
                ended_at = _parse_sale_timestamp(sale_history[end_index])
                return ended_at.date() if ended_at is not None else None
    return None


def _publisher_game_count(app_id: int) -> int | None:
    """Look up publisher counts available in the local game sample."""
    games = pd.read_csv(
        GAME_LIST_PATH,
        usecols=["app_id", "publisher_game_count"],
    )
    matching_rows = games.loc[games["app_id"] == app_id, "publisher_game_count"]
    return int(matching_rows.iloc[0]) if not matching_rows.empty else None


def predict_sale_details(game_name: str) -> SalePrediction:
    """Predict the next sale interval and calculate remaining days from now."""
    if not game_name.strip():
        raise ValueError("game_name cannot be empty")

    app_id = _find_app_id(game_name)
    metadata_data, metadata_error = SteamAppDetailsClient().fetch(app_id)
    if metadata_error is not None or metadata_data is None:
        raise RuntimeError(
            f"Unable to fetch metadata for Steam app {app_id}: "
            f"{metadata_error or 'no metadata returned'}"
        )
    metadata = normalize_game(
        app_id,
        _publisher_game_count(app_id),
        metadata_data,
    )

    itad_client = ITADClient()
    itad_game_id = itad_client.get_id_from_steam_game_id(app_id)
    if itad_game_id is None:
        raise LookupError(f"No IsThereAnyDeal game found for Steam app {app_id}")
    sale_history = itad_client.get_price_history(itad_game_id)
    sale_history.sort(key=_sale_timestamp, reverse=True)

    sale_summaries = calculate_game_data(
        pd.Series(metadata | {"sale_history": sale_history})
    )
    if not sale_summaries:
        raise LookupError(
            f"No qualifying sale history found for Steam app {app_id}"
        )

    model = joblib.load(MODEL_PATH)
    try:
        feature_columns = model.named_steps["preprocessor"].feature_names_in_
    except (AttributeError, KeyError) as error:
        raise RuntimeError(
            "The saved model has no fitted preprocessor. Rerun the final "
            "cell in model_testing.ipynb to regenerate it."
        ) from error
    model_input = pd.DataFrame([sale_summaries[0]]).reindex(
        columns=feature_columns
    )
    predicted_interval_days = float(model.predict(model_input)[0])
    current_date = date.today()
    previous_sale_end = _latest_sale_end_date(sale_history)

    if previous_sale_end is None:
        expected_sale_date = None
        expected_days_remaining = None
    else:
        expected_sale_date = previous_sale_end + timedelta(
            days=predicted_interval_days
        )
        elapsed_days = (current_date - previous_sale_end).days
        expected_days_remaining = predicted_interval_days - elapsed_days

    return SalePrediction(
        predicted_interval_days=predicted_interval_days,
        current_date=current_date,
        previous_sale_end=previous_sale_end,
        expected_sale_date=expected_sale_date,
        expected_days_remaining=expected_days_remaining,
    )


def predict_sale(game_name: str) -> float:
    """Return the model's predicted interval in days."""
    return predict_sale_details(game_name).predicted_interval_days


if __name__ == "__main__":
    game_name = input("Enter the name of the game: ")
    try:
        prediction = predict_sale_details(game_name)
        print(f"Current date: {prediction.current_date.isoformat()}")
        if prediction.previous_sale_end is None:
            print("Previous sale ended: unavailable")
            print("Expected days remaining: unavailable")
        else:
            print(f"Previous sale ended: {prediction.previous_sale_end.isoformat()}")
            if (
                prediction.expected_sale_date is not None
                and prediction.expected_days_remaining is not None
            ):
                print(f"Expected sale date: {prediction.expected_sale_date.isoformat()}")
                print(f"Predicted interval: {prediction.predicted_interval_days:.1f} days")
                if prediction.expected_days_remaining >= 0:
                    print(
                        "Expected days remaining: "
                        f"{prediction.expected_days_remaining:.1f}"
                    )
                else:
                    print(
                        "Expected sale date was "
                        f"{abs(prediction.expected_days_remaining):.1f} days ago"
                    )
            else:
                print("Expected sale date and remaining days: unavailable")
    except LookupError as error:
        print(error)
