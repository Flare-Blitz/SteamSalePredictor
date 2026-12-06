"""Tests for the game sale prediction workflow."""

import json
import unittest
from datetime import date
from unittest.mock import MagicMock, Mock, patch

import pandas as pd

import game_sale_predictor


class GameSalePredictorTests(unittest.TestCase):
    @patch("game_sale_predictor.joblib.load")
    @patch("game_sale_predictor.calculate_game_data")
    @patch("game_sale_predictor.SteamAppDetailsClient.fetch")
    @patch("game_sale_predictor.ITADClient")
    @patch("game_sale_predictor.urlopen")
    @patch("game_sale_predictor.date")
    def test_predict_sale_details_reports_remaining_days(
        self,
        current_date,
        open_url,
        itad_client_class,
        fetch_metadata,
        calculate_game_data,
        load_model,
    ):
        search_response = MagicMock()
        search_response.__enter__.return_value.read.return_value = json.dumps(
            {
                "items": [
                    {"id": 101, "name": "Example Game Deluxe"},
                    {"id": 202, "name": "Example Game"},
                ]
            }
        ).encode("utf-8")
        open_url.return_value = search_response

        fetch_metadata.return_value = ({"name": "Example Game"}, None)
        itad_client = Mock()
        itad_client.get_id_from_steam_game_id.return_value = "itad-id"
        itad_client.get_price_history.return_value = [
            {"timestamp": "2025-02-01T00:00:00Z", "deal": {"cut": 0}},
            {"timestamp": "2025-01-15T00:00:00Z", "deal": {"cut": 50}},
            {"timestamp": "2025-01-01T00:00:00Z", "deal": {"cut": 0}},
        ]
        itad_client_class.return_value = itad_client
        calculate_game_data.return_value = [
            {"price": None, "sales_since_cutoff": 4, "target_days": 90},
            {"price": 20, "sales_since_cutoff": 3, "target_days": 120},
        ]
        model = Mock()
        model.named_steps = {
            "preprocessor": Mock(
                feature_names_in_=["price", "sales_since_cutoff"]
            )
        }
        model.predict.return_value = [14.5]
        load_model.return_value = model

        current_date.today.return_value = date(2025, 2, 10)
        prediction = game_sale_predictor.predict_sale_details("Example Game")

        self.assertEqual(prediction.predicted_interval_days, 14.5)
        self.assertEqual(prediction.current_date, date(2025, 2, 10))
        self.assertEqual(prediction.previous_sale_end, date(2025, 2, 1))
        self.assertEqual(prediction.expected_sale_date, date(2025, 2, 15))
        self.assertEqual(prediction.expected_days_remaining, 5.5)
        open_url.assert_called_once()
        fetch_metadata.assert_called_once_with(202)
        itad_client.get_id_from_steam_game_id.assert_called_once_with(202)
        model.predict.assert_called_once()
        model_input = model.predict.call_args.args[0]
        self.assertEqual(model_input.shape, (1, 2))
        self.assertEqual(
            model_input.columns.tolist(),
            ["price", "sales_since_cutoff"],
        )
        self.assertTrue(pd.isna(model_input.loc[0, "price"]))
        self.assertEqual(model_input.loc[0, "sales_since_cutoff"], 4)

    @patch("game_sale_predictor.predict_sale_details")
    def test_predict_sale_keeps_returning_predicted_interval(self, details):
        details.return_value = game_sale_predictor.SalePrediction(
            predicted_interval_days=14.5,
            current_date=date(2025, 2, 10),
            previous_sale_end=None,
            expected_sale_date=None,
            expected_days_remaining=None,
        )

        self.assertEqual(game_sale_predictor.predict_sale("Example Game"), 14.5)


if __name__ == "__main__":
    unittest.main()
