"""Unit and integration tests for the decision support engine."""

import unittest

from src.decision.data_loader import (
    get_available_markets,
    get_storage_options,
    get_transit_spoilage_rate,
    get_transport_cost,
    load_decision_data,
)
from src.decision.engine import estimate_distance_km, recommend_action
from src.decision.forecaster import forecast_horizon, load_forecaster, predict_price


class TestDecisionEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_decision_data()
        cls.forecaster = load_forecaster(cls.data)

    def test_lookups_and_bands(self) -> None:
        storage = get_storage_options(self.data, "Tomato", "Tomato")
        self.assertGreaterEqual(len(storage), 1)
        transit = get_transit_spoilage_rate(self.data, "Tomato", "Tomato")
        self.assertGreater(transit, 0.0)

        t0, l0 = get_transport_cost(self.data, "Tomato", "Tomato", 0.0)
        t_far, l_far = get_transport_cost(self.data, "Tomato", "Tomato", 9999.0)
        self.assertGreater(t_far, t0)
        self.assertEqual(l0, l_far)

        markets = get_available_markets(self.data, "Tomato", "Tomato")
        self.assertIn(("Kolar", "Kolar"), markets)

    def test_distance_estimation(self) -> None:
        self.assertEqual(estimate_distance_km("Kolar", "Kolar", "Kolar", "Kolar"), 0.0)
        self.assertEqual(estimate_distance_km("Kolar", "Kolar", "Kolar", "Malur"), 30.0)
        self.assertEqual(
            estimate_distance_km("Kolar", "Kolar", "Chikkaballapur", "Chintamani APMC"),
            45.0,
        )
        self.assertEqual(
            estimate_distance_km("Kolar", "Kolar", "Tumkur", "Tumkur"),
            120.0,
        )

    def test_forecaster_horizon(self) -> None:
        price = predict_price(
            self.forecaster, self.data, "Kolar", "Kolar", "Tomato", "Tomato"
        )
        self.assertGreater(price, 0.0)

        horizon = forecast_horizon(
            self.forecaster,
            self.data,
            "Kolar",
            "Kolar",
            "Tomato",
            "Tomato",
            horizon_days=4,
        )
        self.assertEqual(len(horizon), 5)
        self.assertEqual([h["day_offset"] for h in horizon], [0, 1, 2, 3, 4])

    def test_sell_now_wins_when_current_price_high(self) -> None:
        res = recommend_action(
            data=self.data,
            forecaster=self.forecaster,
            district="Kolar",
            market="Kolar",
            commodity="Tomato",
            variety="Tomato",
            quantity_quintals=10.0,
            current_price=50000.0,
        )
        self.assertEqual(res["recommended_action"], "SELL_NOW")
        self.assertEqual(res["best_net_profit"], 500000.0)
        self.assertEqual(res["profit_gain_vs_sell_now"], 0.0)

    def test_explicit_candidate_markets_and_validation(self) -> None:
        res = recommend_action(
            data=self.data,
            forecaster=self.forecaster,
            district="Kolar",
            market="Kolar",
            commodity="Tomato",
            variety="Tomato",
            quantity_quintals=5.0,
            candidate_markets=[
                {"district": "Tumkur", "market": "Tumkur", "distance_km": 115.0}
            ],
        )
        self.assertIn(
            res["recommended_action"],
            {"SELL_NOW", "STORE_AND_SELL", "TRANSPORT_AND_SELL"},
        )
        self.assertEqual(len(res["ranked_options"]), 3)

        with self.assertRaises(ValueError):
            recommend_action(
                data=self.data,
                forecaster=self.forecaster,
                district="Kolar",
                market="Kolar",
                commodity="Tomato",
                variety="Tomato",
                quantity_quintals=0.0,
            )


if __name__ == "__main__":
    unittest.main()
