"""Integration tests for the KrishiNiti FastAPI web backend and frontend."""

import unittest

from fastapi.responses import FileResponse
from pydantic import ValidationError

from src.web.app import (
    ForecastRequest,
    RecommendRequest,
    app,
    forecast,
    get_catalog,
    health,
    recommend,
    serve_index,
)


class TestKrishiNitiWebApp(unittest.TestCase):
    def test_health_cors_and_frontend_served(self) -> None:
        h = health()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["app"], "KrishiNiti")

        route_paths = {getattr(r, "path", None) for r in app.routes}
        self.assertIn("/api/options", route_paths)
        self.assertIn("/api/catalog", route_paths)
        self.assertIn("/api/forecast", route_paths)
        self.assertIn("/api/recommend", route_paths)

        middleware_names = [m.cls.__name__ for m in app.user_middleware]
        self.assertIn("CORSMiddleware", middleware_names)

        resp = serve_index()
        self.assertIsInstance(resp, FileResponse)
        with open(resp.path, encoding="utf-8") as f:
            html = f.read()
        self.assertIn("KrishiNiti", html)
        self.assertIn("submit-spinner", html)

    def test_catalog_endpoint(self) -> None:
        body = get_catalog()
        self.assertIn("Kolar", body["districts"])
        self.assertIn("Tomato", body["commodities"])
        self.assertIn("Kolar", body["markets_by_district"]["Kolar"])

    def test_forecast_endpoint(self) -> None:
        req = ForecastRequest(
            district="Kolar",
            market="Kolar",
            commodity="Tomato",
            variety="Tomato",
            grade="FAQ",
            horizon_days=5,
        )
        body = forecast(req)
        self.assertEqual(len(body["price_forecast"]), 6)
        self.assertEqual(body["query"]["horizon_days"], 5)

    def test_recommend_endpoint_and_validation(self) -> None:
        req = RecommendRequest(
            district="Kolar",
            market="Kolar",
            commodity="Tomato",
            variety="Tomato",
            grade="FAQ",
            quantity_quintals=10.0,
            horizon_days=7,
        )
        body = recommend(req)
        self.assertIn(
            body["recommended_action"],
            {"SELL_NOW", "STORE_AND_SELL", "TRANSPORT_AND_SELL"},
        )
        self.assertEqual(len(body["price_forecast"]), 8)
        self.assertGreaterEqual(len(body["ranked_options"]), 1)

        with self.assertRaises(ValidationError):
            RecommendRequest(
                district="Kolar",
                market="Kolar",
                commodity="Tomato",
                variety="Tomato",
                quantity_quintals=0,
            )


if __name__ == "__main__":
    unittest.main()
