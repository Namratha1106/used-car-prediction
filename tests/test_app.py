from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

import app as app_module
import train_model as train_module
from model_utils import add_engineered_features


class UsedCarAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.database_path = app_module.DATABASE_PATH
        app_module.DATABASE_PATH = Path(cls.temp_dir.name) / "test-predictions.db"
        cls.application = app_module.create_app()
        cls.application.config["TESTING"] = True
        cls.client = cls.application.test_client()
        cls.metadata = cls.application.config["METADATA"]
        cls.recommendation_data = cls.application.config["RECOMMENDATION_DATA"]
        cls.record = next(
            record
            for record in cls.recommendation_data["records"]
            if all(
                record.get(column) is not None
                for column in cls.metadata["raw_feature_columns"]
            )
        )
        cls.prediction_features = {
            column: cls.record[column]
            for column in cls.metadata["raw_feature_columns"]
        }

    @classmethod
    def tearDownClass(cls) -> None:
        app_module.DATABASE_PATH = cls.database_path
        cls.temp_dir.cleanup()

    def setUp(self) -> None:
        with app_module.database_connection() as connection:
            connection.execute("DELETE FROM predictions")

    def create_prediction(self) -> dict:
        response = self.client.post(
            "/api/predict",
            json={"model": "best", "features": self.prediction_features},
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.get_json()

    def test_existing_and_new_pages_render(self) -> None:
        for route in (
            "/",
            "/predict",
            "/recommendations",
            "/compare",
            "/performance",
            "/analysis",
            "/history",
        ):
            with self.subTest(route=route):
                self.assertEqual(self.client.get(route).status_code, 200)

    def test_model_loading_and_engineered_features(self) -> None:
        self.assertIsNotNone(self.application.config["MODELS"])
        frame = pd.DataFrame(
            [{"year": 2020, "distance_travelled(kms)": 30000}]
        )
        engineered = add_engineered_features(frame, 2026)
        self.assertEqual(engineered.loc[0, "car_age"], 6)
        self.assertEqual(engineered.loc[0, "mileage_per_year"], 5000)
        model_frame = app_module.model_input_frame(
            self.prediction_features, self.metadata
        )
        prediction = self.application.config["MODELS"][
            self.metadata["best_model"]
        ].predict(model_frame)[0]
        self.assertGreater(float(prediction), 0)

    def test_prediction_validation_and_explanation(self) -> None:
        missing = dict(self.prediction_features)
        missing.pop(next(iter(missing)))
        response = self.client.post(
            "/api/predict", json={"model": "best", "features": missing}
        )
        self.assertEqual(response.status_code, 400)

        invalid = dict(self.prediction_features)
        numeric_field = next(
            key
            for key, spec in self.metadata["feature_specs"].items()
            if spec["kind"] == "number"
        )
        invalid[numeric_field] = "not-a-number"
        response = self.client.post(
            "/api/predict", json={"model": "best", "features": invalid}
        )
        self.assertEqual(response.status_code, 400)

        required_fields = set(app_module.required_prediction_fields(self.metadata))
        optional_field = next(
            key for key in self.metadata["feature_specs"] if key not in required_fields
        )
        partial_features = {
            key: value
            for key, value in self.prediction_features.items()
            if key in required_fields
        }
        partial_features[optional_field] = ""
        response = self.client.post(
            "/api/predict", json={"model": "best", "features": partial_features}
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))

        result = self.create_prediction()
        self.assertLessEqual(result["lower_estimate"], result["predicted_price"])
        self.assertGreaterEqual(result["upper_estimate"], result["predicted_price"])
        self.assertTrue(result["explanation"]["features"])
        self.assertTrue(result["similar_vehicles"])
        self.assertIn("prediction_id", result)

    def test_prediction_form_uses_dataset_features_and_collapses_optional_fields(self) -> None:
        response = self.client.get("/predict")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn('class="optional-feature-fields"', page)
        for key in self.metadata["feature_specs"]:
            self.assertIn(f'name="{key}"', page)
    def test_recommendation_filters_and_ranking(self) -> None:
        fields = self.recommendation_data["fields"]
        filters = {
            "budget": self.record["listed_price"],
            "brand": self.record[fields["brand"]],
            "model": self.record[fields["model"]],
            "fuel": self.record[fields["fuel"]],
            "transmission": self.record[fields["transmission"]],
            "city": self.record[fields["city"]],
            "min_year": self.record[fields["year"]],
            "max_distance": self.record[fields["distance"]],
            "ranking": "low_mileage",
        }
        response = self.client.post("/api/recommendations", json=filters)
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertGreaterEqual(result["count"], 1)
        self.assertLessEqual(result["recommendations"][0]["listed_price"], filters["budget"])
        self.assertIn("snapshot", result["market_data_note"])
        self.assertTrue(
            all(
                car["brand"] == self.record[fields["brand"]]
                and car["transmission"] == self.record[fields["transmission"]]
                for car in result["recommendations"]
            )
        )

        invalid = self.client.post("/api/recommendations", json={"budget": 0})
        self.assertEqual(invalid.status_code, 400)

    def test_recommendation_price_range_accepts_arbitrary_values(self) -> None:
        listed_price = float(self.record["listed_price"])
        response = self.client.post(
            "/api/recommendations",
            json={
                "min_price": listed_price - 0.125,
                "max_price": listed_price + 0.375,
                "ranking": "best_value",
            },
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        recommendations = response.get_json()["recommendations"]
        self.assertTrue(recommendations)
        self.assertTrue(
            all(
                listed_price - 0.125 <= car["listed_price"] <= listed_price + 0.375
                for car in recommendations
            )
        )
        self.assertIn("price_vs_estimate_percent", recommendations[0])

        reversed_range = self.client.post(
            "/api/recommendations",
            json={"min_price": 900, "max_price": 100},
        )
        self.assertEqual(reversed_range.status_code, 400)

        no_price_limit = self.client.post("/api/recommendations", json={})
        self.assertEqual(no_price_limit.status_code, 200)
        self.assertGreater(no_price_limit.get_json()["count"], 0)

    def test_additional_dataset_is_normalized_and_merged(self) -> None:
        frame, target, source_label = train_module.load_dataset()
        self.assertEqual(target, "price")
        self.assertIn("UsedCars_Combined.csv", source_label)
        self.assertIn("UsedCars_CarDekho_v4.csv", source_label)
        for column in (
            "brand",
            "model_name",
            "full_model_name",
            "distance_travelled(kms)",
            "fuel_type",
            "transmission",
            "city",
            "engine_cc",
        ):
            self.assertIn(column, frame.columns)
        self.assertGreater(len(frame), 3500)

    def test_car_comparison_validation_and_results(self) -> None:
        ids = [
            record["record_id"]
            for record in self.recommendation_data["records"][:2]
        ]
        response = self.client.post("/api/compare", json={"record_ids": ids})
        self.assertEqual(response.status_code, 200)
        cars = response.get_json()["cars"]
        self.assertEqual(len(cars), 2)
        self.assertTrue(all(car["predicted_price"] > 0 for car in cars))
        self.assertTrue(all(car["lower_estimate"] <= car["upper_estimate"] for car in cars))

        invalid = self.client.post("/api/compare", json={"record_ids": ids[:1]})
        self.assertEqual(invalid.status_code, 400)

    def test_pdf_generation(self) -> None:
        prediction = self.create_prediction()
        response = self.client.get(prediction["report_url"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "application/pdf")
        self.assertTrue(response.data.startswith(b"%PDF"))
        missing = self.client.get("/api/history/999999/report.pdf")
        self.assertEqual(missing.status_code, 404)

    def test_history_search_date_export_and_delete(self) -> None:
        prediction = self.create_prediction()
        today = date.fromisoformat(prediction["created_at"][:10]).isoformat()
        search = str(self.prediction_features[
            self.recommendation_data["fields"]["brand"]
        ])
        response = self.client.get(
            "/history",
            query_string={"search": search, "from_date": today, "to_date": today},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(search.encode(), response.data)

        export = self.client.get(
            "/api/history/export.csv",
            query_string={"search": search, "from_date": today, "to_date": today},
        )
        self.assertEqual(export.status_code, 200)
        self.assertIn(b"Predicted price (INR)", export.data)

        deleted = self.client.delete(
            f"/api/history/{prediction['prediction_id']}"
        )
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(
            self.client.delete(f"/api/history/{prediction['prediction_id']}").status_code,
            404,
        )
        self.assertEqual(self.client.delete("/api/history").status_code, 200)

    def test_invalid_history_date_is_rejected(self) -> None:
        self.assertEqual(
            self.client.get("/history?from_date=not-a-date").status_code, 400
        )
        self.assertEqual(
            self.client.get("/api/history/export.csv?to_date=not-a-date").status_code,
            400,
        )


if __name__ == "__main__":
    unittest.main()
