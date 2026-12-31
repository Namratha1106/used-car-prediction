from __future__ import annotations

import json
import math
import re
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

    def test_login_and_logout(self) -> None:
        login_page = self.client.get("/login")
        self.assertEqual(login_page.status_code, 200)
        self.assertIn("Welcome back", login_page.get_data(as_text=True))
        self.assertIn("name=\"email\"", login_page.get_data(as_text=True))
        self.assertEqual(self.client.get("/register").status_code, 200)

        rejected = self.client.post(
            "/login",
            data={
                "email": "nobody@example.com",
                "username": "wrong",
                "password": "wrong-password",
                "next": "/",
            },
        )
        self.assertEqual(rejected.status_code, 401)

        registered = self.client.post(
            "/register",
            data={
                "email": "drivewise-test@example.com",
                "username": "drivewise_test",
                "password": "correct-horse-battery",
            },
        )
        self.assertEqual(registered.status_code, 302)
        with app_module.database_connection() as connection:
            stored = connection.execute(
                "SELECT password_hash FROM users WHERE email = ?",
                ("drivewise-test@example.com",),
            ).fetchone()
        self.assertIsNotNone(stored)
        self.assertNotEqual(stored["password_hash"], "correct-horse-battery")

        duplicate = self.client.post(
            "/register",
            data={
                "email": "drivewise-test@example.com",
                "username": "another_user",
                "password": "correct-horse-battery",
            },
        )
        self.assertEqual(duplicate.status_code, 409)

        self.client.get("/logout")
        accepted = self.client.post(
            "/login",
            data={
                "email": "DRIVEWISE-TEST@example.com",
                "username": "drivewise_test",
                "password": "correct-horse-battery",
                "next": "/recommendations",
            },
        )
        self.assertEqual(accepted.status_code, 302)
        self.assertTrue(accepted.headers["Location"].endswith("/recommendations"))

        with self.client.session_transaction() as flask_session:
            self.assertTrue(flask_session["authenticated"])
            self.assertEqual(flask_session["email"], "drivewise-test@example.com")

        logout = self.client.get("/logout")
        self.assertEqual(logout.status_code, 302)
        with self.client.session_transaction() as flask_session:
            self.assertNotIn("authenticated", flask_session)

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

    def test_prediction_currency_uses_indian_digit_grouping(self) -> None:
        self.assertEqual(
            app_module.format_indian_currency(12345678),
            "₹1,23,45,678",
        )
        self.assertEqual(app_module.format_indian_currency(1234), "₹1,234")
        self.assertEqual(app_module.format_indian_currency(12), "₹12")

    def test_feature_contributions_reconstruct_each_model_prediction(self) -> None:
        for model_key in app_module.MODEL_KEYS:
            with self.subTest(model=model_key):
                response = self.client.post(
                    "/api/predict",
                    json={
                        "model": model_key,
                        "features": self.prediction_features,
                    },
                )
                self.assertEqual(
                    response.status_code,
                    200,
                    response.get_data(as_text=True),
                )
                result = response.get_json()
                calculation = result["calculation"]
                expected_kind = (
                    {
                        "linear_regression": "linear_regression",
                        "decision_tree": "decision_tree",
                        "random_forest": "random_forest",
                        "random_forest_log": "random_forest",
                        "extra_trees": "extra_trees",
                        "extra_trees_log": "extra_trees",
                        "median_baseline": "median_baseline",
                    }[model_key]
                )
                self.assertEqual(calculation["kind"], expected_kind)
                if calculation["kind"] == "linear_regression":
                    reconstructed_output = calculation["intercept"] + sum(
                        term["contribution"] for term in calculation["terms"]
                    )
                elif calculation["kind"] == "decision_tree":
                    reconstructed_output = calculation["leaf_value"]
                elif calculation["kind"] in ("random_forest", "extra_trees"):
                    self.assertEqual(
                        calculation["tree_count"],
                        len(calculation["tree_predictions"]),
                    )
                    reconstructed_output = sum(
                        calculation["tree_predictions"]
                    ) / calculation["tree_count"]
                else:
                    self.assertEqual(calculation["kind"], "median_baseline")
                    reconstructed_output = calculation["baseline"]
                self.assertAlmostEqual(
                    reconstructed_output,
                    calculation["model_output"],
                    delta=0.01,
                )
                reconstructed_price_from_model = (
                    math.exp(calculation["model_output"])
                    if calculation["is_log_price"]
                    else calculation["model_output"]
                )
                self.assertAlmostEqual(
                    reconstructed_price_from_model,
                    result["predicted_price"],
                    delta=0.01,
                )
                explanation = result["explanation"]
                model_output = explanation["base_value"] + sum(
                    feature["contribution"]
                    for feature in explanation["features"]
                )
                reconstructed_price = (
                    math.exp(model_output)
                    if explanation["output_scale"] == "log-price"
                    else model_output
                )
                self.assertAlmostEqual(
                    reconstructed_price,
                    result["predicted_price"],
                    delta=0.01,
                )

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
        self.assertEqual(
            result["formatted_price"],
            app_module.format_indian_currency(result["predicted_price"]),
        )
        self.assertLessEqual(result["lower_estimate"], result["predicted_price"])
        self.assertGreaterEqual(result["upper_estimate"], result["predicted_price"])
        self.assertTrue(result["explanation"]["features"])
        self.assertTrue(result["similar_vehicles"])
        self.assertIn("prediction_id", result)
        with app_module.database_connection() as connection:
            stored = connection.execute(
                "SELECT predicted_price, car_details FROM predictions WHERE id = ?",
                (result["prediction_id"],),
            ).fetchone()
        self.assertIsNotNone(stored)
        self.assertEqual(stored["predicted_price"], result["predicted_price"])
        self.assertTrue(json.loads(stored["car_details"]))
        history_page = self.client.get("/history").get_data(as_text=True)
        self.assertIn(f'data-record-id="{result["prediction_id"]}"', history_page)

    def test_prediction_form_uses_dataset_features_and_collapses_optional_fields(self) -> None:
        response = self.client.get("/predict")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn('class="optional-feature-fields"', page)
        self.assertNotIn('name="transmission"', page)
        mapping_match = re.search(
            r'<script type="application/json" id="prediction-brand-model-options">(.*?)</script>',
            page,
            re.DOTALL,
        )
        self.assertIsNotNone(mapping_match)
        mapping = json.loads(mapping_match.group(1))
        fields = self.recommendation_data["fields"]
        self.assertEqual(mapping["brand_field"], fields["brand"])
        self.assertEqual(mapping["model_field"], fields["model"])
        brand = str(self.record[fields["brand"]]).strip()
        expected_models = {
            str(record[fields["model"]]).strip().casefold()
            for record in self.recommendation_data["records"]
            if str(record.get(fields["brand"], "")).strip().casefold()
            == brand.casefold()
            and record.get(fields["model"])
        }
        self.assertEqual(
            {model.casefold() for model in mapping["models_by_brand"][brand.casefold()]},
            expected_models,
        )
        for key in self.metadata["feature_specs"]:
            if key.casefold() == "transmission":
                self.assertNotIn(f'name="{key}"', page)
                continue
            self.assertIn(f'name="{key}"', page)
        self.assertIn('id="predictionFormula"', page)
        self.assertIn('id="predictionCalculationValues"', page)
        self.assertIn('id="predictionCalculationDetails"', page)
        self.assertIn("/static/js/script.js?v=5", page)

    def test_find_and_compare_pages_do_not_offer_transmission(self) -> None:
        for route in ("/recommendations", "/compare"):
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200)
                self.assertNotIn('name="transmission"', response.get_data(as_text=True))
                if route == "/recommendations":
                    page = response.get_data(as_text=True)
                    self.assertIn('id="noMatchExplanation"', page)
                    self.assertIn('id="requestedRequirements"', page)
                    self.assertIn("Your requested needs", page)
                    self.assertIn("/static/js/script.js?v=5", page)

    def test_find_car_model_options_are_scoped_to_brand(self) -> None:
        response = self.client.get("/recommendations")
        self.assertEqual(response.status_code, 200)
        match = re.search(
            r'<script type="application/json" id="brand-model-options">(.*?)</script>',
            response.get_data(as_text=True),
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        mapping = json.loads(match.group(1))
        models_by_brand = mapping["models_by_brand"]

        fields = self.recommendation_data["fields"]
        record_brand = str(self.record[fields["brand"]]).strip()
        expected_models = {
            str(record[fields["model"]]).strip().casefold()
            for record in self.recommendation_data["records"]
            if str(record.get(fields["brand"], "")).strip().casefold()
            == record_brand.casefold()
            and record.get(fields["model"])
        }
        rendered_models = {
            model.casefold() for model in models_by_brand[record_brand.casefold()]
        }
        self.assertEqual(rendered_models, expected_models)

    def test_recommendation_filters_and_ranking(self) -> None:
        fields = self.recommendation_data["fields"]
        filters = {
            "budget": self.record["listed_price"],
            "brand": self.record[fields["brand"]],
            "model": self.record[fields["model"]],
            "fuel": self.record[fields["fuel"]],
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
                for car in result["recommendations"]
            )
        )
        self.assertNotIn("transmission", result["recommendations"][0])
        self.assertEqual(result["filter_diagnostics"], [])
        self.assertEqual(result["alternatives"], [])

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

        blank_price_limits = self.client.post(
            "/api/recommendations",
            json={"min_price": "", "max_price": ""},
        )
        self.assertEqual(
            blank_price_limits.status_code,
            200,
            blank_price_limits.get_data(as_text=True),
        )
        self.assertGreater(blank_price_limits.get_json()["count"], 0)

    def test_no_exact_find_car_matches_reports_filter_counts_and_near_matches(self) -> None:
        response = self.client.post(
            "/api/recommendations",
            json={
                "min_price": 50000,
                "max_price": 100000,
                "brand": "Tata",
                "model": "Aria",
                "fuel": "Diesel",
                "city": "Bangalore",
                "min_year": 2016,
                "max_distance": 50000,
            },
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        result = response.get_json()
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["recommendations"], [])
        self.assertGreater(result["alternative_count"], 0)
        self.assertTrue(result["alternatives"])
        self.assertTrue(
            all(car["missed_filters"] for car in result["alternatives"])
        )
        diagnostics = result["filter_diagnostics"]
        self.assertEqual(diagnostics[0], {"label": "Price range", "remaining": 7})
        self.assertEqual(diagnostics[1], {"label": "Brand: Tata", "remaining": 4})
        self.assertEqual(diagnostics[2], {"label": "Model: Aria", "remaining": 0})
        aria = next(
            car
            for car in result["alternatives"]
            if car["brand"] == "Tata" and car["model"] == "Aria"
        )
        self.assertIn("Price range", aria["missed_filters"])
        self.assertIn("City: Bangalore", aria["missed_filters"])
        self.assertIn("Minimum model year: 2016", aria["missed_filters"])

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
