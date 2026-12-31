from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import csv
import io
from secrets import token_hex
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, send_file, session, url_for
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from werkzeug.security import check_password_hash, generate_password_hash

from model_utils import add_engineered_features


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DATABASE_PATH = ROOT / "database" / "predictions.db"
MODEL_KEYS = (
    "linear_regression",
    "decision_tree",
    "random_forest",
    "random_forest_log",
    "extra_trees",
    "extra_trees_log",
    "median_baseline",
)


def connect_database() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            model_key TEXT NOT NULL,
            model_name TEXT NOT NULL,
            predicted_price REAL NOT NULL,
            car_details TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL COLLATE NOCASE UNIQUE,
            username TEXT NOT NULL COLLATE NOCASE UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    connection.commit()
    return connection


@contextmanager
def database_connection() -> Iterator[sqlite3.Connection]:
    connection = connect_database()
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def load_artifacts() -> tuple[
    dict[str, Any] | None, dict[str, Any], dict[str, Any], str | None
]:
    missing = [
        str(MODELS_DIR / f"{key}.pkl")
        for key in MODEL_KEYS
        if not (MODELS_DIR / f"{key}.pkl").is_file()
    ]
    metadata_path = MODELS_DIR / "model_metadata.pkl"
    recommendation_path = MODELS_DIR / "recommendation_data.pkl"
    if not metadata_path.is_file():
        missing.append(str(metadata_path))
    if not recommendation_path.is_file():
        missing.append(str(recommendation_path))
    if missing:
        return None, {}, {}, (
            "Trained model files are missing. Add your dataset CSV file(s) to the dataset folder "
            "and run `python train_model.py`."
        )
    try:
        models = {key: joblib.load(MODELS_DIR / f"{key}.pkl") for key in MODEL_KEYS}
        metadata = joblib.load(metadata_path)
        recommendation_data = joblib.load(recommendation_path)
    except (OSError, ValueError, EOFError, KeyError) as exc:
        return None, {}, {}, f"Could not load the trained model artifacts: {exc}"
    return models, metadata, recommendation_data, None


def model_label(key: str, metadata: dict[str, Any]) -> str:
    if key == "best":
        key = metadata["best_model"]
    return str(metadata["metrics"][key]["name"])


def format_indian_currency(value: float) -> str:
    rounded = f"{value:.0f}"
    sign = "-" if rounded.startswith("-") else ""
    digits = rounded.lstrip("-")
    groups = [digits[-3:]]
    digits = digits[:-3]
    while digits:
        groups.append(digits[-2:])
        digits = digits[:-2]
    return f"₹{sign}{','.join(reversed(groups))}"


def model_input_frame(
    values: dict[str, Any], metadata: dict[str, Any]
) -> pd.DataFrame:
    frame = pd.DataFrame([values])
    frame = add_engineered_features(frame, int(metadata["model_reference_year"]))
    return frame.reindex(columns=metadata["feature_columns"])


def required_prediction_fields(metadata: dict[str, Any]) -> list[str]:
    specs = metadata.get("feature_specs", {})
    fields = metadata.get("recommendation_fields", {})
    required = (
        fields.get("year"),
        fields.get("brand"),
        fields.get("model"),
        fields.get("fuel"),
        fields.get("distance"),
    )
    return list(dict.fromkeys(column for column in required if column in specs))


def build_brand_model_options(
    recommendation_data: dict[str, Any],
) -> dict[str, list[str]]:
    fields = recommendation_data.get("fields", {})
    brand_column = fields.get("brand")
    model_column = fields.get("model")
    models_by_brand: dict[str, set[str]] = {}
    if not brand_column or not model_column:
        return {}
    for record in recommendation_data.get("records", []):
        brand = str(record.get(brand_column) or "").strip()
        model = str(record.get(model_column) or "").strip()
        if brand and model:
            models_by_brand.setdefault(brand.casefold(), set()).add(model)
    return {
        brand: sorted(models, key=str.casefold)
        for brand, models in models_by_brand.items()
    }


def explain_prediction(
    model: Any,
    model_key: str,
    row: pd.DataFrame,
    metadata: dict[str, Any],
    background: pd.DataFrame | None = None,
) -> dict[str, Any]:
    import shap

    fitted = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    preprocessor = fitted.named_steps["preprocessor"]
    estimator = fitted.named_steps["regressor"]
    transformed = preprocessor.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    if isinstance(estimator, DummyRegressor):
        contributions = np.zeros((1, len(metadata["feature_columns"])), dtype=float)
        base_value = float(np.asarray(estimator.constant_).reshape(-1)[0])
    else:
        if isinstance(estimator, LinearRegression):
            reference = (
                preprocessor.transform(background)
                if background is not None
                else transformed
            )
            if hasattr(reference, "toarray"):
                reference = reference.toarray()
            explainer = shap.LinearExplainer(estimator, reference)
        else:
            explainer = shap.TreeExplainer(estimator)
        raw_values = np.asarray(
            explainer.shap_values(transformed, check_additivity=False)
            if not isinstance(estimator, LinearRegression)
            else explainer.shap_values(transformed)
        )
        if raw_values.ndim == 3:
            raw_values = raw_values[..., 0]
        transformed_names = preprocessor.get_feature_names_out().tolist()
        contributions = np.zeros((1, len(metadata["feature_columns"])), dtype=float)
        for column_index, column in enumerate(metadata["feature_columns"]):
            encoded = [
                index
                for index, name in enumerate(transformed_names)
                if name == f"numeric__{column}"
                or name.startswith(f"categorical__{column}_")
            ]
            if encoded:
                contributions[0, column_index] = float(raw_values[0, encoded].sum())
        expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
        base_value = float(expected[0]) if len(expected) else 0.0
    details = [
        {
            "feature": column.replace("_", " "),
            "value": str(row.iloc[0].get(column, "—")),
            "contribution": float(contributions[0, index]),
            "direction": "increases" if contributions[0, index] >= 0 else "decreases",
        }
        for index, column in enumerate(metadata["feature_columns"])
    ]
    details.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return {
        "base_value": base_value,
        "output_scale": "log-price" if model_key.endswith("_log") else "rupees",
        "features": details,
    }


def prediction_calculation(model: Any, row: pd.DataFrame) -> dict[str, Any]:
    is_log_price = isinstance(model, TransformedTargetRegressor)
    fitted = model.regressor_ if is_log_price else model
    preprocessor = fitted.named_steps["preprocessor"]
    estimator = fitted.named_steps["regressor"]
    transformed = preprocessor.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed_values = np.asarray(transformed, dtype=float).reshape(-1)
    output: dict[str, Any] = {
        "output_scale": "log-price" if is_log_price else "rupees",
        "is_log_price": is_log_price,
    }

    if isinstance(estimator, LinearRegression):
        coefficients = np.asarray(estimator.coef_, dtype=float).reshape(-1)
        feature_names = preprocessor.get_feature_names_out().tolist()
        if len(feature_names) != len(transformed_values) or len(coefficients) != len(
            transformed_values
        ):
            raise ValueError(
                "The linear model coefficients do not match the transformed input features."
            )
        terms = [
            {
                "feature": feature_name,
                "input": float(input_value),
                "coefficient": float(coefficient),
                "contribution": float(input_value * coefficient),
            }
            for feature_name, input_value, coefficient in zip(
                feature_names, transformed_values, coefficients
            )
            if input_value * coefficient != 0
        ]
        intercept = float(np.asarray(estimator.intercept_).reshape(-1)[0])
        output.update(
            {
                "kind": "linear_regression",
                "intercept": intercept,
                "terms": terms,
                "model_output": intercept
                + sum(term["contribution"] for term in terms),
            }
        )
    elif isinstance(estimator, DecisionTreeRegressor):
        leaf_id = int(estimator.apply(transformed)[0])
        decision_path = estimator.decision_path(transformed)
        output.update(
            {
                "kind": "decision_tree",
                "leaf_id": leaf_id,
                "leaf_value": float(
                    np.asarray(estimator.tree_.value[leaf_id]).reshape(-1)[0]
                ),
                "split_count": max(0, int(decision_path.nnz) - 1),
            }
        )
        output["model_output"] = output["leaf_value"]
    elif isinstance(estimator, (RandomForestRegressor, ExtraTreesRegressor)):
        tree_predictions = [
            float(tree.predict(transformed)[0]) for tree in estimator.estimators_
        ]
        output.update(
            {
                "kind": (
                    "random_forest"
                    if isinstance(estimator, RandomForestRegressor)
                    else "extra_trees"
                ),
                "tree_count": len(tree_predictions),
                "tree_predictions": tree_predictions,
                "model_output": float(np.mean(tree_predictions)),
            }
        )
    elif isinstance(estimator, DummyRegressor):
        baseline = float(np.asarray(estimator.constant_).reshape(-1)[0])
        output.update(
            {
                "kind": "median_baseline",
                "baseline": baseline,
                "model_output": baseline,
            }
        )
    else:
        raise TypeError(
            f"Unsupported estimator for prediction calculation: {type(estimator).__name__}."
        )
    return output


def find_similar_vehicles(
    values: dict[str, Any],
    recommendation_data: dict[str, Any],
    metadata: dict[str, Any],
    limit: int = 3,
) -> list[dict[str, Any]]:
    fields = recommendation_data["fields"]
    raw_columns = metadata.get("raw_feature_columns", metadata["feature_columns"])
    specs = metadata["feature_specs"]
    results = []
    for candidate in recommendation_data["records"]:
        distance = 0.0
        comparisons = 0
        for column in raw_columns:
            if column not in values or values[column] in (None, ""):
                continue
            comparisons += 1
            spec = specs[column]
            if spec["kind"] == "category":
                distance += float(
                    str(values[column]).strip().casefold()
                    != str(candidate.get(column, "")).strip().casefold()
                )
            else:
                span = max(float(spec["maximum"]) - float(spec["minimum"]), 1.0)
                try:
                    difference = abs(float(values[column]) - float(candidate[column])) / span
                except (TypeError, ValueError, KeyError):
                    difference = 1.0
                distance += min(difference, 1.0)
        if comparisons:
            score = distance / comparisons
            results.append(
                {
                    "brand": candidate.get(fields.get("brand", ""), ""),
                    "model": candidate.get(fields.get("model", ""), ""),
                    "variant": candidate.get(fields.get("variant", ""), ""),
                    "year": candidate.get(fields.get("year", "")),
                    "distance": candidate.get(fields.get("distance", "")),
                    "fuel": candidate.get(fields.get("fuel", ""), ""),
                    "city": candidate.get(fields.get("city", ""), ""),
                    "listed_price": float(candidate["listed_price"]),
                    "similarity": max(0.0, (1.0 - score) * 100),
                }
            )
    results.sort(key=lambda item: (-item["similarity"], item["listed_price"]))
    return results[:limit]


def create_prediction_pdf(
    prediction: dict[str, Any], details: dict[str, Any], explanation: dict[str, Any]
) -> io.BytesIO:
    output = io.BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="Drivewise Used Car Price Report",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="DrivewiseTitle",
            parent=styles["Title"],
            textColor=colors.HexColor("#17243a"),
            alignment=TA_LEFT,
            fontSize=20,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="DrivewiseSection",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#e7773d"),
            fontSize=12,
            spaceBefore=12,
            spaceAfter=7,
        )
    )
    story = [
        Paragraph("DRIVEWISE", styles["DrivewiseTitle"]),
        Paragraph("Used car valuation report", styles["Heading2"]),
        Paragraph(f"Generated: {prediction['created_at']}", styles["BodyText"]),
        Spacer(1, 10),
        Paragraph("Estimated value", styles["DrivewiseSection"]),
    ]
    price_data = [
        ["Predicted price", f"Rs. {prediction['predicted_price']:,.0f}"],
        ["Lower estimate", f"Rs. {prediction['lower_estimate']:,.0f}"],
        ["Upper estimate", f"Rs. {prediction['upper_estimate']:,.0f}"],
        ["Model", prediction["model_name"]],
    ]
    table = Table(price_data, colWidths=[60 * mm, 95 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f5f6f8")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#25334a")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#e5e9ef")),
                ("PADDING", (0, 0), (-1, -1), 8),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ]
        )
    )
    story.extend([table, Paragraph("Vehicle specifications", styles["DrivewiseSection"])])
    specification_rows = [["Specification", "Provided value"]]
    specification_rows.extend(
        [[str(key).replace("_", " ").title(), str(value)] for key, value in details.items()]
    )
    specification_table = Table(specification_rows, colWidths=[60 * mm, 95 * mm], repeatRows=1)
    specification_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17243a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#e5e9ef")),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.extend(
        [
            specification_table,
            Paragraph("Important price contributors (SHAP)", styles["DrivewiseSection"]),
            Paragraph(
                "Positive contributions push the model output up; negative contributions push it down. "
                f"Attributions are on the {explanation['output_scale']} scale and are not causal.",
                styles["BodyText"],
            ),
            Spacer(1, 5),
        ]
    )
    attribution_rows = [["Feature", "Input", "Contribution", "Direction"]]
    attribution_rows.extend(
        [
            [
                item["feature"],
                item["value"],
                f"{item['contribution']:+,.4f}",
                item["direction"],
            ]
            for item in explanation["features"][:8]
        ]
    )
    attribution_table = Table(
        attribution_rows, colWidths=[42 * mm, 42 * mm, 38 * mm, 33 * mm], repeatRows=1
    )
    attribution_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17243a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#e5e9ef")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend(
        [
            attribution_table,
            Spacer(1, 12),
            Paragraph(
                "This estimate is based on the project's available dataset and is not a formal appraisal. "
                "Actual sale prices depend on vehicle condition, local demand and other factors.",
                styles["Italic"],
            ),
        ]
    )
    document.build(story)
    output.seek(0)
    return output


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.getenv("APP_SECRET_KEY") or token_hex(32)
    connect_database().close()
    models, metadata, recommendation_data, artifact_error = load_artifacts()
    app.config["MODELS"] = models
    app.config["METADATA"] = metadata
    app.config["RECOMMENDATION_DATA"] = recommendation_data
    app.config["ARTIFACT_ERROR"] = artifact_error
    app.config["BRAND_MODEL_OPTIONS"] = build_brand_model_options(recommendation_data)

    @app.before_request
    def require_login() -> Any:
        if app.config.get("TESTING"):
            return None
        if request.endpoint in (
            "login",
            "login_post",
            "register",
            "register_post",
            "logout",
            "static",
        ):
            return None
        if session.get("authenticated"):
            return None
        if request.path.startswith("/api/"):
            return jsonify({"error": "Please log in."}), 401
        return redirect(url_for("login", next=request.full_path.rstrip("?")))

    @app.context_processor
    def inject_navigation_state() -> dict[str, Any]:
        return {
            "dataset_ready": app.config["MODELS"] is not None,
            "artifact_error": app.config["ARTIFACT_ERROR"],
            "current_user": session.get("username"),
        }

    @app.get("/login")
    def login():
        if session.get("authenticated"):
            return redirect(url_for("home"))
        return render_template("login.html", next_url=request.args.get("next", url_for("home")))

    @app.post("/login")
    def login_post():
        email = request.form.get("email", "").strip().casefold()
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with database_connection() as connection:
            user = connection.execute(
                """
                SELECT email, username, password_hash
                FROM users
                WHERE email = ? AND username = ?
                """,
                (email, username),
            ).fetchone()
        if not user or not check_password_hash(user["password_hash"], password):
            return render_template(
                "login.html",
                next_url=request.form.get("next", url_for("home")),
                error="Email, username, or password is incorrect.",
            ), 401
        session.clear()
        session["authenticated"] = True
        session["username"] = user["username"]
        session["email"] = user["email"]
        next_url = request.form.get("next", "")
        return redirect(next_url if next_url.startswith("/") else url_for("home"))

    @app.get("/register")
    def register():
        if session.get("authenticated"):
            return redirect(url_for("home"))
        return render_template("register.html")

    @app.post("/register")
    def register_post():
        email = request.form.get("email", "").strip().casefold()
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            return render_template("register.html", error="Enter a valid email address."), 400
        if not 3 <= len(username) <= 40:
            return render_template(
                "register.html", error="Username must be between 3 and 40 characters."
            ), 400
        if not 8 <= len(password) <= 128:
            return render_template(
                "register.html", error="Password must be between 8 and 128 characters."
            ), 400
        try:
            with database_connection() as connection:
                connection.execute(
                    """
                    INSERT INTO users (email, username, password_hash, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        email,
                        username,
                        generate_password_hash(password),
                        datetime.now().isoformat(timespec="seconds"),
                    ),
                )
                user = connection.execute(
                    "SELECT email, username FROM users WHERE email = ?",
                    (email,),
                ).fetchone()
        except sqlite3.IntegrityError:
            return render_template(
                "register.html",
                error="That email or username is already registered.",
            ), 409
        session.clear()
        session["authenticated"] = True
        session["username"] = user["username"]
        session["email"] = user["email"]
        return redirect(url_for("home"))

    @app.get("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    def filtered_history():
        clauses = []
        parameters: list[Any] = []
        search = request.args.get("search", "").strip()
        from_date = request.args.get("from_date", "").strip()
        to_date = request.args.get("to_date", "").strip()
        for value in (from_date, to_date):
            if value:
                try:
                    date.fromisoformat(value)
                except ValueError:
                    return None, None, None, "Dates must use YYYY-MM-DD format."
        if from_date:
            clauses.append("date(created_at) >= ?")
            parameters.append(from_date)
        if to_date:
            clauses.append("date(created_at) <= ?")
            parameters.append(to_date)
        if search:
            clauses.append("(lower(model_name) LIKE ? OR lower(car_details) LIKE ?)")
            pattern = f"%{search.casefold()}%"
            parameters.extend([pattern, pattern])
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            "SELECT id, created_at, model_name, predicted_price, car_details "
            f"FROM predictions{where} ORDER BY id DESC"
        )
        with database_connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return rows, search, (from_date, to_date), None

    @app.get("/")
    def home():
        return render_template(
            "index.html",
            analysis=metadata.get("analysis", {}),
            metrics=metadata.get("metrics", {}),
            source_file=metadata.get("source_file"),
            best_model=(
                model_label("best", metadata)
                if metadata
                else None
            ),
        )

    @app.get("/predict")
    def predict_page():
        if app.config["MODELS"] is None:
            return redirect(url_for("home"))
        return render_template(
            "predict.html",
            feature_specs={
                key: spec
                for key, spec in metadata["feature_specs"].items()
                if key.casefold() != "transmission"
            },
            required_feature_keys=required_prediction_fields(metadata),
            model_metrics=metadata["metrics"],
            best_model=metadata["best_model"],
            metadata_shap=metadata["shap"],
            prediction_brand_field=metadata["recommendation_fields"].get("brand"),
            prediction_model_field=metadata["recommendation_fields"].get("model"),
            brand_model_options=app.config["BRAND_MODEL_OPTIONS"],
        )

    @app.get("/recommendations")
    def recommendations_page():
        if app.config["MODELS"] is None:
            return redirect(url_for("home"))
        fields = metadata["recommendation_fields"]
        specs = metadata["feature_specs"]
        filter_specs = {
            key: specs[column]
            for key, column in fields.items()
            if key in ("brand", "model", "fuel", "city", "year", "distance")
            and column in specs
        }
        return render_template(
            "recommendations.html",
            filter_specs=filter_specs,
            brand_model_options=app.config["BRAND_MODEL_OPTIONS"],
            fields=fields,
            analysis=metadata["analysis"],
            market_data_note=metadata["market_data_note"],
            interval_error=metadata["interval_error_90"],
        )

    @app.get("/compare")
    def compare_page():
        if app.config["MODELS"] is None:
            return redirect(url_for("home"))
        fields = metadata["recommendation_fields"]
        options = []
        for item in recommendation_data["records"]:
            brand = item.get(fields.get("brand", ""), "")
            model = item.get(fields.get("model", ""), "")
            variant = item.get(fields.get("variant", ""), "")
            year = item.get(fields.get("year", ""), "")
            options.append(
                {
                    "id": item["record_id"],
                    "label": " · ".join(
                        str(value) for value in (brand, variant or model, year) if value
                    ),
                }
            )
        return render_template("compare.html", cars=options)

    @app.post("/api/compare")
    def compare_api():
        if app.config["MODELS"] is None:
            return jsonify({"error": app.config["ARTIFACT_ERROR"]}), 503
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("record_ids"), list):
            return jsonify({"error": "Select two or three dataset vehicles to compare."}), 400
        record_ids = payload["record_ids"]
        if not 2 <= len(record_ids) <= 3:
            return jsonify({"error": "Compare exactly two or three cars."}), 400
        try:
            record_ids = [int(value) for value in record_ids]
        except (TypeError, ValueError):
            return jsonify({"error": "Choose valid vehicle records."}), 400
        if len(set(record_ids)) != len(record_ids):
            return jsonify({"error": "Choose a different listing for each comparison slot."}), 400
        records_by_id = {
            int(item["record_id"]): item
            for item in recommendation_data["records"]
        }
        if any(record_id not in records_by_id for record_id in record_ids):
            return jsonify({"error": "One or more selected listings are unavailable."}), 400
        fields = metadata["recommendation_fields"]
        interval_error = float(metadata["interval_error_90"])
        model_key = metadata["best_model"]
        cars = []
        for record_id in record_ids:
            record = records_by_id[record_id]
            row = pd.DataFrame(
                [{column: record.get(column) for column in metadata["feature_columns"]}],
                columns=metadata["feature_columns"],
            )
            price = max(0.0, float(app.config["MODELS"][model_key].predict(row)[0]))
            cars.append(
                {
                    "record_id": record_id,
                    "brand": record.get(fields.get("brand", ""), ""),
                    "model": record.get(fields.get("model", ""), ""),
                    "variant": record.get(fields.get("variant", ""), ""),
                    "year": record.get(fields.get("year", "")),
                    "distance": record.get(fields.get("distance", "")),
                    "fuel": record.get(fields.get("fuel", ""), ""),
                    "city": record.get(fields.get("city", ""), ""),
                    "listed_price": float(record["listed_price"]),
                    "predicted_price": price,
                    "lower_estimate": max(0.0, price - interval_error),
                    "upper_estimate": price + interval_error,
                }
            )
        lowest = min(cars, key=lambda car: car["predicted_price"])
        newest = max(cars, key=lambda car: float(car["year"] or 0))
        lowest_mileage = min(
            cars,
            key=lambda car: float(car["distance"])
            if car["distance"] is not None
            else float("inf"),
        )
        return jsonify(
            {
                "cars": cars,
                "summary": {
                    "lowest_estimate": f"{lowest['brand']} {lowest['model']}",
                    "newest": f"{newest['brand']} {newest['model']} ({newest['year']})",
                    "lowest_mileage": f"{lowest_mileage['brand']} {lowest_mileage['model']}",
                },
                "model_name": model_label(model_key, metadata),
            }
        )

    @app.post("/api/recommendations")
    def recommend_api():
        if app.config["MODELS"] is None:
            return jsonify({"error": app.config["ARTIFACT_ERROR"]}), 503
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Send recommendation preferences as a JSON object."}), 400
        minimum_price = None
        maximum_price = payload.get("max_price")
        if maximum_price in (None, "") and payload.get("budget") not in (None, ""):
            maximum_price = payload["budget"]
        if maximum_price in (None, ""):
            maximum_price = None
        for key, raw_value in (
            ("min_price", payload.get("min_price")),
            ("max_price", maximum_price),
        ):
            if raw_value in (None, ""):
                continue
            try:
                amount = float(raw_value)
            except (TypeError, ValueError):
                return jsonify({"error": f"{key.replace('_', ' ').title()} must be a valid amount."}), 400
            if not math.isfinite(amount) or amount < 0 or (
                key == "max_price" and amount == 0
            ):
                requirement = (
                    "positive"
                    if key == "max_price"
                    else "non-negative"
                )
                return jsonify({"error": f"{key.replace('_', ' ').title()} must be a {requirement} finite amount."}), 400
            if key == "min_price":
                minimum_price = amount
            else:
                maximum_price = amount
        if (
            minimum_price is not None
            and maximum_price is not None
            and minimum_price > maximum_price
        ):
            return jsonify({"error": "Minimum price cannot be greater than maximum price."}), 400

        recommendation_data = app.config["RECOMMENDATION_DATA"]
        fields = recommendation_data["fields"]
        specs = metadata["feature_specs"]
        filters: dict[str, str] = {}
        filter_labels: dict[str, str] = {}
        for filter_key in ("brand", "model", "fuel", "city"):
            raw_value = payload.get(filter_key, "")
            value = str(raw_value).strip() if raw_value is not None else ""
            if not value:
                continue
            column = fields.get(filter_key)
            if not column:
                return jsonify({"error": f"{filter_key.title()} is not available in this dataset."}), 400
            options = specs.get(column, {}).get("options", [])
            if options and value.casefold() not in {option.casefold() for option in options}:
                return jsonify({"error": f"Select a listed {filter_key} option."}), 400
            filters[filter_key] = value.casefold()
            filter_labels[filter_key] = value

        numeric_filters: dict[str, float] = {}
        for key in ("min_year", "max_distance"):
            raw_value = payload.get(key)
            if raw_value in (None, ""):
                continue
            try:
                number = float(raw_value)
            except (TypeError, ValueError):
                return jsonify({"error": f"{key.replace('_', ' ').title()} must be a valid number."}), 400
            if not math.isfinite(number) or number < 0:
                return jsonify({"error": f"{key.replace('_', ' ').title()} must be non-negative."}), 400
            numeric_filters[key] = number

        interval_error = float(metadata["interval_error_90"])
        ranking = payload.get("ranking", "best_value")
        if ranking not in ("best_value", "newest", "low_mileage"):
            return jsonify({"error": "Choose a valid recommendation ranking."}), 400
        fields_map = fields
        year_column = fields_map.get("year")
        distance_column = fields_map.get("distance")

        def recommendation_for(row: dict[str, Any]) -> dict[str, Any]:
            listed_price = float(row["listed_price"])
            estimated_price = max(0.0, float(row["estimated_price"]))
            price_vs_estimate_percent = (
                (estimated_price - listed_price) / estimated_price * 100
                if estimated_price > 0
                else 0.0
            )
            if price_vs_estimate_percent >= 10:
                value_label = "Below model estimate"
            elif price_vs_estimate_percent <= -10:
                value_label = "Above model estimate"
            else:
                value_label = "Near model estimate"
            return {
                "brand": row.get(fields_map.get("brand", ""), ""),
                "model": row.get(fields_map.get("model", ""), ""),
                "variant": row.get(fields_map.get("variant", ""), ""),
                "fuel": row.get(fields_map.get("fuel", ""), ""),
                "city": row.get(fields_map.get("city", ""), ""),
                "year": row.get(year_column) if year_column else None,
                "distance": row.get(distance_column) if distance_column else None,
                "listed_price": listed_price,
                "estimated_price": estimated_price,
                "lower_estimate": max(0.0, estimated_price - interval_error),
                "upper_estimate": estimated_price + interval_error,
                "price_vs_estimate_percent": price_vs_estimate_percent,
                "value_label": value_label,
            }

        def ranking_key(car: dict[str, Any]) -> tuple[float, float, float]:
            year = float(car["year"]) if car["year"] is not None else 0.0
            distance = (
                float(car["distance"])
                if isinstance(car["distance"], (int, float))
                else float("inf")
            )
            if ranking == "newest":
                return (-year, -car["price_vs_estimate_percent"], distance)
            if ranking == "low_mileage":
                return (distance, -car["price_vs_estimate_percent"], -year)
            return (-car["price_vs_estimate_percent"], -year, distance)

        filter_steps = []
        if minimum_price is not None or maximum_price is not None:
            filter_steps.append(
                (
                    "Price range",
                    lambda row: (
                        (minimum_price is None or float(row["listed_price"]) >= minimum_price)
                        and (maximum_price is None or float(row["listed_price"]) <= maximum_price)
                    ),
                )
            )
        for filter_key, expected in filters.items():
            column = fields_map[filter_key]
            filter_steps.append(
                (
                    f"{filter_key.title()}: {filter_labels[filter_key]}",
                    lambda row, column=column, expected=expected: (
                        str(row.get(column, "")).strip().casefold() == expected
                    ),
                )
            )
        if "min_year" in numeric_filters and year_column:
            minimum_year = numeric_filters["min_year"]

            def meets_minimum_year(row):
                try:
                    return float(row.get(year_column) or 0) >= minimum_year
                except (TypeError, ValueError):
                    return False

            filter_steps.append(
                (f"Minimum model year: {minimum_year:g}", meets_minimum_year)
            )
        if "max_distance" in numeric_filters and distance_column:
            maximum_distance = numeric_filters["max_distance"]

            def meets_maximum_distance(row):
                try:
                    return float(row.get(distance_column) or 0) <= maximum_distance
                except (TypeError, ValueError):
                    return False

            filter_steps.append(
                (f"Maximum distance: {maximum_distance:,.0f} km", meets_maximum_distance)
            )

        remaining_records = recommendation_data["records"]
        filter_diagnostics = []
        for label, matches_filter in filter_steps:
            remaining_records = [
                row for row in remaining_records if matches_filter(row)
            ]
            filter_diagnostics.append(
                {"label": label, "remaining": len(remaining_records)}
            )
        matches = [recommendation_for(row) for row in remaining_records]
        matches.sort(key=ranking_key)
        alternatives = []
        if not matches and filter_steps:
            for row in recommendation_data["records"]:
                missed_filters = [
                    label
                    for label, matches_filter in filter_steps
                    if not matches_filter(row)
                ]
                if missed_filters:
                    car = recommendation_for(row)
                    car["missed_filters"] = missed_filters
                    alternatives.append(car)
            alternatives.sort(
                key=lambda car: (len(car["missed_filters"]),) + ranking_key(car)
            )
        return jsonify(
            {
                "count": len(matches),
                "recommendations": matches[:12],
                "dataset_count": len(recommendation_data["records"]),
                "filter_diagnostics": filter_diagnostics if not matches else [],
                "alternative_count": len(alternatives),
                "alternatives": alternatives[:12],
                "market_data_note": metadata["market_data_note"],
            }
        )

    @app.post("/api/predict")
    def predict_api():
        if app.config["MODELS"] is None:
            return jsonify({"error": app.config["ARTIFACT_ERROR"]}), 503
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Send the prediction details as a JSON object."}), 400
        requested_model = payload.get("model")
        if requested_model == "best":
            selected_model = metadata["best_model"]
        elif requested_model in MODEL_KEYS:
            selected_model = requested_model
        else:
            return jsonify({"error": "Select a trained model or the best model."}), 400

        submitted = payload.get("features")
        if not isinstance(submitted, dict):
            return jsonify({"error": "Car features are missing."}), 400
        specs = metadata["feature_specs"]
        required_fields = required_prediction_fields(metadata)
        missing_fields = [
            key
            for key in required_fields
            if key not in submitted or submitted[key] in (None, "")
        ]
        if missing_fields:
            return jsonify(
                {"error": f"Complete the required car details before predicting: {', '.join(missing_fields)}."}
            ), 400

        values: dict[str, Any] = {}
        for key, spec in specs.items():
            value = submitted.get(key)
            if value in (None, ""):
                values[key] = None
                continue
            if spec["kind"] == "number":
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    return jsonify({"error": f"{spec['label']} must be a valid number."}), 400
                if not math.isfinite(number):
                    return jsonify({"error": f"{spec['label']} must be a finite number."}), 400
                if spec.get("non_negative") and number < 0:
                    return jsonify({"error": f"{spec['label']} cannot be negative."}), 400
                values[key] = number
            else:
                text = str(value).strip() if value is not None else ""
                if not text:
                    return jsonify({"error": f"{spec['label']} is required."}), 400
                values[key] = text

        try:
            row = model_input_frame(values, metadata)
            amount = float(app.config["MODELS"][selected_model].predict(row)[0])
        except (ValueError, TypeError, KeyError) as exc:
            return jsonify({"error": f"The prediction could not be calculated: {exc}"}), 422
        if not math.isfinite(amount):
            return jsonify({"error": "The selected model returned an invalid price."}), 422

        unfamiliar = []
        distribution_flags = []
        for key, spec in specs.items():
            if values[key] is None:
                continue
            if spec["kind"] == "category":
                known_options = {option.casefold() for option in spec["options"]}
                if str(values[key]).casefold() not in known_options:
                    unfamiliar.append(spec["label"])
                    distribution_flags.append(
                        {
                            "feature": spec["label"],
                            "value": str(values[key]),
                            "reason": "Category was not present in the training data.",
                        }
                    )
            elif values[key] < spec["minimum"] or values[key] > spec["maximum"]:
                unfamiliar.append(spec["label"])
                distribution_flags.append(
                    {
                        "feature": spec["label"],
                        "value": values[key],
                        "reason": (
                            f"Outside training range "
                            f"{spec['minimum']:,.0f}–{spec['maximum']:,.0f}."
                        ),
                    }
                )
        try:
            calculation = prediction_calculation(
                app.config["MODELS"][selected_model], row
            )
            explanation = explain_prediction(
                app.config["MODELS"][selected_model],
                selected_model,
                row,
                metadata,
                pd.DataFrame(
                    recommendation_data["records"][:100]
                ).reindex(columns=metadata["feature_columns"]),
            )
        except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
            app.logger.exception("Prediction calculation explanation failed")
            return jsonify({"error": f"The prediction was generated, but its calculation explanation failed: {exc}"}), 500
        similar_vehicles = find_similar_vehicles(
            values, recommendation_data, metadata
        )
        interval_error = float(metadata["interval_error_90"])
        model_name = model_label(selected_model, metadata)
        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        with database_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions (created_at, model_key, model_name, predicted_price, car_details)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    selected_model,
                    model_name,
                    amount,
                    json.dumps(values, ensure_ascii=False),
                ),
            )
            prediction_id = int(cursor.lastrowid)
        return jsonify(
            {
                "predicted_price": amount,
                "formatted_price": format_indian_currency(amount),
                "model_key": selected_model,
                "model_name": model_name,
                "lower_estimate": max(0.0, amount - interval_error),
                "upper_estimate": amount + interval_error,
                "confidence_note": (
                    "Some details are outside the training data; treat this estimate cautiously."
                    if unfamiliar
                    else "Typical 90% error range calibrated from grouped cross-validation."
                ),
                "calculation": calculation,
                "unfamiliar_features": unfamiliar,
                "distribution_flags": distribution_flags,
                "explanation": explanation,
                "similar_vehicles": similar_vehicles,
                "prediction_id": prediction_id,
                "report_url": url_for(
                    "prediction_report", prediction_id=prediction_id
                ),
                "created_at": created_at,
            }
        )

    @app.get("/api/history/<int:prediction_id>/report.pdf")
    def prediction_report(prediction_id: int):
        with database_connection() as connection:
            prediction = connection.execute(
                "SELECT id, created_at, model_key, model_name, predicted_price, car_details "
                "FROM predictions WHERE id = ?",
                (prediction_id,),
            ).fetchone()
        if prediction is None:
            return jsonify({"error": "Prediction history record not found."}), 404
        try:
            details = json.loads(prediction["car_details"])
        except json.JSONDecodeError as exc:
            return jsonify({"error": f"Saved vehicle details are invalid: {exc}"}), 422
        required = set(metadata["raw_feature_columns"])
        missing = required.difference(details)
        if missing:
            return jsonify(
                {
                    "error": (
                        "This older history record lacks fields required for a report: "
                        + ", ".join(sorted(missing))
                    )
                }
            ), 409
        model_key = (
            prediction["model_key"]
            if prediction["model_key"] in app.config["MODELS"]
            else metadata["best_model"]
        )
        try:
            row = model_input_frame(details, metadata)
            explanation = explain_prediction(
                app.config["MODELS"][model_key],
                model_key,
                row,
                metadata,
                pd.DataFrame(
                    recommendation_data["records"][:100]
                ).reindex(columns=metadata["feature_columns"]),
            )
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            app.logger.exception("PDF prediction report generation failed")
            return jsonify({"error": f"Could not generate the report: {exc}"}), 422
        interval_error = float(metadata["interval_error_90"])
        report_data = {
            "created_at": prediction["created_at"],
            "predicted_price": float(prediction["predicted_price"]),
            "lower_estimate": max(0.0, float(prediction["predicted_price"]) - interval_error),
            "upper_estimate": float(prediction["predicted_price"]) + interval_error,
            "model_name": prediction["model_name"],
        }
        pdf = create_prediction_pdf(report_data, details, explanation)
        return send_file(
            pdf,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"drivewise-prediction-{prediction_id}.pdf",
        )

    @app.get("/performance")
    def performance_page():
        if app.config["MODELS"] is None:
            return redirect(url_for("home"))
        return render_template(
            "performance.html",
            metrics=metadata["metrics"],
            best_model=metadata["best_model"],
            best_model_name=model_label("best", metadata),
            actual_vs_predicted=metadata["actual_vs_predicted"],
            residuals=metadata["residuals"],
            feature_importance=metadata["feature_importance"],
            feature_importance_by_model=metadata["feature_importance_by_model"],
            learning_curve=metadata["learning_curve"],
            test_records=metadata["test_records"],
            cv_folds=metadata["cv_folds"],
            group_column=metadata["group_column"],
            test_coverage_90=metadata["metrics"][metadata["best_model"]].get(
                "test_coverage_90", 0
            ),
        )

    @app.get("/analysis")
    def analysis_page():
        if app.config["MODELS"] is None:
            return redirect(url_for("home"))
        return render_template(
            "analysis.html",
            analysis=metadata["analysis"],
            outlier_analysis=metadata["outlier_analysis"],
            source_file=metadata["source_file"],
            feature_specs=metadata["feature_specs"],
        )

    @app.get("/history")
    def history_page():
        rows, search, date_range, error = filtered_history()
        if error:
            return error, 400
        history = []
        for row in rows:
            item = dict(row)
            try:
                item["car_details"] = json.loads(item["car_details"])
            except json.JSONDecodeError:
                item["car_details"] = {}
            history.append(item)
        return render_template(
            "history.html",
            predictions=history,
            search=search,
            from_date=date_range[0],
            to_date=date_range[1],
            total_predictions=len(history),
        )

    @app.get("/api/history/export.csv")
    def export_history_csv():
        rows, search, date_range, error = filtered_history()
        if error:
            return jsonify({"error": error}), 400
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(
            ["ID", "Created at", "Model", "Predicted price (INR)", "Car details"]
        )
        writer.writerows(
            [
                row["id"],
                row["created_at"],
                row["model_name"],
                row["predicted_price"],
                row["car_details"],
            ]
            for row in rows
        )
        response = app.response_class(
            output.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=prediction-history.csv"},
        )
        return response

    @app.delete("/api/history/<int:prediction_id>")
    def delete_history_record(prediction_id: int):
        with database_connection() as connection:
            cursor = connection.execute(
                "DELETE FROM predictions WHERE id = ?", (prediction_id,)
            )
        if cursor.rowcount == 0:
            return jsonify({"error": "Prediction history record not found."}), 404
        return jsonify({"message": "Prediction history record deleted."})

    @app.delete("/api/history")
    def clear_history_api():
        with database_connection() as connection:
            connection.execute("DELETE FROM predictions")
        return jsonify({"message": "Prediction history cleared."})

    @app.errorhandler(500)
    def internal_error(error):
        app.logger.error("Unhandled application error: %s", error)
        return render_template(
            "error.html",
            message="Something went wrong while loading this page. Check the application logs for details.",
        ), 500

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
