from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    RandomizedSearchCV,
    cross_val_predict,
    cross_val_score,
    learning_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from model_utils import ENGINEERED_COLUMNS, add_engineered_features


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
CARDEKHO_DATASET_FILENAME = "UsedCars_CarDekho_v4.csv"
TARGET_NAMES = {
    "price",
    "sellingprice",
    "resaleprice",
    "saleprice",
    "sellingpriceinrupees",
}
ID_COLUMN = re.compile(r"^(id|index|unnamed)(?:\b|[_\s:]|$)", re.IGNORECASE)


def normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def find_target(columns: list[str]) -> str | None:
    for column in columns:
        normalized = normalized_name(column)
        if normalized in TARGET_NAMES:
            return column
    for column in columns:
        normalized = normalized_name(column)
        if "price" in normalized and any(
            word in normalized for word in ("sell", "sale", "resale", "price")
        ):
            return column
    return None


def inspect_csv(path: Path) -> tuple[pd.DataFrame, str] | None:
    try:
        frame = pd.read_csv(path, low_memory=False)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        print(f"Skipping {path.name}: could not read CSV ({exc}).")
        return None
    target = find_target([str(column) for column in frame.columns])
    if target is None:
        print(f"Skipping {path.name}: no recognizable selling-price column.")
        return None
    return frame, target


def normalize_cardekho_v4(frame: pd.DataFrame) -> pd.DataFrame:
    column_map = {
        "make": "brand",
        "model": "model_name",
        "price": "price",
        "year": "year",
        "kilometer": "distance_travelled(kms)",
        "fueltype": "fuel_type",
        "transmission": "transmission",
        "location": "city",
        "color": "color",
        "owner": "owner",
        "sellertype": "seller_type",
        "engine": "engine_cc",
        "maxpower": "max_power_bhp",
        "maxtorque": "max_torque_nm",
        "drivetrain": "drivetrain",
        "length": "length_mm",
        "width": "width_mm",
        "height": "height_mm",
        "seatingcapacity": "seating_capacity",
        "fueltankcapacity": "fuel_tank_capacity_l",
    }
    rename = {
        column: column_map[normalized_name(str(column))]
        for column in frame.columns
        if normalized_name(str(column)) in column_map
    }
    normalized = frame.rename(columns=rename).copy()
    required = {
        "brand",
        "model_name",
        "price",
        "year",
        "distance_travelled(kms)",
        "fuel_type",
    }
    missing = required.difference(normalized.columns)
    if missing:
        raise ValueError(
            "The bundled Cardekho dataset is missing expected fields: "
            + ", ".join(sorted(missing))
        )
    brand = normalized["brand"].fillna("").astype(str).str.strip()
    model = normalized["model_name"].fillna("").astype(str).str.strip()
    normalized["full_model_name"] = (
        brand.str.cat(model, sep=" ").str.replace(r"\s+", " ", regex=True).str.strip()
    )
    for column in (
        "price",
        "year",
        "distance_travelled(kms)",
        "engine_cc",
        "max_power_bhp",
        "max_torque_nm",
        "length_mm",
        "width_mm",
        "height_mm",
        "seating_capacity",
        "fuel_tank_capacity_l",
    ):
        if column in normalized:
            if column in ("engine_cc", "max_power_bhp", "max_torque_nm"):
                extracted = normalized[column].astype("string").str.extract(
                    r"([-+]?\d*\.?\d+)", expand=False
                )
                normalized[column] = pd.to_numeric(extracted, errors="coerce")
            else:
                normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    return normalized


def load_dataset() -> tuple[pd.DataFrame, str, str]:
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}. Create it and place your car CSV file(s) inside."
        )
    csv_files = sorted(DATASET_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {DATASET_DIR}. Place the extracted used-car dataset CSV in the dataset folder."
        )

    additional_path = DATASET_DIR / CARDEKHO_DATASET_FILENAME
    base_files = [path for path in csv_files if path != additional_path]
    candidates: list[tuple[int, int, str, pd.DataFrame, str, Path]] = []
    for path in base_files or csv_files:
        inspected = inspect_csv(path)
        if inspected is None:
            continue
        frame, target = inspected
        numeric_target = pd.to_numeric(frame[target], errors="coerce")
        valid_rows = int((numeric_target.notna() & (numeric_target > 0)).sum())
        if valid_rows == 0:
            print(f"Skipping {path.name}: target column has no positive numeric prices.")
            continue
        combined_preference = int(
            any(term in path.stem.lower() for term in ("combined", "complete", "all"))
        )
        candidates.append(
            (valid_rows, combined_preference, path.name.lower(), frame, target, path)
        )

    if not candidates:
        raise ValueError(
            "The CSV files in the dataset folder do not contain a usable selling-price column "
            "with positive numeric values."
        )
    _, _, _, frame, target, path = max(candidates, key=lambda item: (item[0], item[1], item[2]))
    source_label = path.name
    if additional_path.is_file() and path != additional_path:
        inspected_additional = inspect_csv(additional_path)
        if inspected_additional is None:
            raise ValueError(f"Could not read the bundled dataset {additional_path.name}.")
        additional_frame, _ = inspected_additional
        additional_frame = normalize_cardekho_v4(additional_frame)
        if target != "price":
            frame = frame.rename(columns={target: "price"})
            target = "price"
        frame = pd.concat([frame, additional_frame], ignore_index=True, sort=False)
        source_label = f"{path.name} + {additional_path.name}"
        print(
            f"Merged {len(additional_frame):,} records from {additional_path.name} "
            "after mapping compatible car and price fields."
        )
    print(f"Selected {source_label}: {len(frame):,} source records; target column is {target!r}.")
    return frame, target, source_label


def display_label(column: str) -> str:
    label = re.sub(r"[_()]+", " ", column).strip()
    label = re.sub(r"\s+", " ", label)
    return label[:1].upper() + label[1:]


def prepare_dataset(
    source: pd.DataFrame, target: str, reference_year: int | None = None
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], list[str]]:
    frame = source.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    target = next((column for column in frame.columns if normalized_name(column) == normalized_name(target)), target)
    if target not in frame.columns:
        raise ValueError("The selected target column disappeared while reading the dataset.")

    prices = pd.to_numeric(frame[target], errors="coerce")
    valid_target = prices.notna() & np.isfinite(prices) & (prices > 0)
    frame = frame.loc[valid_target].copy()
    frame[target] = prices.loc[valid_target].astype(float)
    dedupe_columns = [
        column
        for column in frame.columns
        if not ID_COLUMN.match(column.strip()) and column.strip()
    ]
    frame = frame.loc[~frame.duplicated(subset=dedupe_columns)].copy()
    prices = frame[target].astype(float)
    if len(frame) < 10:
        raise ValueError(
            f"Only {len(frame)} usable records have a positive numeric selling price; at least 10 are required."
        )

    omitted = [
        column
        for column in frame.columns
        if column == target or ID_COLUMN.match(column.strip()) or not column.strip()
    ]
    features = frame.drop(columns=omitted).copy()

    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    for column in features.columns:
        series = features[column]
        if pd.api.types.is_numeric_dtype(series):
            numeric_columns.append(column)
            features[column] = pd.to_numeric(series, errors="coerce")
            continue
        converted = pd.to_numeric(series, errors="coerce")
        observed = int(series.notna().sum())
        numeric_ratio = float(converted.notna().sum() / observed) if observed else 0.0
        if observed and numeric_ratio >= 0.9:
            numeric_columns.append(column)
            features[column] = converted
        else:
            categorical_columns.append(column)
            features[column] = series.map(
                lambda value: str(value).strip() if pd.notna(value) else np.nan
            )

    usable_features = [
        column
        for column in features.columns
        if features[column].notna().any() and features[column].nunique(dropna=True) > 1
    ]
    features = features[usable_features]
    numeric_columns = [column for column in numeric_columns if column in usable_features]
    categorical_columns = [column for column in categorical_columns if column in usable_features]
    if not usable_features:
        raise ValueError("No usable car feature columns remain after cleaning the dataset.")
    if len(features) < 10:
        raise ValueError(
            f"Only {len(features)} usable records remain after cleaning; at least 10 are required."
        )
    reference_year = reference_year or datetime.now().year
    engineered = add_engineered_features(features, reference_year)
    for column in ENGINEERED_COLUMNS:
        if column in engineered.columns:
            numeric_columns.append(column)
    features = engineered
    return features, prices.loc[features.index], numeric_columns, categorical_columns, omitted


def category_counts(series: pd.Series, limit: int = 18) -> dict[str, Any]:
    counts = series.dropna().astype(str).value_counts()
    return {"labels": counts.index[:limit].tolist(), "values": counts.iloc[:limit].astype(int).tolist()}


def histogram(series: pd.Series, bins: int = 18) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return {"labels": [], "values": []}
    counts, edges = np.histogram(values, bins=min(bins, max(1, len(np.unique(values)))))
    labels = [
        f"{edges[index]:,.0f}–{edges[index + 1]:,.0f}"
        for index in range(len(counts))
    ]
    return {"labels": labels, "values": counts.astype(int).tolist()}


def build_analysis(
    features: pd.DataFrame, prices: pd.Series, target_name: str
) -> dict[str, Any]:
    raw = features.copy()
    raw[target_name] = prices
    normalized_columns = {normalized_name(column): column for column in raw.columns}

    def find_column(*terms: str) -> str | None:
        return next(
            (
                column
                for normalized, column in normalized_columns.items()
                if any(term in normalized for term in terms)
            ),
            None,
        )

    fuel_column = find_column("fuel", "fueltype")
    brand_column = find_column("brand", "make", "manufacturer")
    year_column = find_column("year", "manufactureyear", "modelyear")
    distance_column = find_column("distance", "kilomet", "mileage", "odometer")
    price_values = prices.to_numpy(dtype=float)
    charts: dict[str, Any] = {
        "price": histogram(prices),
        "fuel": category_counts(raw[fuel_column]) if fuel_column else None,
        "brand": category_counts(raw[brand_column], 15) if brand_column else None,
        "year": histogram(raw[year_column]) if year_column else None,
        "distance": histogram(raw[distance_column]) if distance_column else None,
    }
    return {
        "records": int(len(features)),
        "feature_count": int(features.shape[1]),
        "target_label": display_label(target_name),
        "average_price": float(np.mean(price_values)),
        "minimum_price": float(np.min(price_values)),
        "maximum_price": float(np.max(price_values)),
        "charts": charts,
    }


def make_preprocessor(
    numeric_columns: list[str], categorical_columns: list[str]
) -> ColumnTransformer:
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def feature_specs(
    features: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for column in features.columns:
        if column in ENGINEERED_COLUMNS:
            continue
        if column in numeric_columns:
            values = pd.to_numeric(features[column], errors="coerce").dropna()
            result[column] = {
                "label": display_label(column),
                "kind": "number",
                "minimum": float(values.min()) if not values.empty else 0,
                "maximum": float(values.max()) if not values.empty else 0,
                "step": "1" if pd.api.types.is_integer_dtype(features[column].dtype) else "any",
                "non_negative": bool(not values.empty and values.min() >= 0),
            }
        elif column in categorical_columns:
            options = sorted(features[column].dropna().astype(str).unique().tolist())
            result[column] = {
                "label": display_label(column),
                "kind": "category",
                "options": options,
                "free_text": len(options) > 100,
            }
    return result


def recommendation_fields(features: pd.DataFrame) -> dict[str, str | None]:
    normalized_columns = {normalized_name(column): column for column in features.columns}

    def find(*names: str) -> str | None:
        return next((normalized_columns[name] for name in names if name in normalized_columns), None)

    return {
        "brand": find("brand", "make", "manufacturer"),
        "model": find("modelname", "fullmodelname", "model"),
        "variant": find("fullmodelname", "variant"),
        "fuel": find("fueltype", "fuel"),
        "transmission": find("transmission", "gearbox"),
        "city": find("city", "location"),
        "year": find("year", "modelyear", "manufactureyear"),
        "distance": find("distancetravelledkms", "distance", "mileage", "odometer"),
    }


MODEL_NAMES = {
    "linear_regression": "Linear Regression",
    "decision_tree": "Decision Tree Regressor",
    "random_forest": "Random Forest Regressor",
    "random_forest_log": "Random Forest (log-price)",
    "extra_trees": "Extra Trees Regressor",
    "extra_trees_log": "Extra Trees (log-price)",
    "median_baseline": "Median Price Baseline",
}


def build_estimator(
    key: str, numeric_columns: list[str], categorical_columns: list[str]
) -> Pipeline | TransformedTargetRegressor:
    estimators = {
        "linear_regression": LinearRegression(),
        "decision_tree": DecisionTreeRegressor(random_state=42),
        "random_forest": RandomForestRegressor(random_state=42, n_jobs=-1),
        "extra_trees": ExtraTreesRegressor(random_state=42, n_jobs=-1),
        "median_baseline": DummyRegressor(strategy="median"),
    }
    model_key = key.removesuffix("_log")
    pipeline = Pipeline(
        [
            ("preprocessor", make_preprocessor(numeric_columns, categorical_columns)),
            ("regressor", estimators[model_key]),
        ]
    )
    if key.endswith("_log"):
        return TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log,
            inverse_func=np.exp,
            check_inverse=False,
        )
    return pipeline


def inner_pipeline(model: Pipeline | TransformedTargetRegressor) -> Pipeline:
    if isinstance(model, TransformedTargetRegressor):
        return model.regressor_
    return model


def outlier_analysis(features: pd.DataFrame, prices: pd.Series) -> dict[str, Any]:
    result: dict[str, Any] = {}
    numeric = features.select_dtypes(include=np.number)
    for column, series in numeric.items():
        values = series.replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = float(q3 - q1)
        lower = float(q1 - 1.5 * iqr)
        upper = float(q3 + 1.5 * iqr)
        result[column] = {
            "lower_fence": lower,
            "upper_fence": upper,
            "flagged": int(((values < lower) | (values > upper)).sum()),
            "records_retained": int(len(values)),
        }
    q1, q3 = prices.quantile([0.25, 0.75])
    iqr = float(q3 - q1)
    lower, upper = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
    result["target_price"] = {
        "lower_fence": lower,
        "upper_fence": upper,
        "flagged": int(((prices < lower) | (prices > upper)).sum()),
        "records_retained": int(len(prices)),
    }
    return result


def compute_shap_values(
    pipeline: Pipeline | TransformedTargetRegressor,
    rows: pd.DataFrame,
    background: pd.DataFrame | None = None,
) -> tuple[np.ndarray, float]:
    import shap

    fitted_pipeline = inner_pipeline(pipeline)
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    estimator = fitted_pipeline.named_steps["regressor"]
    transformed = preprocessor.transform(rows)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    if isinstance(estimator, DummyRegressor):
        return np.zeros((len(rows), len(rows.columns))), float(estimator.constant_[0])
    if isinstance(estimator, LinearRegression):
        reference = background if background is not None else rows
        transformed_background = preprocessor.transform(reference)
        if hasattr(transformed_background, "toarray"):
            transformed_background = transformed_background.toarray()
        explainer = shap.LinearExplainer(estimator, transformed_background)
    else:
        explainer = shap.TreeExplainer(estimator)
    values = np.asarray(
        explainer.shap_values(transformed, check_additivity=False)
        if not isinstance(estimator, LinearRegression)
        else explainer.shap_values(transformed)
    )
    if values.ndim == 3:
        values = values[..., 0]
    feature_names = preprocessor.get_feature_names_out().tolist()
    grouped = np.zeros((len(rows), len(rows.columns)), dtype=float)
    for column_index, column in enumerate(rows.columns):
        encoded_names = [
            index
            for index, name in enumerate(feature_names)
            if name == f"numeric__{column}"
            or name.startswith(f"categorical__{column}_")
        ]
        if encoded_names:
            grouped[:, column_index] = values[:, encoded_names].sum(axis=1)
    expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    return grouped, float(expected[0]) if len(expected) else 0.0


def conformal_error_quantile(errors: np.ndarray, coverage: float = 0.9) -> float:
    ordered = np.sort(np.asarray(errors, dtype=float))
    if not len(ordered):
        raise ValueError("Cannot calibrate a prediction range without validation errors.")
    rank = min(math.ceil((len(ordered) + 1) * coverage), len(ordered))
    return float(ordered[rank - 1])


def train() -> dict[str, Any]:
    source, target, source_label = load_dataset()
    model_reference_year = datetime.now().year
    features, prices, numeric_columns, categorical_columns, omitted = prepare_dataset(
        source, target, model_reference_year
    )
    fields = recommendation_fields(features)
    group_column = fields["model"] or fields["brand"]
    groups = features[group_column].fillna("Unknown").astype(str) if group_column else None
    if groups is None or groups.nunique() < 6:
        group_column = None
        groups = pd.Series(features.index.astype(str), index=features.index)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_indices, test_indices = next(splitter.split(features, prices, groups))
    x_train, x_test = features.iloc[train_indices], features.iloc[test_indices]
    y_train, y_test = prices.iloc[train_indices], prices.iloc[test_indices]
    groups_train = groups.iloc[train_indices]
    cv = GroupKFold(n_splits=min(5, int(groups_train.nunique())))

    parameter_distributions: dict[str, list[dict[str, list[Any]]]] = {}
    for model_key in ("random_forest", "extra_trees"):
        spaces = [
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [8, 12, 16, 24, None],
                "min_samples_leaf": [2, 3, 5, 8, 12],
                "min_samples_split": [2, 5, 10, 20],
                "max_features": [0.5, 0.7, 0.9, 1.0, "sqrt"],
                "min_impurity_decrease": [0.0, 0.0001, 0.001],
            },
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [8, 12, 16, 24, None],
                "min_samples_leaf": [2, 3, 5, 8, 12],
                "min_samples_split": [2, 5, 10, 20],
                "max_features": [0.5, 0.7, 0.9, 1.0, "sqrt"],
                "bootstrap": [True],
                "max_samples": [0.65, 0.8, 0.95],
                "min_impurity_decrease": [0.0, 0.0001, 0.001],
            },
        ]
        parameter_distributions[model_key] = [
            {f"regressor__{key}": values for key, values in space.items()}
            for space in spaces
        ]
        parameter_distributions[f"{model_key}_log"] = [
            {f"regressor__{name}": values for name, values in space.items()}
            for space in parameter_distributions[model_key]
        ]
    parameter_distributions["decision_tree"] = [
        {
            "regressor__max_depth": [4, 6, 8, 12, 16, None],
            "regressor__min_samples_leaf": [2, 4, 8, 12, 20],
            "regressor__min_samples_split": [2, 5, 10, 20],
            "regressor__max_features": [None, 0.7, 1.0],
        }
    ]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    actual = y_test.to_numpy(dtype=float)
    metrics: dict[str, dict[str, float | str]] = {}
    predictions: dict[str, np.ndarray] = {}
    fitted_models: dict[str, Pipeline | TransformedTargetRegressor] = {}
    cv_mae: dict[str, float] = {}
    train_mae: dict[str, float] = {}

    for key, label in MODEL_NAMES.items():
        pipeline = build_estimator(key, numeric_columns, categorical_columns)
        if key in parameter_distributions:
            search = RandomizedSearchCV(
                pipeline,
                parameter_distributions[key],
                n_iter=8,
                scoring="neg_mean_absolute_error",
                cv=cv,
                random_state=42,
                n_jobs=1,
                refit=True,
                error_score="raise",
            )
            search.fit(x_train, y_train, groups=groups_train)
            pipeline = search.best_estimator_
            cv_mae[key] = float(-search.best_score_)
        else:
            scores = cross_val_score(
                pipeline,
                x_train,
                y_train,
                groups=groups_train,
                cv=cv,
                scoring="neg_mean_absolute_error",
                n_jobs=1,
            )
            cv_mae[key] = float(-np.mean(scores))
            pipeline.fit(x_train, y_train)
        fitted_models[key] = pipeline
        predicted = np.asarray(pipeline.predict(x_test), dtype=float)
        train_predicted = np.asarray(pipeline.predict(x_train), dtype=float)
        predictions[key] = predicted
        errors = predicted - actual
        train_mae[key] = float(mean_absolute_error(y_train, train_predicted))
        metrics[key] = {
            "name": label,
            "cv_mae": cv_mae[key],
            "train_mae": train_mae[key],
            "mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(y_test, predicted)),
            "median_absolute_error": float(median_absolute_error(actual, predicted)),
            "mape_percent": float(mean_absolute_percentage_error(actual, predicted) * 100),
            "within_10_percent": float(np.mean(np.abs(errors) / actual <= 0.1) * 100),
            "within_20_percent": float(np.mean(np.abs(errors) / actual <= 0.2) * 100),
        }

    best_key = min(cv_mae, key=cv_mae.get)
    train_group_cv = GroupKFold(n_splits=min(5, int(groups_train.nunique())))
    calibration_predictions = cross_val_predict(
        fitted_models[best_key],
        x_train,
        y_train,
        groups=groups_train,
        cv=train_group_cv,
        n_jobs=1,
    )
    interval_error = conformal_error_quantile(
        np.abs(y_train.to_numpy(dtype=float) - calibration_predictions)
    )
    metrics[best_key]["test_coverage_90"] = float(
        np.mean(np.abs(actual - predictions[best_key]) <= interval_error) * 100
    )
    group_cv = GroupKFold(n_splits=min(5, int(groups.nunique())))
    out_of_fold_predictions = cross_val_predict(
        fitted_models[best_key],
        features,
        prices,
        groups=groups,
        cv=group_cv,
        n_jobs=1,
    )

    learning_sizes, learning_train_scores, learning_validation_scores = learning_curve(
        fitted_models[best_key],
        x_train,
        y_train,
        groups=groups_train,
        cv=GroupKFold(n_splits=min(3, int(groups_train.nunique()))),
        train_sizes=[0.35, 0.65, 1.0],
        scoring="neg_mean_absolute_error",
        n_jobs=1,
        shuffle=True,
        random_state=42,
    )
    learning_curve_data = {
        "sizes": [int(size) for size in learning_sizes],
        "train_mae": (-np.mean(learning_train_scores, axis=1)).tolist(),
        "validation_mae": (-np.mean(learning_validation_scores, axis=1)).tolist(),
    }
    importance_by_model: dict[str, dict[str, Any]] = {}
    for key, model in fitted_models.items():
        permutation = permutation_importance(
            model,
            x_test,
            y_test,
            scoring="neg_mean_absolute_error",
            n_repeats=3,
            random_state=42,
            n_jobs=1,
        )
        importance_items = sorted(
            zip(features.columns, permutation.importances_mean),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:10]
        importance_by_model[key] = {
            "name": MODEL_NAMES[key],
            "labels": [str(name) for name, _ in importance_items],
            "values": [max(0.0, float(value)) for _, value in importance_items],
        }
    importance = importance_by_model[best_key]
    specs = feature_specs(features, numeric_columns, categorical_columns)
    analysis = build_analysis(features, prices, target)
    market_records = []
    for position, (index, row) in enumerate(features.iterrows()):
        record = {
            key: (
                None
                if pd.isna(value)
                else value.item()
                if isinstance(value, np.generic)
                else value
            )
            for key, value in row.items()
        }
        record["listed_price"] = float(prices.loc[index])
        record["estimated_price"] = float(out_of_fold_predictions[position])
        record["record_id"] = position
        market_records.append(record)
    joblib.dump(
        {"records": market_records, "fields": fields},
        MODELS_DIR / "recommendation_data.pkl",
    )

    for pipeline in fitted_models.values():
        pipeline.fit(features, prices)
    shap_sample = features.sample(min(100, len(features)), random_state=42)
    shap_background = features.sample(min(100, len(features)), random_state=21)
    shap_values, shap_base = compute_shap_values(
        fitted_models[best_key], shap_sample, shap_background
    )
    shap_summary_points = []
    for row_index, (_, row) in enumerate(shap_sample.iterrows()):
        for column_index, column in enumerate(features.columns):
            raw_value = row[column]
            numeric_value = None
            try:
                numeric_value = float(raw_value)
                if not math.isfinite(numeric_value):
                    numeric_value = None
            except (TypeError, ValueError):
                pass
            shap_summary_points.append(
                {
                    "feature": display_label(str(column)),
                    "feature_index": column_index,
                    "value": str(raw_value),
                    "value_numeric": numeric_value,
                    "shap_value": float(shap_values[row_index, column_index]),
                }
            )
    shap_global = {
        "base_value": shap_base,
        "output_scale": "log-price" if best_key.endswith("_log") else "price",
        "summary_features": [display_label(str(column)) for column in features.columns],
        "summary_points": shap_summary_points,
        "mean_absolute": {
            display_label(str(column)): float(np.mean(np.abs(shap_values[:, index])))
            for index, column in enumerate(features.columns)
        },
    }
    for key, pipeline in fitted_models.items():
        joblib.dump(pipeline, MODELS_DIR / f"{key}.pkl")
    metadata: dict[str, Any] = {
        "source_file": source_label,
        "target_column": target,
        "target_label": display_label(target),
        "feature_columns": features.columns.tolist(),
        "raw_feature_columns": [
            column for column in features.columns if column not in ENGINEERED_COLUMNS
        ],
        "engineered_features": [
            column for column in features.columns if column in ENGINEERED_COLUMNS
        ],
        "model_reference_year": model_reference_year,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "excluded_columns": omitted,
        "feature_specs": specs,
        "metrics": metrics,
        "best_model": best_key,
        "group_column": group_column,
        "split_description": (
            f"Group holdout by {group_column}"
            if group_column
            else "Seeded row holdout (insufficient distinct model groups)"
        ),
        "test_records": int(len(x_test)),
        "cv_folds": int(cv.n_splits),
        "interval_error_90": interval_error,
        "recommendation_fields": fields,
        "market_data_note": "CSV listing prices are a historical snapshot; the source contains no listing dates or live-market feed.",
        "actual_vs_predicted": {
            "actual": actual.tolist(),
            "predicted": predictions[best_key].tolist(),
        },
        "residuals": (actual - predictions[best_key]).tolist(),
        "feature_importance": importance,
        "feature_importance_by_model": importance_by_model,
        "learning_curve": learning_curve_data,
        "outlier_analysis": outlier_analysis(features, prices),
        "shap": shap_global,
        "analysis": analysis,
    }
    joblib.dump(metadata, MODELS_DIR / "model_metadata.pkl")
    with (MODELS_DIR / "model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    print("\nGrouped validation MAE and untouched group-holdout test results:")
    for key, metric in metrics.items():
        print(
            f"{metric['name']}: CV MAE {metric['cv_mae']:,.0f}, "
            f"test MAE {metric['mae']:,.0f}, RMSE {metric['rmse']:,.0f}, "
            f"R2 {metric['r2']:.3f}"
        )
    print(f"\nSelected by grouped CV MAE: {metrics[best_key]['name']}")
    print(f"90% absolute-error interval: +/- {interval_error:,.0f}")
    print(f"Saved model pipelines, market data and metadata in {MODELS_DIR}")
    return metadata


if __name__ == "__main__":
    try:
        train()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Training error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
