from __future__ import annotations

import re
from typing import Any

import pandas as pd


ENGINEERED_COLUMNS = ("car_age", "mileage_per_year")


def normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def add_engineered_features(
    features: pd.DataFrame, reference_year: int
) -> pd.DataFrame:
    result = features.copy()
    columns = {normalized_name(column): column for column in result.columns}
    year_column = next(
        (
            columns[name]
            for name in ("year", "modelyear", "manufactureyear")
            if name in columns
        ),
        None,
    )
    distance_column = next(
        (
            columns[name]
            for name in ("distancetravelledkms", "distance", "mileage", "odometer")
            if name in columns
        ),
        None,
    )
    if year_column is not None:
        age = (reference_year - pd.to_numeric(result[year_column], errors="coerce")).clip(lower=0)
        result["car_age"] = age
        if distance_column is not None:
            distance = pd.to_numeric(result[distance_column], errors="coerce")
            result["mileage_per_year"] = distance / age.clip(lower=1)
    return result


def finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if pd.notna(number) and number not in (float("inf"), float("-inf")) else None
