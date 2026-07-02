"""Preparation of model-ready hourly PM10 and meteorological data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, config_section, project_path


DATA_CONFIG = config_section("data")
FORECAST_CONFIG = config_section("forecast")
SEASONALITY_CONFIG = config_section("seasonality")

DATA_PATH = project_path(DATA_CONFIG["modelling_file"])
SCALER_DIR = PROJECT_ROOT / "results" / "scalers"
DATA_FREQUENCY = DATA_CONFIG["frequency"]
ANNUAL_HARMONICS = int(SEASONALITY_CONFIG["annual_harmonics"])
DAILY_HARMONICS = int(SEASONALITY_CONFIG["daily_harmonics"])
FOURIER_ORDER = ANNUAL_HARMONICS
YEAR_PERIOD_HOURS = 24 * 365.25
DAY_PERIOD_HOURS = 24.0

LAG_COLUMNS = {
    "temp": "temp_lag1",
    "humidity": "humidity_lag1",
    "windspeed": "windspeed_lag1",
    "sealevelpressure": "pressure_lag1",
}

METEO_RAW_COLUMNS = {
    "temp_z": "temp_lag1",
    "humidity_z": "humidity_lag1",
    "wind_speed_z": "windspeed_lag1",
    "pressure_z": "pressure_lag1",
}
METEO_Z_COLUMNS = list(METEO_RAW_COLUMNS.keys())
YEAR_SIN_COLUMNS = [f"year_sin_{k}" for k in range(1, ANNUAL_HARMONICS + 1)]
YEAR_COS_COLUMNS = [f"year_cos_{k}" for k in range(1, ANNUAL_HARMONICS + 1)]
DAY_SIN_COLUMNS = [f"day_sin_{k}" for k in range(1, DAILY_HARMONICS + 1)]
DAY_COS_COLUMNS = [f"day_cos_{k}" for k in range(1, DAILY_HARMONICS + 1)]
FOURIER_COLUMNS = YEAR_SIN_COLUMNS + YEAR_COS_COLUMNS + DAY_SIN_COLUMNS + DAY_COS_COLUMNS
SARIMAX_EXOG_COLUMNS = METEO_Z_COLUMNS + FOURIER_COLUMNS


@dataclass(frozen=True)
class PreparedData:
    raw: pd.DataFrame
    complete_grid: pd.DataFrame
    data: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    scaler_info: dict[str, object]
    scaler_path: Path


def _pandas_frequency(frequency: str) -> str:
    return {"hourly": "h"}.get(frequency, frequency)


def _configured_date(value: object) -> pd.Timestamp | None:
    return None if value is None else pd.Timestamp(value)


def _project_relative(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT))


def load_raw_modeling_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    raw = pd.read_csv(data_path, parse_dates=["datetime"])
    raw = raw[["datetime", "PM10", "temp", "humidity", "windspeed", "sealevelpressure"]].copy()
    raw["datetime"] = pd.to_datetime(raw["datetime"]).dt.floor("h")
    raw["PM10"] = pd.to_numeric(raw["PM10"].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    raw = raw.drop_duplicates("datetime").sort_values("datetime")

    if (raw["PM10"].dropna() <= 0).any():
        raise ValueError("PM10 must be positive before log transformation.")

    start_date = _configured_date(DATA_CONFIG["start_date"])
    end_date = _configured_date(DATA_CONFIG["end_date"])
    if start_date is not None:
        raw = raw[raw["datetime"] >= start_date]
    if end_date is not None:
        raw = raw[raw["datetime"] <= end_date]

    return raw


def add_hourly_grid(raw: pd.DataFrame) -> pd.DataFrame:
    hourly_grid = pd.DataFrame(
        {"datetime": pd.date_range(raw["datetime"].min(), raw["datetime"].max(), freq=_pandas_frequency(DATA_FREQUENCY))}
    )
    data = hourly_grid.merge(raw, on="datetime", how="left")
    max_forward_fill_steps = DATA_CONFIG["max_forward_fill_steps"]
    if max_forward_fill_steps is not None:
        meteo_columns = ["temp", "humidity", "windspeed", "sealevelpressure"]
        data[meteo_columns] = data[meteo_columns].ffill(limit=int(max_forward_fill_steps))
    return data


def add_model_features(data_full: pd.DataFrame) -> pd.DataFrame:
    data_full = data_full.copy()
    data_full["month"] = data_full["datetime"].dt.month
    data_full["season_code"] = data_full["month"].apply(
        lambda month: 1 if month in [12, 1, 2] else 2 if month in [3, 4, 5] else 3 if month in [6, 7, 8] else 4
    )
    data_full["z"] = np.log(data_full["PM10"])

    for source_col, lag_col in LAG_COLUMNS.items():
        data_full[lag_col] = data_full[source_col].shift(1)

    data_full["pm10_prev"] = data_full["PM10"].shift(1)
    data_full["log_pm10_prev"] = np.log(data_full["pm10_prev"])
    data_full["hour_index"] = (
        (data_full["datetime"] - data_full["datetime"].min()).dt.total_seconds() / 3600.0
    )
    data_full["hour_of_day"] = data_full["datetime"].dt.hour.astype(float)

    for k in range(1, ANNUAL_HARMONICS + 1):
        data_full[f"year_sin_{k}"] = np.sin(2 * np.pi * k * data_full["hour_index"] / YEAR_PERIOD_HOURS)
        data_full[f"year_cos_{k}"] = np.cos(2 * np.pi * k * data_full["hour_index"] / YEAR_PERIOD_HOURS)
    for k in range(1, DAILY_HARMONICS + 1):
        data_full[f"day_sin_{k}"] = np.sin(2 * np.pi * k * data_full["hour_of_day"] / DAY_PERIOD_HOURS)
        data_full[f"day_cos_{k}"] = np.cos(2 * np.pi * k * data_full["hour_of_day"] / DAY_PERIOD_HOURS)

    return data_full


def model_ready_rows(data_full: pd.DataFrame) -> pd.DataFrame:
    required_columns = [
        "PM10",
        "z",
        *LAG_COLUMNS.values(),
        "pm10_prev",
        "log_pm10_prev",
        *FOURIER_COLUMNS,
    ]
    return data_full.dropna(subset=required_columns).copy().reset_index(drop=True)


def load_modeling_table(data_path: Path = DATA_PATH) -> pd.DataFrame:
    raw = load_raw_modeling_data(data_path)
    return model_ready_rows(add_model_features(add_hourly_grid(raw)))


def add_training_standardization(data: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    standardized = data.copy()
    for z_col, raw_col in METEO_RAW_COLUMNS.items():
        mean = standardized.loc[train_mask, raw_col].mean()
        std = standardized.loc[train_mask, raw_col].std(ddof=0)
        if std == 0 or pd.isna(std):
            raise ValueError(f"Cannot standardize {raw_col}: training standard deviation is {std}")
        standardized[z_col] = (standardized[raw_col] - mean) / std

    z_train_mean = standardized.loc[train_mask, "z"].mean()
    standardized["log_pm10_prev_centered"] = standardized["log_pm10_prev"] - z_train_mean
    return standardized


def _split_masks(data: pd.DataFrame, train_fraction: float, validation_fraction: float) -> tuple[pd.Series, pd.Series, pd.Series]:
    train_end = int(np.floor(train_fraction * len(data)))
    validation_end = int(np.floor((train_fraction + validation_fraction) * len(data)))

    data["split"] = "test"
    data.loc[: train_end - 1, "split"] = "train"
    data.loc[train_end : validation_end - 1, "split"] = "validation"

    train_mask = data["split"] == "train"
    validation_mask = data["split"] == "validation"
    test_mask = data["split"] == "test"
    return train_mask, validation_mask, test_mask


def _scaler_metadata(
    data: pd.DataFrame,
    train_mask: pd.Series,
    validation_mask: pd.Series,
    test_mask: pd.Series,
    data_path: Path,
    fold_name: str,
) -> dict[str, object]:
    variables = {}
    for z_col, raw_col in METEO_RAW_COLUMNS.items():
        variables[raw_col] = {
            "mean": float(data.loc[train_mask, raw_col].mean()),
            "std": float(data.loc[train_mask, raw_col].std(ddof=0)),
            "standardized_column": z_col,
        }

    variables["log_pm10_prev"] = {
        "center_mean_z_train": float(data.loc[train_mask, "z"].mean()),
        "centered_column": "log_pm10_prev_centered",
    }

    return {
        "fold_name": fold_name,
        "source_file": _project_relative(data_path),
        "target": "PM10 at hour t",
        "frequency": DATA_FREQUENCY,
        "train_start": data.loc[train_mask, "datetime"].min().isoformat(),
        "train_end": data.loc[train_mask, "datetime"].max().isoformat(),
        "validation_start": data.loc[validation_mask, "datetime"].min().isoformat(),
        "validation_end": data.loc[validation_mask, "datetime"].max().isoformat(),
        "test_start": data.loc[test_mask, "datetime"].min().isoformat(),
        "test_end": data.loc[test_mask, "datetime"].max().isoformat(),
        "note": "Means and standard deviations are computed only on the training split.",
        "variables": variables,
        "fourier": {
            "year_period_hours": YEAR_PERIOD_HOURS,
            "day_period_hours": DAY_PERIOD_HOURS,
            "annual_harmonics": ANNUAL_HARMONICS,
            "daily_harmonics": DAILY_HARMONICS,
            "year_sin_columns": YEAR_SIN_COLUMNS,
            "year_cos_columns": YEAR_COS_COLUMNS,
            "day_sin_columns": DAY_SIN_COLUMNS,
            "day_cos_columns": DAY_COS_COLUMNS,
        },
    }


def prepare_holdout_data(
    data_path: Path = DATA_PATH,
    train_fraction: float | None = None,
    validation_fraction: float | None = None,
    fold_name: str = "holdout_60_20_20",
    scaler_dir: Path = SCALER_DIR,
    write_scaler: bool = True,
) -> PreparedData:
    train_fraction = float(FORECAST_CONFIG["initial_train_fraction"]) if train_fraction is None else train_fraction
    validation_fraction = (
        1.0 - train_fraction - float(FORECAST_CONFIG["test_fraction"])
        if validation_fraction is None
        else validation_fraction
    )
    if not 0 < train_fraction < 1 or not 0 <= validation_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave a non-empty test split.")

    raw = load_raw_modeling_data(data_path)
    complete_grid = add_model_features(add_hourly_grid(raw))
    data = model_ready_rows(complete_grid)

    train_mask, validation_mask, test_mask = _split_masks(data, train_fraction, validation_fraction)
    data = add_training_standardization(data, train_mask)
    scaler_info = _scaler_metadata(data, train_mask, validation_mask, test_mask, data_path, fold_name)

    scaler_path = scaler_dir / f"{fold_name}.json"
    if write_scaler:
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        scaler_path.write_text(json.dumps(scaler_info, indent=2), encoding="utf-8")

    return PreparedData(
        raw=raw,
        complete_grid=complete_grid,
        data=data,
        train=data.loc[train_mask].copy().reset_index(drop=True),
        validation=data.loc[validation_mask].copy().reset_index(drop=True),
        test=data.loc[test_mask].copy().reset_index(drop=True),
        scaler_info=scaler_info,
        scaler_path=scaler_path,
    )


def main() -> None:
    prepared = prepare_holdout_data()
    print(f"Source rows after duplicate removal: {len(prepared.raw):,}")
    print(f"Complete hourly grid rows: {len(prepared.complete_grid):,}")
    print(f"Model-ready rows after strict lagging: {len(prepared.data):,}")
    print(f"Train/validation/test rows: {len(prepared.train):,} / {len(prepared.validation):,} / {len(prepared.test):,}")
    print(f"Scaler metadata saved to: {prepared.scaler_path}")


if __name__ == "__main__":
    main()
