"""Shared constants and prediction-frame helpers for reference models."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from src.data.prepare_data import (
    DATA_PATH,
    DAY_COS_COLUMNS,
    DAY_PERIOD_HOURS,
    DAY_SIN_COLUMNS,
    FOURIER_COLUMNS,
    FOURIER_ORDER,
    METEO_RAW_COLUMNS,
    METEO_Z_COLUMNS,
    PROJECT_ROOT,
    SARIMAX_EXOG_COLUMNS,
    YEAR_COS_COLUMNS,
    YEAR_PERIOD_HOURS,
    YEAR_SIN_COLUMNS,
    add_training_standardization,
    load_modeling_table,
)

PREDICTION_QUANTILES = {
    "q025": 0.025,
    "q05": 0.05,
    "q10": 0.10,
    "q25": 0.25,
    "q50": 0.50,
    "q75": 0.75,
    "q90": 0.90,
    "q95": 0.95,
    "q975": 0.975,
}


@dataclass(frozen=True)
class TimeSplit:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    prediction_start: pd.Timestamp
    prediction_end: pd.Timestamp


def deterministic_prediction_frame(
    data: pd.DataFrame,
    values: np.ndarray,
    model_name: str,
    fold: str | None = None,
) -> pd.DataFrame:
    values = np.asarray(values, dtype=float)
    frame = pd.DataFrame(
        {
            "datetime": data["datetime"].to_numpy(),
            "fold": fold,
            "observed_pm10": data["PM10"].to_numpy(dtype=float),
            "model": model_name,
            "point_mean": values,
            "point_median": values,
        }
    )
    for column in PREDICTION_QUANTILES:
        frame[column] = values
    return frame


def lognormal_prediction_frame(
    data: pd.DataFrame,
    mean_log: np.ndarray,
    se_log: np.ndarray,
    model_name: str,
    fold: str | None = None,
) -> pd.DataFrame:
    mean_log = np.asarray(mean_log, dtype=float)
    se_log = np.asarray(se_log, dtype=float)
    se_log = np.where(np.isfinite(se_log) & (se_log > 0), se_log, 0.0)

    frame = pd.DataFrame(
        {
            "datetime": data["datetime"].to_numpy(),
            "fold": fold,
            "observed_pm10": data["PM10"].to_numpy(dtype=float),
            "model": model_name,
            "point_mean": np.exp(mean_log + 0.5 * se_log**2),
            "point_median": np.exp(mean_log),
        }
    )

    normal = NormalDist()
    for column, probability in PREDICTION_QUANTILES.items():
        frame[column] = np.exp(mean_log + normal.inv_cdf(probability) * se_log)
    return frame
