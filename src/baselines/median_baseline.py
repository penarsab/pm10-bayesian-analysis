"""Historical median reference model for PM10 forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import deterministic_prediction_frame


class HistoricalMedianBaseline:
    """B0 baseline: predict the training-set PM10 median."""

    def __init__(self) -> None:
        self.median_: float | None = None

    def fit(self, train: pd.DataFrame) -> "HistoricalMedianBaseline":
        values = train["PM10"].to_numpy(dtype=float)
        if len(values) == 0:
            raise ValueError("Cannot fit median baseline on an empty training set.")
        self.median_ = float(np.median(values))
        return self

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        if self.median_ is None:
            raise RuntimeError("HistoricalMedianBaseline must be fitted before prediction.")
        return np.full(len(data), self.median_, dtype=float)

    def predict_frame(self, data: pd.DataFrame, fold: str | None = None) -> pd.DataFrame:
        return deterministic_prediction_frame(data, self.predict(data), "B0_historical_median", fold)


def fit_predict(
    train: pd.DataFrame,
    prediction_data: pd.DataFrame,
    fold: str | None = None,
) -> pd.DataFrame:
    return HistoricalMedianBaseline().fit(train).predict_frame(prediction_data, fold)
