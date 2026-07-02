"""Persistence reference model using previous-hour PM10."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import deterministic_prediction_frame


class PersistenceBaseline:
    """B1 baseline: predict PM10 at t with the observed PM10 at t-1."""

    def fit(self, train: pd.DataFrame | None = None) -> "PersistenceBaseline":
        return self

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        if "pm10_prev" not in data:
            raise ValueError("Persistence baseline requires a pm10_prev column.")
        values = data["pm10_prev"].to_numpy(dtype=float)
        if np.isnan(values).any():
            raise ValueError("Persistence predictions contain NaN values; check one-hour lag construction.")
        return values

    def predict_frame(self, data: pd.DataFrame, fold: str | None = None) -> pd.DataFrame:
        return deterministic_prediction_frame(data, self.predict(data), "B1_persistence", fold)


def fit_predict(
    train: pd.DataFrame,
    prediction_data: pd.DataFrame,
    fold: str | None = None,
) -> pd.DataFrame:
    return PersistenceBaseline().fit(train).predict_frame(prediction_data, fold)
