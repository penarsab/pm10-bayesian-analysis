"""SARIMAX reference model with meteorological and Fourier regressors."""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .common import SARIMAX_EXOG_COLUMNS, lognormal_prediction_frame


class SarimaxBenchmark:
    """B2 benchmark: log-PM10 SARIMAX with meteorological and Fourier exogenous regressors."""

    def __init__(
        self,
        order: tuple[int, int, int] = (1, 0, 0),
        seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0),
        trend: str = "c",
    ) -> None:
        self.order = order
        self.seasonal_order = seasonal_order
        self.trend = trend
        self.result_ = None
        self.residual_scale_: float | None = None

    def fit(self, train: pd.DataFrame) -> "SarimaxBenchmark":
        endog = train["z"].to_numpy(dtype=float)
        exog = train[SARIMAX_EXOG_COLUMNS].to_numpy(dtype=float)

        model = SARIMAX(
            endog=endog,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=self.trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.result_ = model.fit(disp=False)
        self.residual_scale_ = float(np.sqrt(max(self.result_.scale, 0.0)))
        return self

    def predict_log(self, prediction_data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.result_ is None:
            raise RuntimeError("SarimaxBenchmark must be fitted before prediction.")

        exog = prediction_data[SARIMAX_EXOG_COLUMNS].to_numpy(dtype=float)
        forecast = self.result_.get_forecast(steps=len(prediction_data), exog=exog)
        mean_log = np.asarray(forecast.predicted_mean, dtype=float)

        se_mean = np.asarray(forecast.se_mean, dtype=float)
        if self.residual_scale_ is not None:
            se_log = np.sqrt(se_mean**2 + self.residual_scale_**2)
        else:
            se_log = se_mean
        return mean_log, se_log

    def predict_frame(self, prediction_data: pd.DataFrame, fold: str | None = None) -> pd.DataFrame:
        mean_log, se_log = self.predict_log(prediction_data)
        return lognormal_prediction_frame(prediction_data, mean_log, se_log, "B2_sarimax", fold)


def fit_predict(
    train: pd.DataFrame,
    prediction_data: pd.DataFrame,
    fold: str | None = None,
) -> pd.DataFrame:
    return SarimaxBenchmark().fit(train).predict_frame(prediction_data, fold)
