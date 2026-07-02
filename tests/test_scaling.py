import numpy as np
import pandas as pd

from src.data.prepare_data import METEO_Z_COLUMNS, add_training_standardization


def test_standardization_uses_training_window_only():
    data = pd.DataFrame(
        {
            "datetime": pd.date_range("2024-01-01 00:00:00", periods=4, freq="h"),
            "PM10": [10.0, 20.0, 30.0, 40.0],
            "z": np.log([10.0, 20.0, 30.0, 40.0]),
            "temp_lag1": [10.0, 12.0, 1000.0, 1000.0],
            "humidity_lag1": [50.0, 54.0, -999.0, -999.0],
            "windspeed_lag1": [2.0, 6.0, 500.0, 500.0],
            "pressure_lag1": [1000.0, 1004.0, 2000.0, 2000.0],
            "log_pm10_prev": np.log([8.0, 10.0, 20.0, 30.0]),
        }
    )
    train_mask = pd.Series([True, True, False, False], index=data.index)

    standardized = add_training_standardization(data, train_mask)

    for column in METEO_Z_COLUMNS:
        assert np.isclose(standardized.loc[train_mask, column].mean(), 0.0)
        assert np.isclose(standardized.loc[train_mask, column].std(ddof=0), 1.0)

    assert standardized.loc[2, "temp_z"] > 900.0
    expected_center = data.loc[train_mask, "z"].mean()
    assert np.allclose(
        standardized["log_pm10_prev_centered"],
        data["log_pm10_prev"] - expected_center,
    )
