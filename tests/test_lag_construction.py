import numpy as np
import pandas as pd

from src.data.prepare_data import add_hourly_grid, add_model_features, load_raw_modeling_data, model_ready_rows


def test_lagged_pm10_matches_previous_hour():
    featured = add_model_features(add_hourly_grid(load_raw_modeling_data()))
    ready = model_ready_rows(featured)
    featured_by_time = featured.set_index("datetime")

    previous_datetimes = ready["datetime"] - pd.Timedelta(hours=1)
    previous_pm10 = featured_by_time.loc[previous_datetimes, "PM10"].to_numpy(dtype=float)

    assert np.allclose(ready["pm10_prev"].to_numpy(dtype=float), previous_pm10)
    assert ready["pm10_prev"].notna().all()
