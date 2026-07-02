from src.data.prepare_data import load_modeling_table
from src.evaluation.time_splits import iter_window_rows, make_final_test_split, make_rolling_origin_splits


def test_time_splits_are_ordered_and_disjoint():
    data = load_modeling_table()
    windows = [*make_rolling_origin_splits(data), make_final_test_split(data)]

    for window, train, prediction in iter_window_rows(data, windows):
        assert train["datetime"].max() < prediction["datetime"].min(), window.name
        assert set(train["datetime"]).isdisjoint(set(prediction["datetime"])), window.name
