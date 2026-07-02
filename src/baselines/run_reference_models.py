"""Pipeline for reference-model predictions on CV and test windows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.baselines.common import PROJECT_ROOT, add_training_standardization, load_modeling_table
from src.baselines.median_baseline import fit_predict as fit_predict_median
from src.baselines.persistence import fit_predict as fit_predict_persistence
from src.baselines.sarimax import fit_predict as fit_predict_sarimax
from src.evaluation.time_splits import (
    SPLITS_PATH,
    iter_window_rows,
    make_all_splits,
    make_final_test_split,
    make_rolling_origin_splits,
    save_splits,
)

CV_PREDICTIONS_PATH = PROJECT_ROOT / "results" / "predictions" / "cv_predictions.csv"
TEST_PREDICTIONS_PATH = PROJECT_ROOT / "results" / "predictions" / "test_predictions.csv"


def _fit_predict_reference_models(train: pd.DataFrame, prediction_data: pd.DataFrame, fold: str | None) -> list[pd.DataFrame]:
    return [
        fit_predict_median(train, prediction_data, fold=fold),
        fit_predict_persistence(train, prediction_data, fold=fold),
        fit_predict_sarimax(train, prediction_data, fold=fold),
    ]


def run_time_ordered_reference_predictions(
    cv_output_path: Path = CV_PREDICTIONS_PATH,
    test_output_path: Path = TEST_PREDICTIONS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = load_modeling_table()
    save_splits(make_all_splits(data), SPLITS_PATH)

    cv_frames: list[pd.DataFrame] = []
    for window, _, _ in iter_window_rows(data, make_rolling_origin_splits(data)):
        train_mask = data.index <= window.train_end_idx
        standardized = add_training_standardization(data, train_mask)
        train = standardized.iloc[window.train_start_idx : window.train_end_idx + 1].copy().reset_index(drop=True)
        validation = standardized.iloc[window.prediction_start_idx : window.prediction_end_idx + 1].copy().reset_index(drop=True)
        cv_frames.extend(_fit_predict_reference_models(train, validation, fold=window.name))

    test_window = make_final_test_split(data)
    train_mask = data.index <= test_window.train_end_idx
    standardized = add_training_standardization(data, train_mask)
    train = standardized.iloc[test_window.train_start_idx : test_window.train_end_idx + 1].copy().reset_index(drop=True)
    test = standardized.iloc[test_window.prediction_start_idx : test_window.prediction_end_idx + 1].copy().reset_index(drop=True)
    test_frames = _fit_predict_reference_models(train, test, fold=None)

    cv_predictions = pd.concat(cv_frames, ignore_index=True)
    test_predictions = pd.concat(test_frames, ignore_index=True)

    cv_output_path.parent.mkdir(parents=True, exist_ok=True)
    cv_predictions.to_csv(cv_output_path, index=False)
    test_predictions.to_csv(test_output_path, index=False)

    return cv_predictions, test_predictions


if __name__ == "__main__":
    cv_frame, test_frame = run_time_ordered_reference_predictions()
    print("CV predictions:")
    print(cv_frame.groupby(["fold", "model"]).size().to_string())
    print("\nTest predictions:")
    print(test_frame.groupby("model").size().to_string())
    print(f"\nWrote: {CV_PREDICTIONS_PATH}")
    print(f"Wrote: {TEST_PREDICTIONS_PATH}")
    print(f"Wrote: {SPLITS_PATH}")
