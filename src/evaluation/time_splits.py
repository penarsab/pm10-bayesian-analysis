"""Chronological split definitions for rolling validation and final testing."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.baselines.common import PROJECT_ROOT, load_modeling_table
from src.config import config_section


SPLITS_PATH = PROJECT_ROOT / "results" / "splits" / "splits.json"
FORECAST_CONFIG = config_section("forecast")


@dataclass(frozen=True)
class WindowDefinition:
    name: str
    train_start_idx: int
    train_end_idx: int
    prediction_start_idx: int
    prediction_end_idx: int
    train_start: str
    train_end: str
    prediction_start: str
    prediction_end: str
    train_rows: int
    prediction_rows: int


def _fraction_index(n_rows: int, fraction: float) -> int:
    return int(np.floor(n_rows * fraction))


def _window_from_indices(
    data: pd.DataFrame,
    name: str,
    train_start_idx: int,
    train_end_exclusive: int,
    prediction_start_idx: int,
    prediction_end_exclusive: int,
) -> WindowDefinition:
    if not 0 <= train_start_idx < train_end_exclusive <= prediction_start_idx < prediction_end_exclusive <= len(data):
        raise ValueError(f"Invalid split boundaries for {name}.")

    train = data.iloc[train_start_idx:train_end_exclusive]
    prediction = data.iloc[prediction_start_idx:prediction_end_exclusive]

    return WindowDefinition(
        name=name,
        train_start_idx=train_start_idx,
        train_end_idx=train_end_exclusive - 1,
        prediction_start_idx=prediction_start_idx,
        prediction_end_idx=prediction_end_exclusive - 1,
        train_start=train["datetime"].iloc[0].isoformat(),
        train_end=train["datetime"].iloc[-1].isoformat(),
        prediction_start=prediction["datetime"].iloc[0].isoformat(),
        prediction_end=prediction["datetime"].iloc[-1].isoformat(),
        train_rows=len(train),
        prediction_rows=len(prediction),
    )


def make_rolling_origin_splits(data: pd.DataFrame) -> list[WindowDefinition]:
    n_rows = len(data)
    initial_train_fraction = float(FORECAST_CONFIG["initial_train_fraction"])
    validation_window_fraction = float(FORECAST_CONFIG["validation_window_fraction"])
    number_of_validation_folds = int(FORECAST_CONFIG["number_of_validation_folds"])

    windows = []
    for fold_index in range(number_of_validation_folds):
        train_fraction = initial_train_fraction + fold_index * validation_window_fraction
        validation_fraction = train_fraction + validation_window_fraction
        train_end = _fraction_index(n_rows, train_fraction)
        validation_end = _fraction_index(n_rows, validation_fraction)
        windows.append(
            _window_from_indices(
                data=data,
                name=f"fold_{fold_index + 1}",
                train_start_idx=0,
                train_end_exclusive=train_end,
                prediction_start_idx=train_end,
                prediction_end_exclusive=validation_end,
            )
        )
    return windows


def make_final_test_split(data: pd.DataFrame) -> WindowDefinition:
    n_rows = len(data)
    train_end = _fraction_index(n_rows, 1.0 - float(FORECAST_CONFIG["test_fraction"]))
    return _window_from_indices(
        data=data,
        name="test",
        train_start_idx=0,
        train_end_exclusive=train_end,
        prediction_start_idx=train_end,
        prediction_end_exclusive=n_rows,
    )


def make_all_splits(data: pd.DataFrame) -> dict[str, object]:
    cv_splits = make_rolling_origin_splits(data)
    final_test = make_final_test_split(data)
    first_fold = cv_splits[0]
    last_fold = cv_splits[-1]
    return {
        "n_rows": len(data),
        "datetime_start": data["datetime"].iloc[0].isoformat(),
        "datetime_end": data["datetime"].iloc[-1].isoformat(),
        "rule": (
            "Chronological split: rolling-origin validation from "
            f"{first_fold.train_rows / len(data):.2f} to {(last_fold.prediction_end_idx + 1) / len(data):.2f} "
            f"and final test fraction {float(FORECAST_CONFIG['test_fraction']):.2f}."
        ),
        "cv": [asdict(split) for split in cv_splits],
        "test": asdict(final_test),
    }


def save_splits(splits: dict[str, object], output_path: Path = SPLITS_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return output_path


def iter_window_rows(data: pd.DataFrame, windows: Iterable[WindowDefinition]) -> Iterable[tuple[WindowDefinition, pd.DataFrame, pd.DataFrame]]:
    for window in windows:
        train = data.iloc[window.train_start_idx : window.train_end_idx + 1].copy().reset_index(drop=True)
        prediction = data.iloc[window.prediction_start_idx : window.prediction_end_idx + 1].copy().reset_index(drop=True)
        yield window, train, prediction


def main() -> None:
    data = load_modeling_table()
    splits = make_all_splits(data)
    output_path = save_splits(splits)
    print(json.dumps(splits, indent=2))
    print(f"\nWrote: {output_path}")


if __name__ == "__main__":
    main()
