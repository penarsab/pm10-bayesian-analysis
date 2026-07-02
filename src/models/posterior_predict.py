"""Out-of-sample posterior predictive summaries for Bayesian PM10 models."""

from __future__ import annotations

import argparse
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from properscoring import crps_ensemble

from src.config import config_section, project_path
from src.data.prepare_data import (
    DAY_COS_COLUMNS,
    DAY_SIN_COLUMNS,
    METEO_Z_COLUMNS,
    YEAR_COS_COLUMNS,
    YEAR_SIN_COLUMNS,
    add_training_standardization,
    load_modeling_table,
)
from src.evaluation.time_splits import make_final_test_split, make_rolling_origin_splits


FITS_DIR = project_path(config_section("outputs")["cmdstan_dir"]).parent
CV_NETCDF_DIR = FITS_DIR / "cv"
FINAL_NETCDF_DIR = FITS_DIR / "final"
PREDICTIONS_DIR = project_path("results/predictions")
CV_PREDICTIONS_PATH = PREDICTIONS_DIR / "cv_predictions.csv"
TEST_PREDICTIONS_PATH = PREDICTIONS_DIR / "test_predictions.csv"

RANDOM_SEED = int(config_section("sampling")["seed"])
PREDICTIVE_DRAW_LIMIT = int(config_section("sampling")["draws"])
PREDICTION_CHUNK_SIZE = 256
CRPS_ENSEMBLE_SIZE = 201

MODEL_NAMES = {
    "m1": "M1_meteorological",
    "m2": "M2_fourier_seasonality",
    "m3": "M3_dynamic_regression",
}
FINAL_NETCDF = {
    "M1_meteorological": FINAL_NETCDF_DIR / "m1_final.nc",
    "M2_fourier_seasonality": FINAL_NETCDF_DIR / "m2_final.nc",
    "M3_dynamic_regression": FINAL_NETCDF_DIR / "m3_final.nc",
}
QUANTILES = {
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
BAYESIAN_MODELS = set(FINAL_NETCDF)


def _fold_label_for_path(fold_name: str) -> str:
    return fold_name.replace("fold_", "fold_0") if fold_name.startswith("fold_") else fold_name


def _draw_indices(n_draws: int, draw_limit: int, seed: int) -> np.ndarray:
    if n_draws <= draw_limit:
        return np.arange(n_draws)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_draws, size=draw_limit, replace=False))


def _posterior_array(idata: az.InferenceData, variable: str, seed: int) -> np.ndarray:
    values = getattr(idata, "posterior")[variable].to_numpy()
    flattened = values.reshape((-1, *values.shape[2:]))
    return flattened[_draw_indices(flattened.shape[0], PREDICTIVE_DRAW_LIMIT, seed)]


def _matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return frame[columns].to_numpy(dtype=float)


def _posterior_draws(model: str, idata: az.InferenceData, seed: int) -> dict[str, np.ndarray]:
    draws = {
        "alpha": _posterior_array(idata, "alpha", seed).astype(float),
        "beta": _posterior_array(idata, "beta", seed).astype(float),
        "sigma": _posterior_array(idata, "sigma", seed).astype(float),
    }
    if model in {"M2_fourier_seasonality", "M3_dynamic_regression"}:
        draws.update(
            {
                "a_year": _posterior_array(idata, "a_year", seed).astype(float),
                "b_year": _posterior_array(idata, "b_year", seed).astype(float),
                "c_day": _posterior_array(idata, "c_day", seed).astype(float),
                "d_day": _posterior_array(idata, "d_day", seed).astype(float),
            }
        )
    if model == "M3_dynamic_regression":
        draws["phi"] = _posterior_array(idata, "phi", seed).astype(float)
    return draws


def _linear_predictor(model: str, draws: dict[str, np.ndarray], frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    eta = draws["alpha"][:, None] + draws["beta"] @ _matrix(frame, METEO_Z_COLUMNS).T

    if model in {"M2_fourier_seasonality", "M3_dynamic_regression"}:
        eta += draws["a_year"] @ _matrix(frame, YEAR_SIN_COLUMNS).T
        eta += draws["b_year"] @ _matrix(frame, YEAR_COS_COLUMNS).T
        eta += draws["c_day"] @ _matrix(frame, DAY_SIN_COLUMNS).T
        eta += draws["d_day"] @ _matrix(frame, DAY_COS_COLUMNS).T

    if model == "M3_dynamic_regression":
        eta += draws["phi"][:, None] * frame["log_pm10_prev_centered"].to_numpy(dtype=float)[None, :]

    return eta, draws["sigma"]


def _prediction_frame(model: str, idata_path: Path, frame: pd.DataFrame, fold: str | None, seed: int) -> pd.DataFrame:
    if not idata_path.exists():
        raise FileNotFoundError(f"Missing NetCDF file for {model}: {idata_path}")

    idata = az.from_netcdf(idata_path)
    posterior_draws = _posterior_draws(model, idata, seed)
    rng = np.random.default_rng(seed)

    rows = pd.DataFrame(
        {
            "datetime": frame["datetime"].astype(str).to_numpy(),
            "fold": fold,
            "observed_pm10": frame["PM10"].to_numpy(dtype=float),
            "model": model,
        }
    )
    for column in ["point_mean", "point_median", "crps", *QUANTILES]:
        rows[column] = np.nan

    for start in range(0, len(frame), PREDICTION_CHUNK_SIZE):
        stop = min(start + PREDICTION_CHUNK_SIZE, len(frame))
        frame_block = frame.iloc[start:stop]
        eta, sigma = _linear_predictor(model, posterior_draws, frame_block)
        draws = rng.lognormal(mean=eta, sigma=sigma[:, None])
        crps_indices = np.linspace(0, draws.shape[0] - 1, min(CRPS_ENSEMBLE_SIZE, draws.shape[0]), dtype=int)
        row_index = rows.index[start:stop]
        rows.loc[row_index, "point_mean"] = np.mean(draws, axis=0)
        rows.loc[row_index, "point_median"] = np.median(draws, axis=0)
        rows.loc[row_index, "crps"] = crps_ensemble(frame_block["PM10"].to_numpy(dtype=float), draws[crps_indices].T)
        for column, probability in QUANTILES.items():
            rows.loc[row_index, column] = np.quantile(draws, probability, axis=0)
    return rows


def _cv_prediction_frames(data: pd.DataFrame) -> list[pd.DataFrame]:
    frames = []
    for fold_index, window in enumerate(make_rolling_origin_splits(data), start=1):
        train_mask = data.index <= window.train_end_idx
        standardized = add_training_standardization(data, train_mask)
        validation = standardized.iloc[window.prediction_start_idx : window.prediction_end_idx + 1].copy()
        fold_label = _fold_label_for_path(window.name)

        for model_offset, (short_name, model) in enumerate(MODEL_NAMES.items(), start=1):
            frames.append(
                _prediction_frame(
                    model,
                    CV_NETCDF_DIR / f"{fold_label}_{short_name}.nc",
                    validation,
                    window.name,
                    RANDOM_SEED + fold_index * 100 + model_offset,
                )
            )
    return frames


def _test_prediction_frames(data: pd.DataFrame) -> list[pd.DataFrame]:
    split = make_final_test_split(data)
    train_mask = data.index <= split.train_end_idx
    standardized = add_training_standardization(data, train_mask)
    test = standardized.iloc[split.prediction_start_idx : split.prediction_end_idx + 1].copy()

    return [
        _prediction_frame(model, path, test, None, RANDOM_SEED + model_offset)
        for model_offset, (model, path) in enumerate(FINAL_NETCDF.items(), start=1)
    ]


def _merge_predictions(existing_path: Path, bayesian_predictions: pd.DataFrame) -> pd.DataFrame:
    if existing_path.exists():
        existing = pd.read_csv(existing_path)
        existing = existing[~existing["model"].isin(BAYESIAN_MODELS)]
        combined = pd.concat([existing, bayesian_predictions], ignore_index=True)
    else:
        combined = bayesian_predictions

    ordered_columns = [
        "datetime",
        "fold",
        "observed_pm10",
        "model",
        "point_mean",
        "point_median",
        "q025",
        "q05",
        "q10",
        "q25",
        "q50",
        "q75",
        "q90",
        "q95",
        "q975",
        "crps",
    ]
    existing_columns = [column for column in ordered_columns if column in combined.columns]
    remaining_columns = [column for column in combined.columns if column not in existing_columns]
    combined = combined[existing_columns + remaining_columns]
    existing_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(existing_path, index=False)
    return combined


def write_bayesian_predictions(scope: str = "all") -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    data = load_modeling_table()
    cv_predictions = None
    test_predictions = None

    if scope in {"cv", "all"}:
        cv_predictions = _merge_predictions(CV_PREDICTIONS_PATH, pd.concat(_cv_prediction_frames(data), ignore_index=True))
    if scope in {"test", "all"}:
        test_predictions = _merge_predictions(TEST_PREDICTIONS_PATH, pd.concat(_test_prediction_frames(data), ignore_index=True))

    return cv_predictions, test_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Write out-of-sample Bayesian prediction summaries.")
    parser.add_argument("--scope", choices=("cv", "test", "all"), default="all")
    args = parser.parse_args()

    cv_predictions, test_predictions = write_bayesian_predictions(args.scope)
    if cv_predictions is not None:
        print("CV predictions:")
        print(cv_predictions.groupby(["fold", "model"]).size().to_string())
        print(f"Wrote: {CV_PREDICTIONS_PATH}")
    if test_predictions is not None:
        print("\nTest predictions:")
        print(test_predictions.groupby("model").size().to_string())
        print(f"Wrote: {TEST_PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
