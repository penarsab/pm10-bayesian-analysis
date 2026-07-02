"""Stan data construction and fitting for final and CV Bayesian models."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import config_section, project_path, sampling_kwargs
from src.data.prepare_data import (
    DAY_COS_COLUMNS,
    DAY_SIN_COLUMNS,
    METEO_Z_COLUMNS,
    PROJECT_ROOT,
    YEAR_COS_COLUMNS,
    YEAR_SIN_COLUMNS,
    add_training_standardization,
    load_modeling_table,
    prepare_holdout_data,
)
from src.evaluation.time_splits import iter_window_rows, make_rolling_origin_splits


STAN_DIR = PROJECT_ROOT / "stan"
CMDSTAN_FITS_DIR = project_path(config_section("outputs")["cmdstan_dir"])
RANDOM_SEED = int(config_section("sampling")["seed"])


@dataclass(frozen=True)
class StanModelConfig:
    name: str
    stan_file: Path
    output_dir: Path


MODEL_CONFIGS = {
    "M1_meteorological": StanModelConfig(
        name="M1_meteorological",
        stan_file=STAN_DIR / "m1_meteorological.stan",
        output_dir=CMDSTAN_FITS_DIR / "m1_meteorological",
    ),
    "M2_fourier_seasonality": StanModelConfig(
        name="M2_fourier_seasonality",
        stan_file=STAN_DIR / "m2_fourier_seasonality.stan",
        output_dir=CMDSTAN_FITS_DIR / "m2_fourier_seasonality",
    ),
    "M3_dynamic_regression": StanModelConfig(
        name="M3_dynamic_regression",
        stan_file=STAN_DIR / "m3_dynamic_regression.stan",
        output_dir=CMDSTAN_FITS_DIR / "m3_dynamic_regression",
    ),
}

SAMPLING_CONFIG = sampling_kwargs(show_console=False)


def _fold_label(fold_name: str) -> str:
    return fold_name.replace("fold_", "fold_0") if fold_name.startswith("fold_") else fold_name


def as_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return frame[columns].to_numpy(dtype=float)


def build_stan_inputs(stan_training_data: pd.DataFrame) -> dict[str, dict[str, object]]:
    stan_data_m1 = {
        "N": len(stan_training_data),
        "X": as_matrix(stan_training_data, METEO_Z_COLUMNS),
        "pm10": stan_training_data["PM10"].to_numpy(dtype=float),
    }
    stan_data_m2 = {
        **stan_data_m1,
        "year_sin": as_matrix(stan_training_data, YEAR_SIN_COLUMNS),
        "year_cos": as_matrix(stan_training_data, YEAR_COS_COLUMNS),
        "day_sin": as_matrix(stan_training_data, DAY_SIN_COLUMNS),
        "day_cos": as_matrix(stan_training_data, DAY_COS_COLUMNS),
    }
    stan_data_m3 = {
        **stan_data_m2,
        "z_lag_centered": stan_training_data["log_pm10_prev_centered"].to_numpy(dtype=float),
    }
    return {
        "M1_meteorological": stan_data_m1,
        "M2_fourier_seasonality": stan_data_m2,
        "M3_dynamic_regression": stan_data_m3,
    }


def fit_stan_model(
    model_name: str,
    stan_data: dict[str, Any],
    *,
    output_dir: Path | None = None,
    force_compile: bool = False,
    sampling_config: dict[str, Any] | None = None,
    compiled_model: object | None = None,
):
    import cmdstanpy

    config = MODEL_CONFIGS[model_name]
    output_dir = output_dir or config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    model = compiled_model or cmdstanpy.CmdStanModel(stan_file=str(config.stan_file), force_compile=force_compile)
    sample_kwargs = {**SAMPLING_CONFIG, **(sampling_config or {})}
    return model.sample(data=stan_data, output_dir=str(output_dir), **sample_kwargs)


def compile_stan_models(
    model_names: tuple[str, ...],
    *,
    force_compile: bool = False,
) -> dict[str, object]:
    import cmdstanpy

    return {
        model_name: cmdstanpy.CmdStanModel(
            stan_file=str(MODEL_CONFIGS[model_name].stan_file),
            force_compile=force_compile,
        )
        for model_name in model_names
    }


def fit_main_models(
    model_names: tuple[str, ...] = ("M1_meteorological", "M2_fourier_seasonality", "M3_dynamic_regression"),
    *,
    force_compile: bool = False,
    sampling_config: dict[str, Any] | None = None,
) -> dict[str, object]:
    prepared = prepare_holdout_data()
    stan_inputs = build_stan_inputs(prepared.train)
    compiled_models = compile_stan_models(model_names, force_compile=force_compile)
    return {
        model_name: fit_stan_model(
            model_name,
            stan_inputs[model_name],
            sampling_config=sampling_config,
            compiled_model=compiled_models[model_name],
        )
        for model_name in model_names
    }


def fit_cv_models(
    model_names: tuple[str, ...] = ("M1_meteorological", "M2_fourier_seasonality", "M3_dynamic_regression"),
    *,
    force_compile: bool = False,
    sampling_config: dict[str, Any] | None = None,
) -> dict[str, object]:
    data = load_modeling_table()
    compiled_models = compile_stan_models(model_names, force_compile=force_compile)
    fits = {}

    for fold_index, (window, _, _) in enumerate(iter_window_rows(data, make_rolling_origin_splits(data)), start=1):
        train_mask = data.index <= window.train_end_idx
        standardized = add_training_standardization(data, train_mask)
        train = standardized.iloc[window.train_start_idx : window.train_end_idx + 1].copy().reset_index(drop=True)
        stan_inputs = build_stan_inputs(train)
        fold_label = _fold_label(window.name)

        for model_index, model_name in enumerate(model_names, start=1):
            output_dir = CMDSTAN_FITS_DIR / "cv" / fold_label / model_name.lower()
            fit = fit_stan_model(
                model_name,
                stan_inputs[model_name],
                output_dir=output_dir,
                sampling_config={
                    **(sampling_config or {}),
                    "seed": RANDOM_SEED + fold_index * 10 + model_index,
                },
                compiled_model=compiled_models[model_name],
            )
            fits[f"{fold_label}_{model_name}"] = fit

    return fits


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Stan models for final or cross-validation splits.")
    parser.add_argument("--scope", choices=("final", "cv", "all"), default="final")
    parser.add_argument("--force-compile", action="store_true")
    args = parser.parse_args()

    fits = {}
    if args.scope in {"final", "all"}:
        fits.update(fit_main_models(force_compile=args.force_compile))
    if args.scope in {"cv", "all"}:
        fits.update(fit_cv_models(force_compile=args.force_compile))

    for model_name in fits:
        print(f"{model_name}: CmdStan CSV files written.")


if __name__ == "__main__":
    main()
