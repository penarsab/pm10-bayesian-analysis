"""Helpers for reading exported ArviZ NetCDF model fits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import arviz as az

from src.config import config_section, project_path


FITS_DIR = project_path(config_section("outputs")["cmdstan_dir"]).parent
FINAL_NETCDF_DIR = FITS_DIR / "final"

MODEL_NETCDF = {
    "M1_meteorological": FINAL_NETCDF_DIR / "m1_final.nc",
    "M2_fourier_seasonality": FINAL_NETCDF_DIR / "m2_final.nc",
    "M3_dynamic_regression": FINAL_NETCDF_DIR / "m3_final.nc",
}


def load_inference_data(model: str):
    path = MODEL_NETCDF[model]
    if not path.exists():
        raise FileNotFoundError(f"Missing ArviZ NetCDF file for {model}: {path}")
    return az.from_netcdf(path)


def group_dataset(idata, group: str):
    return getattr(idata, group)


def cmdstan_run_id(idata) -> str:
    return str(idata.attrs.get("cmdstan_run_id", "unknown"))


def _draw_indices(n_draws: int, draw_limit: int | None, random_seed: int | None) -> np.ndarray:
    if draw_limit is None or n_draws <= draw_limit:
        return np.arange(n_draws)
    rng = np.random.default_rng(random_seed)
    return np.sort(rng.choice(n_draws, size=draw_limit, replace=False))


def _flatten_chain_draw(values: np.ndarray, draw_limit: int | None, random_seed: int | None) -> np.ndarray:
    samples = values.reshape((-1, *values.shape[2:]))
    return samples[_draw_indices(samples.shape[0], draw_limit, random_seed)]


def posterior_draws_frame(
    model: str,
    variables: list[str] | None = None,
    draw_limit: int | None = None,
    random_seed: int | None = None,
) -> tuple[pd.DataFrame, str]:
    idata = load_inference_data(model)
    posterior = group_dataset(idata, "posterior")
    variables = variables or list(posterior.data_vars)

    columns: dict[str, np.ndarray] = {}
    for variable in variables:
        values = _flatten_chain_draw(posterior[variable].to_numpy(), draw_limit, random_seed)
        if values.ndim == 1:
            columns[variable] = values
            continue
        flat = values.reshape(values.shape[0], -1)
        for index in range(flat.shape[1]):
            columns[f"{variable}.{index + 1}"] = flat[:, index]

    return pd.DataFrame(columns), cmdstan_run_id(idata)
