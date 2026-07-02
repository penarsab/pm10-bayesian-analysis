"""Sensitivity analysis for alternative M3 prior and likelihood settings."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import config_section, project_path
from src.baselines.common import (
    DAY_COS_COLUMNS,
    DAY_SIN_COLUMNS,
    METEO_Z_COLUMNS,
    PROJECT_ROOT,
    YEAR_COS_COLUMNS,
    YEAR_SIN_COLUMNS,
)
from src.data.prepare_data import prepare_holdout_data
from src.models.cmdstan_outputs import CmdStanRun, find_latest_run
from src.evaluation.metrics import crps_ensemble_chunked, interval_coverage, mae, rmse


SENSITIVITY_METRICS_PATH = PROJECT_ROOT / "results" / "tables" / "sensitivity_metrics.csv"
SENSITIVITY_COEFFICIENTS_PATH = PROJECT_ROOT / "results" / "tables" / "sensitivity_coefficients.csv"
SENSITIVITY_ASSESSMENT_PATH = PROJECT_ROOT / "results" / "tables" / "sensitivity_assessment.csv"

DRAW_LIMIT = int(config_section("sampling")["draws"])
RANDOM_SEED = int(config_section("sampling")["seed"])
MATERIAL_RELATIVE_CHANGE = 0.05
CMDSTAN_FITS_DIR = project_path(config_section("outputs")["cmdstan_dir"])

BETA_LABELS = {
    "beta.1": "temperature_lag1_z",
    "beta.2": "humidity_lag1_z",
    "beta.3": "wind_speed_lag1_z",
    "beta.4": "pressure_lag1_z",
}

MODEL_CONFIGS = {
    "M3_baseline": {
        "label": "M3 baseline prior",
        "output_dir": CMDSTAN_FITS_DIR / "m3_dynamic_regression",
        "prefix": "m3_dynamic_regression",
        "likelihood": "lognormal",
    },
    "M3_wide_priors": {
        "label": "M3 beta prior Normal(0, 0.6)",
        "output_dir": CMDSTAN_FITS_DIR / "m3_dynamic_wide_priors",
        "prefix": "m3_dynamic_wide_priors",
        "likelihood": "lognormal",
    },
    "M3_dynamic_student_t": {
        "label": "M3 Student-t log-PM10 likelihood",
        "output_dir": CMDSTAN_FITS_DIR / "m3_dynamic_student_t",
        "prefix": "m3_dynamic_student_t",
        "likelihood": "student_t",
    },
}

PARAMETER_COLUMNS = [
    "alpha",
    "beta.1",
    "beta.2",
    "beta.3",
    "beta.4",
    "a_year.1",
    "a_year.2",
    "b_year.1",
    "b_year.2",
    "c_day.1",
    "c_day.2",
    "d_day.1",
    "d_day.2",
    "phi",
    "sigma",
]


def _holdout_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prepared = prepare_holdout_data(write_scaler=False)
    return prepared.train, prepared.validation, prepared.test


def _matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return frame[columns].to_numpy(dtype=float)


def _latest_run(model_name: str) -> CmdStanRun:
    config = MODEL_CONFIGS[model_name]
    return find_latest_run(model_name, config["output_dir"], config["prefix"])


def _draw_indices(n_draws: int, draw_limit: int) -> np.ndarray:
    if n_draws <= draw_limit:
        return np.arange(n_draws)
    rng = np.random.default_rng(RANDOM_SEED)
    return np.sort(rng.choice(n_draws, size=draw_limit, replace=False))


def _read_parameters(model_name: str, draw_limit: int = DRAW_LIMIT) -> tuple[pd.DataFrame, CmdStanRun, int]:
    run = _latest_run(model_name)
    columns = PARAMETER_COLUMNS.copy()
    if model_name == "M3_dynamic_student_t":
        columns.extend(["nu", "nu_plus"])

    frames = [pd.read_csv(path, comment="#", usecols=columns) for path in run.csv_paths]
    draws = pd.concat(frames, ignore_index=True)
    n_available = len(draws)
    draws = draws.iloc[_draw_indices(n_available, draw_limit)].reset_index(drop=True)
    return draws, run, n_available


def _design_matrices(test: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "X": _matrix(test, METEO_Z_COLUMNS),
        "year_sin": _matrix(test, YEAR_SIN_COLUMNS),
        "year_cos": _matrix(test, YEAR_COS_COLUMNS),
        "day_sin": _matrix(test, DAY_SIN_COLUMNS),
        "day_cos": _matrix(test, DAY_COS_COLUMNS),
        "z_lag_centered": test["log_pm10_prev_centered"].to_numpy(dtype=float),
    }


def _parameter_matrix(draws: pd.DataFrame, prefix: str, n_cols: int) -> np.ndarray:
    return draws[[f"{prefix}.{idx}" for idx in range(1, n_cols + 1)]].to_numpy(dtype=float)


def _linear_predictor(draws: pd.DataFrame, matrices: dict[str, np.ndarray]) -> np.ndarray:
    eta = draws["alpha"].to_numpy(dtype=float)[:, None]
    eta = eta + _parameter_matrix(draws, "beta", 4) @ matrices["X"].T
    eta = eta + _parameter_matrix(draws, "a_year", 2) @ matrices["year_sin"].T
    eta = eta + _parameter_matrix(draws, "b_year", 2) @ matrices["year_cos"].T
    eta = eta + _parameter_matrix(draws, "c_day", 2) @ matrices["day_sin"].T
    eta = eta + _parameter_matrix(draws, "d_day", 2) @ matrices["day_cos"].T
    eta = eta + draws["phi"].to_numpy(dtype=float)[:, None] * matrices["z_lag_centered"][None, :]
    return eta


def _posterior_predictive_from_parameters(model_name: str, draws: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    eta = _linear_predictor(draws, _design_matrices(test))
    sigma = draws["sigma"].to_numpy(dtype=float)
    rng = np.random.default_rng(RANDOM_SEED)

    if MODEL_CONFIGS[model_name]["likelihood"] == "student_t":
        nu = draws["nu"].to_numpy(dtype=float)
        z_rep = eta + sigma[:, None] * rng.standard_t(df=nu[:, None], size=eta.shape)
        predictive = np.exp(np.clip(z_rep, np.log(np.finfo(float).tiny), np.log(np.finfo(float).max) - 1))
    else:
        predictive = rng.lognormal(mean=eta, sigma=sigma[:, None])

    return predictive


def _coefficient_rows(model_name: str, draws: pd.DataFrame, run: CmdStanRun, n_available: int) -> list[dict[str, object]]:
    rows = []
    for parameter, label in BETA_LABELS.items():
        values = draws[parameter].to_numpy(dtype=float)
        q05 = float(np.quantile(values, 0.05))
        q95 = float(np.quantile(values, 0.95))
        rows.append(
            {
                "model": model_name,
                "model_label": MODEL_CONFIGS[model_name]["label"],
                "cmdstan_run_id": run.run_id,
                "parameter": parameter,
                "predictor": label,
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "q05": q05,
                "q95": q95,
                "interval_width_90": q95 - q05,
                "draws_available": n_available,
                "draws_used": len(draws),
            }
        )
    return rows


def _metric_row(model_name: str, run: CmdStanRun, draws_available: int, draws: np.ndarray, observed: np.ndarray) -> dict[str, object]:
    point_median = np.quantile(draws, 0.50, axis=0)
    point_mean = np.mean(draws, axis=0)
    q05 = np.quantile(draws, 0.05, axis=0)
    q25 = np.quantile(draws, 0.25, axis=0)
    q75 = np.quantile(draws, 0.75, axis=0)
    q95 = np.quantile(draws, 0.95, axis=0)

    return {
        "model": model_name,
        "model_label": MODEL_CONFIGS[model_name]["label"],
        "cmdstan_run_id": run.run_id,
        "n": len(observed),
        "draws_available": draws_available,
        "draws_used": draws.shape[0],
        "mae": mae(observed, point_median),
        "rmse": rmse(observed, point_mean),
        "crps": float(np.mean(crps_ensemble_chunked(observed, draws.T))),
        "coverage_50": interval_coverage(observed, q25, q75),
        "coverage_90": interval_coverage(observed, q05, q95),
        "width_50": float(np.mean(q75 - q25)),
        "width_90": float(np.mean(q95 - q05)),
    }


def _assessment_rows(metrics: pd.DataFrame, coefficients: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    baseline_metrics = metrics.loc[metrics["model"] == "M3_baseline"].iloc[0]
    baseline_coefficients = coefficients[coefficients["model"] == "M3_baseline"].set_index("parameter")

    for _, variant in metrics.loc[metrics["model"] != "M3_baseline"].iterrows():
        for metric in ["mae", "rmse", "crps", "width_90"]:
            baseline_value = float(baseline_metrics[metric])
            variant_value = float(variant[metric])
            relative_change = (variant_value - baseline_value) / baseline_value if baseline_value else np.nan
            rows.append(
                {
                    "comparison": f"{variant['model']} vs M3_baseline",
                    "quantity": metric,
                    "baseline_value": baseline_value,
                    "variant_value": variant_value,
                    "absolute_change": variant_value - baseline_value,
                    "relative_change": relative_change,
                    "material_change": bool(np.isfinite(relative_change) and abs(relative_change) >= MATERIAL_RELATIVE_CHANGE),
                    "rule": f"absolute relative change >= {MATERIAL_RELATIVE_CHANGE:.0%}",
                }
            )

    for _, variant in coefficients.loc[coefficients["model"] != "M3_baseline"].iterrows():
        baseline = baseline_coefficients.loc[variant["parameter"]]
        baseline_width = float(baseline["interval_width_90"])
        variant_width = float(variant["interval_width_90"])
        relative_change = (variant_width - baseline_width) / baseline_width if baseline_width else np.nan
        rows.append(
            {
                "comparison": f"{variant['model']} vs M3_baseline",
                "quantity": f"{variant['parameter']}_interval_width_90",
                "baseline_value": baseline_width,
                "variant_value": variant_width,
                "absolute_change": variant_width - baseline_width,
                "relative_change": relative_change,
                "material_change": bool(np.isfinite(relative_change) and abs(relative_change) >= MATERIAL_RELATIVE_CHANGE),
                "rule": f"absolute relative change >= {MATERIAL_RELATIVE_CHANGE:.0%}",
            }
        )
    return rows


def compute_sensitivity_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    _, _, test = _holdout_data()
    observed = test["PM10"].to_numpy(dtype=float)

    metric_rows = []
    coefficient_rows = []
    for model_name in MODEL_CONFIGS:
        parameter_draws, run, n_available = _read_parameters(model_name)
        coefficient_rows.extend(_coefficient_rows(model_name, parameter_draws, run, n_available))

        predictive_draws = _posterior_predictive_from_parameters(model_name, parameter_draws, test)
        metric_rows.append(_metric_row(model_name, run, n_available, predictive_draws, observed))

    metrics = pd.DataFrame(metric_rows)
    coefficients = pd.DataFrame(coefficient_rows)
    assessment = pd.DataFrame(_assessment_rows(metrics, coefficients))
    return metrics, coefficients, assessment


def write_sensitivity_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    SENSITIVITY_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics, coefficients, assessment = compute_sensitivity_outputs()
    metrics.to_csv(SENSITIVITY_METRICS_PATH, index=False)
    coefficients.to_csv(SENSITIVITY_COEFFICIENTS_PATH, index=False)
    assessment.to_csv(SENSITIVITY_ASSESSMENT_PATH, index=False)
    return metrics, coefficients, assessment


def main() -> None:
    metrics, coefficients, assessment = write_sensitivity_outputs()
    print("Sensitivity metrics:")
    print(metrics.to_string(index=False))
    print("\nSensitivity coefficients:")
    print(coefficients.to_string(index=False))
    print("\nSensitivity assessment:")
    print(assessment.to_string(index=False))
    print(f"\nWrote: {SENSITIVITY_METRICS_PATH}")
    print(f"Wrote: {SENSITIVITY_COEFFICIENTS_PATH}")
    print(f"Wrote: {SENSITIVITY_ASSESSMENT_PATH}")


if __name__ == "__main__":
    main()
