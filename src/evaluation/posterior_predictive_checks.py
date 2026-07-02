"""Posterior predictive checks and residual figures for Bayesian models."""

from __future__ import annotations

import os
from pathlib import Path

_MPLCONFIGDIR = Path(__file__).resolve().parents[2] / "tmp" / "matplotlib"
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIGDIR))

import matplotlib
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.config import config_section
from src.baselines.common import (
    DAY_COS_COLUMNS,
    DAY_SIN_COLUMNS,
    METEO_Z_COLUMNS,
    PROJECT_ROOT,
    YEAR_COS_COLUMNS,
    YEAR_SIN_COLUMNS,
    add_training_standardization,
    load_modeling_table,
)
from src.evaluation.time_splits import make_final_test_split
from src.models.inference_data import MODEL_NETCDF, posterior_draws_frame


PPC_SUMMARY_PATH = PROJECT_ROOT / "results" / "tables" / "ppc_summary_statistics.csv"
TEST_FORECAST_FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "test_forecast_timeseries.pdf"
RESIDUALS_TIME_FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "residuals_over_time.pdf"
RESIDUAL_ACF_FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "residual_acf.pdf"
RESIDUAL_DISTRIBUTION_FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "residual_distribution.pdf"

PPC_DRAW_LIMIT = int(config_section("sampling")["draws"])
TIMESERIES_DAYS = 45
RANDOM_SEED = int(config_section("sampling")["seed"])

PARAMETER_VARIABLES = {
    "M1_meteorological": ["alpha", "beta", "sigma"],
    "M2_fourier_seasonality": [
        "alpha",
        "beta",
        "a_year",
        "b_year",
        "c_day",
        "d_day",
        "sigma",
    ],
    "M3_dynamic_regression": [
        "alpha",
        "beta",
        "a_year",
        "b_year",
        "c_day",
        "d_day",
        "phi",
        "sigma",
    ],
}


def _final_test_data() -> pd.DataFrame:
    data = load_modeling_table()
    split = make_final_test_split(data)
    train_mask = pd.Series(False, index=data.index)
    train_mask.iloc[split.train_start_idx : split.train_end_idx + 1] = True
    data = add_training_standardization(data, train_mask)
    return data.iloc[split.prediction_start_idx : split.prediction_end_idx + 1].copy().reset_index(drop=True)


def _read_posterior_parameters(model: str, draw_limit: int = PPC_DRAW_LIMIT) -> tuple[pd.DataFrame, str]:
    return posterior_draws_frame(
        model,
        variables=PARAMETER_VARIABLES[model],
        draw_limit=draw_limit,
        random_seed=RANDOM_SEED,
    )


def _design_matrices(test: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "X": test[METEO_Z_COLUMNS].to_numpy(dtype=float),
        "year_sin": test[YEAR_SIN_COLUMNS].to_numpy(dtype=float),
        "year_cos": test[YEAR_COS_COLUMNS].to_numpy(dtype=float),
        "day_sin": test[DAY_SIN_COLUMNS].to_numpy(dtype=float),
        "day_cos": test[DAY_COS_COLUMNS].to_numpy(dtype=float),
        "z_lag_centered": test["log_pm10_prev_centered"].to_numpy(dtype=float),
    }


def _matrix_from_columns(draws: pd.DataFrame, prefix: str, n_cols: int) -> np.ndarray:
    return draws[[f"{prefix}.{idx}" for idx in range(1, n_cols + 1)]].to_numpy(dtype=float)


def _linear_predictor(model: str, draws: pd.DataFrame, matrices: dict[str, np.ndarray]) -> np.ndarray:
    alpha = draws["alpha"].to_numpy(dtype=float)
    beta = _matrix_from_columns(draws, "beta", 4)
    eta = alpha[:, None] + beta @ matrices["X"].T

    if model in {"M2_fourier_seasonality", "M3_dynamic_regression"}:
        eta += _matrix_from_columns(draws, "a_year", 2) @ matrices["year_sin"].T
        eta += _matrix_from_columns(draws, "b_year", 2) @ matrices["year_cos"].T
        eta += _matrix_from_columns(draws, "c_day", 2) @ matrices["day_sin"].T
        eta += _matrix_from_columns(draws, "d_day", 2) @ matrices["day_cos"].T

    if model == "M3_dynamic_regression":
        eta += draws["phi"].to_numpy(dtype=float)[:, None] * matrices["z_lag_centered"][None, :]

    return eta


def posterior_predictive_draws(model: str, test: pd.DataFrame, draw_limit: int = PPC_DRAW_LIMIT) -> tuple[np.ndarray, str]:
    draws, run_id = _read_posterior_parameters(model, draw_limit=draw_limit)
    matrices = _design_matrices(test)
    eta = _linear_predictor(model, draws, matrices)
    sigma = draws["sigma"].to_numpy(dtype=float)
    rng = np.random.default_rng(RANDOM_SEED)
    predictive = rng.lognormal(mean=eta, sigma=sigma[:, None])
    return predictive, run_id


def _prediction_summary(draws: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "median": np.quantile(draws, 0.50, axis=0),
        "q05": np.quantile(draws, 0.05, axis=0),
        "q25": np.quantile(draws, 0.25, axis=0),
        "q75": np.quantile(draws, 0.75, axis=0),
        "q95": np.quantile(draws, 0.95, axis=0),
    }


def _continuous_episode_lengths(mask: np.ndarray) -> list[int]:
    lengths = []
    current = 0
    for value in mask:
        if value:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


def _episode_mean(values: np.ndarray, threshold: float) -> float:
    lengths = _continuous_episode_lengths(values > threshold)
    return float(np.mean(lengths)) if lengths else 0.0


def _summary_rows(model: str, run_id: str, observed: np.ndarray, draws: np.ndarray, high_threshold: float) -> list[dict[str, object]]:
    rows = []
    marginal_stats = {
        "median": lambda x: np.median(x),
        "sd": lambda x: np.std(x, ddof=1),
        "q90": lambda x: np.quantile(x, 0.90),
        "q95": lambda x: np.quantile(x, 0.95),
        "q99": lambda x: np.quantile(x, 0.99),
        "max": lambda x: np.max(x),
    }
    high_stats = {
        "count_above_observed_q90": lambda x: np.sum(x > high_threshold),
        "mean_high_episode_length_hours": lambda x: _episode_mean(x, high_threshold),
        "high_max": lambda x: np.max(x),
        "high_q99": lambda x: np.quantile(x, 0.99),
    }

    for group, stats in [("marginal", marginal_stats), ("high_pm10", high_stats)]:
        for statistic, func in stats.items():
            simulated = np.array([func(draw) for draw in draws], dtype=float)
            rows.append(
                {
                    "model": model,
                    "cmdstan_run_id": run_id,
                    "group": group,
                    "statistic": statistic,
                    "threshold_pm10": high_threshold if group == "high_pm10" else np.nan,
                    "observed_value": float(func(observed)),
                    "simulated_median": float(np.median(simulated)),
                    "simulated_q05": float(np.quantile(simulated, 0.05)),
                    "simulated_q95": float(np.quantile(simulated, 0.95)),
                    "simulated_mean": float(np.mean(simulated)),
                    "n_posterior_predictive_draws": int(draws.shape[0]),
                }
            )
    return rows


def _plot_test_forecast(test: pd.DataFrame, predictions: dict[str, dict[str, np.ndarray]]) -> None:
    n_hours = min(len(test), TIMESERIES_DAYS * 24)
    frame = test.iloc[:n_hours].copy()
    x = frame["datetime"]

    fig, axes = plt.subplots(len(predictions), 1, figsize=(12, 3.4 * len(predictions)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (model, summary) in zip(axes, predictions.items()):
        ax.fill_between(x, summary["q05"][:n_hours], summary["q95"][:n_hours], color="#8fb9d9", alpha=0.28, label="90% interval")
        ax.fill_between(x, summary["q25"][:n_hours], summary["q75"][:n_hours], color="#377eb8", alpha=0.32, label="50% interval")
        ax.plot(x, summary["median"][:n_hours], color="#08519c", lw=1.2, label="predictive median")
        ax.plot(x, frame["PM10"], color="black", lw=0.9, label="observed PM10")
        ax.set_title(model, fontsize=11, fontweight="bold")
        ax.set_ylabel("PM10 [ug/m3]")
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].legend(ncol=4, frameon=False, loc="upper left")
    axes[-1].set_xlabel("Datetime")
    fig.suptitle("Test forecast time series for Bayesian models", fontsize=13, fontweight="bold")
    fig.autofmt_xdate()
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(TEST_FORECAST_FIGURE_PATH)
    plt.close(fig)


def _plot_residuals(test: pd.DataFrame, predictions: dict[str, dict[str, np.ndarray]]) -> None:
    observed = test["PM10"].to_numpy(dtype=float)
    datetimes = test["datetime"]
    residuals = {model: observed - summary["median"] for model, summary in predictions.items()}

    fig, ax = plt.subplots(figsize=(12, 5.4))
    for model, values in residuals.items():
        ax.plot(datetimes, values, lw=0.65, alpha=0.75, label=model)
    ax.axhline(0, color="black", lw=0.9)
    ax.set_title("Residuals over the final test period", fontsize=13, fontweight="bold")
    ax.set_ylabel("Observed - predictive median [ug/m3]")
    ax.set_xlabel("Datetime")
    ax.legend(frameon=False, ncol=3)
    ax.grid(True, axis="y", alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(RESIDUALS_TIME_FIGURE_PATH)
    plt.close(fig)

    fig, axes = plt.subplots(len(residuals), 1, figsize=(10, 3.0 * len(residuals)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (model, values) in zip(axes, residuals.items()):
        plot_acf(values, lags=72, ax=ax, zero=False)
        ax.set_title(model, fontsize=11, fontweight="bold")
        ax.set_xlabel("Lag [hours]")
    fig.suptitle("Residual autocorrelation functions", fontsize=13, fontweight="bold")
    fig.legend(
        handles=[
            Line2D([0], [0], color="#1f77b4", marker="o", lw=1.2, label="Residual ACF"),
            Line2D([0], [0], color="#1f77b4", lw=1.0, label="Zero autocorrelation line"),
            Patch(facecolor="#1f77b4", alpha=0.25, edgecolor="none", label="Approx. 95% confidence band under no autocorrelation"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.952),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    fig.savefig(RESIDUAL_ACF_FIGURE_PATH)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.4))
    for model, values in residuals.items():
        ax.hist(values, bins=60, density=True, histtype="step", lw=1.4, label=model)
    ax.axvline(0, color="black", lw=0.9)
    ax.set_title("Residual distributions on the final test period", fontsize=13, fontweight="bold")
    ax.set_xlabel("Observed - predictive median [ug/m3]")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESIDUAL_DISTRIBUTION_FIGURE_PATH)
    plt.close(fig)


def compute_ppc_outputs() -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    test = _final_test_data()
    observed = test["PM10"].to_numpy(dtype=float)
    high_threshold = float(np.quantile(observed, 0.90))

    summary_rows = []
    prediction_summaries = {}
    for model in MODEL_NETCDF:
        draws, run_id = posterior_predictive_draws(model, test)
        summary_rows.extend(_summary_rows(model, run_id, observed, draws, high_threshold))
        prediction_summaries[model] = _prediction_summary(draws)

    return pd.DataFrame(summary_rows), prediction_summaries, test


def write_ppc_outputs() -> pd.DataFrame:
    PPC_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_FORECAST_FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)

    summary, prediction_summaries, test = compute_ppc_outputs()
    summary.to_csv(PPC_SUMMARY_PATH, index=False)

    _plot_test_forecast(test, prediction_summaries)
    _plot_residuals(test, prediction_summaries)

    return summary


def main() -> None:
    summary = write_ppc_outputs()
    print(summary.to_string(index=False))
    print(f"\nWrote: {PPC_SUMMARY_PATH}")
    print(f"Wrote: {TEST_FORECAST_FIGURE_PATH}")
    print(f"Wrote: {RESIDUALS_TIME_FIGURE_PATH}")
    print(f"Wrote: {RESIDUAL_ACF_FIGURE_PATH}")
    print(f"Wrote: {RESIDUAL_DISTRIBUTION_FIGURE_PATH}")


if __name__ == "__main__":
    main()
