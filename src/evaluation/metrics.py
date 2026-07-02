"""Forecast accuracy and probabilistic metric calculations."""

from __future__ import annotations

import os
from pathlib import Path
from statistics import NormalDist

_MPLCONFIGDIR = Path(__file__).resolve().parents[2] / "tmp" / "matplotlib"
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIGDIR))

import matplotlib
import numpy as np
import pandas as pd
from properscoring import crps_ensemble

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from src.baselines.common import PROJECT_ROOT, load_modeling_table
from src.evaluation.time_splits import make_final_test_split, make_rolling_origin_splits


CV_PREDICTIONS_PATH = PROJECT_ROOT / "results" / "predictions" / "cv_predictions.csv"
TEST_PREDICTIONS_PATH = PROJECT_ROOT / "results" / "predictions" / "test_predictions.csv"
CV_METRICS_PATH = PROJECT_ROOT / "results" / "tables" / "cv_metrics.csv"
TEST_METRICS_PATH = PROJECT_ROOT / "results" / "tables" / "test_metrics.csv"
HIGH_POLLUTION_METRICS_PATH = PROJECT_ROOT / "results" / "tables" / "high_pollution_metrics.csv"
MODEL_METRICS_FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "model_metrics_comparison.pdf"

ENSEMBLE_SIZE = 201
CRPS_CHUNK_SIZE = 128


def crps_ensemble_chunked(observed: np.ndarray, ensemble: np.ndarray, chunk_size: int = CRPS_CHUNK_SIZE) -> np.ndarray:

    observed = np.asarray(observed, dtype=float)
    ensemble = np.asarray(ensemble, dtype=float)
    if ensemble.ndim != 2:
        raise ValueError("ensemble must be a 2D array with shape (n_observations, n_members)")
    if len(observed) != ensemble.shape[0]:
        raise ValueError("observed and ensemble must have the same number of observations")

    values = np.empty(len(observed), dtype=float)
    for start in range(0, len(observed), chunk_size):
        stop = min(start + chunk_size, len(observed))
        values[start:stop] = crps_ensemble(observed[start:stop], ensemble[start:stop])
    return values


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.abs(y_true) + np.abs(y_pred)
    values = np.where(denominator > 0, 2 * np.abs(y_true - y_pred) / denominator, 0.0)
    return float(100 * np.mean(values))


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean((lower <= y_true) & (y_true <= upper)))


def _normal_quantiles() -> np.ndarray:
    normal = NormalDist()
    probabilities = np.linspace(0.005, 0.995, ENSEMBLE_SIZE)
    return np.array([normal.inv_cdf(float(probability)) for probability in probabilities])


def prediction_ensemble(frame: pd.DataFrame) -> np.ndarray:

    median = frame["point_median"].to_numpy(dtype=float)
    q05 = frame["q05"].to_numpy(dtype=float)
    q95 = frame["q95"].to_numpy(dtype=float)

    deterministic = np.isclose(q05, q95) & np.isclose(q05, median)
    ensemble = np.empty((len(frame), ENSEMBLE_SIZE), dtype=float)

    if deterministic.all():
        ensemble[:] = median[:, None]
        return ensemble

    z05 = NormalDist().inv_cdf(0.05)
    z95 = NormalDist().inv_cdf(0.95)
    sigma_log = (np.log(q95) - np.log(q05)) / (z95 - z05)
    sigma_log = np.where(np.isfinite(sigma_log) & (sigma_log > 0), sigma_log, 0.0)
    mu_log = np.log(np.maximum(median, np.finfo(float).tiny))
    z_values = _normal_quantiles()
    ensemble[:] = np.exp(mu_log[:, None] + sigma_log[:, None] * z_values[None, :])

    if deterministic.any():
        ensemble[deterministic] = median[deterministic, None]
    return ensemble


def crps_mean(frame: pd.DataFrame) -> float:
    if "crps" in frame.columns and frame["crps"].notna().all():
        return float(frame["crps"].mean())
    observed = frame["observed_pm10"].to_numpy(dtype=float)
    ensemble = prediction_ensemble(frame)
    return float(np.mean(crps_ensemble_chunked(observed, ensemble)))


def compute_group_metrics(frame: pd.DataFrame, dataset: str, fold: str | None, model: str) -> dict[str, object]:
    observed = frame["observed_pm10"].to_numpy(dtype=float)
    point_median = frame["point_median"].to_numpy(dtype=float)
    point_mean = frame["point_mean"].to_numpy(dtype=float)

    return {
        "dataset": dataset,
        "fold": fold,
        "model": model,
        "n": int(len(frame)),
        "mae": mae(observed, point_median),
        "rmse": rmse(observed, point_mean),
        "smape": smape(observed, point_median),
        "crps": crps_mean(frame),
        "coverage_50": interval_coverage(
            observed,
            frame["q25"].to_numpy(dtype=float),
            frame["q75"].to_numpy(dtype=float),
        ),
        "coverage_90": interval_coverage(
            observed,
            frame["q05"].to_numpy(dtype=float),
            frame["q95"].to_numpy(dtype=float),
        ),
        "width_90": float(np.mean(frame["q95"].to_numpy(dtype=float) - frame["q05"].to_numpy(dtype=float))),
    }


def compute_cv_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    fold_rows = []
    for (fold, model), group in predictions.groupby(["fold", "model"], sort=True):
        fold_rows.append(compute_group_metrics(group, "cv", str(fold), str(model)))

    fold_metrics = pd.DataFrame(fold_rows)
    summary_rows = []
    metric_columns = ["mae", "rmse", "smape", "crps", "coverage_50", "coverage_90", "width_90"]
    for model, group in fold_metrics.groupby("model", sort=True):
        mean_row = {"dataset": "cv", "fold": "mean", "model": model, "n": int(group["n"].sum())}
        std_row = {"dataset": "cv", "fold": "std", "model": model, "n": int(group["n"].count())}
        for column in metric_columns:
            mean_row[column] = float(group[column].mean())
            std_row[column] = float(group[column].std(ddof=1)) if len(group) > 1 else 0.0
        summary_rows.extend([mean_row, std_row])

    return pd.concat([fold_metrics, pd.DataFrame(summary_rows)], ignore_index=True)


def compute_test_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in predictions.groupby("model", sort=True):
        rows.append(compute_group_metrics(group, "test", None, str(model)))
    return pd.DataFrame(rows)


def _thresholds_from_splits() -> dict[str, float]:
    data = load_modeling_table()
    thresholds: dict[str, float] = {}

    for window in make_rolling_origin_splits(data):
        train = data.iloc[window.train_start_idx : window.train_end_idx + 1]
        thresholds[window.name] = float(train["PM10"].quantile(0.90))

    test_window = make_final_test_split(data)
    train = data.iloc[test_window.train_start_idx : test_window.train_end_idx + 1]
    thresholds["test"] = float(train["PM10"].quantile(0.90))
    return thresholds


def compute_high_pollution_metrics(
    cv_predictions: pd.DataFrame,
    test_predictions: pd.DataFrame,
) -> pd.DataFrame:
    thresholds = _thresholds_from_splits()
    rows = []

    for (fold, model), group in cv_predictions.groupby(["fold", "model"], sort=True):
        threshold = thresholds[str(fold)]
        high = group[group["observed_pm10"] > threshold]
        if len(high) == 0:
            continue
        observed = high["observed_pm10"].to_numpy(dtype=float)
        rows.append(
            {
                "dataset": "cv",
                "fold": str(fold),
                "model": str(model),
                "threshold_q90_train": threshold,
                "n": int(len(high)),
                "mae_high": mae(observed, high["point_median"].to_numpy(dtype=float)),
                "rmse_high": rmse(observed, high["point_mean"].to_numpy(dtype=float)),
            }
        )

    for model, group in test_predictions.groupby("model", sort=True):
        threshold = thresholds["test"]
        high = group[group["observed_pm10"] > threshold]
        if len(high) == 0:
            continue
        observed = high["observed_pm10"].to_numpy(dtype=float)
        rows.append(
            {
                "dataset": "test",
                "fold": None,
                "model": str(model),
                "threshold_q90_train": threshold,
                "n": int(len(high)),
                "mae_high": mae(observed, high["point_median"].to_numpy(dtype=float)),
                "rmse_high": rmse(observed, high["point_mean"].to_numpy(dtype=float)),
            }
        )

    return pd.DataFrame(rows)


def draw_model_metrics_comparison(test_metrics: pd.DataFrame, output_path=MODEL_METRICS_FIGURE_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("mae", "MAE [ug/m3]"),
        ("rmse", "RMSE [ug/m3]"),
        ("smape", "sMAPE [%]"),
        ("crps", "CRPS [ug/m3]"),
        ("coverage_90", "90% interval coverage"),
        ("width_90", "90% interval width [ug/m3]"),
    ]
    frame = test_metrics.copy()
    frame["model"] = pd.Categorical(
        frame["model"],
        categories=[
            "B0_historical_median",
            "B1_persistence",
            "B2_sarimax",
            "M1_meteorological",
            "M2_fourier_seasonality",
            "M3_dynamic_regression",
        ],
        ordered=True,
    )
    frame = frame.sort_values("model")

    colors = [
        "#9e9e9e" if str(model).startswith("B") else "#2f80ed"
        for model in frame["model"].astype(str)
    ]
    labels = [str(model).replace("_", "\n") for model in frame["model"].astype(str)]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
    axes = axes.ravel()
    for ax, (column, title) in zip(axes, metrics):
        plot_frame = frame
        plot_colors = colors
        if column in {"coverage_90", "width_90"}:
            probabilistic_mask = ~frame["model"].astype(str).isin(["B0_historical_median", "B1_persistence"])
            plot_frame = frame[probabilistic_mask].copy()
            plot_colors = [
                "#9e9e9e" if str(model).startswith("B") else "#2f80ed"
                for model in plot_frame["model"].astype(str)
            ]

        values = plot_frame[column].to_numpy(dtype=float)
        plot_labels = [str(model).replace("_", "\n") for model in plot_frame["model"].astype(str)]
        ax.bar(np.arange(len(plot_frame)), values, color=plot_colors, width=0.72)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(np.arange(len(plot_frame)))
        ax.set_xticklabels(plot_labels, rotation=0, fontsize=7)
        ax.grid(True, axis="y", alpha=0.25)
        if column == "coverage_90":
            ax.axhline(0.90, color="#d62728", linewidth=1.0, linestyle="--")
            ax.text(len(plot_frame) - 0.5, 0.905, "nominal 0.90", color="#d62728", fontsize=7, ha="right", va="bottom")
            ax.set_ylim(0, max(1.0, float(np.nanmax(values)) * 1.08))
        else:
            ax.set_ylim(0, float(np.nanmax(values)) * 1.15)

    fig.suptitle("Final test-set predictive metrics", fontsize=14, fontweight="bold")
    fig.text(
        0.5,
        0.025,
        "Grey bars: reference models; blue bars: Bayesian models. Lower is better for MAE, RMSE, sMAPE, CRPS and interval width; coverage should be close to 0.90.",
        ha="center",
        fontsize=8.0,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(output_path)
    plt.close(fig)


def write_metrics_outputs(
    cv_predictions_path=CV_PREDICTIONS_PATH,
    test_predictions_path=TEST_PREDICTIONS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cv_predictions = pd.read_csv(cv_predictions_path)
    test_predictions = pd.read_csv(test_predictions_path)

    cv_metrics = compute_cv_metrics(cv_predictions)
    test_metrics = compute_test_metrics(test_predictions)
    high_pollution_metrics = compute_high_pollution_metrics(cv_predictions, test_predictions)

    CV_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv_metrics.to_csv(CV_METRICS_PATH, index=False)
    test_metrics.to_csv(TEST_METRICS_PATH, index=False)
    high_pollution_metrics.to_csv(HIGH_POLLUTION_METRICS_PATH, index=False)
    draw_model_metrics_comparison(test_metrics)

    return cv_metrics, test_metrics, high_pollution_metrics


def main() -> None:
    cv_metrics, test_metrics, high_pollution_metrics = write_metrics_outputs()
    print("CV metrics:")
    print(cv_metrics.to_string(index=False))
    print("\nTest metrics:")
    print(test_metrics.to_string(index=False))
    print("\nHigh-pollution metrics:")
    print(high_pollution_metrics.to_string(index=False))
    print(f"\nWrote: {CV_METRICS_PATH}")
    print(f"Wrote: {TEST_METRICS_PATH}")
    print(f"Wrote: {HIGH_POLLUTION_METRICS_PATH}")
    print(f"Wrote: {MODEL_METRICS_FIGURE_PATH}")


if __name__ == "__main__":
    main()
