"""Prior predictive simulation and plotting for the PM10 Bayesian models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_MPLCONFIGDIR = Path(__file__).resolve().parents[2] / "tmp" / "matplotlib"
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIGDIR))

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.config import config_section
from src.data.prepare_data import (
    DATA_PATH,
    DAY_COS_COLUMNS,
    DAY_SIN_COLUMNS,
    FOURIER_ORDER,
    METEO_Z_COLUMNS,
    PROJECT_ROOT,
    YEAR_COS_COLUMNS,
    YEAR_SIN_COLUMNS,
    prepare_holdout_data,
)

TABLE_PATH = PROJECT_ROOT / "results" / "tables" / "prior_predictive_summary.csv"
FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "prior_predictive_models.pdf"

N_DRAWS = int(config_section("sampling")["draws"])
RANDOM_SEED = int(config_section("sampling")["seed"])


@dataclass
class PriorPredictiveResult:
    name: str
    metrics: pd.DataFrame
    hist_q05: np.ndarray
    hist_q50: np.ndarray
    hist_q95: np.ndarray
    quantile_markers: dict[str, float]


def prepare_training_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    return prepare_holdout_data(data_path=data_path).train


def build_inputs(data: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "X": data[METEO_Z_COLUMNS].to_numpy(dtype=float),
        "year_sin": data[YEAR_SIN_COLUMNS].to_numpy(dtype=float),
        "year_cos": data[YEAR_COS_COLUMNS].to_numpy(dtype=float),
        "day_sin": data[DAY_SIN_COLUMNS].to_numpy(dtype=float),
        "day_cos": data[DAY_COS_COLUMNS].to_numpy(dtype=float),
        "z_lag_centered": data["log_pm10_prev_centered"].to_numpy(dtype=float),
        "pm10": data["PM10"].to_numpy(dtype=float),
    }


def draw_halfnormal(rng: np.random.Generator, size: int | tuple[int, ...] | None = None) -> np.ndarray:
    return np.abs(rng.normal(0, 0.5, size=size))


def simulate_eta(model: str, inputs: dict[str, np.ndarray], rng: np.random.Generator) -> tuple[np.ndarray, float]:
    alpha = rng.normal(np.log(30), 0.7)
    beta = rng.normal(0, 0.3, 4)
    eta = alpha + inputs["X"] @ beta

    phi = np.nan
    if model in {"M2", "M3"}:
        a_year = rng.normal(0, 0.3, FOURIER_ORDER)
        b_year = rng.normal(0, 0.3, FOURIER_ORDER)
        c_day = rng.normal(0, 0.3, FOURIER_ORDER)
        d_day = rng.normal(0, 0.3, FOURIER_ORDER)
        eta = (
            eta
            + inputs["year_sin"] @ a_year
            + inputs["year_cos"] @ b_year
            + inputs["day_sin"] @ c_day
            + inputs["day_cos"] @ d_day
        )

    if model == "M3":
        phi_raw = rng.normal(0, 0.5)
        phi = np.tanh(phi_raw)
        eta = eta + phi * inputs["z_lag_centered"]

    return eta, phi


def summarize_draw(values: np.ndarray) -> dict[str, float]:
    return {
        "median_pm10": float(np.median(values)),
        "q95_pm10": float(np.quantile(values, 0.95)),
        "q99_pm10": float(np.quantile(values, 0.99)),
        "max_pm10": float(np.max(values)),
        "share_gt_100": float(np.mean(values > 100)),
        "share_gt_200": float(np.mean(values > 200)),
        "share_gt_500": float(np.mean(values > 500)),
    }


def simulate_prior_predictive(
    model: str,
    inputs: dict[str, np.ndarray],
    bins: np.ndarray,
    n_draws: int = N_DRAWS,
    seed: int = RANDOM_SEED,
) -> PriorPredictiveResult:
    rng = np.random.default_rng(seed + {"M1": 1, "M2": 2, "M3": 3}[model])
    metrics = []
    histograms = []

    for draw in range(n_draws):
        eta, phi = simulate_eta(model, inputs, rng)
        sigma = float(draw_halfnormal(rng))
        values = rng.lognormal(mean=eta, sigma=sigma)

        row = summarize_draw(values)
        row["model"] = model
        row["draw"] = draw + 1
        row["sigma"] = sigma
        row["phi"] = phi
        metrics.append(row)

        histograms.append(np.histogram(values, bins=bins, density=True)[0])

    metric_df = pd.DataFrame(metrics)
    hists = np.vstack(histograms)
    marker_source = metric_df.median(numeric_only=True)

    return PriorPredictiveResult(
        name=model,
        metrics=metric_df,
        hist_q05=np.quantile(hists, 0.05, axis=0),
        hist_q50=np.quantile(hists, 0.50, axis=0),
        hist_q95=np.quantile(hists, 0.95, axis=0),
        quantile_markers={
            "median": float(marker_source["median_pm10"]),
            "q95": float(marker_source["q95_pm10"]),
            "q99": float(marker_source["q99_pm10"]),
        },
    )


def build_summary(results: list[PriorPredictiveResult]) -> pd.DataFrame:
    rows = []
    stats = [
        "median_pm10",
        "q95_pm10",
        "q99_pm10",
        "max_pm10",
        "share_gt_100",
        "share_gt_200",
        "share_gt_500",
    ]

    for result in results:
        row = {"model": result.name, "prior_draws": len(result.metrics)}
        for stat in stats:
            row[f"{stat}_median_across_draws"] = result.metrics[stat].median()
            row[f"{stat}_q05_across_draws"] = result.metrics[stat].quantile(0.05)
            row[f"{stat}_q95_across_draws"] = result.metrics[stat].quantile(0.95)
        rows.append(row)

    return pd.DataFrame(rows)


def draw_prior_pdf(
    output_path: Path,
    observed: np.ndarray,
    bins: np.ndarray,
    results: list[PriorPredictiveResult],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    observed_hist = np.histogram(observed, bins=bins, density=True)[0]
    bin_left = bins[:-1]
    bin_right = bins[1:]
    bin_mid = np.sqrt(bin_left * bin_right)
    colors_by_model = {
        "M1": "#1f77b4",
        "M2": "#2ca02c",
        "M3": "#d62728",
    }

    fig, axes = plt.subplots(3, 1, figsize=(8.27, 11.69), sharex=True)
    fig.subplots_adjust(top=0.80, bottom=0.08, left=0.11, right=0.97, hspace=0.42)
    fig.suptitle(
        "Prior predictive checks for PM10 models",
        fontsize=15,
        fontweight="bold",
        x=0.11,
        y=0.96,
        ha="left",
    )
    fig.text(
        0.11,
        0.925,
        "Observed PM10 distribution vs. prior predictive density ranges. X axis uses logarithmic PM10 scale.",
        fontsize=8.5,
        ha="left",
    )
    tick_values = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]

    for ax, result in zip(axes, results):
        model_color = colors_by_model[result.name]
        legend_handles = [
            Line2D([0], [0], color="black", lw=1.0, label="Observed density"),
            Line2D([0], [0], color=model_color, lw=1.4, label="Median prior density"),
            Patch(facecolor=model_color, alpha=0.18, edgecolor="none", label="Prior 5-95% band"),
        ]
        y_max = max(
            float(np.max(observed_hist)),
            float(np.max(result.hist_q95)),
            1e-12,
        )
        y_max *= 1.12

        ax.fill_between(
            bin_mid,
            result.hist_q05,
            result.hist_q95,
            color=model_color,
            alpha=0.18,
            step="mid",
            linewidth=0,
        )
        ax.plot(bin_mid, result.hist_q50, color=model_color, linewidth=1.4)
        ax.plot(bin_mid, observed_hist, color="black", linewidth=1.0)

        marker_styles = [
            ("median", "#6a3d9a"),
            ("q95", "#ff7f00"),
            ("q99", "#b15928"),
        ]
        for label, marker_color in marker_styles:
            x = result.quantile_markers[label]
            ax.axvline(x, color=marker_color, linewidth=0.8)
            ax.text(x, y_max * 0.94, label, color=marker_color, fontsize=6.5, ha="center", va="top")

        ax.set_xscale("log")
        ax.set_xlim(bins[0], bins[-1])
        ax.set_ylim(0, y_max)
        ax.set_ylabel("Density", fontsize=8)
        ax.set_title(f"{result.name}: prior predictive density range", loc="left", color=model_color, fontsize=10)
        ax.grid(True, which="both", axis="x", color="#d0d0d0", linewidth=0.45)
        ax.grid(True, which="major", axis="y", color="#e6e6e6", linewidth=0.45)
        ax.legend(
            handles=legend_handles,
            loc="upper right",
            frameon=False,
            fontsize=6.4,
            handlelength=1.8,
            borderaxespad=0.3,
        )
        ax.set_xticks([tick for tick in tick_values if bins[0] <= tick <= bins[-1]])
        ax.set_xticklabels([str(tick) for tick in tick_values if bins[0] <= tick <= bins[-1]], fontsize=7)
        ax.tick_params(axis="x", which="both", labelbottom=True)
        ax.tick_params(axis="y", labelsize=7)
        ax.text(
            0.0,
            -0.18,
            "PM10 [ug/m3], log scale",
            transform=ax.transAxes,
            fontsize=7,
            ha="left",
        )

    fig.savefig(output_path)
    plt.close(fig)


def run_prior_predictive() -> pd.DataFrame:
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)

    train_data = prepare_training_data()
    inputs = build_inputs(train_data)
    observed = inputs["pm10"]

    # Fixed log bins make the observed and simulated densities comparable across models.
    bins = np.geomspace(0.5, 5000, 90)

    results = [
        simulate_prior_predictive("M1", inputs, bins),
        simulate_prior_predictive("M2", inputs, bins),
        simulate_prior_predictive("M3", inputs, bins),
    ]
    summary = build_summary(results)
    summary.to_csv(TABLE_PATH, index=False)
    draw_prior_pdf(FIGURE_PATH, observed, bins, results)

    return summary


if __name__ == "__main__":
    output = run_prior_predictive()
    print(output.to_string(index=False))
    print(f"\nWrote: {TABLE_PATH}")
    print(f"Wrote: {FIGURE_PATH}")
