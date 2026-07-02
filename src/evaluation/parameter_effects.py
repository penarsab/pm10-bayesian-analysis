"""Posterior summaries and forest plot for meteorological effects."""

from __future__ import annotations

import os
from pathlib import Path

_MPLCONFIGDIR = Path(__file__).resolve().parents[2] / "tmp" / "matplotlib"
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIGDIR))

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from src.baselines.common import PROJECT_ROOT
from src.models.inference_data import MODEL_NETCDF, posterior_draws_frame


TABLE_PATH = PROJECT_ROOT / "results" / "tables" / "multiplicative_effects.csv"
FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "coefficient_forest_plot.pdf"

BETA_COLUMNS = ["beta.1", "beta.2", "beta.3", "beta.4"]
BETA_LABELS = {
    "beta.1": "Temperature lag 1 h",
    "beta.2": "Humidity lag 1 h",
    "beta.3": "Wind speed lag 1 h",
    "beta.4": "Pressure lag 1 h",
}
MODEL_LABELS = {
    "M1_meteorological": "M1",
    "M2_fourier_seasonality": "M2",
    "M3_dynamic_regression": "M3",
}
MODEL_COLORS = {
    "M1_meteorological": "#1f77b4",
    "M2_fourier_seasonality": "#2ca02c",
    "M3_dynamic_regression": "#d62728",
}


def _effect_summary(model: str, run_id: str, draws: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for parameter in BETA_COLUMNS:
        effects = 100 * (np.exp(draws[parameter].to_numpy(dtype=float)) - 1)
        q05 = float(np.quantile(effects, 0.05))
        q95 = float(np.quantile(effects, 0.95))
        rows.append(
            {
                "model": model,
                "model_label": MODEL_LABELS[model],
                "cmdstan_run_id": run_id,
                "parameter": parameter,
                "predictor": BETA_LABELS[parameter],
                "effect_median_percent": float(np.median(effects)),
                "effect_mean_percent": float(np.mean(effects)),
                "effect_q05_percent": q05,
                "effect_q95_percent": q95,
                "effect_interval_width_90": q95 - q05,
                "draws_used": len(effects),
            }
        )
    return rows


def compute_multiplicative_effects() -> pd.DataFrame:
    rows = []
    for model in MODEL_NETCDF:
        draws, run_id = posterior_draws_frame(model, variables=["beta"])
        rows.extend(_effect_summary(model, run_id, draws))
    return pd.DataFrame(rows)


def plot_coefficient_forest(effects: pd.DataFrame, figure_path: Path = FIGURE_PATH) -> Path:
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    predictors = [BETA_LABELS[column] for column in BETA_COLUMNS]
    y_base = np.arange(len(predictors))
    offsets = {
        "M1_meteorological": 0.24,
        "M2_fourier_seasonality": 0.0,
        "M3_dynamic_regression": -0.24,
    }

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    for model in MODEL_NETCDF:
        frame = effects[effects["model"] == model].set_index("parameter").loc[BETA_COLUMNS]
        y = y_base + offsets[model]
        median = frame["effect_median_percent"].to_numpy(dtype=float)
        lower = frame["effect_q05_percent"].to_numpy(dtype=float)
        upper = frame["effect_q95_percent"].to_numpy(dtype=float)
        xerr = np.vstack([median - lower, upper - median])

        ax.errorbar(
            median,
            y,
            xerr=xerr,
            fmt="o",
            capsize=3,
            markersize=5,
            linewidth=1.4,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )

    ax.axvline(0, color="black", linewidth=0.9, alpha=0.7)
    ax.set_yticks(y_base)
    ax.set_yticklabels(predictors)
    ax.invert_yaxis()
    ax.set_xlabel("Change in median PM10 for +1 SD predictor change [%]")
    ax.set_title("Multiplicative meteorological effects from posterior draws", fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(title="Model", frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(figure_path)
    plt.close(fig)
    return figure_path


def write_parameter_effect_outputs() -> pd.DataFrame:
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    effects = compute_multiplicative_effects()
    effects.to_csv(TABLE_PATH, index=False)
    plot_coefficient_forest(effects)
    return effects


def main() -> None:
    effects = write_parameter_effect_outputs()
    print(effects.to_string(index=False))
    print(f"\nWrote: {TABLE_PATH}")
    print(f"Wrote: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
