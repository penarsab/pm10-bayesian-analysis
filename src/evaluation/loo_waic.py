"""LOO, WAIC, and Pareto-k comparison outputs for Bayesian models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_MPLCONFIGDIR = Path(__file__).resolve().parents[2] / "tmp" / "matplotlib"
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIGDIR))

import arviz as az
import matplotlib
import numpy as np
import pandas as pd
from scipy.special import logsumexp

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from src.baselines.common import PROJECT_ROOT
from src.models.inference_data import MODEL_NETCDF, cmdstan_run_id, group_dataset, load_inference_data


TABLE_PATH = PROJECT_ROOT / "results" / "tables" / "loo_waic_comparison.csv"
FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "pareto_k_diagnostics.pdf"


@dataclass
class InformationCriterionResult:
    row: dict[str, object]
    loo_i: np.ndarray
    pareto_k: np.ndarray


def _waic_from_log_likelihood(idata) -> tuple[float, float, float]:
    log_lik = group_dataset(idata, "log_likelihood")["pm10"].to_numpy()
    log_lik = log_lik.reshape(-1, log_lik.shape[-1]).astype(np.float64, copy=False)

    lppd_i = logsumexp(log_lik, axis=0) - np.log(log_lik.shape[0])
    vars_i = np.var(log_lik, axis=0, ddof=1)
    waic_i = lppd_i - vars_i

    return (
        float(np.sum(waic_i)),
        float(np.sqrt(len(waic_i) * np.var(waic_i, ddof=1))),
        float(np.sum(lppd_i - waic_i)),
    )


def _compute_compare_table(idatas: dict[str, object]) -> pd.DataFrame:
    try:
        return az.compare(idatas, round_to=None)
    except TypeError:
        return az.compare(idatas)


def _loo_value(loo, name: str) -> float:
    return float(getattr(loo, name))


def _loo_pointwise_values(loo) -> np.ndarray:
    return getattr(loo, "loo_i").to_numpy()


def compute_loo_waic_rows() -> pd.DataFrame:
    idatas = {model: load_inference_data(model) for model in MODEL_NETCDF}
    compare = _compute_compare_table(idatas)

    results: dict[str, InformationCriterionResult] = {}
    rows = []
    for model, idata in idatas.items():
        loo = az.loo(idata, pointwise=True)
        elpd_waic, se_waic, p_waic = _waic_from_log_likelihood(idata)
        pareto_k = loo.pareto_k.to_numpy()
        loo_i = _loo_pointwise_values(loo)
        compare_row = compare.loc[model] if model in compare.index else pd.Series(dtype=float)

        row = {
            "model": model,
            "cmdstan_run_id": cmdstan_run_id(idata),
            "status": "computed",
            "elpd_loo": _loo_value(loo, "elpd_loo"),
            "se_loo": _loo_value(loo, "se"),
            "p_loo": _loo_value(loo, "p_loo"),
            "elpd_waic": elpd_waic,
            "se_waic": se_waic,
            "p_waic": p_waic,
            "elpd_diff_from_best": np.nan,
            "se_diff": np.nan,
            "pareto_k_gt_0_7": int(np.sum(pareto_k > 0.7)),
            "pareto_k_max": float(np.max(pareto_k)),
            "n_obs": int(loo.n_data_points),
            "n_draws_available": int(loo.n_samples),
            "n_draws_used": int(loo.n_samples),
            "compare_rank": int(compare_row["rank"]) if "rank" in compare_row else np.nan,
            "compare_weight": float(compare_row["weight"]) if "weight" in compare_row else np.nan,
            "note": (
                "LOO and model ranking computed with ArviZ az.loo/az.compare from NetCDF. "
                "WAIC computed from the NetCDF log_likelihood group because this ArviZ "
                "version does not expose az.waic."
            ),
        }
        results[model] = InformationCriterionResult(row=row, loo_i=loo_i, pareto_k=pareto_k)
        rows.append(row)

    frame = pd.DataFrame(rows)
    best_model = frame.sort_values("elpd_loo", ascending=False)["model"].iloc[0]
    best_loo_i = results[best_model].loo_i
    best_elpd = float(frame.loc[frame["model"] == best_model, "elpd_loo"].iloc[0])

    for index, row in frame.iterrows():
        diff_i = results[row["model"]].loo_i - best_loo_i
        frame.loc[index, "elpd_diff_from_best"] = float(row["elpd_loo"] - best_elpd)
        frame.loc[index, "se_diff"] = float(np.sqrt(len(diff_i) * np.var(diff_i, ddof=1)))

    return frame.sort_values(["compare_rank", "model"]).reset_index(drop=True)


def draw_pareto_k_pdf(summary: pd.DataFrame, output_path: Path = FIGURE_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    max_k = max(1.0, float(summary["pareto_k_max"].max()))
    colors = np.where(summary["pareto_k_max"] <= 0.7, "#5DA5DA", "#F15854")

    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    fig.subplots_adjust(top=0.86, bottom=0.16, left=0.32, right=0.94)
    fig.suptitle("PSIS-LOO Pareto k diagnostics", fontsize=14, fontweight="bold", x=0.08, ha="left")
    fig.text(
        0.08,
        0.88,
        "Pareto k > 0.7 indicates influential observations where PSIS-LOO may be unreliable.",
        fontsize=8.5,
        ha="left",
    )

    y_positions = np.arange(len(summary))
    ax.barh(y_positions, summary["pareto_k_max"], color=colors)
    ax.axvline(0.7, color="red", linewidth=0.9)
    ax.text(0.7, len(summary) - 0.45, "k = 0.7", color="red", fontsize=8, ha="center")
    ax.set_xlim(0, max_k * 1.15)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(summary["model"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Maximum Pareto k", fontsize=9)
    ax.grid(True, axis="x", color="#e0e0e0", linewidth=0.5)

    for y, (_, row) in zip(y_positions, summary.iterrows()):
        ax.text(
            row["pareto_k_max"] + max_k * 0.02,
            y,
            f"max k={row['pareto_k_max']:.3f}, k>0.7: {int(row['pareto_k_gt_0_7'])}",
            va="center",
            fontsize=8,
        )

    fig.savefig(output_path)
    plt.close(fig)


def write_loo_waic_outputs() -> pd.DataFrame:
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)

    summary = compute_loo_waic_rows()
    summary.to_csv(TABLE_PATH, index=False)
    draw_pareto_k_pdf(summary, FIGURE_PATH)
    return summary


def main() -> None:
    summary = write_loo_waic_outputs()
    print(summary.to_string(index=False))
    print(f"\nWrote: {TABLE_PATH}")
    print(f"Wrote: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
