"""Sampling diagnostics and diagnostic figures for Bayesian model fits."""

from __future__ import annotations

import os
from pathlib import Path

_MPLCONFIGDIR = Path(__file__).resolve().parents[2] / "tmp" / "matplotlib"
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIGDIR))

import arviz as az
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from src.config import PROJECT_ROOT, config_section, project_path
from src.models.inference_data import MODEL_NETCDF, cmdstan_run_id, group_dataset, load_inference_data

OUTPUTS_CONFIG = config_section("outputs")
SAMPLING_CONFIG = config_section("sampling")
TABLE_PATH = project_path(OUTPUTS_CONFIG["tables_dir"]) / "sampling_diagnostics.csv"
TRACEPLOTS_DIR = project_path(OUTPUTS_CONFIG["figures_dir"]) / "traceplots"
ENERGY_PLOTS_DIR = project_path(OUTPUTS_CONFIG["figures_dir"]) / "energy_plots"


def _finite_min(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.min(finite)) if finite.size else np.nan


def _finite_max(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.max(finite)) if finite.size else np.nan


def _diagnostic_summary(posterior: dict[str, np.ndarray]) -> tuple[float, float, float]:
    if not posterior:
        return np.nan, np.nan, np.nan
    try:
        inference_data = az.from_dict(posterior=posterior)
    except TypeError:
        inference_data = az.from_dict({"posterior": posterior})
    summary = az.summary(inference_data, kind="diagnostics", round_to=None)
    return (
        _finite_max(summary["r_hat"].to_numpy(dtype=float)),
        _finite_min(summary["ess_bulk"].to_numpy(dtype=float)),
        _finite_min(summary["ess_tail"].to_numpy(dtype=float)),
    )


def _posterior_arrays(idata) -> dict[str, np.ndarray]:
    posterior = {}
    posterior_group = group_dataset(idata, "posterior")
    for variable in posterior_group.data_vars:
        values = posterior_group[variable].to_numpy()
        if values.ndim == 2:
            posterior[variable] = values
            continue
        flat = values.reshape(values.shape[0], values.shape[1], -1)
        for index in range(flat.shape[2]):
            posterior[f"{variable}_{index + 1}"] = flat[:, :, index]
    return posterior


def _sample_stats(idata) -> dict[str, np.ndarray]:
    sample_stats = group_dataset(idata, "sample_stats")
    return {
        name: sample_stats[name].to_numpy()
        for name in sample_stats.data_vars
    }


def _plot_traceplots(model: str, posterior: dict[str, np.ndarray]) -> Path:
    TRACEPLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = TRACEPLOTS_DIR / f"{model}.pdf"
    if not posterior:
        return path

    names = list(posterior)
    n_rows = len(names)
    fig_height = max(4.0, 1.35 * n_rows)
    fig, axes = plt.subplots(n_rows, 1, figsize=(10, fig_height), sharex=True)
    axes = np.atleast_1d(axes)
    colors = plt.cm.tab10.colors

    for ax, name in zip(axes, names):
        values = posterior[name]
        for chain_idx in range(values.shape[0]):
            ax.plot(
                values[chain_idx],
                lw=0.6,
                alpha=0.85,
                color=colors[chain_idx % len(colors)],
                label=f"chain {chain_idx + 1}" if ax is axes[0] else None,
            )
        ax.set_ylabel(name, rotation=0, ha="right", va="center", labelpad=32)
        ax.grid(True, axis="y", alpha=0.25)

    axes[0].legend(loc="upper right", ncol=min(4, posterior[names[0]].shape[0]), frameon=False)
    axes[-1].set_xlabel("Draw")
    fig.suptitle(f"{model}: traceplots for sampled parameters", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_energy(model: str, energy: np.ndarray, bfmi: np.ndarray) -> Path:
    ENERGY_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = ENERGY_PLOTS_DIR / f"{model}.pdf"

    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = plt.cm.tab10.colors
    for chain_idx in range(energy.shape[0]):
        ax.hist(
            energy[chain_idx],
            bins=40,
            density=True,
            alpha=0.35,
            color=colors[chain_idx % len(colors)],
            label=f"chain {chain_idx + 1}",
        )
    ax.set_title(f"{model}: energy diagnostic", fontsize=12, fontweight="bold")
    ax.set_xlabel("Hamiltonian energy")
    ax.set_ylabel("Density")
    ax.text(
        0.01,
        0.98,
        f"min E-BFMI = {_finite_min(bfmi):.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
    )
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _configuration_warning(
    chains: int,
    warmup: int | None,
    retained: int,
    target_accept: float | None,
    max_treedepth: int | None,
) -> str:
    issues = []
    expected_chains = int(SAMPLING_CONFIG["chains"])
    expected_warmup = int(SAMPLING_CONFIG["warmup"])
    expected_draws = int(SAMPLING_CONFIG["draws"])
    expected_target_accept = float(SAMPLING_CONFIG["target_accept"])
    expected_max_treedepth = int(SAMPLING_CONFIG["max_treedepth"])

    if chains < expected_chains:
        issues.append(f"chains<{expected_chains}")
    if warmup is None or warmup < expected_warmup:
        issues.append(f"warmup<{expected_warmup}")
    if retained < expected_draws:
        issues.append(f"retained<{expected_draws}")
    if target_accept is None or target_accept < expected_target_accept:
        issues.append(f"target_accept<{expected_target_accept}")
    if max_treedepth is None or max_treedepth < expected_max_treedepth:
        issues.append(f"max_treedepth<{expected_max_treedepth}")
    return "; ".join(issues)


def _problem_reasons(
    max_rhat: float,
    min_bulk_ess: float,
    min_tail_ess: float,
    divergences: int,
    max_treedepth_hits: int,
    min_ebfmi: float,
) -> str:
    reasons = []
    if np.isfinite(max_rhat) and max_rhat > 1.01:
        reasons.append("max_rhat>1.01")
    if np.isfinite(min_bulk_ess) and min_bulk_ess < 400:
        reasons.append("min_bulk_ess<400")
    if np.isfinite(min_tail_ess) and min_tail_ess < 400:
        reasons.append("min_tail_ess<400")
    if divergences > 0:
        reasons.append("divergences>0")
    if max_treedepth_hits > 0:
        reasons.append("max_treedepth_hits>0")
    if np.isfinite(min_ebfmi) and min_ebfmi < 0.3:
        reasons.append("min_ebfmi<0.3")
    return "; ".join(reasons)


def compute_sampling_diagnostics() -> pd.DataFrame:
    rows = []
    for model in MODEL_NETCDF:
        idata = load_inference_data(model)
        run_id = cmdstan_run_id(idata)
        posterior = _posterior_arrays(idata)
        sampler = _sample_stats(idata)

        chains = next(iter(posterior.values())).shape[0] if posterior else 0
        retained = next(iter(posterior.values())).shape[1] if posterior else 0
        warmup = int(SAMPLING_CONFIG["warmup"])
        sampling_iterations = int(SAMPLING_CONFIG["draws"])
        thinning = 1
        target_accept = float(SAMPLING_CONFIG["target_accept"])
        max_treedepth = int(SAMPLING_CONFIG["max_treedepth"])

        max_rhat, min_bulk_ess, min_tail_ess = _diagnostic_summary(posterior)
        divergences = int(np.nansum(sampler.get("diverging", np.array([]))))
        treedepth = sampler.get("tree_depth", np.array([]))
        max_treedepth_hits = (
            int(np.nansum(treedepth >= max_treedepth))
            if max_treedepth is not None and treedepth.size
            else 0
        )
        energy = sampler.get("energy", np.array([]))
        bfmi = az.bfmi(energy) if energy.size else np.array([np.nan])
        min_ebfmi = _finite_min(np.asarray(bfmi, dtype=float))

        traceplot_path = _plot_traceplots(model, posterior)
        energy_plot_path = _plot_energy(model, energy, np.asarray(bfmi, dtype=float)) if energy.size else ""

        configuration_warning = _configuration_warning(
            chains=chains,
            warmup=warmup,
            retained=retained,
            target_accept=target_accept,
            max_treedepth=max_treedepth,
        )
        problem_reasons = _problem_reasons(
            max_rhat=max_rhat,
            min_bulk_ess=min_bulk_ess,
            min_tail_ess=min_tail_ess,
            divergences=divergences,
            max_treedepth_hits=max_treedepth_hits,
            min_ebfmi=min_ebfmi,
        )

        rows.append(
            {
                "model": model,
                "cmdstan_run_id": run_id,
                "chains": chains,
                "warmup_iterations_per_chain": warmup,
                "sampling_iterations_per_chain": sampling_iterations,
                "thin": thinning,
                "retained_samples_per_chain": retained,
                "total_retained_samples": chains * retained,
                "target_accept": target_accept,
                "max_treedepth": max_treedepth,
                "max_rhat": max_rhat,
                "min_bulk_ess": min_bulk_ess,
                "min_tail_ess": min_tail_ess,
                "divergences": divergences,
                "max_treedepth_hits": max_treedepth_hits,
                "min_ebfmi": min_ebfmi,
                "sampler_problematic": bool(problem_reasons),
                "problem_reasons": problem_reasons or "none",
                "meets_minimal_configuration": not bool(configuration_warning),
                "configuration_warning": configuration_warning or "none",
                "traceplot_path": traceplot_path.relative_to(PROJECT_ROOT).as_posix(),
                "energy_plot_path": Path(energy_plot_path).relative_to(PROJECT_ROOT).as_posix()
                if energy_plot_path
                else "",
            }
        )

    return pd.DataFrame(rows)


def write_sampling_diagnostics_outputs() -> pd.DataFrame:
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRACEPLOTS_DIR.mkdir(parents=True, exist_ok=True)
    ENERGY_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    diagnostics = compute_sampling_diagnostics()
    diagnostics.to_csv(TABLE_PATH, index=False)
    return diagnostics


if __name__ == "__main__":
    pd.set_option("display.max_columns", None)
    print(write_sampling_diagnostics_outputs().to_string(index=False))
