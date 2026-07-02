"""Export of CmdStan fits to ArviZ NetCDF and posterior summary tables."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

_MPLCONFIGDIR = Path(__file__).resolve().parents[2] / "tmp" / "matplotlib"
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIGDIR))

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr

from src.config import PROJECT_ROOT, config_section, project_path
from src.data.prepare_data import add_training_standardization, load_modeling_table, prepare_holdout_data
from src.evaluation.time_splits import iter_window_rows, make_rolling_origin_splits
from src.models.cmdstan_outputs import MODEL_RUNS, CmdStanRun, find_latest_run
from src.models.fit_stan import build_stan_inputs


OUTPUTS_CONFIG = config_section("outputs")
FITS_DIR = project_path(OUTPUTS_CONFIG["cmdstan_dir"]).parent
NETCDF_DIR = FITS_DIR / "final"
CV_NETCDF_DIR = FITS_DIR / "cv"
CV_CMDSTAN_DIR = project_path(OUTPUTS_CONFIG["cmdstan_dir"]) / "cv"
POSTERIOR_SUMMARY_PATH = project_path(OUTPUTS_CONFIG["tables_dir"]) / "posterior_summary.csv"

SAMPLER_COLUMNS = {
    "lp__": "lp",
    "accept_stat__": "acceptance_rate",
    "stepsize__": "step_size",
    "treedepth__": "tree_depth",
    "n_leapfrog__": "n_steps",
    "divergent__": "diverging",
    "energy__": "energy",
}

EXCLUDED_OUTPUT_PREFIXES = ("eta.", "y_rep.", "log_lik.", "z_rep.")
EXCLUDED_OUTPUT_COLUMNS = set(SAMPLER_COLUMNS)
OBSERVATION_DIM = "observation"

NETCDF_NAMES = {
    "M1_meteorological": "m1_final.nc",
    "M2_fourier_seasonality": "m2_final.nc",
    "M3_dynamic_regression": "m3_final.nc",
}
MODEL_SHORT_NAMES = {
    "M1_meteorological": "m1",
    "M2_fourier_seasonality": "m2",
    "M3_dynamic_regression": "m3",
}
SHORT_MODEL_NAMES = {short_name: model_name for model_name, short_name in MODEL_SHORT_NAMES.items()}


def _column_stem(column: str) -> str:
    return re.sub(r"\.\d+$", "", column)


def _column_index(column: str) -> int | None:
    match = re.search(r"\.(\d+)$", column)
    return int(match.group(1)) if match else None


def _posterior_columns(run: CmdStanRun) -> list[str]:
    columns = []
    for column in run.columns:
        if column in EXCLUDED_OUTPUT_COLUMNS:
            continue
        if any(column.startswith(prefix) for prefix in EXCLUDED_OUTPUT_PREFIXES):
            continue
        columns.append(column)
    return columns


def _prefixed_columns(run: CmdStanRun, prefix: str) -> list[str]:
    return sorted(
        [column for column in run.columns if column.startswith(prefix)],
        key=lambda column: _column_index(column) or 0,
    )


def _read_chain_frame(
    path: Path,
    columns: list[str],
    draw_limit: int | None = None,
    dtype=None,
) -> pd.DataFrame:
    return pd.read_csv(path, comment="#", usecols=columns, nrows=draw_limit, dtype=dtype)


def _frames_by_chain(
    run: CmdStanRun,
    columns: list[str],
    draw_limit: int | None = None,
    dtype=None,
) -> list[pd.DataFrame]:
    frames = [_read_chain_frame(path, columns, draw_limit=draw_limit, dtype=dtype) for path in run.csv_paths]
    min_draws = min(len(frame) for frame in frames)
    return [frame.iloc[:min_draws].reset_index(drop=True) for frame in frames]


def _stack_scalar(frames: list[pd.DataFrame], column: str, dtype=np.float64) -> np.ndarray:
    return np.stack([frame[column].to_numpy(dtype=dtype) for frame in frames], axis=0)


def _parameter_groups(columns: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for column in columns:
        groups.setdefault(_column_stem(column), []).append(column)
    for name, group_columns in groups.items():
        groups[name] = sorted(group_columns, key=lambda column: _column_index(column) or 0)
    return groups


def _posterior_data_from_frames(
    run: CmdStanRun,
    frames: list[pd.DataFrame],
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    columns = [column for column in _posterior_columns(run) if column in frames[0].columns]
    posterior = {}
    dims = {}

    for name, group_columns in _parameter_groups(columns).items():
        variable_name = name.replace(".", "_")
        if len(group_columns) == 1 and _column_index(group_columns[0]) is None:
            posterior[variable_name] = _stack_scalar(frames, group_columns[0])
        else:
            values = np.stack(
                [frame[group_columns].to_numpy(dtype=np.float64) for frame in frames],
                axis=0,
            )
            posterior[variable_name] = values
            dims[variable_name] = [f"{variable_name}_dim"]

    return posterior, dims


def _sample_stats_data_from_frames(
    run: CmdStanRun,
    frames: list[pd.DataFrame],
) -> dict[str, np.ndarray]:
    columns = [column for column in SAMPLER_COLUMNS if column in run.columns and column in frames[0].columns]
    sample_stats = {}
    for stan_column, arviz_name in SAMPLER_COLUMNS.items():
        if stan_column in columns:
            dtype = bool if stan_column == "divergent__" else np.float64
            sample_stats[arviz_name] = _stack_scalar(frames, stan_column, dtype=dtype)
    return sample_stats


def _observation_matrix_from_frames(
    run: CmdStanRun,
    prefix: str,
    frames: list[pd.DataFrame],
    dtype=np.float32,
) -> np.ndarray | None:
    columns = [column for column in _prefixed_columns(run, prefix) if column in frames[0].columns]
    if not columns:
        return None
    return np.stack([frame[columns].to_numpy(dtype=dtype) for frame in frames], axis=0)


def _run_columns(run: CmdStanRun, include_observation_groups: bool) -> list[str]:
    columns = _posterior_columns(run)
    columns.extend(column for column in SAMPLER_COLUMNS if column in run.columns)
    if include_observation_groups:
        columns.extend(_prefixed_columns(run, "y_rep."))
        columns.extend(_prefixed_columns(run, "log_lik."))
    return list(dict.fromkeys(columns))


def _observed_pm10(model_name: str) -> np.ndarray:
    prepared = prepare_holdout_data(write_scaler=False)
    stan_inputs = build_stan_inputs(prepared.train)
    if model_name == "M3_dynamic_student_t":
        return prepared.train["z"].to_numpy(dtype=np.float32)
    return np.asarray(stan_inputs[model_name]["pm10"], dtype=np.float32)


def _observed_pm10_by_model(train: pd.DataFrame) -> dict[str, np.ndarray]:
    stan_inputs = build_stan_inputs(train)
    return {
        model_name: np.asarray(stan_inputs[model_name]["pm10"], dtype=np.float32)
        for model_name in NETCDF_NAMES
    }


def _final_observed_pm10_by_model() -> dict[str, np.ndarray]:
    prepared = prepare_holdout_data(write_scaler=False)
    return _observed_pm10_by_model(prepared.train)


def _fold_label(fold_name: str) -> str:
    return fold_name.replace("fold_", "fold_0") if fold_name.startswith("fold_") else fold_name


def _cv_training_frames() -> dict[str, pd.DataFrame]:
    data = load_modeling_table()
    frames = {}
    for window, _, _ in iter_window_rows(data, make_rolling_origin_splits(data)):
        train_mask = data.index <= window.train_end_idx
        standardized = add_training_standardization(data, train_mask)
        frames[_fold_label(window.name)] = standardized.iloc[
            window.train_start_idx : window.train_end_idx + 1
        ].copy().reset_index(drop=True)
    return frames


def _run_to_inference_data(
    model_name: str,
    run: CmdStanRun,
    observed_pm10: np.ndarray,
    draw_limit: int | None = None,
    include_observation_groups: bool = True,
) -> az.InferenceData:
    frames = _frames_by_chain(
        run,
        _run_columns(run, include_observation_groups=include_observation_groups),
        draw_limit=draw_limit,
    )
    posterior, dims = _posterior_data_from_frames(run, frames)
    sample_stats = _sample_stats_data_from_frames(run, frames)
    arviz_groups = {
        "posterior": posterior,
        "sample_stats": sample_stats,
        "observed_data": {"pm10": observed_pm10},
    }
    dims["pm10"] = [OBSERVATION_DIM]

    if include_observation_groups:
        y_rep = _observation_matrix_from_frames(run, "y_rep.", frames)
        log_lik = _observation_matrix_from_frames(run, "log_lik.", frames)
        if y_rep is not None:
            arviz_groups["posterior_predictive"] = {"y_rep": y_rep}
            dims["y_rep"] = [OBSERVATION_DIM]
        if log_lik is not None:
            arviz_groups["log_likelihood"] = {"pm10": log_lik}

    attrs = {
        "model": model_name,
        "cmdstan_run_id": run.run_id,
        "source": "Generated from CmdStan CSV files without storing eta columns.",
    }
    return az.from_dict(**arviz_groups, dims=dims, attrs=attrs)


def _write_netcdf(idata: az.InferenceData, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        idata.to_netcdf(output_path, engine="h5netcdf")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Exporting ArviZ NetCDF files requires h5netcdf. "
            "Install dependencies from environment.yml before running this exporter."
        ) from exc
    return output_path


def export_model_inference_data(
    model_name: str,
    output_path: Path | None = None,
    draw_limit: int | None = None,
    include_observation_groups: bool = True,
) -> Path:
    config = MODEL_RUNS[model_name]
    run = find_latest_run(model_name, config["output_dir"], config["prefix"])
    output_path = output_path or NETCDF_DIR / NETCDF_NAMES[model_name]
    idata = _run_to_inference_data(
        model_name=model_name,
        run=run,
        observed_pm10=_observed_pm10(model_name),
        draw_limit=draw_limit,
        include_observation_groups=include_observation_groups,
    )
    return _write_netcdf(idata, output_path)


def export_final_inference_data(
    draw_limit: int | None = None,
    include_observation_groups: bool = True,
) -> dict[str, Path]:
    observed_pm10 = _final_observed_pm10_by_model()
    outputs = {}
    for model_name in NETCDF_NAMES:
        config = MODEL_RUNS[model_name]
        run = find_latest_run(model_name, config["output_dir"], config["prefix"])
        idata = _run_to_inference_data(
            model_name=model_name,
            run=run,
            observed_pm10=observed_pm10[model_name],
            draw_limit=draw_limit,
            include_observation_groups=include_observation_groups,
        )
        outputs[model_name] = _write_netcdf(idata, NETCDF_DIR / NETCDF_NAMES[model_name])
    return outputs


def export_cv_inference_data(
    draw_limit: int | None = None,
    include_observation_groups: bool = True,
) -> dict[str, Path]:
    outputs = {}
    cv_training_frames = _cv_training_frames()

    for fold_label, train in cv_training_frames.items():
        stan_inputs = build_stan_inputs(train)
        for model_name, short_name in MODEL_SHORT_NAMES.items():
            config = MODEL_RUNS[model_name]
            output_dir = CV_CMDSTAN_DIR / fold_label / model_name.lower()
            run = find_latest_run(model_name, output_dir, config["prefix"])
            output_path = CV_NETCDF_DIR / f"{fold_label}_{short_name}.nc"
            idata = _run_to_inference_data(
                model_name=model_name,
                run=run,
                observed_pm10=np.asarray(stan_inputs[model_name]["pm10"], dtype=np.float32),
                draw_limit=draw_limit,
                include_observation_groups=include_observation_groups,
            )
            outputs[f"{fold_label}_{model_name}"] = _write_netcdf(idata, output_path)

    return outputs


def _summarize_posterior_array(
    values: np.ndarray,
    model_name: str,
    cmdstan_run_id: str,
    fit_scope: str,
    fold: str | None,
    parameter: str,
) -> list[dict[str, object]]:
    samples = values.reshape((-1, *values.shape[2:]))
    rows = []

    if samples.ndim == 1:
        iterator = [(None, samples)]
    else:
        flat = samples.reshape(samples.shape[0], -1)
        iterator = [(index + 1, flat[:, index]) for index in range(flat.shape[1])]

    for index, draws in iterator:
        rows.append(
            {
                "fit_scope": fit_scope,
                "fold": fold,
                "model": model_name,
                "cmdstan_run_id": cmdstan_run_id,
                "parameter": parameter,
                "parameter_index": index,
                "mean": float(np.mean(draws)),
                "sd": float(np.std(draws, ddof=1)),
                "median": float(np.median(draws)),
                "q05": float(np.quantile(draws, 0.05)),
                "q95": float(np.quantile(draws, 0.95)),
                "draws": int(draws.shape[0]),
            }
        )

    return rows


def _posterior_summary_rows_from_netcdf(
    model_name: str,
    path: Path,
    fit_scope: str,
    fold: str | None = None,
) -> list[dict[str, object]]:
    idata = xr.open_datatree(path, engine="h5netcdf")
    run_id = str(idata.attrs.get("cmdstan_run_id", "unknown"))
    rows = []
    for parameter in idata["posterior"].ds.data_vars:
        rows.extend(
            _summarize_posterior_array(
                values=idata["posterior"].ds[parameter].to_numpy(),
                model_name=model_name,
                cmdstan_run_id=run_id,
                fit_scope=fit_scope,
                fold=fold,
                parameter=parameter,
            )
        )
    return rows


def _cv_netcdf_paths() -> list[tuple[str, str, Path]]:
    paths = []
    for path in sorted(CV_NETCDF_DIR.glob("fold_*_m*.nc")):
        stem = path.stem
        for short_name, model_name in SHORT_MODEL_NAMES.items():
            suffix = f"_{short_name}"
            if stem.endswith(suffix):
                paths.append((stem[: -len(suffix)], model_name, path))
                break
    return paths


def write_posterior_summary(
    output_path: Path = POSTERIOR_SUMMARY_PATH,
    include_cv: bool = True,
) -> pd.DataFrame:
    rows = []

    for model_name, filename in NETCDF_NAMES.items():
        path = NETCDF_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing NetCDF file for posterior summary: {path}")
        rows.extend(_posterior_summary_rows_from_netcdf(model_name, path, "final"))

    if include_cv:
        cv_paths = _cv_netcdf_paths()
        if not cv_paths:
            raise FileNotFoundError(f"No CV NetCDF files found in {CV_NETCDF_DIR}")
        for fold_label, model_name, path in cv_paths:
            rows.extend(_posterior_summary_rows_from_netcdf(model_name, path, "cv", fold=fold_label))

    summary = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CmdStan fits to ArviZ NetCDF files.")
    parser.add_argument(
        "--model",
        choices=tuple(NETCDF_NAMES),
        default=None,
        help="Export only one final model. By default all final models are exported.",
    )
    parser.add_argument("--draw-limit", type=int, default=None, help="Optional number of retained draws per chain.")
    parser.add_argument(
        "--posterior-only",
        action="store_true",
        help="Export posterior and sampler diagnostics without y_rep/log_lik.",
    )
    parser.add_argument("--scope", choices=("final", "cv", "all"), default="final")
    parser.add_argument(
        "--posterior-summary",
        action="store_true",
        help="Write results/tables/posterior_summary.csv from exported NetCDF files.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Only write posterior_summary.csv; do not export NetCDF files.",
    )
    args = parser.parse_args()

    outputs = {}
    if args.model and args.scope != "final":
        raise ValueError("--model can only be used with --scope final.")
    if args.model and args.summary_only:
        raise ValueError("--summary-only writes all models in the selected scope; do not combine it with --model.")

    if not args.summary_only and args.model:
        outputs = {
            args.model: export_model_inference_data(
                args.model,
                draw_limit=args.draw_limit,
                include_observation_groups=not args.posterior_only,
            )
        }
    elif not args.summary_only:
        if args.scope in {"final", "all"}:
            outputs.update(
                export_final_inference_data(
                    draw_limit=args.draw_limit,
                    include_observation_groups=not args.posterior_only,
                )
            )
        if args.scope in {"cv", "all"}:
            outputs.update(
                export_cv_inference_data(
                    draw_limit=args.draw_limit,
                    include_observation_groups=not args.posterior_only,
                )
            )
    for model_name, path in outputs.items():
        print(f"{model_name}: {path}")

    if args.posterior_summary:
        summary = write_posterior_summary(include_cv=args.scope in {"cv", "all"})
        print(f"posterior_summary: {POSTERIOR_SUMMARY_PATH} ({len(summary)} rows)")


if __name__ == "__main__":
    main()
